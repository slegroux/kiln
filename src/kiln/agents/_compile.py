"""Compiles an agent class's rewritten step: the loop over the agents, and numba's cache.

The first run of a class builds a loop that calls the rewritten step for every agent, and
numba compiles both, the step inlined into the loop. Compiling takes a few tenths of a
second, so numba keeps the result on disk, next to the sketch (``__pycache__``), and the
next run of the sketch loads it. ``KILN_AGENTS_CACHE=0`` turns that off.

numba's cache knows only the file a function is in, so the loop's name carries what else
the kernel depends on: the rewritten step and the values of the globals it reads. A
global that can't be pinned down that way turns the cache off for that class.

This is the only part of ``kiln.agents`` that imports numba, and it is imported at the
first run.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import os
import types
from collections.abc import Callable

import numba
import numpy as np
from numba.core.registry import CPUDispatcher

from kiln.agents._rewrite import COUNT, ONE, ROW, Step, column

# Whether compiled agent steps are kept on disk: on unless KILN_AGENTS_CACHE is 0, false,
# no or off.
CACHE = os.environ.get("KILN_AGENTS_CACHE", "1").strip().lower() not in ("0", "false", "no", "off")

# Part of every cache key. Bump it when what a cached kernel does changes in a way the
# rewritten step's text and the loop's source don't show (numba's options, how run passes
# the columns): tests/test_agents_class.py pins it to the rewrite's and the loop's output.
VERSION = "2"

_LOOP = """
def {name}({header}):
    for {row} in range({count}):
        {one}({call})
"""


def _names(code: types.CodeType) -> set[str]:
    """Every name a code object and the functions nested in it look up."""
    names = set(code.co_names)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names |= _names(const)
    return names


# Code a step may call: numba compiles functions, builtins and ufuncs as library code, or
# refuses them, so none of them is a value baked into the kernel. Classes too (np.float64).
_CODE = (types.FunctionType, types.BuiltinFunctionType, types.MethodType, np.ufunc, type)


def _simple(value) -> str | None:
    """``value`` as stable text if it is a plain constant, a tuple of them or an array."""
    if value is None or isinstance(value, (bool, int, float, complex, str)):
        return repr(value)
    if isinstance(value, np.generic):  # a numpy scalar, such as np.float32(0.5)
        return f"{type(value).__name__}:{value!r}"
    if isinstance(value, tuple):
        parts = [_simple(v) for v in value]
        return None if None in parts else f"({', '.join(map(str, parts))})"
    if isinstance(value, np.ndarray):
        return f"array{value.shape}{value.dtype}:{hashlib.sha1(value.tobytes()).hexdigest()}"
    return None


def _helper(helper: CPUDispatcher, seen: set) -> str | None:
    """A compiled helper's source, its file's size and time, and what it reads in turn."""
    if id(helper) in seen:  # a helper that calls itself, or one already pinned
        return "seen"
    seen.add(id(helper))
    function = helper.py_func
    try:  # made by exec, or in a notebook cell: no file to pin
        path = inspect.getsourcefile(function)
        if path is None:
            return None
        source = inspect.getsource(function)
        stat = os.stat(path)
    except (OSError, TypeError):
        return None
    inner = _scope(function.__globals__, _names(function.__code__), seen)
    if inner is None:
        return None
    return f"{source}{path}:{stat.st_size}:{stat.st_mtime_ns}\n{inner}"


def _pin(value, names: frozenset, seen: set) -> str | None:
    """``value`` as text for the cache key; "" for code, None if it can't be pinned."""
    if isinstance(value, CPUDispatcher):
        return _helper(value, seen)
    if isinstance(value, types.ModuleType):  # module.CONSTANT, module.helper, pkg.mod.X
        key = (id(value), names)
        if key in seen:
            return ""
        seen.add(key)
        inner = _scope(vars(value), names, seen)
        return None if inner is None else f"[{inner}]"
    if isinstance(value, _CODE):
        return ""
    return _simple(value)


def _scope(space: dict, names: set | frozenset, seen: set) -> str | None:
    """Every name of ``names`` found in ``space``, pinned; None if one can't be."""
    names = frozenset(names)
    parts = []
    for name in sorted(names):
        if name not in space:
            continue  # a builtin, or an attribute's name that isn't here
        text = _pin(space[name], names, seen)
        if text is None:
            return None
        if text:
            parts.append(f"{name}={text}")
    return "\n".join(parts)


def fingerprint(step: Step) -> str | None:
    """What the step reads from outside, as text: None if something can't be pinned down.

    numba compiles a global's value into the kernel, and its cache only notices when the
    step's own file changes; a constant set at start-up, imported from another module, or
    a helper edited in another file would otherwise load a stale kernel. So the walk
    follows every name the step looks up: into modules (``cfg.world.SIZE``), and into an
    ``@njit`` helper's source, file and own globals, as far as they go.

    Args:
        step: The rewritten step.

    Returns:
        Every value the step reads, as text; None if one of them is anything but a
        plain value, a tuple, an array, a numpy scalar, code or a module.
    """
    return _scope(step.one.__globals__, _names(step.one.__code__), set())


def loop_source(step: Step, name: str) -> str:
    """The source of the loop that calls the step for every agent, as function ``name``."""
    # The loop names the step's parameters its own way, so a parameter named like a name
    # the loop uses (range, or one of Kiln's) can't hide it.
    passed = [
        *(column(f) for f in step.fields),
        *(f"_kiln_arg_{k}" for k in range(len(step.params))),
    ]
    return _LOOP.format(
        name=name,
        header=", ".join([COUNT, *passed]),
        row=ROW,
        count=COUNT,
        one=ONE,
        call=", ".join([ROW, *passed]),
    )


def build(step: Step) -> Callable:
    """The loop over the agents, compiled, and cached on disk when what it reads is pinned.

    In debug mode the loop and the step stay plain Python. The step's globals are pinned
    only while the cache is on.

    Args:
        step: The rewritten step.

    Returns:
        The kernel, called as ``kernel(n, *columns, *args)``.
    """
    one = step.one
    if step.debug:
        name, pinned = "_kiln_rows", ""
    else:
        pinned = fingerprint(step) if CACHE else None
        # The name is the cache key numba can't see: the version, the loop, the rewritten
        # step, what the step reads from outside, and the module's name. numba rebuilds a
        # cached kernel by importing the module it was saved from, so a file run as a
        # script (__main__) and imported (by its name) each keep their own.
        key = [VERSION, loop_source(step, ""), step.rewritten, pinned or "", one.__module__]
        digest = hashlib.sha1("\n".join(key).encode()).hexdigest()[:12]
        name = f"_kiln_rows_{step.owner}_{digest}"
    source = loop_source(step, name)
    # numba's cache ties a function to a source file and line, and reads the code there
    # when it saves: give the loop the user's file, every line at the step's ``def``.
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.stmt, ast.expr, ast.arg)):
            node.lineno = node.end_lineno = step.first
    # The step reaches the loop as a global, not a closure: numba's cache key hashes a
    # closure's contents, which for a compiled function differ in every process. It is
    # inlined, so it needs no cache of its own.
    inner = one if step.debug else numba.njit(one, inline="always")
    namespace = {"__name__": one.__module__, ONE: inner}
    exec(compile(tree, step.path, "exec"), namespace)
    loop = namespace[name]
    if step.debug:
        return loop
    # A module loaded from its path without being registered in sys.modules can't be
    # imported again, so numba could save its kernel but never load it.
    step.cached = CACHE and pinned is not None and inspect.getmodule(one) is not None
    return numba.njit(cache=step.cached)(loop)
