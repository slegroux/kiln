"""Compiles an agent class's rewritten step: the loop over the agents, and numba's cache.

The first run of a class builds a loop over the agents that runs the rewritten step's own
lines, where they mean the same there (``spliceable``), or else calls the step, which numba
inlines into it; a tree's loop runs the tick's lines itself, with the leaves inlined into
it. The loop runs on one core, or on all of them (numba's ``prange``) for a large
population; each is compiled the first time it is needed, and cached under a key of its
own. Compiling takes about a second to a few seconds (longer for a large tree), so numba
keeps the result on disk, next to the sketch (``__pycache__``), and the next run of the
sketch loads it. ``KILN_AGENTS_CACHE=0`` turns that off.

numba's cache knows only the file a function is in, so the loop's name carries what else
the kernel depends on: the rewritten step, the values of the globals it reads, and the
source of the steering functions, random draws and field reads it calls (``_one``,
``_rng``, ``_cell``). A global that can't be pinned down that way turns the cache off for
that class.

This module imports numba, as do ``_one`` (which it imports) and ``_advect`` (which
``Field.step`` imports at its first step with a flow); none of them is imported before it
is needed, so ``import kiln.agents`` stays numba-free. This one is imported at the first
run.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
import inspect
import operator
import os
import random
import types
import warnings
from collections.abc import Callable
from typing import cast

import numba
import numpy as np
from numba.core.caching import CompileResultCacheImpl
from numba.core.errors import NumbaIRAssumptionWarning, TypingError
from numba.core.registry import CPUDispatcher
from numba.extending import overload

from kiln.agents import _aliases, _cell, _checks, _one, _rng, _tree
from kiln.agents._rewrite import (
    BITS,
    COUNT,
    DONE,
    DRAW,
    FLOATS,
    GOTS,
    KEEP,
    KEY,
    LISTS,
    ONE,
    REACH,
    REACHED,
    ROW,
    STATUS,
    TEST,
    WROTE,
    Step,
    age,
    call,
    cell,
    column,
    draw_cell,
    old,
)

# Whether compiled agent steps are kept on disk: on unless KILN_AGENTS_CACHE is 0, false,
# no or off.
CACHE = os.environ.get("KILN_AGENTS_CACHE", "1").strip().lower() not in ("0", "false", "no", "off")

# Part of every cache key. Bump it when what a cached kernel does changes in a way the
# rewritten step's text and the loop's source don't show (numba's options, how run passes
# the columns): tests/test_agents_class.py pins it to the rewrite's and the loop's output.
VERSION = "17"  # 17: a step's takes from several fields share one cut (_kiln_got_<k>)

# The steering functions and the random draws for one agent, and the reads of a field's
# grid, are inlined into the steps that call them, and numba doesn't see them change: their
# source is part of those steps' fingerprints.
_ONE = hashlib.sha1(inspect.getsource(_one).encode()).hexdigest()
_RNG = hashlib.sha1(inspect.getsource(_rng).encode()).hexdigest()
# _aliases' with _cell's: a step built under another alias search may have lost stores
_CELL = hashlib.sha1((inspect.getsource(_cell) + inspect.getsource(_aliases)).encode()).hexdigest()

PRANGE = "_kiln_prange"  # numba's prange, in the loop on all cores
# On all cores numba drops an error raised in a thread (an index out of range): the rest of
# that thread's agents are skipped, silently. So each agent marks itself: STARTED as its
# step begins, FINISHED once it ends; on one core too, so the replay that finds an error's
# line runs the failing agent only, not the ones the run had stepped already. numba also
# hoists a read it sees as the same for every agent, such as arr[20] of an array passed to
# run, out of the loop and out of the ``if`` that guards it, so that it runs before any
# agent: where it is out of range, no agent starts at all, though the step is correct
# (``Agent.run`` then runs it on one core). In between, a step marks the agent WROTE
# (``_rewrite.WROTE``, 3 and up) as it stores into a field or an array passed to run.
STARTED, FINISHED = 1, 2

_LOOP = """
def {name}({header}):
    for {row} in {loop}({count}):
{start}{body}{done}
"""


def _kind(ty) -> str:
    """What a value of numba type ``ty`` is, in a message's words (``_tree.kind_of``)."""
    if isinstance(ty, numba.types.Boolean):
        return "True or False"
    if isinstance(ty, numba.types.IntEnumMember) and ty.instance_class is _tree.Status:
        return "a status"
    if isinstance(ty, numba.types.Number):
        return "a number"
    if isinstance(ty, (numba.types.NoneType, numba.types.Optional, numba.types.Omitted)):
        return "None"
    return f"a {ty}"


@overload(_tree.status, inline="always")
def _status(value):
    """A leaf's return, compiled: only a member of ``agents.Status`` is a status."""
    if isinstance(value, numba.types.IntEnumMember) and value.instance_class is _tree.Status:
        return lambda value: np.int64(value)
    raise TypingError(_checks.MARK + _tree.leaf_says(_kind(value)))


@overload(_tree.test, inline="always")
def _test(value):
    """A condition's return, compiled: a bool, as 1 or 0."""
    if isinstance(value, numba.types.Boolean):
        return lambda value: np.int64(1) if value else np.int64(0)
    raise TypingError(_checks.MARK + _tree.condition_says(_kind(value)))


# The checks of a leaf's and a condition's return are inlined into a tree's leaves, and
# numba doesn't see them change either: their source is part of a tree's fingerprint.
# (Called, they compiled faster, and made example 16's run 5% slower.)
_RETURNS = hashlib.sha1(
    (inspect.getsource(_status) + inspect.getsource(_test) + inspect.getsource(_kind)).encode()
).hexdigest()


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
        Every value the step reads, as text, and the source of the steering functions and
        the draws if it calls them; None if a value is anything but a plain value, a
        tuple, an array, a numpy scalar, code or a module.
    """
    if step.parts:  # a tree: what each of its leaves reads
        texts = [_scope(p.one.__globals__, _names(p.one.__code__), set()) for p in step.parts]
        named = zip(step.parts, texts, strict=True)
        text = (
            None if None in texts else "\n".join(f"[{p.one.__qualname__}]\n{t}" for p, t in named)
        )
    else:
        text = _scope(step.one.__globals__, _names(step.one.__code__), set())
    if text is not None and step.role == "tree":  # how a compiled leaf's return is checked
        text = f"{text}\n_returns={_RETURNS}"
    if text is None or not (step.steers or step.draws):
        return text
    return f"{text}\n_one={_ONE}\n_rng={_RNG}\n_cell={_CELL}"


def _parallel(space: dict, names: frozenset, seen: set) -> bool:
    for name in names:
        value = space.get(name)
        module = isinstance(value, types.ModuleType)
        # A module is walked once per set of names, as _pin does: the step may read cfg.K
        # while a helper reads cfg.par, and the order the walk meets them in is a hash's.
        key = (id(value), names) if module else id(value)
        if key in seen:
            continue
        seen.add(key)
        if isinstance(value, CPUDispatcher):
            if _parallel_helper(value, seen):
                return True
        elif module and _parallel(vars(value), names, seen):
            return True
    return False


def _parallel_helper(helper: CPUDispatcher, seen: set) -> bool:
    if helper.targetoptions.get("parallel"):
        return True
    inner = helper.py_func
    return _parallel(inner.__globals__, frozenset(_names(inner.__code__)), seen)


def passes_parallel(args: tuple) -> bool:
    """Whether ``args`` hold an ``@numba.njit`` function that is, or reaches, a parallel one."""
    return any(isinstance(a, CPUDispatcher) and _parallel_helper(a, set()) for a in args)


def calls_parallel(step: Step) -> bool:
    """Whether the step reaches an ``@numba.njit(parallel=True)`` function, however deep.

    numba's threads on macOS (the workqueue layer) abort the process when a parallel
    kernel starts another, or when two Python threads run parallel kernels at once.
    """
    if step.parts:
        return any(calls_parallel(part) for part in step.parts)
    if step.rest is not None and calls_parallel(step.rest):
        return True
    return _parallel(step.one.__globals__, frozenset(_names(step.one.__code__)), set())


# Python's and numpy's own generators: compiled, a step draws from numba's copy of them, so
# its replay as plain Python draws other numbers. self.random() (_rng) draws the same in both.
_GENERATORS = (random.Random, np.random.RandomState, np.random.Generator, np.random.BitGenerator)


def _generator(value, names: frozenset) -> bool:
    """Whether ``value``, looked up with ``names``, is one of those generators or draws from one."""
    if isinstance(value, types.ModuleType):
        name = value.__name__
        return (
            name == "random"
            or name.startswith("numpy.random")
            or (name == "numpy" and "random" in names)
        )
    module = getattr(value, "__module__", None) or ""
    owner = getattr(value, "__self__", None)  # random.random, np.random.normal: bound methods
    return (
        isinstance(value, _GENERATORS)
        or isinstance(owner, _GENERATORS)
        or module == "random"
        or module.startswith("numpy.random")
    )


# numpy's functions that read an array passed whole in C, with no hook a ``_Watched`` sees:
# not dispatched through __array_function__, and making a plain array of a subclass.
_OPAQUE = frozenset(
    map(id, (np.asarray, np.array, np.ascontiguousarray, np.asfortranarray, np.frombuffer))
)


def _opaque(value, names: frozenset) -> bool:
    return id(value) in _OPAQUE


def _reaches(space: dict, names: frozenset, seen: set, hit: Callable) -> bool:
    """Whether code looking up ``names`` in ``space``, or code it calls, reaches a ``hit``."""
    for name in names:
        value = space.get(name)
        module = isinstance(value, types.ModuleType)
        key = (id(value), names) if module else id(value)  # as _parallel walks them
        if value is None or key in seen:
            continue
        seen.add(key)
        if hit(value, names):
            return True
        inner = value.py_func if isinstance(value, CPUDispatcher) else value
        if isinstance(inner, types.FunctionType):
            if _reaches(inner.__globals__, frozenset(_names(inner.__code__)), seen, hit):
                return True
        elif module and _reaches(vars(value), names, seen, hit):
            return True
    return False


def _step_reaches(step: Step, hit: Callable) -> bool:
    if step.parts:
        return any(_step_reaches(part, hit) for part in step.parts)
    return _reaches(step.one.__globals__, frozenset(_names(step.one.__code__)), set(), hit)


def draws_globally(step: Step) -> bool:
    """Whether the step, or a function it calls, draws from Python's or numpy's generators.

    Its replay can't be trusted to take the branches the run took (``replay``).
    """
    return _step_reaches(step, _generator)


def reads_opaquely(step: Step) -> bool:
    """Whether the step, or a function it calls, may read an array whole where no
    ``_Watched`` hook sees it (``np.asarray``, ``np.array``: ``_OPAQUE``)."""
    return _step_reaches(step, _opaque)


def _passed(step: Step) -> list:
    """The loop's parameters after the count: what the step reads, then run's arguments.

    The loop names the step's own parameters its own way, so a parameter named like a name
    the loop uses (range, or one of Kiln's) can't hide it.
    """
    return [
        *(column(f) for f in step.fields),
        *(old(f) for f in step.olds),
        *(age(f) for f in step.ages),
        *(LISTS if step.neighbours else ()),
        *((REACH,) if step.reach else ()),
        *((KEY, DRAW) if step.drawn is not None else ()),
        *step.extras,
        *(f"_kiln_arg_{k}" for k in range(len(step.params))),
    ]


def loop_source(step: Step, name: str, cores: bool = False) -> str:
    """The source of the loop that runs the step for every agent, as function ``name``.

    It calls the step for each agent; compiled, a tree's loop runs the tick's lines itself,
    which numba would otherwise copy into the loop whole, a copy that grows as the tree's
    size times its number of variables. On all cores the loop is numba's ``prange``.
    Compiled, it takes ``done`` after the count, and marks each agent started, then done
    (``STARTED``, ``FINISHED``). A step whose lines keep their meaning in the loop runs them there
    instead (``spliced``).
    """
    passed = _passed(step)
    if step.tail:
        return _rest_source(step, name, cores, passed)
    if step.parts and not step.debug:
        body = "\n".join(f"    {line}" for line in step.tick)
    else:  # the step's own last parameter's name, for a call of more than 30 arguments
        marks = [DONE] if step.stored else []  # the step takes them first, after the row
        body = f"        {call(ONE, [ROW, *marks, *passed], (step.passed or [ROW])[-1])}"
    return _LOOP.format(
        name=name,
        header=", ".join([COUNT, *([] if step.debug else [DONE]), *passed]),
        row=ROW,
        loop=PRANGE if cores else "range",
        count=COUNT,
        start="" if step.debug else f"        {DONE}[{ROW}] = {STARTED}\n",
        body=body,
        done="" if step.debug else f"\n        {DONE}[{ROW}] = {FINISHED}",
    )


_REST = """
def {name}({header}):
    for {row} in {loop}({count}):
        if {reached}[{row}]:
{start}{body}{done}
"""


def _rest_source(step: Step, name: str, cores: bool, passed: list) -> str:
    """The loop of a step's second half (``Step.rest``): for every agent that reached the
    takes, the rest of its step, given its grants and its carried locals.

    Compiled, the locals are read back from the store as ``loads`` says, and the agents
    that didn't reach the take are marked ``FINISHED`` before the loop; in debug mode the
    store is a list of each agent's tuple of them.
    """
    gots = [f"{GOTS}_{t}" for t in range(len(step.tail) - len(step.carried))]  # one per take
    grants = [f"{g}[{ROW}]" for g in gots]
    if step.debug:
        stores = [REACHED, *gots, KEEP]
        given = ", ".join([ROW, *passed, *grants, f"*{KEEP}[{ROW}]"])
        body = f"            {ONE}({given})"
    else:
        stores = [REACHED, *gots, BITS, FLOATS]
        marks = [DONE] if step.stored else []
        args = [ROW, *marks, *passed, *grants, *step.loads]
        body = f"            {call(ONE, args, step.passed[-1])}"
    return _REST.format(
        name=name,
        header=", ".join([COUNT, *([] if step.debug else [DONE]), *passed, *stores]),
        row=ROW,
        loop=PRANGE if cores else "range",
        count=COUNT,
        reached=REACHED,
        start="" if step.debug else f"            {DONE}[{ROW}] = {STARTED}\n",
        body=body,
        done="" if step.debug else f"\n            {DONE}[{ROW}] = {FINISHED}",
    )


def _kinds(code: int) -> tuple[int, list[str]]:
    """What ``_one.keep`` says of a carried local: its tuple's length (0 for a number), and
    each number's type."""
    count = code & 15
    return count, [_one.KINDS[((code >> (4 + 4 * e)) & 15) - 1] for e in range(max(count, 1))]


def loads(codes: tuple[int, ...]) -> tuple[str, ...]:
    """How a second half's loop reads each carried local back from the store, as source,
    from the kinds ``_one.keep`` wrote: the same type the first half's local had."""
    out = []
    for j, code in enumerate(codes):
        count, kinds = _kinds(code)
        parts = []
        for e, kind in enumerate(kinds):
            at = f"{_one.SLOTS * j + 1 + e}, {ROW}"
            if kind == "float64":
                parts.append(f"{FLOATS}[{at}]")
            elif kind == "float32":
                parts.append(f"_kiln_np.float32({FLOATS}[{at}])")
            elif kind == "bool":
                parts.append(f"{BITS}[{at}] != 0")
            else:
                parts.append(f"_kiln_np.{kind}({BITS}[{at}])")
        out.append(parts[0] if count == 0 else f"({', '.join(parts)},)")
    return tuple(out)


def unload(codes: tuple[int, ...], bits: np.ndarray, row: int) -> tuple:
    """An agent's carried locals, read back from the store as plain Python values, for the
    replay that finds an error's line in a second half."""
    floats = bits.view(np.float64)
    out = []
    for j, code in enumerate(codes):
        count, kinds = _kinds(code)
        parts = []
        for e, kind in enumerate(kinds):
            at = (_one.SLOTS * j + 1 + e, row)
            if kind.startswith("float"):
                parts.append(np.dtype(kind).type(floats[at]).item())
            elif kind == "bool":
                parts.append(bool(bits[at] != 0))
            else:
                parts.append(np.array(bits[at]).astype(kind).item())
        out.append(parts[0] if count == 0 else tuple(parts))
    return tuple(out)


# A statement or expression whose meaning a step's lines would lose in the loop: a return
# would end every agent's step, the others bind names in ways the check below doesn't
# follow, or run code it doesn't look into.
_UNSPLICED = (
    ast.Return,
    ast.Delete,
    ast.Global,
    ast.Nonlocal,
    ast.Import,
    ast.ImportFrom,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
    ast.Try,
    ast.With,
    ast.AsyncWith,
    ast.AsyncFor,
    ast.Match,
    ast.NamedExpr,
    ast.Yield,
    ast.YieldFrom,
    ast.Await,
    *((ast.TryStar,) if hasattr(ast, "TryStar") else ()),
)


class _UnsetError(Exception):
    """A local the step may read before it is assigned."""


# The functions below take plain ``list``s and ``set``s: beartype (KILN_TYPECHECK=1) checks
# one item of a ``list[str]`` picked with Python's ``random``, which ``run`` must leave as
# the sketch set it (``_rewrite.call``).


def _stored(target: ast.expr) -> set:
    """The names an assignment's target binds: ``x``, ``x, y``, ``[x, *rest]``."""
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*map(_stored, target.elts))
    if isinstance(target, ast.Starred):
        return _stored(target.value)
    return set()  # a[i], a.b: reads, which _read follows


def _locals_of(body) -> set:
    """Every name the step's lines store, comprehensions' variables included."""
    return {
        n.id
        for s in body
        for n in ast.walk(s)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }


def _read(node: ast.AST, assigned: frozenset, local: frozenset, inner: frozenset = frozenset()):
    """Raises ``_UnsetError`` if ``node`` reads a local not in ``assigned``.

    A comprehension's own variables (``inner``) are its own, as in Python.
    """
    if isinstance(node, ast.Name):
        unset = node.id in local and node.id not in assigned and node.id not in inner
        if isinstance(node.ctx, ast.Load) and unset:
            raise _UnsetError(node.id)
        return
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
        bound = set(inner)
        for loop in node.generators:
            _read(loop.iter, assigned, local, frozenset(bound))
            bound |= _stored(loop.target)
            for test in loop.ifs:
                _read(test, assigned, local, frozenset(bound))
        parts = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
        for part in parts:
            _read(part, assigned, local, frozenset(bound))
        return
    for child in ast.iter_child_nodes(node):
        _read(child, assigned, local, inner)


def _after(body: list, assigned: frozenset | None, local: frozenset) -> frozenset | None:
    """The locals assigned on every path through ``body``; None if no path runs past it.

    Raises:
        _UnsetError: If a line may read a local before it is assigned, or is one the loop can't
            keep (``_UNSPLICED``).
    """
    for node in body:
        if assigned is None:  # after a break, a continue or a raise: never reached
            return None
        if isinstance(node, ast.Assign):
            _read(node.value, assigned, local)
            for target in node.targets:
                _read(target, assigned, local)
            assigned |= set().union(*map(_stored, node.targets))
        elif isinstance(node, ast.AugAssign):  # x += 1 reads x first
            _read(node.value, assigned, local)
            target = node.target
            _read(ast.Name(target.id, ast.Load()) if isinstance(target, ast.Name) else target,
                  assigned, local)  # fmt: skip
            assigned |= _stored(target)
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:
                _read(node.value, assigned, local)
                assigned |= _stored(node.target)
            _read(node.target, assigned, local)
        elif isinstance(node, (ast.Expr, ast.Assert)):
            _read(node, assigned, local)
        elif isinstance(node, ast.Raise):
            _read(node, assigned, local)
            return None
        elif isinstance(node, (ast.Break, ast.Continue)):
            return None
        elif isinstance(node, ast.If):
            _read(node.test, assigned, local)
            one, other = _after(node.body, assigned, local), _after(node.orelse, assigned, local)
            assigned = other if one is None else one if other is None else one & other
        elif isinstance(node, (ast.For, ast.While)):
            # The body may run no time at all, and runs first with only what was assigned
            # before it; past the loop, only that is sure.
            if isinstance(node, ast.For):
                _read(node.iter, assigned, local)
                _read(node.target, assigned, local)  # for a[i] in ...: reads a and i
                _after(node.body, assigned | _stored(node.target), local)
            else:
                _read(node.test, assigned, local)
                _after(node.body, assigned, local)
            _after(node.orelse, assigned, local)
        elif not isinstance(node, ast.Pass):
            raise _UnsetError(type(node).__name__)
    return assigned


def spliceable(step: Step) -> bool:
    """Whether the step's lines mean the same written into the loop as called from it.

    Called, the step's locals are new for each agent; written into the loop, they are the
    loop's, and an agent would read one the last agent left. So its lines go into the loop
    only if every local is assigned before it is read on every path, which on all cores
    also keeps numba from taking one for a sum over the agents (a reduction); if it has
    no ``return``, which would end the loop; and if no name it uses is one of Kiln's
    (``_kiln_*``) or ``range``, which the loop uses.
    """
    if step.debug or step.parts or step.role != "step" or not step.body or step.tree is None:
        return False
    if step.tail:  # a second half takes its grant and carried locals as parameters
        return False
    written = [n for n in ast.walk(step.tree) if isinstance(n, (ast.Name, ast.arg))]
    names = {n.id if isinstance(n, ast.Name) else n.arg for n in written}
    if any(n.startswith("_kiln_") for n in names):
        return False
    if any(isinstance(n, _UNSPLICED) for s in step.body for n in ast.walk(s)):
        return False
    local = frozenset(_locals_of(step.body) | set(step.passed))
    if "range" in local or step.one.__globals__.get("range", range) is not range:
        return False
    try:
        _after(list(step.body), frozenset([ROW, *step.passed]), local)
    except _UnsetError:
        return False
    return True


_NEVER = "never"  # a local no path has set yet
_TIED = "tied"  # unset on some path, maybe one no agent takes (if near: after near = d < r)
_ENDS = (ast.Return, ast.Raise, ast.Assert)  # ends the paths where a local may be the one unset


def _binds(node: ast.AST) -> set:
    """The names ``node`` binds in the step itself: not a comprehension's or a nested function's."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, ast.Lambda):
        return set()
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
        return {n.target.id for n in ast.walk(node) if isinstance(n, ast.NamedExpr)}
    names = set()
    if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
        names.add(node.id)
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
        names |= {(a.asname or a.name).split(".")[0] for a in node.names}
    elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
        names.add(node.name)
    elif isinstance(node, ast.MatchMapping) and node.rest:
        names.add(node.rest)
    return names.union(*map(_binds, ast.iter_child_nodes(node)))


def _unset_read(node: ast.AST, unset: dict, depth: int, inner: frozenset = frozenset()) -> None:
    """Raises ``_UnsetError(name, line, if line)`` if ``node`` reads a local unset at ``depth``.

    Only what ``node`` reads on every path through it counts: not the right of ``and`` and
    ``or``, the branches of ``a if c else b``, or a comprehension past its first ``for``'s
    iterable, each of which may be what keeps the read from an unset local.
    """
    if isinstance(node, ast.Name):
        state = unset.get(node.id)
        if isinstance(node.ctx, ast.Load) and node.id not in inner and isinstance(state, tuple):
            if state[0] == depth:
                raise _UnsetError(node.id, node.lineno, state[1])
        return
    if isinstance(node, ast.BoolOp):
        _unset_read(node.values[0], unset, depth, inner)
    elif isinstance(node, ast.IfExp):
        _unset_read(node.test, unset, depth, inner)
    elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
        _unset_read(node.generators[0].iter, unset, depth, inner)
    elif isinstance(node, ast.NamedExpr):
        _unset_read(node.value, unset, depth, inner)
    elif not isinstance(node, ast.Lambda):
        for child in ast.iter_child_nodes(node):
            _unset_read(child, unset, depth, inner)


_UNKNOWN = object()  # what _fold gives for what it can't work out
# What _fold works out: numbers' arithmetic (no ** or <<, which can take forever), comparisons.
_ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}
_SCALARS = (bool, int, float, complex, str, type(None), np.generic)


def _scalar(value) -> bool:
    if isinstance(value, tuple):
        return all(map(_scalar, value))
    return isinstance(value, _SCALARS)


def _fold(node: ast.expr, glob: dict, local: frozenset):
    """The value of an expression of constants and the module's plain values; else _UNKNOWN.

    numba reads a module's values once and fixes them, so ``if WIND > 0:`` takes one branch
    for every agent. Only constants, the module's numbers, strings, None, numpy scalars and
    tuples of them (through modules too: ``cfg.MODE``), arithmetic on numbers, comparisons,
    ``not``, ``and``, ``or`` and ``a if c else b`` are worked out: nothing is called.
    """
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Name, ast.Attribute)):
        value = _module_value(node, glob, local)
        return value if value is not _UNKNOWN and _scalar(value) else _UNKNOWN
    if isinstance(node, ast.Tuple):
        parts = [_fold(e, glob, local) for e in node.elts]
        return _UNKNOWN if _UNKNOWN in parts else tuple(parts)
    if isinstance(node, ast.UnaryOp):
        value = _fold(node.operand, glob, local)
        if value is _UNKNOWN:
            return _UNKNOWN
        if isinstance(node.op, ast.Not):
            return not value
        if isinstance(value, (int, float, np.number)) and isinstance(node.op, ast.USub):
            return -value
        return value if isinstance(node.op, ast.UAdd) else _UNKNOWN
    if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
        left, right = _fold(node.left, glob, local), _fold(node.right, glob, local)
        numbers = (int, float, np.number)
        if isinstance(left, numbers) and isinstance(right, numbers):
            return _ARITHMETIC[type(node.op)](left, right)
        return _UNKNOWN
    if isinstance(node, ast.BoolOp):  # as Python does it: the first false (and) or true (or)
        for part in node.values:
            value = _fold(part, glob, local)
            if value is _UNKNOWN or bool(value) != isinstance(node.op, ast.And):
                return value
        return value
    if isinstance(node, ast.Compare):
        left = _fold(node.left, glob, local)
        for op, right_node in zip(node.ops, node.comparators, strict=True):
            right = _fold(right_node, glob, local)
            if left is _UNKNOWN or right is _UNKNOWN or type(op) not in _COMPARE:
                return _UNKNOWN
            if not _COMPARE[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        test = _fold(node.test, glob, local)
        if test is _UNKNOWN:
            return _UNKNOWN
        return _fold(node.body if test else node.orelse, glob, local)
    return _UNKNOWN


def _module_value(node: ast.expr, glob: dict, local: frozenset):
    """What a module global, or a module's attribute (``cfg.world.SIZE``), holds; or _UNKNOWN."""
    if isinstance(node, ast.Name):
        return glob[node.id] if node.id not in local and node.id in glob else _UNKNOWN
    if isinstance(node, ast.Attribute):
        module = _module_value(node.value, glob, local)
        if isinstance(module, types.ModuleType):
            return getattr(module, node.attr, _UNKNOWN)
    return _UNKNOWN


def _constant(test: ast.expr, glob: dict, local: frozenset) -> bool | None:
    """Whether a test is always true or always false (``WIND > 0``, ``not DEBUG``), or None."""
    try:
        value = _fold(test, glob, local)
        return None if value is _UNKNOWN else bool(value)
    except Exception:  # 1 / 0, a numpy comparison that has no truth value: not worked out
        return None


def _varying(fn: ast.FunctionDef, me: str) -> set:
    """The names whose value may differ from one agent to the next: the agent, and what is
    worked out from it (``d = self.pos[0] - 5``, ``for other in self.neighbours``), or set
    where it decides (``hungry = True`` inside ``if self.energy < 1.0:``).

    What the module and run's arguments hold is the same for every agent of a run.
    """
    names = {me}
    grown = True
    while grown:
        grown = False
        for node in ast.walk(fn):
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.NamedExpr)):
                sources = [node.value]
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            elif isinstance(node, ast.comprehension):
                sources, targets = [node.iter], [node.target]
            # What a branch or a loop's body sets is set for the agents its test lets in only.
            elif isinstance(node, (ast.If, ast.While, ast.For)):
                sources = [node.iter if isinstance(node, ast.For) else node.test]
                targets = _set_in([*node.body, *node.orelse])
                targets += [node.target] if isinstance(node, ast.For) else []
            elif isinstance(node, ast.IfExp):
                sources, targets = [node.test], _set_in([node.body, node.orelse])
            elif isinstance(node, ast.BoolOp):  # the right of and, or: (k := 1.0)
                sources, targets = node.values[:-1], _set_in(node.values[1:])
            else:
                continue
            read = {n.id for s in sources if s for n in ast.walk(s) if isinstance(n, ast.Name)}
            if not read & names:
                continue
            for target in targets:  # a[i] = self.x changes what a holds, for the next agent
                while isinstance(target, (ast.Subscript, ast.Attribute)):
                    target = target.value
                new = _stored(target) - names
                if new:
                    names |= new
                    grown = True
    return names


def _set_in(nodes: list) -> list:
    """The targets that ``nodes`` store into: ``x``, ``a[i]``, ``(k := ...)``."""
    kinds = (ast.Name, ast.Subscript, ast.Attribute)
    return [
        n
        for node in nodes
        for n in ast.walk(node)
        if isinstance(n, kinds) and isinstance(n.ctx, ast.Store)
    ]


def _merge(
    before: dict, branches: list, depth: int, line: int, decides: bool = True
) -> dict | None:
    """What is unset after an ``if`` at ``depth``, ``line``, from what its branches left.

    A local becomes one this if may leave unset only where its own test alone decides: one
    branch sets it, the other leaves it as no path before had it. Where another test is on
    the way (an ``elif``, an earlier ``if``, a branch that returns), the tests may be tied,
    as in ``if d < r: ... elif d >= r: ...``, and it is ``_TIED``; so is it where the test
    is the same for every agent (``decides`` False), and may always take the branch.
    """
    live = [b for b in branches if b is not None]
    if not live:
        return None
    ended = len(live) < len(branches)  # a branch that returns or raises: maybe where it was unset
    after = {}
    for name in set().union(*live):
        states = [b.get(name) for b in live]
        old = before.get(name)
        if all(s is None for s in states):
            continue  # set on every path
        if not ended and all(s == old for s in states):
            after[name] = old  # no branch sets it
        elif decides and not ended and old == _NEVER and all(s in (None, _NEVER) for s in states):
            after[name] = (depth, line)  # set on some of this if's paths only
        else:
            after[name] = _TIED
    return after


def _unset_after(
    body: list, unset: dict | None, depth: int, glob: dict, local: frozenset, varying: set
) -> dict | None:
    """What is unset after ``body``, at ``depth`` ``if``s deep; None if no path runs past it.

    ``unset`` holds each local that some path leaves unset: ``_NEVER``, ``(depth, line)`` of
    the ``if`` that set it on some of its paths only, or ``_TIED``.
    """
    for node in body:
        if unset is None:
            return None
        if isinstance(node, ast.AnnAssign) and node.value is None:
            continue  # k: float binds nothing
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr)):
            _unset_read(node, unset, depth)  # a target's a[i] reads a and i; x = ... reads no x
            target = getattr(node, "target", None)
            if isinstance(node, ast.AugAssign) and isinstance(target, ast.Name):  # x += 1 reads x
                _unset_read(ast.Name(target.id, ast.Load(), lineno=target.lineno), unset, depth)
            unset = {k: v for k, v in unset.items() if k not in _binds(node)}
        elif isinstance(node, ast.If):
            _unset_read(node.test, unset, depth)
            unset = {k: v for k, v in unset.items() if k not in _binds(node.test)}  # (k := ...)
            constant = _constant(node.test, glob, local)
            if constant is not None:  # only one branch runs, as if the if weren't there
                skipped = set().union(*map(_binds, node.orelse if constant else node.body))
                unset = _unset_after(
                    node.body if constant else node.orelse, unset, depth, glob, local, varying
                )
                if unset is not None:  # what only the skipped branch sets is never set
                    unset = {
                        k: (depth, node.lineno) if v == _NEVER and k in skipped else v
                        for k, v in unset.items()
                    }
            else:
                branches = [_unset_after(b, dict(unset), depth + 1, glob, local, varying)
                            for b in (node.body, node.orelse)]  # fmt: skip
                read = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
                unset = _merge(unset, branches, depth, node.lineno, bool(read & varying))
        elif isinstance(node, (ast.Return, ast.Raise)):
            for part in ast.iter_child_nodes(node):
                _unset_read(part, unset, depth)
            return None
        elif isinstance(node, (ast.Break, ast.Continue)):
            return None
        else:  # a loop, or a statement the walk doesn't follow: what it sets counts as set
            decides = None  # a loop's iterable or test
            if isinstance(node, ast.Assert):
                _unset_read(node.test, unset, depth)
            elif isinstance(node, ast.For):
                _unset_read(node.iter, unset, depth)
                decides = node.iter
            elif isinstance(node, ast.While):
                _unset_read(node.test, unset, depth)
                decides = node.test if _constant(node.test, glob, local) is None else None
            ends = any(isinstance(n, _ENDS) for n in ast.walk(node))
            bound = _binds(node)
            # A loop whose iterable or test reads the agent may run no time for some agents:
            # a local no path set before it, which only the loop sets, stays unset for them.
            read = {n.id for n in ast.walk(decides or ast.Pass()) if isinstance(n, ast.Name)}
            skipped = {k for k in bound if unset.get(k) == _NEVER} if read & varying else set()
            unset = {
                k: _TIED if ends and isinstance(v, tuple) else v
                for k, v in unset.items()
                if k not in bound
            }
            unset.update(dict.fromkeys(skipped, (depth, node.lineno)))
    return unset


def maybe_unset(step: Step) -> tuple[str, int, int] | None:
    """A local the step reads where an ``if`` before it may have left it unset.

    Plain Python stops at such a read with ``UnboundLocalError``; compiled, the agents'
    locals are the loop's, and the read takes what the last agent left. Only what the walk
    can show counts: a local that one branch of an ``if`` sets and the other doesn't, set on
    no path before it, read after it on every path, with no other ``if``, loop or condition
    in between that may be tied to the first (``if near: ...``, ``elif d >= r:``, an early
    ``return``), and the if's test must read the agent (``self``, what is worked out
    from it, or set where it decides, ``_varying``): a test of the module's values and
    run's arguments is the same for every agent, worked out where it can be (``WIND > 0``
    takes its branch, and a local only the other sets is never set), and otherwise may
    always take its branch. A loop may run any number of times: what it sets counts as set
    after it, unless its iterable or test reads the agent (``for j in range(self.n)``,
    ``for other in self.neighbours``), so that it may run no time for some agents, and
    a local no path set before it is first set inside it. So no step the walk of
    ``spliceable`` accepts is refused here.

    Returns:
        The local's name, the line that reads it and the line of the ``if`` or the loop;
        None if none.
    """
    fn = step.tree
    if fn is None:
        return None
    params = [a.arg for a in fn.args.args]
    local = frozenset(_locals_of(fn.body) | set(params))
    try:  # every local set before it is read on every path: nothing to look for
        _after(list(fn.body), frozenset(params), local)
        return None
    except _UnsetError:
        pass
    declared = [
        d.names for s in fn.body for d in ast.walk(s) if isinstance(d, ast.Global | ast.Nonlocal)
    ]
    names = set().union(*map(_binds, fn.body)) - set(params) - set().union(*declared)
    glob = step.one.__globals__
    varying = _varying(fn, params[0]) if params else set()
    try:
        unset = dict.fromkeys(names, _NEVER)
        _unset_after(list(fn.body), unset, 0, glob, local | names, varying)
    except _UnsetError as found:
        return cast(tuple[str, int, int], found.args)
    return None


def spliced(step: Step, name: str, cores: bool = False) -> ast.Module:
    """The loop that runs the step's own lines for every agent, as function ``name``.

    The lines keep the file's line numbers, so numba names the user's line as it does for
    the step called; what Kiln adds is on the ``def``'s line. Run's arguments are bound to
    the step's names before the loop, or for each agent where the step assigns one. Called,
    the step took each column as a new reference for every agent, a reference count numba
    can't remove once the bounds checks split it: a step of 60 fields ran 2.5 times slower
    than the same lines in a loop. Only for a step that is ``spliceable``.
    """
    stored = _locals_of(step.body)
    bind = [f"{p} = _kiln_arg_{k}" for k, p in enumerate(step.params)]
    before = "".join(
        f"    {b}\n" for b, p in zip(bind, step.params, strict=True) if p not in stored
    )
    each = "".join(f"        {b}\n" for b, p in zip(bind, step.params, strict=True) if p in stored)
    source = (
        f"def _kiln_rows({', '.join([COUNT, DONE, *_passed(step)])}):\n"
        f"{before}"
        f"    for {ROW} in {PRANGE if cores else 'range'}({COUNT}):\n"
        f"        {DONE}[{ROW}] = {STARTED}\n"
        f"{each}        pass\n"
        f"        {DONE}[{ROW}] = {FINISHED}\n"
    )
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.stmt, ast.expr, ast.arg)):
            node.lineno = node.end_lineno = step.first
    function = tree.body[0]
    assert isinstance(function, ast.FunctionDef)
    function.name = name
    loop = next(n for n in function.body if isinstance(n, ast.For))
    at = next(k for k, n in enumerate(loop.body) if isinstance(n, ast.Pass))
    loop.body[at : at + 1] = copy.deepcopy(list(step.body))
    return tree


def _frozen(value, names: frozenset, seen: dict):
    """``value`` as it is now: an array copied, a module copied with what it holds of ``names``."""
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, tuple):
        return tuple(_frozen(v, names, seen) for v in value)
    if not isinstance(value, types.ModuleType):
        return value
    if id(value) in seen:  # a module reached twice, or one that imports itself
        return seen[id(value)]
    seen[id(value)] = value
    space = vars(value)
    held = {n: _frozen(space[n], names, seen) for n in names if n in space}
    # Code the step calls is the same object either way; only a module holding a value
    # (cfg.K, np.pi) or an array is copied, so np.sqrt still reaches numba as numpy's.
    if all(held[n] is space[n] and isinstance(space[n], (*_CODE, CPUDispatcher)) for n in held):
        return value
    copied = types.ModuleType(value.__name__, value.__doc__)
    vars(copied).update(space)
    vars(copied).update(held)
    seen[id(value)] = copied
    return copied


def freeze(step: Step) -> None:
    """Gives the step its module's globals as they are at its first run, and keeps them.

    numba reads a global's value when it compiles, and each kernel compiles when it is
    first needed: the one-core kernel and the all-cores one (once a run costs enough),
    and again for arguments of a new type, then saved under the key ``pin`` took at the
    first run. So every value the step reads is copied here: its globals, the arrays among
    them, and a module it reads an attribute of (``cfg.K``, ``TABLE``, ``cfg.world.SIZE``),
    so that a change made later, in place or to a module's attribute, reaches no kernel
    and every kernel bakes what the cache key says. A compiled helper's own globals are
    read when the helper compiles, once for both kernels. A tree's leaves each get their
    copy, and the tick is given them. The copy is taken from ``step.live``, so a step armed
    again (``thaw``) freezes the globals as they are then, not an earlier copy.
    """
    if step.parts:
        for part in step.parts:
            freeze(part)
        _tree.link(step)
        return
    if step.rest is not None:  # a step that takes: its second half reads the same module
        freeze(step.rest)
    one = step.live = step.live or step.one
    space, names, seen = dict(one.__globals__), frozenset(_names(one.__code__)), {}
    space.update((n, _frozen(space[n], names, seen)) for n in names if n in space)
    step.one = types.FunctionType(one.__code__, space, one.__name__, None, one.__closure__)


def _dispatchers(space: dict, names: frozenset, seen: set, found: list) -> None:
    """The ``@numba.njit`` helpers ``names`` reach in ``space``, however deep, callees first."""
    for name in sorted(names):
        value = space.get(name)
        if isinstance(value, CPUDispatcher) and id(value) not in seen:
            seen.add(id(value))
            inner = value.py_func
            _dispatchers(inner.__globals__, frozenset(_names(inner.__code__)), seen, found)
            found.append(value)
        elif isinstance(value, types.ModuleType) and (id(value), names) not in seen:
            seen.add((id(value), names))  # as _pin walks a module: once per set of names
            _dispatchers(vars(value), names, seen, found)


def recompile_helpers(step: Step, changed: bool) -> None:
    """Compiles again the step's ``@njit`` helpers whose globals changed since they compiled.

    numba bakes a helper's globals when it compiles the helper, once, and a kernel built
    around it bakes the helper as it is: a step armed again (``agent.rearm``) whose helper
    reads a module global that changed would otherwise run, and save to the cache under
    the new value's key, the value the helper compiled with. What each helper read is kept
    on it (``_helper``'s text); a helper that still reads the same is left as it is. With
    ``changed`` False, only what they read is noted (the first run of the step).
    """
    found: list = []
    seen: set = set()
    for part in step.parts or (step, *((step.rest,) if step.rest else ())):
        _dispatchers(part.one.__globals__, frozenset(_names(part.one.__code__)), seen, found)
    for helper in found:
        text = _helper(helper, set())
        stale = text is None or text != getattr(helper, "_kiln_read", None)
        if changed and stale and helper.overloads:
            helper.recompile()
        helper._kiln_read = text


def thaw(step: Step) -> None:
    """Gives the step its module's live globals back, as before its first ``freeze``.

    For a step armed again (``agent.rearm``): its checks and ``calls_parallel`` then read
    the module as it is now, and ``freeze`` copies it anew.
    """
    for part in step.parts or (step, *((step.rest,) if step.rest else ())):
        if part.live is not None:
            part.one = part.live


def arm(step: Step) -> None:
    """Fills the step's closure with the steering functions and draws it calls, for one agent.

    With ``debug=True``, and in the replay that finds an error's line, the step calls them
    as plain Python; compiled, it calls their twins, which numba inlines into it
    (``_twinned``). A tree's leaves are filled each, and their returns' checks too.
    """
    if step.parts:
        for part in step.parts:
            arm(part)
        return
    if step.rest is not None:  # the halves of a step that takes share their closure
        arm(step.rest)
    cells = dict(zip(step.one.__code__.co_freevars, step.one.__closure__ or (), strict=True))
    for name in step.steers:  # a half has the cells it calls
        if cell(name) in cells:
            cells[cell(name)].cell_contents = getattr(_one, name)
    for name in step.draws:
        if draw_cell(name) in cells:
            cells[draw_cell(name)].cell_contents = getattr(_rng, name)
    for name, check in ((STATUS, _tree.status), (TEST, _tree.test)):
        if name in cells:
            cells[name].cell_contents = check


def quiet(step: Step, kernel: Callable) -> contextlib.AbstractContextManager:
    """Silences numba's own check while a step that steers compiles.

    Inlining a steering function's branches more than once into a step leaves numba's
    scope without some of the variables it made, and its SSA pass then warns, asking for
    a bug report (``NumbaIRAssumptionWarning``), about code it compiles correctly; that
    says nothing the sketch's author can act on. Other warnings, and later runs, are left
    alone. Any run may compile, for arguments of new types (an int, then a float), and a
    run that doesn't costs about a microsecond more. ``catch_warnings`` is process-wide, so
    a thread compiling another step at the same time could lose this one warning too.
    """
    if not step.steers or step.debug:
        return contextlib.nullcontext()
    return _silenced()


@contextlib.contextmanager
def _silenced():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumbaIRAssumptionWarning)
        yield


def _copy(value):
    if isinstance(value, tuple):
        return tuple(_copy(v) for v in value)
    return value.copy() if isinstance(value, np.ndarray) else value


# The ndarray members that read every cell, or hand out its memory, past __getitem__ and
# numpy's function and ufunc hooks: the replay logs each as a read of the whole array.
_WHOLE = frozenset(
    ("flat", "item", "tolist", "tobytes", "nonzero", "searchsorted", "sort", "partition")
    + ("data", "ctypes", "view", "base", "__array__")
)


class _Watched(np.ndarray):
    """A copy that the replay of an agent the run marked ``WROTE`` reads through.

    A read of a cell the replay hasn't written itself is put in ``log``: the run may have
    written that cell before its error, and the replay would then not read what the run
    read. ``x[i] += 1`` reads, then writes. A numpy function or ufunc given the array, a
    member in ``_WHOLE`` (``x.item(i)``, ``x.sort()``), the array as another's index
    (``y[x]``, ``y`` watched too), or an array made from it by a method (``x.T``,
    ``x.copy()``) reads every cell. An array made from it is a ``_Watched`` with ``mine``
    None, read freely, as is what a read returns: a plain array or a scalar. An array the
    run didn't write is watched too (``mine`` all True), only so that its index is seen.
    numpy's own C code reading the buffer isn't seen: ``y[x]`` with ``y`` an array of the
    step's own, or the array passed whole to an ``@njit`` function.
    """

    mine: np.ndarray | None  # the cells the replay wrote; None for an array made from one
    log: list

    def __array_finalize__(self, obj):
        self.mine, self.log = None, getattr(obj, "log", [])
        if isinstance(obj, _Watched):
            _plain(obj)

    def __getattribute__(self, name):
        if name in _WHOLE:
            _plain(self)
        return super().__getattribute__(name)

    def __getitem__(self, index):
        index = _plain(index)  # an array as an index: read whole
        got = np.ndarray.view(self, np.ndarray)[index]
        if self.mine is not None and not self.mine[index].all():
            self.log.append(index)
        return got

    def __setitem__(self, index, value):
        index = _plain(index)
        np.ndarray.view(self, np.ndarray)[index] = _plain(value)
        if self.mine is not None:
            self.mine[index] = True

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        mine = {k: _plain(v) for k, v in kwargs.items()}  # out=, read as a whole too
        return getattr(ufunc, method)(*_plain(inputs), **mine)

    def __array_function__(self, func, types, args, kwargs):
        return func(*_plain(args), **{k: _plain(v) for k, v in kwargs.items()})


def _plain(value):
    """``value`` with every ``_Watched`` array in it plain, each logged as read whole.

    An array made from a watched one (``mine`` None) isn't logged: making it was.
    """
    if isinstance(value, _Watched):
        if value.mine is not None and not value.mine.all():
            value.log.append(...)
        return np.ndarray.view(value, np.ndarray)  # past __getattribute__
    if isinstance(value, (tuple, list)):
        return type(value)(_plain(v) for v in value)
    return value


def _watched(value, log: list, tainted: bool):
    """``value``'s arrays, inside tuples too, read through ``_Watched`` with ``log``.

    Each read of a ``tainted`` array's cell is logged until the replay writes it; another
    array's never are.
    """
    if isinstance(value, tuple):
        return tuple(_watched(v, log, tainted) for v in value)
    if not isinstance(value, np.ndarray):
        return value
    out = value.view(_Watched)
    out.mine, out.log = np.full(value.shape, not tainted), log
    return out


def replay(
    step: Step,
    rows,
    arrays: list,
    args: tuple,
    want: Exception | None = None,
    done: np.ndarray | None = None,
    each: Callable | None = None,
) -> Exception | None:
    """The step as plain Python, agent by agent, on copies: what the first failing one raised.

    The compiled step names no line when it fails while it runs; this finds it. Nothing
    the user holds changes: the arrays are copied, inside tuples too, and Python's and
    numpy's random generators are put back as they were. Python stops where compiled code,
    under numpy's rule, doesn't (``1 / 0``, ``math.sqrt(-1)``, ``_checks.python_only``):
    such an agent's step is cut short and passed over, and the first such error is kept, as
    the line to say if no other error is met. Given ``want``, the error the compiled step
    raised, only that error counts.

    An agent the run marked ``WROTE`` may have written some of its cells before its error,
    so its replay starts from where the run left it, not from where it started. Its error
    counts only if the replay read none of the cells the run may have written
    (``Step.taints``) before writing it itself: then it read what the run read, and met
    the same line. Otherwise it is passed over, whether its replay raised or not. A second
    half's ``fresh`` arrays are given as the first half left them, so they aren't tainted.

    Where the run started an agent, those it never started aren't replayed: the run's error
    is one of the started ones' (on all cores each of them failed in the run), and an agent
    the run never reached would name a line the run never ran. So an agent passed over, cut
    short by an error only Python raises, or raising nothing it wants, leaves no line.

    A step that draws from Python's or numpy's generators (``random.random()``,
    ``np.random``; ``draws_globally``) isn't replayed: compiled, it drew other numbers.
    An agent the run marked ``WROTE`` is passed over when its taint holds an argument of
    run's and the step reaches ``np.asarray``, ``np.array`` or the like
    (``reads_opaquely``), which read an array whole in C, past every hook.
    What the replay can't see: a write through another name (``p = self.pos; p[0] = 1``,
    ``np.copyto``, ``out=``) or in a helper, which sets no mark, and a read numpy or
    numba makes in C (an ``@njit`` helper given the array, ``y[x]`` with ``y`` the step's
    own; ``_Watched``).

    Args:
        step: The rewritten step.
        rows: The agents to run again: their rows (those the compiled run started and
            didn't finish, so none it stepped is stepped twice), or their number when no
            agent started.
        arrays: The columns, the neighbours' copies, the neighbour lists and the sensed
            radius, as passed.
        args: The step's own parameters, as passed.
        want: The compiled error to find, by type and message; None takes the first.
        done: The run's marks, (n,) (``DONE``); None in debug mode.
        each: For a step's second half, what an agent's row is given after them: its grant
            and its carried locals (``Step.tail``).

    Returns:
        The error, with its traceback; else the first error only Python raises; or None.
    """
    arrays = [_copy(a) for a in arrays]
    args = _copy(args)
    marks = (np.zeros_like(done),) if step.stored and done is not None else ()  # its own
    names = step.passed[len(marks) : len(step.passed) - len(step.tail)]  # arrays and args
    states = random.getstate(), np.random.get_state()
    hint = None  # the first error only Python raises
    started = done is not None and bool(((done != 0) & (done != FINISHED)).any())
    try:
        if draws_globally(step):  # beartype may draw as it checks: inside the try
            return None
        opaque = set(names[len(arrays) :]) if reads_opaquely(step) else set()  # run's args
        for row in range(rows) if isinstance(rows, int) else rows:
            mark = 0 if done is None else int(done[row])
            if started and mark == 0:  # never started: it may name a line the run never ran
                continue
            log: list = []  # what the replay read that the run may have written
            given = [*arrays, *args]
            if mark >= WROTE:
                k = mark - WROTE - 1
                taint = step.taints[k] if 0 <= k < len(step.taints) else step.stored
                taint = frozenset(taint) - frozenset(step.fresh)  # given as the half found them
                given = [_watched(v, log, name in taint)
                         for name, v in zip(names, given, strict=True)]  # fmt: skip
                if not opaque.isdisjoint(taint):  # np.asarray(arg) would read it unseen
                    log.append(...)
            try:
                step.one(int(row), *marks, *given, *(each(int(row)) if each else ()))
            except Exception as error:
                wanted = want is None or (type(error) is type(want) and str(error) == str(want))
                if not log and _checks.python_only(error):
                    hint = hint or error
                elif not log and wanted:  # with log, it may not have read what the run read
                    return error
        return hint
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])


FRESH = object()  # build's ``pinned`` when it should pin the step's globals itself


def pin(step: Step) -> str | None:
    """What the step reads, for the cache key: None if it can't be pinned or the cache is off."""
    return fingerprint(step) if CACHE else None


def build(step: Step, cores: bool = False, pinned: object = FRESH, typed: bool = False) -> Callable:
    """The loop over the agents, compiled, and cached on disk when what it reads is pinned.

    In debug mode the loop and the step stay plain Python, on one core. The step's
    globals are pinned only while the cache is on.

    Args:
        step: The rewritten step.
        cores: Whether the loop runs on all cores.
        pinned: ``pin(step)``, taken already in this run; by default it is taken here.
        typed: Whether the twins are inlined after typing, to find a compile error's line
            (``retyped``); such a kernel is never cached.

    Returns:
        The kernel, called as ``kernel(n, done, *columns, *olds, *lists, *reach, *draws,
        *args)``, with ``done`` an (n,) int8 array of zeros in which it marks each agent
        ``STARTED``, then ``FINISHED``; in debug mode, without ``done``.
    """
    one = step.one
    # A raise or an assert written into the all-cores loop keeps numba from running it on
    # all cores (a second way out of the loop); called, it is the callee's (``raises``).
    called = cores and not step.debug and any(raises(p) for p in step.parts or (step,))
    inside = spliceable(step) and not called  # the step's lines in the loop, rather than a call
    tree = spliced(step, "", cores) if inside else None  # named once the key is known
    if step.debug:
        name, pinned = "_kiln_rows", ""
    else:
        if pinned is FRESH:
            pinned = pin(step)
        # The name is the cache key numba can't see: the version, the loop, the rewritten
        # step, what the step reads from outside, and the module's name. numba rebuilds a
        # cached kernel by importing the module it was saved from, so a file run as a
        # script (__main__) and imported (by its name) each keep their own.
        loop = ast.unparse(tree) if tree is not None else loop_source(step, "", cores)
        key = [VERSION, loop, step.rewritten, pinned or "", one.__module__, *["called"] * called]
        digest = hashlib.sha1("\n".join(key).encode()).hexdigest()[:12]
        name = f"_kiln_rows_{step.owner}_{'cores_' if cores else ''}{digest}"
    if tree is not None:
        cast(ast.FunctionDef, tree.body[0]).name = name
    else:
        source = loop_source(step, name, cores and not step.debug)
        # numba's cache ties a function to a source file and line, and reads the code
        # there when it saves: give the loop the user's file, every line at the step's
        # ``def``.
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.stmt, ast.expr, ast.arg)):
                node.lineno = node.end_lineno = step.first
    # The step and the leaves reach the loop as globals, not a closure: numba's cache key
    # hashes a closure's contents, which for a compiled function differ in every process.
    # They are inlined, so they need no cache of their own.
    # An index out of range raises IndexError, as in Python, rather than writing into
    # another agent's row. Division follows numpy's rule (x / 0 is inf or nan), on one
    # core as on all: numba's parallel loop can't raise ZeroDivisionError, so Python's
    # rule on one core would make a sketch fail at 4,999 agents and run at 5,001.
    namespace = {"__name__": step.one.__module__, PRANGE: numba.prange, "_kiln_np": np}
    if step.debug:
        namespace[ONE] = one
    elif inside:  # the step's lines read its globals, and its closure's twins as globals
        namespace = {**one.__globals__, PRANGE: numba.prange}
        cells = zip(one.__code__.co_freevars, one.__closure__ or (), strict=True)
        namespace.update((n, _one.compiled(c.cell_contents, typed)) for n, c in cells)
    elif step.parts:  # the loop runs the tick's lines, which call the leaves
        for j, part in enumerate(step.parts):
            namespace[_tree.PART.format(j)] = _inlined(
                _twinned(part.one, typed), called and raises(part)
            )
    else:
        namespace[ONE] = _inlined(_twinned(one, typed), called)
    exec(compile(tree, step.path, "exec"), namespace)
    loop = namespace[name]
    if step.debug:
        return loop
    # A module loaded from its path without being registered in sys.modules can't be
    # imported again, so numba could save its kernel but never load it. A file numba has
    # no place to cache for (a cell whose source is only in linecache) runs uncached.
    step.cached = (
        CACHE
        and not typed
        and pinned is not None
        and inspect.getmodule(step.one) is not None
        and _locatable(loop)
    )
    kernel = numba.njit(cache=step.cached, parallel=cores, boundscheck=True, error_model="numpy")
    return kernel(loop)


def _locatable(loop: Callable) -> bool:
    """Whether numba finds a place to cache ``loop`` for its source file.

    It finds one beside a file on disk, in the user's cache directory, or for an IPython
    or Jupyter cell; a source that only linecache holds, such as a marimo cell or code
    run through ``exec``, has none, and numba would refuse to compile it with a cache.
    Any other refusal, such as a ``NUMBA_CACHE_LOCATOR_CLASSES`` naming a class numba can't
    import, is raised: the cache is set up wrong, which running uncached would hide.
    """
    try:
        CompileResultCacheImpl(loop)
    except RuntimeError as error:
        if "no locator available" not in str(error):
            raise
        return False
    return True


def retyped(step: Step, n: int, arrays: list, args: tuple) -> Exception | None:
    """numba's error for the one-core kernel, typed with the twins inlined after typing.

    Spliced in before typing, a wrong argument to a steering function or a draw stops
    numba inside the twin, and its error names only the twin's line in ``_one`` or
    ``_rng``. Typed call by call, as before the twins, the same mistake is named on the
    step's line too, which is what ``_checks.compile_error`` reads. Nothing runs: the
    kernel is only compiled, for the types of what ``run`` passed.

    Returns:
        The error numba raised compiling it, or None if it compiled.
    """
    from kiln.agents.agent import _read_only  # run passes run's arrays read-only

    passed = (n, np.zeros(n, np.int8), *arrays, *(_read_only(a) for a in args))
    cached = step.cached  # build sets it for the kernel it makes
    try:
        kernel = build(step, pinned=None, typed=True)
        with quiet(step, kernel):
            kernel.compile(tuple(numba.typeof(value) for value in passed))
    except Exception as error:
        return error
    finally:
        step.cached = cached
    return None


def _inlined(function: Callable, called: bool = False) -> Callable:
    """``function`` compiled to be inlined where it is called, as the loop compiles; or called."""
    inline = "never" if called else "always"
    return numba.njit(function, inline=inline, boundscheck=True, error_model="numpy")


def raises(step: Step) -> bool:
    """Whether the step's own lines hold a ``raise`` or an ``assert``.

    numba runs a ``prange`` loop on all cores only if it has one way out; a ``raise`` or an
    ``assert`` inlined into the loop is another (numba warns, twice, and runs it on one
    core, about six times slower on eight). In a function the loop calls, it isn't.
    """
    return step.tree is not None and any(
        isinstance(n, (ast.Raise, ast.Assert)) for n in ast.walk(step.tree)
    )


def _twinned(function: Callable, typed: bool = False) -> Callable:
    """``function`` calling the compiled twins of the steering functions and draws it holds.

    ``arm`` fills a step's closure with the plain functions, which debug mode and the
    replay that finds an error's line run as Python; the compiled step gets a copy of the
    closure with each one's twin (``_one.compiled``), inlined after typing with ``typed``.
    """
    if not function.__closure__:
        return function
    twin = _one.compiled
    cells = tuple(types.CellType(twin(c.cell_contents, typed)) for c in function.__closure__)
    return types.FunctionType(
        function.__code__, function.__globals__, function.__name__, function.__defaults__, cells
    )


def _writes_flag(step: Step) -> str | None:
    """The file that says the one-core kernel was compiled for writable arguments, if any.

    It sits next to numba's index for the kernel, so a warm start loads the right kernel
    at once, rather than first compiling one that would be refused. The kernel's name
    holds everything it depends on, so the file can't outlive the step it was made for.
    """
    index = getattr(getattr(getattr(step.kernel, "_cache", None), "_cache_file", None),
                    "_index_path", None)  # fmt: skip
    if not step.cached or not isinstance(index, str):
        return None
    return index.removesuffix(".nbi") + ".kiln-writes"


def recorded_writes(step: Step) -> bool:
    """Whether an earlier process found that the step writes into an array passed to run()."""
    path = _writes_flag(step)
    return path is not None and os.path.exists(path)


def record_writes(step: Step) -> None:
    """Keeps, next to the cached kernel, that the step writes into an array passed to run()."""
    path = _writes_flag(step)
    if path is not None:
        try:
            with open(path, "w"):
                pass
        except OSError:  # a cache directory that can't be written: found again next time
            pass


def neighbour_lists(pop) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every agent's sensed neighbours, as ``(start, neighbour, distance)``.

    Agent ``i``'s neighbours are ``neighbour[start[i]:start[i + 1]]``, at ``distance``,
    in the order of the pairs both ways, as ``senses.neighbours`` gives them. While the
    agents haven't moved since ``sense`` and it had no view cone, the lists come straight
    from the sensed pairs in one compiled pass; otherwise from ``senses.neighbours``,
    which measures the pairs again and keeps those in view.

    Args:
        pop: The agents, with ``pop.senses`` set.

    Returns:
        ``start``, (n + 1,) ints, and ``neighbour`` and ``distance``, one per pair seen.

    Raises:
        RuntimeError: If a sensed pair names an agent the population doesn't have.
    """
    from kiln.agents import senses as _senses

    sensed, n = pop.senses, len(pop)
    if sensed._heading is None and np.array_equal(pop.pos, sensed._pos):
        _in_range(n, sensed._i, sensed._j)  # before the unchecked writes below
        return _both_ways_by_agent(sensed._i, sensed._j, sensed._d, n)
    src, dst, dist, count = _senses.neighbours(pop, sensed.radius)
    _in_range(n, src, dst)
    start = np.zeros(n + 1, np.int64)
    np.cumsum(count, out=start[1:])
    return (start, *_by_agent(src, dst, dist, start))


def _in_range(n: int, *agents: np.ndarray) -> None:
    for which in agents:
        if len(which) and not 0 <= which.min() <= which.max() < n:
            raise RuntimeError(
                f"the sensed pairs name agents beyond the population's {n}: call pop.sense "
                "again after changing the population"
            )


@numba.njit(cache=CACHE)
def _both_ways_by_agent(i, j, d, n):
    """The pairs ``i < j``, from each end, grouped by agent: one pass, no sort."""
    start = np.zeros(n + 1, np.int64)
    for k in range(len(i)):
        start[i[k] + 1] += 1
        start[j[k] + 1] += 1
    for a in range(n):
        start[a + 1] += start[a]
    fill = start[:-1].copy()
    neighbour = np.empty(2 * len(i), np.int64)
    distance = np.empty(2 * len(i))
    for k in range(len(i)):  # from i, then from j: the order senses.neighbours gives
        at = fill[i[k]]
        neighbour[at], distance[at] = j[k], d[k]
        fill[i[k]] = at + 1
    for k in range(len(i)):
        at = fill[j[k]]
        neighbour[at], distance[at] = i[k], d[k]
        fill[j[k]] = at + 1
    return start, neighbour, distance


@numba.njit(cache=CACHE)
def _by_agent(src, dst, dist, start):
    """The pairs ``src -> dst`` grouped by ``src``, in their order: one pass, no sort."""
    fill = start[:-1].copy()
    neighbour = np.empty(len(src), np.int64)
    distance = np.empty(len(src))
    for k in range(len(src)):
        at = fill[src[k]]
        neighbour[at], distance[at] = dst[k], dist[k]
        fill[src[k]] = at + 1
    return neighbour, distance
