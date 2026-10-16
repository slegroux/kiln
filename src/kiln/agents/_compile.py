"""Compiles an agent class's rewritten step: the loop over the agents, and numba's cache.

The first run of a class builds a loop over the agents that runs the rewritten step's own
lines, where they mean the same there (``spliceable``), or else calls the step, which numba
inlines into it; a tree's loop runs the tick's lines itself, with the leaves inlined into
it. The loop runs on one core, or on all of them (numba's ``prange``) for a large
population; each is compiled the first time it is needed, and cached under a key of its
own. Compiling takes a second or two, so numba keeps the result on disk, next to the
sketch (``__pycache__``), and the next run of the sketch loads it. ``KILN_AGENTS_CACHE=0``
turns that off.

numba's cache knows only the file a function is in, so the loop's name carries what else
the kernel depends on: the rewritten step, the values of the globals it reads, and the
source of the steering functions and random draws it calls (``_one``, ``_rng``). A global
that can't be pinned down that way turns the cache off for that class.

This is the only part of ``kiln.agents`` that imports numba, and it is imported at the
first run.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
import inspect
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

from kiln.agents import _checks, _one, _rng, _tree
from kiln.agents._rewrite import (
    COUNT,
    DRAW,
    KEY,
    LISTS,
    ONE,
    REACH,
    ROW,
    STATUS,
    TEST,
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
VERSION = "10"

# The steering functions and the random draws for one agent are inlined into the steps that
# call them, and numba doesn't see them change: their source is part of those steps'
# fingerprints.
_ONE = hashlib.sha1(inspect.getsource(_one).encode()).hexdigest()
_RNG = hashlib.sha1(inspect.getsource(_rng).encode()).hexdigest()

PRANGE = "_kiln_prange"  # numba's prange, in the loop on all cores
# On all cores numba drops an error raised in a thread (an index out of range): the rest of
# that thread's agents are skipped, silently. So each agent marks itself: STARTED as its
# step begins, FINISHED once it ends. numba also hoists a read it sees as the same for every
# agent, such as arr[20] of an array passed to run, out of the loop and out of the ``if``
# that guards it, so that it runs before any agent: where it is out of range, no agent
# starts at all, though the step is correct (``Agent.run`` then runs it on one core).
DONE = "_kiln_done"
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
    return f"{text}\n_one={_ONE}\n_rng={_RNG}"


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
    return _parallel(step.one.__globals__, frozenset(_names(step.one.__code__)), set())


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
    size times its number of variables. On all cores the loop is numba's ``prange``, takes
    ``done`` after the count, and marks each agent started, then done (``STARTED``,
    ``FINISHED``). A step whose lines keep their meaning in the loop runs them there
    instead (``spliced``).
    """
    passed = _passed(step)
    if step.parts and not step.debug:
        body = "\n".join(f"    {line}" for line in step.tick)
    else:  # the step's own last parameter's name, for a call of more than 30 arguments
        body = f"        {call(ONE, [ROW, *passed], (step.passed or [ROW])[-1])}"
    return _LOOP.format(
        name=name,
        header=", ".join([COUNT, *([DONE] if cores else []), *passed]),
        row=ROW,
        loop=PRANGE if cores else "range",
        count=COUNT,
        start=f"        {DONE}[{ROW}] = {STARTED}\n" if cores else "",
        body=body,
        done=f"\n        {DONE}[{ROW}] = {FINISHED}" if cores else "",
    )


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
        f"def _kiln_rows({', '.join([COUNT, *([DONE] if cores else []), *_passed(step)])}):\n"
        f"{before}"
        f"    for {ROW} in {PRANGE if cores else 'range'}({COUNT}):\n"
        + (f"        {DONE}[{ROW}] = {STARTED}\n" if cores else "")
        + f"{each}        pass\n"
        + (f"        {DONE}[{ROW}] = {FINISHED}\n" if cores else "")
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


def freeze(step: Step) -> None:
    """Gives the step a copy of its module's globals, as they are at its first build.

    numba reads a global's value when it compiles, and the one-core and all-cores kernels
    compile when each is first needed: with the module's live globals, a constant changed
    in between would give the two kernels different values. A module's attributes
    (``cfg.K``) and a helper's own globals are still read at each compile. A tree's
    leaves each get their copy, and the tick is given them.
    """
    if step.parts:
        for part in step.parts:
            freeze(part)
        _tree.link(step)
        return
    one = step.one
    step.one = types.FunctionType(
        one.__code__, dict(one.__globals__), one.__name__, None, one.__closure__
    )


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
    cells = dict(zip(step.one.__code__.co_freevars, step.one.__closure__ or (), strict=True))
    for name in step.steers:
        cells[cell(name)].cell_contents = getattr(_one, name)
    for name in step.draws:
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


def replay(
    step: Step, rows, arrays: list, args: tuple, want: Exception | None = None
) -> Exception | None:
    """The step as plain Python, agent by agent, on copies: what the first failing one raised.

    The compiled step names no line when it fails while it runs; this finds it. Nothing
    the user holds changes: the arrays are copied, inside tuples too, and Python's and
    numpy's random generators are put back as they were. Python stops where compiled code,
    under numpy's rule, doesn't (``1 / 0``, ``math.sqrt(-1)``, ``_checks.python_only``):
    such an agent's step is cut short and passed over, and the first such error is kept, as
    the line to say if no other error is met. Given ``want``, the error the compiled step
    raised, only that error counts.

    Args:
        step: The rewritten step.
        rows: The agents to run again: their number, or their rows (on all cores, those
            left undone, so the ones already stepped aren't stepped twice).
        arrays: The columns, the neighbours' copies, the neighbour lists and the sensed
            radius, as passed.
        args: The step's own parameters, as passed.
        want: The compiled error to find, by type and message; None takes the first.

    Returns:
        The error, with its traceback; else the first error only Python raises; or None.
    """
    arrays = [_copy(a) for a in arrays]
    args = _copy(args)
    states = random.getstate(), np.random.get_state()
    hint = None  # the first error only Python raises
    try:
        for row in range(rows) if isinstance(rows, int) else rows:
            try:
                step.one(int(row), *arrays, *args)
            except Exception as error:
                if _checks.python_only(error):
                    hint = hint or error
                elif want is None or (type(error) is type(want) and str(error) == str(want)):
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
        The kernel, called as ``kernel(n, *columns, *olds, *lists, *reach, *draws, *args)``,
        and on all cores ``kernel(n, done, ...)``, with ``done`` an (n,) int8 array of zeros
        in which it marks each agent ``STARTED``, then ``FINISHED``.
    """
    one = step.one
    inside = spliceable(step)  # the step's lines in the loop, rather than a call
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
        key = [VERSION, loop, step.rewritten, pinned or "", one.__module__]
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
    namespace = {"__name__": step.one.__module__, PRANGE: numba.prange}
    if step.debug:
        namespace[ONE] = one
    elif inside:  # the step's lines read its globals, and its closure's twins as globals
        namespace = {**one.__globals__, PRANGE: numba.prange}
        cells = zip(one.__code__.co_freevars, one.__closure__ or (), strict=True)
        namespace.update((n, _one.compiled(c.cell_contents, typed)) for n, c in cells)
    elif step.parts:  # the loop runs the tick's lines, which call the leaves
        for j, part in enumerate(step.parts):
            namespace[_tree.PART.format(j)] = _inlined(_twinned(part.one, typed))
    else:
        namespace[ONE] = _inlined(_twinned(one, typed))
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

    passed = (n, *arrays, *(_read_only(a) for a in args))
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


def _inlined(function: Callable) -> Callable:
    """``function`` compiled to be inlined where it is called, as the loop compiles."""
    return numba.njit(function, inline="always", boundscheck=True, error_model="numpy")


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
