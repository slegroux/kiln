"""An agent class's behaviour tree: leaves written for one agent, ticked for each, compiled.

A class's ``tree`` is made of the class's own ``@agents.leaf`` and ``@agents.condition``
methods and its ``Sequence`` and ``Selector`` composites. When the class is made, each
leaf, condition and halt hook is rewritten as one agent's function, as a ``step`` is
(``_rewrite``), and the tree's structure becomes the source of one more function, the
tick of one agent: the nodes numbered in pre-order, each composite a block of ``if``\\ s
that ticks its children in order, and the halts of a branch that is cut off written out
where it can be. ``Agent.run`` runs it for every agent like a step: in the same loop, on
one core or all of them, compiled with the leaves inlined into it.

Ticking follows ``kiln.agents.tree``, the array ``Tree``, to the letter: py_trees 2.x's
order, memory and halts, and Kiln's differences. What the array tree keeps per agent,
each composite's running child, is a population field here, ``_kiln_tree_<Class>``: an
(n, composites) int8 array holding the running child plus one, 0 for none. Fields
starting with ``_`` are Kiln's, so it can't clash with the sketch's; ``spawn`` starts a
newcomer's at 0, at the top of the tree, and ``kill`` keeps the survivors'.

A leaf's ``return`` goes through ``status``, and a condition's through ``test``, which
check what is returned, compiled (``_compile`` types them) or not, and give 0, 1 or 2.

Nothing here imports numba.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap
import types
from collections.abc import Callable
from typing import cast

import numpy as np

from kiln.agents import _checks, _rewrite
from kiln.agents._rewrite import DRAW, KEY, LISTS, REACH, ROW, Step, age, column, old
from kiln.agents.tree import _SEQUENCE, Status, _Composite, _Leaf, _Node

OUT = "_kiln_root"  # (n,) int8: the root's status per agent, which run returns
PART = "_kiln_part_{}"  # a rewritten leaf, condition or halt hook, in the tick
ARG = "_kiln_arg_{}"  # run's arguments after the population, in the tick
KIND = "_kiln_kind_{}"  # the index of the m-th kind is_kind names, in pop.kinds
TICK = "_kiln_one"


def state_field(owner: str) -> str:
    """The population field that holds class ``owner``'s tree's running children."""
    return f"_kiln_tree_{owner}"


class ReturnError(TypeError):
    """What a leaf or a condition returned, which it can't: said on its line by ``run``."""


def kind_of(value: object) -> str:
    """What a returned value is, in a message's words."""
    if isinstance(value, (bool, np.bool_)):
        return "True or False"
    if isinstance(value, Status):
        return "a status"
    if isinstance(value, (int, float, np.number)):
        return "a number"
    if value is None:
        return "None"
    return f"a {type(value).__name__}"


def leaf_says(kind: str) -> str:
    """What to say of a leaf that returned ``kind`` (``kind_of``)."""
    test = f"; {_checks.A_TEST}" if kind == "True or False" else ""
    return f"{_checks.LEAF_RETURNS}, and this returns {kind}{test}"


def condition_says(kind: str) -> str:
    """What to say of a condition that returned ``kind`` (``kind_of``)."""
    leaf = f"; {_checks.A_LEAF}" if kind == "a status" else ""
    return f"{_checks.CONDITION_RETURNS.format(me='self')}, and this returns {kind}{leaf}"


def status(value) -> int:
    """A leaf's returned status as 0, 1 or 2: FAILURE, SUCCESS or RUNNING, nothing else."""
    if isinstance(value, Status):
        return int(value)
    raise ReturnError(leaf_says(kind_of(value)))


def test(value) -> int:
    """A condition's returned bool as SUCCESS (1) or FAILURE (0)."""
    if isinstance(value, (bool, np.bool_)):
        return 1 if value else 0
    raise ReturnError(condition_says(kind_of(value)))


def members(root: _Node) -> dict[int, str]:
    """The leaves and halt hooks a tree holds, by id: ``"leaf"`` or ``"halt"``."""
    found: dict[int, str] = {}

    def walk(node: _Node) -> None:
        if isinstance(node, _Leaf):
            if node.kind is None:
                found[id(node)] = "leaf"
                if node.halt is not None:
                    found[id(node.halt)] = "halt"
            return
        for child in cast(_Composite, node).children:
            walk(child)

    walk(root)
    return found


class _Walk:
    """The tree's nodes in pre-order, and the functions they call, numbered."""

    def __init__(self, cls: type, where: str):
        self.cls, self.where = cls, where
        self.mine = {id(v) for base in cls.__mro__ for v in vars(base).values()}
        self.nodes: list[tuple] = []
        self.functions: list[tuple[types.FunctionType, str]] = []  # (function, role)
        self.numbers: dict[tuple[int, str], int] = {}
        self.kinds: list[str] = []
        self.width = 0  # composites

    def _number(self, fn: Callable, role: str) -> int:
        key = (id(fn), role)
        if key not in self.numbers:
            self.numbers[key] = len(self.functions)
            self.functions.append((cast(types.FunctionType, fn), role))
        return self.numbers[key]

    def node(self, node: _Node) -> int:
        k = len(self.nodes)
        self.nodes.append(())
        if isinstance(node, _Leaf):
            if node.kind is not None:  # agents.is_kind(...)
                if node.kind not in self.kinds:
                    self.kinds.append(node.kind)
                self.nodes[k] = ("kind", self.kinds.index(node.kind), None)
                return k
            name = self.cls.__qualname__
            if id(node) not in self.mine:
                raise TypeError(
                    f"{self.where}: {node.name} isn't one of {name}'s leaves; a class's tree "
                    "is made of leaves written in the class for one agent, as "
                    f"@agents.leaf def {node.name}(self, ...):"
                )
            node.owner = node.owner or name  # the array Tree refuses it: it is for one agent
            role = "condition" if node.is_condition else "leaf"
            halt = None
            if node.halt is not None:
                if id(node.halt) not in self.mine:
                    hook = getattr(node.halt, "__name__", "halt")
                    raise TypeError(
                        f"{self.where}: {node.name}'s halt hook {hook} isn't a method of {name}; "
                        f"write it in the class, above the leaf, as def {hook}(self): ..."
                    )
                halt = self._number(node.halt, "halt")
            self.nodes[k] = (role, self._number(node.fn, role), halt)
            return k
        composite = cast(_Composite, node)
        column = self.width
        self.width += 1
        kids = tuple(self.node(child) for child in composite.children)
        kind = "seq" if composite._kind == _SEQUENCE else "sel"
        self.nodes[k] = (kind, composite.memory, kids, column)
        return k


class _Source:
    """The tick of one agent, as source: one block per node, in pre-order."""

    def __init__(self, walk: _Walk, calls: list[str], state: str | None):
        self.walk, self.calls, self.state = walk, calls, state
        self.lines: list[str] = []

    def emit(self, k: int, pad: str) -> None:
        """Lines that set ``_kiln_s<k>``, node k's status for the agent."""
        node, out = self.walk.nodes[k], self.lines
        if node[0] in ("leaf", "condition"):
            out.append(f"{pad}_kiln_s{k} = {self.calls[node[1]]}")
            return
        if node[0] == "kind":
            out.append(
                f"{pad}_kiln_s{k} = 1 if {column('kind')}[{ROW}] == {KIND.format(node[1])} else 0"
            )
            return
        kind, memory, kids, at = node
        go = 1 if kind == "seq" else 0  # a Sequence goes on while its children succeed
        cell = f"{self.state}[{ROW}, {at}]"
        out += [f"{pad}_kiln_r{k} = {cell} - 1", f"{pad}_kiln_s{k} = {go}", f"{pad}_kiln_d{k} = -1"]
        for q, child in enumerate(kids):
            # Past the child that decided, nothing is ticked; with memory, an agent that was
            # running child r joins at r.
            tests = [f"_kiln_d{k} < 0"] if q else []
            tests += [f"_kiln_r{k} <= {q}"] if memory else []
            inner = pad
            if tests:
                out.append(f"{pad}if {' and '.join(tests)}:")
                inner = pad + "    "
            self.emit(child, inner)
            out += [
                f"{inner}if _kiln_s{child} != {go}:",
                f"{inner}    _kiln_s{k} = _kiln_s{child}",
                f"{inner}    _kiln_d{k} = {q}",
            ]
        if not memory:  # a running later child that an earlier one cut off is halted
            cases = [(q, self.halts(child, pad + "        ")) for q, child in enumerate(kids)]
            cases = [(q, lines) for q, lines in cases if q and lines]
            if cases:
                out.append(f"{pad}if _kiln_d{k} >= 0 and _kiln_r{k} > _kiln_d{k}:")
                for n, (q, lines) in enumerate(cases):
                    out.append(f"{pad}    {'elif' if n else 'if'} _kiln_r{k} == {q}:")
                    out += lines
        out.append(f"{pad}{cell} = _kiln_d{k} + 1 if _kiln_s{k} == 2 else 0")

    def halts(self, k: int, pad: str) -> list[str]:
        """Lines that halt node k for the agent: its running path forgets, its leaf's hook runs."""
        node = self.walk.nodes[k]
        if node[0] == "leaf":
            return [] if node[2] is None else [f"{pad}{self.calls[node[2]]}"]
        if node[0] in ("condition", "kind"):
            return []
        _, _, kids, at = node
        cell = f"{self.state}[{ROW}, {at}]"
        lines = [f"{pad}_kiln_h{k} = {cell} - 1", f"{pad}{cell} = 0"]
        cases = [(q, self.halts(child, pad + "    ")) for q, child in enumerate(kids)]
        for n, (q, inner) in enumerate([c for c in cases if c[1]]):
            lines.append(f"{pad}{'elif' if n else 'if'} _kiln_h{k} == {q}:")
            lines += inner
        return lines


def _place(cls: type, parts: list[Step]) -> tuple[str, int]:
    """The file of the class that sets ``tree``, and the line it is set on."""
    owner = next((b for b in cls.__mro__ if "tree" in vars(b)), cls)
    try:
        lines, first = inspect.getsourcelines(owner)
        path = inspect.getsourcefile(owner) or parts[0].path
        node = ast.parse(textwrap.dedent("".join(lines))).body[0]
        body = node.body if isinstance(node, ast.ClassDef) else []
        for stmt in body:
            targets = (
                stmt.targets if isinstance(stmt, ast.Assign) else [getattr(stmt, "target", None)]
            )
            if any(isinstance(t, ast.Name) and t.id == "tree" for t in targets):
                return path, first + stmt.lineno - 1
        return path, first
    except (OSError, TypeError, SyntaxError, IndexError):
        if not parts:  # no leaf to place it by, in a module that isn't registered, say
            return "<tree>", getattr(owner, "__firstlineno__", 1)
        return parts[0].path, parts[0].first


def _name(part: Step) -> str:
    return part.where.split(" (")[0].rsplit(".", 1)[-1]


def _arguments(parts: list[Step], where: str) -> list[str]:
    """``run``'s arguments after the population: the longest of the parts' parameters.

    Every leaf, condition and halt hook takes them in the same order, each as many of the
    first ones as it needs.
    """
    longest = max(parts, key=lambda p: len(p.params), default=None)
    if longest is None:
        return []
    for part in parts:
        if part.params != longest.params[: len(part.params)]:
            mine = ", ".join([part.me, *part.params])
            theirs = ", ".join([longest.me, *longest.params])
            fix = ", ".join([part.me, *longest.params[: len(part.params)]])
            raise TypeError(
                f"{part.where}: {_name(part)}({mine}) and {_name(longest)}({theirs}) take "
                "different arguments; the leaves of a tree take run's arguments in the same "
                f"order, each as many of the first ones as it needs, such as {_name(part)}({fix})"
            )
    return longest.params


def _call(j: int, part: Step) -> str:
    """The tick's call of part ``j``, given the row and what it reads."""
    own = len(part.params)
    names = part.passed[: len(part.passed) - own] + [ARG.format(k) for k in range(own)]
    # The row as a new value: numba refuses a function inlined twice into the all-cores
    # loop whose parameter is the loop's own index (_rewrite._passed_row).
    return _rewrite.call(PART.format(j), [f"{ROW} + 0", *names], (part.passed or [ROW])[-1])


def make(cls: type, root: _Node, debug: bool) -> Step:
    """The class's tree as a step for one agent: its leaves rewritten, its tick generated.

    Args:
        cls: The class whose ``tree`` it is.
        root: The tree's root node.
        debug: Whether it runs as plain Python.

    Returns:
        The tree as a ``Step``, whose ``one`` ticks it for one agent and whose ``parts``
        are the rewritten leaves, conditions and halt hooks.

    Raises:
        TypeError: If a leaf or a halt hook isn't written in the class, the leaves take
            different arguments, or one of them can't be rewritten (as a step can't).
        ValueError: If an ``is_kind`` names a kind the class doesn't have.
    """
    owner = cls.__name__
    walk = _Walk(cls, f"{cls.__qualname__}.tree")
    walk.node(root)
    parts = [_rewrite.rewrite(fn, owner, debug, role) for fn, role in walk.functions]
    path, first = _place(cls, parts)
    where = f"{cls.__qualname__}.tree ({path})"
    declared = next((vars(b)["kinds"] for b in cls.__mro__ if "kinds" in vars(b)), None)
    for kind in walk.kinds:
        if declared is not None and kind not in declared:
            raise ValueError(
                f"{where}: is_kind({kind!r}) names a kind {cls.__qualname__} doesn't have; "
                f"its kinds are {list(declared)}"
            )
    params = _arguments(parts, where)

    def union(lists) -> list[str]:
        out: list[str] = []
        for names in lists:
            out += [n for n in names if n not in out]
        return out

    fields = union(p.fields for p in parts)
    if walk.kinds and "kind" not in fields:
        fields.append("kind")
    state = state_field(owner) if walk.width else None
    if state is not None:
        fields.append(state)
    olds, ages = union(p.olds for p in parts), union(p.ages for p in parts)
    neighbours = any(p.neighbours for p in parts)
    reach = any(p.reach for p in parts)
    drawer = next((p for p in parts if p.drawn is not None), None)
    extras = (OUT, *(KIND.format(m) for m in range(len(walk.kinds))))
    passed = [
        *(column(f) for f in fields),
        *(old(f) for f in olds),
        *(age(f) for f in ages),
        *(LISTS if neighbours else ()),
        *((REACH,) if reach else ()),
        *((KEY, DRAW) if drawer is not None else ()),
        *extras,
        *(ARG.format(k) for k in range(len(params))),
    ]
    calls = [_call(j, part) for j, part in enumerate(parts)]
    source = _Source(walk, calls, column(state) if state else None)
    source.emit(0, "    ")
    start = [f"    {DRAW}[{ROW}] = 0"] if drawer is not None else []  # the leaves count on
    text = "\n".join(
        [
            f"def {TICK}({', '.join([ROW, *passed])}):",
            *start,
            *source.lines,
            f"    {OUT}[{ROW}] = _kiln_s0",
        ]
    )
    rewritten = "\n".join([text, *(p.rewritten for p in parts)])  # the tick and its leaves
    tree = ast.parse(text)
    for node in ast.walk(tree):  # at the line that sets tree, like the loop (_compile)
        if isinstance(node, (ast.stmt, ast.expr, ast.arg)):
            node.lineno = node.end_lineno = first
    space: dict = {"__name__": cls.__module__}
    exec(compile(tree, path, "exec"), space)
    tick = Step(
        one=space[TICK],
        rewritten=rewritten,
        fields=fields,
        olds=olds,
        neighbours=neighbours,
        lines={},
        passed=passed,
        params=params,
        me=parts[0].me if parts else "self",
        where=where,
        path=path,
        first=first,
        owner=owner,
        debug=debug,
        steers=tuple(sorted({s for p in parts for s in p.steers})),
        reach=reach,
        draws=tuple(sorted({d for p in parts for d in p.draws})),
        drawn=None if drawer is None else drawer.drawn,
        drawn_call="" if drawer is None else drawer.drawn_call,
        role="tree",
        ages=ages,
        parts=tuple(parts),
        extras=extras,
        state=state,
        width=walk.width,
        kinds=tuple(walk.kinds),
        digest=hashlib.sha1(rewritten.encode()).hexdigest()[:12],
    )
    link(tick)
    return tick


def link(tree: Step, wrap: Callable[[Callable], Callable] | None = None) -> Callable:
    """Gives the tick the parts as they are now; ``wrap`` turns each one into what it calls.

    Plain, the tick calls the rewritten parts as Python (debug mode, and finding an
    error's line); ``_compile`` passes numba's ``njit``. Without ``wrap`` the result
    becomes ``tree.one``.
    """
    space = {"__name__": tree.one.__globals__["__name__"]}
    for j, part in enumerate(tree.parts):
        space[PART.format(j)] = part.one if wrap is None else wrap(part.one)
    tick = types.FunctionType(tree.one.__code__, space, tree.where.split(" (")[0])
    if wrap is None:
        tree.one = tick
    return tick
