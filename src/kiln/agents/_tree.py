"""An agent class's behaviour tree: leaves written for one agent, ticked for each, compiled.

A class's ``tree`` is made of the class's own ``@agents.leaf`` and ``@agents.condition``
methods and its ``Sequence`` and ``Selector`` composites. When the class is made, each
leaf, condition and halt hook is rewritten as one agent's function, as a ``step`` is
(``_rewrite``), and the tree's structure becomes the source of one more function, the
tick of one agent: the nodes numbered in pre-order, each composite a block of ``if``\\ s
that ticks its children in order, and the halts of a branch that is cut off written out
where it can be. A class with a ``step`` too has the step called at the end of the tick,
after the root, so the step moves each agent as its tree decided. ``Agent.run`` runs the
tick for every agent like a step, on one core or all of them; compiled, the loop over the
agents runs the tick's lines itself, with the leaves and the step inlined into it.

Ticking follows the semantics ``kiln.agents.tree`` sets out: py_trees 2.x's order, memory
and halts, and Kiln's differences. What each agent keeps, each composite's running child,
is a population field, ``_kiln_tree_<Class>``: an (n, composites) int8 array holding the
running child plus one, 0 for none. Fields starting with ``_`` are Kiln's, so it can't
clash with the sketch's; ``spawn`` starts a newcomer's at 0, at the top of the tree, and
``kill`` keeps the survivors'. What each node returned for the agent at its last tick, for
the tree view, is another field, ``_kiln_nodes_<Class>``: two bits a node, the status plus
one (0 for a node the tick didn't reach), 31 nodes to an int64 word. Each agent writes only
its own row, on all cores too, and ``Agent.tree_view`` counts the rows when it is read.

A leaf's ``return`` goes through ``status``, and a condition's through ``test``, which
check what is returned, compiled (``_compile`` types them) or not, and give 0, 1 or 2.

Nothing here imports numba.
"""

from __future__ import annotations

import ast
import collections
import hashlib
import inspect
import textwrap
import types
from collections.abc import Callable
from typing import cast

import numpy as np

from kiln.agents import _checks, _rewrite
from kiln.agents._rewrite import DONE, DRAW, KEY, LISTS, REACH, ROW, Step, age, column, old
from kiln.agents.tree import _SEQUENCE, Status, _Composite, _Leaf, _Node

OUT = "_kiln_root"  # (n,) int8: the root's status per agent, which run returns
PART = "_kiln_part_{}"  # a rewritten leaf, condition or halt hook, in the tick
ARG = "_kiln_arg_{}"  # run's arguments after the population, in the tick
KIND = "_kiln_kind_{}"  # the index of the m-th kind is_kind names, in pop.kinds
TICK = "_kiln_one"
# A node's status per agent takes two bits of an int64 word of the record, as the status
# plus one (0: the tick didn't reach the node): 31 to a word, below the sign bit.
PER_WORD = 31


def state_field(owner: str) -> str:
    """The population field that holds class ``owner``'s tree's running children."""
    return f"_kiln_tree_{owner}"


def record_field(owner: str) -> str:
    """The population field that holds what class ``owner``'s tree's nodes last returned."""
    return f"_kiln_nodes_{owner}"


def words_for(nodes: int) -> int:
    """The int64 words of the record a tree of ``nodes`` nodes keeps per agent."""
    return -(-nodes // PER_WORD)


def counts(record: np.ndarray, nodes: int) -> np.ndarray:
    """How many agents each node returned FAILURE, SUCCESS and RUNNING for, from the record.

    Args:
        record: The (n, words) int64 record of the agents, two bits per node.
        nodes: The tree's number of nodes.

    Returns:
        An int64 array of shape ``(nodes, 3)``, its columns indexed by ``Status``.
    """
    out = np.zeros((nodes, 3), np.int64)
    for word in range(words_for(nodes)):
        first = word * PER_WORD
        m = min(PER_WORD, nodes - first)
        two = (record[:, word, None] >> (2 * np.arange(m))) & 3  # (n, m): status + 1, or 0
        seen = np.bincount((two + 4 * np.arange(m)).ravel(), minlength=4 * m)
        out[first : first + m] = seen.reshape(m, 4)[:, 1:]
    return out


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
        self.layout: list[tuple[int, str, bool]] = []  # (depth, name, is a leaf), for the overlay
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

    def node(self, node: _Node, depth: int = 0) -> int:
        k = len(self.nodes)
        self.nodes.append(())
        self.layout.append((depth, node.name, isinstance(node, _Leaf)))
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
            self.nodes[k] = (role, self._number(cast(Callable, node.fn), role), halt)
            return k
        composite = cast(_Composite, node)
        column = self.width
        self.width += 1
        kids = tuple(self.node(child, depth + 1) for child in composite.children)
        kind = "seq" if composite._kind == _SEQUENCE else "sel"
        self.nodes[k] = (kind, composite.memory, kids, column)
        return k


class _Source:
    """The tick of one agent, as source: one block per node, in pre-order."""

    def __init__(self, walk: _Walk, calls: list[str], state: str | None):
        self.walk, self.calls, self.state = walk, calls, state
        self.lines: list[str] = []

    def note(self, k: int, pad: str) -> None:
        """Puts node k's status, plus one, in its two bits of the agent's record."""
        word, at = divmod(k, PER_WORD)
        self.lines.append(f"{pad}_kiln_w{word} |= (_kiln_s{k} + 1) << {2 * at}")

    def emit(self, k: int, pad: str) -> None:
        """Lines that set ``_kiln_s<k>``, node k's status for the agent."""
        node, out = self.walk.nodes[k], self.lines
        if node[0] in ("leaf", "condition"):
            out.append(f"{pad}_kiln_s{k} = {self.calls[node[1]]}")
            self.note(k, pad)
            return
        if node[0] == "kind":
            out.append(
                f"{pad}_kiln_s{k} = 1 if {column('kind')}[{ROW}] == {KIND.format(node[1])} else 0"
            )
            self.note(k, pad)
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
        self.note(k, pad)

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

    Every leaf, condition and halt hook, and the step, takes them in the same order, each as
    many of the first ones as it needs.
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
                "different arguments; the leaves of a tree (and its class's step) take run's "
                "arguments in the same order, each as many of the first ones as it needs, such "
                f"as {_name(part)}({fix})"
            )
    return longest.params


def _call(j: int, part: Step) -> str:
    """The tick's call of part ``j``, given the row and what it reads."""
    own = len(part.params)
    names = part.passed[: len(part.passed) - own] + [ARG.format(k) for k in range(own)]
    # The row as a new value: numba refuses a function inlined twice into the all-cores
    # loop whose parameter is the loop's own index (_rewrite._passed_row).
    return _rewrite.call(PART.format(j), [f"{ROW} + 0", *names], (part.passed or [ROW])[-1])


def make(cls: type, root: _Node, debug: bool, step: types.FunctionType | None = None) -> Step:
    """The class's tree as a step for one agent: its leaves rewritten, its tick generated.

    Args:
        cls: The class whose ``tree`` it is.
        root: The tree's root node.
        debug: Whether it runs as plain Python.
        step: The class's ``step``, if it has one: the tick calls it after the root.

    Returns:
        The tree as a ``Step``, whose ``one`` ticks it for one agent and whose ``parts``
        are the rewritten leaves, conditions and halt hooks, then the step.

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
    if step is not None:  # called after the root: the tree decides, the step moves
        parts.append(_rewrite.rewrite(step, owner, debug, alone=False))
    where = f"{cls.__qualname__}.tree ({path})"
    declared = next((vars(b)["kinds"] for b in cls.__mro__ if "kinds" in vars(b)), None)
    for kind in walk.kinds:
        if declared is not None and kind not in declared:
            raise ValueError(
                f"{where}: is_kind({kind!r}) names a kind {cls.__qualname__} doesn't have; "
                f"its kinds are {list(declared)}"
            )
    params = _arguments(parts, where)
    deposits: dict[str, list[tuple[int, str]]] = {}
    uses = collections.Counter(
        j
        for node in walk.nodes
        if node[0] in ("leaf", "condition")
        for j in node[1:]
        if j is not None
    )
    for j, part in enumerate(parts):  # a site's records are numbered in its part
        if part.deposits and uses[j] > 1:
            line, text = next(iter(part.deposits.values()))[0]
            raise TypeError(
                f"{part.where}, line {line}: `{text}` is in {_name(part)}, which the tree "
                "calls from more than one node; a part of a tree that deposits is used once"
            )
        for name, sites in part.deposits.items():
            if name in deposits:
                (line, text), (again, other) = deposits[name][0], sites[0]
                raise TypeError(
                    f"{part.where}, line {again}: `{other}` deposits into {name}, which "
                    f"another part of the tree deposits into too (line {line}, `{text}`); in "
                    "a tree, one leaf, condition, halt hook or the step deposits into a field"
                )
            deposits[name] = sites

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
    record = record_field(owner)
    fields.append(record)
    olds, ages = union(p.olds for p in parts), union(p.ages for p in parts)
    neighbours = any(p.neighbours for p in parts)
    reach = any(p.reach for p in parts)
    drawer = next((p for p in parts if p.drawn is not None), None)
    extras = (OUT, *(KIND.format(m) for m in range(len(walk.kinds))))
    # What the leaves store into, by the tick's names: a leaf's k-th parameter is ARG k.
    stored = sorted({
        ARG.format(p.params.index(name)) if name in p.params else name
        for p in parts for name in p.stored
    })  # fmt: skip
    passed = [
        *((DONE,) if stored else ()),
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
    if step is not None:
        source.lines.append(f"    {calls[-1]}")
    start = [f"    {DRAW}[{ROW}] = 0"] if drawer is not None else []  # the leaves count on
    # What every node returned for the agent, for the overlay: each status a node returns
    # goes into the agent's words as it is known, and the words into its row at the end.
    words = range(words_for(len(walk.nodes)))
    start += [f"    _kiln_w{j} = 0" for j in words]
    seen = [f"    {column(record)}[{ROW}, {j}] = _kiln_w{j}" for j in words]
    body = (*start, *source.lines, *seen, f"    {OUT}[{ROW}] = _kiln_s0")
    text = "\n".join([f"def {TICK}({', '.join([ROW, *passed])}):", *body])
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
        nests=any(p.nests for p in parts),
        parts=tuple(parts),
        extras=extras,
        state=state,
        width=walk.width,
        record=record,
        layout=tuple(walk.layout),
        kinds=tuple(walk.kinds),
        digest=hashlib.sha1(rewritten.encode()).hexdigest()[:12],
        tick=body,
        stored=tuple(stored),
        deposits=deposits,
    )
    link(tick)
    return tick


def link(tree: Step) -> None:
    """Gives the tick the parts as they are now, as plain Python: ``tree.one``.

    It runs in debug mode, and to find an error's line; compiled, the loop runs the
    tick's lines itself (``_compile``).
    """
    space = {"__name__": tree.one.__globals__["__name__"]}
    for j, part in enumerate(tree.parts):
        space[PART.format(j)] = part.one
    tree.one = types.FunctionType(tree.one.__code__, space, tree.where.split(" (")[0])
