"""An agent class's ``step``, rewritten as the function of one agent of a population.

``self`` is not an object: ``self.energy`` reads row ``i`` of the population's ``energy``
and ``self.pos[0]`` reads ``pos[i, 0]``. In ``for other in self.neighbours:``, ``other``
is a neighbour's row: ``other.vel`` reads a read-only copy of ``vel`` taken when the run
began, so every agent sees the others as they were, and ``other.distance`` how far away it
was sensed. ``agents.seek(self, target, max_speed)`` and the other steering functions
called with ``self`` first become calls of their versions for one agent (``_one``), given
the agent's row and the columns they read, and so do ``food.sample(point)`` and
``food.gradient(point)`` on a parameter of the step, given what ``run`` passes for the
``Field``, and ``trail.deposit(point, amount)``, which records the agent's deposit in its
row of the site's records, for ``run`` to add after the loop. A step with
``food.take(point, amount)`` is cut in two at the take, or at its takes from several fields
on consecutive lines (``_halves``, ``Step.rest``): the first half ends recording the
agent's asks and keeping the locals the second half reads, which that half takes as
parameters, after the grants ``run`` shares out between the halves. ``self.random()``
and ``self.normal(mu, sigma)`` become draws (``_rng``) given the run's key, the agent's id
and its row of a counter of draws, which the step sets to 0 as it starts. The step reaches
them through its closure, filled at the first run. The rewritten step takes the row and
the columns it reads as parameters, so ``return`` ends that one agent's step wherever it
is, and a loop (``_compile``) calls it for every agent. Every name the rewrite adds starts
with ``_kiln_``, so it can't clash with the user's names. The step keeps the source's file
and line numbers, so errors point at the line the user wrote, and it reads the module's
globals as they are when it runs, not as they were when the class was made.

Nothing here imports numba: defining a class costs a rewrite, and compiling waits for the
first run.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import inspect
import textwrap
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

from kiln.agents import _checks

ROW = "_kiln_i"  # the agent's row
COUNT = "_kiln_n"  # the number of agents, in the loop
ONE = "_kiln_one"  # the rewritten step, in the loop
REST = "_kiln_rest"  # the second half of a step that takes (Step.rest)
OUTER = "_kiln_steering"  # the function around a step that steers, which holds its closure
SLOT = "_kiln_k"  # the place in the agent's neighbour list
START = "_kiln_start"  # agent i's neighbours are NEIGHBOUR[START[i]:START[i + 1]]
NEIGHBOUR = "_kiln_nbr"
DISTANCE = "_kiln_dist"
LISTS = (START, NEIGHBOUR, DISTANCE)
REACH = "_kiln_reach"  # the radius of the last pop.sense, for separate, align and cohere
KEY = "_kiln_key"  # the run's key for the agents' random draws, taken from run's rng
DRAW = "_kiln_draws"  # (n,): how many draws each agent's step has made so far
DONE = "_kiln_done"  # (n,) int8: each agent's marks, which the loop sets (_compile)
# The mark a compiled step sets at a line of its own that stores into a field or into an
# array passed to run: the agent's row may no longer be as the run found it, which the
# replay that finds an error's line checks (_compile.replay). WROTE says the step may have
# written any of them; WROTE + 1 + k, that the last mark it set was the k-th (Step.taints).
# No mark is set inside a loop, only before it: a field a loop stores into counts as
# written from there to the end of the step, so a later error whose replay reads it is
# said without its line.
WROTE = 3
# The closure variables a tree's leaf returns through: its status, or a condition's bool,
# checked (_tree.status, _tree.test) and turned into 0, 1 or 2.
STATUS = "_kiln_status_of"
TEST = "_kiln_test_of"
ROLES = ("step", "leaf", "condition", "halt")

# What each steering function reads before the user's arguments: a field's column, a
# neighbour's copy (~), or the neighbour lists and the sensed radius.
_MOVES = ("pos", "vel")
_READS = {
    **dict.fromkeys(("seek", "arrive", "flee", "pursue", "evade"), _MOVES),
    **dict.fromkeys(("follow", "follow_path", "contain", "avoid"), _MOVES),
    "drift": ("pos",),
    "wander": ("vel", "draw"),
    "separate": ("pos", "~pos", "lists"),
    "align": ("vel", "~vel", "lists"),
    "cohere": ("pos", "~pos", "lists"),
    "sniff": (*_MOVES, "draw"),
    "blocked": _MOVES,
    "primordial": (*_MOVES, "~pos", "lists"),
}


# What a step reads of a Field passed to run, as outside a step: food.sample(self.pos).
FIELD_READS = ("sample", "gradient")
# And what it adds: trail.deposit(self.pos, amount), recorded per agent, added after the run;
# and takes: food.take(self.pos, amount), where the step is split in two (Step.rest).
FIELD_CALLS = (*FIELD_READS, "deposit", "take")
# What is given a Field, which run passes as arrays: a step's ask is take's first half.
# A Field reaches compiled code as (values, cell width, cell height, wraps), then for one a
# step deposits into or takes from, the deposits' records, then for one it takes from, the
# take's: their places in that tuple.
LAID, ASKED = 4, 5
TAKES_FIELDS = (*FIELD_READS, "deposit", "ask", "sniff", "blocked")
# A take's two halves: the first one's store of the locals the second reads (_one.keep),
# and the second one's grants, the values of the takes (GOT + "_0", ...). The second half's
# loop reads which agents reached the takes, their grants and the store, as int64 and as
# float64.
KEEP = "_kiln_keep"
GOT = "_kiln_got"
REACHED, GOTS, BITS, FLOATS = "_kiln_reached", "_kiln_gots", "_kiln_bits", "_kiln_floats"
# A loop, in which a deposit would be met more often than its records hold.
_LOOPS = (ast.For, ast.While, ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)


# CPython compiles a call of more than 30 arguments (its STACK_USE_GUIDELINE) as f(*args),
# which numba refuses to inline ("Calling a closure with *args is unsupported"). Given its
# last argument by keyword, such a call compiles as f(*args, **kwargs), and numba turns that
# back into a plain call before it inlines it (peep_hole_call_function_ex_to_call_function_kw).
# So the loop and a tree's tick can pass a step any number of arrays.
MOST = 30


def call(function: str, args: list, last: str) -> str:
    """The source of ``function(*args)``, inlinable by numba however many ``args`` there are.

    Args:
        function: The name called.
        args: The arguments, as source. A plain ``list``: beartype (``KILN_TYPECHECK=1``)
            checks one item of a ``list[str]`` picked with Python's ``random``, which ``run``
            must leave as the sketch set it.
        last: The name of the callee's last parameter, which takes ``args[-1]`` by keyword
            when there are more than ``MOST``.
    """
    if len(args) <= MOST:
        return f"{function}({', '.join(args)})"
    return f"{function}({', '.join(args[:-1])}, {last}={args[-1]})"


def column(name: str) -> str:
    """The parameter that holds field ``name``'s column."""
    return f"_kiln_col_{name}"


def old(name: str) -> str:
    """The parameter that holds the read-only copy of field ``name``, for ``other.<name>``."""
    return f"_kiln_old_{name}"


def cell(name: str) -> str:
    """The closure variable that holds steering function ``name``'s version for one agent."""
    return f"_kiln_steer_{name}"


def _passed_row() -> ast.expr:
    """The agent's row as a steering function or a draw takes it: ``_kiln_i + 0``.

    On all cores numba takes a name given the loop's index as another name for it, and
    then refuses ("Overwrite of parallel loop index") a function inlined twice whose
    parameter is given it, once that function holds a loop or a branch: the second
    copy's parameter looks like the first one written over. ``+ 0`` makes the row a new
    value, which compiles to nothing.
    """
    return ast.BinOp(ast.Name(ROW, ast.Load()), ast.Add(), ast.Constant(0))


def age(name: str) -> str:
    """The parameter that holds intent field ``name``'s age, for ``self.intent_age(name)``."""
    return f"_kiln_age_{name}"


def draw_cell(name: str) -> str:
    """The closure variable that holds ``self.<name>()``'s draw, ``random`` or ``normal``."""
    return f"_kiln_rng_{name}"


@dataclass
class Step:
    """A rewritten step, what it reads, and its compiled loop once the first run builds it.

    Attributes:
        one: The rewritten step, one agent's function, with the step's module globals.
        rewritten: Its source, part of the cache key.
        fields: The fields it reads or writes through ``self``, in the order it passes them.
        olds: The fields it reads through a neighbour, ``other.<field>``, likewise.
        neighbours: Whether it loops over ``self.neighbours``.
        lines: Each field's first line through ``self``, for messages.
        passed: The parameters after the row: ``DONE`` if it stores (``stored``), the
            columns, the neighbours' copies, the neighbour lists if it loops over them, then
            the step's own.
        params: The step's own parameters after ``self``, which ``run`` passes.
        me: What the step calls the agent (``self``).
        where: The step's name and file, for messages.
        path: The step's source file.
        first: The line of its ``def``.
        owner: The class's name, part of the loop's name.
        debug: Whether it runs as plain Python.
        kernel: The loop over the agents on one core, built at its first run.
        kernel_cores: The loop on all cores, built at its first run.
        cached: Whether numba keeps the kernel on disk.
        checked: The classes whose fields were checked against this step.
        live: ``one`` as the class made it, reading its module's globals; ``freeze`` copies
            them from it into ``one`` at a run that arms the step.
        armed: The ``agent.rearm`` count the kernels were built under: a run that finds
            it behind arms the step again.
        pinned: What ``pin`` read when the kernels were built (the cache key's part).
        other: What the step calls a neighbour (``other``), if it loops over them.
        old_lines: Each field's first line through a neighbour, for messages.
        tree: The step as the user wrote it, with the file's line numbers, for the checks
            at the first build: the file may have changed since the class was made.
        source: Its lines as the user wrote them, for messages.
        writes: True once the step is known to write into an array passed to ``run``,
            which keeps it on one core.
        parallel: Whether it calls an ``@numba.njit(parallel=True)`` function, which
            keeps it on one core too.
        nests: Whether it writes a tuple of tuples, such as ``((0, 0), (w, h))``, which
            numba's all-cores loop can't build, so it keeps the step on one core too.
        cost: The least seconds per agent of the warm one-core runs of 2,000 agents or more
            timed so far; once three have been, ``run`` moves the step to all cores if a run
            would cost more than a few launches of the threads.
        timed: How many such runs were timed.
        on_cores: Whether ``run`` has moved the step to all cores; it never moves back. A run
            whose population would cost less than that on one core, at the step's measured
            cost per agent, stays on one core.
        warm: Whether the one-core kernel has finished a run since it was last built.
        steers: The steering functions it calls with ``self`` first, whose versions for
            one agent fill its closure at the first run.
        reach: Whether it takes the radius of the last ``pop.sense`` (``separate``,
            ``align`` and ``cohere`` do).
        draws: The draws it makes, ``random`` and ``normal``, whose functions fill its
            closure at the first run.
        drawn: The line of its first random draw (``self.random()``, ``self.normal()``,
            ``agents.wander(self, ...)``), which makes it take the run's key; None if none.
        drawn_call: That draw's call as written, for messages.
        role: What the function is: a ``step``, or a tree's ``leaf``, ``condition`` or
            ``halt`` hook.
        ages: The intent fields whose age it reads, ``self.intent_age("goal")``.
        age_lines: Each one's first line, for messages.
        parts: For a class's tree, the rewritten leaves, conditions and halt hooks it calls,
            in that order; ``one`` is then the tree's tick for one agent (``_tree``).
        extras: For a tree, the parameters after the draws: the root's status per agent,
            then the index of each kind ``is_kind`` names.
        state: For a tree, the population field that holds each composite's running child
            per agent; None if it has no composite.
        width: That field's number of columns, one per composite.
        record: For a tree, the population field that holds what each node returned per
            agent at its last tick, the ``Status`` plus one (0: not reached), for the
            overlay; one column per node.
        layout: For a tree, its nodes in pre-order as ``(depth, name, is a leaf)``.
        kinds: The kinds the tree's ``is_kind`` nodes name, in the order of ``extras``.
        digest: For a tree, a digest of its tick, kept beside ``state`` in the population,
            so another tree's state of the same name is never read as this one's.
        tick: For a tree, the lines of its tick for one agent, which the compiled loop
            runs as its own body (``_compile.loop_source``).
        body: The rewritten step's lines, with the file's line numbers, which the compiled
            loop runs as its own body when that keeps their meaning (``_compile.spliced``).
        stored: The parameters, by their names in ``passed``, whose arrays the step's own
            lines store into. A compiled step that has any takes ``DONE`` first, after the
            row, and marks the agent ``WROTE`` before it stores.
        taints: For a step's mark ``WROTE + 1 + k``, the parameters of ``stored`` it may
            have written by the time of an error: those the lines up to its k-th mark
            store into, and those the lines it didn't mark store into.
        fresh: For a compiled second half, the parameters of ``stored`` it also reads
            (``self.energy += 2.0 * got``): ``run`` keeps a copy of them as the first half
            left them, which the replay that finds an error's line starts from, so it
            doesn't take them as tainted.
        grids: The parameters it reads a ``Field`` through (``food.sample(self.pos)``), each
            with the line and the text of its first such read, for messages: ``run``
            refuses anything but a ``Field`` for them.
        deposits: The parameters it deposits into (``trail.deposit(self.pos, amount)``),
            each with its deposit sites in the order of the source, a line and text each:
            site ``k`` records each agent's point and amounts in row ``k`` of the
            records ``run`` passes with the field, and ``run`` adds them after the loop.
        members: Each parameter's first attribute other than ``sample``, ``gradient``,
            ``deposit`` and ``take`` (line, name, text): ``run`` refuses it on a ``Field``.
        takes: The parameters it takes from (``got = food.take(self.pos, amount)``), in the
            order of the source, each with its take's line and text; the step is then split
            at its takes, and this is its first half, which records each agent's asks and
            keeps its locals (``KEEP``, the one item of ``extras``).
        rest: For a step that takes, its second half: from the takes, given the agent's
            grants (``GOT``) and the locals it reads (``carried``), which ``run`` runs once
            every agent has asked.
        carried: For a second half, the locals of the first half it reads, in order: what
            ``_one.keep`` keeps, after the grants in its parameters (``tail``).
        tail: For a second half, its parameters after the step's own: a grant per take,
            then the carried locals, which its loop gives each agent
            (``_compile.loop_source``).
        loads: For a second half, how its loop reads each carried local back from the store,
            as source, once a run has found their types (``_compile.loads``).
    """

    one: Callable
    rewritten: str
    fields: list[str]
    olds: list[str]
    neighbours: bool
    lines: dict[str, int]
    passed: list[str]
    params: list[str]
    me: str
    where: str
    path: str
    first: int
    owner: str
    debug: bool
    kernel: Callable | None = None
    kernel_cores: Callable | None = None
    cached: bool = False
    checked: set = field(default_factory=set)
    live: Callable | None = None
    armed: int = 0
    pinned: str | None = None
    other: str | None = None
    old_lines: dict[str, int] = field(default_factory=dict)
    tree: ast.FunctionDef | None = None
    source: list[str] = field(default_factory=list)
    writes: bool | None = None
    parallel: bool = False
    nests: bool = False
    cost: float | None = None
    timed: int = 0
    on_cores: bool = False
    warm: bool = False
    steers: tuple[str, ...] = ()
    reach: bool = False
    draws: tuple[str, ...] = ()
    drawn: int | None = None
    drawn_call: str = ""
    role: str = "step"
    ages: list[str] = field(default_factory=list)
    age_lines: dict[str, int] = field(default_factory=dict)
    parts: tuple[Step, ...] = ()
    extras: tuple[str, ...] = ()
    state: str | None = None
    width: int = 0
    record: str | None = None
    layout: tuple[tuple[int, str, bool], ...] = ()
    kinds: tuple[str, ...] = ()
    digest: str = ""
    tick: tuple[str, ...] = ()
    body: tuple[ast.stmt, ...] = ()
    stored: tuple[str, ...] = ()
    taints: tuple[frozenset[str], ...] = ()
    fresh: tuple[str, ...] = ()
    grids: dict[str, tuple[int, str]] = field(default_factory=dict)
    deposits: dict[str, list[tuple[int, str]]] = field(default_factory=dict)
    members: dict[str, tuple[int, str, str]] = field(default_factory=dict)
    takes: dict[str, tuple[int, str]] = field(default_factory=dict)
    rest: Step | None = None
    carried: tuple[str, ...] = ()
    tail: tuple[str, ...] = ()
    loads: tuple[str, ...] = ()


class _Rows(ast.NodeTransformer):
    """Rewrites one agent's step so that ``self.<field>`` reads that agent's row.

    In ``for other in self.neighbours:``, ``other.<field>`` reads the neighbour's row of
    the field's read-only copy, and ``other.distance`` the sensed distance.
    """

    def __init__(
        self,
        me: str,
        where: str,
        top: ast.FunctionDef,
        glob: dict,
        role: str = "step",
        params: tuple[str, ...] = (),
        alone: bool = True,
    ):
        self.me, self.where, self.top, self.glob, self.role = me, where, top, glob, role
        self.params, self.alone = params, alone
        # The takes, as met: each one's field, line, text, and the call it became (_take)
        self.takes: list[tuple[str, int, str, ast.Call]] = []
        # The names the step sets: a parameter read as a Field must keep the Field
        stores = (n for n in ast.walk(top) if isinstance(n, ast.Name))
        self.set = {n.id for n in stores if not isinstance(n.ctx, ast.Load)}
        self.grids: dict[str, tuple[int, str]] = {}
        self.deposits: dict[str, list[tuple[int, str]]] = {}
        # Each parameter's first attribute other than a Field's calls in a step, for run to
        # refuse on a Field (food.values, food.take)
        self.members: dict[str, tuple[int, str, str]] = {}
        for n in ast.walk(top):
            if not (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)):
                continue
            name = n.value.id
            if name in params and n.attr not in FIELD_CALLS:
                if name not in self.members or n.lineno < self.members[name][0]:
                    self.members[name] = (n.lineno, n.attr, ast.unparse(n))
        # The calls inside a loop of the step: a deposit there is refused
        self.looped = {
            id(n)
            for loop in ast.walk(top)
            if isinstance(loop, _LOOPS)
            for n in ast.walk(loop)
            if isinstance(n, ast.Call)
        }
        self.ages: list[str] = []
        self.age_lines: dict[str, int] = {}
        self.fields: list[str] = []
        self.olds: list[str] = []
        self.lines: dict[str, int] = {}
        self.old_lines: dict[str, int] = {}
        self.neighbours = False
        self.reach = False
        self.steers: set[str] = set()
        self.draws: set[str] = set()
        self.drawn: int | None = None
        self.drawn_call = ""
        self.other: str | None = None  # the neighbour's name, inside its loop
        self.them: str | None = None  # and after it, for messages

    def _named(self, node: ast.expr, name: str | None) -> str | None:
        """The attribute if ``node`` is ``<name>.<attribute>``, else None."""
        if (
            name is not None
            and isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == name
        ):
            return node.attr
        return None

    def _field(self, node: ast.expr) -> str | None:
        """The field's name if ``node`` is ``self.<field>``, else None."""
        return self._named(node, self.me)

    def _row(self, name: str, node: ast.expr) -> ast.Name:
        if name == _checks.AGE:
            raise TypeError(
                f"{self.where}, line {node.lineno}: {self.me}.{name} is called with an intent "
                f"field's name, as {self.me}.{name}(\"goal\"); it can't be used on its own"
            )
        if name in _checks.DRAWS:
            raise TypeError(
                f"{self.where}, line {node.lineno}: {self.me}.{name} draws a random number "
                f"when it is called, as {self.me}.{name}(...); it can't be used on its own"
            )
        if name == "neighbours":
            raise TypeError(
                f"{self.where}, line {node.lineno}: {self.me}.neighbours can only be looped "
                f"over, as for other in {self.me}.neighbours: (count them inside the loop)"
            )
        self.lines.setdefault(name, node.lineno)
        if name not in self.fields:
            self.fields.append(name)
        return ast.Name(column(name), ast.Load())

    def _old_row(self, name: str, node: ast.expr, ctx: ast.expr_context) -> ast.Name:
        if isinstance(ctx, (ast.Store, ast.Del)):
            raise TypeError(
                f"{self.where}, line {node.lineno}: an agent changes only itself; "
                f"{self.other}.{name} can be read, not written"
            )
        if name in _checks.METHODS:
            raise TypeError(
                f"{self.where}, line {node.lineno}: an agent draws only its own random "
                f"numbers, {self.me}.{name}(...), not {self.other}'s"
            )
        if name == "neighbours":
            raise TypeError(
                f"{self.where}, line {node.lineno}: neighbours is a name Kiln keeps for "
                f"{self.me}.neighbours; an agent sees only its own neighbours, not "
                f"{self.other}'s"
            )
        self.old_lines.setdefault(name, node.lineno)
        if name not in self.olds:
            self.olds.append(name)
        return ast.Name(old(name), ast.Load())

    def visit_Subscript(self, node):  # self.pos[0] -> col_pos[i, 0]; self.m[a, b] -> m[i, a, b]
        name = self._field(node.value)
        them = self.other
        other = self._named(node.value, them)
        if name is not None:
            table, row = self._row(name, node), ROW
        elif them is not None and other is not None and other != "distance":
            table, row = self._old_row(other, node, node.ctx), them  # old_pos[other, 0]
        else:
            return self.generic_visit(node)
        index = self.visit(node.slice)
        rest = index.elts if isinstance(index, ast.Tuple) else [index]
        at = ast.Tuple([ast.Name(row, ast.Load()), *rest], ast.Load())
        return ast.copy_location(ast.Subscript(table, at, node.ctx), node)

    def visit_Attribute(self, node):  # self.energy -> col_energy[i]; other.vel -> old_vel[other]
        name = self._field(node)
        if name is not None:
            new = ast.Subscript(self._row(name, node), ast.Name(ROW, ast.Load()), node.ctx)
            return ast.copy_location(new, node)
        them = self.other
        other = self._named(node, them)
        if them is None or other is None:
            return self.generic_visit(node)
        if other == "distance":
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                raise TypeError(
                    f"{self.where}, line {node.lineno}: {them}.distance is how far away "
                    "the neighbour was sensed; it can be read, not written"
                )
            table, at = ast.Name(DISTANCE, ast.Load()), ast.Name(SLOT, ast.Load())
        else:
            table, at = self._old_row(other, node, node.ctx), ast.Name(them, ast.Load())
        return ast.copy_location(ast.Subscript(table, at, ast.Load()), node)

    def visit_For(self, node):  # for other in self.neighbours: -> a loop over row i's list
        if self._field(node.iter) != "neighbours":
            return self.generic_visit(node)
        if self.other is not None or not isinstance(node.target, ast.Name):
            raise TypeError(
                f"{self.where}, line {node.lineno}: loop over the neighbours one at a time, "
                f"as for other in {self.me}.neighbours:, and not inside another such loop"
            )
        if node.target.id == self.me:
            raise TypeError(
                f"{self.where}, line {node.lineno}: name the neighbour something other than "
                f"{self.me}, as for other in {self.me}.neighbours:"
            )
        self.neighbours = True
        self.other = node.target.id
        self.them = self.them or self.other  # the first loop's name, for messages
        body = [self.visit(s) for s in node.body]
        self.other = None
        orelse = [self.visit(s) for s in node.orelse]  # runs after the loop, as Python's does
        row = ast.Name(ROW, ast.Load())
        span = ast.Call(
            ast.Name("range", ast.Load()),
            [
                ast.Subscript(ast.Name(START, ast.Load()), row, ast.Load()),
                ast.Subscript(
                    ast.Name(START, ast.Load()),
                    ast.BinOp(row, ast.Add(), ast.Constant(1)),
                    ast.Load(),
                ),
            ],
            [],
        )
        which = ast.Assign(
            [ast.Name(node.target.id, ast.Store())],
            ast.Subscript(ast.Name(NEIGHBOUR, ast.Load()), ast.Name(SLOT, ast.Load()), ast.Load()),
        )
        new = ast.For(ast.Name(SLOT, ast.Store()), span, [which, *body], orelse)
        return ast.fix_missing_locations(ast.copy_location(new, node))

    def _draw_reads(self, node: ast.Call) -> list[ast.expr]:
        """What a draw reads: the run's key, the agent's id, and its count of draws.

        A draw takes the agent's count as its number and counts on, in the order Python
        evaluates the calls, compiled or not. The count is a row of an array, not a local:
        numba can't type a local given a value inside an expression (``:=``).
        """
        if self.drawn is None:
            self.drawn, self.drawn_call = node.lineno, ast.unparse(node)
        ident = ast.Subscript(self._row("id", node), ast.Name(ROW, ast.Load()), ast.Load())
        return [ast.Name(KEY, ast.Load()), ident, ast.Name(DRAW, ast.Load()), _passed_row()]

    def _draw(self, name: str, node: ast.Call) -> ast.Call:
        """``self.random()`` or ``self.normal(mu, sigma)`` as this agent's next draw (``_rng``)."""
        reads = self._draw_reads(node)  # before the arguments are rewritten: it quotes them
        args = [self.visit(a) for a in _checks.draw_call(self.where, self.me, name, node)]
        self.draws.add(name)
        call = ast.Call(ast.Name(draw_cell(name), ast.Load()), [*reads, *args], [])
        return ast.fix_missing_locations(ast.copy_location(call, node))

    def _steer(self, name: str, node: ast.Call) -> ast.Call:
        """``agents.seek(self, ...)`` as ``seek``'s version for this agent's row (``_one``)."""
        _checks.steering_call(self.where, self.me, name, node)
        reads = []
        for what in _READS[name]:
            if what == "lists":  # the neighbour lists, as for other in self.neighbours
                self.neighbours = self.reach = True
                reads += [ast.Name(n, ast.Load()) for n in (*LISTS, REACH)]
            elif what == "draw":  # the agent's next random draw
                reads += self._draw_reads(node)
            elif what.startswith("~"):  # the neighbours' copy, as other.<field> reads it
                if what[1:] not in self.olds:
                    self.olds.append(what[1:])
                reads.append(ast.Name(old(what[1:]), ast.Load()))
            else:
                reads.append(self._row(what, node))
        args = [self.visit(a) for a in node.args[1:]]
        keywords = [ast.keyword(k.arg, self.visit(k.value)) for k in node.keywords]
        if name == "separate" and (len(args) > 1 or any(k.arg == "mask" for k in keywords)):
            name = "separate_masked"
        self.steers.add(name)
        call = ast.Call(ast.Name(cell(name), ast.Load()), [_passed_row(), *reads, *args], keywords)
        return ast.fix_missing_locations(ast.copy_location(call, node))

    def _age(self, node: ast.Call) -> ast.Subscript:
        """``self.intent_age("goal")`` as this agent's row of the field's age, which run passes."""
        name = _checks.age_call(self.where, self.me, node)
        self.age_lines.setdefault(name, node.lineno)
        if name not in self.ages:
            self.ages.append(name)
        new = ast.Subscript(ast.Name(age(name), ast.Load()), ast.Name(ROW, ast.Load()), ast.Load())
        return ast.fix_missing_locations(ast.copy_location(new, node))

    def _grid(self, node: ast.Call) -> ast.Call | None:
        """``food.sample(point)`` or ``food.gradient(point)``, with ``food`` a parameter of
        the step: the ``Field``'s read at the point (``_one``), given what ``run`` passes
        for it; ``trail.deposit(point, amount)``: the agent's deposit, recorded at its site.
        None for any other call; a global's is left to ``_checks.calls``."""
        func = node.func
        if not (
            isinstance(func, ast.Attribute)
            and func.attr in FIELD_CALLS
            and isinstance(func.value, ast.Name)
        ):
            return None
        name, read, at = func.value.id, func.attr, f"{self.where}, line {node.lineno}"
        if name not in self.params and name not in self.set:
            return None  # np.gradient; a Field in a global is refused at the first run
        if name not in self.params or name in self.set:
            what = "set in the step" if name in self.params else "a local"
            raise TypeError(
                f"{at}: `{ast.unparse(node)}`: inside a step, a Field is used through the "
                f"parameter run passes it to, as food in def step({self.me}, ..., food): "
                f"food.{read}(...); {name} is {what}"
            )
        if read == "deposit":
            return self._deposit(name, node)
        if read == "take":
            return self._take(name, node)
        if len(node.args) != 1 or node.keywords or isinstance(node.args[0], ast.Starred):
            raise TypeError(
                f"{at}: `{ast.unparse(node)}`: inside a step, {name}.{read} takes one point, "
                f"as {name}.{read}({self.me}.pos) or {name}.{read}((x, y))"
            )
        self.grids.setdefault(name, (node.lineno, ast.unparse(node)))
        self.steers.add(read)
        point = self.visit(node.args[0])
        new = ast.Call(ast.Name(cell(read), ast.Load()), [ast.Name(name, ast.Load()), point], [])
        return ast.fix_missing_locations(ast.copy_location(new, node))

    def _deposit(self, name: str, node: ast.Call) -> ast.Call:
        """``trail.deposit(point, amount)``: this agent's point and amounts, recorded in its
        row of the next site's records (``_one.deposit``), which ``run`` adds after the loop."""
        at, text = f"{self.where}, line {node.lineno}", ast.unparse(node)
        args = node.args
        if len(args) != 2 or node.keywords or any(isinstance(a, ast.Starred) for a in args):
            raise TypeError(
                f"{at}: `{text}`: inside a step, {name}.deposit takes one point and the "
                f"amount the agent leaves there, as {name}.deposit({self.me}.pos, 1.0)"
            )
        if id(node) in self.looped:
            raise TypeError(
                f"{at}: `{text}` is inside a loop; a step deposits once per line, as Kiln "
                "keeps one point and amount per agent for each deposit it writes, and adds them "
                "after the run: add up the amount in the loop and deposit it once, after it"
            )
        self.grids.setdefault(name, (node.lineno, text))
        sites = self.deposits.setdefault(name, [])
        sites.append((node.lineno, text))
        self.steers.add("deposit")
        point, amount = self.visit(args[0]), self.visit(args[1])
        site = ast.Constant(len(sites) - 1)
        new = ast.Call(
            ast.Name(cell("deposit"), ast.Load()),
            [ast.Name(name, ast.Load()), point, amount, _passed_row(), site],
            [],
        )
        return ast.fix_missing_locations(ast.copy_location(new, node))

    def _take(self, name: str, node: ast.Call) -> ast.Call:
        """``food.take(point, amount)``: the first half's end, which records this agent's point
        and ask (``_one.ask``); ``rewrite`` splits the step there (``Step.rest``)."""
        at, text = f"{self.where}, line {node.lineno}", ast.unparse(node)
        args = node.args
        if len(args) != 2 or node.keywords or any(isinstance(a, ast.Starred) for a in args):
            raise TypeError(
                f"{at}: `{text}`: inside a step, {name}.take takes one point and the amount "
                f"the agent asks for, as {name}.take({self.me}.pos, 1.0)"
            )
        if self.role != "step" or not self.alone:
            raise TypeError(
                f"{at}: `{text}`: a take is shared out between every agent's ask, so Kiln "
                "stops each agent's step at it; a tree's tick doesn't stop, so a class with a "
                f"tree takes between runs, as {name}.take(pop.pos, amount)"
            )
        before = next((t for t in self.takes if t[0] == name), None)
        if before is not None:
            raise TypeError(
                f"{at}: `{text}`: a step takes once from a field, and this one takes from "
                f"{name} on line {before[1]} already (`{before[2]}`); add up what the agent "
                "asks for and take it once"
            )
        self.grids.setdefault(name, (node.lineno, text))
        self.steers.add("ask")
        point, amount = self.visit(args[0]), self.visit(args[1])
        new = ast.Call(
            ast.Name(cell("ask"), ast.Load()),
            [ast.Name(name, ast.Load()), point, amount, _passed_row()],
            [],
        )
        new = ast.fix_missing_locations(ast.copy_location(new, node))
        self.takes.append((name, node.lineno, text, new))
        return new

    def visit_Call(self, node):  # f(self): name the call, which is where the mistake is
        grid = self._grid(node)
        if grid is not None:  # food.sample(self.pos)
            return grid
        draw = self._field(node.func)
        if draw in _checks.DRAWS:  # self.random(), self.normal(mu, sigma)
            return self._draw(draw, node)
        if draw == _checks.AGE:  # self.intent_age("goal")
            return self._age(node)
        passed = [*node.args, *(k.value for k in node.keywords)]
        if any(isinstance(a, ast.Name) and a.id == self.me for a in passed):
            name = _checks.steering(node.func, self.glob)
            if name is not None:  # agents.seek(self, ...): this agent's force
                return self._steer(name, node)
            raise TypeError(_checks.passes_self(self.where, self.me, node, self.glob))
        return self.generic_visit(node)

    def visit_Name(self, node):  # what is left of self, or of other, once fields are rewritten
        them = self.other
        if them is not None and node.id == them:  # other.<field> never gets here
            what = "rebound" if isinstance(node.ctx, (ast.Store, ast.Del)) else "used on its own"
            raise TypeError(
                f"{self.where}, line {node.lineno}: {them} is a neighbour, and can't be "
                f"{what}: it stands for the neighbour's row, which changes when agents are "
                f"killed. Read its fields ({them}.pos, {them}.distance), and keep {them}.id "
                "to remember it"
            )
        if node.id == self.me:
            raise TypeError(_checks.bare_self(self.where, node.lineno, self.me))
        return node

    def visit_Return(self, node):
        if self.role in ("leaf", "condition"):  # its status, checked as it is returned
            _checks.returned(self.where, self.me, self.role, node, self.glob)
            value = self.visit(cast(ast.expr, node.value))  # returned() refused None
            through = STATUS if self.role == "leaf" else TEST
            node.value = ast.copy_location(
                ast.Call(ast.Name(through, ast.Load()), [value], []), value
            )
            return ast.fix_missing_locations(node)
        if node.value is not None:
            what = "step returns nothing" if self.role == "step" else "a halt hook returns nothing"
            raise TypeError(
                f"{self.where}, line {node.lineno}: {what}; "
                f"write the result to a field instead, such as {self.me}.result = ..."
            )
        return node

    def _inner(self, node):  # a function inside step is left as it is, but can't use self
        message = _checks.self_in_function(self.where, node, self.me)
        if message:
            raise TypeError(message)
        return node

    def visit_FunctionDef(self, node):  # a helper inside step keeps its own returns
        return self.generic_visit(node) if node is self.top else self._inner(node)

    def visit_AsyncFunctionDef(self, node):
        return self._inner(node)

    def visit_Lambda(self, node):
        return self._inner(node)

    def visit_GeneratorExp(self, node):  # numba compiles a generator only as a closure
        draw = _checks.draws_in(node, self.me)
        if draw is not None:
            raise TypeError(
                f"{self.where}, line {draw[0]}: a compiled step can't draw {self.me}."
                f"{draw[1]}() in a generator expression; make it a list, as "
                f"sum([{self.me}.random() for _ in range(3)])"
            )
        return self.generic_visit(node)


def _plain_parameters(fn: ast.FunctionDef, where: str, role: str = "step") -> list[str]:
    a = fn.args
    if a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg or a.defaults or fn.decorator_list:
        name = fn.name if role == "step" else "a leaf" if role != "halt" else "a halt hook"
        raise TypeError(
            f"{where}: {name} takes plain parameters, such as {fn.name}(self, dt, fx, fy), "
            "with no defaults, *args, keyword-only parameters or decorators"
        )
    if not a.args:
        raise TypeError(f"{where}: {fn.name} takes the agent first, as {fn.name}(self, ...)")
    return [p.arg for p in a.args]


def _ends(body: list[ast.stmt]) -> bool:
    """Whether running ``body`` always ends in a ``return`` or a ``raise``, on every path."""
    if not body:
        return False
    last = body[-1]
    if isinstance(last, (ast.Return, ast.Raise)):
        return True
    if isinstance(last, ast.If):
        return _ends(last.body) and _ends(last.orelse)
    if isinstance(last, ast.While):  # while True: with no break of its own never falls out
        forever = isinstance(last.test, ast.Constant) and bool(last.test.value)
        return forever and not any(isinstance(n, ast.Break) for n in _own(last.body))
    if isinstance(last, ast.With):
        return _ends(last.body)
    if isinstance(last, ast.Try):
        if last.finalbody and _ends(last.finalbody):
            return True
        ok = _ends(last.orelse) if last.orelse else _ends(last.body)
        return ok and all(_ends(h.body) for h in last.handlers)
    if isinstance(last, ast.Match):
        last_case = last.cases[-1].pattern if last.cases else None  # case _: catches all
        whole = isinstance(last_case, ast.MatchAs) and last_case.pattern is None
        return whole and all(_ends(c.body) for c in last.cases)
    return False


def _own(body: list[ast.stmt]):
    """The statements of ``body`` and those nested in it, not inside a loop or a function."""
    for node in body:
        yield node
        if isinstance(node, (ast.For, ast.While, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for value in ast.iter_child_nodes(node):
            if isinstance(value, ast.stmt):
                yield from _own([value])
            elif isinstance(value, (ast.ExceptHandler, ast.match_case)):
                yield from _own(value.body)


def _nests(fn: ast.FunctionDef) -> bool:
    """Whether ``fn`` writes a tuple holding a tuple, such as ``((0, 0), (w, h))``.

    numba's all-cores loop takes the tuples built in its body for array shapes, and fails
    on one that holds tuples ("tuple index out of range", "Dimension mismatch"); a module
    constant or a numpy array holding the same numbers is fine.
    """
    return any(
        isinstance(node, ast.Tuple)
        and isinstance(node.ctx, ast.Load)
        and any(isinstance(v, ast.Tuple) for v in node.elts)
        for node in ast.walk(fn)
    )


def _root(target: ast.expr) -> str | None:
    """The name a store writes into: ``arr`` for ``arr[i]``, ``arr[0][i]`` or ``arr.real[i]``."""
    while isinstance(target, (ast.Subscript, ast.Attribute, ast.Starred)):
        target = target.value
    return target.id if isinstance(target, ast.Name) else None


def _writes(node: ast.AST, tables: set) -> set:
    """The ``tables`` that ``node``'s lines store into through a subscript (``col_x[i] = 1``)."""
    return {
        name
        for n in ast.walk(node)
        if isinstance(n, ast.Subscript)
        and isinstance(n.ctx, ast.Store)
        and (name := _root(n)) in tables
    }


def _mark(body: list, tables: set, units: list, marked: bool, numbered: bool) -> bool:
    """Sets the ``WROTE`` mark at each line of ``body`` that stores into ``tables``.

    Just after a line that stores once, which stores nothing if it raises (``self.x +=
    arr[i]``), so an agent whose error is in it is replayed as it started; just before a
    line that stores more than once, or holds a loop, so no mark is set in a loop. Not
    where a mark is set on every path already: a step that writes five fields marks once.
    An ``if`` gets a mark in each branch that stores. ``units`` gets, in the order of the
    lines, each storing line's tables and its mark's number, or None if it has none (or
    only ``WROTE``), for ``Step.taints``.

    Returns:
        Whether a mark is set on every path through ``body``.
    """
    out = []
    for line in body:
        names = _writes(line, tables)
        if not names:
            out.append(line)
        elif marked:
            units.append((names, None))
            out.append(line)
        elif isinstance(line, ast.If):  # the test can't store: marks in the branches
            in_body = _mark(line.body, tables, units, False, numbered)
            marked = _mark(line.orelse, tables, units, False, numbered) and in_body
            out.append(line)
        else:
            k = sum(site is not None for _, site in units)
            value = WROTE + 1 + k if numbered and WROTE + 1 + k <= 127 else WROTE  # int8
            mine = ast.Subscript(ast.Name(DONE, ast.Load()), ast.Name(ROW, ast.Load()), ast.Store())
            mark = ast.copy_location(ast.Assign([mine], ast.Constant(value)), line)
            stores = [n for n in ast.walk(line) if isinstance(n, ast.Subscript)
                      and isinstance(n.ctx, ast.Store)]  # fmt: skip
            once = (  # not `a[i] = b, c = v`, whose second target may raise after a[i] stored
                isinstance(line, (ast.Assign, ast.AugAssign, ast.AnnAssign))
                and len(getattr(line, "targets", [line])) == 1
                and len(stores) == 1
            )
            out += [line, mark] if once else [mark, line]
            ast.fix_missing_locations(mark)
            units.append((names, k if value > WROTE else None))
            marked = True
    body[:] = out
    return marked


def _taints(units: list) -> tuple[frozenset[str], ...]:
    """For each numbered mark, what the step may have written once it is the last one set."""
    out = []
    for at, (_, site) in enumerate(units):
        if site is not None:  # the lines up to it, and those after it that set no mark
            names = [n for n, _ in units[: at + 1]] + [n for n, s in units[at + 1 :] if s is None]
            out.append(frozenset().union(*names))
    return tuple(out)


_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)


def _targets(target: ast.expr) -> set:
    """The names an assignment's target binds: ``x``, ``x, y``, ``[x, *rest]``."""
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*map(_targets, target.elts))
    if isinstance(target, ast.Starred):
        return _targets(target.value)
    return set()


def _bound(node: ast.AST) -> set:
    """The names ``node`` binds in the step's own scope: not a comprehension's or a lambda's."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, (ast.Lambda, *_COMPREHENSIONS)):
        return {n.target.id for n in ast.walk(node) if isinstance(n, ast.NamedExpr)}
    names = {node.id} if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) else set()
    if isinstance(node, ast.ExceptHandler) and node.name:
        names.add(node.name)
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        names |= {(a.asname or a.name).split(".")[0] for a in node.names}
    return names.union(*map(_bound, ast.iter_child_nodes(node)))


def _reads(node: ast.AST) -> set:
    """The names ``node`` reads, but not a comprehension's or a lambda's own."""
    if isinstance(node, ast.Name):
        return {node.id} if isinstance(node.ctx, ast.Load) else set()
    if isinstance(node, _COMPREHENSIONS):
        own = set().union(*(_targets(g.target) for g in node.generators))
        inner = set().union(*map(_reads, ast.iter_child_nodes(node)))
        return _reads(node.generators[0].iter) | (inner - own)
    if isinstance(node, ast.Lambda):
        return _reads(node.body) - {a.arg for a in node.args.args}
    return set().union(*map(_reads, ast.iter_child_nodes(node)))


def _live(body: list, assigned: set) -> set:
    """The names ``body`` may read before it sets them, given ``assigned`` set already."""
    live: set = set()
    for node in body:
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            read = _reads(node.value) if node.value is not None else set()
            read |= set().union(*map(_reads, targets))  # a[i] = ... reads a and i
            if isinstance(node, ast.AugAssign):  # x += 1 reads x
                read |= _targets(node.target)
            live |= read - assigned
            if node.value is not None:
                assigned |= set().union(*map(_targets, targets))
        elif isinstance(node, ast.If):
            live |= _reads(node.test) - assigned
            one, two = set(assigned), set(assigned)
            live |= _live(node.body, one) | _live(node.orelse, two)
            assigned |= one & two
        elif isinstance(node, ast.For):
            live |= _reads(node.iter) - assigned
            live |= _live(node.body, assigned | _targets(node.target))
            live |= _live(node.orelse, set(assigned))
        elif isinstance(node, ast.While):
            live |= _reads(node.test) - assigned
            live |= _live(node.body, set(assigned)) | _live(node.orelse, set(assigned))
        else:
            live |= _reads(node) - assigned
    return live


def _sure(body: list, assigned: set) -> set | None:
    """The names set on every path that runs past ``body``; None if none does."""
    for node in body:
        if isinstance(node, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            return None
        if isinstance(node, ast.If):
            one, two = _sure(node.body, set(assigned)), _sure(node.orelse, set(assigned))
            if one is None or two is None:  # a branch that ends: the other's, or none
                if one is None and two is None:
                    return None
                assigned = cast(set, two if one is None else one)
            else:
                assigned = one & two
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            if node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                assigned |= set().union(*map(_targets, targets))
        elif isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom)):
            assigned |= _bound(node)
        # a loop may run no time, a try may stop anywhere: what they set isn't sure
    return assigned


_HELD = {
    ast.If: "inside an if",
    ast.For: "inside a loop",
    ast.While: "inside a loop",
    ast.With: "inside a with",
    ast.Try: "inside a try",
    ast.Match: "inside a match",
}


def _path(value: ast.expr, made: ast.Call) -> bool:
    """Whether ``made`` is ``value`` or reached from it through arithmetic only (``2.0 * x``,
    ``-x``), with nothing else on the way that calls, draws or binds: the line's other terms
    may then be worked out after the take, in the second half."""
    if value is made:
        return True
    if isinstance(value, ast.UnaryOp):
        return _path(value.operand, made)
    if not isinstance(value, ast.BinOp):
        return False
    inside, other = (value.left, value.right)
    if not any(n is made for n in ast.walk(inside)):
        inside, other = other, inside
    plain = not any(isinstance(n, (ast.Call, ast.NamedExpr, ast.Await)) for n in ast.walk(other))
    return plain and _path(inside, made)


def _written(target: ast.expr | None) -> set:
    """The names an assignment's target writes: ``x``, ``x, y``, or the array of ``a[i]``."""
    if target is None:
        return set()
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*map(_written, target.elts))
    if isinstance(target, ast.Starred):
        return _written(target.value)
    root = _root(target)
    return {root} if root is not None else set()


_COLUMN = column("")
# What hands back a view of the array it is called on or given: v.reshape(2), np.asarray(v)
_VIEWING = ("view", "reshape", "ravel", "squeeze", "transpose", "swapaxes", "asarray")


def _seen(name: str, me: str) -> str:
    """A rewritten name as the step wrote it: ``self.vel`` for ``_kiln_col_vel``."""
    return f"{me}.{name[len(_COLUMN) :]}" if name.startswith(_COLUMN) else name


def _viewed(value: ast.expr, views: dict, tupled: set) -> set:
    """The columns ``value`` may be a view of, given each local's (``views``) and the locals
    bound to a tuple (``tupled``): ``self.vel`` and ``self.vel[:1]`` are, ``self.vel[0]``
    and ``self.energy`` are numbers (a class's own fields are numbers; pos and vel, rows)."""
    if isinstance(value, ast.Name):
        return views.get(value.id, set())
    if isinstance(value, (ast.Tuple, ast.List)):
        return set().union(*(_viewed(e, views, tupled) for e in value.elts))
    if isinstance(value, (ast.Starred, ast.NamedExpr)):
        return _viewed(value.value, views, tupled)
    if isinstance(value, ast.IfExp):
        return _viewed(value.body, views, tupled) | _viewed(value.orelse, views, tupled)
    if isinstance(value, ast.BoolOp):
        return set().union(*(_viewed(e, views, tupled) for e in value.values))
    if isinstance(value, ast.Attribute):  # v.T
        return _viewed(value.value, views, tupled) if value.attr in ("T", "real", "imag") else set()
    if isinstance(value, ast.Call):
        f = value.func
        if not (isinstance(f, ast.Attribute) and f.attr in _VIEWING):
            return set()
        on = [] if isinstance(f.value, ast.Name) and f.value.id not in views else [f.value]
        return set().union(*(_viewed(e, views, tupled) for e in [*on, *value.args]))
    if not isinstance(value, ast.Subscript):
        return set()
    index = value.slice.elts if isinstance(value.slice, ast.Tuple) else [value.slice]
    sliced = any(
        isinstance(i, ast.Slice) or (isinstance(i, ast.Constant) and i.value in (None, ...))
        for i in index
    )
    inner = value.value
    if isinstance(inner, ast.Name) and inner.id.startswith(_COLUMN):  # col_vel[i], col_vel[i, 0]
        whole = len(index) == 1 and inner.id[len(_COLUMN) :] in _MOVES
        return {inner.id} if whole or sliced else set()
    if sliced or (isinstance(inner, ast.Name) and inner.id in tupled):  # v[:1]; (v, w)[0]
        return _viewed(inner, views, tupled)
    return set()  # v[0] of a row: a number


def _views(body: list) -> dict:
    """Each local ``body`` binds to what may be a view of columns, anywhere in it: those
    columns (``v = self.vel``, ``a, b = self.vel, self.pos``, ``w = v[:1]``)."""
    views: dict = {}
    tupled: set = set()
    binds = []  # (target, value) pairs
    for node in (n for s in body for n in ast.walk(s)):
        if isinstance(node, ast.Assign):
            binds += [(t, node.value) for t in node.targets]
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            binds.append((node.target, node.value))
        elif isinstance(node, ast.For) and isinstance(node.iter, (ast.Tuple, ast.List)):
            binds += [(node.target, e) for e in node.iter.elts]  # for v in (self.vel, w):
    for target, value in binds:
        if isinstance(target, ast.Name) and isinstance(value, (ast.Tuple, ast.List)):
            tupled.add(target.id)
    grew = True
    while grew:  # a view of a view, bound in any order: until nothing more is found
        grew = False
        pairs = list(binds)
        while pairs:
            target, value = pairs.pop()
            if isinstance(target, (ast.Tuple, ast.List)):
                if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts):
                    pairs += zip(target.elts, value.elts, strict=True)
                elif isinstance(value, ast.Name) and value.id in tupled:  # a, b = t
                    pairs += [(t, value) for t in target.elts]
                continue
            if isinstance(target, ast.Starred):
                continue  # *rest = ...: a list of numbers
            if isinstance(target, ast.Name):
                seen = _viewed(value, views, tupled)
                if not seen <= views.get(target.id, set()):
                    views[target.id] = views.get(target.id, set()) | seen
                    grew = True
    return views


def _halves(
    fn: ast.FunctionDef, rows: _Rows, where: str, extra: list
) -> tuple[ast.FunctionDef, list[str]]:
    """Splits a rewritten step that takes at its takes, on consecutive lines of its top level:
    ``fn`` keeps the lines before them and ends recording the agent's asks and keeping its
    locals; the second half, returned with the locals it reads from the first
    (``carried``), starts with the takes' lines, each given its grant (``GOT_<k>``).

    Raises:
        TypeError: If a take isn't on a line of its own at the step's top level, the takes
            aren't next to each other, one's point or amount reads another's grant, the step
            writes into an array passed to run, or a local the second half reads may be unset
            where an agent reaches the takes.
    """
    me = rows.me
    at_take = [f"{where}, line {line}" for _, line, _, _ in rows.takes]
    lines: list[int] = []
    views: dict = {}
    for t, ((name, _, text, made), at) in enumerate(zip(rows.takes, at_take, strict=True)):
        k = next(j for j, s in enumerate(fn.body) if any(n is made for n in ast.walk(s)))
        held = fn.body[k]
        targets = held.targets if isinstance(held, ast.Assign) else [getattr(held, "target", None)]
        alone = (
            isinstance(held, (ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign))
            and held.value is not None
            and _path(held.value, made)
            and len(targets) == 1
            and not any(isinstance(n, ast.Call) for t in targets if t for n in ast.walk(t))
        )
        if not alone:
            kind = next((w for t, w in _HELD.items() if isinstance(held, t)), None)
            if kind is None and hasattr(ast, "TryStar") and isinstance(held, ast.TryStar):
                kind = "inside a try"
            raise TypeError(
                f"{at}: `{text}` is {kind or 'part of a longer line'}; a step takes on a line "
                f"of its own, at its top level, as got = {name}.take({me}.pos, bite), then uses "
                f"got on the next line, or as {me}.energy += 2.0 * {name}.take({me}.pos, bite): "
                "Kiln stops every agent's step there until all of them have asked. To take only "
                f"sometimes, ask for 0, as {name}.take({me}.pos, bite if hungry else 0.0)"
            )
        if lines and k != lines[-1] + 1:
            raise TypeError(
                f"{at}: `{text}` isn't next to the take on line {rows.takes[t - 1][1]}; Kiln "
                "stops every agent's step at its takes, all at once: put the takes next to "
                "each other, on consecutive lines"
            )
        if len(lines) == 1:  # the locals before the takes that may be views of a column
            views = _views(fn.body[: lines[0]])
        given: dict[str, int] = {}  # what the takes before this one write: each one's line
        for j, (_, line, _, _) in zip(lines, rows.takes, strict=False):
            for g in _written(_target(fn.body[j])):  # v[0] += ... writes self.vel too
                given.update(dict.fromkeys({g, *views.get(g, ())} - given.keys(), line))
        args = _reads(ast.Tuple(made.args[1:3], ast.Load()))
        read = sorted(args & given.keys())
        seen = sorted(a for a in args if views.get(a, set()) & given.keys())
        if read or seen:
            if read:
                does = "writes" if read[0].startswith(_COLUMN) else "gives"
                what = f"{_seen(read[0], me)}, which the take on line {given[read[0]]} {does}"
            else:
                col = sorted(views[seen[0]] & given.keys())[0]
                what = (
                    f"{seen[0]}, a view of {_seen(col, me)}, which the take on line "
                    f"{given[col]} writes"
                )
            raise TypeError(
                f"{at}: `{text}` reads {what}; Kiln shares out a step's takes all at once, so "
                "one's point and amount can't use another's grant: work them out from what "
                f"the agent had before the takes, as numbers (vx = {me}.vel[0])"
            )
        lines.append(k)
    written = sorted(_writes(fn, set(extra)))
    if written:
        raise TypeError(
            f"{where}: the step takes from {rows.takes[0][0]}, and writes into "
            f"{', '.join(written)}, passed to run; a step that writes into an array passed to "
            "run runs on one core, in order, which a step that takes can't: every agent asks "
            "before any gets. Keep what it writes in a field of the class"
        )
    first = fn.body[: lines[0]]
    rest: list[ast.stmt] = []
    for t, ((_, _, _, made), k) in enumerate(zip(rows.takes, lines, strict=True)):
        held = fn.body[k]
        if isinstance(held, (ast.Assign, ast.AugAssign, ast.AnnAssign)):  # else a bare take
            got = ast.copy_location(ast.Name(f"{GOT}_{t}", ast.Load()), made)
            held.value = _replaced(cast(ast.expr, held.value), made, got)
            rest.append(held)
    rest += fn.body[lines[-1] + 1 :]
    bound = set().union(*map(_bound, first))
    carried = sorted(_live(rest, set()) & bound)
    sure = _sure(first, set(extra))
    unsure = [c for c in carried if sure is not None and c not in sure]
    if unsure:
        name, text, at = unsure[0], rows.takes[0][2], at_take[0]
        walrus = any(
            isinstance(n, ast.NamedExpr) and n.target.id == name for s in first for n in ast.walk(s)
        )
        how = (
            f"is set with := before it, which Kiln doesn't follow to the take; set {name} on a "
            f"line of its own, as {name} = ..., before the take"
            if walrus
            else f"an agent may reach the take without it set; set {name} on every path "
            "before the take"
        )
        raise TypeError(f"{at}: `{text}`: {name} is read after the take, and {how}")
    if carried:
        rows.steers.add("keep")
    # One call per local: a tuple holding a tuple, as the locals' tuple would, trips the
    # all-cores loop (_nests)
    kept = [
        ast.Expr(
            ast.Call(
                ast.Name(cell("keep"), ast.Load()),
                [
                    ast.Name(KEEP, ast.Load()),
                    _passed_row(),
                    ast.Constant(j),
                    ast.Name(c, ast.Load()),
                    ast.Constant(c),
                ],
                [],
            )
        )
        for j, c in enumerate(carried)
    ]
    last = fn.body[lines[-1]]
    asks = [ast.copy_location(ast.Expr(made), fn.body[k])
            for (_, _, _, made), k in zip(rows.takes, lines, strict=True)]  # fmt: skip
    ends = [*asks, *(ast.copy_location(e, last) for e in kept)]
    fn.body = [*first, *(ast.fix_missing_locations(e) for e in ends)]
    second = copy.copy(fn)  # its args and name are set with the first half's
    second.body = rest or [ast.copy_location(ast.Pass(), last)]
    return second, carried


def _read_stored(body: list, stored: set) -> tuple[str, ...]:
    """The arrays of ``stored`` that ``body`` reads too: all but those only stored into, as
    ``col_x[i] = 1.0`` (``col_x[i] += 1.0`` reads it)."""
    only = set()  # the array names of plain assignments' targets
    for node in (n for s in body for n in ast.walk(s)):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            walked = (t for target in targets for t in ast.walk(target))
            stores = (t for t in walked if isinstance(t, ast.Subscript))
            only |= {id(t.value) for t in stores if isinstance(t.ctx, ast.Store)}
    names = (n for s in body for n in ast.walk(s) if isinstance(n, ast.Name))
    return tuple(sorted({n.id for n in names if n.id in stored and id(n) not in only}))


def _target(held: ast.stmt) -> ast.expr | None:
    """The target of a take's line: None for a bare take."""
    if isinstance(held, ast.Assign):
        return held.targets[0]
    return getattr(held, "target", None)


def _replaced(value: ast.expr, made: ast.Call, got: ast.Name) -> ast.expr:
    """``value`` with the take's call ``made`` in it replaced by its grant ``got``."""
    if value is made:
        return got
    for name, child in ast.iter_fields(value):
        if child is made:
            setattr(value, name, got)
        elif isinstance(child, ast.expr):
            _replaced(child, made, got)
    return value


NO_SOURCE = (
    "{where}: Kiln compiles a step from its source, and this class has no source file Kiln "
    "can read (typed at `python -c`, read from stdin or the REPL, or built with exec); put "
    "the class in a .py file or a notebook cell"
)


def rewrite(
    step: types.FunctionType, owner: str, debug: bool, role: str = "step", *, alone: bool = True
) -> Step:
    """The step rewritten as one agent's function; compiling waits for the first run.

    A tree's leaves, conditions and halt hooks are rewritten the same way. A leaf's or a
    condition's ``return value`` gives its status through a check (``STATUS``, ``TEST``);
    their draws count on from the tick's, which sets each agent's count to 0 as it starts,
    and so do a step's that runs after a tree (``alone`` False).

    Args:
        step: The class's ``step`` function, or one of its tree's leaves.
        owner: The class's name.
        debug: Whether the step will run as plain Python.
        role: ``step``, or ``leaf``, ``condition`` or ``halt`` for a tree.
        alone: For a step: whether it runs on its own, counting its draws from 0, or
            after its class's tree, counting on from the leaves'.

    Returns:
        The rewritten step and what it reads.

    Raises:
        TypeError: If the step uses variables of a function around the class or
            ``super()``, takes anything but plain positional parameters, returns a value
            (a leaf or condition: returns nothing, or can end without returning), or uses
            ``self`` as an object: on its own, passed to a call, or inside a function in
            the step.
    """
    path = inspect.getsourcefile(step) or "<step>"
    where = f"{step.__qualname__} ({path})"
    if path.startswith(("<step>", "<string>", "<stdin", "<python-input")):  # no file
        raise TypeError(NO_SOURCE.format(where=step.__qualname__))
    if "__class__" in step.__code__.co_freevars:
        raise TypeError(
            f"{where}: step calls super(), which a compiled step can't; a subclass without "
            "a step of its own runs its base's step, or write the base's lines here"
        )
    if step.__code__.co_freevars:
        # The rewritten step is compiled at module level, where a closure's variables
        # would turn into module globals of the same name.
        raise TypeError(
            f"{where}: step uses {', '.join(step.__code__.co_freevars)} from the function "
            "around the class; make them module globals or pass them to run()"
        )
    try:
        lines, first = inspect.getsourcelines(step)
    except OSError:
        raise TypeError(NO_SOURCE.format(where=step.__qualname__)) from None
    tree = ast.parse(textwrap.dedent("".join(lines)))
    ast.increment_lineno(tree, first - 1)
    fn = tree.body[0]
    if not isinstance(fn, ast.FunctionDef):
        raise TypeError(f"{where}: write {step.__name__} as a def, such as def step(self, dt):")
    returns = role in ("leaf", "condition")
    if returns:  # @agents.leaf made it a node; the function itself is what runs
        fn.decorator_list = []
    me, *extra = _plain_parameters(fn, where, role)
    if returns and not _ends(fn.body):
        what = "its status" if role == "leaf" else "True or False"
        raise TypeError(
            f"{where}, line {fn.end_lineno}: {fn.name} can reach its end without returning "
            f"{what}; end every path with a return, such as "
            + ("return agents.RUNNING" if role == "leaf" else f"return {me}.energy < 0.2")
        )
    written = copy.deepcopy(fn)  # before the rewrite changes it
    _checks.forces(fn, where, me, step.__globals__)
    rows = _Rows(me, where, fn, step.__globals__, role, tuple(extra), alone)
    rows.visit(fn)
    # A step that takes runs in two halves, split at the take: each is a function of its own
    second, carried = _halves(fn, rows, where, extra) if rows.takes else (None, [])
    halves = [fn] if second is None else [fn, second]
    marked: list[tuple[tuple[str, ...], tuple[frozenset[str], ...]]] = []
    for half in halves:
        units: list = []  # plain Python stops at its error, with the line: no marks in debug
        if not debug:
            tables = {*(column(f) for f in rows.fields), *extra}
            _mark(half.body, tables, units, False, role == "step" and alone)
        marked.append((tuple(sorted(set().union(*(names for names, _ in units)))), _taints(units)))
    reads = [
        *(column(f) for f in rows.fields),
        *(old(f) for f in rows.olds),
        *(age(f) for f in rows.ages),
        *(LISTS if rows.neighbours else ()),
        *((REACH,) if rows.reach else ()),
        *((KEY, DRAW) if rows.drawn is not None else ()),
    ]
    # The second half takes a parameter that the first one sets again as a carried local
    shadowed = [p if p not in carried else f"_kiln_shadow_{p}" for p in extra]
    gots = [f"{GOT}_{t}" for t in range(len(rows.takes))]
    tails = [list(extra)] if second is None else [[KEEP, *extra], [*shadowed, *gots, *carried]]
    passes = [
        [*((DONE,) if stored else ()), *reads, *tail]
        for (stored, _), tail in zip(marked, tails, strict=True)
    ]
    for half, passed, name in zip(halves, passes, (ONE, REST), strict=False):
        half.args = ast.arguments(
            posonlyargs=[],
            args=[ast.arg(p) for p in [ROW, *passed]],
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=[],
        )
        half.name, half.returns = name, None  # a return annotation would be evaluated here
    if rows.drawn is not None and role == "step" and alone:  # each step's draws count from 0
        mine = ast.Subscript(ast.Name(DRAW, ast.Load()), ast.Name(ROW, ast.Load()), ast.Store())
        start = ast.Assign([mine], ast.Constant(0))
        fn.body.insert(0, ast.fix_missing_locations(ast.copy_location(start, fn)))
    steers, draws = tuple(sorted(rows.steers)), tuple(sorted(rows.draws))
    cells = [*map(cell, steers), *map(draw_cell, draws)]
    if returns:
        cells.append(STATUS if role == "leaf" else TEST)
    names = [h.name for h in halves]
    made_names = ast.Tuple([ast.Name(n, ast.Load()) for n in names], ast.Load())
    top: list[ast.stmt] = list(halves)
    if cells:  # the steering functions and draws reach the step through its closure, which
        # a step's two halves share (a take is one of them: they always have one)
        source = f"def {OUTER}():\n    {' = '.join(cells)} = None"
        outer = cast(ast.FunctionDef, ast.parse(source).body[0])
        for node in ast.walk(outer):  # at the step's def, like the loop (_compile)
            if isinstance(node, (ast.stmt, ast.expr)):
                node.lineno = node.end_lineno = fn.lineno
        outer.body += [*halves, ast.copy_location(ast.Return(made_names), fn)]
        top = [outer]
    module = ast.fix_missing_locations(ast.Module(top, []))
    scratch: dict = {}
    exec(compile(module, path, "exec"), scratch)
    made = scratch[OUTER]() if OUTER in scratch else (scratch[ONE],)
    # The live module globals, not a copy: a constant set or a helper defined after the
    # class is seen, as a plain function would see it.
    ones = [
        types.FunctionType(m.__code__, step.__globals__, step.__qualname__, None, m.__closure__)
        for m in made
    ]
    made_step = Step(
        one=ones[0],
        rewritten=ast.unparse(fn),
        fields=rows.fields,
        olds=rows.olds,
        neighbours=rows.neighbours,
        lines=rows.lines,
        passed=passes[0],
        params=extra,
        me=me,
        where=where,
        path=path,
        first=first,
        owner=owner,
        debug=debug,
        other=rows.them,
        old_lines=rows.old_lines,
        tree=written,
        source=lines,
        steers=steers,
        reach=rows.reach,
        draws=draws,
        drawn=rows.drawn,
        drawn_call=rows.drawn_call,
        role=role,
        ages=rows.ages,
        age_lines=rows.age_lines,
        nests=_nests(written),
        body=tuple(fn.body),
        stored=marked[0][0],
        taints=marked[0][1],
        grids=rows.grids,
        deposits=rows.deposits,
        members=rows.members,
    )
    if second is None:  # a step that doesn't take
        return made_step
    made_step.extras = (KEEP,)
    made_step.takes = {name: (line, text) for name, line, text, _ in rows.takes}
    made_step.rest = dataclasses.replace(
        made_step,
        one=ones[1],
        rewritten=ast.unparse(second),
        passed=passes[1],
        body=tuple(second.body),
        stored=marked[1][0],
        taints=marked[1][1],
        fresh=_read_stored(second.body, set(marked[1][0])),
        extras=(),
        takes={},
        carried=tuple(carried),
        tail=(*gots, *carried),
        checked=set(),
    )
    return made_step
