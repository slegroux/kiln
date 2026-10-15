"""An agent class's ``step``, rewritten as the function of one agent of a population.

``self`` is not an object: ``self.energy`` reads row ``i`` of the population's ``energy``
and ``self.pos[0]`` reads ``pos[i, 0]``. In ``for other in self.neighbours:``, ``other`` is a
neighbour's row: ``other.vel`` reads a read-only copy of ``vel`` taken when the run began,
so every agent sees the others as they were, and ``other.distance`` how far away it was
sensed. ``agents.seek(self, target, max_speed)`` and the other steering functions called
with ``self`` first become calls of their versions for one agent (``_one``), given the
agent's row and the columns they read; ``self.random()`` and ``self.normal(mu, sigma)``
become draws (``_rng``) given the run's key, the agent's id and its row of a counter of
draws, which the step sets to 0 as it starts. The step reaches them through its
closure, filled at the first run. The rewritten step takes the row and the columns it reads as
parameters, so ``return`` ends that one agent's step wherever it is, and a loop
(``_compile``) calls it for every agent. Every name the rewrite adds starts with
``_kiln_``, so it can't clash with the user's names. The step keeps the source's file and
line numbers, so errors point at the line the user wrote, and it reads the module's
globals as they are when it runs, not as they were when the class was made.

Nothing here imports numba: defining a class costs a rewrite, and compiling waits for the
first run.
"""

from __future__ import annotations

import ast
import copy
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
OUTER = "_kiln_steering"  # the function around a step that steers, which holds its closure
SLOT = "_kiln_k"  # the place in the agent's neighbour list
START = "_kiln_start"  # agent i's neighbours are NEIGHBOUR[START[i]:START[i + 1]]
NEIGHBOUR = "_kiln_nbr"
DISTANCE = "_kiln_dist"
LISTS = (START, NEIGHBOUR, DISTANCE)
REACH = "_kiln_reach"  # the radius of the last pop.sense, for separate, align and cohere
KEY = "_kiln_key"  # the run's key for the agents' random draws, taken from run's rng
DRAW = "_kiln_draws"  # (n,): how many draws each agent's step has made so far

# What each steering function reads before the user's arguments: a field's column, a
# neighbour's copy (~), or the neighbour lists and the sensed radius.
_MOVES = ("pos", "vel")
_READS = {
    **dict.fromkeys(("seek", "arrive", "flee", "pursue", "evade"), _MOVES),
    **dict.fromkeys(("follow", "follow_path", "contain", "avoid"), _MOVES),
    "wander": ("vel", "draw"),
    "separate": ("pos", "~pos", "lists"),
    "align": ("vel", "~vel", "lists"),
    "cohere": ("pos", "~pos", "lists"),
}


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
        passed: The parameters after the row: the columns, the neighbours' copies, the
            neighbour lists if it loops over them, then the step's own.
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
        other: What the step calls a neighbour (``other``), if it loops over them.
        old_lines: Each field's first line through a neighbour, for messages.
        tree: The step as the user wrote it, with the file's line numbers, for the checks
            at the first build: the file may have changed since the class was made.
        source: Its lines as the user wrote them, for messages.
        writes: True once the step is known to write into an array passed to ``run``,
            which keeps it on one core.
        parallel: Whether it calls an ``@numba.njit(parallel=True)`` function, which
            keeps it on one core too.
        steers: The steering functions it calls with ``self`` first, whose versions for
            one agent fill its closure at the first run.
        reach: Whether it takes the radius of the last ``pop.sense`` (``separate``,
            ``align`` and ``cohere`` do).
        draws: The draws it makes, ``random`` and ``normal``, whose functions fill its
            closure at the first run.
        drawn: The line of its first random draw (``self.random()``, ``self.normal()``,
            ``agents.wander(self, ...)``), which makes it take the run's key; None if none.
        drawn_call: That draw's call as written, for messages.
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
    other: str | None = None
    old_lines: dict[str, int] = field(default_factory=dict)
    tree: ast.FunctionDef | None = None
    source: list[str] = field(default_factory=list)
    writes: bool | None = None
    parallel: bool = False
    steers: tuple[str, ...] = ()
    reach: bool = False
    draws: tuple[str, ...] = ()
    drawn: int | None = None
    drawn_call: str = ""


class _Rows(ast.NodeTransformer):
    """Rewrites one agent's step so that ``self.<field>`` reads that agent's row.

    In ``for other in self.neighbours:``, ``other.<field>`` reads the neighbour's row of
    the field's read-only copy, and ``other.distance`` the sensed distance.
    """

    def __init__(self, me: str, where: str, top: ast.FunctionDef, glob: dict):
        self.me, self.where, self.top, self.glob = me, where, top, glob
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
        if name in _checks.DRAWS:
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

    def visit_Call(self, node):  # f(self): name the call, which is where the mistake is
        draw = self._field(node.func)
        if draw in _checks.DRAWS:  # self.random(), self.normal(mu, sigma)
            return self._draw(draw, node)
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
        if node.value is not None:
            raise TypeError(
                f"{self.where}, line {node.lineno}: step returns nothing; "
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


def _plain_parameters(fn: ast.FunctionDef, where: str) -> list[str]:
    a = fn.args
    if a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg or a.defaults or fn.decorator_list:
        raise TypeError(
            f"{where}: step takes plain parameters, such as step(self, dt, fx, fy), "
            "with no defaults, *args, keyword-only parameters or decorators"
        )
    return [p.arg for p in a.args]


def rewrite(step: types.FunctionType, owner: str, debug: bool) -> Step:
    """The step rewritten as one agent's function; compiling waits for the first run.

    Args:
        step: The class's ``step`` function.
        owner: The class's name.
        debug: Whether the step will run as plain Python.

    Returns:
        The rewritten step and what it reads.

    Raises:
        TypeError: If the step uses variables of a function around the class or
            ``super()``, takes anything but plain positional parameters, returns a value,
            or uses ``self`` as an object: on its own, passed to a call, or inside a
            function in the step.
    """
    path = inspect.getsourcefile(step) or "<step>"
    where = f"{step.__qualname__} ({path})"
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
    lines, first = inspect.getsourcelines(step)
    tree = ast.parse(textwrap.dedent("".join(lines)))
    ast.increment_lineno(tree, first - 1)
    fn = tree.body[0]
    if not isinstance(fn, ast.FunctionDef):
        raise TypeError(f"{where}: write step as a def, such as def step(self, dt):")
    me, *extra = _plain_parameters(fn, where)
    written = copy.deepcopy(fn)  # before the rewrite changes it
    _checks.forces(fn, where, me, step.__globals__)
    rows = _Rows(me, where, fn, step.__globals__)
    rows.visit(fn)
    passed = [
        *(column(f) for f in rows.fields),
        *(old(f) for f in rows.olds),
        *(LISTS if rows.neighbours else ()),
        *((REACH,) if rows.reach else ()),
        *((KEY, DRAW) if rows.drawn is not None else ()),
        *extra,
    ]
    fn.args = ast.arguments(
        posonlyargs=[],
        args=[ast.arg(p) for p in [ROW, *passed]],
        vararg=None,
        kwonlyargs=[],
        kw_defaults=[],
        kwarg=None,
        defaults=[],
    )
    fn.name, fn.returns = ONE, None  # a return annotation would be evaluated here
    if rows.drawn is not None:  # each agent's step counts its draws from 0
        mine = ast.Subscript(ast.Name(DRAW, ast.Load()), ast.Name(ROW, ast.Load()), ast.Store())
        start = ast.Assign([mine], ast.Constant(0))
        fn.body.insert(0, ast.fix_missing_locations(ast.copy_location(start, fn)))
    steers, draws = tuple(sorted(rows.steers)), tuple(sorted(rows.draws))
    cells = [*map(cell, steers), *map(draw_cell, draws)]
    top: ast.stmt = fn
    if cells:  # the steering functions and draws reach the step through its closure
        source = f"def {OUTER}():\n    {' = '.join(cells)} = None"
        outer = cast(ast.FunctionDef, ast.parse(source).body[0])
        for node in ast.walk(outer):  # at the step's def, like the loop (_compile)
            if isinstance(node, (ast.stmt, ast.expr)):
                node.lineno = node.end_lineno = fn.lineno
        outer.body += [fn, ast.Return(ast.Name(ONE, ast.Load()))]
        top = outer
    module = ast.fix_missing_locations(ast.Module([top], []))
    scratch: dict = {}
    exec(compile(module, path, "exec"), scratch)
    made = scratch[OUTER]() if cells else scratch[ONE]
    # The live module globals, not a copy: a constant set or a helper defined after the
    # class is seen, as a plain function would see it.
    one = types.FunctionType(
        made.__code__, step.__globals__, step.__qualname__, None, made.__closure__
    )
    return Step(
        one=one,
        rewritten=ast.unparse(fn),
        fields=rows.fields,
        olds=rows.olds,
        neighbours=rows.neighbours,
        lines=rows.lines,
        passed=passed,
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
    )
