"""An agent class's ``step``, rewritten as the function of one agent of a population.

``self`` is not an object: ``self.energy`` reads row ``i`` of the population's ``energy``
and ``self.pos[0]`` reads ``pos[i, 0]``. The rewritten step takes the row and the columns
it reads as parameters, so ``return`` ends that one agent's step wherever it is, and a
loop (``_compile``) calls it for every agent. Every name the rewrite adds starts with
``_kiln_``, so it can't clash with the user's names. The step keeps the source's file and
line numbers, so errors point at the line the user wrote, and it reads the module's
globals as they are when it runs, not as they were when the class was made.

Nothing here imports numba: defining a class costs a rewrite, and compiling waits for the
first run.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
import types
from collections.abc import Callable
from dataclasses import dataclass, field

ROW = "_kiln_i"  # the agent's row
COUNT = "_kiln_n"  # the number of agents, in the loop
ONE = "_kiln_one"  # the rewritten step, in the loop


def column(name: str) -> str:
    """The parameter that holds field ``name``'s column."""
    return f"_kiln_col_{name}"


@dataclass
class Step:
    """A rewritten step, what it reads, and its compiled loop once the first run builds it.

    Attributes:
        one: The rewritten step, one agent's function, with the step's module globals.
        rewritten: Its source, part of the cache key.
        fields: The fields it reads or writes through ``self``, in the order it passes them.
        lines: Each of those fields' first line, for messages.
        passed: The parameters after the row: the columns, then the step's own.
        params: The step's own parameters after ``self``, which ``run`` passes.
        me: What the step calls the agent (``self``).
        where: The step's name and file, for messages.
        path: The step's source file.
        first: The line of its ``def``.
        owner: The class's name, part of the loop's name.
        debug: Whether it runs as plain Python.
        kernel: The loop over the agents, built at the first run.
        cached: Whether numba keeps the kernel on disk.
        checked: The classes whose fields were checked against this step.
    """

    one: Callable
    rewritten: str
    fields: list[str]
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
    cached: bool = False
    checked: set = field(default_factory=set)


class _Rows(ast.NodeTransformer):
    """Rewrites one agent's step so that ``self.<field>`` reads that agent's row."""

    def __init__(self, me: str, where: str, top: ast.FunctionDef):
        self.me, self.where, self.top = me, where, top
        self.fields: list[str] = []
        self.lines: dict[str, int] = {}

    def _field(self, node: ast.expr) -> str | None:
        """The field's name if ``node`` is ``self.<field>``, else None."""
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == self.me
        ):
            return node.attr
        return None

    def _row(self, name: str, node: ast.expr) -> ast.Name:
        if name == "neighbours":
            raise TypeError(
                f"{self.where}, line {node.lineno}: {self.me}.neighbours isn't available in "
                "a step yet; it arrives with a later version of Kiln"
            )
        self.lines.setdefault(name, node.lineno)
        if name not in self.fields:
            self.fields.append(name)
        return ast.Name(column(name), ast.Load())

    def visit_Subscript(self, node):  # self.pos[0] -> col_pos[i, 0]; self.m[a, b] -> m[i, a, b]
        name = self._field(node.value)
        if name is None:
            return self.generic_visit(node)
        table = self._row(name, node)
        index = self.visit(node.slice)
        rest = index.elts if isinstance(index, ast.Tuple) else [index]
        at = ast.Tuple([ast.Name(ROW, ast.Load()), *rest], ast.Load())
        return ast.copy_location(ast.Subscript(table, at, node.ctx), node)

    def visit_Attribute(self, node):  # self.energy -> col_energy[i]
        name = self._field(node)
        if name is None:
            return self.generic_visit(node)
        new = ast.Subscript(self._row(name, node), ast.Name(ROW, ast.Load()), node.ctx)
        return ast.copy_location(new, node)

    def visit_Return(self, node):
        if node.value is not None:
            raise TypeError(
                f"{self.where}, line {node.lineno}: step returns nothing; "
                f"write the result to a field instead, such as {self.me}.result = ..."
            )
        return node

    def visit_FunctionDef(self, node):  # a helper inside step keeps its own returns
        return self.generic_visit(node) if node is self.top else node

    def visit_AsyncFunctionDef(self, node):
        return node

    def visit_Lambda(self, node):
        return node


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
        TypeError: If the step uses variables of a function around the class, takes
            anything but plain positional parameters, or returns a value.
    """
    path = inspect.getsourcefile(step) or "<step>"
    where = f"{step.__qualname__} ({path})"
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
    rows = _Rows(me, where, fn)
    rows.visit(fn)
    passed = [*(column(f) for f in rows.fields), *extra]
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
    module = ast.fix_missing_locations(ast.Module([fn], []))
    scratch: dict = {}
    exec(compile(module, path, "exec"), scratch)
    # The live module globals, not a copy: a constant set or a helper defined after the
    # class is seen, as a plain function would see it.
    one = types.FunctionType(scratch[ONE].__code__, step.__globals__, step.__qualname__)
    return Step(
        one=one,
        rewritten=ast.unparse(fn),
        fields=rows.fields,
        lines=rows.lines,
        passed=passed,
        params=extra,
        me=me,
        where=where,
        path=path,
        first=first,
        owner=owner,
        debug=debug,
    )
