"""Probe (not shipped): agents written as a class, kept as arrays, their step compiled.

A subclass of ``Agent`` declares its fields with annotations and writes ``step`` for one
agent, with plain ``if``/``else``::

    class Grazer(Agent):
        energy: float = 1.5

        def step(self, dt, fx, fy):
            if self.energy < 1.0:
                ...
            self.energy -= 0.05 * dt

    pop = Grazer.population(1000, pos=start)  # a kiln.agents.Population
    Grazer.run(pop, dt, fx, fy)                # every agent's step, compiled

``self`` is not an object: when the class is made, ``step`` is rewritten so ``self.energy``
reads row ``i`` of the population's ``energy`` and ``self.pos[0]`` reads ``pos[i, 0]``. The
rewritten step is one agent's function, so ``return`` ends that agent's step wherever it
is; a loop calls it for every agent, and numba compiles both. Every name the rewrite adds
starts with ``_kiln_``, so it can't clash with the user's names. The step reads the
module's globals when it first runs, and keeps the source's file and line numbers, so
errors point at the line the user wrote. ``class Grazer(Agent, debug=True)`` runs the same
rewritten code as plain Python, slowly, with Python's own tracebacks.
"""

import ast
import inspect
import textwrap
import types

import numba
import numpy as np

from kiln import agents

_BUILT_IN = ("pos", "vel")
_DTYPES = {"float": np.float64, "int": np.int64, "bool": np.bool_}
_ROW = "_kiln_i"
_COUNT = "_kiln_n"
_ONE = "_kiln_one"


def _column(field: str) -> str:
    return f"_kiln_col_{field}"


class _Rows(ast.NodeTransformer):
    """Rewrites one agent's step so that ``self.<field>`` reads that agent's row."""

    def __init__(self, me: str, where: str):
        self.me, self.where = me, where
        self.fields: list[str] = []

    def _is_field(self, node) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == self.me
        )

    def _row(self, field: str) -> ast.Name:
        if field not in self.fields:
            self.fields.append(field)
        return ast.Name(_column(field), ast.Load())

    def visit_Subscript(self, node):  # self.pos[0] -> col_pos[i, 0]; self.m[a, b] -> col_m[i, a, b]
        if self._is_field(node.value):
            index = self.visit(node.slice)
            rest = index.elts if isinstance(index, ast.Tuple) else [index]
            row = ast.Tuple([ast.Name(_ROW, ast.Load()), *rest], ast.Load())
            new = ast.Subscript(self._row(node.value.attr), row, node.ctx)
            return ast.copy_location(new, node)
        return self.generic_visit(node)

    def visit_Attribute(self, node):  # self.energy -> col_energy[i]
        if self._is_field(node):
            new = ast.Subscript(self._row(node.attr), ast.Name(_ROW, ast.Load()), node.ctx)
            return ast.copy_location(new, node)
        return self.generic_visit(node)

    def visit_Return(self, node):
        if node.value is not None:
            raise TypeError(
                f"{self.where}, line {node.lineno}: step returns nothing; "
                f"write the result to a field instead, such as {self.me}.result = ..."
            )
        return node

    def visit_FunctionDef(self, node):  # a helper inside step keeps its own returns
        return node if node is not self.top else self.generic_visit(node)


def _plain_parameters(fn: ast.FunctionDef, where: str) -> list[str]:
    a = fn.args
    if a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg or a.defaults or fn.decorator_list:
        raise TypeError(
            f"{where}: step takes plain parameters, such as step(self, dt, fx, fy), "
            "with no defaults, *args, keyword-only parameters or decorators"
        )
    return [p.arg for p in a.args]


_LOOP = """
def _kiln_make(_kiln_one):
    def _kiln_rows({header}):
        for {row} in range({count}):
            _kiln_one({call})
    return _kiln_rows
"""


def _compile(step, debug: bool):
    """The step as one agent's function and a loop over the agents, compiled unless debug."""
    where = f"{step.__qualname__} ({inspect.getsourcefile(step)})"
    lines, first = inspect.getsourcelines(step)
    tree = ast.parse(textwrap.dedent("".join(lines)))
    ast.increment_lineno(tree, first - 1)
    fn = tree.body[0]
    me, *extra = _plain_parameters(fn, where)
    rows = _Rows(me, where)
    rows.top = fn
    rows.visit(fn)
    columns = [_column(f) for f in rows.fields]
    params = [_ROW, *columns, *extra]
    fn.args = ast.arguments([], [ast.arg(p) for p in params], None, [], [], None, [])
    fn.name = _ONE
    module = ast.fix_missing_locations(ast.Module([fn], []))
    scratch: dict = {}
    exec(compile(module, inspect.getsourcefile(step) or "<step>", "exec"), scratch)
    one = types.FunctionType(scratch[_ONE].__code__, step.__globals__, step.__qualname__)

    passed = [*columns, *extra]
    source = _LOOP.format(
        header=", ".join([_COUNT, *passed]), row=_ROW, count=_COUNT, call=", ".join([_ROW, *passed])
    )
    loop: dict = {}
    exec(source, loop)
    make = loop["_kiln_make"]
    if debug:
        return make(one), rows.fields
    return numba.njit(make(numba.njit(one, inline="always"))), rows.fields


def _dtype(kind, where: str):
    name = kind if isinstance(kind, str) else getattr(kind, "__name__", repr(kind))
    if name not in _DTYPES:
        raise TypeError(f"{where}: a field is a float, an int or a bool, got {name}")
    return _DTYPES[name]


class Agent:
    """The base of an agent class: annotated fields, and a ``step`` for one agent."""

    _fields: dict = {}

    def __init_subclass__(cls, debug: bool = False, **kwargs):
        super().__init_subclass__(**kwargs)
        fields = {}
        for base in reversed(cls.__mro__):
            if base in (object, Agent):
                continue
            for name, kind in inspect.get_annotations(base).items():
                if not name.startswith("_"):
                    fields[name] = (_dtype(kind, cls.__qualname__), getattr(cls, name, 0))
        cls._fields = fields
        if "step" in vars(cls) or debug:
            cls._kernel, cls._columns = _compile(cls.step, debug)

    @classmethod
    def population(cls, n: int, **values) -> agents.Population:
        """A population of ``n`` agents, every field at its default unless given."""
        built_in = {k: values.pop(k) for k in _BUILT_IN if k in values}
        columns = {
            name: np.asarray(values.pop(name), dtype)
            if name in values
            else np.full(n, default, dtype)
            for name, (dtype, default) in cls._fields.items()
        }
        if values:
            raise ValueError(f"{cls.__name__} has no fields {sorted(values)}")
        pop = agents.Population(n, **columns)
        for name, value in built_in.items():
            getattr(pop, name)[:] = value
        return pop

    @classmethod
    def run(cls, pop: agents.Population, *args) -> None:
        """Runs every agent's ``step``, passing ``args`` after ``self``."""
        cls._kernel(len(pop), *(getattr(pop, c) for c in cls._columns), *args)
