"""Agents written as a class: fields with types, and a ``step`` for one agent.

A subclass of ``Agent`` declares its fields with annotations and writes ``step`` for one
agent, in plain Python with ``if`` and ``else``. Kiln keeps the agents as a ``Population``
of arrays and runs every agent's step compiled, so a class costs no more than the array
code it replaces.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike

from kiln.agents import _rewrite
from kiln.agents.population import Population

_BUILT_IN = ("pos", "vel")  # what population() sets after making the population
_KNOWN = ("pos", "vel", "kind", "id")  # what every population has
_RESERVED = ("neighbours", "distance")  # for the neighbours, in a later version
_DTYPES = {"float": np.float64, "int": np.int64, "bool": np.bool_}


def _dtype(kind, cls: type, field: str) -> type:
    """The dtype of a field annotated ``kind``: float, int or bool."""
    name = kind if isinstance(kind, str) else getattr(kind, "__name__", repr(kind))
    if name in _DTYPES:
        return _DTYPES[name]
    where = cls.__qualname__
    try:
        lines, first = inspect.getsourcelines(cls)
        node = ast.parse(textwrap.dedent("".join(lines))).body[0]
        body = node.body if isinstance(node, ast.ClassDef) else []
        at = next(
            n.lineno
            for n in body
            if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == field
        )
        where = f"{where} ({inspect.getsourcefile(cls)}), line {first + at - 1}"
    except (OSError, TypeError, StopIteration, SyntaxError):
        pass
    hint = ""
    if name in ("list", "dict", "set", "tuple"):
        hint = (
            f"; a {name} per agent doesn't fit in a row: keep it outside the class, in a "
            "dict keyed by the agent's id"
        )
    raise TypeError(f"{where}: field {field} is a float, an int or a bool, got {name}{hint}")


def _check_fields(step: _rewrite.Step, cls: type[Agent]) -> None:
    """Refuses a ``self.<name>`` that is neither one of the class's fields nor built in."""
    known = {*cls._fields, *_KNOWN}
    for name, line in step.lines.items():
        if name not in known:
            raise TypeError(
                f"{step.where}, line {line}: {step.me}.{name} isn't a field of "
                f"{cls.__qualname__}; declare it in the class with a type, such as "
                f"{name}: float = 0.0"
            )


class Agent:
    """The base of an agent class: fields with types, and a ``step`` for one agent.

    A subclass declares each field with its type, float, int or bool, and a default, and
    writes ``step`` for one agent. ``self.<field>`` is that agent's value, ``self.pos``
    and ``self.vel`` its position and velocity (``self.pos[0]`` is x), and ``self.kind``
    and ``self.id`` its kind and id::

        class Grazer(agents.Agent):
            energy: float = 1.5

            def step(self, dt):
                if self.energy < 1.0:
                    self.vel[0] = 0.0
                self.pos[0] += self.vel[0] * dt
                self.energy -= 0.05 * dt

        pop = Grazer.population(1000, pos=start)  # an agents.Population
        Grazer.run(pop, dt)  # every agent's step, compiled

    ``self`` is not an object: Kiln keeps the agents as rows of the population's arrays,
    and ``step`` reads and writes one agent's row. ``return`` ends that agent's step.
    ``step`` takes plain parameters after ``self``, which ``run`` passes to every agent,
    and reads numbers, tuples, numpy arrays and ``@numba.njit`` functions from the
    module's globals. Compiled, their values are read when the class first runs and fixed
    from then on; with ``debug=True`` they are read afresh at every run.

    The first ``run`` compiles the step, which takes a few tenths of a second; the
    compiled step is kept on disk, so the next run of the sketch starts at once.
    ``class Grazer(agents.Agent, debug=True)`` runs the same step as plain Python,
    slowly, with Python's own tracebacks.

    Raises:
        TypeError: When the class is made: if a field's type is not float, int or bool,
            a field is named ``neighbours`` or ``distance``, or ``step`` takes anything
            but plain positional parameters, returns a value or uses variables of a
            function around the class.
    """

    _fields: ClassVar[dict[str, tuple[type, object]]] = {}
    _step: ClassVar[_rewrite.Step | None] = None

    def __init_subclass__(cls, *, debug: bool = False, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        fields = {}
        for base in reversed(cls.__mro__):
            if base in (object, Agent):
                continue
            for name, kind in inspect.get_annotations(base).items():
                if name in _RESERVED:
                    raise TypeError(f"{cls.__qualname__}: {name} is taken; use another name")
                if not name.startswith("_"):
                    fields[name] = (_dtype(kind, cls, name), getattr(cls, name, 0))
        cls._fields = fields
        step = getattr(cls, "step", None)
        # A subclass without a step of its own shares its base's, unless it asks for debug.
        if step is not None and ("step" in vars(cls) or debug):
            cls._step = _rewrite.rewrite(step, cls.__name__, debug)

    @classmethod
    def population(cls, n: int, **values: ArrayLike) -> Population:
        """A population of ``n`` agents of this class, every field at its default unless given.

        Args:
            n: The number of agents.
            **values: Starting values: ``pos`` and ``vel``, (n, 2), and the class's
                fields, one value for all agents or one per agent.

        Returns:
            An ``agents.Population`` with a column for every field.

        Raises:
            ValueError: If a value is not a field of the class, or has the wrong shape.
        """
        built_in = {k: values.pop(k) for k in _BUILT_IN if k in values}
        given = {name: values.pop(name) for name in cls._fields if name in values}
        if values:
            raise ValueError(f"{cls.__qualname__} has no fields {sorted(values)}")
        pop = Population(n)
        for name, (dtype, default) in cls._fields.items():
            pop.add_field(name, np.array(given.get(name, default), dtype))  # a copy
        for name, value in built_in.items():
            getattr(pop, name)[:] = value
        return pop

    @classmethod
    def run(cls, pop: Population, *args) -> None:
        """Runs every agent's ``step``, passing ``args`` after ``self``.

        The first run compiles the step, or loads it from numba's cache on disk.

        Args:
            pop: The agents, a population with the class's fields (``population``).
            *args: The step's parameters after ``self``.

        Raises:
            TypeError: If the class has no ``step``; the step reads a field the class
                doesn't declare; ``pop`` is not a population with the class's fields; or
                ``args`` are not as many as the step's parameters after ``self``.
            numba.core.errors.TypingError: If the step does what compiled code can't (the
                class with ``debug=True`` runs it as plain Python, with Python's errors).
        """
        name = cls.__qualname__
        step = cls._step
        if step is None:
            raise TypeError(f"{name} has no step: write def step(self, ...)")
        if not isinstance(pop, Population):
            raise TypeError(
                f"{name}.run takes the agents, made by {name}.population(n); "
                f"got {type(pop).__name__}"
            )
        missing = [f for f in cls._fields if not pop.has_field(f)]
        if missing:
            raise TypeError(
                f"{name}.run: the population has no field {', '.join(missing)}; "
                f"make it with {name}.population(n)"
            )
        if len(args) != len(step.params):
            takes = ", ".join(step.params) if step.params else "nothing"
            raise TypeError(
                f"{step.where}: step takes {takes} after {step.me}; "
                f"run got {len(args)} value{'s' if len(args) != 1 else ''} after the population"
            )
        if cls not in step.checked:  # a base's step may use fields its subclasses declare
            _check_fields(step, cls)
            step.checked.add(cls)
        columns = [getattr(pop, f) for f in step.fields]
        if step.kernel is None:
            from kiln.agents import _compile  # numba loads here, not when kiln.agents does

            step.kernel = _compile.build(step)
        step.kernel(len(pop), *columns, *args)
