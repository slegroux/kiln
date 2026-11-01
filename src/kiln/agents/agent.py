"""Agents written as a class: fields with types, and a ``step`` for one agent.

A subclass of ``Agent`` declares its fields with annotations and writes ``step`` for one
agent, in plain Python with ``if`` and ``else``, or a behaviour ``tree`` whose leaves are
written for one agent. Kiln keeps the agents as a ``Population`` of arrays and runs every
agent's step, or ticks every agent's tree, compiled, so a class costs no more than the
array code it replaces.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import math
import textwrap
import time
from typing import ClassVar, NoReturn, cast

import numpy as np
from numpy.typing import ArrayLike

from kiln.agents import _checks, _rewrite, _tree
from kiln.agents._cores import _ALL_CORES
from kiln.agents.fields import FieldEdge, FlowField
from kiln.agents.population import Population
from kiln.agents.tree import _Node, written_in_class_body

_BUILT_IN = ("pos", "vel")  # what population() sets after making the population
_DTYPES = {"float": np.float64, "int": np.int64, "bool": np.bool_}

# Starting the threads costs about 0.08 ms a run, so run() keeps a step on one core until a
# run there would take this long (about three launches): then all cores win, by 1.3x for a
# flock at 5,000 agents and 3x for a step of 200 sines at 2,000, while a single scalar update
# stays on one core past 100,000. Measured on a 12-core M3 Pro. The time is the step's own,
# taken from its warm one-core runs of 2,000 agents or more.
_CORES_AT_S = 250e-6
_MEASURED_FROM = 2_000
# The run right after the compile is slower than the steady ones, and noise only ever adds
# time, so the lowest of this many timed runs decides, never one.
_TIMED_RUNS = 3

# None: a step moves to all cores by its measured cost. A number: from that many agents it
# is on all cores, measured or not. The tests set it to pick a side.
_CORES_FROM: int | None = None

# How many times ``rearm`` was called. A step's kernels bake the globals it read at the run
# that built them; a run that finds this count ahead of the step's arms it again.
_armed = 0


def rearm() -> None:
    """Makes every agent class freeze its step's globals again at its next run.

    ``kiln.notebook`` calls it before each render: a class from a helper module kept from
    an earlier render (its file unchanged) then reads this render's values, as a class
    imported afresh would. Kernels are kept when what the step reads is the same.
    """
    global _armed
    _armed += 1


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

    ``for other in self.neighbours:`` loops over the agents ``pop.sense(radius)`` found
    near this one. ``other.<field>`` is that neighbour's field as it was when ``run``
    began, so every agent sees the others as they were, wherever the run has got to, and
    ``other.distance`` is how far away it was then. An agent changes only itself: the
    neighbours' fields can be read, not written::

        class Boid(agents.Agent):
            def step(self, dt):
                count, cx = 0, 0.0
                for other in self.neighbours:
                    count += 1
                    cx += other.pos[0]
                if count > 0:
                    self.vel[0] += (cx / count - self.pos[0]) * dt

        pop.sense(25.0)
        Boid.run(pop, dt)

    ``self.neighbours`` are the pairs found by the last ``pop.sense``: once the agents have
    moved since, they are measured again where the agents are, a pair that drifted out of
    the radius is dropped, and one that came closer is found only at the next ``sense``;
    so sense once a frame, before ``run``.

    The steering functions called with ``self`` first give this agent's force, compiled
    with the step, as a tuple ``(fx, fy)``: take it apart to add forces up::

        class Moth(agents.Agent):
            def step(self, dt, fx, fy):
                ax, ay = agents.seek(self, (fx, fy), 90.0)
                sx, sy = agents.separate(self, 12.0)  # over the sensed neighbours
                self.vel[0] += (ax + 1.5 * sx) * dt
                self.vel[1] += (ay + 1.5 * sy) * dt

    Each gives this agent's row of the array function's forces, ``agents.separate(self,
    r)`` is ``agents.separate(pop, r)[i]``, for the agent as the step finds it: call them
    before the step moves the agent. ``separate``, ``align`` and ``cohere`` take a radius
    up to the last ``pop.sense``'s. Points are tuples or arrays of two numbers, so
    a neighbour is pursued with ``agents.pursue(self, other.pos, other.vel, speed)``, and a
    ``FlowField`` for ``follow`` or ``drift`` is passed to ``run``. ``wander`` draws the agent's own
    random numbers, as ``self.normal`` does, and takes no ``rng``. Steering inside a step
    works in 2D.

    ``self.random()`` draws a number in [0, 1) and ``self.normal(mu, sigma)`` one from a
    normal distribution, the agent's own, from the generator passed to ``run``::

        class Moth(agents.Agent):
            def step(self, dt):
                if self.random() < 0.1:  # one moth in ten turns, at random
                    self.vel[0] += self.normal(0.0, 20.0) * dt

        rng = np.random.default_rng(7)  # once, in setup
        Moth.run(pop, dt, rng=rng)  # every frame

    A draw depends only on the seed, the run, the agent's id and how many draws its step
    has made, so the same seed gives the same agents, on one core or all of them, and
    each run draws afresh; with ``debug=True`` the step draws the same numbers, bit for
    bit, on one machine. An agent keeps its numbers when others are spawned or killed.
    ``random.random()`` and ``np.random`` still work in a step, but their draws on all
    cores depend on how the agents fall to the threads, and whether a step runs on all
    cores depends on its measured cost, so on the machine and its load:
    ``self.random()`` is the way to random numbers that come out the same.

    Once a run would take about a quarter of a millisecond on one core, which depends on
    what each agent does (a flock reaches it at a few thousand agents, a step of two lines
    of arithmetic at about 8,000, a single scalar update past 100,000), ``run`` spreads the
    agents over all cores, and each agent writes only its own fields; an array passed to
    ``run`` is read-only to them. A step that calls an ``@numba.njit(parallel=True)``
    function, or is passed one, stays on one core, since that function already uses them,
    and Kiln runs one all-cores step at a time; so does one passed a tuple of tuples, such
    as the corners ``((0, 0), (w, h))``, or that writes one, which numba's all-cores loop
    can't take (a numpy array or a module constant can be). On all cores numba reads what is
    the same for every agent, such as ``arr[20]`` of an array passed to ``run``, once before
    the agents, even inside an ``if`` that guards it; a run in which that read is out of
    range runs on one core, with the same result.
    A step that writes into an array passed to ``run``, such as ants laying scent in a grid,
    always runs on one core instead, at any number of agents: the agents take their turns
    in order, each one seeing what the ones before it wrote, the same from run to run.
    Kiln finds out when the step first compiles. The module's arrays can be read, not
    written: compiled code reads them as fixed values, so pass an array to ``run`` to
    write into it.

    ``step`` takes plain parameters after ``self``, which ``run`` passes to every agent,
    and reads numbers, tuples, numpy arrays and ``@numba.njit`` functions from the
    module's globals. Compiled, their values are read when the class first runs and fixed
    from then on; with ``debug=True`` they are read afresh at every run.

    The first ``run`` compiles the step, which takes about a second to a few seconds
    (longer for a large tree); the compiled step is kept on disk, so the next run of
    the sketch starts at once.
    An index out of range, such as ``self.pos[2]`` in a 2D world, raises ``IndexError``
    on its line, compiled or not, rather than reaching another agent's row. Where Kiln
    can't be sure which line the run met (the agent had already written its fields, or
    the step draws from Python's or numpy's generators), it raises without a line and
    points to ``debug=True``. Dividing by
    zero gives what numpy's arrays give, at any number of agents: ``x / 0`` is inf, or
    nan for ``0 / 0``, and ``n // 0`` and ``n % 0`` on whole numbers are 0; there is no
    ``ZeroDivisionError``. With ``debug=True`` the step is plain Python, which raises
    ``ZeroDivisionError`` where a compiled step gives inf.

    ``class Grazer(agents.Agent, debug=True)`` runs the same step as plain Python,
    slowly, with Python's own tracebacks, on one core, with the arrays passed to ``run``
    writable.

    Instead of a ``step``, a class can decide with a behaviour tree: its ``tree`` is made
    of ``agents.Sequence`` and ``agents.Selector`` and of the class's own leaves, methods
    written for one agent as a step is and marked ``@agents.leaf`` or
    ``@agents.condition``. ``run`` ticks the tree for every agent, compiled like a step,
    and returns each agent's status::

        class Drone(agents.Agent):
            battery: float = 1.0

            @agents.condition
            def low(self):
                return self.battery < 0.2

            @agents.leaf
            def fly_home(self, dt):
                self.pos[0] -= self.pos[0] * dt
                return agents.SUCCESS if abs(self.pos[0]) < 1.0 else agents.RUNNING

            @agents.leaf
            def patrol(self, dt):
                self.battery -= 0.1 * dt
                return agents.RUNNING

            tree = agents.Selector(agents.Sequence(low, fly_home), patrol)

        status = Drone.run(pop, dt)  # (n,) int8: status == agents.RUNNING ...

    A leaf returns ``agents.SUCCESS``, ``agents.FAILURE`` or ``agents.RUNNING`` on every
    path, and a condition True or False. Leaves, conditions, halt hooks and the step take
    ``self`` and then ``run``'s arguments, in the same order, each as many of the first ones
    as it needs: ``low(self)`` and ``fly_home(self, dt)`` above. Inside them, everything a step
    can do works: fields, neighbours, steering and ``self.random()``. The tree ticks as
    py_trees 2.x does (its order, memory and halts); each agent's running children
    are kept in the population, so ``spawn`` starts a newcomer at the top of the tree and
    ``kill`` keeps the survivors where they were. A class may have a tree and a step: each
    run ticks an agent's tree and then runs its step, whatever the tree returned, so the
    tree decides and the step moves, the step seeing what the leaves wrote and the next
    tick what the step wrote. ``step = None`` in a subclass drops a step it would inherit.

    The step, the leaves and conditions, and their halt hooks are all written in the class's
    body, or inherited from a class that wrote them there. A function written elsewhere and
    assigned in the class (``step = move``, ``@agents.leaf(halt=undo)`` with ``undo``
    outside, ``go = agents.leaf(go)``) is refused, and so is a class made with
    ``type(...)``: Kiln reads and compiles each one as a method of the class it was written in.

    ``Drone.tree_view(pop)`` shows the tree at work: its ``nodes``, how many agents each
    node returned SUCCESS, RUNNING and FAILURE for at their last run (``counts``), and
    ``draw(x, y)``, which puts both on screen in a panel::

        self.tree = Drone.tree_view(self.pop)  # in setup
        self.tree.draw(24, 24)  # in draw

    ``kinds = ("prey", "predator")`` in the class names its kinds, which ``population``
    gives the population (``kind=`` sets each agent's) and ``agents.is_kind`` tests in a
    tree. ``intent = ("goal_x", "goal_y")`` names fields the class declares as intent
    fields, which ``agents.Minds`` writes through ``pop.write``; inside a step or a leaf,
    ``self.intent_age("goal_x")`` is how many seconds ago this agent's was last written
    (inf if never), so a tree can fall back to its own behaviour on a stale goal.

    Raises:
        TypeError: When the class is made: if a field's type is not float, int or bool,
            a field is named ``neighbours``, ``distance``, ``random``, ``normal`` or
            ``intent_age``, the class defines one of the last three itself, or ``step``
            (or a leaf) takes anything
            but plain positional parameters, returns a value, uses variables of a
            function around the class, or uses ``self`` as an object (``print(self)``,
            ``seen.append(self)``); its tree holds a leaf or a halt hook not written in
            the class, a leaf that can end without returning its status, or leaves that
            take different arguments (its step too); its step isn't written in a class
            body; or its ``kinds`` or ``intent`` aren't tuples of names (``intent`` of its
            fields). A leaf, a condition or a halt hook not written in a class body is
            refused where it is decorated.
        ValueError: When the class is made, if an ``is_kind`` in its tree names a kind
            that isn't in its ``kinds``.
    """

    _fields: ClassVar[dict[str, tuple[type, object]]] = {}
    _step: ClassVar[_rewrite.Step | None] = None
    kinds: ClassVar[tuple[str, ...]] = ("agent",)
    intent: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, *, debug: bool = False, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        name = cls.__qualname__
        fields = {}
        for base in reversed(cls.__mro__):
            if base in (object, Agent):
                continue
            for taken in _checks.METHODS:
                if taken in vars(base):
                    does = (
                        "reads how old a mind's last write of an intent field is"
                        if taken == _checks.AGE
                        else "draws the agent's random numbers"
                    )
                    raise TypeError(
                        f"{name}: {taken} is taken: {taken}() in a step {does}; use another name"
                    )
            for field, kind in inspect.get_annotations(base).items():
                if field in _checks.RESERVED:
                    raise TypeError(f"{name}: {field} is taken; use another name")
                if not field.startswith("_"):
                    fields[field] = (_dtype(kind, cls, field), getattr(cls, field, 0))
        cls._fields = fields
        _check_kinds(cls)
        step, tree = getattr(cls, "step", None), getattr(cls, "tree", None)
        if "step" in vars(cls) and step is not None:  # an inherited step was checked in its class
            written_in_class_body(step, "step", "def step(self, ...): ...")
        if "tree" in vars(cls) and "tree" not in fields and not isinstance(tree, _Node):
            raise TypeError(
                f"{name}: tree is a Sequence or a Selector of the class's leaves (or one leaf), "
                f"such as tree = agents.Selector(...); got a {type(tree).__name__}"
            )
        if isinstance(tree, _Node):
            if "tree" not in vars(cls):
                _refuse_overrides(cls, tree)
            # A subclass with neither a tree nor a step of its own shares its base's, unless
            # it asks for debug. A step runs after the tree, in the same tick.
            if "tree" in vars(cls) or "step" in vars(cls) or debug:
                cls._step = _tree.make(cls, tree, debug, step)
        # A subclass without a step of its own shares its base's, unless it asks for debug.
        elif step is not None and ("step" in vars(cls) or debug):
            cls._step = _rewrite.rewrite(step, cls.__name__, debug)
        elif "step" in vars(cls):  # step = None: the base's step is dropped
            cls._step = None

    @classmethod
    def population(cls, n: int, **values: ArrayLike) -> Population:
        """A population of ``n`` agents of this class, every field at its default unless given.

        The population has the class's ``kinds`` and ``intent`` fields, and the per-agent
        state its tree keeps, if it has one.

        Args:
            n: The number of agents.
            **values: Starting values: ``pos`` and ``vel``, (n, 2), ``kind`` (a kind's
                name, or one per agent), and the class's fields, one value for all agents
                or one per agent.

        Returns:
            An ``agents.Population`` with a column for every field.

        Raises:
            ValueError: If a value is not a field of the class, or has the wrong shape,
                or a kind isn't one of the class's.
        """
        built_in = {k: values.pop(k) for k in _BUILT_IN if k in values}
        given = {name: values.pop(name) for name in cls._fields if name in values}
        kind = values.pop("kind", 0)
        if values:
            raise ValueError(f"{cls.__qualname__} has no fields {sorted(values)}")
        columns = {
            name: np.array(given.get(name, default), dtype)  # a copy
            for name, (dtype, default) in cls._fields.items()
        }
        intent = {name: columns.pop(name) for name in cls.intent}  # declared when it is made
        pop = Population(n, 2, cls.kinds, cls.intent, kind=kind, **intent)
        for name, value in columns.items():
            pop.add_field(name, value)
        for name, value in built_in.items():
            getattr(pop, name)[:] = value
        if cls._step is not None:
            _keep_state(pop, cls._step)
        return pop

    def random(self) -> float:
        """Inside ``step``: this agent's next random number, in [0, 1), uniformly.

        Drawn from the generator passed to ``run``, the same on one core and all cores.

        Raises:
            TypeError: Outside a step, where there is no agent to draw for.
        """
        raise TypeError(_outside("random()"))

    def normal(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        """Inside ``step``: this agent's next random number, normal around ``mu`` by ``sigma``.

        Drawn from the generator passed to ``run``, the same on one core and all cores.

        Args:
            mu: The mean.
            sigma: The standard deviation, 0 or more.

        Raises:
            TypeError: Outside a step, where there is no agent to draw for.
            ValueError: If ``sigma`` is below 0, said on its line.
        """
        raise TypeError(_outside("normal(mu, sigma)"))

    def intent_age(self, field: str) -> float:
        """Inside ``step`` or a leaf: seconds since a mind last wrote this agent's ``field``.

        ``field`` is one of the class's ``intent`` fields, its name written out, as
        ``self.intent_age("goal_x")``: inf if it was never written (``pop.write``).

        Raises:
            TypeError: Outside a step, where there is no agent to read it for.
        """
        raise TypeError(
            f"self.intent_age({field!r}) reads an agent's own intent inside its step or a "
            "leaf; outside them, read pop.intent_age(field)"
        )

    @classmethod
    def tree_view(cls, pop: Population) -> TreeView:
        """The class's tree as it runs on ``pop``: its nodes, their counts, and the overlay.

        Made once, in ``setup``, and read at any time: ``counts`` is what each current
        agent's tree returned at its last run::

            self.tree = Drone.tree_view(self.pop)  # in setup
            Drone.run(self.pop, dt)  # in update
            self.tree.draw(24, 24)  # in draw: the panel of the nodes and their counts

        Every run keeps what each node returned for each agent, in the population, so
        the view costs nothing until it is read; an agent spawned since the last run is
        in no node, and a killed one is in none either.

        Args:
            pop: The agents the class's tree runs on.

        Returns:
            A ``TreeView``: ``nodes``, the nodes in pre-order as ``(depth, name)`` pairs;
            ``counts``, an int64 array of ``(len(nodes), 3)``, how many agents each node
            returned FAILURE, SUCCESS and RUNNING for (its columns indexed by ``Status``);
            and ``draw(x, y)``, the panel, in the look of ``kiln.Gui``.

        Raises:
            TypeError: If the class has no tree, or ``pop`` is not a population.
        """
        step = cls._step
        if step is None or step.role != "tree":
            raise TypeError(
                f"{cls.__qualname__} has no tree to view; give it one, such as "
                "tree = agents.Selector(...) of its leaves"
            )
        if not isinstance(pop, Population):
            raise TypeError(
                f"{cls.__qualname__}.tree_view takes the agents, made by "
                f"{cls.__qualname__}.population(n); got {type(pop).__name__}"
            )
        return TreeView(step, pop)

    @classmethod
    def run(
        cls, pop: Population, *args, rng: np.random.Generator | None = None
    ) -> np.ndarray | None:
        """Runs every agent's ``step``, or ticks its tree, passing ``args`` after ``self``.

        A class with both ticks each agent's tree and then runs its step, whatever the tree
        returned, in the same pass.

        The first run compiles the step, or loads it from numba's cache on disk; once
        a run would take about a quarter of a millisecond on one core, it runs on all
        cores, compiled again the first time, unless the step writes into an array passed
        to ``run``.

        Args:
            pop: The agents, a population with the class's fields (``population``).
            *args: The step's parameters after ``self``, or for a tree the longest of its
                leaves' and its step's. An array that is one of the population's fields, or
                part of one (``pop.pos``), is read as the run found it, as a neighbour's
                field is, unless the step writes into it.
            rng: The sketch's random generator, such as ``np.random.default_rng(seed)``,
                made once and passed at every run: a step that draws (``self.random()``,
                ``self.normal()``, ``agents.wander(self, ...)``) needs it. ``run`` takes
                one number from it, the run's key, from which every agent draws.

        Returns:
            For a class with a tree, the root's status for each agent, an (n,) int8 array
            of ``Status`` values (``status == agents.RUNNING``); None for a step.

        Raises:
            TypeError: If the class has no ``step`` or tree; the step reads a field the class
                doesn't declare, calls a function that runs only in plain Python or reads
                a list, dict or set global; ``pop`` is not a population with the class's
                fields; ``args`` are not as many as the step's parameters after ``self``,
                or one of them is a generator; ``rng`` is neither None nor a numpy
                ``Generator``; the step draws random numbers and ``rng`` is None;
                the step writes into an array it can only read (a neighbour's field, or one
                of the module's arrays), or changes all of one passed to run in place
                (``arr += 1.0``); it reads a local that an ``if`` before it sets on some of
                its paths only; a steering function's arguments don't fit it, or
                the population isn't 2D; or numba can't compile the step,
                said on the step's line (the class with ``debug=True`` runs it as plain
                Python, with Python's errors).
            IndexError: If the step indexes an array out of its range, said on its line.
                Where Kiln can't be sure which line the run met (the agent had already
                written its fields, or the step draws from Python's or numpy's
                generators), it says so without a line and points to ``debug=True``.
            ValueError: If a steering function's argument is out of its range, such as a
                negative ``max_speed`` or a radius beyond the last ``pop.sense``'s, or a
                ``sigma`` is below 0, said on its line; or the tree's ``is_kind`` names a
                kind the population doesn't have.
            RuntimeError: If the step loops over ``self.neighbours`` and ``pop.senses``
                is None: before the first ``pop.sense(radius)``, or after agents were
                spawned or killed.
        """
        name = cls.__qualname__
        step = cls._step
        if step is None:
            raise TypeError(f"{name} has no step: write def step(self, ...), or give it a tree")
        parts = step.parts if step.role == "tree" else (step,)  # a tree's leaves, or the step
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
        by_name = "; pass the generator by name, as rng=rng"
        if len(args) != len(step.params):
            takes = ", ".join(step.params) if step.params else "nothing"
            generator = any(isinstance(a, np.random.Generator) for a in args)
            who = "step takes"
            if step.role == "tree":
                moves = any(p.role == "step" for p in step.parts)
                who = "the tree's leaves and step take" if moves else "the tree's leaves take"
            raise TypeError(
                f"{step.where}: {who} {takes} after {step.me}; "
                f"run got {len(args)} value{'s' if len(args) != 1 else ''} after the population"
                + (by_name if generator else "")
            )
        for param, arg in zip(step.params, args, strict=True):  # a step draws with self
            if isinstance(arg, np.random.Generator):
                raise TypeError(
                    f"{step.where}: run got a generator for {param}, the step's own "
                    f"parameter{by_name}; inside the step, {step.me}.random() draws from it"
                )
        if rng is not None and not isinstance(rng, np.random.Generator):
            raise TypeError(
                f"{name}.run: rng is a generator, made once with np.random.default_rng(seed); "
                f"got {type(rng).__name__}"
            )
        if step.drawn is not None and rng is None:
            drawer = next(p for p in parts if p.drawn is not None)
            raise TypeError(
                f"{drawer.where}, line {drawer.drawn}: `{drawer.drawn_call}` draws random "
                f"numbers, so run needs a generator: {name}.run(pop, ..., rng=rng), with "
                "rng = np.random.default_rng(seed) made once"
            )
        if cls not in step.checked:  # a base's step may use fields its subclasses declare
            for part in parts:
                _checks.fields(part, cls)
            step.checked.add(cls)
        for part in parts:
            for field, line in part.age_lines.items():
                if field not in pop.intent:
                    raise TypeError(
                        f"{part.where}, line {line}: {part.me}.intent_age({field!r}): {field} "
                        f"isn't an intent field of the population; name it in the class, as "
                        f"intent = ({field!r},)"
                    )
        if step.steers and pop.pos.shape[1] != 2:
            raise TypeError(
                f"{step.where}: steering inside a step works in 2D, and this population "
                f"is {pop.pos.shape[1]}D; call the steering functions on the population "
                "before or after run() instead"
            )
        if step.neighbours and pop.senses is None:
            raise RuntimeError(
                f"{step.where}: {step.me}.neighbours are the agents pop.sense(radius) finds; "
                f"call it before {name}.run, and again after agents are spawned or killed"
            )
        kinds = [_kind_index(step, pop, kind) for kind in step.kinds]
        _keep_state(pop, step)
        first = step.kernel is None and step.kernel_cores is None
        # Armed again (rearm): the run starts as a first one, from the module's globals as
        # they are now, and keeps the kernels only if they read the same values.
        built = None
        if not first and not step.debug and step.armed != _armed:
            from kiln.agents import _compile  # loaded already: the step has kernels

            built = step.kernel, step.kernel_cores
            step.kernel = step.kernel_cores = None
            _compile.thaw(step)
            first = True
        step.armed = _armed
        if first:
            step.warm = False  # the kernels are built again: the next run compiles
            for part in parts:
                _checks.calls(part)  # the module's globals are all defined by now
                _checks.unset(part)
        from kiln.agents import _compile  # numba loads here, not when kiln.agents does

        if first:  # a parallel helper inside a parallel loop would abort the process
            _compile.arm(step)
            step.parallel = _compile.calls_parallel(step)
            if not step.debug:  # both kernels see the globals as they are now
                _compile.freeze(step)
        # What the step reads, pinned once for the builds of this run (a fingerprint
        # hashes every global array); a build in a later run pins it again.
        pinned = _compile.pin(step) if first and not step.debug else _compile.FRESH
        if first and not step.debug:
            # What the step reads: pin's text, or with the cache off, a fingerprint taken
            # only once rearm is in use (kiln.notebook), so that a step armed again that
            # reads the same keeps its kernels then too.
            noted = _compile.CACHE or _armed > 0
            read = pinned if _compile.CACHE or not noted else _compile.fingerprint(step)
            read = cast(str | None, read)
            if built is not None and read is not None and read == step.pinned:
                step.kernel, step.kernel_cores = built  # it reads the same: the same kernels
            elif noted:  # its helpers bake what they read now
                _compile.recompile_helpers(step, changed=built is not None)
            step.pinned = read
        if step.writes is None and step.kernel is None and not step.debug:
            step.kernel = _compile.build(step, pinned=pinned)  # compiles nothing yet
            step.writes = _compile.recorded_writes(step) or None  # a warm start knows
        if {"follow", "drift"} & {*step.steers}:  # a FlowField reaches compiled code as arrays
            args = tuple(_flow(a) for a in args)
        parallel = step.parallel or _compile.passes_parallel(args)  # a helper passed in
        nested = step.nests or any(_holds_tuple(a) for a in args)  # numba's prange can't
        pinned_to_one = step.writes or parallel or step.debug or nested
        if _CORES_FROM is None:
            cores = step.on_cores and not pinned_to_one
        else:
            cores = len(pop) >= _CORES_FROM and not pinned_to_one
        threads = _ALL_CORES if cores or parallel else contextlib.nullcontext()
        columns = [getattr(pop, f) for f in step.fields]
        olds = [_read_only(getattr(pop, f).copy()) for f in step.olds]
        olds += [pop.intent_age(f) for f in step.ages]
        lists = _compile.neighbour_lists(pop) if step.neighbours else ()
        if step.reach and pop.senses is not None:  # no neighbour beyond the sensed radius
            lists = (*lists, pop.senses.radius)
        if step.drawn is not None and rng is not None:  # the run's key: each run draws afresh
            lists = (*lists, rng.integers(2**64, dtype=np.uint64), np.zeros(len(pop), np.int64))
        # An argument that is a column is read as the run found it; one the step writes
        # into is the caller's own array.
        given = args if step.writes else tuple(_unshared(a, columns) for a in args)
        shared = given if step.writes or step.debug else tuple(_read_only(a) for a in given)
        kernel = step.kernel_cores if cores else step.kernel
        if kernel is None:
            kernel = _compile.build(step, cores, pinned)
            if cores:
                step.kernel_cores = kernel
            else:
                step.kernel = kernel
        out = np.zeros(len(pop), np.int8) if step.role == "tree" else None  # the root's status
        extras = [] if out is None else [out, *kinds]
        n, arrays = len(pop), [*columns, *olds, *lists, *extras]
        done = None if step.debug else np.zeros(n, np.int8)  # each agent's marks (_compile.DONE)
        marks = () if done is None else (done,)
        # The tree's state as the run found it: an agent that fails is found again from
        # where it started, not from a composite it finished on the way.
        kept = getattr(pop, step.state).copy() if marks and step.state is not None else None
        try:
            with threads, _compile.quiet(step, kernel):
                try:
                    began = time.perf_counter()
                    kernel(n, *marks, *arrays, *shared)
                    took = time.perf_counter() - began
                except SystemError as error:  # omp, tbb: the agent's error, found below
                    all_done = done is not None and (done == _compile.FINISHED).all()
                    if not cores or all_done or not _checks.dropped(error):
                        raise
        except Exception as error:
            if shared is given or not _has_array(args) or not _checks.writes_shared(error):
                _raise(cls, step, error, n, _failing(pop, step, done, kept), arrays, given, done)
            # numba refused a write into an array the agents share. If it is one passed
            # to run(), the step runs on one core from now on, agent by agent, with the
            # arrays writable; if not, the same refusal comes back and is said.
            if step.kernel is None:
                step.kernel = _compile.build(step, pinned=pinned)
            done = np.zeros(n, np.int8)
            try:
                with _ALL_CORES if parallel else contextlib.nullcontext():
                    with _compile.quiet(step, step.kernel):
                        step.kernel(n, done, *arrays, *args)
            except Exception as again:
                _raise(cls, step, again, n, _failing(pop, step, done, kept), arrays, args, done)
            step.writes, step.kernel_cores = True, None  # all cores never runs it
            _compile.record_writes(step)
            return out
        if not cores:
            _timed(step, n, took)
        if cores and n and done is not None and not done.any():
            # No agent started: what numba hoisted out of the loop failed, such as a read
            # guarded by an if that is out of range. Every agent is as the run found it, so
            # the run is the one-core run's, error or not.
            if step.kernel is None:
                step.kernel = _compile.build(step, pinned=pinned)
            try:
                with _compile.quiet(step, step.kernel):
                    step.kernel(n, done, *arrays, *shared)
            except Exception as error:
                _raise(cls, step, error, n, _failing(pop, step, done, kept), arrays, args, done)
            return out
        if cores and not (done == _compile.FINISHED).all():  # an agent's error, dropped by numba
            _raise(cls, step, None, n, _failing(pop, step, done, kept), arrays, args, done)
        return out


class TreeView:
    """An agent class's tree as it runs on a population, made by ``Agent.tree_view(pop)``.

    It reads what each current agent's tree returned at its last ``run``, which every run
    keeps per agent in the population. ``Drone.tree_view(pop)`` makes one; it is not made
    directly.

    Attributes:
        pop: The population.
        nodes: The nodes in pre-order (root first) as ``(depth, name)`` pairs.
        counts: ``(len(nodes), 3)``, how many agents each node returned FAILURE, SUCCESS and
            RUNNING for at their last run, its columns indexed by ``Status``.
    """

    def __init__(self, tree: _rewrite.Step, pop: Population):
        self._tree = tree
        self.pop = pop

    @property
    def nodes(self) -> tuple[tuple[int, str], ...]:
        """The nodes in pre-order (root first) as ``(depth, name)`` pairs; the root is depth 0."""
        return tuple((depth, name) for depth, name, _ in self._tree.layout)

    @property
    def counts(self) -> np.ndarray:
        """How many agents each node returned FAILURE, SUCCESS and RUNNING for at their last run.

        An array of shape ``(len(nodes), 3)``, one row per node in the order of ``nodes``,
        its columns indexed by ``Status``: ``counts[0, agents.RUNNING]`` is how many agents
        the root is running for. A node no agent reached has zeros, and so has every node
        before the first run.
        """
        tree, pop = self._tree, self.pop
        name = cast(str, tree.record)  # a tree always keeps its record
        kept = pop.__dict__.get("_kiln_trees", {}).get(name) == tree.digest
        if kept and pop.has_field(name):
            out = _tree.counts(getattr(pop, name), len(tree.layout))
        else:  # not run yet, or the record is another tree's of the same name
            out = np.zeros((len(tree.layout), 3), np.int64)
        out.flags.writeable = False
        return out

    def draw(self, x: float, y: float) -> None:
        """Draws the tree on screen: each node with how many agents it returned what for.

        A panel in the look of ``kiln.Gui``, with its top left corner at ``(x, y)``. It has
        one row per node, indented by depth, with the node's name, a bar and the counts of
        the agents it returned SUCCESS, RUNNING and FAILURE for at their last run (a dot
        for none). Call it from ``draw``, after the scene. It leaves the colour, blend
        mode, line width and transform as they were.

        Args:
            x: Left edge of the panel, in the current coordinates.
            y: Top edge of the panel.

        Raises:
            RuntimeError: If no App is running.
        """
        from kiln.agents import overlay

        leaves = [leaf for _, _, leaf in self._tree.layout]
        overlay.draw(self.nodes, leaves, self.counts, x, y)


def _check_kinds(cls: type) -> None:
    """Refuses ``kinds`` and ``intent`` class attributes that a population can't take."""
    name = cls.__qualname__
    kinds = getattr(cls, "kinds", None)
    if (
        not isinstance(kinds, tuple)
        or not kinds
        or not all(isinstance(k, str) for k in kinds)
        or len(set(kinds)) != len(kinds)
    ):
        raise TypeError(
            f"{name}: kinds names the kinds of agent, a tuple of distinct strings, such as "
            f'kinds = ("prey", "predator"); got {kinds!r}'
        )
    intent = getattr(cls, "intent", None)
    if not isinstance(intent, tuple) or not all(isinstance(f, str) for f in intent):
        raise TypeError(
            f"{name}: intent names the fields a mind may write, a tuple, such as "
            f'intent = ("goal_x",); got {intent!r}'
        )
    for field in intent:
        if field not in cls._fields:
            raise TypeError(
                f"{name}: intent names {field}, which isn't a field of {name}; declare it with "
                f"a type, such as {field}: float = math.nan"
            )


def _definer(cls: type, attribute: str) -> str:
    """The name of the first class in ``cls``'s MRO that sets ``attribute`` itself."""
    return next(b.__qualname__ for b in cls.__mro__ if attribute in vars(b))


def _refuse_overrides(cls: type, tree: _Node) -> None:
    """Refuses a subclass that redefines a leaf or a halt hook of the tree it inherits.

    The inherited tree holds its own class's leaves, so a new method of the same name would
    never run.
    """
    held = _tree.members(tree)
    for attribute, value in vars(cls).items():
        inherited = next(
            (vars(b)[attribute] for b in cls.__mro__[1:] if attribute in vars(b)), None
        )
        if inherited is not None and inherited is not value and id(inherited) in held:
            what = "a halt hook" if held[id(inherited)] == "halt" else "a leaf"
            base = _definer(cls, "tree")
            raise TypeError(
                f"{cls.__qualname__} overrides {attribute}, {what} of {base}'s tree, which "
                f"holds {base}'s {attribute}; write tree = ... in {cls.__qualname__}, of its "
                "own leaves"
            )


def _keep_state(pop: Population, tree: _rewrite.Step) -> None:
    """Gives ``pop`` the fields a tree keeps per agent, if it has none yet.

    They are the running children and what each node last returned (the overlay's). A
    newcomer's rows start at 0: at the top of the tree, in no node; ``kill`` keeps the
    survivors'. The names start with ``_``, which the sketch's own fields can't. The
    tick's digest is kept beside them: fields left by another tree of the same name (a
    class defined again, in a notebook say) start every agent at the top again.
    """
    if tree.role != "tree":
        return
    digests = pop.__dict__.setdefault("_kiln_trees", {})
    words = _tree.words_for(len(tree.layout))
    for name, width, dtype in ((tree.state, tree.width, np.int8), (tree.record, words, np.int64)):
        if name is None or (pop.has_field(name) and digests.get(name) == tree.digest):
            continue
        digests[name] = tree.digest
        value = np.zeros((len(pop), width), dtype)
        pop._shapes[name] = (width,)
        pop._dtypes[name] = value.dtype
        object.__setattr__(pop, name, value)


def _kind_index(tree: _rewrite.Step, pop: Population, kind: str) -> int:
    if kind not in pop.kinds:
        raise ValueError(
            f"{tree.where}: is_kind({kind!r}) names a kind the population doesn't have; its "
            f"kinds are {list(pop.kinds)}"
        )
    return pop.kinds.index(kind)


def _outside(call: str) -> str:
    return (
        f"self.{call} draws an agent's random number inside its step, where Kiln runs it "
        "for every agent; outside a step, draw from a generator, such as "
        "np.random.default_rng(seed)"
    )


def _raise(
    cls: type,
    step: _rewrite.Step,
    error: Exception | None,
    n: int,
    rows,
    arrays: list,
    args: tuple,
    done: np.ndarray | None = None,
) -> NoReturn:
    """Raises what the kernel raised, as Kiln's message on the user's line where it can.

    numba's error is said in a line. An index out of range, a compiled ``ValueError``
    (a steering function's argument out of its range), or an agent's step that stopped on
    all cores (``error`` None), is found again by running the step as plain Python on
    copies of the arrays, which names the line: ``rows`` are the agents the run didn't
    finish, or the number of agents (``_failing``), and ``done`` the run's marks. ``n`` is
    the number of agents.
    """
    import numba  # loaded with the kernel
    from numba.core.errors import NumbaError

    def typed(value) -> bool:  # numba can type it: the error is the compiled step's
        try:
            numba.typeof(value)
        except (ValueError, TypeError):
            return False
        return True

    # A ValueError from the compiled step, not one numba raised typing the arguments
    # (an empty list passed to run); or an error the step's own raise or assert raised.
    out_of_range = (
        (isinstance(error, ValueError) or type(error) in _checks.raised(step))
        and not isinstance(error, NumbaError)
        and all(typed(a) for a in args)
    )
    if error is None or isinstance(error, IndexError) or (out_of_range and not step.debug):
        from kiln.agents import _compile

        want = error if out_of_range else None  # only the error compiled code raised
        # The step's own raise or assert that may have raised it. The replay runs the agents
        # again from where the compiled step left them, so it may meet another such line
        # first: one line is said without it, and of several none is guessed.
        sites = [] if step.debug or error is None else _checks.own_sites(step, error)
        if error is not None and len(sites) == 1 and sites[0][2]:
            part, node, _ = sites[0]
            raise type(error)(_checks.at_site(part, node, error)) from error
        if step.debug:
            found = error
        elif len(sites) > 1:
            found = None
        else:
            found = _compile.replay(step, rows, arrays, args, want, done)
            if error is None and found is not None and len(_checks.own_sites(step, found)) > 1:
                error, found = found, None  # on all cores: say what it was, without a line
        message = _checks.stopped(step, found, error)
        hint = found is not None and _checks.python_only(found)  # only a line: not the error
        kind = type(found) if found is not None and not hint else type(error or RuntimeError())
        try:
            new = kind(message)
        except Exception:  # an error that takes other arguments
            new = RuntimeError(message)
        raise new from found or error
    if isinstance(error, ImportError) and "scipy" in _checks.text_of(error):  # np.linalg
        raise TypeError(_checks.no_scipy(step)) from error
    if isinstance(error, _tree.ReturnError):  # a leaf's return, as plain Python
        raise TypeError(_checks.unfit(step, error)) from None
    if not step.debug and isinstance(error, NumbaError) and _checks.in_twin(step, error):
        from kiln.agents import _compile

        again = _compile.retyped(step, n, arrays, args)  # names the step's line too
        error = again if isinstance(again, NumbaError) else error
    message = _checks.compile_error(cls, step, error)
    if message is None:
        raise error
    raise TypeError(message) from error


def _failing(
    pop: Population, step: _rewrite.Step, done: np.ndarray | None, kept: np.ndarray | None
) -> int | np.ndarray:
    """The agents a failed run's error is looked for in: those it didn't finish, in order.

    Those it started (marked STARTED or WROTE) have their tree state put back as the run
    found it; those it never started are as it found them. An agent the run finished is
    left out: it would be stepped twice, from where the run left it, and could fail on a
    line the run never reached. With no marks (debug) or no agent started, every agent, as their
    number: none has changed.
    """
    from kiln.agents import _compile  # loaded with the kernel

    if done is None or not done.any():
        return len(pop)
    started = (done != 0) & (done != _compile.FINISHED)
    if kept is not None:
        state = getattr(pop, cast(str, step.state))
        state[started] = kept[started]
    return np.flatnonzero(done != _compile.FINISHED)


def _flow(value):
    """A ``FlowField`` as compiled code reads it: its vectors plus wakes, cell size and edge."""
    if not isinstance(value, FlowField):
        return value
    width, height = value.cell
    return value._total(), width, height, value.edge is FieldEdge.WRAP


def _holds_tuple(value) -> bool:
    """Whether ``value`` is a tuple holding a tuple, such as ``((0, 0), (w, h))``."""
    return isinstance(value, tuple) and any(isinstance(v, tuple) for v in value)


def _has_array(value) -> bool:
    """Whether ``value`` is an array, or a tuple holding one, however deep."""
    if isinstance(value, tuple):
        return any(_has_array(v) for v in value)
    return isinstance(value, np.ndarray)


def _timed(step: _rewrite.Step, n: int, took: float) -> None:
    """Takes a one-core run's time, and moves the step to all cores if a run costs enough."""
    if not step.warm:  # this run compiled, or loaded the kernel from numba's cache
        step.warm = True
        return
    if n < _MEASURED_FROM or step.on_cores:
        return
    step.timed += 1
    step.cost = min(took / n, step.cost or math.inf)
    step.on_cores = step.timed >= _TIMED_RUNS and step.cost * n >= _CORES_AT_S


def _unshared(value, columns: list):  # list[X] would make beartype draw from random
    """``value``, or a copy of it where it shares memory with one of ``columns``, in tuples too.

    A column the step is given may be written by any agent (by its lines, or by steering
    through ``self``), and on all cores in any order: an argument that is that column, as in
    ``Follower.run(pop, pop.pos)``, is read as the run found it, as ``other.<field>`` is.
    The test compares the arrays' address ranges, so it costs no copy when none is shared.
    """
    if isinstance(value, tuple):
        return tuple(_unshared(v, columns) for v in value)
    if isinstance(value, np.ndarray) and any(np.may_share_memory(value, c) for c in columns):
        return value.copy()
    return value


def _read_only(value):
    """``value`` as a read-only view if it is an array, inside tuples too, else as it is."""
    if isinstance(value, tuple):
        return tuple(_read_only(v) for v in value)
    if isinstance(value, np.ndarray):
        value = value.view()
        value.flags.writeable = False
    return value
