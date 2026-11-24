"""A ``Field`` in an agent class's step: read with the words used outside a step.

``food.sample(self.pos)`` and ``food.gradient(self.pos)``, on a ``Field`` passed to
``run``, must give the row ``Field.sample`` and ``Field.gradient`` give for the same
positions: to 1e-12, wrapped and closed, on cells that aren't square, for positions
outside the world and for a field of channels, on one core, on all cores and with
``debug=True``.
"""

import inspect
import types

import numpy as np
import pytest

from kiln import agents
from kiln.agents import _compile
from kiln.agents import agent as agent_module

N = 400
EXTENT = (300.0, 120.0)
SHAPE = (13, 7)  # cells of 23.1 by 17.1: not square


class Reads(agents.Agent):
    amount: float = 0.0
    gx: float = 0.0
    gy: float = 0.0

    def step(self, food):
        self.amount = food.sample(self.pos)
        self.gx, self.gy = food.gradient(self.pos)


class ReadsAhead(agents.Agent):
    amount: float = 0.0

    def step(self, dt, food):
        self.amount = food.sample((self.pos[0] + self.vel[0] * dt, self.pos[1] + self.vel[1] * dt))


class ReadsColour(agents.Agent):
    r: float = 0.0
    g: float = 0.0
    b: float = 0.0
    slope: float = 0.0

    def step(self, paint):
        self.r, self.g, self.b = paint.sample(self.pos)
        self.slope = paint.gradient(self.pos)[2, 1]  # blue, along y


class Climbs(agents.Agent):
    """A tree whose condition reads the field."""

    amount: float = 0.0

    @agents.condition
    def rich(self, food):
        return food.sample(self.pos) > 0.5

    @agents.leaf
    def stay(self, food):
        self.amount = food.sample(self.pos)
        return agents.SUCCESS

    @agents.leaf
    def leave(self, food):
        self.amount = -1.0
        return agents.SUCCESS

    tree = agents.Selector(agents.Sequence(rich, stay), leave)


MODES = ["one core", "all cores", "debug"]
DEBUG = {}


def in_mode(kind, mode, monkeypatch):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if mode == "all cores" else 10**12)
    if mode != "debug":
        return kind
    if kind not in DEBUG:
        DEBUG[kind] = types.new_class(kind.__name__ + "Debug", (kind,), {"debug": True})
    return DEBUG[kind]


def field(edge, channels=1, seed=0):
    food = agents.Field(SHAPE, EXTENT, edge=edge, channels=channels)
    food.values[:] = np.random.default_rng(seed).random(food.values.shape)
    return food


def places(seed=1):
    """Positions in the world, past its edges on every side, and on cell centres."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform((-400.0, -150.0), (700.0, 270.0), (N, 2))
    pos[:20] = (np.arange(20)[:, None] % 13 + 0.5) * (EXTENT[0] / SHAPE[0])  # on centres
    vel = rng.normal(0, 30, (N, 2))
    return pos, vel


def line_of(function, text):
    lines, first = inspect.getsourcelines(function)
    return first + next(k for k, s in enumerate(lines) if text in s)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("edge", ["wrap", "closed"])
def test_sample_and_gradient_in_a_step_give_the_fields_rows(monkeypatch, edge, mode):
    kind = in_mode(Reads, mode, monkeypatch)
    food = field(edge)
    pos, _ = places()
    pop = kind.population(N, pos=pos)
    kind.run(pop, food)
    assert np.abs(pop.amount - food.sample(pos)).max() <= 1e-12
    slope = np.column_stack([pop.gx, pop.gy])
    assert np.abs(slope - food.gradient(pos)).max() <= 1e-12
    assert (np.abs(slope) > 1e-3).sum() > N // 2  # not a test of zeros
    if mode == "all cores":
        assert Reads._step.kernel_cores is not None
    assert np.array_equal(pop.pos, pos)


@pytest.mark.parametrize("mode", MODES)
def test_sample_takes_any_point(monkeypatch, mode):
    kind = in_mode(ReadsAhead, mode, monkeypatch)
    food = field("closed")
    pos, vel = places()
    pop = kind.population(N, pos=pos, vel=vel)
    kind.run(pop, 0.5, food)
    assert np.abs(pop.amount - food.sample(pos + vel * 0.5)).max() <= 1e-12


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("edge", ["wrap", "closed"])
def test_a_field_of_channels_gives_one_value_per_channel(monkeypatch, edge, mode):
    kind = in_mode(ReadsColour, mode, monkeypatch)
    paint = field(edge, channels=3, seed=4)
    pos, _ = places()
    pop = kind.population(N, pos=pos)
    kind.run(pop, paint)
    got = np.column_stack([pop.r, pop.g, pop.b])
    assert np.abs(got - paint.sample(pos)).max() <= 1e-12
    assert np.abs(pop.slope - paint.gradient(pos)[:, 2, 1]).max() <= 1e-12


@pytest.mark.parametrize("mode", MODES)
def test_a_tree_reads_the_field_in_its_leaves(monkeypatch, mode):
    kind = in_mode(Climbs, mode, monkeypatch)
    food = field("wrap")
    pos, _ = places()
    pop = kind.population(N, pos=pos)
    kind.run(pop, food)
    here = food.sample(pos)
    assert np.allclose(pop.amount, np.where(here > 0.5, here, -1.0), rtol=0, atol=1e-12)
    assert 0 < (here > 0.5).sum() < N


def test_the_step_reads_the_field_as_run_found_it():
    food = field("wrap")
    pos, _ = places()
    pop = Reads.population(N, pos=pos)
    before = food.values.copy()
    Reads.run(pop, food)
    assert np.array_equal(food.values, before)  # read, not written


class PassedSomethingElse(agents.Agent):
    amount: float = 0.0

    def step(self, food):
        self.amount = food.sample(self.pos)


def test_a_field_parameter_passed_something_else_is_refused_on_its_line():
    at = line_of(PassedSomethingElse.step, "food.sample")
    pop = PassedSomethingElse.population(3)
    with pytest.raises(
        TypeError, match=rf"line {at}: `food.sample\(self.pos\)` reads the Field run passes as "
        r"food; run got a ndarray"
    ):  # fmt: skip
        PassedSomethingElse.run(pop, np.zeros((4, 4)))


FOOD = agents.Field((4, 4), (10.0, 10.0))


class ReadsAGlobal(agents.Agent):
    amount: float = 0.0

    def step(self):
        self.amount = FOOD.sample(self.pos)


def test_a_field_in_a_global_says_to_pass_it_to_run():
    at = line_of(ReadsAGlobal.step, "FOOD.sample")
    with pytest.raises(TypeError, match=rf"line {at}: step reads FOOD.sample through FOOD, which "
                       r"changes .*Pass the value to run\(\)"):  # fmt: skip
        ReadsAGlobal.run(ReadsAGlobal.population(2))


def test_a_field_read_through_a_local_is_refused_where_the_class_is_made():
    with pytest.raises(TypeError, match=r"line \d+: `f.sample\(self.pos\)`: a step reads a Field "
                       "through the parameter run passes it as.*f is a local"):  # fmt: skip

        class Aliased(agents.Agent):
            amount: float = 0.0

            def step(self, food):
                f = food
                self.amount = f.sample(self.pos)

    with pytest.raises(TypeError, match=r"inside a step, food.gradient takes one point"):

        class TwoPoints(agents.Agent):
            gx: float = 0.0

            def step(self, food):
                self.gx = food.gradient(self.pos, 2.0)[0]


def test_a_position_that_is_not_finite_is_refused_on_its_line():
    pos, _ = places()
    pos[7] = np.nan
    pop = Reads.population(N, pos=pos)
    at = line_of(Reads.step, "food.sample")
    with pytest.raises(ValueError, match=rf"line {at}: .*positions must be finite"):
        Reads.run(pop, field("wrap"))


def test_cache_key_holds_the_field_reads_source(monkeypatch):
    Reads.run(Reads.population(4), field("wrap"))
    step = Reads._step
    assert "\n_cell=" in _compile.fingerprint(step)
    monkeypatch.setattr(_compile, "CACHE", True)  # the key holds the fingerprint only then
    name = _compile.build(step).py_func.__name__
    monkeypatch.setattr(_compile, "_CELL", "edited")
    assert _compile.build(step).py_func.__name__ != name  # an edited _cell.py misses
