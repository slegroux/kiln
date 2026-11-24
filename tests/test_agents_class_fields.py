"""A ``Field`` in an agent class's step: read with the words used outside a step.

``food.sample(self.pos)`` and ``food.gradient(self.pos)``, on a ``Field`` passed to
``run``, must give the row ``Field.sample`` and ``Field.gradient`` give for the same
positions: to 1e-12, wrapped and closed, on cells that aren't square, for positions
outside the world and for a field of channels, on one core, on all cores and with
``debug=True``. ``agents.sniff``, ``agents.blocked`` and ``agents.primordial`` called with
``self`` first must give this agent's row of the array function's velocities, the same
way; ``sniff``'s coin is the agent's own draw, so a tie is checked for giving the same
turns on one core and all of them, not the array function's.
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
        r"food; run got an ndarray"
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
    with pytest.raises(TypeError, match=r"line \d+: `f.sample\(self.pos\)`: inside a step, a Field "
                       "is used through the parameter run passes it to.*f is a local"):  # fmt: skip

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


@pytest.mark.parametrize("mode", ["one core", "all cores"])
def test_a_position_that_is_not_finite_is_refused_on_its_line(monkeypatch, mode):
    kind = in_mode(Reads, mode, monkeypatch)
    pos, _ = places()
    pos[7] = np.nan
    pop = kind.population(N, pos=pos)
    at = line_of(Reads.step, "food.sample")
    with pytest.raises(ValueError, match=rf"line {at}: .*positions must be finite"):
        kind.run(pop, field("wrap"))


def test_cache_key_holds_the_field_reads_source(monkeypatch):
    Reads.run(Reads.population(4), field("wrap"))
    step = Reads._step
    assert "\n_cell=" in _compile.fingerprint(step)
    monkeypatch.setattr(_compile, "CACHE", True)  # the key holds the fingerprint only then
    name = _compile.build(step).py_func.__name__
    monkeypatch.setattr(_compile, "_CELL", "edited")
    assert _compile.build(step).py_func.__name__ != name  # an edited _cell.py misses


# -- sniff, blocked and primordial: this agent's new velocity ------------------------------

ANGLE, REACH, TURN = 0.6, 9.0, 0.4
DOME = (150.0, 60.0)  # the top of the field the sniffers read


class Sniffs(agents.Agent):
    vx: float = 0.0
    vy: float = 0.0

    def step(self, trail):
        self.vx, self.vy = agents.sniff(self, trail, ANGLE, REACH, TURN)


class SniffsAChannel(agents.Agent):
    def step(self, trail):
        self.vel = agents.sniff(self, trail, ANGLE, REACH, TURN, channel=1)


class Blocked(agents.Agent):
    def step(self, walls, dt):
        self.vel = agents.blocked(self, walls, dt)


class BlockedBelow(agents.Agent):
    def step(self, walls, dt):
        self.vel[0], self.vel[1] = agents.blocked(self, walls, dt, below=0.3, channel=1)


class Turns(agents.Agent):
    vx: float = 0.0
    vy: float = 0.0

    def step(self, radius, alpha, beta):
        self.vx, self.vy = agents.primordial(self, radius, alpha, beta)


def dome(edge, channels=1):
    """A field highest at DOME, falling off smoothly: no flat ground, no two samples equal."""
    trail = agents.Field((60, 24), EXTENT, edge=edge, channels=channels)
    x = (np.arange(60)[:, None] + 0.5) * EXTENT[0] / 60
    y = (np.arange(24)[None, :] + 0.5) * EXTENT[1] / 24
    top = np.exp(-((x - DOME[0]) ** 2 + (y - DOME[1]) ** 2) / 4000.0)
    trail.values[:] = top if channels == 1 else np.stack([1 - top, top], axis=-1)
    return trail


def turns(before, after):
    """1 for each agent turned right (with y down), -1 left, 0 not turned."""
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    return np.where(np.abs(cross) > 1e-9, np.sign(cross), 0).astype(int)


def sniffers(away, seed=2):
    """Agents round the dome, heading within 70 degrees of it, or straight away from it."""
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2 * np.pi, N)
    away_from_top = np.column_stack([np.cos(angle), np.sin(angle) * 0.4])
    pos = DOME + away_from_top * rng.uniform(15, 100, N)[:, None]
    toward = np.arctan2(DOME[1] - pos[:, 1], DOME[0] - pos[:, 0])
    heading = toward + (np.pi if away else rng.uniform(-1.2, 1.2, N))
    vel = np.column_stack([np.cos(heading), np.sin(heading)]) * rng.uniform(5, 40, N)[:, None]
    vel[:10] = 0.0  # still: no heading, no turn
    return pos, vel


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("edge", ["wrap", "closed"])
def test_sniff_in_a_step_gives_the_array_functions_row(monkeypatch, edge, mode):
    kind = in_mode(Sniffs, mode, monkeypatch)
    trail = dome(edge)
    pos, vel = sniffers(away=False)
    theirs = agents.Population(N)
    theirs.pos[:], theirs.vel[:] = pos, vel
    want = agents.sniff(theirs, trail, ANGLE, REACH, TURN, np.random.default_rng(0))
    ours = kind.population(N, pos=pos, vel=vel)
    kind.run(ours, trail, rng=np.random.default_rng(1))  # no ties: no coin is drawn
    assert np.abs(np.column_stack([ours.vx, ours.vy]) - want).max() <= 1e-12
    turned = turns(vel, want)
    assert {(turned == k).sum() > 20 for k in (-1, 0, 1)} == {True}  # left, ahead and right
    assert np.array_equal(ours.vel, vel)


@pytest.mark.parametrize("mode", MODES)
def test_sniff_reads_a_channel_and_sets_the_velocity_whole(monkeypatch, mode):
    kind = in_mode(SniffsAChannel, mode, monkeypatch)
    trail = dome("closed", channels=2)
    pos, vel = sniffers(away=False)
    theirs = agents.Population(N)
    theirs.pos[:], theirs.vel[:] = pos, vel
    want = agents.sniff(theirs, trail, ANGLE, REACH, TURN, np.random.default_rng(0), channel=1)
    ours = kind.population(N, pos=pos, vel=vel)
    kind.run(ours, trail, rng=np.random.default_rng(1))
    assert np.abs(ours.vel - want).max() <= 1e-12


def test_sniff_on_a_tie_flips_the_agents_own_coin_the_same_on_any_cores(monkeypatch):
    trail = dome("closed")
    pos, vel = sniffers(away=True)  # heading away from the top: the centre is the weakest
    got = []
    for kind, cores in ((Sniffs, 10**12), (Sniffs, 1), (in_mode(Sniffs, "debug", monkeypatch), 1)):
        monkeypatch.setattr(agent_module, "_CORES_FROM", cores)
        pop = kind.population(N, pos=pos, vel=vel)
        kind.run(pop, trail, rng=np.random.default_rng(7))
        got.append(np.column_stack([pop.vx, pop.vy]))
    assert Sniffs._step.kernel_cores is not None
    assert np.array_equal(got[0], got[1]) and np.array_equal(got[0], got[2])
    turned = turns(vel, got[0])
    assert (turned == 1).sum() > N // 4 and (turned == -1).sum() > N // 4  # a coin each


def walls(edge, channels=1, seed=5):
    """Open ground with a quarter of the cells walls."""
    field = agents.Field((30, 12), EXTENT, edge=edge, channels=channels)
    field.values[:] = (np.random.default_rng(seed).random(field.values.shape) > 0.25) * 1.0
    return field


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("edge", ["wrap", "closed"])
def test_blocked_in_a_step_gives_the_array_functions_row(monkeypatch, edge, mode):
    kind = in_mode(Blocked, mode, monkeypatch)
    ground = walls(edge)
    rng = np.random.default_rng(3)
    pos = rng.uniform(-20, (EXTENT[0] + 20, EXTENT[1] + 20), (N, 2))
    vel = rng.normal(0, 40, (N, 2))
    theirs = agents.Population(N)
    theirs.pos[:], theirs.vel[:] = pos, vel
    want = agents.blocked(theirs, ground, 0.5)
    ours = kind.population(N, pos=pos, vel=vel)
    kind.run(ours, ground, 0.5)
    assert np.array_equal(ours.vel, want)
    assert (want != vel).any(axis=1).sum() > 30  # agents slide and stop


@pytest.mark.parametrize("mode", MODES)
def test_blocked_takes_below_and_a_channel(monkeypatch, mode):
    kind = in_mode(BlockedBelow, mode, monkeypatch)
    ground = walls("closed", channels=2)
    ground.values[..., 1] *= 0.5  # walls under 0.3: the zeros only
    rng = np.random.default_rng(4)
    pos, vel = rng.uniform(0, EXTENT, (N, 2)), rng.normal(0, 40, (N, 2))
    theirs = agents.Population(N)
    theirs.pos[:], theirs.vel[:] = pos, vel
    want = agents.blocked(theirs, ground, 0.5, below=0.3, channel=1)
    ours = kind.population(N, pos=pos, vel=vel)
    kind.run(ours, ground, 0.5)
    assert np.array_equal(ours.vel, want)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("cone", [False, True])
def test_primordial_in_a_step_gives_the_array_functions_row(monkeypatch, cone, mode):
    kind = in_mode(Turns, mode, monkeypatch)
    rng = np.random.default_rng(6)
    pos, vel = rng.uniform(0, 60, (N, 2)), rng.normal(0, 1, (N, 2))
    theirs = agents.Population(N)
    theirs.pos[:], theirs.vel[:] = pos, vel
    ours = kind.population(N, pos=pos, vel=vel)
    for pop in (theirs, ours):
        pop.sense(6.0, fov=np.pi) if cone else pop.sense(6.0)
    want = agents.primordial(theirs, 5.0, np.pi, np.radians(17))
    kind.run(ours, 5.0, np.pi, np.radians(17))
    assert np.abs(np.column_stack([ours.vx, ours.vy]) - want).max() <= 1e-12
    assert np.abs(want - -vel).max() > 0.1  # the neighbours turned them past alpha


def test_primordial_beyond_the_sensed_radius_is_refused_on_its_line():
    pop = Turns.population(20, pos=np.random.default_rng(0).uniform(0, 30, (20, 2)))
    pop.sense(4.0)
    at = line_of(Turns.step, "agents.primordial")
    with pytest.raises(ValueError, match=rf"line {at}: .*the radius reaches beyond the last"):
        Turns.run(pop, 5.0, np.pi, 0.3)


def test_sniff_in_a_step_takes_no_rng():
    with pytest.raises(TypeError, match=r"line \d+: inside a step, agents.sniff\(self, field, "
                       r"angle, reach, turn\) draws the agent's own coin"):  # fmt: skip

        class PassesItsRng(agents.Agent):
            def step(self, trail, rng):
                self.vel = agents.sniff(self, trail, ANGLE, REACH, TURN, rng)


def test_sniff_without_rng_is_refused():
    pop = Sniffs.population(4)
    with pytest.raises(TypeError, match=r"draws random numbers, so run needs a generator"):
        Sniffs.run(pop, dome("wrap"))


# -- deposit: recorded per agent, added after the run --------------------------------------


class Lays(agents.Agent):
    """Moves, then deposits where it lands: an amount of its own, an expression."""

    lay: float = 1.0

    def step(self, dt, trail):
        self.pos += self.vel * dt
        trail.deposit(self.pos, self.lay * (1.0 + 0.5 * self.vel[0] ** 2 / 900.0))


class LaysWhereRich(agents.Agent):
    """Deposits only where the field is rich (an if), at two sites, one of them ahead."""

    def step(self, dt, trail):
        here = trail.sample(self.pos)
        if here > 0.5:
            trail.deposit(self.pos, 2.0 * here)
        trail.deposit((self.pos[0] + self.vel[0] * dt, self.pos[1] + self.vel[1] * dt), 0.25)
        self.pos += self.vel * dt


class LaysColour(agents.Agent):
    red: float = 0.0

    def step(self, paint):
        paint.deposit(self.pos, np.array([self.red, 0.0, 1.0]))


class LaysGrey(agents.Agent):
    def step(self, paint):
        paint.deposit(self.pos, 0.5)


class LaysThenFails(agents.Agent):
    tag: int = 0

    def step(self, trail, table):
        trail.deposit(self.pos, 1.0)
        self.tag = table[self.tag]


class LaysNegative(agents.Agent):
    lay: float = 1.0

    def step(self, trail):
        trail.deposit(self.pos, self.lay)


class LaysThenReads(agents.Agent):
    amount: float = 0.0

    def step(self, trail):
        trail.deposit(self.pos, 5.0)
        self.amount = trail.sample(self.pos)


class LaysInALeaf(agents.Agent):
    @agents.condition
    def east(self, trail):
        return self.pos[0] > 150.0

    @agents.leaf
    def lay(self, trail):
        trail.deposit(self.pos, 3.0)
        return agents.SUCCESS

    tree = agents.Sequence(east, lay)


def moved(pos, vel, dt):
    """Positions after ``Lays``' move, as the compiled ``self.pos += self.vel * dt`` gives them."""
    out = pos.copy()
    out += vel * dt
    return out


def same(got, want, exact=True):
    """The field's cells to 1e-12 and its total to 1e-9; bit for bit where the amounts are
    the same numbers (``exact``)."""
    assert np.abs(got.values - want.values).max() <= 1e-12
    assert abs(got.values.sum() - want.values.sum()) <= 1e-9
    assert np.array_equal(got.values, want.values) or not exact


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("edge", ["wrap", "closed"])
def test_a_deposit_in_a_step_adds_what_field_deposit_adds_at_the_recorded_points(
    monkeypatch, edge, mode
):
    kind = in_mode(Lays, mode, monkeypatch)
    pos, vel = places()
    lay = np.random.default_rng(8).uniform(0.0, 2.0, N)
    trail, want = field(edge), field(edge)
    pop = kind.population(N, pos=pos, vel=vel, lay=lay)
    kind.run(pop, 0.5, trail)
    at = moved(pos, vel, 0.5)
    assert np.array_equal(pop.pos, at)
    want.deposit(at, lay * (1.0 + 0.5 * vel[:, 0] ** 2 / 900.0))
    same(trail, want)
    if mode == "all cores":
        assert Lays._step.kernel_cores is not None  # deposits keep the step on all cores


@pytest.mark.parametrize("mode", MODES)
def test_deposits_in_an_if_and_at_two_sites_are_added_in_the_order_of_the_source(monkeypatch, mode):
    kind = in_mode(LaysWhereRich, mode, monkeypatch)
    pos, vel = places()
    trail, want = field("wrap"), field("wrap")
    pop = kind.population(N, pos=pos, vel=vel)
    kind.run(pop, 0.5, trail)
    here = want.sample(pos)  # read as run found the field: before either deposit
    rich = here > 0.5
    assert 0 < rich.sum() < N
    want.deposit(pos[rich], 2.0 * here[rich])
    want.deposit(pos + vel * 0.5, 0.25)
    same(trail, want, exact=False)  # the step's sample equals Field.sample to 1e-12


@pytest.mark.parametrize("mode", MODES)
def test_a_deposit_into_a_field_of_channels_takes_one_amount_each_or_one_for_all(monkeypatch, mode):
    pos, _ = places()
    red = np.random.default_rng(9).uniform(0.0, 2.0, N)
    for agent, amount in (
        (LaysColour, np.column_stack([red, np.zeros(N), np.ones(N)])),
        (LaysGrey, 0.5),
    ):
        kind = in_mode(agent, mode, monkeypatch)
        paint, want = field("closed", channels=3), field("closed", channels=3)
        pop = kind.population(N, pos=pos)
        if agent is LaysColour:
            pop.red[:] = red
        kind.run(pop, paint)
        want.deposit(pos, amount)
        same(paint, want)


@pytest.mark.parametrize("mode", MODES)
def test_a_leaf_of_a_tree_deposits(monkeypatch, mode):
    kind = in_mode(LaysInALeaf, mode, monkeypatch)
    pos, _ = places()
    trail, want = field("wrap"), field("wrap")
    kind.run(kind.population(N, pos=pos), trail)
    east = pos[:, 0] > 150.0
    want.deposit(pos[east], 3.0)
    same(trail, want)


@pytest.mark.parametrize("mode", MODES)
def test_a_run_that_raises_leaves_the_field_as_it_was(monkeypatch, mode):
    kind = in_mode(LaysThenFails, mode, monkeypatch)
    pos, _ = places()
    trail = field("wrap")
    before = trail.values.copy()
    tag = np.zeros(N, np.int64)
    tag[N // 2] = 9  # past the table's end: this agent raises after it deposited
    pop = kind.population(N, pos=pos, tag=tag)
    at = line_of(LaysThenFails.step, "table[self.tag]")
    with pytest.raises(IndexError, match=rf"line {at}"):
        kind.run(pop, trail, np.zeros(3, np.int64))
    assert np.array_equal(trail.values, before)
    pop.tag[N // 2] = 0  # mended, the next run adds each agent's deposit once
    kind.run(pop, trail, np.zeros(3, np.int64))
    want = field("wrap")
    want.deposit(pos, 1.0)
    same(trail, want)


def test_a_negative_amount_is_refused_on_its_line_and_nothing_is_added():
    pos, _ = places()
    lay = np.ones(N)
    lay[11] = -1.0
    trail = field("wrap")
    before = trail.values.copy()
    at = line_of(LaysNegative.step, "trail.deposit")
    with pytest.raises(ValueError, match=rf"line {at}: .*finite and 0 or more"):
        LaysNegative.run(LaysNegative.population(N, pos=pos, lay=lay), trail)
    assert np.array_equal(trail.values, before)


def test_one_core_and_all_cores_record_the_same_deposits(monkeypatch):
    pos, vel = places()
    got = []
    for cores in (10**12, 1):
        monkeypatch.setattr(agent_module, "_CORES_FROM", cores)
        trail = field("wrap")
        pop = Lays.population(N, pos=pos, vel=vel)
        for _ in range(5):  # each run reads what the last one deposited
            Lays.run(pop, 0.5, trail)
        got.append(trail.values.copy())
    assert np.array_equal(got[0], got[1])


def test_a_deposit_in_a_loop_or_with_a_keyword_is_refused_where_the_class_is_made():
    with pytest.raises(TypeError, match=r"line \d+: `trail.deposit\(self.pos, 1.0\)` is inside "
                       r"a loop; a step deposits once per line"):  # fmt: skip

        class LaysInALoop(agents.Agent):
            def step(self, trail):
                for _ in range(3):
                    trail.deposit(self.pos, 1.0)

    with pytest.raises(TypeError, match=r"inside a step, trail.deposit takes one point and the "
                       r"amount the agent leaves there"):  # fmt: skip

        class LaysByName(agents.Agent):
            def step(self, trail):
                trail.deposit(self.pos, amount=1.0)


def test_two_parts_of_a_tree_depositing_into_one_field_are_refused():
    with pytest.raises(TypeError, match=r"deposits into trail, which another part of the tree "
                       r"deposits into too"):  # fmt: skip

        class LaysTwice(agents.Agent):
            @agents.leaf
            def one(self, trail):
                trail.deposit(self.pos, 1.0)
                return agents.SUCCESS

            @agents.leaf
            def two(self, trail):
                trail.deposit(self.pos, 2.0)
                return agents.SUCCESS

            tree = agents.Sequence(one, two)


def test_a_deposit_into_something_else_is_refused_on_its_line():
    at = line_of(LaysNegative.step, "trail.deposit")
    with pytest.raises(TypeError, match=rf"line {at}: `trail.deposit\(self.pos, self.lay\)` "
                       r"reads the Field run passes as trail; run got an ndarray"):  # fmt: skip
        LaysNegative.run(LaysNegative.population(3), np.zeros((4, 4)))


def test_a_deposit_in_a_step_is_held_to_the_fields_cap():
    pos, vel = places()
    trail, want = (agents.Field(SHAPE, EXTENT, cap=0.9) for _ in range(2))
    Lays.run(Lays.population(N, pos=pos, vel=vel), 0.5, trail)
    want.deposit(moved(pos, vel, 0.5), 1.0 + 0.5 * vel[:, 0] ** 2 / 900.0)
    same(trail, want)
    assert trail.values.max() == 0.9


@pytest.mark.parametrize("mode", MODES)
def test_a_read_after_a_deposit_in_the_same_step_sees_the_field_as_run_found_it(monkeypatch, mode):
    kind = in_mode(LaysThenReads, mode, monkeypatch)
    pos, _ = places()
    trail, want = field("wrap"), field("wrap")
    pop = kind.population(N, pos=pos)
    kind.run(pop, trail)
    assert np.abs(pop.amount - want.sample(pos)).max() <= 1e-12  # not its own 5.0, nor others'
    want.deposit(pos, 5.0)
    same(trail, want)
    kind.run(pop, trail)  # the next run reads them
    assert np.abs(pop.amount - want.sample(pos)).max() <= 1e-12


class ReadsTheShape(agents.Agent):
    amount: float = 0.0

    def step(self, food):
        self.amount = food.shape[0]


class Takes(agents.Agent):
    amount: float = 0.0

    def step(self, food):
        self.amount = food.take(self.pos, 1.0)


def test_another_attribute_of_a_field_is_refused_on_its_line_naming_what_a_step_uses():
    take = r"; food.take isn't in a step yet: call food.take\(pop.pos, amount\)"
    for kind, text, more in ((ReadsTheShape, "food.shape", ""), (Takes, "food.take", take)):
        at = line_of(kind.step, text)
        with pytest.raises(TypeError, match=rf"line {at}: `{text}`: inside a step, a Field passed "
                           r"to run is used through food.sample\(point\), food.gradient\(point\) "
                           rf"and food.deposit\(point, amount\){more}"):  # fmt: skip
            kind.run(kind.population(3), field("wrap"))
    pop = ReadsTheShape.population(3)
    ReadsTheShape.run(pop, np.zeros((7, 2)))  # an array keeps its attributes
    assert (pop.amount == 7.0).all()


class SniffsAFraction(agents.Agent):
    def step(self, trail, channel):
        self.vel = agents.sniff(self, trail, ANGLE, REACH, TURN, channel=channel)


class BlockedByAFraction(agents.Agent):
    def step(self, walls, channel):
        self.vel = agents.blocked(self, walls, 0.5, channel=channel)


@pytest.mark.parametrize("mode", MODES)
def test_a_channel_that_is_not_whole_is_refused_on_its_line(monkeypatch, mode):
    for agent, call in ((SniffsAFraction, "agents.sniff"), (BlockedByAFraction, "agents.blocked")):
        kind = in_mode(agent, mode, monkeypatch)
        at = line_of(agent.step, call)
        for channels in (1, 2):
            pop = kind.population(4, pos=np.full((4, 2), 50.0), vel=np.ones((4, 2)))
            where = "" if mode == "debug" else rf"line {at}: .*"  # debug: Python's traceback
            with pytest.raises(ValueError, match=rf"{where}channel must be a whole number"):
                kind.run(pop, dome("closed", channels), 0.5, rng=np.random.default_rng(0))
        kind.run(pop, dome("closed", 2), 1.0, rng=np.random.default_rng(0))  # 1.0 is whole


def test_the_cached_kernels_that_inline_cell_are_named_after_its_source():
    import hashlib

    from kiln.agents import _advect, _cell, _rng, _sniff

    def digest(*modules):
        text = "".join(inspect.getsource(m) for m in modules)
        return hashlib.sha1(text.encode()).hexdigest()[:12]

    assert _sniff.sniff.py_func.__qualname__ == f"sniff_{digest(_cell, _rng)}"
    for kernel in (_advect.advect, _advect.advect_parallel, _advect._column):
        assert kernel.py_func.__qualname__.endswith(f"_{digest(_cell)}")
