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


class LaysTwiceWhereEast(agents.Agent):
    """Two sites, the first in an if, with amounts of their own: not read from the field."""

    def step(self, trail):
        if self.pos[0] > 150.0:
            trail.deposit(self.pos, 2.0)
        trail.deposit(self.pos, 0.7)


@pytest.mark.parametrize("mode", MODES)
def test_two_sites_are_added_in_the_order_of_the_source_to_the_bit(monkeypatch, mode):
    kind = in_mode(LaysTwiceWhereEast, mode, monkeypatch)
    pos, _ = crowd()
    trail, want = (agents.Field(SHAPE, EXTENT, cap=2.5) for _ in range(2))
    for f in (trail, want):
        f.values[:] = np.random.default_rng(4).random(f.values.shape)
    kind.run(kind.population(N, pos=pos), trail)
    east = pos[:, 0] > 150.0
    want.deposit(pos[east], 2.0)
    want.deposit(pos, 0.7)
    assert np.array_equal(trail.values, want.values)
    assert (trail.values == 2.5).any() and (trail.values < 2.5).any()  # the cap bit, not all


def test_a_tuple_amount_is_refused_in_debug_mode_too(monkeypatch):
    class LaysATuple(agents.Agent, debug=True):
        def step(self, paint):
            paint.deposit(self.pos, (0.1, 0.2, 0.3))

    with pytest.raises(ValueError, match="one number, or an array of one per channel"):
        LaysATuple.run(LaysATuple.population(3), field("wrap", channels=3))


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


def test_another_attribute_of_a_field_is_refused_on_its_line_naming_what_a_step_uses():
    at = line_of(ReadsTheShape.step, "food.shape")
    with pytest.raises(TypeError, match=rf"line {at}: `food.shape`: inside a step, a Field "
                       r"passed to run is used through food.sample\(point\), "
                       r"food.gradient\(point\), food.deposit\(point, amount\) and "
                       r"food.take\(point, amount\)$"):  # fmt: skip
        ReadsTheShape.run(ReadsTheShape.population(3), field("wrap"))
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

    from kiln.agents import _advect, _aliases, _cell, _rng, _sniff

    def digest(*modules):
        text = "".join(inspect.getsource(m) for m in modules)
        return hashlib.sha1(text.encode()).hexdigest()[:12]

    assert _sniff.sniff.py_func.__qualname__ == f"sniff_{digest(_cell, _aliases, _rng)}"
    for kernel in (_advect.advect, _advect.advect_parallel, _advect._column):
        assert kernel.py_func.__qualname__.endswith(f"_{digest(_cell, _aliases)}")


# food.take(self.pos, amount) in a step: the step stops at the take, run shares the cells out
# as Field.take does for every agent's point and ask at once, and the rest of the step runs
# with the grant. So every grant, and the field after the run, must be Field.take's for the
# positions the agents took at, bit for bit, on any number of cores and in debug mode.

BITE = 0.3


class Grazes(agents.Agent):
    asked: float = 0.0
    got: float = 0.0
    energy: float = 0.0

    def step(self, dt, food):
        self.pos += self.vel * dt
        self.asked = BITE * (0.5 + self.random())
        got = food.take(self.pos, self.asked)
        self.got = got
        self.energy += got


def crowd(seed=2):
    """Half the agents in 2% of the world, so most cells are asked for more than they hold."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform((-50.0, -20.0), (350.0, 140.0), (N, 2))
    pos[: N // 2] = rng.uniform((120.0, 50.0), (162.0, 67.0), (N // 2, 2))
    return pos, rng.normal(0, 20, (N, 2))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("edge", ["wrap", "closed"])
def test_a_take_after_a_move_gives_what_field_take_gives_at_the_moved_points(
    monkeypatch, edge, mode
):
    kind = in_mode(Grazes, mode, monkeypatch)
    pos, vel = crowd()
    food, want = field(edge), field(edge)
    pop = kind.population(N, pos=pos, vel=vel)
    kind.run(pop, 0.5, food, rng=np.random.default_rng(7))
    given = want.take(moved(pos, vel, 0.5), pop.asked)
    assert np.array_equal(pop.got, given)
    assert np.array_equal(pop.energy, given)
    assert np.array_equal(food.values, want.values)
    assert food.values.min() >= 0.0
    assert (given < pop.asked).mean() > 0.3  # contested: many got less than they asked for


class AsksByHunger(agents.Agent):
    energy: float = 0.0
    wobble: float = 0.0

    def step(self, food):
        self.wobble = self.normal(0.0, 1.0)
        hungry = self.energy < 0.05
        got = food.take(self.pos, (0.05 if hungry else 0.01) * (1.0 + self.random()))
        self.energy += got if hungry else -got


def test_an_ask_with_a_branch_and_a_draw_takes_as_in_debug_mode(monkeypatch):
    # A normal draw, then a branch and a draw inlined as the take's arguments, with a local
    # kept after the take, lost the ask's last store in numba: no agent reached the rest of
    # its step (numba's alias search missed the array; _aliases completes it)
    pos, _ = crowd()
    got = []
    for mode in MODES:
        kind = in_mode(AsksByHunger, mode, monkeypatch)
        pop, food = kind.population(N, pos=pos), field("wrap")
        rng = np.random.default_rng(5)
        for _ in range(3):
            kind.run(pop, food, rng=rng)
        got.append((pop.energy.copy(), food.values.copy()))
    for energy, values in got[:2]:
        assert np.array_equal(energy, got[2][0])
        assert np.array_equal(values, got[2][1])
    assert (got[2][0] != 0.0).all()


class Carries(agents.Agent):
    """Locals set before the take, of several types, read after it."""

    got: float = 0.0
    x: float = 0.0
    k: int = 0
    both: bool = False
    fx: float = 0.0
    fy: float = 0.0
    u: float = 0.0
    v: float = 0.0

    def step(self, dt, food):
        x = self.pos[0] * 0.5
        k = int(abs(self.pos[1])) % 7
        east = self.pos[0] > 150.0
        f = agents.seek(self, (150.0, 60.0), 30.0)
        u = self.random()
        dt = dt * 2.0  # a parameter set again: carried too
        self.got = food.take(self.pos, 0.1)
        self.x = x + dt
        self.k = k << 1  # a whole number still: a float can't shift
        self.both = east & (k > 2)  # and a bool still
        self.fx, self.fy = f
        self.u, self.v = u, self.random()  # the agent's draws go on where they were


class CarriesWithoutTaking(agents.Agent):
    """``Carries`` with its take replaced by a constant."""

    got: float = 0.0
    x: float = 0.0
    k: int = 0
    both: bool = False
    fx: float = 0.0
    fy: float = 0.0
    u: float = 0.0
    v: float = 0.0

    def step(self, dt):
        x = self.pos[0] * 0.5
        k = int(abs(self.pos[1])) % 7
        east = self.pos[0] > 150.0
        f = agents.seek(self, (150.0, 60.0), 30.0)
        u = self.random()
        dt = dt * 2.0
        self.got = 0.1
        self.x = x + dt
        self.k = k << 1
        self.both = east & (k > 2)
        self.fx, self.fy = f
        self.u, self.v = u, self.random()


@pytest.mark.parametrize("mode", MODES)
def test_locals_and_draws_go_on_across_the_take_as_in_a_step_without_one(monkeypatch, mode):
    pos, vel = crowd()
    pops = []
    for agent, given in ((Carries, (field("wrap"),)), (CarriesWithoutTaking, ())):
        kind = in_mode(agent, mode, monkeypatch)
        pop = kind.population(N, pos=pos, vel=vel)
        kind.run(pop, 0.5, *given, rng=np.random.default_rng(3))
        pops.append(pop)
    took, plain = pops
    for name in ("x", "k", "both", "fx", "fy", "u", "v"):
        assert np.array_equal(getattr(took, name), getattr(plain, name)), name
    assert took.both.any() and not took.both.all()
    assert np.array_equal(took.got, field("wrap").take(pos, 0.1))


class TakesThenReads(agents.Agent):
    before: float = 0.0
    got: float = 0.0
    after: float = 0.0

    def step(self, food):
        self.before = food.sample(self.pos)
        self.got = food.take(self.pos, 0.2)
        self.after = food.sample(self.pos)


@pytest.mark.parametrize("mode", MODES)
def test_a_read_after_the_take_sees_the_field_as_run_found_it(monkeypatch, mode):
    kind = in_mode(TakesThenReads, mode, monkeypatch)
    pos, _ = crowd()
    food, want = field("wrap"), field("wrap")
    pop = kind.population(N, pos=pos)
    kind.run(pop, food)
    assert np.array_equal(pop.after, pop.before)
    assert np.abs(pop.after - want.sample(pos)).max() <= 1e-12
    assert np.array_equal(pop.got, want.take(pos, 0.2))
    assert np.array_equal(food.values, want.values)


class TakesAndLays(agents.Agent):
    got: float = 0.0

    def step(self, food, trail):
        food.deposit(self.pos, 0.05)
        self.got = food.take(self.pos, 0.2)
        trail.deposit(self.pos, self.got)


@pytest.mark.parametrize("mode", MODES)
def test_a_step_that_takes_and_deposits_takes_first_then_adds(monkeypatch, mode):
    kind = in_mode(TakesAndLays, mode, monkeypatch)
    pos, _ = crowd()
    food, trail, want_food, want_trail = (field("wrap", seed=s) for s in (0, 1, 0, 1))
    pop = kind.population(N, pos=pos)
    kind.run(pop, food, trail)
    got = want_food.take(pos, 0.2)
    want_food.deposit(pos, 0.05)
    want_trail.deposit(pos, got)
    assert np.array_equal(pop.got, got)
    assert np.array_equal(food.values, want_food.values)
    assert np.array_equal(trail.values, want_trail.values)


@pytest.mark.parametrize("mode", MODES)
def test_on_a_capped_field_the_take_comes_before_the_deposit(monkeypatch, mode):
    kind = in_mode(TakesAndLays, mode, monkeypatch)
    pos, _ = crowd()
    food, want, trail, want_trail = (agents.Field(SHAPE, EXTENT, cap=0.6) for _ in range(4))
    for f in (food, want):
        f.values[:] = np.random.default_rng(0).random(f.values.shape)
    pop = kind.population(N, pos=pos)
    kind.run(pop, food, trail)
    got = want.take(pos, 0.2)
    want.deposit(pos, 0.05)
    assert np.array_equal(pop.got, got)
    assert np.array_equal(food.values, want.values)
    other = field("wrap", seed=0)  # deposited first, then taken: not the same field
    other.cap = 0.6
    other.deposit(pos, 0.05)
    other.take(pos, 0.2)
    assert not np.array_equal(other.values, want.values)


class TakesIfAwake(agents.Agent):
    awake: bool = True
    got: float = -1.0

    def step(self, food):
        if not self.awake:
            return  # its step ends here: it asks nothing
        self.got = food.take(self.pos, 0.2)


@pytest.mark.parametrize("mode", MODES)
def test_an_agent_that_returns_before_the_take_asks_nothing(monkeypatch, mode):
    kind = in_mode(TakesIfAwake, mode, monkeypatch)
    pos, _ = crowd()
    awake = np.arange(N) % 3 != 0
    food, want = field("wrap"), field("wrap")
    pop = kind.population(N, pos=pos, awake=awake)
    kind.run(pop, food)
    assert np.array_equal(pop.got[awake], want.take(pos[awake], 0.2))
    assert (pop.got[~awake] == -1.0).all()
    assert np.array_equal(food.values, want.values)


class TakesColour(agents.Agent):
    r: float = 0.0
    g: float = 0.0
    b: float = 0.0

    def step(self, paint):
        self.r, self.g, self.b = paint.take(self.pos, np.array([0.1, 0.2, 0.3]))


@pytest.mark.parametrize("mode", MODES)
def test_a_take_from_a_field_of_channels_gives_one_amount_each(monkeypatch, mode):
    kind = in_mode(TakesColour, mode, monkeypatch)
    pos, _ = crowd()
    paint, want = field("wrap", channels=3), field("wrap", channels=3)
    pop = kind.population(N, pos=pos)
    kind.run(pop, paint)
    given = want.take(pos, np.array([0.1, 0.2, 0.3]))
    assert np.array_equal(np.column_stack([pop.r, pop.g, pop.b]), given)
    assert np.array_equal(paint.values, want.values)


class TakesThenFails(agents.Agent):
    tag: int = 0
    when: int = 0
    got: float = 0.0

    def step(self, food, table):
        if self.when == 1:
            self.tag = table[self.tag]
        got = food.take(self.pos, 0.2)
        if self.when == 2:  # before the second half's first store: replayed as it started
            self.tag = table[self.tag] + 0
        self.got = got


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("when", [1, 2], ids=["before the take", "after it"])
def test_a_run_that_raises_takes_nothing_and_names_the_line(monkeypatch, mode, when):
    kind = in_mode(TakesThenFails, mode, monkeypatch)
    pos, _ = crowd()
    food = field("wrap")
    before = food.values.copy()
    tag = np.zeros(N, np.int64)
    tag[N // 2] = 9  # past the table's end
    pop = kind.population(N, pos=pos, tag=tag, when=when)
    at = line_of(TakesThenFails.step, "table[self.tag]" if when == 1 else "table[self.tag] + 0")
    with pytest.raises(IndexError, match=rf"line {at}"):
        kind.run(pop, food, np.zeros(3, np.int64))
    assert np.array_equal(food.values, before)
    pop.tag[N // 2] = 0  # mended, the next run takes once
    kind.run(pop, food, np.zeros(3, np.int64))
    want = field("wrap")
    assert np.array_equal(pop.got, want.take(pos, 0.2))
    assert np.array_equal(food.values, want.values)


class DrawsAcrossAFailure(agents.Agent):
    bad: int = 0
    got: float = 0.0

    def step(self, food, table):
        u = self.random()
        got = food.take(self.pos, 0.1)
        v = self.random()
        k = int(v * 10.0) if self.bad == 1 else 0
        self.got = got + table[k] + u


def test_an_error_after_the_take_is_replayed_with_the_agents_own_draws(monkeypatch):
    pos, _ = crowd()
    bad = np.zeros(N, np.int64)
    bad[N // 3] = 1
    at = line_of(DrawsAcrossAFailure.step, "table[k]")
    said = []
    for mode in MODES:
        kind = in_mode(DrawsAcrossAFailure, mode, monkeypatch)
        pop = kind.population(N, pos=pos, bad=bad)
        with pytest.raises(IndexError, match=rf"line {at}") as error:
            kind.run(pop, field("wrap"), np.zeros(3), rng=np.random.default_rng(11))
        said.append(str(error.value).split("line", 1)[1])
    assert said[0] == said[1] == said[2], said  # one core and all cores: debug's index


class EatsThenFails(agents.Agent):
    """An error after a line that reads and writes a field: the replay starts from where
    the first half left the field, so it says the line, as debug does."""

    e: float = 0.0
    sort: int = 0

    def step(self, food, table):
        self.e += 2.0 * food.take(self.pos, 0.2)
        self.e += table[self.sort + 3]


@pytest.mark.parametrize("mode", MODES)
def test_an_error_after_a_line_that_reads_and_writes_a_field_names_its_line(monkeypatch, mode):
    kind = in_mode(EatsThenFails, mode, monkeypatch)
    pos, _ = crowd()
    sort = np.zeros(N, np.int64)
    sort[N // 2] = 5  # past the table's end
    food = field("wrap")
    before = food.values.copy()
    at = line_of(EatsThenFails.step, "table[self.sort + 3]")
    with pytest.raises(IndexError, match=rf"line {at}: .*index 8 is out of bounds"):
        kind.run(kind.population(N, pos=pos, sort=sort), food, np.zeros(4))
    assert np.array_equal(food.values, before)


class AsksTooLittle(agents.Agent):
    ask: float = 0.2

    def step(self, food):
        self.ask += food.take(self.pos, self.ask)


@pytest.mark.parametrize("mode", ["one core", "all cores"])
def test_a_negative_ask_is_refused_on_its_line_and_nothing_is_taken(monkeypatch, mode):
    kind = in_mode(AsksTooLittle, mode, monkeypatch)
    pos, _ = crowd()
    ask = np.full(N, 0.2)
    ask[11] = -1.0
    food = field("wrap")
    before = food.values.copy()
    at = line_of(AsksTooLittle.step, "food.take")
    with pytest.raises(ValueError, match=rf"line {at}: .*finite and 0 or more"):
        kind.run(kind.population(N, pos=pos, ask=ask), food)
    assert np.array_equal(food.values, before)


class KeepsAnArray(agents.Agent):
    x: float = 0.0

    def step(self, food):
        p = self.pos
        food.take(self.pos, 0.1)
        self.x = p[0]


@pytest.mark.parametrize("mode", ["one core", "debug"])
def test_a_local_holding_an_array_across_the_take_is_refused_on_the_takes_line(monkeypatch, mode):
    kind = in_mode(KeepsAnArray, mode, monkeypatch)
    says = "p is read after the take, and holds an array: a local carried across a take is"
    at = line_of(KeepsAnArray.step, "food.take")
    with pytest.raises(TypeError, match=(rf"line {at}: .*" if mode != "debug" else "") + says):
        kind.run(kind.population(3), field("wrap"))


class KeepsNone(agents.Agent):
    x: float = 0.0

    def step(self, food):
        p = None
        food.take(self.pos, 0.1)
        self.x = 1.0 if p is None else 0.0


def test_a_local_holding_none_across_the_take_is_said_in_words():
    at = line_of(KeepsNone.step, "food.take")
    with pytest.raises(TypeError, match=rf"line {at}: .*p is read after the take, and holds None:"):
        KeepsNone.run(KeepsNone.population(3), field("wrap"))


def takes_twice():
    class TakesTwice(agents.Agent):
        def step(self, food):
            a = food.take(self.pos, 0.1)
            b = food.take(self.pos, 0.1)  # second
            self.pos[0] += a + b


def takes_in_a_loop():
    class TakesInALoop(agents.Agent):
        def step(self, food):
            for _ in range(2):
                self.pos[0] += food.take(self.pos, 0.1)


def takes_in_an_if():
    class TakesInAnIf(agents.Agent):
        def step(self, food):
            if self.pos[0] > 0:
                self.pos[0] += food.take(self.pos, 0.1)


def takes_in_a_longer_line():
    class TakesInALongerLine(agents.Agent):
        def step(self, food):
            self.pos[0] += min(food.take(self.pos, 0.1), 0.05)


def takes_by_name():
    class TakesByName(agents.Agent):
        def step(self, food):
            self.pos[0] += food.take(self.pos, amount=0.1)


def takes_unset():
    class TakesUnset(agents.Agent):
        def step(self, food):
            if self.pos[0] > 0:
                x = 1.0
            food.take(self.pos, 0.1)
            self.pos[0] = x


def takes_apart():
    class TakesApart(agents.Agent):
        def step(self, oxygen, nutrient):
            air = oxygen.take(self.pos, 0.1)
            self.pos[0] += air
            self.pos[1] += nutrient.take(self.pos, 0.1)


def takes_third_apart():
    class TakesThirdApart(agents.Agent):
        def step(self, oxygen, nutrient, water):
            self.vel[0] += oxygen.take(self.pos, 0.1)
            self.vel[1] += nutrient.take(self.pos, 0.1)  # second
            self.pos[0] = 0.0
            self.vel[1] += water.take(self.pos, 0.1)


def takes_with_a_grant():
    class TakesWithAGrant(agents.Agent):
        def step(self, oxygen, nutrient):
            air = oxygen.take(self.pos, 0.1)
            self.pos[1] += nutrient.take(self.pos, 0.2 - air)


def takes_after_a_walrus():
    class TakesAfterAWalrus(agents.Agent):
        def step(self, food):
            if (w := self.pos[0]) > 0:
                self.pos[1] = 0.0
            food.take(self.pos, 0.1)
            self.pos[0] = w


def takes_and_writes():
    class TakesAndWrites(agents.Agent):
        def step(self, food, table):
            table[0] = 1.0
            food.take(self.pos, 0.1)


@pytest.mark.parametrize(
    ("make", "text", "says"),
    [
        (
            takes_twice,
            "# second",
            r"a step takes once from a field, and this one takes from "
            r"food on line \d+ already",
        ),
        (
            takes_apart,
            "nutrient.take",
            r"isn't next to the take on line \d+; .* put the takes "
            "next to each other",
        ),
        (
            takes_third_apart,
            "water.take",
            rf"isn't next to the take on line {line_of(takes_third_apart, '# second')}; ",
        ),
        (takes_with_a_grant, "nutrient.take", r"reads air, which the take on line \d+ gives"),
        (takes_in_a_loop, "food.take", "is inside a loop; a step takes on a line of its own"),
        (takes_in_an_if, "food.take", r"is inside an if; .* To take only sometimes, ask for 0"),
        (
            takes_in_a_longer_line,
            "food.take",
            r"is part of a longer line; .* as got = food.take"
            r"\(self.pos, bite\), then uses got on the next line",
        ),
        (takes_by_name, "food.take", "food.take takes one point and the amount the agent asks"),
        (takes_unset, "food.take", "x is read after the take, and an agent may reach the take"),
        (takes_after_a_walrus, "food.take", "w is read after the take, and is set with := before"),
    ],
    ids=[
        "twice",
        "apart",
        "third apart",
        "a grant",
        "loop",
        "if",
        "longer line",
        "by name",
        "unset",
        "walrus",
    ],
)
def test_a_take_kiln_cannot_split_at_is_refused_on_its_line(make, text, says):
    with pytest.raises(TypeError, match=rf"line {line_of(make, text)}: .*{says}"):
        make()


def test_a_step_that_takes_and_writes_into_an_array_passed_to_run_is_refused():
    with pytest.raises(TypeError, match=r"takes from food, and writes into table, passed to run"):
        takes_and_writes()


def test_a_tree_that_takes_is_refused_where_the_class_is_made():
    with pytest.raises(TypeError, match=r"line \d+: `food.take\(self.pos, 0.1\)`: a take is "
                       r"shared out between every agent's ask"):  # fmt: skip

        class TakesInALeaf(agents.Agent):
            @agents.leaf
            def eat(self, food):
                self.pos[0] += food.take(self.pos, 0.1)
                return agents.SUCCESS

            tree = agents.Sequence(eat)


# -- several takes at one cut: from distinct fields, on consecutive lines -------------------


class BreathesAndEats(agents.Agent):
    asked: float = 0.0
    air: float = 0.0
    got: float = 0.0
    energy: float = 1.0

    def step(self, dt, oxygen, nutrient):
        self.pos += self.vel * dt
        self.asked = BITE * (0.5 + self.random())
        air = oxygen.take(self.pos, 0.05)
        got = nutrient.take(self.pos, self.asked)
        self.air = air
        self.got = got
        self.energy += 2.0 * got - air


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("edge", ["wrap", "closed"])
def test_two_takes_from_two_fields_give_two_field_takes_at_the_moved_points(
    monkeypatch, edge, mode
):
    kind = in_mode(BreathesAndEats, mode, monkeypatch)
    pos, vel = crowd()
    oxygen, nutrient, want_oxygen, want_nutrient = (field(edge, seed=s) for s in (3, 4, 3, 4))
    pop = kind.population(N, pos=pos, vel=vel)
    kind.run(pop, 0.5, oxygen, nutrient, rng=np.random.default_rng(7))
    at = moved(pos, vel, 0.5)
    air = want_oxygen.take(at, 0.05)
    got = want_nutrient.take(at, pop.asked)
    assert np.array_equal(pop.air, air)
    assert np.array_equal(pop.got, got)
    assert np.array_equal(pop.energy, 1.0 + (2.0 * got - air))
    assert np.array_equal(oxygen.values, want_oxygen.values)
    assert np.array_equal(nutrient.values, want_nutrient.values)
    assert (got < pop.asked).mean() > 0.3  # contested


class BreathesBlindly(agents.Agent):
    """A take whose grant isn't used, next to one on an arithmetic line."""

    energy: float = 0.0

    def step(self, oxygen, nutrient):
        oxygen.take(self.pos, 0.05)
        self.energy += 2.0 * nutrient.take(self.pos, BITE)


@pytest.mark.parametrize("mode", MODES)
def test_a_take_as_a_statement_and_a_take_in_arithmetic_take_as_field_take(monkeypatch, mode):
    kind = in_mode(BreathesBlindly, mode, monkeypatch)
    pos, _ = crowd()
    oxygen, nutrient, want_oxygen, want_nutrient = (field("wrap", seed=s) for s in (3, 4, 3, 4))
    pop = kind.population(N, pos=pos)
    kind.run(pop, oxygen, nutrient)
    want_oxygen.take(pos, 0.05)
    assert np.array_equal(pop.energy, 2.0 * want_nutrient.take(pos, BITE))
    assert np.array_equal(oxygen.values, want_oxygen.values)
    assert np.array_equal(nutrient.values, want_nutrient.values)


def test_the_same_field_for_two_takes_is_refused_at_the_run():
    food = field("wrap")
    before = food.values.copy()
    with pytest.raises(TypeError, match="run got the same Field for oxygen and nutrient, which the "
                       "step takes from both"):  # fmt: skip
        BreathesBlindly.run(BreathesBlindly.population(3), food, food)
    assert np.array_equal(food.values, before)


# -- a local view of a column, written by one take and read by the next ---------------------


def views_the_velocity(debug):
    class ViewsTheVelocity(agents.Agent, debug=debug):
        e: float = 0.0

        def step(self, food, oxygen):
            v = self.vel
            self.vel[0] += 10.0 * food.take(self.pos, BITE)
            self.e = oxygen.take(self.pos, 0.01 * abs(v[0]))  # second


def slices_the_velocity(debug):
    class SlicesTheVelocity(agents.Agent, debug=debug):
        e: float = 0.0

        def step(self, food, oxygen):
            v, p = self.vel[:1], self.pos
            w = v
            self.vel[0] += 10.0 * food.take(p, BITE)
            self.e = oxygen.take(self.pos, 0.01 * abs(w[0]))  # second


def writes_through_a_view(debug):
    class WritesThroughAView(agents.Agent, debug=debug):
        e: float = 0.0

        def step(self, food, oxygen):
            v = self.vel
            v[0] += 10.0 * food.take(self.pos, BITE)
            self.e = oxygen.take(self.pos, 0.01 * abs(self.vel[0]))  # second


@pytest.mark.parametrize("debug", [False, True], ids=["compiled", "debug"])
@pytest.mark.parametrize(
    ("make", "says"),
    [
        (views_the_velocity, r"reads v, a view of self.vel, which the take on line \d+ writes"),
        (slices_the_velocity, r"reads w, a view of self.vel, which the take on line \d+ writes"),
        (writes_through_a_view, r"reads self.vel, which the take on line \d+ writes"),
    ],
    ids=["view", "slice of a view", "write through a view"],
)
def test_a_take_reading_a_column_an_earlier_take_writes_through_a_view_is_refused(
    make, says, debug
):
    at = line_of(make, "# second")
    with pytest.raises(TypeError, match=rf"line {at}: .*{says}; Kiln shares out"):
        make(debug)


class CopiesTheVelocity(agents.Agent):
    """A number copied before the takes, and a view bound after them: as plain Python."""

    e: float = 0.0
    x: float = 0.0

    def step(self, food, oxygen):
        vx = self.vel[0]
        self.vel[0] += 10.0 * food.take(self.pos, BITE)
        self.e = oxygen.take(self.pos, 0.01 * abs(vx))
        v = self.vel
        self.x = v[0]


@pytest.mark.parametrize("mode", MODES)
def test_a_copy_before_the_takes_and_a_view_after_them_read_as_in_python(monkeypatch, mode):
    kind = in_mode(CopiesTheVelocity, mode, monkeypatch)
    pos, vel = crowd()
    food, oxygen, want_food, want_oxygen = (field("wrap", seed=s) for s in (3, 4, 3, 4))
    pop = kind.population(N, pos=pos, vel=vel)
    kind.run(pop, food, oxygen)
    moved_x = vel[:, 0] + 10.0 * want_food.take(pos, BITE)
    assert np.array_equal(pop.e, want_oxygen.take(pos, 0.01 * np.abs(vel[:, 0])))
    assert np.array_equal(pop.vel[:, 0], moved_x)
    assert np.array_equal(pop.x, moved_x)
    assert np.array_equal(food.values, want_food.values)
    assert np.array_equal(oxygen.values, want_oxygen.values)


class KeepsAView(agents.Agent):
    x: float = 0.0

    def step(self, food):
        v = self.vel
        self.vel[0] += food.take(self.pos, 0.1)
        self.x = v[0]


@pytest.mark.parametrize("mode", MODES)
def test_a_view_of_a_column_across_the_take_is_refused_as_an_array(monkeypatch, mode):
    kind = in_mode(KeepsAView, mode, monkeypatch)
    says = "v is read after the take, and holds an array: a local carried across a take is"
    at = line_of(KeepsAView.step, "food.take")
    with pytest.raises(TypeError, match=(rf"line {at}: .*" if mode != "debug" else "") + says):
        kind.run(kind.population(3), field("wrap"))
