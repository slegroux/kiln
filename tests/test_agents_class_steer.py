"""Steering inside an agent class's step: ``agents.seek(self, ...)`` is this agent's force.

Each of the 14 steering functions, called with ``self`` first, must give the row the array
function gives for the same agents: one step, to 1e-12, on one core, on all cores and with
``debug=True``. ``wander`` draws the agent's own random numbers (``_rng``), so a
``Generator`` that replays those draws hands the array function the same ones; it is
also checked by what it must do: push sideways to the velocity, as hard as ``strength``
on average.
"""

import hashlib
import inspect
import math
import os
import re
import subprocess
import sys
import types
import warnings

import numba
import numpy as np
import pytest

from kiln import agents
from kiln.agents import _compile, _one, _rng
from kiln.agents import agent as agent_module

N = 600
R = 25.0  # sensed
SIZE = 300.0


class Forces(agents.Agent):
    fx: float = 0.0
    fy: float = 0.0


class Seeks(Forces):
    def step(self, tx, ty, speed):
        self.fx, self.fy = agents.seek(self, (tx, ty), speed)


class Arrives(Forces):
    def step(self, target, speed, slow):
        self.fx, self.fy = agents.arrive(self, target, speed, slow)


class Flees(Forces):
    def step(self, threat, speed, radius):
        self.fx, self.fy = agents.flee(self, threat, speed, radius)


class FleesFar(Forces):
    def step(self, threat, speed):
        self.fx, self.fy = agents.flee(self, threat, speed)


class Pursues(Forces):
    def step(self, target, target_vel, speed, lead):
        self.fx, self.fy = agents.pursue(self, target, target_vel, speed, max_lead=lead)


class PursuesWithoutLimit(Forces):
    def step(self, target, target_vel, speed):
        self.fx, self.fy = agents.pursue(self, target, target_vel, speed, max_lead=None)


class Evades(Forces):
    def step(self, threat, threat_vel, speed, radius, lead):
        self.fx, self.fy = agents.evade(self, threat, threat_vel, speed, radius, max_lead=lead)


class Separates(Forces):
    def step(self, radius):
        self.fx, self.fy = agents.separate(self, radius)


class SeparatesInAMask(Forces):
    def step(self, radius, mask):
        self.fx, self.fy = agents.separate(self, radius, mask)


class SeparatesWithoutAMask(Forces):
    def step(self, radius):
        self.fx, self.fy = agents.separate(self, radius, mask=None)


class Aligns(Forces):
    def step(self, radius):
        self.fx, self.fy = agents.align(self, radius)


class Coheres(Forces):
    def step(self, radius):
        self.fx, self.fy = agents.cohere(self, radius)


class Follows(Forces):
    def step(self, flow, speed):
        self.fx, self.fy = agents.follow(self, flow, speed)


class Drifts(Forces):
    def step(self, flow):
        self.fx, self.fy = agents.drift(self, flow)


class FollowsAPath(Forces):
    def step(self, path, radius, speed, closed, ahead):
        self.fx, self.fy = agents.follow_path(
            self, path, radius, speed, closed=closed, look_ahead=ahead
        )


class StaysIn(Forces):
    def step(self, bounds, margin, speed):
        self.fx, self.fy = agents.contain(self, bounds, margin, speed)


class StaysInTheWalls(Forces):
    def step(self, margin, speed):
        self.fx, self.fy = agents.contain(self, WALLS, margin, speed)


class Avoids(Forces):
    def step(self, centers, radii):
        self.fx, self.fy = agents.avoid(self, centers, radii, look_ahead=1.5)


class Wanders(Forces):
    def step(self, strength):
        self.fx, self.fy = agents.wander(self, strength)


def debug_of(kind):
    """The same class with ``debug=True``: the step runs as plain Python."""
    return types.new_class(kind.__name__ + "Debug", (kind,), {"debug": True})


DEBUG = {}


def world(seed=3):
    """600 agents: some still, some on one point, some fast, a few near every obstacle."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, SIZE, (N, 2))
    vel = rng.normal(0, 40, (N, 2))
    vel[:20] = 0.0  # still
    pos[20:25] = pos[25:30]  # on one point
    vel[30:40] *= 4  # fast
    pos[40:44] = CENTERS[1] + [[1.0, 0.0], [0.0, -3.0], [0.0, 0.0], [10.0, 10.0]]  # inside
    pos[44], vel[44] = CENTERS[0] - [60.0, 0.0], [50.0, 0.0]  # head on
    return pos, vel


CENTERS = np.array([[50.0, 50.0], [120.0, 90.0], [160.0, 160.0], [240.0, 60.0]])
RADII = np.array([15.0, 25.0, 10.0, 30.0])
PATH = np.array([[10.0, 10.0], [150.0, 30.0], [280.0, 160.0], [180.0, 270.0], [20.0, 120.0]])
TARGET = np.array([150.0, 120.0])
TARGET_VEL = np.array([30.0, -20.0])
MASK = np.random.default_rng(5).random(N) < 0.6
BOUNDS = ((20, 20), (280.0, 280.0))
WALLS = BOUNDS  # read from the module


def flow(edge):
    field = agents.FlowField((9, 7), (SIZE, SIZE), edge=edge)
    field.fill_noise(0.01)
    field.vectors[...] *= np.random.default_rng(1).uniform(0.2, 2.0, (9, 7, 1))
    return field


WRAP, CLOSED, WAKES = flow("wrap"), flow("closed"), flow("closed")
WAKES.stir(np.random.default_rng(2).uniform(0, SIZE, (40, 2)), (30.0, -20.0))  # read too
PATH32 = np.random.default_rng(0).uniform(0, SIZE, (6, 2)).astype(np.float32)

# (id, class, run's arguments, the array function on the same agents, how to sense)
CASES = [
    ("seek", Seeks, (150.0, 120, 80.0), lambda p: agents.seek(p, (150.0, 120), 80.0), None),
    ("arrive", Arrives, (TARGET, 80.0, 60.0), lambda p: agents.arrive(p, TARGET, 80.0, 60.0), None),
    ("flee", Flees, (TARGET, 80.0, 70.0), lambda p: agents.flee(p, TARGET, 80.0, 70.0), None),
    ("flee, no radius", FleesFar, (TARGET, 80.0), lambda p: agents.flee(p, TARGET, 80.0), None),
    (
        "pursue",
        Pursues,
        (TARGET, TARGET_VEL, 80.0, 1.0),
        lambda p: agents.pursue(p, TARGET, TARGET_VEL, 80.0, max_lead=1.0),
        None,
    ),
    (
        "pursue, no limit",
        PursuesWithoutLimit,
        (TARGET, TARGET_VEL, 80.0),
        lambda p: agents.pursue(p, TARGET, TARGET_VEL, 80.0),
        None,
    ),
    (
        "evade",
        Evades,
        (TARGET, TARGET_VEL, 80.0, 90.0, 0.5),
        lambda p: agents.evade(p, TARGET, TARGET_VEL, 80.0, 90.0, max_lead=0.5),
        None,
    ),
    ("separate", Separates, (12.0,), lambda p: agents.separate(p, 12.0), R),
    ("separate, sensed in a cone", Separates, (12.0,), lambda p: agents.separate(p, 12.0), "fov"),
    (
        "separate, a mask",
        SeparatesInAMask,
        (12.0, MASK),
        lambda p: agents.separate(p, 12.0, MASK),
        R,
    ),
    (
        "separate, mask=None",
        SeparatesWithoutAMask,
        (25.0,),
        lambda p: agents.separate(p, 25.0),
        R,
    ),
    ("align", Aligns, (R,), lambda p: agents.align(p, R), R),
    ("align, sensed in a cone", Aligns, (15.0,), lambda p: agents.align(p, 15.0), "fov"),
    ("cohere", Coheres, (20.0,), lambda p: agents.cohere(p, 20.0), R),
    ("cohere, sensed in a cone", Coheres, (R,), lambda p: agents.cohere(p, R), "fov"),
    ("follow", Follows, (WRAP, 80.0), lambda p: agents.follow(p, WRAP, 80.0), None),
    ("follow, closed", Follows, (CLOSED, 80.0), lambda p: agents.follow(p, CLOSED, 80.0), None),
    ("follow, with wakes", Follows, (WAKES, 80.0), lambda p: agents.follow(p, WAKES, 80.0), None),
    ("drift", Drifts, (WRAP,), lambda p: agents.drift(p, WRAP), None),
    ("drift, with wakes", Drifts, (WAKES,), lambda p: agents.drift(p, WAKES), None),
    (
        "follow_path",
        FollowsAPath,
        (PATH, 15.0, 80.0, False, 0.25),
        lambda p: agents.follow_path(p, PATH, 15.0, 80.0),
        None,
    ),
    (
        "follow_path, closed",
        FollowsAPath,
        (PATH, 15.0, 80.0, True, 0.5),
        lambda p: agents.follow_path(p, PATH, 15.0, 80.0, closed=True, look_ahead=0.5),
        None,
    ),
    (
        "contain",
        StaysInTheWalls,
        (30.0, 80.0),
        lambda p: agents.contain(p, BOUNDS, 30.0, 80.0),
        None,
    ),
    (
        "contain, no margin",
        StaysIn,
        (np.array(BOUNDS, np.float64), 0.0, 80.0),
        lambda p: agents.contain(p, BOUNDS, 0.0, 80.0),
        None,
    ),
    (
        "avoid",
        Avoids,
        (CENTERS, RADII),
        lambda p: agents.avoid(p, CENTERS, RADII, look_ahead=1.5),
        None,
    ),
    (
        "avoid, one radius",
        Avoids,
        (CENTERS, 20),
        lambda p: agents.avoid(p, CENTERS, 20, look_ahead=1.5),
        None,
    ),
    # float32 inputs are read as float64, as the array functions read them: at a path's
    # vertex two segments tie to the last bit, so float32 maths would pick the other one.
    (
        "follow_path, a float32 path",
        FollowsAPath,
        (PATH32, 15.0, 80.0, True, 0.25),
        lambda p: agents.follow_path(p, PATH32, 15.0, 80.0, closed=True),
        None,
    ),
    (
        "avoid, float32 obstacles",
        Avoids,
        (CENTERS.astype(np.float32), RADII.astype(np.float32)),
        lambda p: agents.avoid(
            p, CENTERS.astype(np.float32), RADII.astype(np.float32), look_ahead=1.5
        ),
        None,
    ),
    (
        "pursue, float32 targets",
        Pursues,
        (TARGET.astype(np.float32), TARGET_VEL.astype(np.float32), 80.0, 1.0),
        lambda p: agents.pursue(
            p, TARGET.astype(np.float32), TARGET_VEL.astype(np.float32), 80.0, max_lead=1.0
        ),
        None,
    ),
    # None passed to run, as the array functions take it: no limit, no mask.
    (
        "pursue, max_lead None passed to run",
        Pursues,
        (TARGET, TARGET_VEL, 80.0, None),
        lambda p: agents.pursue(p, TARGET, TARGET_VEL, 80.0),
        None,
    ),
    (
        "separate, mask None passed to run",
        SeparatesInAMask,
        (12.0, None),
        lambda p: agents.separate(p, 12.0),
        R,
    ),
]

MODES = ["one core", "all cores", "debug"]


def in_mode(kind, mode, monkeypatch):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if mode == "all cores" else 10**12)
    if mode != "debug":
        return kind
    if kind not in DEBUG:
        DEBUG[kind] = debug_of(kind)
    return DEBUG[kind]


def sensed(pop, how):
    if how == "fov":
        pop.sense(R, fov=np.pi)
    elif how is not None:
        pop.sense(how)


def force(pop):
    return np.column_stack([pop.fx, pop.fy])


# All cores runs one case per steering function. The step is spliced into the loop, the
# same body in range as in prange, so a function's other cases (a branch, a None, float32,
# a cone or a mask) differ from it on one core as they would on all cores.
ALL_CORES = {
    "seek", "arrive", "flee", "pursue", "evade", "separate, a mask", "align", "cohere",
    "follow, with wakes", "drift, with wakes", "follow_path, closed", "contain", "avoid",
}  # fmt: skip


@pytest.mark.parametrize(
    ("kind", "args", "want", "senses", "mode"),
    [
        pytest.param(*case[1:], mode, id=f"{case[0]}-{mode}")
        for mode in MODES
        for case in CASES
        if mode != "all cores" or case[0] in ALL_CORES
    ],
)
def test_steer_in_a_step_gives_the_array_functions_row(monkeypatch, kind, args, want, senses, mode):
    kind = in_mode(kind, mode, monkeypatch)
    pos, vel = world()
    theirs = agents.Population(N)
    theirs.pos[:], theirs.vel[:] = pos, vel
    sensed(theirs, senses)
    ours = kind.population(N, pos=pos, vel=vel)
    sensed(ours, senses)
    kind.run(ours, *args)
    expected = want(theirs)
    assert (np.abs(expected).sum(axis=1) > 0).sum() >= 30  # not a test of zeros
    assert np.abs(force(ours) - expected).max() <= 1e-12
    if mode == "all cores":
        assert kind._step.kernel_cores is not None
    assert np.array_equal(ours.pos, pos) and np.array_equal(ours.vel, vel)  # read, not moved


def test_steer_sees_every_case_it_should():
    # The world above reaches the branches: agents inside an obstacle and head on to one
    # (avoid), still ones, straying from the path and on it (follow_path), at the walls.
    pos, vel = world()
    pop = agents.Population(N)
    pop.pos[:], pop.vel[:] = pos, vel
    inside = np.hypot(*(pos - CENTERS[1]).T) <= RADII[1]
    assert inside[40:44].all()
    assert np.abs(agents.avoid(pop, CENTERS, RADII, look_ahead=1.5)[44]).sum() > 0  # head on
    ahead = pos + vel * 0.25  # where follow_path looks, and how far from the path that is
    gap = np.full(N, np.inf)
    for a, b in zip(PATH[:-1], PATH[1:], strict=True):
        t = np.clip((ahead - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        gap = np.minimum(gap, np.hypot(*(ahead - a - t[:, None] * (b - a)).T))
    assert 30 < (gap < 15.0).sum() < N - 30  # some on the path, some straying
    assert (agents.contain(pop, BOUNDS, 30.0, 80.0) != 0).any(axis=1).sum() > 30


class Replay(np.random.Generator):
    """A generator that hands out the draws it is given, for the array function."""

    def __init__(self, draws):
        super().__init__(np.random.PCG64(0))
        self.draws = draws

    def standard_normal(self, size=None, dtype=np.float64, out=None):
        return self.draws.reshape(size).copy()


@pytest.mark.parametrize("mode", MODES)
def test_steer_wander_draws_the_agents_own_normal_numbers(monkeypatch, mode):
    kind = in_mode(Wanders, mode, monkeypatch)
    pos, vel = world()
    ours = kind.population(N, pos=pos, vel=vel)
    kind.run(ours, 30.0, rng=np.random.default_rng(11))
    theirs = agents.Population(N)
    theirs.pos[:], theirs.vel[:] = pos, vel
    key = np.random.default_rng(11).integers(2**64, dtype=np.uint64)  # what run takes
    draws = np.array([_rng.gauss(key, ident, 0) for ident in ours.id])  # its first draw
    expected = agents.wander(theirs, 30.0, Replay(draws))
    assert np.abs(force(ours) - expected).max() <= 1e-12


def test_steer_wander_on_all_cores_pushes_sideways(monkeypatch):
    kind = in_mode(Wanders, "all cores", monkeypatch)
    n = 20_000
    rng = np.random.default_rng(4)
    vel = rng.normal(0, 40, (n, 2))
    pop = kind.population(n, pos=rng.uniform(0, SIZE, (n, 2)), vel=vel)
    kind.run(pop, 30.0, rng=rng)
    f = force(pop)
    assert np.abs(np.einsum("ij,ij->i", f, vel)).max() <= 1e-9 * np.abs(f).max() * 160
    # Sideways, the push is one normal draw: |f| is 30 |N(0, 1)|, 30 sqrt(2 / pi) on average.
    assert np.hypot(*f.T).mean() == pytest.approx(30 * math.sqrt(2 / math.pi), rel=0.03)
    assert kind._step.kernel_cores is not None
    kind.run(pop, 0.0, rng=rng)
    assert not force(pop).any()


class Twice(Forces):
    """One function called twice: two inlined copies, on all cores.

    This guards the rewrite's ``_kiln_i + 0`` (``_rewrite._passed_row``): with the row
    passed as the loop's index itself, numba refuses the step on all cores ("Overwrite of
    parallel loop index"). If a numba version folds ``+ 0`` back into the index, this
    test fails on all cores.
    """

    def step(self, speed):
        ax, ay = agents.seek(self, (100.0, 100.0), speed)
        bx, by = agents.seek(self, (200.0, 50.0), speed)
        sx, sy = agents.separate(self, 10.0)
        tx, ty = agents.separate(self, 20.0)
        self.fx, self.fy = ax + bx + sx + tx, ay + by + sy + ty


@pytest.mark.parametrize("mode", MODES)
def test_steer_one_function_called_twice_in_a_step_runs_on_all_cores(monkeypatch, mode):
    kind = in_mode(Twice, mode, monkeypatch)
    pos, vel = world()
    theirs = agents.Population(N)
    theirs.pos[:], theirs.vel[:] = pos, vel
    theirs.sense(R)
    ours = kind.population(N, pos=pos, vel=vel)
    ours.sense(R)
    kind.run(ours, 50.0)
    expected = agents.seek(theirs, (100.0, 100.0), 50.0) + agents.seek(theirs, (200.0, 50.0), 50.0)
    expected += agents.separate(theirs, 10.0) + agents.separate(theirs, 20.0)
    assert np.abs(force(ours) - expected).max() <= 1e-12
    if mode == "all cores":
        assert kind._step.kernel_cores is not None


class Chases(Forces):
    def step(self, speed):  # the nearest neighbour, named by where it is and how it moves
        best = math.inf
        tx = ty = tvx = tvy = 0.0
        for other in self.neighbours:
            if other.distance < best:
                best = other.distance
                tx, ty = other.pos[0], other.pos[1]
                tvx, tvy = other.vel[0], other.vel[1]
        if best < math.inf:
            self.fx, self.fy = agents.pursue(self, (tx, ty), (tvx, tvy), speed, max_lead=1.0)


class FleesEach(Forces):
    def step(self, speed):  # a neighbour's own row, other.pos, as the threat
        for other in self.neighbours:
            ex, ey = agents.flee(self, other.pos, speed)
            self.fx += ex
            self.fy += ey


@pytest.mark.parametrize("mode", MODES)
def test_steer_pursue_names_its_target_by_where_it_is_and_how_it_moves(monkeypatch, mode):
    kind = in_mode(Chases, mode, monkeypatch)
    pos, vel = world()
    ours = kind.population(N, pos=pos, vel=vel)
    ours.sense(R)
    kind.run(ours, 80.0)
    theirs = agents.Population(N)
    theirs.pos[:], theirs.vel[:] = pos, vel
    theirs.sense(R)
    prey = theirs.senses.nearest
    has = prey >= 0
    chase = agents.pursue(theirs, theirs.pos[prey], theirs.vel[prey], 80.0, max_lead=1.0)
    expected = np.where(has[:, None], chase, 0.0)
    assert has.sum() > 100
    assert np.abs(force(ours) - expected).max() <= 1e-12


@pytest.mark.parametrize("mode", MODES)
def test_steer_takes_a_neighbours_row_as_a_point(monkeypatch, mode):
    kind = in_mode(FleesEach, mode, monkeypatch)
    pos, vel = world()
    ours = kind.population(N, pos=pos, vel=vel)
    ours.sense(R)
    kind.run(ours, 80.0)
    start, neighbour, _ = _compile.neighbour_lists(ours)
    src = np.repeat(np.arange(N), np.diff(start))
    pairs = agents.Population(len(src))  # one agent per pair, fleeing that neighbour
    pairs.pos[:], pairs.vel[:] = pos[src], vel[src]
    each = agents.flee(pairs, pos[neighbour], 80.0)
    expected = np.column_stack([np.bincount(src, each[:, c], N) for c in range(2)])
    assert len(src) > 1000
    assert np.abs(force(ours) - expected).max() <= 1e-9  # summed in another order


class SeparatesFar(Forces):
    def step(self):
        self.fx, self.fy = agents.separate(self, 40.0)  # beyond what was sensed


class SlowsBackwards(Forces):
    def step(self):
        self.fx, self.fy = agents.seek(self, (0.0, 0.0), -1.0)


def line_of(kind, text):
    lines, first = inspect.getsourcelines(kind.step)
    return first + next(k for k, s in enumerate(lines) if text in s)


@pytest.mark.parametrize("mode", MODES)
def test_steer_beyond_the_sensed_radius_is_refused_on_its_line(monkeypatch, mode):
    kind = in_mode(SeparatesFar, mode, monkeypatch)
    pop = kind.population(50, pos=np.random.default_rng(0).uniform(0, 30, (50, 2)))
    pop.sense(R)
    at = line_of(SeparatesFar, "agents.separate")
    where = "" if mode == "debug" else rf"line {at}: `.*agents.separate\(self, 40.0\).*`: "
    with pytest.raises(ValueError, match=where + r"the radius reaches beyond the last pop.sense"):
        kind.run(pop)
    assert not pop.fx.any()


@pytest.mark.parametrize("mode", MODES)
def test_steer_argument_out_of_range_is_refused_on_its_line(monkeypatch, mode):
    kind = in_mode(SlowsBackwards, mode, monkeypatch)
    at = line_of(SlowsBackwards, "agents.seek")
    where = "" if mode == "debug" else rf"line {at}: `.*`: "
    with pytest.raises(ValueError, match=where + "max_speed must be 0 or more"):
        kind.run(kind.population(8))


class StaysInATuple(StaysIn):  # run only below, so no case has built its all-cores loop
    def step(self, bounds, margin, speed):
        self.fx, self.fy = agents.contain(self, bounds, margin, speed)


@pytest.mark.parametrize("mode", ["one core", "all cores"])
def test_steer_with_a_tuple_of_tuples_passed_to_run_stays_on_one_core(monkeypatch, mode):
    kind = in_mode(StaysInATuple, mode, monkeypatch)
    pos, vel = world()
    ours = kind.population(N, pos=pos, vel=vel)
    kind.run(ours, BOUNDS, 30.0, 80.0)  # numba's all-cores loop can't take ((x, y), (x, y))
    theirs = agents.Population(N)
    theirs.pos[:], theirs.vel[:] = pos, vel
    assert np.abs(force(ours) - agents.contain(theirs, BOUNDS, 30.0, 80.0)).max() <= 1e-12
    assert kind._step.kernel_cores is None


class StaysInIntCorners(Forces):  # run only below, at 6,000 agents
    def step(self, margin, speed):
        self.fx, self.fy = agents.contain(self, ((20, 20), (280, 280)), margin, speed)


class StaysInFloatCorners(Forces):
    def step(self, margin, speed):
        self.fx, self.fy = agents.contain(self, ((20.0, 20.0), (280.0, 280.0)), margin, speed)


class LeafStaysInCorners(Forces):
    @agents.leaf
    def keep_in(self, margin, speed):
        self.fx, self.fy = agents.contain(self, ((20, 20), (280.0, 280.0)), margin, speed)
        return agents.RUNNING

    tree = agents.Selector(keep_in)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", [StaysInIntCorners, StaysInFloatCorners, LeafStaysInCorners])
def test_steer_with_a_tuple_of_tuples_written_in_the_step_stays_on_one_core(
    monkeypatch, mode, kind
):
    # numba's all-cores loop can't build ((x, y), (x, y)) in its body: such a class runs on
    # one core from any number of agents, and gives what the array function gives.
    kind = in_mode(kind, mode, monkeypatch)
    n = 6_000
    rng = np.random.default_rng(5)
    pos, vel = rng.uniform(0, SIZE, (n, 2)), rng.normal(0, 40, (n, 2))
    ours = kind.population(n, pos=pos, vel=vel)
    kind.run(ours, 30.0, 80.0)
    theirs = agents.Population(n)
    theirs.pos[:], theirs.vel[:] = pos, vel
    assert np.abs(force(ours) - agents.contain(theirs, BOUNDS, 30.0, 80.0)).max() <= 1e-12
    assert kind._step.nests and kind._step.kernel_cores is None


def test_steer_only_a_tuple_holding_a_tuple_keeps_a_step_on_one_core():
    assert not Seeks._step.nests  # (tx, ty): flat
    assert not StaysIn._step.nests  # a tuple passed to run is checked at run instead


def test_steer_in_a_step_needs_a_2d_population():
    pop = agents.Population(4, dim=3)
    pop.add_field("fx", np.zeros(4))
    pop.add_field("fy", np.zeros(4))
    with pytest.raises(TypeError, match="steering inside a step works in 2D, and this .* is 3D"):
        Seeks.run(pop, 1.0, 2.0, 3.0)


FIELD_FLOW = agents.FlowField((4, 4), (10.0, 10.0))


class FollowsAGlobal(Forces):
    def step(self):
        self.fx, self.fy = agents.follow(self, FIELD_FLOW, 1.0)


def test_steer_with_a_flow_field_global_says_to_pass_it_to_run():
    at = line_of(FollowsAGlobal, "agents.follow")
    with pytest.raises(TypeError, match=rf"line {at}: step reads FIELD_FLOW, which changes .*"
                       r"Pass the value to run\(\)"):  # fmt: skip
        FollowsAGlobal.run(FollowsAGlobal.population(2))


def test_steer_outside_a_step_is_the_array_function_still():
    pop = agents.Population(3, pos=np.zeros((3, 2)))
    assert agents.seek(pop, (3.0, 4.0), 5.0).tolist() == [[3.0, 4.0]] * 3


def test_steer_cache_key_holds_the_one_agent_functions_source(monkeypatch):
    digest = hashlib.sha1(inspect.getsource(_one).encode()).hexdigest()
    pop = Seeks.population(4)
    Seeks.run(pop, 1.0, 2.0, 3.0)
    step = Seeks._step
    assert f"\n_one={digest}\n_rng=" in _compile.fingerprint(step)
    assert "_one=" not in (_compile.fingerprint(agents_without_steering()) or "")
    monkeypatch.setattr(_compile, "CACHE", True)  # the key holds the fingerprint only then
    name = _compile.build(step).py_func.__name__
    monkeypatch.setattr(_compile, "_ONE", "edited")
    assert _compile.build(step).py_func.__name__ != name  # an edited _one.py misses


def agents_without_steering():
    class Plain(Forces):
        def step(self):
            self.fx = 1.0

    return Plain._step


IMPORTS = """
import sys
from kiln import agents

class Seeks(agents.Agent):
    fx: float = 0.0
    fy: float = 0.0

    def step(self, speed):
        self.fx, self.fy = agents.seek(self, (3.0, 4.0), speed)

assert "numba" not in sys.modules, "a class that steers imported numba"
pop = Seeks.population(2)
Seeks.run(pop, 5.0)
assert "numba" in sys.modules and pop.fx.tolist() == [3.0, 3.0], pop.fx
"""


@pytest.mark.slow  # a fresh Python; the fast tier's import test is in test_agents_class.py
def test_steer_in_a_class_imports_numba_only_at_the_first_run(tmp_path):
    (tmp_path / "steers.py").write_text(IMPORTS)
    done = subprocess.run(
        [sys.executable, str(tmp_path / "steers.py")],
        env=dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / "cache")),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-3000:]


class RootsThenSeeks(Forces):
    v: float = 0.0
    speed: float = 1.0
    r: float = 0.0

    def step(self):
        self.r = math.sqrt(self.v)  # compiled, nan for v < 0; as Python, a ValueError
        self.fx, self.fy = agents.seek(self, (1.0, 1.0), self.speed)


def test_steer_error_is_found_again_as_compiled_code_raised_it(monkeypatch):
    # Finding the line runs the step as Python, which stops at math.sqrt(-1) where the
    # compiled step gave nan: only the compiled step's own error counts.
    in_mode(RootsThenSeeks, "one core", monkeypatch)
    pop = RootsThenSeeks.population(20)
    pop.v[0], pop.speed[10] = -1.0, -2.0
    at = line_of(RootsThenSeeks, "agents.seek")
    with pytest.raises(ValueError, match=rf"line {at}: `.*`: max_speed must be 0 or more"):
        RootsThenSeeks.run(pop)
    assert math.isnan(pop.r[0])


class TakesAnything(Forces):
    def step(self, things):
        self.fx = 1.0


class MakesAnArray(Forces):
    def step(self, k):
        a = np.empty(k)
        self.fx = len(a)


def test_a_value_error_found_nowhere_is_said_as_numba_said_it(monkeypatch):
    in_mode(TakesAnything, "one core", monkeypatch)
    # numba couldn't type the argument: its own error, not run again as Python
    with pytest.raises(ValueError, match="^cannot compute fingerprint of empty list$"):
        TakesAnything.run(TakesAnything.population(4), [])
    # Python says it in other words ("negative dimensions are not allowed"): no line, and
    # not taken for an index out of range
    with pytest.raises(ValueError, match=r"step \(.*\): negative dimensions not allowed; run") as e:
        MakesAnArray.run(MakesAnArray.population(3), -1)
    assert "index" not in str(e.value)


@pytest.mark.slow  # compiles a class again for each new type
def test_steer_compiling_again_for_new_types_prints_no_numba_warning(monkeypatch):
    monkeypatch.setattr(_compile, "CACHE", False)  # compiled here, not loaded

    class Box(Forces):
        def step(self, margin):
            self.fx, self.fy = agents.contain(self, ((0.0, 0.0), (100.0, 100.0)), margin, 50.0)

    pop = Box.population(10, pos=np.random.default_rng(0).uniform(0, 100, (10, 2)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Box.run(pop, 10)  # an int
        Box.run(pop, 10.0)  # then a float: compiled again
    assert len(Box._step.kernel.signatures) == 2
    assert not [w for w in caught if "NumbaIRAssumptionWarning" in type(w.message).__name__]


JOINS = """from kiln import agents


class Joins(agents.Agent):
    fx: float = 0.0

    def step(self):
{body}
"""


@pytest.mark.parametrize(
    "lines",
    [
        ["a = agents.seek(self, (1.0, 1.0), 2.0)", "b = a", "s = b + b"],
        [
            "f = agents.seek(self, (1.0, 1.0), 2.0) if self.fx >= 0 else agents.flee("
            "self, (1.0, 1.0), 2.0)",
            "s = f + f",
        ],
        [
            "a, b = agents.seek(self, (1.0, 1.0), 2.0), agents.flee(self, (1.0, 1.0), 2.0)",
            "s = a + b",
        ],
    ],
    ids=["an alias", "a conditional", "two forces"],
)
def test_steer_force_arithmetic_is_refused_through_aliases(tmp_path, lines):
    # A tuple's + would join two forces into four numbers: said on the line instead
    path = tmp_path / "joins.py"
    text = JOINS.format(body="\n".join("        " + line for line in lines))
    path.write_text(text)  # the rewrite reads the step's source from the file
    at = 8 + len(lines) - 1
    with pytest.raises(TypeError, match=rf"line {at}: `\w \+ \w`: seek gives this agent's force"):
        exec(compile(text, str(path), "exec"), {"__name__": "joins"})


class Reuses(Forces):
    def step(self):
        f = agents.seek(self, (3.0, 4.0), 5.0)
        self.fx, self.fy = f
        f = 2.0  # a number now
        self.fx = self.fx * f


def test_steer_a_name_given_a_number_after_a_force_is_a_number():
    pop = Reuses.population(2)
    Reuses.run(pop)
    assert pop.fx.tolist() == [6.0, 6.0] and pop.fy.tolist() == [4.0, 4.0]


class AvoidsSome(Forces):
    def step(self, centers, radii):
        self.fx, self.fy = agents.avoid(self, centers, radii)


@pytest.mark.parametrize(
    ("radii", "says"),
    [
        (RADII[:3], "radii must be one number, or one per obstacle"),
        (np.append(RADII, -1.0), "radii must be one number, or one per obstacle"),
        (np.array([5.0, -1.0, 5.0, 5.0]), "radii must be 0 or more"),
    ],
    ids=["fewer", "more", "negative"],
)
def test_steer_avoid_checks_its_radii_as_the_array_function_does(monkeypatch, radii, says):
    kind = in_mode(AvoidsSome, "one core", monkeypatch)
    pos, vel = world()
    at = line_of(AvoidsSome, "agents.avoid")
    with pytest.raises(ValueError, match=rf"line {at}: `.*`: {says}"):
        kind.run(kind.population(N, pos=pos, vel=vel), CENTERS, radii)
    theirs = agents.Population(N)
    theirs.pos[:], theirs.vel[:] = pos, vel
    with pytest.raises(ValueError):
        agents.avoid(theirs, CENTERS, radii)


HELPERS = ("_kernel", "compiled", "_refuse", "_each", "_count", "_limit", "_mask", "_masked")
# A take's store, an overload that writes by the local's type, and its two message builders.
HELPERS += ("keep", "_held", "_unkept")
KERNELS = [
    name
    for name, value in vars(_one).items()
    if callable(value)
    and getattr(value, "__module__", "") == _one.__name__
    and name not in HELPERS
    and not name.endswith("_compiled")  # the overloads' typers
]


@pytest.mark.parametrize("name", KERNELS)
def test_steer_functions_are_inlined_into_the_step(name):
    # Inlined, three steering calls cost about what the same lines written out do; a call
    # each (as when register_jitable's decorator was reused) made the flock 2x slower.
    # numba inlines a compiled step's twin before typing (_one.compiled).
    plain = getattr(_one, name)
    twin = _one.compiled(plain)
    assert twin is not plain and twin.targetoptions["inline"] == "always"
    assert twin.py_func.__code__ is plain.__code__


class Inlined(agents.Agent):
    u: float = 0.0
    fx: float = 0.0
    fy: float = 0.0

    def step(self, target):
        ax, ay = agents.seek(self, target, 80.0)
        bx, by = agents.separate(self, 12.0)
        cx, cy = agents.wander(self, 3.0)
        self.u = self.random() + self.normal(0.0, 1.0)
        self.fx, self.fy = ax + bx + cx, ay + by + cy


INLINED = r"seek|separate|wander|gauss|_radius|_point|_speed|_towards|_mean|take|random|normal"


@pytest.mark.parametrize("cores", [False, True])
def test_the_compiled_kernel_calls_no_steering_function_or_draw(monkeypatch, cores):
    # What the twins' settings promise, read from the kernel itself: every steering function
    # and draw spliced in, and only Philox's rounds left as a call
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    monkeypatch.setattr(_compile, "CACHE", False)  # numba can't show a cached kernel's IR
    pop = Inlined.population(200, pos=np.random.default_rng(0).uniform(0, 50, (200, 2)))
    pop.sense(20.0)
    Inlined.run(pop, np.array([10.0, 10.0]), rng=np.random.default_rng(0))
    kernel = Inlined._step.kernel_cores if cores else Inlined._step.kernel
    assert not Inlined._step.cached
    ir = "\n".join(kernel.inspect_llvm().values())
    called = set(re.findall(r"call [^@]*@\"?([A-Za-z0-9_.$]+)", ir))
    called = {c for c in called if not c.startswith(("llvm.", "NRT_", "numba_"))}
    assert not {c for c in called if re.search(INLINED, c)}
    assert any("_units_u64" in c for c in called)


class PointIsANumber(agents.Agent):
    fx: float = 0.0

    def step(self, dt):
        gx, gy = agents.flee(self, (1.0, 2.0), 90.0)
        fx, fy = agents.seek(self, 5.0, 90.0)  # a number where a point goes
        self.fx = fx + gx


class LeafPointIsANumber(agents.Agent):
    fx: float = 0.0

    @agents.leaf
    def chase(self, dt):
        fx, fy = agents.seek(self, 5.0, 90.0)  # a number where a point goes
        self.fx = fx
        return agents.RUNNING

    tree = agents.Sequence(chase)


@pytest.mark.parametrize("kind", [PointIsANumber, LeafPointIsANumber])
def test_a_wrong_steering_argument_is_said_on_its_line_compiled(kind):
    # Spliced in before typing, numba names only the twin's line in _one; run types the step
    # again call by call (_compile.retyped) to name the user's, as before the twins
    lines, first = inspect.getsourcelines(kind)
    line = first + next(i for i, s in enumerate(lines) if "agents.seek(self, 5.0" in s)
    match = rf"line {line}: `fx, fy = agents.seek\(self, 5.0, 90.0\).*`: agents.seek\(self, "
    match += r"target, max_speed\) takes target: a point"
    with pytest.raises(TypeError, match=match):
        kind.run(kind.population(3), 0.1)


def test_draws_are_inlined_and_philox_rounds_called():
    # Spliced into every draw before typing, Philox's rounds made numba's SSA pass slow on a
    # tree of many draws: called, a draw costs a few nanoseconds more
    for draw in (_rng.gauss, _rng.take, _rng.random, _rng.normal):
        assert _one.compiled(draw).targetoptions["inline"] == "always"
    units = _one.compiled(_rng.gauss).py_func.__globals__["units"]
    assert units.py_func is _rng._units_u64 and units.targetoptions.get("inline") is None
    assert _one.compiled(_one.seek).py_func.__globals__["_point"] is _one.compiled(_one._point)


def test_steer_refuses_through_a_call_numba_does_not_inline():
    # A raise inlined into the agents' loop would keep it off all cores.
    context = numba.core.registry.cpu_target.typing_context
    context.refresh()
    assert context.resolve_value_type(_one._refuse).templates[0]._inline.value == "never"
