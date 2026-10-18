"""agents.Agent: a class with typed fields and a step for one agent, compiled and cached.

The forager is checked against the same model written with arrays (``seek``, ``wander``,
``pop.step``), the flock against ``separate + align + cohere``, the compiled step against
the same step run as plain Python (``debug=True``), and all cores against one. The cache is
checked in fresh processes, each with numba's cache in a directory of its own.
"""

import ast
import hashlib
import math
import random

import numba
import numpy as np
import pytest
from _class_helpers import DebugLoops, Loops, marked
from conftest import raises_bad_type

from kiln import agents
from kiln.agents import _compile, _rewrite
from kiln.agents import agent as agent_module
from kiln.agents import senses as agent_senses

pytest_plugins = ["_class_helpers"]  # the one_core and all_cores fixtures


MAX_SPEED = 90.0
DT = 1 / 60
FOOD = (500.0, 500.0)


class Forager(agents.Agent):
    energy: float = 1.5

    def step(self, dt, fx, fy, wander):
        if self.energy < 1.0:  # seek the food at full speed; on the food, stop
            dx, dy = fx - self.pos[0], fy - self.pos[1]
            d = math.hypot(dx, dy)
            k = MAX_SPEED / d if d > 0 else 0.0
            ax = dx * k - self.vel[0]
            ay = dy * k - self.vel[1]
        else:  # wander: a random push, sideways to the velocity if the agent moves
            ax, ay = np.random.normal(0.0, 1.0), np.random.normal(0.0, 1.0)
            s = math.hypot(self.vel[0], self.vel[1])
            if s > 0:
                along = (ax * self.vel[0] + ay * self.vel[1]) / (s * s)
                ax -= along * self.vel[0]
                ay -= along * self.vel[1]
            ax *= wander
            ay *= wander
        self.vel[0] += ax * dt
        self.vel[1] += ay * dt
        s = math.hypot(self.vel[0], self.vel[1])
        if s > MAX_SPEED:
            self.vel[0] *= MAX_SPEED / s
            self.vel[1] *= MAX_SPEED / s
        self.pos[0] += self.vel[0] * dt
        self.pos[1] += self.vel[1] * dt
        self.energy -= 0.05 * dt


class DebugForager(Forager, debug=True):
    pass


class EarlyReturn(agents.Agent):
    energy: float = 0.0

    def step(self):
        for k in range(3):
            if k == 0:
                return  # ends this agent's step, not the loop
        self.energy += 1.0


class DebugEarlyReturn(EarlyReturn, debug=True):
    pass


class SameNames(agents.Agent):
    energy: float = 0.0

    def step(self):
        energy = self.energy  # a local named like the field
        for _i in range(2):  # and one named like a row index
            energy += 1.0
        self.energy = energy + 1.0


class RangeField(agents.Agent):
    range: float = 0.0  # a field named like a builtin the generated loop uses

    def step(self):
        for _ in range(3):
            self.range += 1.0


def arrays_forage(pop, food, wander, rng):
    hungry = pop.energy < 1.0
    force = np.where(
        hungry[:, None], agents.seek(pop, food, MAX_SPEED), agents.wander(pop, wander, rng)
    )
    pop.vel += force * DT
    pop.step(DT, MAX_SPEED)
    pop.energy -= 0.05 * DT


@numba.njit
def seed_numba(seed):
    np.random.seed(seed)


def edge_start(n, seed=2):
    """Inputs that reach every path: branch switches, still agents, agents on the food."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, 1000, (n, 2))
    vel = rng.normal(0, 40, (n, 2))
    energy = np.where(rng.random(n) < 0.5, 0.5, 1.5)  # half of them hungry
    sated = energy >= 1.0
    energy[sated] = rng.uniform(1.0, 1.04, sated.sum())  # 60 steps take 0.05 off
    vel[: n // 10] = 0.0
    pos[n // 10 : n // 10 + 5] = FOOD
    return pos, vel, energy


def largest_difference(a, b):
    return max(float(np.abs(getattr(a, f) - getattr(b, f)).max()) for f in ("pos", "vel", "energy"))


def test_forage_class_matches_arrays():
    n = 5_000
    pos, vel, energy = edge_start(n)
    ours = Forager.population(n, pos=pos, vel=vel, energy=energy)
    theirs = agents.Population(n, energy=energy.copy())
    theirs.pos[:], theirs.vel[:] = pos, vel
    switched = ((energy >= 1.0) & (energy - 60 * 0.05 * DT < 1.0)).sum()
    rng = np.random.default_rng(0)
    for _ in range(60):
        Forager.run(ours, DT, *FOOD, 0.0)  # wander 0: no random push on either side
        arrays_forage(theirs, np.array(FOOD), 0.0, rng)
    assert switched > 0
    assert largest_difference(ours, theirs) <= 1e-9


def test_debug_runs_the_same_step_as_compiled():
    n = 500
    pos, vel, energy = edge_start(n)
    fast = Forager.population(n, pos=pos, vel=vel, energy=energy)
    slow = DebugForager.population(n, pos=pos, vel=vel, energy=energy)
    assert DebugForager._step is not Forager._step and DebugForager._step.debug
    seed_numba(7)  # numba's generator, for the compiled step
    np.random.seed(7)  # numpy's, for the step run as plain Python
    for _ in range(10):
        Forager.run(fast, DT, *FOOD, 30.0)
        DebugForager.run(slow, DT, *FOOD, 30.0)
    assert not isinstance(DebugForager._step.kernel, numba.core.registry.CPUDispatcher)
    assert largest_difference(fast, slow) <= 1e-12


def test_population_has_the_fields_at_their_defaults():
    pop = Forager.population(3, energy=[0.5, 1.0, 2.0])
    assert pop.energy.dtype == np.float64 and pop.energy.tolist() == [0.5, 1.0, 2.0]
    assert Forager.population(2).energy.tolist() == [1.5, 1.5]
    with pytest.raises(ValueError, match="no fields"):
        Forager.population(2, hunger=1.0)


@pytest.mark.parametrize("kind", [EarlyReturn, DebugEarlyReturn])
def test_return_inside_a_loop_ends_the_agents_step(kind):
    pop = kind.population(4)
    kind.run(pop)
    assert pop.energy.tolist() == [0.0] * 4


def test_locals_named_like_a_field_or_a_row_index_change_nothing():
    pop = SameNames.population(4)
    SameNames.run(pop)
    assert pop.energy.tolist() == [3.0] * 4


def test_a_field_may_be_named_like_a_builtin():
    pop = RangeField.population(4)
    RangeField.run(pop)
    assert pop.range.tolist() == [3.0] * 4


def test_a_base_step_reads_the_fields_its_subclass_declares():
    class Base(agents.Agent):
        def step(self, dt):
            self.size += dt

    class Sized(Base):
        size: float = 1.0

    pop = Sized.population(2)
    Sized.run(pop, 0.5)
    assert pop.size.tolist() == [1.5, 1.5]
    with pytest.raises(TypeError, match=r"line \d+: self.size isn.t a field of .*Base"):
        Base.run(Base.population(2), 0.5)


def test_step_returning_a_value_is_refused():
    with pytest.raises(TypeError, match="step returns nothing"):

        class Returns(agents.Agent):
            energy: float = 0.0

            def step(self):
                return self.energy


def test_step_using_the_enclosing_functions_variables_is_refused():
    def make(speed):
        class Mover(agents.Agent):
            x: float = 0.0

            def step(self, dt):
                self.x += speed * dt

        return Mover

    with pytest.raises(TypeError, match="uses speed from the function around the class"):
        make(2.0)


def test_step_with_keyword_only_parameters_is_refused():
    with pytest.raises(TypeError, match="plain parameters"):

        class KeywordOnly(agents.Agent):
            def step(self, dt, *, wander):
                pass


def test_step_with_defaults_is_refused():
    with pytest.raises(TypeError, match="plain parameters"):

        class Defaults(agents.Agent):
            def step(self, dt=0.5):
                pass


def test_step_with_star_args_is_refused():
    with pytest.raises(TypeError, match="plain parameters"):

        class StarArgs(agents.Agent):
            def step(self, *args):
                pass


def test_fields_are_float_int_or_bool_and_some_names_are_taken():
    with pytest.raises(TypeError, match="float, an int or a bool, got str"):

        class Named(agents.Agent):
            name: str = ""

    with pytest.raises(TypeError, match="neighbours is taken"):

        class Taken(agents.Agent):
            neighbours: int = 0


def test_neighbours_can_only_be_looped_over():
    with pytest.raises(TypeError, match=r"line \d+: self.neighbours can only be looped over"):

        class Social(agents.Agent):
            count: int = 0

            def step(self):
                self.count = len(self.neighbours)


def test_cache_version_is_pinned_to_the_rewrite():
    # When this fails, the rewrite or the loop changed: bump _compile.VERSION, so kernels
    # cached by the old one aren't loaded, and pin the new digest and version here.
    text = "\n".join([_compile.loop_source(Forager._step, "loop"), Forager._step.rewritten])
    digest = hashlib.sha1(text.encode()).hexdigest()[:12]
    assert (digest, _compile.VERSION) == ("6962a7638bc8", "12")
    # Forager's lines run in the loop itself (_compile.spliced), on one core and on all
    spliced = [ast.unparse(_compile.spliced(Forager._step, "loop", c)) for c in (False, True)]
    digests = [hashlib.sha1(loop.encode()).hexdigest()[:12] for loop in spliced]
    assert digests == ["5835d0108922", "48688d06c474"]


class RangeParameter(agents.Agent):
    seen: float = 0.0

    def step(self, dt, range, _kiln_one):  # named like what the generated loop uses
        self.seen = range * dt + _kiln_one


class DebugRangeParameter(RangeParameter, debug=True):
    pass


@pytest.mark.parametrize("kind", [RangeParameter, DebugRangeParameter])
def test_step_parameters_may_be_named_like_the_loops_own_names(kind):
    pop = kind.population(3)
    kind.run(pop, 0.5, 4.0, 1.0)
    assert pop.seen.tolist() == [3.0] * 3
    assert not _compile.spliceable(kind._step)  # the loop calls it: it names range


def test_a_step_whose_lines_keep_their_meaning_runs_them_in_the_loop():
    pop = Forager.population(4)
    Forager.run(pop, DT, *FOOD, 30.0)
    step = Forager._step
    assert _compile.spliceable(step) and _rewrite.ONE not in step.kernel.py_func.__code__.co_names
    called = _compile.loop_source(step, "loop")
    assert _rewrite.ONE in called  # what a step that isn't spliceable runs


# Each fails one condition of _compile.spliceable, so the loop calls it: its lines, written
# into the loop, would mean something else there.
class ReturnsEarly(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        if self.id % 3 == 0:
            return  # in the loop, this would end every later agent's step
        self.x += dt


class SetsOnOnePath(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        if self.id % 2 == 0:
            k = 2.0  # not set for odd ids, which don't read it
        if self.id % 2 == 0:
            self.x += k * dt


class SetsInALoop(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        for j in range(1 + int(self.id) % 3):
            last = j  # a loop may run no time at all
        self.x += last * dt


class NamesLikeKiln(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        _kiln_x = dt * 2  # a name like the loop's own
        self.x += _kiln_x


class NestsAFunction(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        def half(v):
            return v / 2

        self.x += half(dt)


class NamesARange(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        range = 3.0  # the one-core loop's range
        self.x += range * dt


class ReadsBeforeItSets(agents.Agent):  # on all cores, numba would take total for a sum
    x: float = 0.0

    def step(self, dt):
        if self.id > 0:
            self.x = total  # here  # noqa: F821
        total = dt  # noqa: F841


FALLBACKS = [ReturnsEarly, SetsOnOnePath, SetsInALoop, NamesLikeKiln, NestsAFunction, NamesARange]


def widths(kinds, on_all_cores):
    """``(kind, cores)`` params: every kind on one core, those named on all cores too."""
    return [
        pytest.param(kind, cores, id=f"{kind.__name__}-{'all cores' if cores else 'one core'}")
        for cores in (False, True)
        for kind in kinds
        if not cores or kind in on_all_cores
    ]


# Each is called from the loop, the same call in range as in prange: all cores for a name
# like the all-cores loop's own (it has more of them) and a local set on one path only.
@pytest.mark.parametrize(("kind", "cores"), widths(FALLBACKS, {NamesLikeKiln, SetsOnOnePath}))
def test_a_step_whose_lines_would_change_meaning_in_the_loop_is_called(monkeypatch, kind, cores):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    compiled = type(kind.__name__, (kind,), {})
    debug = type(kind.__name__, (kind,), {}, debug=True)
    pops = [compiled.population(6_000), debug.population(6_000)]
    for _ in range(2):
        compiled.run(pops[0], 0.5)
        debug.run(pops[1], 0.5)
    assert np.array_equal(pops[0].x, pops[1].x) and pops[0].x.any()
    step = compiled._step
    assert not _compile.spliceable(step)
    kernel = step.kernel_cores if cores else step.kernel
    assert _rewrite.ONE in kernel.py_func.__code__.co_names
    assert (step.kernel_cores is not None) == cores


@pytest.mark.parametrize("cores", [False, True], ids=["one core", "all cores"])
def test_a_local_read_before_it_is_set_is_said_on_its_line_as_before(monkeypatch, cores):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    kind = type("ReadsBeforeItSets", (ReadsBeforeItSets,), {})
    line = kind._step.first + next(
        k for k, text in enumerate(kind._step.source) if "# here" in text
    )
    with pytest.raises(TypeError, match=rf"line {line}: numba can't compile `self.x = total"):
        kind.run(kind.population(6_000), 0.5)
    assert not _compile.spliceable(kind._step)


# A local an if sets on some of its paths only, read after it: plain Python stops there for
# the agents whose path left it unset, and compiled code would read the agent before's. So
# it is refused, compiled or not, on the line that reads it.
class SetsOnSomePaths(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        if self.id % 2 == 0:
            k = 2.0
        self.x += k * dt  # here


class SetsOnSomePathsAmongOthers(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        if dt > 0:
            self.x += dt
        if self.id % 2 == 0:
            k = 2.0
        else:
            self.x += 1.0
        if dt > 1:
            self.x += 1.0
        self.x += k  # here


class SetsInAnInnerIf(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        if dt > 0:
            if self.id % 2 == 0:
                k = 1.0
            self.x += k  # here


UNSET = [SetsOnSomePaths, SetsOnSomePathsAmongOthers, SetsInAnInnerIf]


# _checks.unset refuses it before the step runs, whatever debug says: debug for one kind.
@pytest.mark.parametrize(
    ("kind", "debug"),
    [
        *(pytest.param(kind, False, id=f"{kind.__name__}-compiled") for kind in UNSET),
        pytest.param(UNSET[0], True, id=f"{UNSET[0].__name__}-debug"),
    ],
)
def test_a_local_an_if_may_leave_unset_is_refused_on_its_line(kind, debug):
    kind = type(kind.__name__, (kind,), {}, debug=debug)
    line = marked(kind._step)
    with pytest.raises(
        TypeError, match=rf"line {line}: `[^`]+`: k may not be set here, since the if"
    ):
        kind.run(kind.population(10), 0.5)


DEBUG = True  # module constants an if tests: numba fixes them, so one branch always runs
WIND = 0.5
MODE = "fast"
FLAG = np.True_
CONFIG = None


# Correct steps the refusal must not touch: a local set on every path, or read only where it
# was set, as far as the walk can tell (_compile.maybe_unset).
class SetsOnEveryPath(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        if self.id % 2 == 0:
            k = 1.0
        else:
            k = 2.0
        self.x += k * dt


class SetsInALoopThatRuns(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        for j in range(3):
            last = j
        self.x += last * dt


class SetsBeforeABreak(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        while True:
            k = self.id * 0.5
            break
        self.x += k * dt


class SetsOrRaises(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        if self.id % 2 == 0:
            k = 1.0
        elif self.id % 2 == 1:
            k = 2.0
        else:
            raise ValueError("an id is a whole number")
        self.x += k


class SetsOnTiedPaths(agents.Agent):  # the second test is the first's opposite
    x: float = 0.0

    def step(self, dt):
        if self.id % 2 == 0:
            k = 1.0
        if self.id % 2 != 0:
            k = 2.0
        self.x += k


class SetsOnTiedElifs(agents.Agent):  # the elif's test is the if's opposite: no path is left
    x: float = 0.0

    def step(self, dt):
        if self.id % 2 == 0:
            k = 1.0
        elif self.id % 2 != 0:
            k = 2.0
        self.x += k


class ReturnsFirstWhereUnset(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        if self.id % 2 != 0:
            return
        if self.id % 2 == 0:
            k = 1.0
        self.x += k


class SetsWhereAFlagSays(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        near = False
        if self.id % 2 == 0:
            near = True
            f = 3.0
        if near:
            self.x += f


class ReturnsWhereUnset(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        if self.id % 2 == 0:
            k = 1.0
        if self.id % 2 != 0:
            return
        self.x += k


class SetsUnderAConstant(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        if DEBUG:
            k = 1.0
        if True:
            j = 2.0
        self.x += k + j


class ReadsBehindAnAnd(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        near = self.id % 2 == 0
        if near:
            k = 4.0
        self.x += 1.0 if near and k > 0 else 0.0


class SetsWhereTheModuleSays(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        if WIND > 0:
            push = WIND * dt
        if MODE == "fast" and not CONFIG:
            speed = 2.0
        if FLAG:
            k = 1.0
        if CONFIG is None:
            j = 1.0
        self.x += push * speed + k + j


class SetsWhereRunsArgumentSays(agents.Agent):  # dt is the same for every agent of a run
    x: float = 0.0

    def step(self, dt):
        if dt > 0:
            k = dt
        self.x += k


class SetsInItsTest(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        if (k := self.id * 1.0) > 5.0:
            pass
        self.x += k


SET = [
    SetsWhereTheModuleSays,
    SetsWhereRunsArgumentSays,
    SetsOnEveryPath,
    SetsInALoopThatRuns,
    SetsBeforeABreak,
    SetsOrRaises,
    SetsOnTiedPaths,
    SetsOnTiedElifs,
    ReturnsFirstWhereUnset,
    SetsWhereAFlagSays,
    ReturnsWhereUnset,
    SetsUnderAConstant,
    ReadsBehindAnAnd,
    SetsOnOnePath,
    SetsInALoop,
]


# All cores once per form of its loop: spliced (SetsOnEveryPath), called for a raise
# (SetsOrRaises), and called as the rest are (SetsWhereRunsArgumentSays, run's argument).
@pytest.mark.parametrize(
    ("kind", "cores"),
    widths(SET, {SetsOnEveryPath, SetsOrRaises, SetsWhereRunsArgumentSays}),
)
def test_a_local_set_wherever_it_is_read_is_not_refused(monkeypatch, kind, cores):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    compiled = type(kind.__name__, (kind,), {})
    debug = type(kind.__name__, (kind,), {}, debug=True)
    pops = [compiled.population(6_000), debug.population(6_000)]
    compiled.run(pops[0], 0.5)
    debug.run(pops[1], 0.5)
    assert np.array_equal(pops[0].x, pops[1].x) and pops[0].x.any()
    assert _compile.maybe_unset(compiled._step) is None


class Halves(agents.Agent):
    x: float = 0.0

    def step(self, dt, scale):
        dt = dt * scale  # run's argument, set again: each agent starts from run's
        scale = 0.5
        self.x += dt * scale


@pytest.mark.parametrize("cores", [False, True], ids=["one core", "all cores"])
def test_a_spliced_step_may_set_its_parameters_again(monkeypatch, cores):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    kind = type("Halves", (Halves,), {})
    pop = kind.population(6_000)
    kind.run(pop, 0.5, 4.0)
    assert _compile.spliceable(kind._step)
    assert np.array_equal(pop.x, np.full(6_000, 1.0))


class Slices(agents.Agent):
    def step(self, dt):
        self.pos[:] += self.vel[:] * dt  # the whole row
        self.vel[0:1] *= 2.0  # a slice of it
        self.pos[-1] += 1.0


class DebugSlices(Slices, debug=True):
    pass


@pytest.mark.parametrize("kind", [Slices, DebugSlices])
def test_a_step_takes_slices_of_a_two_axis_field(kind):
    pop = kind.population(2, pos=[[1.0, 2.0], [3.0, 4.0]], vel=[[10.0, 20.0], [30.0, 40.0]])
    kind.run(pop, 0.5)
    assert pop.pos.tolist() == [[6.0, 13.0], [18.0, 25.0]]
    assert pop.vel.tolist() == [[20.0, 20.0], [60.0, 40.0]]


@pytest.mark.kiln_messages
def test_run_names_what_is_wrong_with_its_inputs():
    pop = Forager.population(3)
    with raises_bad_type(
        TypeError, match=r"Forager.run takes the agents.*got ndarray", param="pop"
    ):
        Forager.run(np.zeros((3, 2)), DT, *FOOD, 0.0)
    with pytest.raises(TypeError, match="the population has no field energy"):
        Forager.run(agents.Population(3), DT, *FOOD, 0.0)
    with pytest.raises(TypeError, match=r"step takes dt, fx, fy, wander after self; run got 1 "):
        Forager.run(pop, DT)
    with pytest.raises(TypeError, match=r"step takes nothing after self; run got 1 value"):
        EarlyReturn.run(EarlyReturn.population(2), DT)


# A compiled helper with no source file, as exec (or a notebook cell) makes one.
_made: dict = {}
exec("import numba\n\n@numba.njit\ndef twice(x):\n    return 2.0 * x\n", _made)
twice = _made["twice"]


def test_cache_off_for_a_helper_without_a_source_file():
    class Twice(agents.Agent):
        x: float = 0.0

        def step(self):
            self.x = twice(1.5)

    pop = Twice.population(2)
    Twice.run(pop)
    assert pop.x.tolist() == [3.0, 3.0] and not Twice._step.cached


def test_cache_off_never_pins_the_globals(monkeypatch):
    class Off(agents.Agent):
        x: float = 0.0

        def step(self):
            self.x = twice(2.0)

    def fail(step):
        raise AssertionError("fingerprint ran with the cache off")

    monkeypatch.setattr(_compile, "CACHE", False)
    monkeypatch.setattr(_compile, "fingerprint", fail)
    pop = Off.population(2)
    Off.run(pop)
    assert pop.x.tolist() == [4.0, 4.0] and not Off._step.cached


R, R_SEP = 25.0, 12.0  # the flock: aligns and coheres within R, separates within R_SEP


class Boid(agents.Agent):
    # bench/agents.py times a copy of this flock: a change to one belongs in the other.
    def step(self, dt, w, h):
        sx = sy = mvx = mvy = cx = cy = 0.0
        count = 0
        for other in self.neighbours:
            d = other.distance
            count += 1
            mvx += other.vel[0]
            mvy += other.vel[1]
            cx += other.pos[0]
            cy += other.pos[1]
            if 0 < d < R_SEP:  # push apart, harder the closer
                sx += (self.pos[0] - other.pos[0]) / d * (R_SEP - d)
                sy += (self.pos[1] - other.pos[1]) / d * (R_SEP - d)
        ax, ay = sx, sy
        if count > 0:  # align with the neighbours' velocity, pull to their centre
            ax += mvx / count - self.vel[0] + cx / count - self.pos[0]
            ay += mvy / count - self.vel[1] + cy / count - self.pos[1]
        self.vel[0] += ax * dt
        self.vel[1] += ay * dt
        s = math.hypot(self.vel[0], self.vel[1])
        if s > MAX_SPEED:
            self.vel[0] *= MAX_SPEED / s
            self.vel[1] *= MAX_SPEED / s
        self.pos[0] = (self.pos[0] + self.vel[0] * dt) % w
        self.pos[1] = (self.pos[1] + self.vel[1] * dt) % h


class DebugBoid(Boid, debug=True):
    pass


class SteerBoid(agents.Agent):
    # The same flock with the steering functions, each this boid's force (bench/agents.py
    # times a copy of it too).
    def step(self, dt, w, h):
        sx, sy = agents.separate(self, R_SEP)
        ax, ay = agents.align(self, R)
        cx, cy = agents.cohere(self, R)
        self.vel[0] += (sx + ax + cx) * dt
        self.vel[1] += (sy + ay + cy) * dt
        s = math.hypot(self.vel[0], self.vel[1])
        if s > MAX_SPEED:
            self.vel[0] *= MAX_SPEED / s
            self.vel[1] *= MAX_SPEED / s
        self.pos[0] = (self.pos[0] + self.vel[0] * dt) % w
        self.pos[1] = (self.pos[1] + self.vel[1] * dt) % h


class DebugSteerBoid(SteerBoid, debug=True):
    pass


def flock(n, seed=1):
    """A 16:9 world in which ``n`` boids have about 10 neighbours each; 1 in 20 too fast."""
    w = math.sqrt(n * math.pi * R * R / 10 * 16 / 9)
    h = w * 9 / 16
    rng = np.random.default_rng(seed)
    pos = rng.uniform((0, 0), (w, h), (n, 2))
    angle = rng.uniform(0, 2 * np.pi, n)
    vel = np.stack([np.cos(angle), np.sin(angle)], 1) * 60
    vel[: n // 20] *= 2.0  # above MAX_SPEED, so the cap is reached
    return w, h, pos, vel


def class_flock(kind, pop, w, h):
    pop.sense(R)
    kind.run(pop, DT, w, h)


def arrays_flock(pop, w, h):
    pop.sense(R)
    force = agents.separate(pop, R_SEP) + agents.align(pop, R) + agents.cohere(pop, R)
    pop.vel += force * DT
    pop.step(DT, MAX_SPEED)
    pop.pos %= np.array([w, h])


def pos_vel_difference(a, b):
    return max(float(np.abs(getattr(a, f) - getattr(b, f)).max()) for f in ("pos", "vel"))


def test_flock_one_step_matches_separate_align_cohere(one_core):
    w, h, pos, vel = flock(3_000)
    theirs = agents.Population(len(pos))
    theirs.pos[:], theirs.vel[:] = pos, vel
    ours = Boid.population(len(pos), pos=pos, vel=vel)
    arrays_flock(theirs, w, h)
    class_flock(Boid, ours, w, h)
    assert (np.hypot(*vel.T) > MAX_SPEED).sum() > 0
    assert np.isclose(np.hypot(*ours.vel.T), MAX_SPEED).sum() > 0  # capped
    assert (theirs.senses.nearest_dist < R_SEP).sum() > 0  # separated
    assert pos_vel_difference(ours, theirs) <= 1e-12


def test_flock_on_all_cores_is_the_flock_on_one(monkeypatch):
    w, h, pos, vel = flock(3_000)
    one = Boid.population(len(pos), pos=pos, vel=vel)
    every = Boid.population(len(pos), pos=pos, vel=vel)
    for _ in range(3):
        monkeypatch.setattr(agent_module, "_CORES_FROM", 10**12)
        class_flock(Boid, one, w, h)
        monkeypatch.setattr(agent_module, "_CORES_FROM", 1)
        class_flock(Boid, every, w, h)
    step = Boid._step
    assert step.kernel is not step.kernel_cores
    assert step.kernel_cores.py_func.__name__.startswith("_kiln_rows_Boid_cores_")
    assert pos_vel_difference(one, every) == 0.0


def test_flock_compiled_matches_debug(one_core):
    w, h, pos, vel = flock(400)
    fast = Boid.population(len(pos), pos=pos, vel=vel)
    slow = DebugBoid.population(len(pos), pos=pos, vel=vel)
    for _ in range(3):
        class_flock(Boid, fast, w, h)
        class_flock(DebugBoid, slow, w, h)
    assert pos_vel_difference(fast, slow) <= 1e-12


@pytest.mark.parametrize("kind", [SteerBoid, DebugSteerBoid])
def test_steering_flock_matches_separate_align_cohere(one_core, kind):
    w, h, pos, vel = flock(3_000)
    theirs = agents.Population(len(pos))
    theirs.pos[:], theirs.vel[:] = pos, vel
    ours = kind.population(len(pos), pos=pos, vel=vel)
    for _ in range(3):
        arrays_flock(theirs, w, h)
        class_flock(kind, ours, w, h)
    assert pos_vel_difference(ours, theirs) <= 1e-12


def test_steering_flock_on_all_cores_is_the_flock_on_one(monkeypatch):
    w, h, pos, vel = flock(3_000)
    one = SteerBoid.population(len(pos), pos=pos, vel=vel)
    every = SteerBoid.population(len(pos), pos=pos, vel=vel)
    hand = Boid.population(len(pos), pos=pos, vel=vel)
    for _ in range(3):
        monkeypatch.setattr(agent_module, "_CORES_FROM", 10**12)
        class_flock(SteerBoid, one, w, h)
        class_flock(Boid, hand, w, h)
        monkeypatch.setattr(agent_module, "_CORES_FROM", 1)
        class_flock(SteerBoid, every, w, h)
    assert SteerBoid._step.kernel_cores is not None
    assert pos_vel_difference(one, every) == 0.0
    assert pos_vel_difference(one, hand) <= 1e-12  # the hand-written flock, too


@numba.njit
def deposit(grid, k):
    grid[k] += 1.0


class WritesDirectly(agents.Agent):
    def step(self, grid):
        grid[0] += 1.0


class WritesThroughAHelper(agents.Agent):
    def step(self, grid):
        deposit(grid, 0)


class WritesInANestedDef(agents.Agent):
    def step(self, grid):
        def put(g):
            g[0] += 1.0

        put(grid)


class WritesWithOut(agents.Agent):
    def step(self, grid):
        np.add(grid, 1.0, grid)


class WritesASlice(agents.Agent):
    def step(self, grid):
        grid[:] = 1.0


class WritesInATuple(agents.Agent):
    x: float = 0.0

    def step(self, grid):
        grid[0], self.x = 1.0, 2.0


@pytest.mark.parametrize(
    "kind, want",
    [
        (WritesDirectly, [8.0, 0.0, 0.0, 0.0]),
        (WritesThroughAHelper, [8.0, 0.0, 0.0, 0.0]),
        (WritesInANestedDef, [8.0, 0.0, 0.0, 0.0]),
        (WritesWithOut, [8.0, 8.0, 8.0, 8.0]),
        (WritesASlice, [1.0, 1.0, 1.0, 1.0]),
        (WritesInATuple, [1.0, 0.0, 0.0, 0.0]),
    ],
)
def test_a_step_writing_into_an_array_passed_to_run_runs_on_one_core(
    monkeypatch, all_cores, kind, want
):
    monkeypatch.setattr(_compile, "CACHE", False)  # found by compiling, not from a flag
    grid = np.zeros(4)
    kind.run(kind.population(8), grid)
    assert grid.tolist() == want
    kind.run(kind.population(8), np.zeros(4))  # and stays there, with no second compile
    step = kind._step
    assert step.writes and step.kernel_cores is None and len(step.kernel.signatures) == 1


def ant_class():
    """A fresh class each time, so each test's first run is the class's first run."""

    class Ant(agents.Agent):
        """Lays scent where it stands; what it lays depends on what the ants before it left."""

        def step(self, grids):
            grid = grids[0]  # a tuple of arrays, as run() may be passed them
            c = int(self.pos[0]) % len(grid)
            grid[c] = grid[c] * 0.5 + self.id
            self.vel[0] = grid[c]

    return Ant


def plain_ants(pos, ids, cells):
    """The ants one after another, in plain Python: the order a deposit must follow."""
    grid, vel = np.zeros(cells), np.zeros(len(pos))
    for k in range(len(pos)):
        c = int(pos[k, 0]) % cells
        grid[c] = grid[c] * 0.5 + ids[k]
        vel[k] = grid[c]
    return grid, vel


@pytest.mark.parametrize("n", [agent_module._CORES_FROM - 1, agent_module._CORES_FROM + 1, 50_000])
def test_a_deposit_goes_in_agent_order_on_either_side_of_all_cores(monkeypatch, n):
    monkeypatch.setattr(_compile, "CACHE", False)  # found by compiling, not from a flag
    ant = ant_class()  # from 5,001 its first run tries all cores, then goes to one
    rng = np.random.default_rng(5)
    pos = rng.uniform(0, 40, (n, 2))
    pop = ant.population(n, pos=pos)
    grid = np.zeros(37)
    ant.run(pop, (grid, np.zeros(1)))
    want_grid, want_vel = plain_ants(pos, pop.id, 37)
    assert np.array_equal(grid, want_grid) and np.array_equal(pop.vel[:, 0], want_vel)
    assert ant._step.writes and ant._step.kernel_cores is None


class DepositsThenOverreaches(agents.Agent):
    def step(self, grids):
        grids[0][0] += 1.0
        self.pos[2] = 0.5


def test_finding_the_line_of_an_error_changes_nothing_the_user_holds():
    pop = DepositsThenOverreaches.population(10)
    grid = np.zeros(2)
    random.seed(3)
    want = random.random()
    random.seed(3)
    # Agent 0's replay deposits again, into its copy of the grid: the grid holds the
    # kernel's one deposit, 2.0 had the replay written into it. The replay reads the cell
    # the run wrote, so no line is said, and agent 1, which the run never started, isn't run.
    with pytest.raises(IndexError, match=r"\): an index is out of range .*debug=True to see"):
        DepositsThenOverreaches.run(pop, (grid,))
    assert grid.tolist() == [1.0, 0.0]  # the kernel's first agent, not the replay's too
    assert random.random() == want  # Python's generator, as it was


class ReadsAGrid(agents.Agent):
    x: float = 0.0

    def step(self, grid):
        self.x = grid[1]


def test_a_step_that_writes_no_shared_array_still_uses_all_cores():
    grid = np.arange(4.0)
    pop = ReadsAGrid.population(agent_module._CORES_FROM)
    ReadsAGrid.run(pop, grid)
    step = ReadsAGrid._step
    assert step.kernel_cores is not None and not step.writes
    assert pop.x.tolist() == [1.0] * len(pop) and grid.flags.writeable


GRID = np.zeros(4)


class WritesTheModule(agents.Agent):
    def step(self):
        for other in self.neighbours:
            GRID[0] += other.pos[0]


class PutsAnArrayInAField(agents.Agent):
    x: float = 0.0

    def step(self):
        for other in self.neighbours:
            self.x = other.vel


SCRATCH = np.zeros(2)  # a module array named like the step's local below


class ShadowsAModuleArray(agents.Agent):
    def step(self):
        for other in self.neighbours:
            SCRATCH = other.vel  # noqa: N806
            SCRATCH[0] = 1.0


class TextInAField(agents.Agent):
    x: float = 0.0

    def step(self, readonly):
        self.x = readonly


@pytest.mark.parametrize(
    "kind, args, match",
    [
        (WritesTheModule, (), r"line \d+: a compiled step can't change GRID, a module array"),
        (PutsAnArrayInAField, (), r"line \d+: .*a field holds one number per agent, and this "
         r"puts an array in one"),
        (TextInAField, ("a",), r"line \d+: .*a field holds numbers, and this puts text in one"),
        (ShadowsAModuleArray, (), r"line \d+: an agent changes only itself; a neighbour's"),
    ],
)  # fmt: skip
@pytest.mark.parametrize("cores", [False, True])
def test_a_read_only_array_is_named_only_for_a_write_into_it(monkeypatch, kind, args, match,
                                                              cores):  # fmt: skip
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    pos, radius = line()
    pop = kind.population(len(pos), pos=pos)
    pop.sense(radius)
    with pytest.raises(TypeError, match=match):
        kind.run(pop, *args)
    assert not GRID.any()


class Scratch(agents.Agent):
    size: float = 0.0

    def step(self, grid):
        scratch = np.zeros(2)  # the agent's own
        scratch[0] = grid[0] + 1.0
        self.size = scratch[0]


class OwnRow(agents.Agent):
    def step(self, grid):
        v = self.vel  # the agent's own row
        v[0] = grid[0] + 1.0


def test_scratch_arrays_and_the_agents_own_row_are_written_on_all_cores(all_cores):
    pop = Scratch.population(8)
    Scratch.run(pop, np.zeros(4))
    assert pop.size.tolist() == [1.0] * 8
    pop = OwnRow.population(8)
    OwnRow.run(pop, np.zeros(4))
    assert pop.vel[:, 0].tolist() == [1.0] * 8


class WritesANeighbourAlias(agents.Agent):
    def step(self):
        for other in self.neighbours:
            v = other.vel
            v[0] = 1.0


class DebugWritesANeighbourAlias(WritesANeighbourAlias, debug=True):
    pass


def line(n=4, gap=1.0):
    """``n`` still agents on a line, ``gap`` apart, each sensing the ones within 1.5 gaps."""
    return [[k * gap, 0.0] for k in range(n)], 1.5 * gap


@pytest.mark.parametrize(
    "kind, error, match",
    [
        (WritesANeighbourAlias, TypeError, "a neighbour's fields .* can be read, not written"),
        (DebugWritesANeighbourAlias, ValueError, "read-only"),
    ],
)
def test_a_neighbours_fields_are_read_only(one_core, kind, error, match):
    pos, radius = line()
    pop = kind.population(len(pos), pos=pos)
    pop.sense(radius)
    with pytest.raises(error, match=match):
        kind.run(pop)
    assert not pop.vel.any()


@pytest.mark.parametrize("kind", [Loops, DebugLoops])
def test_break_continue_and_else_in_a_neighbour_loop(kind):
    pos, radius = line()
    pop = kind.population(len(pos), pos=pos)
    pop.sense(radius)
    kind.run(pop)
    assert pop.first.tolist() == [1, 2, 3, -1]
    assert pop.none.tolist() == [0, 0, 0, 1]
    assert pop.seen.tolist() == [1, 2, 2, 1]


def test_neighbour_loop_misuse_is_refused_on_its_line():
    with pytest.raises(TypeError, match=r"line \d+: loop over the neighbours one at a time"):

        class Nested(agents.Agent):
            def step(self):
                for other in self.neighbours:
                    for _ in self.neighbours:
                        self.vel[0] += other.vel[0]

    with pytest.raises(TypeError, match=r"line \d+: loop over the neighbours one at a time"):

        class Unpacked(agents.Agent):
            def step(self):
                for a, b in self.neighbours:
                    self.vel[0] += a + b

    with pytest.raises(TypeError, match=r"line \d+: other.distance is how far away"):

        class Moves(agents.Agent):
            def step(self):
                for other in self.neighbours:
                    other.distance = 0.0

    with pytest.raises(TypeError, match=r"line \d+: an agent changes only itself; o.vel can"):

        class Pushes(agents.Agent):
            def step(self):
                for o in self.neighbours:
                    o.vel[0] += 1.0


def test_the_neighbour_itself_is_refused_on_its_line():
    with pytest.raises(TypeError, match=r"line \d+: other is a neighbour, and can't be used on"):

        class Keeps(agents.Agent):
            target: int = -1

            def step(self):
                for other in self.neighbours:
                    self.target = other  # its row, not its id

    with pytest.raises(TypeError, match=r"line \d+: other is a neighbour, and can't be rebound"):

        class Rebinds(agents.Agent):
            def step(self):
                for other in self.neighbours:
                    other = 0
                    self.vel[0] += other.vel[0]

    with pytest.raises(TypeError, match=r"line \d+: name the neighbour something other than self"):

        class Shadows(agents.Agent):
            def step(self):
                for self in self.neighbours:  # noqa: B007, B020
                    pass

    with pytest.raises(TypeError, match=r"line \d+: neighbours is a name Kiln keeps for self"):

        class Deeper(agents.Agent):
            def step(self):
                for other in self.neighbours:
                    for _ in other.neighbours:
                        pass


class Misspells(agents.Agent):
    energy: float = 0.0

    def step(self):
        for other in self.neighbours:
            self.energy += other.enrgy


def test_a_misspelt_neighbour_field_is_named_as_written():
    pop = Misspells.population(2)
    pop.sense(1.0)
    with pytest.raises(
        TypeError,
        match=r"line \d+: other.enrgy isn't a field of Misspells; "
        r"did you mean other.energy\?",
    ):
        Misspells.run(pop)


def test_a_neighbour_step_without_senses_says_to_sense():
    pop = Loops.population(3)
    with pytest.raises(RuntimeError, match=r"pop.sense\(radius\) finds; call it before"):
        Loops.run(pop)
    pop.sense(1.0)
    agents.die(pop, np.array([True, False, False]))  # senses stop applying
    with pytest.raises(RuntimeError, match="spawned or killed"):
        Loops.run(pop)


@pytest.mark.parametrize("n", [0, 1])
def test_neighbour_lists_of_no_agent_and_of_one(n):
    pop = Loops.population(n)
    pop.sense(1.0)
    start, neighbour, distance = _compile.neighbour_lists(pop)
    assert start.tolist() == [0] * (n + 1) and len(neighbour) == len(distance) == 0
    Loops.run(pop)
    assert pop.seen.tolist() == [0] * n


def brute_neighbours(pos, vel, radius, fov=None):
    """Each agent's neighbours as a set of (index, distance), one pair at a time."""
    found = []
    for i in range(len(pos)):
        speed = math.hypot(*vel[i])
        mine = set()
        for j in range(len(pos)):
            d = math.dist(pos[i], pos[j])
            if j == i or not d < radius:
                continue
            if fov is not None and speed > 0:
                ahead = np.dot(pos[j] - pos[i], vel[i] / speed)
                if ahead < math.cos(fov / 2) * d:
                    continue
            mine.add((j, round(d, 9)))
        found.append(mine)
    return found


def lists_as_sets(start, neighbour, distance):
    return [
        {(int(j), round(float(d), 9)) for j, d in zip(neighbour[a:b], distance[a:b], strict=True)}
        for a, b in zip(start[:-1], start[1:], strict=True)
    ]


@pytest.mark.parametrize("fov", [None, np.pi / 2])
def test_neighbour_lists_hold_every_pair_seen(fov):
    rng = np.random.default_rng(3)
    pop = agents.Population(300, pos=rng.uniform(0, 200, (300, 2)))
    pop.vel[:] = rng.normal(0, 1, (300, 2))
    pop.vel[:20] = 0.0  # still agents see all around
    pop.sense(25.0, fov=fov)
    lists = _compile.neighbour_lists(pop)
    want = brute_neighbours(pop.pos, pop.vel, 25.0, fov)
    assert sum(map(len, want)) > 1000
    assert lists_as_sets(*lists) == want
    pop.pos += 3.0 * pop.vel  # moved since sense: measured again, as senses.neighbours does
    src, dst, dist, _ = agent_senses.neighbours(pop, 25.0)
    moved = lists_as_sets(*_compile.neighbour_lists(pop))
    assert sum(map(len, moved)) == len(src)
    assert moved == [
        {(int(j), round(float(d), 9)) for j, d in zip(dst[src == a], dist[src == a], strict=True)}
        for a in range(len(pop))
    ]
