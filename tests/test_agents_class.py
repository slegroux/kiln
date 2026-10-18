"""agents.Agent: a class with typed fields and a step for one agent, compiled and cached.

The forager is checked against the same model written with arrays (``seek``, ``wander``,
``pop.step``), the flock against ``separate + align + cohere``, the compiled step against
the same step run as plain Python (``debug=True``), and all cores against one. The cache is
checked in fresh processes, each with numba's cache in a directory of its own.
"""

import ast
import hashlib
import importlib.util
import math
import os
import random
import re
import subprocess
import sys
import warnings

import numba
import numpy as np
import pytest
from conftest import TYPECHECKED, raises_bad_type
from numba.core.errors import NumbaPerformanceWarning

from kiln import agents
from kiln.agents import _compile, _rewrite
from kiln.agents import agent as agent_module
from kiln.agents import senses as agent_senses

MAX_SPEED = 90.0
DT = 1 / 60
FOOD = (500.0, 500.0)
GATE_S = 1.0  # a warm process's first step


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


@pytest.mark.parametrize("cores", [False, True], ids=["one core", "all cores"])
@pytest.mark.parametrize("kind", FALLBACKS, ids=lambda k: k.__name__)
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


def marked(step) -> int:
    """The line of the step marked ``# here``."""
    return step.first + next(k for k, text in enumerate(step.source) if "# here" in text)


@pytest.mark.parametrize("debug", [False, True], ids=["compiled", "debug"])
@pytest.mark.parametrize("kind", UNSET, ids=lambda k: k.__name__)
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


@pytest.mark.parametrize("cores", [False, True], ids=["one core", "all cores"])
@pytest.mark.parametrize("kind", SET, ids=lambda k: k.__name__)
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


# --- Neighbours and all cores.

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


@pytest.fixture
def one_core(monkeypatch):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 10**12)


@pytest.fixture
def all_cores(monkeypatch):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1)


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


class Loops(agents.Agent):
    first: int = -1  # the first neighbour with a higher id
    seen: int = 0  # the neighbours before it, or all of them
    none: int = 0  # 1 if it has no neighbour with a higher id

    def step(self):
        for other in self.neighbours:
            if other.id < self.id:
                continue
            self.first = other.id
            break
        else:
            self.none = 1
        for _ in self.neighbours:
            self.seen += 1


class DebugLoops(Loops, debug=True):
    pass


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


# --- In fresh processes: what imports numba, and numba's cache on disk.

IMPORTS = """
import sys
from kiln import agents

class Grower(agents.Agent):
    size: float = 0.0

    def step(self, dt):
        self.size += dt

assert "numba" not in sys.modules, "defining an Agent class imported numba"
pop = Grower.population(2)
Grower.run(pop, 1.0)
assert "numba" in sys.modules and pop.size.tolist() == [1.0, 1.0]
"""

CONSTS = """
import os

import numpy as np

OTHER = {other}
F32 = np.float32({f32})  # a numpy scalar
I64 = np.int64(os.environ["SKETCH_I64"])  # a numpy scalar computed at start-up
"""

PARAMS = "P = {p}\n"  # read by a helper, not by the step

WORLD = "SIZE = {size}\n"  # cfg/world.py, a package's submodule

HELPERS = """
import os

import numba
from params import P

HK = float(os.environ["HELPER_K"])


@numba.njit
def bump(x):
    return x * {bump}


@numba.njit
def from_env(x):
    return x * HK


@numba.njit
def from_params(x):
    return x * P
"""

SKETCH = """
import os
from math import hypot

import cfg.world
import consts
from helpers import bump, from_env, from_params

from kiln import agents

BONUS = {bonus}
SCALE = float(os.environ["SKETCH_SCALE"])


class Grower(agents.Agent):
    size: float = 0.0

    def step(self, dt):
        outside = consts.OTHER + consts.F32 + consts.I64 + cfg.world.SIZE + hypot(3.0, 4.0)
        helpers = bump(1.0) + from_env(1.0) + from_params(1.0)
        self.size += (BONUS + SCALE + outside + helpers) * dt
"""

RUN_SKETCH = """
import time

import sketch

pop = sketch.Grower.population(4)
t = time.perf_counter()
sketch.Grower.run(pop, 1.0)
seconds = time.perf_counter() - t
hits = sum(sketch.Grower._step.kernel.stats.cache_hits.values())
print(f"{float(pop.size[0])!r} {hits} {seconds!r}")
"""

# Each run changes one input (or none); the result must be their sum, plus 5 for hypot.
START = dict(
    bonus=1.0, scale=10.0, other=100.0, bump=1000.0, f32=0.5, i64=20000, size=3e5,
    henv=4e6, p=5e7,
)  # fmt: skip
EDITS = []
for what, change in (
    ("first run", {}),
    ("nothing changed", {}),
    ("environment", dict(scale=20.0)),
    ("other module's constant", dict(other=200.0)),
    ("helper in another file", dict(bump=2000.0)),
    ("helper's global from the environment", dict(henv=8e6)),
    ("helper's global from a third file", dict(p=6e7)),
    ("a numpy float32 constant", dict(f32=0.25)),
    ("a numpy int64 from the environment", dict(i64=30000)),
    ("a package submodule's constant", dict(size=4e5)),
    ("the sketch's own constant", dict(bonus=2.0)),
    ("nothing changed", {}),
):
    EDITS.append((what, {**(EDITS[-1][1] if EDITS else START), **change}))


def child(path, cache, folder, **env):
    """Runs the script at ``path`` in a fresh Python, with numba's cache in ``cache``.

    Python's .pyc files are off, so an edited module is always read again: a .pyc is
    trusted when the source's size and time in whole seconds match, which two quick
    edits of the same length do.
    """
    inherited = {k: v for k, v in os.environ.items() if k != "KILN_AGENTS_CACHE"}
    env = dict(inherited, **env, NUMBA_CACHE_DIR=str(cache), PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join([str(folder), env.get("PYTHONPATH", "")])
    done = subprocess.run(
        [sys.executable, str(path)], env=env, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout.split()


def write(path, text):
    """Writes ``text`` only if it differs, so an unchanged file keeps its time, as an
    unedited file would."""
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def sketch(folder, v):
    """Writes the sketch's files for the values ``v``; returns the environment it reads."""
    (folder / "cfg").mkdir(exist_ok=True)
    write(folder / "cfg" / "__init__.py", "")
    write(folder / "cfg" / "world.py", WORLD.format(size=v["size"]))
    write(folder / "sketch.py", SKETCH.format(bonus=v["bonus"]))
    write(folder / "consts.py", CONSTS.format(other=v["other"], f32=v["f32"]))
    write(folder / "params.py", PARAMS.format(p=v["p"]))
    write(folder / "helpers.py", HELPERS.format(bump=v["bump"]))
    write(folder / "run_sketch.py", RUN_SKETCH)
    return dict(SKETCH_SCALE=str(v["scale"]), HELPER_K=str(v["henv"]), SKETCH_I64=str(v["i64"]))


def expected(v):
    return sum(v.values()) + 5.0  # hypot(3, 4)


def test_import_and_class_load_no_numba_until_the_first_run(tmp_path):
    write(tmp_path / "imports.py", IMPORTS)
    child(tmp_path / "imports.py", tmp_path / "cache", tmp_path)


def check_the_cache_through(tmp_path, edits):
    cache = tmp_path / "cache"
    seen = []
    for what, v in edits:
        env = sketch(tmp_path, v)
        result, hits, seconds = child(tmp_path / "run_sketch.py", cache, tmp_path, **env)
        seen.append((what, float(result), expected(v), int(hits), float(seconds)))
    for what, result, wanted, hits, seconds in seen:
        assert result == wanted, f"{what}: stale result, {seen}"
        if what == "nothing changed":
            assert hits > 0, f"{what}: missed the cache, {seen}"
            assert seconds < GATE_S, f"{what}: warm first step took {seconds:.2f} s"
        else:
            assert hits == 0, f"{what}: loaded a kernel from before the change, {seen}"


def test_cache_cold_misses_warm_hits_and_an_edit_gives_the_new_result(tmp_path):
    # First run, nothing changed, the environment, another module's constant, a helper in
    # another file, a numpy float32 constant: one of each route to a stale kernel.
    check_the_cache_through(tmp_path, [EDITS[i] for i in (0, 1, 2, 3, 4, 7)])


@pytest.mark.slow  # twelve fresh Pythons: every kind of global a step can read
def test_cache_cold_misses_warm_hits_and_every_edit_gives_the_new_result(tmp_path):
    check_the_cache_through(tmp_path, EDITS)


@pytest.mark.slow  # two fresh Pythons with the cache off; the fast tier checks the cache on
def test_cache_off_nothing_hits(tmp_path):
    env = sketch(tmp_path, START)
    for _ in range(2):
        _, hits, _ = child(
            tmp_path / "run_sketch.py", tmp_path / "cache", tmp_path, **env, KILN_AGENTS_CACHE="0"
        )
        assert int(hits) == 0


MAIN = """
from kiln import agents


class Grower(agents.Agent):
    size: float = 0.0

    def step(self, dt):
        self.size += dt


if __name__ == "__main__":
    pop = Grower.population(2)
    Grower.run(pop, 1.0)
    print(sum(Grower._step.kernel.stats.cache_hits.values()), Grower._step.cached)
"""


@pytest.mark.slow  # two fresh Pythons; the fast cache test runs a sketch cold, then warm
def test_cache_holds_a_sketch_run_as_main(tmp_path):
    write(tmp_path / "main.py", MAIN)
    runs = [child(tmp_path / "main.py", tmp_path / "cache", tmp_path) for _ in range(2)]
    assert runs == [["0", "True"], ["1", "True"]]


def test_cache_off_for_a_module_loaded_by_path(tmp_path):
    # numba rebuilds a cached kernel by importing its module: one that isn't registered
    # in sys.modules would save a kernel that no process could load.
    import importlib.util

    path = tmp_path / "unregistered.py"
    path.write_text(
        "from kiln import agents\n\n\n"
        "class Grower(agents.Agent):\n"
        "    size: float = 0.0\n\n"
        "    def step(self, dt):\n"
        "        self.size += dt\n\n\n"
        "Grower.run(Grower.population(2), 1.0)\n"
    )
    spec = importlib.util.spec_from_file_location("unregistered", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert "unregistered" not in sys.modules
    assert module.Grower._step.kernel is not None and not module.Grower._step.cached
    assert not list(tmp_path.rglob("*.nbi"))


CORES = """
from kiln import agents
from kiln.agents import agent

agent._CORES_FROM = 4


class Grower(agents.Agent):
    size: float = 0.0

    def step(self, dt):
        self.size += dt


small, large = Grower.population(2), Grower.population(4)
Grower.run(small, 1.0)
Grower.run(large, 1.0)
step = Grower._step
print(
    sum(step.kernel.stats.cache_hits.values()),
    sum(step.kernel_cores.stats.cache_hits.values()),
    step.kernel.py_func.__name__ != step.kernel_cores.py_func.__name__,
    float(small.size.sum() + large.size.sum()),
)
"""


@pytest.mark.slow  # two fresh Pythons, one warm
def test_cache_keeps_one_core_and_all_cores_apart(tmp_path):
    write(tmp_path / "cores.py", CORES)
    runs = [child(tmp_path / "cores.py", tmp_path / "cache", tmp_path) for _ in range(2)]
    assert runs == [["0", "0", "True", "6.0"], ["1", "1", "True", "6.0"]]


WRITER = """
import time

import numpy as np

from kiln import agents


class Ant(agents.Agent):
    def step(self, grid):
        grid[0] += 1.0


pop, grid = Ant.population(10), np.zeros(2)
t = time.perf_counter()
Ant.run(pop, grid)
seconds = time.perf_counter() - t
kernel = Ant._step.kernel
hits, misses = kernel.stats.cache_hits.values(), kernel.stats.cache_misses.values()
print(sum(hits), sum(misses), float(grid[0]), seconds)
"""


@pytest.mark.slow  # two fresh Pythons, one warm
def test_a_step_writing_into_an_array_starts_warm_from_the_cache(tmp_path):
    write(tmp_path / "ants.py", WRITER)
    cold, warm = (child(tmp_path / "ants.py", tmp_path / "cache", tmp_path) for _ in range(2))
    assert cold[:3] == ["0", "2", "10.0"]  # read-only arguments refused, then writable
    assert warm[:3] == ["1", "0", "10.0"]  # straight to the writable kernel on disk
    assert float(warm[3]) < GATE_S


# numba's threads on macOS abort the process (rc 134, no traceback) on a parallel kernel
# inside another, or on two Python threads in parallel kernels at once: in a subprocess.
NESTED = """
import numba
import numpy as np

from kiln import agents
from kiln.agents import agent

agent._CORES_FROM = 4


@numba.njit(parallel=True)
def total(a):
    s = 0.0
    for i in numba.prange(len(a)):
        s += a[i]
    return s


class Summer(agents.Agent):
    x: float = 0.0

    def step(self, w):
        self.x = total(w)


pop = Summer.population(1000)
Summer.run(pop, np.ones(10_000))
step = Summer._step
print(step.parallel, step.kernel_cores is None, float(pop.x.min()))
"""

THREADS = """
import threading

from kiln import agents
from kiln.agents import agent

agent._CORES_FROM = 4


class Clock(agents.Agent):
    t: float = 0.0

    def step(self, dt):
        self.t += dt


pops = [Clock.population(20_000) for _ in range(2)]
Clock.run(pops[0], 0.0)  # compiled once, before the threads


def go(pop):
    for _ in range(200):
        Clock.run(pop, 1.0)


threads = [threading.Thread(target=go, args=(p,)) for p in pops]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(Clock._step.kernel_cores is not None, float(pops[0].t.min()), float(pops[1].t.max()))
"""


def test_a_step_calling_a_parallel_function_stays_on_one_core(tmp_path):
    write(tmp_path / "nested.py", NESTED)
    assert child(tmp_path / "nested.py", tmp_path / "cache", tmp_path) == [
        "True", "True", "10000.0"
    ]  # fmt: skip


def test_two_threads_running_all_cores_take_turns(tmp_path):
    write(tmp_path / "threads.py", THREADS)
    assert child(tmp_path / "threads.py", tmp_path / "cache", tmp_path) == [
        "True", "200.0", "200.0"
    ]  # fmt: skip


class Overreaches(agents.Agent):
    def step(self):
        self.pos[2] = 99.0  # a 2D world: pos[0] and pos[1]


class DebugOverreaches(Overreaches, debug=True):
    pass


class OverreachesSometimes(agents.Agent):
    def step(self, last):
        k = 2 if self.id == last else 0
        self.pos[k] = 1.0


@pytest.mark.parametrize("kind", [Overreaches, DebugOverreaches])
@pytest.mark.parametrize("cores", [False, True])
def test_an_index_out_of_range_is_an_index_error_on_its_line(monkeypatch, kind, cores):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    pop = kind.population(4)
    at = Overreaches.step.__code__.co_firstlineno + 1
    with pytest.raises(IndexError, match=rf"line {at}: `self.pos\[2\] = 99.0  #.*`: an index is "
                       r"out of range: index 2 is out of bounds"):  # fmt: skip
        kind.run(pop)
    assert not pop.pos.any()  # no other agent's row was reached


def test_one_agent_out_of_range_on_all_cores_is_not_lost(monkeypatch):
    # numba drops an error raised in one of its threads, and skips that thread's agents
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1)
    pop = OverreachesSometimes.population(10_000)
    with pytest.raises(IndexError, match=r"line \d+: `self.pos\[k\] = 1.0`: an index is out"):
        OverreachesSometimes.run(pop, 5)


TABLE = np.arange(10.0)  # a module's array
MANY = agent_module._CORES_FROM + 1_000  # all cores, at the threshold run() uses


def guarded(read: str, debug: bool = False) -> type:
    """A fresh class whose step reads past the end of an array only where an if says not to."""

    class Argument(agents.Agent, debug=debug):
        x: float = 0.0

        def step(self, arr, k):
            self.x += 1.0
            if len(arr) > 20:  # arr has 10 items: never read
                self.x += arr[20]
            self.x += 0.25

    class Field(agents.Agent, debug=debug):
        x: float = 0.0

        def step(self, arr, k):
            self.x += 1.0
            if self.id < 0:  # the agent's own field: no agent's id is
                self.x += arr[k]

    class Module(agents.Agent, debug=debug):
        x: float = 0.0

        def step(self, arr, k):
            self.x += 1.0
            if k < len(TABLE):
                self.x += TABLE[k]

    class Leaf(agents.Agent, debug=debug):
        x: float = 0.0

        @agents.leaf
        def look(self, arr, k):
            self.x += 1.0
            if len(arr) > k:
                self.x += arr[k]
            return agents.SUCCESS

        tree = agents.Sequence(look)

    class Writes(agents.Agent, debug=debug):  # into an array passed to run: one core
        x: float = 0.0

        def step(self, arr, k):
            arr[0] += 1.0
            self.x += 1.0
            if len(arr) > 20:
                self.x += arr[20]

    return {"argument": Argument, "field": Field, "module": Module, "leaf": Leaf,
            "writes": Writes}[read]  # fmt: skip


@pytest.mark.parametrize("read", ["argument", "field", "module", "leaf", "writes"])
def test_a_guarded_read_numba_hoisted_runs_the_same_on_one_core_all_cores_and_debug(
    monkeypatch, read
):
    # On all cores numba reads arr[20] (or arr[k], k a parameter) once, before any agent and
    # outside the if that guards it; out of range, it stopped every agent, and the replay,
    # which keeps to the if, found no error. The run is then the one-core run's.
    got = {}
    for mode in ("one core", "all cores", "debug"):
        monkeypatch.setattr(agent_module, "_CORES_FROM", 10**12 if mode == "one core" else MANY)
        kind = guarded(read, debug=mode == "debug")
        pop, arr = kind.population(MANY), np.arange(10.0)
        for _ in range(2):  # the second run finds both kernels built
            kind.run(pop, arr, 20)
        got[mode] = pop.x, arr
        step = kind._step
        if mode == "all cores" and read == "writes":
            assert step.writes and step.kernel_cores is None
        elif mode == "all cores":
            assert step.kernel_cores is not None and step.kernel_cores.signatures
            if read != "module":  # numba lifts no read of a module's array
                assert step.kernel.signatures  # run() ran it on one core
    want = 2.5 if read == "argument" else 2.0
    for x, arr in got.values():
        assert x.tolist() == [want] * MANY
        assert arr.tolist() == [*([2.0 * MANY] if read == "writes" else [0.0]), *range(1, 10)]


class HoistedAndOverreaches(agents.Agent):
    x: float = 0.0

    def step(self, arr, bad, zero):
        d = 0.0 if self.id == zero else 2.0
        self.x = 1.0 / d  # inf for one agent: numpy's rule, no error
        if len(arr) > 20:  # never read, but numba reads it before the agents on all cores
            self.x += arr[20]
        if self.id == bad:
            self.x += arr[self.id]


class ReadsPastTheEnd(agents.Agent):
    x: float = 0.0

    def step(self, arr):
        self.x += arr[20]


@pytest.mark.parametrize("cores", [False, True])
@pytest.mark.parametrize("bad, zero", [(-1, 10), (5_990, 10), (10, 5_990)])
def test_an_agents_error_beside_a_hoisted_read_is_named_on_its_line(monkeypatch, cores, bad,
                                                                     zero):  # fmt: skip
    # The one-core run after all cores raises the agent's error, which is said as on one
    # core; dividing by zero in an agent the replay passes first is not the error.
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    pop = HoistedAndOverreaches.population(6_000)
    if bad < 0:
        HoistedAndOverreaches.run(pop, np.arange(10.0), bad, zero)
        assert pop.x[zero] == math.inf and pop.x[zero + 1] == 0.5
        return
    at = HoistedAndOverreaches.step.__code__.co_firstlineno + 6
    with pytest.raises(IndexError, match=rf"line {at}: `self.x \+= arr\[self.id\]`: an index is "
                       rf"out of range: index {bad} is out of bounds"):  # fmt: skip
        HoistedAndOverreaches.run(pop, np.arange(10.0), bad, zero)


@pytest.mark.parametrize("cores", [False, True])
def test_a_hoisted_read_out_of_range_for_every_agent_is_named_on_its_line(monkeypatch, cores):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    pop = ReadsPastTheEnd.population(6_000)
    at = ReadsPastTheEnd.step.__code__.co_firstlineno + 1
    with pytest.raises(IndexError, match=rf"line {at}: `self.x \+= arr\[20\]`: an index is out"):
        ReadsPastTheEnd.run(pop, np.arange(10.0))
    assert not pop.x.any()


class DividesThenOverreaches(agents.Agent):  # compiled, 1 / 0 is inf, which sends it out
    x: float = 0.0

    def step(self, arr):
        d = 0.0 if self.id == 7 else 2.0
        q = 1.0 / d
        if q > 1e300:
            self.x += arr[self.id + 100]


class RootsThenOverreaches(agents.Agent):  # compiled, the root of -1 is nan
    x: float = -1.0

    def step(self, arr):
        v = math.sqrt(self.x) if self.id == 7 else 1.0
        if v != v:
            self.x += arr[50]  # hoisted on all cores too


@pytest.mark.parametrize("cores", [False, True])
@pytest.mark.parametrize(
    "kind, line, said",
    [
        (DividesThenOverreaches, 2, r"`q = 1.0 / d`: ZeroDivisionError: float division by zero"),
        (RootsThenOverreaches, 1, r"`v = math.sqrt\(self.x\) .*`: ValueError: math domain error"),
    ],
)
def test_what_only_python_raises_names_the_line_when_it_is_all_the_replay_finds(
    monkeypatch, cores, kind, line, said
):
    # Python stops at the arithmetic that sends the agent out of range compiled: no other
    # error is met, so that line is said, with the compiled error's kind.
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    pop = kind.population(6_000)
    at = kind.step.__code__.co_firstlineno + line
    # On all cores numba drops the error of a step it didn't hoist: an agent's step stopped
    error = RuntimeError if cores and kind is DividesThenOverreaches else IndexError
    with pytest.raises(error, match=rf"line {at}: {said} as plain Python, where compiled code "
                       r"goes on with inf, nan or 0 \(numpy's rule\); then an "):  # fmt: skip
        kind.run(pop, np.arange(10.0))


class CastsNanThenOverreaches(agents.Agent):
    n: int = 0

    def step(self, arr, bad):
        v = math.nan if self.id == 7 else 1.0
        self.n = int(v)  # Python: ValueError; compiled, a number of no meaning
        if self.id == bad:
            self.n += int(arr[self.id])


@pytest.mark.parametrize("cores", [False, True])
def test_a_nan_cast_by_an_earlier_agent_is_not_the_error(monkeypatch, cores):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    pop = CastsNanThenOverreaches.population(6_000)
    at = CastsNanThenOverreaches.step.__code__.co_firstlineno + 4
    with pytest.raises(IndexError, match=rf"line {at}: `self.n \+= int\(arr\[self.id\]\)`: an "
                       r"index is out of range: index 5990 is out of bounds"):  # fmt: skip
        CastsNanThenOverreaches.run(pop, np.arange(10.0), 5_990)


class OverreachesWhenSteppedTwice(agents.Agent):
    x: float = 0.0
    y: float = 0.0

    def step(self, arr, bad):  # indices of the agent's own, which numba doesn't hoist
        if self.x > 0.5:
            self.y = arr[int(self.x) + 9]  # only an agent stepped twice gets here
        if self.id == bad:
            self.y = arr[self.id - bad + 20]
        self.x += 1.0


class StepsThenOverreaches(agents.Agent):
    x: float = 0.0
    y: float = 0.0

    def step(self, arr, bad):
        self.x += 1.0
        if self.x < 1.5 and self.id >= bad:  # every agent from bad on
            self.y = arr[self.id - bad + 20]


class OverreachesThenSteps(agents.Agent):  # the same, storing nothing before its error
    x: float = 0.0
    y: float = 0.0

    def step(self, arr, bad):
        if self.x < 0.5 and self.id >= bad:
            self.y = arr[self.id - bad + 20]
        self.x += 1.0


class OverreachesWhereItsReplayDoesNot(agents.Agent):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def step(self, arr, bad):
        self.x += 1.0
        if self.x < 1.5 and self.id == bad:
            self.y = arr[self.id - bad + 20]  # agent bad's error
        if self.x < 1.5 and self.id > bad:
            self.z = arr[self.id - bad + 30]  # the agents after it, which one core never runs


def raised(monkeypatch) -> list:
    """What the kernel raised, as run hands it to _raise: None where all cores dropped it."""
    seen, said = [], agent_module._raise

    def spy(cls, step, error, *rest):
        seen.append(error)
        said(cls, step, error, *rest)

    monkeypatch.setattr(agent_module, "_raise", spy)
    return seen


@pytest.mark.parametrize("cores", [False, True])
def test_the_replay_steps_no_agent_the_run_had_stepped(monkeypatch, cores):
    # On one core the replay ran the agents before the failing one again, from where the
    # run left them, and named a line the run never reached.
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    kind, seen = OverreachesWhenSteppedTwice, raised(monkeypatch)
    pop = kind.population(6_000)
    at = OverreachesWhenSteppedTwice.step.__code__.co_firstlineno + 4
    with pytest.raises(IndexError, match=rf"line {at}: `self.y = arr\[self.id - bad \+ 20\]`: an "
                       r"index is out of range: index 20 is out of bounds"):  # fmt: skip
        kind.run(pop, np.zeros(3), 5_990)
    assert not isinstance(seen[0], IndexError) if cores else True  # all cores' replay


@pytest.mark.parametrize("cores", [False, True])
@pytest.mark.parametrize("kind", [StepsThenOverreaches, OverreachesWhereItsReplayDoesNot])
def test_an_agent_passed_over_ends_the_replay_of_those_never_started_raised_or_not(
    monkeypatch, kind, cores
):
    # The failing agent's own self.x += 1.0 ran before its error, so its replay, which reads
    # x, goes past the line and raises nothing. The agents the run never started used to be
    # replayed then: the first gave StepsThenOverreaches' line, with its own index (21, not
    # the run's 20), and OverreachesWhereItsReplayDoesNot's second line, which the run
    # never ran on one core. On all cores the threads' first agents wrote x too.
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    seen = raised(monkeypatch)
    error = RuntimeError if cores else IndexError
    with pytest.raises(error, match=r"\): an .*; run the class with debug=True to see the line"):
        kind.run(kind.population(6_000), np.zeros(3), 7)
    assert seen[0] is None if cores else isinstance(seen[0], IndexError)


@pytest.mark.parametrize("cores", [False, True])
def test_an_agent_that_stored_nothing_before_its_error_gets_its_line(monkeypatch, cores):
    # It replays as it started, so its own line and index are said (20, the run's own).
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    kind, seen = OverreachesThenSteps, raised(monkeypatch)
    at = OverreachesThenSteps.step.__code__.co_firstlineno + 2
    with pytest.raises(IndexError, match=rf"line {at}: `self.y = arr\[self.id - bad \+ 20\]`: an "
                       r"index is out of range: index 20 is out of bounds"):  # fmt: skip
        kind.run(kind.population(6_000), np.zeros(3), 7)
    assert not isinstance(seen[0], IndexError) if cores else True


class CutShortThenOverreaches(agents.Agent):
    y: float = 0.0
    z: float = 0.0

    def step(self, arr, bad):
        r = math.sqrt(self.id - bad - 0.5)  # agent bad: nan compiled, ValueError in Python
        if self.id == bad:
            self.y = arr[int(r != r) + 20]  # agent bad's error
        if self.id > bad:
            self.z = arr[self.id - bad + 30]  # the agents after it, which one core never runs


@pytest.mark.parametrize("cores", [False, True])
def test_an_agent_cut_short_ends_the_replay_of_those_never_started(monkeypatch, cores):
    # Agent 7's replay stops at the square root, before its error. Agent 8, which the run
    # never started, would name the last line, which one core never ran: only the square
    # root is said, as where Python stopped. On all cores the threads' first agents, which
    # the run started, did fail on the last line, and replay as they started.
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    kind = CutShortThenOverreaches
    with pytest.raises(IndexError) as got:
        kind.run(kind.population(6_000), np.zeros(3), 7)
    said, last = str(got.value), "self.z = arr[self.id - bad + 30]"
    if cores:
        assert last in said and "index 31 " not in said  # not agent 8's
    else:
        assert last not in said and "arr[int(r != r) + 20]" not in said
        assert "math domain error as plain Python" in said


@numba.njit
def seed_numbas_random(seed):  # compiled, random.random() draws from numba's own generator
    random.seed(seed)


class DrawsThenOverreaches(agents.Agent):
    y: float = 0.0
    u: float = -1.0

    def step(self, arr, bad):
        u = random.random()  # numba's generator in the run, Python's in a replay
        self.u = u
        if self.id == bad and u < 0.5:
            self.y = arr[20]
        if self.id == bad and u >= 0.5:
            self.y = arr[30]


@pytest.mark.parametrize("cores", [False, True])
def test_a_step_that_draws_from_pythons_random_gets_no_line(monkeypatch, cores):
    # With these seeds, on one core, agent 7 drew under 0.5 and failed on arr[20]; a replay
    # draws from Python's generator, over 0.5, and used to name arr[30], which never ran.
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    kind = DrawsThenOverreaches
    pop = kind.population(6_000 if cores else 64)
    states = random.getstate()
    seed_numbas_random(1)
    random.seed(1001)
    try:
        with pytest.raises(IndexError, match=r"\): an .*; run the class with debug=True to see"):
            kind.run(pop, np.zeros(3), 7)  # all cores: numba hoists arr[20], so one core runs
    finally:
        random.setstate(states)
    assert cores or pop.u[7] < 0.5  # the run took arr[20]


class ReadsAsArrayThenOverreaches(agents.Agent):
    y: float = 0.0

    def step(self, grid, arr, bad):
        t = np.asarray(grid)[1]  # 0 in the run: read before agent bad writes it
        if self.id == bad:
            grid[1] = 7.0
        if self.id == bad and t < 1.0:
            self.y = arr[20]
        if self.id == bad and t >= 1.0:
            self.y = arr[30]  # where a replay from grid[1] = 7 goes


@pytest.mark.parametrize("cores", [False, True])
def test_an_agent_that_wrote_what_np_asarray_reads_gets_no_line(monkeypatch, cores):
    # np.asarray reads the whole grid in C, past every hook of the replay's watched copy:
    # the replay of agent 7, which wrote grid[1], would read 7 and name arr[30].
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    kind = ReadsAsArrayThenOverreaches
    with pytest.raises(IndexError, match=r"\): an index is out of range .*debug=True to see"):
        kind.run(kind.population(64), np.zeros(3), np.zeros(3), 7)


class WritesThenOverreaches(agents.Agent):
    x: float = 0.0
    y: float = 0.0

    def step(self, arr, bad):
        self.x += 1.0
        if self.x > 1.5:
            self.y = arr[int(self.x) + 8]  # only a replay from x = 1, not the run, gets here
        if self.id == bad:
            self.y = arr[self.id - bad + 20]


@pytest.mark.parametrize("cores", [False, True])
def test_an_agent_that_wrote_what_its_replay_reads_gets_no_line(monkeypatch, cores):
    # The failing agent's self.x += 1.0 ran before its error, and its replay reads x again:
    # from x = 1 it takes the other branch, so no line is said rather than a wrong one.
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    seen = raised(monkeypatch)
    pop = WritesThenOverreaches.population(6_000)
    with pytest.raises(Exception, match="run the class with debug=True to see the line") as got:
        WritesThenOverreaches.run(pop, np.zeros(3), 7)
    assert "arr[int(self.x) + 8]" not in str(got.value)
    assert type(got.value) is (RuntimeError if cores else IndexError)
    assert seen[0] is None if cores else True  # all cores dropped it: all cores' replay


class LeafWritesThenOverreaches(agents.Agent):
    x: float = 0.0
    y: float = 0.0

    @agents.leaf
    def act(self, arr, bad):  # the same lines in a tree's leaf
        self.x += 1.0
        if self.x > 1.5:
            self.y = arr[int(self.x) + 8]
        if self.id == bad:
            self.y = arr[self.id - bad + 20]
        return agents.SUCCESS

    tree = agents.Sequence(act)


@pytest.mark.parametrize("cores", [False, True])
def test_a_leaf_that_wrote_what_its_replay_reads_gets_no_line(monkeypatch, cores):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    pop = LeafWritesThenOverreaches.population(6_000)
    with pytest.raises(Exception, match="run the class with debug=True to see the line") as got:
        LeafWritesThenOverreaches.run(pop, np.zeros(3), 7)
    assert "arr[int(self.x) + 8]" not in str(got.value)


class PassesOverThenNeverStarted(agents.Agent):
    x: float = 0.0
    w: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def step(self, arr):
        if self.w > 0.5:
            self.y = arr[int(self.w) + 9]  # agents 1 on, which one core never reaches
        self.x += 1.0
        self.z = arr[int(self.w) + 10]  # agent 0 fails here


@pytest.mark.parametrize("cores", [False, True])
def test_an_agent_passed_over_ends_the_replay_of_those_never_started(monkeypatch, cores):
    # Agent 0's replay reads x, which its run wrote, and is passed over; agent 1, which one
    # core never started, would fail on the first line, which the run never ran there. On
    # all cores the other threads' first agents did fail there, and replay as they started.
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    pop = PassesOverThenNeverStarted.population(6_000)
    pop.w[1:] = 1.0
    with pytest.raises(IndexError) as got:
        PassesOverThenNeverStarted.run(pop, np.zeros(10))
    said = str(got.value)
    if cores:
        assert "arr[int(self.w) + 9]" in said  # from a thread's first agent, which did fail there
    else:
        assert said.endswith("run the class with debug=True to see the line")
    assert "arr[int(self.w) + 10]" not in said  # agent 0's line: its replay can't tell


class ReplayFailsAnAssert(agents.Agent):
    x: float = 0.0
    y: float = 0.0

    def step(self, arr, bad):
        self.x += 1.0
        assert self.x < 1.5, "too big"  # the run passes it; a replay from x = 1 fails it
        if self.id == bad:
            self.y = arr[self.id - bad + 20]  # the run's error, on agent bad only


@pytest.mark.parametrize("cores", [False, True])
def test_an_agent_passed_over_gives_no_kind_of_its_own(monkeypatch, cores):
    # Agent 7's replay starts from the x its run wrote and fails the assert, which the run
    # never did: neither that line nor that kind is said, only what the run said.
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    pop = ReplayFailsAnAssert.population(6_000)
    kind, says = (RuntimeError, "an agent's step stopped") if cores else (IndexError, "an index")
    with pytest.raises(kind, match=rf"\): {says}.*run the class with debug=True to see the line"):
        ReplayFailsAnAssert.run(pop, np.zeros(3), 7)


@pytest.mark.parametrize(
    "read",
    [
        lambda a, b: a.nonzero(),
        lambda a, b: a.searchsorted(2.0),
        lambda a, b: a.flat[2],
        lambda a, b: a.item(2),
        lambda a, b: a.tolist(),
        lambda a, b: a.sort(),
        lambda a, b: b[a.astype(np.intp)[:2]],  # a plain array made from it: read whole there
        lambda a, b: b[_compile._watched(np.array([1, 2]), a.log, True)],  # as an index
        lambda a, b: b.__setitem__(slice(0, 2), a[0:2]),
        lambda a, b: a.view(np.ndarray)[2],
        lambda a, b: a.base[2],
    ],
    ids=[
        *("nonzero", "searchsorted", "flat", "item", "tolist", "sort", "made", "index"),
        *("value", "view", "base"),
    ],
)
def test_a_watched_array_logs_a_read_past_getitem(read):
    log: list = []
    a = _compile._watched(np.arange(6.0), log, True)  # what the run may have written
    b = _compile._watched(np.arange(6.0), log, False)  # what it didn't: never logged itself
    b[1], b.sum(), b.copy()[0]
    assert not log
    read(a, b)
    assert log


def falls_back(what: str) -> type:
    """A fresh class with a hoisted read beside draws, a tree with memory, or neighbours."""

    class Draws(agents.Agent):
        x: float = 0.0

        def step(self, arr):
            self.x += self.random()
            if len(arr) > 20:
                self.x += arr[20]
            self.x += self.normal() + self.random()

    class DrawsOnAllCores(agents.Agent):  # the same draws, no hoisted read
        x: float = 0.0

        def step(self, arr):
            self.x += self.random()
            self.x += self.normal() + self.random()

    class Remembers(agents.Agent):
        x: float = 0.0
        t: int = 0

        @agents.leaf
        def wait(self, arr):
            self.t += 1
            if len(arr) > 20:
                self.x += arr[20]
            if self.t < 2 + self.id % 3:
                return agents.RUNNING
            return agents.SUCCESS

        @agents.leaf
        def after(self, arr):
            self.x += 1.0
            return agents.SUCCESS

        tree = agents.Sequence(wait, after, memory=True)

    class Sums(agents.Agent):
        x: float = 0.0
        y: float = 0.0

        def step(self, arr):
            s = 0.0
            for other in self.neighbours:
                s += other.x
            self.y = s
            self.x += 1.0 + self.id % 7
            if len(arr) > 20:
                self.x += arr[20]

    return {"draws": Draws, "draws on all cores": DrawsOnAllCores, "tree": Remembers,
            "neighbours": Sums}[what]  # fmt: skip


@pytest.mark.parametrize("what", ["draws", "tree", "neighbours"])
def test_a_hoisted_read_falls_back_to_one_core_with_draws_a_tree_or_neighbours(monkeypatch,
                                                                               what):  # fmt: skip
    # The agents nobody started are as the run found them: their draws, tree state and the
    # neighbours they read come out of one core as they would have on all cores.
    def runs(kind, cores):
        monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
        pos = np.random.default_rng(3).uniform(0, 400, (MANY, 2))
        pop, rng, statuses = kind.population(MANY, pos=pos), np.random.default_rng(7), []
        for _ in range(3):
            if what == "neighbours":
                pop.sense(10.0)
            status = kind.run(pop, np.arange(10.0), rng=rng if what == "draws" else None)
            statuses.append(None if status is None else status.tolist())
        step = kind._step
        if cores:
            assert step.kernel_cores is not None and step.kernel_cores.signatures
        kept = [getattr(pop, f).tolist() for f in ("x", "y", "t") if pop.has_field(f)]
        state = None if step.state is None else getattr(pop, step.state).tolist()
        return kept, statuses, state, rng.integers(2**62), step

    one = runs(falls_back(what), cores=False)
    every = runs(falls_back(what), cores=True)
    assert every[4].kernel.signatures  # the all-cores run went to one core
    assert every[:4] == one[:4]
    if what == "tree":
        assert one[2] is not None and any(s == agents.RUNNING for s in one[1][0])
    if what == "neighbours":
        assert any(one[0][1])  # some agent summed a neighbour
    if what == "draws":  # the draws a real all-cores run makes
        real = runs(falls_back("draws on all cores"), cores=True)
        assert not real[4].kernel.signatures and real[:4] == one[:4]


ON_A_LAYER = """
import sys

try:
    from numba.np.ufunc import {pool}  # numba's own test for the layer
except ImportError:
    sys.exit(99)
import numba

from kiln import agents
from kiln.agents import agent


class Overreaches(agents.Agent):
    def step(self, last):
        k = 2 if self.id == last else 0
        self.pos[k] = 1.0


agent._CORES_FROM = 1
n, threads = 10_000, numba.get_num_threads()
# The calling thread's first agent and the last of its rows (numba splits the rows into
# ceil(n / threads), the row before n // threads too), then another thread's last.
for last in sorted({{0, n // threads - 1, -(-n // threads) - 1, n - 1}}):
    try:
        Overreaches.run(Overreaches.population(n), last)
        print(f"agent {{last}}: no error")
    except IndexError as error:
        print(error)
print(numba.threading_layer())
"""


@pytest.mark.parametrize("layer, pool", [("omp", "omppool"), ("tbb", "tbbpool")])
def test_an_error_on_all_cores_is_said_on_its_line_on_every_threading_layer(tmp_path, layer, pool):
    # Under omp and tbb the calling thread runs agents too: an error raised there comes
    # back as Python's SystemError, where workqueue drops it. numba picks the layer once
    # per process, so the sketch runs in a process of its own.
    sketch = tmp_path / "sketch.py"
    sketch.write_text(ON_A_LAYER.format(pool=pool))
    done = subprocess.run(
        [sys.executable, str(sketch)],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "NUMBA_THREADING_LAYER": layer},
    )
    if done.returncode == 99:
        pytest.skip(f"numba's {layer} threading layer isn't available here")
    assert done.returncode == 0, done.stderr[-3000:]
    *errors, used = done.stdout.splitlines()
    assert used == layer
    at = ON_A_LAYER.splitlines().index("        self.pos[k] = 1.0") + 1
    assert len(errors) >= 2, done.stdout  # fewer rows to try on fewer threads
    for error in errors:
        assert f"line {at}: `self.pos[k] = 1.0`: an index is out of range" in error, error


def test_only_an_agents_error_handed_back_by_numba_is_taken_for_one():
    from kiln.agents import _checks

    handed = SystemError("CPUDispatcher(<f>) returned a result with an exception set")
    handed.__cause__ = IndexError("index is out of bounds")
    assert _checks.dropped(handed)
    assert not _checks.dropped(SystemError(str(handed)))  # nothing chained: not an agent's
    other = SystemError("error return without exception set")
    other.__cause__ = IndexError("index is out of bounds")
    assert not _checks.dropped(other)
    assert not _checks.dropped(IndexError("index is out of bounds"))


K = 1.0


class ReadsK(agents.Agent):
    x: float = 0.0

    def step(self):
        self.x = K


def test_one_core_and_all_cores_read_the_same_globals(monkeypatch):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 10**12)
    small = ReadsK.population(10)
    ReadsK.run(small)  # the first build: K is read now
    monkeypatch.setitem(globals(), "K", 2.0)
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1)
    large = ReadsK.population(10)
    ReadsK.run(large)  # all cores, built later: the same K
    assert ReadsK._step.kernel_cores is not None
    assert small.x.tolist() == large.x.tolist() == [1.0] * 10


def test_neighbour_lists_keep_the_order_of_senses_neighbours():
    # Sums run in this order, so a reorder changes the flock by about 1e-14: the sets above
    # and the 1e-12 tolerance can't see it, so the order is checked exactly.
    for n in (0, 1, 2, 50, 3_000):
        rng = np.random.default_rng(n)
        pop = agents.Population(n, pos=rng.uniform(0, 4 * math.sqrt(n + 1), (n, 2)))
        pop.sense(3.0)
        start, neighbour, distance = _compile.neighbour_lists(pop)
        src, dst, dist, count = agent_senses.neighbours(pop, 3.0)
        assert np.array_equal(start, np.concatenate([[0], np.cumsum(count)]))
        order = np.argsort(src, kind="stable")  # by agent, each in the order given
        assert np.array_equal(neighbour, dst[order]) and np.array_equal(distance, dist[order])


@pytest.mark.parametrize("n", [0, 1])
def test_no_agent_and_one_run_on_all_cores(monkeypatch, n):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 0)
    pop = Loops.population(n)
    pop.sense(1.0)
    Loops.run(pop)
    assert Loops._step.kernel_cores is not None and pop.seen.tolist() == [0] * n


def test_a_sensed_pair_beyond_the_population_is_refused():
    pop = Loops.population(4, pos=[[0.0, 0.0], [0.5, 0.0], [5.0, 0.0], [9.0, 0.0]])
    pop.sense(1.0)
    pop.senses._j[0] = 4  # what a population changed behind sense's back would give
    with pytest.raises(RuntimeError, match="name agents beyond the population's 4"):
        _compile.neighbour_lists(pop)


def test_numbas_reason_names_the_neighbour_as_the_user_does():
    from kiln.agents import _checks

    step = Loops._step
    text = (
        "Cannot unify array(float64, 1d, C) and float64 for '_kiln_old_vel.2', from "
        "_kiln_col_first, _kiln_dist, _kiln_k and _kiln_nbr"
    )
    said = _checks._reason(text, step)
    assert "_kiln_" not in said
    assert "other.vel" in said and "self.first" in said and "other.distance" in said
    assert "the neighbour loop" in said


CFG_PAR = """
import numba

K = 1.0


@numba.njit(parallel=True)
def par(w):
    s = 0.0
    for i in numba.prange(len(w)):
        s += w[i]
    return s
"""

SKETCH_PAR = """
import numba

import cfg_par as cfg
from kiln import agents
from kiln.agents import _compile


@numba.njit
def helper(w):
    return cfg.par(w)


class Summer(agents.Agent):
    x: float = 0.0

    def step(self, w):
        self.x = cfg.K + helper(w)  # cfg reached from the step, and again from helper


print(_compile.calls_parallel(Summer._step))
"""


def parallel_found_under(tmp_path, seeds):
    write(tmp_path / "cfg_par.py", CFG_PAR)
    write(tmp_path / "sketch_par.py", SKETCH_PAR)
    found = [
        child(tmp_path / "sketch_par.py", tmp_path / "cache", tmp_path, PYTHONHASHSEED=str(seed))
        for seed in seeds
    ]
    assert found == [["True"]] * len(seeds)


def test_a_parallel_function_is_found_whatever_order_the_walk_takes(tmp_path):
    parallel_found_under(tmp_path, range(1))


@pytest.mark.slow  # ten fresh Pythons, one hash seed each
def test_a_parallel_function_is_found_under_ten_hash_seeds(tmp_path):
    parallel_found_under(tmp_path, range(10))


PASSED = (
    NESTED.replace("self.x = total(w)", "self.x = f(w)")
    .replace("def step(self, w):", "def step(self, f, w):")
    .replace("Summer.run(pop, np.ones(10_000))", "Summer.run(pop, total, np.ones(10_000))")
)
PASSED = PASSED.replace("print(step.parallel, ", "print(")


def test_a_parallel_function_passed_to_run_stays_on_one_core(tmp_path):
    write(tmp_path / "passed.py", PASSED)
    assert child(tmp_path / "passed.py", tmp_path / "cache", tmp_path) == ["True", "10000.0"]


def divider():
    """A fresh class each time, so each population size compiles it on its first run."""

    class Divides(agents.Agent):
        a: float = 0.0
        b: float = 0.0
        c: float = 0.0
        m: int = 0
        q: int = 0

        def step(self, last):
            d = 0.0 if self.id == last else 2.0
            k = 0 if self.id == last else 3
            self.a = 1.0 / d
            self.b = 0.0 / d
            self.c = 7.0 // d
            self.m = 7 // k
            self.q = 7 % k

    return Divides


@pytest.mark.parametrize("n", [agent_module._CORES_FROM - 1, agent_module._CORES_FROM + 1])
def test_dividing_by_zero_gives_numpys_values_on_either_side_of_all_cores(n):
    kind = divider()
    pop = kind.population(n)
    kind.run(pop, 7)  # no ZeroDivisionError
    assert (kind._step.kernel_cores is not None) == (n >= agent_module._CORES_FROM)
    got = [getattr(pop, f)[7].item() for f in "abcmq"]
    assert got[0] == math.inf and math.isnan(got[1]) and got[2:] == [math.inf, 0, 0]
    assert [getattr(pop, f)[8].item() for f in "abcmq"] == [0.5, 0.0, 3.0, 2, 1]


def test_a_large_first_run_pins_the_globals_once(monkeypatch):
    # pin, not fingerprint: with the cache off (KILN_AGENTS_CACHE=0) pin fingerprints nothing
    calls = []
    pin = _compile.pin

    def counted(step):
        calls.append(step)
        return pin(step)

    monkeypatch.setattr(_compile, "pin", counted)
    kind = divider()  # fresh: its first run builds the one-core kernel, then all cores
    kind.run(kind.population(agent_module._CORES_FROM), 7)
    assert kind._step.kernel is not None and kind._step.kernel_cores is not None
    assert len(calls) == 1


class ReadsCorners(agents.Agent):
    x: float = 0.0

    def step(self, corners):
        low, high = corners
        self.x = low[0] + high[1]


@pytest.mark.parametrize("corners", [((1, 2), (3.0, 4.0)), ((1.0, 2.0), (3.0, 4.0))])
def test_a_tuple_of_tuples_passed_to_run_keeps_the_step_on_one_core(all_cores, corners):
    # numba's all-cores loop can't take one ("scalar type UniTuple ... given for non scalar
    # argument"), so the step runs on one core, where it can
    pop = ReadsCorners.population(10)
    ReadsCorners.run(pop, corners)
    assert pop.x.tolist() == [5.0] * 10 and ReadsCorners._step.kernel_cores is None


# --- a notebook cell, python -c and stdin ------------------------------------------------------

CELL_STEP = """
import numpy as np
from kiln import agents

class Tired(agents.Agent):
    energy: float = 1.0

    def step(self, dt):
        self.energy -= dt

pop = Tired.population(4)
Tired.run(pop, 0.1)
"""

CELL_TREE = """
from kiln import agents

class Sleeper(agents.Agent):
    energy: float = 1.0

    @agents.leaf
    def tire(self, dt):
        self.energy -= dt
        return agents.SUCCESS

    tree = agents.Sequence(tire)

pop = Sleeper.population(4)
Sleeper.run(pop, 0.1)
"""


@pytest.mark.parametrize("cell", [CELL_STEP, CELL_TREE], ids=["step", "tree"])
def test_a_class_defined_in_a_notebook_cell_compiles_and_runs(cell):
    from IPython.core.interactiveshell import InteractiveShell

    shell = InteractiveShell()  # its own namespace, not the process-wide one
    result = shell.run_cell(cell)
    assert result.success, result.error_in_exec or result.error_before_exec
    assert np.allclose(shell.user_ns["pop"].energy, 0.9)


# Runs a cell under a file name, its source held only in linecache, as a notebook does.
IN_LINECACHE = (
    "import linecache, sys\n"
    "name, source = sys.argv[1], sys.argv[2]\n"
    "linecache.cache[name] = (len(source), None, source.splitlines(True), name)\n"
    "space = {'__name__': '__main__'}\n"
    "exec(compile(source, name, 'exec'), space)\n"
    "print(space['pop'].energy.round(6).tolist(), space['Tired']._step.cached)\n"
)


@pytest.mark.parametrize(
    ("name", "cached"),
    [
        ("/tmp/ipykernel_4242/1234567.py", True),  # Jupyter, Quarto, VS Code: numba caches it
        ("/tmp/marimo_4242/__marimo__cell_Hbol_.py", False),  # no file on disk
        ("cell.qmd", False),  # exec'd, as the docs' still-frames check does
    ],
)
def test_a_cell_numba_has_no_place_to_cache_runs_uncached(tmp_path, name, cached):
    # numba would refuse to compile such a cell with a cache ("no locator available for
    # file"), so Kiln compiles it without one.
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path), IPYTHONDIR=str(tmp_path / "ipython"))
    env.pop("KILN_AGENTS_CACHE", None)
    done = subprocess.run(
        [sys.executable, "-c", IN_LINECACHE, name, CELL_STEP],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.split() == ["[0.9,", "0.9,", "0.9,", "0.9]", str(cached)]


def test_a_cache_set_up_wrong_is_said_rather_than_run_uncached(monkeypatch):
    # Only numba's "no locator available" turns the cache off. Any other refusal, such as
    # NUMBA_CACHE_LOCATOR_CLASSES naming a class numba can't import, is a mistake in the
    # setup, and is raised rather than hidden by running uncached.
    import numba

    from kiln.agents import _compile

    class Rested(agents.Agent):
        energy: float = 1.0

        def step(self, dt):
            self.energy += dt

    monkeypatch.setattr(_compile, "CACHE", True)
    monkeypatch.setattr(numba.core.config, "CACHE_LOCATOR_CLASSES", "no_such_module.Locator")
    with pytest.raises(RuntimeError, match="Failed to import 'no_such_module.Locator'"):
        Rested.run(Rested.population(2), 0.1)


SOURCELESS = """
from kiln import agents

class Tired(agents.Agent):
    energy: float = 1.0
{body}
"""
# No blank line inside a class: the REPL ends it there.
SOURCELESS_BODIES = {
    "step": "    def step(self, dt):\n        self.energy -= dt\n",
    "tree": (
        "    @agents.leaf\n    def tire(self, dt):\n        self.energy -= dt\n"
        "        return agents.SUCCESS\n    tree = agents.Sequence(tire)\n"
    ),
}


@pytest.mark.parametrize("how", ["-c", "stdin", "repl"])
@pytest.mark.parametrize("body", list(SOURCELESS_BODIES))
def test_a_class_without_a_source_file_is_refused_in_kilns_words(how, body):
    code = SOURCELESS.format(body=SOURCELESS_BODIES[body])
    command = {
        "-c": [sys.executable, "-c", code],
        "stdin": [sys.executable, "-"],
        "repl": [sys.executable, "-i"],  # piped: <stdin>-N, or <stdin-N> on a later 3.13
    }[how]
    done = subprocess.run(
        command,
        input=None if how == "-c" else code + "\n\n",
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode != 0 or how == "repl"  # the REPL goes on after an error
    # the last line of the error, which the REPL's prompts follow
    last = next((s for s in done.stderr.splitlines() if s.startswith("TypeError: ")), "")
    assert last.startswith("TypeError: Tired."), done.stderr[-3000:]
    assert "put the class in a .py file or a notebook cell" in last
    assert "could not get source code" not in done.stderr


# --- many fields: a step passed more than 30 arrays ---------------------------------------
# CPython compiles a call of more than 30 arguments as f(*args), which numba can't inline;
# the loop passes the step every column, the neighbours' copies, the lists, the draws and
# run's arguments, so a class of more than about 29 arrays once failed to compile.

MANY = 60  # Many and ManyTree: steering, draws, neighbours, intent, kinds, memory
WIDE = 32  # Wide and WideTree: past the limit too, and a quicker compile


def many_source():
    """A module of classes of many fields: steps, a step writing into run's tuple, trees."""

    def fields(count):
        return "\n".join(f"    f{j}: float = {j / 10}" for j in range(count))

    def stir(count, pad):  # every field, so every column is passed
        return "\n".join(
            f"{pad}self.f{j} += dt * weights[{j}] + 0.01 * self.f{(j - 1) % count}"
            for j in range(count)
        )

    def bump(count):
        return "\n".join(f"        self.f{j} += dt" for j in range(count))

    def seen(count, pad):  # a neighbour's fields: as many copies passed
        return "\n".join(f"{pad}self.f{j} += 0.001 * other.f{j} * other.distance"
                         for j in range(count))  # fmt: skip

    return f"""
from kiln import agents


class Many(agents.Agent):
{fields(MANY)}
    intent = ("f1",)

    def step(self, dt, weights, table):
        sx, sy = agents.separate(self, 2.0)
        ax, ay = agents.align(self, 4.0)
        wx, wy = agents.wander(self, 0.5)
        self.vel[0] += (sx + ax + wx) * dt
        self.vel[1] += (sy + ay + wy) * dt
        self.f0 += self.normal(0.0, 0.1)
{stir(MANY, "        ")}
        for other in self.neighbours:
{seen(30, "            ")}
        if self.intent_age("f1") < 1.0:
            self.f2 = 0.0
        grid, scale = table
        self.f59 += grid[int(self.id) % len(grid)] * scale


class DebugMany(Many, debug=True):
    pass


class ManyDeposits(Many):
    def step(self, dt, weights, grids):
{stir(MANY, "        ")}
        grid = grids[0]
        c = int(self.id) % len(grid)
        grid[c] = grid[c] * 0.5 + self.f59


class DebugManyDeposits(ManyDeposits, debug=True):
    pass


class ManyTree(agents.Agent):
    kinds = ("a", "b")
{fields(MANY)}

    @agents.leaf
    def look(self, dt, weights):
{stir(MANY, "        ")}
        for other in self.neighbours:
{seen(30, "            ")}
        return agents.SUCCESS

    @agents.condition
    def hungry(self):
        return self.f3 < 3.0 + self.random()

    @agents.leaf
    def eat(self, dt):
        self.f3 += dt
        return agents.RUNNING if self.f4 < 4.5 else agents.SUCCESS

    @agents.leaf
    def roam(self, dt):
        wx, wy = agents.wander(self, 0.5)
        self.vel[0] += wx * dt
        self.vel[1] += wy * dt
        return agents.RUNNING

    tree = agents.Sequence(
        look,
        agents.Selector(agents.Sequence(agents.is_kind("a"), hungry, eat, memory=True), roam),
    )


class DebugManyTree(ManyTree, debug=True):
    pass


class Wide(agents.Agent):
{fields(WIDE)}

    def step(self, dt, weights):
{stir(WIDE, "        ")}
        for other in self.neighbours:
{seen(5, "            ")}


class DebugWide(Wide, debug=True):
    pass


class WideTree(agents.Agent):
{fields(WIDE)}

    @agents.leaf
    def look(self, dt, weights):
{stir(WIDE, "        ")}
        return agents.SUCCESS

    @agents.leaf
    def rest(self, dt):
        self.f0 -= dt
        return agents.RUNNING if self.f1 < 4.5 else agents.SUCCESS

    tree = agents.Sequence(look, rest, memory=True)


class DebugWideTree(WideTree, debug=True):
    pass


class WideStar(agents.Agent):
{fields(WIDE)}

    def step(self, dt, weights):
{stir(WIDE, "        ")}

        def add(a, b):
            return a + b

        t = (dt, 1.0)
        self.f0 += add(*t)


class Edge30(agents.Agent):  # the marks, 27 fields and dt: the loop's call has 30 arguments
{fields(27)}

    def step(self, dt):
{bump(27)}


class Edge31(agents.Agent):  # the marks, 28 fields and dt: 31, the first past the limit
{fields(28)}

    def step(self, dt):
{bump(28)}
"""


def load_many(path):
    """The many-fields module, written to ``path`` and loaded by path (its kernels uncached)."""
    path.write_text(many_source())
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def many(tmp_path_factory):
    return load_many(tmp_path_factory.mktemp("many fields") / "many_fields.py")


def many_start(kind, n=400, seed=7):
    rng = np.random.default_rng(seed)
    pos, vel = rng.uniform(0, 40, (n, 2)), rng.normal(0, 3, (n, 2))
    values = {f: rng.uniform(0, 5, n) for f in many_fields(kind)}
    pop = kind.population(n, pos=pos, vel=vel, **values)
    if len(pop.kinds) > 1:
        pop.kind[:] = rng.integers(0, len(pop.kinds), n)
    return pop


def many_args(kind):
    weights = np.linspace(0.5, 1.5, MANY)
    return (0.1, weights, (np.arange(5.0), 0.25)) if kind == "Many" else (0.1, weights)


def many_fields(kind):
    return [f for f in kind._fields if f.startswith("f")]


def many_difference(kind, a, b):
    names = ["pos", "vel", *many_fields(kind)]
    return max(float(np.abs(getattr(a, f) - getattr(b, f)).max()) for f in names)


def ran_in_parallel(kernel):
    signature = kernel.signatures[0]
    return kernel.overloads[signature].metadata["parfor_diagnostics"].count_parfors() == 1


@pytest.mark.parametrize(
    "kind",
    [
        "Wide",
        "WideTree",
        pytest.param("Many", marks=pytest.mark.slow),  # steering, draws: 17 s to compile
        pytest.param("ManyTree", marks=pytest.mark.slow),
    ],
)
def test_many_fields_run_on_one_core_and_all_cores_and_match_debug(monkeypatch, many, kind):
    compiled, debug = getattr(many, kind), getattr(many, f"Debug{kind}")
    args = many_args(kind)
    pops, statuses = {}, {}
    for mode, cores_from in (("one", 10**12), ("all", 1), ("debug", 10**12)):
        monkeypatch.setattr(agent_module, "_CORES_FROM", cores_from)
        which = debug if mode == "debug" else compiled
        pops[mode], statuses[mode] = many_start(which), []
        rng = np.random.default_rng(11)
        for _ in range(3):
            pops[mode].sense(4.0)
            statuses[mode].append(which.run(pops[mode], *args, rng=rng))
    step = compiled._step
    assert len(step.passed) > {"Wide": 40, "WideTree": 33}.get(kind, 80)  # the limit was 29
    assert ran_in_parallel(step.kernel_cores) and not step.writes
    assert many_difference(compiled, pops["one"], pops["all"]) == 0.0
    assert many_difference(compiled, pops["one"], pops["debug"]) <= 1e-12
    if step.parts:
        for one, every, plain in zip(*statuses.values(), strict=True):
            assert np.array_equal(one, every) and np.array_equal(one, plain)
        assert set(np.unique(statuses["one"][-1])) == {1, 2}  # some succeed, some run
        state = getattr(pops["one"], step.state)
        assert np.array_equal(state, getattr(pops["all"], step.state))
        assert np.array_equal(state, getattr(pops["debug"], debug._step.state))
        assert state.any()  # a memory Sequence is running
    assert args[1].flags.writeable  # read-only to the agents, not to the sketch


def test_many_fields_writing_into_runs_tuple_go_to_one_core_in_agent_order(
    monkeypatch, all_cores, many
):
    monkeypatch.setattr(_compile, "CACHE", False)  # found by compiling, not from a flag
    grids = {}
    for kind in (many.ManyDeposits, many.DebugManyDeposits):
        grids[kind] = np.zeros(7)
        kind.run(many_start(kind), 0.1, np.linspace(0.5, 1.5, MANY), (grids[kind], np.zeros(1)))
    step = many.ManyDeposits._step
    assert len(step.passed) > 60 and step.writes and step.kernel_cores is None
    assert grids[many.ManyDeposits].any()
    assert np.allclose(grids[many.ManyDeposits], grids[many.DebugManyDeposits], rtol=1e-12)


@pytest.mark.parametrize("cores", [False, True])
def test_many_fields_index_out_of_range_is_said_on_its_line(monkeypatch, many, cores):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    pop = many_start(many.Wide)
    pop.sense(4.0)
    # The step reads weights[0] to weights[31]: it fails on its first line, before it
    # stores, so the failing agent replays as it started. (Failing on weights[1], after
    # self.f0 stored, its replay would read f0 as the run left it: no line.)
    short = np.ones(0)
    match = r"line \d+: `self.f0 \+= dt \* weights\[0\].*out of range"
    with pytest.raises(IndexError, match=match):
        many.Wide.run(pop, 0.1, short)


def test_a_call_numba_can_not_inline_is_said_on_the_class_line(monkeypatch, tmp_path):
    # The plain call, which CPython makes f(*args): what every class of more than 29 arrays
    # met before, and what numba would meet if it refused the call again. Only a step whose
    # lines the loop can't run itself is called (_compile.spliceable).
    monkeypatch.setattr(_compile, "call", lambda f, args, last: f"{f}({', '.join(args)})")
    monkeypatch.setattr(_compile, "spliceable", lambda step: False)
    module = load_many(tmp_path / "many_refused.py")
    pop = many_start(module.Wide)
    pop.sense(4.0)
    match = (
        r"Wide\.step \(.*\), line \d+: numba can't compile the call that passes the step its 43 "
        r"arrays and values \(.*\*args.*\), a limit of numba's rather than a mistake in the "
        r"class; split the fields between two classes, or pass run's arrays as one tuple, as "
        r"Wide\.run\(pop, \(a, b, c\)\), and unpack it in the step, as a, b, c = arrays \(a tuple "
        r"holding tuples, such as points, runs on one core\)$"
    )
    with pytest.raises(TypeError, match=match):
        module.Wide.run(pop, 0.1, np.ones(WIDE))


@pytest.mark.parametrize("cores", [False, True])
def test_a_spliced_steps_loop_makes_no_call_numba_must_inline(monkeypatch, tmp_path, cores):
    # The loop runs the step's lines itself, so a plain call of 30 arguments or more
    # (f(*args)) would meet no limit there.
    monkeypatch.setattr(_compile, "call", lambda f, args, last: f"{f}({', '.join(args)})")
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    module = load_many(tmp_path / f"many_plain_{cores}.py")
    pop = many_start(module.Wide)
    pop.sense(4.0)
    module.Wide.run(pop, 0.1, np.ones(WIDE))
    step = module.Wide._step
    assert len(step.passed) > 30 and _compile.spliceable(step)
    assert (step.kernel_cores is not None) == cores


@pytest.mark.slow  # steering, draws, neighbours and 60 fields, compiled twice per case
@pytest.mark.parametrize("cores", [False, True], ids=["one core", "all cores"])
def test_a_spliced_step_gives_the_called_steps_numbers_bit_for_bit(monkeypatch, tmp_path, cores):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    spliced, called = (load_many(tmp_path / f"many_{name}.py") for name in ("spliced", "called"))
    pops = []
    for module in (spliced, called):
        if module is called:  # the loop calls the step, as before it could run its lines
            monkeypatch.setattr(_compile, "spliceable", lambda step: False)
        pop = many_start(module.Many, n=6_000)
        for k in range(3):
            pop.sense(4.0)
            module.Many.run(pop, *many_args("Many"), rng=np.random.default_rng(k))
        pops.append(pop)
        assert (module.Many._step.kernel_cores is not None) == cores
    assert _rewrite.ONE not in spliced.Many._step.kernel.py_func.__code__.co_names
    assert _rewrite.ONE in called.Many._step.kernel.py_func.__code__.co_names
    for field in ("pos", "vel", *many_fields(spliced.Many)):
        assert np.array_equal(getattr(pops[0], field), getattr(pops[1], field)), field


@pytest.mark.parametrize("cores", [False, True])
def test_a_tree_call_numba_can_not_inline_names_that_calls_count(monkeypatch, tmp_path, cores):
    # The tick's call of its widest leaf, made with the class (_rewrite), in the loop's lines
    monkeypatch.setattr(_rewrite, "call", lambda f, args, last: f"{f}({', '.join(args)})")
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    module = load_many(tmp_path / f"tree_refused_{cores}.py")
    pop = many_start(module.WideTree)
    match = (
        r"WideTree\.tree \(.*\), line \d+: numba can't compile the call that passes "
        r"WideTree\.look its 35 arrays and values.*unpack it in the leaves"
    )
    with pytest.raises(TypeError, match=match):
        module.WideTree.run(pop, 0.1, np.ones(WIDE))


@pytest.mark.parametrize("cores", [False, True])
def test_a_trees_loop_makes_no_call_numba_must_inline(monkeypatch, tmp_path, cores):
    # The loop runs the tick's lines itself, so it makes no call of its own that numba
    # inlines: a plain call of 30 arguments or more (f(*args)) would meet no limit there.
    monkeypatch.setattr(_compile, "call", lambda f, args, last: f"{f}({', '.join(args)})")
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    module = load_many(tmp_path / f"tree_plain_{cores}.py")
    pop = many_start(module.WideTree)
    status = module.WideTree.run(pop, 0.1, np.ones(WIDE))
    assert len(module.WideTree._step.passed) > 30 and len(status) == len(pop)
    assert (module.WideTree._step.kernel_cores is not None) == cores


@numba.njit(inline="always")
def bump_pair(a, b):
    return a + b


class StarClosure(agents.Agent):
    energy: float = 1.0

    def step(self, dt):
        def add(a, b):
            return a + b

        t = (dt, 1.0)
        self.energy += add(*t)


class StarInline(agents.Agent):
    energy: float = 1.0

    def step(self, dt):
        t = (dt, 1.0)
        self.energy += bump_pair(*t)


@pytest.mark.parametrize(
    "kind, code",
    [("StarClosure", "self.energy += add(*t)"), ("StarInline", "self.energy += bump_pair(*t)")],
)
def test_a_star_call_the_user_wrote_is_said_on_its_own_line(kind, code):
    cls = globals()[kind]
    line = cls._step.first + next(
        k for k, text in enumerate(cls._step.source) if text.strip() == code
    )
    match = (
        rf"{kind}\.step \(.*\), line {line}: numba can't compile `{re.escape(code)}`: "
        r"Calling a closure with \*args is unsupported\. Run the class with debug=True"
    )
    with pytest.raises(TypeError, match=match):
        cls.run(cls.population(4), 0.1)


def colour(text):
    """``text`` as numba colours it when colorama is installed: bold, and yellow lines."""
    return "\n".join(f"\x1b[1m\x1b[33m{line}\x1b[0m\x1b[K" for line in text.splitlines())


def test_numbas_colour_codes_never_reach_kilns_message():
    from numba.core.errors import TypingError

    from kiln.agents import _checks

    with pytest.raises(TypeError) as plain:  # numba's own text, coloured or not here
        StarInline.run(StarInline.population(4), 0.1)
    text = _checks.text_of(plain.value.__cause__)
    assert "\x1b" not in text and "Calling a closure with *args" in text
    coloured = TypingError(colour(text))
    assert "\x1b[" in str(coloured)  # numba's error keeps the codes it was given
    said = _checks.compile_error(StarInline, StarInline._step, coloured)
    assert said == str(plain.value) and "\x1b" not in said
    assert _checks.text_of(ValueError("\x1b[1;31mred\x1b[0m \x1b[2Kline")) == "red line"


def test_a_star_call_in_a_class_past_the_limit_is_still_said_on_its_own_line(many):
    pop = many_start(many.WideStar)
    pop.sense(4.0)
    with pytest.raises(TypeError, match=r"line \d+: numba can't compile `self\.f0 \+= add\(\*t\)`"):
        many.WideStar.run(pop, 0.1, np.ones(WIDE))
    assert len(many.WideStar._step.passed) + 1 > _rewrite.MOST


@pytest.mark.parametrize("kind, arguments", [("Edge30", 30), ("Edge31", 31)])
def test_many_fields_at_the_limit_and_one_past_it(many, kind, arguments):
    cls = getattr(many, kind)
    pop = cls.population(5)
    cls.run(pop, 0.5)
    step = cls._step
    assert len(step.passed) + 1 == arguments
    call = _compile.loop_source(step, "loop").splitlines()[-2]  # before the agent's mark
    assert ("dt=_kiln_arg_0" in call) == (arguments > _rewrite.MOST)
    assert all(np.array_equal(getattr(pop, f), np.full(5, 0.5 + int(f[1:]) / 10))
               for f in many_fields(cls))  # fmt: skip


WIDE_MAIN = """
from kiln import agents


class Wide(agents.Agent):
{fields}

    def step(self, dt):
{body}


if __name__ == "__main__":
    pop = Wide.population(2)
    Wide.run(pop, 1.0)
    print(sum(Wide._step.kernel.stats.cache_hits.values()), Wide._step.cached, pop.f30[0])
"""


def test_many_fields_load_from_the_cache_when_warm(tmp_path):
    fields = "\n".join(f"    f{j}: float = 0.0" for j in range(31))
    body = "\n".join(f"        self.f{j} += dt" for j in range(31))
    write(tmp_path / "wide_main.py", WIDE_MAIN.format(fields=fields, body=body))
    runs = [child(tmp_path / "wide_main.py", tmp_path / "cache", tmp_path) for _ in range(2)]
    assert runs == [["0", "True", "1.0"], ["1", "True", "1.0"]]  # cold, then a hit


RANDOM_SKETCH = """
import random
from kiln import agents


class Plain(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        self.x += dt


class Steers(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        sx, sy = agents.separate(self, 2.0)
        wx, wy = agents.wander(self, 0.5)
        self.vel[0] += (sx + wx) * dt
        self.vel[1] += (sy + wy) * dt
        self.x += self.normal(0.0, 1.0)


class Treed(agents.Agent):
    kinds = ("a", "b")
    x: float = 0.0

    @agents.condition
    def lucky(self):
        return self.random() < 0.5

    @agents.leaf
    def grow(self, dt):
        self.x += dt
        return agents.RUNNING if self.x < 1.0 else agents.SUCCESS

    @agents.leaf
    def idle(self, dt):
        return agents.RUNNING

    tree = agents.Selector(agents.Sequence(agents.is_kind("a"), lucky, grow, memory=True), idle)


class Oops(agents.Agent):
    def step(self, dt):
        x = dt * 2.0
        self.pos[2] = x  # its replay, which beartype may draw in: put back as it was
"""


@pytest.mark.skipif(not TYPECHECKED, reason="beartype draws only under KILN_TYPECHECK=1")
@pytest.mark.parametrize("cores", [False, True])
def test_run_leaves_pythons_random_alone_under_beartype(monkeypatch, tmp_path, cores):
    """``run`` leaves the sketch's ``random`` stream as it found it, compiling or not.

    beartype checks a ``list[X]`` or ``tuple[X, ...]`` hint on one item it picks with
    Python's ``random``, so a hint like that on ``run``'s path would move the sketch's
    stream under ``KILN_TYPECHECK=1``. Defining a class and ``population()`` may draw (the
    rewrite's and ``Population``'s hints do); only ``run`` is held to none.
    """
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    path = tmp_path / "random_sketch.py"
    path.write_text(RANDOM_SKETCH)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # may draw
    rng = np.random.default_rng(3)
    for name in ("Plain", "Steers", "Treed", "Oops"):
        kind = getattr(module, name)
        pop = kind.population(40, pos=np.random.default_rng(1).uniform(0, 10, (40, 2)))
        pop.sense(3.0)
        random.seed(5)
        before = random.getstate()
        for _ in range(2):  # compiling, then compiled
            if name == "Oops":
                with pytest.raises(IndexError):
                    kind.run(pop, 0.1, rng=rng)
            else:
                kind.run(pop, 0.1, rng=rng)
            assert random.getstate() == before, name


# An array passed to run() reaches a compiled step read-only. Changing all of it in place
# (arr += 1.0) made numba crash inside itself; it is said on the line, with what to write.
class AddsToARow(agents.Agent):
    x: float = 0.0

    def step(self, grid):
        row = grid[0]
        row += 1.0  # here
        self.x += row[0]


class AddsToOneOfATuple(agents.Agent):
    x: float = 0.0

    def step(self, grids):
        a, b = grids
        a *= 2.0  # here
        self.x += a[0] + b[0]


@pytest.mark.parametrize("cores", [False, True], ids=["one core", "all cores"])
@pytest.mark.parametrize(
    ("kind", "arg", "says"),
    [
        (AddsToARow, np.zeros((2, 3)), r"`row \+= 1.0[^`]*` changes all of row in place.* write "
         r"row\[:\] = row \+ 1.0 to change all of it, or row\[i\] \+= 1.0 for one element"),
        (AddsToOneOfATuple, (np.ones(3), np.ones(3)),
         r"`a \*= 2.0[^`]*` changes all of a in place.*a\[:\] = a \* 2.0"),
    ],
    ids=["a row", "one of a tuple"],
)  # fmt: skip
def test_an_array_passed_to_run_changed_in_place_is_said_on_its_line(
    monkeypatch, kind, arg, says, cores
):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    kind = type(kind.__name__, (kind,), {})
    line = marked(kind._step)
    with pytest.raises(TypeError, match=rf"{kind.__name__}.step .*line {line}: {says}"):
        kind.run(kind.population(6_000), arg)


class WritesAllOfARow(agents.Agent):  # what the message says to write: it runs, on one core
    x: float = 0.0

    def step(self, grid):
        row = grid[0]
        row[:] = row + 1.0
        self.x += row[0]


def test_an_array_passed_to_run_written_whole_runs_on_one_core(monkeypatch):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1)
    debug = type("WritesAllOfARow", (WritesAllOfARow,), {}, debug=True)
    grids = [np.zeros((2, 3)), np.zeros((2, 3))]
    pops = [WritesAllOfARow.population(6_000), debug.population(6_000)]
    WritesAllOfARow.run(pops[0], grids[0])
    debug.run(pops[1], grids[1])
    assert np.array_equal(pops[0].x, pops[1].x) and np.array_equal(grids[0], grids[1])
    assert grids[0][0, 0] == 6_000 and WritesAllOfARow._step.writes


# numba runs a prange loop on all cores only if it has one way out: a raise or an assert
# inlined into it is another, so the loop ran on one core, about six times slower. The
# all-cores loop calls such a step instead.
class Asserts(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        assert dt > 0
        self.x += dt * self.id


class Raises(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        if dt < 0:
            raise ValueError("dt is below 0")
        self.x += dt * self.id


@pytest.mark.parametrize("kind", [Asserts, Raises], ids=lambda k: k.__name__)
def test_a_step_that_asserts_or_raises_runs_on_all_cores(monkeypatch, kind):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1)
    monkeypatch.setattr(_compile, "CACHE", False)  # compiled here, where numba would warn
    compiled = type(kind.__name__, (kind,), {})
    debug = type(kind.__name__, (kind,), {}, debug=True)
    pops = [compiled.population(6_000), debug.population(6_000)]
    with warnings.catch_warnings():
        warnings.simplefilter("error", NumbaPerformanceWarning)
        compiled.run(pops[0], 0.5)
    debug.run(pops[1], 0.5)
    assert np.array_equal(pops[0].x, pops[1].x)
    kernel = compiled._step.kernel_cores
    assert kernel is not None and _rewrite.ONE in kernel.py_func.__code__.co_names
    assert kernel.py_func.__globals__[_rewrite.ONE].targetoptions["inline"] == "never"


class FailsAnAssert(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        assert self.id != 7  # here
        self.x += dt


class FailsAnAssertSaying(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        assert self.id != 7, "agent 7 is out"  # here
        self.x += dt


class RaisesItsOwn(agents.Agent):
    x: float = 0.0

    def step(self, dt):
        if self.id == 7:
            raise RuntimeError("agent 7 is out")  # here
        self.x += dt


@pytest.mark.parametrize("cores", [False, True], ids=["one core", "all cores"])
@pytest.mark.parametrize(
    ("kind", "error", "says"),
    [
        (FailsAnAssert, AssertionError, "the assert failed"),
        (FailsAnAssertSaying, AssertionError, "agent 7 is out"),
        (RaisesItsOwn, RuntimeError, "agent 7 is out"),
    ],
    ids=["an assert", "an assert's message", "a raise"],
)
def test_a_steps_own_raise_or_assert_is_said_on_its_line(monkeypatch, kind, error, says, cores):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    kind = type(kind.__name__, (kind,), {})
    line = marked(kind._step)
    with pytest.raises(error, match=rf"{kind.__name__}.step .*line {line}: `[^`]+`: {says}$"):
        kind.run(kind.population(6_000), 0.5)


@numba.njit
def bump(a):
    a += 1.0  # an @njit helper's own line: not the step's
    return a[0]


class AddsThroughAHelper(agents.Agent):
    x: float = 0.0

    def step(self, arr):
        self.x += bump(arr)


def test_an_array_changed_in_place_in_a_helper_is_not_said_on_the_steps_line(one_core):
    # numba's own error, rather than one naming self.x += bump(arr) as the change
    with pytest.raises(AttributeError):
        AddsThroughAHelper.run(AddsThroughAHelper.population(10), np.zeros(3))


class TwoAsserts(agents.Agent):  # the compiled step stops at agent 7's second assert
    x: float = 3.5

    def step(self, dt):
        self.x += 1.0
        assert self.x < 5.0
        assert self.id != 7


class TwoRaises(agents.Agent):
    x: float = 3.5

    def step(self, dt):
        self.x += 1.0
        if self.x >= 5.0:
            raise ValueError("bad")
        if self.id == 7:
            raise ValueError("bad")


@pytest.mark.parametrize("cores", [False, True], ids=["one core", "all cores"])
@pytest.mark.parametrize(
    ("kind", "error", "says"),
    [(TwoAsserts, AssertionError, "the assert failed"), (TwoRaises, ValueError, "bad")],
    ids=["two asserts", "two raises"],
)
def test_two_lines_that_raise_the_same_error_name_none(monkeypatch, kind, error, says, cores):
    # Run again from where the compiled step left the agents, the first assert would fail
    # for agent 0: of two lines that may have raised it, none is guessed. On all cores the
    # run said nothing, and agent 7's replay, from the x its run wrote, is no witness of
    # its kind either.
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    kind = type(kind.__name__, (kind,), {})
    n = 6_000 if cores else 64
    error, says = (RuntimeError, "an agent's step stopped") if cores else (error, says)
    with pytest.raises(error, match=rf"{kind.__name__}.step \([^)]*\): {says}; run the class"):
        kind.run(kind.population(n), 0.5)


class Drifter(agents.Agent):
    dx: float = 0.0
    dy: float = 0.0

    def step(self, water, dt):
        self.dx, self.dy = agents.drift(self, water)
        self.pos[0] += (self.vel[0] + self.dx) * dt
        self.pos[1] += (self.vel[1] + self.dy) * dt


@pytest.mark.parametrize("mode", ["one core", "all cores", "debug"])
@pytest.mark.parametrize("edge", ["closed", "wrap"])
def test_drift_in_a_step_is_the_flow_where_the_agent_is(monkeypatch, mode, edge):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if mode == "all cores" else 10**12)
    kind = Drifter if mode != "debug" else type("Drifter", (Drifter,), {}, debug=True)
    rng = np.random.default_rng(15)
    water = agents.FlowField((40, 25), (1280.0, 800.0), edge=edge)
    water.current(speed=20.0)
    water.stir(rng.uniform(0, [1280, 800], (50, 2)), rng.normal(0, 30, (50, 2)))
    pos = rng.uniform(-50, [1330, 850], (2000, 2))  # some outside: wrapped or clamped
    vel = rng.normal(0, 10, (2000, 2))
    pop = kind.population(2000, pos=pos, vel=vel)
    kind.run(pop, water, 0.1)
    drift = water.sample(pos)
    np.testing.assert_allclose(np.column_stack([pop.dx, pop.dy]), drift, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pop.pos, pos + (vel + drift) * 0.1, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(agents.drift(pop, water), water.sample(pop.pos))
