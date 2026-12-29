"""agents.Agent, run: errors said on their line, reads numba hoists, a step passed more than 30
arrays, the writes into arrays handed to ``run``, and what the compiled step may raise.

One core, all cores and ``debug=True`` give the same numbers and the same message.
"""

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
from _class_helpers import Loops, marked
from conftest import TYPECHECKED
from numba.core.errors import NumbaPerformanceWarning

from kiln import agents
from kiln.agents import _checks, _compile, _rewrite
from kiln.agents import agent as agent_module
from kiln.agents import senses as agent_senses

pytest_plugins = ["_class_helpers"]  # the one_core and all_cores fixtures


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
MANY = 6_000  # all cores, where a test sets the threshold to 5,000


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


# What math.sqrt of a negative number says up to Python 3.13, and since 3.14.
_NO_ROOT = r"(math domain error|expected a nonnegative input, got -[\d.]+)"


@pytest.mark.parametrize(
    "call, value",
    [(math.sqrt, -1.0), (math.log, 0.0), (math.log1p, -2.0), (math.sin, math.inf)]
    + [(math.acos, 2.0), (math.atanh, 1.0), (math.acosh, 0.0), (math.gamma, -1.0), (int, math.nan)],
)
def test_what_only_python_raises_is_known_in_every_pythons_words(call, value):
    with pytest.raises(ValueError) as got:
        call(value)
    assert _checks.python_only(got.value), got.value


def test_a_steps_own_value_error_is_not_python_only():
    assert not _checks.python_only(ValueError("expected a positive speed"))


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
        (DividesThenOverreaches, 2, r"`q = 1.0 / d`: ZeroDivisionError: (float )?division by zero"),
        (RootsThenOverreaches, 1, rf"`v = math.sqrt\(self.x\) .*`: ValueError: {_NO_ROOT}"),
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
        assert re.search(f"{_NO_ROOT} as plain Python", said)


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


@pytest.mark.parametrize("n", [4_999, 5_001])
def test_dividing_by_zero_gives_numpys_values_on_either_side_of_all_cores(monkeypatch, n):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 5_000)
    kind = divider()
    pop = kind.population(n)
    kind.run(pop, 7)  # no ZeroDivisionError
    assert (kind._step.kernel_cores is not None) == (n >= 5_000)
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
    monkeypatch.setattr(agent_module, "_CORES_FROM", 5_000)
    kind = divider()  # fresh: its first run builds the one-core kernel, then all cores
    kind.run(kind.population(5_000), 7)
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


class ReadsAhead(agents.Agent):
    x: float = 0.0

    def step(self, xs, n):
        self.x = xs[(self.id + 1) % n] + 1000.0


class ReadsAheadInATuple(agents.Agent):
    x: float = 0.0

    def step(self, pair):
        self.x = pair[0][(self.id + 1) % pair[1]] + 1000.0


@pytest.mark.parametrize("cls", [ReadsAhead, ReadsAheadInATuple])
def test_an_argument_alias_of_a_written_field_reads_it_as_the_run_found_it(cls, monkeypatch):
    # pop.x passed to run while the step writes x: each agent reads its neighbour's x as
    # the run found it, as through other.x, so one core and all cores agree row for row.
    n = 200_000
    found = (np.arange(n) + 1) % n + 1000.0

    def once(cores_from):
        monkeypatch.setattr(agent_module, "_CORES_FROM", cores_from)
        pop = cls.population(n)
        pop.x[:] = np.arange(n, dtype=float)
        cls.run(pop, *((pop.x, n) if cls is ReadsAhead else ((pop.x, n),)))
        return pop.x.copy()

    one, many = once(10**12), once(5_000)
    # Today one row reads a written value on one core, and about a dozen rows differ on
    # all cores, at the edges of the threads' chunks.
    assert (int((one != found).sum()), int((many != one).sum())) == (0, 0)


class LightStep(agents.Agent):
    def step(self, dt):
        self.pos[0] += self.vel[0] * dt


class HeavyStep(agents.Agent):
    acc: float = 0.0

    def step(self, dt):
        total = 0.0
        for k in range(200):
            total += math.sin(self.pos[0] * 0.001 * k + self.acc)
        self.acc += total * 1e-6 * dt


@pytest.mark.parametrize("cls, n, on_cores", [(LightStep, 20_000, False), (HeavyStep, 2_000, True)])
def test_a_step_moves_to_all_cores_by_what_a_run_costs_not_by_how_many_agents(
    monkeypatch, cls, n, on_cores
):
    monkeypatch.setattr(agent_module, "_CORES_FROM", None)
    pop = cls.population(n)
    for _ in range(5):  # the first run compiles; the next three are timed, the fifth uses them
        cls.run(pop, 0.01)
    step = cls._step
    assert (step.on_cores, step.kernel_cores is not None) == (on_cores, on_cores)
    cls.run(pop, 0.01)
    assert step.on_cores == on_cores  # it never moves back


def test_a_step_on_all_cores_runs_a_small_population_on_one(monkeypatch):
    # A step that moved with 2,000 agents must not take 100 to all cores: its draws (np.random)
    # would then change with the machine's load, where a small population is not timed at all.
    entered = []

    class Counting:
        def __enter__(self):
            entered.append(1)

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(agent_module, "_CORES_FROM", None)
    monkeypatch.setattr(agent_module, "_ALL_CORES", Counting())
    step = HeavyStep._step
    for field, made in (("cost", 1e-6), ("timed", 3), ("on_cores", True), ("warm", True)):
        monkeypatch.setattr(step, field, made)
    HeavyStep.run(HeavyStep.population(2_000), 0.01)
    assert len(entered) == 1  # 2,000 agents at 1 us each: all cores
    HeavyStep.run(HeavyStep.population(100), 0.01)
    assert len(entered) == 1  # 100 agents: 0.1 ms, one core


class FakeClock:
    """``time`` for ``agent_module``, where the Nth run takes ``took[N]`` seconds."""

    def __init__(self, took):
        self.took, self.now, self.reads = iter(took), 0.0, 0

    def perf_counter(self):
        self.reads += 1
        if self.reads % 2 == 0:  # the end of a run's timing: that run's duration has passed
            self.now += next(self.took)
        return self.now


@pytest.mark.parametrize(
    "took, on_cores_after",
    [
        # run 1 compiles; the first timed run is slow, the steady ones are under the line
        ([5e-3, 600e-6, 100e-6, 100e-6, 100e-6], [False, False, False, False, False]),
        # every timed run is over the line: it moves once three have been timed
        ([5e-3, 600e-6, 600e-6, 600e-6, 600e-6], [False, False, False, True, True]),
    ],
)
def test_a_step_moves_to_all_cores_by_its_lowest_of_three_timed_runs(
    monkeypatch, took, on_cores_after
):
    monkeypatch.setattr(agent_module, "_CORES_FROM", None)
    monkeypatch.setattr(agent_module, "time", FakeClock(took))
    step = LightStep._step
    # as made; monkeypatch puts the step back as it was for the tests after this one
    for field, made in (("cost", None), ("timed", 0), ("on_cores", False), ("warm", False)):
        monkeypatch.setattr(step, field, made)
    pop = LightStep.population(2_000)
    seen = []
    for _ in took[:5]:
        LightStep.run(pop, 0.01)
        seen.append(step.on_cores)
    assert seen == on_cores_after
