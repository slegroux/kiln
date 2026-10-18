"""An agent class's behaviour tree: leaves written for one agent, ticked compiled.

The reference is py_trees 2.x, on random trees (``test_agents_tree.random_spec``):
every agent's root status, every node's status for the tree view, and every leaf call and
halt in order, tick for tick. Each random tree is written out as a class in a module of
its own, whose leaves replay a script and fold what happens to the agent into a field
(``trace``), so compiled code reports it as plain Python does. The 500 trees run in debug
mode, which runs the same rewritten leaves and tick as plain Python; a sample of them is
compiled, on one core and on all cores.
"""

import functools
import importlib.util
import inspect
import math
import os
import re
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest
from conftest import raises_bad_type
from numba.core.errors import NumbaPerformanceWarning
from test_agents_tree import (
    TICKS,
    node_counts,
    random_scripts,
    random_spec,
    reference,
)

import kiln
from kiln import agents
from kiln.agents import _compile, overlay
from kiln.agents import agent as agent_module
from kiln.testing import drain_calls, render_frames

M, P = 1_000_003, 2_147_483_647  # a trace folds codes as trace * M + code, mod P
F, S, R = agents.FAILURE, agents.SUCCESS, agents.RUNNING
COMPILED = 20  # random trees compiled, of the 500 run in debug mode
LEAVES = 8  # the most leaves a compiled random tree has


def code(event, no):
    """A leaf's call or halt as a number: 2 * leaf + 1 for a call, + 2 for a halt."""
    return 2 * no + (1 if event == "call" else 2)


def fold(events):
    trace = 0
    for event, no in events:
        trace = (trace * M + code(event, no)) % P
    return trace


def spec_source(spec):
    """The tree of ``spec`` as a class attribute's expression, and its leaves (no, condition)."""
    leaves = {}

    def walk(node):
        if node[0] == "leaf":
            leaves[node[1]] = node[2]
            return f"leaf_{node[1]}"
        kids = "".join(f"{walk(child)}, " for child in node[2])
        composite = "agents.Sequence" if node[0] == "seq" else "agents.Selector"
        return f"{composite}({kids}memory={node[1]})"

    return walk(spec), leaves


def class_source(spec, debug, name="Scripted"):
    """A module with ``spec`` as an agent class whose leaves replay ``script[leaf, t, uid]``."""
    tree, leaves = spec_source(spec)
    lines = [
        "from kiln import agents",
        f"M, P = {M}, {P}",
        f"class {name}(agents.Agent, debug={debug}):",
        "    uid: int = 0",
        "    trace: int = 0",
    ]
    for no, condition in sorted(leaves.items()):
        call = f"        self.trace = (self.trace * M + {code('call', no)}) % P"
        if condition:
            lines += [
                "    @agents.condition",
                f"    def leaf_{no}(self, t, script):",
                call,
                f"        return script[{no}, t, self.uid] == 1",
            ]
            continue
        lines += [
            f"    def halt_{no}(self, t, script):",
            f"        self.trace = (self.trace * M + {code('halt', no)}) % P",
            f"    @agents.leaf(halt=halt_{no})",
            f"    def leaf_{no}(self, t, script):",
            call,
            f"        s = script[{no}, t, self.uid]",
            "        if s == 1:",
            "            return agents.SUCCESS",
            "        if s == 2:",
            "            return agents.RUNNING",
            "        return agents.FAILURE",
        ]
    lines.append(f"    tree = {tree}")
    return "\n".join(lines) + "\n"


def load(path, text, name="Scripted"):
    """The class in a module written to ``path``, loaded by path (so its kernel isn't cached)."""
    path.write_text(text)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


def scripted(tmp_path, spec, debug, tag="tree"):
    return load(
        tmp_path / f"{tag}_{'debug' if debug else 'compiled'}.py", class_source(spec, debug)
    )


def tick(kind, pop, t, script):
    """One tick: the root statuses and each agent's folded trace."""
    pop.trace[:] = 0
    out = kind.run(pop, t, script)
    return out.copy(), pop.trace.copy()


def expected_traces(log, uids, ticks):
    """The traces py_trees' log gives, (ticks, agents), as ``tick`` folds them."""
    events = {}
    for t, a, event, no in log:
        events.setdefault((t, a), []).append((event, no))
    return np.array([[fold(events.get((t, int(a)), [])) for a in uids] for t in ticks])


def run_ticks(kind, pop, script, ticks):
    statuses, traces = [], []
    for t in ticks:
        out, trace = tick(kind, pop, t, script)
        statuses.append(out)
        traces.append(trace)
    return np.array(statuses), np.array(traces)


def random_case(seed, n=12):
    rng = np.random.default_rng(seed)
    conditions = []
    spec = random_spec(rng, conditions)
    return spec, random_scripts(rng, conditions, n)


@pytest.fixture
def one_core(monkeypatch):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 10**12)


# --- py_trees on 500 random trees ---------------------------------------------------------


def check_random_trees_in_debug_mode(tmp_path, trees):
    n = 12
    halted = preempting = 0
    for seed in range(trees):
        spec, script = random_case(seed, n)
        kind = scripted(tmp_path, spec, debug=True, tag=f"seed{seed}")
        pop = kind.population(n, uid=np.arange(n))
        statuses, traces = run_ticks(kind, pop, script, range(TICKS))
        expected, log = reference(spec, script, range(n))
        np.testing.assert_array_equal(statuses, expected, err_msg=f"seed {seed}: {spec}")
        want = expected_traces(log, range(n), range(TICKS))
        np.testing.assert_array_equal(traces, want, err_msg=f"seed {seed}: {spec}")
        halts = sum(e[2] == "halt" for e in log)
        halted += halts
        preempting += halts > 0
    # Preemption is common, not occasional. The seeds are fixed, so these counts are
    # deterministic: they pass for the first 20 and for all 500, and a different seed set
    # may need new floors.
    assert preempting > trees / 5 and halted > trees * 2


def test_random_trees_match_py_trees_in_debug_mode(tmp_path, one_core):
    check_random_trees_in_debug_mode(tmp_path, 20)


@pytest.mark.slow  # 500 classes compiled in debug mode
def test_500_random_trees_match_py_trees_in_debug_mode(tmp_path, one_core):
    check_random_trees_in_debug_mode(tmp_path, 500)


@functools.cache  # read by two parametrizations at collection
def compiled_seeds():
    """The random trees compiled: the first COMPILED with a halt in py_trees and at most
    LEAVES leaves (a tree of 20 leaves and their halt hooks compiles in seconds)."""
    seeds = []
    for seed in range(500):
        spec, script = random_case(seed)
        _, log = reference(spec, script, range(12))
        if any(e[2] == "halt" for e in log) and spec_source(spec)[0].count("leaf_") <= LEAVES:
            seeds.append(seed)
        if len(seeds) == COMPILED:
            return seeds
    return seeds


# Each compiles twice (one core, all cores). The first three are in the fast tier, the rest slow;
# they also check the overlay's counts against py_trees' nodes, on the same compiled class.
@pytest.mark.parametrize(
    "seed",
    [
        pytest.param(s, marks=[] if i < 3 else pytest.mark.slow)
        for i, s in enumerate(compiled_seeds())
    ],
)
def test_random_trees_match_py_trees_compiled(tmp_path, monkeypatch, seed):
    n = 12
    spec, script = random_case(seed, n)
    kind = scripted(tmp_path, spec, debug=False)
    expected, log = reference(spec, script, range(n))
    want = expected_traces(log, range(n), range(TICKS))
    counts = py_counts(spec, script, range(n)) if seed in compiled_seeds()[:3] else None
    for cores in (False, True):  # one core, then all cores: the same kernel's two loops
        monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
        pop = kind.population(n, uid=np.arange(n))
        view = kind.tree_view(pop)
        statuses, traces = [], []
        for t in range(TICKS):
            out, trace = tick(kind, pop, t, script)
            statuses.append(out)
            traces.append(trace)
            if counts is not None:  # the overlay: what py_trees' nodes returned, counted
                np.testing.assert_array_equal(view.counts, counts[t], err_msg=f"tick {t}")
        np.testing.assert_array_equal(statuses, expected, err_msg=f"cores {cores}: {spec}")
        np.testing.assert_array_equal(traces, want, err_msg=f"cores {cores}: {spec}")
    if counts is not None:
        assert view.nodes == layout(spec) and view.counts.sum() > 0
    assert kind._step.kernel is not None and kind._step.kernel_cores is not None


# --- spawn and kill between ticks ---------------------------------------------------------


# Ten trees in debug mode, three compiled: debug runs the same rewritten code.
CHURN = [(seed, True) for seed in range(10)] + [
    pytest.param(seed, False, marks=pytest.mark.slow)
    for seed in range(3)  # each compiles
]


def test_killing_half_cuts_into_running_agents():
    # Over the debug seeds of the test below, many survivors are mid-run at the kill, so it
    # tests that they resume: py_trees' statuses at the last tick before it, counted.
    running = 0
    for seed in range(10):
        rng = np.random.default_rng(1000 + seed)
        n, kill_at = 40, 9
        conditions = []
        spec = random_spec(rng, conditions)
        script = random_scripts(rng, conditions, n)
        keep = rng.random(n) < 0.5
        statuses, _ = reference(spec, script, range(n), ticks=kill_at)
        running += int((statuses[-1][keep] == R).sum())
    assert running > 40


@pytest.mark.parametrize(("seed", "debug"), CHURN)
def test_killing_half_matches_a_population_of_the_survivors(tmp_path, one_core, seed, debug):
    rng = np.random.default_rng(1000 + seed)
    n, kill_at = 40, 9
    conditions = []
    spec = random_spec(rng, conditions)
    script = random_scripts(rng, conditions, n)
    keep = rng.random(n) < 0.5
    kind = scripted(tmp_path, spec, debug)
    pop = kind.population(n, uid=np.arange(n))
    before = run_ticks(kind, pop, script, range(kill_at))
    pop.kill(~keep)
    after = run_ticks(kind, pop, script, range(kill_at, TICKS))
    survivors = kind.population(int(keep.sum()), uid=np.flatnonzero(keep))
    expected = run_ticks(kind, survivors, script, range(TICKS))
    for got, want in zip(before, expected, strict=True):  # statuses, then traces
        np.testing.assert_array_equal(got[:, keep], want[:kill_at])
    for got, want in zip(after, expected, strict=True):
        np.testing.assert_array_equal(got, want[kill_at:])


@pytest.mark.parametrize(("seed", "debug"), CHURN)
def test_spawned_agents_start_fresh(tmp_path, one_core, seed, debug):
    rng = np.random.default_rng(2000 + seed)
    n, k, grow_at = 20, 15, 7
    conditions = []
    spec = random_spec(rng, conditions)
    script = random_scripts(rng, conditions, n + k)
    kind = scripted(tmp_path, spec, debug)
    pop = kind.population(n, uid=np.arange(n))
    before = run_ticks(kind, pop, script, range(grow_at))
    pop.spawn(k, uid=np.arange(n, n + k))
    after = run_ticks(kind, pop, script, range(grow_at, TICKS))
    old = kind.population(n, uid=np.arange(n))
    expected_old = run_ticks(kind, old, script, range(TICKS))
    new = kind.population(k, uid=np.arange(n, n + k))
    expected_new = run_ticks(kind, new, script, range(grow_at, TICKS))
    for b, a, o, w in zip(before, after, expected_old, expected_new, strict=True):
        np.testing.assert_array_equal(b, o[:grow_at])
        np.testing.assert_array_equal(a[:, :n], o[grow_at:])
        np.testing.assert_array_equal(a[:, n:], w)


def test_a_kill_and_a_spawn_in_one_step_keep_every_agent_its_own_state(tmp_path, one_core):
    # The same count before and after: the state rides with the rows, not with len(pop).
    running = 0
    for seed in range(20):
        rng = np.random.default_rng(3000 + seed)
        n, at = 12, 9
        conditions = []
        spec = random_spec(rng, conditions)
        script = random_scripts(rng, conditions, n + 1)
        kind = scripted(tmp_path, spec, debug=True, tag=f"seed{seed}")
        pop = kind.population(n, uid=np.arange(n))
        before = run_ticks(kind, pop, script, range(at))
        alive = np.flatnonzero(before[0][-1] == R)
        running += len(alive)
        victim = int(alive[0]) if alive.size else 0
        pop.kill([victim])
        pop.spawn(1, uid=n)
        after = run_ticks(kind, pop, script, range(at, TICKS))
        old = kind.population(n, uid=np.arange(n))
        expected_old = run_ticks(kind, old, script, range(TICKS))
        new = kind.population(1, uid=[n])
        expected_new = run_ticks(kind, new, script, range(at, TICKS))
        rest = np.delete(np.arange(n), victim)
        for a, o, w in zip(after, expected_old, expected_new, strict=True):
            np.testing.assert_array_equal(a[:, : n - 1], o[at:, rest])
            np.testing.assert_array_equal(a[:, n - 1], w[:, 0])
    assert running > 20  # the victims were often mid-run


# --- memory and halt, by hand -------------------------------------------------------------


def hand(tmp_path, spec, script, debug):
    """Runs ``spec`` on one agent with ``script[leaf][t]``; root statuses and events per tick."""
    leaves = 1 + max(int(no) for no in _numbers(spec))
    ticks = len(script[0])
    table = np.zeros((leaves, ticks, 1), np.int8)
    for no, row in script.items():
        table[no, :, 0] = [int(s) for s in row]
    kind = load(tmp_path / f"hand_{debug}.py", class_source(spec, debug))
    pop = kind.population(1)
    return run_ticks(kind, pop, table, range(ticks))


def _numbers(spec):
    if spec[0] == "leaf":
        return [spec[1]]
    return [no for child in spec[2] for no in _numbers(child)]


def leaf(no, condition=False):
    return ("leaf", no, condition)


def seq(*kids, memory=False):
    return ("seq", memory, list(kids))


def sel(*kids, memory=False):
    return ("sel", memory, list(kids))


def call(no):
    return ("call", no)


def halt(no):
    return ("halt", no)


HAND = {
    "a sequence stops at the first child that doesn't succeed": (
        seq(leaf(0), leaf(1), leaf(2)),
        {0: [S], 1: [F], 2: [S]},
        [F],
        [[call(0), call(1)]],
    ),
    "a selector stops at the first child that doesn't fail": (
        sel(leaf(0), leaf(1), leaf(2)),
        {0: [F], 1: [R], 2: [S]},
        [R],
        [[call(0), call(1)]],
    ),
    "a sequence without memory starts again at its first child": (
        seq(leaf(0), leaf(1)),
        {0: [S, S, S], 1: [R, R, S]},
        [R, R, S],
        [[call(0), call(1)]] * 3,
    ),
    "a sequence with memory resumes at its running child": (
        seq(leaf(0), leaf(1), leaf(2), memory=True),
        {0: [S] * 4, 1: [R, R, S, S], 2: [S] * 4},
        [R, R, S, S],
        [[call(0), call(1)], [call(1)], [call(1), call(2)], [call(0), call(1), call(2)]],
    ),
    "a selector with memory lets its running child finish": (
        sel(leaf(0), leaf(1), memory=True),
        {0: [F, S, S, S], 1: [R, R, S, S]},
        [R, R, S, S],
        [[call(0), call(1)], [call(1)], [call(1)], [call(0)]],
    ),
    "a selector without memory preempts and halts the running child": (
        sel(leaf(0), leaf(1)),
        {0: [F, S], 1: [R, R]},
        [R, S],
        [[call(0), call(1)], [call(0), halt(1)]],
    ),
    "a running higher priority preempts too": (
        sel(leaf(0), leaf(1)),
        {0: [F, R, R], 1: [R, R, R]},
        [R, R, R],
        [[call(0), call(1)], [call(0), halt(1)], [call(0)]],
    ),
    "a failing guard halts the running step": (
        seq(leaf(0), leaf(1)),
        {0: [S, F], 1: [R, R]},
        [R, F],
        [[call(0), call(1)], [call(0), halt(1)]],
    ),
    "a halt resets the memory of the preempted branch": (
        sel(leaf(0), seq(leaf(1), leaf(2), leaf(3), memory=True)),
        {0: [F, S, F], 1: [S, S, S], 2: [R, R, R], 3: [S, S, S]},
        [R, S, R],
        [
            [call(0), call(1), call(2)],
            [call(0), halt(2)],
            [call(0), call(1), call(2)],  # the chain starts over at 1
        ],
    ),
    "a halt reaches only the running leaf through nested composites": (
        sel(leaf(0), seq(leaf(1), seq(leaf(2), sel(leaf(3), leaf(4)), memory=True))),
        {0: [F, S], 1: [S, S], 2: [S, S], 3: [F, F], 4: [R, R]},
        [R, S],
        [[call(0), call(1), call(2), call(3), call(4)], [call(0), halt(4)]],
    ),
    "a condition is never running and gets no halt": (
        sel(leaf(0, True), leaf(1)),
        {0: [F, S, F], 1: [R, R, R]},
        [R, S, R],
        [[call(0), call(1)], [call(0), halt(1)], [call(0), call(1)]],
    ),
    "a node twice keeps a state at each place": (
        seq(seq(leaf(0), leaf(1), memory=True), seq(leaf(0), leaf(1), memory=True)),
        {0: [S, S, S], 1: [R, S, R]},
        [R, S, R],
        [
            [call(0), call(1)],
            [call(1), call(0), call(1)],  # the first resumes at 1; the second starts at 0
            [call(0), call(1)],
        ],
    ),
    "empty composites succeed and fail as py_trees' do": (
        seq(sel(), leaf(0)),
        {0: [S]},
        [F],
        [[]],
    ),
    "an empty sequence succeeds": (
        sel(seq(), leaf(0)),
        {0: [F]},
        [S],
        [[]],
    ),
}


@pytest.mark.parametrize(
    "debug", [True, pytest.param(False, marks=pytest.mark.slow)], ids=["debug", "compiled"]
)
@pytest.mark.parametrize("case", list(HAND))
def test_memory_and_halt_by_hand(tmp_path, one_core, case, debug):
    spec, script, statuses, events = HAND[case]
    got, traces = hand(tmp_path, spec, script, debug)
    assert got[:, 0].tolist() == [int(s) for s in statuses]
    assert traces[:, 0].tolist() == [fold(e) for e in events]
    expected, log = reference(spec, _table(spec, script), [0], ticks=len(statuses))
    assert got[:, 0].tolist() == expected[:, 0].tolist()  # and py_trees agrees


def _table(spec, script):
    leaves = 1 + max(int(no) for no in _numbers(spec))
    table = np.zeros((leaves, len(script[0]), 1), np.int8)
    for no, row in script.items():
        table[no, :, 0] = [int(s) for s in row]
    return table


# Several agents at once: script[leaf][t] is one status per agent.
CROWD = {
    "agents take different branches in the same tick": (
        sel(seq(leaf(0), leaf(1)), leaf(2)),  # hungry, eat; wander
        {0: [[S, F, S, F]], 1: [[R, R, S, S]], 2: [[S, R, S, F]]},
        [[R, R, S, F]],
        [[[call(0), call(1)], [call(0), call(2)], [call(0), call(1)], [call(0), call(2)]]],
    ),
    "a preemption halts only the agents preempted": (
        sel(leaf(0), leaf(1)),
        {0: [[F, F, F], [S, F, R]], 1: [[R, R, R], [R, R, R]]},
        [[R, R, R], [S, R, R]],
        [
            [[call(0), call(1)]] * 3,
            [[call(0), halt(1)], [call(0), call(1)], [call(0), halt(1)]],
        ],
    ),
}


@pytest.mark.parametrize(
    "debug", [True, pytest.param(False, marks=pytest.mark.slow)], ids=["debug", "compiled"]
)
@pytest.mark.parametrize("case", list(CROWD))
def test_agents_tick_their_own_branches_by_hand(tmp_path, one_core, case, debug):
    spec, script, statuses, events = CROWD[case]
    leaves = 1 + max(int(no) for no in _numbers(spec))
    ticks, n = len(statuses), len(statuses[0])
    table = np.zeros((leaves, ticks, n), np.int8)
    for no, rows in script.items():
        table[no] = rows
    kind = load(tmp_path / f"crowd_{debug}.py", class_source(spec, debug))
    pop = kind.population(n, uid=np.arange(n))
    got, traces = run_ticks(kind, pop, table, range(ticks))
    assert got.tolist() == [[int(s) for s in row] for row in statuses]
    assert traces.tolist() == [[fold(e) for e in row] for row in events]
    expected, _ = reference(spec, table, range(n), ticks=ticks)
    assert got.tolist() == expected.tolist()  # and py_trees agrees


class Unhooked(agents.Agent):
    late: int = 0

    @agents.leaf
    def high(self):
        return agents.SUCCESS if self.late > 0 else agents.FAILURE

    @agents.leaf
    def low(self):
        return agents.RUNNING

    tree = agents.Selector(high, low)


class DebugUnhooked(Unhooked, debug=True):
    pass


@pytest.mark.parametrize(
    "kind",
    [DebugUnhooked, pytest.param(Unhooked, marks=pytest.mark.slow)],
    ids=["debug", "compiled"],
)
def test_a_leaf_without_a_halt_hook_can_be_preempted(one_core, kind):
    pop = kind.population(2)
    assert kind.run(pop).tolist() == [R, R]
    pop.late[:] = [1, 0]
    assert kind.run(pop).tolist() == [S, R]
    assert kind.tree_view(pop).counts.tolist() == [[0, 1, 1], [1, 1, 0], [0, 0, 1]]


# --- a tree that steers, draws and senses: one core, all cores and debug ------------------


class Drone(agents.Agent):
    battery: float = 1.0
    charging: bool = False
    stops: int = 0
    kinds = ("drone", "hawk")

    @agents.condition
    def low(self, dt):
        return self.battery < 0.2

    def stop_charging(self, dt):
        self.charging = False
        self.stops += 1

    @agents.leaf(halt=stop_charging)
    def charge(self, dt):
        self.charging = True
        self.vel[0] *= 0.5
        self.vel[1] *= 0.5
        self.battery += 0.4 * dt
        return agents.SUCCESS if self.battery >= 1.0 else agents.RUNNING

    @agents.condition
    def crowded(self, dt):
        count = 0
        for other in self.neighbours:
            if other.distance < 6.0:
                count += 1
        return count >= 2

    @agents.leaf
    def scatter(self, dt):
        fx, fy = agents.separate(self, 8.0)
        self.vel[0] += fx * dt
        self.vel[1] += fy * dt
        return agents.RUNNING

    @agents.leaf
    def patrol(self, dt):
        wx, wy = agents.wander(self, 20.0)
        self.vel[0] += wx * dt + self.normal(0.0, 1.0) * dt
        self.vel[1] += wy * dt
        self.pos[0] += self.vel[0] * dt
        self.pos[1] += self.vel[1] * dt
        self.battery -= (0.2 + 0.1 * self.random()) * dt
        return agents.RUNNING

    @agents.leaf
    def hunt(self, dt):
        self.pos[0] += 2.0 * self.vel[0] * dt
        return agents.RUNNING

    tree = agents.Selector(
        agents.Sequence(agents.is_kind("hawk"), hunt),
        agents.Sequence(crowded, scatter),  # cuts a charging drone off: its halt hook runs
        agents.Sequence(low, charge, memory=True),
        patrol,
    )


class DebugDrone(Drone, debug=True):
    pass


def drones(kind, n, seed=4):
    rng = np.random.default_rng(seed)
    pop = kind.population(
        n,
        pos=rng.uniform(0, 300, (n, 2)),
        vel=rng.normal(0, 5, (n, 2)),
        battery=rng.uniform(0, 1, n),
        kind=np.where(rng.random(n) < 0.1, "hawk", "drone"),
    )
    return pop


def fly(kind, pop, ticks, seed=9):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(ticks):
        pop.sense(10.0)
        out.append(kind.run(pop, 0.1, rng=rng))
    return np.array(out)


FIELDS = ("pos", "vel", "battery", "charging", "stops")


def test_one_core_all_cores_and_debug_agree(monkeypatch):
    n, ticks = 600, 40
    runs = {}
    for name, kind, at in (
        ("one core", Drone, 10**12),
        ("all cores", Drone, 1),
        ("debug", DebugDrone, 10**12),
    ):
        monkeypatch.setattr(agent_module, "_CORES_FROM", at)
        pop = drones(kind, n)
        runs[name] = (fly(kind, pop, ticks), {f: getattr(pop, f).copy() for f in FIELDS})
    statuses, fields = runs["one core"]
    assert (statuses == R).any() and (statuses == S).any()
    assert fields["stops"].sum() > 0 and fields["charging"].any()  # halts and charges happen
    for name in ("all cores", "debug"):
        other_statuses, other = runs[name]
        np.testing.assert_array_equal(other_statuses, statuses, err_msg=name)
        for f in FIELDS:
            limit = 0.0 if name == "all cores" else 1e-12  # debug: Python's float maths
            assert np.abs(other[f].astype(float) - fields[f].astype(float)).max() <= limit, (
                name,
                f,
            )
    assert Drone._step.kernel_cores is not None


def test_run_returns_the_roots_status_and_keeps_the_tree_in_a_field(one_core):
    pop = drones(Drone, 50)
    out = fly(Drone, pop, 3)
    assert out.dtype == np.int8 and out.shape == (3, 50)
    assert pop.has_field("_kiln_tree_Drone")
    assert pop._kiln_tree_Drone.shape == (50, 4)  # four composites
    assert "_kiln_tree" not in repr(pop)
    empty = Drone.population(0)
    empty.sense(10.0)
    assert Drone.run(empty, 0.1, rng=np.random.default_rng(0)).shape == (0,)


def test_a_population_made_without_the_class_gets_the_trees_state(one_core):
    pop = agents.Population(
        8,
        kinds=("drone", "hawk"),
        battery=np.full(8, 0.1),
        charging=np.zeros(8, bool),
        stops=np.zeros(8, np.int64),
    )
    pop.pos[:, 0] = np.arange(8) * 20.0  # apart: none is crowded
    pop.sense(10.0)
    out = Drone.run(pop, 0.1, rng=np.random.default_rng(0))
    assert out.tolist() == [R] * 8 and pop.charging.all()


class Ants(agents.Agent):
    laid: int = 0

    @agents.leaf
    def lay(self, grid):
        cell = int(self.pos[0]) % len(grid)
        grid[cell] = grid[cell] * 0.5 + self.id  # depends on the order the agents take turns
        self.laid += 1
        return agents.SUCCESS

    @agents.leaf
    def rest(self, grid):
        return agents.RUNNING

    tree = agents.Sequence(lay, rest)


def test_a_leaf_that_writes_into_an_array_passed_to_run_runs_on_one_core(monkeypatch):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1)  # all cores, unless it writes
    n = 5_001
    pop = Ants.population(n, pos=np.stack([np.arange(n) % 97, np.zeros(n)], 1))
    grid = np.zeros(97)
    out = Ants.run(pop, grid)
    want = np.zeros(97)
    for i in range(n):  # in agent order, as on one core
        cell = int(pop.pos[i, 0]) % 97
        want[cell] = want[cell] * 0.5 + pop.id[i]
    np.testing.assert_array_equal(grid, want)
    assert Ants._step.writes and Ants._step.kernel_cores is None
    assert out.tolist() == [R] * n and pop.laid.tolist() == [1] * n


class Reacher(agents.Agent):
    reach: int = 0

    @agents.condition
    def far(self):
        return self.id == 7_000

    @agents.leaf
    def go(self):
        self.pos[self.reach + 2] = 1.0  # out of a 2D row
        return agents.SUCCESS

    tree = agents.Sequence(far, go)


@pytest.mark.parametrize("cores", [False, True], ids=["one core", "all cores"])
def test_an_index_out_of_range_in_a_leaf_is_said_on_its_line(monkeypatch, cores):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    pop = Reacher.population(10_000)
    with pytest.raises(IndexError, match=r"Reacher.go .*line \d+: `self.pos\[self.reach \+ 2\]"):
        Reacher.run(pop)


class Halver(agents.Agent):
    @agents.leaf
    def halve(self):
        self.pos[1] = 1.0 / self.pos[0]
        return agents.SUCCESS

    tree = agents.Sequence(halve)


def test_a_leaf_divides_by_zero_as_numpy_does(one_core):
    pop = Halver.population(10)
    Halver.run(pop)
    assert np.isinf(pop.pos[:, 1]).all()  # 1 / 0 is inf, never ZeroDivisionError


TREE_SKETCH = """
import sys

from kiln import agents

BONUS = {bonus}


class Grower(agents.Agent):
    size: float = 0.0

    @agents.condition
    def small(self, dt):
        return self.size < 10.0

    @agents.leaf
    def grow(self, dt):
        self.size += dt + BONUS
        return agents.SUCCESS

    tree = agents.Sequence(small, grow, memory={memory})


if __name__ == "__main__":
    assert "numba" not in sys.modules, "defining a class with a tree imported numba"
    pop = Grower.population(2)
    out = Grower.run(pop, 1.0)
    assert "numba" in sys.modules
    print(pop.size[0], out[0], sum(Grower._step.kernel.stats.cache_hits.values()))
"""


def test_the_cache_holds_a_tree_and_its_structure_is_in_the_key(tmp_path):
    def child(**values):
        path = tmp_path / "grower.py"
        text = TREE_SKETCH.format(**{"bonus": 0.0, "memory": False, **values})
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
        inherited = {k: v for k, v in os.environ.items() if k != "KILN_AGENTS_CACHE"}
        env = dict(inherited, NUMBA_CACHE_DIR=str(tmp_path / "cache"), PYTHONDONTWRITEBYTECODE="1")
        done = subprocess.run(
            [sys.executable, str(path)], capture_output=True, text=True, env=env, timeout=120
        )
        assert done.returncode == 0, done.stderr[-3000:]
        return done.stdout.split()

    assert child() == ["1.0", "1", "0"]  # cold
    assert child() == ["1.0", "1", "1"]  # warm: loaded from the cache
    assert child(memory=True) == ["1.0", "1", "0"]  # a new structure: a new kernel
    assert child(bonus=2.0, memory=True) == ["3.0", "1", "0"]  # a leaf's global changed


# --- what a newcomer gets wrong -----------------------------------------------------------


def sketch(tmp_path, body, prelude="", run="Bad.run(Bad.population(4))"):
    """A sketch with one class ``Bad``, run compiled and in debug mode, each in a fresh
    Python at once: each one's last line of stderr, and the sketch's lines."""
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / "cache"), PYTHONDONTWRITEBYTECODE="1")
    runs = []
    for debug in (False, True):
        text = (
            f"import numpy as np\nfrom kiln import agents\n{prelude}\n\n"
            f"class Bad(agents.Agent, debug={debug}):\n"
            + textwrap.indent(textwrap.dedent(body), "    ")
            + f"\n\n{run}\n"
        )
        path = tmp_path / f"sketch_{debug}.py"
        path.write_text(text)
        process = subprocess.Popen(
            [sys.executable, str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        runs.append((process, text))
    out = []
    for process, text in runs:
        stdout, stderr = process.communicate(timeout=120)
        assert process.returncode != 0, stdout
        lines = [line for line in stderr.splitlines() if line.strip()]
        out.append((lines[-1], text.splitlines()))
    return out


def line_of(lines, marker="# here"):
    return next(i + 1 for i, line in enumerate(lines) if marker in line)


ERRORS = {
    "a leaf that returns a number": (
        """
        energy: float = 1.0

        @agents.leaf
        def go(self):
            return self.energy  # here

        tree = agents.Sequence(go)
        """,
        "TypeError: .*Bad.go .*line {line}: `return self.energy  # here`: a leaf returns its "
        "status: agents.SUCCESS, agents.FAILURE or agents.RUNNING, and this returns a number",
    ),
    "a leaf that returns a test": (
        """
        energy: float = 1.0

        @agents.leaf
        def go(self):
            return self.energy > 0.5  # here

        tree = agents.Sequence(go)
        """,
        "TypeError: .*Bad.go .*line {line}: .*a test that returns True or False is an "
        "@agents.condition",
    ),
    "a leaf that returns a test through a name": (
        """
        energy: float = 1.0

        @agents.leaf
        def go(self):
            full = self.energy > 0.5
            return full  # here

        tree = agents.Sequence(go)
        """,
        "TypeError: .*Bad.go .*line {line}: `return full  # here`: .*this returns True or "
        "False; a test that returns True or False is an @agents.condition",
    ),
    "a leaf that returns nothing": (
        """
        @agents.leaf
        def go(self):
            return  # here

        tree = agents.Sequence(go)
        """,
        "TypeError: .*Bad.go .*line {line}: a leaf returns its status",
    ),
    "a leaf that can end without a status": (
        """
        energy: float = 1.0

        @agents.leaf
        def go(self):
            if self.energy > 0.5:
                return agents.RUNNING
            self.energy += 1.0  # here

        tree = agents.Sequence(go)
        """,
        "TypeError: .*Bad.go .*line {line}: go can reach its end without returning its status",
    ),
    "a condition that returns a number": (
        """
        energy: float = 1.0

        @agents.condition
        def full(self):
            return self.energy  # here

        tree = agents.Sequence(full)
        """,
        "TypeError: .*Bad.full .*line {line}: `return self.energy  # here`: a condition "
        "returns True or False, .* and this returns a number",
    ),
    "a condition that returns a status": (
        """
        @agents.condition
        def full(self):
            return agents.RUNNING  # here

        tree = agents.Sequence(full)
        """,
        "TypeError: .*Bad.full .*line {line}: .*a condition is never RUNNING",
    ),
    "a condition that returns a status through a name": (
        """
        energy: float = 1.0

        @agents.condition
        def full(self):
            s = agents.SUCCESS if self.energy > 0 else agents.FAILURE
            return s  # here

        tree = agents.Sequence(full)
        """,
        "TypeError: .*Bad.full .*line {line}: `return s  # here`: .*this returns a status; a "
        "condition is never RUNNING",
    ),
    "a misspelt field in a leaf": (
        """
        energy: float = 1.0

        @agents.leaf
        def go(self):
            self.enrgy += 1.0  # here
            return agents.SUCCESS

        tree = agents.Sequence(go)
        """,
        "TypeError: .*Bad.go .*line {line}: self.enrgy isn't a field of Bad; did you mean "
        "self.energy",
    ),
    "a drawing call in a condition": (
        """
        @agents.condition
        def seen(self):
            kiln.circles(self.pos, 3)  # here
            return True

        tree = agents.Sequence(seen)
        """,
        "TypeError: .*Bad.seen .*line {line}: step calls kiln.circles, which runs only in plain "
        "Python",
    ),
    "an index out of range in a leaf": (
        """
        @agents.leaf
        def go(self):
            self.pos[2] = 1.0  # here
            return agents.SUCCESS

        tree = agents.Sequence(go)
        """,
        "IndexError: .*Bad.go .*line {line}: `self.pos\\[2\\] = 1.0  # here`: an index is out of "
        "range",
    ),
    "a leaf that draws, run without an rng": (
        """
        @agents.leaf
        def go(self):
            self.pos[0] += self.random()  # here
            return agents.SUCCESS

        tree = agents.Sequence(go)
        """,
        "TypeError: .*Bad.go .*line {line}: `self.random\\(\\)` draws random numbers, so run "
        "needs a generator",
    ),
    "leaves that take different arguments": (
        """
        @agents.leaf
        def go(self, dt):
            return agents.SUCCESS

        @agents.leaf
        def turn(self, angle):  # here
            return agents.SUCCESS

        tree = agents.Sequence(go, turn)
        """,
        "TypeError: .*Bad.turn .*: turn\\(self, angle\\) and go\\(self, dt\\) take different "
        "arguments; .* such as turn\\(self, dt\\)",
    ),
    "a leaf written outside the class": (
        """
        tree = agents.Sequence(outside)
        """,
        "TypeError: Bad.tree: outside isn't one of Bad's leaves; .*@agents.leaf def "
        "outside\\(self, ...\\)",
    ),
    "a step that takes other arguments than the leaves": (
        """
        @agents.leaf
        def go(self, dt):
            return agents.SUCCESS

        def step(self, angle):  # here
            pass

        tree = agents.Sequence(go)
        """,
        "TypeError: .*Bad.step .*: step\\(self, angle\\) and go\\(self, dt\\) take different "
        "arguments; .* such as step\\(self, dt\\)",
    ),
    "an is_kind the class has no kind for": (
        """
        kinds = ("prey",)

        tree = agents.Sequence(agents.is_kind("predator"))
        """,
        "ValueError: Bad.tree .*: is_kind\\('predator'\\) names a kind Bad doesn't have; its "
        "kinds are \\['prey'\\]",
    ),
    "the wrong number of arguments": (
        """
        @agents.leaf
        def go(self, dt):
            return agents.SUCCESS

        tree = agents.Sequence(go)
        """,
        "TypeError: Bad.tree .*: the tree's leaves take dt after self; run got 0 values after "
        "the population",
    ),
}


PRELUDES = {
    "a leaf written outside the class": (
        "\n\nclass Other(agents.Agent):\n    @agents.leaf\n    def outside(self):\n"
        "        return agents.SUCCESS\n\n    tree = outside\n\n\noutside = Other.outside\n"
    ),
    "a drawing call in a condition": "import kiln\n",
}


@pytest.mark.parametrize(
    "case",
    [pytest.param(c, marks=[] if i == 0 else pytest.mark.slow) for i, c in enumerate(ERRORS)],
)
def test_a_newcomers_mistakes_are_said_on_their_line(tmp_path, case):
    body, pattern = ERRORS[case]
    for last, lines in sketch(tmp_path, body, PRELUDES.get(case, "")):
        line = line_of(lines) if "{line}" in pattern else 0
        assert re.search(pattern.format(line=line), last), (last, lines)


def test_a_leaf_outside_the_class_is_refused():
    class Other(agents.Agent):
        @agents.leaf
        def outside(self):
            return agents.SUCCESS

        tree = outside

    with pytest.raises(TypeError, match="outside isn't one of .*Free's leaves"):

        class Free(agents.Agent):
            tree = agents.Sequence(Other.outside)

    # A leaf can't be made outside a class at all (test_agents_tree has the messages).
    with pytest.raises(TypeError, match="outside is written outside a class"):

        @agents.leaf
        def outside(self):
            return agents.SUCCESS


def test_a_halt_hook_outside_the_class_is_refused():
    class Other(agents.Agent):
        def hook(self):
            pass

        @agents.leaf(halt=hook)
        def go(self):
            return agents.SUCCESS

        tree = go

    # Written in another class's body: refused when the class is made.
    with pytest.raises(TypeError, match="halt hook hook isn't a method of .*Free;"):

        class Free(agents.Agent):
            @agents.leaf(halt=Other.hook)
            def go(self):
                return agents.SUCCESS

            tree = agents.Sequence(go)


def move(self, dt):
    self.x += dt


def undo(self):
    self.x = 0.0


def go(self):
    return agents.SUCCESS


def test_a_step_a_leaf_and_a_halt_hook_are_written_in_the_class_body():
    # One rule for all three: a function written elsewhere and assigned in the class is
    # refused, each with what to write.
    with pytest.raises(
        TypeError,
        match=r"move is written outside a class: a step is a method of an agents.Agent "
        r"class, written in its body, as def step\(self, \.\.\.\): \.\.\.",
    ):

        class Mover(agents.Agent):
            x: float = 0.0
            step = move

    with pytest.raises(
        TypeError,
        match=r"undo is written outside a class: a halt hook is a method of an agents.Agent "
        r"class, written in its body, as def undo\(self\): \.\.\., above the leaf",
    ):

        class Undoer(agents.Agent):
            x: float = 0.0

            @agents.leaf(halt=undo)
            def act(self):
                return agents.RUNNING

            tree = act

    with pytest.raises(
        TypeError,
        match=r"go is written outside a class: a leaf is a method of an agents.Agent class, "
        r"written in its body, as def go\(self\): \.\.\.",
    ):

        class Goer(agents.Agent):
            step_go = agents.leaf(go)
            tree = step_go

    # A class made with type(...) holds functions written outside a class body: refused.
    with pytest.raises(TypeError, match="move is written outside a class: a step is"):
        type("Made", (agents.Agent,), {"__annotations__": {"x": float}, "x": 0.0, "step": move})

    # An inherited step was written in its class's body, so a subclass, even one made with
    # type(...), runs it.
    class Walker(agents.Agent):
        x: float = 0.0

        def step(self, dt):
            self.x += dt

    child = type("Child", (Walker,), {}, debug=True)
    pop = child.population(2)
    child.run(pop, 0.5)
    assert pop.x.tolist() == [0.5, 0.5]


def test_kinds_and_intent_are_checked_when_the_class_is_made():
    with pytest.raises(TypeError, match="kinds names the kinds of agent"):

        class NoKinds(agents.Agent):
            kinds = "prey"

    with pytest.raises(TypeError, match="intent names goal, which isn't a field of .*Mindless;"):

        class Mindless(agents.Agent):
            intent = ("goal",)


def test_an_is_kind_the_population_lacks_is_refused_at_run(one_core):
    pop = agents.Population(
        4, battery=np.ones(4), charging=np.zeros(4, bool), stops=np.zeros(4, int)
    )
    pop.sense(10.0)
    with pytest.raises(ValueError, match="is_kind\\('hawk'\\) names a kind the population"):
        Drone.run(pop, 0.1, rng=np.random.default_rng(0))


def test_a_class_with_neither_step_nor_tree_says_so():
    class Idle(agents.Agent):
        energy: float = 0.0

    with pytest.raises(TypeError, match="Idle has no step: write def step.*or give it a tree"):
        Idle.run(Idle.population(2))


@pytest.mark.kiln_messages
def test_run_still_checks_its_population(one_core):
    with raises_bad_type(TypeError, match="Drone.run takes the agents", param="pop"):
        Drone.run(np.zeros(3), 0.1)


class Lone(agents.Agent):
    count: int = 0

    @agents.leaf
    def only(self):
        self.count += 1
        return agents.RUNNING if self.count < 2 else agents.SUCCESS

    tree = only


class Kinds(agents.Agent):
    kinds = ("prey", "predator")
    tree = agents.Selector(agents.is_kind("predator"))


@pytest.mark.parametrize("debug", [False, True])
def test_a_tree_of_one_leaf_and_a_tree_of_no_leaves(one_core, debug):
    lone = type("DebugLone", (Lone,), {}, debug=True) if debug else Lone
    pop = lone.population(3)
    assert lone.run(pop).tolist() == [R] * 3
    assert lone.run(pop).tolist() == [S] * 3
    assert not any(name.startswith("_kiln_tree") for name in pop._shapes)  # no composite
    kinds = type("DebugKinds", (Kinds,), {}, debug=True) if debug else Kinds
    pop = kinds.population(4, kind=["prey", "predator", "predator", "prey"])
    assert kinds.run(pop).tolist() == [F, S, S, F]


def test_a_leaf_that_calls_another_leaf_is_refused():
    class Caller(agents.Agent):
        @agents.leaf
        def first(self):
            return agents.SUCCESS

        @agents.leaf
        def second(self):
            self.first()
            return agents.SUCCESS

        tree = agents.Sequence(first, second)

    with pytest.raises(
        TypeError, match="self.first is a node of the tree, which a leaf can't call"
    ):
        Caller.run(Caller.population(1))


# --- minds: intent fields and their age ---------------------------------------------------


class Fish(agents.Agent):
    goal_x: float = math.nan
    goal_y: float = math.nan
    fresh: bool = False
    intent = ("goal_x", "goal_y")

    @agents.condition
    def has_goal(self, dt):
        return self.intent_age("goal_x") < 2.0

    @agents.leaf
    def swim(self, dt):
        self.fresh = True
        self.pos[0] += (self.goal_x - self.pos[0]) * dt
        return agents.RUNNING

    @agents.leaf
    def drift(self, dt):
        self.fresh = False
        return agents.RUNNING

    tree = agents.Selector(agents.Sequence(has_goal, swim), drift)


class DebugFish(Fish, debug=True):
    pass


@pytest.mark.parametrize("kind", [Fish, DebugFish])
def test_a_mind_writes_intent_and_a_leaf_reads_its_age(one_core, kind):
    pop = kind.population(3)
    assert pop.intent == ("goal_x", "goal_y")
    kind.run(pop, 0.1)
    assert not pop.fresh.any()  # never written: the age is inf
    pop.write([1], goal_x=50.0, goal_y=0.0)
    drain_calls()  # the write lands, as at the start of the next frame
    kind.run(pop, 0.1)
    assert pop.fresh.tolist() == [False, True, False]
    assert pop.pos[1, 0] == pytest.approx(5.0)


class Swimmer(agents.Agent):
    goal_x: float = math.nan
    age: float = 0.0
    intent = ("goal_x",)

    def step(self, dt):
        self.age = self.intent_age("goal_x")


@pytest.mark.parametrize("debug", [False, True])
def test_a_step_reads_an_intent_fields_age_too(one_core, debug):
    kind = type("DebugSwimmer", (Swimmer,), {}, debug=True) if debug else Swimmer
    pop = kind.population(2)
    kind.run(pop, 0.1)
    assert np.isinf(pop.age).all()
    pop.write([0], goal_x=1.0)
    drain_calls()
    kind.run(pop, 0.1)
    assert pop.age[0] == pytest.approx(0.0, abs=1.0) and np.isinf(pop.age[1])


def test_intent_age_names_an_intent_field_written_out(one_core):
    with pytest.raises(TypeError, match=r"takes one intent field\'s name, written out"):

        class Loose(agents.Agent):
            goal: float = 0.0

            def step(self, dt):
                name = "goal"
                self.goal = self.intent_age(name)

    class Unwritten(agents.Agent):
        goal: float = 0.0

        def step(self, dt):
            self.goal = self.intent_age("goal")

    with pytest.raises(TypeError, match="goal isn't an intent field of the population"):
        Unwritten.run(Unwritten.population(2), 0.1)


# --- review fixes (review-item7-2026-10-15.md) --------------------------------------------


class Base(agents.Agent):
    which: int = 0

    def undo(self):
        self.which = -1

    @agents.leaf(halt=undo)
    def act(self):
        self.which = 1
        return agents.SUCCESS

    tree = agents.Sequence(act)


@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("name", ["act", "undo"])
def test_a_subclass_that_overrides_a_leaf_of_an_inherited_tree_is_refused(debug, name):
    what = "a leaf" if name == "act" else "a halt hook"
    with pytest.raises(
        TypeError,
        match=rf"<locals>.Child overrides {name}, {what} of Base's tree, which holds Base's "
        rf"{name}; write tree = \.\.\. in .*Child, of its own leaves",
    ):
        if name == "act":

            class Child(Base, debug=debug):
                @agents.leaf
                def act(self):
                    return agents.SUCCESS

        else:

            class Child(Base, debug=debug):
                def undo(self):
                    pass


def test_a_subclass_may_add_fields_and_build_a_tree_of_its_own_from_the_bases_leaves(one_core):
    class Extra(Base):
        more: int = 0

    pop = Extra.population(2)
    Extra.run(pop)
    assert pop.which.tolist() == [1, 1]

    class Own(Base):
        @agents.leaf
        def act(self):  # its own tree, so its own act
            self.which = 2
            return agents.SUCCESS

        tree = agents.Sequence(act)

    pop = Own.population(2)
    Own.run(pop)
    assert pop.which.tolist() == [2, 2]


GRID = np.zeros(3)


class Once(agents.Agent):
    t: int = 0
    once: bool = False
    j: int = 0

    @agents.leaf
    def first(self):
        if self.once:
            return agents.FAILURE  # one-shot: it fails when ticked again
        self.once = True
        return agents.SUCCESS

    @agents.leaf
    def second(self):
        return agents.RUNNING if self.t == 0 else agents.SUCCESS

    @agents.leaf
    def bad(self):
        self.j = int(GRID[self.t + 5])  # out of range on the second tick
        return agents.SUCCESS

    tree = agents.Sequence(agents.Sequence(first, second, memory=True), bad)


@pytest.mark.parametrize("cores", [False, True], ids=["one core", "all cores"])
def test_an_error_after_a_composite_finished_keeps_its_line_on_all_cores(monkeypatch, cores):
    # The memory sequence finishes (its state goes to 0) before bad fails: the replay must
    # start the agent from the state the run began with, or first fails and bad never runs.
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    pop = Once.population(4)
    Once.run(pop)
    pop.t[:] = 1
    with pytest.raises(IndexError, match=r"Once.bad .*line \d+: `self.j = int\(GRID"):
        Once.run(pop)


DRONE = """
from kiln import agents


class Drone(agents.Agent):
    log: int = 0

    @agents.leaf
    def a(self):
        self.log = self.log * 10 + {code}
        return agents.RUNNING

    @agents.leaf
    def b(self):
        self.log = self.log * 10 + 2
        return agents.RUNNING

    tree = agents.Sequence(agents.Selector(b, a, memory=True), memory=True)
"""


def test_another_tree_of_the_same_name_starts_the_agents_at_the_top(tmp_path, one_core):
    # Two classes called Drone, as a notebook cell run again with an edited leaf makes.
    first = load(tmp_path / "first.py", DRONE.format(code=1), name="Drone")
    second = load(tmp_path / "second.py", DRONE.format(code=3), name="Drone")
    pop = first.population(1)
    first.run(pop)
    assert pop.log.tolist() == [2] and pop._kiln_tree_Drone.tolist() == [[1, 1]]  # running b
    pop._kiln_tree_Drone[:] = [[1, 2]]  # running a: the selector has memory, so it resumes there
    first.run(pop)
    assert pop.log.tolist() == [21]  # first's own state is read
    pop._kiln_tree_Drone[:] = [[1, 2]]
    second.run(pop)  # another tree's state is never read as its own: it starts again, at b
    assert pop.log.tolist() == [212] and pop._kiln_tree_Drone.tolist() == [[1, 1]]


def test_a_leafless_tree_in_a_module_loaded_by_path(tmp_path, one_core):
    text = (
        "from kiln import agents\n\n"
        "class Bare(agents.Agent):\n"
        '    kinds = ("prey", "predator")\n'
        '    tree = agents.Sequence(agents.is_kind("predator"))\n'
    )
    kind = load(tmp_path / "bare.py", text, name="Bare")
    pop = kind.population(2, kind=["prey", "predator"])
    assert kind.run(pop).tolist() == [F, S]


def test_a_tree_that_isnt_a_node_says_what_a_tree_is():
    with pytest.raises(TypeError, match="tree is a Sequence or a Selector .* got a list"):

        class Listed(agents.Agent):
            @agents.leaf
            def go(self):
                return agents.SUCCESS

            tree = [go]

    class Forest(agents.Agent):  # a field named tree is a field
        tree: int = 3

    assert Forest.population(2).tree.tolist() == [3, 3]


def test_an_inherited_step_or_tree_runs_with_the_other(one_core):
    class Stepper(agents.Agent):
        which: int = 0
        moved: int = 0

        def step(self):
            self.moved = self.which + 10

    class Ticker(Stepper):  # its own tree, then the step it inherits
        @agents.leaf
        def go(self):
            self.which = 2
            return agents.RUNNING

        tree = agents.Sequence(go)

    class Walker(Base):  # its own step, after the tree it inherits
        moved: int = 0

        def step(self):
            self.moved = self.which + 10

    for kind, which, status in ((Ticker, 2, agents.RUNNING), (Walker, 1, agents.SUCCESS)):
        pop = kind.population(3)
        assert kind.run(pop).tolist() == [status] * 3
        assert pop.which.tolist() == [which] * 3
        assert pop.moved.tolist() == [which + 10] * 3  # the step ran after the leaf
    assert Base._step is not Walker._step and Stepper._step is not Ticker._step


class Planner(agents.Agent):
    """A tree that decides and a step that moves, drawing in both.

    One agent in three returns early from its leaf, with FAILURE at the root: its step runs
    all the same.
    """

    plan: float = 0.0  # the leaf's write, which the step reads in the same run
    told: float = 0.0  # what the leaf saw of the step's write in the run before
    seen: float = 0.0  # what the step saw of the leaf's write
    moved: float = 0.0
    u: float = 0.0  # the leaf's draw
    v: float = 0.0  # the step's draw

    @agents.leaf
    def decide(self, dt):
        self.told = self.moved
        self.plan = self.moved + dt
        if self.id % 3 == 0:
            return agents.FAILURE
        self.u = self.random()
        return agents.RUNNING if self.id % 2 == 0 else agents.SUCCESS

    def step(self, dt):
        self.seen = self.plan
        self.moved = self.plan * 2.0
        self.v = self.random()
        self.pos[0] += self.moved

    tree = agents.Sequence(decide)


class DebugPlanner(Planner, debug=True):
    pass


@pytest.mark.parametrize("mode", ["one core", "all cores", "debug"])
def test_a_tree_and_a_step_run_in_order(monkeypatch, mode):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if mode == "all cores" else 10**12)
    kind = DebugPlanner if mode == "debug" else Planner
    n = 50
    pop = kind.population(n, moved=np.arange(n, dtype=float))
    rng = np.random.default_rng(3)
    out = kind.run(pop, 1.0, rng=rng)
    ids = np.arange(n)
    want = np.where(ids % 2 == 0, agents.RUNNING, agents.SUCCESS)
    want[ids % 3 == 0] = agents.FAILURE
    assert out.tolist() == want.tolist()  # run returns the root's status, as for a tree
    assert pop.told.tolist() == np.arange(n).tolist()
    assert pop.seen.tolist() == (np.arange(n) + 1.0).tolist()  # the leaf's write, this run
    kind.run(pop, 1.0, rng=rng)
    first = 2.0 * (np.arange(n) + 1.0)
    assert pop.told.tolist() == first.tolist()  # the step's write, seen by the next tick
    assert pop.moved.tolist() == (2.0 * (first + 1.0)).tolist()
    assert pop.pos[:, 0].tolist() == (first + 2.0 * (first + 1.0)).tolist()
    # Every agent's step ran, whatever its tree returned: the ones that failed too.
    failed = ids % 3 == 0
    assert failed.sum() > 0 and (pop.moved[failed] == 2.0 * (first[failed] + 1.0)).all()
    assert (pop.u[~failed] != pop.v[~failed]).all()  # the step's draw counts on from the leaf's
    if mode == "debug":
        return
    # Compiled, one core and all cores draw the same as debug mode, bit for bit.
    again = DebugPlanner.population(n, moved=np.arange(n, dtype=float))
    rng = np.random.default_rng(3)
    for _ in range(2):
        DebugPlanner.run(again, 1.0, rng=rng)
    assert pop.u.tolist() == again.u.tolist() and pop.v.tolist() == again.v.tolist()


def test_step_none_in_a_subclass_drops_the_step_it_would_inherit(one_core):
    class Decider(Planner):  # the tree alone
        step = None

    pop = Decider.population(4)
    Decider.run(pop, 1.0, rng=np.random.default_rng(1))
    assert pop.plan.tolist() == [1.0] * 4 and pop.moved.tolist() == [0.0] * 4

    class Mover(agents.Agent):
        x: float = 0.0

        def step(self):
            self.x = 1.0

    class Still(Mover):
        step = None

    with pytest.raises(TypeError, match="Still has no step"):
        Still.run(Still.population(2))


def test_spawns_unknown_field_message_lists_only_the_sketchs_fields(one_core):
    pop = Base.population(2)
    with pytest.raises(
        ValueError, match=r"not fields of this population: \['pos', 'vel', 'which'\]"
    ):
        pop.spawn(1, nope=1)


def test_a_trees_cache_key_holds_how_a_leafs_return_is_checked():
    from kiln.agents import _compile

    assert f"_returns={_compile._RETURNS}" in _compile.fingerprint(Drone._step)
    assert "_returns=" not in (_compile.fingerprint(Swimmer._step) or "")


# --- the overlay: tree_view's nodes, counts and draw --------------------------------------


def layout(spec, depth=0):
    """``spec``'s nodes in pre-order as ``(depth, name)``, named as the class names them."""
    if spec[0] == "leaf":
        return ((depth, f"leaf_{spec[1]}"),)
    name = "Sequence" if spec[0] == "seq" else "Selector"
    return ((depth, name), *(n for child in spec[2] for n in layout(child, depth + 1)))


def watched(kind, pop, script, ticks, expected):
    """Runs the class tick by tick; asserts its view's counts are ``expected``'s, tick for tick.

    ``expected`` is (ticks, nodes, 3): what py_trees' nodes returned, counted (``node_counts``).
    """
    view = kind.tree_view(pop)
    for i, t in enumerate(ticks):
        kind.run(pop, t, script)
        np.testing.assert_array_equal(view.counts, expected[i], err_msg=f"tick {t}")
    return view


def py_counts(spec, script, uids, t0=0):
    """py_trees' per-node statuses for agents ``uids`` from tick ``t0``, counted per tick."""
    return node_counts(reference(spec, script, uids, t0=t0, nodes=True)[2])


@pytest.mark.parametrize("seed", range(0, 500, 25))
def test_overlay_of_random_trees_counts_what_py_trees_nodes_return_in_debug_mode(
    tmp_path, one_core, seed
):
    n = 12
    spec, script = random_case(seed, n)
    kind = scripted(tmp_path, spec, debug=True)
    pop = kind.population(n, uid=np.arange(n))
    view = watched(kind, pop, script, range(TICKS), py_counts(spec, script, range(n)))
    assert view.nodes == layout(spec)
    assert view.counts.sum() > 0


def wide_spec():
    """38 nodes, two words of the record: twelve Sequences of two leaves under a Selector.

    The four leaves (0 and 2 conditions) come back at several places, so what tells the
    places apart is which agents reach them.
    """
    seqs = [
        ("seq", i % 3 == 0, [("leaf", 2 * (i % 2), True), ("leaf", 2 * (i % 2) + 1, False)])
        for i in range(12)
    ]
    return ("sel", False, [*seqs, ("leaf", 1, False)])


# Not on all cores: each agent writes its own words of the record, from the same tick lines
# in prange as in range (the random trees check those on all cores), and that compile alone
# took 8 s.
@pytest.mark.parametrize("mode", ["one core", "debug"])
def test_overlay_of_a_tree_of_more_than_31_nodes(tmp_path, monkeypatch, mode):
    n = 40
    spec = wide_spec()
    rng = np.random.default_rng(5)
    script = random_scripts(rng, [True, False, True, False], n)
    kind = scripted(tmp_path, spec, debug=mode == "debug")
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if mode == "all cores" else 10**12)
    expected = py_counts(spec, script, range(n))
    pop = kind.population(n, uid=np.arange(n))
    view = watched(kind, pop, script, range(TICKS), expected)
    assert len(view.nodes) == 38
    assert view.counts[31:].sum() > 0  # the second word holds counts too


@pytest.mark.parametrize("nodes", [31, 32])
def test_overlay_keeps_31_nodes_to_a_word_in_debug_mode(tmp_path, nodes):
    """A word holds 31 nodes, so debug mode's Python ints stay within an int64.

    The last node returns RUNNING, the top bits of its word: at 32 nodes to a word, the 32nd
    node's RUNNING would be 3 << 62, past an int64, and debug mode's store would overflow.
    """
    ok = "ok, " * (nodes - 2)
    kind = load(
        tmp_path / f"wide_{nodes}.py",
        textwrap.dedent(
            f"""
            from kiln import agents

            class Scripted(agents.Agent, debug=True):
                @agents.leaf
                def ok(self):
                    return agents.SUCCESS

                @agents.leaf
                def last(self):
                    return agents.RUNNING

                tree = agents.Sequence({ok}last)
            """
        ),
    )
    n = 7
    pop = kind.population(n)
    view = kind.tree_view(pop)
    kind.run(pop)
    assert len(view.nodes) == nodes
    record = pop._kiln_nodes_Scripted
    assert record.dtype == np.int64 and record.shape == (n, -(-nodes // 31))
    assert (view.counts.sum(axis=1) == n).all()  # every agent reached every node
    assert view.counts[-1, agents.RUNNING] == n and view.counts[0, agents.RUNNING] == n


@pytest.mark.parametrize("debug", [True, pytest.param(False, marks=pytest.mark.slow)])
def test_overlay_counts_follow_kill_and_spawn(tmp_path, one_core, debug):
    n, k = 40, 6
    rng = np.random.default_rng(11)
    conditions = []
    spec = random_spec(rng, conditions)
    script = random_scripts(rng, conditions, n + k)
    kind = scripted(tmp_path, spec, debug)
    pop = kind.population(n, uid=np.arange(n))
    # py_trees runs each agent's tree on its own, so the survivors' are the first n's.
    _, _, first = reference(spec, script, range(n), nodes=True)
    view = watched(kind, pop, script, range(5), node_counts(first[:5]))
    keep = rng.random(n) < 0.5
    pop.kill(~keep)
    # Between runs, the counts are the survivors': each agent keeps what its tree returned.
    np.testing.assert_array_equal(view.counts, node_counts(first[4][keep]))
    pop.spawn(k, uid=np.arange(n, n + k))
    np.testing.assert_array_equal(view.counts, node_counts(first[4][keep]))  # newcomers: none
    # Newcomers start their trees at tick 5, beside the survivors' going on.
    expected = node_counts(first[5:][:, keep]) + py_counts(spec, script, range(n, n + k), t0=5)
    watched(kind, pop, script, range(5, TICKS), expected)
    assert view.counts[0].sum() == keep.sum() + k


def test_overlay_counts_agree_on_one_core_all_cores_and_in_debug_mode(monkeypatch):
    # Drone: is_kind, neighbours, steering, draws, memory and a halt hook that fires.
    seen = {}
    for name, kind, at in (
        ("one core", Drone, 10**12),
        ("all cores", Drone, 1),
        ("debug", DebugDrone, 10**12),
    ):
        monkeypatch.setattr(agent_module, "_CORES_FROM", at)
        pop = drones(kind, 600)
        view = kind.tree_view(pop)
        rng = np.random.default_rng(9)
        seen[name] = []
        for _ in range(12):
            pop.sense(10.0)
            out = kind.run(pop, 0.1, rng=rng)
            counts = view.counts
            assert counts[0].tolist() == np.bincount(out, minlength=3).tolist()  # the root
            seen[name].append(counts)
    assert len(Drone.tree_view(pop).nodes) == 11
    for name in ("all cores", "debug"):
        np.testing.assert_array_equal(seen[name], seen["one core"], err_msg=name)
    reached = np.array(seen["one core"]).sum(axis=(0, 2))
    assert (reached > 0).all()  # every node is reached at some tick


def test_overlay_of_another_tree_of_the_same_name_starts_at_zero(tmp_path, one_core):
    first = load(tmp_path / "first.py", DRONE.format(code=1), name="Drone")
    second = load(tmp_path / "second.py", DRONE.format(code=3), name="Drone")
    pop = first.population(2)
    first.run(pop)
    assert first.tree_view(pop).counts.sum() > 0
    view = second.tree_view(pop)
    assert view.counts.sum() == 0  # the record is first's: not read as second's
    second.run(pop)
    assert view.counts.sum() > 0
    assert first.tree_view(pop).counts.sum() == 0


@pytest.mark.parametrize("debug", [False, True])
def test_overlay_of_a_lone_leaf_an_empty_population_and_before_the_first_run(one_core, debug):
    lone = type("DebugLone", (Lone,), {}, debug=True) if debug else Lone
    pop = lone.population(3)
    view = lone.tree_view(pop)
    assert view.nodes == ((0, "only"),)
    assert view.counts.tolist() == [[0, 0, 0]]  # not run yet
    lone.run(pop)
    assert view.counts.tolist() == [[0, 0, 3]]
    with pytest.raises(ValueError, match="read-only"):
        view.counts[0, 0] = 1
    empty = lone.tree_view(lone.population(0))
    lone.run(empty.pop)
    assert empty.counts.tolist() == [[0, 0, 0]]
    made = agents.Population(2, count=np.zeros(2, int))  # made without the class
    view = lone.tree_view(made)
    assert view.counts.tolist() == [[0, 0, 0]]
    lone.run(made)
    assert view.counts.tolist() == [[0, 0, 2]]


@pytest.mark.kiln_messages
def test_overlay_of_a_class_without_a_tree_or_of_no_population_is_refused():
    with pytest.raises(TypeError, match="Swimmer has no tree to view"):
        Swimmer.tree_view(Swimmer.population(2))
    with raises_bad_type(TypeError, match="Lone.tree_view takes the agents", param="pop"):
        Lone.tree_view(np.zeros(3))


class OverlayScene(kiln.App):
    """Draws a panel at (40, 30) with ``panel(x, y)``, after ``before()`` if given."""

    def __init__(self, panel, before=None):
        self.panel, self.before = panel, before

    def draw(self):
        kiln.background(30, 30, 30)
        if self.before is not None:
            self.before()
        self.panel(40, 30)


class Pick(agents.Agent):
    pick: int = 0

    @agents.condition
    def first(self):
        return self.pick == 0

    @agents.leaf
    def busy(self):
        return agents.RUNNING if self.pick == 1 else agents.FAILURE

    @agents.leaf
    def rest(self):
        return agents.SUCCESS

    tree = agents.Selector(agents.Sequence(first, busy, memory=True), busy, rest)


# What Pick's tree returns for picks 0, 1, 2, ... (14, 13 and 13 agents of 40), worked out
# by hand: 0 passes first and fails busy, 1 runs the second busy, 2 fails both and rests.
PICK_NODES = (
    (0, "Selector"),
    (1, "Sequence"),
    (2, "first"),
    (2, "busy"),
    (1, "busy"),
    (1, "rest"),
)
PICK_COUNTS = [[0, 27, 13], [40, 0, 0], [26, 14, 0], [14, 0, 0], [27, 0, 13], [0, 27, 0]]


@pytest.mark.gpu
def test_overlay_of_a_class_tree_draws_its_nodes_and_counts(one_core):
    n = 40
    pop = Pick.population(n, pick=np.arange(n) % 3)
    view = Pick.tree_view(pop)
    Pick.run(pop)
    assert view.nodes == PICK_NODES
    assert view.counts.tolist() == PICK_COUNTS
    leaves = [False, False, True, True, True, True]
    counts = np.array(PICK_COUNTS)
    theirs = render_frames(
        OverlayScene(lambda x, y: overlay.draw(PICK_NODES, leaves, counts, x, y)),
        frames=2,
        size=(700, 360),
    )
    ours = render_frames(
        OverlayScene(view.draw, before=lambda: Pick.run(pop)), frames=2, size=(700, 360)
    )
    assert (theirs[..., :3] != (30, 30, 30)).any(axis=2).sum() > 1000  # the panel is drawn
    np.testing.assert_array_equal(ours, theirs)


# A tree's leaves, conditions and halt hooks are compiled as a step is: a local an if leaves
# unset on some path is refused on its line there too, and a raise or an assert keeps the
# loop on all cores.
class LeafSetsOnSomePaths(agents.Agent):
    x: float = 0.0

    @agents.leaf
    def go(self, dt):
        if self.id % 2 == 0:
            k = 1.0
        self.x += k  # here
        return agents.SUCCESS

    tree = agents.Sequence(go)


class HookSetsOnSomePaths(agents.Agent):
    x: float = 0.0

    def undo(self, dt):
        if self.id % 2 == 0:
            k = 1.0
        self.x -= k  # here

    @agents.leaf(halt=undo)
    def go(self, dt):
        return agents.RUNNING

    tree = agents.Sequence(go)


def here(kind: type) -> int:
    """The line of the class's source marked ``# here``."""
    lines, first = inspect.getsourcelines(kind)
    return first + next(k for k, text in enumerate(lines) if "# here" in text)


@pytest.mark.parametrize("debug", [False, True], ids=["compiled", "debug"])
@pytest.mark.parametrize(
    ("kind", "name"), [(LeafSetsOnSomePaths, "go"), (HookSetsOnSomePaths, "undo")],
    ids=["a leaf", "a halt hook"],
)  # fmt: skip
def test_a_leafs_local_an_if_may_leave_unset_is_refused_on_its_line(one_core, kind, name, debug):
    line = here(kind)
    again = type(kind.__name__, (kind,), {}, debug=debug)
    with pytest.raises(TypeError, match=rf"\.{name} .*line {line}: `[^`]+`: k may not be set here"):
        again.run(again.population(10), 0.5)


class LeafAsserts(agents.Agent):
    x: float = 0.0

    @agents.leaf
    def go(self, dt):
        assert self.id != 7_000  # here
        self.x += dt * self.id
        return agents.SUCCESS

    tree = agents.Sequence(go)


def test_a_leaf_that_asserts_runs_on_all_cores_and_says_its_line(monkeypatch):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1)
    monkeypatch.setattr(_compile, "CACHE", False)  # compiled here, where numba would warn
    debug = type("LeafAsserts", (LeafAsserts,), {}, debug=True)
    pops = [LeafAsserts.population(6_000), debug.population(6_000)]
    with warnings.catch_warnings():
        warnings.simplefilter("error", NumbaPerformanceWarning)
        LeafAsserts.run(pops[0], 0.5)
    debug.run(pops[1], 0.5)
    assert np.array_equal(pops[0].x, pops[1].x)
    line = here(LeafAsserts)
    with pytest.raises(AssertionError, match=rf"LeafAsserts.go .*line {line}: .*the assert failed"):
        LeafAsserts.run(LeafAsserts.population(8_000), 0.5)


class LeafAddsToAnArray(agents.Agent):
    x: float = 0.0

    @agents.leaf
    def go(self, grid):
        grid += 1.0  # here
        self.x += grid[0]
        return agents.SUCCESS

    tree = agents.Sequence(go)


def test_a_leaf_changing_an_array_passed_to_run_in_place_is_said_on_its_line(one_core):
    line = here(LeafAddsToAnArray)
    says = rf"LeafAddsToAnArray.go .*line {line}: `grid \+= 1.0[^`]*` changes all of grid in place"
    with pytest.raises(TypeError, match=says):
        LeafAddsToAnArray.run(LeafAddsToAnArray.population(10), np.zeros(3))
