"""The vectorized behaviour tree: composites, memory, halt, and agreement with py_trees."""

import math

import numpy as np
import py_trees
import pytest
from conftest import raises_bad_type

import kiln
from kiln import _state, agents
from kiln.agents import Selector, Sequence, Status, overlay
from kiln.testing import render_frames

F, S, R = Status.FAILURE, Status.SUCCESS, Status.RUNNING


class Pop:
    """A stand-in population: ``len()`` plus whatever fields a test's leaves read."""

    def __init__(self, n, **fields):
        self.n = n
        self.t = 0
        self.calls = []
        self.halts = []
        for name, value in fields.items():
            setattr(self, name, value)

    def __len__(self):
        return self.n


def act(name, *ticks):
    """A leaf returning ``ticks[t]`` at tick t (the last one after that).

    Each entry is a Status for every agent or a list with one Status per agent. Calls
    and halts are logged on the population as ``(name, agent indices)``.
    """

    def fn(pop, idx):
        assert idx.size > 0
        pop.calls.append((name, idx.tolist()))
        status = np.asarray(ticks[min(pop.t, len(ticks) - 1)])
        return status if status.ndim == 0 else status[idx]

    def halt(pop, idx):
        pop.halts.append((name, idx.tolist()))

    fn.__name__ = name
    return agents.leaf(fn, halt=halt)


def step(tree, pop):
    """Ticks once with fresh call and halt logs; returns the root statuses as a list."""
    pop.calls, pop.halts = [], []
    out = tree.tick()
    pop.t += 1
    return out.tolist()


def names(log):
    return [name for name, _ in log]


def test_status_members_and_values():
    assert [int(s) for s in (F, S, R)] == [0, 1, 2]
    assert issubclass(Status, int)


def test_sequence_stops_at_the_first_child_that_does_not_succeed():
    pop = Pop(3)
    tree = agents.Tree(pop, Sequence(act("a", S), act("b", F), act("c", S)))
    assert step(tree, pop) == [F, F, F]
    assert names(pop.calls) == ["a", "b"]

    pop = Pop(2)
    tree = agents.Tree(pop, Sequence(act("a", S), act("b", R), act("c", S)))
    assert step(tree, pop) == [R, R]
    assert names(pop.calls) == ["a", "b"]

    pop = Pop(2)
    tree = agents.Tree(pop, Sequence(act("a", S), act("b", S)))
    assert step(tree, pop) == [S, S]


def test_selector_stops_at_the_first_child_that_does_not_fail():
    pop = Pop(2)
    tree = agents.Tree(pop, Selector(act("a", F), act("b", S), act("c", S)))
    assert step(tree, pop) == [S, S]
    assert names(pop.calls) == ["a", "b"]

    pop = Pop(2)
    tree = agents.Tree(pop, Selector(act("a", F), act("b", R), act("c", S)))
    assert step(tree, pop) == [R, R]
    assert names(pop.calls) == ["a", "b"]

    pop = Pop(2)
    tree = agents.Tree(pop, Selector(act("a", F), act("b", F)))
    assert step(tree, pop) == [F, F]
    assert names(pop.calls) == ["a", "b"]


def test_empty_composites_succeed_and_fail_like_py_trees():
    pop = Pop(2)
    assert step(agents.Tree(pop, Sequence()), pop) == [S, S]
    assert step(agents.Tree(pop, Selector()), pop) == [F, F]


def test_sequence_without_memory_restarts_at_the_first_child():
    pop = Pop(1)
    tree = agents.Tree(pop, Sequence(act("guard", S), act("work", R, R, S)))
    assert step(tree, pop) == [R]
    assert step(tree, pop) == [R]
    assert names(pop.calls) == ["guard", "work"]
    assert step(tree, pop) == [S]
    assert names(pop.calls) == ["guard", "work"]


def test_sequence_with_memory_resumes_at_the_running_child():
    pop = Pop(1)
    tree = agents.Tree(pop, Sequence(act("a", S), act("b", R, R, S), act("c", S), memory=True))
    assert step(tree, pop) == [R]
    assert names(pop.calls) == ["a", "b"]
    assert step(tree, pop) == [R]
    assert names(pop.calls) == ["b"]
    assert step(tree, pop) == [S]
    assert names(pop.calls) == ["b", "c"]
    assert step(tree, pop) == [S]  # finished: the next tick starts at the first child again
    assert names(pop.calls) == ["a", "b", "c"]


def test_selector_with_memory_lets_the_running_child_finish():
    pop = Pop(1)
    tree = agents.Tree(pop, Selector(act("high", F, S), act("low", R, R, S), memory=True))
    assert step(tree, pop) == [R]
    assert step(tree, pop) == [R]
    assert names(pop.calls) == ["low"]
    assert pop.halts == []
    assert step(tree, pop) == [S]
    assert names(pop.calls) == ["low"]
    assert step(tree, pop) == [S]
    assert names(pop.calls) == ["high"]


def test_selector_without_memory_preempts_and_halts_the_running_child():
    pop = Pop(1)
    tree = agents.Tree(pop, Selector(act("high", F, S), act("low", R)))
    assert step(tree, pop) == [R]
    assert step(tree, pop) == [S]
    assert names(pop.calls) == ["high"]
    assert pop.halts == [("low", [0])]


def test_a_running_higher_priority_also_preempts():
    pop = Pop(1)
    tree = agents.Tree(pop, Selector(act("high", F, R), act("low", R)))
    step(tree, pop)
    assert step(tree, pop) == [R]
    assert pop.halts == [("low", [0])]
    step(tree, pop)
    assert pop.halts == []  # high keeps running; low is not running any more


def test_a_failing_guard_halts_the_running_step():
    pop = Pop(1)
    tree = agents.Tree(pop, Sequence(act("guard", S, F), act("work", R)))
    assert step(tree, pop) == [R]
    assert step(tree, pop) == [F]
    assert pop.halts == [("work", [0])]


def test_halt_resets_the_memory_of_the_preempted_branch():
    pop = Pop(1)
    chain = Sequence(act("a", S), act("b", R), act("c", S), memory=True)
    tree = agents.Tree(pop, Selector(act("alarm", F, S, F), chain))
    assert step(tree, pop) == [R]
    assert step(tree, pop) == [S]
    assert pop.halts == [("b", [0])]
    assert step(tree, pop) == [R]
    assert names(pop.calls) == ["alarm", "a", "b"]  # the chain starts over at a


def test_halt_reaches_only_the_running_leaf_through_nested_composites():
    pop = Pop(1)
    inner = Sequence(act("x", S), Selector(act("y", F), act("z", R)), memory=True)
    tree = agents.Tree(pop, Selector(act("alarm", F, S), Sequence(act("w", S), inner)))
    assert step(tree, pop) == [R]
    assert step(tree, pop) == [S]
    assert pop.halts == [("z", [0])]


def test_a_leaf_without_a_halt_hook_can_be_preempted():
    pop = Pop(1)
    plain = agents.leaf(lambda pop, idx: R)
    tree = agents.Tree(pop, Selector(act("high", F, S), plain))
    step(tree, pop)
    assert step(tree, pop) == [S]


def test_agents_take_different_branches_in_the_same_tick():
    pop = Pop(4)
    tree = agents.Tree(
        pop,
        Selector(
            Sequence(act("hungry", [S, F, S, F]), act("eat", [R, R, S, S])),
            act("wander", [S, R, S, F]),
        ),
    )
    assert step(tree, pop) == [R, R, S, F]
    assert pop.calls == [("hungry", [0, 1, 2, 3]), ("eat", [0, 2]), ("wander", [1, 3])]


def test_per_agent_preemption_halts_only_the_preempted_agents():
    pop = Pop(3)
    tree = agents.Tree(pop, Selector(act("high", F, [S, F, R]), act("low", R)))
    assert step(tree, pop) == [R, R, R]
    assert step(tree, pop) == [S, R, R]
    assert pop.halts == [("low", [0, 2])]
    assert pop.calls == [("high", [0, 1, 2]), ("low", [1])]


def test_a_leaf_is_never_called_without_agents():
    pop = Pop(2)
    tree = agents.Tree(pop, Selector(act("a", S), act("b", S)))
    step(tree, pop)
    assert names(pop.calls) == ["a"]
    empty = agents.Tree(Pop(0), act("a", S))
    assert empty.tick().shape == (0,)


def test_condition_turns_booleans_into_success_and_failure():
    pop = Pop(4, battery=np.array([0.1, 0.5, 0.15, 0.9]))

    @agents.condition
    def battery_low(pop, idx):
        return pop.battery[idx] < 0.2

    assert agents.Tree(pop, battery_low).tick().tolist() == [S, F, S, F]


def test_is_kind_compares_the_kind_column_with_the_kinds():
    pop = Pop(4, kind=np.array([0, 1, 1, 0]), kinds=("prey", "predator"))
    tree = agents.Tree(pop, agents.is_kind("predator"))
    assert tree.tick().tolist() == [F, S, S, F]
    assert tree.nodes == ((0, "is_kind('predator')"),)


def test_an_unknown_kind_raises_when_the_tree_is_built():
    pop = Pop(2, kind=np.array([0, 0]), kinds=("prey", "predator"))
    unreachable = Selector(act("a", S), agents.is_kind("plant"))
    with pytest.raises(ValueError, match="plant.*kinds"):
        agents.Tree(pop, unreachable)


def test_a_leaf_may_return_one_status_for_all_its_agents():
    pop = Pop(3)
    assert agents.Tree(pop, agents.leaf(lambda pop, idx: R)).tick().tolist() == [R, R, R]


def test_a_leaf_must_return_one_status_per_agent():
    pop = Pop(3)
    with pytest.raises(ValueError, match="one status per agent"):
        agents.Tree(pop, agents.leaf(lambda pop, idx: np.zeros(2, int))).tick()
    with pytest.raises(ValueError, match="must return Status values"):
        agents.Tree(pop, agents.leaf(lambda pop, idx: np.full(len(idx), 3))).tick()
    with pytest.raises(ValueError, match="must return Status values"):
        agents.Tree(pop, agents.leaf(lambda pop, idx: np.full(len(idx), 0.5))).tick()


@pytest.mark.parametrize(
    "value",
    [np.array([True, False, True]), np.array([1, 0, 1]), np.array([1, 0, 1], np.uint8), True],
)
def test_a_condition_accepts_booleans_or_zeros_and_ones(value):
    tree = agents.Tree(Pop(3), agents.condition(lambda pop, idx: value))
    assert tree.tick().tolist() == np.broadcast_to(np.asarray(value, int), (3,)).tolist()


@pytest.mark.parametrize(
    "value",
    [None, np.array([0.5, 0.0, 1.0]), np.array([1, 0, 2]), Status.RUNNING, np.array([0, -1, 1])],
)
def test_a_condition_rejects_anything_but_booleans(value):
    tree = agents.Tree(Pop(3), agents.condition(lambda pop, idx: value))
    with pytest.raises(ValueError, match="condition .* booleans"):
        tree.tick()


def test_a_plain_leaf_rejects_booleans_and_points_to_condition():
    tree = agents.Tree(Pop(3), agents.leaf(lambda pop, idx: np.ones(len(idx), bool)))
    with pytest.raises(ValueError, match="@agents.condition"):
        tree.tick()


def test_a_root_leaf_cannot_change_the_trees_indices():
    def scribble(pop, idx):
        idx[0] = 2
        return S

    pop = agents.Population(3)
    tree = agents.Tree(pop, agents.leaf(scribble))
    with pytest.raises(ValueError, match="read-only"):
        tree.tick()
    pop.kill([2])
    with pytest.raises(ValueError, match="read-only"):
        tree.tick()
    pop.spawn(1)
    with pytest.raises(ValueError, match="read-only"):
        tree.tick()


def test_nodes_must_be_tree_nodes():
    with raises_bad_type(TypeError, match="agents.leaf"):
        Sequence(lambda pop, idx: S)
    with raises_bad_type(TypeError, match="agents.leaf", param="root"):
        agents.Tree(Pop(1), lambda pop, idx: S)


def test_names_reach_tree_nodes():
    pop = Pop(2, kind=np.array([0, 1]), kinds=("prey", "predator"))

    @agents.condition(name="low battery?")
    def battery_low(pop, idx):
        return np.ones(len(idx), bool)

    @agents.leaf(name="go home")
    def fly_home(pop, idx):
        return S

    @agents.leaf(name="with a hook", halt=lambda pop, idx: None)
    def charge(pop, idx):
        return S

    root = Selector(
        Sequence(agents.is_kind("predator", name="hunter?"), battery_low, name="guard"),
        Sequence(fly_home, charge, memory=True, name="return"),
        name="brain",
    )
    tree = agents.Tree(pop, root)
    assert tree.nodes == (
        (0, "brain"),
        (1, "guard"),
        (2, "hunter?"),
        (2, "low battery?"),
        (1, "return"),
        (2, "go home"),
        (2, "with a hook"),
    )
    assert repr(root) == "<brain memory=False of 2>"
    assert tree.tick().tolist() == [S, S]  # a name changes nothing else


def test_names_default_to_what_they_were():
    def fly_home(pop, idx):
        return S

    pop = Pop(1, kind=np.array([0]), kinds=("prey",))
    tree = agents.Tree(
        pop,
        Selector(
            Sequence(agents.is_kind("prey"), agents.leaf(fly_home), agents.condition(fly_home)),
            Selector(),
        ),
    )
    assert tree.nodes == (
        (0, "Selector"),
        (1, "Sequence"),
        (2, "is_kind('prey')"),
        (2, "fly_home"),
        (2, "fly_home"),
        (1, "Selector"),
    )


def test_a_name_set_on_a_node_after_the_tree_is_built_is_not_seen():
    pop = Pop(1)
    node = act("a", S)
    tree = agents.Tree(pop, Sequence(node))
    node.name = "renamed"
    assert tree.nodes == ((0, "Sequence"), (1, "a"))
    assert agents.Tree(pop, Sequence(node)).nodes == ((0, "Sequence"), (1, "renamed"))


@pytest.mark.parametrize("bad", [3, b"x", ["a"], 1.5])
def test_a_name_must_be_a_str(bad):
    fn = act("a", S)
    with raises_bad_type(TypeError, match="name", param="name"):
        Sequence(fn, name=bad)
    with raises_bad_type(TypeError, match="name", param="name"):
        Selector(fn, name=bad)
    with raises_bad_type(TypeError, match="name", param="name"):
        agents.leaf(lambda pop, idx: S, name=bad)
    with raises_bad_type(TypeError, match="name", param="name"):
        agents.leaf(name=bad)(lambda pop, idx: S)
    with raises_bad_type(TypeError, match="name", param="name"):
        agents.condition(lambda pop, idx: True, name=bad)
    with raises_bad_type(TypeError, match="name", param="name"):
        agents.condition(name=bad)(lambda pop, idx: True)
    with raises_bad_type(TypeError, match="name", param="name"):
        agents.is_kind("prey", name=bad)


def test_a_name_must_not_be_empty():
    with pytest.raises(ValueError, match="name"):
        Sequence(name="")
    with pytest.raises(ValueError, match="name"):
        agents.leaf(lambda pop, idx: S, name="")


def test_a_name_is_keyword_only():
    with pytest.raises(TypeError):
        agents.leaf(lambda pop, idx: S, None, "x")
    with pytest.raises(TypeError):
        agents.condition(lambda pop, idx: True, "x")
    with pytest.raises(TypeError):
        agents.is_kind("prey", "x")


def test_counts_hold_last_ticks_statuses_per_node():
    pop = Pop(4)
    tree = agents.Tree(
        pop, Selector(act("a", [S, F, F, F], F), act("b", [S, R, F, S], [S, S, S, S]))
    )
    assert tree.nodes == ((0, "Selector"), (1, "a"), (1, "b"))
    tree.tick()
    pop.t += 1
    assert tree.counts.tolist() == [[1, 2, 1], [3, 1, 0], [1, 1, 1]]
    tree.tick()
    assert tree.counts.tolist() == [[0, 4, 0], [4, 0, 0], [0, 4, 0]]
    with pytest.raises(ValueError):
        tree.counts[0, 0] = 1


def test_a_node_may_appear_twice_with_separate_state():
    pop = Pop(1)
    chain = Sequence(act("go", S), act("work", R, S, R), memory=True)
    tree = agents.Tree(pop, Sequence(chain, chain))
    assert step(tree, pop) == [R]
    # The first chain resumes at work; the second, which never ran, starts at go.
    assert step(tree, pop) == [S]
    assert names(pop.calls) == ["work", "go", "work"]
    assert tree.counts[:, 1].tolist() == [1, 1, 0, 1, 1, 1, 1]
    assert step(tree, pop) == [R]
    assert names(pop.calls) == ["go", "work"]


def test_a_population_without_ids_must_keep_its_size():
    pop = Pop(3)
    tree = agents.Tree(pop, act("a", S))
    pop.n = 2
    with pytest.raises(RuntimeError, match="agents.Population"):
        tree.tick()


def test_a_population_that_reorders_its_agents_is_refused():
    pop = Pop(3, id=np.array([0, 1, 2]))
    tree = agents.Tree(pop, act("a", S))
    pop.id = np.array([1, 0, 2])
    with pytest.raises(RuntimeError, match="changed order"):
        tree.tick()


# Random trees, scripted leaves, and py_trees as the reference.

TICKS = 24


def random_spec(rng, leaves, depth=0, max_depth=4):
    """A random tree: ("seq"|"sel", memory, children) or ("leaf", number, is_condition)."""
    if depth > 0 and (depth == max_depth or rng.random() < 0.25 + 0.15 * depth):
        leaves.append(bool(rng.random() < 0.3))
        return ("leaf", len(leaves) - 1, leaves[-1])
    kids = [random_spec(rng, leaves, depth + 1, max_depth) for _ in range(rng.integers(1, 5))]
    return ("seq" if rng.random() < 0.5 else "sel", bool(rng.random() < 0.5), kids)


def random_scripts(rng, conditions, n):
    """Per leaf, per tick, per agent statuses: sticky, so RUNNING comes in runs."""
    shape = (len(conditions), n)
    cond = np.array(conditions, bool)[:, None]
    script = np.empty((len(conditions), TICKS, n), np.int8)
    status = np.where(cond, rng.integers(0, 2, shape), rng.integers(0, 3, shape))
    for t in range(TICKS):
        fresh = np.where(cond, rng.integers(0, 2, shape), rng.choice(3, shape, p=[0.3, 0.3, 0.4]))
        status = np.where(rng.random(shape) < 0.55, status, fresh)
        script[:, t] = status
    return script


class Agents(Pop):
    """Agents whose leaves read ``script[leaf, t, uid]`` and log what happens to them."""

    def __init__(self, script, uid, t=0):
        super().__init__(len(uid), script=script, uid=np.asarray(uid), t=t)
        self.log = []

    def __len__(self):
        return len(self.uid)


def population(script, uids, t=0):
    """A real ``agents.Population`` that the ``kiln_tree`` leaves can run, like ``Agents``.

    Its ``uid`` field is each agent's column of the script, carried through kill and spawn.
    """
    pop = agents.Population(len(uids), uid=np.asarray(uids))
    pop.script, pop.t, pop.log = script, t, []
    return pop


def kiln_tree(spec):
    kind = spec[0]
    if kind == "leaf":
        no, is_condition = spec[1], spec[2]

        def fn(pop, idx):
            uid = pop.uid[idx]
            pop.log.extend((pop.t, int(a), "call", no) for a in uid)
            status = pop.script[no, pop.t, uid]
            return status.astype(bool) if is_condition else status

        def halt(pop, idx):
            pop.log.extend((pop.t, int(a), "halt", no) for a in pop.uid[idx])

        return agents.condition(fn) if is_condition else agents.leaf(fn, halt=halt)
    composite = Sequence if kind == "seq" else Selector
    return composite(*(kiln_tree(c) for c in spec[2]), memory=spec[1])


PY_STATUS = {
    py_trees.common.Status.FAILURE: F,
    py_trees.common.Status.SUCCESS: S,
    py_trees.common.Status.RUNNING: R,
}
TO_PY = {v: k for k, v in PY_STATUS.items()}


class Scripted(py_trees.behaviour.Behaviour):
    """A py_trees leaf replaying one agent's script; logs updates and halts of a RUNNING leaf."""

    def __init__(self, no, agent, clock, script, log):
        super().__init__(f"leaf{no}")
        self.no, self.agent, self.clock, self.script, self.log = no, agent, clock, script, log

    def update(self):
        self.log.append((self.clock[0], self.agent, "call", self.no))
        return TO_PY[Status(self.script[self.no, self.clock[0], self.agent])]

    def terminate(self, new_status):
        if new_status == py_trees.common.Status.INVALID and self.status == R_PY:
            self.log.append((self.clock[0], self.agent, "halt", self.no))


R_PY = py_trees.common.Status.RUNNING


def py_tree(spec, agent, clock, script, log):
    if spec[0] == "leaf":
        return Scripted(spec[1], agent, clock, script, log)
    composite = py_trees.composites.Sequence if spec[0] == "seq" else py_trees.composites.Selector
    kids = [py_tree(c, agent, clock, script, log) for c in spec[2]]
    return composite(spec[0], memory=spec[1], children=kids)


def reference(spec, script, uids, t0=0, ticks=TICKS):
    """Runs one py_trees tree per agent; returns root statuses (ticks, agents) and the log."""
    clock, log = [t0], []
    roots = [py_tree(spec, int(a), clock, script, log) for a in uids]
    statuses = np.empty((ticks - t0, len(uids)), np.int8)
    for t in range(t0, ticks):
        clock[0] = t
        for j, root in enumerate(roots):
            root.tick_once()
            statuses[t - t0, j] = PY_STATUS[root.status]
    return statuses, log


def by_agent_tick(log):
    """Groups a log into ``{(t, agent): [(event, leaf), ...]}``, keeping each group's order."""
    out = {}
    for t, a, event, no in log:
        out.setdefault((t, a), []).append((event, no))
    return out


def test_random_trees_match_py_trees():
    n = 12
    halted = preempting = 0
    for seed in range(500):
        rng = np.random.default_rng(seed)
        conditions = []
        spec = random_spec(rng, conditions)
        script = random_scripts(rng, conditions, n)

        pop = Agents(script, np.arange(n))
        tree = agents.Tree(pop, kiln_tree(spec))
        statuses = np.empty((TICKS, n), np.int8)
        for t in range(TICKS):
            pop.t = t
            statuses[t] = tree.tick()

        expected, log = reference(spec, script, range(n))
        np.testing.assert_array_equal(statuses, expected, err_msg=f"seed {seed}: {spec}")
        assert by_agent_tick(pop.log) == by_agent_tick(log), f"seed {seed}: {spec}"
        halts = sum(e[2] == "halt" for e in log)
        halted += halts
        preempting += halts > 0
    # The random trees exercise preemption often, not just occasionally.
    assert preempting > 100 and halted > 1000


def run_ticks(tree, pop, ticks):
    out = []
    for t in ticks:
        pop.t = t
        out.append(tree.tick().copy())
    return np.array(out)


@pytest.mark.parametrize("seed", range(40))
def test_killing_half_matches_a_population_of_the_survivors(seed):
    rng = np.random.default_rng(1000 + seed)
    n, kill_at = 40, 9
    conditions = []
    spec = random_spec(rng, conditions)
    script = random_scripts(rng, conditions, n)
    keep = rng.random(n) < 0.5

    pop = population(script, np.arange(n))
    tree = agents.Tree(pop, kiln_tree(spec))
    before = run_ticks(tree, pop, range(kill_at))
    pop.kill(~keep)  # the tree sees it at its next tick
    after = run_ticks(tree, pop, range(kill_at, TICKS))

    survivors = Agents(script, np.flatnonzero(keep))
    fresh = agents.Tree(survivors, kiln_tree(spec))
    expected = run_ticks(fresh, survivors, range(TICKS))
    np.testing.assert_array_equal(before[:, keep], expected[:kill_at])
    np.testing.assert_array_equal(after, expected[kill_at:])
    kept = set(np.flatnonzero(keep).tolist())
    assert by_agent_tick(e for e in pop.log if e[1] in kept) == by_agent_tick(survivors.log)


def test_killing_half_cuts_into_running_agents():
    # Over the seeds above, some survivors are mid-run when half the agents die; if the
    # tree mixed agents up, the survivors' resumed children would differ from the fresh run.
    running = 0
    for seed in range(40):
        rng = np.random.default_rng(1000 + seed)
        conditions = []
        spec = random_spec(rng, conditions)
        script = random_scripts(rng, conditions, 40)
        keep = rng.random(40) < 0.5
        pop = Agents(script, np.arange(40))
        tree = agents.Tree(pop, kiln_tree(spec))
        last = run_ticks(tree, pop, range(9))[-1]
        running += int((last[keep] == R).sum())
    assert running > 100


@pytest.mark.parametrize("seed", range(40))
def test_spawned_agents_start_fresh(seed):
    rng = np.random.default_rng(2000 + seed)
    n, k, grow_at = 20, 15, 7
    conditions = []
    spec = random_spec(rng, conditions)
    script = random_scripts(rng, conditions, n + k)

    pop = population(script, np.arange(n))
    tree = agents.Tree(pop, kiln_tree(spec))
    before = run_ticks(tree, pop, range(grow_at))
    pop.spawn(k, uid=np.arange(n, n + k))
    after = run_ticks(tree, pop, range(grow_at, TICKS))

    old = Agents(script, np.arange(n))
    expected_old = run_ticks(agents.Tree(old, kiln_tree(spec)), old, range(TICKS))
    new = Agents(script, np.arange(n, n + k))
    expected_new = run_ticks(agents.Tree(new, kiln_tree(spec)), new, range(grow_at, TICKS))
    np.testing.assert_array_equal(before, expected_old[:grow_at])
    np.testing.assert_array_equal(after[:, :n], expected_old[grow_at:])
    np.testing.assert_array_equal(after[:, n:], expected_new)


@pytest.mark.parametrize("seed", range(40))
def test_a_kill_and_a_spawn_in_one_step_keep_every_agent_its_own_state(seed):
    # Killing one agent and spawning one leaves len(pop) unchanged. The tree must still
    # follow the ids: survivors keep their running children, though they moved down one
    # index, and the newcomer starts fresh instead of inheriting a dead agent's state.
    rng = np.random.default_rng(3000 + seed)
    n, at = 12, 9
    conditions = []
    spec = random_spec(rng, conditions)
    script = random_scripts(rng, conditions, n + 1)

    pop = population(script, np.arange(n))
    tree = agents.Tree(pop, kiln_tree(spec))
    before = run_ticks(tree, pop, range(at))
    running = np.flatnonzero(before[-1] == R)
    victim = int(running[0]) if running.size else 0  # a running agent, if any
    pop.kill([victim])
    pop.spawn(1, uid=n)
    assert len(pop) == n
    pop.log = []
    after = run_ticks(tree, pop, range(at, TICKS))

    survivors = np.delete(np.arange(n), victim)
    old = population(script, np.arange(n))
    expected_old = run_ticks(agents.Tree(old, kiln_tree(spec)), old, range(TICKS))
    new = population(script, [n], t=at)
    expected_new = run_ticks(agents.Tree(new, kiln_tree(spec)), new, range(at, TICKS))
    np.testing.assert_array_equal(after[:, : n - 1], expected_old[at:, survivors])
    np.testing.assert_array_equal(after[:, n - 1], expected_new[:, 0])
    kept = set(survivors.tolist())
    assert by_agent_tick(e for e in pop.log if e[1] in kept) == by_agent_tick(
        e for e in old.log if e[1] in kept and e[0] >= at
    )
    assert by_agent_tick(e for e in pop.log if e[1] == n) == by_agent_tick(new.log)


# --- the overlay: Tree.draw -------------------------------------------------------------------

GROUND = (30, 30, 30)  # a mid grey, so the panel's shadow shows as a change too
WINDOW = (700, 360)


class Scene(kiln.App):
    """Ticks a tree, then draws it at (40, 30) after a probe rectangle the caller sets up."""

    def __init__(self, tree=None, probe=False):
        self.tree = tree
        self.probe = probe
        self.after = None

    def draw(self):
        kiln.background(*GROUND)
        if self.tree is not None:
            self.tree.tick()
            kiln.fill(10, 200, 30, 128)
            kiln.blend(kiln.Blend.ADD)
            kiln.translate(0, 0)
            before = (kiln.current_style(), _state.renderer.matrix)
            self.tree.draw(40, 30)
            self.after = (kiln.current_style(), _state.renderer.matrix)
            self.before = before
        if self.probe:
            # Drawn after the overlay with whatever colour and blend it left behind.
            kiln.fill(10, 200, 30, 128)
            kiln.blend(kiln.Blend.ADD)
            kiln.rect(560, 250, 60, 60)


def overlay_leaf(status):
    """A leaf that gives every agent ``status``."""

    @agents.leaf
    def act(pop, idx):
        return status

    return act


def overlay_tree(status, n=40):
    return agents.Tree(agents.Population(n), overlay_leaf(status))


def render(app):
    return render_frames(app, frames=2, size=WINDOW)


def changed(pixels):
    """The pixels that are not the ground, as an (n, 2) array of (row, column)."""
    return np.argwhere((pixels[..., :3] != GROUND).any(axis=2))


def near(pixels, rgb, tolerance=40):
    """How many pixels are within ``tolerance`` of ``rgb`` in every channel."""
    return int((np.abs(pixels[..., :3].astype(int) - rgb) <= tolerance).all(axis=2).sum())


@pytest.mark.gpu
def test_overlay_draws_inside_its_box():
    pop = agents.Population(40)
    root = agents.Selector(
        agents.Sequence(overlay_leaf(Status.FAILURE), overlay_leaf(Status.SUCCESS)),
        overlay_leaf(Status.RUNNING),
    )
    tree = agents.Tree(pop, root)
    pixels = render(Scene(tree))
    rows, cols = changed(pixels).T
    n = len(tree.nodes)
    height = overlay.HEADER + overlay.ROW * n + overlay.PAD - 4
    # The panel and its shadow (up to 10 points out, 8 down) and nothing else.
    assert rows.min() >= 30 - 10 and cols.min() >= 40 - 10
    assert rows.max() <= 30 + height + 10 + 8
    assert cols.max() < 40 + 460  # a compact panel, not the window's width
    # Its body is really there: the dark panel fill covers the middle of the box.
    assert pixels[30 + height // 2, 40 + 8, :3].tolist() != list(GROUND)
    assert 30 + height + 18 < WINDOW[1]  # the box fits the window, so the test means something


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("status", "ink", "others"),
    [
        (Status.RUNNING, overlay.INK[1], (overlay.INK[0], overlay.INK[2])),
        (Status.SUCCESS, overlay.INK[0], (overlay.INK[1], overlay.INK[2])),
        (Status.FAILURE, overlay.INK[2], (overlay.INK[0], overlay.INK[1])),
    ],
)
def test_overlay_shows_the_colour_of_what_the_agents_returned(status, ink, others):
    # Below the header, whose column names are in all three inks.
    pixels = render(Scene(overlay_tree(status)))[30 + overlay.HEADER :]
    # A bar of the status's colour, 40 points wide and 4 tall, and a count in the same ink.
    assert near(pixels, ink) > 100
    for other in others:
        assert near(pixels, other) < 20  # at most the antialiased edge of some text


@pytest.mark.gpu
def test_overlay_bar_follows_the_shares_of_the_agents():
    @agents.leaf
    def half(pop, idx):
        return np.where(idx < 10, Status.SUCCESS, Status.RUNNING)  # 10 succeed, 30 run

    tree = agents.Tree(agents.Population(40), half)
    pixels = render(Scene(tree))
    # The one node's bar is a 40-point strip; find its row by the RUNNING colour.
    running = np.argwhere((np.abs(pixels[..., :3].astype(int) - overlay.INK[1]) <= 24).all(axis=2))
    row = np.bincount(running[:, 0]).argmax()
    strip = pixels[row, :, :3].astype(int)
    green = np.flatnonzero((np.abs(strip - overlay.INK[0]) <= 24).all(axis=1))
    orange = np.flatnonzero((np.abs(strip - overlay.INK[1]) <= 24).all(axis=1))
    bar_green = green[green < orange.min() + 4]  # the bar's green, not a count's digits
    assert 8 <= len(bar_green) <= 12  # a quarter of 40 points
    assert orange[(orange >= bar_green.max()) & (orange <= bar_green.max() + 31)].size >= 28


@pytest.mark.gpu
def test_overlay_counts_are_live():
    pop = agents.Population(40)
    tree = agents.Tree(pop, overlay_leaf(Status.RUNNING))
    before = render(Scene(tree))
    pop.kill(np.arange(30))  # ten agents left: the count, "40" to "10", changes
    after = render(Scene(tree))
    assert (before != after).any()
    assert tree.counts[0].tolist() == [0, 0, 10]


@pytest.mark.gpu
def test_overlay_leaves_the_callers_style_matrix_and_blending_alone():
    tree = overlay_tree(Status.RUNNING)
    app = Scene(tree, probe=True)
    with_overlay = render(app)
    assert app.after == app.before  # colour, blend mode, line width, matrix, stack depth
    plain = render(Scene(None, probe=True))
    # The probe rectangle, drawn after the overlay, looks as it does without the overlay.
    np.testing.assert_array_equal(with_overlay[250:310, 560:620], plain[250:310, 560:620])


class InkedScene(Scene):
    """Scene with a wide red stroke and a blue tint set before the overlay."""

    def draw(self):
        kiln.stroke(255, 0, 0, width=6)
        kiln.tint(0, 0, 255)
        super().draw()
        kiln.stroke(None)
        kiln.tint(255)


@pytest.mark.gpu
def test_overlay_ignores_the_callers_stroke_and_tint():
    plain = render(Scene(overlay_tree(Status.SUCCESS)))
    inked = render(InkedScene(overlay_tree(Status.SUCCESS)))
    assert np.array_equal(plain, inked)


@pytest.mark.gpu
def test_overlay_of_an_empty_population_and_a_lone_leaf_draws():
    empty = agents.Tree(agents.Population(0), overlay_leaf(Status.SUCCESS))
    pixels = render(Scene(empty))
    assert len(changed(pixels)) > 1000
    assert near(pixels, overlay.INK[0]) == 0  # nothing to count, no colour


@pytest.mark.gpu
def test_overlay_is_wider_for_longer_names():
    def tree(name):
        def fn(pop, idx):
            return Status.RUNNING

        fn.__name__ = name
        return agents.Tree(agents.Population(5), agents.leaf(fn))

    short = changed(render(Scene(tree("go"))))[:, 1].max()
    long = changed(render(Scene(tree("wander_toward_the_far_goal"))))[:, 1].max()
    assert long > short + 60


@pytest.mark.gpu
def test_overlay_shows_a_node_name():
    def tree(**kw):
        return agents.Tree(agents.Population(5), agents.leaf(lambda pop, idx: Status.RUNNING, **kw))

    plain = changed(render(Scene(tree())))[:, 1].max()  # "<lambda>"
    named = changed(render(Scene(tree(name="wander_toward_the_far_goal"))))[:, 1].max()
    assert named > plain + 60


@pytest.mark.gpu
def test_overlay_cuts_long_names_short():
    def tree(name):
        def fn(pop, idx):
            return Status.RUNNING

        fn.__name__ = name
        return agents.Tree(agents.Population(5), agents.leaf(fn))

    long = tree("wander_toward_the_far_away_goal_and_then_some_" * 3)
    assert max(len(name) for _, name in long.nodes) > 100  # the tree keeps the whole name
    pixels = render_frames(Scene(long), frames=2, size=(1000, 200))
    cols = changed(pixels)[:, 1]
    # The name column ends at NAME_MAX, then the bar and three counts, and the shadow.
    assert cols.max() < 40 + overlay.NAME_MAX + 260
    # A name that fits is left alone: a short one gives a narrower panel than a cut one.
    short = changed(render_frames(Scene(tree("go")), frames=2, size=(1000, 200)))[:, 1].max()
    assert short < cols.max() - 100


@pytest.mark.gpu
def test_overlay_counts_draw_their_digits():
    def render_count(n):
        return render(Scene(overlay_tree(Status.RUNNING, n)))

    ten, eleven = render_count(10), render_count(11)
    rows, cols = np.argwhere((ten != eleven).any(axis=2)).T
    assert len(rows) > 20  # "10" and "11" are different pictures
    # The only difference is the RUNNING count of the one node, in the panel's right half.
    top = 30 + overlay.HEADER
    assert top <= rows.min() and rows.max() < top + overlay.ROW
    box = changed(ten)[:, 1]
    assert cols.min() > (box.min() + box.max()) / 2
    # What changed is ink in the RUNNING colour: the digits.
    digits = eleven[top : top + overlay.ROW, cols.min() : cols.max() + 1]
    assert near(digits, overlay.INK[1], 60) > 20


class Distorted(kiln.App):
    """Draws the overlay under a rotated, scaled caller matrix, or inside an Fbo."""

    def __init__(self, tree, fbo):
        self.tree = tree
        self.fbo = fbo

    def setup(self):
        self.canvas = kiln.Fbo(*WINDOW) if self.fbo else None

    @staticmethod
    def state():
        return (kiln.current_style(), _state.renderer.matrix)

    def draw(self):
        kiln.background(*GROUND)
        self.tree.tick()
        with kiln.transform():
            kiln.translate(300, 100)
            kiln.rotate(math.radians(12))
            kiln.scale(1.25, 1.25)
            kiln.fill(10, 200, 30, 128)
            kiln.blend(kiln.Blend.MULTIPLY)
            before = self.state()
            if self.canvas is None:
                self.tree.draw(0, 0)
                self.same = before == self.state()
            else:
                with self.canvas:
                    kiln.background(*GROUND)
                    inside = self.state()
                    self.tree.draw(40, 30)
                    self.same = inside == self.state()
                kiln.blend(kiln.Blend.ALPHA)
                kiln.tint(255)
                self.canvas.draw(0, 0)


@pytest.mark.gpu
@pytest.mark.parametrize("fbo", [False, True])
def test_overlay_under_a_rotated_scaled_matrix_and_inside_an_fbo(fbo):
    app = Distorted(overlay_tree(Status.RUNNING), fbo)
    pixels = render(app)
    assert app.same  # the caller's style and matrix come back as they were
    assert near(pixels, overlay.INK[1], 30) > 100  # the panel and its bar drew
    if not fbo:
        # Rotated by 12 degrees, a panel 500 wide stands over 100 points taller than upright.
        rows, _ = changed(pixels).T
        assert rows.max() - rows.min() > 150
