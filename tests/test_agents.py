"""kiln.agents: the population (ids, kinds, intent), senses, steering and determinism."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

import kiln
from kiln import _state, agents, utils
from kiln.agents import grid
from kiln.testing import drain_calls, render_frames


@pytest.fixture
def clock(monkeypatch):
    """Kiln's clock, set by hand: ``clock[0]`` is the elapsed time in seconds."""
    now = [0.0]
    monkeypatch.setattr(_state, "start_time", 0.0)
    monkeypatch.setattr(utils, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    return now


# The population.


def test_population_starts_with_zeros_ids_and_the_first_kind():
    pop = agents.Population(4, dim=3)
    assert len(pop) == 4 and pop.dim == 3
    for a in (pop.pos, pop.vel):
        assert a.shape == (4, 3) and a.dtype == np.float64 and not a.any()
    assert pop.id.tolist() == [0, 1, 2, 3] and pop.id.dtype == np.int64
    assert pop.kind.tolist() == [0, 0, 0, 0]
    assert pop.kinds == ("agent",) and pop.intent == () and pop.senses is None


def test_fields_keep_their_shape_and_dtype_through_spawn_and_kill():
    n = 5
    pop = agents.Population(
        n,
        battery=1.0,
        home=np.arange(10.0).reshape(5, 2),
        mode=np.arange(5, dtype=np.int8),
        lit=np.ones(5, bool),
        patch=np.zeros((5, 2, 3), np.uint8),
    )
    assert pop.battery.tolist() == [1.0] * 5
    new = pop.spawn(2, battery=0.5, home=(7, 7), patch=9)
    assert new.tolist() == [5, 6]
    assert pop.battery.tolist() == [1.0] * 5 + [0.5, 0.5]
    assert pop.home[5:].tolist() == [[7, 7], [7, 7]]
    assert pop.mode.dtype == np.int8 and pop.mode[5:].tolist() == [0, 0]
    assert pop.lit.dtype == bool and pop.lit[5:].tolist() == [False, False]
    assert pop.patch.shape == (7, 2, 3) and (pop.patch[5:] == 9).all()
    pop.kill(np.array([True, False, True, False, False, True, False]))
    assert pop.id.tolist() == [1, 3, 4, 6]
    assert pop.mode.tolist() == [1, 3, 4, 0]
    assert pop.home[:3, 0].tolist() == [2, 6, 8]
    assert pop.patch.shape == (4, 2, 3)


def test_kinds_by_index_by_name_or_a_name_per_agent():
    pop = agents.Population(3, kinds=("prey", "predator"), kind="predator")
    assert pop.kind.tolist() == [1, 1, 1]
    pop = agents.Population(3, kinds=("prey", "predator"), kind=["prey", "predator", "prey"])
    assert pop.kind.tolist() == [0, 1, 0]
    pop = agents.Population(2, kinds=("prey", "predator"), kind=np.array([1, 0]))
    assert pop.kind.tolist() == [1, 0]
    pop.spawn(2, kind="predator")
    pop.spawn(1)
    assert pop.kind.tolist() == [1, 0, 1, 1, 0]
    with pytest.raises(ValueError, match="not kinds"):
        pop.spawn(1, kind="wolf")
    with pytest.raises(ValueError, match="indices"):
        agents.Population(2, kinds=("a", "b"), kind=2)


@pytest.mark.parametrize(
    "args, fields, match",
    [
        ((3,), {"battery": np.ones(4)}, "first axis of 3"),
        ((3,), {"pos": np.zeros((3, 3))}, r"shape \(3, 2\)"),
        ((3,), {"id": np.arange(3)}, "ids are given"),
        ((3,), {"kill": np.ones(3)}, "Population attribute"),
        ((3,), {"senses": np.ones(3)}, "Population attribute"),
        ((3,), {"_secret": np.ones(3)}, "identifier"),
        ((-1,), {}, "n >= 0"),
        ((3, 0), {}, "dim >= 1"),
    ],
)
def test_bad_populations_raise(args, fields, match):
    with pytest.raises(ValueError, match=match):
        agents.Population(*args, **fields)


def test_bad_kinds_and_intent_raise():
    with pytest.raises(ValueError, match="distinct"):
        agents.Population(2, kinds=())
    with pytest.raises(ValueError, match="distinct"):
        agents.Population(2, kinds=("a", "a"))
    with pytest.raises(ValueError, match="twice"):
        agents.Population(2, intent=("goal", "goal"))
    with pytest.raises(ValueError, match="simulation's own state"):
        agents.Population(2, intent=("pos",))


def test_assigning_a_field_checks_its_shape():
    pop = agents.Population(3, battery=np.ones(3))
    pop.vel = pop.vel + 1.0
    assert pop.vel.tolist() == [[1.0, 1.0]] * 3
    with pytest.raises(ValueError, match=r"pop.battery\[:\] = "):
        pop.battery = 0.5
    with pytest.raises(ValueError, match="needs shape"):
        pop.pos = np.zeros((2, 2))
    with pytest.raises(AttributeError):
        pop.id = np.arange(3)
    with pytest.raises(ValueError, match="read-only"):
        pop.id[0] = 7
    pop.threat = (4, 5)  # not a field: an ordinary attribute
    assert pop.threat == (4, 5)
    assert pop.has_field("battery") and pop.has_field("pos") and not pop.has_field("threat")


def test_add_field_adds_a_field_without_copying_that_follows_spawn_and_kill():
    pop = agents.Population(4)
    age = np.arange(4.0)
    pop.add_field("age", age)
    assert pop.age is age and pop.has_field("age")  # taken as it is, no copy
    pop.add_field("hungry", False)  # a scalar fills one per agent
    assert pop.hungry.tolist() == [False] * 4
    pop.add_field("eyes", np.zeros((4, 2, 3), np.float32))
    pop.kill([1])
    pop.spawn(2, age=9.0)
    assert pop.age.tolist() == [0.0, 2.0, 3.0, 9.0, 9.0]
    assert pop.eyes.shape == (5, 2, 3) and pop.eyes.dtype == np.float32
    assert "age" in repr(pop)


def test_add_field_refuses_taken_or_bad_names_and_bad_rows():
    pop = agents.Population(3, battery=np.ones(3))
    pop.threat = (4, 5)
    for name, match in [
        ("battery", "already has a field"),
        ("pos", "already has a field"),
        ("threat", "not a field"),
        ("senses", "Population attribute"),
        ("step", "Population attribute"),
        ("id", "ids are given"),
        ("_hidden", "identifier"),
    ]:
        with pytest.raises(ValueError, match=match):
            pop.add_field(name, np.zeros(3))
    with pytest.raises(ValueError, match="first axis of 3"):
        pop.add_field("age", np.zeros(2))
    assert not pop.has_field("age") and pop.threat == (4, 5)


def test_spawn_checks_its_values():
    pop = agents.Population(2, battery=np.ones(2))
    with pytest.raises(ValueError, match="not fields"):
        pop.spawn(1, fuel=3)
    with pytest.raises(ValueError, match="k >= 0"):
        pop.spawn(-1)
    assert pop.spawn(0).tolist() == [] and len(pop) == 2


def test_kill_takes_a_mask_or_indices():
    pop = agents.Population(5)
    pop.kill([0, 3])
    assert pop.id.tolist() == [1, 2, 4]
    pop.kill(np.zeros(3, bool))
    assert pop.id.tolist() == [1, 2, 4]
    with pytest.raises(ValueError, match="mask"):
        pop.kill(np.zeros(4, bool))
    with pytest.raises(IndexError):
        pop.kill([7])


def test_step_caps_the_speed_and_keeps_the_direction():
    pop = agents.Population(3, vel=np.array([[30.0, 40.0], [3.0, 4.0], [0.0, -100.0]]))
    slow = pop.vel[1].copy()
    pop.step(0.5, max_speed=np.array([10.0, 10.0, np.inf]))
    np.testing.assert_allclose(pop.vel[0], [6.0, 8.0])
    assert pop.vel[1].tobytes() == slow.tobytes()  # under the cap: untouched
    assert pop.vel[2].tolist() == [0.0, -100.0]
    np.testing.assert_allclose(pop.pos, [[3.0, 4.0], [1.5, 2.0], [0.0, -50.0]])
    pop.step(1.0, max_speed=0.0)
    assert not pop.vel.any()


def test_kill_takes_only_a_mask_or_valid_indices():
    pop = agents.Population(5)
    with pytest.raises(ValueError, match="integer indices"):
        pop.kill(np.array([1.9]))
    with pytest.raises(IndexError, match="0 to 4"):
        pop.kill([-1])
    with pytest.raises(IndexError, match="0 to 4"):
        pop.kill([5])
    pop.kill([])
    pop.kill(np.array([0, 0, 1]))  # integers are indices, even 0s and 1s
    assert pop.id.tolist() == [2, 3, 4]


def test_assigning_a_field_copies_the_array_whatever_its_dtype():
    # pop.home = pop.pos used to share pos's memory when the dtypes matched, so homes moved
    # with the agents until the next spawn rebuilt each field apart.
    pop = agents.Population(3, pos=np.arange(6.0).reshape(3, 2), home=np.zeros((3, 2)))
    pop.home = pop.pos
    start = pop.pos.copy()
    pop.pos += 1.0
    np.testing.assert_array_equal(pop.home, start)
    pop.spawn(1)
    pop.home = pop.pos
    start = pop.pos.copy()
    pop.pos += 1.0
    np.testing.assert_array_equal(pop.home, start)
    mine = np.full(4, 2, np.int64)  # a sketch's own array, changed later
    for dtype in (np.int64, np.int8):
        pop.add_field(f"level_{np.dtype(dtype).name}", np.zeros(4, dtype))
        setattr(pop, f"level_{np.dtype(dtype).name}", mine)
    mine[:] = 9
    assert pop.level_int64.tolist() == pop.level_int8.tolist() == [2] * 4


def test_assigning_a_field_casts_to_its_dtype_and_checks_kinds():
    pop = agents.Population(3, kinds=("a", "b"), mode=np.zeros(3, np.int8))
    pop.pos = np.ones((3, 2), int)
    assert pop.pos.dtype == np.float64
    pop.mode = np.array([1, 2, 3])
    assert pop.mode.dtype == np.int8
    with pytest.raises(ValueError, match="int8"):
        pop.mode = np.full(3, 2.5)
    with pytest.raises(ValueError, match="kind indices"):
        pop.kind = np.array([0, 2, 1])
    pop.kind = np.array([1, 0, 1])
    assert pop.kind.tolist() == [1, 0, 1]
    named = agents.Population(2, tag=np.array(["ash", "clay"]))
    named.tag = np.array(["kiln", "fire"])  # a field of strings is not range-checked
    assert named.tag.tolist() == ["kiln", "fire"]


def test_ids_cannot_be_made_writeable():
    pop = agents.Population(3)
    with pytest.raises(ValueError):
        pop.id.flags.writeable = True


def test_an_unvalued_string_field_spawns_empty():
    pop = agents.Population(2, tag=np.array(["ash", "clay"]))
    pop.spawn(1)
    assert pop.tag.tolist() == ["ash", "clay", ""]


def test_speeds_and_radii_must_make_sense():
    pop = agents.Population(2, vel=np.ones((2, 2)))
    with pytest.raises(ValueError, match="max_speed"):
        pop.step(0.1, max_speed=-5.0)
    with pytest.raises(ValueError, match="max_speed"):
        pop.step(0.1, max_speed=np.array([1.0, -1.0]))
    with pytest.raises(ValueError, match="max_speed"):
        agents.seek(pop, (0, 0), max_speed=-1.0)
    with pytest.raises(ValueError, match="slow_radius"):
        agents.arrive(pop, (0, 0), max_speed=1.0, slow_radius=0.0)


# Stable ids.


def test_ids_survive_a_random_half_kill():
    rng = np.random.default_rng(7)
    pop = agents.Population(1000, pos=rng.uniform(0, 1, (1000, 2)), tag=np.arange(1000) * 10)
    pos = pop.pos.copy()
    dead = rng.random(1000) < 0.5
    pop.kill(dead)
    survivors = np.flatnonzero(~dead)
    assert pop.id.tolist() == survivors.tolist()  # in order, unchanged
    assert (pop.tag == pop.id * 10).all()  # every row moved with its id
    np.testing.assert_array_equal(pop.pos, pos[survivors])
    assert (pop.index_of(pop.id) == np.arange(len(pop))).all()
    assert (pop.index_of(np.flatnonzero(dead)) == -1).all()
    some = rng.choice(survivors, 50)
    assert (pop.id[pop.index_of(some)] == some).all()


def test_ids_are_never_reused():
    rng = np.random.default_rng(8)
    pop = agents.Population(50)
    given = set(pop.id.tolist())
    for _ in range(40):
        pop.kill(rng.random(len(pop)) < 0.4)
        new = pop.spawn(int(rng.integers(0, 30)))
        new_ids = pop.id[new].tolist()
        assert given.isdisjoint(new_ids)
        given.update(new_ids)
        assert (np.diff(pop.id) > 0).all()
    assert len(given) == pop.id.max() + 1


def test_index_of_ids_keeps_the_shape_and_marks_unknown_ids():
    pop = agents.Population(4)
    pop.kill([1])
    assert pop.index_of(3).tolist() == 2
    assert pop.index_of([[0, 1], [3, 99]]).tolist() == [[0, -1], [2, -1]]
    assert pop.index_of([-5]).tolist() == [-1]
    pop.kill(np.ones(3, bool))
    assert len(pop) == 0 and pop.index_of([0, 2]).tolist() == [-1, -1]


# Intent: fields set from outside, through the frame inbox.


def test_intent_fields_start_unset_and_spawn_unset():
    pop = agents.Population(2, intent=("goal", "mood"), mood=np.array([3, 4]))
    assert np.isnan(pop.goal).all() and pop.goal.shape == (2,)
    pop.spawn(1)
    assert np.isnan(pop.goal[2]) and pop.mood.tolist() == [3, 4, 0]
    assert (pop.intent_age("goal") == np.inf).all()


@pytest.mark.gpu
def test_an_intent_write_from_a_second_thread_lands_only_at_the_next_frame(pinned_clock):
    pop = agents.Population(4, intent=("goal",), goal=np.full((4, 2), np.nan))
    seen = []

    class Sketch(kiln.App):
        def update(self):
            frame = kiln.clock.frame
            if frame == 1:
                writer = threading.Thread(target=pop.write, args=([1, 3],), kwargs={"goal": 5})
                writer.start()
                writer.join()
            seen.append((frame, pop.goal[:, 0].copy(), pop.intent_age("goal")))

        def draw(self):
            kiln.background(0)

    render_frames(Sketch(), frames=5, size=(32, 32))
    for frame, goal, age in seen[:2]:  # the write was queued during frame 1's update
        assert np.isnan(goal).all(), frame
        assert (age == np.inf).all()
    for frame, goal, age in seen[2:]:
        assert goal[[1, 3]].tolist() == [5, 5] and np.isnan(goal[[0, 2]]).all()
        np.testing.assert_allclose(age[[1, 3]], (frame - 2) / pinned_clock)
        assert (age[[0, 2]] == np.inf).all()


def test_writing_a_field_that_is_not_intent_raises_on_the_calling_thread():
    pop = agents.Population(3, intent=("goal",), mode=np.zeros(3))
    errors = []

    def write(**values):
        try:
            pop.write([0], **values)
        except ValueError as error:
            errors.append(str(error))

    for values in ({"pos": (1, 1)}, {"mode": 1}, {"fuel": 2}, {}, {"goal": [1, 2]}):
        writer = threading.Thread(target=write, kwargs=values)
        writer.start()
        writer.join()
    assert len(errors) == 5
    assert "simulation state" in errors[0] and "simulation state" in errors[1]
    assert "not an intent field" in errors[2] and "at least one" in errors[3]
    assert "does not fit" in errors[4]
    assert not _state.inbox  # nothing was queued
    with pytest.raises(ValueError, match="1-D"):
        pop.write([[0]], goal=1)


def test_an_intent_write_of_the_wrong_kind_raises_and_queues_nothing():
    pop = agents.Population(3, intent=("goal", "mood"), mood=np.zeros(3, np.int64))
    for ids, values in (([0], {"goal": "abc"}), ([0], {"mood": 2.7}), ([0, 1], {"mood": [1, 2.5]})):
        with pytest.raises(ValueError, match="cannot hold"):
            pop.write(ids, **values)
    assert not _state.inbox
    pop.write([0], mood=np.int8(3))  # same kind: cast
    pop.write([1], goal=2)  # an int into a float field
    drain_calls()
    assert pop.mood.tolist() == [3, 0, 0] and pop.goal[1] == 2.0


def test_drain_calls_lands_writes_without_a_window():
    pop = agents.Population(2, intent=("goal",))
    pop.write([1], goal=4.0)
    assert np.isnan(pop.goal[1])
    drain_calls()
    assert pop.goal[1] == 4.0 and not _state.inbox


def test_intent_age_resets_with_each_write(clock):
    pop = agents.Population(3, intent=("goal",))
    clock[0] = 1.0
    pop.write(1, goal=7.0)
    clock[0] = 1.5  # the write lands at the frame's drain, not when it was made
    _state.drain_inbox()
    clock[0] = 4.0
    assert pop.intent_age("goal").tolist() == [np.inf, 2.5, np.inf]
    pop.write([1, 2], goal=[8.0, 9.0])
    _state.drain_inbox()
    assert pop.intent_age("goal").tolist() == [np.inf, 0.0, 0.0]
    assert pop.goal.tolist()[1:] == [8.0, 9.0]
    with pytest.raises(ValueError, match="not an intent field"):
        pop.intent_age("pos")


def test_intent_writes_to_dead_ids_are_ignored(clock):
    pop = agents.Population(6, intent=("goal",), goal=np.zeros((6, 2)))
    pop.write([0, 2, 5], goal=[[1, 1], [2, 2], [5, 5]])
    pop.kill([1, 2])  # before the write lands
    pop.write([3], goal=(9, 9))
    pop.kill([pop.index_of(3)])
    _state.drain_inbox()
    assert pop.id.tolist() == [0, 4, 5]
    assert pop.goal.tolist() == [[1, 1], [0, 0], [5, 5]]
    assert pop.intent_age("goal")[1] == np.inf


def test_an_intent_write_copies_its_values_when_made(clock):
    pop = agents.Population(2, intent=("goal",))
    value = np.array([1.0, 2.0])
    pop.write([0, 1], goal=value)
    value[:] = -1
    _state.drain_inbox()
    assert pop.goal.tolist() == [1.0, 2.0]


# Senses.


def brute_senses(pos, kind, radius, kinds):
    """Every pair, count, nearest and nearest of each kind, the slow way."""
    d2 = sum((pos[:, None, c] - pos[None, :, c]) ** 2 for c in range(pos.shape[1]))
    near = d2 < radius**2
    np.fill_diagonal(near, False)
    dist = np.where(near, np.sqrt(d2), np.inf)

    def nearest(mask):
        d = np.where(mask, dist, np.inf)
        idx = np.argmin(d, axis=1) if len(d) else np.empty(0, int)
        has = np.isfinite(d.min(axis=1)) if len(d) else np.empty(0, bool)
        return np.where(has, idx, -1), np.where(has, d.min(axis=1) if len(d) else 0, np.inf)

    i, j = np.nonzero(np.triu(near))
    of = {k: nearest(near & (kind[None, :] == kinds.index(k))) for k in kinds}
    return set(zip(i.tolist(), j.tolist(), strict=True)), near.sum(axis=1), nearest(near), of


def random_case(rng, case):
    """Positions and a radius: random, or one of the edge cases by ``case``."""
    dim = int(rng.choice([2, 3]))
    n = int(rng.integers(0, 120))
    radius = float(rng.uniform(0.5, 4.0))
    if case == 0:  # all agents in one cell
        pos = rng.uniform(0, radius * 0.9 / np.sqrt(dim), (n, dim))
    elif case == 1:  # none within the radius
        side = int(np.ceil(n ** (1 / dim))) + 1
        cells = np.stack(np.meshgrid(*[np.arange(side)] * dim), -1).reshape(-1, dim)[:n]
        pos = cells * radius * 2.5 + rng.uniform(-0.2, 0.2, (n, dim)) * radius
    elif case == 2:  # a radius larger than the world
        pos = rng.uniform(-1, 1, (n, dim))
        radius = 10.0
    elif case == 3:  # agents sharing points: ties
        pos = rng.integers(0, 4, (n, dim)).astype(float)
        radius = 1.5
    else:
        pos = rng.uniform(-10, 10, (n, dim)) * rng.uniform(0.2, 2.0)
    return pos, radius


def test_senses_match_brute_force_on_200_random_populations():
    kinds = ("a", "b", "c")
    for seed in range(200):
        rng = np.random.default_rng(seed)
        pos, radius = random_case(rng, seed % 8)
        n = len(pos)
        pop = agents.Population(n, dim=pos.shape[1], kinds=kinds, pos=pos)
        pop.kind[:] = rng.integers(0, 3, n)
        senses = pop.sense(radius)
        assert pop.senses is senses
        pairs, count, (nearest, nearest_dist), of = brute_senses(pos, pop.kind, radius, kinds)
        i, j, d = grid.pairs(pos, radius)
        assert (i < j).all() and set(zip(i.tolist(), j.tolist(), strict=True)) == pairs
        assert len(i) == len(pairs), seed
        np.testing.assert_array_equal(senses.count, count, err_msg=f"seed {seed}")
        np.testing.assert_array_equal(senses.nearest, nearest, err_msg=f"seed {seed}")
        np.testing.assert_array_equal(senses.nearest_dist, nearest_dist, err_msg=f"seed {seed}")
        for k in kinds:
            index, dist = senses.nearest_of(k)
            np.testing.assert_array_equal(index, of[k][0], err_msg=f"seed {seed} {k}")
            np.testing.assert_array_equal(dist, of[k][1], err_msg=f"seed {seed} {k}")


def test_senses_work_on_a_line_too():
    rng = np.random.default_rng(9)
    pos = rng.uniform(0, 30, (80, 1))
    pop = agents.Population(80, dim=1, pos=pos)
    pairs, count, (nearest, nearest_dist), _ = brute_senses(pos, pop.kind, 1.0, pop.kinds)
    senses = pop.sense(1.0)
    i, j, _ = grid.pairs(pos, 1.0)
    assert set(zip(i.tolist(), j.tolist(), strict=True)) == pairs
    np.testing.assert_array_equal(senses.count, count)
    np.testing.assert_array_equal(senses.nearest, nearest)
    np.testing.assert_array_equal(senses.nearest_dist, nearest_dist)


def test_the_grid_finds_pairs_a_hair_inside_the_radius():
    # Points on a lattice of the radius, at every scale: a pair just under r apart can
    # round into cells two apart, so cells exactly r wide would miss it.
    rng = np.random.default_rng(0)
    missed = 0
    for case in range(300):
        dim = int(rng.integers(1, 4))
        n = int(rng.integers(2, 300))
        scale = 10 ** rng.uniform(-3, 6)
        radius = float(scale * 10 ** rng.uniform(-3, 0.5))
        pos = rng.uniform(-scale, scale, (n, dim))
        if case % 3 == 0:
            pos = np.round(pos / radius) * radius
        if case % 5 == 0:
            pos[: n // 2] = pos[0]
        d2 = sum((pos[:, None, c] - pos[None, :, c]) ** 2 for c in range(dim))
        bi, bj = np.nonzero(np.triu(d2 < radius**2, 1))
        i, j, _ = grid.pairs(pos, radius)
        found = set(zip(i.tolist(), j.tolist(), strict=True))
        missed += len(set(zip(bi.tolist(), bj.tolist(), strict=True)) - found)
        assert len(found) == len(i)
    assert missed == 0


def test_senses_edge_cases_are_all_exercised():
    # The random cases above include crowds in one cell, lone agents and ties.
    crowded = lonely = tied = 0
    for seed in range(200):
        pos, radius = random_case(np.random.default_rng(seed), seed % 8)
        senses = agents.Population(len(pos), dim=pos.shape[1], pos=pos).sense(radius)
        crowded += len(pos) > 3 and (senses.count == len(pos) - 1).all()
        lonely += len(pos) > 3 and not senses.count.any()
        tied += (senses.nearest_dist == 0).any()
    assert crowded > 40 and lonely > 20 and tied > 20


def test_senses_of_tiny_populations_and_bad_input():
    for n in (0, 1):
        senses = agents.Population(n).sense(5)
        assert senses.count.tolist() == [0] * n and senses.nearest.tolist() == [-1] * n
        assert senses.nearest_dist.tolist() == [np.inf] * n
    pop = agents.Population(2, kinds=("a", "b"))
    with pytest.raises(ValueError, match="above 0"):
        pop.sense(0)
    with pytest.raises(ValueError, match="not one of"):
        pop.sense(1).nearest_of("z")
    pop.pos[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        pop.sense(1)


def test_senses_keep_the_kinds_of_their_time():
    pop = agents.Population(4, kinds=("a", "b"), pos=np.arange(8.0).reshape(4, 2) * 0.5)
    senses = pop.sense(1.5)
    pop.kind[1] = 1  # after the sense
    assert senses.nearest_of("b")[0].tolist() == [-1, -1, -1, -1]


def test_positions_spanning_more_than_a_float_raise():
    with pytest.raises(ValueError, match="span"):
        grid.pairs(np.array([[-1e308, 0.0], [1e308, 0.0]]), 1.0)


def test_senses_are_dropped_by_spawn_and_kill():
    pop = agents.Population(3)
    pop.sense(1)
    pop.spawn(1)
    assert pop.senses is None
    pop.sense(1)
    pop.kill([0])
    assert pop.senses is None
    assert agents.separate(pop, 1).shape == (3, 2)  # searches afresh


def test_a_huge_world_with_a_tiny_radius_still_finds_its_pairs():
    pos = np.array([[0.0, 0.0, 0.0], [1e-9, 0, 0], [1e12, 1e12, 1e12], [1e12, 1e12, 1e12 + 1]])
    i, j, d = grid.pairs(pos, 1e-6)
    assert sorted(zip(i.tolist(), j.tolist(), strict=True)) == [(0, 1)]
    i, j, _ = grid.pairs(pos, 2.0)
    assert sorted(zip(i.tolist(), j.tolist(), strict=True)) == [(0, 1), (2, 3)]


@pytest.mark.parametrize(("dim", "far"), [(2, 1e7), (3, 1e12)])
def test_the_grid_stays_small_with_one_outlier_and_finds_the_same_pairs(dim, far):
    # One agent far from the rest made the cells grow until the crowd sat in one or two,
    # and every pair in them was a candidate: 501 MB and 196 ms at 5,000 agents.
    import tracemalloc

    pos = np.random.default_rng(1).uniform(0, 800, (5000, dim))
    i, j, d = grid.pairs(pos, 20.0)
    tracemalloc.start()
    try:
        oi, oj, od = grid.pairs(np.vstack([pos, np.full((1, dim), far)]), 20.0)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(oi) == len(i) > 0  # the outlier is near no one
    found = sorted(zip(oi.tolist(), oj.tolist(), od.tolist(), strict=True))
    assert found == sorted(zip(i.tolist(), j.tolist(), d.tolist(), strict=True))
    assert peak < 20e6, f"{peak / 1e6:.0f} MB"


@pytest.mark.parametrize(
    ("n", "dim", "box", "radius"), [(50_000, 3, 1000.0, 5.0), (50_000, 2, 20000.0, 3.0)]
)
def test_an_evenly_spread_big_world_keeps_the_direct_table(monkeypatch, n, dim, box, radius):
    # More one-radius cells than 4n, but spread evenly: wider cells and a table of them find
    # the pairs as fast as before. The per-key search is for crowds, and was twice as slow here.
    searches = []
    search = np.searchsorted
    monkeypatch.setattr(np, "searchsorted", lambda *a, **k: searches.append(1) or search(*a, **k))
    pos = np.random.default_rng(3).uniform(0, box, (n, dim))
    grid.pairs(pos, radius)
    assert not searches
    # The same crowd with one agent far away is what the search is for.
    grid.pairs(np.vstack([pos, np.full((1, dim), 1e7)]), radius)
    assert searches


def test_a_flock_in_a_big_world_with_two_stragglers_searches_instead_of_widening(monkeypatch):
    # Half of each axis filled and one agent at each corner: the wider cells hold hundreds of
    # candidates per agent (294 MB and 56 ms at 50,000 agents), the search a tenth of that.
    searches = []
    search = np.searchsorted
    monkeypatch.setattr(np, "searchsorted", lambda *a, **k: searches.append(1) or search(*a, **k))
    rng = np.random.default_rng(4)
    flock = rng.uniform(0, 1170 * 0.55, (50_000, 3))
    stragglers = np.array([[0.0] * 3, [1170.0] * 3])
    grid.pairs(np.vstack([flock, stragglers]), 5.0)
    assert searches


def test_the_candidate_estimate_counts_the_pairs_the_table_checks():
    # Cells of a 4 x 5 padded table: pairs in a cell, and between a cell and the cells around it.
    rng = np.random.default_rng(5)
    per_cell = np.zeros((4, 5), np.int64)
    per_cell[1:-1, 1:-1] = rng.integers(0, 6, (2, 3))
    want = 0
    for (x, y), c in np.ndenumerate(per_cell):
        want += c * (c - 1) // 2
        for dx, dy in [(0, 1), (1, -1), (1, 0), (1, 1)]:
            if 0 <= x + dx < 4 and 0 <= y + dy < 5:
                want += c * per_cell[x + dx, y + dy]
    assert grid._candidates(per_cell.ravel(), np.array([4, 5])) == want


# Steering.


def test_seek_and_flee_point_at_and_away_from_a_target_at_full_speed():
    pop = agents.Population(3, pos=np.array([[0.0, 0.0], [10.0, 0.0], [3.0, 4.0]]))
    force = agents.seek(pop, (3.0, 4.0), max_speed=10.0)
    np.testing.assert_allclose(force[0], [6.0, 8.0])
    np.testing.assert_allclose(np.linalg.norm(force[:2], axis=1), [10.0, 10.0])
    assert force[2].tolist() == [0.0, 0.0]  # on the target
    pop.vel[:] = (1.0, 1.0)
    np.testing.assert_allclose(agents.seek(pop, (3.0, 4.0), 10.0)[0], [5.0, 7.0])
    away = agents.flee(pop, (3.0, 4.0), max_speed=10.0, radius=6.0)
    np.testing.assert_allclose(away[0], [-7.0, -9.0])
    assert away[1].tolist() == [0.0, 0.0]  # 8.06 away: out of reach
    targets = np.array([[0.0, 1.0], [10.0, 2.0], [3.0, 4.0]])
    per_agent = agents.seek(pop, targets, max_speed=np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(per_agent, [[-1, 0], [-1, 1], [-1, -1]])


def test_arrive_slows_down_inside_the_slow_radius():
    pop = agents.Population(3, pos=np.array([[-20.0, 0.0], [-5.0, 0.0], [0.0, 0.0]]))
    force = agents.arrive(pop, (0.0, 0.0), max_speed=8.0, slow_radius=10.0)
    np.testing.assert_allclose(force, [[8.0, 0.0], [4.0, 0.0], [0.0, 0.0]])


def test_arrive_takes_a_slow_radius_per_agent():
    rng = np.random.default_rng(5)
    n = 40
    pop = agents.Population(n, pos=rng.uniform(-30, 30, (n, 2)), vel=rng.normal(0, 3, (n, 2)))
    top = rng.uniform(1, 9, n)
    slow = rng.uniform(2, 40, n)
    target = rng.uniform(-5, 5, (n, 2))
    per_agent = agents.arrive(pop, target, top, slow)
    for i in range(n):
        one = agents.arrive(pop, target, top, slow[i])[i]
        np.testing.assert_allclose(per_agent[i], one, atol=1e-12)
    # A scalar array and a constant (n,) array are the same call.
    np.testing.assert_allclose(
        agents.arrive(pop, target, top, np.full(n, 7.0)), agents.arrive(pop, target, top, 7.0)
    )


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, [1.0, 0.0, 2.0], [1.0, -2.0, 2.0]])
def test_arrive_rejects_a_slow_radius_that_is_not_above_zero(bad):
    pop = agents.Population(3)
    with pytest.raises(ValueError, match="slow_radius"):
        agents.arrive(pop, (0, 0), 1.0, bad)


def test_arrive_rejects_a_slow_radius_of_the_wrong_shape():
    pop = agents.Population(3)
    with pytest.raises(ValueError, match="slow_radius"):
        agents.arrive(pop, (0, 0), 1.0, np.ones((3, 1)))


def test_wander_turns_sideways_and_repeats_with_the_seed():
    rng = np.random.default_rng(0)
    pop = agents.Population(200, vel=rng.normal(0, 5, (200, 2)))
    pop.vel[:10] = 0.0
    force = agents.wander(pop, 3.0, np.random.default_rng(1))
    along = np.einsum("ij,ij->i", force, pop.vel)
    np.testing.assert_allclose(along, 0.0, atol=1e-9)
    assert (np.linalg.norm(force[:10], axis=1) > 0).all()  # still agents set off anyhow
    again = agents.wander(pop, 3.0, np.random.default_rng(1))
    assert force.tobytes() == again.tobytes()
    assert 1.0 < np.abs(force[10:]).std() * np.sqrt(2) < 5.0


def test_separate_pushes_by_how_far_inside_the_radius():
    pop = agents.Population(4, pos=np.array([[0.0, 0.0], [2.0, 0.0], [20.0, 0], [20.0, 0]]))
    force = agents.separate(pop, 5.0)
    np.testing.assert_allclose(force, [[-3.0, 0.0], [3.0, 0.0], [0.0, 0.0], [0.0, 0.0]])


def test_separate_with_a_mask_ignores_the_agents_outside_it():
    rng = np.random.default_rng(7)
    n, radius = 200, 6.0
    pop = agents.Population(n, pos=rng.uniform(0, 40, (n, 2)))
    mask = rng.random(n) < 0.4
    masked = agents.separate(pop, radius, mask)
    assert mask.any() and not mask.all() and masked[mask].any()
    assert not masked[~mask].any()  # the rest neither feel nor exert
    # The masked agents as a population of their own.
    alone = agents.Population(int(mask.sum()), pos=pop.pos[mask])
    np.testing.assert_allclose(masked[mask], agents.separate(alone, radius), atol=1e-12)
    # The full result minus the pushes from agents outside the mask.
    full = agents.separate(pop, radius)
    from_outside = np.zeros_like(full)
    for i in np.flatnonzero(mask):
        for j in np.flatnonzero(~mask):
            offset = pop.pos[i] - pop.pos[j]
            d = np.linalg.norm(offset)
            if 0 < d < radius:
                from_outside[i] += offset / d * (radius - d)
    assert from_outside.any()
    np.testing.assert_allclose(masked[mask], (full - from_outside)[mask], atol=1e-9)


def test_separate_mask_of_everyone_or_no_one():
    rng = np.random.default_rng(8)
    pop = agents.Population(50, pos=rng.uniform(0, 20, (50, 2)))
    np.testing.assert_array_equal(
        agents.separate(pop, 5.0, np.ones(50, bool)), agents.separate(pop, 5.0)
    )
    assert not agents.separate(pop, 5.0, np.zeros(50, bool)).any()


def test_separate_mask_works_on_the_sensed_pairs():
    rng = np.random.default_rng(9)
    pop = agents.Population(80, pos=rng.uniform(0, 20, (80, 2)))
    mask = np.arange(80) % 3 == 0
    fresh = agents.separate(pop, 4.0, mask)
    pop.sense(8.0)
    np.testing.assert_allclose(agents.separate(pop, 4.0, mask), fresh, atol=1e-12)


@pytest.mark.parametrize("bad", [np.ones(3), np.ones(5, bool), np.ones((4, 1), bool), [1, 0, 1, 0]])
def test_separate_mask_must_be_one_boolean_per_agent(bad):
    pop = agents.Population(4)
    with pytest.raises(ValueError, match="mask"):
        agents.separate(pop, 1.0, bad)


def test_align_and_cohere_match_the_neighbour_means():
    rng = np.random.default_rng(3)
    n, radius = 300, 1.5
    pop = agents.Population(n, pos=rng.uniform(0, 40, (n, 2)), vel=rng.normal(0, 1, (n, 2)))
    _, count, *_ = brute_senses(pop.pos, pop.kind, radius, pop.kinds)
    d2 = ((pop.pos[:, None] - pop.pos[None]) ** 2).sum(-1)
    near = d2 < radius**2
    np.fill_diagonal(near, False)
    has = count > 0
    assert 20 < (~has).sum() < n - 20  # both cases happen
    mean_vel = near @ pop.vel / np.maximum(count, 1)[:, None]
    centre = near @ pop.pos / np.maximum(count, 1)[:, None]
    np.testing.assert_allclose(agents.align(pop, radius)[has], (mean_vel - pop.vel)[has])
    np.testing.assert_allclose(agents.cohere(pop, radius)[has], (centre - pop.pos)[has])
    assert not agents.align(pop, radius)[~has].any()
    assert not agents.cohere(pop, radius)[~has].any()
    away = (pop.pos[:, None] - pop.pos[None]) / np.where(near, np.sqrt(d2), np.inf)[..., None]
    expected = (away * np.where(near, radius - np.sqrt(d2), 0)[..., None]).sum(axis=1)
    np.testing.assert_allclose(agents.separate(pop, radius), expected, atol=1e-12)


def test_steering_reuses_the_pairs_of_the_last_sense(monkeypatch):
    rng = np.random.default_rng(4)
    pop = agents.Population(400, pos=rng.uniform(0, 30, (400, 2)), vel=rng.normal(0, 1, (400, 2)))
    fresh = [agents.separate(pop, 1.0), agents.align(pop, 2.0), agents.cohere(pop, 2.0)]
    searches = []
    search = grid.pairs
    monkeypatch.setattr(grid, "pairs", lambda *a: searches.append(a[1]) or search(*a))
    pop.sense(2.0)
    reused = [agents.separate(pop, 1.0), agents.align(pop, 2.0), agents.cohere(pop, 2.0)]
    assert searches == [2.0]  # one search for the three
    for a, b in zip(fresh, reused, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12)
    agents.cohere(pop, 3.0)  # wider than the senses: a search of its own
    assert searches == [2.0, 3.0]


def forces_from(pos, vel, pairs, radius):
    """separate, align and cohere from an explicit list of pairs, the slow way."""
    n = len(pos)
    sep, vel_sum, pos_sum = np.zeros((3, n, 2))
    count = np.zeros(n)
    for i, j in pairs:
        d = np.linalg.norm(pos[i] - pos[j])
        if d >= radius:
            continue
        push = (pos[i] - pos[j]) / d * (radius - d) if d > 0 else 0.0
        sep[i] += push
        sep[j] -= push
        vel_sum[i] += vel[j]
        vel_sum[j] += vel[i]
        pos_sum[i] += pos[j]
        pos_sum[j] += pos[i]
        count[[i, j]] += 1
    has = count[:, None] > 0
    mean = np.maximum(count, 1)[:, None]
    return sep, np.where(has, vel_sum / mean - vel, 0), np.where(has, pos_sum / mean - pos, 0)


def test_steering_after_a_move_uses_the_current_distances():
    # Sense, then move, then steer (several steps per sense, or a leaf that moves agents):
    # the sensed pairs are reused, at their current distances. Pairs that drifted out of
    # the radius push and pull no more; pairs that came close since were not sensed.
    rng = np.random.default_rng(0)
    pop = agents.Population(300, pos=rng.uniform(0, 50, (300, 2)), vel=rng.normal(0, 30, (300, 2)))
    i, j, _ = grid.pairs(pop.pos, 5.0)
    pop.sense(5.0)
    pop.step(0.5, 100)
    sensed = list(zip(i.tolist(), j.tolist(), strict=True))
    for radius in (5.0, 3.0):
        sep, ali, coh = forces_from(pop.pos, pop.vel, sensed, radius)
        np.testing.assert_allclose(agents.separate(pop, radius), sep, atol=1e-9)
        np.testing.assert_allclose(agents.align(pop, radius), ali, atol=1e-9)
        np.testing.assert_allclose(agents.cohere(pop, radius), coh, atol=1e-9)


def test_steering_flocks_scattered_agents():
    # Alignment turns scattered headings into a common one: the mean heading's length
    # (1 when all agents fly the same way) rises from near 0, though a few flocks form.
    rng = np.random.default_rng(5)
    n = 300
    pop = agents.Population(n, pos=rng.uniform(0, 60, (n, 2)), vel=rng.normal(0, 10, (n, 2)))

    def polarisation():
        heading = pop.vel / np.linalg.norm(pop.vel, axis=1, keepdims=True)
        return np.linalg.norm(heading.mean(axis=0))

    start = polarisation()
    for _ in range(400):
        pop.sense(10.0)
        force = 2 * agents.separate(pop, 3.0) + agents.align(pop, 10.0) + agents.cohere(pop, 10.0)
        pop.vel += force / 30
        pop.step(1 / 30, max_speed=15.0)
    assert start < 0.2 and polarisation() > 0.6


# Determinism: the same seed gives the same run at any frame rate.

STEPS = 600


def make_flock(seed=11, n=300):
    rng = np.random.default_rng(seed)
    pop = agents.Population(n, pos=rng.uniform(0, 200, (n, 2)), vel=rng.normal(0, 20, (n, 2)))
    return pop, rng


def flock_step(pop, rng, dt, k):
    pop.sense(20.0)
    force = (
        1.5 * agents.separate(pop, 8.0)
        + agents.align(pop, 20.0)
        + 0.5 * agents.cohere(pop, 20.0)
        + agents.wander(pop, 5.0, rng)
        + 0.2 * agents.seek(pop, (100.0, 100.0), 30.0)
    )
    pop.vel += force * dt
    pop.step(dt, max_speed=60.0)
    if k % 100 == 99:  # some die and as many are born, so ids and compaction take part
        dead = pop.pos[:, 0] > 150
        pop.kill(dead)
        pop.spawn(int(dead.sum()), pos=(100.0, 100.0))


class Flock(kiln.App):
    def __init__(self):
        self.pop, self.rng = make_flock()
        self.steps = 0
        self.yields = 0  # every step clock.fixed_steps gave, run or not

    def update(self):
        for dt in kiln.clock.fixed_steps(60):
            self.yields += 1
            if self.steps < STEPS:
                flock_step(self.pop, self.rng, dt, self.steps)
                self.steps += 1

    def draw(self):
        kiln.background(0)


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_determinism_same_seed_same_positions_at_30_and_144_fps():
    runs = {}
    for fps in (30, 144):
        app = Flock()
        with kiln.testing.pinned_clock(fps):
            render_frames(app, frames=STEPS * fps // 60 + 1, size=(32, 32))
        assert app.yields == app.steps == STEPS
        runs[fps] = app.pop
    pop, rng = make_flock()
    for k in range(STEPS):
        flock_step(pop, rng, 1 / 60, k)
    assert runs[30].pos.tobytes() == runs[144].pos.tobytes() == pop.pos.tobytes()
    assert runs[30].id.tolist() == runs[144].id.tolist() == pop.id.tolist()
    assert pop.id.max() >= len(pop)  # agents did die and get born
    assert pop.sense(20.0).count.mean() > 2  # and they flocked, with neighbours


@pytest.mark.parametrize("n, radii", [(1, [2.0] * 5), (3, [2.0, 3.0])])
def test_arrive_refuses_a_slow_radius_of_the_wrong_length(n, radii):
    pop = agents.Population(n, pos=np.ones((n, 2)))
    with pytest.raises(ValueError, match=r"slow_radius.*\(n,\)"):
        agents.arrive(pop, (0.0, 0.0), max_speed=1.0, slow_radius=radii)


@pytest.mark.parametrize("value", [300, -1, 256])
def test_population_refuses_an_integer_out_of_range(value):
    pop = agents.Population(2, patch=np.zeros((2, 2, 3), np.uint8))
    with pytest.raises(ValueError, match=r"patch.*uint8.*0 to 255"):
        pop.patch = np.full((2, 2, 3), value)
    assert (pop.patch == 0).all()


def test_population_range_keeps_in_range_narrowing():
    pop = agents.Population(2, mode=np.zeros(2, np.int8))
    pop.mode = np.array([127, -128], np.int64)
    assert pop.mode.tolist() == [127, -128]
    with pytest.raises(ValueError, match=r"mode.*int8.*-128 to 127"):
        pop.mode = np.array([127, 128])
    assert pop.mode.tolist() == [127, -128]


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_finite_dt_and_speed_cap_are_required(bad):
    pop = agents.Population(2, vel=np.ones((2, 2)))
    with pytest.raises(ValueError, match="dt.*finite"):
        pop.step(bad, max_speed=1.0)
    assert np.isfinite(pop.pos).all()
    if np.isnan(bad):
        with pytest.raises(ValueError, match="max_speed"):
            pop.step(0.1, max_speed=bad)
        with pytest.raises(ValueError, match="max_speed"):
            agents.seek(pop, (0, 0), max_speed=np.array([1.0, bad]))
    with pytest.raises(ValueError, match="dt.*finite"):
        agents.metabolize(agents.Population(2, energy=1.0), bad, 1.0)
