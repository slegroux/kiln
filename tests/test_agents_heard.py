"""kiln.agents.heard: a level per agent from event train i % k, 1 at an event, 1/e after hold."""

import math

import numpy as np
import pytest

from kiln import agents

HOLD = 0.5


def test_level_is_1_at_an_event_1_over_e_after_hold_and_0_before_the_first():
    trains = [[1.0, 3.0]]

    def at(t):
        return agents.heard(trains, t, 1, HOLD)[0]

    assert at(1.0) == 1.0
    assert at(1.0 + HOLD) == pytest.approx(1 / math.e)
    assert at(1.0 + 3 * HOLD) == pytest.approx(math.exp(-3))
    assert at(0.999) == 0.0 and at(-5.0) == 0.0
    assert at(3.0) == 1.0  # the later event takes over: the level jumps back up
    assert at(3.0 + HOLD) == pytest.approx(1 / math.e)
    assert at(2.9999) == pytest.approx(math.exp(-1.9999 / HOLD))  # still the first event's


def test_agent_i_reads_train_i_mod_k():
    trains = [[0.0], [2.0], []]
    levels = agents.heard(trains, 2.0 + HOLD, 7, HOLD)
    first = math.exp(-(2.0 + HOLD) / HOLD)
    expect = [first, 1 / math.e, 0.0, first, 1 / math.e, 0.0, first]
    np.testing.assert_allclose(levels, expect)
    assert levels.shape == (7,) and levels.dtype == np.float64


def test_an_empty_train_gives_0_at_any_time():
    for t in (-1.0, 0.0, 1e6):
        np.testing.assert_array_equal(agents.heard([[]], t, 4, HOLD), np.zeros(4))
    np.testing.assert_array_equal(agents.heard([np.zeros(0)], 1.0, 0, HOLD), np.zeros(0))


def test_the_same_seeded_trains_give_the_same_levels():
    def trains(seed):
        rng = np.random.default_rng(seed)
        return [np.sort(rng.uniform(0, 10, rng.integers(0, 40))) for _ in range(5)]

    a = agents.heard(trains(3), 6.2, 1000, 0.7)
    b = agents.heard(trains(3), 6.2, 1000, 0.7)
    np.testing.assert_array_equal(a, b)
    assert ((a >= 0) & (a <= 1)).all() and a.max() > 0
    assert not np.array_equal(a, agents.heard(trains(4), 6.2, 1000, 0.7))


def test_equal_event_times_are_allowed_and_arrays_work_as_trains():
    levels = agents.heard([np.array([1.0, 1.0, 2.0])], 2.0, 2, HOLD)
    np.testing.assert_array_equal(levels, [1.0, 1.0])


@pytest.mark.parametrize(
    "bad",
    [
        {"times": []},
        {"times": [[2.0, 1.0]]},
        {"times": [[1.0, float("nan")]]},
        {"times": [[[1.0], [2.0]]]},
        {"t": float("inf")},
        {"n": -1},
        {"n": True},
        {"hold": 0.0},
        {"hold": float("nan")},
        {"hold": float("inf")},
    ],
)
def test_bad_arguments_raise(bad):
    args = {"times": [[1.0]], "t": 2.0, "n": 3, "hold": HOLD}
    args.update(bad)
    with pytest.raises(ValueError):
        agents.heard(**args)
