"""kiln.agents.sniff: three samples ahead, Jones's turn rule, speed kept, seeded."""

import numpy as np
import pytest

from kiln import agents

ANGLE, REACH, TURN = 0.5, 6.0, 0.4


def one_agent(pos, vel):
    return agents.Population(1, pos=np.array([pos], float), vel=np.array([vel], float))


def heading(v):
    return np.arctan2(v[..., 1], v[..., 0])


def test_agent_beside_a_trail_turns_toward_it():
    field = agents.Field((100, 100), (100.0, 100.0))
    field.values[:, 52:] = 1.0  # a trail lower on the screen: y is down, so right of +x
    rng = np.random.default_rng(1)
    pop = one_agent((50.0, 50.0), (3.0, 0.0))
    new = agents.sniff(pop, field, ANGLE, REACH, TURN, rng)
    assert heading(new[0]) == pytest.approx(TURN)  # to its right, clockwise on screen
    field.values[:] = 0.0
    field.values[:, :48] = 1.0  # now on its left
    new = agents.sniff(pop, field, ANGLE, REACH, TURN, rng)
    assert heading(new[0]) == pytest.approx(-TURN)


def test_a_trail_dead_ahead_and_a_flat_field_keep_the_heading():
    field = agents.Field((100, 100), (100.0, 100.0))
    pop = agents.Population(50, pos=np.full((50, 2), 50.0), vel=np.tile([3.0, -1.0], (50, 1)))
    rng = np.random.default_rng(2)
    np.testing.assert_array_equal(agents.sniff(pop, field, ANGLE, REACH, TURN, rng), pop.vel)
    field.values[:] = 0.3  # uniform
    np.testing.assert_array_equal(agents.sniff(pop, field, ANGLE, REACH, TURN, rng), pop.vel)
    field.values[:] = 0.0
    field.values[56:60, 49:51] = 1.0  # only on the centre sample
    pop = one_agent((50.0, 50.0), (3.0, 0.0))
    np.testing.assert_array_equal(agents.sniff(pop, field, ANGLE, REACH, TURN, rng), pop.vel)


def test_a_centre_that_ties_the_stronger_side_turns_toward_that_side():
    # Centre and right read 1, left reads 0 (y is down: right of +x is below).
    field = agents.Field((100, 100), (100.0, 100.0))
    field.values[:, 48:] = 1.0
    rng = np.random.default_rng(11)
    pop = one_agent((50.0, 50.0), (3.0, 0.0))
    assert heading(agents.sniff(pop, field, ANGLE, REACH, TURN, rng)[0]) == pytest.approx(TURN)
    # The mirror: centre and left read 1, right reads 0.
    field.values[:] = 0.0
    field.values[:, :52] = 1.0
    assert heading(agents.sniff(pop, field, ANGLE, REACH, TURN, rng)[0]) == pytest.approx(-TURN)


def test_a_dip_ahead_turns_either_way_at_random():
    field = agents.Field((100, 100), (100.0, 100.0))
    field.values[:] = 1.0
    field.values[55:58, 49:51] = 0.0  # a hole right on the centre sample
    pop = agents.Population(400, pos=np.full((400, 2), 50.0), vel=np.tile([3.0, 0.0], (400, 1)))
    new = agents.sniff(pop, field, ANGLE, REACH, TURN, np.random.default_rng(3))
    turned = heading(new)
    assert np.allclose(np.abs(turned), TURN)
    assert 150 < (turned > 0).sum() < 250


def test_each_coin_follows_its_agents_id_not_its_row():
    field = agents.Field((100, 100), (100.0, 100.0))
    field.values[:] = 1.0
    field.values[55:58, 49:51] = 0.0  # a hole on every agent's centre sample
    pop = agents.Population(300, pos=np.full((300, 2), 50.0), vel=np.tile([3.0, 0.0], (300, 1)))
    before = agents.sniff(pop, field, ANGLE, REACH, TURN, np.random.default_rng(12))
    gone = np.zeros(300, bool)
    gone[::3] = True
    pop.kill(gone)  # the survivors' rows move up; their ids do not
    after = agents.sniff(pop, field, ANGLE, REACH, TURN, np.random.default_rng(12))
    np.testing.assert_array_equal(after, before[~gone])


def test_speed_is_kept_and_a_still_agent_stays_still():
    rng = np.random.default_rng(4)
    field = agents.Field((64, 64), (64.0, 64.0), edge=agents.FieldEdge.CLOSED)
    field.values[:] = rng.random((64, 64))
    vel = rng.normal(0, 5, (300, 2))
    vel[:10] = 0.0
    pop = agents.Population(300, pos=rng.uniform(0, 64, (300, 2)), vel=vel)
    new = agents.sniff(pop, field, ANGLE, REACH, TURN, rng)
    np.testing.assert_allclose(np.linalg.norm(new, axis=1), np.linalg.norm(vel, axis=1), atol=1e-6)
    assert not new[:10].any()


def test_sniffs_the_channel_it_is_told_and_wraps_at_the_seam():
    field = agents.Field((100, 100), (100.0, 100.0), channels=2)
    field.values[:, 52:, 1] = 1.0  # channel 1 only, below
    rng = np.random.default_rng(5)
    pop = one_agent((50.0, 50.0), (3.0, 0.0))
    assert not np.allclose(agents.sniff(pop, field, ANGLE, REACH, TURN, rng, channel=1), pop.vel)
    np.testing.assert_array_equal(agents.sniff(pop, field, ANGLE, REACH, TURN, rng), pop.vel)
    # Near the right edge, the trail on the far side of the seam is ahead to the right.
    wrap = agents.Field((100, 100), (100.0, 100.0))
    wrap.values[:6, 52:] = 1.0
    edge = one_agent((98.0, 50.0), (3.0, 0.0))
    assert heading(agents.sniff(edge, wrap, ANGLE, REACH, TURN, rng)[0]) == pytest.approx(TURN)
    closed = agents.Field((100, 100), (100.0, 100.0), edge=agents.FieldEdge.CLOSED)
    closed.values[:6, 52:] = 1.0  # a wall: nothing is ahead of it
    np.testing.assert_array_equal(agents.sniff(edge, closed, ANGLE, REACH, TURN, rng), edge.vel)


def test_the_same_seed_gives_the_same_turns():
    field = agents.Field((50, 50), (50.0, 50.0))
    field.values[:] = np.random.default_rng(6).random((50, 50))
    pos = np.random.default_rng(7).uniform(0, 50, (500, 2))
    vel = np.random.default_rng(8).normal(0, 2, (500, 2))
    a = agents.sniff(
        agents.Population(500, pos=pos, vel=vel), field, ANGLE, 3.0, TURN, np.random.default_rng(9)
    )
    b = agents.sniff(
        agents.Population(500, pos=pos, vel=vel), field, ANGLE, 3.0, TURN, np.random.default_rng(9)
    )
    np.testing.assert_array_equal(a, b)


def trail_share(turn, steps=600):
    """The share of the trail held by the top 10% of cells after a seeded run."""
    rng = np.random.default_rng(10)
    n, size = 3000, 100.0
    field = agents.Field((100, 100), (size, size), diffusion=1.0, decay=0.3)
    angle = rng.uniform(0, 2 * np.pi, n)
    pop = agents.Population(
        n, pos=rng.uniform(0, size, (n, 2)), vel=3.0 * np.stack([np.cos(angle), np.sin(angle)], 1)
    )
    dt = 1 / 10
    for _ in range(steps):
        pop.vel[:] = agents.sniff(pop, field, 0.6, 5.0, turn, rng)
        pop.pos[:] = (pop.pos + pop.vel * dt) % size
        field.deposit(pop.pos, 1.0)
        field.step(dt)
    cells = np.sort(field.values.ravel())[::-1]
    return cells[: len(cells) // 10].sum() / cells.sum()


def test_sniffing_concentrates_the_trail_into_a_network():
    assert trail_share(0.5) >= 2 * trail_share(0.0)


@pytest.mark.parametrize(
    "bad",
    [
        {"angle": -0.1},
        {"angle": float("nan")},
        {"reach": 0.0},
        {"turn": -1.0},
        {"channel": 1},
        {"channel": True},
    ],
)
def test_bad_arguments_raise(bad):
    args = {"angle": ANGLE, "reach": REACH, "turn": TURN, "rng": np.random.default_rng(0)}
    args.update(bad)
    with pytest.raises(ValueError):
        agents.sniff(one_agent((1.0, 1.0), (1.0, 0.0)), agents.Field((9, 9), (9.0, 9.0)), **args)


def test_a_position_that_is_not_finite_raises():
    field = agents.Field((9, 9), (9.0, 9.0), edge=agents.FieldEdge.CLOSED)
    for bad in (float("nan"), float("inf")):
        pop = one_agent((bad, 1.0), (1.0, 0.0))
        with pytest.raises(ValueError, match="finite"):
            agents.sniff(pop, field, ANGLE, REACH, TURN, np.random.default_rng(0))


def test_an_empty_population_gives_no_velocities():
    field = agents.Field((9, 9), (9.0, 9.0))
    out = agents.sniff(agents.Population(0), field, ANGLE, REACH, TURN, np.random.default_rng(0))
    assert out.shape == (0, 2)
