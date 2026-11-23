"""kiln.agents.primordial: the turn alpha + beta * N * sign(L - R), speed kept, cells form."""

import numpy as np
import pytest

from kiln import agents

ALPHA, BETA = np.pi, np.radians(17)  # the paper's regime
SPEED, RADIUS, DENSITY = 0.67, 5.0, 0.08


def heading(v):
    return np.arctan2(v[..., 1], v[..., 0])


def turned(pos, vel=None, alpha=ALPHA, beta=BETA, agent=0):
    """The turn of one agent (the first by default) for agents at ``pos``, after a sense."""
    pos = np.asarray(pos, float)
    vel = np.tile([SPEED, 0.0], (len(pos), 1)) if vel is None else np.asarray(vel, float)
    pop = agents.Population(len(pos), pos=pos, vel=vel)
    pop.sense(RADIUS)
    new = agents.primordial(pop, RADIUS, alpha, beta)
    return heading(new[agent]) - heading(vel[agent]), new


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def test_a_lone_agent_turns_by_alpha():
    turn, new = turned([(10.0, 10.0)], alpha=0.7)
    assert turn == pytest.approx(0.7)
    assert np.hypot(*new[0]) == pytest.approx(SPEED, abs=1e-6)


def test_one_neighbour_turns_it_away_from_that_side():
    # Kiln's axes have y down: +y is on the right of a heading along +x, and a positive
    # turn is clockwise on the screen, toward the right.
    right = turned([(10.0, 10.0), (12.0, 12.0)], alpha=0.5, beta=0.2)[0]
    assert wrap(right) == pytest.approx(0.5 - 0.2)
    left = turned([(10.0, 10.0), (12.0, 8.0)], alpha=0.5, beta=0.2)[0]
    assert wrap(left) == pytest.approx(0.5 + 0.2)


def test_the_second_agent_of_a_pair_turns_as_the_first_does():
    # Agent 1 at (12, 12) heading +x has agent 0 at (10, 10) on its left (-y).
    turn = turned([(10.0, 10.0), (12.0, 12.0)], alpha=0.5, beta=0.2, agent=1)[0]
    assert wrap(turn) == pytest.approx(0.5 + 0.2)


def test_a_neighbour_dead_ahead_counts_but_is_on_neither_side():
    ahead = turned([(10.0, 10.0), (12.0, 10.0)], alpha=0.5, beta=0.2)[0]
    assert wrap(ahead) == pytest.approx(0.5)
    behind = turned([(10.0, 10.0), (8.0, 10.0)], alpha=0.5, beta=0.2)[0]
    assert wrap(behind) == pytest.approx(0.5)
    # N = 2 with one on the right: alpha - 2 beta, not alpha - beta
    mixed = turned([(10.0, 10.0), (12.0, 12.0), (12.0, 10.0)], alpha=0.5, beta=0.2)[0]
    assert wrap(mixed) == pytest.approx(0.5 - 2 * 0.2)


def test_the_turn_grows_with_the_count_and_follows_the_majority_side():
    two_right = turned([(10, 10), (12, 12), (11, 13)], alpha=0.5, beta=0.1)[0]
    assert wrap(two_right) == pytest.approx(0.5 - 0.2)
    two_one = turned([(10, 10), (12, 12), (11, 13), (12, 8)], alpha=0.5, beta=0.1)[0]
    assert wrap(two_one) == pytest.approx(0.5 - 0.3)  # N = 3, more on the right
    even = turned([(10, 10), (12, 12), (12, 8)], alpha=0.5, beta=0.1)[0]
    assert wrap(even) == pytest.approx(0.5)  # a tie turns by alpha alone


def test_the_sides_follow_the_heading_not_the_screen():
    # Heading along +y (down the screen): its right is -x.
    vel = [(0.0, SPEED), (0.0, SPEED)]
    turn = turned([(10.0, 10.0), (8.0, 12.0)], vel=vel, alpha=0.5, beta=0.2)[0]
    assert wrap(turn) == pytest.approx(0.5 - 0.2)


def test_speed_is_kept_and_a_still_agent_stays_still():
    rng = np.random.default_rng(3)
    pop = agents.Population(300, pos=rng.uniform(0, 30, (300, 2)), vel=rng.normal(0, 2, (300, 2)))
    pop.vel[:5] = 0.0
    pop.sense(RADIUS)
    new = agents.primordial(pop, RADIUS, ALPHA, BETA)
    np.testing.assert_allclose(np.hypot(*new.T), np.hypot(*pop.vel.T), atol=1e-6)
    assert (new[:5] == 0).all()


def test_it_senses_for_itself_at_its_radius_and_checks_its_arguments():
    pos = [(10.0, 10.0), (12.0, 12.0), (30.0, 10.0)]
    pop = agents.Population(3, pos=pos, vel=np.tile([SPEED, 0.0], (3, 1)))
    unsensed = agents.primordial(pop, RADIUS, 0.5, 0.2)
    assert wrap(heading(unsensed[0])) == pytest.approx(0.5 - 0.2)
    pop.sense(40.0)  # a larger sense is searched again for the smaller radius
    np.testing.assert_allclose(agents.primordial(pop, RADIUS, 0.5, 0.2), unsensed)
    with pytest.raises(ValueError, match="finite"):
        agents.primordial(pop, RADIUS, float("nan"), BETA)
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="radius"):
            agents.primordial(pop, bad, ALPHA, BETA)
    flat = agents.Population(2, dim=3)
    with pytest.raises(ValueError, match="2D"):
        agents.primordial(flat, RADIUS, ALPHA, BETA)
    assert agents.primordial(agents.Population(0), RADIUS, ALPHA, BETA).shape == (0, 2)


def soup(steps, side=100.0, seed=1):
    """The paper's regime on a torus: neighbours found over the edges from a 3 x 3 tiling.

    ``pop.sense`` does not wrap, so each step senses a tiling of the world that is nine
    times as large, and takes the turns of its centre tile. Returns the mean neighbour
    count at steps 0, steps // 2 and steps.
    """
    rng = np.random.default_rng(seed)
    n = int(DENSITY * side * side)
    pos = rng.uniform(0, side, (n, 2))
    around = rng.uniform(0, 2 * np.pi, n)
    vel = SPEED * np.column_stack([np.cos(around), np.sin(around)])
    shifts = np.array([(0, 0)] + [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j])
    offsets = np.repeat(shifts * side, n, axis=0).astype(float)  # the world itself comes first
    means = []
    for step in range(steps + 1):
        tiled = agents.Population(
            9 * n, pos=np.tile(pos, (9, 1)) + offsets, vel=np.tile(vel, (9, 1))
        )
        tiled.sense(RADIUS)
        if step in (0, steps // 2, steps):
            means.append(tiled.senses.count[:n].mean())
        vel = agents.primordial(tiled, RADIUS, ALPHA, BETA)[:n]
        pos = (pos + vel) % side
    return means


def test_a_soup_at_the_papers_regime_gathers_into_clusters():
    start, middle, end = soup(1000)
    print(f"\nmean neighbours at step 0, 500, 1000: {start:.2f}, {middle:.2f}, {end:.2f}")
    assert 5.0 < start < 7.5  # about 0.08 * pi * 5**2
    assert end >= 1.5 * start
