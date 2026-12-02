"""kiln.agents: pursue, evade, follow_path, contain, avoid, the field of view and wander's rate."""

import math

import numpy as np
import pytest

from kiln import agents

DT = 1 / 60


def angle_of(v):
    return np.arctan2(v[..., 1], v[..., 0])


# Pursue and evade.


def test_pursue_aims_where_the_target_will_be():
    pop = agents.Population(2, pos=np.array([[0.0, 0.0], [0.0, 0.0]]))
    # 30 units away at 10 units a second: three seconds, so it leads by 3 * target_vel.
    force = agents.pursue(pop, (30.0, 0.0), (0.0, 10.0), max_speed=10.0)
    np.testing.assert_allclose(force[0], np.array([30.0, 30.0]) / math.sqrt(2) / 3)
    # A still target is seek's.
    np.testing.assert_allclose(
        agents.pursue(pop, (30.0, 40.0), (0.0, 0.0), 10.0), agents.seek(pop, (30.0, 40.0), 10.0)
    )
    still = agents.pursue(pop, (30.0, 0.0), (0.0, 10.0), max_speed=0.0)
    assert not still.any()


def run_chase(steer, start, target_speed=40.0, max_speed=60.0, weight=3.0):
    """Steps until the chaser is within 5 units of a target moving right; the step count."""
    pos = np.array([start], np.float64)
    pop = agents.Population(1, pos=pos)
    target = np.array([0.0, 0.0])
    target_vel = np.array([target_speed, 0.0])
    for step in range(1, 3000):
        if steer == "seek":
            force = agents.seek(pop, target, max_speed)
        else:
            force = agents.pursue(pop, target, target_vel, max_speed)
        pop.vel += weight * force * DT
        pop.step(DT, max_speed=max_speed)
        target = target + target_vel * DT
        if np.linalg.norm(pop.pos[0] - target) < 5.0:
            return step
    return math.inf


@pytest.mark.parametrize(
    "start", [(0.0, 300.0), (200.0, 250.0), (-100.0, 300.0), (300.0, -200.0), (100.0, 150.0)]
)
def test_a_pursuer_catches_a_straight_moving_target_sooner_than_a_seeker(start):
    # From off the target's line (on it, the two are the same), leading it cuts a corner:
    # 15% to 35% fewer steps over these starts.
    pursued, sought = run_chase("pursue", start), run_chase("seek", start)
    assert pursued < 0.9 * sought < math.inf


def test_evade_runs_from_where_the_threat_will_be_within_its_radius():
    pop = agents.Population(2, pos=np.array([[0.0, 0.0], [100.0, 0.0]]))
    # 20 units away at 10 units a second: the threat will be 2 s further up, at (20, 20).
    force = agents.evade(pop, (20.0, 0.0), (0.0, 10.0), max_speed=10.0, radius=50.0)
    np.testing.assert_allclose(force[0], [-10 / math.sqrt(2), -10 / math.sqrt(2)])
    assert force[1].tolist() == [0.0, 0.0]  # 80 units away: out of reach
    per_agent = agents.evade(pop, pop.pos[::-1], np.zeros((2, 2)), max_speed=np.array([1.0, 2.0]))
    np.testing.assert_allclose(per_agent, [[-1.0, 0.0], [2.0, 0.0]])


def test_max_lead_caps_how_far_ahead_pursue_and_evade_aim():
    pop = agents.Population(1, pos=np.zeros((1, 2)))
    # Three seconds away at 10 units a second; capped at one, it leads by one second.
    force = agents.pursue(pop, (30.0, 0.0), (0.0, 10.0), 10.0, max_lead=1.0)
    np.testing.assert_allclose(force[0], np.array([30.0, 10.0]) / math.hypot(30, 10) * 10)
    force = agents.evade(pop, (30.0, 0.0), (0.0, 10.0), 10.0, max_lead=1.0)
    np.testing.assert_allclose(force[0], -np.array([30.0, 10.0]) / math.hypot(30, 10) * 10)
    np.testing.assert_allclose(  # a cap of 0 is seek
        agents.pursue(pop, (30.0, 0.0), (0.0, 10.0), 10.0, max_lead=0.0),
        agents.seek(pop, (30.0, 0.0), 10.0),
    )
    with pytest.raises(ValueError, match="max_lead"):
        agents.pursue(pop, (30.0, 0.0), (0.0, 10.0), 10.0, max_lead=-1.0)


# Path following.


def circle(centre, radius, points):
    a = np.linspace(0, 2 * np.pi, points, endpoint=False)
    return np.asarray(centre) + radius * np.column_stack([np.cos(a), np.sin(a)])


def test_path_followers_stay_within_the_radius_of_a_circular_path():
    rng = np.random.default_rng(0)
    n, centre, big_r, width = 300, np.array([400.0, 300.0]), 200.0, 12.0
    path = circle(centre, big_r, 48)
    a = rng.uniform(0, 2 * np.pi, n)
    start = centre + (big_r + rng.uniform(-width, width, n))[:, None] * np.column_stack(
        [np.cos(a), np.sin(a)]
    )
    pop = agents.Population(n, pos=start, vel=rng.normal(0, 30, (n, 2)))
    inside = []
    for _ in range(1200):
        force = agents.follow_path(pop, path, width, max_speed=80.0, closed=True)
        pop.vel += 3 * force * DT
        pop.step(DT, max_speed=80.0)
        off = np.abs(np.linalg.norm(pop.pos - centre, axis=1) - big_r)
        inside.append(off < width)
    inside = np.array(inside)
    assert inside.mean() >= 0.95
    assert inside[-600:].all()  # once settled, every one of them stays on it
    # They go round in the path's order (anticlockwise in y-up maths, so the angle grows).
    r, v = pop.pos - centre, pop.vel
    assert (r[:, 0] * v[:, 1] - r[:, 1] * v[:, 0] > 0).all()


def test_follow_path_steers_back_toward_a_point_further_along():
    pop = agents.Population(2, pos=np.array([[5.0, 50.0], [5.0, 2.0]]))
    path = np.array([[0.0, 0.0], [100.0, 0.0]])
    force = agents.follow_path(pop, path, radius=10.0, max_speed=10.0)
    # Far off: toward (15, 0), 10 along from the nearest point (5, 0). Within: along it.
    np.testing.assert_allclose(force[0], np.array([10.0, -50.0]) / math.hypot(10, 50) * 10)
    np.testing.assert_allclose(force[1], [10.0, 0.0])
    with pytest.raises(ValueError, match="m >= 2"):
        agents.follow_path(pop, np.array([[0.0, 0.0]]), 10.0, 10.0)
    with pytest.raises(ValueError, match="radius"):
        agents.follow_path(pop, path, 0.0, 10.0)


# Containment.


def test_contain_keeps_wanderers_inside_the_bounds():
    rng = np.random.default_rng(1)
    n, size = 1000, np.array([800.0, 600.0])
    bounds = (np.zeros(2), size)
    pop = agents.Population(
        n, pos=rng.uniform(50, size - 50, (n, 2)), vel=rng.normal(0, 60, (n, 2))
    )
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    for _ in range(10_000):
        force = agents.wander(pop, 80.0, rng) + 4 * agents.contain(pop, bounds, 40.0, 100.0)
        pop.vel += force * DT
        pop.step(DT, max_speed=100.0)
        lo = np.minimum(lo, pop.pos.min(axis=0))
        hi = np.maximum(hi, pop.pos.max(axis=0))
    assert (lo > 0).all() and (hi < size).all()
    assert (lo < 40).all() and (hi > size - 40).all()  # they did go within the margin


def test_contain_turns_only_the_agents_near_a_wall():
    pop = agents.Population(
        3,
        pos=np.array([[5.0, 50.0], [50.0, 50.0], [95.0, 95.0]]),
        vel=np.array([[-3.0, 2.0], [-3.0, 2.0], [20.0, 1.0]]),
    )
    force = agents.contain(pop, ((0, 0), (100, 100)), margin=10.0, max_speed=10.0)
    np.testing.assert_allclose(force, [[8.0, 0.0], [0.0, 0.0], [-25.0, -6.0]])
    with pytest.raises(ValueError, match="two corners"):
        agents.contain(pop, ((0, 0, 0), (1, 1, 1)), 10.0, 10.0)


def run_contained(steer, steps=1200):
    """An agent in a 400 x 200 box with a 40 margin, steered by ``steer`` and contain x 4."""
    pop = agents.Population(1, pos=np.array([[200.0, 100.0]]))
    vx = []
    for _ in range(steps):
        force = steer(pop) + 4 * agents.contain(pop, ((0, 0), (400, 200)), 40.0, 100.0)
        pop.vel += force * DT
        pop.step(DT, max_speed=100.0)
        vx.append(pop.vel[0, 0])
    return pop, np.array(vx)


def test_contain_settles_an_agent_pushed_outward_instead_of_jittering():
    # Seeking a point past the left wall: the wall's push grows toward it, so the agent
    # settles where the two balance, 1 = 4 * (1 - x / 40) at x = 30, and stays put.
    pop, vx = run_contained(lambda pop: agents.seek(pop, (-100.0, 100.0), 100.0))
    assert pop.pos[0, 0] == pytest.approx(30.0, abs=1e-3)
    assert np.abs(vx[-600:]).max() < 1e-6  # no turning back and forth
    # Arriving at a point inside the margin, it comes to rest as near as the forces
    # balance: -2 (x - 20) + 400 (1 - x / 40) = 0 at x = 110 / 3.
    pop, vx = run_contained(lambda pop: agents.arrive(pop, (20.0, 100.0), 100.0, 50.0))
    assert pop.pos[0, 0] == pytest.approx(110 / 3, abs=1e-3)
    assert np.abs(vx[-600:]).max() < 1e-6


@pytest.mark.parametrize(
    "bounds, margin, match",
    [
        (((10, 10), (0, 0)), 1.0, "lowest corner"),
        (((0, 0), (0, 10)), 0.0, "lowest corner"),
        (((0, np.nan), (10, 10)), 1.0, "finite"),
        (((0, 0), (10, 100)), 5.5, "half the box"),
        (((0, 0), (10, 10)), -1.0, "0 or more"),
    ],
)
def test_contain_checks_its_box(bounds, margin, match):
    pop = agents.Population(1, pos=np.array([[4.0, 5.0]]))
    with pytest.raises(ValueError, match=match):
        agents.contain(pop, bounds, margin, 1.0)


def test_contain_with_no_margin_turns_back_only_agents_outside():
    pop = agents.Population(
        3, pos=np.array([[-1.0, 5.0], [5.0, 5.0], [5.0, 11.0]]), vel=np.full((3, 2), 2.0)
    )
    force = agents.contain(pop, ((0, 0), (10, 10)), 0.0, 3.0)
    np.testing.assert_allclose(force, [[1.0, 0.0], [0.0, 0.0], [0.0, -5.0]])
    assert agents.contain(pop, ((0, 0), (10, 10)), 5.0, 3.0).shape == (3, 2)  # half: fine


# Obstacle avoidance.


def test_avoid_turns_round_an_obstacle_ahead_and_ignores_the_rest():
    pop = agents.Population(
        4,
        pos=np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]),
        vel=np.array([[10.0, 1.0], [10.0, 0.0], [-10.0, 0.0], [0.0, 0.0]]),
    )
    centers = np.array([[50.0, 0.0]])
    force = agents.avoid(pop, centers, 30.0, look_ahead=3.0)
    # Toward the tangent on the side it leans to: 36.87 degrees left of the centre.
    turned = pop.vel[0] + force[0]
    assert angle_of(turned) == pytest.approx(math.asin(30 / 50))
    assert np.linalg.norm(turned) == pytest.approx(np.linalg.norm(pop.vel[0]))
    assert abs(angle_of(pop.vel[1] + force[1])) == pytest.approx(math.asin(30 / 50))  # head on
    assert not force[2:].any()  # heading away, and standing still
    assert not agents.avoid(pop, centers, 30.0, look_ahead=1.0).any()  # too far to see


def test_avoid_steers_round_the_obstacle_the_look_ahead_enters_first():
    pop = agents.Population(1, pos=np.zeros((1, 2)), vel=np.array([[10.0, 0.0]]))
    big, small = np.array([40.0, 9.0]), np.array([36.0, -0.5])
    # The big disc's edge is nearer (31 units against 34), but the line enters the small
    # one first (at 34.06 units against 35.64).
    centers, radii = np.array([big, small]), np.array([10.0, 2.0])
    turned = pop.vel[0] + agents.avoid(pop, centers, radii, look_ahead=10.0)[0]
    expected = angle_of(small) + math.asin(2.0 / np.linalg.norm(small))
    assert angle_of(turned) == pytest.approx(expected)
    # Inside an obstacle, it heads out of it, even with another one ahead.
    pop.pos[0] = big + (0.0, -9.5)
    turned = pop.vel[0] + agents.avoid(pop, centers, radii, look_ahead=10.0)[0]
    np.testing.assert_allclose(turned, [0.0, -10.0], atol=1e-12)


def test_an_agent_at_an_obstacles_centre_keeps_its_heading_out():
    pop = agents.Population(1, pos=np.array([[10.0, 10.0]]), vel=np.array([[5.0, 0.0]]))
    assert not agents.avoid(pop, [[10.0, 10.0]], 3.0).any()
    for _ in range(60):
        pop.vel += agents.avoid(pop, [[10.0, 10.0]], 3.0) * DT
        pop.step(DT, max_speed=5.0)
    assert pop.pos[0, 0] == pytest.approx(15.0)  # out, at the speed it had


def test_avoid_looks_one_second_ahead_unless_told():
    pop = agents.Population(1, pos=np.zeros((1, 2)), vel=np.array([[10.0, 1.0]]))
    centers = np.array([[12.0, 0.0]])  # the line enters it 8 units ahead
    np.testing.assert_array_equal(
        agents.avoid(pop, centers, 4.0), agents.avoid(pop, centers, 4.0, look_ahead=1.0)
    )
    assert agents.avoid(pop, centers, 4.0).any()
    assert not agents.avoid(pop, centers, 4.0, look_ahead=0.5).any()
    with pytest.raises(TypeError):
        agents.avoid(pop, centers, 4.0, 1.0)  # look_ahead is keyword-only


def test_avoiders_never_enter_the_obstacles():
    rng = np.random.default_rng(2)
    n = 400
    centers = np.array([[300.0, 200.0], [500.0, 260.0], [420.0, 120.0]])
    radii = np.array([40.0, 30.0, 25.0])
    pos = np.column_stack([rng.uniform(0, 100, n), rng.uniform(100, 300, n)])
    pop = agents.Population(n, pos=pos, vel=np.tile([60.0, 0.0], (n, 1)))
    closest = np.inf
    for _ in range(900):
        # Avoiding comes first: an agent steers round an obstacle, or else on its way.
        dodge = agents.avoid(pop, centers, radii + 2.0, look_ahead=1.0)  # agents 2 units wide
        on_its_way = agents.seek(pop, pop.pos + (100.0, 0.0), 60.0)
        force = np.where(dodge.any(axis=1, keepdims=True), 4 * dodge, on_its_way)
        pop.vel += force * DT
        pop.step(DT, max_speed=60.0)
        gaps = np.linalg.norm(pop.pos[:, None] - centers[None], axis=2) - radii
        closest = min(closest, gaps.min())
    assert 0 < closest < 2.0  # they graze the grown edge, at most a hair inside it
    assert (pop.pos[:, 0] > 600).mean() > 0.95  # and got past them


# The field of view.


def test_neighbours_behind_a_90_degree_cone_are_not_counted():
    pos = np.array(
        [
            [0.0, 0.0],  # looks along +x
            [5.0, 0.0],  # dead ahead
            [3.5, 3.0],  # 40.6 degrees off: inside the 45 degree half-angle
            [3.0, 3.5],  # 49.4 degrees off: just outside
            [0.0, 5.0],  # beside
            [-6.0, 0.0],  # behind
        ]
    )
    vel = np.zeros((6, 2))
    vel[0] = (2.0, 0.0)
    vel[5] = (0.0, 1.0)  # looks up, so sees no one: all are to its right
    pop = agents.Population(6, pos=pos, vel=vel)
    senses = pop.sense(12.0, fov=np.pi / 2)
    assert senses.fov == pytest.approx(np.pi / 2)
    assert senses.count.tolist() == [2, 5, 5, 5, 5, 0]  # the still ones see all around
    assert senses.nearest[0] == 2 and senses.nearest[5] == -1
    assert pop.sense(12.0).count.tolist() == [5] * 6  # no cone: all around
    assert "cone" in repr(pop.sense(12.0, fov=1.0))


def test_steering_reuses_the_cone_of_the_last_sense():
    rng = np.random.default_rng(4)
    n, radius, fov = 300, 3.0, np.radians(200)
    pop = agents.Population(n, pos=rng.uniform(0, 30, (n, 2)), vel=rng.normal(0, 1, (n, 2)))
    pop.vel[:5] = 0.0
    offset = pop.pos[None, :] - pop.pos[:, None]  # [i, j]: from i to j
    dist = np.linalg.norm(offset, axis=2)
    heading = pop.vel / np.maximum(np.linalg.norm(pop.vel, axis=1, keepdims=True), 1e-300)
    ahead = np.einsum("ijk,ik->ij", offset, heading)
    sees = (dist < radius) & ((ahead >= np.cos(fov / 2) * dist) | (np.arange(n) < 5)[:, None])
    np.fill_diagonal(sees, False)
    count = sees.sum(axis=1)
    has = count > 0
    assert (sees != sees.T).any()  # one way
    pop.sense(radius, fov=fov)
    assert pop.senses.count.tolist() == count.tolist()
    mean = lambda v: sees @ v / np.maximum(count, 1)[:, None]  # noqa: E731
    np.testing.assert_allclose(agents.align(pop, radius)[has], (mean(pop.vel) - pop.vel)[has])
    np.testing.assert_allclose(agents.cohere(pop, radius)[has], (mean(pop.pos) - pop.pos)[has])
    away = -offset / np.where(sees, dist, np.inf)[..., None]
    push = (away * np.where(sees, radius - dist, 0)[..., None]).sum(axis=1)
    np.testing.assert_allclose(agents.separate(pop, radius), push, atol=1e-12)
    # At a smaller radius, the sensed pairs again, through the same cone.
    small = sees & (dist < 2.0)
    away2 = -offset / np.where(small, dist, np.inf)[..., None]
    push2 = (away2 * np.where(small, 2.0 - dist, 0)[..., None]).sum(axis=1)
    np.testing.assert_allclose(agents.separate(pop, 2.0), push2, atol=1e-12)


def test_a_full_circle_sees_what_no_cone_sees_and_bad_fovs_raise():
    rng = np.random.default_rng(5)
    pop = agents.Population(200, pos=rng.uniform(0, 20, (200, 2)), vel=rng.normal(0, 1, (200, 2)))
    assert pop.sense(2.0, fov=2 * np.pi).count.tolist() == pop.sense(2.0).count.tolist()
    for fov in (0.0, -1.0, 7.0):
        with pytest.raises(ValueError, match="fov"):
            pop.sense(2.0, fov=fov)


def test_the_cone_keeps_its_sensed_heading_for_agents_that_moved_since():
    rng = np.random.default_rng(6)
    n, radius, fov = 300, 3.0, np.radians(150)
    pop = agents.Population(n, pos=rng.uniform(0, 30, (n, 2)), vel=rng.normal(0, 1, (n, 2)))
    pop.vel[:5] = 0.0
    heading = pop.vel / np.maximum(np.linalg.norm(pop.vel, axis=1, keepdims=True), 1e-300)
    still = np.arange(n) < 5
    sensed = np.linalg.norm(pop.pos[None, :] - pop.pos[:, None], axis=2) < radius
    count = pop.sense(radius, fov=fov).count.copy()
    pop.vel[:] = rng.normal(0, 1, (n, 2))  # new headings: the cones keep the sensed ones
    pop.pos += 0.4 * pop.vel  # and everyone moves
    offset = pop.pos[None, :] - pop.pos[:, None]
    dist = np.linalg.norm(offset, axis=2)
    ahead = np.einsum("ijk,ik->ij", offset, heading)
    for r in (radius, 2.0):
        # The pairs sensed, still closer than r, and in the cone from where they are now.
        sees = sensed & (dist < r) & ((ahead >= np.cos(fov / 2) * dist) | still[:, None])
        np.fill_diagonal(sees, False)
        has = sees.any(axis=1)
        mean = lambda v, s=sees: s @ v / np.maximum(s.sum(axis=1), 1)[:, None]  # noqa: E731
        np.testing.assert_allclose(agents.align(pop, r)[has], (mean(pop.vel) - pop.vel)[has])
        np.testing.assert_allclose(agents.cohere(pop, r)[has], (mean(pop.pos) - pop.pos)[has])
        away = -offset / np.where(sees, dist, np.inf)[..., None]
        push = (away * np.where(sees, r - dist, 0)[..., None]).sum(axis=1)
        np.testing.assert_allclose(agents.separate(pop, r), push, atol=1e-12)
    assert pop.senses.count.tolist() == count.tolist()  # what was sensed stays as it was


def test_a_full_circle_sees_a_neighbour_exactly_behind():
    # Pairs 10 apart on a grid, each leader with a neighbour exactly behind it: a cos of
    # pi rounds to just above -1, which would drop it.
    rng = np.random.default_rng(7)
    k = 400
    angle = rng.uniform(0, 2 * np.pi, k)
    heading = np.column_stack([np.cos(angle), np.sin(angle)])
    lead = 10.0 * np.column_stack([np.arange(k) % 20, np.arange(k) // 20]) + rng.uniform(-1, 1)
    behind = lead - rng.uniform(0.1, 1.9, (k, 1)) * heading
    vel = np.concatenate([heading * rng.uniform(0.1, 100, (k, 1)), np.zeros((k, 2))])
    pop = agents.Population(2 * k, pos=np.concatenate([lead, behind]), vel=vel)
    assert (pop.sense(2.0, fov=2 * np.pi).count == 1).all()
    pop.sense(2.0)
    no_cone = agents.separate(pop, 2.0)
    pop.sense(2.0, fov=2 * np.pi)
    np.testing.assert_array_equal(agents.separate(pop, 2.0), no_cone)  # both ways, as no cone


def test_fov_is_keyword_only():
    pop = agents.Population(2, pos=np.zeros((2, 2)))
    with pytest.raises(TypeError):
        pop.sense(2.0, 1.0)
    with pytest.raises(TypeError):
        agents.Senses(pop, 2.0, 1.0)


def test_separate_mask_holds_inside_a_view_cone():
    """``separate(mask=)`` keeps only masked pairs with fov senses too (a merge regression)."""
    rng = np.random.default_rng(11)
    n, radius, fov = 200, 6.0, np.radians(180)
    pos = rng.uniform(0, 40, (n, 2))
    vel = rng.normal(0, 1, (n, 2))
    pop = agents.Population(n, pos=pos, vel=vel)
    mask = rng.random(n) < 0.4
    pop.sense(radius, fov=fov)
    masked = agents.separate(pop, radius, mask)
    assert masked[mask].any() and not masked[~mask].any()
    alone = agents.Population(int(mask.sum()), pos=pos[mask], vel=vel[mask])
    alone.sense(radius, fov=fov)
    np.testing.assert_allclose(masked[mask], agents.separate(alone, radius), atol=1e-12)
    pop.sense(radius, fov=fov)
    assert not np.allclose(agents.separate(pop, radius)[mask], masked[mask])


# Wander and the step rate.


def heading_spread(hz, seconds=10.0, n=20_000, speed=50.0, strength=120.0, **kw):
    """The variance of how far wander turns n agents' headings in ``seconds`` at ``hz``."""
    dt = 1.0 / hz
    rng = np.random.default_rng(3)
    pop = agents.Population(n, pos=np.zeros((n, 2)), vel=np.tile([speed, 0.0], (n, 1)))
    turned = np.zeros(n)
    for _ in range(round(seconds * hz)):
        before = angle_of(pop.vel)
        pop.vel += agents.wander(pop, strength, rng, **kw) * dt
        pop.step(dt, max_speed=speed)  # at its top speed, as a wanderer runs: only turns
        turned += np.angle(np.exp(1j * (angle_of(pop.vel) - before)))
    return turned.var()


def test_wander_rate_spreads_headings_alike_at_30_60_and_120_hz():
    spread = {hz: heading_spread(hz, dt=1.0 / hz) for hz in (30, 60, 120)}
    assert max(spread.values()) <= 1.10 * min(spread.values()), spread
    # A sideways kick of strength * sqrt((1/60) / dt) * dt / speed radians a step, 1 / dt
    # steps a second: strength^2 / (60 speed^2) rad^2 a second, 0.96 over 10 s.
    for value in spread.values():
        assert value == pytest.approx(120.0**2 * 10 / (60 * 50.0**2), rel=0.05)


def test_wander_rate_without_dt_spreads_with_the_step_length():
    # The default is the 60 Hz push: a push drawn every step spreads headings in
    # proportion to dt, so 30 Hz spreads them about twice as far as 60 Hz, 4x 120 Hz.
    assert heading_spread(30) / heading_spread(120) == pytest.approx(4.0, rel=0.1)


def test_wander_rate_dt_is_given_by_name():
    # The same rule as inside an Agent step, where a third positional argument is refused.
    pop = agents.Population(4, vx=np.full(4, 50.0))
    with pytest.raises(TypeError):
        agents.wander(pop, 7.0, np.random.default_rng(5), 1 / 30)


def test_wander_rate_default_is_the_60_hz_push():
    pop = agents.Population(50, vel=np.random.default_rng(1).normal(0, 10, (50, 2)))
    plain = agents.wander(pop, 7.0, np.random.default_rng(2))
    np.testing.assert_array_equal(agents.wander(pop, 7.0, np.random.default_rng(2), dt=DT), plain)
    np.testing.assert_allclose(
        agents.wander(pop, 7.0, np.random.default_rng(2), dt=DT / 4), 2.0 * plain, rtol=1e-12
    )
    assert not agents.wander(pop, 7.0, np.random.default_rng(2), dt=0.0).any()
    for bad in (-DT, math.nan, math.inf):
        with pytest.raises(ValueError, match="dt"):
            agents.wander(pop, 7.0, np.random.default_rng(2), dt=bad)


class WandersAt(agents.Agent):
    fx: float = 0.0
    fy: float = 0.0

    def step(self, strength, dt):
        self.fx, self.fy = agents.wander(self, strength, dt=dt)


class WandersAtDebug(WandersAt):
    debug = True


@pytest.mark.parametrize("kind", [WandersAt, WandersAtDebug], ids=["compiled", "debug"])
def test_wander_rate_inside_an_agent_step(kind):
    vel = np.random.default_rng(5).normal(0, 10, (40, 2))
    forces = []
    for dt in (DT, DT / 4, 0.0):
        pop = kind.population(40, vel=vel)
        kind.run(pop, 7.0, dt, rng=np.random.default_rng(6))  # the same draws each time
        forces.append(np.column_stack([pop.fx, pop.fy]))
    at_60, at_240, still = forces
    assert np.abs(at_60).max() > 0
    np.testing.assert_allclose(at_240, 2.0 * at_60, rtol=1e-12)
    assert not still.any()
