"""kiln.agents.blocked: agents stay out of wall cells, slide along them, stop in corners."""

import numpy as np
import pytest

from kiln import agents

SIDE = 20  # cells, each 1 world unit


def walled(edge="wrap", solid=(), channels=1):
    """A field of permeability, open everywhere but at the ``(i, j)`` cells in ``solid``."""
    walls = agents.Field((SIDE, SIDE), (float(SIDE), float(SIDE)), edge=edge, channels=channels)
    walls.values[:] = 1.0
    for i, j in solid:
        walls.values[i, j] = 0.0
    return walls


def one(pos, vel):
    return agents.Population(1, pos=np.array([pos], float), vel=np.array([vel], float))


def wall_block(i0, i1, j0, j1):
    return [(i, j) for i in range(i0, i1) for j in range(j0, j1)]


def test_in_open_ground_the_velocity_comes_back_exactly_unchanged():
    rng = np.random.default_rng(1)
    walls = walled(solid=wall_block(15, 20, 15, 20))
    pop = agents.Population(
        500, pos=rng.uniform(1, 12, (500, 2)), vel=rng.uniform(-2.0, 2.0, (500, 2))
    )
    new = agents.blocked(pop, walls, 0.1)
    assert np.array_equal(new, pop.vel)
    assert new is not pop.vel  # a result of its own: the velocities are the sketch's to set


def test_an_agent_meeting_a_wall_head_on_at_45_degrees_keeps_its_along_wall_speed():
    # Solid ground from y = 10 down the screen: the agent comes in from above.
    walls = walled(solid=wall_block(0, SIDE, 10, SIDE))
    new = agents.blocked(one((5.0, 9.5), (1.0, 1.0)), walls, 1.0)
    np.testing.assert_array_equal(new, [[1.0, 0.0]])
    # The same wall to the right: x from 10.
    walls = walled(solid=wall_block(10, SIDE, 0, SIDE))
    new = agents.blocked(one((9.5, 5.0), (1.0, 1.0)), walls, 1.0)
    np.testing.assert_array_equal(new, [[0.0, 1.0]])
    # Backwards, against the wall on the left (x below 10): the along-wall part is still y.
    walls = walled(solid=wall_block(0, 10, 0, SIDE))
    new = agents.blocked(one((10.5, 5.0), (-1.0, -1.0)), walls, 1.0)
    np.testing.assert_array_equal(new, [[0.0, -1.0]])


def test_a_corner_gives_zero():
    walls = walled(solid=wall_block(10, SIDE, 0, SIDE) + wall_block(0, SIDE, 10, SIDE))
    new = agents.blocked(one((9.5, 9.5), (1.0, 1.0)), walls, 1.0)
    np.testing.assert_array_equal(new, [[0.0, 0.0]])


@pytest.mark.parametrize("edge", ["wrap", "closed"])
def test_walls_that_meet_at_a_corner_are_no_way_through_between_them(edge):
    pinch = [(10, 9), (9, 10)]  # the open cell (10, 10) lies diagonally past the corner
    walls = walled(edge=edge, solid=pinch)
    new = agents.blocked(one((9.9, 9.9), (0.2, 0.2)), walls, 1.0)
    np.testing.assert_array_equal(new, [[0.0, 0.0]])
    # With one of the two open, the diagonal step is no longer pinched.
    walls = walled(edge=edge, solid=pinch[:1])
    pop = one((9.9, 9.9), (0.2, 0.2))
    np.testing.assert_array_equal(agents.blocked(pop, walls, 1.0), pop.vel)
    # Nor is a diagonal step past one wall alone: (9, 8) and (10, 8) are open.
    walls = walled(edge=edge, solid=pinch)
    pop = one((9.9, 9.1), (0.2, -0.3))  # (10, 8) is open
    np.testing.assert_array_equal(agents.blocked(pop, walls, 1.0), pop.vel)


def test_where_both_slides_are_free_it_keeps_the_faster_one_and_x_on_a_tie():
    walls = walled(solid=[(10, 10)])  # one cell: the diagonal is blocked, both slides open
    from_x = agents.blocked(one((9.5, 9.5), (1.0, 0.5)), walls, 1.0)
    from_y = agents.blocked(one((9.5, 9.5), (0.5, 1.0)), walls, 1.0)
    tie = agents.blocked(one((9.5, 9.5), (1.0, 1.0)), walls, 1.0)
    np.testing.assert_array_equal(from_x, [[1.0, 0.0]])
    np.testing.assert_array_equal(from_y, [[0.0, 1.0]])
    np.testing.assert_array_equal(tie, [[1.0, 0.0]])


def test_an_agent_inside_a_wall_keeps_its_velocity_so_it_can_walk_out():
    walls = walled(solid=wall_block(8, 12, 8, 12))
    pop = one((9.5, 9.5), (-0.3, 0.2))
    np.testing.assert_array_equal(agents.blocked(pop, walls, 1.0), pop.vel)


def test_a_wall_is_a_cell_under_below_and_walls_have_crisp_edges():
    walls = walled()
    walls.values[10, 5] = 0.4
    # 0.1 from the cell's edge, a step of 0.05 stays in open ground, however the field blends
    pop = one((9.9, 5.5), (0.05, 0.0))
    np.testing.assert_array_equal(agents.blocked(pop, walls, 1.0), pop.vel)
    pop = one((9.9, 5.5), (0.5, 0.2))
    np.testing.assert_array_equal(agents.blocked(pop, walls, 1.0), [[0.0, 0.2]])
    # With below at 0.3 the cell holding 0.4 is open ground.
    np.testing.assert_array_equal(agents.blocked(pop, walls, 1.0, below=0.3), pop.vel)


def test_the_channel_holds_the_permeability():
    walls = walled(channels=2)
    walls.values[10, :, 1] = 0.0
    pop = one((9.5, 5.5), (1.0, 0.0))
    np.testing.assert_array_equal(agents.blocked(pop, walls, 1.0), pop.vel)
    np.testing.assert_array_equal(agents.blocked(pop, walls, 1.0, channel=1), [[0.0, 0.0]])


def test_edges_wrap_or_close_the_world():
    pop = one((19.5, 5.5), (1.0, 0.0))  # steps over the right edge to x = 20.5
    ring = walled(solid=[(0, 5)])
    np.testing.assert_array_equal(agents.blocked(pop, ring, 1.0), [[0.0, 0.0]])
    ring = walled()
    np.testing.assert_array_equal(agents.blocked(pop, ring, 1.0), pop.vel)
    closed = walled(edge="closed")  # the outside is wall
    np.testing.assert_array_equal(agents.blocked(pop, closed, 1.0), [[0.0, 0.0]])
    along = one((19.5, 5.5), (1.0, 0.3))
    np.testing.assert_array_equal(agents.blocked(along, closed, 1.0), [[0.0, 0.3]])


@pytest.mark.parametrize("edge", ["wrap", "closed"])
def test_no_agent_that_started_in_open_ground_ends_a_step_in_a_wall(edge):
    rng = np.random.default_rng(7)
    side, n, dt = 64, 400, 1.0
    walls = agents.Field((side, side), (float(side),) * 2, edge=edge)
    walls.values[:] = 1.0
    for _ in range(40):  # random blocks, some touching
        i, j = rng.integers(0, side - 6, 2)
        w, h = rng.integers(1, 7, 2)
        walls.values[i : i + w, j : j + h] = 0.0
    open_cells = np.argwhere(walls.values >= 0.5)
    start = open_cells[rng.integers(0, len(open_cells), n)] + rng.uniform(0.05, 0.95, (n, 2))
    pop = agents.Population(n, pos=start, vel=np.zeros((n, 2)))
    solid = walls.values < 0.5
    stopped = 0
    for _ in range(1000):
        pop.vel[:] = 0.7 * pop.vel + rng.uniform(-0.9, 0.9, (n, 2))  # a persistent random walk
        pop.vel[:] = np.clip(pop.vel, -0.95, 0.95)  # each step under a cell, on each axis
        pop.vel[:] = agents.blocked(pop, walls, dt)
        stopped += int((pop.vel == 0).all(axis=1).sum())
        pop.step(dt, max_speed=10.0)
        if edge == "wrap":
            pop.pos %= side
        cells = np.floor(pop.pos).astype(int)
        assert (cells >= 0).all() and (cells < side).all()
        assert not solid[cells[:, 0], cells[:, 1]].any()
    assert stopped > 0  # the walls were met, and some agents were stopped by them


def test_nothing_to_move_and_arguments_are_checked():
    walls = walled()
    assert agents.blocked(agents.Population(0), walls, 0.1).shape == (0, 2)
    pop = one((5.0, 5.0), (1.0, 0.0))
    for bad in (-0.1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="dt"):
            agents.blocked(pop, walls, bad)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="below"):
            agents.blocked(pop, walls, 0.1, below=bad)
    for bad in (1, -1, True):
        with pytest.raises(ValueError, match="channel"):
            agents.blocked(pop, walls, 0.1, channel=bad)
    with pytest.raises(ValueError, match="2D"):
        agents.blocked(agents.Population(2, dim=3), walls, 0.1)
    pop.pos[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        agents.blocked(pop, walls, 0.1)
