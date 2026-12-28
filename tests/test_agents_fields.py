"""kiln.agents fields: diffusion, decay, regrowth, sampling, taking, flow fields and follow."""

import contextlib
import math
import time

import numpy as np
import pytest
from conftest import raises_bad_type

import kiln
from kiln import _state, agents
from kiln.testing import render_frames

# Fields over the world.


def test_a_field_starts_empty_and_names_its_cells():
    food = agents.Field((8, 4), extent=(80.0, 20.0))
    assert food.values.shape == (8, 4) and not food.values.any()
    assert food.shape == (8, 4) and food.extent == (80.0, 20.0) and food.cell == (10.0, 5.0)
    assert food.cap is None and food.diffusion == food.decay == food.regrowth == 0.0
    assert "8x4 over 80x20" in repr(food)


@pytest.mark.kiln_messages
@pytest.mark.parametrize(
    "args, kwargs, match",
    [
        (((0, 4), (10, 10)), {}, "two cell counts"),
        (((4, 4, 4), (10, 10)), {}, "two cell counts"),
        (((4, 4), (10, 0)), {}, "extent"),
        (((4, 4), (10, np.inf)), {}, "extent"),
        (((4, 4), (10, 10)), {"diffusion": -1.0}, "diffusion"),
        (((4, 4), (10, 10)), {"decay": np.nan}, "decay"),
        (((4, 4), (10, 10)), {"cap": 0.0}, "cap"),
        (((4, 4), (10, 10)), {"regrowth": 0.1}, "give it a cap"),
    ],
)
def test_bad_fields_raise(args, kwargs, match):
    with raises_bad_type(ValueError, match=match):
        agents.Field(*args, **kwargs)


def test_positions_must_be_2d_and_amounts_not_negative():
    food = agents.Field((4, 4), extent=(4.0, 4.0))
    with pytest.raises(ValueError, match=r"\(n, 2\)"):
        food.sample(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="0 or more"):
        food.deposit(np.zeros((2, 2)), -1.0)
    with pytest.raises(ValueError, match="0 or more"):
        food.take(np.zeros((2, 2)), [1.0, -1.0])
    with pytest.raises(ValueError, match="dt"):
        food.step(-0.1)


@pytest.mark.parametrize("amount", [np.nan, np.inf, [0.1, np.nan]])
def test_nan_or_infinite_amounts_raise_and_leave_the_field_as_it_was(amount):
    food = agents.Field((4, 4), extent=(4.0, 4.0), diffusion=1.0)
    food.values[:] = 1.0
    for change in (food.deposit, food.take):
        with pytest.raises(ValueError, match="finite and 0 or more"):
            change(np.ones((2, 2)), amount)
    food.step(1.0)
    np.testing.assert_allclose(food.values, 1.0)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_positions_must_be_finite(bad):
    food = agents.Field((4, 4), extent=(4.0, 4.0))
    flow = agents.FlowField((4, 4), extent=(4.0, 4.0))
    pos = np.array([[1.0, 1.0], [bad, 2.0]])
    for read in (food.sample, food.gradient, flow.sample):
        with pytest.raises(ValueError, match="finite"):
            read(pos)
    for change in (food.deposit, food.take):
        with pytest.raises(ValueError, match="finite"):
            change(pos, 0.1)
    assert not food.values.any()


def test_rates_cap_and_edge_are_checked_when_set():
    food = agents.Field((4, 4), extent=(4.0, 4.0))
    with pytest.raises(ValueError, match="diffusion"):
        food.diffusion = -1.0
    with pytest.raises(ValueError, match="decay"):
        food.decay = np.nan
    with pytest.raises(ValueError, match="give it a cap"):
        food.regrowth = 0.1
    food.cap = 2.0
    food.regrowth = 0.1
    with pytest.raises(ValueError, match="regrowth to 0 first"):
        food.cap = None
    for cap in (0.0, -1.0, np.inf):
        with pytest.raises(ValueError, match="cap"):
            food.cap = cap
    assert (food.diffusion, food.decay, food.regrowth, food.cap) == (0.0, 0.0, 0.1, 2.0)
    food.regrowth = 0
    food.cap = None
    food.diffusion = 3  # an int is fine, and kept as a float
    assert food.diffusion == 3.0 and isinstance(food.diffusion, float)
    food.edge = "closed"
    assert food.edge is agents.FieldEdge.CLOSED
    with pytest.raises(
        ValueError, match="'bounce' is not a FieldEdge: use one of 'wrap', 'closed'"
    ):
        food.edge = "bounce"
    with pytest.raises(ValueError, match="bounce"):
        agents.FlowField((4, 4), (4.0, 4.0), edge="bounce")


def test_diffusion_without_decay_conserves_the_total():
    rng = np.random.default_rng(0)
    trail = agents.Field((64, 48), extent=(640.0, 480.0), diffusion=300.0)
    trail.deposit(rng.uniform(0, 640, (500, 2)) * [1, 0.75], rng.uniform(0, 0.004, 500))
    trail.deposit(np.array([[2.0, 3.0], [639.0, 479.0]]), 0.5)  # spreads across the edges
    total = trail.values.sum()
    peak = trail.values.max()
    for _ in range(300):
        trail.step(1 / 60)
    assert abs(trail.values.sum() - total) < 1e-9
    assert trail.values.max() < peak / 4  # it did spread
    assert trail.values.min() >= 0.0


def test_diffusion_spreads_a_spot_by_the_square_root_of_time():
    # A spot spreads into a Gaussian of variance 2 * diffuse * t along each axis.
    spot = agents.Field((200, 200), extent=(200.0, 200.0), diffusion=5.0)
    spot.values[100, 100] = 1.0
    for _ in range(100):
        spot.step(0.1)
    x = np.arange(200) + 0.5
    along_x = spot.values.sum(axis=1)
    mean = (along_x * x).sum()
    variance = (along_x * (x - mean) ** 2).sum()
    assert mean == pytest.approx(100.5)
    assert variance == pytest.approx(2 * 5.0 * 10.0, rel=0.02)


def test_a_large_step_stays_stable_by_taking_substeps():
    field = agents.Field((32, 32), extent=(32.0, 32.0), diffusion=50.0)
    field.values[::2, ::2] = 1.0  # a checkerboard-like pattern, the unstable mode
    field.step(1.0)  # rates of 100 per axis: hundreds of substeps
    assert np.isfinite(field.values).all() and field.values.min() >= 0.0
    np.testing.assert_allclose(field.values, 0.25, atol=1e-6)


def test_decay_halves_the_field_after_its_half_life():
    smell = agents.Field((16, 16), extent=(16.0, 16.0), diffusion=2.0, decay=0.5)
    smell.values[4:8, 4:8] = 1.0
    total = smell.values.sum()
    half_life = math.log(2) / smell.decay
    steps = round(half_life * 60)
    for _ in range(steps):
        smell.step(1 / 60)
    assert steps == 83  # 1.386 s at 60 steps a second: 1.383 s
    assert smell.values.sum() / total == pytest.approx(0.5, rel=0.01)
    # Exactly exp(-decay * t): diffusion moves amounts without changing the total.
    assert smell.values.sum() / total == pytest.approx(math.exp(-0.5 * steps / 60), rel=1e-12)


def test_decay_and_regrow_together_are_exact_for_any_step():
    rng = np.random.default_rng(8)
    start = rng.uniform(0, 2, (6, 6))
    one, many = (agents.Field((6, 6), (6.0, 6.0), decay=0.3, regrowth=0.2, cap=2.0) for _ in "ab")
    one.values[:] = start
    many.values[:] = start
    one.step(5.0)
    for _ in range(500):
        many.step(0.01)
    np.testing.assert_allclose(one.values, many.values, rtol=1e-12)
    # It relaxes toward cap * regrow / (regrow + decay) at the rate regrow + decay.
    settle = 2.0 * 0.2 / 0.5
    np.testing.assert_allclose(one.values, settle + (start - settle) * math.exp(-0.5 * 5.0))


def test_regrow_moves_toward_the_cap_and_deposits_stop_at_it():
    grass = agents.Field((4, 4), extent=(4.0, 4.0), regrowth=0.2, cap=2.0)
    grass.values[:] = 0.5
    for _ in range(600):
        grass.step(1 / 60)  # ten seconds
    np.testing.assert_allclose(grass.values, 2.0 - 1.5 * math.exp(-2.0))
    grass.deposit(np.array([[2.0, 2.0]]), 100.0)
    assert grass.values.max() == 2.0


def test_a_deposit_clips_only_the_cells_it_reaches():
    food = agents.Field((4, 4), extent=(4.0, 4.0), cap=1.0)
    food.values[3, 3] = 5.0  # set by hand, above the cap
    food.values[0, 0] = 0.9
    food.deposit(np.array([[0.5, 0.5]]), 0.5)  # on the centre of cell (0, 0) only
    assert food.values[0, 0] == 1.0
    assert food.values[3, 3] == 5.0  # not reached, so left as it was
    food.deposit(np.array([[3.5, 3.5]]), 0.1)
    assert food.values[3, 3] == 1.0


def test_a_cap_per_cell_caps_each_deposit_at_its_own_cell():
    cap = np.ones((4, 4))
    cap[0, 0] = 0.5
    cap[1, 1] = 0.0  # barren
    food = agents.Field((4, 4), extent=(4.0, 4.0), cap=cap)
    food.values[3, 3] = 5.0  # set by hand, above its cap
    food.deposit(np.array([[0.5, 0.5], [1.5, 1.5], [2.5, 2.5]]), 0.8)  # cell centres
    assert food.values[0, 0] == 0.5 and food.values[1, 1] == 0.0
    assert food.values[2, 2] == 0.8  # under its cap of 1
    assert food.values[3, 3] == 5.0  # not reached, so left as it was


def test_regrow_relaxes_each_cell_toward_its_own_cap_from_below_and_above():
    rng = np.random.default_rng(3)
    cap = rng.uniform(0, 2, (6, 6))
    cap[0] = 0.0  # a barren row
    start = rng.uniform(0, 3, (6, 6))  # some cells above their cap
    one, many = (agents.Field((6, 6), (6.0, 6.0), decay=0.3, regrowth=0.2, cap=cap) for _ in "ab")
    one.values[:] = start
    many.values[:] = start
    one.step(5.0)
    for _ in range(500):
        many.step(0.01)
    np.testing.assert_allclose(one.values, many.values, rtol=1e-12)
    settle = cap * 0.2 / 0.5
    np.testing.assert_allclose(one.values, settle + (start - settle) * math.exp(-0.5 * 5.0))
    # Food left on barren ground fades at the regrow rate, not at once.
    grass = agents.Field((4, 4), (4.0, 4.0), regrowth=0.5, cap=np.zeros((4, 4)))
    grass.values[2, 2] = 1.0
    grass.step(1.0)
    assert grass.values[2, 2] == pytest.approx(math.exp(-0.5))


def test_a_cap_per_cell_is_checked_and_kept_as_a_read_only_copy():
    food = agents.Field((4, 3), extent=(4.0, 3.0))
    fertile = np.full((4, 3), 2.0)
    food.cap = fertile
    assert food.cap.shape == (4, 3) and food.cap.dtype == np.float64
    fertile[:] = 9.0  # the field kept a copy
    assert (food.cap == 2.0).all()
    with pytest.raises(ValueError, match="read-only"):
        food.cap[0, 0] = 1.0
    for bad, match in [
        (np.ones((3, 4)), r"shape \(4, 3\)"),
        (np.ones(12), "shape"),
        (np.full((4, 3), -0.1), "0 or more"),
        (np.full((4, 3), np.nan), "0 or more"),
        (np.full((4, 3), np.inf), "finite"),
    ]:
        with pytest.raises(ValueError, match=match):
            food.cap = bad
    assert (food.cap == 2.0).all()
    food.regrowth = 0.1
    food.cap = np.zeros((4, 3))  # a cap per cell may be 0 everywhere; one number may not
    with pytest.raises(ValueError, match="above 0"):
        food.cap = 0.0
    with pytest.raises(ValueError, match="shape"):
        agents.Field((4, 3), (4.0, 3.0), regrowth=0.1, cap=np.ones((2, 2)))


@pytest.mark.parametrize("edge", ["wrap", "closed"])
def test_a_scalar_cap_and_a_uniform_cap_per_cell_agree(edge):
    rng = np.random.default_rng(4)
    fields = [
        agents.Field((16, 12), (160.0, 120.0), diffusion=200.0, regrowth=0.3, cap=cap, edge=edge)
        for cap in (1.5, np.full((16, 12), 1.5))
    ]
    pos = rng.uniform(-20, 180, (200, 2))  # some outside the world: wrapped or clamped
    for field in fields:
        field.values[:] = 0.4
    for _ in range(30):
        got = []
        for field in fields:
            field.deposit(pos, 0.05)
            got.append(field.take(pos[::3], 0.02))
            field.step(1 / 60)
        np.testing.assert_array_equal(got[0], got[1])
        np.testing.assert_array_equal(fields[0].values, fields[1].values)
    # With no regrowth, diffusion still conserves the total whatever the edge.
    total = fields[1].values.sum()
    fields[1].regrowth = 0.0
    fields[1].step(0.5)
    assert fields[1].values.sum() == pytest.approx(total, rel=1e-12)


def test_bilinear_sampling_of_a_linear_ramp_is_exact():
    field = agents.Field((20, 10), extent=(200.0, 50.0))
    i, j = np.meshgrid(np.arange(20), np.arange(10), indexing="ij")
    cx, cy = (i + 0.5) * 10.0, (j + 0.5) * 5.0
    field.values[:] = 3.0 + 0.25 * cx - 0.5 * cy
    rng = np.random.default_rng(1)
    # Between the outermost cell centres, where the ramp doesn't wrap.
    pos = rng.uniform([5.0, 2.5], [195.0, 47.5], (1000, 2))
    np.testing.assert_allclose(field.sample(pos), 3.0 + 0.25 * pos[:, 0] - 0.5 * pos[:, 1])
    # Central differences need a cell on each side: one more cell in from the edges.
    inner = pos[((pos > [15.0, 7.5]) & (pos < [185.0, 42.5])).all(axis=1)]
    np.testing.assert_allclose(field.gradient(inner), np.tile([0.25, -0.5], (len(inner), 1)))
    # On a cell centre, the cell's own value.
    assert field.sample(np.array([[15.0, 7.5]]))[0] == field.values[1, 1]


def test_the_gradient_is_the_same_across_the_wrap_seam_as_inside():
    w, h, nx, ny = 100.0, 60.0, 50, 30
    x = (np.arange(nx) + 0.5)[:, None] * (w / nx)
    y = (np.arange(ny) + 0.5)[None, :] * (h / ny)
    wave = np.sin(2 * np.pi * x / w) + np.cos(2 * np.pi * y / h)
    field, moved = agents.Field((nx, ny), (w, h)), agents.Field((nx, ny), (w, h))
    field.values[:] = wave
    moved.values[:] = np.roll(wave, (nx // 2, ny // 2), axis=(0, 1))  # seam to the middle
    seam = np.array([[0.0, 0.0], [w, h], [0.3, 59.9], [99.9, 0.2], [0.5, 30.0], [1.0, 59.0]])
    shift = np.array([w / 2, h / 2])
    np.testing.assert_allclose(field.gradient(seam), moved.gradient(seam + shift), atol=1e-12)
    exact = np.column_stack(
        [
            2 * np.pi / w * np.cos(2 * np.pi * seam[:, 0] / w),
            -2 * np.pi / h * np.sin(2 * np.pi * seam[:, 1] / h),
        ]
    )
    np.testing.assert_allclose(field.gradient(seam), exact, atol=1e-3)  # 1% of the slope


def test_deposit_splits_bilinearly_and_wraps_around_the_edges():
    field = agents.Field((10, 10), extent=(10.0, 10.0))
    field.deposit(np.array([[1.75, 1.5]]), 1.0)  # a quarter of the way from cell 1 to 2
    assert field.values[1, 1] == pytest.approx(0.75) and field.values[2, 1] == pytest.approx(0.25)
    field.values[:] = 0.0
    field.deposit(np.array([[0.0, 5.5], [10.0, 5.5]]), 1.0)  # on the seam between 9 and 0
    assert field.values[0, 5] == pytest.approx(1.0) and field.values[9, 5] == pytest.approx(1.0)
    assert field.values.sum() == pytest.approx(2.0)
    np.testing.assert_allclose(field.sample(np.array([[0.0, 5.5], [-10.0, 15.5]])), [1.0, 1.0])


def test_take_never_returns_more_than_a_cell_holds():
    rng = np.random.default_rng(2)
    food = agents.Field((8, 8), extent=(80.0, 80.0))
    food.values[:] = rng.uniform(0, 1, (8, 8))
    food.values[0, 0] = 0.0
    for _ in range(20):
        before = food.values.copy()
        pos = rng.uniform(0, 80, (300, 2))
        asked = rng.uniform(0, 0.2, 300)
        got = food.take(pos, asked)
        cell = (pos // 10).astype(int)
        held = before[cell[:, 0], cell[:, 1]]
        assert (got >= 0).all() and (got <= asked).all() and (got <= held).all()
        per_cell = np.zeros((8, 8))
        np.add.at(per_cell, (cell[:, 0], cell[:, 1]), got)
        assert (per_cell <= before * (1 + 1e-12)).all()
        np.testing.assert_allclose(food.values, before - per_cell, atol=1e-12)
        assert food.values.min() >= 0.0
    assert food.values.sum() < 1.0  # they ate nearly everything


def test_take_gives_nothing_from_a_cell_at_or_below_zero_and_leaves_it():
    food = agents.Field((3, 1), extent=(3.0, 1.0))
    food.values[:] = [[-0.5], [0.0], [1.0]]
    before = food.values.sum()
    got = food.take(np.array([[0.5, 0.5], [1.5, 0.5], [2.5, 0.5]]), 0.1)
    np.testing.assert_allclose(got, [0.0, 0.0, 0.1])
    np.testing.assert_allclose(food.values, [[-0.5], [0.0], [0.9]])
    assert before - food.values.sum() == pytest.approx(got.sum())  # no amount made


def test_take_wraps_positions_outside_the_world_or_clamps_them_with_closed_edges():
    pos = np.array([[-0.5, -0.5], [4.5, 4.5], [8.0, 0.0], [-3.0, 2.5]])
    for edge, cells in (
        (agents.FieldEdge.WRAP, [(3, 3), (0, 0), (0, 0), (1, 2)]),
        (agents.FieldEdge.CLOSED, [(0, 0), (3, 3), (3, 0), (0, 2)]),
    ):
        food = agents.Field((4, 4), extent=(4.0, 4.0), edge=edge)
        food.values[:] = 1.0
        got = food.take(pos, 0.25)
        np.testing.assert_allclose(got, 0.25)
        eaten = np.zeros((4, 4))
        for i, j in cells:
            eaten[i, j] += 0.25
        np.testing.assert_allclose(food.values, 1.0 - eaten)


def test_agents_in_a_short_cell_share_what_it_holds():
    food = agents.Field((2, 1), extent=(2.0, 1.0))
    food.values[:] = [[0.3], [5.0]]
    got = food.take(np.array([[0.5, 0.5], [0.2, 0.2], [1.5, 0.5]]), [0.6, 0.2, 1.0])
    np.testing.assert_allclose(got, [0.225, 0.075, 1.0])
    np.testing.assert_allclose(food.values, [[0.0], [4.0]])


# Closed edges.


def test_closed_diffusion_conserves_the_total_and_nothing_crosses_an_edge():
    rng = np.random.default_rng(9)
    closed = agents.Field((40, 30), extent=(400.0, 300.0), diffusion=300.0, edge="closed")
    corners = np.array([[0.0, 0.0], [400.0, 300.0], [0.0, 300.0], [400.0, 0.0], [-5, 150]])
    closed.deposit(corners, 0.5)
    closed.deposit(rng.uniform(0, 1, (500, 2)) * [400, 300], rng.uniform(0, 0.004, 500))
    total = closed.values.sum()
    for _ in range(300):
        closed.step(1 / 60)
    assert abs(closed.values.sum() - total) < 1e-9
    assert closed.values.min() >= 0.0

    spot = {
        e: agents.Field((40, 30), (400.0, 300.0), diffusion=300.0, edge=e) for e in agents.FieldEdge
    }
    for field in spot.values():
        field.values[0, 15] = 1.0
        for _ in range(5):  # one substep each: spreads at most five cells
            field.step(1 / 60)
    assert spot["closed"].values[-1].sum() == 0.0  # no way round to the far edge
    assert spot["wrap"].values[-1, 15] > 0.0  # one cell away, across the seam
    assert spot["closed"].values.sum() == pytest.approx(1.0, abs=1e-15)


def test_closed_diffusion_evens_out_to_the_mean():
    field = agents.Field((8, 8), extent=(8.0, 8.0), diffusion=2.0, edge=agents.FieldEdge.CLOSED)
    field.values[0, 0] = 64.0
    for _ in range(200):
        field.step(0.5)
    np.testing.assert_allclose(field.values, 1.0, atol=1e-6)


def test_closed_edges_clamp_positions_and_halve_the_slope_at_the_edge():
    field = agents.Field((4, 4), extent=(4.0, 4.0), edge=agents.FieldEdge.CLOSED)
    i, j = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
    field.values[:] = i + 10.0 * j
    pos = np.array([[-5.0, 2.0], [100.0, 100.0], [0.2, 0.1], [2.0, 2.0]])
    np.testing.assert_allclose(field.sample(pos), [15.0, 33.0, 0.0, 16.5])
    # Inside, the slope of the ramp; on an edge cell's centre, half of it.
    centre = np.array([[0.5, 2.0], [2.0, 3.5], [2.0, 2.0]])
    np.testing.assert_allclose(field.gradient(centre), [[0.5, 10.0], [1.0, 5.0], [1.0, 10.0]])
    field.values[:] = 0.0
    field.deposit(np.array([[-1.0, -1.0], [9.0, 0.3]]), 1.0)  # past the outer centres
    assert field.values[0, 0] == 1.0 and field.values[3, 0] == 1.0
    flow = agents.FlowField((4, 4), extent=(4.0, 4.0), edge="closed")
    flow.vectors[..., 0] = i
    np.testing.assert_allclose(flow.sample(np.array([[-10.0, 1.5], [10.0, 1.5]])), [[0, 0], [3, 0]])


# Flow fields.


def test_fill_noise_makes_smooth_unit_vectors_that_repeat():
    flow = agents.FlowField((40, 30), extent=(800.0, 600.0))
    flow.fill_noise(0.002, t=1.5)
    np.testing.assert_allclose(np.linalg.norm(flow.vectors, axis=2), 1.0)
    turn = np.abs(np.diff(np.arctan2(flow.vectors[..., 1], flow.vectors[..., 0]), axis=0))
    # Neighbouring cells point alike (random directions would differ by pi / 2).
    assert np.median(np.minimum(turn, 2 * np.pi - turn)) < 0.5
    again = agents.FlowField((40, 30), extent=(800.0, 600.0))
    again.fill_noise(0.002, t=1.5)
    assert again.vectors.tobytes() == flow.vectors.tobytes()
    again.fill_noise(0.002, t=2.5)
    assert again.vectors.tobytes() != flow.vectors.tobytes()
    assert "40x30" in repr(flow)


def test_a_flow_field_samples_bilinearly():
    flow = agents.FlowField((4, 4), extent=(4.0, 4.0))
    flow.vectors[1, 1] = (1.0, 0.0)
    flow.vectors[2, 1] = (0.0, 1.0)
    np.testing.assert_allclose(
        flow.sample(np.array([[2.0, 1.5], [1.5, 1.5]])), [[0.5, 0.5], [1, 0]]
    )


def test_follow_aligns_velocity_to_a_uniform_flow():
    rng = np.random.default_rng(3)
    n = 500
    flow = agents.FlowField((16, 16), extent=(400.0, 400.0))
    heading = 0.7
    flow.vectors[:] = (2 * math.cos(heading), 2 * math.sin(heading))  # its length doesn't matter
    pop = agents.Population(n, pos=rng.uniform(0, 400, (n, 2)), vel=rng.normal(0, 50, (n, 2)))
    for _ in range(60):
        pop.vel += 4 * agents.follow(pop, flow, max_speed=80.0) / 60
        pop.step(1 / 60, max_speed=80.0)
    angle = np.arctan2(pop.vel[:, 1], pop.vel[:, 0]) - heading
    off = np.abs((angle + np.pi) % (2 * np.pi) - np.pi)
    assert np.degrees(off).max() < 5.0
    np.testing.assert_allclose(np.linalg.norm(pop.vel, axis=1), 80.0, rtol=0.05)


def test_follow_goes_as_fast_as_the_flow_is_strong():
    flow = agents.FlowField((3, 1), extent=(3.0, 1.0))
    flow.vectors[:, 0] = [(0.3, 0.4), (0.0, 3.0), (0.0, 0.0)]  # 0.5 long, 3 long, none
    pop = agents.Population(3, pos=np.array([[0.5, 0.5], [1.5, 0.5], [2.5, 0.5]]))
    np.testing.assert_allclose(agents.follow(pop, flow, 10.0), [[3, 4], [0, 10], [0, 0]])
    np.testing.assert_allclose(
        agents.follow(pop, flow, np.array([10.0, 2.0, 5.0])), [[3, 4], [0, 2], [0, 0]]
    )


def test_follow_brakes_where_there_is_no_flow():
    flow = agents.FlowField((2, 2), extent=(2.0, 2.0))
    pop = agents.Population(2, pos=np.ones((2, 2)), vel=np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(agents.follow(pop, flow, 10.0), [[-3.0, -4.0], [0.0, 0.0]])


# Wakes.


def centres(flow):
    """Every cell centre of ``flow``, in the order of ``vectors.reshape(-1, 2)``."""
    i, j = np.meshgrid(np.arange(flow.shape[0]), np.arange(flow.shape[1]), indexing="ij")
    return np.column_stack([(i.ravel() + 0.5) * flow.cell[0], (j.ravel() + 0.5) * flow.cell[1]])


def wakes(flow):
    """The flow on every cell centre less ``vectors``: the wakes, (nx, ny, 2)."""
    return flow.sample(centres(flow)).reshape(*flow.shape, 2) - flow.vectors


def test_a_stir_on_a_cell_centre_reads_back_whole_and_leaves_vectors_alone():
    flow = agents.FlowField((8, 6), extent=(80.0, 60.0))
    assert flow.wake_diffusion == 0.75 * 10.0 * 10.0 and flow.wake_decay == 0.7
    flow.vectors[..., 0] = 1.0
    flow.stir(np.array([[35.0, 25.0]]), (3.0, -2.0))  # the centre of cell (3, 2)
    np.testing.assert_allclose(flow.sample(np.array([[35.0, 25.0]])), [[4.0, -2.0]])
    assert (flow.vectors[..., 0] == 1.0).all() and not flow.vectors[..., 1].any()
    woken = wakes(flow)
    assert woken[3, 2].tolist() == [3.0, -2.0] and np.count_nonzero(woken) == 2
    # Between centres, split bilinearly as a deposit is, so the pushes add up to dv.
    flow.stir(np.array([[40.0, 45.0], [12.5, 15.0]]), np.array([[4.0, 0.0], [0.0, 8.0]]))
    woken = wakes(flow)
    np.testing.assert_allclose(woken[3:5, 4, 0], [2.0, 2.0])
    np.testing.assert_allclose(woken[0:2, 1, 1], [2.0, 6.0])
    np.testing.assert_allclose(woken.sum(axis=(0, 1)), [7.0, 6.0])


def test_a_wake_spreads_to_its_neighbours_and_fades_to_1_over_e_over_its_life():
    for edge in agents.FieldEdge:
        flow = agents.FlowField((16, 16), extent=(160.0, 160.0), edge=edge)
        flow.stir(np.array([[5.0, 85.0]]), (6.0, 0.0))  # on the left edge, cell (0, 8)
        flow.step(1 / 60)
        woken = wakes(flow)[..., 0]
        assert woken[1, 8] > 0 and woken[0, 7] > 0 and woken[0, 9] > 0
        assert (woken[-1, 8] > 0) == (edge is agents.FieldEdge.WRAP)  # across the seam
        steps = round(60 / flow.wake_decay)  # its life, 1 / wake_decay seconds
        for _ in range(steps - 1):
            flow.step(1 / 60)
        # The spread moves the wake between cells; the fade alone changes its total.
        total = wakes(flow)[..., 0].sum()
        assert total == pytest.approx(6.0 * math.exp(-0.7 * steps / 60), rel=1e-12)
        assert total == pytest.approx(6.0 / math.e, rel=0.01)
        assert wakes(flow)[0, 8, 0] < 6.0 * math.exp(-1) / 4  # it spread too
        assert not wakes(flow)[..., 1].any()
    still = agents.FlowField((4, 4), extent=(4.0, 4.0), wake_diffusion=0.0, wake_decay=0.5)
    still.stir(centres(still), (1.0, 2.0))
    still.step(2.0)
    np.testing.assert_allclose(wakes(still), np.broadcast_to([1.0, 2.0], (4, 4, 2)) / math.e)


def test_a_wake_keeps_its_total_without_a_fade_and_steps_need_no_stir():
    flow = agents.FlowField((12, 9), extent=(120.0, 90.0), edge="closed", wake_decay=0.0)
    flow.vectors[..., 1] = -1.0
    flow.step(1 / 60)  # no wake yet: nothing changes
    assert (flow.vectors[..., 1] == -1.0).all() and not flow.vectors[..., 0].any()
    rng = np.random.default_rng(5)
    flow.stir(rng.uniform(0, [120, 90], (50, 2)), rng.normal(0, 5, (50, 2)))
    total = wakes(flow).sum(axis=(0, 1))
    for _ in range(120):
        flow.step(1 / 60)
    np.testing.assert_allclose(wakes(flow).sum(axis=(0, 1)), total, atol=1e-9)
    assert (flow.vectors[..., 1] == -1.0).all()  # the wakes never land in vectors


@pytest.mark.parametrize("dt", [1 / 60, 0.5])
def test_drag_by_a_crowd_in_one_cell_never_overshoots(dt):
    flow = agents.FlowField((8, 8), extent=(80.0, 80.0), wake_decay=0.0)
    rng = np.random.default_rng(14)
    crowd = np.vstack([np.full((500, 2), 45.0), rng.uniform(30, 60, (500, 2))])
    vel = np.array([12.0, -6.0])
    for _ in range(600):
        flow.drag(crowd, vel, dt)
        flow.step(dt)
        woken = wakes(flow)
        assert np.isfinite(woken).all()
        assert (woken[..., 0] >= -1e-9).all() and (woken[..., 0] <= 12.0 + 1e-9).all()
        assert (woken[..., 1] <= 1e-9).all() and (woken[..., 1] >= -6.0 - 1e-9).all()
    np.testing.assert_allclose(flow.sample(np.array([[45.0, 45.0]])), [vel], rtol=0.02)


def test_drag_never_pushes_a_cell_past_the_swimmer_it_is_pulled_by():
    flow = agents.FlowField((2, 1), extent=(2.0, 1.0), wake_decay=0.0)
    flow.stir(np.array([[0.5, 0.5]]), (10.0, 0.0))  # cell 0 already at the swimmer's speed
    for _ in range(200):
        flow.drag(np.array([[1.0, 0.5]]), (10.0, 0.0), 1 / 60)  # halfway between the cells
    assert wakes(flow)[..., 0].max() <= 10.0 + 1e-9
    assert wakes(flow)[..., 0].min() > 9.0  # and the pull gets there


def test_a_non_finite_step_raises_and_leaves_the_flows_clock_alone():
    for kwargs in ({}, {"wake_decay": 0.5}):
        flow = agents.FlowField((4, 4), extent=(4.0, 4.0), **kwargs)
        flow.current()
        flow.stir(centres(flow), (1.0, 0.0))
        flow.step(0.5)
        before = flow.sample(centres(flow)).copy()
        with pytest.raises(ValueError, match="dt"):
            flow.step(np.inf)
        np.testing.assert_array_equal(flow.sample(centres(flow)), before)
        flow.step(0.0)
        np.testing.assert_array_equal(flow.sample(centres(flow)), before)
    with pytest.raises(ValueError, match="dt"):
        agents.Field((4, 4), extent=(4.0, 4.0)).step(np.inf)


@pytest.mark.parametrize("axis, sign", [(0, 1), (0, -1), (1, 1), (1, -1)])
def test_a_fast_flow_against_a_closed_wall_brings_nothing_in(axis, sign):
    shape = (6, 1) if axis == 0 else (1, 6)
    flow = agents.FlowField(shape, extent=(6.0, 1.0) if axis == 0 else (1.0, 6.0), edge="closed")
    flow.vectors[..., axis] = 2.3 * sign  # cells a step, so the upstream point is out of range
    food = agents.Field(shape, extent=flow.extent, edge="closed")
    line = food.values.reshape(6)
    line[0 if sign > 0 else -1] = 1.0  # against the wall the flow runs into
    food.step(1.0, flow=flow)
    expected = np.array([0.0, 0.0, 0.7, 0.3, 0.0, 0.0])
    np.testing.assert_allclose(line, expected if sign > 0 else expected[::-1], atol=1e-12)


def test_a_step_too_long_to_carry_a_field_raises():
    flow = agents.FlowField((4, 4), extent=(4.0, 4.0))
    flow.vectors[:] = (1e3, 0.0)
    with pytest.raises(ValueError, match="dt must be finite to carry a field"):
        agents.Field((4, 4), extent=(4.0, 4.0)).step(1e308, flow=flow)


def test_nothing_flows_in_through_a_closed_wall_but_wrapped_fields_carry_on():
    flow = agents.FlowField((8, 4), extent=(8.0, 4.0), edge="closed")
    flow.vectors[..., 0] = 1.0
    for edge in ("closed", "wrap"):
        food = agents.Field((8, 4), extent=(8.0, 4.0), edge=edge)
        food.values[0] = 1.0  # a column against the left wall
        for _ in range(120):
            food.step(1 / 60, flow=flow)
        if edge == "closed":
            assert food.values.sum() <= 4.0 + 1e-9
        else:
            assert food.values.sum() == pytest.approx(4.0)


def test_drag_by_a_lone_swimmer_splits_its_pull_bilinearly_and_smoothly():
    pull = -np.expm1(-1.6 / 60)
    before = None
    for x in (34.999999, 35.0, 35.000001, 37.5, 41.0):  # across the centre line x = 35
        flow = agents.FlowField((8, 8), extent=(80.0, 80.0))
        flow.drag(np.array([[x, 22.0]]), (10.0, 0.0), 1 / 60)
        woken = wakes(flow)
        np.testing.assert_allclose(woken.sum(axis=(0, 1)), [10.0 * pull, 0.0], rtol=1e-12)
        if before is not None and abs(x - 35.0) < 1e-5:
            assert np.abs(woken - before).max() < 1e-6  # no jump across the line
        before = woken
    flow = agents.FlowField((8, 8), extent=(80.0, 80.0))
    flow.drag(np.array([[37.5, 25.0]]), (10.0, 0.0), 1 / 60)  # a quarter of a cell over
    np.testing.assert_allclose(wakes(flow)[3:5, 2, 0], [7.5 * pull, 2.5 * pull], rtol=1e-12)


def test_drag_pulls_the_flow_toward_a_swimmers_velocity():
    flow = agents.FlowField((8, 8), extent=(80.0, 80.0), wake_decay=0.0)
    at = np.array([[25.0, 45.0]])  # a cell centre: the pull reads back whole
    for k in range(1, 61):
        flow.drag(at, (10.0, -5.0), 1 / 60, rate=1.6)
        np.testing.assert_allclose(
            flow.sample(at), np.array([[10.0, -5.0]]) * -np.expm1(-1.6 * k / 60), rtol=1e-12
        )
    # A swimmer going with the flow leaves no wake.
    flow = agents.FlowField((8, 8), extent=(80.0, 80.0))
    flow.vectors[:] = (3.0, 4.0)
    pos = np.random.default_rng(6).uniform(0, 80, (20, 2))
    flow.drag(pos, (3.0, 4.0), 0.5)
    np.testing.assert_allclose(wakes(flow), 0.0, atol=1e-15)
    flow.drag(pos, np.zeros((20, 2)), 0.0)  # no time, no pull
    np.testing.assert_allclose(wakes(flow), 0.0, atol=1e-15)


def test_follow_steers_along_the_wakes_too():
    flow = agents.FlowField((4, 4), extent=(4.0, 4.0))
    flow.stir(centres(flow), (0.0, 0.5))
    pop = agents.Population(1, pos=np.array([[1.5, 2.5]]))
    np.testing.assert_allclose(agents.follow(pop, flow, 10.0), [[0.0, 5.0]])


@pytest.mark.kiln_messages
def test_stir_drag_and_wake_rates_are_checked():
    flow = agents.FlowField((4, 4), extent=(4.0, 4.0))
    pos = np.ones((3, 2))
    for dv, match in [
        (np.ones(3), r"dv must be \(2,\) or \(n, 2\) for 3 positions"),
        (np.ones((2, 2)), "for 3 positions"),
        ((np.nan, 0.0), "dv must be finite"),
    ]:
        with pytest.raises(ValueError, match=match):
            flow.stir(pos, dv)
    with pytest.raises(ValueError, match="vel must be finite"):
        flow.drag(pos, (np.inf, 0.0), 0.1)
    with pytest.raises(ValueError, match="dt"):
        flow.drag(pos, (1.0, 0.0), -0.1)
    with pytest.raises(ValueError, match="rate"):
        flow.drag(pos, (1.0, 0.0), 0.1, rate=-1.0)
    with pytest.raises(ValueError, match="dt"):
        flow.step(-0.1)
    with pytest.raises(ValueError, match="finite"):
        flow.stir(np.array([[np.nan, 1.0]]), (1.0, 0.0))
    assert not wakes(flow).any()
    for name in ("wake_diffusion", "wake_decay"):
        with raises_bad_type(ValueError, match=name):
            agents.FlowField((4, 4), (4.0, 4.0), **{name: -1.0})
        with pytest.raises(ValueError, match=name):
            setattr(flow, name, np.nan)
    flow.wake_diffusion = 2
    assert flow.wake_diffusion == 2.0 and isinstance(flow.wake_diffusion, float)
    flow.wake_diffusion = None  # back to the default
    assert flow.wake_diffusion == 0.75


# Currents.


def test_a_current_runs_as_the_look_dev_water_did():
    # The look-dev measured 5.2 pt/s on average, p99 13.3 and a peak of 14.6 over 300 s,
    # in a 1280 x 800 world of 32-point cells, at these settings (the defaults).
    flow = agents.FlowField((40, 25), (1280.0, 800.0), edge="closed")
    flow.current(scale=480.0, speed=4.5, cap=16.0, wall=320.0, drift=5.0, drift_period=240.0)
    speeds = []
    for _ in range(3000):
        flow.step(0.1)
        speeds.append(np.hypot(flow.vectors[..., 0], flow.vectors[..., 1]).ravel())
    speeds = np.concatenate(speeds)
    mean, p99, peak = speeds.mean(), np.percentile(speeds, 99), speeds.max()
    print(f"\ncurrent over 300 s: mean {mean:.2f}, p99 {p99:.2f}, peak {peak:.2f} pt/s")
    for got, spike in ((mean, 5.2), (p99, 13.3), (peak, 14.6)):
        assert got == pytest.approx(spike, rel=0.1)


def test_a_current_neither_piles_up_nor_runs_through_a_closed_wall():
    flow = agents.FlowField((40, 25), (1280.0, 800.0), edge="closed")
    flow.current()
    for _ in range(60):
        flow.step(5.0)
        u, v = flow.vectors[..., 0], flow.vectors[..., 1]
        div = (u[2:, 1:-1] - u[:-2, 1:-1] + v[1:-1, 2:] - v[1:-1, :-2]) / 64
        curl = (v[2:, 1:-1] - v[:-2, 1:-1] - u[1:-1, 2:] + u[1:-1, :-2]) / 64
        assert np.sqrt((div**2).mean() / (curl**2).mean()) < 0.2  # random vectors: about 1
        across = max(np.abs(u[[0, -1]]).max(), np.abs(v[:, [0, -1]]).max())
        assert across < 0.05 * np.hypot(u, v).max()  # along the walls, not into them
    # So a field it carries keeps its total.
    smoke = agents.Field((160, 100), (1280.0, 800.0), edge="closed")
    smoke.values[:] = 1.0
    for _ in range(600):
        flow.step(1 / 60)
        smoke.step(1 / 60, flow=flow)
    assert smoke.values.sum() == pytest.approx(16000.0, rel=0.02)


@pytest.mark.parametrize("edge", ["wrap", "closed"])
def test_a_current_stays_under_its_cap(edge):
    flow = agents.FlowField((40, 25), (1280.0, 800.0), edge=edge)
    flow.current(speed=60.0, cap=16.0, drift=30.0)  # a torrent, held under the cap
    for _ in range(30):
        flow.step(10.0)
        assert np.hypot(flow.vectors[..., 0], flow.vectors[..., 1]).max() < 16.0


def test_a_wrapped_current_is_as_strong_in_the_middle_as_at_the_edges():
    flow = agents.FlowField((80, 50), (2560.0, 1600.0))
    flow.current(cap=np.inf, drift=0.0)
    centre, corners = [], []
    for _ in range(100):
        flow.step(3.0)
        speed = np.hypot(flow.vectors[..., 0], flow.vectors[..., 1])
        centre.append(speed[30:50, 18:32].mean())
        corners.append(
            np.mean(
                [
                    speed[a, b].mean()
                    for a in (np.s_[:10], np.s_[-10:])
                    for b in (np.s_[:8], np.s_[-8:])
                ]
            )
        )
    assert np.mean(centre) == pytest.approx(np.mean(corners), rel=0.15)


def test_a_wrapped_current_is_seamless():
    # Across the seam the current changes like neighbouring cells do inside (no tiling
    # gives more than 3 times their difference).
    flow = agents.FlowField((40, 25), (1280.0, 800.0))
    flow.current()
    for _ in range(50):
        flow.step(6.0)
        vec = flow.vectors
        for axis in (0, 1):
            seam = np.take(vec, 0, axis) - np.take(vec, -1, axis)
            inside = np.diff(vec, axis=axis)
            assert np.sqrt((seam**2).mean()) < 2 * np.sqrt((inside**2).mean())


def test_a_current_keeps_its_own_clock_or_the_time_given():
    one, two = (agents.FlowField((20, 10), (640.0, 320.0), edge="closed") for _ in "ab")
    one.current(drift_period=60.0)
    two.current(drift_period=60.0)
    for _ in range(30):
        one.step(0.5)  # its own clock: 15 s
    two.step(0.0, t=15.0)  # the time given
    np.testing.assert_allclose(one.vectors, two.vectors, rtol=1e-12, atol=1e-12)
    two.step(0.5)  # on from the time given
    one.step(0.0, t=15.5)
    np.testing.assert_allclose(one.vectors, two.vectors, rtol=1e-12, atol=1e-12)
    # current() writes it at once; the wakes ride on top and fade as before.
    fresh = agents.FlowField((20, 10), (640.0, 320.0), edge="closed")
    assert not fresh.vectors.any()
    fresh.current()
    assert fresh.vectors.any()
    calm = fresh.vectors.copy()
    fresh.stir(np.array([[336.0, 176.0]]), (5.0, 0.0))  # the centre of cell (10, 5)
    np.testing.assert_allclose(fresh.sample(np.array([[336.0, 176.0]])), [calm[10, 5] + (5, 0)])
    fresh.vectors[:] = 0.0  # hand-written vectors are overwritten at the next step
    fresh.step(0.0)
    np.testing.assert_allclose(fresh.vectors, calm)
    fresh.current(None)  # stopped: the vectors stay as last written
    fresh.step(30.0)
    np.testing.assert_array_equal(fresh.vectors, calm)
    fresh.vectors[:] = (1.0, 0.0)
    fresh.step(1.0)
    assert (fresh.vectors == (1.0, 0.0)).all()


@pytest.mark.kiln_messages
def test_a_current_checks_its_settings_and_step_its_time():
    flow = agents.FlowField((4, 4), (400.0, 400.0))
    for bad, match in [
        ({"scale": 0.0}, "scale"),
        ({"drift_period": np.inf}, "drift_period"),
        ({"cap": 0.0}, "cap"),
        ({"speed": -1.0}, "speed"),
        ({"wall": np.nan}, "wall"),
        ({"drift": np.inf}, "drift must be finite"),
    ]:
        with raises_bad_type(ValueError, match=match):
            flow.current(**bad)
    assert not flow.vectors.any()  # nothing set
    flow.current(cap=np.inf)  # no cap
    with pytest.raises(ValueError, match="t must be finite"):
        flow.step(0.1, t=np.nan)


# Fields carried by a flow.


def swirl(edge):
    """A flow round the middle of a 1280 x 800 world, at up to about 48 world units a second.

    Closed: one vortex, along the walls and never through them. Wrapped: shear in both
    directions. Neither piles up nor thins out.
    """
    flow = agents.FlowField((40, 25), (1280.0, 800.0), edge=edge)
    x, y = centres(flow).T.reshape(2, 40, 25)
    if edge == "closed":
        # The curl of sin(pi x / 1280) * sin(pi y / 800), 0 on every wall.
        flow.vectors[..., 0] = 48.0 * np.sin(np.pi * x / 1280) * np.cos(np.pi * y / 800)
        flow.vectors[..., 1] = -30.0 * np.cos(np.pi * x / 1280) * np.sin(np.pi * y / 800)
    else:
        flow.vectors[..., 0] = 40.0 * np.sin(2 * np.pi * y / 800)
        flow.vectors[..., 1] = 40.0 * np.sin(2 * np.pi * x / 1280)
    return flow


@pytest.mark.parametrize("edge", ["wrap", "closed"])
def test_advect_takes_each_cell_from_upstream_as_sample_reads_it(edge):
    rng = np.random.default_rng(10)
    flow = swirl(edge)
    flow.stir(rng.uniform(0, [1280, 800], (30, 2)), rng.normal(0, 40, (30, 2)))  # read too
    field = agents.Field((64, 40), (1280.0, 800.0), edge=edge)
    field.values[:] = rng.uniform(0, 1, (64, 40))
    upstream = centres(field) - flow.sample(centres(field)) * 0.4
    expected = field.sample(upstream).reshape(64, 40)
    if edge == "closed":
        # Beyond the outermost centres the field reads 0, as if a ring of empty cells lay there.
        ring = np.pad(field.values, 1)
        g = np.clip(upstream / field.cell + 0.5, 0.0, np.array(ring.shape) - 1.0)
        i0 = np.minimum(np.floor(g[:, 0]).astype(int), ring.shape[0] - 2)
        j0 = np.minimum(np.floor(g[:, 1]).astype(int), ring.shape[1] - 2)
        fx, fy = g[:, 0] - i0, g[:, 1] - j0
        expected = (
            ring[i0, j0] * (1 - fx) * (1 - fy)
            + ring[i0 + 1, j0] * fx * (1 - fy)
            + ring[i0, j0 + 1] * (1 - fx) * fy
            + ring[i0 + 1, j0 + 1] * fx * fy
        ).reshape(64, 40)
    field.step(0.4, flow=flow)
    np.testing.assert_allclose(field.values, expected, rtol=1e-12, atol=1e-15)


def test_a_blob_advects_v_times_t_in_a_uniform_flow():
    for flow_shape in ((160, 100), (5, 3)):  # the field's grid, and a coarser one
        flow = agents.FlowField(flow_shape, (1280.0, 800.0))
        flow.vectors[:] = (30.0, -20.0)
        smoke = agents.Field((160, 100), (1280.0, 800.0))
        smoke.deposit(np.array([[400.0, 400.0]]), 1.0)
        for _ in range(120):  # 2 s
            smoke.step(1 / 60, flow=flow)
        centre = (centres(smoke) * smoke.values.reshape(-1, 1)).sum(axis=0) / smoke.values.sum()
        assert np.abs(centre - [460.0, 360.0]).max() <= smoke.cell[0]  # within one cell
        assert smoke.values.sum() == pytest.approx(1.0, rel=1e-12)  # a uniform shift loses none


@pytest.mark.parametrize("edge", ["wrap", "closed"])
def test_advect_without_decay_keeps_the_total_within_2_percent(edge):
    rng = np.random.default_rng(11)
    flow = swirl(edge)
    paint = agents.Field((160, 100), (1280.0, 800.0), edge=edge)
    paint.deposit(rng.uniform(0, [1280, 800], (2000, 2)), 1.0)
    for _ in range(600):  # 10 s
        paint.step(1 / 60, flow=flow)
    print(f"\n{edge}: total {paint.values.sum() / 2000:.4f} of what it was after 600 steps")
    assert paint.values.sum() == pytest.approx(2000.0, rel=0.02)
    assert paint.values.min() >= 0.0  # bilinear reads make nothing negative


@pytest.mark.perf
def test_advect_costs_under_1_ms_a_step_at_160_by_100():
    paint = agents.Field((160, 100), (1280.0, 800.0), edge="closed", decay=0.1)
    paint.values[:] = 1.0
    flow = swirl("closed")
    flow.stir(np.array([[640.0, 400.0]]), (50.0, 0.0))
    paint.step(1 / 60, flow=flow)  # compiled, or loaded from numba's cache
    took = []
    for _ in range(300):
        start = time.perf_counter()
        paint.step(1 / 60, flow=flow)
        took.append(time.perf_counter() - start)
    print(f"\n160 x 100 cells carried: median {np.median(took) * 1e3:.3f} ms a step")
    assert np.median(took) < 1e-3


@pytest.mark.kiln_messages
def test_advect_comes_before_decay_and_needs_a_flow_field():
    flow = agents.FlowField((4, 1), (4.0, 1.0))
    flow.vectors[:] = (1.0, 0.0)
    smell = agents.Field((4, 1), (4.0, 1.0), decay=0.5)
    smell.values[0, 0] = 1.0
    smell.step(1.0, flow=flow)  # one cell along, then faded
    np.testing.assert_allclose(smell.values[:, 0], [0.0, math.exp(-0.5), 0.0, 0.0])
    smell.step(0.0, flow=flow)
    np.testing.assert_allclose(smell.values[:, 0], [0.0, math.exp(-0.5), 0.0, 0.0])
    with raises_bad_type(TypeError, match="flow must be a FlowField or None, got Field"):
        smell.step(0.1, flow=smell)
    with pytest.raises(ValueError, match="dt"):
        smell.step(-1.0, flow=flow)
    flow.vectors[2, 0] = (np.nan, 0.0)
    with pytest.raises(ValueError, match="finite everywhere"):
        smell.step(0.1, flow=flow)
    flow.vectors[2, 0] = (1.0, 0.0)
    with pytest.raises(ValueError, match="dt must be 0 or more and finite"):
        smell.step(np.inf, flow=flow)
    np.testing.assert_allclose(smell.values[:, 0], [0.0, math.exp(-0.5), 0.0, 0.0])
    # However far upstream a cell looks, it reads the field, wrapped round it.
    flow.vectors[:] = (1e9, 0.0)
    smell.step(1e6, flow=flow)
    assert np.isfinite(smell.values).all()


# Fields with channels.


@pytest.mark.kiln_messages
def test_a_field_with_channels_holds_one_amount_per_channel():
    paint = agents.Field((8, 4), extent=(80.0, 20.0), channels=3)
    assert paint.channels == 3 and paint.values.shape == (8, 4, 3)
    assert agents.Field((8, 4), (80.0, 20.0)).channels == 1
    assert "8x4x3 over 80x20" in repr(paint)
    at = np.array([[15.0, 7.5], [55.0, 12.5]])  # the centres of cells (1, 1) and (5, 2)
    paint.deposit(at, [0.9, 0.4, 0.1])  # one per channel, for both
    paint.deposit(at[1:], np.array([[0.0, 0.0, 2.0]]))  # one per position and channel
    paint.deposit(at, 0.5)  # one for all
    np.testing.assert_allclose(paint.values[1, 1], [1.4, 0.9, 0.6])
    np.testing.assert_allclose(paint.sample(at), [[1.4, 0.9, 0.6], [1.4, 0.9, 2.6]])
    np.testing.assert_allclose(paint.values.sum(axis=(0, 1)), [2.8, 1.8, 3.2])
    got = paint.take(at, [1.0, 0.0, 3.0])
    np.testing.assert_allclose(got, [[1.0, 0.0, 0.6], [1.0, 0.0, 2.6]])
    np.testing.assert_allclose(paint.values[5, 2], [0.4, 0.9, 0.0])
    assert paint.gradient(at).shape == (2, 3, 2)
    with pytest.raises(ValueError, match=r"broadcast to \(2, 3\), got shape \(2,\).*\(n, 1\)"):
        paint.deposit(at, [1.0, 2.0])
    with pytest.raises(ValueError, match="0 or more"):
        paint.deposit(at, [1.0, -2.0, 0.0])
    for bad in (0, -1, 1.5):
        with raises_bad_type(ValueError, match="channels must be a whole number, 1 or more"):
            agents.Field((8, 4), (80.0, 20.0), channels=bad)


def test_each_channel_of_a_field_with_channels_changes_as_a_field_of_its_own():
    rng = np.random.default_rng(12)
    cap = rng.uniform(0.5, 3.0, (32, 20))
    kwargs = dict(diffusion=400.0, decay=0.2, regrowth=0.3, cap=cap, edge="closed")
    paint = agents.Field((32, 20), (320.0, 200.0), channels=3, **kwargs)
    alone = [agents.Field((32, 20), (320.0, 200.0), **kwargs) for _ in range(3)]
    # Over 1280 x 800 on 32-unit cells: a coarser grid over a larger world, read at the
    # field's cell centres in world units (the field covers its top-left corner).
    flow = swirl("closed")
    flow.stir(rng.uniform(0, 320, (20, 2)), rng.normal(0, 60, (20, 2)))
    for _ in range(30):
        pos = rng.uniform(-10, 330, (40, 2))
        amount = rng.uniform(0, 0.5, (40, 3))
        paint.deposit(pos, amount)
        bite = rng.uniform(0, 0.2, (40, 3))
        got = paint.take(pos[::2], bite[::2])
        paint.step(1 / 30, flow=flow)
        for k, field in enumerate(alone):
            field.deposit(pos, amount[:, k])
            np.testing.assert_array_equal(got[:, k], field.take(pos[::2], bite[::2, k]))
            field.step(1 / 30, flow=flow)
    probe = rng.uniform(0, [320, 200], (50, 2))
    for k, field in enumerate(alone):
        np.testing.assert_allclose(paint.values[..., k], field.values, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(paint.sample(probe)[:, k], field.sample(probe), rtol=1e-12)
        np.testing.assert_allclose(paint.gradient(probe)[:, k], field.gradient(probe), rtol=1e-12)
    assert paint.values.max() <= cap.max() and paint.values.min() >= 0.0


def test_draw_shows_fields_of_one_or_three_channels_only():
    for channels in (2, 4):
        field = agents.Field((4, 4), (4.0, 4.0), channels=channels)
        with pytest.raises(
            ValueError, match=f"one channel, or three as colour; this one has {channels}"
        ):
            field.draw()


# Drawing.


class FieldScene(kiln.App):
    def __init__(self, field, **draw):
        self.field = field
        self.draw_args = draw

    def draw(self):
        kiln.background(0)
        kiln.tint(255, 120, 40)
        self.field.draw(**self.draw_args)


@pytest.mark.gpu
def test_a_field_draws_as_a_stain_of_the_current_colour():
    field = agents.Field((64, 32), extent=(256.0, 128.0), cap=1.0)
    field.values[:] = np.linspace(0, 1, 64)[:, None]  # clear on the left, full on the right
    pixels = render_frames(FieldScene(field), size=(256, 256))
    row = pixels[64, :, :3].astype(int)
    assert row[1].tolist() == [0, 0, 0]
    assert abs(row[252, 0] - 255) <= 8 and abs(row[252, 1] - 120) <= 8
    assert (np.diff(row[8:248, 0]) >= -1).all()  # brighter to the right
    assert not pixels[200, :, :3].any()  # below the field: untouched


@pytest.mark.gpu
def test_a_field_draws_its_second_index_downward():
    field = agents.Field((32, 64), extent=(128.0, 256.0), cap=1.0)
    field.values[:] = np.linspace(0, 1, 64)[None, :]  # clear at the top, full at the bottom
    pixels = render_frames(FieldScene(field), size=(256, 256))
    column = pixels[:, 64, :3].astype(int)
    assert column[1].tolist() == [0, 0, 0]
    assert abs(column[252, 0] - 255) <= 8 and abs(column[252, 1] - 120) <= 8
    assert (np.diff(column[8:248, 0]) >= -1).all()  # brighter downward
    assert not pixels[:, 200, :3].any()  # right of the field: untouched


@pytest.mark.gpu
def test_a_field_with_a_cap_per_cell_draws_to_the_largest_cap():
    cap = np.full((64, 32), 0.5)
    cap[-1] = 2.0
    field = agents.Field((64, 32), extent=(256.0, 128.0), cap=cap)
    field.values[:] = 1.0  # half of the largest cap: half opaque
    pixels = render_frames(FieldScene(field), size=(256, 256))
    assert abs(int(pixels[64, 128, 0]) - 128) <= 8


@pytest.mark.gpu
def test_a_field_draws_where_and_as_large_as_asked():
    field = agents.Field((8, 8), extent=(800.0, 800.0))
    field.values[:] = 2.0  # no cap: scaled to its largest value
    pixels = render_frames(FieldScene(field, x=50, y=60, w=100, h=40), size=(256, 256))
    lit = np.argwhere(pixels[..., 0] > 128)
    assert lit[:, 0].min() == 60 and lit[:, 0].max() == 99
    assert lit[:, 1].min() == 50 and lit[:, 1].max() == 149


class LightScene(kiln.App):
    def __init__(self, field, **draw):
        self.field = field
        self.draw_args = draw

    def draw(self):
        kiln.background(40)
        self.field.draw(**self.draw_args)  # added as light, whatever the blend mode
        kiln.fill(255, 255, 255, 128)  # and the blend mode is as it was: ALPHA
        kiln.rect(0, 240, 16, 16)


@pytest.mark.gpu
def test_a_field_with_three_channels_draws_as_light_added_to_the_scene():
    paint = agents.Field((64, 32), extent=(256.0, 128.0), channels=3)
    paint.values[..., 0] = np.linspace(0, 4, 64)[:, None]  # red, piling up to the right
    paint.values[..., 1] = 0.5  # a little green everywhere
    pixels = render_frames(LightScene(paint), size=(256, 256)).astype(int)
    for i in (2, 20, 40, 61):  # cell centres, where the picture is the cell's own colour
        light = 255 * -np.expm1(-paint.values[i, 16])
        expected = np.minimum(40 + np.rint(light), 255)
        assert np.abs(pixels[66, 4 * i + 2, :3] - expected).max() <= 2, (i, pixels[66, 4 * i + 2])
    assert pixels[200, 128, :3].tolist() == [40, 40, 40]  # below the field: the background
    assert np.abs(pixels[248, 8, :3] - 148).max() <= 2  # 40 / 2 + 255 / 2, not 40 + 128
    paint.values[:] = 0.0  # empty paint adds nothing
    pixels = render_frames(LightScene(paint, scale=2.0), size=(256, 256))
    assert (pixels[:128, :, :3] == 40).all()


def test_a_colour_field_scale_must_be_above_0():
    paint = agents.Field((4, 4), (4.0, 4.0), channels=3)
    for scale in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="scale must be finite and above 0"):
            paint.draw(scale=scale)


def test_successive_draws_upload_into_one_image(monkeypatch):
    from kiln.graphics.image import Image

    drawn = []  # (image, its pixels) at each draw, without a window
    monkeypatch.setattr(Image, "draw", lambda image, *args: drawn.append((image, image.pixels)))
    monkeypatch.setattr(kiln.graphics, "style", lambda **_: contextlib.nullcontext())
    for channels in (1, 3):
        drawn.clear()
        field = agents.Field((4, 2), (4.0, 2.0), channels=channels, cap=4.0)
        for k in range(4):
            field.values[:] = k
            field.draw()
        images = [image for image, _ in drawn]
        assert all(image is images[0] for image in images)
        levels = [int(pixels[0, 0, -1 if channels == 1 else 0]) for _, pixels in drawn]
        assert levels == sorted(levels) and len(set(levels)) == 4  # each its frame's cells


@pytest.mark.gpu
def test_a_field_drawn_every_frame_holds_one_image_and_its_spares():
    from kiln.graphics.texture import _SPARES

    held, created = [], []

    class Scene(kiln.App):
        def setup(self):
            self.paint = agents.Field((8, 8), (64.0, 64.0))

        def draw(self):
            self.paint.values[:] += 0.1
            self.paint.draw()
            held.append(1 + len(self.paint._image._texture._spares))
            created.append(_state.renderer.textures.created)

    render_frames(Scene(), frames=10, size=(64, 64))
    assert held[-1] == 1 + _SPARES
    assert created[-1] == 1 + _SPARES  # no other image: a second Image would add three


@pytest.mark.gpu
def test_two_draws_of_a_field_in_one_frame_keep_each_its_own_contents():
    class Scene(kiln.App):
        def setup(self):
            self.grey = agents.Field((8, 8), (16.0, 16.0))
            self.light = agents.Field((8, 8), (16.0, 16.0), channels=3)

        def draw(self):
            kiln.background(0)
            self.grey.values[:] = 2.0
            self.grey.draw(0, 0, scale=8)
            self.grey.values[:] = 6.0
            self.grey.draw(16, 0, scale=8)
            self.light.values[:] = 0.2
            self.light.draw(32, 0)
            self.light.values[:] = 1.0
            self.light.draw(48, 0)

    pixels = render_frames(Scene(), frames=6, size=(64, 16))
    assert [int(pixels[8, x, 0]) for x in (8, 24)] == [64, 191]
    assert [int(pixels[8, x, 0]) for x in (40, 56)] == [
        round(255 * (1 - math.exp(-amount))) for amount in (0.2, 1.0)
    ]


@pytest.mark.gpu
@pytest.mark.perf
@pytest.mark.gpu_heavy
@pytest.mark.slow
def test_a_field_drawn_every_frame_does_not_wait_for_the_gpu_unlike_one_without_rotation(
    monkeypatch,
):
    """The paint is drawn first, as a background, then a heavy draw on top, at 60 fps. Once
    more with the texture rotation off as the control: uploading into the texture the GPU is
    still drawing from waits for that work. Skipped where the control doesn't wait (a GPU
    that finishes the heavy draw well within a frame)."""
    from kiln.graphics import texture as texture_module

    class Heavy(kiln.App):
        def setup(self):
            self.paint = agents.Field((320, 100), (1280.0, 800.0), channels=3)
            self.discs = np.random.default_rng(13).uniform(0, [1280, 800], (3000, 2))
            self.took, self.frames, self.last = [], [], None

        def draw(self):
            now = time.perf_counter()
            if self.last is not None:
                self.frames.append(now - self.last)
            self.last = now
            kiln.background(0)
            self.paint.values[:] += 0.001  # it changes every frame
            start = time.perf_counter()
            self.paint.draw()
            self.took.append(time.perf_counter() - start)
            kiln.fill(255, 255, 255, 8)
            for x, y in self.discs:
                kiln.circle(x, y, 200)

    took, frame = {}, {}
    for off in (True, False):
        scene = Heavy()
        with monkeypatch.context() as patch:
            if off:
                patch.setattr(texture_module, "_DRAWN_FRAMES", -1)  # no rotation
            render_frames(scene, frames=180, size=(1280, 800), fps=60)
        took[off] = np.median(scene.took[30:]) * 1e3
        frame[off] = np.median(scene.frames[30:]) * 1e3
    print(f"\nfield draw median: rotation off {took[True]:.2f} ms, rotating {took[False]:.2f} ms")
    if took[True] < 5.0:
        pytest.skip(
            f"with the rotation off it waited only {took[True]:.2f} ms here: nothing to compare"
        )
    if frame[False] > 1.05 * 1000 / 60:  # the GPU is over a frame behind: both must wait
        pytest.skip(f"frames took {frame[False]:.1f} ms here: the heavy draw is too heavy")
    assert took[False] < took[True] / 4


def test_current_none_takes_no_other_settings():
    flow = agents.FlowField((8, 8), (80.0, 80.0), edge="closed")
    flow.current()
    with pytest.raises(ValueError, match="no other settings"):
        flow.current(None, speed=2.0)


def numpy_current(flow, scale, speed, cap, wall, drift, period, t):
    """The current as the numpy version computed it, before it was compiled."""
    from kiln.math import signed_noise

    nx, ny = flow.shape
    (cw, ch), (w, h) = flow.cell, flow.extent
    x = (np.arange(nx + 1) * cw)[:, None] + np.zeros(ny + 1)
    y = (np.arange(ny + 1) * ch)[None, :] + np.zeros((nx + 1, 1))
    k = 1.0 / scale

    def noise(x, y):
        return signed_noise(x * k, y * k, np.full(x.shape, 0.025 * t)) + 0.4 * signed_noise(
            2.3 * k * x + 7.1, 2.3 * k * y, np.full(x.shape, 0.06 * t)
        )

    push = drift * math.sin(2 * math.pi * t / period)
    if flow.edge is agents.FieldEdge.CLOSED:
        psi = noise(x, y) * (speed * scale) + push * (y - h / 2)

        def ramp(d):
            s = np.clip(d / wall, 0.0, 1.0) if wall > 0 else np.ones_like(d)
            return s * s * (3.0 - 2.0 * s)

        psi *= ramp(x) * ramp(w - x) * ramp(y) * ramp(h - y)
    else:
        u, v = x / w, y / h
        u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
        psi = (
            noise(x, y) * (1 - u) * (1 - v)
            + noise(x - w, y) * u * (1 - v)
            + noise(x, y - h) * (1 - u) * v
            + noise(x - w, y - h) * u * v
        ) * (speed * scale)
        psi /= np.sqrt(((1 - u) ** 2 + u**2) * ((1 - v) ** 2 + v**2))
    out = np.empty((nx, ny, 2))
    out[..., 0] = (psi[:-1, 1:] + psi[1:, 1:] - psi[:-1, :-1] - psi[1:, :-1]) / (2 * ch)
    out[..., 1] = -(psi[1:, :-1] + psi[1:, 1:] - psi[:-1, :-1] - psi[:-1, 1:]) / (2 * cw)
    if flow.edge is agents.FieldEdge.WRAP:
        out[..., 0] += push
    fast = np.hypot(out[..., 0], out[..., 1]) / cap
    return out / np.sqrt(1.0 + fast * fast)[..., None]


@pytest.mark.parametrize("edge", ["wrap", "closed"])
@pytest.mark.parametrize("shape, extent", [((80, 25), (2560.0, 800.0)), ((64, 64), (640.0, 640.0))])
def test_the_compiled_current_is_the_numpy_one_to_rounding(edge, shape, extent):
    # (64, 64) has over 2,500 corners: a wrapping current computes it on all cores.
    settings = [(480.0, 4.5, 16.0, 320.0, 5.0, 240.0), (150.0, 9.0, 3.0, 100.0, 8.0, 30.0)]
    for t in (0.0, 1.7, 33.3, 240.0, 1234.5):
        for setting in settings:
            flow = agents.FlowField(shape, extent, edge=edge)
            flow.step(0.0, t=t)
            flow.current(*setting)
            expected = numpy_current(flow, *setting, t)
            np.testing.assert_allclose(
                flow.vectors, expected, rtol=0, atol=1e-9 * np.abs(expected).max()
            )


@pytest.mark.parametrize("shape", [(12, 8), (60, 50)])
def test_a_many_channel_field_steps_as_its_channels_stepped_apart(shape):
    # (60, 50) is large enough to run on all cores; both carry and fade in one pass.
    rng = np.random.default_rng(3)
    flow = agents.FlowField(shape, extent=(120.0, 80.0))
    flow.fill_noise(30.0)
    many = agents.Field(shape, extent=(120.0, 80.0), channels=5, decay=0.4)
    many.values[:] = rng.random(many.values.shape)
    apart = []
    for k in range(5):
        one = agents.Field(shape, extent=(120.0, 80.0), decay=0.4)
        one.values[:] = many.values[..., k]
        apart.append(one)
    for _ in range(6):
        many.step(0.1, flow=flow)
        for one in apart:
            one.step(0.1, flow=flow)
    for k, one in enumerate(apart):
        np.testing.assert_allclose(many.values[..., k], one.values, rtol=1e-12, atol=1e-14)


def test_a_deposit_across_channels_matches_one_channel_at_a_time():
    rng = np.random.default_rng(4)
    pos = rng.uniform(-10, 50, (200, 2))
    amount = rng.random((200, 4))
    many = agents.Field((10, 8), extent=(40.0, 30.0), channels=4, cap=1.5)
    many.values[:] = rng.random(many.values.shape)
    start = many.values.copy()
    many.deposit(pos, amount)
    for k in range(4):
        one = agents.Field((10, 8), extent=(40.0, 30.0), cap=1.5)
        one.values[:] = start[..., k]
        one.deposit(pos, amount[:, k])
        np.testing.assert_allclose(many.values[..., k], one.values, rtol=1e-12, atol=1e-14)


# The deposit before it was one compiled pass (2026-11-23): the cells and weights from
# Field._corners, in numpy, then a compiled splat. Kept here as the reference the compiled
# pass must equal to the bit.


_OLD_SPLAT = []  # compiled at its first use, once


def _old_splat(flat, index, weight, amounts, cap):
    if not _OLD_SPLAT:
        _OLD_SPLAT.append(_compile_old_splat())
    _OLD_SPLAT[0](flat, index, weight, amounts, cap)


def _compile_old_splat():
    import numba

    @numba.njit
    def splat(flat, index, weight, amounts, cap):
        n, nc = amounts.shape
        for p in range(n):
            for corner in range(4):
                cell = index[corner, p]
                w = weight[corner, p]
                for k in range(nc):
                    added = w * amounts[p, k]
                    if added > 0:
                        held = flat[cell, k] + added
                        if cap.size == 1:
                            held = min(held, cap[0])
                        elif cap.size > 1:
                            held = min(held, cap[cell])
                        flat[cell, k] = held

    return splat


def _old_deposit(field, pos, amount):
    pos = field._points(pos)
    index, weight = field._corners(pos)
    amounts = field._asked(amount, len(pos), "deposit")
    cap = np.empty(0) if field.cap is None else np.asarray(field.cap, np.float64).reshape(-1)
    _old_splat(field._flat(), index, weight, amounts, cap)


@pytest.mark.parametrize("edge", ["wrap", "closed"])
@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("cap", ["none", "one", "per cell"])
@pytest.mark.parametrize("crowd", ["spread", "crowded"])
def test_deposit_adds_what_the_numpy_corners_and_splat_added_to_the_bit(edge, channels, cap, crowd):
    rng = np.random.default_rng(12)
    shape, extent = (13, 7), (300.0, 120.0)  # cells of 23.1 by 17.1: not square
    caps = {"none": None, "one": 2.5, "per cell": rng.uniform(0.5, 4.0, shape)}[cap]
    n = 5_000
    if crowd == "spread":  # past the edges on every side, and on cell centres
        pos = rng.uniform((-400.0, -150.0), (700.0, 270.0), (n, 2))
        pos[:20] = (np.arange(20)[:, None] % 13 + 0.5) * (extent[0] / shape[0])
    else:  # half of them in 2% of the world
        pos = rng.uniform((0.0, 0.0), extent, (n, 2))
        pos[: n // 2] = rng.uniform((140.0, 55.0), (182.0, 72.0), (n // 2, 2))
    per_point = rng.uniform(0.0, 0.01, (n, channels) if channels > 1 else n)
    per_channel = rng.uniform(0.0, 0.01, channels) if channels > 1 else 0.004
    for amount in (0.003, per_point, per_channel):
        ours, theirs = (
            agents.Field(shape, extent, edge=edge, channels=channels, cap=caps) for _ in range(2)
        )
        start = rng.uniform(0.0, 2.0, ours.values.shape)
        ours.values[:], theirs.values[:] = start, start
        ours.deposit(pos, amount)
        _old_deposit(theirs, pos, amount)
        assert np.array_equal(ours.values, theirs.values)
        assert not np.array_equal(ours.values, start)


# The take before it was one compiled pass (2026-11-23): numpy, a bincount of the asks per
# cell and the share per cell. Kept here as the reference the compiled pass must equal to
# the bit.


def _old_take(field, pos, amount):
    pos = field._points(pos)
    asked = field._asked(amount, len(pos), "take")
    cell = field._cells(pos)
    flat = field._flat()
    got = np.empty(asked.shape)
    left = np.empty(flat.shape)
    for k in range(field.channels):
        column = flat[:, k]
        wanted = np.bincount(cell, asked[:, k], len(column))
        held = np.maximum(column, 0.0)
        short = wanted > held
        share = np.where(short, held / np.where(short, wanted, 1.0), 1.0)
        got[:, k] = np.minimum(asked[:, k] * share[cell], held[cell])
        left[:, k] = np.where(short, column - held, column - wanted)
    flat[:] = left
    return got[:, 0] if field.channels == 1 else got


def _bits(a):
    return np.asarray(a, np.float64).view(np.int64)


@pytest.mark.parametrize("edge", ["wrap", "closed"])
@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("crowd", ["spread", "crowded"])
@pytest.mark.parametrize("n", [0, 1, 5_000])
def test_take_gives_and_leaves_what_the_numpy_bincount_and_share_did_to_the_bit(
    edge, channels, crowd, n
):
    rng = np.random.default_rng(13)
    shape, extent = (13, 7), (300.0, 120.0)  # cells of 23.1 by 17.1: not square
    if crowd == "spread":  # past the edges on every side, and on cell edges
        pos = rng.uniform((-400.0, -150.0), (700.0, 270.0), (n, 2))
        pos[: min(n, 20)] = (np.arange(min(n, 20))[:, None] % 13) * (extent[0] / shape[0])
    else:  # half of them in 2% of the world: most cells asked for more than they hold
        pos = rng.uniform((0.0, 0.0), extent, (n, 2))
        pos[: n // 2] = rng.uniform((140.0, 55.0), (182.0, 72.0), (n // 2, 2))
    per_point = rng.uniform(0.0, 0.05, (n, channels) if channels > 1 else n)
    per_channel = rng.uniform(0.0, 0.05, channels) if channels > 1 else 0.02
    for amount in (0.03, per_point, per_channel):
        ours, theirs = (agents.Field(shape, extent, edge=edge, channels=channels) for _ in range(2))
        start = rng.uniform(-0.2, 1.0, ours.values.shape)  # some cells hold less than 0
        start.reshape(-1)[:5] = (0.0, -0.0, 0.0, 1e-300, 0.0)
        ours.values[:], theirs.values[:] = start, start
        got = ours.take(pos, amount)
        want = _old_take(theirs, pos, amount)
        assert np.array_equal(_bits(got), _bits(want))
        assert np.array_equal(_bits(ours.values), _bits(theirs.values))
        if n > 1:
            assert not np.array_equal(ours.values, start)
