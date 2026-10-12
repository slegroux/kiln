"""kiln.agents fields: diffusion, decay, regrowth, sampling, taking, flow fields and follow."""

import math

import numpy as np
import pytest

import kiln
from kiln import agents
from kiln.testing import render_frames

# Fields over the world.


def test_a_field_starts_empty_and_names_its_cells():
    food = agents.Field((8, 4), extent=(80.0, 20.0))
    assert food.values.shape == (8, 4) and not food.values.any()
    assert food.shape == (8, 4) and food.extent == (80.0, 20.0) and food.cell == (10.0, 5.0)
    assert food.cap is None and food.diffuse == food.decay == food.regrow == 0.0
    assert "8x4 over 80x20" in repr(food)


@pytest.mark.parametrize(
    "args, kwargs, match",
    [
        (((0, 4), (10, 10)), {}, "two cell counts"),
        (((4, 4, 4), (10, 10)), {}, "two cell counts"),
        (((4, 4), (10, 0)), {}, "extent"),
        (((4, 4), (10, np.inf)), {}, "extent"),
        (((4, 4), (10, 10)), {"diffuse": -1.0}, "diffuse"),
        (((4, 4), (10, 10)), {"decay": np.nan}, "decay"),
        (((4, 4), (10, 10)), {"cap": 0.0}, "cap"),
        (((4, 4), (10, 10)), {"regrow": 0.1}, "give it a cap"),
    ],
)
def test_bad_fields_raise(args, kwargs, match):
    with pytest.raises(ValueError, match=match):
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


def test_diffusion_without_decay_conserves_the_total():
    rng = np.random.default_rng(0)
    trail = agents.Field((64, 48), extent=(640.0, 480.0), diffuse=300.0)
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
    spot = agents.Field((200, 200), extent=(200.0, 200.0), diffuse=5.0)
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
    field = agents.Field((32, 32), extent=(32.0, 32.0), diffuse=50.0)
    field.values[::2, ::2] = 1.0  # a checkerboard-like pattern, the unstable mode
    field.step(1.0)  # rates of 100 per axis: hundreds of substeps
    assert np.isfinite(field.values).all() and field.values.min() >= 0.0
    np.testing.assert_allclose(field.values, 0.25, atol=1e-6)


def test_decay_halves_the_field_after_its_half_life():
    smell = agents.Field((16, 16), extent=(16.0, 16.0), diffuse=2.0, decay=0.5)
    smell.values[4:8, 4:8] = 1.0
    total = smell.values.sum()
    half_life = math.log(2) / smell.decay
    steps = round(half_life * 60)
    for _ in range(steps):
        smell.step(1 / 60)
    assert steps == 83  # 1.386 s at 60 steps a second: 1.383 s
    assert smell.values.sum() / total == pytest.approx(0.5, rel=0.01)


def test_regrow_moves_toward_the_cap_and_deposits_stop_at_it():
    grass = agents.Field((4, 4), extent=(4.0, 4.0), regrow=0.2, cap=2.0)
    grass.values[:] = 0.5
    for _ in range(600):
        grass.step(1 / 60)  # ten seconds
    np.testing.assert_allclose(grass.values, 2.0 - 1.5 * math.exp(-2.0))
    grass.deposit(np.array([[2.0, 2.0]]), 100.0)
    assert grass.values.max() == 2.0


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


def test_agents_in_a_short_cell_share_what_it_holds():
    food = agents.Field((2, 1), extent=(2.0, 1.0))
    food.values[:] = [[0.3], [5.0]]
    got = food.take(np.array([[0.5, 0.5], [0.2, 0.2], [1.5, 0.5]]), [0.6, 0.2, 1.0])
    np.testing.assert_allclose(got, [0.225, 0.075, 1.0])
    np.testing.assert_allclose(food.values, [[0.0], [4.0]])


# Flow fields.


def test_flow_fields_from_noise_are_smooth_unit_vectors_and_repeat():
    flow = agents.FlowField((40, 30), extent=(800.0, 600.0))
    flow.from_noise(0.002, t=1.5)
    np.testing.assert_allclose(np.linalg.norm(flow.vectors, axis=2), 1.0)
    turn = np.abs(np.diff(np.arctan2(flow.vectors[..., 1], flow.vectors[..., 0]), axis=0))
    # Neighbouring cells point alike (random directions would differ by pi / 2).
    assert np.median(np.minimum(turn, 2 * np.pi - turn)) < 0.5
    again = agents.FlowField((40, 30), extent=(800.0, 600.0))
    again.from_noise(0.002, t=1.5)
    assert again.vectors.tobytes() == flow.vectors.tobytes()
    again.from_noise(0.002, t=2.5)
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


def test_follow_brakes_where_there_is_no_flow():
    flow = agents.FlowField((2, 2), extent=(2.0, 2.0))
    pop = agents.Population(2, pos=np.ones((2, 2)), vel=np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(agents.follow(pop, flow, 10.0), [[-3.0, -4.0], [0.0, 0.0]])


# Drawing.


class FieldScene(kiln.App):
    def __init__(self, field, **draw):
        self.field = field
        self.draw_args = draw

    def draw(self):
        kiln.background(0)
        kiln.set_color(255, 120, 40)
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
def test_a_field_draws_where_and_as_large_as_asked():
    field = agents.Field((8, 8), extent=(800.0, 800.0))
    field.values[:] = 2.0  # no cap: scaled to its largest value
    pixels = render_frames(FieldScene(field, x=50, y=60, w=100, h=40), size=(256, 256))
    lit = np.argwhere(pixels[..., 0] > 128)
    assert lit[:, 0].min() == 60 and lit[:, 0].max() == 99
    assert lit[:, 1].min() == 50 and lit[:, 1].max() == 149
