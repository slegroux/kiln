"""kiln.agents.Fluid: a solved flow with wrapping edges (stir, drag, step, curl, carrying)."""

import math
import os
import time

import numpy as np
import pytest
from conftest import raises_bad_type

import kiln
from kiln import agents
from kiln.testing import render_frames

WORLD = (1280.0, 800.0)


def centres(flow):
    """The cell centres of a flow, (n, 2) in the order of ``flow.vectors.reshape(-1, 2)``."""
    nx, ny = flow.shape
    x = (np.arange(nx) + 0.5)[:, None] * flow.cell[0] + np.zeros(ny)
    y = (np.arange(ny) + 0.5)[None, :] * flow.cell[1] + np.zeros((nx, 1))
    return np.stack([x.ravel(), y.ravel()], axis=1)


def energy(flow):
    return 0.5 * float((flow._wakes**2).sum()) * flow.cell[0] * flow.cell[1]


def taylor_green(shape=(128, 128), amplitude=200.0, **kwargs):
    """A fluid on a square world holding one Taylor-Green vortex, made by stirring."""
    size = 1280.0
    water = agents.Fluid(shape, (size, size), **kwargs)
    pos = centres(water)
    k = 2 * math.pi / size
    u = amplitude * np.sin(k * pos[:, 0]) * np.cos(k * pos[:, 1])
    v = -amplitude * np.cos(k * pos[:, 0]) * np.sin(k * pos[:, 1])
    water.stir(pos, np.stack([u, v], axis=1))
    return water


def centroid(weights, pos):
    return (pos * weights[:, None]).sum(axis=0) / weights.sum()


# A Fluid is a FlowField.


def test_wrap_a_fluid_is_a_flow_field_with_the_same_methods():
    water = agents.Fluid((16, 10), WORLD)
    assert isinstance(water, agents.FlowField)
    assert water.shape == (16, 10) and water.cell == (80.0, 80.0) and water.edge.value == "wrap"
    assert water.viscosity == water.wake_diffusion == 0.75 * 80.0 * 80.0
    assert water.vorticity == 0.28 and water.wake_decay == 0.08
    assert "Fluid 16x10 over 1280x800" in repr(water)
    water.viscosity = 3.0
    assert water.wake_diffusion == 3.0
    water.viscosity = None
    assert water.viscosity == 0.75 * 80.0 * 80.0
    assert agents.Fluid((4, 4), WORLD, viscosity=2.0, vorticity=0.3).viscosity == 2.0


def test_closed_the_edge_is_chosen_when_the_fluid_is_made():
    wrap = agents.Fluid((8, 8), WORLD)
    closed = agents.Fluid((8, 8), WORLD, edge="closed")
    assert closed.edge is agents.FieldEdge.CLOSED and wrap.edge is agents.FieldEdge.WRAP
    wrap.edge = "wrap"
    closed.edge = agents.FieldEdge.CLOSED  # the same: nothing changes
    with pytest.raises(ValueError, match="chosen when it is made"):
        closed.edge = "wrap"
    with pytest.raises(ValueError, match="chosen when it is made"):
        wrap.edge = agents.FieldEdge.CLOSED
    assert wrap.edge is agents.FieldEdge.WRAP


@pytest.mark.parametrize(
    "args, kwargs, match",
    [
        (((1, 8), WORLD), {}, "2 or more cells"),
        (((8, 8), WORLD), {"edge": "torus"}, "torus"),
        (((8, 8), WORLD), {"viscosity": -1.0}, "viscosity"),
        (((8, 8), WORLD), {"vorticity": -0.1}, "vorticity"),
        (((8, 8), WORLD), {"vorticity": math.inf}, "vorticity"),
        (((8, 8), WORLD), {"wake_decay": -1.0}, "wake_decay"),
        (((8, 0), WORLD), {}, "shape"),
        (((8, 8), (0.0, 10.0)), {}, "extent"),
    ],
)
def test_wrap_a_bad_fluid_is_refused(args, kwargs, match):
    with raises_bad_type(ValueError, match):
        agents.Fluid(*args, **kwargs)


def test_wrap_step_and_curl_refuse_bad_arguments():
    water = agents.Fluid((8, 8), WORLD)
    for dt in (-1.0, math.inf, math.nan):
        with raises_bad_type(ValueError, "dt"):
            water.step(dt)
    with raises_bad_type(ValueError, "t must be finite"):
        water.step(0.1, t=math.nan)
    water.vectors[0, 0] = (math.nan, 0.0)
    with pytest.raises(ValueError, match="finite everywhere"):
        water.step(0.1)
    with raises_bad_type(ValueError, "positions"):
        water.curl(np.zeros((3, 3)))
    with raises_bad_type(ValueError, "finite"):
        water.curl(np.array([[math.nan, 0.0]]))
    with pytest.raises(ValueError, match="vorticity"):
        water.vorticity = -1.0


def test_wrap_a_zero_step_moves_the_clock_but_not_the_water():
    water = agents.Fluid((8, 8), WORLD)
    water.stir(np.array([[100.0, 100.0]]), (30.0, 0.0))
    before = water.sample(np.array([[100.0, 100.0]]))
    water.step(0.0, t=5.0)
    np.testing.assert_array_equal(water.sample(np.array([[100.0, 100.0]])), before)


# The solver.


def test_wrap_the_projection_leaves_no_divergence():
    rng = np.random.default_rng(4)
    water = agents.Fluid((128, 80), WORLD, vorticity=0.0)
    water.stir(rng.uniform(0, WORLD, (400, 2)), rng.normal(0, 60, (400, 2)))
    wakes = water._wakes  # what the step takes in, on the faces, as the step takes it
    cw, ch = water.cell
    face_u = 0.5 * (np.roll(wakes[..., 0], 1, 0) + wakes[..., 0])
    face_v = 0.5 * (np.roll(wakes[..., 1], 1, 1) + wakes[..., 1])
    before = (np.roll(face_u, -1, 0) - face_u) / cw + (np.roll(face_v, -1, 1) - face_v) / ch
    water.step(1 / 60)
    after = water._divergence()
    assert np.abs(before).max() > 1.0  # a push is not divergence-free: that was worth fixing
    assert np.abs(after).max() <= 1e-4 * np.abs(before).max()
    assert np.abs(after).max() < 1e-9


def test_wrap_a_step_keeps_the_flow_divergence_free_with_a_current():
    water = agents.Fluid((64, 40), WORLD)
    water.current()
    rng = np.random.default_rng(5)
    for _ in range(30):
        water.drag(rng.uniform(0, WORLD, (50, 2)), rng.normal(0, 60, (50, 2)), 1 / 60)
        water.step(1 / 60)
    assert np.abs(water._divergence()).max() < 1e-9


def test_wrap_taylor_green_keeps_its_energy_for_two_seconds():
    water = taylor_green(vorticity=0.0, wake_decay=0.0)
    start = energy(water)
    for _ in range(120):
        water.step(1 / 60)
    assert 0.9 <= energy(water) / start <= 1.0
    assert np.abs(water._divergence()).max() < 1e-9


def test_wrap_the_confinement_does_not_blow_a_vortex_up():
    water = taylor_green(vorticity=0.28, wake_decay=0.0)
    start = energy(water)
    for _ in range(120):
        water.step(1 / 60)
    assert 0.9 <= energy(water) / start <= 1.2


def test_wrap_viscosity_damps_a_shear_wave_at_its_exact_rate():
    water = agents.Fluid((16, 32), (160.0, 320.0), viscosity=40.0, vorticity=0.0, wake_decay=0.0)
    pos = centres(water)
    ky = 2 * math.pi * 2 / 320.0  # two waves across
    water.stir(pos, np.stack([np.sin(ky * pos[:, 1]), np.zeros(len(pos))], axis=1))
    for dt in (0.1, 2.0, 0.3):  # any dt
        before = np.abs(water._wakes[..., 0]).max()
        water.step(dt)
        rate = (2 * math.cos(2 * math.pi * 2 / 32) - 2) / 10.0**2  # the grid's Laplacian
        assert np.abs(water._wakes[..., 0]).max() == pytest.approx(
            before * math.exp(40.0 * rate * dt), rel=1e-9
        )


def test_wrap_wake_decay_is_a_friction_on_the_whole_flow():
    water = agents.Fluid((8, 8), WORLD, wake_decay=0.5, vorticity=0.0)
    water.stir(centres(water), (10.0, 0.0))  # the same push everywhere: a uniform flow
    for _ in range(60):
        water.step(1 / 60)
    np.testing.assert_allclose(water.sample(np.array([[300.0, 300.0]])), [[10 * math.exp(-0.5), 0]])
    still = agents.Fluid((8, 8), WORLD, wake_decay=0.0, vorticity=0.0)
    still.stir(centres(still), (10.0, 0.0))
    for _ in range(60):
        still.step(1 / 60)
    np.testing.assert_allclose(still.sample(np.array([[300.0, 300.0]])), [[10.0, 0]], rtol=1e-9)


def test_wrap_curl_of_a_rigid_rotation_is_twice_its_rate():
    water = agents.Fluid((40, 40), (400.0, 400.0))
    omega = 0.7
    pos = centres(water)
    water.vectors.reshape(-1, 2)[:] = omega * np.stack(
        [-(pos[:, 1] - 200.0), pos[:, 0] - 200.0], axis=1
    )
    probe = np.array([[200.0, 200.0], [150.0, 230.0], [263.3, 171.9]])
    np.testing.assert_allclose(water.curl(probe), 2 * omega, rtol=1e-9)
    assert water.curl(np.zeros((0, 2))).shape == (0,)
    assert not agents.Fluid((8, 8), WORLD).curl(probe).any()


def test_wrap_curl_reads_the_solved_part_too():
    water = agents.Fluid((40, 40), (400.0, 400.0), vorticity=0.0)
    pos = centres(water)
    water.stir(pos, np.stack([-(pos[:, 1] - 200.0), pos[:, 0] - 200.0], axis=1) * 0.5)
    here = np.array([[190.0, 210.0]])
    assert water.curl(here)[0] == pytest.approx(1.0, rel=1e-9)
    water.step(1 / 60)  # the rotation is not periodic, so only the middle can be trusted
    assert 0.5 < water.curl(here)[0] < 1.5


# The read paths.


def test_wrap_follow_drift_and_a_carried_field_read_a_fluid():
    water = agents.Fluid((32, 20), WORLD, vorticity=0.0, wake_decay=0.0)
    water.stir(centres(water), (30.0, 0.0))
    water.step(1 / 60)
    pop = agents.Population(2, pos=np.array([[100.0, 100.0], [900.0, 500.0]]))
    np.testing.assert_allclose(agents.drift(pop, water), [[30.0, 0.0]] * 2, atol=1e-9)
    np.testing.assert_allclose(agents.follow(pop, water, 10.0), [[10.0, 0.0]] * 2, atol=1e-9)
    ink = agents.Field((64, 40), WORLD)
    ink.deposit(np.array([[400.0, 400.0]]), 1.0)
    for _ in range(60):  # one second: 30 world units, a bit over a cell
        water.step(1 / 60)
        ink.step(1 / 60, flow=water)
    middle = centroid(ink.values.ravel(), centres(ink))
    assert abs(middle[0] - 430.0) < 2.0 and abs(middle[1] - 400.0) < 2.0


class Drifter(agents.Agent):
    dx: float = 0.0
    dy: float = 0.0

    def step(self, water):
        self.dx, self.dy = agents.drift(self, water)


def test_wrap_an_agent_class_senses_a_fluid():
    water = agents.Fluid((16, 10), WORLD)
    water.stir(centres(water), (7.0, -3.0))
    water.step(1 / 60)
    pos = np.array([[10.0, 10.0], [500.0, 300.0], [1200.0, 700.0]])
    pop = Drifter.population(3, pos=pos)
    Drifter.run(pop, water)
    np.testing.assert_allclose(np.column_stack([pop.dx, pop.dy]), water.sample(pos))
    assert pop.dx[0] == pytest.approx(7.0 * math.exp(-0.08 / 60), rel=1e-6)


def test_wrap_the_current_carries_the_eddies():
    water = agents.Fluid((64, 40), WORLD, vorticity=0.0, wake_decay=0.0)
    water.vectors[..., 0] = 20.0  # a hand-written wind, steady
    pos = centres(water)
    blob = np.exp(-(((pos - [400.0, 400.0]) / 60.0) ** 2).sum(axis=1))
    water.stir(pos, np.stack([blob * 40.0, np.zeros(len(pos))], axis=1))
    for _ in range(60):
        water.step(1 / 60)
    # The jet's solved part moved 20 units downwind, whatever the pressure did to it.
    speed = np.hypot(*water._wakes.reshape(-1, 2).T)
    assert centroid(speed**2, pos)[0] > 400.0 + 10.0


def test_wrap_a_stirred_jet_becomes_a_vortex_pair_that_travels_and_persists():
    water = agents.Fluid((128, 80), WORLD, viscosity=10.0)
    plain = agents.FlowField((128, 80), WORLD, wake_diffusion=10.0)
    pos = centres(water)
    jet = np.exp(-((((pos - [300.0, 400.0]) / 40.0) ** 2).sum(axis=1)))
    for flow in (water, plain):
        flow.stir(pos, np.stack([100.0 * jet, np.zeros(len(pos))], axis=1))
    water.step(1 / 60)
    plain.step(1 / 60)
    start = centroid(np.abs(water.curl(pos)), pos)
    water_start, plain_start = energy(water), energy(plain)
    for _ in range(179):  # 3 s
        water.step(1 / 60)
        plain.step(1 / 60)
    later = centroid(np.abs(water.curl(pos)), pos)
    assert later[0] - start[0] > 25.0 and abs(later[1] - 400.0) < 1.0  # the pair swam on
    assert energy(water) > 0.5 * water_start  # it kept most of its energy
    assert energy(plain) < 0.05 * plain_start  # where a plain wake has faded away


def test_wrap_a_drag_pulls_a_swimmers_water_into_a_wake_that_curls():
    water = agents.Fluid((64, 40), WORLD, vorticity=0.28)
    fish = np.array([[320.0, 400.0]])
    for _ in range(60):
        fish = fish + [[150.0 / 60, 0.0]]
        water.drag(fish, np.array([[150.0, 0.0]]), 1 / 60)
        water.step(1 / 60)
    behind = water.curl(np.array([[290.0, 380.0], [290.0, 420.0]]))
    assert behind[0] * behind[1] < 0 and np.abs(behind).min() > 0.005  # a swirl each side
    assert np.abs(water._divergence()).max() < 1e-9


def test_wrap_the_same_inputs_give_the_same_water():
    def run():
        rng = np.random.default_rng(8)
        water = agents.Fluid((48, 30), WORLD)
        water.current()
        ink = agents.Field((96, 60), WORLD, channels=3, decay=0.17)
        for _ in range(40):
            water.drag(rng.uniform(0, WORLD, (60, 2)), rng.normal(0, 80, (60, 2)), 1 / 60)
            water.step(1 / 60)
            ink.deposit(rng.uniform(0, WORLD, (5, 2)), 1.0)
            ink.step(1 / 60, flow=water)
        return water.sample(centres(water)), ink.values.copy()

    a, b = run(), run()
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


# Direction, limits and shapes.


def gaussian_vortex(edge="wrap", **kwargs):
    water = agents.Fluid(
        (64, 64), (640.0, 640.0), edge=edge, viscosity=0.0, wake_decay=0.0, **kwargs
    )
    pos = centres(water)
    r = pos - [320.0, 320.0]
    swirl = np.exp(-((r**2).sum(axis=1)) / 60.0**2)
    water.stir(pos, np.stack([-r[:, 1] * swirl, r[:, 0] * swirl], axis=1) * 0.5)
    return water, pos


@pytest.mark.parametrize("edge", ["wrap", "closed"])
def test_wrap_confinement_sharpens_a_vortex_where_none_lets_it_blur(edge):
    peaks = {}
    for vorticity in (0.0, 0.28):
        water, pos = gaussian_vortex(edge, vorticity=vorticity)
        water.step(1 / 60)
        first = np.abs(water.curl(pos)).max()
        for _ in range(120):
            water.step(1 / 60)
        peaks[vorticity] = np.abs(water.curl(pos)).max() / first
    assert peaks[0.0] < 1.1  # without it the swirl is only smoothed away
    assert peaks[0.28] > 1.4  # with it, put back: the sign of the force matters


@pytest.mark.slow
@pytest.mark.parametrize("edge", ["wrap", "closed"])
def test_wrap_confinement_adds_energy_that_viscosity_takes_away(edge):
    energies = {}
    for vorticity in (0.0, 0.28):
        water, _ = gaussian_vortex(edge, vorticity=vorticity)
        water.step(1 / 60)
        start = energy(water)
        for _ in range(120):
            water.step(1 / 60)
        energies[vorticity] = energy(water) / start
    assert energies[0.28] > energies[0.0]
    calm = agents.Fluid((64, 64), (640.0, 640.0), edge=edge, wake_decay=0.0)  # the defaults
    pos = centres(calm)
    r = pos - [320.0, 320.0]
    swirl = np.exp(-((r**2).sum(axis=1)) / 60.0**2)
    calm.stir(pos, np.stack([-r[:, 1] * swirl, r[:, 0] * swirl], axis=1) * 0.5)
    calm.step(1 / 60)
    start = energy(calm)
    for _ in range(600):
        calm.step(1 / 60)
    assert energy(calm) < start  # the defaults do not run away, even with no friction


def test_wrap_a_flow_that_is_not_finite_or_too_fast_is_refused_and_nothing_changes():
    water = agents.Fluid((8, 8), WORLD)
    water.current()
    with np.errstate(over="ignore"):
        water.stir(np.array([[80.0, 50.0]]), (1e308, 0.0))
        water.stir(np.array([[80.0, 50.0]]), (1e308, 0.0))  # on a centre: the sum overflows
    clock, vectors = water._t, water.vectors.copy()
    with pytest.raises(ValueError, match="finite everywhere"):
        water.step(0.1)
    assert water._t == clock
    np.testing.assert_array_equal(water.vectors, vectors)

    fast = agents.Fluid((8, 8), WORLD)
    fast.vectors[:] = (-1e12, 0.0)  # a billion cells in a step: wrapped exactly, not out of range
    fast.step(0.1)
    assert np.isfinite(fast.sample(np.array([[10.0, 10.0]]))).all()
    huge = agents.Fluid((8, 8), WORLD)
    huge.vectors[:] = (1e308, 0.0)
    with pytest.raises(ValueError, match="slow enough"):
        huge.step(1e10)
    for edge in ("wrap", "closed"):
        absurd = agents.Fluid((8, 8), WORLD, edge=edge)
        absurd.vectors[:] = (-1e200, 0.0)
        with pytest.raises(ValueError, match="slow enough"):
            absurd.step(1 / 60)
        assert absurd._t == 0.0 and not absurd._wakes.any()
    with pytest.raises(ValueError, match="dt"):
        agents.Fluid((8, 8), WORLD).step(-1.0)
    with pytest.raises(ValueError, match="dt must be 0 or more and finite"):
        agents.Fluid((8, 8), WORLD).step(math.inf)


def test_wrap_a_bad_step_leaves_the_clock_and_current_alone():
    water = agents.Fluid((8, 8), WORLD)
    water.current()
    before = water.vectors.copy()
    for bad in ({"dt": math.inf}, {"dt": 0.1, "t": math.nan}):
        with raises_bad_type(ValueError):
            water.step(**bad)
    assert water._t == 0.0
    np.testing.assert_array_equal(water.vectors, before)


@pytest.mark.parametrize("shape, extent", [((33, 17), WORLD), ((128, 80), (1280.0, 300.0))])
def test_wrap_odd_sizes_and_non_square_cells_project_exactly(shape, extent):
    rng = np.random.default_rng(6)
    water = agents.Fluid(shape, extent, vorticity=0.28)
    water.stir(rng.uniform(0, extent, (200, 2)), rng.normal(0, 60, (200, 2)))
    for _ in range(5):
        water.step(1 / 60)
    assert np.abs(water._divergence()).max() < 1e-9


def test_wrap_viscosity_damps_a_wave_along_x_on_non_square_cells_at_its_exact_rate():
    water = agents.Fluid((15, 32), (150.0, 320.0), viscosity=40.0, vorticity=0.0, wake_decay=0.0)
    pos = centres(water)
    kx = 2 * math.pi * 3 / 150.0
    water.stir(pos, np.stack([np.zeros(len(pos)), np.sin(kx * pos[:, 0])], axis=1))
    rate = (2 * math.cos(2 * math.pi * 3 / 15) - 2) / 10.0**2
    for dt in (0.1, 5.0, 0.37):
        before = np.abs(water._wakes[..., 1]).max()
        water.step(dt)
        assert np.abs(water._wakes[..., 1]).max() == pytest.approx(
            before * math.exp(40.0 * rate * dt), rel=1e-9
        )


@pytest.mark.parametrize("wrap", [True, False])
@pytest.mark.parametrize("sx", [0.3, 2.5, 17.0])
def test_wrap_advection_makes_no_new_extrema(sx, wrap):
    from kiln.agents import _fluid

    rng = np.random.default_rng(9)
    src = (rng.uniform(size=(24, 16)) > 0.5).astype(float)  # a hard 0 / 1 pattern
    u, v = rng.normal(0, 1, (24, 16)), rng.normal(0, 1, (24, 16))
    out, fwd = np.empty_like(src), np.empty_like(src)
    _fluid.advect(src, fwd, out, u, v, 0.0, 0.5, sx, sx, wrap)
    assert out.min() >= 0.0 and out.max() <= 1.0


# Closed walls.


def closed_taylor_green(shape=(128, 128), amplitude=200.0, **kwargs):
    """A fluid in a closed square box holding one half-wave vortex (free-slip compatible)."""
    size = 1280.0
    water = agents.Fluid(shape, (size, size), edge="closed", **kwargs)
    pos = centres(water)
    k = math.pi / size
    u = amplitude * np.sin(k * pos[:, 0]) * np.cos(k * pos[:, 1])
    v = -amplitude * np.cos(k * pos[:, 0]) * np.sin(k * pos[:, 1])
    water.stir(pos, np.stack([u, v], axis=1))
    return water


def test_closed_no_water_goes_through_a_wall():
    rng = np.random.default_rng(11)
    water = agents.Fluid((64, 40), WORLD, edge="closed")
    water.current()
    for _ in range(20):
        water.drag(rng.uniform(0, WORLD, (50, 2)), rng.normal(0, 80, (50, 2)), 1 / 60)
        water.step(1 / 60)
    assert not water._u[0].any() and not water._u[-1].any()
    assert not water._v[:, 0].any() and not water._v[:, -1].any()
    assert water._u.shape == (65, 40) and water._v.shape == (64, 41)


CLOSED_SHAPES = [
    ((128, 128), (1280.0, 1280.0)),
    ((120, 75), (1280.0, 800.0)),
    ((129, 80), (1280.0, 800.0)),
    ((127, 127), (1280.0, 1280.0)),
    ((128, 128), (1280.0, 128.0)),  # cells 10 x 1
    ((64, 64), (640.0, 6400.0)),  # cells 10 x 100
    ((33, 17), WORLD),
]


@pytest.mark.parametrize("shape, extent", CLOSED_SHAPES)
def test_closed_the_projection_is_exact_for_any_size_and_shape_of_cell(shape, extent):
    rng = np.random.default_rng(12)
    water = agents.Fluid(shape, extent, edge="closed")
    nx, ny = shape
    water._u[1:-1] = rng.normal(0, 50, (nx - 1, ny))
    water._v[:, 1:-1] = rng.normal(0, 50, (nx, ny - 1))
    before = np.abs(water._divergence()).max()
    water._project_closed()
    assert np.abs(water._divergence()).max() <= 1e-10 * before
    assert not water._u[0].any() and not water._u[-1].any()
    assert not water._v[:, 0].any() and not water._v[:, -1].any()


def test_closed_a_step_leaves_the_flow_nearly_divergence_free():
    rng = np.random.default_rng(13)
    water = agents.Fluid((128, 80), WORLD, edge="closed", vorticity=0.0)
    water.stir(rng.uniform(0, WORLD, (400, 2)), rng.normal(0, 60, (400, 2)))
    wakes = water._wakes.copy()
    u = np.zeros((129, 80))
    u[1:-1] = 0.5 * (wakes[:-1, :, 0] + wakes[1:, :, 0])
    v = np.zeros((128, 81))
    v[:, 1:-1] = 0.5 * (wakes[:, :-1, 1] + wakes[:, 1:, 1])
    before = (u[1:] - u[:-1]) / 10.0 + (v[:, 1:] - v[:, :-1]) / 10.0
    water.step(1 / 60)
    assert np.abs(before).max() > 1.0
    assert np.abs(water._divergence()).max() <= 1e-9 * np.abs(before).max()


@pytest.mark.parametrize("shape, extent", CLOSED_SHAPES)
def test_closed_a_step_on_any_shape_leaves_no_divergence(shape, extent):
    rng = np.random.default_rng(14)
    water = agents.Fluid(shape, extent, edge="closed")
    water.stir(rng.uniform(0, extent, (100, 2)), rng.normal(0, 60, (100, 2)))
    for _ in range(3):
        water.step(1 / 60)
    assert np.abs(water._divergence()).max() < 1e-9 * 60 / min(water.cell)


def test_closed_a_box_vortex_keeps_its_energy_for_two_seconds():
    water = closed_taylor_green(vorticity=0.0, wake_decay=0.0)
    water.step(1 / 60)
    start = energy(water)
    for _ in range(119):
        water.step(1 / 60)
    assert 0.9 <= energy(water) / start <= 1.0
    assert not water._u[0].any() and abs(water._divergence()).max() < 1e-9 * 200 / 10


def test_closed_viscosity_is_implicit_and_free_slip_at_the_walls():
    from kiln.agents import _fluid

    nx, ny, rx, ry = 16, 12, 3.0, 50.0  # r = nu * dt / h**2, far past explicit stability
    i = np.arange(nx + 1)[:, None]
    j = np.arange(ny)[None, :]
    mode = np.sin(np.pi * 2 * i / nx) * np.cos(np.pi * 3 * (j + 0.5) / ny)  # 0 on the walls
    mode[0] = mode[-1] = 0.0
    u = mode.copy()
    _fluid.diffuse(u, rx, ry, True)
    factor = (
        1
        / (1 + rx * (2 - 2 * math.cos(np.pi * 2 / nx)))
        / (1 + ry * (2 - 2 * math.cos(np.pi * 3 / ny)))
    )
    np.testing.assert_allclose(u, mode * factor, atol=1e-12)
    assert not u[0].any() and not u[-1].any()  # the walls stay still
    v = mode.T.copy()  # the same for the y faces, along y
    _fluid.diffuse(v, ry, rx, False)
    np.testing.assert_allclose(v, mode.T * factor, atol=1e-12)
    flat = np.full((nx + 1, ny), 1.0)
    flat[0] = flat[-1] = 0.0
    keep = flat.copy()
    _fluid.diffuse(keep, 0.0, 50.0, True)  # a flow along a wall with none across it:
    np.testing.assert_allclose(keep, flat, atol=1e-12)  # free-slip makes no boundary layer


def test_closed_water_slips_along_a_wall_with_no_boundary_layer():
    water = agents.Fluid((64, 40), WORLD, edge="closed", vorticity=0.0, wake_decay=0.0)
    pos = centres(water)
    # A jet along the top wall (y = 0), from the wall to the middle of the box.
    water.stir(pos, np.stack([40.0 * (pos[:, 1] < 400.0), np.zeros(len(pos))], axis=1))
    for _ in range(60):
        water.step(1 / 60)
    speed = water._wakes[..., 0]
    assert speed[32, 0] > 0.8 * speed[32, 5]  # the row at the wall keeps its speed
    assert abs(water._divergence()).max() < 1e-8


def test_closed_a_wall_hugging_current_carries_a_vortex_along_the_walls():
    water = agents.Fluid((64, 40), WORLD, edge="closed")
    water.current(speed=20.0)
    water.stir(np.array([[640.0, 400.0]]), (300.0, 0.0))
    for _ in range(180):
        water.step(1 / 60)
    assert np.abs(water._divergence()).max() < 1e-8
    assert not water._u[0].any() and not water._v[:, -1].any()


def test_closed_follow_and_a_carried_field_read_a_closed_fluid_and_stay_inside():
    water = agents.Fluid((32, 20), WORLD, edge="closed", vorticity=0.0, wake_decay=0.0)
    water.stir(centres(water), (30.0, 0.0))  # all pushed at the right wall
    ink = agents.Field((64, 40), WORLD, edge="closed")
    ink.deposit(np.array([[1100.0, 400.0]]), 1.0)
    for _ in range(240):
        water.step(1 / 60)
        ink.step(1 / 60, flow=water)
    assert ink.values.sum() == pytest.approx(1.0, rel=0.05)
    pop = agents.Population(1, pos=np.array([[640.0, 400.0]]))
    assert np.isfinite(agents.follow(pop, water, 10.0)).all()


def test_closed_the_same_inputs_give_the_same_water():
    def run():
        rng = np.random.default_rng(15)
        water = agents.Fluid((48, 30), WORLD, edge="closed")
        water.current()
        for _ in range(40):
            water.drag(rng.uniform(0, WORLD, (60, 2)), rng.normal(0, 80, (60, 2)), 1 / 60)
            water.step(1 / 60)
        return water.sample(centres(water))

    a, b = run(), run()
    np.testing.assert_array_equal(a, b)


def test_closed_a_bad_flow_is_refused_like_a_wrapping_one():
    water = agents.Fluid((8, 8), WORLD, edge="closed")
    water.vectors[0, 0] = (math.nan, 0.0)
    with pytest.raises(ValueError, match="finite everywhere"):
        water.step(0.1)


@pytest.mark.parametrize("edge", ["wrap", "closed"])
def test_wrap_advecting_on_all_cores_gives_the_serial_values(edge, monkeypatch):
    from kiln.agents import _fluid

    def run():
        rng = np.random.default_rng(16)
        water = agents.Fluid((96, 96), (960.0, 960.0), edge=edge)  # past 80 x 80: parallel
        water.current()
        for _ in range(10):
            water.drag(rng.uniform(0, 960, (50, 2)), rng.normal(0, 80, (50, 2)), 1 / 60)
            water.step(1 / 60)
        return water.sample(centres(water))

    parallel = run()
    monkeypatch.setattr(_fluid, "advect_parallel", _fluid.advect)
    np.testing.assert_array_equal(run(), parallel)


STEP_BESIDE_AN_AGENT = """
import sys, threading, time
import numpy as np
from kiln import agents
from kiln.agents import agent
agent._CORES_FROM = 1  # all cores whatever the step costs on this machine
if len(sys.argv) > 1:  # the control: this module's kernels without the lock
    import contextlib
    from kiln.agents import _cores
    _cores._ALL_CORES = contextlib.nullcontext()

class Swimmer(agents.Agent):
    def step(self, dt: float):
        self.vel *= 0.99
        self.pos += self.vel * dt

flow = agents.FlowField((128, 128), (1280.0, 1280.0))  # wrapping: all cores for the current
flow.current()
water = agents.Fluid((128, 128), (1280.0, 1280.0))     # advection on all cores too
pop = Swimmer.population(8000, pos=np.random.default_rng(0).uniform(0, 1280, (8000, 2)))
Swimmer.run(pop, 1 / 60)
stop = False

def worker():
    while not stop:
        flow.step(1 / 60)
        water.step(1 / 60)

thread = threading.Thread(target=worker)
thread.start()
start = time.time()
while time.time() - start < 2.0:
    Swimmer.run(pop, 1 / 60)  # all cores
stop = True
thread.join()
print("survived")
"""


@pytest.mark.gpu_timing
@pytest.mark.slow
def test_wrap_a_worker_thread_steps_water_beside_an_agent_class_on_all_cores(tmp_path):
    import subprocess
    import sys

    script = tmp_path / "step_beside_an_agent.py"
    script.write_text(STEP_BESIDE_AN_AGENT)  # a class is rewritten from its file
    done = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=120, check=False
    )
    # numba's workqueue layer aborts the process (-6) if two threads launch kernels at once.
    assert done.returncode == 0, done.stderr[-600:]
    assert "survived" in done.stdout


STEP_INSIDE_AN_AGENT = """
import numba
import numpy as np
from kiln import agents

@numba.njit(parallel=True)
def helper(x):
    s = 0.0
    for i in numba.prange(4):
        s += x
    return s

class Stepper(agents.Agent, debug=True):
    def step(self, water, dt: float):
        self.vel *= helper(1.0) * 0.0 + 1.0  # a parallel helper: run holds the lock
        water.step(dt)  # and the Fluid takes it again, on the same thread

water = agents.Fluid((96, 96), (960.0, 960.0))  # advection on all cores
pop = Stepper.population(2, pos=np.zeros((2, 2)))
Stepper.run(pop, water, 1 / 60)
print("stepped")
"""


@pytest.mark.gpu_timing
@pytest.mark.slow
def test_wrap_a_debug_step_steps_a_large_fluid_without_deadlock(tmp_path):
    import subprocess
    import sys

    script = tmp_path / "step_inside_an_agent.py"
    script.write_text(STEP_INSIDE_AN_AGENT)  # a class is rewritten from its file
    # With a non-reentrant lock this hangs forever: run holds it while the step runs.
    done = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode == 0, done.stderr[-600:]
    assert "stepped" in done.stdout


@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.perf
@pytest.mark.slow
def test_draw_dye_and_curl_every_frame_within_a_frame():
    """A closed Fluid with 200 agents dragging it, its dye (a colour Field it carries) and
    its curl (a colour Field filled from ``curl``) both drawn every frame, at 60 fps: the
    p95 of a frame's own work (the steps, the fill and the draws) stays under a frame."""

    class Tank(kiln.App):
        def setup(self):
            self.rng = np.random.default_rng(17)
            self.water = agents.Fluid((128, 80), WORLD, edge="closed")
            self.water.current()
            self.ink = agents.Field((256, 160), WORLD, channels=3, decay=0.17, edge="closed")
            self.swirl = agents.Field((128, 80), WORLD, channels=3, edge="closed")
            self.centres = centres(self.swirl)
            self.pos = self.rng.uniform(0, WORLD, (200, 2))
            self.vel = self.rng.normal(0, 60, (200, 2))
            self.work = []

        def draw(self):
            start = time.perf_counter()
            self.pos = (self.pos + self.vel / 60) % WORLD
            self.water.drag(self.pos, self.vel, 1 / 60)
            self.water.step(1 / 60)
            self.ink.deposit(self.pos, 0.05)
            self.ink.step(1 / 60, flow=self.water)
            curl = self.water.curl(self.centres).reshape(self.swirl.shape)
            self.swirl.values[..., 0] = np.maximum(curl, 0.0)
            self.swirl.values[..., 2] = np.maximum(-curl, 0.0)
            kiln.background(0)
            self.swirl.draw(scale=5.0)
            self.ink.draw(scale=0.6)
            self.work.append(time.perf_counter() - start)

    scene = Tank()
    render_frames(scene, frames=300, size=(1280, 800), fps=60)
    work = np.array(scene.work[60:]) * 1e3  # past the compile and the first uploads
    print(
        f"\nfluid frame work median {np.median(work):.2f} ms, p95 {np.percentile(work, 95):.2f} ms,"
        f" load {os.getloadavg()[0]:.1f}"
    )
    assert np.percentile(work, 95) <= 1000 / 60
