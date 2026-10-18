"""The ripple pool example: the wave simulation, the water's look and the camera as its source."""

import time

import numpy as np
import pytest
from conftest import load_example

import kiln
from kiln.testing import MouseMove, MousePress, render_frames

pool = load_example("33_ripple_pool.py")

pytestmark = pytest.mark.gpu

CENTRE = (256.0, 160.0)


class Probe(kiln.App):
    """Runs the water by hand, a scripted number of steps per frame, and keeps what it saw."""

    def __init__(self, script, **sim):
        self.script, self.sim_args, self.seen = script, sim, []

    def setup(self):
        self.sim = pool.WaveSim(**self.sim_args)

    def update(self):
        self.script(self)

    def draw(self):
        kiln.background(0)


def run(script, frames=1):
    app = Probe(script)
    render_frames(app, frames=frames)
    return app


def splash(sim, at=CENTRE, height=1.0, radius=5.0):
    sim.step((*at, *at, height, radius, 1.0))


def radius_of_front(field, centre=CENTRE):
    """The radius of the ring's leading crest: the peak of the height averaged around it."""
    ys, xs = np.indices(field.shape)
    r = np.hypot(xs + 0.5 - centre[0], ys + 0.5 - centre[1])
    bins = np.rint(r).astype(int)
    mean = np.bincount(bins.ravel(), field.ravel()) / np.maximum(np.bincount(bins.ravel()), 1)
    inside = slice(15, 150)  # clear of the centre's tail and of the walls
    peak = int(np.argmax(mean[inside])) + 15
    a, b, c = mean[peak - 1 : peak + 2]  # a parabola through the peak for the fraction
    return peak + 0.5 * (a - c) / (a - 2 * b + c)


def energy(state, k):
    """The wave's discrete energy: the speed squared plus the slope, h times the step before."""
    h, hp = state[..., 0].astype(np.float64), state[..., 1].astype(np.float64)
    slope = ((h[:, 1:] - h[:, :-1]) * (hp[:, 1:] - hp[:, :-1])).sum()
    slope += ((h[1:] - h[:-1]) * (hp[1:] - hp[:-1])).sum()
    return 0.5 * ((h - hp) ** 2).sum() + 0.5 * k * k * slope


def test_wave_speed_is_clamped_for_stability():
    assert pool.wave_k(pool.SPEED, pool.RATE) == pytest.approx(pool.SPEED / pool.RATE)
    assert pool.wave_k(1e9, pool.RATE) == pool.K_MAX <= 0.7
    assert pool.wave_k(1e9, 1.0) == pool.K_MAX


def test_a_wave_faster_than_the_limit_stays_stable():
    def script(app):
        app.sim = pool.WaveSim(speed=1e9)  # asked for far too fast
        splash(app.sim)
        for _ in range(1000):
            app.sim.step()
        app.seen = app.sim.read()

    app = run(script)
    assert app.sim.k == pool.K_MAX
    assert np.isfinite(app.seen).all() and np.abs(app.seen).max() < 1.0


def test_a_click_makes_a_ring_that_grows_at_the_wave_speed():
    def script(app):
        splash(app.sim)
        for n in range(1, 241):
            app.sim.step()
            if n in (80, 240):
                app.seen.append((n, radius_of_front(app.sim.read()[..., 0])))

    app = run(script)
    (n0, r0), (n1, r1) = app.seen
    speed = (r1 - r0) / (n1 - n0) * pool.RATE  # cells per second
    assert speed == pytest.approx(pool.SPEED, rel=0.05)


def test_energy_falls_monotonically_with_damping():
    def script(app):
        splash(app.sim)
        for _ in range(600):
            app.sim.step()
            app.seen.append(energy(app.sim.read(), app.sim.k))

    app = run(script)
    e = np.array(app.seen)
    assert e[0] > 0
    assert (np.diff(e) <= 1e-6 * e[:-1]).all()
    assert e[-1] < 0.4 * e[0]  # it really decays: about exp(-damping * steps) = 0.3


def test_without_damping_the_energy_is_kept():
    def script(app):
        app.sim.damping = 0.0
        splash(app.sim)
        for _ in range(600):
            app.sim.step()
            app.seen.append(energy(app.sim.read(), app.sim.k))

    e = np.array(run(script).seen)
    assert e.max() / e.min() < 1.001


def test_the_same_clicks_give_identical_pixels(pinned_clock):
    def go():
        app = pool.RipplePool()
        events = [
            (2, MouseMove(300, 200)),
            (3, MousePress(x=400, y=300)),
            (20, MouseMove(700, 500)),
        ]
        return render_frames(app, frames=40, size=(640, 400), events=events)

    first, second = go(), go()
    assert first.std() > 0  # the ripples are there
    assert (first == second).all()


def test_the_example_runs_headless():
    import subprocess
    import sys

    from conftest import EXAMPLES

    result = subprocess.run(
        [sys.executable, str(EXAMPLES / "33_ripple_pool.py"), "--frames", "120"],
        capture_output=True,
        text=True,
        timeout=120,
        env={**__import__("os").environ, "KILN_BACKGROUND": "1"},
    )
    assert result.returncode == 0, result.stderr


class Floor(kiln.App):
    """The floor photograph drawn plainly, to compare the flat water with."""

    def setup(self):
        self.floor = kiln.Image(pool.FLOOR)

    def draw(self):
        self.floor.draw(0, 0, kiln.window.width, kiln.window.height)


def look(events=(), frames=3):
    with kiln.testing.pinned_clock(60):
        return render_frames(pool.RipplePool(), frames=frames, size=(pool.W, pool.H), events=events)


def test_flat_water_shows_the_floor_unchanged():
    flat = look().astype(int)
    floor = render_frames(Floor(), size=(pool.W, pool.H)).astype(int)
    assert np.abs(flat - floor).max() <= 1


def test_a_ripple_displaces_the_floor_and_throws_caustics():
    flat = look().astype(int)
    rippled = look([(0, MousePress(x=640, y=400))], frames=40).astype(int)
    moved = np.abs(rippled - flat).max(axis=2)
    assert moved.max() > 40  # the tiles' edges are bent
    assert (rippled - flat).max() > 25  # and some pixels are brighter than the floor
    # The ring is round: far corners, which it has not reached, are the floor still.
    assert moved[:60, :60].max() <= 1


def test_the_pool_runs_at_60_fps_at_1280_by_800():
    stamps = []

    class Timed(pool.RipplePool):
        def update(self):
            stamps.append(time.perf_counter())
            super().update()

    clicks = [(f, MousePress(x=200 + 9 * f, y=100 + 5 * f)) for f in range(0, 140, 20)]
    with kiln.testing.pinned_clock(60):  # four simulation steps a frame, as at 60 fps
        render_frames(Timed(), frames=140, size=(pool.W, pool.H), fps=0, events=clicks)
    done = time.perf_counter()  # the last frame's pixels have been read: the GPU has caught up
    frame = np.diff(stamps[20:]) * 1000  # milliseconds, after the first frames
    mean = (done - stamps[20]) * 1000 / (len(stamps) - 20)
    print(
        f"median {np.median(frame):.2f} ms, 95th {np.percentile(frame, 95):.2f} ms, mean {mean:.2f}"
    )
    assert np.median(frame) < 16.7
    assert mean < 16.7  # the GPU's work counts as well as the CPU's
