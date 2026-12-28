"""The ripple pool example: the wave simulation, the water's look and the camera as its source."""

import functools
import os
import sys
import time

import numpy as np
import pytest
from conftest import LIVE_CAMERA, load_example
from test_motion import FakeCamera, sweep

import kiln
from kiln import video as video_module
from kiln.testing import MouseMove, MousePress, render_frames

pool = load_example("33_ripple_pool.py")

gpu = pytest.mark.gpu  # tests that open a window; CI runners have no GL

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


def run(script, **sim):
    app = Probe(script, **sim)
    render_frames(app, frames=1)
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


SMALL = dict(width=96, height=64)  # a pool of a fifth the size, for what needs no ring of full size


@gpu
def test_a_wave_faster_than_the_limit_stays_stable():
    def script(app):
        splash(app.sim, at=(48, 32))
        for _ in range(200):
            app.sim.step()
        app.seen = app.sim.read()

    app = run(script, speed=1e9, **SMALL)  # asked for far too fast
    assert app.sim.k == pool.K_MAX
    assert np.isfinite(app.seen).all() and np.abs(app.seen).max() < 1.0


@gpu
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


@gpu
def test_energy_falls_with_damping_and_is_kept_without():
    steps = 200  # the ring has met the walls and come back

    def script(app):
        free = pool.WaveSim(damping=0.0, **SMALL)
        for sim in (app.sim, free):
            splash(sim, at=(48, 32))
        for _ in range(steps):
            app.sim.step()
            free.step()
            app.seen.append((energy(app.sim.read(), app.sim.k), energy(free.read(), free.k)))

    damped, free = np.array(run(script, **SMALL).seen).T
    assert damped[0] > 0
    assert (np.diff(damped) <= 1e-6 * damped[:-1]).all()  # monotonically
    assert damped[-1] / damped[0] == pytest.approx(np.exp(-pool.DAMPING * steps), rel=0.1)
    assert free.max() / free.min() < 1.001


@gpu
def test_the_same_clicks_give_identical_pixels(pinned_clock):
    def go():
        events = [
            (2, MouseMove(300, 200)),
            (3, MousePress(x=400, y=300)),
            (10, MouseMove(500, 400)),
        ]
        return render_frames(pool.RipplePool(), frames=14, size=(640, 400), events=events)

    first, second = go(), go()
    assert first.std() > 0  # the ripples are there
    assert (first == second).all()


@pytest.mark.slow
@gpu
def test_the_example_runs_as_a_script_and_says_why_it_has_no_camera():
    """A real process, as ``uv run python examples/33_ripple_pool.py`` runs it, with no av.

    Its own time (the process starting) is the point, so it is marked slow.
    """
    import subprocess

    from conftest import EXAMPLES

    code = (
        "import os, runpy, sys\n"
        "sys.modules['av'] = None  # as if the video extra were not installed\n"
        "sys.path.insert(0, os.path.dirname(sys.argv[1]))  # as running the file does\n"
        "sys.argv = [sys.argv[1], '--frames', '3']\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(EXAMPLES / "33_ripple_pool.py")],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "KILN_BACKGROUND": "1"},
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("the mouse stirs the water") == 1


class Floor(kiln.App):
    """The floor photograph drawn plainly, to compare the flat water with."""

    def setup(self):
        self.floor = kiln.Image(pool.FLOOR)

    def draw(self):
        self.floor.draw(0, 0, kiln.window.width, kiln.window.height)


def look(app=None, events=(), frames=3):
    with kiln.testing.pinned_clock(60):
        return render_frames(
            app or pool.RipplePool(), frames=frames, size=(pool.W, pool.H), events=events
        ).astype(int)


flat_water = functools.cache(look)  # every test that compares with flat water renders it once


@gpu
def test_flat_water_is_the_floor_and_a_ripple_bends_it_and_throws_caustics():
    flat = flat_water()
    floor = render_frames(Floor(), size=(pool.W, pool.H)).astype(int)
    assert np.abs(flat - floor).max() <= 1
    rippled = look(events=[(0, MousePress(x=640, y=400))], frames=40)
    moved = np.abs(rippled - flat).max(axis=2)
    assert moved.max() > 40  # the tiles' edges are bent
    assert (rippled - flat).max() > 25  # and some pixels are brighter than the floor
    assert moved[:60, :60].max() <= 1  # the ring has not reached the far corner


@pytest.mark.perf
@gpu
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


# --- the camera as the source -------------------------------------------------------------


class Watcher(pool.RipplePool):
    """The pool, keeping the mask's peak each frame and the water's height at chosen frames."""

    def __init__(self, camera, keep=()):
        super().__init__(camera)
        self.keep, self.forces, self.heights = set(keep), [], {}

    def update(self):
        super().update()
        if self.motion is not None:
            self.forces.append(np.abs(self.motion.mask).max())

    def draw(self):
        super().draw()
        if kiln.clock.frame in self.keep:
            self.heights[kiln.clock.frame] = self.sim.read()[..., 0]


def slope(height):
    gy, gx = np.gradient(height)
    return np.hypot(gx, gy)


def sweeping_pool(frames, keep=()):
    """The pool watching the blob of ``sweep`` for ``frames`` frames; ``keep`` frames' heights."""
    app = Watcher(FakeCamera(sweep), keep=keep)
    with kiln.testing.pinned_clock(60):
        render_frames(app, frames=frames, size=(640, 400))
    return app


@gpu
def test_camera_motion_makes_a_wake_along_the_path_mirrored_and_adds_no_water():
    app = sweeping_pool(60, keep=(30, 59))
    rows = slice(210, 270)  # 30 cells either side of the path (y = 0.75 of 320 cells)
    # Half way, the blob is in the left half of the camera's picture: the ripples are on the right.
    half = slope(app.heights[30])[rows].sum(axis=0)
    assert (half * np.arange(len(half))).sum() / half.sum() > 256
    last = app.heights[59]  # as the blob arrives at the end of its path
    near, far = slope(last)[rows].mean(), slope(last)[:60].mean()  # the top is 180 cells away
    assert near > 1e-3 and far < near / 20
    assert abs(last.mean()) < 1e-3 * np.abs(last).max()  # the force adds no water


@gpu
def test_camera_wake_throws_caustics_brighter_than_the_floor():
    wake = look(pool.RipplePool(FakeCamera(sweep)), frames=60)
    assert (wake - flat_water()).max() > 40  # lines of light where the surface acts as a lens


@gpu
def test_camera_without_one_the_mouse_stirs_the_water(monkeypatch, capsys):
    def lookup():
        raise AssertionError("the real device lookup was called")  # KILN_CAMERA=none: never

    monkeypatch.setattr(video_module, "_av", lookup)
    app = pool.RipplePool()
    render_frames(app, frames=3, size=(640, 400))
    assert app.camera is None
    assert capsys.readouterr().err.count("the mouse stirs the water") == 1


@gpu
def test_camera_without_the_video_extra_the_mouse_stirs_the_water(monkeypatch, capsys):
    def missing():
        raise ImportError('the "video" extra is not installed')

    monkeypatch.setattr(video_module, "_camera_names", missing)  # as _av() would
    app = pool.RipplePool()
    render_frames(app, frames=3, size=(640, 400))
    assert app.camera is None
    assert "video" in capsys.readouterr().err


@gpu
def test_camera_when_it_fails_mid_run_the_mouse_takes_over(capsys):
    class Failing(FakeCamera):
        def _sync(self):
            if kiln._state.frame_num > 5:
                raise RuntimeError("camera 'Fake' stopped sending frames (unplugged?)")

    app = pool.RipplePool(Failing())
    render_frames(app, frames=10, size=(640, 400))
    assert app.camera is None
    assert capsys.readouterr().err.count("the mouse stirs the water") == 1


@gpu
def test_camera_that_sends_only_black_gives_way_to_the_mouse(monkeypatch, capsys):
    monkeypatch.setattr(video_module, "_BLACK_FRAMES", 5)  # Webcam.blind after 5 pictures
    app = pool.RipplePool(FakeCamera(lamp=lambda t: -90.0))  # the wall as black as a shutter
    with kiln.testing.pinned_clock(60):
        render_frames(app, frames=16, size=(640, 400))
    assert app.camera is None
    said = capsys.readouterr().err
    assert said.count("the mouse stirs the water") == 1
    assert "black" in said


class FakeDevice:
    """What ``kiln.Webcam`` opens in place of a camera: 30 pictures a second, a blob moving."""

    name = "Fake Camera"

    def __init__(self):
        self.camera, self.n, self.last = FakeCamera(sweep), 0, 0.0

    def read(self):
        if time.monotonic() - self.last < 1 / 30:
            return None
        self.last, self.n = time.monotonic(), self.n + 1
        return self.camera._picture(self.n / 30)

    def close(self):
        pass


@pytest.mark.gpu_timing
@gpu
def test_camera_through_kiln_webcam_a_fake_device_stirs_the_water(monkeypatch):
    pytest.importorskip("av")
    monkeypatch.setattr(video_module, "_camera_names", lambda: ["Fake Camera"])
    monkeypatch.setattr(video_module, "_open_camera", lambda device, size, fps: FakeDevice())
    app = Watcher(None, keep=(35,))  # no camera given: the pool opens the first one, the fake
    render_frames(app, frames=36, size=(640, 400), fps=60)  # real time: the device is a thread
    assert isinstance(app.camera, kiln.Webcam)
    assert max(app.forces) > 0
    assert np.abs(app.heights[35]).max() > 0


# --- the real camera ----------------------------------------------------------------------

LIVE_SECONDS = 12.0  # how long the scene runs once the camera's first frame is in
LIVE_WARMUP = 15  # frames left out of the numbers: shaders, textures and the camera warming up
LIVE_DEVICE = LIVE_CAMERA  # env KILN_CAMERA_DEVICE, default "EMEET PIXY"


@pytest.mark.camera
@gpu
def test_the_pool_on_the_real_camera_keeps_up_and_answers_within_a_few_frames(monkeypatch):
    """The real scene on the real camera for ten-odd seconds; nobody has to move.

    Needs the device (env KILN_CAMERA_DEVICE names it, default "EMEET PIXY"), macOS camera
    permission and ``KILN_BACKGROUND=1`` (the suite sets it). Run it with ``-s`` to see the
    numbers it prints; they go into the plan's log:
    ``uv run pytest tests/test_ripple_pool.py -q -s -m camera``.

    The latency measured is the pipeline's part of motion-to-ripple: from the moment the
    camera's worker has a frame ready (the array, stamped on the worker thread) to the end
    of the frame in which the scene has put that frame's force into the water and run a
    simulation step with it. The sensor, the USB link and the display after it are not in it.
    """
    pytest.importorskip("av")
    monkeypatch.delenv("KILN_CAMERA", raising=False)  # conftest's "none" hides every camera
    names = kiln.Webcam.list_devices()
    if not any(LIVE_DEVICE.lower() in name.lower() for name in names):
        pytest.skip(f"no camera named {LIVE_DEVICE!r}: {names}")

    arrived_at: dict[int, float] = {}  # the camera worker's frame count -> when it was ready
    real_open = video_module._open_camera

    class Stamped:
        """The camera the worker reads, noting when each of its frames comes out."""

        def __init__(self, source):
            self.source, self.count = source, 0
            self.name = source.name

        def read(self):
            frame = self.source.read()
            if frame is not None:
                self.count += 1
                arrived_at[self.count] = time.perf_counter()
            return frame

        def close(self):
            self.source.close()

    monkeypatch.setattr(video_module, "_open_camera", lambda *a: Stamped(real_open(*a)))

    class Live(pool.RipplePool):
        def setup(self):
            super().setup()
            self.pending: list[float] = []  # frames whose force is in, not yet stepped
            self.latency: list[float] = []  # seconds, frame ready to its force in a step
            self.arrivals: list[float] = []
            self.work: list[float] = []  # milliseconds of update + draw per frame
            self.wall: list[float] = []  # milliseconds between frames
            self.stepped = 0
            self.started = self.first_at = self.frame_start = 0.0
            step = self.sim.step

            def counted(*args):
                self.stepped += 1
                step(*args)

            self.sim.step = counted

        def open_camera(self):
            return kiln.Webcam(LIVE_DEVICE)

        def watch(self):
            camera = self.camera
            fresh = camera.new_frame  # picks the newest frame, as watch will see it
            slot = camera._capture.slot if fresh else None
            super().watch()
            if slot is not None and self.motion is not None and self.motion.new_frame:
                self.pending.append(arrived_at[slot[0]])
                self.arrivals.append(time.perf_counter())

        def update(self):
            self.frame_start = time.perf_counter()
            self.stepped = 0
            super().update()
            if not self.first_at and self.arrivals:
                self.first_at = time.perf_counter()
            if self.first_at and time.perf_counter() - self.first_at > LIVE_SECONDS:
                kiln.exit()

        def draw(self):
            super().draw()
            now = time.perf_counter()
            if self.stepped and self.pending:
                self.latency.extend(now - t for t in self.pending)
                self.pending.clear()
            if self.first_at:
                self.work.append((now - self.frame_start) * 1000)
                self.wall.append(kiln.clock.dt * 1000)

    app = Live()
    kiln.run(app, pool.W, pool.H, title="ripple pool camera test")

    assert isinstance(app.camera, kiln.Webcam), "the pool gave up on the camera"
    assert len(app.arrivals) > LIVE_WARMUP + 30, "the camera delivered almost nothing"
    span = app.arrivals[-1] - app.arrivals[0]
    fps = (len(app.arrivals) - 1) / span
    work = np.array(app.work[LIVE_WARMUP:])
    wall = np.array(app.wall[LIVE_WARMUP:])
    late = np.array(app.latency[LIVE_WARMUP:]) * 1000
    frame_ms = 1000 / 60
    print(
        f"\nripple pool on {LIVE_DEVICE!r}"
        f"\n  camera frames reaching the water: {len(app.arrivals)} in {span:.1f} s = {fps:.1f} fps"
        f"\n  scene work per frame: median {np.median(work):.2f} ms,"
        f" p95 {np.percentile(work, 95):.2f} ms, max {work.max():.2f} ms ({len(work)} frames)"
        f"\n  wall time per frame: median {np.median(wall):.2f} ms,"
        f" p95 {np.percentile(wall, 95):.2f} ms"
        f"\n  camera frame ready to its force in the water (pipeline, not sensor or display):"
        f" median {np.median(late):.1f} ms, p95 {np.percentile(late, 95):.1f} ms,"
        f" max {late.max():.1f} ms ({len(late)} frames)"
    )
    assert fps >= 25, f"{fps:.1f} camera frames a second reached the water"
    assert np.median(work) <= 1000 / 60, f"median scene work {np.median(work):.2f} ms"
    # A frame waits for the next update (up to one frame), its mask and upload run in that
    # update (under one), and the steps follow in the same frame: about 1.5 frames. Three
    # frames at 60 fps leaves room for the median; a frame that meets one hitch (a garbage
    # collection, the camera's thread holding the GIL) may take two more.
    assert np.median(late) < 3 * frame_ms, f"median latency {np.median(late):.1f} ms"
    assert late.max() < 6 * frame_ms, f"worst latency {late.max():.1f} ms"
