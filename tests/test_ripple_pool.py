"""The ripple pool example: the wave simulation, the water's look and the camera as its source."""

import os
import time

import numpy as np
import pytest
from conftest import load_example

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


@gpu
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


@gpu
def test_without_damping_the_energy_is_kept():
    def script(app):
        app.sim.damping = 0.0
        splash(app.sim)
        for _ in range(600):
            app.sim.step()
            app.seen.append(energy(app.sim.read(), app.sim.k))

    e = np.array(run(script).seen)
    assert e.max() / e.min() < 1.001


@gpu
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


NO_CAMERA = """
import os, runpy, sys
from kiln import video
video._camera_names = lambda: []  # the system lists no camera
sys.path.insert(0, os.path.dirname(sys.argv[1]))  # as running the file does
sys.argv = [sys.argv[1], "--frames", "120"]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


@gpu
def test_the_example_runs_headless_without_a_camera():
    import os
    import subprocess
    import sys

    from conftest import EXAMPLES

    example = str(EXAMPLES / "33_ripple_pool.py")
    result = subprocess.run(
        [sys.executable, "-c", NO_CAMERA, example],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "KILN_BACKGROUND": "1"},
    )
    assert result.returncode == 0, result.stderr
    assert "the mouse stirs the water" in result.stderr


class Floor(kiln.App):
    """The floor photograph drawn plainly, to compare the flat water with."""

    def setup(self):
        self.floor = kiln.Image(pool.FLOOR)

    def draw(self):
        self.floor.draw(0, 0, kiln.window.width, kiln.window.height)


def look(events=(), frames=3):
    with kiln.testing.pinned_clock(60):
        return render_frames(pool.RipplePool(), frames=frames, size=(pool.W, pool.H), events=events)


@gpu
def test_flat_water_shows_the_floor_unchanged():
    flat = look().astype(int)
    floor = render_frames(Floor(), size=(pool.W, pool.H)).astype(int)
    assert np.abs(flat - floor).max() <= 1


@gpu
def test_a_ripple_displaces_the_floor_and_throws_caustics():
    flat = look().astype(int)
    rippled = look([(0, MousePress(x=640, y=400))], frames=40).astype(int)
    moved = np.abs(rippled - flat).max(axis=2)
    assert moved.max() > 40  # the tiles' edges are bent
    assert (rippled - flat).max() > 25  # and some pixels are brighter than the floor
    # The ring is round: far corners, which it has not reached, are the floor still.
    assert moved[:60, :60].max() <= 1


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

CAM = (640, 360)  # the fake camera's picture


class FakeCamera:
    """A camera that sees a bright blob on a grey wall: what ``kiln.Webcam`` offers the pool.

    ``path(t)`` gives the blob's centre in the camera's picture as fractions of its size at
    time t, or None for no blob. ``lamp(t)`` adds to the whole picture's brightness. A
    picture arrives every other clock frame (30 a second at a pinned 60 fps), with a little
    sensor noise, as a real camera has.
    """

    def __init__(self, path=lambda t: None, lamp=lambda t: 0):
        self.path, self.lamp = path, lamp
        self.rng = np.random.default_rng(3)
        self.yy, self.xx = np.mgrid[0 : CAM[1], 0 : CAM[0]]
        self.frame = -1
        self.rgba = np.zeros((CAM[1], CAM[0], 4), np.uint8)

    def _picture(self, t):
        grey = np.full((CAM[1], CAM[0]), 90.0) + self.lamp(t)
        at = self.path(t)
        if at is not None:
            x, y = at[0] * CAM[0], at[1] * CAM[1]
            grey[(self.xx - x) ** 2 + (self.yy - y) ** 2 < 28**2] = 220.0
        grey += self.rng.integers(-2, 3, grey.shape)
        rgba = np.repeat(np.clip(grey, 0, 255).astype(np.uint8)[..., None], 4, axis=2)
        rgba[..., 3] = 255
        rgba.flags.writeable = False
        return rgba

    def _sync(self):
        n = kiln._state.frame_num
        if n != self.frame and n % 2 == 0:
            self.rgba = self._picture(n / 60)
            self.fresh = n
        self.frame = n

    @property
    def new_frame(self):
        self._sync()
        return getattr(self, "fresh", -1) == self.frame

    @property
    def pixels(self):
        self._sync()
        return self.rgba


class Watcher(pool.RipplePool):
    """The pool, keeping the force it was given and the water's slope each frame."""

    def __init__(self, camera):
        super().__init__(camera)
        self.forces, self.slopes = [], []

    def update(self):
        super().update()
        self.forces.append(np.abs(self.motion.mask).max())

    def draw(self):
        super().draw()
        h = self.sim.read()[..., 0]
        gy, gx = np.gradient(h)
        self.slopes.append(np.hypot(gx, gy))


def watch(camera, seconds, size=(640, 400)):
    app = Watcher(camera)
    with kiln.testing.pinned_clock(60):
        render_frames(app, frames=round(seconds * 60), size=size)
    return app


def sweep(t):  # across the picture, left to right, in one second, three quarters of the way down
    return (0.15 + 0.7 * min(t, 1.0), 0.75)


@gpu
def test_camera_motion_leaves_a_wake_along_its_path_and_nowhere_else():
    app = watch(FakeCamera(sweep), 1.0)
    slope = app.slopes[-1]  # the pool's slope as the blob arrives at the end of its path
    rows = slice(210, 270)  # 30 cells either side of the path (y = 0.75 of 320 cells)
    near, far = slope[rows].mean(), slope[:60].mean()  # the top of the pool is 180 cells away
    assert near > 1e-3
    assert far < near / 20


@gpu
def test_camera_picture_is_mirrored_like_a_selfie():
    app = watch(FakeCamera(sweep), 0.5)  # the blob is in the left half of the camera's picture
    slope = app.slopes[-1][210:270].sum(axis=0)
    cells = np.arange(len(slope))
    assert (slope * cells).sum() / slope.sum() > 256  # and the ripples in the right half


@gpu
def test_camera_a_still_blob_makes_no_new_waves_after_half_a_second():
    energies = []
    app = Watcher(FakeCamera(sweep))  # moves for a second (60 frames), then stands still
    with kiln.testing.pinned_clock(60):
        render_frames(
            app,
            frames=240,
            size=(640, 400),
            on_frame=lambda _: energies.append(energy(app.sim.read(), app.sim.k)),
        )
    forces = np.array(app.forces)
    assert forces[60:90].max() > 0  # it moved the water while it moved
    assert forces[90 + 3 :].max() == 0.0  # and 0.5 s after it stopped, the force is gone
    after = np.array(energies[90 + 3 :])  # no new waves: the water's energy only falls
    assert (np.diff(after) <= 1e-6 * after[:-1]).all()
    assert after[-1] < after[0]


@gpu
def test_camera_a_brightness_jump_is_ignored():
    def lamp(t):  # the lamp goes on at 0.5 s and stays on
        return 70.0 if t >= 0.5 else 0.0

    app = watch(FakeCamera(lamp=lamp), 1.5)
    assert max(app.forces) == 0.0
    assert app.slopes[-1].max() == 0.0  # the water never moved


@gpu
def test_camera_without_one_the_mouse_stirs_the_water(capsys):
    app = pool.RipplePool()  # no_real_camera: the system lists none
    tallest = []
    with kiln.testing.pinned_clock(60):
        render_frames(
            app,
            frames=30,
            size=(640, 400),
            events=[(1, MouseMove(100, 100)), (2, MousePress(x=300, y=200))],
            on_frame=lambda _: tallest.append(np.abs(app.sim.read()[..., 0]).max()),
        )
    assert app.camera is None
    said = capsys.readouterr().err
    assert said.count("the mouse stirs the water") == 1  # once, not every frame
    assert tallest[0] == 0 and tallest[-1] > 0.01  # the click made waves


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
        @property
        def new_frame(self):
            if kiln._state.frame_num > 5:
                raise RuntimeError("camera 'Fake' stopped sending frames (unplugged?)")
            return False

    app = pool.RipplePool(Failing())
    render_frames(app, frames=10, size=(640, 400))
    assert app.camera is None
    assert capsys.readouterr().err.count("the mouse stirs the water") == 1


def test_camera_motion_mask_ignores_a_lamp_and_a_still_scene():
    still = FakeCamera(lambda t: (0.5, 0.5))
    motion = pool.Motion()
    for n in range(0, 60, 2):
        mask = motion.update(still._picture(n / 60), n / 60)
    assert mask.max() == 0.0  # noise alone is below the threshold
    lamp = FakeCamera(lamp=lambda t: 70.0 if t >= 0.5 else 0.0)
    motion = pool.Motion()
    for n in range(0, 60, 2):
        mask = motion.update(lamp._picture(n / 60), n / 60)
    assert mask.max() == 0.0


@pytest.mark.perf
def test_camera_motion_mask_takes_under_a_millisecond():
    frame = np.random.default_rng(1).integers(0, 255, (720, 1280, 4), dtype=np.uint8)
    other = np.random.default_rng(2).integers(0, 255, (720, 1280, 4), dtype=np.uint8)
    motion = pool.Motion()
    took = []
    for n in range(300):
        start = time.perf_counter()
        motion.update(frame if n % 2 else other, n / 30)
        took.append((time.perf_counter() - start) * 1000)
    median = float(np.median(took[10:]))
    print(f"motion mask from a 1280 x 720 frame: median {median:.3f} ms")
    assert median < 1.0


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


@gpu
def test_camera_through_kiln_webcam_a_fake_device_stirs_the_water(monkeypatch):
    pytest.importorskip("av")
    monkeypatch.setattr(video_module, "_camera_names", lambda: ["Fake Camera"])
    monkeypatch.setattr(video_module, "_open_camera", lambda device, size, fps: FakeDevice())
    app = Watcher(None)  # no camera given: the pool opens the first one, the fake
    render_frames(app, frames=90, size=(640, 400), fps=60)
    assert isinstance(app.camera, kiln.Webcam)
    assert max(app.forces) > 0
    assert app.slopes[-1].max() > 0


@gpu
def test_the_pool_under_the_tests_never_looks_for_a_real_camera(monkeypatch):
    """conftest sets KILN_CAMERA=none: the system's device lookup is never reached."""
    import os

    assert os.environ.get("KILN_CAMERA") == "none"

    def lookup():
        raise AssertionError("the real device lookup was called")

    monkeypatch.setattr(video_module, "_av", lookup)
    app = pool.RipplePool()
    render_frames(app, frames=3, size=(640, 400))
    assert app.camera is None
    assert video_module._camera_names() == []


@gpu
def test_camera_wake_throws_caustics_brighter_than_the_floor():
    with kiln.testing.pinned_clock(60):
        wake = render_frames(
            pool.RipplePool(FakeCamera(sweep)), frames=60, size=(pool.W, pool.H)
        ).astype(int)
    flat = look().astype(int)
    assert (wake - flat).max() > 40  # lines of light where the surface acts as a lens


@gpu
def test_camera_the_mean_removed_force_adds_no_water():
    app = Watcher(FakeCamera(sweep))
    heights = []
    with kiln.testing.pinned_clock(60):
        render_frames(
            app,
            frames=60,
            size=(640, 400),
            on_frame=lambda _: heights.append(app.sim.read()[..., 0]),
        )
    height = heights[-1]
    assert np.abs(height).max() > 0.01  # the sweep did lift the water...
    assert abs(height.mean()) < 1e-3 * np.abs(height).max()  # ...and the volume is still zero


@gpu
def test_camera_that_sends_only_black_for_a_second_gives_way_to_the_mouse(capsys):
    black = FakeCamera(lamp=lambda t: -90.0)  # the wall as black as a closed shutter
    app = pool.RipplePool(black)
    with kiln.testing.pinned_clock(60):
        render_frames(app, frames=45, size=(640, 400))
        assert app.camera is black  # half a second in: it may still be warming up
        app = pool.RipplePool(black)
        render_frames(app, frames=100, size=(640, 400), events=[(90, MousePress(x=300, y=200))])
    assert app.camera is None
    said = capsys.readouterr().err
    assert said.count("the mouse stirs the water") == 1
    assert "black" in said


# --- the real camera ----------------------------------------------------------------------

LIVE_SECONDS = 12.0  # how long the scene runs once the camera's first frame is in
LIVE_WARMUP = 15  # frames left out of the numbers: shaders, textures and the camera warming up
LIVE_DEVICE = os.environ.get("KILN_CAMERA", "none")  # a name; "none" is the tests' switch
if LIVE_DEVICE == "none":
    LIVE_DEVICE = "EMEET PIXY"


@pytest.mark.camera
@gpu
def test_the_pool_on_the_real_camera_keeps_up_and_answers_within_a_few_frames(monkeypatch):
    """The real scene on the real camera for ten-odd seconds; nobody has to move.

    Needs the device (env KILN_CAMERA names it, default "EMEET PIXY"), macOS camera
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
            before = self.seen
            super().watch()
            if slot is not None and self.seen != before:  # its force went to the water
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
