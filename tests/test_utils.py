"""kiln.utils: time, frame counters, frame-rate limiter, window functions, exit()."""

import time

import pytest

import kiln
from kiln.testing import KeyPress, render_frames


class Probe(kiln.App):
    def __init__(self, exit_at=None):
        self.frame_nums = []
        self.exited = False
        self.exit_at = exit_at
        self.info = {}

    def setup(self):
        self.frame_nums.append(("setup", kiln.clock.frame))
        self.info["size"] = (kiln.window.width, kiln.window.height, kiln.window.size)
        self.info["pixel_size"] = kiln.window.pixel_size

    def update(self):
        self.frame_nums.append(("update", kiln.clock.frame))
        if self.exit_at is not None and kiln.clock.frame == self.exit_at:
            kiln.exit()

    def draw(self):
        self.frame_nums.append(("draw", kiln.clock.frame))

    def exit(self):
        self.exited = True
        self.info["frames_at_exit"] = kiln.clock.frame


@pytest.mark.gpu
def test_frame_num_increments_per_frame():
    app = Probe()
    render_frames(app, frames=4)
    updates = [n for what, n in app.frame_nums if what == "update"]
    draws = [n for what, n in app.frame_nums if what == "draw"]
    assert updates == [0, 1, 2, 3]
    assert draws == [0, 1, 2, 3]
    assert app.frame_nums[0] == ("setup", 0)
    assert app.info["frames_at_exit"] == 4


@pytest.mark.gpu
def test_window_size_functions():
    app = Probe()
    render_frames(app, size=(120, 80))
    assert app.info["size"] == (120, 80, (120, 80))
    assert app.info["pixel_size"] == (120, 80)
    retina = Probe()
    render_frames(retina, size=(120, 80), pixel_ratio=2)
    assert retina.info["size"][2] == (120, 80) and retina.info["pixel_size"] == (240, 160)


@pytest.mark.gpu
def test_exit_from_update_stops_early_and_calls_app_exit():
    app = Probe(exit_at=2)
    render_frames(app, frames=50)
    drawn = [n for what, n in app.frame_nums if what == "draw"]
    assert drawn == [0, 1, 2]  # the frame that called exit() still finishes
    assert app.exited


def test_exit_outside_an_app_raises():
    with pytest.raises(RuntimeError, match="running App"):
        kiln.exit()
    with pytest.raises(RuntimeError, match="running App"):
        _ = kiln.window.width


@pytest.mark.gpu_timing
@pytest.mark.gpu
def test_elapsed_time_and_reset():
    seen = {}

    class Timing(kiln.App):
        def setup(self):
            time.sleep(0.05)
            seen["t"] = kiln.clock.time
            seen["ms"] = int(kiln.clock.time * 1000)
            kiln.clock.reset()
            seen["after_reset"] = kiln.clock.time

    render_frames(Timing())
    assert isinstance(seen["t"], float)
    assert 0.05 <= seen["t"] < 1.0
    assert 50 <= seen["ms"] < 1000
    assert seen["after_reset"] < 0.5


@pytest.mark.gpu_timing
@pytest.mark.gpu
def test_frame_rate_and_last_frame_time_are_measured():
    seen = []

    class Rate(kiln.App):
        def draw(self):
            seen.append((kiln.clock.fps, kiln.clock.dt))

    kiln.clock.target_fps = 60
    render_frames(Rate(), frames=10)
    assert seen[0] == (0.0, 0.0)
    rate, last = seen[-1]
    # Generous bounds because the machine may be loaded. An absolute-deadline
    # limiter can make one frame short to catch up, so only require it to be
    # measured, not a particular length.
    assert 1 < rate < 120
    assert 0.001 < last < 0.5


@pytest.mark.gpu_timing
@pytest.mark.gpu
def test_set_frame_rate_limits_the_loop():
    class Slow(kiln.App):
        def setup(self):
            kiln.clock.target_fps = 30

    start = time.perf_counter()
    render_frames(Slow(), frames=15)
    assert time.perf_counter() - start >= 0.45


@pytest.mark.gpu_timing
@pytest.mark.gpu
def test_frame_rate_limit_resets_after_the_window_closes():
    kiln.clock.target_fps = 10
    render_frames(kiln.App(), frames=1)
    start = time.perf_counter()
    render_frames(kiln.App(), frames=15)
    assert time.perf_counter() - start < 1.2


@pytest.mark.gpu
def test_window_setters_run_in_a_hidden_window():
    class Setters(kiln.App):
        def setup(self):
            kiln.window.title = "hello"
            kiln.window.vsync = False
            seen.append((kiln.window.title, kiln.window.vsync))

    seen = []
    render_frames(Setters())
    assert seen == [("hello", False)]


@pytest.mark.gpu_timing
@pytest.mark.gpu
def test_frame_limiter_holds_the_mean_rate_without_drifting():
    stamps = []

    class Stamp(kiln.App):
        def draw(self):
            stamps.append(time.perf_counter())

    kiln.clock.target_fps = 60
    render_frames(Stamp(), frames=31)
    mean_fps = 30 / (stamps[-1] - stamps[0])
    # An absolute deadline keeps the mean near 60 even when sleeps overshoot;
    # the bound is generous because the machine may be loaded.
    assert 51 < mean_fps < 69


@pytest.mark.gpu_timing
@pytest.mark.gpu
def test_frame_rate_is_not_seeded_with_setup_time():
    rates = []

    class SlowSetup(kiln.App):
        def setup(self):
            time.sleep(0.3)

        def draw(self):
            rates.append(kiln.clock.fps)

    kiln.clock.target_fps = 60
    render_frames(SlowSetup(), frames=6)
    # Seeded with the 0.3 s setup it would read about 3 fps here.
    assert rates[-1] > 20


@pytest.mark.gpu
def test_escape_quits_can_be_set_before_the_window_exists():
    kiln.window.exit_on_escape = False
    try:
        seen = []

        class Esc(kiln.App):
            def update(self):
                seen.append(kiln.clock.frame)

        render_frames(Esc(), frames=3, events=[(1, KeyPress(kiln.Key.ESCAPE))])
        assert seen == [0, 1, 2]
    finally:
        kiln.window.exit_on_escape = True


@pytest.mark.gpu
def test_app_mouse_is_seeded_from_the_cursor_before_setup():
    seen = {}

    class Seed(kiln.App):
        def setup(self):
            seen["mouse"] = kiln.mouse.pos

    render_frames(Seed())
    assert seen["mouse"] == (-1.0, -1.0)  # render_frames seeds the mouse outside the window
