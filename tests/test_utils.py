"""kiln.utils: time, frame counters, frame-rate limiter, window functions, exit()."""

import time

import pytest

import kiln
from kiln.testing import render_frames


class Probe(kiln.App):
    def __init__(self, exit_at=None):
        self.frame_nums = []
        self.exited = False
        self.exit_at = exit_at
        self.info = {}

    def setup(self):
        self.frame_nums.append(("setup", kiln.get_frame_num()))
        self.info["size"] = (kiln.get_width(), kiln.get_height(), kiln.get_window_size())

    def update(self):
        self.frame_nums.append(("update", kiln.get_frame_num()))
        if self.exit_at is not None and kiln.get_frame_num() == self.exit_at:
            kiln.exit()

    def draw(self):
        self.frame_nums.append(("draw", kiln.get_frame_num()))

    def exit(self):
        self.exited = True
        self.info["frames_at_exit"] = kiln.get_frame_num()


def test_frame_num_increments_per_frame():
    app = Probe()
    render_frames(app, frames=4)
    updates = [n for what, n in app.frame_nums if what == "update"]
    draws = [n for what, n in app.frame_nums if what == "draw"]
    assert updates == [0, 1, 2, 3]
    assert draws == [0, 1, 2, 3]
    assert app.frame_nums[0] == ("setup", 0)
    assert app.info["frames_at_exit"] == 4


def test_window_size_functions():
    app = Probe()
    render_frames(app, size=(120, 80))
    assert app.info["size"] == (120, 80, (120, 80))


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
        kiln.get_width()


def test_elapsed_time_and_reset():
    seen = {}

    class Timing(kiln.App):
        def setup(self):
            time.sleep(0.05)
            seen["t"] = kiln.get_elapsed_time()
            seen["ms"] = kiln.get_elapsed_time_millis()
            kiln.reset_elapsed_time_counter()
            seen["after_reset"] = kiln.get_elapsed_time()

    render_frames(Timing())
    assert isinstance(seen["t"], float)
    assert 0.05 <= seen["t"] < 1.0
    assert 50 <= seen["ms"] < 1000
    assert seen["after_reset"] < 0.04


def test_frame_rate_and_last_frame_time_are_measured():
    seen = []

    class Rate(kiln.App):
        def draw(self):
            seen.append((kiln.get_frame_rate(), kiln.get_last_frame_time()))

    kiln.set_frame_rate(60)
    render_frames(Rate(), frames=10)
    assert seen[0] == (0.0, 0.0)
    rate, last = seen[-1]
    assert 20 < rate < 80
    assert 0.010 < last < 0.05


def test_set_frame_rate_limits_the_loop():
    class Slow(kiln.App):
        def setup(self):
            kiln.set_frame_rate(30)

    start = time.perf_counter()
    render_frames(Slow(), frames=15)
    assert time.perf_counter() - start >= 0.45


def test_frame_rate_limit_resets_after_the_window_closes():
    kiln.set_frame_rate(10)
    render_frames(kiln.App(), frames=1)
    start = time.perf_counter()
    render_frames(kiln.App(), frames=15)
    assert time.perf_counter() - start < 0.5


def test_window_setters_run_in_a_hidden_window():
    class Setters(kiln.App):
        def setup(self):
            kiln.set_window_title("hello")
            kiln.set_vertical_sync(False)

    render_frames(Setters())
