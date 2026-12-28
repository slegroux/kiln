"""kiln.testing.pinned_clock: Kiln's clock run off the frame number."""

import subprocess
import sys
import textwrap
import time
from fractions import Fraction

import numpy as np
import pytest
from conftest import raises_bad_type

import kiln
from kiln import _state, utils
from kiln.testing import KeyPress, pinned_clock, render_frames, run_frames

COUNTERS = ("start_time", "frame_start", "frame_num", "frame_rate", "last_frame_time")


class Clocked(kiln.App):
    """Reads every clock in draw, and shades with the material's time, which is pinned too."""

    def __init__(self, steps_rate=None):
        self.seen = []
        self.steps_rate = steps_rate
        self.steps = []

    def setup(self):
        kiln.clock.target_fps = 500  # a real clock would wait for this
        self.shader = kiln.Shader(
            "vec4 shade(Material m) { return vec4(fract(m.time * 1.7), m.uv.x, 0.5, 1.0); }"
        )

    def update(self):
        if self.steps_rate is not None:
            self.steps.append(len(kiln.clock.fixed_steps(self.steps_rate, max_steps=100)))

    def draw(self):
        kiln.background(10)
        self.seen.append(
            (
                kiln.clock.frame,
                kiln.clock.time,
                int(kiln.clock.time * 1000),
                kiln.clock.dt,
                kiln.clock.fps,
                _state.frame_start - _state.start_time,
            )
        )
        with self.shader:
            kiln.circle(40, 30, 20)


def snapshot():
    return (
        {name: getattr(_state, name) for name in COUNTERS},
        _state.start_run,
        _state.restart_frame_clock,
        _state.finish_frame,
        utils.time,
    )


@pytest.mark.gpu_timing
@pytest.mark.gpu
@pytest.mark.parametrize("fps", [30, 60, 144])
def test_every_clock_reads_the_frame_number_over_fps(fps):
    app = Clocked()
    started = time.perf_counter()
    with pinned_clock(fps):
        render_frames(app, frames=8, size=(80, 60))
    assert time.perf_counter() - started < 5  # no pacing
    assert [row[0] for row in app.seen] == list(range(8))
    for frame, elapsed, millis, last, rate, frame_start in app.seen:
        assert elapsed == pytest.approx(frame / fps, abs=1e-12)
        assert millis == int(frame / fps * 1000)
        assert frame_start == pytest.approx(frame / fps, abs=1e-12)
        assert rate == fps
        assert last == (0.0 if frame == 0 else pytest.approx(1 / fps))


@pytest.mark.gpu
@pytest.mark.parametrize("fps", [30, 60, 144])
def test_fixed_steps_gives_exactly_rate_steps_per_pinned_second(fps):
    rate = 60
    app = Clocked(steps_rate=rate)
    with pinned_clock(fps):
        render_frames(app, frames=2 * fps + 1, size=(80, 60))
    # The accumulator starts at the first frame; frame k is at k / fps, so steps due
    # in frames 1..n sum to floor(n / fps * rate).
    assert app.steps[0] == 0
    assert sum(app.steps[: fps + 1]) == rate
    assert sum(app.steps) == 2 * rate
    assert all(abs(n - rate / fps) < 1 for n in app.steps[1:])


@pytest.mark.gpu
@pytest.mark.parametrize("fps", [Fraction(60), np.float32(30)])
def test_every_clock_reads_a_plain_float_whatever_the_fps_type(fps):
    app = Clocked()
    with pinned_clock(fps):
        render_frames(app, frames=3, size=(80, 60))
    for frame, elapsed, _millis, last, rate, frame_start in app.seen:
        assert type(elapsed) is float and type(frame_start) is float
        assert type(last) is float and type(rate) is float
        assert elapsed == frame / float(fps)


@pytest.mark.gpu
def test_two_runs_give_identical_frames():
    def run():
        frames = []
        with pinned_clock(60):
            render_frames(Clocked(), frames=10, size=(80, 60), on_frame=frames.append)
        return frames

    first, second = run(), run()
    assert len(first) == len(second) == 10
    for a, b in zip(first, second, strict=True):
        assert np.array_equal(a, b)
    assert not np.array_equal(first[0], first[-1])  # the shader's time does move


@pytest.mark.gpu
def test_the_clock_is_restored_after_a_run_in_the_block():
    render_frames(Clocked(), frames=2, size=(80, 60))  # a real run's values
    before = snapshot()
    with pinned_clock(20):
        render_frames(Clocked(), frames=6, size=(80, 60))
        assert utils.time is not before[2]
    assert snapshot() == before


def test_the_clock_is_restored_on_exit():
    before = snapshot()
    with pinned_clock(20):
        assert utils.time is not before[2]
        assert _state.start_run is not before[1]
    assert snapshot() == before
    assert utils.time is time


def test_the_clock_is_restored_on_an_exception():
    before = snapshot()
    with pytest.raises(ValueError, match="boom"), pinned_clock(20):
        _state.frame_rate = 1.0
        _state.frame_num = 99
        raise ValueError("boom")
    assert snapshot() == before


@pytest.mark.gpu
def test_a_run_that_raises_inside_the_block_still_restores():
    class Broken(kiln.App):
        def update(self):
            raise RuntimeError("boom")

    before = snapshot()
    with pytest.raises(RuntimeError, match="boom"), pinned_clock(20):
        render_frames(Broken(), frames=3, size=(80, 60))
    assert snapshot() == before


@pytest.mark.gpu
def test_blocks_nest_with_the_innermost_fps_and_restore_in_order():
    outer_state = snapshot()
    with pinned_clock(30):
        mid_state = snapshot()
        app = Clocked()
        with pinned_clock(60):
            render_frames(app, frames=4, size=(80, 60))
        assert snapshot() == mid_state
        assert [round(row[1] * 60) for row in app.seen] == [0, 1, 2, 3]
        outer = Clocked()
        render_frames(outer, frames=4, size=(80, 60))
        assert [round(row[1] * 30) for row in outer.seen] == [0, 1, 2, 3]
    assert snapshot() == outer_state


@pytest.mark.parametrize("fps", [0, -1, float("nan")])
def test_fps_must_be_above_zero(fps):
    before = snapshot()
    with pytest.raises(ValueError, match="fps above 0"), pinned_clock(fps):
        pass
    assert snapshot() == before


@pytest.mark.kiln_messages
@pytest.mark.parametrize("fps", [float("inf"), "60", None])
def test_pinned_clock_refuses_an_fps_that_is_not_a_finite_number(fps):
    with raises_bad_type(ValueError, match="fps", param="fps"):
        with pinned_clock(fps):
            pass


THREAD_SCRIPT = textwrap.dedent(
    """
    import threading
    import kiln
    from kiln.testing import render_frames
    from kiln import _window

    class A(kiln.App):
        def draw(self):
            kiln.circle(10, 10, 5)

    errors = {}

    def go(name, call):
        try:
            call()
        except RuntimeError as error:
            errors[name] = str(error)

    for name, call in (
        ("render_frames", lambda: render_frames(A(), frames=1, size=(32, 32))),
        ("GlfwWindow", lambda: _window.GlfwWindow(32, 32)),
    ):
        thread = threading.Thread(target=go, args=(name, call))
        thread.start()
        thread.join(30)
        assert not thread.is_alive()
    for name in ("render_frames", "GlfwWindow"):
        assert "main thread" in errors[name], errors
        assert "kiln.show" in errors[name] and "kiln.launch" in errors[name], errors
    """
)


def test_a_window_off_the_main_thread_is_refused_with_a_message():
    """GLFW aborts the whole process (SIGTRAP) when a window opens off the main thread."""
    done = subprocess.run(
        [sys.executable, "-c", THREAD_SCRIPT], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])


class Tune(kiln.App):
    """Plays a sequence from the frame hooks, writes down its life, and is quiet about drawing."""

    def __init__(self):
        self.life = []

    def setup(self):
        self.life.append("setup")
        self.synth = kiln.Synth()
        self.seq = kiln.Sequencer(bpm=240)
        self.seq.notes(self.synth, ["C4", None, "G4", None])
        self.seq.start()

    def update(self):
        self.life.append(("update", kiln.clock.frame, kiln.clock.time))

    def key_pressed(self, key):
        self.life.append(("key", key))

    def draw(self):
        self.life.append("draw")

    def exit(self):
        self.life.append("exit")


@pytest.mark.gpu
def test_run_frames_runs_all_but_the_drawing():
    drawn, undrawn, events = Tune(), Tune(), [(1, KeyPress(ord("a")))]
    with pinned_clock(30):
        render_frames(drawn, frames=3, events=events)
        run_frames(undrawn, frames=3, events=events)
    assert "draw" in drawn.life and "draw" not in undrawn.life
    assert undrawn.life == [step for step in drawn.life if step != "draw"]
    assert [step for step in undrawn.life if step[0] == "key"] == [("key", ord("a"))]


@pytest.mark.gpu
def test_run_frames_gives_the_sound_of_the_drawn_run():
    from kiln.sound import offline

    def sound(run):
        heard = []
        offline._reset()
        with pinned_clock(30), offline.rendering():
            run(lambda *_: heard.append(offline.render(1 / 30)))
        return np.concatenate(heard)

    drawn = sound(lambda keep: render_frames(Tune(), frames=20, on_frame=keep))
    undrawn = sound(lambda keep: run_frames(Tune(), frames=20, on_frame=keep))
    assert np.abs(drawn).max() > 0.01
    assert np.array_equal(drawn, undrawn)


def test_run_frames_checks_its_arguments_before_opening_a_window():
    with pytest.raises(ValueError, match="run_frames needs at least 1 frame"):
        run_frames(Tune(), frames=0)
    with pytest.raises(ValueError, match="outside 2 frames"):
        run_frames(Tune(), frames=2, events=[(2, KeyPress(ord("a")))])
