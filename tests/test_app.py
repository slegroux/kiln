"""Window and app lifecycle: call order, background clear, ESC, pixel ratio."""

import time

import glfw
import numpy as np
import pytest

import kiln
from kiln import _state
from kiln import _window as kiln_window
from kiln._window import GlfwWindow
from kiln.testing import render_frames


class RecordingApp(kiln.App):
    def __init__(self, bg=(30, 120, 200)):
        self.calls = []
        self.bg = bg

    def setup(self):
        self.calls.append("setup")
        kiln.background(*self.bg)

    def update(self):
        self.calls.append("update")

    def draw(self):
        self.calls.append("draw")

    def exit(self):
        self.calls.append("exit")


@pytest.mark.gpu
def test_lifecycle_order_and_background():
    app = RecordingApp()
    pixels = render_frames(app, frames=3, size=(64, 48))
    assert app.calls == ["setup"] + ["update", "draw"] * 3 + ["exit"]
    assert pixels.shape == (48, 64, 4)
    assert pixels.dtype == np.uint8
    assert np.all(pixels == np.array([30, 120, 200, 255], dtype=np.uint8))


@pytest.mark.gpu
def test_default_background_is_of_gray():
    pixels = render_frames(kiln.App(), frames=1, size=(16, 16))
    assert np.all(pixels == np.array([60, 60, 60, 255], dtype=np.uint8))


@pytest.mark.gpu
def test_background_forms():
    class Gray(kiln.App):
        def draw(self):
            kiln.background(100)

    assert np.all(render_frames(Gray(), size=(8, 8)) == [100, 100, 100, 255])

    class Sequence(kiln.App):
        def draw(self):
            kiln.background((10, 20, 30))

    assert np.all(render_frames(Sequence(), size=(8, 8)) == [10, 20, 30, 255])


@pytest.mark.gpu
def test_escape_through_registered_key_callback_closes_window():
    """ESC closes the window when sent through the callback registered with GLFW.

    GLFW cannot inject OS key events, so the test fetches the key callback GLFW
    holds for the window and calls it the way GLFW's event dispatch would.
    """

    class EscapeApp(RecordingApp):
        def update(self):
            super().update()
            if self.calls.count("update") == 2:
                handle = _state.window._handle
                callback = glfw.set_key_callback(handle, None)
                glfw.set_key_callback(handle, callback)
                callback(handle, glfw.KEY_ESCAPE, 0, glfw.PRESS, 0)

    app = EscapeApp()
    render_frames(app, frames=10, size=(16, 16))
    assert app.calls == ["setup"] + ["update", "draw"] * 2 + ["exit"]


def test_zero_frames_is_an_error():
    with pytest.raises(ValueError, match="at least 1 frame"):
        render_frames(RecordingApp(), frames=0)


@pytest.mark.gpu
@pytest.mark.parametrize("error", [ZeroDivisionError, KeyboardInterrupt])
def test_exit_runs_when_draw_raises(error):
    class Failing(RecordingApp):
        def draw(self):
            super().draw()
            raise error

    app = Failing()
    with pytest.raises(error):
        render_frames(app, frames=3, size=(16, 16))
    assert app.calls == ["setup", "update", "draw", "exit"]
    assert _state.window is None


@pytest.mark.gpu
def test_failed_renderer_construction_leaves_nothing_behind(monkeypatch):
    def broken_renderer(*args):
        raise RuntimeError("shader compile error")

    monkeypatch.setattr(kiln_window, "Renderer2D", broken_renderer)
    with pytest.raises(RuntimeError, match="shader compile error"):
        render_frames(RecordingApp(), size=(16, 16))
    assert _state.window is None
    monkeypatch.undo()
    assert render_frames(RecordingApp(), size=(8, 8)).shape == (8, 8, 4)


@pytest.mark.gpu
def test_missing_gl_context_explains_the_gui_requirement(monkeypatch):
    monkeypatch.setattr(glfw, "create_window", lambda *args: None)
    with pytest.raises(RuntimeError, match="GUI session"):
        render_frames(RecordingApp(), size=(16, 16))
    assert _state.window is None


@pytest.mark.gpu
def test_a_newer_window_replaces_the_older_one():
    first = GlfwWindow(16, 16, visible=False, pixel_ratio=1.0)
    try:
        # Opening and closing a second window keeps GLFW up under the first,
        # but leaves the first unusable for rendering (its context is lost).
        assert render_frames(RecordingApp(), size=(8, 8)).shape == (8, 8, 4)
        assert not glfw.window_should_close(first._handle)  # GLFW is still up
        app = RecordingApp()
        with pytest.raises(RuntimeError, match="one window at a time"):
            first.loop(app, frames=1)
        assert app.calls == []
    finally:
        first.close()
    assert render_frames(RecordingApp(), size=(8, 8)).shape == (8, 8, 4)


@pytest.mark.gpu
def test_framebuffer_following_target():
    window = GlfwWindow(32, 24, visible=False)
    try:
        assert window.renderer.pixel_size == tuple(glfw.get_framebuffer_size(window._handle))
    finally:
        window.close()


@pytest.mark.gpu
def test_zero_sized_resize_is_ignored():
    class Minimise(kiln.App):
        def draw(self):
            renderer = _state.renderer
            renderer.resize((0, 0), (0, 0))
            sizes.append((renderer.size, renderer.pixel_size))

    sizes = []
    render_frames(Minimise(), size=(32, 24))
    assert sizes == [((32, 24), (32, 24))]


@pytest.mark.gpu
def test_on_frame_receives_every_frame():
    class Ramp(kiln.App):
        def setup(self):
            self.n = 0

        def draw(self):
            self.n += 1
            kiln.background(self.n * 10)

    frames = []
    last = render_frames(Ramp(), frames=3, size=(8, 8), on_frame=frames.append)
    assert [int(f[0, 0, 0]) for f in frames] == [10, 20, 30]
    assert np.array_equal(frames[-1], last)


@pytest.mark.gpu
def test_pixel_ratio_scales_target():
    pixels = render_frames(RecordingApp(), frames=1, size=(32, 24), pixel_ratio=2)
    assert pixels.shape == (48, 64, 4)


def test_drawing_outside_app_raises():
    with pytest.raises(RuntimeError, match="running App"):
        kiln.background(0)


@pytest.mark.gpu
def test_glfw_is_initialised_once_per_process(monkeypatch):
    # Re-initialising GLFW after glfw.terminate() can hang on macOS, so many
    # windows in one process must share a single glfw.init().
    render_frames(RecordingApp(), size=(8, 8))
    calls = []
    monkeypatch.setattr(glfw, "init", lambda: calls.append("init") or True)
    monkeypatch.setattr(glfw, "terminate", lambda: calls.append("terminate"))
    for _ in range(3):
        render_frames(RecordingApp(), size=(8, 8))
    assert calls == []


def test_glfw_init_failure_explains_itself(monkeypatch):
    # As on a Mac: off macOS the window refuses the platform before it reaches glfw.init.
    monkeypatch.setattr(kiln_window, "_platform", lambda: "darwin")
    monkeypatch.setattr(kiln_window, "_glfw_ready", False)
    monkeypatch.setattr(glfw, "init", lambda: False)
    with pytest.raises(RuntimeError, match=r"glfw\.init\(\) failed"):
        render_frames(RecordingApp(), size=(8, 8))
    assert kiln_window._glfw_ready is False


@pytest.mark.gpu
def test_run_stops_after_the_requested_frames():
    app = RecordingApp()
    kiln.run(app, 32, 24, frames=3)
    assert app.calls == ["setup"] + ["update", "draw"] * 3 + ["exit"]


@pytest.mark.gpu_timing
@pytest.mark.gpu
def test_iconified_window_pauses_the_loop(monkeypatch):
    # GLFW on macOS keeps a minimised window's framebuffer size, so the loop
    # must check the iconified attribute itself.
    class Count(kiln.App):
        def setup(self):
            self.updates = 0
            self.draws = 0
            self.frame_times = []

        def update(self):
            self.updates += 1

        def draw(self):
            self.draws += 1
            self.frame_times.append(kiln.clock.dt)

    window = GlfwWindow(40, 30, visible=False, vsync=False)
    try:
        glfw.iconify_window(window._handle)
        deadline = time.perf_counter() + 5.0
        while not glfw.get_window_attrib(window._handle, glfw.ICONIFIED):
            assert time.perf_counter() < deadline, "the window never iconified"
            glfw.wait_events_timeout(0.05)
        assert min(window.framebuffer_size) > 0
        waits = []
        real_wait = glfw.wait_events_timeout

        def wait(timeout):
            waits.append((timeout, app.updates, app.draws))
            if len(waits) == 3:
                glfw.restore_window(window._handle)
            real_wait(timeout)

        monkeypatch.setattr(glfw, "wait_events_timeout", wait)
        app = Count()
        window.loop(app, frames=2)
        assert len(waits) >= 3
        # Every wait sleeps (no busy spin) and none of them ran a frame.
        assert all(timeout > 0 and (u, d) == (0, 0) for timeout, u, d in waits)
        assert (app.updates, app.draws) == (2, 2)
        assert kiln.clock.frame == 2
        # The minimised stretch (at least 3 waits) is not counted in the first frame.
        assert app.frame_times[1] < 0.1
    finally:
        window.close()


@pytest.mark.gpu_timing
@pytest.mark.gpu
def test_a_run_of_a_set_length_ends_though_its_window_is_minimised(monkeypatch):
    seen = []

    def wait(timeout):  # the pause: this run would never end
        raise AssertionError("the loop paused")

    class Minimised(kiln.App):
        def setup(self):
            handle = _state.window._handle
            glfw.iconify_window(handle)
            deadline = time.perf_counter() + 5.0
            while not glfw.get_window_attrib(handle, glfw.ICONIFIED):
                assert time.perf_counter() < deadline, "the window never iconified"
                glfw.poll_events()
                time.sleep(0.02)
            monkeypatch.setattr(glfw, "wait_events_timeout", wait)

        def draw(self):
            kiln.circle(20, 15, 5)
            seen.append(glfw.get_window_attrib(_state.window._handle, glfw.ICONIFIED))

    kiln.run(Minimised(), 40, 30, frames=10)
    assert seen == [1] * 10


@pytest.mark.gpu
def test_ctrl_c_in_run_exits_quietly_after_app_exit(capsys):
    class Interrupted(RecordingApp):
        def update(self):
            super().update()
            raise KeyboardInterrupt

    app = Interrupted()
    kiln.run(app, 40, 30, frames=5)  # returns instead of raising
    assert app.calls == ["setup", "update", "exit"]
    err = capsys.readouterr().err
    assert err.strip() == "kiln: interrupted (Ctrl-C), window closed."
    assert "Traceback" not in err
    assert _state.window is None  # the window was closed
