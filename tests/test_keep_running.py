"""``kiln.run(keep_running=True)``: a sketch that outlives its errors, and ``window.cursor``."""

import sys

import glfw
import numpy as np
import pytest

import kiln
from kiln import _unattended
from kiln._window import GlfwWindow

pytestmark = pytest.mark.gpu


class Shaky(kiln.App):
    """Draws a white square; the frames named in ``bad`` raise, in update or in draw."""

    def __init__(self, update=(), draw=()):
        self.bad_update, self.bad_draw = update, draw
        self.updates = self.draws = 0

    def update(self):
        self.updates += 1
        if self.updates in self.bad_update:
            raise ValueError("a bad update")

    def draw(self):
        self.draws += 1
        with kiln.transform():
            kiln.translate(30, 0)
            kiln.fill(255)
            kiln.rect(0, 0, 10, 10)
            if self.draws in self.bad_draw:
                kiln.rect(0, 30, 10, 10)
                raise ValueError("a bad draw")


def pictures(app, frames=8, keep_running=True):
    shown = []
    window = GlfwWindow(64, 64, visible=False, vsync=False, pixel_ratio=1.0)
    try:
        window.loop(
            app,
            frames=frames,
            on_frame=lambda pixels: shown.append(pixels.copy()),
            keep_running=keep_running,
        )
    finally:
        window.close()
    return shown


def test_an_error_is_printed_once_and_the_sketch_goes_on(capsys):
    app = Shaky(update=(2, 3, 4), draw=(5, 6))
    shown = pictures(app)
    assert (app.updates, app.draws) == (8, 8)  # a failed update does not cost the frame its draw
    assert len(shown) == 6  # the two frames that failed to draw were not shown
    err = capsys.readouterr().err
    assert err.count("ValueError: a bad update") == 1
    assert err.count("ValueError: a bad draw") == 1
    assert "update failed; the sketch goes on" in err


def test_a_failed_draw_leaves_nothing_in_the_next_frame(capsys):
    shown = pictures(Shaky(draw=(3,)))
    for picture in shown[1:]:
        assert np.array_equal(picture, shown[0])
    assert shown[0][5, 35, 0] == 255


def test_without_it_an_error_ends_the_sketch():
    app = Shaky(update=(3,))
    with pytest.raises(ValueError, match="a bad update"):
        pictures(app, keep_running=False)
    assert app.updates == 3


def test_an_error_in_setup_or_ctrl_c_still_ends_it():
    app = Shaky()
    app.setup = lambda: 1 / 0
    with pytest.raises(ZeroDivisionError):
        pictures(app)

    def stop():
        raise KeyboardInterrupt

    app = Shaky()
    app.update = stop
    with pytest.raises(KeyboardInterrupt):
        pictures(app)


def test_an_input_callback_may_fail_too(capsys):
    app = Shaky()
    app.key_pressed = lambda key: 1 / 0
    window = GlfwWindow(64, 64, visible=False, vsync=False, pixel_ratio=1.0)
    try:
        press = {2: [("key_press", (kiln.Key.A if hasattr(kiln.Key, "A") else ord("a"),))]}
        window.loop(app, frames=5, events=press, keep_running=True)
    finally:
        window.close()
    assert app.draws == 5
    assert "an input callback failed" in capsys.readouterr().err


def test_a_message_that_fails_does_not_end_it(capsys):
    app = Shaky()
    app.setup = lambda: kiln.call_soon(lambda: 1 / 0)
    pictures(app, frames=3)
    assert app.draws == 3
    assert "ZeroDivisionError" in capsys.readouterr().err


@pytest.mark.parametrize("keep_running", [True, False])
def test_the_display_is_kept_awake_only_for_a_show(monkeypatch, keep_running):
    calls = []
    monkeypatch.setattr(_unattended.Awake, "start", lambda self: calls.append("start"))
    monkeypatch.setattr(_unattended.Awake, "stop", lambda self: calls.append("stop"))
    pictures(Shaky(), frames=1, keep_running=keep_running)
    assert calls == (["start", "stop"] if keep_running else ["stop"])


@pytest.mark.skipif(sys.platform != "darwin", reason="IOKit is macOS's")
def test_macos_grants_and_releases_the_request_to_stay_awake():
    awake = _unattended.Awake()
    awake.start()
    assert awake._iokit is not None and awake._id.value
    awake.stop()
    awake.stop()  # twice does nothing
    assert awake._iokit is None


def test_the_pointer_can_be_hidden():
    seen = []

    class Sketch(kiln.App):
        def setup(self):
            seen.append(kiln.window.cursor)
            kiln.window.cursor = False
            handle = kiln._state.window._handle
            seen.append((kiln.window.cursor, glfw.get_input_mode(handle, glfw.CURSOR)))
            kiln.window.cursor = True
            seen.append(kiln.window.cursor)

    pictures(Sketch(), frames=1)
    assert seen == [True, (False, glfw.CURSOR_HIDDEN), True]
