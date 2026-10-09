"""Window and app lifecycle: call order, background clear, ESC, pixel ratio."""

import glfw
import numpy as np
import pytest

import kiln
from kiln import _state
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


def test_lifecycle_order_and_background():
    app = RecordingApp()
    pixels = render_frames(app, frames=3, size=(64, 48))
    assert app.calls == ["setup"] + ["update", "draw"] * 3 + ["exit"]
    assert pixels.shape == (48, 64, 4)
    assert pixels.dtype == np.uint8
    assert np.all(pixels == np.array([30, 120, 200, 255], dtype=np.uint8))


def test_default_background_is_of_gray():
    pixels = render_frames(kiln.App(), frames=1, size=(16, 16))
    assert np.all(pixels == np.array([60, 60, 60, 255], dtype=np.uint8))


def test_background_forms():
    class Gray(kiln.App):
        def draw(self):
            kiln.background(100)

    assert np.all(render_frames(Gray(), size=(8, 8)) == [100, 100, 100, 255])

    class Sequence(kiln.App):
        def draw(self):
            kiln.background((10, 20, 30))

    assert np.all(render_frames(Sequence(), size=(8, 8)) == [10, 20, 30, 255])


def test_escape_closes_window():
    class EscapeApp(RecordingApp):
        def update(self):
            super().update()
            if self.calls.count("update") == 2:
                window = _state.window
                window._on_key(window._handle, glfw.KEY_ESCAPE, 0, glfw.PRESS, 0)

    app = EscapeApp()
    render_frames(app, frames=10, size=(16, 16))
    assert app.calls == ["setup"] + ["update", "draw"] * 2 + ["exit"]


def test_pixel_ratio_scales_target():
    pixels = render_frames(RecordingApp(), frames=1, size=(32, 24), pixel_ratio=2)
    assert pixels.shape == (48, 64, 4)


def test_drawing_outside_app_raises():
    with pytest.raises(RuntimeError, match="running App"):
        kiln.background(0)
