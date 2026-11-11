"""Reading the window back over a transparent background: edges stay white, nothing else moves."""

import numpy as np
import pytest
from PIL import Image as PILImage

import kiln
from kiln import _state
from kiln.graphics._style import Blend
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

SIZE = (32, 32)


def scene(bg):
    """A translucent blue disc and an opaque white one, anti-aliased, over ``bg``."""
    kiln.clear(*bg)
    kiln.stroke(None)
    kiln.fill(0, 0, 255, 128)
    kiln.circle(12.3, 15.7, 9)
    kiln.fill(255, 255, 255)
    kiln.circle(21.6, 14.4, 6)


def stored(renderer):
    """The window target's bytes as they are stored, top row first."""
    w, h = renderer.pixel_size
    data = renderer.target.read(size=(w, h), offset=(0, 0))
    return np.frombuffer(data, np.uint8).reshape(h, w, 4)[::-1].copy()


class Capture(kiln.App):
    """Draws ``paint`` and keeps what the readbacks return next to the stored bytes."""

    def __init__(self, paint):
        self.paint = paint

    def draw(self):
        self.paint()
        renderer = _state.renderer
        renderer.flush()
        self.stored = stored(renderer)
        self.read = renderer.read_pixels()
        self.region = renderer.read_region(0, 0, *SIZE)


class Layer(kiln.App):
    def __init__(self, bg):
        self.bg = bg

    def setup(self):
        self.fbo = kiln.Fbo(*SIZE)

    def draw(self):
        kiln.background(0)
        with self.fbo:
            scene(self.bg)
        self.read = self.fbo.read()


def test_a_transparent_window_reads_back_the_pixels_an_fbo_does():
    window = Capture(lambda: scene((0, 0, 0, 0)))
    layer = Layer((0, 0, 0, 0))
    render_frames(window, size=SIZE)
    render_frames(layer, size=SIZE)

    assert np.abs(window.read.astype(int) - layer.read.astype(int)).max() <= 1
    assert np.array_equal(window.region, window.read)
    assert not np.array_equal(window.read, window.stored)  # the stored edge is premultiplied


def test_a_transparent_background_with_a_colour_reads_back_the_drawn_colour():
    window = Capture(lambda: scene((200, 100, 0, 0)))
    render_frames(window, size=SIZE)

    read = window.read
    assert tuple(read[0, 0]) == (200, 100, 0, 0)  # untouched pixels as stored
    white = read[(read[..., 3] > 0) & (read[..., 3] < 255)]
    layer = Layer((0, 0, 0, 0))
    render_frames(layer, size=SIZE)
    # the same drawing over no colour: every pixel the discs touch reads back the same
    touched = layer.read[..., 3] > 0
    assert len(white) >= 20
    # a few levels of rounding where the coverage is small
    assert np.abs(read.astype(int)[touched] - layer.read.astype(int)[touched]).max() <= 8


def test_a_transparent_background_keeps_the_anti_aliased_edge_white_in_the_saved_png(tmp_path):
    path = tmp_path / "out.png"

    class Save(kiln.App):
        def draw(self):
            kiln.clear(0)  # transparent
            kiln.stroke(None)
            kiln.fill(255)
            kiln.circle(15.7, 16.3, 10)
            kiln.save_screen(str(path))
            self.grabbed = kiln.Image()
            self.grabbed.grab_screen(0, 0, *SIZE)

    app = Save()
    frame = render_frames(app, size=SIZE)
    saved = np.asarray(PILImage.open(path).convert("RGBA"))
    for pixels in (frame, saved, app.grabbed.pixels):
        edge = pixels[(pixels[..., 3] > 0) & (pixels[..., 3] < 255)]
        assert len(edge) >= 20  # the circle has an anti-aliased edge
        assert edge[:, :3].min() >= 254  # white at every coverage, not darker as it fades out
    assert np.array_equal(frame, saved)


def test_the_fbo_route_keeps_a_transparent_capture_white_at_the_edge():
    class Route(kiln.App):
        def setup(self):
            self.fbo = kiln.Fbo(*SIZE)

        def draw(self):
            with self.fbo:
                kiln.clear(0)
                kiln.stroke(None)
                kiln.fill(255)
                kiln.circle(15.7, 16.3, 10)
                self.read = self.fbo.read()

    app = Route()
    render_frames(app, size=SIZE)
    edge = app.read[(app.read[..., 3] > 0) & (app.read[..., 3] < 255)]
    assert len(edge) >= 20
    assert edge[:, :3].min() >= 254


def many_shapes():
    kiln.clear(30, 60, 90)
    kiln.stroke(None)
    for i, mode in enumerate(Blend):
        kiln.blend(mode)
        kiln.fill(250 - 30 * i, 80 + 20 * i, 40, 140)
        kiln.circle(5.5 + 3 * i, 9.3 + 2 * i, 7.2)
        kiln.stroke(255, 255, 255, 200, width=1.5)
        kiln.rect(3.4 + i, 4.6 + i, 12.7, 9.1)
        kiln.stroke(None)
    kiln.blend(Blend.ALPHA)
    kiln.fill(20, 220, 90, 150)
    with kiln.shape():
        kiln.vertex(2.2, 28.4)
        kiln.vertex(16.8, 18.1)
        kiln.vertex(29.9, 29.2)


@pytest.mark.parametrize("bg", [(30, 60, 90, 255), (0, 0, 0, 255), (255, 255, 255, 255)])
def test_an_opaque_background_reads_back_byte_for_byte_as_stored(bg):
    def paint():
        many_shapes()
        kiln.clear(*bg)
        many_shapes()

    app = Capture(paint)
    render_frames(app, size=SIZE)
    assert np.array_equal(app.read, app.stored)
    assert np.array_equal(app.region, app.stored)


def test_an_fbo_drawn_to_an_opaque_window_reads_back_as_stored():
    class Composite(kiln.App):
        def setup(self):
            self.fbo = kiln.Fbo(*SIZE)

        def draw(self):
            kiln.background(10, 20, 30)
            with self.fbo:
                kiln.clear(0)
                scene((0, 0, 0, 0))
            self.fbo.draw(0, 0)
            _state.renderer.flush()
            self.stored = stored(_state.renderer)
            self.read = _state.renderer.read_pixels()

    app = Composite()
    render_frames(app, size=SIZE)
    assert np.array_equal(app.read, app.stored)


def test_the_gui_overlay_over_an_opaque_window_reads_back_as_shown():
    class Panel(kiln.App):
        def setup(self):
            self.gui = kiln.Gui()
            self.gui.slider("level", 0.5, 0, 1)

        def draw(self):
            scene((30, 60, 90, 255))

    seen = []

    def check(frame):
        renderer = _state.renderer
        w, h = renderer.pixel_size
        data = renderer._screen.image.read(size=(w, h), offset=(0, 0))
        raw = np.frombuffer(data, np.uint8).reshape(h, w, 4)[::-1]
        seen.append(np.array_equal(frame, raw))

    render_frames(Panel(), size=(320, 240), frames=3, with_gui=True, on_frame=check)
    assert seen == [True] * 3


def test_replace_pixels_read_back_as_they_are_over_any_background():
    for bg in ((0, 0, 0, 255), (0, 0, 0, 0), (40, 40, 40, 0)):

        def paint(bg=bg):
            kiln.clear(*bg)
            kiln.blend(Blend.ALPHA)
            kiln.stroke(None)
            kiln.fill(255)
            kiln.circle(8.2, 8.7, 6)
            kiln.blend(Blend.REPLACE)
            kiln.fill(10, 200, 30, 128)
            kiln.rect(16, 16, 10, 10)

        app = Capture(paint)
        render_frames(app, size=SIZE)
        assert np.array_equal(app.read, app.stored)
        assert tuple(app.read[20, 20]) == (10, 200, 30, 128)


def test_clear_gray_then_clear_alpha_reads_back_as_before():
    def paint():
        kiln.clear(40)  # transparent gray
        kiln.stroke(None)
        kiln.fill(255)
        kiln.circle(15.7, 16.3, 10)
        kiln.clear_alpha()

    app = Capture(paint)
    render_frames(app, size=SIZE)
    assert np.array_equal(app.read, app.stored)
    assert (app.read[..., 3] == 255).all()
    assert tuple(app.read[0, 0]) == (40, 40, 40, 255)
    edge = app.read[..., 0][(app.read[..., 0] > 40) & (app.read[..., 0] < 255)]
    assert len(edge) >= 20  # the edge is the mix of white and gray, kept


def test_a_translucent_background_reads_back_untouched_pixels_as_cleared():
    app = Capture(lambda: scene((0, 50, 100, 77)))
    render_frames(app, size=SIZE)
    assert tuple(app.read[0, 0]) == (0, 50, 100, 77)
    assert tuple(app.read[14, 22]) == (255, 255, 255, 255)  # inside the opaque disc


def test_a_translucent_background_reads_back_the_composite_of_the_edge_exactly():
    def paint():
        kiln.clear(0, 0, 0, 128)
        kiln.stroke(None)
        kiln.fill(255)
        kiln.circle(15.7, 16.3, 10)

    app = Capture(paint)
    render_frames(app, size=SIZE)
    alpha = app.read[..., 3].astype(float) / 255
    edge = (app.read[..., 3] > 130) & (app.read[..., 3] < 254)
    assert edge.sum() >= 20
    coverage = (alpha - 128 / 255) / (1 - 128 / 255)  # the circle's share of the pixel
    expected = 255 * coverage / alpha  # white over black at alpha 128, as straight colour
    assert np.abs(app.read[..., 0][edge] - expected[edge]).max() <= 6


def test_add_over_transparent_black_reads_back_as_an_fbo_does():
    def paint():
        kiln.clear(0, 0, 0, 0)
        kiln.stroke(None)
        kiln.blend(Blend.ADD)
        kiln.fill(200, 120, 40, 255)
        kiln.circle(15.7, 16.3, 10)

    app = Capture(paint)
    render_frames(app, size=SIZE)
    edge = app.read[(app.read[..., 3] > 0) & (app.read[..., 3] < 255)]
    assert len(edge) >= 20
    assert np.abs(edge[:, :3].astype(int) - [200, 120, 40]).max() <= 8


def test_add_over_a_coloured_transparent_background_reads_back_as_stored():
    def paint():
        kiln.clear(40, 0, 0, 0)
        kiln.stroke(None)
        kiln.blend(Blend.ADD)
        kiln.fill(200, 120, 40, 255)
        kiln.circle(15.7, 16.3, 10)

    app = Capture(paint)
    render_frames(app, size=SIZE)
    assert np.array_equal(app.read, app.stored)
