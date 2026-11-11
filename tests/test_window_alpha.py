"""Reading the window back over a transparent background: edges stay white, nothing else moves."""

import numpy as np
import pytest
from PIL import Image as PILImage

import kiln
from kiln import _state
from kiln._window import GlfwWindow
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


def fbo_read(paint):
    """What ``paint`` leaves in an Fbo of SIZE, as straight alpha: the reference for the window."""

    class Reference(kiln.App):
        def setup(self):
            self.fbo = kiln.Fbo(*SIZE)

        def draw(self):
            kiln.background(0)
            with self.fbo:
                paint()
            self.read = self.fbo.read()

    app = Reference()
    render_frames(app, size=SIZE)
    return app.read.astype(int)


def test_a_coloured_edge_over_a_translucent_coloured_clear_is_the_composite_by_hand():
    clear, colour = np.array([200, 100, 0]), np.array([250, 40, 10])

    def shape():
        kiln.stroke(None)
        kiln.fill(*colour)
        kiln.circle(15.7, 16.3, 10)

    def paint():
        kiln.clear(*clear, 128)
        shape()

    app = Capture(paint)
    render_frames(app, size=SIZE)
    # the circle's coverage k is the alpha an Fbo gives the same shape over nothing
    k = fbo_read(lambda: (kiln.clear(0), shape())[1])[..., 3:] / 255
    ca = 128 / 255
    alpha = k + ca * (1 - k)  # "over", from the blend equation
    expected = (colour * k + clear * ca * (1 - k)) / alpha  # the straight colour of the composite
    edge = ((k > 0.15) & (k < 0.85))[..., 0]
    assert edge.sum() >= 15
    read = app.read.astype(int)
    assert np.abs(read[..., 3:] - 255 * alpha).max() <= 2
    assert np.abs(read[..., :3][edge] - expected[edge]).max() <= 6
    # a wrong clear term would be off by clear * ca * (1 - k) / alpha, tens of levels here
    wrong = (colour * k) / alpha
    assert np.abs(wrong[edge] - expected[edge]).max() > 30


def test_an_fbo_drawn_to_a_transparent_window_reads_back_as_the_fbo_does():
    class Composite(kiln.App):
        def setup(self):
            self.fbo = kiln.Fbo(*SIZE)

        def draw(self):
            kiln.clear(0)
            with self.fbo:
                kiln.clear(0)
                scene((0, 0, 0, 0))
            self.fbo.draw(0, 0)
            self.layer = self.fbo.read()
            self.read = _state.renderer.read_pixels()
            self.stored = stored(_state.renderer)

    app = Composite()
    render_frames(app, size=SIZE)
    edge = (app.layer[..., 3] > 0) & (app.layer[..., 3] < 255)
    assert edge.sum() >= 20
    assert np.abs(app.read.astype(int) - app.layer.astype(int)).max() <= 3
    assert not np.array_equal(app.read, app.stored)  # the stored edge is premultiplied


def test_trails_over_a_transparent_clear_stay_straight_across_three_frames():
    def stamp(i):
        kiln.stroke(None)
        kiln.fill(255, 255, 255, 100)
        kiln.circle(9.3 + 6 * i, 16.4, 8)

    class Trails(kiln.App):
        frame = 0

        def draw(self):
            stamp(self.frame)
            self.frame += 1
            _state.renderer.flush()
            self.read = _state.renderer.read_pixels()

    class Reference(kiln.App):
        frame = 0

        def setup(self):
            self.fbo = kiln.Fbo(*SIZE)

        def draw(self):
            kiln.background(0)
            with self.fbo:
                stamp(self.frame)
            self.frame += 1
            self.read = self.fbo.read()

    trails, reference = Trails(), Reference()
    # the clear (60, 0, 120, 0) is only drawn over once: the later frames keep the pixels
    render_frames(trails, frames=3, size=SIZE, auto_clear=False, background=(60, 0, 120, 0))
    render_frames(reference, frames=3, size=SIZE)
    layer = reference.read.astype(int)
    overlap = layer[..., 3] > 150  # drawn over twice or more
    assert overlap.sum() >= 10
    assert tuple(trails.read[0, 0]) == (60, 0, 120, 0)
    seen = layer[..., 3] >= 60
    assert np.abs(trails.read.astype(int)[seen] - layer[seen]).max() <= 8


def test_a_clear_after_draws_reads_back_only_what_follows_it():
    def paint():
        kiln.clear(0, 0, 0, 255)  # opaque first: what is drawn before the second clear is gone
        kiln.stroke(None)
        kiln.fill(255)
        kiln.circle(8.4, 8.6, 6)
        kiln.clear(50, 0, 100, 0)
        kiln.fill(0, 200, 255, 180)
        kiln.circle(20.3, 21.2, 7)

    app = Capture(paint)
    render_frames(app, size=SIZE)
    layer = fbo_read(
        lambda: (
            (kiln.clear(0), kiln.stroke(None), kiln.fill(0, 200, 255, 180))
            and kiln.circle(20.3, 21.2, 7)
        )
    )
    read = app.read.astype(int)
    assert tuple(read[8, 8]) == (50, 0, 100, 0)  # the first circle was erased, the clear is back
    touched = layer[..., 3] >= 60
    assert touched.sum() >= 20
    assert np.abs(read[touched] - layer[touched]).max() <= 8


def test_an_opaque_clear_after_draws_over_a_transparent_one_reads_back_as_stored():
    def paint():
        kiln.clear(0)
        kiln.stroke(None)
        kiln.fill(255)
        kiln.circle(8.4, 8.6, 6)
        kiln.clear(30, 60, 90)
        kiln.fill(255, 255, 255, 140)
        kiln.circle(20.3, 21.2, 7)

    app = Capture(paint)
    render_frames(app, size=SIZE)
    assert np.array_equal(app.read, app.stored)
    assert (app.read[..., 3] == 255).all()


def test_a_resize_between_frames_reads_back_the_new_size_straight():
    class Disc(kiln.App):
        def setup(self):
            kiln.window.background = (200, 100, 0, 0)

        def draw(self):
            kiln.stroke(None)
            kiln.fill(255)
            w, h = _state.renderer.size
            kiln.circle(w / 2 + 0.3, h / 2 + 0.7, 9)

    window = GlfwWindow(64, 48, visible=False, vsync=False, pixel_ratio=1.0)
    try:
        app = Disc()
        reads = []
        window.loop(app, frames=1)
        reads.append(window.renderer.read_pixels())
        window.renderer.resize((40, 30), (40, 30))
        window.loop(app, frames=1)
        reads.append(window.renderer.read_pixels())
    finally:
        window.close()
    for pixels, shape in zip(reads, ((48, 64, 4), (30, 40, 4)), strict=True):
        assert pixels.shape == shape
        assert tuple(pixels[0, 0]) == (200, 100, 0, 0)  # untouched: the clear as stored
        edge = pixels[(pixels[..., 3] >= 64) & (pixels[..., 3] < 255)]
        assert len(edge) >= 10
        assert edge[:, :3].min() >= 250  # white at every coverage


@pytest.mark.parametrize("clear", [(0, 0, 0, 0), (40, 40, 40, 0), (30, 60, 90, 255)])
def test_a_replace_draw_in_the_overlay_reads_back_as_it_was_stored(clear):
    class Overlay(kiln.App):
        def draw(self):
            kiln.clear(*clear)
            kiln.stroke(None)
            kiln.fill(255)
            kiln.circle(8.2, 8.7, 6)
            r = _state.renderer
            r.begin_overlay()
            kiln.blend(Blend.REPLACE)
            kiln.fill(10, 200, 30, 128)
            kiln.rect(16, 16, 10, 10)
            r.end_overlay()
            w, h = r.pixel_size
            raw = r._screen.image.read(size=(w, h), offset=(0, 0))
            self.stored = np.frombuffer(raw, np.uint8).reshape(h, w, 4)[::-1]
            self.shown = r.read_pixels(overlay=True)
            self.canvas = r.read_pixels()

    app = Overlay()
    render_frames(app, size=SIZE)
    assert np.array_equal(app.shown, app.stored)
    assert tuple(app.shown[20, 20]) == (10, 200, 30, 128)
    if clear[3] == 0:  # the canvas has no panel, so it still reads back straight
        edge = app.canvas[(app.canvas[..., 3] >= 64) & (app.canvas[..., 3] < 255)]
        assert len(edge) >= 10
        assert edge[:, :3].min() >= 250
