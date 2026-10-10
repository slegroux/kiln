"""Fbo: allocation, begin/end and its target stack, readback, float formats, lifetime."""

import gc
import warnings

import numpy as np
import pytest

import kiln
from kiln import _state
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

RED = (255, 0, 0, 255)
GREEN = (0, 255, 0, 255)
BLUE = (0, 0, 255, 255)


class Sketch(kiln.App):
    """Runs ``fn`` inside draw on a black background; ``setup_fn`` in setup."""

    def __init__(self, fn, setup_fn=None, update_fn=None):
        self.fn = fn
        self.setup_fn = setup_fn
        self.update_fn = update_fn

    def setup(self):
        if self.setup_fn:
            self.setup_fn(self)

    def update(self):
        if self.update_fn:
            self.update_fn(self)

    def draw(self):
        kiln.background(0)
        self.fn(self)


def render(fn, setup=None, size=(64, 64), frames=1, update=None, **kwargs):
    app = Sketch(fn, setup, update)
    pixels = render_frames(app, frames=frames, size=size, **kwargs)
    return pixels, app


def quadrants(app):
    """Fills a 32x32 Fbo: red top-left, green top-right, blue bottom-left, white bottom-right."""
    with app.fbo:
        kiln.clear(0, 0, 0, 255)
        for color, x, y in [(RED, 0, 0), (GREEN, 16, 0), (BLUE, 0, 16), ((255,) * 4, 16, 16)]:
            kiln.set_color(*color)
            kiln.draw_rectangle(x, y, 16, 16)


def make_fbo(*args, **kwargs):
    def setup(app):
        app.fbo = kiln.Fbo(*args, **kwargs)

    return setup


# --- Drawing into an Fbo and showing it -------------------------------------


def test_a_shape_drawn_into_an_fbo_then_shown_in_the_same_frame_is_upright():
    def draw(app):
        quadrants(app)
        kiln.set_color(255)
        app.fbo.draw(10, 20)
        app.read = app.fbo.read_to_pixels()

    pixels, app = render(draw, make_fbo(32, 32))
    # On screen: the Fbo's top-left corner (red) lands at (10, 20), upright.
    assert tuple(pixels[20 + 4, 10 + 4]) == RED
    assert tuple(pixels[20 + 4, 10 + 20]) == GREEN
    assert tuple(pixels[20 + 20, 10 + 4]) == BLUE
    assert tuple(pixels[20 + 20, 10 + 20]) == (255,) * 4
    # The whole 32x32 block is the Fbo's pixels, exactly, at 1:1.
    assert np.array_equal(pixels[20:52, 10:42], app.read)
    # Read back top row first, like the screen.
    assert app.read.shape == (32, 32, 4) and app.read.dtype == np.uint8
    assert tuple(app.read[0, 0]) == RED and tuple(app.read[31, 0]) == BLUE


def test_fbo_draw_scales_tints_and_follows_rect_mode_like_a_texture():
    def draw(app):
        quadrants(app)
        kiln.set_color(255, 255, 255, 255)
        app.fbo.draw(0, 0, 16, 16)  # half size
        kiln.set_color(255, 0, 0)  # a red tint keeps only the red channel
        kiln.set_rect_mode(kiln.RectMode.CENTER)
        app.fbo.draw(48, 48)

    pixels, _ = render(draw, make_fbo(32, 32))
    assert tuple(pixels[3, 3]) == RED and tuple(pixels[12, 12]) == (255,) * 4
    # Centred on (48, 48): top-left quadrant (red) at (32..48), green tinted black.
    assert tuple(pixels[36, 36]) == RED
    assert tuple(pixels[36, 60, :3]) == (0, 0, 0)
    assert tuple(pixels[60, 60]) == RED  # white tinted red


def test_get_texture_draws_the_fbo_and_is_the_same_object_across_allocations():
    def draw(app):
        quadrants(app)
        kiln.set_color(255)
        texture = app.fbo.get_texture()
        texture.draw(0, 0)
        app.same = texture is app.fbo.get_texture()
        app.size = (texture.width, texture.height, texture.is_allocated())

    pixels, app = render(draw, make_fbo(32, 32))
    assert isinstance(app.fbo.get_texture(), kiln.Texture)
    assert app.same and app.size == (32, 32, True)
    assert tuple(pixels[4, 4]) == RED and tuple(pixels[20, 4]) == BLUE


def test_texture_load_data_writes_into_the_fbo_top_row_first():
    data = np.zeros((8, 8, 4), np.uint8)
    data[..., 3] = 255
    data[:4, :, 0] = 255  # top half red
    data[4:, :, 2] = 255  # bottom half blue

    def draw(app):
        app.fbo.get_texture().load_data(data)
        app.read = app.fbo.read_to_pixels()
        kiln.set_color(255)
        app.fbo.draw(0, 0)
        with pytest.raises(ValueError, match="8x8"):
            app.fbo.get_texture().load_data(np.zeros((4, 4, 4), np.uint8))

    pixels, app = render(draw, make_fbo(8, 8))
    assert np.array_equal(app.read, data)
    assert np.array_equal(pixels[:8, :8], data)


def test_an_fbo_keeps_its_pixels_across_frames_until_cleared():
    def draw(app):
        with app.fbo:
            kiln.set_color(255)
            kiln.draw_circle(8 + 16 * kiln.get_frame_num(), 8, 4)
        kiln.set_color(255)
        app.fbo.draw(0, 0)

    pixels, _ = render(draw, make_fbo(64, 16), frames=3)
    # Every frame's circle is still there: the automatic background clears the window only.
    for i in range(3):
        assert pixels[8, 8 + 16 * i, 0] >= 250
    assert pixels[8, 16, 0] == 0


def test_a_new_fbo_is_transparent_black():
    def draw(app):
        app.read = app.fbo.read_to_pixels()

    _, app = render(draw, make_fbo(4, 4))
    assert not app.read.any()


def test_drawing_into_an_fbo_in_setup_and_update_is_kept():
    def setup(app):
        app.fbo = kiln.Fbo(16, 16)
        app.fbo.clear(255, 0, 0)
        app.second = kiln.Fbo(16, 16)

    def update(app):
        with app.second:
            kiln.clear(0, 255, 0)

    def draw(app):
        kiln.set_color(255)
        app.fbo.draw(0, 0)
        app.second.draw(20, 0)

    pixels, _ = render(draw, setup, update=update, frames=2)
    assert tuple(pixels[8, 8]) == RED and tuple(pixels[8, 28]) == GREEN


# --- begin / end -----------------------------------------------------------


def test_begin_resets_the_matrix_and_end_restores_matrix_and_style():
    def draw(app):
        kiln.translate(30, 30)
        kiln.set_color(0, 0, 255)
        app.fbo.begin()
        app.inside = kiln.get_current_matrix()
        kiln.set_color(255, 0, 0)
        kiln.draw_rectangle(0, 0, 4, 4)  # at the Fbo's own origin
        app.fbo.end()
        app.after = kiln.get_current_matrix()
        app.color = kiln.get_style().color
        app.read = app.fbo.read_to_pixels()

    _, app = render(draw, make_fbo(16, 16))
    assert np.allclose(app.inside, np.eye(3))
    assert np.allclose(app.after[:2, 2], (30, 30))
    assert tuple(app.color) == (0, 0, 255, 255)
    assert tuple(app.read[1, 1]) == RED and not app.read[8, 8].any()


def test_with_block_is_begin_and_end_and_ends_even_when_the_block_raises():
    def draw(app):
        with pytest.raises(ZeroDivisionError), app.fbo:
            kiln.draw_circle(8, 8, 4)
            1 / 0  # noqa: B018
        app.target = _state.renderer.current_target

    _, app = render(draw, make_fbo(16, 16))
    assert app.target is None


def test_nested_fbos_draw_into_the_innermost_and_end_back_out():
    def setup(app):
        app.a = kiln.Fbo(16, 16)
        app.b = kiln.Fbo(16, 16)

    def draw(app):
        r = _state.renderer
        kiln.translate(5, 5)
        with app.a:
            kiln.set_color(255, 0, 0)
            kiln.draw_rectangle(0, 0, 8, 16)
            kiln.translate(2, 0)
            with app.b:
                app.inner = (r.current_target, kiln.get_current_matrix())
                kiln.set_color(0, 255, 0)
                kiln.draw_rectangle(0, 0, 16, 8)
            app.middle = (r.current_target, kiln.get_current_matrix(), kiln.get_style().color)
            kiln.draw_rectangle(6, 0, 10, 16)  # still red: b's style ended with it
        app.outer = (r.current_target, kiln.get_current_matrix())
        app.pa, app.pb = app.a.read_to_pixels(), app.b.read_to_pixels()

    _, app = render(draw, setup)
    assert app.inner[0] is app.b and np.allclose(app.inner[1], np.eye(3))
    assert app.middle[0] is app.a and np.allclose(app.middle[1][:2, 2], (2, 0))
    assert tuple(app.middle[2]) == RED
    assert app.outer[0] is None and np.allclose(app.outer[1][:2, 2], (5, 5))
    assert tuple(app.pa[4, 4]) == RED and tuple(app.pa[4, 12]) == RED
    assert tuple(app.pb[4, 4]) == GREEN and not app.pb[12, 4].any()


def test_end_must_match_the_last_begin():
    def setup(app):
        app.a = kiln.Fbo(8, 8)
        app.b = kiln.Fbo(8, 8)

    def draw(app):
        with pytest.raises(RuntimeError, match="without a matching begin"):
            app.a.end()
        app.a.begin()
        app.b.begin()
        with pytest.raises(RuntimeError, match="begun last"):
            app.a.end()
        app.b.end()
        app.a.end()

    render(draw, setup)


def test_an_fbo_left_begun_warns_at_frame_end_and_the_next_frame_draws_to_the_window():
    def draw(app):
        if kiln.get_frame_num() == 0:
            app.fbo.begin()
        else:
            app.target = _state.renderer.current_target
            kiln.set_color(255)
            kiln.draw_rectangle(0, 0, 8, 8)

    with pytest.warns(RuntimeWarning, match="1 unended Fbo.begin"):
        pixels, app = render(draw, make_fbo(8, 8), frames=2)
    assert app.target is None and pixels[4, 4, 0] >= 250


def test_unpopped_push_matrix_inside_an_fbo_warns_at_end():
    def draw(app):
        with app.fbo:
            kiln.push_matrix()
        app.stack = list(_state.renderer.matrix_stack)

    with pytest.warns(RuntimeWarning, match="push_matrix calls made inside the Fbo"):
        _, app = render(draw, make_fbo(8, 8))
    assert app.stack == []


def test_drawing_an_fbo_into_itself_raises():
    def draw(app):
        with app.fbo:
            with pytest.raises(ValueError, match="feedback loop"):
                app.fbo.draw(0, 0)
            with pytest.raises(ValueError, match="ping-pong"):
                app.fbo.get_texture().draw(0, 0)
            kiln.set_color(255)
            kiln.draw_rectangle(0, 0, 4, 4)  # the Fbo still works afterwards
        app.fbo.draw(0, 0)
        app.read = app.fbo.read_to_pixels()

    pixels, app = render(draw, make_fbo(8, 8))
    assert app.read[1, 1, 0] >= 250 and pixels[1, 1, 0] >= 250


def test_an_outer_fbo_can_be_drawn_into_an_inner_one():
    def setup(app):
        app.a = kiln.Fbo(8, 8)
        app.b = kiln.Fbo(8, 8)

    def draw(app):
        with app.a:
            kiln.clear(255, 0, 0)
            with app.b:
                kiln.set_color(255)
                app.a.draw(0, 0)  # a is begun but not the current target
        app.read = app.b.read_to_pixels()

    _, app = render(draw, setup)
    assert (app.read == RED).all()


# --- Clearing ----------------------------------------------------------------


def test_background_inside_an_fbo_clears_it_and_keeps_the_window_background():
    def draw(app):
        with app.fbo:
            kiln.background(0, 0, 255)
        app.bg = tuple(kiln.get_background_color())
        app.read = app.fbo.read_to_pixels()

    _, app = render(draw, make_fbo(4, 4))
    assert app.bg == (0, 0, 0, 255)
    assert (app.read == BLUE).all()


def test_fbo_clear_works_without_begin_and_defaults_to_transparent_black():
    def draw(app):
        app.fbo.clear(255, 0, 0)
        app.red = app.fbo.read_to_pixels()
        app.fbo.clear()
        app.empty = app.fbo.read_to_pixels()
        app.fbo.clear(128, 200)  # gray, alpha
        app.gray = app.fbo.read_to_pixels()

    _, app = render(draw, make_fbo(4, 4))
    assert (app.red == RED).all() and not app.empty.any()
    assert tuple(app.gray[0, 0]) == (128, 128, 128, 200)


def test_clear_alpha_inside_an_fbo_makes_it_opaque():
    def draw(app):
        with app.fbo:
            kiln.clear(255, 0, 0, 0)
            kiln.clear_alpha()
        app.read = app.fbo.read_to_pixels()

    _, app = render(draw, make_fbo(4, 4))
    assert (app.read == RED).all()


# --- Float formats --------------------------------------------------------------


@pytest.mark.parametrize("fmt", [kiln.TextureFormat.RGBA16F, kiln.TextureFormat.RGBA32F])
def test_a_float_fbo_keeps_values_above_one_and_below_zero(fmt):
    def draw(app):
        with app.fbo:
            kiln.clear(510, -255, 127.5, 255)  # (2, -1, 0.5, 1)
            kiln.set_color(765, -510, 0, 255)  # (3, -2, 0, 1)
            kiln.draw_rectangle(0, 0, 4, 8)
            kiln.enable_blend_mode(kiln.BlendMode.ADD)
            kiln.set_color(255, 255, 255, 255)
            kiln.draw_rectangle(0, 0, 2, 8)  # adds 1 to the left quarter
        app.read = app.fbo.read_to_pixels()

    _, app = render(draw, make_fbo(8, 8, fmt))
    assert app.fbo.format == fmt
    assert app.read.dtype == np.float32 and app.read.shape == (8, 8, 4)
    np.testing.assert_allclose(app.read[0, 6], (2, -1, 0.5, 1), atol=1e-3)
    np.testing.assert_allclose(app.read[0, 3], (3, -2, 0, 1), atol=1e-3)
    np.testing.assert_allclose(app.read[0, 0, :3], (4, -1, 1), atol=1e-3)


def test_float_pixels_load_into_an_fbo_and_read_back_exactly():
    rng = np.random.default_rng(1)
    data = rng.uniform(-5, 5, (6, 10, 4)).astype(np.float32)

    def draw(app):
        app.fbo.get_texture().load_data(data)
        app.read = app.fbo.read_to_pixels()

    _, app = render(draw, make_fbo(10, 6, kiln.TextureFormat.RGBA32F))
    np.testing.assert_array_equal(app.read, data)


def test_ping_pong_between_two_float_fbos_matches_numpy():
    """Three steps of x <- x / 2 + 1/4, on values outside 0-1, by drawing A into B and swapping."""
    rng = np.random.default_rng(7)
    start = rng.uniform(-3, 3, (8, 16, 4)).astype(np.float32)
    start[..., 3] = 1.0

    def setup(app):
        fmt = kiln.TextureFormat.RGBA32F
        app.src, app.dst = kiln.Fbo(16, 8, fmt), kiln.Fbo(16, 8, fmt)
        app.src.get_texture().load_data(start)

    def draw(app):
        for _ in range(3):
            with app.dst:
                kiln.disable_alpha_blending()
                kiln.set_color(127.5)  # tint 0.5: the texel times one half
                app.src.draw(0, 0)
                kiln.enable_blend_mode(kiln.BlendMode.ADD)
                kiln.set_color(63.75, 63.75, 63.75, 255)  # + 0.25
                kiln.draw_rectangle(0, 0, 16, 8)
            app.src, app.dst = app.dst, app.src
        app.result = app.src.read_to_pixels()

    _, app = render(draw, setup)
    expected = start.copy()
    for _ in range(3):
        expected[..., :3] = expected[..., :3] * 0.5 + 0.25
    np.testing.assert_allclose(app.result[..., :3], expected[..., :3], atol=1e-5)


# --- Pixel ratio ---------------------------------------------------------------


def test_at_pixel_ratio_2_an_fbo_is_its_size_in_pixels_and_draws_at_its_size_in_points():
    reads = {}

    def draw(app):
        with app.fbo:
            kiln.clear(0, 0, 0, 255)
            kiln.set_color(255)
            kiln.no_fill()
            kiln.set_line_width(1)
            kiln.draw_circle(10, 10, 6)
        reads[_state.renderer.pixel_size] = app.fbo.read_to_pixels()
        kiln.set_color(255)
        app.fbo.draw(0, 0)

    pixels1, _ = render(draw, make_fbo(20, 20), size=(32, 32))
    pixels2, _ = render(draw, make_fbo(20, 20), size=(32, 32), pixel_ratio=2)
    one, two = reads[(32, 32)], reads[(64, 64)]
    # The same pixels whatever the display: one Fbo unit is one Fbo pixel.
    assert one.shape == two.shape == (20, 20, 4)
    assert np.array_equal(one, two)
    # On screen it covers 20 x 20 points: 40 x 40 pixels at 2x, magnified.
    assert pixels2.shape == (64, 64, 4)
    assert pixels2[20, 4 * 2, 0] > 100  # the circle's left edge, at x = 4 points
    assert pixels2[20, 45, :3].max() == 0  # past the Fbo's 40 pixels
    assert np.array_equal(pixels1[:20, :20], one)


# --- Lifetime -----------------------------------------------------------------------


def test_release_frees_the_fbo_and_keeps_draws_made_before_it():
    def draw(app):
        app.fbo.clear(255, 0, 0)
        kiln.set_color(255)
        app.fbo.draw(0, 0)
        app.fbo.release()  # right after drawing it: the draw is kept
        app.after = (app.fbo.width, app.fbo.height, app.fbo.is_allocated())
        with pytest.warns(RuntimeWarning, match="not allocated"):
            app.fbo.draw(0, 0)
        with pytest.raises(RuntimeError, match="not allocated"):
            app.fbo.begin()
        app.fbo.allocate(4, 4)
        app.again = app.fbo.get_texture().width

    pixels, app = render(draw, make_fbo(8, 8))
    assert app.after == (0, 0, False) and app.again == 4
    assert tuple(pixels[4, 4]) == RED


def test_an_fbo_cannot_be_released_or_reallocated_while_drawn_into():
    def draw(app):
        with app.fbo:
            with pytest.raises(RuntimeError, match="being drawn into"):
                app.fbo.release()
            with pytest.raises(RuntimeError, match="being drawn into"):
                app.fbo.allocate(4, 4)

    render(draw, make_fbo(8, 8))


def test_fbos_need_a_running_app_and_a_valid_size():
    with pytest.raises(RuntimeError, match="running App"):
        kiln.Fbo(4, 4)
    fbo = kiln.Fbo()
    assert fbo.width == 0 and not fbo.is_allocated()
    with pytest.raises(RuntimeError, match="running App"):
        fbo.begin()

    def draw(app):
        with pytest.raises(ValueError, match="1x1"):
            kiln.Fbo().allocate(0, 4)

    render(draw)


def _counts():
    r = _state.renderer
    return (len(r.pipelines), r.pipelines.builds, r.textures.created, len(r.ctx.gc()))


def test_500_frames_of_begin_end_build_nothing_after_the_first():
    counts = []

    def draw(app):
        with app.fbo:
            kiln.clear(0, 0, 0, 255)
            kiln.set_color(255)
            kiln.draw_circle(16, 16, 8)
            kiln.begin_shape()
            for p in [(0, 0), (8, 0), (4, 8)]:
                kiln.vertex(*p)
            kiln.end_shape(True)
            app.image.draw(20, 20)
        kiln.set_color(255)
        app.fbo.draw(0, 0)
        if kiln.get_frame_num() in (2, 499):
            counts.append(_counts())

    def setup(app):
        app.fbo = kiln.Fbo(32, 32)
        app.image = kiln.Texture()
        app.image.load_data(np.full((4, 4, 4), 255, np.uint8))

    pixels, _ = render(draw, setup, frames=500)
    assert counts[0] == counts[1]
    assert pixels[16, 16, 0] >= 250


@pytest.mark.parametrize("mode", ["release", "drop"])
@pytest.mark.slow
def test_100_fbo_create_release_cycles_reuse_one_image_and_its_pipelines(mode):
    counts = []

    def draw(app):
        fbo = kiln.Fbo(24, 24)
        with fbo:
            kiln.set_color(0, 255, 0)
            kiln.draw_rectangle(0, 0, 24, 24)
        kiln.set_color(255)
        fbo.draw(0, 0)
        if mode == "release":
            fbo.release()
        else:
            del fbo
            gc.collect()
        if kiln.get_frame_num() in (5, 104):
            counts.append(_counts())

    pixels, _ = render(draw, frames=105)
    assert counts[0] == counts[1]
    assert tuple(pixels[10, 10]) == GREEN


def test_an_fbo_whose_window_closed_is_unallocated_and_releases_quietly():
    def setup(app):
        app.fbo = kiln.Fbo(4, 4)

    _, app = render(lambda app: None, setup)
    assert not app.fbo.is_allocated()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        app.fbo.release()  # nothing to free any more; no GL call, no warning
    assert app.fbo.width == 0
