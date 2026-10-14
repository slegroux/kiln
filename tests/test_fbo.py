"""Fbo: allocation, `with fbo:` and its target stack, readback, float formats, lifetime."""

import contextlib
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
            kiln.fill(*color)
            kiln.rect(x, y, 16, 16)


def make_fbo(*args, **kwargs):
    def setup(app):
        app.fbo = kiln.Fbo(*args, **kwargs)

    return setup


# --- Drawing into an Fbo and showing it -------------------------------------


def test_a_shape_drawn_into_an_fbo_then_shown_in_the_same_frame_is_upright():
    def draw(app):
        quadrants(app)
        kiln.tint(255)
        app.fbo.draw(10, 20)
        app.read = app.fbo.read()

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
        kiln.tint(255, 255, 255, 255)
        app.fbo.draw(0, 0, 16, 16)  # half size
        kiln.tint(255, 0, 0)  # a red tint keeps only the red channel
        kiln.rect_mode(kiln.RectMode.CENTER)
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
        kiln.tint(255)
        texture = app.fbo.texture
        texture.draw(0, 0)
        app.same = texture is app.fbo.texture
        app.size = (texture.width, texture.height, texture.allocated)

    pixels, app = render(draw, make_fbo(32, 32))
    assert isinstance(app.fbo.texture, kiln.Texture)
    assert app.same and app.size == (32, 32, True)
    assert tuple(pixels[4, 4]) == RED and tuple(pixels[20, 4]) == BLUE


def test_texture_load_data_writes_into_the_fbo_top_row_first():
    data = np.zeros((8, 8, 4), np.uint8)
    data[..., 3] = 255
    data[:4, :, 0] = 255  # top half red
    data[4:, :, 2] = 255  # bottom half blue

    def draw(app):
        app.fbo.texture.upload(data)
        app.read = app.fbo.read()
        kiln.fill(255)
        kiln.tint(255)
        app.fbo.draw(0, 0)
        with pytest.raises(ValueError, match="8x8"):
            app.fbo.texture.upload(np.zeros((4, 4, 4), np.uint8))

    pixels, app = render(draw, make_fbo(8, 8))
    assert np.array_equal(app.read, data)
    assert np.array_equal(pixels[:8, :8], data)


def test_an_fbo_keeps_its_pixels_across_frames_until_cleared():
    def draw(app):
        with app.fbo:
            kiln.fill(255)
            kiln.circle(8 + 16 * kiln.clock.frame, 8, 4)
        kiln.tint(255)
        app.fbo.draw(0, 0)

    pixels, _ = render(draw, make_fbo(64, 16), frames=3)
    # Every frame's circle is still there: the automatic background clears the window only.
    for i in range(3):
        assert pixels[8, 8 + 16 * i, 0] >= 250
    assert pixels[8, 16, 0] == 0


def test_a_new_fbo_is_transparent_black():
    def draw(app):
        app.read = app.fbo.read()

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
        kiln.tint(255)
        app.fbo.draw(0, 0)
        app.second.draw(20, 0)

    pixels, _ = render(draw, setup, update=update, frames=2)
    assert tuple(pixels[8, 8]) == RED and tuple(pixels[8, 28]) == GREEN


# --- with fbo: ---------------------------------------------------------------


def test_with_fbo_resets_the_matrix_and_restores_matrix_and_style():
    def draw(app):
        kiln.translate(30, 30)
        kiln.fill(0, 0, 255)
        with app.fbo:
            app.inside = kiln.current_matrix()
            kiln.fill(255, 0, 0)
            kiln.rect(0, 0, 4, 4)  # at the Fbo's own origin
        app.after = kiln.current_matrix()
        app.color = kiln.current_style().fill
        app.read = app.fbo.read()

    _, app = render(draw, make_fbo(16, 16))
    assert np.allclose(app.inside, np.eye(3))
    assert np.allclose(app.after[:2, 2], (30, 30))
    assert tuple(app.color) == (0, 0, 255, 255)
    assert tuple(app.read[1, 1]) == RED and not app.read[8, 8].any()


def test_with_block_is_begin_and_end_and_ends_even_when_the_block_raises():
    def draw(app):
        with pytest.raises(ZeroDivisionError), app.fbo:
            kiln.circle(8, 8, 4)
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
            kiln.fill(255, 0, 0)
            kiln.rect(0, 0, 8, 16)
            kiln.translate(2, 0)
            with app.b:
                app.inner = (r.current_target, kiln.current_matrix())
                kiln.fill(0, 255, 0)
                kiln.rect(0, 0, 16, 8)
            app.middle = (r.current_target, kiln.current_matrix(), kiln.current_style().fill)
            kiln.rect(6, 0, 10, 16)  # still red: b's style ended with it
        app.outer = (r.current_target, kiln.current_matrix())
        app.pa, app.pb = app.a.read(), app.b.read()

    _, app = render(draw, setup)
    assert app.inner[0] is app.b and np.allclose(app.inner[1], np.eye(3))
    assert app.middle[0] is app.a and np.allclose(app.middle[1][:2, 2], (2, 0))
    assert tuple(app.middle[2]) == RED
    assert app.outer[0] is None and np.allclose(app.outer[1][:2, 2], (5, 5))
    assert tuple(app.pa[4, 4]) == RED and tuple(app.pa[4, 12]) == RED
    assert tuple(app.pb[4, 4]) == GREEN and not app.pb[12, 4].any()


def test_an_exit_stack_must_end_fbos_inside_out():
    # ``with`` can't get this wrong; an ExitStack (a scope spanning methods) can.
    def setup(app):
        app.a = kiln.Fbo(8, 8)
        app.b = kiln.Fbo(8, 8)

    def draw(app):
        with pytest.raises(RuntimeError, match="not being drawn into"):
            app.a.__exit__(None, None, None)
        outer = contextlib.ExitStack()
        outer.enter_context(app.a)
        with app.b:
            with pytest.raises(RuntimeError, match=r"^with fbo: the Fbos must end in the reverse"):
                outer.close()
        app.a.__exit__(None, None, None)  # the failed close used up its callback

    render(draw, setup)


def test_an_fbo_left_open_warns_at_frame_end_and_the_next_frame_draws_to_the_window():
    def draw(app):
        if kiln.clock.frame == 0:
            app.stack = contextlib.ExitStack()
            app.stack.enter_context(app.fbo)  # never closed
        else:
            app.target = _state.renderer.current_target
            kiln.fill(255)
            kiln.rect(0, 0, 8, 8)

    with pytest.warns(RuntimeWarning, match="inside 1 `with fbo:` scopes"):
        pixels, app = render(draw, make_fbo(8, 8), frames=2)
    assert app.target is None and pixels[4, 4, 0] >= 250


def test_drawing_an_fbo_into_itself_raises():
    def draw(app):
        with app.fbo:
            with pytest.raises(ValueError, match="feedback loop"):
                app.fbo.draw(0, 0)
            with pytest.raises(ValueError, match="ping-pong"):
                app.fbo.texture.draw(0, 0)
            kiln.fill(255)
            kiln.tint(255)
            kiln.rect(0, 0, 4, 4)  # the Fbo still works afterwards
        app.fbo.draw(0, 0)
        app.read = app.fbo.read()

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
                kiln.tint(255)
                app.a.draw(0, 0)  # a is open but not the current target
        app.read = app.b.read()

    _, app = render(draw, setup)
    assert (app.read == RED).all()


# --- Clearing ----------------------------------------------------------------


def test_background_inside_an_fbo_clears_it_and_keeps_the_window_background():
    def draw(app):
        with app.fbo:
            kiln.background(0, 0, 255)
        app.bg = tuple(kiln.window.background)
        app.read = app.fbo.read()

    _, app = render(draw, make_fbo(4, 4))
    assert app.bg == (0, 0, 0, 255)
    assert (app.read == BLUE).all()


def test_fbo_clear_works_without_begin_and_defaults_to_transparent_black():
    def draw(app):
        app.fbo.clear(255, 0, 0)
        app.red = app.fbo.read()
        app.fbo.clear()
        app.empty = app.fbo.read()
        app.fbo.clear(128, 200)  # gray, alpha
        app.gray = app.fbo.read()

    _, app = render(draw, make_fbo(4, 4))
    assert (app.red == RED).all() and not app.empty.any()
    assert tuple(app.gray[0, 0]) == (128, 128, 128, 200)


def test_clear_alpha_inside_an_fbo_makes_it_opaque_over_black():
    # The Fbo stores premultiplied colour, so half-transparent red made opaque
    # is half red: the colour as it showed over black.
    def draw(app):
        with app.fbo:
            kiln.clear(255, 0, 0, 128)
            kiln.clear_alpha()
        app.read = app.fbo.read()

    _, app = render(draw, make_fbo(4, 4))
    assert (np.abs(app.read.astype(int) - (128, 0, 0, 255)) <= 1).all()


# --- Float formats --------------------------------------------------------------


@pytest.mark.parametrize("fmt", [kiln.TextureFormat.RGBA16F, kiln.TextureFormat.RGBA32F])
def test_a_float_fbo_keeps_values_above_one_and_below_zero(fmt):
    def draw(app):
        with app.fbo:
            kiln.clear(510, -255, 127.5, 255)  # (2, -1, 0.5, 1)
            kiln.fill(765, -510, 0, 255)  # (3, -2, 0, 1)
            kiln.rect(0, 0, 4, 8)
            kiln.blend(kiln.Blend.ADD)
            kiln.fill(255, 255, 255, 255)
            kiln.rect(0, 0, 2, 8)  # adds 1 to the left quarter
        app.read = app.fbo.read()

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
        app.fbo.texture.upload(data)
        app.read = app.fbo.read()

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
        app.src.texture.upload(start)

    def draw(app):
        for _ in range(3):
            with app.dst:
                kiln.blend(kiln.Blend.REPLACE)
                kiln.tint(127.5)  # tint 0.5: the texel times one half
                app.src.draw(0, 0)
                kiln.blend(kiln.Blend.ADD)
                kiln.fill(63.75, 63.75, 63.75, 255)  # + 0.25
                kiln.rect(0, 0, 16, 8)
            app.src, app.dst = app.dst, app.src
        app.result = app.src.read()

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
            kiln.fill(255)
            kiln.fill(None)
            kiln.stroke(255)
            kiln.stroke(width=1)
            kiln.circle(10, 10, 6)
        reads[_state.renderer.pixel_size] = app.fbo.read()
        kiln.tint(255)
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
        kiln.fill(255)
        kiln.tint(255)
        app.fbo.draw(0, 0)
        app.fbo.release()  # right after drawing it: the draw is kept
        app.after = (app.fbo.width, app.fbo.height, app.fbo.allocated)
        with pytest.warns(RuntimeWarning, match="not allocated"):
            app.fbo.draw(0, 0)
        with pytest.raises(RuntimeError, match="not allocated"), app.fbo:
            pass
        app.fbo.allocate(4, 4)
        app.again = app.fbo.texture.width

    pixels, app = render(draw, make_fbo(8, 8))
    assert app.after == (0, 0, False) and app.again == 4
    assert tuple(pixels[4, 4]) == RED


def test_an_unallocated_fbo_warns_naming_the_fbo_draws_nothing_and_reads_empty():
    # The one rule for Textures and Fbos (L2): drawing or reading one that isn't
    # allocated warns, naming its class and the call, and does nothing.
    def draw(app):
        fbo = kiln.Fbo()
        with pytest.warns(RuntimeWarning, match=r"^Fbo\.draw\(\): the Fbo is not allocated"):
            fbo.draw(0, 0, 8, 8)
        with pytest.warns(RuntimeWarning, match=r"^Fbo\.read\(\): the Fbo is not"):
            app.read = fbo.read()
        texture = fbo.texture
        for call in (lambda: texture.draw(0, 0, 8, 8), texture.__enter__, texture.read):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                call()
            message = str(caught[0].message)
            assert len(caught) == 1 and message.startswith(("Fbo.", "with fbo.")), caught
            assert "Texture" not in message
        texture.__exit__(None, None, None)
        with pytest.raises(RuntimeError, match=r"^with fbo: the Fbo is not allocated"), fbo:
            pass  # nothing to draw into

    pixels, app = render(draw, size=(8, 8))
    assert app.read.shape == (0, 0, 4) and app.read.dtype == np.uint8
    assert pixels[..., :3].max() == 0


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
    assert fbo.width == 0 and not fbo.allocated
    with pytest.raises(RuntimeError, match="running App"), fbo:
        pass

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
            kiln.fill(255)
            kiln.tint(255)
            kiln.circle(16, 16, 8)
            with kiln.shape(close=True):
                for p in [(0, 0), (8, 0), (4, 8)]:
                    kiln.vertex(*p)
            app.image.draw(20, 20)
        kiln.tint(255)
        app.fbo.draw(0, 0)
        if kiln.clock.frame in (2, 499):
            counts.append(_counts())

    def setup(app):
        app.fbo = kiln.Fbo(32, 32)
        app.image = kiln.Texture()
        app.image.upload(np.full((4, 4, 4), 255, np.uint8))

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
            kiln.fill(0, 255, 0)
            kiln.rect(0, 0, 24, 24)
        kiln.fill(255)
        kiln.tint(255)
        fbo.draw(0, 0)
        if mode == "release":
            fbo.release()
        else:
            del fbo  # reference counting alone frees it: no cycle with its texture
        if kiln.clock.frame in (5, 104):
            counts.append(_counts())

    pixels, _ = render(draw, frames=105)
    assert counts[0] == counts[1]
    assert tuple(pixels[10, 10]) == GREEN


def test_a_collected_fbo_gives_its_image_back_to_the_pool():
    seen = {}

    def setup(app):
        app.fbo = kiln.Fbo(24, 24)

    def draw(app):
        frame = kiln.clock.frame
        if frame == 0:
            quadrants_24(app.fbo)
            app.fbo.draw(0, 0)
        elif frame == 1:
            seen["slot"] = app.fbo._slot
            del app.fbo
            gc.collect()
            seen["collected"] = seen["slot"] in _state.renderer.textures._collected
        elif frame == 2:
            fbo = kiln.Fbo(24, 24)
            quadrants_24(fbo)
            seen["reused"] = fbo._slot is seen["slot"]
            seen["created"] = _state.renderer.textures.created

    def quadrants_24(fbo):
        with fbo:
            kiln.fill(0, 255, 0)
            kiln.rect(0, 0, 24, 24)

    render(draw, setup, frames=3)
    assert seen["slot"] is not None
    assert seen["collected"]  # the finaliser queues the image, with no GL call
    assert seen["reused"]  # the next frame's Fbo of that size takes it back
    assert seen["created"] == 1


def test_an_fbo_whose_window_closed_is_unallocated_and_releases_quietly():
    def setup(app):
        app.fbo = kiln.Fbo(4, 4)

    _, app = render(lambda app: None, setup)
    assert not app.fbo.allocated
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        app.fbo.release()  # nothing to free any more; no GL call, no warning
    assert app.fbo.width == 0


# --- Premultiplied colour ------------------------------------------------


def _scene(target):
    """A 50%-alpha red rectangle and an anti-aliased blue circle and ring."""
    with target:
        kiln.clear(0)
        kiln.fill(255, 0, 0, 128)
        kiln.rect(2, 2, 28, 28)
        kiln.fill(0, 0, 255)
        kiln.circle(46.3, 16.2, 10.4)
        kiln.fill(0, 160, 0, 200)
        kiln.fill(None)
        kiln.stroke(0, 160, 0, 200)
        kiln.stroke(width=1.5)
        kiln.circle(16.4, 15.8, 9.3)
        kiln.fill(0, 160, 0, 200)
        kiln.stroke(None)


def test_a_semi_transparent_scene_through_a_transparent_fbo_matches_the_direct_draw():
    def direct(app):
        kiln.background(255)
        kiln.fill(255, 0, 0, 128)
        kiln.rect(2, 2, 28, 28)
        kiln.fill(0, 0, 255)
        kiln.circle(46.3, 16.2, 10.4)
        kiln.fill(0, 160, 0, 200)
        kiln.fill(None)
        kiln.stroke(0, 160, 0, 200)
        kiln.stroke(width=1.5)
        kiln.circle(16.4, 15.8, 9.3)
        kiln.fill(0, 160, 0, 200)
        kiln.stroke(None)

    def through_fbo(app):
        kiln.background(255)
        _scene(app.fbo)
        kiln.tint(255)
        app.fbo.draw(0, 0)

    expected, _ = render(direct, size=(64, 32))
    pixels, _ = render(through_fbo, make_fbo(64, 32), size=(64, 32))
    diff = np.abs(pixels.astype(int) - expected.astype(int))
    assert tuple(expected[16, 16]) == (255, 127, 127, 255)  # really half transparent
    assert diff.max() <= 1, np.argwhere(diff > 1)[:5]


def test_an_fbo_texture_on_a_mesh_is_composited_like_the_direct_draw():
    def setup(app):
        app.fbo = kiln.Fbo(32, 32)
        app.mesh = kiln.Mesh(
            vertices=[(0, 0), (32, 0), (32, 32), (0, 32)], indices=[0, 1, 2, 0, 2, 3]
        )
        app.mesh.tex_coords = [(0, 0), (1, 0), (1, 1), (0, 1)]

    def draw(app):
        kiln.background(255)
        with app.fbo:
            kiln.clear(0)
            kiln.fill(255, 0, 0, 128)
            kiln.rect(0, 0, 32, 32)
        kiln.tint(255)
        with app.fbo.texture:
            app.mesh.draw()

    pixels, _ = render(draw, setup, size=(32, 32))
    assert (np.abs(pixels[16, 16].astype(int) - (255, 127, 127, 255)) <= 1).all()


def test_read_to_pixels_of_an_rgba8_fbo_is_straight_alpha_and_load_data_round_trips():
    data = np.zeros((4, 4, 4), np.uint8)
    data[...] = (255, 64, 0, 128)

    def draw(app):
        with app.fbo:
            kiln.clear(0)
            kiln.fill(255, 0, 0, 128)
            kiln.rect(0, 0, 4, 4)
            app.grab = kiln.Image()
            app.grab.grab_screen(0, 0, 4, 4)
        app.read = app.fbo.read()
        app.fbo.texture.upload(data)
        app.loaded = app.fbo.read()

    _, app = render(draw, make_fbo(4, 4))
    assert tuple(app.read[1, 1]) == (255, 0, 0, 128)
    assert tuple(app.grab.pixels[1, 1]) == (255, 0, 0, 128)
    assert (np.abs(app.loaded.astype(int) - data) <= 1).all()


def test_save_screen_inside_an_fbo_writes_straight_alpha(tmp_path):
    from PIL import Image as PILImage

    path = tmp_path / "fbo.png"

    def draw(app):
        with app.fbo:
            kiln.clear(0)
            kiln.fill(0, 0, 255, 64)
            kiln.rect(0, 0, 4, 4)
            kiln.save_screen(path)

    render(draw, make_fbo(4, 4))
    assert PILImage.open(path).convert("RGBA").getpixel((1, 1)) == (0, 0, 255, 64)


@pytest.mark.parametrize("passes", [1, 6])
def test_a_float_glow_keeps_its_value_through_alpha_composites(passes):
    def setup(app):
        fmt = kiln.TextureFormat.RGBA32F
        app.a, app.b = kiln.Fbo(8, 8, fmt), kiln.Fbo(8, 8, fmt)

    def draw(app):
        with app.a:
            kiln.clear(0)
            kiln.fill(10 * 255, 10 * 255, 10 * 255, 128)  # a glow of 10 at about 50%
            kiln.rect(0, 0, 8, 8)
        app.stored = app.a.read()[4, 4].copy()
        src, dst = app.a, app.b
        for _ in range(passes):
            with dst:
                kiln.clear(0)
                kiln.fill(255)
                src.draw(0, 0)
            src, dst = dst, src
        app.after = src.read()[4, 4]

    _, app = render(draw, setup)
    alpha = 128 / 255
    assert np.allclose(app.stored, (10 * alpha,) * 3 + (alpha,), atol=1e-4)
    assert np.allclose(app.after, app.stored, atol=1e-4)


def test_disabled_copies_fbo_texels_unchanged_alpha_included():
    value = (10.0, -10.0, 0.1, 0.25)

    def setup(app):
        fmt = kiln.TextureFormat.RGBA32F
        app.a, app.b = kiln.Fbo(4, 4, fmt), kiln.Fbo(4, 4, fmt)
        app.a.texture.upload(np.full((4, 4, 4), value, np.float32))

    def draw(app):
        with app.b:
            kiln.blend(kiln.Blend.REPLACE)
            kiln.tint(255)
            app.a.draw(0, 0)
        app.read = app.b.read()

    _, app = render(draw, setup)
    assert np.allclose(app.read, value, atol=1e-6)


def test_a_texture_given_a_former_fbo_image_is_drawn_as_straight_alpha():
    pixels = np.zeros((16, 16, 4), np.uint8)
    pixels[...] = (128, 0, 0, 128)  # read as premultiplied, it would be full red

    def draw(app):
        kiln.background(255)
        kiln.fill(255)
        kiln.tint(255)
        if kiln.clock.frame == 0:
            fbo = kiln.Fbo(16, 16)
            fbo.clear(0, 0, 255)
            fbo.draw(0, 0)  # builds the TEX pipeline of its image, premultiplied
            app.slot = fbo._slot
            fbo.release()
        else:
            app.texture = kiln.Texture()
            app.texture.upload(pixels)
            app.texture.draw(0, 0)  # the same image and pipeline, now straight

    out, app = render(draw, frames=2, size=(16, 16))
    assert app.texture._slot is app.slot
    assert (np.abs(out[8, 8].astype(int) - (191, 127, 127, 255)) <= 1).all()


# --- Lifecycle ------------------------------------------------


def test_a_dropped_fbo_is_freed_without_the_cyclic_gc_and_its_texture_keeps_it_alive():
    import weakref

    def draw(app):
        gc.disable()
        try:
            fbo = kiln.Fbo(8, 8)
            ref = weakref.ref(fbo)
            texture = fbo.texture
            del fbo
            app.alive_with_texture = ref() is not None and texture.allocated
            del texture
            app.freed = ref() is None
        finally:
            gc.enable()

    _, app = render(draw)
    assert app.alive_with_texture and app.freed


def test_fbo_texture_settings_outlive_the_texture_object():
    def setup(app):
        app.fbo = kiln.Fbo(2, 2)
        app.fbo.texture.filter = kiln.TextureFilter.NEAREST
        app.fbo.texture.anchor = (0.5, 0.5)
        app.fbo.texture.upload(np.array([[RED, GREEN], [BLUE, (255,) * 4]], np.uint8))

    def draw(app):
        gc.collect()  # no view of the Fbo's texture is left
        kiln.tint(255)
        app.fbo.draw(32, 32, 32, 32)  # centred by the anchor, magnified NEAREST

    pixels, _ = render(draw, setup)
    assert tuple(pixels[17, 17]) == RED and tuple(pixels[30, 46]) == GREEN
    assert tuple(pixels[46, 17]) == BLUE


@pytest.mark.slow
def test_500_frames_of_mixed_fbos_dropped_without_release_build_nothing_new():
    sizes = [(24, 24), (64, 32), (100, 75), (17, 300)]
    formats = [kiln.TextureFormat.RGBA8, kiln.TextureFormat.RGBA32F]
    counts = {}

    def setup(app):
        app.tex = kiln.Texture()
        app.tex.upload(np.full((4, 4, 4), 255, np.uint8))
        app.mesh = kiln.Mesh(vertices=[(0, 0), (10, 0), (5, 10)])
        app.mesh.tex_coords = [(0, 0), (1, 0), (0.5, 1)]

    def draw(app):
        n = kiln.clock.frame
        fbo = kiln.Fbo(*sizes[n % len(sizes)], formats[(n // len(sizes)) % len(formats)])
        with fbo:
            kiln.clear(0, 0, 0, 255)
            kiln.fill(255)
            kiln.tint(255)
            kiln.circle(8, 8, 6)
            app.tex.draw(2, 2)
            with app.tex:
                app.mesh.draw()
        kiln.fill(255)
        kiln.tint(255)
        fbo.draw(0, 0, 20, 20)
        with fbo.texture:
            app.mesh.draw()
        fbo.texture.draw(30, 0, 8, 8, source=(0, 0))
        del fbo
        if n in (2 * len(sizes) * len(formats), 499):
            r = _state.renderer
            counts[n] = (r.pipelines.builds, r.textures.created, len(r.ctx.gc()))

    gc.disable()  # reference counting alone must free every Fbo
    try:
        render(draw, setup, frames=500)
    finally:
        gc.enable()
    first, last = counts.values()
    assert first == last


@pytest.mark.parametrize("with_fbo_draw", [False, True])
def test_window_draws_in_update_are_kept_with_the_automatic_background_off(with_fbo_draw):
    class App(kiln.App):
        def setup(self):
            kiln.window.auto_clear = False
            kiln.background(0)
            kiln.fill(0, 0, 255)
            kiln.rect(20, 0, 8, 8)  # a window draw in setup
            self.fbo = kiln.Fbo(4, 4)

        def update(self):
            if kiln.clock.frame == 1:
                kiln.fill(255, 0, 0)
                kiln.rect(0, 0, 8, 8)
                if with_fbo_draw:
                    with self.fbo:
                        kiln.rect(0, 0, 2, 2)

        def draw(self):
            pass

    pixels = render_frames(App(), frames=3, size=(32, 32))
    assert tuple(pixels[4, 4]) == RED and tuple(pixels[4, 24]) == BLUE


def test_an_fbo_left_open_is_ended_before_the_next_update_and_events():
    def update(app):
        if kiln.clock.frame == 1:
            app.target = _state.renderer.current_target
            app.matrix = _state.renderer.matrix
            app.color = kiln.current_style().fill
            app.fbo.allocate(8, 8)  # not "being drawn into"

    def draw(app):
        if kiln.clock.frame == 0:
            kiln.fill(0, 255, 0)
            kiln.translate(3, 3)
            app.stack = contextlib.ExitStack()
            app.stack.enter_context(app.fbo)  # never closed
            kiln.fill(255, 0, 0)

    with pytest.warns(RuntimeWarning, match="inside 1 `with fbo:` scopes"):
        _, app = render(draw, make_fbo(8, 8), update=update, frames=2)
    assert app.target is None
    assert app.matrix[4:] == (3, 3) and tuple(app.color[:3]) == (0, 255, 0)


def test_with_block_raising_unwinds_inner_begins_and_keeps_the_original_exception():
    def setup(app):
        app.a, app.b = kiln.Fbo(8, 8), kiln.Fbo(8, 8)

    def draw(app):
        try:
            with app.a:
                contextlib.ExitStack().enter_context(app.b)  # entered, never closed
                raise KeyError("user error")
        except KeyError as error:
            app.error = error
        r = _state.renderer
        app.state = (len(r.target_stack), r.current_target)
        kiln.fill(255)
        kiln.rect(0, 0, 4, 4)  # lands on the window

    pixels, app = render(draw, setup)
    assert app.error.args == ("user error",) and app.error.__context__ is None
    assert app.state == (0, None) and pixels[2, 2, 0] >= 250
