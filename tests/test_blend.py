"""Blend modes, background control and the trails idiom."""

import numpy as np
import pytest

import kiln
from kiln import _state
from kiln.graphics.renderer import SDF
from kiln.graphics.style import BlendMode
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

C = (64, 64)  # circle centre in a 128x128 window


class Sketch(kiln.App):
    """Runs ``fn`` inside draw, on a ``bg`` background."""

    def __init__(self, fn, bg=0):
        self.fn = fn
        self.bg = bg

    def draw(self):
        kiln.background(self.bg)
        self.fn()


def render(fn, bg=0, size=(128, 128)):
    return render_frames(Sketch(fn, bg), frames=1, size=size)


def px(pixels, x=C[0], y=C[1]):
    return tuple(int(c) for c in pixels[y, x])


def near(actual, expected, tol=2):
    return all(abs(a - e) <= tol for a, e in zip(actual, expected, strict=True))


def test_alpha_blending_is_the_default():
    def draw():
        seen.append(kiln.get_style().blend_mode)

    seen = []
    render(draw)
    assert seen == [BlendMode.ALPHA]


def test_alpha_half_opacity_over_black():
    def draw():
        kiln.set_color(255, 255, 255, 128)
        kiln.draw_circle(*C, 30)

    assert near(px(render(draw)), (128, 128, 128, 255))


def test_add_two_half_red_circles_saturate():
    def draw():
        kiln.enable_blend_mode(BlendMode.ADD)
        kiln.set_color(128, 0, 0)
        kiln.draw_circle(*C, 30)
        kiln.draw_circle(*C, 30)

    r, g, b, a = px(render(draw))
    assert r >= 250 and g == 0 and b == 0 and a == 255


def test_add_respects_alpha():
    def draw():
        kiln.enable_blend_mode(BlendMode.ADD)
        kiln.set_color(255, 0, 0, 100)
        kiln.draw_circle(*C, 30)

    assert near(px(render(draw)), (100, 0, 0, 255))


def test_subtract():
    # dst - src * a, per ofEnableBlendMode(OF_BLENDMODE_SUBTRACT).
    def draw():
        kiln.enable_blend_mode(BlendMode.SUBTRACT)
        kiln.set_color(100, 50, 250)
        kiln.draw_circle(*C, 30)

    assert near(px(render(draw, bg=(200))), (100, 150, 0, 255))


def test_multiply():
    # src * dst + dst * (1 - a): src * dst at full alpha.
    def draw():
        kiln.background(200, 100, 50)
        kiln.enable_blend_mode(BlendMode.MULTIPLY)
        kiln.set_color(128, 255, 0)
        kiln.draw_circle(*C, 30)

    assert near(px(render(draw)), (200 * 128 / 255, 100, 0, 255), tol=2)


def test_screen():
    # src * (1 - dst) + dst.
    def draw():
        kiln.background(100, 0, 0)
        kiln.enable_blend_mode(BlendMode.SCREEN)
        kiln.set_color(128, 0, 0)
        kiln.draw_circle(*C, 30)

    r, g, b, a = px(render(draw))
    assert abs(r - (100 + 128 * (1 - 100 / 255))) <= 2 and (g, b, a) == (0, 0, 255)


def test_multiply_has_no_halo_at_the_edge():
    def draw():
        kiln.enable_blend_mode(BlendMode.MULTIPLY)
        kiln.set_color(200)
        kiln.draw_circle(*C, 30)

    pixels = render(draw, bg=100)
    rgb = pixels[:, :, :3].astype(int)
    assert rgb.max() <= 101  # never brighter than dst (100) or src (200)
    ys, xs = np.mgrid[:128, :128]
    dist = np.hypot(xs + 0.5 - C[0], ys + 0.5 - C[1])
    ring = (dist > 28) & (dist < 32)
    assert ring.any() and rgb[ring].max() <= 101
    assert abs(int(rgb[C[1], C[0], 0]) - 78) <= 2


@pytest.mark.parametrize("mode", [BlendMode.ADD, BlendMode.SUBTRACT, BlendMode.SCREEN])
def test_modes_keep_the_target_opaque(mode):
    def draw():
        kiln.enable_blend_mode(mode)
        kiln.set_color(255, 255, 255, 90)
        kiln.draw_circle(*C, 30)

    assert (render(draw, bg=80)[:, :, 3] == 255).all()


def test_disabled_writes_the_colour_unchanged():
    def draw():
        kiln.disable_blend_mode()
        kiln.set_color(10, 200, 30, 128)
        kiln.draw_circle(*C, 30)

    pixels = render(draw, bg=90)
    assert px(pixels) == (10, 200, 30, 128)
    assert px(pixels, 5, 5) == (90, 90, 90, 255)


def test_disabled_circle_edge_is_a_hard_step():
    def draw():
        kiln.disable_blend_mode()
        kiln.set_color(255, 0, 0)
        kiln.draw_circle(*C, 30)

    reds = set(np.unique(render(draw)[:, :, 0]))
    assert reds == {0, 255}


def test_alpha_blending_functions():
    def draw():
        kiln.disable_alpha_blending()
        seen.append(kiln.get_style().blend_mode)
        kiln.enable_alpha_blending()
        seen.append(kiln.get_style().blend_mode)

    seen = []
    render(draw)
    assert seen == [BlendMode.DISABLED, BlendMode.ALPHA]


def test_thin_outline_still_draws_under_disabled():
    # L-2: a 0.5 pt (or thinner) outline used to vanish under DISABLED.
    def draw():
        kiln.disable_blend_mode()
        kiln.no_fill()
        kiln.set_color(255, 0, 0)
        kiln.set_line_width(width)
        kiln.draw_circle(*C, 40)

    for width in (0.2, 0.5, 1.0):
        assert render(draw)[:, :, 0].sum() > 0, width
    width = 0.0
    assert render(draw)[:, :, 0].sum() == 0


@pytest.mark.parametrize(
    "scale,width,y",
    [(0.5, 0.5, 70.0), (0.5, 0.5, 70.5), (0.1, 0.3, 70.0), (1.0, 0.3, 70.0), (1.0, 0.3, 64.5)],
)
def test_thin_line_draws_under_disabled_at_any_scale_and_on_pixel_boundaries(scale, width, y):
    # The threshold is in pixels, and a line straddling two pixels exactly lights both.
    def draw():
        kiln.disable_blend_mode()
        kiln.set_color(255, 0, 0)
        kiln.set_line_width(width)
        kiln.scale(scale)
        kiln.draw_line(10 / scale, y / scale, 110 / scale, y / scale)

    lit_rows = (render(draw)[:, :, 0] > 0).any(axis=1)
    assert 1 <= lit_rows.sum() <= 2
    assert lit_rows[int(y - 0.5) : int(y) + 1].all()


def test_push_pop_style_restores_blend_mode_with_a_segment_break():
    def draw():
        kiln.set_color(128, 0, 0)
        kiln.draw_circle(40, 64, 20)
        kiln.push_style()
        kiln.enable_blend_mode(BlendMode.ADD)
        kiln.draw_circle(40, 64, 20)
        kiln.pop_style()
        kiln.draw_circle(40, 64, 20)
        seen.append([tuple(s[:2]) for s in _state.renderer.segments])
        seen.append(kiln.get_style().blend_mode)

    seen = []
    pixels = render(draw)
    assert seen == [
        [(SDF, BlendMode.ALPHA), (SDF, BlendMode.ADD), (SDF, BlendMode.ALPHA)],
        BlendMode.ALPHA,
    ]
    # The last, opaque ALPHA circle replaces the 255 the ADD pass made; had
    # the ADD pass been drawn last the pixel would be 255.
    assert abs(px(pixels, 40, 64)[0] - 128) <= 2


class Accumulate(kiln.App):
    """Frame 0 clears and draws a circle; later frames draw nothing."""

    def __init__(self, auto):
        self.auto = auto
        self.frame = 0

    def setup(self):
        kiln.set_background_auto(self.auto)

    def draw(self):
        if self.frame == 0:
            kiln.background(0)
            kiln.set_color(255, 0, 0)
            kiln.draw_circle(*C, 20)
        self.frame += 1


def test_background_auto_defaults_on_and_round_trips():
    class Check(kiln.App):
        def setup(self):
            seen.append(kiln.get_background_auto())
            kiln.set_background_auto(False)
            seen.append(kiln.get_background_auto())

    seen = []
    render_frames(Check(), frames=1)
    assert seen == [True, False]


def test_background_auto_off_keeps_frame_one_at_frame_three():
    assert px(render_frames(Accumulate(False), frames=3, size=(128, 128)))[0] == 255


def test_background_auto_on_clears_each_frame():
    pixels = render_frames(Accumulate(True), frames=3, size=(128, 128))
    assert px(pixels)[:3] == (0, 0, 0)  # frame 0's background(0) is the new background


class Trails(kiln.App):
    def draw(self):
        if kiln.get_frame_num() == 0:
            kiln.set_background_auto(False)
            kiln.background(0)
            kiln.set_color(255)
            kiln.draw_circle(*C, 20)
        kiln.set_color(0, 0, 0, 32)
        kiln.draw_rectangle(0, 0, 128, 128)


def test_trails_fade_in_a_decaying_sequence():
    frames = []
    render_frames(Trails(), frames=8, size=(128, 128), on_frame=frames.append)
    values = [int(f[C[1], C[0], 0]) for f in frames]
    expected = [255 * (1 - 32 / 255) ** (i + 1) for i in range(8)]
    assert all(a > b for a, b in zip(values, values[1:], strict=False)), values
    assert all(abs(v - e) <= 3 for v, e in zip(values, expected, strict=True)), (values, expected)
    assert all((f[:, :, 3] == 255).all() for f in frames)


def test_background_color_does_not_clear_but_feeds_the_auto_clear():
    class App(kiln.App):
        def draw(self):
            if kiln.get_frame_num() == 0:
                kiln.background(10)
                kiln.set_color(255, 0, 0)
                kiln.draw_circle(*C, 20)
                kiln.set_background_color(0, 90, 0)
                seen.append(tuple(kiln.get_background_color()))

    seen = []
    pixels = render_frames(App(), frames=2, size=(128, 128))
    assert seen == [(0.0, 90.0, 0.0, 255.0)] or near(seen[0], (0, 90, 0, 255), 1e-3)
    assert px(pixels, 5, 5) == (0, 90, 0, 255)  # frame 1's auto clear


def test_clear_sets_alpha_and_keeps_background_colour():
    def draw():
        kiln.set_color(255, 0, 0)
        kiln.draw_circle(*C, 20)  # erased by the clear
        kiln.clear(0, 50, 100, 77)
        seen.append(tuple(kiln.get_background_color()))

    seen = []
    pixels = render(draw)
    assert px(pixels) == (0, 50, 100, 77)
    assert near(seen[0], (0, 0, 0, 255), 1e-3)


def test_clear_gray_is_transparent_like_of():
    pixels = render(lambda: kiln.clear(40))
    assert px(pixels, 3, 3) == (40, 40, 40, 0)
    assert px(render(lambda: kiln.clear(40, 200)), 3, 3) == (40, 40, 40, 200)
    assert px(render(lambda: kiln.clear(1, 2, 3)), 3, 3) == (1, 2, 3, 255)


def test_clear_alpha_makes_pixels_opaque_and_keeps_earlier_draws():
    def draw():
        kiln.clear(20, 40, 60, 10)
        kiln.disable_blend_mode()
        kiln.set_color(200, 0, 0, 50)
        kiln.draw_circle(*C, 20)
        kiln.clear_alpha()
        kiln.enable_alpha_blending()
        kiln.set_color(0, 255, 0)
        kiln.draw_circle(100, 100, 5)

    pixels = render(draw)
    assert (pixels[:, :, 3] == 255).all()
    assert px(pixels)[:3] == (200, 0, 0)
    assert px(pixels, 3, 3)[:3] == (20, 40, 60)
    assert px(pixels, 100, 100)[:3] == (0, 255, 0)


def test_background_color_set_in_setup_colours_the_first_frame_with_auto_off():
    class App(kiln.App):
        def setup(self):
            kiln.set_background_auto(False)
            kiln.set_background_color(200, 0, 0)

    pixels = render_frames(App(), frames=1, size=(64, 64))
    assert px(pixels, 5, 5) == (200, 0, 0, 255)


def test_resize_clear_uses_the_background_colour_not_the_last_clear():
    renderer = {}

    class App(kiln.App):
        def setup(self):
            kiln.set_background_auto(False)
            kiln.set_background_color(0, 0, 200)
            renderer["r"] = _state.renderer

        def draw(self):
            if kiln.get_frame_num() == 0:
                kiln.clear(40)  # transparent gray
            elif kiln.get_frame_num() == 1:
                r = renderer["r"]
                r.resize(r.size, (r.pixel_size[0] + 2, r.pixel_size[1]))

    pixels = render_frames(App(), frames=2, size=(64, 64))
    assert px(pixels, 5, 5) == (0, 0, 200, 255)


def test_clear_gray_honours_an_alpha_keyword():
    def draw():
        kiln.clear(40, a=100)

    assert px(render(draw)) == (40, 40, 40, 100)
