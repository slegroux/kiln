"""Bitmap text: the glyph kind in the SDF batch, font8x8 pixel for pixel."""

import numpy as np
import pytest

import kiln
from kiln import _state
from kiln.graphics.bitmap_font import FONT_8X8
from kiln.graphics.renderer import FLOATS_PER_INSTANCE, KIND_GLYPH
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu


class Sketch(kiln.App):
    def __init__(self, fn):
        self.fn = fn

    def draw(self):
        kiln.background(0)
        self.fn()


def render(fn, size=(128, 96)):
    return render_frames(Sketch(fn), frames=1, size=size)


def glyph_bits(ch):
    """The font8x8 bitmap of ``ch`` as an 8x8 boolean array."""
    rows = FONT_8X8[ord(ch) * 8 : ord(ch) * 8 + 8]
    return np.array([[(b >> c) & 1 for c in range(8)] for b in rows], dtype=bool)


def lit(pixels, x0=0, y0=0, x1=None, y1=None):
    """Boolean mask of non-black pixels in a region."""
    return pixels[y0:y1, x0:x1, :3].max(axis=2) > 128


def test_a_matches_font_pixel_for_pixel():
    # y = 40 is the baseline, so the 8x8 cell spans rows 32..39.
    pixels = render(lambda: (kiln.set_color(255), kiln.draw_bitmap_string("A", 16, 40)))
    region = pixels[32:40, 16:24, :3]
    expected = glyph_bits("A")
    assert expected.any()
    assert (region[..., 0][expected] >= 250).all()
    assert (region[..., 0][~expected] <= 5).all()
    # white on black: all channels agree, nothing outside the cell
    assert (region[..., 0] == region[..., 1]).all()
    mask = lit(pixels)
    mask[32:40, 16:24] = False
    assert not mask.any()


def test_every_printable_glyph_matches():
    def draw():
        kiln.set_color(255)
        for i in range(95):
            kiln.draw_bitmap_string(chr(32 + i), 8 * (i % 16), 16 + 16 * (i // 16))

    pixels = render(draw, size=(128, 128))
    for i in range(95):
        x, top = 8 * (i % 16), 8 + 16 * (i // 16)
        got = lit(pixels, x, top, x + 8, top + 8)
        assert (got == glyph_bits(chr(32 + i))).all(), chr(32 + i)


def test_multiline_spacing():
    def draw():
        kiln.set_color(255)
        kiln.draw_bitmap_string("A\nA\n\nA", 8, 20)

    pixels = render(draw)
    bits = glyph_bits("A")
    # oF's line height is 8 * 1.7 = 13.6; each line's top is truncated to whole points.
    for line, top in ((0, 12), (1, 25), (3, 52)):
        assert (lit(pixels, 8, top, 16, top + 8) == bits).all(), line
    assert not lit(pixels, 0, 38, 128, 50).any()  # the empty third line


def test_tab_and_str_conversion():
    pixels = render(lambda: (kiln.set_color(255), kiln.draw_bitmap_string("A\tB", 0, 20)))
    assert (lit(pixels, 0, 12, 8, 20) == glyph_bits("A")).all()
    assert (lit(pixels, 64, 12, 72, 20) == glyph_bits("B")).all()
    pixels = render(lambda: (kiln.set_color(255), kiln.draw_bitmap_string(42, 0, 20)))
    assert (lit(pixels, 0, 12, 8, 20) == glyph_bits("4")).all()
    assert (lit(pixels, 8, 12, 16, 20) == glyph_bits("2")).all()


def test_non_ascii_draws_question_mark():
    pixels = render(lambda: (kiln.set_color(255), kiln.draw_bitmap_string("é", 0, 20)))
    assert (lit(pixels, 0, 12, 8, 20) == glyph_bits("?")).all()


def test_highlight_box_covers_text_bounds():
    bg = (200, 0, 0)

    def draw():
        kiln.draw_bitmap_string_highlight("Hello\nworld!", 20, 40, bg, (255, 255, 255))

    pixels = render(draw)
    # oF: box = [x - 4, y - 14] .. + (width + 8, height + 8), height = int(2 * 13.6 - 1)
    x0, y0, w, h = 16, 26, 6 * 8 + 8, int(2 * 13.6 - 1) + 8
    box = pixels[y0 : y0 + h, x0 : x0 + w, :3].astype(int)
    on_bg = (np.abs(box - bg).sum(axis=2) == 0) | (box.min(axis=2) >= 250)
    assert on_bg.all()
    assert tuple(pixels[y0, x0, :3]) == bg
    assert tuple(pixels[y0 + h - 1, x0 + w - 1, :3]) == bg
    assert tuple(pixels[y0 - 1, x0, :3]) == (0, 0, 0)
    assert tuple(pixels[y0, x0 - 1, :3]) == (0, 0, 0)
    assert tuple(pixels[y0 + h, x0, :3]) == (0, 0, 0)
    assert tuple(pixels[y0, x0 + w, :3]) == (0, 0, 0)
    # text sits on top of the box
    assert (np.all(pixels[32:40, 20:28, :3] >= 250, axis=2) == glyph_bits("H")).any()


def test_highlight_keeps_current_colour():
    def draw():
        kiln.set_color(10, 20, 30)
        kiln.draw_bitmap_string_highlight("x", 4, 20)
        assert _state.renderer.style.color == (10, 20, 30, 255)
        assert _state.renderer.style._rgba == (10 / 255, 20 / 255, 30 / 255, 1.0)

    render(draw)


def test_colour_is_respected():
    pixels = render(lambda: (kiln.set_color(255, 0, 0), kiln.draw_bitmap_string("A", 16, 40)))
    region = pixels[32:40, 16:24]
    bits = glyph_bits("A")
    assert (region[..., 0][bits] >= 250).all()
    assert (region[..., 1][bits] <= 5).all() and (region[..., 2][bits] <= 5).all()


def test_text_order_with_circles():
    def draw():
        kiln.set_color(255, 0, 0)
        kiln.draw_circle(20, 36, 20)
        kiln.set_color(255)
        kiln.draw_bitmap_string("A", 16, 40)
        kiln.set_color(0, 0, 255)
        kiln.draw_circle(60, 36, 20)
        kiln.set_color(255)
        kiln.draw_bitmap_string("A", 56, 40)

    pixels = render(draw)
    bits = glyph_bits("A")
    # text over the first circle: lit pixels white, others red
    r1 = pixels[32:40, 16:24, :3]
    assert (r1.min(axis=2)[bits] >= 250).all()
    assert (r1[..., 0][~bits] >= 250).all() and (r1[..., 1][~bits] <= 5).all()
    r2 = pixels[32:40, 56:64, :3]
    assert (r2.min(axis=2)[bits] >= 250).all()
    assert (r2[..., 2][~bits] >= 250).all() and (r2[..., 0][~bits] <= 5).all()


def test_text_below_later_circle():
    def draw():
        kiln.set_color(255)
        kiln.draw_bitmap_string("A", 16, 40)
        kiln.set_color(0, 255, 0)
        kiln.draw_circle(20, 36, 12)

    pixels = render(draw)
    assert tuple(pixels[36, 20, :3]) == (0, 255, 0)
    assert tuple(pixels[33, 20, :3]) == (0, 255, 0)


def test_scale_two_doubles_glyph():
    pixels = render(lambda: (kiln.set_color(255), kiln.draw_bitmap_string("A", 16, 40, scale=2)))
    bits = np.kron(glyph_bits("A"), np.ones((2, 2), dtype=bool))
    # baseline y = 40: the 16x16 cell spans rows 24..39
    assert (lit(pixels, 16, 24, 32, 40) == bits).all()
    mask = lit(pixels)
    mask[24:40, 16:32] = False
    assert not mask.any()


def test_transform_applies():
    def draw():
        kiln.set_color(255)
        kiln.translate(30, 10)
        kiln.draw_bitmap_string("A", 10, 30)

    pixels = render(draw)
    assert (lit(pixels, 40, 32, 48, 40) == glyph_bits("A")).all()


def test_one_record_per_visible_glyph():
    def draw():
        kiln.draw_bitmap_string("ab c\n\td", 0, 20)
        r = _state.renderer
        assert len(r.instances) == 4 * FLOATS_PER_INSTANCE
        assert r.instances[18] == KIND_GLYPH

    render(draw)


def test_non_positive_or_non_finite_scale_raises():
    def draw():
        for bad in (0, -1, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="scale"):
                kiln.draw_bitmap_string("A", 10, 20, scale=bad)
            with pytest.raises(ValueError, match="scale"):
                kiln.draw_bitmap_string_highlight("A", 10, 20, scale=bad)

    render(draw)


def test_glyphs_stay_above_the_baseline():
    # font8x8 has no descenders below y: every glyph's cell is y - 8 .. y - 1.
    pixels = render(lambda: (kiln.set_color(255), kiln.draw_bitmap_string("gjpqyAQ", 8, 40)))
    assert lit(pixels, 0, 32, None, 40).any()
    assert not lit(pixels, 0, 40).any()
