"""Bitmap text: the glyph kind in the SDF batch, font8x8 pixel for pixel."""

from functools import partial

import numpy as np
import pytest
from _sketch import DrawSketch, render

import kiln
from kiln import _state
from kiln.graphics.bitmap_font import FONT_8X8
from kiln.graphics.renderer import FLOATS_PER_INSTANCE, KIND_GLYPH

pytestmark = pytest.mark.gpu


render = partial(render, sketch=DrawSketch, size=(128, 96))


def glyph_bits(ch):
    """The font8x8 bitmap of ``ch`` as an 8x8 boolean array."""
    rows = FONT_8X8[ord(ch) * 8 : ord(ch) * 8 + 8]
    return np.array([[(b >> c) & 1 for c in range(8)] for b in rows], dtype=bool)


def lit(pixels, x0=0, y0=0, x1=None, y1=None):
    """Boolean mask of non-black pixels in a region."""
    return pixels[y0:y1, x0:x1, :3].max(axis=2) > 128


def test_a_matches_font_pixel_for_pixel():
    # y = 40 is the baseline, so the 8x8 cell spans rows 32..39.
    pixels = render(lambda: (kiln.fill(255), kiln.text("A", 16, 40)))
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
        kiln.fill(255)
        for i in range(95):
            kiln.text(chr(32 + i), 8 * (i % 16), 16 + 16 * (i // 16))

    pixels = render(draw, size=(128, 128))
    for i in range(95):
        x, top = 8 * (i % 16), 8 + 16 * (i // 16)
        got = lit(pixels, x, top, x + 8, top + 8)
        assert (got == glyph_bits(chr(32 + i))).all(), chr(32 + i)


def test_multiline_spacing():
    def draw():
        kiln.fill(255)
        kiln.text("A\nA\n\nA", 8, 20)

    pixels = render(draw)
    bits = glyph_bits("A")
    # The line height is 8 * 1.7 = 13.6; each line's top is truncated to whole points.
    for line, top in ((0, 12), (1, 25), (3, 52)):
        assert (lit(pixels, 8, top, 16, top + 8) == bits).all(), line
    assert not lit(pixels, 0, 38, 128, 50).any()  # the empty third line


def test_tab_and_str_conversion():
    pixels = render(lambda: (kiln.fill(255), kiln.text("A\tB", 0, 20)))
    assert (lit(pixels, 0, 12, 8, 20) == glyph_bits("A")).all()
    assert (lit(pixels, 64, 12, 72, 20) == glyph_bits("B")).all()
    pixels = render(lambda: (kiln.fill(255), kiln.text(42, 0, 20)))
    assert (lit(pixels, 0, 12, 8, 20) == glyph_bits("4")).all()
    assert (lit(pixels, 8, 12, 16, 20) == glyph_bits("2")).all()


def test_non_ascii_draws_question_mark():
    pixels = render(lambda: (kiln.fill(255), kiln.text("é", 0, 20)))
    assert (lit(pixels, 0, 12, 8, 20) == glyph_bits("?")).all()


def test_highlight_box_covers_text_bounds():
    bg = (200, 0, 0)

    def draw():
        with kiln.style(fill=(255, 255, 255)):
            kiln.text("Hello\nworld!", 20, 40, background=bg)

    pixels = render(draw)
    # box = [x - 4, y - 14] .. + (width + 8, height + 8), height = int(2 * 13.6 - 1)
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
        kiln.fill(10, 20, 30)
        with kiln.style(fill="white"):
            kiln.text("x", 4, 20, background="black")
        assert _state.renderer.style.fill == (10, 20, 30, 255)
        assert _state.renderer.style._fill_rgba == (10 / 255, 20 / 255, 30 / 255, 1.0)

    render(draw)


def test_colour_is_respected():
    pixels = render(lambda: (kiln.fill(255, 0, 0), kiln.text("A", 16, 40)))
    region = pixels[32:40, 16:24]
    bits = glyph_bits("A")
    assert (region[..., 0][bits] >= 250).all()
    assert (region[..., 1][bits] <= 5).all() and (region[..., 2][bits] <= 5).all()


def test_text_order_with_circles():
    def draw():
        kiln.fill(255, 0, 0)
        kiln.circle(20, 36, 20)
        kiln.fill(255)
        kiln.text("A", 16, 40)
        kiln.fill(0, 0, 255)
        kiln.circle(60, 36, 20)
        kiln.fill(255)
        kiln.text("A", 56, 40)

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
        kiln.fill(255)
        kiln.text("A", 16, 40)
        kiln.fill(0, 255, 0)
        kiln.circle(20, 36, 12)

    pixels = render(draw)
    assert tuple(pixels[36, 20, :3]) == (0, 255, 0)
    assert tuple(pixels[33, 20, :3]) == (0, 255, 0)


def test_scale_two_doubles_glyph():
    pixels = render(lambda: (kiln.fill(255), kiln.text("A", 16, 40, scale=2)))
    bits = np.kron(glyph_bits("A"), np.ones((2, 2), dtype=bool))
    # baseline y = 40: the 16x16 cell spans rows 24..39
    assert (lit(pixels, 16, 24, 32, 40) == bits).all()
    mask = lit(pixels)
    mask[24:40, 16:32] = False
    assert not mask.any()


def test_transform_applies():
    def draw():
        kiln.fill(255)
        kiln.translate(30, 10)
        kiln.text("A", 10, 30)

    pixels = render(draw)
    assert (lit(pixels, 40, 32, 48, 40) == glyph_bits("A")).all()


def test_one_record_per_visible_glyph():
    def draw():
        kiln.text("ab c\n\td", 0, 20)
        r = _state.renderer
        assert len(r.instances) == 4 * FLOATS_PER_INSTANCE
        assert r.instances[18] == KIND_GLYPH

    render(draw)


def test_non_positive_or_non_finite_scale_raises():
    def draw():
        for bad in (0, -1, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="scale"):
                kiln.text("A", 10, 20, scale=bad)
            with pytest.raises(ValueError, match="scale"):
                with kiln.style(fill="white"):
                    kiln.text("A", 10, 20, background="black", scale=bad)

    render(draw)


def test_glyphs_stay_above_the_baseline():
    # font8x8 has no descenders below y: every glyph's cell is y - 8 .. y - 1.
    pixels = render(lambda: (kiln.fill(255), kiln.text("gjpqyAQ", 8, 40)))
    assert lit(pixels, 0, 32, None, 40).any()
    assert not lit(pixels, 0, 40).any()


def test_cached_layout_matches_a_glyph_by_glyph_walk():
    """The layout cache changes no record: lines, tabs, odd scales and truncation included."""

    def walk(s, x, y, scale):
        """The records laid out glyph by glyph from the call's own x and y."""
        step, line = 8.0 * scale, 8.0 * 1.7 * scale
        sx = x = float(int(x))
        sy = float(int(y)) - step
        column = 0
        out = []
        for ch in s:
            code = ord(ch)
            if code == 10:
                sy += line
                sx = x
                column = 0
            elif code == 9:
                nxt = column + 8 - column % 8
                sx += step * (nxt - column)
                column = nxt
            elif code >= 32:
                if code != 32:
                    out += [1, 0, 0, 1, 0, 0, sx, float(int(sy)), code if code < 128 else 63, scale]
                    out += [0, 0, 0, 0, 1, 1, 1, 1, KIND_GLYPH, -1]
                sx += step
                column += 1
        return np.array(out, np.float32).tobytes()

    def draw():
        r = _state.renderer
        kiln.fill(255)
        cases = [
            ("a\tb\nlines\n\n\ntail é", 10.7, 20.3, 1.0),
            ("1\n2\n3\n4\n5\n6", -5.5, -50.2, 0.3),
            ("ab c", 3, 4, 2),
        ]
        for _ in range(2):  # the second round is served from the cache
            for s, x, y, scale in cases:
                del r.instances[:]
                kiln.text(s, x, y, scale=scale)
                assert bytes(r.instances) == walk(s, x, y, scale)

    render(draw)


def test_scale_may_be_a_parameter_or_a_numpy_scalar():
    """A number Parameter (a slider) or a numpy scalar reads like its number: the layout cache
    keys on a plain float, so neither is unhashable there."""
    from kiln.gui.parameter import Parameter

    def draw():
        r = _state.renderer
        counts = []
        for scale in (2.0, Parameter("scale", 2.0, 1.0, 4.0), np.float32(2.0), np.float64(2.0)):
            kiln.text("ab", 10, 20, scale=scale)
            counts.append(len(r.instances) // FLOATS_PER_INSTANCE)
            del r.instances[:]
        assert counts == [2, 2, 2, 2]

    render(draw)


def test_one_huge_text_is_not_kept_by_the_layout_cache():
    from kiln import graphics

    def draw():
        kiln.text("x" * (graphics._LAYOUT_GLYPHS_MAX + 1), 0, 20)
        del _state.renderer.instances[:]
        assert ("x" * (graphics._LAYOUT_GLYPHS_MAX + 1), 1.0) not in graphics._LAYOUTS

    render(draw)


def test_bitmap_layout_cache_is_bounded():
    from kiln import graphics

    def draw():
        for i in range(graphics._LAYOUTS_MAX + 50):
            kiln.text(f"score {i}", 0, 20)
            del _state.renderer.instances[:]
        assert len(graphics._LAYOUTS) <= graphics._LAYOUTS_MAX

    render(draw)
