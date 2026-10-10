"""TrueTypeFont: metrics against Pillow, ink inside its bounds at 1x and 2x, one draw call."""

import math

import numpy as np
import pytest
from PIL import ImageFont

import kiln
from kiln import _state
from kiln.graphics.renderer import FLOATS_PER_INSTANCE, TEX
from kiln.graphics.truetype import BUNDLED_FONTS, CHARSET
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

TEXTS = ["Hello, Kiln!", "AVATAR To Wy", "gjpqy |{[()]}", "0.0035 12,000 °×…−•"]


class Sketch(kiln.App):
    """Runs ``fn(app)`` inside draw on a background and keeps the renderer."""

    def __init__(self, fn, bg=0):
        self.fn = fn
        self.bg = bg

    def draw(self):
        kiln.background(self.bg)
        self.renderer = _state.renderer
        self.fn(self)


def render(fn, size=(256, 96), bg=0, **kwargs):
    app = Sketch(fn, bg)
    return render_frames(app, size=size, **kwargs), app


def ink_box(pixels, ratio, threshold=0):
    """The box of the lit pixels' centres, in points: (left, top, right, bottom)."""
    ys, xs = np.nonzero(pixels[..., :3].max(axis=2) > threshold)
    return (
        (xs.min() + 0.5) / ratio,
        (ys.min() + 0.5) / ratio,
        (xs.max() + 0.5) / ratio,
        (ys.max() + 0.5) / ratio,
    )


@pytest.fixture(scope="module")
def font():
    return kiln.TrueTypeFont("Inter", 14)


# --- metrics (no window) ----------------------------------------------------------


@pytest.mark.parametrize("name", list(BUNDLED_FONTS))
@pytest.mark.parametrize("size", [9, 14, 31.5])
def test_string_width_equals_pillow_getlength(name, size):
    font = kiln.TrueTypeFont(name, size)
    pillow = ImageFont.truetype(str(font.path), size)
    for text in TEXTS + ["".join(chr(c) for c in range(33, 127))]:
        assert font.string_width(text) == pytest.approx(pillow.getlength(text), abs=1.0)


def test_kerning_pulls_pairs_together(font):
    pillow = ImageFont.truetype(str(font.path), 14)
    av = font.string_width("AV")
    assert av < font.string_width("A") + font.string_width("V") - 0.5
    assert av == pytest.approx(pillow.getlength("AV"), abs=1e-6)


def test_metrics_need_no_window_and_scale_with_size(font):
    big = kiln.TrueTypeFont("Inter", 28)
    assert big.string_width("Kiln") == pytest.approx(2 * font.string_width("Kiln"), abs=0.5)
    assert big.line_height == pytest.approx(2 * font.line_height, abs=0.1)
    assert font.ascender_height > 0 > font.descender_height
    assert font.line_height == pytest.approx(font.ascender_height - font.descender_height)
    # Inter's hhea: ascender 0.96875 em, descender -0.2421875 em (to 1/16 pt).
    assert font.ascender_height == pytest.approx(0.96875 * 14, abs=1 / 16)
    assert font.descender_height == pytest.approx(-0.2421875 * 14, abs=1 / 16)


def test_several_lines_measure_the_widest_and_stack_by_line_height(font):
    assert font.string_width("ab\nabcdef\nabc") == pytest.approx(font.string_width("abcdef"))
    one = font.string_bounding_box("H", 10, 50)
    two = font.string_bounding_box("H\nH", 10, 50)
    assert two.y == pytest.approx(one.y)
    assert two.height == pytest.approx(one.height + font.line_height)


def test_bounding_box_of_nothing_is_empty_at_the_pen(font):
    assert font.string_bounding_box("", 12, 30) == kiln.Rectangle(12, 30, 0, 0)
    assert font.string_bounding_box("   ", 12, 30) == (12, 30, 0, 0)


def test_tab_is_four_spaces_and_unknown_characters_are_question_marks(font):
    assert font.string_width("a\tb") == pytest.approx(font.string_width("a    b"), abs=0.01)
    assert font.string_width("日本") == pytest.approx(font.string_width("??"))
    assert font.string_width(3.5) == pytest.approx(font.string_width("3.5"))


def test_unknown_fonts_and_bad_sizes_raise():
    with pytest.raises(FileNotFoundError, match="Inter SemiBold"):
        kiln.TrueTypeFont("Helvetica Neue Ultra", 12)
    with pytest.raises(ValueError, match="positive"):
        kiln.TrueTypeFont("Inter", 0)
    with pytest.raises(ValueError, match="positive"):
        kiln.TrueTypeFont("Inter", math.inf)


def test_a_font_loads_from_a_file_path():
    path = BUNDLED_FONTS["Inter Medium"]
    medium = kiln.TrueTypeFont("Inter Medium", 12)
    by_path = kiln.TrueTypeFont(medium.path, 12)
    assert by_path.path.name == path
    assert by_path.string_width("Kiln") == medium.string_width("Kiln")


# --- drawing ----------------------------------------------------------------------


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("x, y", [(20, 50), (20.37, 50.61)])
def test_ink_lands_inside_its_bounds(font, ratio, x, y):
    def draw(app):
        kiln.set_color(255)
        font.draw_string(text, x, y)

    for text in TEXTS + ["two\nlines g"]:
        pixels, _ = render(draw, pixel_ratio=ratio)
        left, top, right, bottom = ink_box(pixels, ratio)
        box = font.string_bounding_box(text, x, y)
        # Every lit pixel's centre is inside the box, give or take the
        # anti-aliased edge (half a device pixel) and the snap of the line and
        # of each glyph to whole device pixels (up to one): 1.5 device pixels.
        slack = 1.5 / ratio
        assert left >= box.x - slack and top >= box.y - slack, text
        assert right <= box.x + box.width + slack, text
        assert bottom <= box.y + box.height + slack, text
        # And the box is tight: the ink reaches as close to each side.
        assert left <= box.x + slack and top <= box.y + slack, text
        assert right >= box.x + box.width - slack, text
        assert bottom >= box.y + box.height - slack, text


def test_a_thousand_glyphs_of_one_font_make_one_draw_call(font):
    text = "abcdefghijKLMNOPQRST"  # 20 glyphs, no spaces

    def draw(app):
        kiln.set_color(255)
        before = len(_state.renderer.instances)
        for i in range(50):
            kiln.set_color(255, 5 * i, 0)  # colour changes don't split the run
            font.draw_string(text, 4 + 90 * (i % 3), 12 + 6 * (i // 3))
        app.records = (len(_state.renderer.instances) - before) // FLOATS_PER_INSTANCE
        app.segments = [tuple(s[:3]) for s in _state.renderer.segments]

    pixels, app = render(draw, size=(280, 120))
    assert app.records == 1000
    assert app.segments == [(TEX, kiln.BlendMode.ALPHA, 0)]
    assert app.renderer.draw_calls == 1
    assert pixels[..., 0].max() == 255


def test_fonts_share_nothing_but_each_stays_one_segment():
    regular = kiln.TrueTypeFont("Inter", 12)
    bold = kiln.TrueTypeFont("Inter SemiBold", 12)

    def draw(app):
        regular.draw_string("one", 10, 20)
        regular.draw_string("two", 10, 40)
        bold.draw_string("three", 10, 60)
        bold.draw_string("four", 10, 80)

    _, app = render(draw)
    assert app.renderer.draw_calls == 2


def test_glyphs_snap_to_whole_pixels_on_an_untransformed_matrix(font):
    def at(x, y, shift=0.0):
        def draw(app):
            kiln.set_color(255)
            kiln.translate(shift, 0)
            font.draw_string("Kiln", x, y)

        return render(draw, pixel_ratio=2)[0]

    exact = at(20, 50)
    # A third of a pixel left or right lands on the same pixels, so text stays crisp.
    assert np.array_equal(at(20.15, 50.1), exact)
    assert np.array_equal(at(20, 50, shift=-0.1), exact)
    # Crisp means fully covered pixels inside the stems, as Pillow draws them.
    assert (exact[..., 0] == 255).sum() > 40


def test_the_atlas_is_rasterized_again_for_another_pixel_ratio(font):
    heights, atlases = {}, {}
    for ratio in (1, 2, 1):  # the second 1x run is a new window: a new atlas

        def draw(app, ratio=ratio):
            kiln.set_color(255)
            font.draw_string("H", 20, 50)
            texture = font._atlases[ratio].texture
            app.atlas = (texture.width, texture.height, texture.is_allocated())

        pixels, app = render(draw, pixel_ratio=ratio)
        lit = np.nonzero(pixels[..., 0] > 128)[0]
        heights[ratio] = lit.max() - lit.min() + 1
        atlases.setdefault(ratio, []).append(app.atlas)
    assert atlases[1][0] == atlases[1][1] and atlases[1][0][2]
    assert atlases[2][0][1] == pytest.approx(2 * atlases[1][0][1], rel=0.15)
    # Inter's cap height is 0.727 em: about 10 pixels at 1x and 20 at 2x, not 10 magnified.
    assert heights[1] == pytest.approx(10.2, abs=1)
    assert heights[2] == pytest.approx(20.4, abs=1)


def test_setting_line_height_spaces_the_lines():
    font = kiln.TrueTypeFont("Inter", 14)

    def draw(app):
        kiln.set_color(255)
        font.draw_string("H\nH", 20, 30)  # laid out once with the default...
        font.line_height = 40
        font.draw_string("H\nH", 60, 30)  # ...and again with the new spacing

    pixels, _ = render(draw)
    default = np.flatnonzero(pixels[:, 15:40, 0].max(axis=1) > 128)
    spaced = np.flatnonzero(pixels[:, 55:80, 0].max(axis=1) > 128)
    # From the first H's top to the second's bottom: a cap height (10) plus the spacing.
    assert default.max() - default.min() == pytest.approx(10 + 14 * 1.2109375, abs=1.5)
    assert spaced.max() - spaced.min() == pytest.approx(10 + 40, abs=1)


def test_changing_text_does_not_grow_the_layout_cache(font):
    from kiln.graphics.truetype import _RUNS

    def draw(app):
        for i in range(_RUNS + 10):
            font.draw_string(f"frame {i}", 10, 20)
        app.runs = len(font._atlases[1.0].runs)

    _, app = render(draw)
    assert 0 < app.runs <= _RUNS


def test_text_is_tinted_by_the_current_colour(font):
    def draw(app):
        kiln.set_color(255, 122, 69)
        font.draw_string("Tint", 20, 50)

    pixels, _ = render(draw)
    solid = pixels[pixels[..., 0] == 255]
    assert len(solid) > 10
    assert (solid[:, :3] == (255, 122, 69)).all()


def test_unknown_characters_draw_as_question_marks(font):
    def draw_text(text):
        def draw(app):
            kiln.set_color(255)
            font.draw_string(text, 20, 50)

        return render(draw)[0]

    assert np.array_equal(draw_text("a日b"), draw_text("a?b"))


def test_text_follows_the_matrix(font):
    def draw(app):
        kiln.set_color(255)
        kiln.translate(128, 48)
        kiln.rotate_deg(90)
        font.draw_string("IIIIII", 0, 0)

    pixels, _ = render(draw)
    left, top, right, bottom = ink_box(pixels, 1, threshold=64)
    # Turned a quarter, the line runs down from (128, 48) and its glyphs rise to the right.
    assert top == pytest.approx(48, abs=2) and bottom > 48 + 0.8 * font.string_width("IIIIII")
    assert right - left < font.line_height and left >= 128 - 1


@pytest.mark.parametrize("target", ["screen", "opaque fbo", "transparent fbo"])
def test_light_text_over_light_backgrounds_has_no_dark_fringe(font, target):
    """White glyphs with straight alpha: no edge pixel darker than the background.

    Rotated, so the glyphs are filtered rather than snapped. An Fbo stores
    premultiplied colour, which ``Fbo.draw`` un-premultiplies; drawn into a
    transparent Fbo and composited over a light background, text must look
    as drawn directly.
    """

    def text():
        kiln.set_color(255)
        kiln.push_matrix()
        kiln.rotate_deg(3)
        font.draw_string("Fringe? none", 20.3, 40.6)
        kiln.pop_matrix()

    def draw(app):
        if target == "screen":
            text()
            return
        fbo = kiln.Fbo(256, 96)
        with fbo:
            kiln.clear(200) if target == "opaque fbo" else kiln.clear(0, 0)
            text()
        kiln.set_color(255)
        fbo.draw(0, 0)

    pixels, _ = render(draw, bg=200)
    assert pixels[..., :3].min() >= 199
    assert pixels[..., 0].max() >= 250


def test_text_in_an_fbo_is_rasterized_at_one_pixel_per_unit(font):
    def draw(app):
        fbo = kiln.Fbo(128, 64)
        with fbo:
            kiln.clear(0, 0)
            kiln.set_color(255)
            font.draw_string("H", 10, 40)
        app.ratios = sorted(font._atlases)
        app.pixels = fbo.read_to_pixels()

    _, app = render(draw, pixel_ratio=2)
    assert 1.0 in app.ratios
    lit = np.nonzero(app.pixels[..., 3] > 128)[0]
    assert lit.max() - lit.min() + 1 == pytest.approx(10.2, abs=1)


def test_drawing_outside_an_app_raises(font):
    with pytest.raises(RuntimeError, match="running App"):
        font.draw_string("no window", 0, 0)


def test_charset_covers_ascii_and_the_gui_symbols():
    assert all(chr(c) in CHARSET for c in range(32, 127))
    assert all(ch in CHARSET for ch in "…×°−•")
