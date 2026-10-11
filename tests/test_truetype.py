"""TrueTypeFont: metrics against Pillow, ink inside its bounds at 1x and 2x, one shared atlas."""

import gc
import math

import numpy as np
import pytest
from PIL import ImageFont

import kiln
from kiln import _state
from kiln.graphics import truetype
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


def alone(font, text, x, y, size=(256, 96), pixel_ratio=1):
    """Renders one string, white on black, in a new window."""

    def draw(app):
        kiln.set_color(255)
        font.draw_string(text, x, y)

    return render(draw, size=size, pixel_ratio=pixel_ratio)[0]


def lit_rows(channel, threshold=128):
    rows = np.flatnonzero(channel.max(axis=1) > threshold)
    return rows.max() - rows.min() + 1


# --- metrics (no window) ----------------------------------------------------------


@pytest.mark.parametrize("name", list(BUNDLED_FONTS))
@pytest.mark.parametrize("size", [9, 14, 31.5])
def test_string_width_equals_pillow_getlength(name, size):
    font = kiln.TrueTypeFont(name, size)
    pillow = ImageFont.truetype(str(font.path), size)
    for text in TEXTS + ["".join(chr(c) for c in range(33, 127))]:
        width = pillow.getlength(text, features=truetype._NO_LIGATURES)
        assert font.string_width(text) == pytest.approx(width, abs=1.0)


def test_kerning_is_measured_without_ligatures():
    """A ligature (fi as one glyph) isn't kerning: draw_string draws f and i apart."""
    font = kiln.TrueTypeFont("Inter", 14)
    real = font._metric

    class Ligatures:
        def getlength(self, text, features=None):
            joined = text == "fi" and not (features and "-liga" in features)
            return real.getlength(text) - (3.0 if joined else 0.0)

    font._metric = Ligatures()
    kerned = font.string_width("fi")
    font._metric = real
    assert truetype._NO_LIGATURES == ["-liga", "-calt"]  # Pillow here has libraqm
    assert kerned == pytest.approx(real.getlength("fi"), abs=1e-6)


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


@pytest.mark.parametrize("value", [0, -3, math.inf, math.nan])
def test_line_height_must_be_positive_and_finite(value):
    font = kiln.TrueTypeFont("Inter", 14)
    with pytest.raises(ValueError, match="line_height"):
        font.line_height = value
    assert font.line_height == pytest.approx(14 * 1.2109375, abs=1 / 16)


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


# The look's type scale: values, labels, title, captions.
STYLES = [("Inter", 12), ("Inter Medium", 12), ("Inter SemiBold", 13), ("Inter SemiBold", 10)]


@pytest.mark.parametrize("ratio", [1, 2])
def test_four_fonts_interleaved_are_one_segment_and_one_draw_call(ratio):
    fonts = [kiln.TrueTypeFont(name, size) for name, size in STYLES]

    def draw(app):
        for row in range(10):
            for i, font in enumerate(fonts):  # alternating fonts, widget by widget
                font.draw_string(f"row {row}", 4 + 62 * i, 12 + 9 * row)
        app.segments = [tuple(s[:3]) for s in _state.renderer.segments]
        app.pages = {id(font._atlases[ratio].page) for font in fonts}

    _, app = render(draw, size=(256, 100), pixel_ratio=ratio)
    assert app.segments == [(TEX, kiln.BlendMode.ALPHA, 0)]
    assert app.renderer.draw_calls == 1
    assert len(app.pages) == 1


def test_fonts_of_one_file_and_size_share_their_glyphs():
    a, b = kiln.TrueTypeFont("Inter", 12), kiln.TrueTypeFont("Inter", 12)

    def draw(app):
        a.draw_string("a", 10, 20)
        b.draw_string("b", 10, 40)
        app.places = a._atlases[1.0].places is b._atlases[1.0].places
        app.fonts = len(_state.renderer.font_atlases[1.0].fonts)

    _, app = render(draw)
    assert app.places and app.fonts == 1


def test_a_growing_atlas_keeps_the_text_drawn_before_and_after(monkeypatch):
    """Fonts packed mid-frame grow the page; text recorded earlier still draws right."""
    monkeypatch.setattr(truetype, "_PAGE_START", 64)
    probe = kiln.TrueTypeFont("Inter SemiBold", 13)
    others = [kiln.TrueTypeFont("Inter", size) for size in (9, 11, 16, 20, 24)]
    xs = [110 + sum(f.string_width("Ag") + 8 for f in others[:i]) for i in range(len(others))]
    xs = [round(x) for x in xs]

    def draw(app):
        kiln.set_color(255)
        probe.draw_string("Kiln 42", 10, 30)
        page = probe._atlases[1.0].page
        app.before = (page.gen, page.width, page.height)
        for x, font in zip(xs, others, strict=True):
            font.draw_string("Ag", x, 60)
        probe.draw_string("Kiln 42", 10, 80)
        app.after = (page.gen, page.width, page.height)
        app.pages = len(_state.renderer.font_atlases[1.0].pages)

    size = (xs[-1] + 40, 96)
    pixels, app = render(draw, size=size)
    assert app.after[0] > app.before[0] and app.after[1:] > app.before[1:]
    assert app.pages == 1
    expected = alone(probe, "Kiln 42", 10, 30, size=size)
    assert lit_rows(expected[:50, :100, 0]) >= 9
    assert np.array_equal(pixels[:50, :100], expected[:50, :100])  # drawn before the growth
    assert np.array_equal(pixels[50:96, :100], expected[0:46, :100])  # and after
    for x, font in zip(xs, others, strict=True):
        ref = alone(font, "Ag", x, 60, size=size)
        right = x + round(font.string_width("Ag")) + 4
        assert lit_rows(ref[..., 0]) >= 5
        assert np.array_equal(pixels[:, x - 2 : right], ref[:, x - 2 : right])


def test_fonts_past_the_largest_page_start_another_page(monkeypatch):
    monkeypatch.setattr(truetype, "_PAGE_START", 64)
    monkeypatch.setattr(truetype, "_MAX_SIDE", 128)
    fonts = [kiln.TrueTypeFont("Inter", size) for size in (10, 12, 14, 16)]

    def draw(app):
        kiln.set_color(255)
        for i, font in enumerate(fonts):
            font.draw_string("Kiln", 10 + 60 * i, 40)
        atlas = _state.renderer.font_atlases[1.0]
        app.pages = [(page.width, page.height) for page in atlas.pages]
        app.segments = len(_state.renderer.segments)

    pixels, app = render(draw)
    assert len(app.pages) >= 2 and max(app.pages) <= (128, 128)
    # A segment per change of page, as documented (the first page that fits takes a font).
    assert len(app.pages) <= app.segments <= len(fonts)
    for i, font in enumerate(fonts):
        x = 10 + 60 * i
        ref = alone(font, "Kiln", x, 40)
        assert np.array_equal(pixels[:, x - 2 : x + 56], ref[:, x - 2 : x + 56])


def test_an_atlas_starts_over_after_its_last_page(monkeypatch):
    monkeypatch.setattr(truetype, "_PAGE_START", 64)
    monkeypatch.setattr(truetype, "_MAX_SIDE", 128)
    monkeypatch.setattr(truetype, "_PAGES", 2)
    fonts = [kiln.TrueTypeFont("Inter", 8 + i) for i in range(6)]

    def draw(app):
        kiln.set_color(255)
        for i, font in enumerate(fonts):
            font.draw_string("Ki", 10 + 40 * i, 40)
        atlas = _state.renderer.font_atlases[1.0]
        app.pages, app.fonts = len(atlas.pages), len(atlas.fonts)

    pixels, app = render(draw)
    assert app.pages <= 2 and app.fonts < len(fonts)  # it started over at least once
    for i, font in enumerate(fonts):
        x = 10 + 40 * i
        ref = alone(font, "Ki", x, 40)
        assert np.array_equal(pixels[:, x - 2 : x + 36], ref[:, x - 2 : x + 36])


def test_a_font_too_big_for_the_largest_page_raises_clearly(monkeypatch):
    monkeypatch.setattr(truetype, "_MAX_SIDE", 64)
    font = kiln.TrueTypeFont("Inter", 40)

    def draw(app):
        with pytest.raises(ValueError, match="smaller size"):
            font.draw_string("Big", 10, 50)

    render(draw)


def test_a_font_with_no_ink_raises_clearly(monkeypatch):
    monkeypatch.setattr(truetype, "_glyph", lambda font, ch, scale: None)
    font = kiln.TrueTypeFont("Inter", 14)

    def draw(app):
        with pytest.raises(ValueError, match="draws nothing"):
            font.draw_string("blank", 10, 50)

    render(draw)


@pytest.mark.slow
def test_500_frames_of_fonts_created_and_dropped_build_nothing_new():
    sizes = [9, 10, 11, 12, 13, 14, 16]
    seen, counts = set(), {}

    def draw(app):
        n = kiln.get_frame_num()
        name, size = STYLES[n % len(STYLES)]
        if n % 2 == 0:
            size = sizes[n % len(sizes)]  # every style at seven sizes too
        seen.add((name, size))
        font = kiln.TrueTypeFont(name, size)
        kiln.set_color(255)
        font.draw_string(f"frame {n}", 10, 30)
        kiln.draw_circle(100, 60, 8)  # a shape between texts: segments come and go
        font.draw_string(f"{n * 0.37:.2f} fps", 10, 70)
        del font
        if n in (60, 499):  # every (style, size) has been drawn by frame 56
            r = _state.renderer
            atlas = r.font_atlases[2.0]
            pages = [(p.width, p.height) for p in atlas.pages]
            counts[n] = (r.pipelines.builds, r.textures.created, len(r.ctx.gc()), pages)
            counts[n, "fonts"] = len(atlas.fonts)

    gc.disable()  # reference counting alone must free every font
    try:
        render(draw, frames=500, pixel_ratio=2)
    finally:
        gc.enable()
    assert counts[60] == counts[499]
    assert counts[499, "fonts"] == len(seen)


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


def shifted(font, dx, transform, text="Kiln", ratio=2):
    def draw(app):
        kiln.set_color(255)
        transform()
        font.draw_string(text, 20 + dx, 30)

    return render(draw, pixel_ratio=ratio)[0]


def test_scaled_text_is_placed_exactly_not_snapped(font):
    def scale():
        kiln.translate(10, 10)
        kiln.scale(1.5)

    # A tenth of a point moves scaled text a little: no snapping.
    assert not np.array_equal(shifted(font, 0.1, scale), shifted(font, 0.0, scale))
    left, top, right, bottom = ink_box(shifted(font, 0.0, scale), 2)
    box = font.string_bounding_box("Kiln", 20, 30)
    slack = 1.0  # half a device pixel of fringe at 2x, both sides
    assert left == pytest.approx(10 + 1.5 * box.x, abs=slack)
    assert top == pytest.approx(10 + 1.5 * box.y, abs=slack)
    assert right == pytest.approx(10 + 1.5 * (box.x + box.width), abs=slack)
    assert bottom == pytest.approx(10 + 1.5 * (box.y + box.height), abs=slack)


def test_rotated_text_is_placed_exactly_not_snapped(font):
    def turn():
        kiln.rotate_deg(10)

    assert not np.array_equal(shifted(font, 0.1, turn), shifted(font, 0.0, turn))


def test_every_line_snaps_to_whole_pixels():
    font = kiln.TrueTypeFont("Inter", 13)  # line_height 15.74: a fractional step
    assert font.line_height % 1 > 0.5

    pixels = shifted(font, 0, lambda: None, text="H\nH", ratio=2)[..., 0]
    rows = np.flatnonzero(pixels.max(axis=1))
    split = 2 * (30 + 4)  # below the first line's baseline, above the second's top
    first = pixels[rows[rows < split].min() : rows[rows < split].max() + 1]
    second = pixels[rows[rows >= split].min() : rows[rows >= split].max() + 1]
    # The second line is the first, whole pixels lower: as crisp, not resampled.
    assert np.array_equal(first, second)
    assert (second == 255).sum() > 10


def test_the_atlas_is_rasterized_again_for_another_pixel_ratio(font):
    heights, atlases = {}, {}
    for ratio in (1, 2, 1):  # the second 1x run is a new window: a new atlas

        def draw(app, ratio=ratio):
            kiln.set_color(255)
            font.draw_string("H", 20, 50)
            glyphs = font._atlases[ratio]
            app.atlas = (glyphs.places["H"][3], glyphs.renderer, glyphs.texture.is_allocated())

        pixels, app = render(draw, pixel_ratio=ratio)
        lit = np.nonzero(pixels[..., 0] > 128)[0]
        heights[ratio] = lit.max() - lit.min() + 1
        atlases.setdefault(ratio, []).append(app.atlas)
    # The second 1x window packs the glyphs again, into its own atlas.
    assert atlases[1][0][0] == atlases[1][1][0] and atlases[1][1][2]
    assert atlases[1][0][1] is not atlases[1][1][1]
    # The H bitmap is twice as tall at 2x: rasterized again, not magnified.
    assert atlases[2][0][0] == pytest.approx(2 * atlases[1][0][0], abs=1)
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


def fbo_mask(font, text, x, y):
    """Draws text into a transparent 128x64 Fbo; returns its alpha (inside ``draw``)."""
    fbo = kiln.Fbo(128, 64)
    with fbo:
        kiln.clear(0, 0)
        kiln.set_color(255)
        font.draw_string(text, x, y)
    return fbo.read_to_pixels()[..., 3]


def test_text_in_an_fbo_is_rasterized_at_one_pixel_per_unit():
    font = kiln.TrueTypeFont("Inter", 14)  # fresh: no rasterization at any ratio yet

    def draw(app):
        app.mask = fbo_mask(font, "Kiln", 10, 40)
        app.ratios = sorted(font._atlases)

    _, app = render(draw, pixel_ratio=2)
    assert app.ratios == [1.0]  # not the 2x window's ratio
    # The same coverage as 1x screen text: a 2x raster would be minified (and soft).
    screen = alone(font, "Kiln", 10, 40, size=(128, 64))[..., 0]
    assert lit_rows(app.mask) == pytest.approx(10.2, abs=1)
    assert np.abs(app.mask.astype(int) - screen).max() <= 1


def test_a_2x_screen_and_a_1x_fbo_in_one_frame_get_their_own_rasterizations():
    font = kiln.TrueTypeFont("Inter", 14)

    def draw(app):
        kiln.set_color(255)
        font.draw_string("H", 20, 50)  # the 2x screen
        app.mask = fbo_mask(font, "H", 20, 50)  # a 1x Fbo
        app.ratios = sorted(font._atlases)
        app.bitmaps = {ratio: font._atlases[ratio].places["H"][3] for ratio in app.ratios}

    pixels, app = render(draw, size=(128, 64), pixel_ratio=2)
    assert app.ratios == [1.0, 2.0]
    assert app.bitmaps[1.0] == pytest.approx(10.2, abs=1)
    assert app.bitmaps[2.0] == pytest.approx(20.4, abs=1)
    assert lit_rows(pixels[..., 0]) == pytest.approx(20.4, abs=1)
    assert lit_rows(app.mask) == pytest.approx(10.2, abs=1)
    # Each is exactly what that ratio draws on its own.
    assert np.array_equal(pixels, alone(font, "H", 20, 50, size=(128, 64), pixel_ratio=2))
    one = alone(font, "H", 20, 50, size=(128, 64))[..., 0]
    assert np.abs(app.mask.astype(int) - one).max() <= 1


def test_a_window_whose_ratio_changes_rasterizes_again():
    """As when a window moves from a 1x display to a Retina one."""
    font = kiln.TrueTypeFont("Inter", 14)

    class Moves(kiln.App):
        def update(self):
            if kiln.get_frame_num() == 1:
                _state.renderer.resize((128, 64), (256, 128))

        def draw(self):
            kiln.background(0)
            kiln.set_color(255)
            font.draw_string("Kiln", 20, 40)
            self.ratios = sorted(font._atlases)

    app = Moves()
    pixels = render_frames(app, frames=2, size=(128, 64))
    assert app.ratios == [1.0, 2.0]
    assert np.array_equal(pixels, alone(font, "Kiln", 20, 40, size=(128, 64), pixel_ratio=2))


def test_fractional_ratios_are_rounded_and_few_are_kept():
    font = kiln.TrueTypeFont("Inter", 12)
    # A 150% display: the ratio drifts with the window's width.
    widths = [300, 301, 299, 300, 400, 500, 250, 300]

    class Resizes(kiln.App):
        def update(self):
            w = widths[kiln.get_frame_num()]
            _state.renderer.resize((200, 100), (w, w // 2))

        def draw(self):
            kiln.background(0)
            font.draw_string("Kiln", 10, 40)
            r = _state.renderer
            self.seen = getattr(self, "seen", []) + [sorted(r.font_atlases)]
            self.kept = (len(font._atlases), len(font._rasters), len(r.font_atlases))

    app = Resizes()
    render_frames(app, frames=len(widths), size=(200, 100))
    assert app.seen[3] == [1.5]  # 1.5, 1.505 and 1.495 are all 1.5: one atlas
    assert app.kept == (truetype._RATIOS,) * 3  # 1.5, 2, 2.5, 1.25 seen: oldest dropped


def test_the_layout_cache_is_bounded_by_glyphs_too(font, monkeypatch):
    monkeypatch.setattr(truetype, "_RUN_GLYPHS", 2000)
    line = "".join(chr(c) for c in range(33, 127)) * 2  # 188 glyphs

    def draw(app):
        for i in range(40):
            font.draw_string(f"{i}{line}", 0, 20)
        glyphs = font._atlases[1.0]
        app.cached = (len(glyphs.runs), glyphs.run_glyphs)

    _, app = render(draw)
    assert app.cached[0] < 40 and app.cached[1] < 2000 + 200


def test_drawing_outside_an_app_raises(font):
    with pytest.raises(RuntimeError, match="running App"):
        font.draw_string("no window", 0, 0)


def test_charset_covers_ascii_and_the_gui_symbols():
    assert all(chr(c) in CHARSET for c in range(32, 127))
    assert all(ch in CHARSET for ch in "…×°−•")
