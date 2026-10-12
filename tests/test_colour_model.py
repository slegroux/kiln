"""The colour model: separate fill, stroke and tint colours (slice 2b-4).

The table every kind follows (hard question C of the naming principles):

| drawn with                         | fill only | fill + stroke    | stroke only | neither |
|------------------------------------|-----------|------------------|-------------|---------|
| circle, ellipse, rect, triangle,   | filled    | filled, outlined | outlined    | nothing |
| ``with shape()``                   |           |                  |             |         |
| line, lines                        | fill      | stroke           | stroke      | nothing |
| text (both fonts)                  | fill      | fill             | nothing     | nothing |
| Image/Texture/Fbo/Mesh/Field draw  | tint      | tint             | tint        | tint    |
"""

import numpy as np
import numpy.typing as npt
import pytest

import kiln
from kiln import _state, agents
from kiln.color import Color, to_rgba255
from kiln.graphics import _style
from kiln.testing import render_frames

RED = (255, 0, 0)
BLUE = (0, 0, 255)
BLACK = (0, 0, 0)
SIZE = (64, 64)

CASES = {
    "fill only": (RED, None),
    "fill and stroke": (RED, BLUE),
    "stroke only": (None, BLUE),
    "neither": (None, None),
}


# --- colour strings and forms (no GPU) ----------------------------------------------------


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((128,), (128, 128, 128, 255)),
        ((128, 40), (128, 128, 128, 40)),
        ((1, 2, 3), (1, 2, 3, 255)),
        ((1, 2, 3, 4), (1, 2, 3, 4)),
        (((1, 2, 3),), (1, 2, 3, 255)),
        (((1, 2, 3, 4),), (1, 2, 3, 4)),
        (((1, 2, 3, 4), 9), (1, 2, 3, 9)),
        ((Color(10, 20, 30, 40),), (10, 20, 30, 40)),
        ((Color(10, 20, 30), 7), (10, 20, 30, 7)),
        (("#ff8000",), (255, 128, 0, 255)),
        (("#FF800080",), (255, 128, 0, 128)),
        (("#ff8000", 10), (255, 128, 0, 10)),
        (("tomato",), (255, 98, 70, 255)),
        (("sky_blue", 100), (135, 205, 235, 100)),
        ((np.float32(3.0),), (3, 3, 3, 255)),
    ],
)
def test_every_colour_form_parses(args, expected):
    assert tuple(to_rgba255(*args)) == pytest.approx(expected)


@pytest.mark.parametrize(
    "bad",
    ["#ff80", "#gg0000", "ff0000", "chartreuse", "", "#ff_000", "#0xffff", "#-fffff", "#+fffff"],
)
def test_a_bad_colour_string_names_the_valid_forms(bad):
    with pytest.raises(ValueError, match="rrggbb"):
        to_rgba255(bad)


def test_names_ignore_case_and_spaces_and_a_typo_gets_a_suggestion():
    assert tuple(to_rgba255(" Tomato ")) == (255, 98, 70, 255)
    assert tuple(to_rgba255("SKY_BLUE")) == (135, 205, 235, 255)
    assert tuple(to_rgba255(" #FF8000 ")) == (255, 128, 0, 255)
    with pytest.raises(ValueError, match="did you mean 'tomato'"):
        to_rgba255("tomatoe")
    with pytest.raises(ValueError, match="short hex"):
        to_rgba255("#fff")


def test_a_str_subclass_is_a_colour_string_not_channels():
    assert tuple(to_rgba255(np.str_("red"))) == (255, 0, 0, 255)
    assert tuple(Color(np.str_("tomato"))) == (255, 98, 70, 255)
    kind = type("Name", (str,), {})
    assert tuple(to_rgba255(kind("#010203"))) == (1, 2, 3, 255)


def test_extra_arguments_after_a_colour_string_raise(renderer):
    with pytest.raises(TypeError, match="at most an alpha"):
        Color("tomato", 1, 2)
    with pytest.raises(TypeError, match="second argument"):
        kiln.background("red", a=10)
    with pytest.raises(TypeError, match="second argument"):
        kiln.background((1, 2, 3), a=10)


def test_color_like_admits_numpy_arrays():
    import typing

    assert npt.NDArray[np.number] in typing.get_args(kiln.color.ColorLike)


@pytest.mark.parametrize("bad", [True, object(), (1, 2)])
def test_a_non_colour_raises(bad):
    with pytest.raises((TypeError, ValueError)):
        to_rgba255(bad)


def test_color_reads_strings_and_hex_both_ways():
    assert tuple(Color("tomato")) == (255, 98, 70, 255)
    assert tuple(Color("#01020304")) == (1, 2, 3, 4)
    assert tuple(Color("#010203", 9)) == (1, 2, 3, 9)
    assert tuple(Color.from_hex("#0a0b0c")) == (10, 11, 12, 255)
    assert tuple(Color.from_hex("#0a0b0c80", 7)) == (10, 11, 12, 7)
    assert Color.from_hex(0x0A0B0C).hex == 0x0A0B0C


def test_every_lower_case_constant_name_is_a_colour_string():
    for name in ("white", "black", "gray", "forest_green", "sky_blue", "tomato"):
        assert tuple(Color(name)) == tuple(getattr(Color, name.upper()))


def test_the_default_style_is_white_fill_no_stroke_width_1_white_tint():
    s = _style.Style()
    assert s.fill == (255, 255, 255, 255) and s.stroke is None
    assert s.stroke_width == 1.0 and s.tint == (255, 255, 255, 255)
    assert s.blend == kiln.Blend.ALPHA and s.rect_mode == kiln.RectMode.CORNER
    assert s.winding == kiln.Winding.ODD and s.curve_resolution == 20
    assert s._fill_rgba == (1.0, 1.0, 1.0, 1.0) and s._stroke_rgba is None
    assert s._tint_rgba == (1.0, 1.0, 1.0, 1.0)


# --- the setters and style() on a renderer (no GPU: they only change the style) -------------


class _FakeRenderer:
    def __init__(self):
        self.style = _style.Style()
        self.open_batch = None

    def restore_style(self, style):
        self.style = style


@pytest.fixture
def renderer(monkeypatch):
    r = _FakeRenderer()
    monkeypatch.setattr(_state, "renderer", r)
    return r


def test_fill_stroke_and_tint_set_their_colours(renderer):
    kiln.fill("tomato")
    kiln.stroke(0, 0, 255, 128, width=3)
    kiln.tint(200, 100)
    s = renderer.style
    assert s.fill == (255, 98, 70, 255)
    assert s._fill_rgba == pytest.approx((1, 98 / 255, 70 / 255, 1))
    assert s.stroke == (0, 0, 255, 128) and s.stroke_width == 3.0
    assert s.tint == (200, 200, 200, 100)
    assert s._tint_rgba == pytest.approx((200 / 255,) * 3 + (100 / 255,))
    kiln.fill(None)
    kiln.stroke(None)
    assert s.fill is None and s._fill_rgba is None and s.stroke is None and s._stroke_rgba is None


def test_stroke_width_alone_keeps_the_stroke_colour(renderer):
    kiln.stroke("red")
    kiln.stroke(width=5)
    assert renderer.style.stroke == (255, 0, 0, 255) and renderer.style.stroke_width == 5.0
    kiln.stroke(width=-2)
    assert renderer.style.stroke_width == 0.0
    kiln.stroke(None, width=2)
    assert renderer.style.stroke is None and renderer.style.stroke_width == 2.0


def test_tint_takes_no_none(renderer):
    with pytest.raises(TypeError):
        kiln.tint(None)


def test_text_takes_its_string_positionally_only(renderer):
    with pytest.raises(TypeError):
        kiln.text(s="hi", x=1, y=2)


def test_stroke_with_no_arguments_raises(renderer):
    with pytest.raises(TypeError, match="width="):
        kiln.stroke()
    assert renderer.style.stroke is None and renderer.style.stroke_width == 1.0


def test_style_takes_the_new_field_names(renderer):
    kiln.style(
        fill="#102030", stroke=(1, 2, 3), stroke_width=4, tint=9, blend="add", winding="nonzero"
    )
    s = renderer.style
    assert s.fill == (16, 32, 48, 255)
    assert s._fill_rgba == pytest.approx((16 / 255, 32 / 255, 48 / 255, 1))
    assert s.stroke == (1, 2, 3, 255) and s.stroke_width == 4.0
    assert s.tint == (9, 9, 9, 255) and s.blend == kiln.Blend.ADD
    assert s.winding == kiln.Winding.NONZERO
    for old in ("color", "line_width", "stroke_color", "blend_mode", "poly_mode"):
        with pytest.raises(TypeError, match="unknown setting"):
            kiln.style(**{old: 1})
    with pytest.raises(TypeError):
        kiln.style(fill=False)  # the old bool: None is "no fill" now  # rename_api: keep


def test_the_style_fast_path_saves_without_a_copy_and_restores(renderer):
    before = renderer.style
    kiln.fill(10)
    with kiln.style(fill=None, stroke="red"):
        inside = renderer.style
        assert inside is not before and inside.fill is None and inside.stroke == (255, 0, 0, 255)
        kiln.fill(77)  # changes the scope's style, never the saved one
    assert renderer.style is before
    assert before.fill == (10, 10, 10, 255) and before.stroke is None


def test_the_fast_path_validates_only_the_passed_settings(renderer):
    # A bad value on the current style is not re-checked by a keyword call...
    renderer.style.curve_resolution = 0
    kiln.style(stroke_width=2)
    assert renderer.style.curve_resolution == 0 and renderer.style.stroke_width == 2.0
    # ...but a Style passed in is checked in full.
    s = kiln.Style(fill=(1, 2, 3), curve_resolution=0, blend="alpha")
    kiln.style(s)
    assert renderer.style.curve_resolution == 1 and renderer.style._fill_rgba is not None


def test_a_bad_setting_leaves_the_style_alone(renderer):
    before = renderer.style
    with pytest.raises(ValueError):
        kiln.style(fill="red", blend="bogus")
    assert renderer.style is before and before.fill == (255, 255, 255, 255)


# --- the four-case table, in pixels -------------------------------------------------------


def render(fn, size=SIZE):
    class App(kiln.App):
        def draw(self):
            kiln.background(0)
            fn()

    return render_frames(App(), frames=1, size=size)


def setup_case(fill, stroke):
    kiln.fill(fill)
    kiln.stroke(stroke, width=4)


def rgb(pixels, x, y):
    return tuple(int(v) for v in pixels[y, x, :3])


def star():
    for x, y in ((12, 12), (52, 12), (52, 52), (12, 52)):
        kiln.vertex(x, y)


SHAPES = {
    "circle": (lambda: kiln.circle(32, 32, 20), (52, 32)),
    "ellipse": (lambda: kiln.draw_ellipse(32, 32, 40, 40), (52, 32)),
    "rect": (lambda: kiln.rect(12, 12, 40, 40), (12, 32)),
    "triangle": (lambda: kiln.triangle(12, 52, 52, 52, 32, 8), (32, 52)),
    "rects": (lambda: kiln.rects([(12, 12)], [[40, 40]]), (12, 32)),
    "circles": (lambda: kiln.circles([(32, 32)], 20), (52, 32)),
}


def custom_shape():
    with kiln.shape(close=True):
        star()


SHAPES["shape"] = (custom_shape, (12, 32))


@pytest.mark.gpu
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("kind", SHAPES)
def test_shapes_are_filled_then_outlined(kind, case):
    fill, stroke = CASES[case]
    draw, edge = SHAPES[kind]

    def scene():
        setup_case(fill, stroke)
        draw()

    pixels = render(scene)
    assert rgb(pixels, 32, 36) == (fill or BLACK), "the inside"
    if stroke is not None:
        assert rgb(pixels, *edge) == stroke, "the outline"
    else:
        assert BLUE != rgb(pixels, *edge)
    if fill is None and stroke is None:
        assert not pixels[..., :3].any(), "nothing at all"


@pytest.mark.gpu
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("bulk", [False, True])
def test_lines_take_the_stroke_else_the_fill(case, bulk):
    fill, stroke = CASES[case]

    def scene():
        setup_case(fill, stroke)
        if bulk:
            kiln.lines([(8, 32)], [(56, 32)])
        else:
            kiln.line(8, 32, 56, 32)

    pixels = render(scene)
    assert rgb(pixels, 32, 32) == (stroke or fill or BLACK)
    if fill is None and stroke is None:
        assert not pixels[..., :3].any()


@pytest.mark.gpu
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("font", [False, True])
def test_text_takes_the_fill_and_is_never_outlined(case, font):
    fill, stroke = CASES[case]

    def scene():
        setup_case(fill, stroke)
        f = kiln.Font(size=24) if font else None
        kiln.text("HH", 8, 40, font=f, scale=3)

    pixels = render(scene)
    colours = {tuple(int(v) for v in p) for p in pixels[..., :3].reshape(-1, 3)}
    assert BLUE not in colours, "text is never outlined"
    if fill is None:
        assert colours == {BLACK}, "no fill: no text"
    else:
        assert RED in colours


@pytest.mark.gpu
def test_text_background_draws_a_box_behind_the_fill_coloured_text():
    def scene():
        kiln.fill("red")
        kiln.text("H", 20, 30, background="blue")

    pixels = render(scene)
    # the box is the text's bounds plus 4 points: from x 16, top y 30 - 4 - 8 - 2 = 16
    assert rgb(pixels, 17, 17) == BLUE
    colours = {tuple(int(v) for v in p) for p in pixels[..., :3].reshape(-1, 3)}
    assert RED in colours


@pytest.mark.gpu
def test_text_matches_the_old_bitmap_pixels():
    """``text`` draws what ``draw_bitmap_string`` drew: the glyphs at (x, y), one record each."""

    def scene():
        kiln.fill(255)
        kiln.text("Kiln", 4, 20)
        kiln.text("x2", 4, 50, scale=2)

    pixels = render(scene)
    assert pixels[12:20, 4:36, :3].any() and pixels[34:50, 4:36, :3].any()
    assert not pixels[21:30, :, :3].any()


@pytest.mark.gpu
def test_with_neither_colour_shapes_and_text_open_no_segment_and_add_nothing():
    seen = {}

    def scene():
        r = _state.renderer
        kiln.fill(None)
        kiln.stroke(None)
        before = (len(r.segments), len(r.instances))
        kiln.circle(10, 10, 5)
        kiln.rect(0, 0, 5, 5)
        kiln.line(0, 0, 5, 5)
        kiln.triangle(0, 0, 1, 1, 2, 0)
        kiln.circles([(1, 1)], 2)
        kiln.lines([(0, 0)], [(1, 1)])
        with kiln.shape(close=True):
            kiln.vertex(0, 0)
            kiln.vertex(5, 0)
            kiln.vertex(5, 5)
        kiln.text("abc", 5, 20)
        seen["after"] = (len(r.segments), len(r.instances))
        seen["before"] = before
        kiln.fill(255)

    render(scene)
    assert seen["after"] == seen["before"]


# --- objects take tint --------------------------------------------------------------------


def white_image():
    img = kiln.Image()
    img.set_from_pixels(np.full((8, 8, 4), 255, np.uint8))
    return img


@pytest.mark.gpu
def test_image_draw_takes_tint_not_fill():
    img = white_image()

    def scene():
        kiln.fill("blue")
        kiln.stroke("blue")
        img.draw(0, 0, 32, 32)
        kiln.tint(255, 0, 0)
        img.draw(32, 32, 32, 32)
        kiln.tint(255)

    pixels = render(scene)
    assert rgb(pixels, 16, 16) == (255, 255, 255) and rgb(pixels, 48, 48) == RED


@pytest.mark.gpu
def test_fbo_draw_takes_tint():
    class App(kiln.App):
        def setup(self):
            self.fbo = kiln.Fbo()
            self.fbo.allocate(16, 16)

        def draw(self):
            kiln.background(0)
            with self.fbo:
                kiln.clear(255, 255, 255, 255)
            kiln.fill("blue")
            kiln.tint("red")
            self.fbo.draw(0, 0)
            kiln.tint("white")
            self.fbo.draw(32, 32)

    pixels = render_frames(App(), frames=1, size=SIZE)
    assert rgb(pixels, 8, 8) == RED and rgb(pixels, 40, 40) == (255, 255, 255)


@pytest.mark.gpu
def test_mesh_without_vertex_colours_takes_tint_and_with_them_is_tinted():
    plain = kiln.Mesh(vertices=[(0, 0), (32, 0), (32, 32), (0, 32)], indices=[0, 1, 2, 0, 2, 3])
    coloured = kiln.Mesh(
        vertices=[(32, 32), (64, 32), (64, 64), (32, 64)],
        indices=[0, 1, 2, 0, 2, 3],
        colors=[(255, 255, 0)] * 4,
    )

    def scene():
        kiln.fill("blue")
        kiln.tint(255, 0, 0)
        plain.draw()
        coloured.draw()  # yellow times red

    pixels = render(scene)
    assert rgb(pixels, 16, 16) == RED and rgb(pixels, 48, 48) == RED


@pytest.mark.gpu
def test_field_draw_takes_tint():
    food = agents.Field((4, 4), extent=(64.0, 64.0))
    food.values[:] = 1.0

    def scene():
        kiln.fill("blue")
        kiln.tint("red")
        food.draw()
        kiln.tint("white")

    pixels = render(scene)
    assert rgb(pixels, 32, 32) == RED


@pytest.mark.gpu
def test_window_background_takes_colour_strings():
    class App(kiln.App):
        def setup(self):
            kiln.window.background = "#0000ff"

    pixels = render_frames(App(), frames=1, size=(8, 8))
    assert rgb(pixels, 4, 4) == BLUE
    assert tuple(kiln.Color("tomato")) == tuple(kiln.Color.TOMATO)


QUAD = [(0, 0), (32, 0), (32, 32), (0, 32)]


@pytest.mark.gpu
@pytest.mark.parametrize("raw", [False, True])
def test_vbo_and_raw_shader_draws_take_tint(raw):
    class App(kiln.App):
        def setup(self):
            self.vbo = kiln.Vbo(vertices=QUAD, indices=[0, 1, 2, 0, 2, 3])
            self.shader = kiln.Shader(
                vertex=FLAT_VERT,
                fragment="uniform vec4 globalColor; out vec4 c; void main() { c = globalColor; }",
            )

        def draw(self):
            kiln.background(0)
            kiln.fill("blue")
            kiln.stroke("blue")
            kiln.tint("red")
            if raw:
                with self.shader:
                    self.vbo.draw()
            else:
                self.vbo.draw()
            kiln.tint(255)

    pixels = render_frames(App(), frames=1, size=SIZE)
    assert rgb(pixels, 16, 16) == RED


@pytest.mark.gpu
@pytest.mark.parametrize("how", ["wireframe", "lines"])
def test_mesh_wireframe_and_lines_take_tint(how):
    def scene():
        kiln.fill("blue")
        kiln.stroke("blue", width=4)
        kiln.tint("red")
        if how == "wireframe":
            kiln.Mesh(vertices=QUAD, indices=[0, 1, 2, 0, 2, 3]).draw_wireframe()
        else:
            kiln.Mesh(vertices=QUAD, mode=kiln.PrimitiveMode.LINE_LOOP).draw()
        kiln.tint(255)

    pixels = render(scene)
    assert rgb(pixels, 16, 0) == RED or rgb(pixels, 16, 1) == RED
    assert BLUE not in {tuple(int(v) for v in p) for p in pixels[..., :3].reshape(-1, 3)}


FLAT_VERT = """
in vec2 position;
uniform mat4 modelViewProjectionMatrix;
void main() {
    gl_Position = modelViewProjectionMatrix * vec4(position, 0.0, 1.0);
}
"""
