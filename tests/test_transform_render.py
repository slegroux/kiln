"""Transforms and the style stack, end to end through the renderer (circles only)."""

import warnings

import numpy as np
import pytest

import kiln
from kiln import _state
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

RED = (255, 0, 0)
BLACK = (0, 0, 0)


class Sketch(kiln.App):
    def __init__(self, fn):
        self.fn = fn

    def draw(self):
        kiln.background(0)
        self.fn()


def render(fn, size=(128, 128), frames=1):
    return render_frames(Sketch(fn), frames=frames, size=size)


def px(img, x, y):
    return tuple(int(v) for v in img[y, x, :3])


def test_translate():
    def draw():
        kiln.set_color(*RED)
        kiln.translate(40, 70)
        kiln.draw_circle(10, 0, 5)

    img = render(draw)
    assert px(img, 50, 70) == RED
    assert px(img, 10, 0) == BLACK


def test_translate_ignores_z():
    def draw():
        kiln.set_color(*RED)
        kiln.translate(40, 70, 999)
        kiln.draw_circle(0, 0, 5)

    assert px(render(draw), 40, 70) == RED


def test_rotate_deg_90_lands_below_origin():
    def draw():
        kiln.set_color(*RED)
        kiln.translate(64, 30)
        kiln.rotate_deg(90)
        kiln.draw_circle(50, 0, 6)

    img = render(draw)
    assert px(img, 64, 80) == RED  # below the origin: clockwise on screen
    assert px(img, 114, 30) == BLACK  # not where it would be unrotated


@pytest.mark.parametrize("rotate", ["rotate_rad", "rotate_z_rad"])
def test_rotate_rad_and_alias(rotate):
    def draw():
        kiln.set_color(*RED)
        kiln.translate(64, 30)
        getattr(kiln, rotate)(np.pi / 2)
        kiln.draw_circle(50, 0, 6)

    assert px(render(draw), 64, 80) == RED


def test_rotate_z_deg_alias_negative_is_counterclockwise():
    def draw():
        kiln.set_color(*RED)
        kiln.translate(64, 90)
        kiln.rotate_z_deg(-90)
        kiln.draw_circle(50, 0, 6)

    assert px(render(draw), 64, 40) == RED  # above the origin


def test_scale_uniform_and_non_uniform():
    def draw():
        kiln.set_color(*RED)
        kiln.push_matrix()
        kiln.scale(2)
        kiln.draw_circle(20, 20, 5)  # centre (40, 40), radius 10
        kiln.pop_matrix()
        kiln.translate(0, 64)
        kiln.scale(3, 1)
        kiln.draw_circle(20, 30, 5)  # centre (60, 94), 15 wide and 5 high

    img = render(draw)
    assert px(img, 40, 40) == RED
    assert px(img, 40 + 8, 40) == RED and px(img, 40, 40 - 8) == RED
    assert px(img, 40 + 12, 40) == BLACK
    assert px(img, 60 + 12, 94) == RED  # stretched along x
    assert px(img, 60, 94 + 8) == BLACK  # not along y


def test_nested_push_pop():
    def draw():
        kiln.set_color(*RED)
        kiln.push_matrix()
        kiln.translate(30, 0)
        kiln.push_matrix()
        kiln.translate(0, 40)
        kiln.draw_circle(0, 0, 5)  # (30, 40)
        kiln.pop_matrix()
        kiln.draw_circle(0, 10, 5)  # (30, 10)
        kiln.pop_matrix()
        kiln.draw_circle(100, 100, 5)  # back to the identity

    img = render(draw)
    assert px(img, 30, 40) == RED
    assert px(img, 30, 10) == RED
    assert px(img, 100, 100) == RED


def test_pop_restores_matrix():
    seen = []

    def draw():
        kiln.push_matrix()
        kiln.translate(10, 20)
        kiln.rotate_deg(33)
        kiln.scale(2, 3)
        kiln.pop_matrix()
        seen.append(_state.renderer.matrix)

    render(draw)
    assert seen == [(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)]


def test_matrix_resets_each_frame():
    seen = []

    class A(kiln.App):
        def draw(self):
            seen.append(_state.renderer.matrix)
            kiln.translate(5, 5)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        render_frames(A(), frames=3, size=(32, 32))
    assert seen == [(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)] * 3


def test_get_load_mult_matrix():
    out = {}

    def draw():
        kiln.translate(10, 20)
        kiln.rotate_deg(90)
        out["m"] = kiln.get_current_matrix()
        kiln.load_identity_matrix()
        out["ident"] = kiln.get_current_matrix()
        kiln.load_matrix(out["m"])
        out["loaded"] = kiln.get_current_matrix()
        kiln.load_matrix(out["m"][:2])  # 2x3 accepted
        kiln.mult_matrix(out["m"])
        out["multiplied"] = kiln.get_current_matrix()

    render(draw)
    m = out["m"]
    assert m.shape == (3, 3)
    assert np.allclose(m @ [50, 0, 1], [10, 70, 1])
    assert np.allclose(out["ident"], np.eye(3))
    assert np.allclose(out["loaded"], m)
    assert np.allclose(out["multiplied"], m @ m)


def test_mult_matrix_post_multiplies_like_of():
    """mult_matrix(o) gives current @ o, which differs from o @ current."""
    out = {}
    other = np.array([[2.0, 0.5, 7.0], [0.0, 1.0, -3.0], [0.0, 0.0, 1.0]])

    def draw():
        kiln.translate(10, 20)
        kiln.rotate_deg(90)
        out["m"] = kiln.get_current_matrix()
        kiln.mult_matrix(other)
        out["multiplied"] = kiln.get_current_matrix()

    render(draw)
    m = out["m"]
    assert not np.allclose(m @ other, other @ m)
    assert np.allclose(out["multiplied"], m @ other)


def test_get_current_matrix_is_a_copy():
    def draw():
        kiln.get_current_matrix()[0, 2] = 99
        assert kiln.get_current_matrix()[0, 2] == 0

    render(draw)


def test_underflow_is_ignored_with_one_warning_like_of():
    seen = []

    class A(kiln.App):
        def draw(self):
            kiln.translate(5, 6)
            kiln.set_color(*RED)
            kiln.pop_matrix()
            kiln.pop_style()
            kiln.pop_matrix()
            seen.append((_state.renderer.matrix, kiln.get_style().color))

    with pytest.warns(RuntimeWarning, match="without a matching push_matrix") as caught:
        render_frames(A(), frames=3, size=(32, 32))
    assert len(caught) == 1  # once per window, not per call or per frame
    assert seen == [((1.0, 0.0, 0.0, 1.0, 5.0, 6.0), (255, 0, 0, 255))] * 3


def test_pop_style_underflow_warns_too():
    def draw():
        kiln.pop_style()

    with pytest.warns(RuntimeWarning, match="without a matching push_style"):
        render(draw)


def test_unbalanced_push_warns_once():
    class A(kiln.App):
        def draw(self):
            kiln.push_matrix()

    with pytest.warns(RuntimeWarning, match="unpopped push_matrix") as caught:
        render_frames(A(), frames=3, size=(32, 32))
    assert len(caught) == 1
    # It points at the sketch's draw, not at Kiln's frame loop.
    assert caught[0].filename == __file__
    assert caught[0].lineno == A.draw.__code__.co_firstlineno
    assert str(caught[0].message).startswith("Frame 0 ended with 1 unpopped push_matrix")


def test_balanced_frames_do_not_warn():
    def draw():
        kiln.push_matrix()
        kiln.push_style()
        kiln.pop_style()
        kiln.pop_matrix()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        render(draw)


def test_pop_style_restores_colour_fill_width_blend():
    seen = []

    def draw():
        kiln.set_color(10, 20, 30, 40)
        kiln.no_fill()
        kiln.set_line_width(3)
        kiln.enable_blend_mode(kiln.BlendMode.SCREEN)
        kiln.push_style()
        kiln.set_color(RED)
        kiln.fill()
        kiln.set_line_width(9)
        kiln.disable_blend_mode()
        kiln.pop_style()
        s = kiln.get_style()
        seen.append((s.color, s.fill, s.line_width, s.blend_mode))

    render(draw)
    assert seen == [((10, 20, 30, 40), False, 3.0, kiln.BlendMode.SCREEN)]


def test_pop_style_restores_colour_in_pixels():
    def draw():
        kiln.set_color(0, 0, 255)
        kiln.push_style()
        kiln.set_color(*RED)
        kiln.draw_circle(30, 64, 10)
        kiln.pop_style()
        kiln.draw_circle(90, 64, 10)

    img = render(draw)
    assert px(img, 30, 64) == RED
    assert px(img, 90, 64) == (0, 0, 255)


def test_pop_style_breaks_blend_segment():
    """After pop_style the second circle is alpha-blended, not additive."""

    def draw():
        kiln.set_color(100, 0, 0)
        kiln.draw_circle(40, 64, 20)
        kiln.draw_circle(40, 64, 20)  # alpha over a different red: just 100
        kiln.push_style()
        kiln.enable_blend_mode(kiln.BlendMode.ADD)
        kiln.draw_circle(88, 64, 20)
        kiln.draw_circle(88, 64, 20)  # additive: 200
        kiln.pop_style()
        kiln.draw_circle(88, 64, 10)  # alpha again: replaces with 100

    img = render(draw)
    assert px(img, 40, 64) == (100, 0, 0)
    assert px(img, 88 + 15, 64) == (200, 0, 0)  # outside the small circle: still additive
    assert px(img, 88, 64) == (100, 0, 0)  # not 300: not additive


def test_style_copy_copies_every_field():
    import dataclasses

    fields = dataclasses.fields(kiln.Style)
    sentinels = {f.name: object() for f in fields if f.init}
    style = kiln.Style(**sentinels)
    for f in fields:
        if not f.init:  # private caches such as _rgba
            sentinels[f.name] = object()
            setattr(style, f.name, sentinels[f.name])
    copied = style.copy()
    for name, value in sentinels.items():
        assert getattr(copied, name) is value, name


def test_set_style_coerces_plain_int_modes():
    seen = []

    def draw():
        kiln.set_color(*RED)
        st = kiln.get_style()
        st.rect_mode = 1
        st.blend_mode = 2
        kiln.set_style(st)
        seen.append((kiln.get_rect_mode(), kiln.get_style().blend_mode))
        kiln.draw_rectangle(64, 64, 20, 20)

    img = render(draw)
    assert seen == [(kiln.RectMode.CENTER, kiln.BlendMode.ADD)]
    assert type(seen[0][0]) is kiln.RectMode and type(seen[0][1]) is kiln.BlendMode
    assert px(img, 56, 56) == RED  # read as CENTER: the rect spans 54..74


def test_style_color_is_0_255_like_set_color():
    seen = []

    def draw():
        kiln.set_color(128, 0, 0)
        seen.append(kiln.get_style().color)
        kiln.draw_rectangle(0, 0, 64, 128)
        st = kiln.get_style()
        st.color = kiln.Color(0, 128, 0)  # a Color works, alpha defaults to 255
        kiln.set_style(st)
        seen.append(kiln.get_style().color)
        kiln.draw_rectangle(64, 0, 64, 128)

    img = render(draw)
    assert seen == [(128, 0, 0, 255), (0, 128, 0, 255)]
    assert px(img, 30, 64) == (128, 0, 0)  # dark red, not 128 / 255 read as 0-1
    assert px(img, 90, 64) == (0, 128, 0)


def test_set_style_clamps_and_coerces_like_the_setters():
    seen = []

    def draw():
        st = kiln.get_style()
        st.line_width = -3
        st.curve_resolution = 0
        st.poly_mode = 1
        st.color = (10, 20, 30)
        kiln.set_style(st)
        seen.append(kiln.get_style())
        st.blend_mode = 99
        with pytest.raises(ValueError):
            kiln.set_style(st)

    render(draw)
    st = seen[0]
    assert (st.line_width, st.curve_resolution) == (0.0, 1)
    assert type(st.poly_mode) is kiln.PolyWindingMode and st.poly_mode == 1
    assert st.color == (10, 20, 30, 255)


def test_negative_style_line_width_does_not_fill_an_outline():
    def draw():
        kiln.set_color(*RED)
        kiln.no_fill()
        st = kiln.get_style()
        st.line_width = -1  # the record's fill marker, if it got through
        kiln.set_style(st)
        kiln.draw_rectangle(32, 32, 64, 64)

    assert px(render(draw), 64, 64) == (0, 0, 0)


def test_rect_mode_compares_by_value():
    def draw():
        kiln.set_color(*RED)
        _state.renderer.style.rect_mode = 1  # a plain int, bypassing set_rect_mode
        kiln.draw_rectangle(64, 64, 20, 20)
        kiln.draw_rect_rounded(30, 30, 20, 20, 2)
        kiln.draw_rect_rounded_corners(100, 30, 20, 20, 2, 2, 2, 2)

    img = render(draw)
    assert px(img, 56, 56) == RED and px(img, 22, 30) == RED and px(img, 92, 30) == RED


def test_style_persists_across_frames_like_of():
    """oF keeps the style from frame to frame; only the matrix resets."""
    seen = []

    class A(kiln.App):
        def draw(self):
            if kiln.get_frame_num() == 0:
                kiln.set_rect_mode(kiln.RectMode.CENTER)
                kiln.set_color(1, 2, 3, 4)
                kiln.no_fill()
                kiln.set_line_width(7)
                kiln.enable_blend_mode(kiln.BlendMode.SCREEN)
            s = kiln.get_style()
            seen.append((s.rect_mode, s.color, s.fill, s.line_width, s.blend_mode))

    render_frames(A(), frames=2, size=(32, 32))
    expected = (kiln.RectMode.CENTER, (1, 2, 3, 4), False, 7.0, kiln.BlendMode.SCREEN)
    assert seen == [expected, expected]


def test_set_style_applies_a_copy():
    seen = []

    def draw():
        s = kiln.get_style()
        s.color = (255, 0, 0, 255)
        assert kiln.get_style().color == (255, 255, 255, 255)
        s.blend_mode = kiln.BlendMode.ADD
        kiln.set_style(s)
        s.color = (0, 0, 0, 255)  # later edits do not leak in
        seen.append(kiln.get_style())

    render(draw)
    assert seen[0].color == (255, 0, 0, 255) and seen[0].blend_mode == kiln.BlendMode.ADD


def test_set_style_breaks_blend_segment():
    def draw():
        kiln.set_color(100, 0, 0)
        s = kiln.get_style()
        s.blend_mode = kiln.BlendMode.ADD
        kiln.set_style(s)
        kiln.draw_circle(64, 64, 20)
        kiln.draw_circle(64, 64, 20)
        kiln.set_style(kiln.Style(color=(100, 0, 0, 255)))
        kiln.draw_circle(64, 64, 8)

    img = render(draw)
    assert px(img, 64 + 15, 64) == (200, 0, 0)
    assert px(img, 64, 64) == (100, 0, 0)


def test_stroke_width_is_constant_under_scale():
    """scale(4) with a 2 point outline gives a ~2 px ring, not ~8 px."""

    def draw():
        kiln.set_color(255)
        kiln.no_fill()
        kiln.set_line_width(2)
        kiln.scale(4)
        kiln.draw_circle(16, 16, 8)  # centre (64, 64), radius 32

    img = render(draw)
    row = img[64, :, 0].astype(float) / 255
    coverage = row[64 + 32 - 6 : 64 + 32 + 7].sum()  # across the right edge
    assert coverage == pytest.approx(2.0, abs=0.25)
    assert row[64 + 32] >= 0.98 and row[64 + 32 - 3] == 0 and row[64 + 32 + 3] == 0


def test_orbit_positions_with_push_pop():
    def draw():
        kiln.set_color(*RED)
        kiln.translate(64, 64)
        for i in range(4):
            kiln.push_matrix()
            kiln.rotate_deg(90 * i)
            kiln.translate(40, 0)
            kiln.draw_circle(0, 0, 5)
            kiln.pop_matrix()

    img = render(draw)
    for x, y in [(104, 64), (64, 104), (24, 64), (64, 24)]:
        assert px(img, x, y) == RED


def _edge_thickness(cov, a, b, width):
    """Ink across the middle third of the screen edge a-b, per unit length: its thickness."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    h, w = cov.shape
    ys, xs = np.mgrid[0:h, 0:w]
    rel = np.stack([xs + 0.5, ys + 0.5], -1) - a
    length = np.linalg.norm(b - a)
    u = (b - a) / length
    along = rel @ u
    perp = np.abs(rel @ np.array([-u[1], u[0]]))
    strip = (along > length / 3) & (along < 2 * length / 3) & (perp < width / 2 + 3)
    return cov[strip].sum() / (length / 3)


def _rect_outline(transform, width, pixel_ratio=1.0, bulk=False):
    """Renders a 30x60 rect outline under ``transform``; returns coverage and screen corners."""
    corners = [(-15, -30), (15, -30), (15, 30), (-15, 30)]
    seen = {}

    def draw():
        kiln.set_color(*RED)
        kiln.no_fill()
        kiln.set_line_width(width)
        kiln.translate(128, 128)
        transform()
        seen["m"] = kiln.get_current_matrix()
        if bulk:
            kiln.draw_rectangles(np.array([[-15.0, -30.0]]), np.array([[30.0, 60.0]]))
        else:
            kiln.draw_rectangle(-15, -30, 30, 60)

    img = render_frames(Sketch(draw), frames=1, size=(256, 256), pixel_ratio=pixel_ratio)
    cov = img[:, :, 0].astype(float) / 255
    screen = [(seen["m"] @ [x, y, 1])[:2] * pixel_ratio for x, y in corners]
    return cov, screen


@pytest.mark.parametrize(
    "name,transform",
    [
        ("scale(3, 1)", lambda: kiln.scale(3, 1)),
        ("scale(1, 0.4)", lambda: kiln.scale(1, 0.4)),
        ("rotate then scale", lambda: (kiln.rotate_deg(30), kiln.scale(3, 1))),
        ("scale then rotate (shear)", lambda: (kiln.scale(3, 1), kiln.rotate_deg(30))),
    ],
)
def test_stroke_width_is_constant_under_any_transform(name, transform):
    """Every edge of a 4 pt outline is 4 px thick, whatever the matrix does to the rect."""
    cov, screen = _rect_outline(transform, 4)
    for i in range(4):
        thickness = _edge_thickness(cov, screen[i], screen[(i + 1) % 4], 4)
        assert thickness == pytest.approx(4.0, abs=0.5), (name, i)


@pytest.mark.parametrize("width_pt", [2.0, 4.0])
def test_stroke_width_under_non_uniform_scale_is_in_points_on_retina(width_pt):
    """width_px = width_pt * pixel_ratio on every edge, as for mesh strokes (item 7)."""
    cov, screen = _rect_outline(lambda: kiln.scale(3, 1), width_pt, pixel_ratio=2.0)
    width_px = width_pt * 2.0
    for i in range(4):
        assert _edge_thickness(cov, screen[i], screen[(i + 1) % 4], width_px) == pytest.approx(
            width_px, abs=0.5
        )


def test_bulk_rectangles_keep_constant_stroke_under_non_uniform_scale():
    cov, screen = _rect_outline(lambda: kiln.scale(3, 1), 4, bulk=True)
    immediate, _ = _rect_outline(lambda: kiln.scale(3, 1), 4)
    assert np.array_equal(cov, immediate)
    for i in range(4):
        assert _edge_thickness(cov, screen[i], screen[(i + 1) % 4], 4) == pytest.approx(
            4.0, abs=0.5
        )


@pytest.mark.parametrize("transform", [lambda: kiln.scale(3, 1), lambda: kiln.scale(0.5, 2)])
def test_ellipse_and_circle_strokes_are_even_under_non_uniform_scale(transform):
    """A circle under scale(3, 1) is a screen ellipse whose outline stays 4 px at both ends."""
    seen = {}

    def draw():
        kiln.set_color(*RED)
        kiln.no_fill()
        kiln.set_line_width(4)
        kiln.translate(128, 128)
        transform()
        seen["m"] = kiln.get_current_matrix()
        kiln.draw_circle(0, 0, 30)

    cov = render(draw, size=(256, 256))[:, :, 0].astype(float) / 255
    rx, ry = 30 * seen["m"][0, 0], 30 * seen["m"][1, 1]
    across_x = cov[128, int(128 + rx) - 8 : int(128 + rx) + 9].sum()
    across_y = cov[int(128 + ry) - 8 : int(128 + ry) + 9, 128].sum()
    assert across_x == pytest.approx(4.0, abs=0.5)
    assert across_y == pytest.approx(4.0, abs=0.5)


def test_line_width_is_constant_under_shear():
    """A line under scale-then-rotate keeps its width perpendicular to it on screen."""
    seen = {}

    def draw():
        kiln.set_color(*RED)
        kiln.set_line_width(3)
        kiln.translate(128, 128)
        kiln.scale(3, 1)
        kiln.rotate_deg(40)
        seen["m"] = kiln.get_current_matrix()
        kiln.draw_line(-30, 0, 30, 0)

    cov = render(draw, size=(256, 256))[:, :, 0].astype(float) / 255
    a, b = (seen["m"] @ [-30, 0, 1])[:2], (seen["m"] @ [30, 0, 1])[:2]
    assert _edge_thickness(cov, a, b, 3) == pytest.approx(3.0, abs=0.3)
    assert cov.sum() == pytest.approx(np.linalg.norm(b - a) * 3, rel=0.02)
