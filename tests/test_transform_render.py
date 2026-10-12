"""Transforms and style scopes, end to end through the renderer (circles only)."""

import math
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
        kiln.circle(10, 0, 5)

    img = render(draw)
    assert px(img, 50, 70) == RED
    assert px(img, 10, 0) == BLACK


def test_translate_ignores_z():
    def draw():
        kiln.set_color(*RED)
        kiln.translate(40, 70, 999)
        kiln.circle(0, 0, 5)

    assert px(render(draw), 40, 70) == RED


def test_rotate_90_degrees_lands_below_origin():
    def draw():
        kiln.set_color(*RED)
        kiln.translate(64, 30)
        kiln.rotate(math.radians(90))
        kiln.circle(50, 0, 6)

    img = render(draw)
    assert px(img, 64, 80) == RED  # below the origin: clockwise on screen
    assert px(img, 114, 30) == BLACK  # not where it would be unrotated


def test_rotate_takes_radians():
    def draw():
        kiln.set_color(*RED)
        kiln.translate(64, 30)
        kiln.rotate(np.pi / 2)
        kiln.circle(50, 0, 6)

    assert px(render(draw), 64, 80) == RED


def test_rotate_negative_is_counterclockwise():
    def draw():
        kiln.set_color(*RED)
        kiln.translate(64, 90)
        kiln.rotate(math.radians(-90))
        kiln.circle(50, 0, 6)

    assert px(render(draw), 64, 40) == RED  # above the origin


def test_scale_uniform_and_non_uniform():
    def draw():
        kiln.set_color(*RED)
        with kiln.transform():
            kiln.scale(2)
            kiln.circle(20, 20, 5)  # centre (40, 40), radius 10
        kiln.translate(0, 64)
        kiln.scale(3, 1)
        kiln.circle(20, 30, 5)  # centre (60, 94), 15 wide and 5 high

    img = render(draw)
    assert px(img, 40, 40) == RED
    assert px(img, 40 + 8, 40) == RED and px(img, 40, 40 - 8) == RED
    assert px(img, 40 + 12, 40) == BLACK
    assert px(img, 60 + 12, 94) == RED  # stretched along x
    assert px(img, 60, 94 + 8) == BLACK  # not along y


def test_nested_transforms():
    def draw():
        kiln.set_color(*RED)
        with kiln.transform():
            kiln.translate(30, 0)
            with kiln.transform():
                kiln.translate(0, 40)
                kiln.circle(0, 0, 5)  # (30, 40)
            kiln.circle(0, 10, 5)  # (30, 10)
        kiln.circle(100, 100, 5)  # back to the identity

    img = render(draw)
    assert px(img, 30, 40) == RED
    assert px(img, 30, 10) == RED
    assert px(img, 100, 100) == RED


def test_transform_restores_matrix():
    seen = []

    def draw():
        with kiln.transform():
            kiln.translate(10, 20)
            kiln.rotate(math.radians(33))
            kiln.scale(2, 3)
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
        kiln.rotate(math.radians(90))
        out["m"] = kiln.current_matrix()
        kiln.reset_matrix()
        out["ident"] = kiln.current_matrix()
        kiln.reset_matrix(out["m"])
        out["loaded"] = kiln.current_matrix()
        kiln.reset_matrix(out["m"][:2])  # 2x3 accepted
        kiln.apply_matrix(out["m"])
        out["multiplied"] = kiln.current_matrix()

    render(draw)
    m = out["m"]
    assert m.shape == (3, 3)
    assert np.allclose(m @ [50, 0, 1], [10, 70, 1])
    assert np.allclose(out["ident"], np.eye(3))
    assert np.allclose(out["loaded"], m)
    assert np.allclose(out["multiplied"], m @ m)


def test_mult_matrix_post_multiplies_like_of():
    """apply_matrix(o) gives current @ o, which differs from o @ current."""
    out = {}
    other = np.array([[2.0, 0.5, 7.0], [0.0, 1.0, -3.0], [0.0, 0.0, 1.0]])

    def draw():
        kiln.translate(10, 20)
        kiln.rotate(math.radians(90))
        out["m"] = kiln.current_matrix()
        kiln.apply_matrix(other)
        out["multiplied"] = kiln.current_matrix()

    render(draw)
    m = out["m"]
    assert not np.allclose(m @ other, other @ m)
    assert np.allclose(out["multiplied"], m @ other)


def test_get_current_matrix_is_a_copy():
    def draw():
        kiln.current_matrix()[0, 2] = 99
        assert kiln.current_matrix()[0, 2] == 0

    render(draw)


def test_transform_restores_the_matrix_on_exit_even_on_an_exception():
    seen = []

    def draw():
        kiln.translate(5, 6)
        with kiln.transform():
            kiln.translate(10, 0)
            kiln.rotate(1.0)
            seen.append(_state.renderer.matrix)
        seen.append(_state.renderer.matrix)
        with pytest.raises(ZeroDivisionError), kiln.transform():
            kiln.scale(3)
            1 / 0  # noqa: B018
        seen.append(_state.renderer.matrix)

    render(draw)
    inside, after, after_raise = seen
    assert inside != after
    assert after == after_raise == (1.0, 0.0, 0.0, 1.0, 5.0, 6.0)


def test_transform_restores_through_a_return_and_draws_like_before():
    def scoped():
        with kiln.transform():
            kiln.translate(40, 70)
            kiln.circle(10, 0, 5)
            return
        kiln.circle(0, 0, 50)  # never reached

    def draw():
        scoped()
        kiln.set_color(*RED)
        kiln.circle(100, 20, 5)  # untransformed again

    img = render(draw)
    assert px(img, 50, 70) == (255, 255, 255)
    assert px(img, 100, 20) == RED


def test_style_called_alone_applies_and_stays():
    seen = []

    class A(kiln.App):
        def draw(self):
            if kiln.clock.frame == 0:
                kiln.style(color=(255, 0, 0), line_width=3, fill=False)
            s = kiln.current_style()
            seen.append((s.color, s.line_width, s.fill))

    render_frames(A(), frames=2, size=(32, 32))
    assert seen == [((255, 0, 0, 255), 3.0, False)] * 2


def test_style_under_with_restores_on_exit_even_on_an_exception():
    seen = []

    def draw():
        kiln.set_color(0, 255, 0)
        with kiln.style(color=(255, 0, 0), blend_mode=kiln.BlendMode.ADD) as scope:
            seen.append(kiln.current_style())
            kiln.set_line_width(7)
        seen.append(kiln.current_style())
        with pytest.raises(KeyError), kiln.style(fill=False):
            raise KeyError
        seen.append(kiln.current_style())
        assert scope is not None

    render(draw)
    inside, after, after_raise = seen
    assert inside.color == (255, 0, 0, 255) and inside.blend_mode == kiln.BlendMode.ADD
    assert after.color == (0, 255, 0, 255) and after.line_width == 1.0
    assert after.blend_mode == kiln.BlendMode.ALPHA
    assert after_raise == after


def test_style_rejects_an_unknown_setting():
    def draw():
        with pytest.raises(TypeError, match="unknown settings"):
            kiln.style(colour=(1, 2, 3))

    render(draw)


def test_style_rejects_a_non_style():
    def draw():
        with pytest.raises(TypeError, match="Style or None"):
            kiln.style({"color": RED})

    render(draw)


def test_transform_refuses_reentry_while_active():
    seen = []

    def draw():
        t = kiln.transform()
        with t:
            kiln.translate(5, 0)
            with pytest.raises(RuntimeError, match="already active"), t:
                pass
            seen.append(_state.renderer.matrix)
        with t:  # left: the same object may be entered again
            seen.append(_state.renderer.matrix)

    render(draw)
    moved, again = seen
    assert moved != again


def test_style_scope_refuses_a_second_enter_or_exit():
    def draw():
        scope = kiln.style(color=RED)
        with scope:
            with pytest.raises(RuntimeError, match="already entered"), scope:
                pass
        with pytest.raises(RuntimeError, match="already entered"), scope:
            pass
        with pytest.raises(RuntimeError, match="not active"):
            scope.__exit__(None, None, None)
        with pytest.raises(RuntimeError, match="not active"):
            kiln.style().__exit__(None, None, None)

    render(draw)


def test_a_scope_spanning_methods_uses_exit_stack():
    import contextlib

    seen = []

    class A(kiln.App):
        def draw(self):
            stack = self.stack = contextlib.ExitStack()
            stack.enter_context(kiln.transform())
            stack.enter_context(kiln.style(color=RED))
            kiln.translate(3, 4)
            self.finish()

        def finish(self):
            self.stack.close()
            seen.append((_state.renderer.matrix, kiln.current_style().color))

    render_frames(A(), frames=1, size=(32, 32))
    assert seen == [((1.0, 0.0, 0.0, 1.0, 0.0, 0.0), (255, 255, 255, 255))]


def test_balanced_frames_do_not_warn():
    def draw():
        with kiln.transform(), kiln.style():
            pass

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        render(draw)


def test_with_style_restores_colour_fill_width_blend():
    seen = []

    def draw():
        kiln.set_color(10, 20, 30, 40)
        kiln.no_fill()
        kiln.set_line_width(3)
        kiln.enable_blend_mode(kiln.BlendMode.SCREEN)
        with kiln.style():
            kiln.set_color(RED)
            kiln.fill()
            kiln.set_line_width(9)
            kiln.disable_blend_mode()
        s = kiln.current_style()
        seen.append((s.color, s.fill, s.line_width, s.blend_mode))

    render(draw)
    assert seen == [((10, 20, 30, 40), False, 3.0, kiln.BlendMode.SCREEN)]


def test_with_style_restores_colour_in_pixels():
    def draw():
        kiln.set_color(0, 0, 255)
        with kiln.style():
            kiln.set_color(*RED)
            kiln.circle(30, 64, 10)
        kiln.circle(90, 64, 10)

    img = render(draw)
    assert px(img, 30, 64) == RED
    assert px(img, 90, 64) == (0, 0, 255)


def test_with_style_breaks_blend_segment():
    """After the with style() block the second circle is alpha-blended, not additive."""

    def draw():
        kiln.set_color(100, 0, 0)
        kiln.circle(40, 64, 20)
        kiln.circle(40, 64, 20)  # alpha over a different red: just 100
        with kiln.style():
            kiln.enable_blend_mode(kiln.BlendMode.ADD)
            kiln.circle(88, 64, 20)
            kiln.circle(88, 64, 20)  # additive: 200
        kiln.circle(88, 64, 10)  # alpha again: replaces with 100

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


def test_style_coerces_plain_int_modes():
    seen = []

    def draw():
        kiln.set_color(*RED)
        st = kiln.current_style()
        st.rect_mode = 1
        st.blend_mode = 2
        kiln.style(st)
        seen.append((kiln.get_rect_mode(), kiln.current_style().blend_mode))
        kiln.rect(64, 64, 20, 20)

    img = render(draw)
    assert seen == [(kiln.RectMode.CENTER, kiln.BlendMode.ADD)]
    assert type(seen[0][0]) is kiln.RectMode and type(seen[0][1]) is kiln.BlendMode
    assert px(img, 56, 56) == RED  # read as CENTER: the rect spans 54..74


def test_style_color_is_0_255_like_set_color():
    seen = []

    def draw():
        kiln.set_color(128, 0, 0)
        seen.append(kiln.current_style().color)
        kiln.rect(0, 0, 64, 128)
        st = kiln.current_style()
        st.color = kiln.Color(0, 128, 0)  # a Color works, alpha defaults to 255
        kiln.style(st)
        seen.append(kiln.current_style().color)
        kiln.rect(64, 0, 64, 128)

    img = render(draw)
    assert seen == [(128, 0, 0, 255), (0, 128, 0, 255)]
    assert px(img, 30, 64) == (128, 0, 0)  # dark red, not 128 / 255 read as 0-1
    assert px(img, 90, 64) == (0, 128, 0)


def test_style_clamps_and_coerces_like_the_setters():
    seen = []

    def draw():
        st = kiln.current_style()
        st.line_width = -3
        st.curve_resolution = 0
        st.poly_mode = 1
        st.color = (10, 20, 30)
        kiln.style(st)
        seen.append(kiln.current_style())
        st.blend_mode = 99
        with pytest.raises(ValueError):
            kiln.style(st)

    render(draw)
    st = seen[0]
    assert (st.line_width, st.curve_resolution) == (0.0, 1)
    assert type(st.poly_mode) is kiln.PolyWindingMode and st.poly_mode == 1
    assert st.color == (10, 20, 30, 255)


def test_negative_style_line_width_does_not_fill_an_outline():
    def draw():
        kiln.set_color(*RED)
        kiln.no_fill()
        st = kiln.current_style()
        st.line_width = -1  # the record's fill marker, if it got through
        kiln.style(st)
        kiln.rect(32, 32, 64, 64)

    assert px(render(draw), 64, 64) == (0, 0, 0)


def test_rect_mode_compares_by_value():
    def draw():
        kiln.set_color(*RED)
        _state.renderer.style.rect_mode = 1  # a plain int, bypassing rect_mode
        kiln.rect(64, 64, 20, 20)
        kiln.draw_rect_rounded(30, 30, 20, 20, 2)
        kiln.draw_rect_rounded_corners(100, 30, 20, 20, 2, 2, 2, 2)

    img = render(draw)
    assert px(img, 56, 56) == RED and px(img, 22, 30) == RED and px(img, 92, 30) == RED


def test_style_persists_across_frames_like_of():
    """oF keeps the style from frame to frame; only the matrix resets."""
    seen = []

    class A(kiln.App):
        def draw(self):
            if kiln.clock.frame == 0:
                kiln.rect_mode(kiln.RectMode.CENTER)
                kiln.set_color(1, 2, 3, 4)
                kiln.no_fill()
                kiln.set_line_width(7)
                kiln.enable_blend_mode(kiln.BlendMode.SCREEN)
            s = kiln.current_style()
            seen.append((s.rect_mode, s.color, s.fill, s.line_width, s.blend_mode))

    render_frames(A(), frames=2, size=(32, 32))
    expected = (kiln.RectMode.CENTER, (1, 2, 3, 4), False, 7.0, kiln.BlendMode.SCREEN)
    assert seen == [expected, expected]


def test_style_applies_a_copy():
    seen = []

    def draw():
        s = kiln.current_style()
        s.color = (255, 0, 0, 255)
        assert kiln.current_style().color == (255, 255, 255, 255)
        s.blend_mode = kiln.BlendMode.ADD
        kiln.style(s)
        s.color = (0, 0, 0, 255)  # later edits do not leak in
        seen.append(kiln.current_style())

    render(draw)
    assert seen[0].color == (255, 0, 0, 255) and seen[0].blend_mode == kiln.BlendMode.ADD


def test_style_breaks_blend_segment():
    def draw():
        kiln.set_color(100, 0, 0)
        s = kiln.current_style()
        s.blend_mode = kiln.BlendMode.ADD
        kiln.style(s)
        kiln.circle(64, 64, 20)
        kiln.circle(64, 64, 20)
        kiln.style(kiln.Style(color=(100, 0, 0, 255)))
        kiln.circle(64, 64, 8)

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
        kiln.circle(16, 16, 8)  # centre (64, 64), radius 32

    img = render(draw)
    row = img[64, :, 0].astype(float) / 255
    coverage = row[64 + 32 - 6 : 64 + 32 + 7].sum()  # across the right edge
    assert coverage == pytest.approx(2.0, abs=0.25)
    assert row[64 + 32] >= 0.98 and row[64 + 32 - 3] == 0 and row[64 + 32 + 3] == 0


def test_orbit_positions_with_transform():
    def draw():
        kiln.set_color(*RED)
        kiln.translate(64, 64)
        for i in range(4):
            with kiln.transform():
                kiln.rotate(math.radians(90 * i))
                kiln.translate(40, 0)
                kiln.circle(0, 0, 5)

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
        seen["m"] = kiln.current_matrix()
        if bulk:
            kiln.rects(np.array([[-15.0, -30.0]]), np.array([[30.0, 60.0]]))
        else:
            kiln.rect(-15, -30, 30, 60)

    img = render_frames(Sketch(draw), frames=1, size=(256, 256), pixel_ratio=pixel_ratio)
    cov = img[:, :, 0].astype(float) / 255
    screen = [(seen["m"] @ [x, y, 1])[:2] * pixel_ratio for x, y in corners]
    return cov, screen


@pytest.mark.parametrize(
    "name,transform",
    [
        ("scale(3, 1)", lambda: kiln.scale(3, 1)),
        ("scale(1, 0.4)", lambda: kiln.scale(1, 0.4)),
        ("rotate then scale", lambda: (kiln.rotate(math.radians(30)), kiln.scale(3, 1))),
        ("scale then rotate (shear)", lambda: (kiln.scale(3, 1), kiln.rotate(math.radians(30)))),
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
        seen["m"] = kiln.current_matrix()
        kiln.circle(0, 0, 30)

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
        kiln.rotate(math.radians(40))
        seen["m"] = kiln.current_matrix()
        kiln.line(-30, 0, 30, 0)

    cov = render(draw, size=(256, 256))[:, :, 0].astype(float) / 255
    a, b = (seen["m"] @ [-30, 0, 1])[:2], (seen["m"] @ [30, 0, 1])[:2]
    assert _edge_thickness(cov, a, b, 3) == pytest.approx(3.0, abs=0.3)
    assert cov.sum() == pytest.approx(np.linalg.norm(b - a) * 3, rel=0.02)
