"""Transforms and style scopes, end to end through the renderer (circles only)."""

import math
import warnings
from functools import partial

import numpy as np
import pytest
from _sketch import DrawSketch, render
from _sketch import rgb as px
from conftest import raises_bad_type

import kiln
from kiln import _state
from kiln.testing import render_frames

RED = (255, 0, 0)
BLACK = (0, 0, 0)


render = partial(render, sketch=DrawSketch, size=(128, 128))


@pytest.mark.gpu
def test_translate():
    def draw():
        kiln.fill(*RED)
        kiln.translate(40, 70)
        kiln.circle(10, 0, 5)

    img = render(draw)
    assert px(img, 50, 70) == RED
    assert px(img, 10, 0) == BLACK


@pytest.mark.gpu
def test_translate_ignores_z():
    def draw():
        kiln.fill(*RED)
        kiln.translate(40, 70, 999)
        kiln.circle(0, 0, 5)

    assert px(render(draw), 40, 70) == RED


@pytest.mark.gpu
def test_rotate_90_degrees_lands_below_origin():
    def draw():
        kiln.fill(*RED)
        kiln.translate(64, 30)
        kiln.rotate(math.radians(90))
        kiln.circle(50, 0, 6)

    img = render(draw)
    assert px(img, 64, 80) == RED  # below the origin: clockwise on screen
    assert px(img, 114, 30) == BLACK  # not where it would be unrotated


@pytest.mark.gpu
def test_rotate_takes_radians():
    def draw():
        kiln.fill(*RED)
        kiln.translate(64, 30)
        kiln.rotate(np.pi / 2)
        kiln.circle(50, 0, 6)

    assert px(render(draw), 64, 80) == RED


@pytest.mark.gpu
def test_rotate_negative_is_counterclockwise():
    def draw():
        kiln.fill(*RED)
        kiln.translate(64, 90)
        kiln.rotate(math.radians(-90))
        kiln.circle(50, 0, 6)

    assert px(render(draw), 64, 40) == RED  # above the origin


@pytest.mark.gpu
def test_scale_uniform_and_non_uniform():
    def draw():
        kiln.fill(*RED)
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


@pytest.mark.gpu
def test_nested_transforms():
    def draw():
        kiln.fill(*RED)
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


@pytest.mark.gpu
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


@pytest.mark.gpu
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


@pytest.mark.gpu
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


@pytest.mark.gpu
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


@pytest.mark.gpu
def test_get_current_matrix_is_a_copy():
    def draw():
        kiln.current_matrix()[0, 2] = 99
        assert kiln.current_matrix()[0, 2] == 0

    render(draw)


@pytest.mark.gpu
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


@pytest.mark.gpu
def test_transform_restores_through_a_return_and_draws_like_before():
    def scoped():
        with kiln.transform():
            kiln.translate(40, 70)
            kiln.circle(10, 0, 5)
            return
        kiln.circle(0, 0, 50)  # never reached

    def draw():
        scoped()
        kiln.fill(*RED)
        kiln.circle(100, 20, 5)  # untransformed again

    img = render(draw)
    assert px(img, 50, 70) == (255, 255, 255)
    assert px(img, 100, 20) == RED


@pytest.mark.gpu
def test_style_called_alone_applies_and_stays():
    seen = []

    class A(kiln.App):
        def draw(self):
            if kiln.clock.frame == 0:
                kiln.style(fill=None, stroke=(255, 0, 0), stroke_width=3)
            s = kiln.current_style()
            seen.append((s.fill, s.stroke, s.stroke_width))

    render_frames(A(), frames=2, size=(32, 32))
    assert seen == [(None, (255, 0, 0, 255), 3.0)] * 2


@pytest.mark.gpu
def test_style_under_with_restores_on_exit_even_on_an_exception():
    seen = []

    def draw():
        kiln.fill(0, 255, 0)
        with kiln.style(fill=(255, 0, 0), blend=kiln.Blend.ADD) as scope:
            seen.append(kiln.current_style())
            kiln.stroke(width=7)
        seen.append(kiln.current_style())
        with pytest.raises(KeyError), kiln.style(fill=None):
            raise KeyError
        seen.append(kiln.current_style())
        assert scope is not None

    render(draw)
    inside, after, after_raise = seen
    assert inside.fill == (255, 0, 0, 255) and inside.blend == kiln.Blend.ADD
    assert after.fill == (0, 255, 0, 255) and after.stroke_width == 1.0
    assert after.blend == kiln.Blend.ALPHA
    assert after_raise == after


@pytest.mark.gpu
def test_style_rejects_an_unknown_setting():
    def draw():
        with pytest.raises(TypeError, match="unknown setting"):
            kiln.style(colour=(1, 2, 3))

    render(draw)


@pytest.mark.gpu
@pytest.mark.kiln_messages
def test_style_rejects_a_non_style():
    def draw():
        with raises_bad_type(TypeError, match="Style or None", param="s"):
            kiln.style({"color": RED})

    render(draw)


@pytest.mark.gpu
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


@pytest.mark.gpu
def test_style_scope_refuses_a_second_enter_or_exit():
    def draw():
        scope = kiln.style(fill=RED)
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


@pytest.mark.gpu
def test_a_scope_spanning_methods_uses_exit_stack():
    import contextlib

    seen = []

    class A(kiln.App):
        def draw(self):
            stack = self.stack = contextlib.ExitStack()
            stack.enter_context(kiln.transform())
            stack.enter_context(kiln.style(fill=RED))
            kiln.translate(3, 4)
            self.finish()

        def finish(self):
            self.stack.close()
            seen.append((_state.renderer.matrix, kiln.current_style().fill))

    render_frames(A(), frames=1, size=(32, 32))
    assert seen == [((1.0, 0.0, 0.0, 1.0, 0.0, 0.0), (255, 255, 255, 255))]


@pytest.mark.gpu
def test_balanced_frames_do_not_warn():
    def draw():
        with kiln.transform(), kiln.style():
            pass

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        render(draw)


@pytest.mark.gpu
def test_with_style_restores_colour_fill_width_blend():
    seen = []

    def draw():
        kiln.fill(None)
        kiln.stroke(10, 20, 30, 40, width=3)
        kiln.blend(kiln.Blend.SCREEN)
        with kiln.style():
            kiln.fill(RED)
            kiln.stroke(None, width=9)
            kiln.blend(kiln.Blend.REPLACE)
        s = kiln.current_style()
        seen.append((s.fill, s.stroke, s.stroke_width, s.blend))

    render(draw)
    assert seen == [(None, (10, 20, 30, 40), 3.0, kiln.Blend.SCREEN)]


@pytest.mark.gpu
def test_with_style_restores_colour_in_pixels():
    def draw():
        kiln.fill(0, 0, 255)
        with kiln.style():
            kiln.fill(*RED)
            kiln.circle(30, 64, 10)
        kiln.circle(90, 64, 10)

    img = render(draw)
    assert px(img, 30, 64) == RED
    assert px(img, 90, 64) == (0, 0, 255)


@pytest.mark.gpu
def test_with_style_breaks_blend_segment():
    """After the with style() block the second circle is alpha-blended, not additive."""

    def draw():
        kiln.fill(100, 0, 0)
        kiln.circle(40, 64, 20)
        kiln.circle(40, 64, 20)  # alpha over a different red: just 100
        with kiln.style():
            kiln.blend(kiln.Blend.ADD)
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
    style = kiln.Style()
    for name, value in sentinels.items():  # set, not passed: Style() checks its arguments
        setattr(style, name, value)
    for f in fields:
        if not f.init:  # private caches such as _fill_rgba
            sentinels[f.name] = object()
            setattr(style, f.name, sentinels[f.name])
    copied = style.copy()
    for name, value in sentinels.items():
        assert getattr(copied, name) is value, name


@pytest.mark.gpu
def test_style_coerces_plain_string_modes():
    seen = []

    def draw():
        kiln.fill(*RED)
        st = kiln.current_style()
        st.rect_mode = "center"
        st.blend = "ADD"
        kiln.style(st)
        seen.append((kiln.current_style().rect_mode, kiln.current_style().blend))
        kiln.rect(64, 64, 20, 20)

    img = render(draw)
    assert seen == [(kiln.RectMode.CENTER, kiln.Blend.ADD)]
    assert type(seen[0][0]) is kiln.RectMode and type(seen[0][1]) is kiln.Blend
    assert px(img, 56, 56) == RED  # read as CENTER: the rect spans 54..74


@pytest.mark.gpu
def test_style_color_is_0_255_like_set_color():
    seen = []

    def draw():
        kiln.fill(128, 0, 0)
        seen.append(kiln.current_style().fill)
        kiln.rect(0, 0, 64, 128)
        st = kiln.current_style()
        st.fill = kiln.Color(0, 128, 0)  # a Color works, alpha defaults to 255
        kiln.style(st)
        seen.append(kiln.current_style().fill)
        kiln.rect(64, 0, 64, 128)

    img = render(draw)
    assert seen == [(128, 0, 0, 255), (0, 128, 0, 255)]
    assert px(img, 30, 64) == (128, 0, 0)  # dark red, not 128 / 255 read as 0-1
    assert px(img, 90, 64) == (0, 128, 0)


@pytest.mark.gpu
def test_style_clamps_and_coerces_like_the_setters():
    seen = []

    def draw():
        st = kiln.current_style()
        st.stroke_width = -3
        st.curve_resolution = 0
        st.winding = "nonzero"
        st.fill = (10, 20, 30)
        kiln.style(st)
        seen.append(kiln.current_style())
        st.blend = "bogus"
        with pytest.raises(ValueError):
            kiln.style(st)

    render(draw)
    st = seen[0]
    assert (st.stroke_width, st.curve_resolution) == (0.0, 1)
    assert type(st.winding) is kiln.Winding and st.winding == "nonzero"
    assert st.fill == (10, 20, 30, 255)


@pytest.mark.gpu
def test_negative_style_line_width_does_not_fill_an_outline():
    def draw():
        kiln.fill(*RED)
        kiln.fill(None)
        kiln.stroke(*RED)
        st = kiln.current_style()
        st.stroke_width = -1  # the record's fill marker, if it got through
        kiln.style(st)
        kiln.rect(32, 32, 64, 64)

    assert px(render(draw), 64, 64) == (0, 0, 0)


@pytest.mark.gpu
def test_rect_mode_compares_by_value():
    def draw():
        kiln.fill(*RED)
        _state.renderer.style.rect_mode = "center"  # a plain str, bypassing rect_mode
        kiln.rect(64, 64, 20, 20)
        kiln.rect(30, 30, 20, 20, radius=2)
        kiln.rect(100, 30, 20, 20, radius=(2, 2, 2, 2))

    img = render(draw)
    assert px(img, 56, 56) == RED and px(img, 22, 30) == RED and px(img, 92, 30) == RED


@pytest.mark.gpu
def test_style_persists_across_frames_like_of():
    """The style is kept from frame to frame; only the matrix resets."""
    seen = []

    class A(kiln.App):
        def draw(self):
            if kiln.clock.frame == 0:
                kiln.rect_mode(kiln.RectMode.CENTER)
                kiln.fill(None)
                kiln.stroke(1, 2, 3, 4, width=7)
                kiln.blend(kiln.Blend.SCREEN)
            s = kiln.current_style()
            seen.append((s.rect_mode, s.fill, s.stroke, s.stroke_width, s.blend))

    render_frames(A(), frames=2, size=(32, 32))
    expected = (kiln.RectMode.CENTER, None, (1, 2, 3, 4), 7.0, kiln.Blend.SCREEN)
    assert seen == [expected, expected]


@pytest.mark.gpu
def test_style_applies_a_copy():
    seen = []

    def draw():
        s = kiln.current_style()
        s.fill = (255, 0, 0, 255)
        assert kiln.current_style().fill == (255, 255, 255, 255)
        s.blend = kiln.Blend.ADD
        kiln.style(s)
        s.fill = (0, 0, 0, 255)  # later edits do not leak in
        seen.append(kiln.current_style())

    render(draw)
    assert seen[0].fill == (255, 0, 0, 255) and seen[0].blend == kiln.Blend.ADD


@pytest.mark.gpu
def test_style_breaks_blend_segment():
    def draw():
        kiln.fill(100, 0, 0)
        s = kiln.current_style()
        s.blend = kiln.Blend.ADD
        kiln.style(s)
        kiln.circle(64, 64, 20)
        kiln.circle(64, 64, 20)
        kiln.style(kiln.Style(fill=(100, 0, 0, 255)))
        kiln.circle(64, 64, 8)

    img = render(draw)
    assert px(img, 64 + 15, 64) == (200, 0, 0)
    assert px(img, 64, 64) == (100, 0, 0)


@pytest.mark.gpu
def test_stroke_width_is_constant_under_scale():
    """scale(4) with a 2 point outline gives a ~2 px ring, not ~8 px."""

    def draw():
        kiln.fill(255)
        kiln.fill(None)
        kiln.stroke(255)
        kiln.stroke(width=2)
        kiln.scale(4)
        kiln.circle(16, 16, 8)  # centre (64, 64), radius 32

    img = render(draw)
    row = img[64, :, 0].astype(float) / 255
    coverage = row[64 + 32 - 6 : 64 + 32 + 7].sum()  # across the right edge
    assert coverage == pytest.approx(2.0, abs=0.25)
    assert row[64 + 32] >= 0.98 and row[64 + 32 - 3] == 0 and row[64 + 32 + 3] == 0


@pytest.mark.gpu
def test_orbit_positions_with_transform():
    def draw():
        kiln.fill(*RED)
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
        kiln.fill(*RED)
        kiln.fill(None)
        kiln.stroke(*RED)
        kiln.stroke(width=width)
        kiln.translate(128, 128)
        transform()
        seen["m"] = kiln.current_matrix()
        if bulk:
            kiln.rects(np.array([[-15.0, -30.0]]), np.array([[30.0, 60.0]]))
        else:
            kiln.rect(-15, -30, 30, 60)

    img = render_frames(DrawSketch(draw), frames=1, size=(256, 256), pixel_ratio=pixel_ratio)
    cov = img[:, :, 0].astype(float) / 255
    screen = [(seen["m"] @ [x, y, 1])[:2] * pixel_ratio for x, y in corners]
    return cov, screen


@pytest.mark.gpu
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


@pytest.mark.gpu
@pytest.mark.parametrize("width_pt", [2.0, 4.0])
def test_stroke_width_under_non_uniform_scale_is_in_points_on_retina(width_pt):
    """width_px = width_pt * pixel_ratio on every edge, as for mesh strokes."""
    cov, screen = _rect_outline(lambda: kiln.scale(3, 1), width_pt, pixel_ratio=2.0)
    width_px = width_pt * 2.0
    for i in range(4):
        assert _edge_thickness(cov, screen[i], screen[(i + 1) % 4], width_px) == pytest.approx(
            width_px, abs=0.5
        )


@pytest.mark.gpu
def test_bulk_rectangles_keep_constant_stroke_under_non_uniform_scale():
    cov, screen = _rect_outline(lambda: kiln.scale(3, 1), 4, bulk=True)
    immediate, _ = _rect_outline(lambda: kiln.scale(3, 1), 4)
    assert np.array_equal(cov, immediate)
    for i in range(4):
        assert _edge_thickness(cov, screen[i], screen[(i + 1) % 4], 4) == pytest.approx(
            4.0, abs=0.5
        )


@pytest.mark.gpu
@pytest.mark.parametrize("transform", [lambda: kiln.scale(3, 1), lambda: kiln.scale(0.5, 2)])
def test_ellipse_and_circle_strokes_are_even_under_non_uniform_scale(transform):
    """A circle under scale(3, 1) is a screen ellipse whose outline stays 4 px at both ends."""
    seen = {}

    def draw():
        kiln.fill(*RED)
        kiln.fill(None)
        kiln.stroke(*RED)
        kiln.stroke(width=4)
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


@pytest.mark.gpu
def test_line_width_is_constant_under_shear():
    """A line under scale-then-rotate keeps its width perpendicular to it on screen."""
    seen = {}

    def draw():
        kiln.fill(*RED)
        kiln.stroke(width=3)
        kiln.translate(128, 128)
        kiln.scale(3, 1)
        kiln.rotate(math.radians(40))
        seen["m"] = kiln.current_matrix()
        kiln.line(-30, 0, 30, 0)

    cov = render(draw, size=(256, 256))[:, :, 0].astype(float) / 255
    a, b = (seen["m"] @ [-30, 0, 1])[:2], (seen["m"] @ [30, 0, 1])[:2]
    assert _edge_thickness(cov, a, b, 3) == pytest.approx(3.0, abs=0.3)
    assert cov.sum() == pytest.approx(np.linalg.norm(b - a) * 3, rel=0.02)
