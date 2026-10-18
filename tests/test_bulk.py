"""Bulk numpy drawing must match the immediate draw calls pixel for pixel."""

import math
from functools import partial

import numpy as np
import pytest
from _sketch import DrawSketch, render

import kiln

SIZE = (200, 160)


render = partial(render, sketch=DrawSketch, size=SIZE, bg=(10, 20, 30))


def make(n, seed=1):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-10, 210, (n, 2))
    sizes = rng.uniform(1, 12, (n, 2))
    colors = rng.integers(0, 256, (n, 4)).astype(float)
    return xy, sizes, colors


def same(immediate, bulk):
    a, b = render(immediate), render(bulk)
    assert a[:, :, :3].any(axis=2).sum() > 100  # something was drawn
    assert np.array_equal(a, b)


@pytest.mark.gpu
@pytest.mark.parametrize("fill", [True, False])
def test_circles_match_immediate(fill):
    xy, sizes, colors = make(1000)
    radius = sizes[:, 0]

    def setup():
        if not fill:  # the colours outline the circles
            kiln.fill(None)
            kiln.stroke(255)
        kiln.stroke(width=2)

    def immediate():
        setup()
        for (x, y), r, c in zip(xy, radius, colors, strict=True):
            (kiln.fill if fill else kiln.stroke)(c)
            kiln.circle(x, y, r)

    def bulk():
        setup()
        kiln.circles(xy, radius, colors)

    same(immediate, bulk)


@pytest.mark.gpu
def test_ellipses_match_immediate():
    xy, sizes, colors = make(1000, 2)

    def immediate():
        for (x, y), (w, h), c in zip(xy, sizes, colors, strict=True):
            kiln.fill(c)
            kiln.ellipse(x, y, w / 2, h / 2)

    same(immediate, lambda: kiln.ellipses(xy, sizes / 2, colors))


@pytest.mark.gpu
@pytest.mark.parametrize("mode", [kiln.RectMode.CORNER, kiln.RectMode.CENTER])
@pytest.mark.parametrize("fill", [True, False])
def test_rectangles_match_immediate(mode, fill):
    xy, sizes, colors = make(1000, 3)

    def setup():
        kiln.rect_mode(mode)
        if not fill:  # the colours outline the rectangles
            kiln.fill(None)
            kiln.stroke(255)

    def immediate():
        setup()
        for (x, y), (w, h), c in zip(xy, sizes, colors, strict=True):
            (kiln.fill if fill else kiln.stroke)(c)
            kiln.rect(x, y, w, h)
        kiln.rect_mode(kiln.RectMode.CORNER)

    def bulk():
        setup()
        kiln.rects(xy, sizes, colors)
        kiln.rect_mode(kiln.RectMode.CORNER)

    same(immediate, bulk)


@pytest.mark.gpu
def test_lines_match_immediate():
    xy, sizes, colors = make(1000, 4)
    p2 = xy + (sizes - 6) * 6

    def immediate():
        kiln.stroke(width=1.5)
        for (x1, y1), (x2, y2), c in zip(xy, p2, colors, strict=True):
            kiln.fill(c)
            kiln.line(x1, y1, x2, y2)

    def bulk():
        kiln.stroke(width=1.5)
        kiln.lines(xy, p2, colors)

    same(immediate, bulk)


@pytest.mark.gpu
def test_rgb_colors_are_opaque_and_single_color_broadcasts():
    xy = np.array([[50.0, 50.0], [120.0, 50.0]])

    def immediate():
        kiln.fill(200, 100, 50)
        kiln.circle(50, 50, 10)
        kiln.circle(120, 50, 10)

    same(immediate, lambda: kiln.circles(xy, 10, kiln.Color(200, 100, 50)))
    same(immediate, lambda: kiln.circles(xy, 10, np.array([[200, 100, 50]] * 2)))


@pytest.mark.gpu
def test_default_color_is_current_style_color():
    def immediate():
        kiln.fill(255, 0, 0)
        kiln.circle(50, 50, 10)

    def bulk():
        kiln.fill(255, 0, 0)
        kiln.circles(np.array([[50.0, 50.0]]), 10)

    same(immediate, bulk)


@pytest.mark.gpu
def test_scalar_radius_broadcasts():
    xy, _, _ = make(50)
    same(
        lambda: [kiln.circle(x, y, 7) for x, y in xy],
        lambda: kiln.circles(xy, 7),
    )
    same(
        lambda: [kiln.rect(x, y, 7, 7) for x, y in xy],
        lambda: kiln.rects(xy, 7),
    )


@pytest.mark.gpu
def test_transform_applies():
    xy, sizes, _ = make(100, 5)

    def transform():
        kiln.translate(30, 20)
        kiln.rotate(math.radians(25))
        kiln.scale(1.5, 0.8)

    def immediate():
        transform()
        for (x, y), (w, h) in zip(xy, sizes, strict=True):
            kiln.rect(x, y, w, h)

    def bulk():
        transform()
        kiln.rects(xy, sizes)

    same(immediate, bulk)


@pytest.mark.gpu
def test_interleaving_preserves_order():
    def immediate():
        kiln.fill(255, 0, 0)
        kiln.circle(80, 80, 40)
        kiln.fill(0, 255, 0)
        kiln.circle(100, 80, 40)
        kiln.fill(0, 0, 255)
        kiln.circle(120, 80, 40)

    def bulk():
        kiln.fill(255, 0, 0)
        kiln.circle(80, 80, 40)
        kiln.circles(np.array([[100.0, 80.0]]), 40, (0, 255, 0))
        kiln.fill(0, 0, 255)
        kiln.circle(120, 80, 40)

    same(immediate, bulk)
    pixels = render(bulk)
    assert tuple(pixels[80, 125, :3]) == (0, 0, 255)


@pytest.mark.gpu
def test_blend_mode_is_respected():
    def immediate():
        kiln.blend(kiln.Blend.ADD)
        kiln.fill(100, 0, 0)
        kiln.circle(80, 80, 30)
        kiln.circle(100, 80, 30)
        kiln.blend(kiln.Blend.ALPHA)

    def bulk():
        kiln.blend(kiln.Blend.ADD)
        kiln.circles(np.array([[80.0, 80.0], [100.0, 80.0]]), 30, (100, 0, 0))
        kiln.blend(kiln.Blend.ALPHA)

    same(immediate, bulk)


@pytest.mark.gpu
def test_empty_arrays_draw_nothing():
    pixels = render(lambda: kiln.circles(np.zeros((0, 2)), 5))
    assert (pixels[:, :, :3] == (10, 20, 30)).all()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "call",
    [
        lambda: kiln.circles(np.zeros((3,)), 1),
        lambda: kiln.circles(np.zeros((3, 3)), 1),
        lambda: kiln.circles(np.zeros((3, 2)), np.ones(4)),
        lambda: kiln.circles(np.zeros((3, 2)), np.ones((3, 2))),
        lambda: kiln.circles(np.zeros((3, 2)), 1, np.zeros((4, 4))),
        lambda: kiln.circles(np.zeros((3, 2)), 1, np.zeros((3, 5))),
        lambda: kiln.ellipses(np.zeros((3, 2)), np.ones((3, 3)) / 2),
        lambda: kiln.rects(np.zeros((3, 2)), np.ones((2, 2))),
        lambda: kiln.lines(np.zeros((3, 2)), np.zeros((2, 2))),
        lambda: kiln.lines(np.zeros((3, 2)), np.zeros((3, 3))),
        lambda: kiln.circles(np.zeros((3, 2)), None),
        lambda: kiln.ellipses(np.zeros((3, 2)), None),
        lambda: kiln.rects(np.zeros((2, 2)), (10, 20)),  # ambiguous pair
        lambda: kiln.ellipses(np.zeros((5, 2)), np.array([10.0, 20.0]) / 2),
        lambda: kiln.circles(np.zeros((3, 2)), np.ones((1, 2))),
    ],
)
def test_wrong_shapes_raise_value_error(call):
    with pytest.raises(ValueError):
        render(call)


@pytest.mark.gpu
@pytest.mark.parametrize("n", [1, 2, 5])
def test_one_size_pair_broadcasts_with_double_brackets(n):
    xy = np.column_stack([np.linspace(20, 160, n), np.full(n, 80.0)])

    def immediate():
        for x, y in xy:
            kiln.rect(x, y, 12, 30)
        for x, y in xy:
            kiln.ellipse(x, y + 40, 6, 15)

    def bulk():
        kiln.rects(xy, [[12, 30]])
        kiln.ellipses(xy + (0, 40), np.array([[12.0, 30.0]]) / 2)

    same(immediate, bulk)


@pytest.mark.gpu
def test_column_radius_and_size_arrays_are_accepted():
    xy, sizes, _ = make(50, 7)

    def immediate():
        for (x, y), (w, _h) in zip(xy, sizes, strict=True):
            kiln.circle(x, y, w)
        for (x, y), (w, _h) in zip(xy, sizes, strict=True):
            kiln.rect(x, y, w, w)

    def bulk():
        kiln.circles(xy, sizes[:, :1])
        kiln.rects(xy, sizes[:, :1])

    same(immediate, bulk)


def test_bulk_functions_are_in_graphics_all():
    import kiln.graphics

    for name in ("circles", "ellipses", "lines", "rects"):
        assert name in kiln.graphics.__all__


STYLE_OFF = {
    "circles": (
        lambda c: kiln.circles([(60, 80), (140, 80)], 30, c),
        lambda: (kiln.circle(60, 80, 30), kiln.circle(140, 80, 30)),
    ),
    "ellipses": (
        lambda c: kiln.ellipses([(60, 80), (140, 80)], [[30, 20]], c),
        lambda: (kiln.ellipse(60, 80, 30, 20), kiln.ellipse(140, 80, 30, 20)),
    ),
    "rects": (
        lambda c: kiln.rects([(20, 40), (110, 40)], [[60, 70]], c),
        lambda: (kiln.rect(20, 40, 60, 70), kiln.rect(110, 40, 60, 70)),
    ),
    "lines": (
        lambda c: kiln.lines([(20, 40), (20, 120)], [(180, 40), (180, 120)], c),
        lambda: (kiln.line(20, 40, 180, 40), kiln.line(20, 120, 180, 120)),
    ),
}


@pytest.mark.gpu
@pytest.mark.parametrize("name", list(STYLE_OFF))
@pytest.mark.parametrize("per_shape", [False, True])
def test_explicit_colors_draw_with_fill_and_stroke_off(name, per_shape):
    """Explicit colours draw as the shapes' outlines (lines' strokes) at the stroke width."""
    bulk_call, single_calls = STYLE_OFF[name]
    color = np.array([[255, 0, 0, 255], [255, 0, 0, 255]]) if per_shape else (255, 0, 0)

    def bulk():
        kiln.stroke(width=3)
        kiln.fill(None)
        kiln.stroke(None)
        bulk_call(color)

    def immediate():
        kiln.fill(None)
        kiln.stroke(255, 0, 0, width=3)
        single_calls()

    same(immediate, bulk)


@pytest.mark.gpu
@pytest.mark.parametrize("name", list(STYLE_OFF))
def test_no_color_with_fill_and_stroke_off_draws_nothing(name):
    def bulk():
        kiln.fill(None)
        kiln.stroke(None)
        STYLE_OFF[name][0](None)

    assert (render(bulk)[:, :, :3] == (10, 20, 30)).all()
