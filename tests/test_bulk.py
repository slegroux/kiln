"""Bulk numpy drawing must match the immediate draw calls pixel for pixel."""

import math

import numpy as np
import pytest

import kiln
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

SIZE = (200, 160)


class Sketch(kiln.App):
    def __init__(self, fn):
        self.fn = fn

    def draw(self):
        kiln.background(10, 20, 30)
        self.fn()


def render(fn):
    return render_frames(Sketch(fn), frames=1, size=SIZE)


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


def test_ellipses_match_immediate():
    xy, sizes, colors = make(1000, 2)

    def immediate():
        for (x, y), (w, h), c in zip(xy, sizes, colors, strict=True):
            kiln.fill(c)
            kiln.draw_ellipse(x, y, w, h)

    same(immediate, lambda: kiln.draw_ellipses(xy, sizes, colors))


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


def test_rgb_colors_are_opaque_and_single_color_broadcasts():
    xy = np.array([[50.0, 50.0], [120.0, 50.0]])

    def immediate():
        kiln.fill(200, 100, 50)
        kiln.circle(50, 50, 10)
        kiln.circle(120, 50, 10)

    same(immediate, lambda: kiln.circles(xy, 10, kiln.Color(200, 100, 50)))
    same(immediate, lambda: kiln.circles(xy, 10, np.array([[200, 100, 50]] * 2)))


def test_default_color_is_current_style_color():
    def immediate():
        kiln.fill(255, 0, 0)
        kiln.circle(50, 50, 10)

    def bulk():
        kiln.fill(255, 0, 0)
        kiln.circles(np.array([[50.0, 50.0]]), 10)

    same(immediate, bulk)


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


def test_blend_mode_is_respected():
    def immediate():
        kiln.enable_blend_mode(kiln.BlendMode.ADD)
        kiln.fill(100, 0, 0)
        kiln.circle(80, 80, 30)
        kiln.circle(100, 80, 30)
        kiln.enable_alpha_blending()

    def bulk():
        kiln.enable_blend_mode(kiln.BlendMode.ADD)
        kiln.circles(np.array([[80.0, 80.0], [100.0, 80.0]]), 30, (100, 0, 0))
        kiln.enable_alpha_blending()

    same(immediate, bulk)


def test_empty_arrays_draw_nothing():
    pixels = render(lambda: kiln.circles(np.zeros((0, 2)), 5))
    assert (pixels[:, :, :3] == (10, 20, 30)).all()


@pytest.mark.parametrize(
    "call",
    [
        lambda: kiln.circles(np.zeros((3,)), 1),
        lambda: kiln.circles(np.zeros((3, 3)), 1),
        lambda: kiln.circles(np.zeros((3, 2)), np.ones(4)),
        lambda: kiln.circles(np.zeros((3, 2)), np.ones((3, 2))),
        lambda: kiln.circles(np.zeros((3, 2)), 1, np.zeros((4, 4))),
        lambda: kiln.circles(np.zeros((3, 2)), 1, np.zeros((3, 5))),
        lambda: kiln.draw_ellipses(np.zeros((3, 2)), np.ones((3, 3))),
        lambda: kiln.rects(np.zeros((3, 2)), np.ones((2, 2))),
        lambda: kiln.lines(np.zeros((3, 2)), np.zeros((2, 2))),
        lambda: kiln.lines(np.zeros((3, 2)), np.zeros((3, 3))),
        lambda: kiln.circles(np.zeros((3, 2)), None),
        lambda: kiln.draw_ellipses(np.zeros((3, 2)), None),
        lambda: kiln.rects(np.zeros((2, 2)), (10, 20)),  # ambiguous pair
        lambda: kiln.draw_ellipses(np.zeros((5, 2)), np.array([10.0, 20.0])),
        lambda: kiln.circles(np.zeros((3, 2)), np.ones((1, 2))),
    ],
)
def test_wrong_shapes_raise_value_error(call):
    with pytest.raises(ValueError):
        render(call)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_one_size_pair_broadcasts_with_double_brackets(n):
    xy = np.column_stack([np.linspace(20, 160, n), np.full(n, 80.0)])

    def immediate():
        for x, y in xy:
            kiln.rect(x, y, 12, 30)
        for x, y in xy:
            kiln.draw_ellipse(x, y + 40, 12, 30)

    def bulk():
        kiln.rects(xy, [[12, 30]])
        kiln.draw_ellipses(xy + (0, 40), np.array([[12.0, 30.0]]))

    same(immediate, bulk)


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

    for name in ("circles", "draw_ellipses", "lines", "rects"):
        assert name in kiln.graphics.__all__
