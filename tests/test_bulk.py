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

    for name in ("circles", "ellipses", "images", "lines", "rects"):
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


# --- images ------------------------------------------------------------------------


def arrow_pixels():
    """A 12x8 (w x h) RGBA picture with no symmetry, so a wrong turn or flip shows."""
    y, x = np.mgrid[0:8, 0:12]
    pixels = np.empty((8, 12, 4), np.uint8)
    pixels[..., 0] = x * 20
    pixels[..., 1] = y * 30
    pixels[..., 2] = 200 - x * 10
    pixels[..., 3] = np.where(x + y < 17, 255, 90)
    pixels[:2, :3] = (255, 255, 255, 255)  # a bright top-left mark
    return pixels


def image_sketch(fn):
    """Renders ``fn(image)`` with the arrow picture; returns the pixels."""
    held = {}

    def setup(app):
        held["image"] = kiln.Image.from_pixels(arrow_pixels())

    return render(lambda: fn(held["image"]), setup=setup)


def image_rows(n, seed=3):
    rng = np.random.default_rng(seed)
    return (
        rng.uniform(20, 180, (n, 2)),
        rng.uniform(8, 40, n),
        rng.uniform(-math.pi, math.pi, n),
        rng.integers(0, 256, (n, 4)).astype(float),
    )


def per_row(image, xy, w, h, angle=None, color=None):
    """The documented equivalent loop."""
    for i, (x, y) in enumerate(xy):
        with kiln.transform():
            kiln.translate(x, y)
            if angle is not None:
                kiln.rotate(angle[i])
            if color is not None:
                kiln.tint(*color[i])
            image.draw(-w[i] / 2, -h[i] / 2, w[i], h[i])


def images_same(immediate, bulk, tolerance=1):
    a, b = image_sketch(immediate), image_sketch(bulk)
    assert a[:, :, :3].astype(int).sum(axis=2).__gt__(60).sum() > 100  # something was drawn
    assert np.abs(a.astype(int) - b.astype(int)).max() <= tolerance


@pytest.mark.gpu
def test_images_with_everything_match_the_loop():
    xy, w, angle, color = image_rows(60)
    h = w * 8 / 12
    images_same(
        lambda im: per_row(im, xy, w, h, angle, color),
        lambda im: kiln.images(im, xy, w, angle, color),
    )


@pytest.mark.gpu
def test_images_with_defaults_match_the_loop():
    xy, *_ = image_rows(40)
    own = np.full(40, 12.0)
    images_same(
        lambda im: per_row(im, xy, own, own * 8 / 12),
        lambda im: kiln.images(im, xy),
    )


@pytest.mark.gpu
def test_images_size_forms():
    xy, w, _, _ = image_rows(30)
    h = w * 0.3

    def pairs(im):
        kiln.images(im, xy, np.stack([w, h], axis=1))

    images_same(lambda im: per_row(im, xy, w, h), pairs)
    images_same(
        lambda im: per_row(im, xy, np.full(30, 20.0), np.full(30, 20.0 * 8 / 12)),
        lambda im: kiln.images(im, xy, 20),
    )
    images_same(
        lambda im: per_row(im, xy, w, w * 8 / 12),
        lambda im: kiln.images(im, xy, w[:, None]),
    )
    images_same(
        lambda im: per_row(im, xy, np.full(30, 15.0), np.full(30, 9.0)),
        lambda im: kiln.images(im, xy, [[15, 9]]),
    )


@pytest.mark.gpu
def test_images_keep_the_aspect_when_given_a_width():
    xy = np.array([[100.0, 80.0]])
    pixels = image_sketch(lambda im: kiln.images(im, xy, 48))
    drawn = np.argwhere(pixels[:, :, :3].astype(int).sum(axis=2) > 60)
    assert np.ptp(drawn[:, 1]) + 1 == pytest.approx(48, abs=2)  # width
    assert np.ptp(drawn[:, 0]) + 1 == pytest.approx(32, abs=2)  # 48 * 8 / 12


@pytest.mark.gpu
def test_images_under_a_transform_and_a_blend_mode_match_the_loop():
    xy, w, angle, color = image_rows(30, 9)
    h = w * 8 / 12

    def transform():
        kiln.translate(20, 10)
        kiln.rotate(math.radians(20))
        kiln.scale(0.9, 0.6)
        kiln.blend(kiln.Blend.ADD)

    def immediate(im):
        transform()
        per_row(im, xy, w, h, angle, color)

    def bulk(im):
        transform()
        kiln.images(im, xy, w, angle, color)

    images_same(immediate, bulk)


@pytest.mark.gpu
def test_images_take_the_current_tint_and_a_three_channel_colour():
    xy, w, *_ = image_rows(20)
    h = w * 8 / 12
    tints = np.tile([[200.0, 120.0, 255.0]], (20, 1))

    def immediate(im):
        kiln.tint(200, 120, 255, 128)
        per_row(im, xy, w, h)

    def current(im):
        kiln.tint(200, 120, 255, 128)
        kiln.images(im, xy, w)

    images_same(immediate, current)
    images_same(
        lambda im: per_row(im, xy, w, h, color=tints),
        lambda im: kiln.images(im, xy, w, color=tints),
    )


@pytest.mark.gpu
def test_images_are_one_segment_and_batch_with_image_draws():
    xy, w, angle, color = image_rows(500)
    seen = {}

    def draw(im):
        kiln.images(im, xy, w, angle, color)
        im.draw(0, 0)
        kiln.images(im, xy[:5])
        seen["segments"] = [tuple(s[:3]) for s in kiln._state.renderer.segments]

    image_sketch(draw)
    assert len(seen["segments"]) == 1
    assert seen["segments"][0][0] == kiln.graphics.renderer.TEX


@pytest.mark.gpu
def test_images_of_an_unloaded_image_warn_and_draw_nothing():
    def draw():
        kiln.images(kiln.Image(), [(10, 10), (20, 20)])

    with pytest.warns(RuntimeWarning, match="not loaded"):
        pixels = render(draw)
    assert not np.any(pixels[:, :, :3] != (10, 20, 30))


@pytest.mark.gpu
def test_images_of_nothing_draw_nothing():
    pixels = image_sketch(lambda im: kiln.images(im, np.zeros((0, 2)), np.zeros(0)))
    assert not np.any(pixels[:, :, :3] != (10, 20, 30))


@pytest.mark.gpu
@pytest.mark.parametrize(
    "call",
    [
        lambda im: kiln.images(im, np.zeros(4)),
        lambda im: kiln.images(im, np.zeros((3, 3))),
        lambda im: kiln.images(im, np.zeros((3, 2)), np.ones(2)),
        lambda im: kiln.images(im, np.zeros((3, 2)), (10, 20)),  # a pair is not widths for 3
        lambda im: kiln.images(im, np.zeros((3, 2)), np.ones((3, 3))),
        lambda im: kiln.images(im, np.zeros((3, 2)), 10, np.zeros(2)),
        lambda im: kiln.images(im, np.zeros((3, 2)), 10, None, np.zeros((2, 4))),
        lambda im: kiln.images(im, np.zeros((3, 2)), 10, None, np.zeros((3, 5))),
    ],
)
def test_images_with_wrong_shapes_raise_value_error(call):
    with pytest.raises(ValueError):
        image_sketch(call)


@pytest.mark.gpu
def test_a_streamed_image_drawn_with_images_is_stamped_and_rotates():
    from kiln import _state

    held = []

    def setup(app):
        app.image = kiln.Image.from_pixels(np.full((4, 4, 4), 255, np.uint8))

    def draw(app):
        pixels = np.full((4, 4, 4), 255, np.uint8)
        pixels[..., :3] = 10 + _state.frame_num
        app.image.pixels = pixels
        kiln.images(app.image, [(20, 20)], 8)
        held.append(1 + len(app.image._texture._spares))

    from _sketch import render_app

    pixels, _ = render_app(draw, setup=setup, frames=8)
    assert held[-1] == 3  # it took turns between images, as Texture.draw's draws do
    assert abs(int(pixels[20, 20, 0]) - 17) <= 1  # the last upload shows


@pytest.mark.gpu
def test_images_accept_a_texture():
    texture_pixels = arrow_pixels()
    holder = {}

    def setup(app):
        holder["t"] = kiln.Texture()
        holder["t"].upload(texture_pixels)

    xy = np.array([[50.0, 50.0], [120.0, 90.0]])
    a = render(lambda: kiln.images(holder["t"], xy, 24), setup=setup)
    b = image_sketch(lambda im: kiln.images(im, xy, 24))
    assert np.array_equal(a, b)


@pytest.mark.gpu
def test_a_negative_width_mirrors_like_image_draw():
    xy, w, angle, _ = image_rows(20, 4)
    h = w * 8 / 12
    images_same(
        lambda im: per_row(im, xy, -w, h, angle),
        lambda im: kiln.images(im, xy, -w, angle),
    )
    images_same(
        lambda im: per_row(im, xy, np.full(20, -30.0), np.full(20, 20.0)),
        lambda im: kiln.images(im, xy, -30),
    )
    images_same(
        lambda im: per_row(im, xy, -w, h, angle),
        lambda im: kiln.images(im, xy, np.stack([-w, h], axis=1), angle),
    )


@pytest.mark.gpu
def test_per_image_widths_are_widths_for_two_images_too():
    xy = np.array([[60.0, 60.0], [140.0, 90.0]])
    widths = np.array([30.0, 44.0])
    images_same(
        lambda im: per_row(im, xy, widths, widths * 8 / 12),
        lambda im: kiln.images(im, xy, widths),
    )
    with pytest.raises(ValueError, match=r"\[\[w, h\]\]"):
        image_sketch(lambda im: kiln.images(im, np.zeros((3, 2)), np.array([10.0, 20.0])))


@pytest.mark.gpu
def test_images_ignore_rect_mode_and_anchor():
    xy = np.array([[60.0, 60.0], [140.0, 90.0]])
    plain = image_sketch(lambda im: kiln.images(im, xy, 30))

    def odd(im):
        kiln.rect_mode(kiln.RectMode.CENTER)
        im.texture.anchor = (0.5, 0.5)
        kiln.images(im, xy, 30)

    assert np.array_equal(plain, image_sketch(odd))


@pytest.mark.gpu
def test_images_draw_an_fbo_texture():
    holder = {}

    def setup(app):
        holder["fbo"] = kiln.Fbo(24, 16)

    def draw():
        fbo = holder["fbo"]
        with fbo:
            kiln.background(0)
            kiln.fill(255, 0, 0)
            kiln.rect(0, 0, 12, 16)
            kiln.fill(0, 255, 0)
            kiln.rect(12, 0, 12, 4)
        kiln.images(fbo.texture, [(50.0, 50.0), (120.0, 90.0)], 40, [0.4, -0.7])

    def loop():
        fbo = holder["fbo"]
        with fbo:
            kiln.background(0)
            kiln.fill(255, 0, 0)
            kiln.rect(0, 0, 12, 16)
            kiln.fill(0, 255, 0)
            kiln.rect(12, 0, 12, 4)
        for (x, y), a in zip([(50.0, 50.0), (120.0, 90.0)], [0.4, -0.7], strict=True):
            with kiln.transform():
                kiln.translate(x, y)
                kiln.rotate(a)
                fbo.draw(-20, -13.333333333333334, 40, 26.666666666666668)

    a, b = render(draw, setup=setup), render(loop, setup=setup)
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1


@pytest.mark.gpu
def test_images_refuse_other_types_and_warn_for_an_unallocated_texture():
    with pytest.raises(Exception, match="Image"):  # TypeError, or beartype's under KILN_TYPECHECK
        render(lambda: kiln.images("fish.png", [(1, 1)]))  # pyright: ignore[reportArgumentType]
    with pytest.warns(RuntimeWarning, match=r"images\(\): the texture is not allocated"):
        render(lambda: kiln.images(kiln.Texture(), [(1, 1)]))


@pytest.mark.gpu
def test_images_match_the_loop_for_a_float_image():
    held = {}

    def setup(app):
        pixels = arrow_pixels().astype(np.float32) / 255
        held["image"] = kiln.Image.from_pixels(pixels)

    xy, w, angle, color = image_rows(20, 6)
    h = w * 8 / 12
    a = render(lambda: per_row(held["image"], xy, w, h, angle, color), setup=setup)
    b = render(lambda: kiln.images(held["image"], xy, w, angle, color), setup=setup)
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1


@pytest.mark.gpu
def test_images_match_the_loop_for_a_mipmapped_texture():
    held = {}

    def setup(app):
        held["t"] = kiln.Texture()
        held["t"].mipmaps = True
        held["t"].upload(arrow_pixels())

    xy, w, angle, _ = image_rows(20, 8)
    h = w * 8 / 12
    a = render(lambda: per_row(held["t"], xy, w * 0.3, h * 0.3, angle), setup=setup)
    b = render(lambda: kiln.images(held["t"], xy, w * 0.3, angle), setup=setup)
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1


@pytest.mark.gpu
def test_images_match_the_loop_at_pixel_ratio_2():
    held = {}

    def setup(app):
        held["image"] = kiln.Image.from_pixels(arrow_pixels())

    xy, w, angle, color = image_rows(15, 2)
    h = w * 8 / 12
    a = render(lambda: per_row(held["image"], xy, w, h, angle, color), setup=setup, pixel_ratio=2)
    b = render(lambda: kiln.images(held["image"], xy, w, angle, color), setup=setup, pixel_ratio=2)
    assert a.shape[0] == 2 * SIZE[1]
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1
