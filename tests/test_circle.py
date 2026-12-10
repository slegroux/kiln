"""Circles through the SDF instance batch: fill, stroke, AA, order, batching."""

from functools import partial

import numpy as np
import pytest
from _sketch import DrawSketch, render, rgb

import kiln
from kiln import _state
from kiln.graphics._style import Blend
from kiln.graphics.renderer import (
    FLOATS_PER_INSTANCE,
    KIND_CIRCLE,
    KIND_ELLIPSE,
    KIND_LINE,
    KIND_RECT,
    KIND_RECT_ROUNDED,
    KIND_TRIANGLE,
    SDF,
    STROKE_FILL,
)
from kiln.testing import render_frames

BG = (0, 0, 0)
RED = (255, 0, 0)


render = partial(render, sketch=DrawSketch, size=(128, 128), bg=BG)


@pytest.mark.gpu
def test_filled_circle_centre_and_outside():
    def draw():
        kiln.fill(*RED)
        kiln.circle(64, 64, 20)

    pixels = render(draw)
    assert rgb(pixels, 64, 64) == RED
    assert rgb(pixels, 64 + 23, 64) == BG  # r + 3
    assert rgb(pixels, 64, 64 + 23) == BG
    assert rgb(pixels, 64 - 23, 64) == BG
    assert rgb(pixels, 64, 64 - 23) == BG


@pytest.mark.gpu
def test_stroke_only_circle():
    def draw():
        kiln.fill(*RED)
        kiln.fill(None)
        kiln.stroke(*RED)
        kiln.stroke(width=4)
        kiln.circle(64, 64, 20)

    pixels = render(draw)
    assert rgb(pixels, 64, 64) == BG
    assert rgb(pixels, 64 + 20, 64) == RED  # on the outline, inside the 4-point stroke
    assert rgb(pixels, 64 + 23, 64) == BG


@pytest.mark.gpu
def test_fill_restores_after_no_fill():
    def draw():
        kiln.fill(*RED)
        kiln.fill(None)
        kiln.stroke(*RED)
        kiln.fill(*RED)
        kiln.stroke(None)
        kiln.circle(64, 64, 20)

    assert rgb(render(draw), 64, 64) == RED


@pytest.mark.gpu
def test_edge_is_antialiased():
    def draw():
        kiln.fill(255)
        kiln.circle(64, 64, 30.25)

    red = render(draw)[..., 0].astype(int)
    partial = (red > 0) & (red < 255)
    assert 50 < partial.sum() < 1000  # a thin ring of partially covered pixels
    assert red[64, 64] == 255


@pytest.mark.gpu
def test_set_color_forms_and_alpha():
    def draw():
        kiln.fill(255, 128)  # gray + alpha
        kiln.circle(32, 32, 10)
        kiln.fill((0, 0, 255))  # iterable
        kiln.circle(96, 32, 10)
        kiln.fill(200)  # gray
        kiln.circle(32, 96, 10)

    pixels = render(draw)
    assert all(abs(c - 128) <= 1 for c in rgb(pixels, 32, 32))
    assert rgb(pixels, 96, 32) == (0, 0, 255)
    assert rgb(pixels, 32, 96) == (200, 200, 200)


@pytest.mark.gpu
def test_later_circles_draw_on_top():
    def draw():
        kiln.fill(*RED)
        kiln.circle(64, 64, 20)
        kiln.fill(0, 0, 255)
        kiln.circle(64, 64, 10)

    pixels = render(draw)
    assert rgb(pixels, 64, 64) == (0, 0, 255)
    assert rgb(pixels, 64 + 15, 64) == RED


@pytest.mark.gpu
def test_batch_grows_past_initial_capacity():
    def draw():
        kiln.fill(0, 255, 0)
        for i in range(3000):
            kiln.circle(i % 128, (i // 128) * 5, 2)
        kiln.fill(*RED)
        kiln.circle(100, 120, 4)

    pixels = render(draw)
    assert rgb(pixels, 100, 120) == RED
    assert rgb(pixels, 10, 0) == (0, 255, 0)


@pytest.mark.gpu
def test_segments_keep_order_across_blend_modes():
    def draw():
        kiln.fill(*RED)
        kiln.circle(40, 64, 20)
        kiln.blend(Blend.REPLACE)
        kiln.fill(0, 255, 0, 128)
        kiln.circle(88, 64, 20)
        kiln.blend(Blend.ALPHA)
        kiln.fill(0, 0, 255)
        kiln.circle(40, 64, 10)
        segments.extend(tuple(seg[:3]) for seg in _state.renderer.segments)

    segments = []
    pixels = render(draw)
    assert segments == [
        (SDF, Blend.ALPHA, 0),
        (SDF, Blend.REPLACE, 1),
        (SDF, Blend.ALPHA, 2),
    ]
    assert rgb(pixels, 40, 64) == (0, 0, 255)
    assert rgb(pixels, 40 + 15, 64) == RED
    assert tuple(int(c) for c in pixels[64, 88]) == (0, 255, 0, 128)  # written, not blended


@pytest.mark.gpu
def test_pixel_ratio_maps_points_to_pixels():
    def draw():
        kiln.fill(*RED)
        kiln.circle(32, 32, 10)

    pixels = render(draw, size=(64, 64), pixel_ratio=2)
    assert pixels.shape == (128, 128, 4)
    assert rgb(pixels, 64, 64) == RED
    assert rgb(pixels, 64 + 2 * 9, 64) == RED
    assert rgb(pixels, 64 + 2 * 13, 64) == BG


@pytest.mark.gpu
def test_style_persists_across_frames():
    class TwoFrames(kiln.App):
        def setup(self):
            kiln.fill(*RED)

        def draw(self):
            kiln.background(*BG)
            kiln.circle(64, 64, 20)

    pixels = render_frames(TwoFrames(), frames=2, size=(128, 128))
    assert rgb(pixels, 64, 64) == RED


@pytest.mark.gpu
def test_background_erases_earlier_draws():
    def draw():
        kiln.fill(*RED)
        kiln.circle(64, 64, 20)
        kiln.background(0, 0, 80)

    assert rgb(render(draw), 64, 64) == (0, 0, 80)


@pytest.mark.gpu
def test_circle_record_layout():
    def draw():
        renderer = _state.renderer
        kiln.fill(255, 0, 0, 255)
        kiln.fill(None)
        kiln.stroke(255, 0, 0, 255)
        kiln.stroke(width=3)
        kiln.circle(10, 20, 5)
        records.append(list(renderer.instances))

    records = []
    render(draw)
    assert records == [
        [1, 0, 0, 1, 0, 0, 10, 20, 5, 0, 0, 0, 0, 0, 1, 0, 0, 1, KIND_CIRCLE, 3],
    ]


@pytest.mark.gpu
def test_filled_record_marks_fill_with_negative_stroke():
    def draw():
        kiln.circle(10, 20, 5)
        records.append(list(_state.renderer.instances))

    records = []
    render(draw)
    assert len(records[0]) == FLOATS_PER_INSTANCE
    assert records[0][-1] == STROKE_FILL


@pytest.mark.gpu
def test_orientation_origin_top_left_y_down():
    def draw():
        kiln.fill(*RED)
        kiln.circle(24, 16, 6)  # near the top-left corner

    pixels = render(draw, size=(128, 96))
    assert rgb(pixels, 24, 16) == RED
    assert rgb(pixels, 24, 96 - 1 - 16) == BG  # not flipped vertically
    assert rgb(pixels, 128 - 1 - 24, 16) == BG  # not flipped horizontally
    assert rgb(pixels, 16, 24) == BG  # not transposed


@pytest.mark.gpu
def test_alpha_blending_keeps_target_opaque():
    def draw():
        kiln.fill(255, 0, 0, 100)
        kiln.circle(64, 64, 30)
        kiln.fill(0, 0, 255, 60)
        kiln.circle(64, 64, 20)

    pixels = render(draw)
    assert (pixels[..., 3] == 255).all()  # centre, AA edges and background alike
    r, g, b = rgb(pixels, 64, 64)
    # Blue at alpha 60 over red at alpha 100 over black.
    assert abs(r - round(100 * (1 - 60 / 255))) <= 1
    assert g == 0
    assert abs(b - 60) <= 1


def test_drawing_outside_app_raises():
    with pytest.raises(RuntimeError, match="running App"):
        kiln.circle(0, 0, 1)


@pytest.mark.gpu
def test_a_value_past_float32_range_is_stored_as_infinity():
    """As the records always did: a coordinate that diverged draws nothing, it doesn't raise."""

    def draw():
        kiln.circle(1e39, -1e39, 5)
        kiln.rect(10**40, 0, 1, 1)
        records = np.frombuffer(_state.renderer.instances, np.float32)
        assert np.isinf(records).sum() >= 3

    render(draw)


@pytest.mark.gpu
def test_shape_record_bytes():
    """Every SDF call's records, byte for byte: matrix, geometry, colour, kind, stroke."""

    def draw():
        r = _state.renderer
        kiln.fill(51, 102, 204, 255)
        kiln.stroke(None)
        kiln.translate(3, 4)
        kiln.circle(10.5, 20.25, 5)  # ints and floats alike
        kiln.ellipse(1, 2, 3.5, 4)
        kiln.line(0, 1, 2.5, 3)  # no stroke: takes the fill colour
        kiln.triangle(0, 0, 4, 0, 2, 3)
        kiln.rect(1, 2, 8, 4)
        kiln.rect(1, 2, 8, 4, radius=2)
        kiln.rect(1, 2, 8, 4, radius=(1, 2, 3, 4))
        kiln.stroke(255, 0, 0, 255)
        kiln.stroke(width=2)
        kiln.circle(5, 6, 7)  # fill, then stroke
        kiln.rect(1, 2, 8, 4, radius=2)
        kiln.line(0, 1, 2, 3)
        kiln.fill(None)
        kiln.triangle(0, 0, 4, 0, 2, 3)  # stroke only
        records.append(np.frombuffer(r.instances, np.float32).copy())

    records = []
    render(draw)
    m = [1, 0, 0, 1, 3, 4]
    f = [x / 255 for x in (51, 102, 204, 255)]
    s = [1, 0, 0, 1]
    expected = [
        [*m, 10.5, 20.25, 5, 0, 0, 0, 0, 0, *f, KIND_CIRCLE, STROKE_FILL],
        [*m, 1, 2, 3.5, 4, 0, 0, 0, 0, *f, KIND_ELLIPSE, STROKE_FILL],
        [*m, 0, 1, 2.5, 3, 0, 0, 0, 0, *f, KIND_LINE, 1],
        [*m, 0, 0, 4, 0, 2, 3, 0, 0, *f, KIND_TRIANGLE, STROKE_FILL],
        [*m, 5, 4, 4, 2, 0, 0, 0, 0, *f, KIND_RECT, STROKE_FILL],
        [*m, 5, 4, 4, 2, 2, 2, 2, 2, *f, KIND_RECT_ROUNDED, STROKE_FILL],
        [*m, 5, 4, 4, 2, 1, 2, 3, 4, *f, KIND_RECT_ROUNDED, STROKE_FILL],
        [*m, 5, 6, 7, 0, 0, 0, 0, 0, *f, KIND_CIRCLE, STROKE_FILL],
        [*m, 5, 6, 7, 0, 0, 0, 0, 0, *s, KIND_CIRCLE, 2],
        [*m, 5, 4, 4, 2, 2, 2, 2, 2, *f, KIND_RECT_ROUNDED, STROKE_FILL],
        [*m, 5, 4, 4, 2, 2, 2, 2, 2, *s, KIND_RECT_ROUNDED, 2],
        [*m, 0, 1, 2, 3, 0, 0, 0, 0, *s, KIND_LINE, 2],
        [*m, 0, 0, 4, 0, 2, 3, 0, 0, *s, KIND_TRIANGLE, 2],
    ]
    assert records[0].tobytes() == np.array(expected, np.float32).tobytes()
