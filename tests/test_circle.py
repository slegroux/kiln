"""Circles through the SDF instance batch: fill, stroke, AA, order, batching."""

import pytest

import kiln
from kiln import _state
from kiln.graphics.renderer import FLOATS_PER_INSTANCE, KIND_CIRCLE, SDF, STROKE_FILL
from kiln.graphics.style import BlendMode
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

BG = (0, 0, 0)
RED = (255, 0, 0)


class Sketch(kiln.App):
    """Runs ``fn`` inside draw on a black background."""

    def __init__(self, fn):
        self.fn = fn

    def draw(self):
        kiln.background(*BG)
        self.fn()


def render(fn, size=(128, 128), **kwargs):
    return render_frames(Sketch(fn), frames=1, size=size, **kwargs)


def rgb(pixels, x, y):
    return tuple(int(c) for c in pixels[y, x, :3])


def test_filled_circle_centre_and_outside():
    def draw():
        kiln.set_color(*RED)
        kiln.draw_circle(64, 64, 20)

    pixels = render(draw)
    assert rgb(pixels, 64, 64) == RED
    assert rgb(pixels, 64 + 23, 64) == BG  # r + 3
    assert rgb(pixels, 64, 64 + 23) == BG
    assert rgb(pixels, 64 - 23, 64) == BG
    assert rgb(pixels, 64, 64 - 23) == BG


def test_stroke_only_circle():
    def draw():
        kiln.set_color(*RED)
        kiln.no_fill()
        kiln.set_line_width(4)
        kiln.draw_circle(64, 64, 20)

    pixels = render(draw)
    assert rgb(pixels, 64, 64) == BG
    assert rgb(pixels, 64 + 20, 64) == RED  # on the outline, inside the 4-point stroke
    assert rgb(pixels, 64 + 23, 64) == BG


def test_fill_restores_after_no_fill():
    def draw():
        kiln.set_color(*RED)
        kiln.no_fill()
        kiln.fill()
        kiln.draw_circle(64, 64, 20)

    assert rgb(render(draw), 64, 64) == RED


def test_edge_is_antialiased():
    def draw():
        kiln.set_color(255)
        kiln.draw_circle(64, 64, 30.25)

    red = render(draw)[..., 0].astype(int)
    partial = (red > 0) & (red < 255)
    assert 50 < partial.sum() < 1000  # a thin ring of partially covered pixels
    assert red[64, 64] == 255


def test_set_color_forms_and_alpha():
    def draw():
        kiln.set_color(255, 128)  # gray + alpha
        kiln.draw_circle(32, 32, 10)
        kiln.set_color((0, 0, 255))  # iterable
        kiln.draw_circle(96, 32, 10)
        kiln.set_color(200)  # gray
        kiln.draw_circle(32, 96, 10)

    pixels = render(draw)
    assert all(abs(c - 128) <= 1 for c in rgb(pixels, 32, 32))
    assert rgb(pixels, 96, 32) == (0, 0, 255)
    assert rgb(pixels, 32, 96) == (200, 200, 200)


def test_later_circles_draw_on_top():
    def draw():
        kiln.set_color(*RED)
        kiln.draw_circle(64, 64, 20)
        kiln.set_color(0, 0, 255)
        kiln.draw_circle(64, 64, 10)

    pixels = render(draw)
    assert rgb(pixels, 64, 64) == (0, 0, 255)
    assert rgb(pixels, 64 + 15, 64) == RED


def test_batch_grows_past_initial_capacity():
    def draw():
        kiln.set_color(0, 255, 0)
        for i in range(3000):
            kiln.draw_circle(i % 128, (i // 128) * 5, 2)
        kiln.set_color(*RED)
        kiln.draw_circle(100, 120, 4)

    pixels = render(draw)
    assert rgb(pixels, 100, 120) == RED
    assert rgb(pixels, 10, 0) == (0, 255, 0)


def test_segments_keep_order_across_blend_modes():
    def draw():
        kiln.set_color(*RED)
        kiln.draw_circle(40, 64, 20)
        kiln.disable_blend_mode()
        kiln.set_color(0, 255, 0, 128)
        kiln.draw_circle(88, 64, 20)
        kiln.enable_blend_mode(BlendMode.ALPHA)
        kiln.set_color(0, 0, 255)
        kiln.draw_circle(40, 64, 10)
        segments.extend(tuple(seg[:3]) for seg in _state.renderer.segments)

    segments = []
    pixels = render(draw)
    assert segments == [
        (SDF, BlendMode.ALPHA, 0),
        (SDF, BlendMode.DISABLED, 1),
        (SDF, BlendMode.ALPHA, 2),
    ]
    assert rgb(pixels, 40, 64) == (0, 0, 255)
    assert rgb(pixels, 40 + 15, 64) == RED
    assert tuple(int(c) for c in pixels[64, 88]) == (0, 255, 0, 128)  # written, not blended


def test_pixel_ratio_maps_points_to_pixels():
    def draw():
        kiln.set_color(*RED)
        kiln.draw_circle(32, 32, 10)

    pixels = render(draw, size=(64, 64), pixel_ratio=2)
    assert pixels.shape == (128, 128, 4)
    assert rgb(pixels, 64, 64) == RED
    assert rgb(pixels, 64 + 2 * 9, 64) == RED
    assert rgb(pixels, 64 + 2 * 13, 64) == BG


def test_style_persists_across_frames():
    class TwoFrames(kiln.App):
        def setup(self):
            kiln.set_color(*RED)

        def draw(self):
            kiln.background(*BG)
            kiln.draw_circle(64, 64, 20)

    pixels = render_frames(TwoFrames(), frames=2, size=(128, 128))
    assert rgb(pixels, 64, 64) == RED


def test_background_erases_earlier_draws():
    def draw():
        kiln.set_color(*RED)
        kiln.draw_circle(64, 64, 20)
        kiln.background(0, 0, 80)

    assert rgb(render(draw), 64, 64) == (0, 0, 80)


def test_circle_record_layout():
    def draw():
        renderer = _state.renderer
        kiln.set_color(255, 0, 0, 255)
        kiln.no_fill()
        kiln.set_line_width(3)
        kiln.draw_circle(10, 20, 5)
        records.append(list(renderer.instances))

    records = []
    render(draw)
    assert records == [
        [1, 0, 0, 1, 0, 0, 10, 20, 5, 0, 0, 0, 0, 0, 1, 0, 0, 1, KIND_CIRCLE, 3],
    ]


def test_filled_record_marks_fill_with_negative_stroke():
    def draw():
        kiln.draw_circle(10, 20, 5)
        records.append(list(_state.renderer.instances))

    records = []
    render(draw)
    assert len(records[0]) == FLOATS_PER_INSTANCE
    assert records[0][-1] == STROKE_FILL


def test_orientation_origin_top_left_y_down():
    def draw():
        kiln.set_color(*RED)
        kiln.draw_circle(24, 16, 6)  # near the top-left corner

    pixels = render(draw, size=(128, 96))
    assert rgb(pixels, 24, 16) == RED
    assert rgb(pixels, 24, 96 - 1 - 16) == BG  # not flipped vertically
    assert rgb(pixels, 128 - 1 - 24, 16) == BG  # not flipped horizontally
    assert rgb(pixels, 16, 24) == BG  # not transposed


def test_alpha_blending_keeps_target_opaque():
    def draw():
        kiln.set_color(255, 0, 0, 100)
        kiln.draw_circle(64, 64, 30)
        kiln.set_color(0, 0, 255, 60)
        kiln.draw_circle(64, 64, 20)

    pixels = render(draw)
    assert (pixels[..., 3] == 255).all()  # centre, AA edges and background alike
    r, g, b = rgb(pixels, 64, 64)
    # Blue at alpha 60 over red at alpha 100 over black.
    assert abs(r - round(100 * (1 - 60 / 255))) <= 1
    assert g == 0
    assert abs(b - 60) <= 1


def test_drawing_outside_app_raises():
    with pytest.raises(RuntimeError, match="running App"):
        kiln.draw_circle(0, 0, 1)
