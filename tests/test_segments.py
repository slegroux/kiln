"""Draw segments, blend-mode changes and the per-frame record upload."""

import statistics
import time

import numpy as np
import pytest

import kiln
from kiln import _state
from kiln.graphics.renderer import RECORDS_PER_ROW, SDF
from kiln.graphics.style import BlendMode, Style
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

RED = (255, 0, 0)
BLUE = (0, 0, 255)


class Sketch(kiln.App):
    """Runs ``fn`` inside draw on a black background."""

    def __init__(self, fn):
        self.fn = fn

    def draw(self):
        kiln.background(0)
        self.fn()


def render(fn, size=(128, 128)):
    return render_frames(Sketch(fn), frames=1, size=size)


def rgb(pixels, x, y):
    return tuple(int(c) for c in pixels[y, x, :3])


def segment_list():
    return [tuple(seg[:2]) for seg in _state.renderer.segments]


def test_toggling_blend_mode_without_drawing_adds_no_segment():
    def draw():
        kiln.draw_circle(20, 20, 5)
        kiln.disable_blend_mode()
        kiln.enable_blend_mode(BlendMode.ALPHA)
        kiln.draw_circle(40, 20, 5)
        seen.append(segment_list())

    seen = []
    render(draw)
    assert seen == [[(SDF, BlendMode.ALPHA)]]


def test_setting_the_same_blend_mode_keeps_the_segment():
    def draw():
        kiln.draw_circle(20, 20, 5)
        kiln.enable_blend_mode(BlendMode.ALPHA)
        kiln.draw_circle(40, 20, 5)
        seen.append(segment_list())

    seen = []
    render(draw)
    assert seen == [[(SDF, BlendMode.ALPHA)]]


def test_restore_style_starts_a_segment_when_the_blend_mode_changes():
    def draw():
        renderer = _state.renderer
        saved = renderer.style
        renderer.style = Style(color=saved.color, blend_mode=saved.blend_mode)
        kiln.set_color(*RED)
        kiln.disable_blend_mode()
        kiln.draw_circle(64, 64, 20)
        renderer.restore_style(saved)
        kiln.draw_circle(64, 64, 10)  # white, alpha-blended, on top
        seen.append(segment_list())

    seen = []
    pixels = render(draw)
    assert seen == [[(SDF, BlendMode.DISABLED), (SDF, BlendMode.ALPHA)]]
    assert rgb(pixels, 64, 64) == (255, 255, 255)
    assert rgb(pixels, 64 + 15, 64) == RED


def test_every_record_row_is_uploaded():
    # Exactly two full rows of records, then one more circle on a third row.
    count = 2 * RECORDS_PER_ROW

    def draw():
        kiln.set_color(0, 255, 0)
        for i in range(count - 1):
            kiln.draw_circle(i % 128, 2 + (i // 128) % 120, 1)
        kiln.set_color(*RED)
        kiln.draw_circle(10, 124, 3)  # last record of row 2
        kiln.set_color(*BLUE)
        kiln.draw_circle(100, 124, 3)  # first record of row 3

    pixels = render(draw)
    assert rgb(pixels, 10, 124) == RED
    assert rgb(pixels, 100, 124) == BLUE


@pytest.mark.perf
def test_many_segments_flush_within_budget():
    """500 alternating ALPHA/DISABLED segments flush and finish on the GPU in < 25 ms.

    Measures end_frame plus a 1-pixel readback, which waits for the GPU. This
    is the cost the per-segment buffer rewrite used to blow up (~130 us each).
    """
    flush_ms = []

    class ManySegments(kiln.App):
        def setup(self):
            renderer = _state.renderer
            end_frame = renderer.end_frame

            def timed_end_frame():
                start = time.perf_counter()
                end_frame()
                renderer.target.read(size=(1, 1))
                flush_ms.append((time.perf_counter() - start) * 1e3)

            renderer.end_frame = timed_end_frame

        def draw(self):
            kiln.background(0)
            kiln.set_color(255, 100, 50, 180)
            for i in range(500):
                kiln.enable_blend_mode(BlendMode.DISABLED if i % 2 else BlendMode.ALPHA)
                for j in range(4):
                    kiln.draw_circle((i * 7 + j * 3) % 256, (i * 3) % 256, 4)
            assert len(_state.renderer.segments) == 500

    render_frames(ManySegments(), frames=12, size=(256, 256))
    median = statistics.median(flush_ms[2:])
    print(f"500-segment flush: median {median:.2f} ms")
    assert median < 25.0


def _row_boundary_sketch(n, every):
    """Draws ``n`` one-pixel circles, switching blend mode every ``every`` records."""

    def fn():
        kiln.set_color(255, 255, 255)
        for i in range(n):
            if every and i % every == 0:
                kiln.enable_blend_mode(BlendMode.ADD if (i // every) % 2 else BlendMode.ALPHA)
            kiln.draw_circle(i % 128 + 0.5, i // 128 + 0.5, 0.5)

    return fn


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("delta", [-1, 0, 1])
@pytest.mark.parametrize("every", [0, RECORDS_PER_ROW - 1])
def test_every_record_renders_across_texture_rows_and_segments(rows, delta, every):
    # Each circle lights exactly one pixel; a wrong row wrap or kiln_base drops or moves some.
    n = RECORDS_PER_ROW * rows + delta
    pixels = render(_row_boundary_sketch(n, every))
    lit = pixels[..., 0] > 100
    idx = np.arange(n)
    assert lit[idx // 128, idx % 128].all()
    assert int(lit.sum()) == n
