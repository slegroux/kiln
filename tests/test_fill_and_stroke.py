"""Fill and stroke together: set_stroke_color / no_stroke on every shape kind.

With no stroke colour set, every kind must draw exactly as it did before stroke
colours existed: ``test_no_stroke_color_is_identical_to_the_base_commit``
compares the draw records and the pixels of a scene of every kind with the
ones saved at commit 63c646f, the commit before (``data/fill_and_stroke_baseline.npz``,
written by running this file as a script on that commit).
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import kiln
from kiln import _state
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

BASELINE = Path(__file__).parent / "data" / "fill_and_stroke_baseline.npz"
BASELINE_SIZE = (320, 240)

RED = (255, 0, 0)
BLUE = (0, 0, 255)
YELLOW = (255, 255, 0)


# --- the baseline scene: every kind, with the API from before stroke colours ---------


def _star(cx, cy, r_out, r_in, n=5):
    for i in range(2 * n):
        r = r_out if i % 2 == 0 else r_in
        a = math.pi * i / n - math.pi / 2
        kiln.vertex(cx + r * math.cos(a), cy + r * math.sin(a))


def baseline_scene():
    """Draws every shape kind filled (top half) and outlined (bottom half)."""
    rng = np.random.default_rng(7)
    with kiln.style():
        for half, fill in enumerate((True, False)):
            (kiln.fill if fill else kiln.no_fill)()
            with kiln.transform():
                kiln.translate(0, 120 * half)
                kiln.set_line_width(3)
                # SDF kinds.
                kiln.set_color(255, 140, 40)
                kiln.circle(20, 20, 14)
                kiln.set_color(40, 200, 255, 180)
                kiln.draw_ellipse(55, 20, 36, 22)
                kiln.set_color(120, 255, 120)
                kiln.rect(78, 6, 30, 28)
                kiln.rect_mode(kiln.RectMode.CENTER)
                kiln.draw_rect_rounded(130, 20, 30, 26, 8)
                kiln.rect_mode(kiln.RectMode.CORNER)
                kiln.draw_rect_rounded_corners(150, 6, 30, 28, 0, 4, 10, 14)
                kiln.set_color(255, 80, 160)
                kiln.triangle(190, 34, 205, 6, 222, 30)
                kiln.line(230, 6, 260, 34)
                kiln.set_color(255)
                kiln.draw_bitmap_string("Kiln", 265, 24)
                # Under a rotation and a non-uniform scale.
                with kiln.transform():
                    kiln.translate(30, 62)
                    kiln.rotate(math.radians(25))
                    kiln.scale(1.6, 0.7)
                    kiln.set_color(200, 120, 255)
                    kiln.circle(0, 0, 12)
                    kiln.rect(16, -8, 16, 16)
                    kiln.triangle(-20, 10, -8, 20, -24, 24)
                    kiln.line(-10, -14, 10, -14)
                # Custom shapes: small and large contours, holes, curves, beziers.
                kiln.set_color(255, 220, 90)
                with kiln.shape(close=True):
                    _star(80, 62, 16, 7)
                with kiln.shape(close=False):
                    kiln.vertices([(102, 48), (120, 76), (128, 50), (140, 70)])
                kiln.winding(kiln.PolyWindingMode.NONZERO)
                with kiln.shape(close=True):
                    kiln.vertices([(146, 46), (176, 46), (176, 76), (146, 76)])
                    kiln.next_contour(True)
                    kiln.vertices([(154, 54), (168, 54), (168, 68), (154, 68)])
                    kiln.next_contour(True)
                    kiln.vertices([(170, 40), (184, 60), (160, 64)])
                kiln.winding(kiln.PolyWindingMode.ODD)
                kiln.set_color(90, 255, 200, 200)
                with kiln.shape(close=False):
                    for x, y in ((186, 76), (186, 76), (196, 46), (210, 72), (220, 48), (220, 48)):
                        kiln.curve_vertex(x, y)
                with kiln.shape(close=True):
                    kiln.vertex(224, 74)
                    kiln.bezier_vertex(224, 40, 256, 40, 256, 74)
                t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
                with kiln.shape(close=True):
                    kiln.vertices(
                        np.column_stack((280 + 16 * np.cos(t), 62 + 12 * np.sin(3 * t) + 4))
                    )
                kiln.set_color(255, 255, 255, 220)
                kiln.bezier(10, 112, 20, 84, 50, 84, 60, 112)
                kiln.curve(60, 130, 66, 112, 100, 90, 110, 120)
                # Bulk calls, with per-shape colours and with the current one.
                n = 12
                xy = np.column_stack((np.linspace(120, 300, n), np.full(n, 96)))
                colors = rng.integers(60, 256, (n, 4)).astype(float)
                kiln.circles(xy, rng.uniform(3, 7, n), colors)
                kiln.draw_ellipses(xy + (6, 12), [[10, 5]])
                kiln.rects(xy + (-4, 14), rng.uniform(4, 8, (n, 2)), colors[::-1])
                kiln.lines(xy + (-6, -8), xy + (6, -14), colors)
        kiln.fill()
        kiln.draw_bitmap_string_highlight("hi", 296, 234)
        kiln.enable_blend_mode(kiln.BlendMode.ADD)
        kiln.set_color(120, 40, 20)
        kiln.circle(300, 180, 12)
        kiln.circle(308, 186, 12)


def capture(fn, size, pixel_ratio=1.0, background=(20, 24, 32)):
    """Renders ``fn`` and returns (pixels, SDF records, mesh vertices) of its frame."""
    out = {}

    class Capture(kiln.App):
        def draw(self):
            kiln.background(*background)
            fn()
            r = _state.renderer
            out["records"] = np.frombuffer(r.instances, np.float32).copy()
            blocks = r.mesh_blocks
            out["mesh"] = np.concatenate(blocks) if blocks else np.zeros((0, 8), np.float32)

    pixels = render_frames(Capture(), size=size, pixel_ratio=pixel_ratio)
    return pixels, out["records"], out["mesh"]


def write_baseline():
    """Writes the baseline file. Run only on the commit before stroke colours (63c646f)."""
    data = {}
    for ratio in (1, 2):
        pixels, records, mesh = capture(baseline_scene, BASELINE_SIZE, pixel_ratio=ratio)
        data |= {f"pixels_{ratio}": pixels, f"records_{ratio}": records, f"mesh_{ratio}": mesh}
    BASELINE.parent.mkdir(exist_ok=True)
    np.savez_compressed(BASELINE, **data)


def assert_pixels_close(pixels, expected):
    """Pixels within 2 levels: they come from this machine's GPU (rasterisation and
    blending differ slightly between drivers). The records and mesh arrays, compared
    exactly, are the portable guarantee that nothing changed."""
    assert pixels.shape == expected.shape
    diff = np.abs(pixels.astype(np.int16) - expected.astype(np.int16))
    assert diff.max() <= 2


@pytest.mark.parametrize("ratio", [1, 2])
def test_no_stroke_color_is_identical_to_the_base_commit(ratio):
    base = np.load(BASELINE)
    pixels, records, mesh = capture(baseline_scene, BASELINE_SIZE, pixel_ratio=ratio)
    assert np.array_equal(records, base[f"records_{ratio}"])
    assert np.array_equal(mesh, base[f"mesh_{ratio}"])
    assert_pixels_close(pixels, base[f"pixels_{ratio}"])


def test_no_stroke_after_a_stroke_color_is_identical_to_the_base_commit():
    def scene():
        kiln.set_stroke_color(0, 255, 0)
        kiln.no_stroke()
        baseline_scene()

    base = np.load(BASELINE)
    pixels, records, mesh = capture(scene, BASELINE_SIZE)
    assert np.array_equal(records, base["records_1"])
    assert np.array_equal(mesh, base["mesh_1"])
    assert_pixels_close(pixels, base["pixels_1"])


# --- helpers -----------------------------------------------------------------------


def render(fn, size=(128, 128), pixel_ratio=1.0, background=(0, 0, 0)):
    return capture(fn, size, pixel_ratio, background)[0]


def distances(img, cx, cy, ratio=1.0):
    """Each pixel centre's distance from (cx, cy), in points."""
    h, w = img.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    return np.hypot((x + 0.5) / ratio - cx, (y + 0.5) / ratio - cy)


def assert_color(pixels, color, where):
    """Every pixel in ``pixels`` is ``color`` within tolerance (>= 250 / <= 5)."""
    assert len(pixels), where
    for channel, value in enumerate(color):
        values = pixels[:, channel]
        ok = values >= 250 if value == 255 else values <= 5
        assert ok.all(), f"{where}: channel {channel} off at {np.count_nonzero(~ok)} pixels"


def assert_ring(img, cx, cy, radius, width, fill, stroke, background=(0, 0, 0), ratio=1.0):
    """Fill inside the stroke, the stroke colour on a ring ``width`` points wide, then nothing.

    Pixels within half a pixel of an edge are anti-aliased and not checked.
    """
    d = distances(img, cx, cy, ratio)
    m = 0.5 / ratio + 1e-3
    inner, outer = radius - width / 2, radius + width / 2
    px = img[..., :3]
    if fill is not None:
        assert_color(px[d <= inner - m], fill, "fill")
    else:
        assert_color(px[d <= inner - m], background, "inside")
    assert_color(px[(d >= inner + m) & (d <= outer - m)], stroke, "ring")
    assert_color(px[d >= outer + m], background, "outside")


def fill_and_stroke(width=4.0, stroke=BLUE):
    kiln.set_color(*RED)
    kiln.set_stroke_color(*stroke)
    kiln.set_line_width(width)


# --- fill + stroke on the SDF kinds --------------------------------------------------


def test_filled_circle_with_a_4pt_stroke():
    def draw():
        fill_and_stroke()
        kiln.circle(64, 64, 30)

    assert_ring(render(draw), 64, 64, 30, 4, RED, BLUE)


def test_no_fill_with_a_stroke_color_outlines_in_the_stroke_color():
    def draw():
        fill_and_stroke()
        kiln.no_fill()
        kiln.circle(64, 64, 30)

    assert_ring(render(draw), 64, 64, 30, 4, None, BLUE)


def test_no_stroke_goes_back_to_one_color():
    def draw():
        fill_and_stroke()
        kiln.no_stroke()
        kiln.circle(40, 64, 20)  # filled, no ring
        kiln.no_fill()
        kiln.circle(100, 64, 20)  # outlined in set_color, as in oF

    img = render(draw)
    d = distances(img, 40, 64)
    assert_color(img[..., :3][d <= 19.5], RED, "fill")
    assert_color(img[..., :3][(d >= 20.5) & (d <= 30)], (0, 0, 0), "no ring")
    d = distances(img, 100, 64)
    assert_color(img[..., :3][(d >= 18.5) & (d <= 21.5)], RED, "outline")
    assert_color(img[..., :3][d <= 17.5], (0, 0, 0), "outline only")


def test_set_stroke_color_none_is_no_stroke():
    def draw():
        fill_and_stroke()
        kiln.set_stroke_color(None)
        seen.append(kiln.current_style().stroke_color)
        kiln.circle(64, 64, 30)

    seen = []
    img = render(draw)
    assert seen == [None]
    d = distances(img, 64, 64)
    assert_color(img[..., :3][d <= 29.5], RED, "fill")
    assert_color(img[..., :3][(d >= 30.5) & (d <= 40)], (0, 0, 0), "no ring")


def test_get_style_reports_the_stroke_color():
    seen = []

    def draw():
        seen.append(kiln.current_style().stroke_color)
        kiln.set_stroke_color(10, 20, 30)
        seen.append(kiln.current_style().stroke_color)
        kiln.set_stroke_color(40, 128)  # gray, alpha
        seen.append(kiln.current_style().stroke_color)
        kiln.set_stroke_color(kiln.Color(1, 2, 3), 4)  # colour, alpha
        seen.append(kiln.current_style().stroke_color)
        kiln.set_stroke_color(5, 6, 7, 8)
        seen.append(kiln.current_style().stroke_color)
        kiln.no_stroke()
        seen.append(kiln.current_style().stroke_color)

    render(draw, size=(8, 8))
    assert seen == [None, (10, 20, 30, 255), (40, 40, 40, 128), (1, 2, 3, 4), (5, 6, 7, 8), None]


# One shape per SDF kind: (draw, a point inside, a point on the outline, outward normal).
SDF_KINDS = {
    "circle": (lambda: kiln.circle(64, 64, 30), (64, 64), (94, 64)),
    "ellipse": (lambda: kiln.draw_ellipse(64, 64, 80, 50), (64, 64), (64, 89)),
    "rectangle": (lambda: kiln.rect(24, 34, 80, 60), (64, 64), (104, 64)),
    "rect_rounded": (lambda: kiln.draw_rect_rounded(24, 34, 80, 60, 12), (64, 64), (64, 34)),
    "rect_rounded_corners": (
        lambda: kiln.draw_rect_rounded_corners(24, 34, 80, 60, 0, 10, 20, 5),
        (64, 64),
        (24, 64),
    ),
    "triangle": (lambda: kiln.triangle(20, 100, 108, 100, 64, 20), (64, 70), (64, 100)),
}


@pytest.mark.parametrize("kind", SDF_KINDS)
@pytest.mark.parametrize("fill", [True, False])
def test_every_sdf_kind_strokes_in_the_stroke_color(kind, fill):
    shape, inside, edge = SDF_KINDS[kind]

    def draw():
        fill_and_stroke(width=6)
        (kiln.fill if fill else kiln.no_fill)()
        shape()

    img = render(draw)
    assert_color(img[inside[1], inside[0], None, :3], RED if fill else (0, 0, 0), kind)
    assert_color(
        img[edge[1] - 1 : edge[1] + 1, edge[0] - 1 : edge[0] + 1, :3].reshape(-1, 3), BLUE, kind
    )


def test_lines_are_strokes_drawn_in_the_stroke_color():
    def draw():
        fill_and_stroke()
        kiln.line(10, 20, 118, 20)
        kiln.lines([(10, 60)], [(118, 60)])
        kiln.lines([(10, 100)], [(118, 100)], color=YELLOW)  # an explicit colour wins

    img = render(draw)
    assert_color(img[19:21, 20:108, :3].reshape(-1, 3), BLUE, "line")
    assert_color(img[59:61, 20:108, :3].reshape(-1, 3), BLUE, "lines")
    assert_color(img[99:101, 20:108, :3].reshape(-1, 3), YELLOW, "lines color=")


def test_text_keeps_the_fill_color():
    def text(stroke):
        def draw():
            kiln.set_color(*RED)
            if stroke:
                kiln.set_stroke_color(*BLUE)
            kiln.draw_bitmap_string("Kiln text", 8, 20)
            kiln.draw_bitmap_string_highlight("box", 8, 50)

        return draw

    assert np.array_equal(render(text(True)), render(text(False)))


# --- custom shapes and bulk ------------------------------------------------------------


def square(close=True, x=34, y=34, side=60):
    with kiln.shape(close=close):
        kiln.vertices([(x, y), (x + side, y), (x + side, y + side), (x, y + side)])


@pytest.mark.parametrize("fill", [True, False])
def test_custom_shape_fill_and_stroke(fill):
    def draw():
        fill_and_stroke()
        (kiln.fill if fill else kiln.no_fill)()
        square()

    img = render(draw)
    px = img[..., :3]
    assert_color(px[40:88, 40:88].reshape(-1, 3), RED if fill else (0, 0, 0), "inside")
    for ring in (px[33:35, 40:88], px[93:95, 40:88], px[40:88, 33:35], px[40:88, 93:95]):
        assert_color(ring.reshape(-1, 3), BLUE, "edge")
    assert_color(px[:31].reshape(-1, 3), (0, 0, 0), "outside")


def test_an_open_custom_shape_fills_closed_and_strokes_open():
    def draw():
        fill_and_stroke()
        square(close=False)

    px = render(draw)[..., :3]
    assert_color(px[40:88, 34:37].reshape(-1, 3), RED, "filled up to the open side")
    assert_color(px[40:88, 30:33].reshape(-1, 3), (0, 0, 0), "the open side is not stroked")
    assert_color(px[40:88, 93:95].reshape(-1, 3), BLUE, "a stroked side")


def test_the_stroke_follows_the_winding_rule_outline():
    """Under NONZERO a pentagram is filled whole and stroked round its outside only."""

    def draw():
        fill_and_stroke()
        kiln.winding(kiln.PolyWindingMode.NONZERO)
        with kiln.shape(close=True):
            for i in range(5):
                a = 2 * math.pi * 2 * i / 5 - math.pi / 2
                kiln.vertex(64 + 50 * math.cos(a), 64 + 50 * math.sin(a))

    img = render(draw)
    # The inner pentagon (vertices 19 points out) is filled, with no stroke across it.
    assert_color(img[..., :3][distances(img, 64, 64) <= 14], RED, "inner pentagon")
    assert (img[..., 2] >= 250).sum() > 500  # the outside is stroked


@pytest.mark.parametrize(
    "curve",
    [
        lambda: kiln.bezier(14, 100, 30, 20, 98, 20, 114, 100),
        lambda: kiln.curve(14, 140, 14, 100, 114, 100, 114, 140),
    ],
    ids=["bezier", "curve"],
)
def test_curves_fill_and_stroke(curve):
    def draw():
        fill_and_stroke()
        curve()

    px = render(draw)[..., :3]
    blue = (px[..., 2] >= 250) & (px[..., 0] <= 5)
    red = (px[..., 0] >= 250) & (px[..., 2] <= 5)
    assert blue.sum() > 150 and red.sum() > 100


def records_of(fn):
    return capture(fn, (128, 128))[1]


@pytest.mark.parametrize("fill", [True, False])
def test_bulk_records_match_single_calls(fill):
    rng = np.random.default_rng(3)
    n = 50
    xy = rng.uniform(0, 128, (n, 2))
    size = rng.uniform(4, 20, (n, 2))
    colors = rng.integers(0, 256, (n, 4)).astype(float)

    def setup():
        fill_and_stroke(width=2, stroke=(10, 200, 30, 180))
        (kiln.fill if fill else kiln.no_fill)()

    def single():
        setup()
        for (x, y), (w, h), c in zip(xy, size, colors, strict=True):
            kiln.set_color(c)
            kiln.circle(x, y, w)
            kiln.draw_ellipse(x, y, w, h)
            kiln.rect(x, y, w, h)
            kiln.line(x, y, w, h)

    def bulk():
        setup()
        for i in range(n):
            kiln.set_color(colors[i])
            kiln.circles(xy[i : i + 1], size[i, 0])
            kiln.draw_ellipses(xy[i : i + 1], size[i : i + 1])
            kiln.rects(xy[i : i + 1], size[i : i + 1])
            kiln.lines(xy[i : i + 1], size[i : i + 1])

    expected = records_of(single)
    assert len(expected) == 20 * n * (7 if fill else 4)
    assert np.array_equal(records_of(bulk), expected)


@pytest.mark.parametrize("fill", [True, False])
def test_bulk_draws_like_single_calls_in_order(fill):
    """Per-circle fill colours under fill(); under no_fill() the outlines are the stroke colour."""
    rng = np.random.default_rng(4)
    n = 300
    xy = rng.uniform(-10, 138, (n, 2))
    radius = rng.uniform(2, 12, n)
    colors = rng.integers(0, 256, (n, 4)).astype(float)

    def setup():
        fill_and_stroke(width=2, stroke=(255, 255, 255, 160))
        (kiln.fill if fill else kiln.no_fill)()

    def single():
        setup()
        for (x, y), r, c in zip(xy, radius, colors, strict=True):
            kiln.set_color(c)
            kiln.circle(x, y, r)

    def bulk():
        setup()
        kiln.circles(xy, radius, colors if fill else None)

    a, b = capture(single, (128, 128)), capture(bulk, (128, 128))
    assert np.array_equal(a[1], b[1])
    assert np.array_equal(a[0], b[0])


def test_a_bulk_color_is_the_outline_color_under_no_fill():
    """A colour passed to the call wins over the stroke colour, as it does over set_color."""

    def draw():
        fill_and_stroke()
        kiln.no_fill()
        kiln.circles([(64, 64)], 30, YELLOW)

    assert_ring(render(draw), 64, 64, 30, 4, None, YELLOW)


# --- style stack, transforms, pixel ratio, Fbo, materials, blending ---------------------


def test_push_and_pop_style_save_the_stroke_color():
    seen = []

    def draw():
        fill_and_stroke()
        with kiln.style():
            kiln.no_stroke()
            seen.append(kiln.current_style().stroke_color)
            kiln.circle(32, 64, 20)
        seen.append(kiln.current_style().stroke_color)
        kiln.circle(96, 64, 20)

    img = render(draw)
    assert seen == [None, (*BLUE, 255)]
    d = distances(img, 32, 64)
    assert_color(img[..., :3][d <= 19.5], RED, "fill up to the edge")
    assert_color(img[..., :3][(d >= 20.5) & (d <= 28)], (0, 0, 0), "no ring")
    assert_ring(img[:, 64:], 32, 64, 20, 4, RED, BLUE)


def test_set_style_coerces_the_stroke_color():
    seen = []

    def draw():
        st = kiln.current_style()
        st.stroke_color = kiln.Color(0, 128, 0)
        kiln.style(st)
        seen.append(kiln.current_style().stroke_color)
        st.stroke_color = (0, 0, 255)
        kiln.style(st)
        seen.append(kiln.current_style().stroke_color)
        kiln.set_color(*RED)
        kiln.set_line_width(4)
        kiln.circle(64, 64, 30)
        st = kiln.current_style()
        st.stroke_color = None
        kiln.style(st)
        seen.append(kiln.current_style().stroke_color)
        kiln.circle(64, 64, 10)  # filled only, over the first circle's middle

    img = render(draw)
    assert seen == [(0, 128, 0, 255), (0, 0, 255, 255), None]
    assert_ring(img, 64, 64, 30, 4, RED, BLUE)
    d = distances(img, 64, 64)
    assert_color(img[..., :3][(d >= 8) & (d <= 12)], RED, "no ring on the second circle")


def test_fbo_begin_and_end_restore_the_stroke_color():
    seen = []

    class A(kiln.App):
        def setup(self):
            self.fbo = kiln.Fbo(32, 32)

        def draw(self):
            kiln.set_stroke_color(*BLUE)
            with self.fbo:
                kiln.no_stroke()
            seen.append(kiln.current_style().stroke_color)

    render_frames(A(), size=(32, 32))
    assert seen == [(*BLUE, 255)]


def test_stroke_width_is_constant_under_a_non_uniform_scale_and_rotation():
    """The ring is 4 pixels wide on screen all the way round the stretched circle."""

    def draw():
        fill_and_stroke()
        kiln.translate(128, 128)
        kiln.rotate(math.radians(30))
        kiln.scale(3, 1.2)
        kiln.circle(0, 0, 30)

    img = render(draw, size=(256, 256)).astype(float) / 255
    a = math.radians(30)
    for axis, semi in (((math.cos(a), math.sin(a)), 90), ((-math.sin(a), math.cos(a)), 36)):
        for sign in (1, -1):
            # Integrate the stroke's coverage across the outline, along the axis.
            t = np.arange(semi - 8, semi + 8, 0.05)
            x = 128 + sign * axis[0] * t
            y = 128 + sign * axis[1] * t
            blue = img[np.floor(y).astype(int), np.floor(x).astype(int), 2]
            assert abs(blue.sum() * 0.05 - 4) < 0.6, (axis, sign)


def test_custom_shape_stroke_width_is_constant_under_a_non_uniform_scale():
    def draw():
        fill_and_stroke()
        kiln.scale(3, 1)
        square(x=10, y=20, side=30)  # (30..120, 20..50) on screen

    px = render(draw)[..., :3]
    # Each edge's stroke is 4 pixels, 28..32 across x = 30 and 18..22 across y = 20.
    assert_color(px[30:40, 28:32].reshape(-1, 3), BLUE, "left edge")
    assert_color(px[30:40, 24:27].reshape(-1, 3), (0, 0, 0), "outside left")
    assert_color(px[30:40, 33:36].reshape(-1, 3), RED, "inside left")
    assert_color(px[18:22, 60:90].reshape(-1, 3), BLUE, "top edge")
    assert_color(px[14:17, 60:90].reshape(-1, 3), (0, 0, 0), "outside top")
    assert_color(px[23:26, 60:90].reshape(-1, 3), RED, "inside top")


def test_pixel_ratio_2_draws_the_ring_in_points():
    def draw():
        fill_and_stroke()
        kiln.circle(64, 64, 30)

    assert_ring(render(draw, pixel_ratio=2), 64, 64, 30, 4, RED, BLUE, ratio=2)


def test_fill_and_stroke_inside_an_fbo():
    out = {}

    class A(kiln.App):
        def setup(self):
            self.fbo = kiln.Fbo(128, 128)

        def draw(self):
            with self.fbo:
                kiln.clear(0, 0, 0, 255)
                fill_and_stroke()
                kiln.circle(64, 64, 30)
            out["pixels"] = self.fbo.read()

    render_frames(A(), size=(32, 32))
    assert_ring(out["pixels"], 64, 64, 30, 4, RED, BLUE)


def test_a_material_shades_fill_and_stroke():
    class A(kiln.App):
        def setup(self):
            self.shader = kiln.Shader("vec4 shade(Material m) { return m.color.bgra; }")

        def draw(self):
            kiln.background(0)
            with self.shader:
                fill_and_stroke(stroke=YELLOW)
                kiln.circle(64, 64, 30)
                square(x=20, y=100, side=20)

    out = render_frames(A(), size=(128, 128))
    assert_ring(out[:96], 64, 64, 30, 4, BLUE, (0, 255, 255))  # red -> blue, yellow -> cyan
    assert_color(out[105:115, 25:35, :3].reshape(-1, 3), BLUE, "custom fill")
    assert_color(out[99:101, 25:35, :3].reshape(-1, 3), (0, 255, 255), "custom stroke")


def test_blend_modes_apply_to_fill_and_stroke():
    def draw():
        kiln.enable_blend_mode(kiln.BlendMode.ADD)
        kiln.set_color(100, 0, 0)
        kiln.set_stroke_color(0, 100, 0)
        kiln.set_line_width(8)
        kiln.circle(64, 64, 30)

    img = render(draw, background=(0, 0, 50))
    d = distances(img, 64, 64)
    px = img[..., :3].astype(int)

    def all_near(where, rgb):
        assert (np.abs(px[where] - rgb) <= 2).all(), rgb

    all_near(d <= 25.5, (100, 0, 50))  # fill added
    all_near((d >= 26.5) & (d <= 29.5), (100, 100, 50))  # the stroke added over the fill
    all_near((d >= 30.5) & (d <= 33.5), (0, 100, 50))  # the stroke added over the background
    all_near(d >= 34.5, (0, 0, 50))


def test_blending_disabled_writes_fill_then_stroke():
    def draw():
        kiln.disable_blend_mode()
        fill_and_stroke()
        kiln.circle(64, 64, 30)

    assert_ring(render(draw), 64, 64, 30, 4, RED, BLUE)


@pytest.mark.parametrize("shape", ["circle", "custom"])
def test_a_translucent_stroke_over_a_fill_has_no_seam(shape):
    """A half-transparent white stroke over opaque red, on black.

    Its inner half covers the fill and its outer half the background, as in
    SVG, so red goes from 255 to 128 across the outline. Green
    and blue come from the stroke alone: exactly one blend of it everywhere in
    the band, at the outline and at the corners too, so they must stay 128. A
    double blend (or a gap) where the fill's edge meets the stroke would show
    there as a lighter (or darker) seam.
    """

    def draw():
        kiln.set_color(*RED)
        kiln.set_stroke_color(255, 255, 255, 128)
        kiln.set_line_width(8)
        if shape == "circle":
            kiln.circle(64.3, 63.8, 40)
        else:
            square(x=24, y=24, side=80)

    img = render(draw).astype(int)
    if shape == "circle":
        d = distances(img, 64.3, 63.8) - 40
    else:
        y, x = np.mgrid[0:128, 0:128] + 0.5
        q = np.abs(np.stack((x - 64, y - 64))) - 40
        d = np.maximum(q[0], q[1])  # the mitred square's (Chebyshev) distance
    band = (d >= -3.5) & (d <= 3.5)
    assert band.sum() > 1000
    assert (np.abs(img[band][:, 1:3] - 128) <= 2).all()
    assert (np.abs(img[(d >= -3.5) & (d <= -0.75)][:, 0] - 255) <= 2).all()  # over the fill
    assert (np.abs(img[(d >= 0.75) & (d <= 3.5)][:, 0] - 128) <= 2).all()  # over the background
    assert (img[band][:, 0] >= 126).all() and (img[band][:, 0] <= 255).all()


# --- cost ---------------------------------------------------------------------------


def test_10k_circles_with_a_stroke_cost_at_most_twice_as_much_to_build():
    """The Python side of 10k circle, fill + stroke against fill alone.

    Frames alternate, so each loop starts from an empty record array as in a
    sketch; the fastest frame of each kind is compared, which is robust to load.
    The whole-frame gate is in bench/bench_2d.py --check.
    """
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 64, (10_000, 2)).tolist()
    times = {False: [], True: []}

    class A(kiln.App):
        def draw(self):
            stroke = kiln.clock.frame % 2 == 1
            kiln.set_color(255, 160, 60)
            if stroke:
                kiln.set_stroke_color(255)
            else:
                kiln.no_stroke()
            t = time.perf_counter()
            for x, y in pts:
                kiln.circle(x, y, 2.0)
            times[stroke].append(time.perf_counter() - t)

    render_frames(A(), frames=16, size=(64, 64))
    ratio = min(times[True][1:]) / min(times[False][1:])
    assert ratio <= 2.0, f"stroke / no stroke = {ratio:.2f}"


if __name__ == "__main__":
    if sys.argv[1:] != ["--write-baseline"]:
        sys.exit("usage: python tests/test_fill_and_stroke.py --write-baseline")
    write_baseline()
