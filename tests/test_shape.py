"""Custom shapes through the mesh batch: fills, holes, winding rules, strokes, curves, AA."""

import math
import statistics
import subprocess
import sys
import threading
import time
import warnings
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from _sketch import DrawSketch, render, rgb

import kiln
from kiln import _state
from kiln.graphics import _shape, tessellate
from kiln.graphics._style import Blend, Winding
from kiln.graphics.renderer import MESH, SDF
from kiln.graphics.tessellate import MITER_LIMIT
from kiln.testing import render_frames

RED = (255, 0, 0)
BLUE = (0, 0, 255)


render = partial(render, sketch=DrawSketch, size=(128, 128))


@pytest.fixture(autouse=True)
def plain_path_by_default(monkeypatch):
    """Every test starts on the plain path with the gate shut, whatever earlier tests left.

    A real warm-up that ran in an earlier test would otherwise publish the compiled loops at an
    arbitrary moment. The tests that need the compiled path or the gate open it themselves.
    """
    monkeypatch.setattr(tessellate, "_kernels", None)
    monkeypatch.setattr(tessellate, "_warm_thread", None)
    monkeypatch.setattr(tessellate, "_cold_fills", 0)
    monkeypatch.setattr(tessellate, "_COLD_FILLS", 10**9)


def shape(points, close=True):
    with kiln.shape(close=close):
        for x, y in points:
            kiln.vertex(x, y)


L_SHAPE = [(20, 20), (50, 20), (50, 80), (100, 80), (100, 110), (20, 110)]


def star_points(cx, cy, r, step=2):
    """A five-pointed star; step=2 traces the self-crossing pentagram."""
    return [
        (
            cx + r * math.cos(-math.pi / 2 + i * step * math.tau / 5),
            cy + r * math.sin(-math.pi / 2 + i * step * math.tau / 5),
        )
        for i in range(5)
    ]


@pytest.mark.gpu
def test_concave_l_shape_probes_inside_and_outside():
    def draw():
        kiln.fill(*RED)
        shape(L_SHAPE)

    pixels = render(draw)
    for x, y in [(30, 30), (35, 100), (90, 95), (21, 60), (99, 109)]:
        assert pixels[y, x, 0] >= 250, (x, y)
    # The notch of the L, and points just outside each edge.
    for x, y in [(80, 40), (60, 70), (52, 50), (18, 60), (60, 112)]:
        assert rgb(pixels, x, y) == (0, 0, 0), (x, y)


@pytest.mark.gpu
@pytest.mark.parametrize("hole_reversed", [False, True])
def test_hole_contour_stays_empty(hole_reversed):
    hole = [(44, 44), (84, 44), (84, 84), (44, 84)]
    if hole_reversed:
        hole = hole[::-1]

    def draw():
        kiln.fill(*RED)
        with kiln.shape(close=True):
            kiln.vertices([(24, 24), (104, 24), (104, 104), (24, 104)])
            kiln.next_contour(True)
            kiln.vertices(hole)

    pixels = render(draw)
    assert rgb(pixels, 64, 64) == (0, 0, 0)
    assert rgb(pixels, 46, 64) == (0, 0, 0)
    for x, y in [(30, 64), (64, 30), (98, 64), (64, 98)]:
        assert pixels[y, x, 0] >= 250, (x, y)


@pytest.mark.gpu
def test_shapes_do_not_nest():
    seen = []

    def draw():
        with pytest.raises(RuntimeError, match="shapes don't nest"), kiln.shape():
            kiln.vertex(1, 1)
            with kiln.shape():
                pass
        with kiln.shape():  # the failed nesting left no shape open
            kiln.vertex(1, 1)
        seen.append(True)

    render(draw, size=(32, 32))
    assert seen == [True]


@pytest.mark.gpu
def test_circle_drawn_after_the_shape_covers_it():
    seen = []

    def draw():
        kiln.fill(*BLUE)
        kiln.circle(30, 64, 12)
        kiln.fill(*RED)
        shape([(20, 40), (108, 40), (108, 88), (20, 88)])  # covers the first circle
        kiln.fill(*BLUE)
        kiln.circle(90, 64, 12)  # on top of the shape
        seen.append([tuple(s[:2]) for s in _state.renderer.segments])

    pixels = render(draw)
    assert seen == [[(SDF, Blend.ALPHA), (MESH, Blend.ALPHA), (SDF, Blend.ALPHA)]]
    assert rgb(pixels, 30, 64) == RED
    assert rgb(pixels, 90, 64) == BLUE
    assert rgb(pixels, 60, 64) == RED


def bezier_point(t, p0, p1, p2, p3):
    s = 1 - t
    return tuple(
        s**3 * a + 3 * s * s * t * b + 3 * s * t * t * c + t**3 * d
        for a, b, c, d in zip(p0, p1, p2, p3, strict=True)
    )


@pytest.mark.gpu
def test_bezier_passes_through_its_end_points_and_follows_the_curve():
    p = [(10, 110), (30, 10), (100, 10), (118, 110)]

    def draw():
        kiln.fill(None)
        kiln.stroke(255, width=3)
        kiln.bezier(*p[0], *p[1], *p[2], *p[3])

    pixels = render(draw)
    for t in (0.02, 0.25, 0.5, 0.75, 0.98):
        x, y = bezier_point(t, *p)
        assert pixels[round(y - 0.5), round(x - 0.5), 0] >= 200, t
    # The control points themselves are off the curve.
    assert rgb(pixels, 30, 12) == (0, 0, 0)
    assert rgb(pixels, 100, 12) == (0, 0, 0)


@pytest.mark.gpu
def test_curve_passes_through_its_inner_points_only():
    def draw():
        kiln.fill(None)
        kiln.stroke(255, width=3)
        kiln.curve(5, 120, 20, 64, 108, 64, 123, 5)

    pixels = render(draw)
    assert pixels[64, 21, 0] >= 200
    assert pixels[64, 107, 0] >= 200
    # The curve stops at (20, 64) and (108, 64): the control points stay dark.
    assert rgb(pixels, 6, 118) == (0, 0, 0)
    assert rgb(pixels, 122, 7) == (0, 0, 0)


@pytest.mark.gpu
def test_curve_vertices_pass_through_all_but_the_first_and_last():
    pts = [(10, 10), (20, 100), (60, 30), (100, 100), (118, 10)]

    def draw():
        kiln.fill(None)
        kiln.stroke(255, width=3)
        with kiln.shape():
            for x, y in pts:
                kiln.curve_vertex(x, y)

    pixels = render(draw)
    ys, xs = np.nonzero(pixels[..., 0] >= 200)

    def nearest(x, y):
        return np.hypot(xs + 0.5 - x, ys + 0.5 - y).min()

    for x, y in pts[1:-1]:
        assert nearest(x, y) < 1.5, (x, y)
    for x, y in (pts[0], pts[-1]):
        assert nearest(x, y) > 10, (x, y)


@pytest.mark.gpu
def test_curve_resolution_changes_the_vertex_count():
    counts = []

    def draw():
        kiln.fill(None)
        kiln.stroke(255)
        for res in (4, 40):
            kiln.curve_resolution(res)
            before = _state.renderer._mesh_len()
            kiln.bezier(10, 110, 30, 10, 100, 10, 118, 110)
            counts.append(_state.renderer._mesh_len() - before)

    render(draw)
    assert counts[1] > 5 * counts[0] > 0


@pytest.mark.gpu
def test_curve_resolution_is_part_of_the_style():
    def draw():
        assert kiln.current_style().curve_resolution == 20  # the default
        with kiln.style():
            kiln.curve_resolution(3)
            kiln.winding(Winding.NONZERO)
        style = kiln.current_style()
        assert (style.curve_resolution, style.winding) == (20, Winding.ODD)

    render(draw)


def column_widths(pixels, x):
    """Lengths of the runs of lit pixels (red >= 128) down column x."""
    lit = pixels[:, x, 0] >= 128
    edges = np.flatnonzero(np.diff(lit.astype(np.int8)))
    return list(np.diff(edges)[::2]) if lit[0] == 0 else []


@pytest.mark.gpu
@pytest.mark.parametrize("factor", [1, 3])
def test_stroke_width_is_constant_under_scale(factor):
    def draw():
        kiln.fill(None)
        kiln.stroke(width=4)
        kiln.stroke(*RED)
        kiln.scale(factor)
        s = 1 / factor
        shape([(20 * s, 30 * s), (108 * s, 30 * s), (108 * s, 100 * s), (20 * s, 100 * s)])

    pixels = render(draw)
    assert column_widths(pixels, 64) == [4, 4]
    # The full width is covered, centred on the edge.
    assert pixels[28, 64, 0] >= 250 and pixels[31, 64, 0] >= 250
    assert pixels[27, 64, 0] == 0 and pixels[32, 64, 0] == 0


@pytest.mark.gpu
def test_open_and_closed_outlines():
    square = [(20, 20), (108, 20), (108, 108), (20, 108)]

    def draw(close):
        def fn():
            kiln.fill(None)
            kiln.stroke(255, width=3)
            shape(square, close)

        return fn

    open_px = render(draw(False))
    closed_px = render(draw(True))
    assert open_px[64, 20, 0] == 0  # the closing edge (20, 108) -> (20, 20)
    assert closed_px[64, 20, 0] >= 250
    assert open_px[64, 108, 0] >= 250 and closed_px[64, 108, 0] >= 250


SQUARE_A = [(20, 20), (70, 20), (70, 70), (20, 70)]
SQUARE_B = [(45, 45), (100, 45), (100, 100), (45, 100)]


def two_squares(mode, close=True):
    def draw():
        kiln.fill(None)
        kiln.stroke(width=2)
        kiln.stroke(255, 0, 0)
        kiln.winding(mode)
        with kiln.shape(close=close):
            kiln.vertices(SQUARE_A)
            kiln.next_contour(True)
            kiln.vertices(SQUARE_B)

    return render(draw)


# Points on square A's edges inside B, on B's edges inside A, and on the union's outline.
INSIDE_EDGES = [(70, 58), (58, 70), (45, 58), (58, 45)]
UNION_EDGES = [(20, 40), (40, 20), (100, 80), (80, 100)]


@pytest.mark.gpu
def test_nonzero_outline_of_overlapping_squares_is_their_union():
    pixels = two_squares(Winding.NONZERO)
    for x, y in UNION_EDGES:
        assert rgb(pixels, x, y)[0] >= 250, (x, y)
    for x, y in INSIDE_EDGES:
        assert rgb(pixels, x, y) == (0, 0, 0), (x, y)
    # One loop, with no interior edges: the union's eight corners.
    paths = tessellate.outline(
        [(np.array(SQUARE_A, float), True), (np.array(SQUARE_B, float), True)],
        Winding.NONZERO,
    )
    assert len(paths) == 1 and paths[0][1] and len(paths[0][0]) == 8


@pytest.mark.gpu
def test_abs_geq_two_outline_is_the_intersection():
    pixels = two_squares(Winding.ABS_GEQ_TWO)
    for x, y in INSIDE_EDGES:
        assert rgb(pixels, x, y)[0] >= 250, (x, y)
    for x, y in UNION_EDGES:
        assert rgb(pixels, x, y) == (0, 0, 0), (x, y)


@pytest.mark.gpu
def test_odd_outline_strokes_every_contour_as_drawn():
    pixels = two_squares(Winding.ODD)
    for x, y in INSIDE_EDGES + UNION_EDGES:
        assert rgb(pixels, x, y)[0] >= 250, (x, y)


@pytest.mark.gpu
def test_outlines_that_bound_the_fill_whole_keep_their_open_ends():
    def draw(mode):
        def fn():
            kiln.fill(None)
            kiln.stroke(width=2)
            kiln.stroke(255, 0, 0)
            kiln.winding(mode)
            shape(L_SHAPE, close=False)

        return fn

    odd = render(draw(Winding.ODD))
    nonzero = render(draw(Winding.NONZERO))
    assert np.array_equal(odd, nonzero)
    assert rgb(nonzero, 20, 60) == (0, 0, 0)  # the open closing edge is not drawn
    # A simple contour has winding 1, which ABS_GEQ_TWO and NEGATIVE don't fill.
    for mode in (Winding.ABS_GEQ_TWO, Winding.NEGATIVE):
        assert render(draw(mode))[..., :3].max() == 0


@pytest.mark.gpu
def test_winding_outline_of_a_long_self_crossing_contour():
    # More than SMALL points, crossing itself: the NONZERO outline drops the
    # pentagram's inner pentagon, which the ODD outline keeps.
    points = star_points(64, 64, 50)
    dense = []
    for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1], strict=True):
        dense += [(x0 + (x1 - x0) * t / 4, y0 + (y1 - y0) * t / 4) for t in range(4)]
    assert len(dense) > tessellate.SMALL

    def draw(mode):
        def fn():
            kiln.fill(None)
            kiln.stroke(width=2)
            kiln.stroke(255, 0, 0)
            kiln.winding(mode)
            shape(dense)

        return fn

    odd = render(draw(Winding.ODD))
    nonzero = render(draw(Winding.NONZERO))
    # The inner pentagon's top edge crosses the vertical through the centre here.
    inner_y = round(64 - 50 * math.sin(math.radians(18)) * 1.0)
    column = slice(inner_y - 3, inner_y + 4)
    assert odd[column, 64, 0].max() >= 250
    assert nonzero[column, 64, 0].max() == 0


@pytest.mark.gpu
def test_sharp_corner_bevels_instead_of_spiking():
    # A 10-degree V: its miter would reach 5 / sin(5 deg) = 57 points past the corner.
    half = math.radians(5)
    tip = (64, 20)
    arm = 90

    def draw():
        kiln.fill(None)
        kiln.stroke(255, width=10)
        a = (tip[0] - arm * math.sin(half), tip[1] + arm * math.cos(half))
        b = (tip[0] + arm * math.sin(half), tip[1] + arm * math.cos(half))
        shape([a, tip, b], close=False)

    pixels = render(draw, size=(128, 160))
    column = pixels[:, 64, 0]
    top = int(np.flatnonzero(column >= 128)[0])
    # Bevelled: the stroke stops about half a width above the tip, far inside the limit.
    assert tip[1] - 5 - 1 <= top <= tip[1]
    assert tip[1] - top < MITER_LIMIT * 5


@pytest.mark.gpu
def test_right_angle_corner_is_mitred():
    def draw():
        kiln.fill(None)
        kiln.stroke(255, width=10)
        shape([(30, 100), (30, 30), (100, 30)], close=False)

    pixels = render(draw)
    # A miter fills the outer corner square; a bevel or round join would cut it.
    assert pixels[26, 26, 0] >= 250
    assert pixels[24, 24, 0] == 0


@pytest.mark.gpu
def test_random_strokes_cover_their_band_and_never_spike():
    """Random open and closed polylines, 6 points wide.

    No pixel is lit farther than the miter limit from the path, and every
    pixel well inside the band is fully covered away from the corners
    (bevels cut corners by design). Sharp inner corners once left slivers.
    """
    rng = np.random.default_rng(3)
    size = 128
    width = 6.0
    trials = [
        (rng.uniform(15, size - 15, (int(rng.integers(2, 12)), 2)), bool(rng.integers(0, 2)))
        for _ in range(30)
    ]

    class Trials(kiln.App):
        frame = 0

        def draw(self):
            points, closed = trials[self.frame]
            self.frame += 1
            kiln.background(0)
            kiln.fill(None)
            kiln.stroke(255, width=width)
            with kiln.shape(close=closed):
                kiln.vertices(points)

    frames = []
    render_frames(Trials(), frames=len(trials), size=(size, size), on_frame=frames.append)
    yy, xx = np.mgrid[0:size, 0:size]
    q = np.column_stack((xx.ravel() + 0.5, yy.ravel() + 0.5))
    for (points, closed), pixels in zip(trials, frames, strict=True):
        a = points if closed else points[:-1]
        b = np.roll(points, -1, axis=0) if closed else points[1:]
        d = _edge_distance(q, a, b)
        red = pixels[..., 0].ravel()
        assert d[red > 0].max() <= MITER_LIMIT * width / 2 + 1.0
        corner = np.sqrt(((q[:, None] - points) ** 2).sum(-1)).min(1)
        core = (d < width / 2 - 1) & (corner > width)
        assert (red[core] >= 250).all()


@pytest.mark.gpu
def test_fringe_aa_gives_intermediate_edge_values_like_the_sdf_triangle():
    tri = [(10, 118), (118, 100), (40, 8)]

    def mesh():
        kiln.fill(255, 255, 255)
        shape(tri)

    def sdf():
        kiln.fill(255, 255, 255)
        kiln.triangle(*tri[0], *tri[1], *tri[2])

    m = render(mesh)[..., 0].astype(int)
    s = render(sdf)[..., 0].astype(int)
    edge = (m > 0) & (m < 255)
    assert edge.sum() > 150  # every slanted edge has partial pixels
    assert len(np.unique(m[edge])) > 30  # a ramp, not a binary edge
    diff = np.abs(m - s)
    assert diff.mean() < 1.0
    assert np.percentile(diff, 99.9) < 40


@pytest.mark.gpu
def test_polygon_matches_draw_rectangle_on_a_retina_target():
    def mesh():
        kiln.fill(255, 255, 255)
        shape([(20.25, 30.5), (100.75, 30.5), (100.75, 90.25), (20.25, 90.25)])

    def sdf():
        kiln.fill(255, 255, 255)
        kiln.rect(20.25, 30.5, 80.5, 59.75)

    m = render(mesh, pixel_ratio=2)[..., 0].astype(int)
    s = render(sdf, pixel_ratio=2)[..., 0].astype(int)
    assert m.shape == (256, 256)
    diff = np.abs(m - s)
    # Corner pixels differ by up to ~15: there the SDF's screen-space gradient
    # straddles the corner, while the mesh gives the exact box coverage.
    for x, y in [(40, 61), (201, 61), (201, 180), (40, 180)]:
        diff[y - 2 : y + 3, x - 2 : x + 3] = 0
    assert diff.max() <= 3
    assert (m[:, 40] == 128).sum() > 100  # the left edge, x = 20.25 pt = 40.5 px, is half covered


@pytest.mark.gpu
def test_odd_and_nonzero_on_a_self_crossing_star():
    def draw(mode):
        def fn():
            kiln.winding(mode)
            kiln.fill(*RED)
            shape(star_points(64, 68, 60))

        return fn

    odd = render(draw(Winding.ODD))
    nonzero = render(draw(Winding.NONZERO))
    tips = [(64, 16), (64 - 45, 52), (64 + 45, 52)]
    for px in (odd, nonzero):
        for x, y in tips:
            assert px[y, x, 0] >= 250, (x, y)
        assert rgb(px, 5, 5) == (0, 0, 0)
    assert rgb(odd, 64, 68) == (0, 0, 0)  # winding 2: empty under ODD
    assert nonzero[68, 64, 0] >= 250  # filled under NONZERO


A = [(10, 30), (80, 30), (80, 100), (10, 100)]  # two overlapping squares
B = [(48, 10), (118, 10), (118, 80), (48, 80)]


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("mode", "b_reversed", "only_a", "overlap"),
    [
        (Winding.ODD, False, True, False),
        (Winding.NONZERO, False, True, True),
        (Winding.NONZERO, True, True, False),
        (Winding.POSITIVE, True, True, False),
        (Winding.NEGATIVE, True, False, False),
        (Winding.ABS_GEQ_TWO, False, False, True),
    ],
)
def test_winding_rules_on_overlapping_contours(mode, b_reversed, only_a, overlap):
    def draw():
        kiln.winding(mode)
        kiln.fill(*RED)
        with kiln.shape():
            kiln.vertices(A)
            kiln.next_contour()
            kiln.vertices(B[::-1] if b_reversed else B)

    pixels = render(draw)
    lit = lambda x, y: pixels[y, x, 0] >= 250  # noqa: E731
    dark = lambda x, y: pixels[y, x, 0] == 0  # noqa: E731
    assert (lit if only_a else dark)(25, 90)
    assert (lit if overlap else dark)(64, 55)
    # B was drawn last against A's direction, so it alone is the negative region.
    if mode is Winding.NEGATIVE:
        assert lit(100, 25)
    assert dark(5, 5)


def _edge_distance(q, a, b):
    ab = b - a
    t = np.clip(((q[:, None] - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
    return np.sqrt(((q[:, None] - (a + t[..., None] * ab)) ** 2).sum(-1)).min(1)


def _winding_numbers(q, contours):
    """Brute-force winding numbers of points q, normalised like libtess2."""
    w = np.zeros(len(q), int)
    total = 0.0
    for c in contours:
        a = c
        b = np.roll(c, -1, axis=0)
        total += 0.5 * np.sum(a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1])
        for (ax, ay), (bx, by) in zip(a, b, strict=True):
            side = (bx - ax) * (q[:, 1] - ay) - (q[:, 0] - ax) * (by - ay)
            w += ((ay <= q[:, 1]) & (by > q[:, 1]) & (side > 0)).astype(int)
            w -= ((ay > q[:, 1]) & (by <= q[:, 1]) & (side < 0)).astype(int)
    return w if total >= 0 else -w


RULES = {
    Winding.ODD: lambda w: w % 2 == 1,
    Winding.NONZERO: lambda w: w != 0,
    Winding.POSITIVE: lambda w: w > 0,
    Winding.NEGATIVE: lambda w: w < 0,
    Winding.ABS_GEQ_TWO: lambda w: np.abs(w) >= 2,
}


@pytest.mark.gpu
@pytest.mark.slow
def test_random_self_crossing_fills_match_the_winding_rule():
    """Random scribbles (1-3 contours, 4-30 points) under every rule, checked per pixel.

    Away from edges, every pixel must be lit exactly when the brute-force
    winding rule says so. Thin slivers exercise the exact-outline fallback.
    """
    rng = np.random.default_rng(7)
    size = 96
    trials = []
    for i in range(30):
        contours = [
            rng.uniform(4, size - 4, (int(rng.integers(4, 31)), 2))
            for _ in range(int(rng.integers(1, 4)))
        ]
        trials.append((list(Winding)[i % 5], contours))

    class Trials(kiln.App):
        frame = 0

        def draw(self):
            mode, contours = trials[self.frame]
            self.frame += 1
            kiln.background(0)
            kiln.winding(mode)
            with kiln.shape():
                for k, c in enumerate(contours):
                    if k:
                        kiln.next_contour()
                    kiln.vertices(c)

    frames = []
    render_frames(Trials(), frames=len(trials), size=(size, size), on_frame=frames.append)
    yy, xx = np.mgrid[0:size, 0:size]
    q = np.column_stack((xx.ravel() + 0.5, yy.ravel() + 0.5))
    for (mode, contours), pixels in zip(trials, frames, strict=True):
        a = np.concatenate(contours)
        b = np.concatenate([np.roll(c, -1, axis=0) for c in contours])
        far = _edge_distance(q, a, b) > 1.0
        want = RULES[mode](_winding_numbers(q, contours))
        got = pixels[..., 0].ravel() >= 128
        assert not (got != want)[far].any(), mode


def _reference_winding(contours, size):
    """Winding numbers of a size x size target's pixel centres, by vertical ray casting.

    Independent of tessellate's horizontal half-open rule: the ray runs down
    the column of each centre, on doubled coordinates. For integer vertices
    the centres are then odd and the vertices even, so no centre ever shares
    an x or a y with a vertex, and every product is an exact integer in
    float64. Normalised like libtess2, with a total area of exactly
    zero counting as positive.
    """
    yy, xx = np.mgrid[0:size, 0:size]
    qx = 2.0 * xx.ravel() + 1.0
    qy = 2.0 * yy.ravel() + 1.0
    w = np.zeros(len(qx), int)
    total = 0.0
    for c in contours:
        a = 2.0 * np.asarray(c, float)
        b = np.roll(a, -1, axis=0)
        total += float((a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]).sum())
        for (ax, ay), (bx, by) in zip(a.tolist(), b.tolist(), strict=True):
            if ax == bx:
                continue
            spans = (min(ax, bx) <= qx) & (qx < max(ax, bx))
            # (edge y at qx - qy) * (bx - ax), so the crossing lies below the centre when
            # this has the sign of bx - ax.
            num = (ay - qy) * (bx - ax) + (by - ay) * (qx - ax)
            below = spans & (num * (bx - ax) > 0)
            w += np.where(below, 1 if bx < ax else -1, 0)
    return w if total >= 0 else -w


def _fill_trials(trials, size):
    """Renders (mode, contours) fills, one per frame; returns the frames."""

    class Trials(kiln.App):
        frame = 0

        def draw(self):
            mode, contours = trials[self.frame]
            self.frame += 1
            kiln.background(0)
            kiln.winding(mode)
            with kiln.shape():
                for k, c in enumerate(contours):
                    if k:
                        kiln.next_contour()
                    kiln.vertices(c)

    frames = []
    render_frames(Trials(), frames=len(trials), size=(size, size), on_frame=frames.append)
    return frames


def _wrong_pixels(mode, contours, pixels):
    """Pixels more than 1 px from every edge whose fill disagrees with the reference winding."""
    size = pixels.shape[0]
    yy, xx = np.mgrid[0:size, 0:size]
    q = np.column_stack((xx.ravel() + 0.5, yy.ravel() + 0.5))
    a = np.concatenate([np.asarray(c, float) for c in contours])
    b = np.concatenate([np.roll(np.asarray(c, float), -1, axis=0) for c in contours])
    far = _edge_distance(q, a, b) > 1.0
    want = RULES[mode](_reference_winding(contours, size))
    got = pixels[..., 0].ravel() >= 128
    return int(((got != want) & far).sum()), int((want & far).sum())


def _lemniscate(n):
    t = np.linspace(0, math.tau, n, endpoint=False)
    d = 1 + np.sin(t) ** 2
    return [np.column_stack((64 + 55 * np.cos(t) / d, 64 + 55 * np.sin(t) * np.cos(t) / d))]


SQUARE = [(20, 20), (108, 20), (108, 108), (20, 108)]
# Shapes whose edges touch without properly crossing.
TOUCHING = {
    "notch_hole_touching_top_edge": [SQUARE, [(40, 20), (80, 20), (80, 60), (40, 60)]],
    "grid_2x2_cells_sharing_edges": [
        [(20, 20), (64, 20), (64, 64), (20, 64)],
        [(64, 20), (108, 20), (108, 64), (64, 64)],
        [(20, 64), (64, 64), (64, 108), (20, 108)],
        SQUARE,
    ],
    "inner_square_sharing_a_corner": [SQUARE, [(20, 20), (60, 20), (60, 60), (20, 60)]],
    "rectangles_sharing_part_of_an_edge": [
        [(20, 20), (80, 20), (80, 80), (20, 80)],
        [(20, 50), (100, 50), (100, 110), (20, 110)],
    ],
    "figure_8_touching_at_a_vertex": [
        [(64, 64), (120, 100), (120, 28), (64, 64), (20, 84), (20, 44)]
    ],
    "triangle_traced_twice": [[(114, 64), (39, 20), (39, 107), (114, 64), (39, 20), (39, 107)]],
    "t_junction": [
        [(20, 40), (108, 40), (108, 100), (20, 100)],
        [(64, 40), (90, 10), (110, 70), (64, 120), (40, 10)],
    ],
    "symmetric_figure_8": [[(20, 20), (108, 108), (108, 20), (20, 108)]],
    "lemniscate_40": _lemniscate(40),  # the centre is sampled exactly twice
    "lemniscate_100": _lemniscate(100),
}
M = Winding
TOUCHING_CASES = [
    ("notch_hole_touching_top_edge", M.ODD),
    ("notch_hole_touching_top_edge", M.ABS_GEQ_TWO),
    ("grid_2x2_cells_sharing_edges", M.ODD),
    ("grid_2x2_cells_sharing_edges", M.ABS_GEQ_TWO),
    ("inner_square_sharing_a_corner", M.ODD),
    ("rectangles_sharing_part_of_an_edge", M.ODD),
    ("rectangles_sharing_part_of_an_edge", M.ABS_GEQ_TWO),
    ("figure_8_touching_at_a_vertex", M.ODD),
    ("figure_8_touching_at_a_vertex", M.NONZERO),
    ("figure_8_touching_at_a_vertex", M.NEGATIVE),
    ("triangle_traced_twice", M.ODD),
    ("triangle_traced_twice", M.NONZERO),
    ("triangle_traced_twice", M.ABS_GEQ_TWO),
    ("t_junction", M.ODD),
    ("t_junction", M.NONZERO),
    # Areas cancel exactly: the lobe drawn counter-clockwise counts as positive.
    ("symmetric_figure_8", M.POSITIVE),
    ("symmetric_figure_8", M.NEGATIVE),
    ("lemniscate_40", M.ODD),
    ("lemniscate_40", M.NONZERO),
    ("lemniscate_100", M.ODD),
    ("lemniscate_100", M.NONZERO),
]


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("name", "mode"), TOUCHING_CASES, ids=[f"{n}-{m.name}" for n, m in TOUCHING_CASES]
)
def test_touching_contours_match_the_winding_rule(name, mode):
    contours = TOUCHING[name]
    (pixels,) = _fill_trials([(mode, contours)], 128)
    wrong, lit = _wrong_pixels(mode, contours, pixels)
    assert wrong == 0, f"{wrong} wrong of {lit} lit"


@pytest.mark.gpu
@pytest.mark.slow
def test_random_lattice_fills_match_an_exact_winding_reference():
    """Random contours on a 15-point lattice, under every rule, against exact ray casting.

    Lattice vertices make edges touch all the time: vertices on edges, shared
    vertices, shared stretches. The reference shares no code or crossing rule
    with the tessellator.
    """
    rng = np.random.default_rng(11)
    trials = []
    for i in range(40):
        contours = [
            rng.integers(1, 8, (int(rng.integers(3, 9)), 2)) * 15 + 4
            for _ in range(int(rng.integers(1, 4)))
        ]
        trials.append((list(Winding)[i % 5], contours))
    frames = _fill_trials(trials, 128)
    for (mode, contours), pixels in zip(trials, frames, strict=True):
        wrong, lit = _wrong_pixels(mode, contours, pixels)
        assert wrong == 0, (mode, [c.tolist() for c in contours], wrong, lit)


@pytest.mark.gpu
def test_squares_sharing_an_edge_leave_no_seam():
    def draw(angle):
        def fn():
            kiln.fill(255, 255, 255)
            kiln.translate(64.5, 64)
            kiln.rotate(math.radians(angle))
            with kiln.shape():
                kiln.vertices([(-44, -34), (0, -34), (0, 34), (-44, 34)])
                kiln.next_contour()
                kiln.vertices([(0, -34), (44, -34), (44, 34), (0, 34)])

        return fn

    straight = render(draw(0))
    # The shared edge, x = 64.5, runs through the centres of column 64.
    assert straight[40:90, 62:67, 0].min() >= 250
    rotated = render(draw(30))
    assert rotated[54:75, 54:75, 0].min() >= 250


@pytest.mark.gpu
def test_a_duplicated_contour_fills_once_under_nonzero():
    def draw(copies):
        def fn():
            kiln.winding(Winding.NONZERO)
            kiln.fill(255, 0, 0, 128)
            with kiln.shape():
                for k in range(copies):
                    if k:
                        kiln.next_contour()
                    kiln.vertices([(20, 20), (100, 20), (100, 100), (20, 100)])

        return fn

    once = render(draw(1))[60, 60]
    twice = render(draw(2))[60, 60]
    assert abs(int(twice[0]) - 128) <= 2
    assert tuple(twice) == tuple(once)


@pytest.mark.gpu
def test_sub_pixel_sliver_keeps_its_brightness_as_it_moves():
    """A 0.3-point sliver at 10 sub-pixel offsets: each column sums to ~0.3 * 255."""
    offsets = np.arange(10) / 10

    class Sliver(kiln.App):
        frame = 0

        def draw(self):
            kiln.background(0)
            kiln.fill(255, 255, 255)
            y = 64 + offsets[self.frame]
            self.frame += 1
            shape([(10, y), (118, y), (118, y + 0.3), (10, y + 0.3)])

    frames = []
    render_frames(Sliver(), frames=len(offsets), size=(128, 128), on_frame=frames.append)
    ideal = 0.3 * 255
    for pixels in frames:
        assert abs(int(pixels[55:75, 60, 0].astype(int).sum()) - ideal) <= 0.15 * ideal


@pytest.mark.gpu
def test_thin_mesh_stroke_keeps_its_brightness_as_it_moves():
    """A 0.4-point line at 10 sub-pixel offsets: each column sums to ~0.4 * 255."""
    offsets = np.arange(10) / 10

    class Line(kiln.App):
        frame = 0

        def draw(self):
            kiln.background(0)
            kiln.fill(255, 255, 255)
            kiln.fill(None)
            kiln.stroke(255, 255, 255)
            kiln.stroke(width=0.4)
            y = 64 + offsets[self.frame]
            self.frame += 1
            shape([(10, y), (118, y)], close=False)

    frames = []
    render_frames(Line(), frames=len(offsets), size=(128, 128), on_frame=frames.append)
    ideal = 0.4 * 255
    for pixels in frames:
        assert abs(int(pixels[55:75, 60, 0].astype(int).sum()) - ideal) <= 0.15 * ideal


@pytest.mark.gpu
def test_zero_area_fills_draw_nothing():
    def draw():
        kiln.fill(255, 255, 255)
        shape([(10, 10), (60, 60), (110, 110)])
        shape([(10, 120), (60, 120.0001), (110, 120)])
        with kiln.shape():  # a zero-area contour with a contact goes the general way
            kiln.vertices([(10, 40), (60, 40), (110, 40), (60, 40)])
            kiln.next_contour()
            kiln.vertices([(10, 80), (110, 80)])
        seen.append(_state.renderer._mesh_len())

    seen = []
    assert not render(draw)[..., 0].any()
    assert seen == [0]  # not even invisible triangles


@pytest.mark.gpu
def test_thin_mesh_stroke_draws_with_blending_disabled():
    def draw():
        kiln.blend(Blend.REPLACE)
        kiln.fill(None)
        kiln.stroke(width=0.4)
        kiln.stroke(255, 255, 255)
        shape([(10, 40.3), (118, 40.3)], close=False)

    pixels = render(draw)
    assert (pixels[..., 0] == 255).sum() >= 100
    assert set(np.unique(pixels[..., 0])) == {0, 255}


@pytest.mark.gpu
def test_push_mesh_converts_and_validates_blocks():
    seen = []

    def draw():
        r = _state.renderer
        block = np.zeros((3, 8))  # float64, converted to float32
        block[:, :2] = [(10, 10), (120, 10), (10, 120)]
        block[:, 2] = 1.0
        block[:, 3] = -1.0
        block[:, 4:] = (1.0, 0.0, 0.0, 1.0)
        r.open_segment(MESH)
        r.push_mesh(block)
        seen.append(r.mesh_blocks[-1].dtype)
        for bad in (np.zeros((3, 7)), np.zeros((4, 8)), np.zeros(24)):
            with pytest.raises(ValueError):
                r.push_mesh(bad)

    pixels = render(draw)
    assert seen == [np.float32]
    assert pixels[20, 20, 0] >= 250


@pytest.mark.gpu
@pytest.mark.parametrize("points", [5, 30])
def test_non_finite_vertices_are_dropped_without_warnings(points):
    ring = [
        (64 + 40 * math.cos(i * math.tau / points), 64 + 40 * math.sin(i * math.tau / points))
        for i in range(points)
    ]
    bad = ring[:1] + [(math.nan, 5.0), (math.inf, 3.0), (2.0, -math.inf)] + ring[1:]

    def draw(points):
        def fn():
            kiln.fill(255, 255, 255)
            shape(points)
            kiln.fill(None)
            kiln.stroke(255, 0, 0)
            shape(points)

        return fn

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pixels = render(draw(bad))
    assert np.array_equal(pixels, render(draw(ring)))
    assert pixels[64, 64, 0] >= 250


def _star_shaped(rng, n):
    """A random simple polygon: n points at jittered angles around a centre."""
    a = (np.arange(n) + rng.uniform(-0.2, 0.2, n)) * math.tau / n
    r = rng.uniform(15, 40, n)
    p = np.column_stack((60 + r * np.cos(a), 60 + r * np.sin(a)))
    return p[::-1].copy() if rng.integers(2) else p


def test_small_fill_fast_path_matches_the_general_path():
    rng = np.random.default_rng(5)
    color = (1.0, 0.5, 0.25, 0.8)
    for n in range(3, tessellate.SMALL + 1):
        for _ in range(20):
            p = _star_shaped(rng, n)
            fringe = float(rng.choice([0.5, 0.25]))
            fast = tessellate._fill_small(p.tolist(), fringe, color)
            assert fast is not None  # the fast path really ran
            general = tessellate._fill_groups(
                [p if tessellate._area(p) > 0 else p[::-1]], fringe, color
            )
            assert fast.shape == general.shape
            assert np.allclose(fast, general, atol=1e-4)


def _world_points(flat, m):
    """The finite points of a local contour after the transform m, as fill_points takes them."""
    m00, m01, m10, m11, tx, ty = m
    world = []
    for k in range(0, len(flat), 2):
        x, y = flat[k], flat[k + 1]
        wx, wy = x * m00 + y * m01 + tx, x * m10 + y * m11 + ty
        if wx - wx == 0.0 and wy - wy == 0.0:
            world.append([wx, wy])
    return world


def _compiled_loops(monkeypatch, on):
    """Switches the compiled loops on (loaded here, before the test goes on) or off."""
    if on:
        from kiln.graphics import _tessellate_kernels

        _tessellate_kernels.warm_up()
        monkeypatch.setattr(tessellate, "_kernels", _tessellate_kernels)
    else:
        monkeypatch.setattr(tessellate, "_kernels", None)
        monkeypatch.setattr(tessellate, "_COLD_FILLS", 10**9)


def test_compiled_small_fill_is_identical_to_the_python_one(monkeypatch):
    _compiled_loops(monkeypatch, True)
    rng = np.random.default_rng(8)
    color = (1.0, 0.5, 0.25, 0.8)
    matrices = [(1.0, 0.0, 0.0, 1.0, 0.0, 0.0), (1.3, 0.4, -0.3, 0.9, 17.5, -3.25),
                (-1.0, 0.0, 0.0, 1.0, 120.0, 0.0)]  # fmt: skip
    for n in range(3, tessellate.SMALL + 1):
        for _ in range(10):
            flat = _star_shaped(rng, n).ravel().tolist()
            if rng.integers(3) == 0:
                flat = flat[:2] + flat[:2] + flat[2:] + flat[:2]  # a repeated and a closing point
            if n > 3 and rng.integers(3) == 0:
                flat[2:4] = [float("nan"), 7.0]  # a dropped point
            m = matrices[int(rng.integers(len(matrices)))]
            fringe = float(rng.choice([0.5, 0.25]))
            fast = tessellate.fill_flat(flat, m, fringe, color)
            slow = tessellate.fill_points(_world_points(flat, m), "odd", fringe, color)
            assert fast is not None  # the compiled loops really ran
            assert np.array_equal(fast, slow)


def test_compiled_thin_check_agrees_with_the_python_one(monkeypatch):
    rng = np.random.default_rng(9)
    verdicts = set()
    for _ in range(40):
        w = float(rng.choice([0.2, 0.6, 1.2, 2.5, 8.0]))
        ring = np.array([[0, 0], [60, 0], [60, w], [0, w]]) + rng.uniform(-0.1, 0.1, (4, 2)) * w
        rings = [ring]
        if rng.integers(2):
            rings.append(ring[::-1] * 0.5 + (10.0, 0.3 * w))  # a hole in it
        ends = np.cumsum([len(r) for r in rings], dtype=np.uint32)
        exact = np.concatenate(rings)
        tri = tessellate._triangulate(exact, ends, sum(tessellate._area(r) for r in rings))
        fringe = float(rng.choice([0.5, 0.25]))
        _compiled_loops(monkeypatch, False)
        plain = tessellate._is_thin(tri, rings, fringe)
        _compiled_loops(monkeypatch, True)
        assert tessellate._is_thin(tri, rings, fringe) is plain
        verdicts.add(plain)
    assert verdicts == {True, False}  # the cases cover both answers


def _both(monkeypatch, call, *args):
    """``call(*args)`` with the plain Python loops, then with the compiled ones."""
    _compiled_loops(monkeypatch, False)
    plain = call(*args)
    assert tessellate._kernels is None  # the first half really ran without the compiled loops
    _compiled_loops(monkeypatch, True)
    compiled = call(*args)
    assert tessellate._kernels is not None  # and the second with them
    return plain, compiled


def test_compiled_edge_splitting_matches_the_python_loops(monkeypatch):
    rng = np.random.default_rng(10)
    for _ in range(30):
        n = int(rng.integers(5, 60))
        points = rng.integers(0, 12, (n, 2)).astype(float)  # many points within tol of others
        points[::3] += rng.uniform(-1e-9, 1e-9, (len(points[::3]), 2))
        (ids, xy), (ids2, xy2) = _both(monkeypatch, tessellate._snap, points, 3e-9)
        assert np.array_equal(ids, ids2) and np.array_equal(xy, xy2)
        a = rng.uniform(0, 10, (n, 2))
        b = np.roll(a, -1, axis=0)
        q = rng.uniform(0, 10, (20, 2))
        w, w2 = _both(monkeypatch, tessellate._winding, q, a, b)
        assert np.array_equal(w, w2)
        # Pieces: a few cycles and chords across them, so several leave a point.
        ring = rng.permutation(n)
        s0 = ring.tolist() + rng.integers(0, n, n // 2).tolist()
        s1 = np.roll(ring, -1).tolist() + rng.integers(0, n, n // 2).tolist()
        xy = rng.uniform(0, 10, (n, 2))
        loops, loops2 = _both(monkeypatch, tessellate._trace, s0, s1, xy)
        assert len(loops) == len(loops2)
        assert all(np.array_equal(u, v) for u, v in zip(loops, loops2, strict=True))


def test_compiled_small_fill_leaves_the_rare_polygons_to_the_python_one(monkeypatch):
    _compiled_loops(monkeypatch, True)
    m = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    color = (1.0, 0.5, 0.25, 0.8)
    sliver = [10.0, 10.0, 90.0, 10.0, 90.0, 10.4, 10.0, 10.4]
    pentagram = [x for p in star_points(60, 60, 40) for x in p]
    long_ring = [x for p in star_points(60, 60, 40, step=1) * 3 for x in p]
    flat_line = [10.0, 10.0, 50.0, 10.0, 90.0, 10.0]
    for flat in (sliver, pentagram, long_ring, flat_line, [10.0, 10.0, 20.0, 20.0], []):
        assert tessellate.fill_flat(flat, m, 0.5, color) is None


def test_compiled_small_fill_gives_up_when_the_inset_ring_of_a_simple_polygon_crosses(monkeypatch):
    _compiled_loops(monkeypatch, True)
    color = (1.0, 0.5, 0.25, 0.8)
    m = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    # Simple and over a pixel thick, but the spike at its right inset into a crossing ring.
    spike = [68.6, 64.8, 59.3, 69.5, 58.2, 60.9, 61.3, 58.0, 61.6, 58.4, 61.7, 59.3, 61.6, 59.9]
    world = _world_points(spike, m)
    assert tessellate._is_simple_small(world)
    assert tessellate._fill_small(world, 0.5, color) is None  # the Python path gives up too
    assert tessellate.fill_flat(spike, m, 0.5, color) is None  # so the compiled one leaves it
    block = tessellate.fill_points(world, "odd", 0.5, color)  # to the general path
    assert block is not None and len(block)
    _compiled_loops(monkeypatch, False)
    assert np.array_equal(tessellate.fill_points(world, "odd", 0.5, color), block)


def test_compiled_simple_ring_test_agrees_with_the_python_one_on_collinear_edges():
    from kiln.graphics import _tessellate_kernels

    comb = [(0, 0), (4, 0), (4, 5), (6, 5), (6, 0), (10, 0), (10, 10), (0, 10)]
    gap = 1e-10  # inside the contact tolerance of this 10-point wide ring
    touching = [(0, 0), (4, 0), (4, 5), (4 + gap, 5), (4 + gap, 0), (8, 0), (8, 10), (0, 10)]
    overlapping = [(0, 0), (10, 0), (10, 10), (6, 0), (2, 0)]
    vertex_on_edge = [(0, 0), (10, 0), (10, 10), (5, 0), (0, 10)]
    for ring, simple in ((comb, True), (touching, False), (overlapping, False),
                         (vertex_on_edge, False)):  # fmt: skip
        pts = [[float(x), float(y)] for x, y in ring]
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        assert tessellate._is_simple_small(pts) is simple
        assert _tessellate_kernels._simple(xs, ys, len(pts), tessellate._REL_TOL) is simple


def _mesh_sketch(monkeypatch):
    """A stand-in renderer for ``_shape._draw``: its pushed blocks, and a spy on the plain fill."""
    pushed = []
    style = SimpleNamespace(
        _fill_rgba=(1.0, 0.5, 0.25, 0.8), _stroke_rgba=None, winding=Winding.ODD, stroke_width=1.0
    )
    renderer = SimpleNamespace(
        style=style,
        matrix=(1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        fringe=lambda: 0.5,
        open_batch=MESH,
        open_segment=lambda kind: None,
        push_mesh=pushed.append,
    )
    monkeypatch.setattr(_state, "renderer", renderer)
    plain = []
    fill_points = tessellate.fill_points
    monkeypatch.setattr(
        tessellate, "fill_points", lambda *args: plain.append(1) or fill_points(*args)
    )
    return pushed, plain


@pytest.fixture
def gated_warm_up(monkeypatch):
    """A fresh gate of 3 fills whose warm-up waits for the test to let it go."""
    from kiln.graphics import _tessellate_kernels

    real = _tessellate_kernels.warm_up
    gate = SimpleNamespace(entered=threading.Event(), release=threading.Event(), calls=0)

    def warm_up():
        gate.calls += 1
        gate.entered.set()
        assert gate.release.wait(60)
        real()

    monkeypatch.setattr(_tessellate_kernels, "warm_up", warm_up)
    monkeypatch.setattr(tessellate, "_kernels", None)
    monkeypatch.setattr(tessellate, "_warm_thread", None)
    monkeypatch.setattr(tessellate, "_cold_fills", 0)
    monkeypatch.setattr(tessellate, "_COLD_FILLS", 3)
    yield gate
    gate.release.set()
    if tessellate._warm_thread is not None:
        tessellate._warm_thread.join(60)


_PENTAGON = star_points(60, 60, 40, step=1)


def _draw_pentagon():
    _shape._draw([([v for p in _PENTAGON for v in p], True)])


def test_the_gate_counts_draws_and_starts_one_warm_up_after_it(monkeypatch, gated_warm_up):
    pushed, plain = _mesh_sketch(monkeypatch)
    for _ in range(3):
        _draw_pentagon()
    assert tessellate._warm_thread is None and gated_warm_up.calls == 0
    _draw_pentagon()  # the fourth draw passes the gate
    assert tessellate._warm_thread is not None
    assert gated_warm_up.entered.wait(60)
    for _ in range(3):
        _draw_pentagon()
    assert gated_warm_up.calls == 1  # started once, however many draws follow
    assert len(plain) == len(pushed) == 7  # every one of them drew on the plain path


def test_the_plain_path_draws_until_the_warm_up_ends_and_the_compiled_one_after(
    monkeypatch, gated_warm_up
):
    pushed, plain = _mesh_sketch(monkeypatch)
    for _ in range(5):
        _draw_pentagon()
    assert gated_warm_up.entered.wait(60)
    assert tessellate._kernels is None and len(plain) == 5  # warm-up running: plain path
    gated_warm_up.release.set()
    tessellate._warm_thread.join(60)
    assert tessellate._kernels is not None
    _draw_pentagon()
    assert len(plain) == 5 and len(pushed) == 6  # the compiled path drew the sixth
    assert all(np.array_equal(pushed[0], block) for block in pushed)  # the same block throughout


def test_a_failed_warm_up_leaves_the_plain_path_for_good_with_one_warning(monkeypatch):
    from kiln.graphics import _tessellate_kernels

    calls = []

    def warm_up():
        calls.append(1)
        raise RuntimeError("compile failed")

    monkeypatch.setattr(_tessellate_kernels, "warm_up", warm_up)
    monkeypatch.setattr(tessellate, "_kernels", None)
    monkeypatch.setattr(tessellate, "_warm_thread", None)
    monkeypatch.setattr(tessellate, "_cold_fills", 0)
    monkeypatch.setattr(tessellate, "_COLD_FILLS", 0)
    with pytest.warns(RuntimeWarning, match="compile failed") as caught:
        assert tessellate._compiled() is None  # starts the warm-up
        tessellate._warm_thread.join(60)
        for _ in range(5):
            assert tessellate._compiled() is None  # and no later call tries again
    assert len(caught) == 1 and calls == [1]
    assert caught[0].filename == tessellate.__file__  # attributed to Kiln, not to threading.py


def test_a_read_only_input_leaves_each_kernel_with_one_signature():
    from kiln.graphics import _tessellate_kernels as k

    k.warm_up()
    square = np.array(((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)))
    after = np.roll(square, -1, axis=0)
    tri = square[[0, 1, 2, 0, 2, 3]]
    q = np.array(((5.0, 5.0),))
    ids = np.array([0, 1, 2, 3])
    ids_after = np.array([1, 2, 3, 0])
    for array in (square, after, tri, q, ids, ids_after):
        array.flags.writeable = False
    k.is_thin(tri, square, np.array([4]), 0.5)
    k.winding(q, square, after)
    k.snap(square, 1e-9)
    k.trace(ids, ids_after, square)
    for kernel in (k._is_thin, k._winding, k._snap, k._trace):
        assert len(kernel.signatures) == 1, kernel.__name__


@pytest.mark.slow  # a fresh Python that imports kiln, then numba: about 1.5 s, the limit
def test_a_few_short_polygons_do_not_load_the_compiled_loops():
    code = (
        "import sys\n"
        "from kiln.graphics import tessellate\n"
        "tri = [10.0, 10.0, 60.0, 10.0, 30.0, 50.0]\n"
        "args = (tri, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), 0.5, (1, 1, 1, 1))\n"
        "for _ in range(tessellate._COLD_FILLS):\n"
        "    assert tessellate.fill_flat(*args) is None\n"
        "assert 'numba' not in sys.modules, 'a few short fills imported numba'\n"
        "assert tessellate.fill_flat(*args) is None\n"  # the call past the gate starts the warm-up
        "tessellate._warm_thread.join()\n"
        "assert tessellate.fill_flat(*args) is not None\n"
        "assert 'numba' in sys.modules\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_small_stroke_fast_path_matches_the_general_path():
    rng = np.random.default_rng(6)
    color = (1.0, 0.5, 0.25, 0.8)
    for n in range(2, tessellate.SMALL + 1):
        for _ in range(20):
            p = rng.uniform(10, 110, (n, 2))
            if rng.integers(4) == 0:
                p[1] = p[0]  # a repeated point
            closed = bool(rng.integers(2))
            width = float(rng.choice([0.4, 1.0, 3.0, 8.0]))
            fringe = float(rng.choice([0.5, 0.25]))
            fast = tessellate._stroke_small(p.tolist(), closed, width, fringe, color)
            general = tessellate._stroke_paths([(p, closed)], width, fringe, color)
            if general is None:  # two equal points
                assert fast is None
                continue
            assert fast.shape == general.shape
            assert np.allclose(fast, general, atol=1e-4)


@pytest.mark.gpu
def test_disabled_blending_writes_crisp_shapes():
    def draw():
        kiln.blend(Blend.REPLACE)
        kiln.fill(0, 255, 0, 128)
        shape([(10, 118), (118, 100), (40, 8)])

    pixels = render(draw)
    g = pixels[..., 1]
    assert set(np.unique(g)) == {0, 255}
    assert tuple(pixels[80, 60]) == (0, 255, 0, 128)


@pytest.mark.gpu
def test_vertices_takes_arrays_and_iterables():
    pts = [(20, 20), (108, 40), (60, 108)]

    def draw(points):
        def fn():
            with kiln.shape():
                kiln.vertices(points)

        return fn

    a = render(draw(pts))
    b = render(draw(np.array([(x, y, 5.0) for x, y in pts])))
    assert np.array_equal(a, b)
    assert a[60, 60, 0] >= 250
    with pytest.raises(ValueError):
        render(draw(np.zeros((3, 4))))


@pytest.mark.gpu
def test_shape_uses_the_transform_current_at_the_block_end():
    def draw():
        with kiln.shape():
            kiln.vertices([(0, 0), (20, 0), (20, 20), (0, 20)])
            kiln.translate(80, 80)

    pixels = render(draw)
    assert pixels[90, 90, 0] >= 250
    assert pixels[10, 10, 0] == 0


@pytest.mark.gpu
def test_bezier_vertex_needs_a_previous_point():
    def draw():
        with kiln.shape():
            kiln.bezier_vertex(10, 10, 20, 20, 30, 30)  # ignored
            kiln.vertex(20, 20)
            kiln.bezier_vertex(120, 20, 120, 120, 20, 120)

    pixels = render(draw)
    assert pixels[70, 60, 0] >= 250
    assert pixels[10, 10, 0] == 0


@pytest.mark.gpu
def test_degenerate_shapes_draw_nothing():
    def draw():
        with kiln.shape():
            pass
        shape([(10, 10)])
        shape([(10, 10), (50, 50)])
        shape([(10, 10), (10, 10), (10, 10)])
        kiln.fill(None)
        kiln.stroke(255)
        shape([(10, 10)])
        kiln.stroke(width=0)
        shape([(10, 10), (50, 50)])
        seen.append(len(_state.renderer.segments))

    seen = []
    pixels = render(draw)
    assert seen == [0]
    assert not pixels[..., 0].any()


@pytest.mark.gpu_timing
@pytest.mark.gpu
def test_many_mesh_segments_flush_within_budget():
    """500 segments alternating SDF circles and custom shapes flush and render in < 8 ms.

    Measures end_frame plus a 1-pixel readback, which waits for the GPU. Each
    mesh segment is one draw over its range of the frame's single vertex upload.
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
            kiln.fill(255, 100, 50, 180)
            for i in range(250):
                x = (i * 7) % 256
                y = (i * 3) % 256
                kiln.circle(x, y, 4)
                shape([(x, y), (x + 8, y), (x + 8, y + 6), (x + 4, y + 9), (x, y + 6)])
            assert len(_state.renderer.segments) == 500

    render_frames(ManySegments(), frames=12, size=(256, 256))
    median = statistics.median(flush_ms[2:])
    print(f"500-segment SDF/mesh flush: median {median:.2f} ms")
    assert median < 8.0


# --- with shape() -------------------------------------------------------------------------

BASELINE = Path(__file__).parent / "data" / "shape_close_baseline.npz"
POLY = [(12, 10), (80, 18), (70, 84), (40, 50), (14, 76)]


@pytest.mark.gpu
def test_with_shape_close_draws_the_closed_outline():
    # The baseline was rendered with begin_shape() ... end_shape(close=True) before 2b-3.
    def draw():
        kiln.fill(None)
        kiln.stroke(width=4)
        kiln.stroke(255, 80, 0)
        with kiln.shape(close=True):
            for x, y in POLY:
                kiln.vertex(x, y)
        kiln.stroke(None)
        kiln.fill(0, 160, 255)
        kiln.stroke(255, 255, 255)
        with kiln.shape(close=True):
            for x, y in POLY:
                kiln.vertex(x + 100, y)

    pixels = render(draw, size=(192, 96))
    assert np.array_equal(pixels, np.load(BASELINE)["pixels"])


@pytest.mark.gpu
def test_a_shape_block_that_raises_draws_nothing_and_the_next_shape_starts_empty():
    def draw():
        kiln.fill(*RED)
        with pytest.raises(KeyError), kiln.shape(close=True):
            kiln.vertices(L_SHAPE)
            raise KeyError
        with kiln.shape():
            pass  # nothing collected: nothing drawn

    pixels = render(draw)
    assert pixels[..., :3].max() == 0
