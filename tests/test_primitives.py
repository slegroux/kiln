"""Ellipse, rectangle, rounded rectangle, line and triangle through the SDF batch."""

import numpy as np
import pytest

import kiln
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

BG = (0, 0, 0)
RED = (255, 0, 0)


class Sketch(kiln.App):
    def __init__(self, fn):
        self.fn = fn

    def draw(self):
        kiln.background(*BG)
        self.fn()


def render(fn, size=(128, 128), **kwargs):
    return render_frames(Sketch(fn), frames=1, size=size, **kwargs)


def rgb(pixels, x, y):
    return tuple(int(c) for c in pixels[y, x, :3])


def red(pixels):
    """Coverage of the red channel, 0..1."""
    return pixels[:, :, 0].astype(float) / 255.0


# (name, draw call, inside probes (filled and outline wise), outside probes)
SHAPES = {
    "ellipse": (lambda: kiln.draw_ellipse(64, 64, 80, 40), (64, 64), (64 + 38, 64), (64 + 44, 64)),
    "rect": (lambda: kiln.draw_rectangle(24, 34, 80, 60), (64, 64), (24 + 1, 64), (24 - 4, 64)),
    "rounded": (
        lambda: kiln.draw_rect_rounded(24, 34, 80, 60, 15),
        (64, 64),
        (24 + 1, 64),
        (24 - 4, 64),
    ),
    "triangle": (
        lambda: kiln.draw_triangle(24, 100, 104, 100, 64, 24),
        (64, 80),
        (64, 99),
        (64, 20),
    ),
}


@pytest.mark.parametrize("name", list(SHAPES))
def test_filled_shape_probes(name):
    shape, centre, edge_in, outside = SHAPES[name]

    def draw():
        kiln.set_color(*RED)
        shape()

    pixels = render(draw)
    assert rgb(pixels, *centre) == RED
    assert rgb(pixels, *edge_in) == RED
    assert rgb(pixels, *outside) == BG


@pytest.mark.parametrize("name", list(SHAPES))
def test_outlined_shape_probes(name):
    shape, centre, edge_in, outside = SHAPES[name]

    def draw():
        kiln.set_color(*RED)
        kiln.no_fill()
        kiln.set_line_width(4)
        shape()

    pixels = render(draw)
    assert rgb(pixels, *centre) == BG
    assert pixels[edge_in[1], edge_in[0], 0] >= 250
    assert rgb(pixels, *outside) == BG


def test_rect_outline_corners_are_sharp():
    def draw():
        kiln.set_color(*RED)
        kiln.no_fill()
        kiln.set_line_width(8)
        kiln.draw_rectangle(30, 30, 60, 60)

    pixels = render(draw)
    assert pixels[27, 27, 0] >= 250  # outer corner pixel of the mitred stroke
    assert rgb(pixels, 24, 24) == BG  # a round corner would also miss (25, 25)
    assert pixels[26, 26, 0] >= 250 and pixels[26, 88, 0] >= 250


def test_line_width_zero_draws_nothing_and_default_is_one():
    def draw_zero():
        kiln.set_color(*RED)
        kiln.set_line_width(0)
        kiln.draw_line(10, 64, 100, 64)

    assert red(render(draw_zero)).max() == 0

    def draw_default():
        kiln.set_color(*RED)
        kiln.draw_line(10, 64.5, 100, 64.5)

    pixels = render(draw_default)
    assert red(pixels)[:, 50].sum() == pytest.approx(1.0, abs=0.05)


def test_rect_mode_corner_vs_center():
    assert kiln.RectMode.CORNER == 0 and kiln.RectMode.CENTER == 1

    def corner():
        kiln.set_color(*RED)
        kiln.draw_rectangle(40, 40, 40, 20)

    def centre():
        kiln.set_rect_mode(kiln.RectMode.CENTER)
        assert kiln.get_rect_mode() == kiln.RectMode.CENTER
        kiln.set_color(*RED)
        kiln.draw_rectangle(40, 40, 40, 20)

    a = red(render(corner)) > 0.5
    b = red(render(centre)) > 0.5
    assert a[40:60, 40:80].all() and a.sum() == 800
    assert b[30:50, 20:60].all() and b.sum() == 800


def test_ellipse_and_circle_ignore_rect_mode_rounded_follows_it():
    def draw():
        kiln.set_rect_mode(kiln.RectMode.CENTER)
        kiln.set_color(*RED)
        kiln.draw_ellipse(32, 32, 40, 20)
        kiln.draw_rect_rounded(96, 96, 40, 40, 5)

    pixels = render(draw)
    assert rgb(pixels, 32, 32) == RED and rgb(pixels, 32 + 18, 32) == RED
    assert rgb(pixels, 96, 96) == RED and rgb(pixels, 96 - 18, 96 - 18) == RED
    assert rgb(pixels, 96 + 30, 96) == BG


def test_rect_mode_default_is_corner():
    class A(kiln.App):
        def draw(self):
            assert kiln.get_rect_mode() == kiln.RectMode.CORNER

    render_frames(A(), frames=1)


def test_per_corner_radii_differ():
    def draw():
        kiln.set_color(*RED)
        kiln.draw_rect_rounded_corners(14, 14, 100, 100, 0, 10, 25, 45)

    pixels = render(draw)
    # corner pixels (just inside each corner): square corner is covered, rounded is not
    assert rgb(pixels, 15, 15) == RED  # top-left r = 0
    assert rgb(pixels, 112, 15) == BG  # top-right r = 10
    assert rgb(pixels, 112, 112) == BG  # bottom-right r = 25
    assert rgb(pixels, 15, 112) == BG  # bottom-left r = 45
    # the cut grows with the radius: count missing pixels in each 46px corner window
    mask = red(pixels) > 0.5

    def missing(x0, y0):
        return 46 * 46 - int(mask[y0 : y0 + 46, x0 : x0 + 46].sum())

    tl, tr, br, bl = missing(14, 14), missing(68, 14), missing(68, 68), missing(14, 68)
    assert tl == 0 < tr < br < bl


def test_rounded_single_radius_matches_corners_variant():
    def a():
        kiln.set_color(*RED)
        kiln.draw_rect_rounded(14, 14, 100, 100, 20)

    def b():
        kiln.set_color(*RED)
        kiln.draw_rect_rounded_corners(14, 14, 100, 100, 20, 20, 20, 20)

    assert (render(a) == render(b)).all()


def test_diagonal_line_covers_its_pixels_and_nothing_else():
    p1, p2 = (20.0, 20.0), (108.0, 88.0)
    width = 3.0

    def draw():
        kiln.set_color(*RED)
        kiln.set_line_width(width)
        kiln.draw_line(*p1, *p2)

    cov = red(render(draw))
    a, b = np.array(p1), np.array(p2)
    ys, xs = np.mgrid[0:128, 0:128]
    pts = np.stack([xs + 0.5, ys + 0.5], -1)
    ab = b - a
    t = ((pts - a) @ ab) / (ab @ ab)
    perp = np.abs((pts - a) @ np.array([-ab[1], ab[0]])) / np.linalg.norm(ab)
    along = t * np.linalg.norm(ab)
    inside = (perp <= width / 2 - 0.75) & (along >= 1) & (along <= np.linalg.norm(ab) - 1)
    far = (perp > width / 2 + 1.0) | (along < -1.5) | (along > np.linalg.norm(ab) + 1.5)
    assert cov[inside].min() >= 0.98
    assert cov[far].max() == 0
    # butt ends: no cap beyond the endpoint
    assert cov[far & (perp < 1)].max() == 0
    # total ink is length * width
    assert cov.sum() == pytest.approx(np.linalg.norm(ab) * width, rel=0.03)


def test_line_draws_under_fill_and_no_fill_alike():
    def f():
        kiln.set_color(*RED)
        kiln.fill()
        kiln.draw_line(10, 64, 100, 64)

    def nf():
        kiln.set_color(*RED)
        kiln.no_fill()
        kiln.draw_line(10, 64, 100, 64)

    assert (render(f) == render(nf)).all() and render(f).max() > 0


def test_ellipse_stroke_is_uniform():
    # A 100x40 ellipse (ends at +-50 / +-20), 6 pt stroke, at 4x supersampled scan lines.
    cx, cy, w, h, lw = 128, 128, 200, 80, 6

    def draw():
        kiln.set_color(*RED)
        kiln.no_fill()
        kiln.set_line_width(lw)
        kiln.draw_ellipse(cx, cy, w, h)

    cov = red(render(draw, size=(256, 256)))
    major = cov[cy, cx + 90 : cx + 110].sum()  # ring crossing at the +x end
    major_l = cov[cy, cx - 110 : cx - 90].sum()
    minor = cov[cy + 30 : cy + 50, cx].sum()  # ring crossing at the +y end
    minor_t = cov[cy - 50 : cy - 30, cx].sum()
    for t in (major, major_l, minor, minor_t):
        assert t == pytest.approx(lw, abs=0.5)


@pytest.mark.parametrize("rx,ry", [(90, 40), (100, 99), (110, 100.3), (115, 12), (60, 60)])
def test_ellipse_stroke_uniform_all_round(rx, ry):
    # Ink per unit arc length in eight sectors equals the line width.
    cx, cy, lw = 128, 128, 4

    def draw():
        kiln.set_color(*RED)
        kiln.no_fill()
        kiln.set_line_width(lw)
        kiln.draw_ellipse(cx, cy, 2 * rx, 2 * ry)

    cov = red(render(draw, size=(256, 256)))
    ys, xs = np.mgrid[0:256, 0:256]
    x, y = xs + 0.5 - cx, ys + 0.5 - cy
    ang = np.arctan2(y / ry, x / rx)
    # compare ink per unit arc length in sectors: thickness = ink / arc
    t = np.linspace(0, 2 * np.pi, 9)
    for i in range(8):
        sel = (ang >= t[i] - np.pi) & (ang < t[i + 1] - np.pi)
        tt = np.linspace(t[i], t[i + 1], 400) - np.pi
        arc = np.sum(np.hypot(rx * np.sin(tt[1:]), ry * np.cos(tt[1:])) * np.diff(tt))
        assert cov[sel].sum() / arc == pytest.approx(lw, rel=0.08)


@pytest.mark.parametrize(
    "pts", [((20, 100), (108, 100), (64, 20)), ((20, 100), (64, 20), (108, 100))]
)
def test_triangle_either_winding_fills(pts):
    def draw():
        kiln.set_color(*RED)
        kiln.draw_triangle(*pts[0], *pts[1], *pts[2])

    pixels = render(draw)
    assert rgb(pixels, 64, 70) == RED
    assert rgb(pixels, 30, 30) == BG
    assert red(pixels).sum() == pytest.approx(0.5 * 88 * 80, rel=0.03)


def test_triangle_outline_and_transform():
    def draw():
        kiln.set_color(*RED)
        kiln.no_fill()
        kiln.set_line_width(2)
        kiln.draw_triangle(20, 100, 108, 100, 64, 20)

    pixels = render(draw)
    assert rgb(pixels, 64, 80) == BG
    assert pixels[100, 64, 0] >= 250


def test_interleaved_kinds_keep_draw_order():
    def draw():
        kiln.fill()
        kiln.set_color(255, 0, 0)
        kiln.draw_rectangle(10, 10, 60, 60)
        kiln.set_color(0, 255, 0)
        kiln.draw_circle(40, 40, 20)
        kiln.set_color(0, 0, 255)
        kiln.draw_ellipse(40, 40, 24, 24)
        kiln.set_color(255, 255, 0)
        kiln.draw_triangle(30, 30, 50, 30, 40, 50)
        kiln.set_color(255, 0, 255)
        kiln.draw_rect_rounded(35, 35, 10, 10, 3)
        kiln.set_color(0, 255, 255)
        kiln.set_line_width(3)
        kiln.draw_line(10, 40, 70, 40)

    pixels = render(draw)
    assert rgb(pixels, 12, 12) == (255, 0, 0)
    assert rgb(pixels, 40 + 17, 40) == (0, 255, 0) or rgb(pixels, 40, 22) == (0, 255, 0)
    assert rgb(pixels, 40, 33) == (255, 255, 0)  # triangle over ellipse
    assert rgb(pixels, 37, 36) == (255, 0, 255)
    assert rgb(pixels, 15, 40) == (0, 255, 255)  # line last, on top


def test_resolution_setters_are_noops():
    class A(kiln.App):
        def draw(self):
            kiln.set_circle_resolution(8)
            kiln.set_curve_resolution(4)
            kiln.set_color(*RED)
            kiln.draw_circle(64, 64, 30)

    pixels = render_frames(A(), frames=1, size=(128, 128))
    assert pixels[64, 64 + 29, 0] > 250


def test_degenerate_shapes_do_not_crash_or_fill_everything():
    def draw():
        kiln.set_color(*RED)
        kiln.draw_ellipse(64, 64, 0, 0)
        kiln.draw_rectangle(10, 10, 0, 0)
        kiln.draw_triangle(5, 5, 50, 50, 95, 95)  # collinear
        kiln.draw_line(30, 30, 30, 30)
        kiln.draw_ellipse(100, 100, 30, 30)  # circle-like ellipse

    pixels = render(draw)
    assert red(pixels).sum() < 1000
    assert rgb(pixels, 100, 100) == RED


def _ellipse_sdf(x, y, a, b):
    """Reference signed distance to the ellipse x^2/a^2 + y^2/b^2 = 1, in float64."""
    px, py = np.abs(x), np.abs(y)
    tx = np.full_like(px, np.sqrt(0.5))
    ty = tx.copy()
    for _ in range(12):
        ex = (a * a - b * b) * tx**3 / a
        ey = (b * b - a * a) * ty**3 / b
        r = np.hypot(a * tx - ex, b * ty - ey)
        qx, qy = px - ex, py - ey
        q = np.maximum(np.hypot(qx, qy), 1e-12)
        tx = np.clip((qx * r / q + ex) / a, 0, 1)
        ty = np.clip((qy * r / q + ey) / b, 0, 1)
        t = np.hypot(tx, ty)
        tx, ty = tx / t, ty / t
    d = np.hypot(px - a * tx, py - b * ty)
    return np.where((px / a) ** 2 + (py / b) ** 2 > 1, d, -d)


def _ellipse_coverage(cx, cy, rx, ry, size, ss=8):
    """Supersampled area coverage of a filled ellipse, (h, w) in 0..1."""
    w, h = size
    ys, xs = np.mgrid[0 : h * ss, 0 : w * ss]
    inside = ((xs + 0.5) / ss - cx) ** 2 / rx**2 + ((ys + 0.5) / ss - cy) ** 2 / ry**2 <= 1
    return inside.reshape(h, ss, w, ss).mean(axis=(1, 3))


@pytest.mark.parametrize("w,h", [(20, 40), (40, 20), (30, 30), (30.0005, 30)])
def test_ellipse_centre_pixel_is_filled(w, h):
    # The pixel centre lands exactly on the ellipse centre (p == 0).
    def draw():
        kiln.set_color(*RED)
        kiln.draw_ellipse(32.5, 32.5, w, h)

    pixels = render(draw, size=(65, 65))
    assert pixels[32, 32, 0] >= 250
    ref = _ellipse_coverage(32.5, 32.5, w / 2, h / 2, (65, 65))
    assert np.abs(red(pixels) - ref).max() < 0.1


@pytest.mark.parametrize(
    "cx,cy,w,h",
    [(64.25, 64.7, 240, 6), (128.5, 64.5, 200, 8), (128.37, 63.81, 200, 8), (64.5, 128.5, 6, 240)],
)
def test_flat_ellipse_has_no_holes(cx, cy, w, h):
    def draw():
        kiln.set_color(*RED)
        kiln.draw_ellipse(cx, cy, w, h)

    cov = red(render(draw, size=(256, 256)))
    ys, xs = np.mgrid[0:256, 0:256]
    d = _ellipse_sdf(xs + 0.5 - cx, ys + 0.5 - cy, w / 2, h / 2)
    deep = d < -1.0
    assert deep.sum() > 100
    assert cov[deep].min() > 0.95
    assert cov[d > 1.0].max() == 0


def test_ellipse_50_to_1_area():
    cx, cy, rx, ry = 128.3, 32.6, 100.0, 2.0

    def draw():
        kiln.set_color(*RED)
        kiln.draw_ellipse(cx, cy, 2 * rx, 2 * ry)

    cov = red(render(draw, size=(256, 64)))
    assert cov.sum() == pytest.approx(np.pi * rx * ry, rel=0.03)


@pytest.mark.parametrize("ratio", [1.0, 1 + 1e-5, 1 + 1e-4, 1 + 1e-3, 1 + 5e-3, 1 + 1e-2])
@pytest.mark.parametrize("offset", [(0.0, 0.0), (0.5, 0.5), (0.25, 0.7)])
def test_near_circle_ellipse_matches_reference(ratio, offset):
    cx, cy, ry = 64 + offset[0], 64 + offset[1], 50.0
    rx = ry * ratio

    def draw():
        kiln.set_color(*RED)
        kiln.draw_ellipse(cx, cy, 2 * rx, 2 * ry)

    cov = red(render(draw))
    assert np.abs(cov - _ellipse_coverage(cx, cy, rx, ry, (128, 128))).max() < 0.12


@pytest.mark.parametrize("fill", [True, False])
def test_negative_rounded_radius_is_a_sharp_corner(fill):
    def rounded(r):
        def draw():
            kiln.set_color(*RED)
            (kiln.fill if fill else kiln.no_fill)()
            kiln.set_line_width(4)
            kiln.draw_rect_rounded(24, 34, 80, 60, r)
            kiln.draw_rect_rounded_corners(10, 10, 20, 20, -5, -1, 0, -9)

        return render(draw)

    assert np.array_equal(rounded(-5), rounded(0))


@pytest.mark.parametrize("winding", [0, 1])
def test_long_diagonal_sliver_triangle(winding):
    # Its quad follows the longest edge; it must still cover the whole sliver.
    a, b, c = (10.0, 10.0), (250.0, 250.0), (250.0, 240.0)
    if winding:
        b, c = c, b

    def draw():
        kiln.set_color(*RED)
        kiln.draw_triangle(*a, *b, *c)

    cov = red(render(draw, size=(256, 256)))
    assert cov.sum() == pytest.approx(1200.0, rel=0.02)
    ys, xs = np.mgrid[0:256, 0:256]
    p = np.stack([xs + 0.5, ys + 0.5], -1)
    verts = np.array([a, b, c])
    # signed distance to each edge's line, positive inside
    inside_by = []
    for i in range(3):
        p0, p1 = verts[i], verts[(i + 1) % 3]
        e = p1 - p0
        n = np.array([-e[1], e[0]]) / np.linalg.norm(e)
        other = verts[(i + 2) % 3]
        n = n if (other - p0) @ n > 0 else -n
        inside_by.append((p - p0) @ n)
    margin = np.min(inside_by, axis=0)
    assert cov[margin > 1.0].min() > 0.98
    assert cov[margin < -1.0].max() == 0


@pytest.mark.parametrize(
    "p1,p2,width",
    [
        ((10, 10), (110, 60), 1.0),  # 100x50 diagonal
        ((10, 10.5), (110, 10.5), 0.3),  # thinner than a pixel
        ((20, 100), (100, 30), 2.0),
        ((15, 20), (110, 21), 1.0),  # nearly horizontal
    ],
)
def test_line_ink_is_length_times_width(p1, p2, width):
    def draw():
        kiln.set_color(*RED)
        kiln.set_line_width(width)
        kiln.draw_line(*p1, *p2)

    ink = red(render(draw)).sum()
    assert ink == pytest.approx(np.hypot(p2[0] - p1[0], p2[1] - p1[1]) * width, rel=0.02)
