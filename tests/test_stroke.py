"""Stroke semantics: the fill sentinel, zero width, thin-ring coverage, scale invariance."""

import numpy as np
import pytest

import kiln
from kiln import _state
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

RED = (255, 0, 0)


class Sketch(kiln.App):
    """Runs ``fn`` inside draw on a black background."""

    def __init__(self, fn):
        self.fn = fn

    def draw(self):
        kiln.background(0)
        self.fn()


def render(fn, size=(128, 128)):
    return render_frames(Sketch(fn), frames=1, size=size)


@pytest.mark.parametrize("width", [0, -2])
def test_zero_width_outline_draws_nothing(width):
    def draw():
        kiln.fill(*RED)
        kiln.fill(None)
        kiln.stroke(*RED)
        kiln.stroke(width=width)
        kiln.circle(64, 64, 20)
        widths.append(_state.renderer.style.stroke_width)

    widths = []
    pixels = render(draw)
    assert widths == [0.0]  # negative widths clamp to 0
    assert not pixels[..., 0].any()


def test_zero_width_does_not_affect_fill():
    def draw():
        kiln.fill(*RED)
        kiln.stroke(width=0)
        kiln.circle(64, 64, 20)

    assert tuple(render(draw)[64, 64, :3]) == RED


def _bilinear(img, x, y):
    x = x - 0.5
    y = y - 0.5
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx = x - x0
    fy = y - y0
    return (
        img[y0, x0] * (1 - fx) * (1 - fy)
        + img[y0, x0 + 1] * fx * (1 - fy)
        + img[y0 + 1, x0] * (1 - fx) * fy
        + img[y0 + 1, x0 + 1] * fx * fy
    )


@pytest.mark.parametrize("width", [1.0, 0.5])
def test_thin_ring_has_no_gaps(width):
    """The coverage integrated across the ring is close to its width at every angle.

    Taking fwidth of abs(d) instead of d dropped this to ~0.01 (gaps) at width
    0.5 and pushed it to ~1.4 at width 1.
    """
    cx, cy, radius = 64.3, 64.1, 40.2

    def draw():
        kiln.fill(255)
        kiln.fill(None)
        kiln.stroke(255)
        kiln.stroke(width=width)
        kiln.circle(cx, cy, radius)

    coverage = render(draw)[..., 0].astype(float) / 255
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)[:, None]
    offsets = np.arange(-3, 3, 0.05)[None, :]
    samples = _bilinear(
        coverage,
        cx + (radius + offsets) * np.cos(angles),
        cy + (radius + offsets) * np.sin(angles),
    )
    integral = samples.sum(axis=1) * 0.05 / width
    assert integral.min() > 0.5
    assert integral.max() < 1.3


@pytest.mark.parametrize("matrix", [(10, 0, 0, 10, 0, 0), (0, -10, 10, 0, 128, 0)])
def test_stroke_width_ignores_scale(matrix):
    """A 2-point outline stays 2 points wide under a 10x scale (and a rotation), as in oF."""

    def draw():
        _state.renderer.matrix = tuple(float(v) for v in matrix)
        kiln.fill(*RED)
        kiln.fill(None)
        kiln.stroke(*RED)
        kiln.stroke(width=2)
        kiln.circle(6.4, 6.4, 4)  # 64, 64 and radius 40 on screen

    red = render(draw)[64, :, 0].astype(int)
    assert red[104] >= 250  # on the outline
    assert red[24] >= 250
    assert red[64] == 0  # centre
    # A 10x-scaled stroke would be 20 points wide; this one ends within 2 points.
    assert red[104 + 3] == 0 and red[104 - 3] == 0
    assert red[24 + 3] == 0 and red[24 - 3] == 0
