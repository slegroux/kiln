"""SDF shapes and custom (mesh) shapes agree on stroke width in points."""

import numpy as np
import pytest

import kiln
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu


class _Outline(kiln.App):
    def __init__(self, use_mesh):
        self.use_mesh = use_mesh

    def draw(self):
        kiln.background(0)
        kiln.set_color(255, 255, 255)
        kiln.no_fill()
        kiln.set_line_width(4)
        kiln.scale(3, 1)
        if self.use_mesh:
            kiln.begin_shape()
            for x, y in ((10, 20), (30, 20), (30, 80), (10, 80)):
                kiln.vertex(x, y)
            kiln.end_shape(close=True)
        else:
            kiln.draw_rectangle(10, 20, 20, 60)


def _edge_ink(pixels, ratio):
    """Ink across the left edge (a row) and the top edge (a column), in points."""
    lum = pixels[..., 0].astype(float) / 255.0
    row = lum[int(50 * ratio), : int(60 * ratio)]  # crosses the left edge at x = 30
    col = lum[: int(50 * ratio), int(60 * ratio)]  # crosses the top edge at y = 20
    return row.sum() / ratio, col.sum() / ratio


@pytest.mark.parametrize("ratio", [1.0, 2.0])
def test_sdf_and_mesh_outlines_share_a_width_in_points(ratio):
    size = (120, 100)
    sdf = _edge_ink(render_frames(_Outline(False), size=size, pixel_ratio=ratio), ratio)
    mesh = _edge_ink(render_frames(_Outline(True), size=size, pixel_ratio=ratio), ratio)
    # 4 pt wide on both edges, whatever the non-uniform scale or pixel ratio.
    np.testing.assert_allclose(sdf, (4.0, 4.0), atol=0.3)
    np.testing.assert_allclose(mesh, (4.0, 4.0), atol=0.3)
