"""The 3D primitives' geometry: unit shapes as cached vertex arrays.

Each shape is an ``(n, 8)`` float32 array of triangles, one row per vertex:
position (3), normal (3), uv (2). Positions are in the unit shape's own space;
drawing scales, turns and places it with a model matrix. Counter-clockwise
triangles face outward.
"""

from collections.abc import Callable
from functools import cache

import numpy as np

BOX = 0


@cache
def box_vertices() -> np.ndarray:
    """Returns the unit box, 36 vertices from (-0.5, -0.5, -0.5) to (0.5, 0.5, 0.5).

    Each face's uv runs 0 to 1 from its bottom-left corner as seen from outside.
    """
    # (normal, u axis, v axis) with u x v = normal, so (-u-v, +u-v, +u+v, -u+v) turns
    # counter-clockwise seen from outside.
    faces = (
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
        ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
        ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
        ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
        ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    )
    corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    rows = []
    for normal, u, v in faces:
        n, u, v = (np.array(a, np.float32) for a in (normal, u, v))
        for i in (0, 1, 2, 0, 2, 3):
            cu, cv = corners[i]
            rows.append((*((n + cu * u + cv * v) * 0.5), *n, (cu + 1) * 0.5, (cv + 1) * 0.5))
    vertices = np.array(rows, np.float32)
    vertices.setflags(write=False)
    return vertices


# The vertex array of each scene kind (``Renderer2D.scene_draw``'s first argument).
GEOMETRY: dict[int, Callable[[], np.ndarray]] = {BOX: box_vertices}
