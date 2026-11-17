"""The 3D primitives' geometry: unit shapes as cached vertex arrays.

Each shape is an ``(n, 8)`` float32 array of triangles, one row per vertex:
position (3), normal (3), uv (2). Positions are in the unit shape's own space;
drawing scales, turns and places it with a model matrix. Counter-clockwise
triangles face outward.

Every shape is centred on the origin and fits the unit box: the box has side 1,
the plane lies in z = 0 facing +z, the sphere has diameter 1 and the cylinder
diameter 1 and height 1 along y. A kind id packs the shape in its low four bits
and the detail above them (``sphere_kind``, ``cylinder_kind``).
"""

from functools import cache

import numpy as np

BOX = 0
PLANE = 1
SPHERE = 2
CYLINDER = 3
MIN_DETAIL = 3
MAX_DETAIL = 256
_SHAPE_BITS = 4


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


def _pack(position, normal, uv) -> np.ndarray:
    """Returns the read-only ``(n, 8)`` float32 vertex array: positions, normals and uvs."""
    vertices = np.concatenate([position, normal, uv], axis=1).astype(np.float32)
    vertices.setflags(write=False)
    return vertices


@cache
def plane_vertices() -> np.ndarray:
    """Returns the unit plane: 6 vertices from (-0.5, -0.5) to (0.5, 0.5) in z = 0, facing +z.

    The uv runs 0 to 1 from the bottom-left corner.
    """
    uv = np.array([(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)], np.float64)
    position = np.column_stack([uv - 0.5, np.zeros(6)])
    return _pack(position, np.tile((0.0, 0.0, 1.0), (6, 1)), uv)


@cache
def sphere_vertices(detail: int) -> np.ndarray:
    """Returns the sphere of diameter 1 with ``detail`` segments around and ``detail // 2`` rings.

    With ``rings`` rings (at least 2) that is ``2 * detail * (rings - 1)`` triangles, the
    fans at the poles included. The uv runs 0 to 1 around the sphere and from the south pole
    (v = 0) to the north pole (v = 1).
    """
    n, m = detail, max(detail // 2, 2)
    phi = 2.0 * np.pi * np.arange(n + 1) / n  # counterclockwise seen from +y
    theta = np.pi * np.arange(m + 1) / m  # from the north pole down
    # grid[j, i]: ring j, meridian i
    normal = np.stack(
        [
            np.outer(np.sin(theta), np.cos(phi)),
            np.outer(np.cos(theta), np.ones(n + 1)),
            -np.outer(np.sin(theta), np.sin(phi)),
        ],
        axis=-1,
    )
    j, i = (g.ravel() for g in np.meshgrid(np.arange(m), np.arange(n), indexing="ij"))
    # Seen from outside a quad is A B / D C; its triangles are A D C and A C B, and the
    # triangle of a pole's row with two corners on the pole is dropped.
    down, over = j < m - 1, j > 0
    rows = np.concatenate(
        [
            np.stack([j, j + 1, j + 1], axis=1)[down],
            np.stack([j, j + 1, j], axis=1)[over],
        ]
    )
    cols = np.concatenate(
        [
            np.stack([i, i, i + 1], axis=1)[down],
            np.stack([i, i + 1, i + 1], axis=1)[over],
        ]
    )
    nrm = normal[rows.ravel(), cols.ravel()]
    uv = np.column_stack([cols.ravel() / n, 1.0 - rows.ravel() / m])
    # A corner on a pole sits in the middle of its triangle's meridians.
    pole = (rows.ravel() == 0) | (rows.ravel() == m)
    quad = np.repeat(np.concatenate([i[down], i[over]]), 3)
    uv[pole, 0] = (quad[pole] + 0.5) / n
    return _pack(nrm * 0.5, nrm, uv)


@cache
def cylinder_vertices(detail: int) -> np.ndarray:
    """Returns the cylinder of diameter 1 and height 1 along y, with ``detail`` sides and two caps.

    That is ``4 * detail`` triangles. The side's uv runs 0 to 1 around and from the bottom
    (v = 0) to the top; each cap maps its disc into the unit square.
    """
    n = detail
    phi = 2.0 * np.pi * np.arange(n + 1) / n  # counterclockwise seen from +y
    cx, cz = np.cos(phi), -np.sin(phi)
    positions, normals, uvs = [], [], []

    def add(p, q, uv):
        positions.append(p)
        normals.append(q)
        uvs.append(uv)

    up, down = (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)
    for a in range(n):
        b = a + 1
        outward_a, outward_b = (cx[a], 0.0, cz[a]), (cx[b], 0.0, cz[b])
        top_a, top_b = (0.5 * cx[a], 0.5, 0.5 * cz[a]), (0.5 * cx[b], 0.5, 0.5 * cz[b])
        bottom_a, bottom_b = (top_a[0], -0.5, top_a[2]), (top_b[0], -0.5, top_b[2])
        ua, ub = a / n, b / n
        # A B / D C seen from outside, as the sphere's quads
        for p, q, uv in (
            (top_a, outward_a, (ua, 1)), (bottom_a, outward_a, (ua, 0)),
            (bottom_b, outward_b, (ub, 0)), (top_a, outward_a, (ua, 1)),
            (bottom_b, outward_b, (ub, 0)), (top_b, outward_b, (ub, 1)),
        ):  # fmt: skip
            add(p, q, uv)
        # the caps: a fan about the middle, counterclockwise seen from outside
        for y, q, order in ((0.5, up, (a, b)), (-0.5, down, (b, a))):
            add((0.0, y, 0.0), q, (0.5, 0.5))
            for t in order:
                x, z = 0.5 * cx[t], 0.5 * cz[t]
                add((x, y, z), q, (x + 0.5, 0.5 - z if y > 0 else z + 0.5))
    return _pack(np.array(positions), np.array(normals), np.array(uvs, np.float64))


def sphere_kind(detail: int) -> int:
    """Returns the scene kind of the sphere with ``detail`` segments."""
    return SPHERE | detail << _SHAPE_BITS


def cylinder_kind(detail: int) -> int:
    """Returns the scene kind of the cylinder with ``detail`` sides."""
    return CYLINDER | detail << _SHAPE_BITS


def vertices(kind: int) -> np.ndarray:
    """Returns the vertex array of a scene ``kind`` (``BOX``, ``PLANE``, ``sphere_kind(n)``...)."""
    shape, detail = kind & ((1 << _SHAPE_BITS) - 1), kind >> _SHAPE_BITS
    if shape == BOX:
        return box_vertices()
    if shape == PLANE:
        return plane_vertices()
    if shape == SPHERE:
        return sphere_vertices(detail)
    return cylinder_vertices(detail)
