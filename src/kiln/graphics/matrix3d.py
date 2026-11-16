"""3D transforms as sixteen Python floats, with no numpy on the hot path.

A transform is a tuple of 16 floats, a 4x4 matrix in column-major order (the
layout OpenGL reads): element ``m[4 * column + row]``. It acts on column
vectors, ``world = m @ (x, y, z, 1)``, so the translation is ``m[12:15]``.

The space is right-handed with y up: x points right, y up and z toward the
viewer. A positive angle turns counterclockwise looking down the axis
toward the origin, so ``rotate(pi / 2)`` about z maps x to y.

``a @ b`` below means "apply ``b`` first, then ``a``". Every ``then_*`` helper
post-multiplies, as the 2D ones in ``matrix.py`` do: the new operation happens
in the *current* local coordinates.
"""

import math
from collections.abc import Sequence

Matrix4 = tuple[float, ...]

IDENTITY4: Matrix4 = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)  # fmt: skip


def multiply(a: Matrix4, b: Matrix4) -> Matrix4:
    """Returns ``a @ b``: the transform that applies ``b`` first, then ``a``."""
    a0, a1, a2, a3 = a[0:4], a[4:8], a[8:12], a[12:16]
    out: list[float] = []
    for c in (b[0:4], b[4:8], b[8:12], b[12:16]):
        out.extend(a0[r] * c[0] + a1[r] * c[1] + a2[r] * c[2] + a3[r] * c[3] for r in range(4))
    return tuple(out)


def then_translate(m: Matrix4, x: float, y: float, z: float) -> Matrix4:
    """Returns ``m @ translation(x, y, z)``."""
    return (
        *m[:12],
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
        m[3] * x + m[7] * y + m[11] * z + m[15],
    )


def then_scale(m: Matrix4, sx: float, sy: float, sz: float) -> Matrix4:
    """Returns ``m @ scaling(sx, sy, sz)``."""
    return (
        *(v * sx for v in m[0:4]),
        *(v * sy for v in m[4:8]),
        *(v * sz for v in m[8:12]),
        *m[12:16],
    )


def then_rotate(m: Matrix4, angle: float, axis: Sequence[float] = (0.0, 0.0, 1.0)) -> Matrix4:
    """Returns ``m @ rotation(angle, axis)``: ``angle`` radians about ``axis`` through the origin.

    Raises:
        ValueError: ``axis`` has no length.
    """
    x, y, z = _unit(axis, "rotation axis")
    c, s = math.cos(angle), math.sin(angle)
    k = 1.0 - c
    rotation = (
        c + x * x * k, y * x * k + z * s, z * x * k - y * s, 0.0,
        x * y * k - z * s, c + y * y * k, z * y * k + x * s, 0.0,
        x * z * k + y * s, y * z * k - x * s, c + z * z * k, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )  # fmt: skip
    return multiply(m, rotation)


def look_at(eye: Sequence[float], target: Sequence[float], up: Sequence[float]) -> Matrix4:
    """Returns the view matrix of a camera at ``eye`` looking at ``target``, ``up`` pointing up.

    It maps ``eye`` to the origin and the direction to ``target`` to -z.

    Raises:
        ValueError: ``eye`` and ``target`` are the same point, or ``up`` is parallel to
            the line of sight.
    """
    line_of_sight = [t - e for t, e in zip(target, eye, strict=True)]
    f = _unit(line_of_sight, "line of sight (target - position)")
    s = _unit(_cross(f, up), "camera up (parallel to the line of sight)")
    u = _cross(s, f)
    return (
        s[0], u[0], -f[0], 0.0,
        s[1], u[1], -f[1], 0.0,
        s[2], u[2], -f[2], 0.0,
        -_dot(s, eye), -_dot(u, eye), _dot(f, eye), 1.0,
    )  # fmt: skip


def perspective(fov: float, aspect: float, near: float, far: float) -> Matrix4:
    """Returns the perspective projection to OpenGL clip space (depth -1 at ``near``, 1 at ``far``).

    Args:
        fov: The vertical field of view in radians.
        aspect: Width over height.
        near: Distance to the near plane.
        far: Distance to the far plane.
    """
    t = 1.0 / math.tan(fov * 0.5)
    d = near - far
    return (
        t / aspect, 0.0, 0.0, 0.0,
        0.0, t, 0.0, 0.0,
        0.0, 0.0, (far + near) / d, -1.0,
        0.0, 0.0, 2.0 * far * near / d, 0.0,
    )  # fmt: skip


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _unit(v: Sequence[float], what: str) -> tuple[float, float, float]:
    n = math.sqrt(_dot(v, v))
    if n < 1e-12:
        raise ValueError(f"The {what} has no length")
    return (v[0] / n, v[1] / n, v[2] / n)


def from_array(a) -> Matrix4:
    """Converts a 4x4 array-like (column-vector convention) to sixteen column-major floats.

    Raises:
        ValueError: The shape is not 4x4, or the last row is not (0, 0, 0, 1).
    """
    try:
        rows = [tuple(float(v) for v in row) for row in a]
    except TypeError as e:
        raise ValueError(f"Expected a 4x4 matrix, got {a!r}") from e
    if len(rows) != 4 or any(len(r) != 4 for r in rows):
        raise ValueError(f"Inside `with camera:` a matrix is 4x4, got {len(rows)} rows of {a!r}")
    if rows[3] != (0.0, 0.0, 0.0, 1.0):
        raise ValueError(
            f"Kiln transforms are affine: last row must be (0, 0, 0, 1), got {rows[3]}"
        )
    return tuple(rows[row][column] for column in range(4) for row in range(4))


def to_array(m: Matrix4):
    """Returns ``m`` as a 4x4 float64 numpy array (column-vector convention)."""
    import numpy as np

    return np.array(m, dtype=np.float64).reshape(4, 4).T
