"""2D affine transforms as six Python floats, with no numpy on the hot path.

A transform is a tuple ``(m00, m01, m10, m11, tx, ty)``, the top two rows of
the 3x3 matrix

    | m00 m01 tx |
    | m10 m11 ty |
    |  0   0   1 |

acting on column vectors: ``world = (m00 x + m01 y + tx, m10 x + m11 y + ty)``.
This is the layout of the first six floats of every SDF record, so drawing
functions copy the current tuple straight into the record.

``a @ b`` below means "apply ``b`` first, then ``a``". Every ``then_*`` helper
post-multiplies, as oF's ofTranslate/ofRotate/ofScale do: the new operation
happens in the *current* local coordinates.

Rotation follows oF. Positive angles turn clockwise on screen because y points
down: ``rotate(90)`` maps local (1, 0) to (0, 1), one unit below the origin.
"""

import math

Matrix = tuple[float, float, float, float, float, float]

IDENTITY: Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def multiply(a: Matrix, b: Matrix) -> Matrix:
    """Returns ``a @ b``: the transform that applies ``b`` first, then ``a``."""
    a00, a01, a10, a11, atx, aty = a
    b00, b01, b10, b11, btx, bty = b
    return (
        a00 * b00 + a01 * b10,
        a00 * b01 + a01 * b11,
        a10 * b00 + a11 * b10,
        a10 * b01 + a11 * b11,
        a00 * btx + a01 * bty + atx,
        a10 * btx + a11 * bty + aty,
    )


def then_translate(m: Matrix, x: float, y: float) -> Matrix:
    """Returns ``m @ translation(x, y)``."""
    m00, m01, m10, m11, tx, ty = m
    return (m00, m01, m10, m11, m00 * x + m01 * y + tx, m10 * x + m11 * y + ty)


def then_scale(m: Matrix, sx: float, sy: float) -> Matrix:
    """Returns ``m @ scaling(sx, sy)``."""
    m00, m01, m10, m11, tx, ty = m
    return (m00 * sx, m01 * sy, m10 * sx, m11 * sy, tx, ty)


def then_rotate(m: Matrix, radians: float) -> Matrix:
    """Returns ``m @ rotation(radians)``, clockwise on screen for positive angles."""
    c = math.cos(radians)
    s = math.sin(radians)
    m00, m01, m10, m11, tx, ty = m
    return (m00 * c + m01 * s, -m00 * s + m01 * c, m10 * c + m11 * s, -m10 * s + m11 * c, tx, ty)


def invert(m: Matrix) -> Matrix:
    """Returns the inverse transform.

    Raises:
        ValueError: The matrix is singular (zero determinant).
    """
    m00, m01, m10, m11, tx, ty = m
    det = m00 * m11 - m01 * m10
    if det == 0.0:
        raise ValueError(f"Cannot invert a singular matrix {m}")
    i00 = m11 / det
    i01 = -m01 / det
    i10 = -m10 / det
    i11 = m00 / det
    return (i00, i01, i10, i11, -(i00 * tx + i01 * ty), -(i10 * tx + i11 * ty))


def apply(m: Matrix, x: float, y: float) -> tuple[float, float]:
    """Returns the point (x, y) transformed by ``m``."""
    return (m[0] * x + m[1] * y + m[4], m[2] * x + m[3] * y + m[5])


def from_array(a) -> Matrix:
    """Converts a 3x3 or 2x3 array-like (column-vector convention) to six floats.

    Raises:
        ValueError: The shape is not 3x3 or 2x3, or a 3x3's last row is not (0, 0, 1).
    """
    try:
        rows = [tuple(float(v) for v in row) for row in a]
    except TypeError as e:
        raise ValueError(f"Expected a 3x3 or 2x3 matrix, got {a!r}") from e
    if len(rows) not in (2, 3) or any(len(r) != 3 for r in rows):
        raise ValueError(f"Expected a 3x3 or 2x3 matrix, got {len(rows)} rows of {a!r}")
    if len(rows) == 3 and rows[2] != (0.0, 0.0, 1.0):
        raise ValueError(f"Kiln transforms are affine: last row must be (0, 0, 1), got {rows[2]}")
    (m00, m01, tx), (m10, m11, ty) = rows[0], rows[1]
    return (m00, m01, m10, m11, tx, ty)


def to_array(m: Matrix):
    """Returns ``m`` as a 3x3 float64 numpy array (column-vector convention)."""
    import numpy as np

    return np.array([[m[0], m[1], m[4]], [m[2], m[3], m[5]], [0.0, 0.0, 1.0]])
