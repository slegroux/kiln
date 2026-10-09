"""Pure-Python matrix math: compose, rotate direction, invert, conversions."""

import math

import numpy as np
import pytest

from kiln.graphics import matrix as m


def close(a, b):
    return a == pytest.approx(b, abs=1e-9)


def test_identity_apply():
    assert m.apply(m.IDENTITY, 3, 4) == (3, 4)


def test_translate_then_scale_is_local():
    # scale after translate: the offset is not scaled, the shape is.
    mat = m.then_scale(m.then_translate(m.IDENTITY, 10, 20), 2, 2)
    assert m.apply(mat, 1, 1) == (12, 22)
    # translate after scale: the offset is scaled.
    mat = m.then_translate(m.then_scale(m.IDENTITY, 2, 2), 10, 20)
    assert m.apply(mat, 0, 0) == (20, 40)


def test_rotate_90_is_clockwise_on_screen():
    """With y down, local (50, 0) after a +90 degree turn lands below the origin."""
    mat = m.then_rotate(m.IDENTITY, math.pi / 2)
    x, y = m.apply(mat, 50, 0)
    assert close(x, 0) and close(y, 50)
    x, y = m.apply(mat, 0, 50)  # local down turns to the left
    assert close(x, -50) and close(y, 0)


def test_rotate_around_a_point():
    mat = m.then_translate(m.IDENTITY, 100, 100)
    mat = m.then_rotate(mat, math.pi)
    x, y = m.apply(mat, 10, 0)
    assert close(x, 90) and close(y, 100)


def test_multiply_matches_numpy():
    a = m.then_rotate(m.then_translate(m.IDENTITY, 5, -3), 0.7)
    b = m.then_scale(m.then_translate(m.IDENTITY, 2, 9), 1.5, 0.5)
    got = np.array(m.to_array(m.multiply(a, b)))
    assert np.allclose(got, m.to_array(a) @ m.to_array(b))


def test_then_helpers_equal_multiply():
    base = m.then_rotate(m.IDENTITY, 0.3)
    assert np.allclose(m.then_translate(base, 4, 5), m.multiply(base, (1, 0, 0, 1, 4, 5)))
    assert np.allclose(m.then_scale(base, 2, 3), m.multiply(base, (2, 0, 0, 3, 0, 0)))
    c, s = math.cos(0.8), math.sin(0.8)
    assert np.allclose(m.then_rotate(base, 0.8), m.multiply(base, (c, -s, s, c, 0, 0)))


def test_invert_round_trip():
    mat = m.then_scale(m.then_rotate(m.then_translate(m.IDENTITY, 7, -2), 1.1), 2, 3)
    x, y = m.apply(m.invert(mat), *m.apply(mat, 4, 5))
    assert close(x, 4) and close(y, 5)
    assert np.allclose(m.multiply(mat, m.invert(mat)), m.IDENTITY)


def test_invert_singular_raises():
    with pytest.raises(ValueError, match="singular"):
        m.invert((0, 0, 0, 0, 1, 1))


def test_array_round_trip_3x3_and_2x3():
    mat = (2.0, 3.0, 4.0, 5.0, 6.0, 7.0)
    arr = m.to_array(mat)
    assert arr.shape == (3, 3) and list(arr[2]) == [0, 0, 1]
    assert m.from_array(arr) == mat
    assert m.from_array(arr[:2]) == mat
    assert m.from_array([[2, 3, 6], [4, 5, 7]]) == (2.0, 3.0, 4.0, 5.0, 6.0, 7.0)


@pytest.mark.parametrize(
    "bad", [[[1, 0, 0]], np.eye(4), [[1, 0, 0], [0, 1, 0], [1, 0, 1]], 5, [[1, 0], [0, 1]]]
)
def test_from_array_rejects_bad_shapes(bad):
    with pytest.raises(ValueError):
        m.from_array(bad)
