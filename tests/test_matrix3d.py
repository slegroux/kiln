"""4x4 transforms: look_at, perspective and rotation against numpy references."""

import math

import numpy as np
import pytest

from kiln.graphics import matrix3d as m3


def mat(m):
    """A column-major 16-tuple as a numpy matrix acting on column vectors."""
    return np.array(m, float).reshape(4, 4).T


def apply(m, p):
    return mat(m) @ np.array([*p, 1.0])


def rodrigues(angle, axis):
    """The rotation about ``axis`` by ``angle``, from the cross-product matrix."""
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def test_identity_and_multiply_order():
    rng = np.random.default_rng(0)
    a, b = (tuple(rng.normal(size=16)) for _ in range(2))
    assert np.allclose(mat(m3.multiply(m3.IDENTITY4, a)), mat(a))
    assert np.allclose(mat(m3.multiply(a, b)), mat(a) @ mat(b))


def test_translate_scale_post_multiply():
    m = m3.then_translate(m3.IDENTITY4, 1, 2, 3)
    m = m3.then_scale(m, 2, 3, 4)
    # scale first, then the translation: (1, 1, 1) -> (2, 3, 4) -> (3, 5, 7)
    assert np.allclose(apply(m, (1, 1, 1))[:3], (3, 5, 7))
    # translating after scaling moves in the scaled axes
    m = m3.then_translate(m, 1, 0, 0)
    assert np.allclose(apply(m, (0, 0, 0))[:3], (3, 2, 3))


def test_rotate_z_turns_x_to_y():
    m = m3.then_rotate(m3.IDENTITY4, math.pi / 2)
    assert np.allclose(apply(m, (1, 0, 0))[:3], (0, 1, 0), atol=1e-12)


@pytest.mark.parametrize("axis", [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 2, 3), (-2, 0.5, 1)])
def test_rotate_matches_rodrigues(axis):
    angle = 0.7
    m = m3.then_rotate(m3.IDENTITY4, angle, axis)
    expected = np.eye(4)
    expected[:3, :3] = rodrigues(angle, axis)
    assert np.allclose(mat(m), expected)


def test_rotate_axis_has_length():
    with pytest.raises(ValueError, match="rotation axis"):
        m3.then_rotate(m3.IDENTITY4, 1.0, (0, 0, 0))


def test_look_at_puts_the_eye_at_the_origin_and_the_target_down_minus_z():
    eye, target, up = (30.0, -20.0, 500.0), (10.0, 5.0, 0.0), (0.0, 1.0, 0.0)
    view = m3.look_at(eye, target, up)
    assert np.allclose(apply(view, eye)[:3], 0, atol=1e-9)
    t = apply(view, target)
    assert np.allclose(t[:2], 0, atol=1e-9)
    assert t[2] == pytest.approx(-np.linalg.norm(np.subtract(target, eye)))
    # a rigid motion: lengths and handedness are kept
    r = mat(view)[:3, :3]
    assert np.allclose(r @ r.T, np.eye(3))
    assert np.linalg.det(r) == pytest.approx(1.0)


def test_look_at_keeps_up_up_on_screen():
    view = m3.look_at((0, 0, 600), (0, 0, 0), (0, 1, 0))
    translation = np.eye(4)
    translation[2, 3] = -600  # a camera on the z axis only moves the world back
    assert np.allclose(mat(view), translation)
    # from +x looking back at the origin, +y stays up and world -z is on the right
    side = m3.look_at((600, 0, 0), (0, 0, 0), (0, 1, 0))
    assert apply(side, (0, 1, 0))[1] == pytest.approx(1.0)
    assert apply(side, (0, 0, -1))[0] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("eye", "up"), [((0, 0, 0), (0, 1, 0)), ((0, 5, 0), (0, 1, 0)), ((0, 0, 5), (0, 0, 0))]
)
def test_look_at_rejects_a_degenerate_view(eye, up):
    with pytest.raises(ValueError, match="no length"):
        m3.look_at(eye, (0, 0, 0), up)


def test_perspective_matches_the_frustum_formula():
    fov, aspect, near, far = math.radians(50), 1.6, 2.0, 900.0
    p = mat(m3.perspective(fov, aspect, near, far))
    top = near * math.tan(fov / 2)
    right = top * aspect
    frustum = np.array(  # glFrustum(-right, right, -top, top, near, far)
        [
            [near / right, 0, 0, 0],
            [0, near / top, 0, 0],
            [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
            [0, 0, -1, 0],
        ]
    )
    assert np.allclose(p, frustum)


def test_perspective_maps_the_frustum_edges_to_the_clip_cube():
    fov, aspect, near, far = math.radians(60), 2.0, 1.0, 1000.0
    p = m3.perspective(fov, aspect, near, far)
    for z, ndc_z in ((-near, -1.0), (-far, 1.0)):
        half_h = -z * math.tan(fov / 2)
        for x, y in ((half_h * aspect, half_h), (-half_h * aspect, -half_h)):
            clip = apply(p, (x, y, z))
            ndc = clip[:3] / clip[3]
            assert np.allclose(ndc, (math.copysign(1, x), math.copysign(1, y), ndc_z))


def test_composed_transforms_match_numpy_on_random_chains():
    rng = np.random.default_rng(3)
    for _ in range(1000):
        m = m3.IDENTITY4
        expected = np.eye(4)
        for _ in range(int(rng.integers(1, 7))):
            op = int(rng.integers(3))
            if op == 0:
                t = rng.uniform(-100, 100, 3)
                m = m3.then_translate(m, *map(float, t))
                step = np.eye(4)
                step[:3, 3] = t
            elif op == 1:
                angle, axis = rng.uniform(-math.pi, math.pi), rng.normal(size=3)
                m = m3.then_rotate(m, float(angle), tuple(map(float, axis)))
                step = np.eye(4)
                step[:3, :3] = rodrigues(angle, axis)
            else:
                s = rng.uniform(-3, 3, 3)
                m = m3.then_scale(m, *map(float, s))
                step = np.diag([*s, 1.0])
            expected = expected @ step
        np.testing.assert_allclose(mat(m), expected, atol=1e-9)
