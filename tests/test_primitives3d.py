"""The 3D primitives' geometry: unit normals pointing outward, uv ranges, triangle counts."""

import numpy as np
import pytest

import kiln
from kiln.graphics import primitives3d as p

DETAILS = (3, 4, 5, 24, 25)


def shapes():
    """(name, vertices, closed) for every primitive; closed shapes enclose the origin."""
    yield "box", p.box_vertices(), True
    yield "plane", p.plane_vertices(), False
    for detail in DETAILS:
        yield f"sphere({detail})", p.sphere_vertices(detail), True
        yield f"cylinder({detail})", p.cylinder_vertices(detail), True


def triangles(vertices):
    """The (n, 3, 8) triangles of a vertex array, as float64."""
    return vertices.astype(np.float64).reshape(-1, 3, 8)


@pytest.mark.parametrize(("name", "vertices", "closed"), list(shapes()))
def test_normals_are_unit_length_and_point_outward(name, vertices, closed):
    tris = triangles(vertices)
    normals = tris[:, :, 3:6]
    assert np.abs(np.linalg.norm(normals, axis=2) - 1).max() < 1e-6
    corners = tris[:, :, :3]
    face = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert np.linalg.norm(face, axis=1).min() > 1e-6  # no degenerate triangle
    # counter-clockwise triangles face the way their vertex normals point
    assert (np.einsum("ij,ij->i", face, normals.mean(axis=1)) > 0).all(), name
    if closed:  # and away from the middle of the convex shape
        assert (np.einsum("ij,ij->i", face, corners.mean(axis=1)) > 0).all(), name
        assert (np.einsum("ijk,ijk->ij", normals, corners) > -1e-9).all(), name


def test_the_planes_normals_are_plus_z_and_the_spheres_are_their_positions():
    assert (p.plane_vertices()[:, 3:6] == (0, 0, 1)).all()
    sphere = p.sphere_vertices(24).astype(np.float64)
    assert np.allclose(sphere[:, :3], sphere[:, 3:6] * 0.5, atol=1e-6)
    cylinder = p.cylinder_vertices(24).astype(np.float64)
    side = np.abs(cylinder[:, 4]) < 1e-9  # no y component: the side
    assert side.sum() == 24 * 6
    assert np.allclose(
        cylinder[side, :3][:, [0, 2]], cylinder[side, 3:6][:, [0, 2]] * 0.5, atol=1e-6
    )
    caps = ~side
    assert set(np.unique(cylinder[caps, 4])) == {-1.0, 1.0}
    assert np.allclose(np.abs(cylinder[caps, 1]), 0.5)


@pytest.mark.parametrize(("name", "vertices", "closed"), list(shapes()))
def test_uvs_are_within_0_to_1_and_positions_fit_the_unit_box(name, vertices, closed):
    uv = vertices[:, 6:8]
    assert uv.min() >= 0.0 and uv.max() <= 1.0, name
    assert np.abs(vertices[:, :3]).max() <= 0.5 + 1e-6, name
    if closed:
        assert uv[:, 0].max() > 0.9 and uv[:, 1].max() > 0.9 and uv.min() == 0.0


@pytest.mark.parametrize("detail", DETAILS)
def test_triangle_counts_follow_the_formula(detail):
    rings = max(detail // 2, 2)
    assert len(p.sphere_vertices(detail)) == 3 * 2 * detail * (rings - 1)
    assert len(p.cylinder_vertices(detail)) == 3 * 4 * detail
    assert len(p.box_vertices()) == 3 * 12
    assert len(p.plane_vertices()) == 3 * 2


def test_the_default_sphere_has_24_segments_and_12_rings():
    assert len(p.vertices(p.sphere_kind(24))) == 3 * 2 * 24 * 11


def test_kinds_pick_their_shape_and_detail_and_the_arrays_are_cached_and_read_only():
    assert p.vertices(p.BOX) is p.box_vertices()
    assert p.vertices(p.PLANE) is p.plane_vertices()
    assert p.vertices(p.sphere_kind(8)) is p.sphere_vertices(8)
    assert p.vertices(p.cylinder_kind(8)) is p.cylinder_vertices(8)
    assert p.sphere_kind(8) != p.cylinder_kind(8) != p.sphere_kind(9)
    assert p.sphere_vertices(8) is not p.sphere_vertices(9)
    for vertices in (p.box_vertices(), p.plane_vertices(), p.sphere_vertices(8)):
        assert not vertices.flags.writeable


@pytest.mark.parametrize("detail", [2, 0, -3, 257])
def test_a_detail_outside_3_to_256_raises(detail):
    for draw in (lambda: kiln.sphere(10, detail), lambda: kiln.cylinder(10, 20, detail)):
        with pytest.raises(ValueError, match="detail"):
            draw()


@pytest.mark.parametrize("detail", [24.5, float("nan"), float("inf"), "24", None])
def test_a_detail_that_is_not_a_whole_number_raises_the_same_error(detail):
    # kiln.sphere's type hint turns these away when type checking is on (the tests run with it);
    # without it the value reaches the check, which must still name the detail
    with pytest.raises(ValueError, match="detail"):
        kiln.graphics._detail(detail)
    assert kiln.graphics._detail(24.0) == 24
