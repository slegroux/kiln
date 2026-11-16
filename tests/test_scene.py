"""``with camera:`` scenes: depth order, projection, MSAA, layering with 2D, costing nothing unused.

Pixel expectations come from a numpy projection written here, never from Kiln's own output.
"""

import math
from functools import partial

import numpy as np
import pytest
from _sketch import DrawSketch, render, render_app

import kiln
from kiln import _state
from kiln.graphics import matrix
from kiln.graphics import matrix3d as m3
from kiln.graphics.primitives3d import BOX
from kiln.graphics.renderer import SCENE, SDF

pytestmark = pytest.mark.gpu

W, H = 160, 120
FOV = 60.0


def unlit(draw):
    """``draw`` after ``kiln.light(None)``: these tests expect the flat fill colours."""

    def wrapped():
        kiln.light(None)
        draw()

    return wrapped


_render = partial(render, size=(W, H), sketch=DrawSketch)
_render_app = partial(render_app, size=(W, H), sketch=DrawSketch)


def render(draw, *args, **kwargs):
    return _render(unlit(draw), *args, **kwargs)


def render_app(draw, *args, **kwargs):
    return _render_app(unlit(draw), *args, **kwargs)


RED = (1.0, 0.0, 0.0, 1.0)
BLUE = (0.0, 0.0, 1.0, 1.0)


def cube(x=0.0, y=0.0, z=0.0, size=100.0, rotation=None):
    """The model matrix of an axis-aligned (or turned) box of ``size`` centred at (x, y, z)."""
    m = m3.then_translate(m3.IDENTITY4, x, y, z)
    if rotation is not None:
        m = m3.then_rotate(m, *rotation)
    return m3.then_scale(m, size, size, size)


def place(model, rgba):
    """Draws a box with an explicit model matrix (what item 3's transforms will build)."""
    _state.renderer.scene_draw(BOX, model, rgba)


def project(point, eye=(0.0, 0.0, 600.0)):
    """The (column, row) of a world point on screen, row 0 at the top, by the pinhole formula."""
    x, y, z = (p - e for p, e in zip(point, eye, strict=True))
    depth = -z  # the camera looks down -z
    t = math.tan(math.radians(FOV) / 2)
    ndc_x = x / (depth * t * W / H)
    ndc_y = y / (depth * t)
    return ((ndc_x + 1) / 2 * W, (1 - ndc_y) / 2 * H)


def red_box_extent(pixels, threshold=127):
    """The (min column, max column, min row, max row) of the pixels that are mostly red."""
    rows, cols = np.nonzero((pixels[..., 0] > threshold) & (pixels[..., 2] < 64))
    return cols.min(), cols.max(), rows.min(), rows.max()


def test_nearer_box_wins_whichever_is_drawn_first():
    def scene(first, second):
        def draw():
            with kiln.Camera():
                place(*first)
                place(*second)

        return render(draw)

    near = (cube(z=100), RED)
    far = (cube(z=-100), BLUE)
    for pixels in (scene(near, far), scene(far, near)):
        assert tuple(pixels[H // 2, W // 2, :3]) == (255, 0, 0)


def test_box_corner_lands_where_the_numpy_projection_says():
    def draw():
        kiln.fill(255, 0, 0)
        with kiln.Camera():
            kiln.box(100)

    pixels = render(draw)
    left, right, top, bottom = red_box_extent(pixels)
    # the front face (z = +50) is the silhouette; a pixel counts when over half covered,
    # so the bounds sit within a pixel of the face's edges
    (x0, y0), (x1, y1) = project((-50, 50, 50)), project((50, -50, 50))
    assert left == pytest.approx(x0, abs=1)
    assert right == pytest.approx(x1 - 1, abs=1)
    assert top == pytest.approx(y0, abs=1)
    assert bottom == pytest.approx(y1 - 1, abs=1)


def test_box_takes_width_height_and_depth():
    def draw():
        kiln.fill(255, 0, 0)
        with kiln.Camera():
            kiln.box(60, 30)

    left, right, top, bottom = red_box_extent(render(draw))
    (x0, y0), (x1, y1) = project((-30, 15, 30)), project((30, -15, 30))  # depth defaults to w
    assert (left, top) == (pytest.approx(x0, abs=1), pytest.approx(y0, abs=1))
    assert (right, bottom) == (pytest.approx(x1 - 1, abs=1), pytest.approx(y1 - 1, abs=1))


def test_2d_drawn_after_the_block_covers_the_box():
    def draw():
        kiln.fill(255, 0, 0)
        with kiln.Camera():
            kiln.box(100)
        kiln.fill(0, 255, 0)
        kiln.rect(W // 2 - 5, H // 2 - 5, 10, 10)

    pixels = render(draw)
    assert tuple(pixels[H // 2, W // 2, :3]) == (0, 255, 0)
    assert tuple(pixels[H // 2, W // 2 - 7, :3]) == (255, 0, 0)  # the box shows around it


def test_edges_hold_intermediate_values_from_multisampling():
    def draw():
        with kiln.Camera():
            place(cube(size=100, rotation=(math.radians(10), (0, 0, 1))), RED)

    red = render(draw)[..., 0].astype(int)
    edge = red[(red > 20) & (red < 235)]
    assert len(edge) >= 20
    assert len(np.unique(edge // 16)) >= 3  # several coverage levels, not a hard 0/255 step


def test_an_empty_block_changes_no_pixel_and_makes_no_images():
    def background():
        kiln.fill(200, 100, 50)
        kiln.rect(10, 10, 80, 60)

    def with_empty_block():
        background()
        with kiln.Camera():
            pass

    plain = render(background)
    pixels, app = render_app(with_empty_block)
    assert np.array_equal(pixels, plain)
    assert not app.renderer._scene_images


def test_the_2d_matrix_is_the_same_before_and_after_a_scene():
    seen = []

    def draw():
        kiln.translate(12, 34)
        kiln.rotate(0.3)
        before = kiln.current_matrix()
        with kiln.Camera():
            kiln.translate(5, 5)  # item 3 will move this to the 3D matrix; the 2D one is restored
            kiln.box(10)
        seen.append((before, kiln.current_matrix()))

    render(draw)
    before, after = seen[0]
    assert np.array_equal(before, after)


def test_a_sketch_without_a_camera_makes_no_scene_images_and_draws_as_before():
    seen = {}

    def draw():
        kiln.fill(255, 0, 0)
        kiln.rect(10, 10, 50, 50)
        r = _state.renderer
        seen["batches"] = [segment[0] for segment in r.segments]
        seen["pipelines"] = len(r.pipelines)

    _, app = render_app(draw)
    assert seen["batches"] == [SDF]
    assert not app.renderer._scene_images
    assert not app.renderer._scene_buffers
    assert app.renderer.draw_calls == 1
    assert {key[0] for key in app.renderer.pipelines.keys()} == {SDF}


def test_adjacent_blocks_share_one_pass_unless_2d_comes_between():
    seen = {}

    def draw():
        r = _state.renderer
        with kiln.Camera():
            kiln.box(20)
        with kiln.Camera():
            kiln.box(20)
        seen["adjacent"] = [(s[0], len(s[6])) for s in r.segments]
        kiln.rect(0, 0, 5, 5)
        with kiln.Camera():
            kiln.box(20)
        seen["split"] = [s[0] for s in r.segments]

    render(draw)
    assert seen["adjacent"] == [(SCENE, 2)]
    assert seen["split"] == [SCENE, SDF, SCENE]


def test_a_later_block_with_another_camera_draws_over_the_depths_of_the_first():
    def draw():
        with kiln.Camera(position=(0, 0, 600)):
            place(cube(size=100), RED)  # very near this camera
        with kiln.Camera(position=(0, 0, 3000)):
            place(cube(size=1000), BLUE)  # a far shape in the second view

    pixels = render(draw)
    assert tuple(pixels[H // 2, W // 2, :3]) == (0, 0, 255)


def test_the_same_camera_in_two_blocks_keeps_depth_across_them():
    camera = kiln.Camera()

    def draw():
        with camera:
            place(cube(z=100), RED)
        with camera:
            place(cube(z=-100), BLUE)

    assert tuple(render(draw)[H // 2, W // 2, :3]) == (255, 0, 0)


def test_alpha_composites_over_the_2d_under_it():
    def draw():
        kiln.fill(0, 0, 255)
        kiln.rect(0, 0, W, H)
        kiln.fill(255, 0, 0, 128)
        with kiln.Camera():
            kiln.box(100)

    r, g, b = (int(c) for c in render(draw)[H // 2, W // 2, :3])
    assert (r, g) == (pytest.approx(128, abs=2), 0)
    assert b == pytest.approx(127, abs=2)


def test_box_outside_a_camera_names_the_block():
    def draw():
        kiln.box(10)

    with pytest.raises(RuntimeError, match="with camera:"):
        render(draw)


def test_a_2d_shape_inside_a_camera_says_to_draw_it_after():
    def draw():
        with kiln.Camera():
            kiln.circle(0, 0, 10)

    with pytest.raises(RuntimeError, match="2D shapes draw after `with camera:`, not inside it"):
        render(draw)


def test_camera_blocks_do_not_nest():
    def draw():
        with kiln.Camera():
            with kiln.Camera():
                pass

    with pytest.raises(RuntimeError, match="can't nest"):
        render(draw)


def test_camera_properties_validate():
    camera = kiln.Camera(position=[1, 2, 3])
    assert camera.position == (1.0, 2.0, 3.0)
    camera.target = (4, 5, 6)
    assert camera.target == (4.0, 5.0, 6.0)
    with pytest.raises(ValueError, match="three"):
        camera.position = (1, 2)
    with pytest.raises(ValueError, match="fov"):
        camera.fov = 200
    with pytest.raises(ValueError, match="near < far"):
        kiln.Camera(near=10, far=5)


def test_resizing_the_window_keeps_one_set_of_scene_images():
    sizes = [(100 + 7 * i, 80 + 5 * i) for i in range(8)]
    live = []

    def draw():
        r = _state.renderer
        w, h = sizes[len(live)]
        r.resize((w, h), (w, h))
        with kiln.Camera():
            kiln.box(20)
        live.append(len(r._scene_images))

    render(draw, frames=len(sizes))
    assert max(live) <= 2


def test_replace_blend_leaves_the_target_where_nothing_3d_was_drawn():
    def draw():
        kiln.fill(0, 255, 0)
        kiln.rect(0, 0, W, H)
        kiln.blend(kiln.Blend.REPLACE)
        kiln.fill(255, 0, 0)
        with kiln.Camera():
            kiln.box(40)

    pixels = render(draw)
    assert tuple(pixels[2, 2]) == (0, 255, 0, 255)
    assert tuple(pixels[H // 2, W // 2]) == (255, 0, 0, 255)


def test_a_translucent_box_blends_over_the_one_behind_it():
    alpha = 128 / 255

    def draw():
        with kiln.Camera():
            place(cube(z=-100, size=200), BLUE)
            place(cube(z=100), (1.0, 0.0, 0.0, alpha))

    pixels = render(draw)
    expected = np.array([255 * alpha, 0, 255 * (1 - alpha)])
    assert np.abs(pixels[H // 2, W // 2, :3] - expected).max() <= 2


def test_add_blend_composites_a_scene_over_the_2d_by_addition():
    def draw():
        kiln.fill(0, 0, 200)
        kiln.rect(0, 0, W, H)
        kiln.blend(kiln.Blend.ADD)
        kiln.fill(255, 0, 100)
        with kiln.Camera():
            kiln.box(40)

    pixels = render(draw)
    assert tuple(pixels[2, 2, :3]) == (0, 0, 200)  # no 3D here: unchanged
    assert tuple(pixels[H // 2, W // 2, :3]) == (255, 0, min(255, 200 + 100))


def test_an_exception_inside_a_block_restores_the_2d_state():
    seen = {}

    def draw():
        kiln.translate(12, 34)
        before = kiln.current_matrix()
        with pytest.raises(ZeroDivisionError):
            with kiln.Camera():
                kiln.translate(5, 5)
                raise ZeroDivisionError
        r = _state.renderer
        seen["restored"] = np.array_equal(before, kiln.current_matrix())
        seen["closed"] = r._scene is None and r.open_batch is None
        kiln.fill(0, 255, 0)
        kiln.rect(0, 0, 10, 10)  # 2D draws work again

    pixels = render(draw)
    assert seen == {"restored": True, "closed": True}
    assert tuple(pixels[34 + 5, 12 + 5, :3]) == (0, 255, 0)


def test_an_fbo_cannot_start_inside_a_camera():
    def draw():
        fbo = kiln.Fbo(32, 32)
        with kiln.Camera():
            with pytest.raises(RuntimeError, match="can't start inside `with camera:`"):
                with fbo:
                    pass

    render(draw)


def test_scene_samples_stay_within_what_the_context_allows():
    def draw():
        with kiln.Camera():
            kiln.box(20)

    _, app = render_app(draw)
    allowed = app.renderer.ctx.info["max_samples"]
    assert 1 <= app.renderer._scene_samples <= min(allowed, 4)
    image = next(iter(app.renderer._scene_images.values())).colour
    assert image.samples == app.renderer._scene_samples


@pytest.mark.parametrize(
    ("kwargs", "named"),
    [
        ({"far": math.inf}, "inf"),
        ({"far": math.nan}, "nan"),
        ({"near": 0}, "near=0"),
        ({"near": -1}, "near=-1"),
        ({"near": 50, "far": 50}, "far=50"),
        ({"fov": 0}, "got 0"),
        ({"fov": 180}, "got 180"),
        ({"fov": math.inf}, "inf"),
    ],
)
def test_camera_rejects_a_degenerate_lens_naming_the_value(kwargs, named):
    with pytest.raises(ValueError, match=named):
        kiln.Camera(**kwargs)


def test_translate_rotate_and_scale_act_in_3d_inside_a_camera():
    def draw():
        kiln.fill(255, 0, 0)
        with kiln.Camera():
            kiln.translate(40, -10, 80)
            kiln.rotate(0.5, axis=(0, 1, 0))
            kiln.scale(1, 1, 1)
            kiln.box(60)

    pixels = render(draw)
    # the numpy chain: translate @ rotate_y @ box corners, then the pinhole projection
    c, s = math.cos(0.5), math.sin(0.5)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    corners = np.array([(x, y, z) for x in (-30, 30) for y in (-30, 30) for z in (-30, 30)])
    world = corners @ rotation.T + (40, -10, 80)
    cols, rows = zip(*(project(p) for p in world), strict=True)
    left, right, top, bottom = red_box_extent(pixels)
    assert left == pytest.approx(min(cols), abs=1)
    assert right == pytest.approx(max(cols) - 1, abs=1)
    assert top == pytest.approx(min(rows), abs=1)
    assert bottom == pytest.approx(max(rows) - 1, abs=1)


def test_scale_takes_z_and_a_lone_x_scales_all_three_axes():
    seen = []

    def draw():
        with kiln.Camera():
            kiln.scale(2)
            seen.append(_state.renderer.matrix3d)
            kiln.scale(1, 3)
            seen.append(_state.renderer.matrix3d)
            kiln.scale(1, 1, 5)
            seen.append(_state.renderer.matrix3d)

    render(draw)
    assert [m[0::5][:3] for m in seen] == [(2, 2, 2), (2, 6, 2), (2, 6, 10)]


def test_a_nested_transform_block_restores_the_3d_matrix_exactly():
    seen = []

    def draw():
        r = _state.renderer
        with kiln.Camera():
            kiln.translate(1, 2, 3)
            outer = r.matrix3d
            with kiln.transform():
                kiln.rotate(0.7, axis=(1, 1, 0))
                inner = r.matrix3d
                with kiln.transform():
                    kiln.scale(2, 3, 4)
                    kiln.translate(0, 0, 9)
                seen.append(r.matrix3d == inner)
            seen.append(r.matrix3d == outer)

    render(draw)
    assert seen == [True, True]


def test_transform_blocks_and_camera_blocks_leave_both_matrices_right_in_either_nesting():
    seen = []

    def draw():
        r = _state.renderer
        kiln.translate(12, 34)
        before2d = r.matrix
        with kiln.transform():  # a transform outside, a camera inside
            kiln.rotate(0.3)
            with kiln.Camera():
                kiln.translate(0, 0, 50)
                kiln.box(10)
        seen.append(r.matrix == before2d)
        with kiln.Camera():  # a camera outside, a transform inside
            kiln.translate(5, 5, 5)
            before3d = r.matrix3d
            with kiln.transform():
                kiln.translate(1, 1, 1)
                kiln.rotate(0.2)
            seen.append(r.matrix3d == before3d)
            seen.append(r.matrix == before2d)
        seen.append(r.matrix == before2d)

    render(draw)
    assert seen == [True, True, True, True]


def test_the_2d_matrix_ignores_3d_transforms_inside_a_scene():
    seen = []

    def draw():
        kiln.translate(12, 34)
        kiln.rotate(0.3)
        before = kiln.current_matrix()
        with kiln.Camera():
            kiln.translate(5, 5, 5)
            kiln.rotate(1.0, axis=(1, 0, 0))
            kiln.scale(2, 2, 2)
            kiln.box(10)
            # inside a camera current_matrix is the 4x4 one: read the 2D matrix directly
            seen.append(matrix.to_array(_state.renderer.matrix))
        seen.append(kiln.current_matrix())
        seen.append(before)

    render(draw)
    assert all(np.array_equal(m, seen[2]) for m in seen)


def test_2d_transforms_outside_a_camera_accept_z_and_a_z_axis():
    seen = []

    def draw():
        kiln.translate(10, 20, 99)
        seen.append(kiln.current_matrix())
        kiln.reset_matrix()
        kiln.scale(2, 3, 4)
        seen.append(kiln.current_matrix())
        kiln.reset_matrix()
        kiln.rotate(0.4, axis=(0, 0, 1))
        seen.append(kiln.current_matrix())
        kiln.reset_matrix()
        kiln.rotate(0.4, axis=(0, 0, -2))
        seen.append(kiln.current_matrix())

    render(draw)
    c, s = math.cos(0.4), math.sin(0.4)
    assert np.allclose(seen[0], [[1, 0, 10], [0, 1, 20], [0, 0, 1]])
    assert np.allclose(seen[1], [[2, 0, 0], [0, 3, 0], [0, 0, 1]])
    assert np.allclose(seen[2], [[c, -s, 0], [s, c, 0], [0, 0, 1]])
    assert np.allclose(seen[3], [[c, s, 0], [-s, c, 0], [0, 0, 1]])


def test_rotating_about_x_or_y_outside_a_camera_names_the_block():
    def draw():
        with pytest.raises(RuntimeError, match="with camera"):
            kiln.rotate(1.0, axis=(1, 0, 0))
        with pytest.raises(ValueError, match="no length"):
            kiln.rotate(1.0, axis=(0, 0, 0))

    render(draw)


@pytest.mark.parametrize("sign", [(-1, 1, 1), (1, -1, 1), (1, 1, -1), (-1, -1, -1)])
def test_a_mirrored_box_draws_like_the_unmirrored_one(sign):
    def draw(*flip):
        def draw():
            kiln.fill(255, 0, 0)
            with kiln.Camera():
                kiln.translate(20, 10, 30)
                kiln.scale(*flip)
                kiln.box(80, 50, 40)

        return render(draw)

    mirrored = draw(*sign)
    plain = draw(1, 1, 1)
    assert plain[..., 0].max() == 255
    assert np.abs(mirrored.astype(int) - plain.astype(int)).max() <= 1


def test_a_mirrored_box_hides_what_is_inside_it():
    # A flat box looks the same from its inside faces, so only an object inside it tells
    # whether the front faces were the ones drawn: a blue box in the middle must stay hidden.
    def draw():
        with kiln.Camera():
            kiln.fill(0, 0, 255)
            kiln.box(20)
            kiln.fill(255, 0, 0)
            kiln.scale(-1, 1, 1)
            kiln.box(160)

    pixels = render(draw)
    assert tuple(pixels[H // 2, W // 2, :3]) == (255, 0, 0)


# --- Meshes, Vbos and raw shaders in a camera ---------------------------------------------

from test_light import lit as numpy_lit  # noqa: E402  (the numpy Lambert and highlight formula)
from test_light import unit  # noqa: E402

TO_LIGHT = unit((0.4, -0.8, -0.6)) * -1.0  # the default light's direction, reversed
# FACES[i]: (normal, u axis, v axis) with u x v = normal, so (-,-), (+,-), (+,+), (-,+) is
# counterclockwise seen from outside.
FACES = [
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
]


def cube_obj() -> str:
    """A unit cube as an .obj: one quad per face, with face normals and uvs."""
    lines = ["vt 0 0", "vt 1 0", "vt 1 1", "vt 0 1"]
    for n, u, v in FACES:
        lines.append("vn {} {} {}".format(*n))
        corners = [
            0.5 * np.array(n) + 0.5 * sx * np.array(u) + 0.5 * sy * np.array(v)
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        lines += ["v {} {} {}".format(*c) for c in corners]
    for i in range(6):
        refs = " ".join(f"{4 * i + k + 1}/{k + 1}/{i + 1}" for k in range(4))
        lines.append(f"f {refs}")
    return "\n".join(lines) + "\n"


def load_mesh(path, text) -> kiln.Mesh:
    path.write_text(text)
    mesh = kiln.Mesh()
    assert mesh.load(path)
    return mesh


def test_an_obj_cube_matches_kiln_box_within_two_levels(tmp_path):
    mesh = load_mesh(tmp_path / "cube.obj", cube_obj())

    def drawn(use_mesh):
        def draw():
            kiln.fill(200, 120, 60)
            kiln.tint(200, 120, 60)
            with kiln.Camera():
                kiln.rotate(0.5, (1, 1, 0))
                if use_mesh:
                    kiln.scale(100)
                    mesh.draw()
                else:
                    kiln.box(100)

        return _render(draw)  # lit, by the default light

    got, want = drawn(True), drawn(False)
    assert want[H // 2, W // 2, :3].tolist() != [0, 0, 0]
    assert np.abs(got.astype(int) - want.astype(int)).max() <= 2


def test_a_ply_quad_with_normals_is_lit_by_the_numpy_formula(tmp_path):
    ply = (
        "ply\nformat ascii 1.0\nelement vertex 4\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
        "-0.5 -0.5 0 0 0 1\n0.5 -0.5 0 0 0 1\n0.5 0.5 0 0 0 1\n-0.5 0.5 0 0 0 1\n"
        "4 0 1 2 3\n"
    )
    mesh = load_mesh(tmp_path / "quad.ply", ply)
    turn = math.radians(25)

    def draw():
        kiln.tint(180, 90, 30)
        with kiln.Camera():
            kiln.rotate(turn, (0, 1, 0))
            kiln.scale(200)
            mesh.draw()

    pixels = _render(draw)
    normal = (math.sin(turn), 0.0, math.cos(turn))
    point = (0.0, 0.0, 0.0)
    want = numpy_lit((180, 90, 30), normal, TO_LIGHT, point)
    assert np.abs(pixels[H // 2, W // 2, :3] - want).max() <= 2


def test_a_mesh_without_normals_is_shaded_flat_by_its_triangles():
    mesh = kiln.Mesh()
    mesh.vertices = [(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)]
    mesh.indices = [0, 1, 2, 0, 2, 3]
    assert not mesh.has_normals()
    turn = math.radians(25)

    def draw():
        kiln.tint(180, 90, 30)
        with kiln.Camera():
            kiln.rotate(turn, (0, 1, 0))
            kiln.scale(200)
            mesh.draw()

    pixels = _render(draw)
    normal = (math.sin(turn), 0.0, math.cos(turn))
    want = numpy_lit((180, 90, 30), normal, TO_LIGHT, (0.0, 0.0, 0.0))
    assert np.abs(pixels[H // 2, W // 2, :3] - want).max() <= 2


def test_vertex_colors_multiply_the_tint_in_3d():
    mesh = kiln.Mesh()
    mesh.vertices = [(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)]
    mesh.indices = [0, 1, 2, 0, 2, 3]
    mesh.colors = [(200, 100, 50, 255)] * 4

    def draw():
        kiln.tint(128, 255, 255)
        with kiln.Camera():
            kiln.scale(200)
            mesh.draw()

    pixels = render(draw)
    assert np.abs(pixels[H // 2, W // 2, :3].astype(int) - (100, 100, 50)).max() <= 1


def test_a_texture_shows_at_the_projected_uv_of_a_mesh():
    mesh = kiln.Mesh()
    mesh.vertices = [(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)]
    mesh.tex_coords = [(0, 1), (1, 1), (1, 0), (0, 0)]  # v = 0 is the top
    mesh.indices = [0, 1, 2, 0, 2, 3]
    image = np.zeros((4, 4, 4), np.uint8)
    for j in range(4):
        for i in range(4):
            image[j, i] = (60 * i + 20, 60 * j + 20, 100, 255)

    def draw():
        texture = kiln.Texture()
        texture.filter = kiln.TextureFilter.NEAREST
        texture.upload(image)
        with texture, kiln.Camera():
            kiln.scale(200)
            mesh.draw()

    pixels = render(draw)
    for i in range(4):
        for j in range(4):
            point = (((i + 0.5) / 4 - 0.5) * 200, (0.5 - (j + 0.5) / 4) * 200, 0.0)
            col, row = project(point)
            got = pixels[int(row), int(col), :3].tolist()
            assert got == [60 * i + 20, 60 * j + 20, 100], (i, j)


def test_a_vbo_draws_lit_and_depth_tested_in_a_camera():
    box_mesh = kiln.Mesh()
    box_mesh.vertices = [(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)]
    box_mesh.normals = [(0, 0, 1)] * 4
    box_mesh.indices = [0, 1, 2, 0, 2, 3]

    def draw():
        vbo = kiln.Vbo(box_mesh)
        kiln.tint(255, 0, 0)
        with kiln.Camera():
            kiln.translate(0, 0, 50)
            kiln.scale(200)
            vbo.draw()
            kiln.tint(0, 0, 255)  # behind it, drawn after: the depth test hides it
            kiln.translate(0, 0, -0.2)
            vbo.draw()

    pixels = _render(draw)
    want = numpy_lit((255, 0, 0), (0, 0, 1), TO_LIGHT, (0.0, 0.0, 50.0))
    assert np.abs(pixels[H // 2, W // 2, :3] - want).max() <= 2


def test_a_mesh_inside_a_camera_does_not_need_the_camera_when_drawn_after_it():
    mesh = kiln.Mesh()
    mesh.vertices = [(0, 0), (40, 0), (0, 40)]

    def draw():
        kiln.fill(255, 0, 0)
        kiln.tint(255, 0, 0)
        with kiln.Camera():
            kiln.scale(100)
            mesh.draw()
        mesh.draw()  # 2D again: the same call outside the block

    pixels = render(draw)
    assert pixels[5, 5, :3].tolist() == [255, 0, 0]


def test_vbo_instances_need_a_raw_shader_even_inside_a_camera():
    def draw():
        vbo = kiln.Vbo(vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        with kiln.Camera():
            vbo.draw(instances=3)

    with pytest.raises(RuntimeError, match="raw shader"):
        render(draw)


QUAD = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]
QUAD_INDICES = [0, 1, 2, 0, 2, 3]
WHITE_FRAG = "out vec4 fragColor;\nvoid main() { fragColor = vec4(1.0); }"
MVP_VERT = """
in vec3 position;
uniform mat4 modelViewProjectionMatrix;
void main() { gl_Position = modelViewProjectionMatrix * vec4(position, 1.0); }
"""
MV_P_VERT = """
in vec3 position;
uniform mat4 projectionMatrix;
uniform mat4 modelViewMatrix;
void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }
"""
OFFSET_VERT = """
in vec3 position;
in vec3 offset;
uniform mat4 modelViewProjectionMatrix;
void main() { gl_Position = modelViewProjectionMatrix * vec4(position + offset, 1.0); }
"""


def projected_extent(model, size):
    """(min col, max col, min row, max row) of the quad corners ``size`` big under ``model``."""
    m = np.array(model, np.float64).reshape(4, 4).T
    cols, rows = [], []
    for x, y, z in QUAD:
        point = (m @ np.array([x * size, y * size, z * size, 1.0]))[:3]
        col, row = project(point)
        cols.append(col)
        rows.append(row)
    return min(cols), max(cols), min(rows), max(rows)


def white_extent(pixels, threshold=127):
    rows, cols = np.nonzero(pixels[..., 0] > threshold)
    return cols.min(), cols.max(), rows.min(), rows.max()


@pytest.mark.parametrize("vertex", [MVP_VERT, MV_P_VERT], ids=["mvp", "mv and projection"])
def test_a_raw_shader_lands_where_the_numpy_projection_says(vertex):
    turn, move = math.radians(30), (20.0, -10.0, -60.0)

    def draw():
        shader = kiln.Shader(vertex=vertex, fragment=WHITE_FRAG)
        vbo = kiln.Vbo(vertices=QUAD, indices=QUAD_INDICES)
        with kiln.Camera(), shader:
            kiln.translate(*move)
            kiln.rotate(turn, (0, 1, 0))
            kiln.scale(40)
            vbo.draw()

    pixels = _render(draw)
    model = m3.then_rotate(m3.then_translate(m3.IDENTITY4, *move), turn, (0, 1, 0))
    want = projected_extent(m3.then_scale(model, 40, 40, 40), 1)  # the quad's corners are +-1
    left, right, top, bottom = white_extent(pixels)
    assert left == pytest.approx(want[0], abs=1)
    assert right == pytest.approx(want[1] - 1, abs=1)
    assert top == pytest.approx(want[2], abs=1)
    assert bottom == pytest.approx(want[3] - 1, abs=1)


def test_a_raw_shader_is_depth_tested_against_the_boxes():
    def draw():
        kiln.fill(255, 0, 0)
        shader = kiln.Shader(vertex=MVP_VERT, fragment=WHITE_FRAG)
        vbo = kiln.Vbo(vertices=QUAD, indices=QUAD_INDICES)
        with kiln.Camera():
            kiln.box(100)  # its front face is at z = 50
            with shader:
                kiln.translate(0, 0, 10)
                kiln.scale(30)
                vbo.draw()  # behind that face: hidden
                kiln.translate(0, 0, 2)  # 2 * 30 further on: z = 70
                kiln.scale(0.5)
                vbo.draw()  # in front of it: visible

    pixels = render(draw)
    assert pixels[H // 2, W // 2, :3].tolist() == [255, 255, 255]
    col, row = project((29.0, 0.0, 10.0))  # the hidden quad's right edge, over the red face
    assert pixels[int(row), int(col), :3].tolist() == [255, 0, 0]


def test_vbo_instances_draw_each_instance_at_its_projected_position():
    offsets = np.array([(-2.5, 1.5, 0.0), (0.0, 0.0, -3.0), (2.5, -1.0, 2.0)])

    def draw():
        shader = kiln.Shader(vertex=OFFSET_VERT, fragment=WHITE_FRAG)
        vbo = kiln.Vbo(vertices=QUAD, indices=QUAD_INDICES, instance_attributes={"offset": offsets})
        with kiln.Camera(), shader:
            kiln.scale(30)  # the offsets are in the scaled space too
            vbo.draw(instances=3)

    pixels = render(draw)
    for x, y, z in offsets * 30:
        col, row = project((x, y, z))
        assert pixels[int(row), int(col), :3].tolist() == [255, 255, 255], (x, y, z)
    assert pixels[2, 2, :3].tolist() == [0, 0, 0]


def test_raw_shaders_outside_a_camera_still_get_the_2d_matrices():
    def draw():
        shader = kiln.Shader(vertex=MVP_VERT, fragment=WHITE_FRAG)
        vbo = kiln.Vbo(vertices=[(10, 10, 0), (50, 10, 0), (10, 50, 0)])
        with shader:
            vbo.draw()

    pixels = render(draw)
    assert pixels[20, 20, :3].tolist() == [255, 255, 255]


def test_the_matrix_functions_act_on_the_3d_matrix_inside_a_camera():
    seen = {}

    def draw():
        two_d = kiln.current_matrix()
        with kiln.Camera():
            kiln.translate(10, 20, 30)
            seen["moved"] = kiln.current_matrix()
            kiln.reset_matrix()
            seen["reset"] = kiln.current_matrix()
            shift = np.eye(4)
            shift[:3, 3] = (-60, 40, 0)
            kiln.apply_matrix(shift)
            kiln.apply_matrix(shift)
            seen["applied"] = kiln.current_matrix()
            kiln.reset_matrix(shift)
            seen["replaced"] = kiln.current_matrix()
            kiln.fill(255, 0, 0)
            kiln.box(20)
        seen["2d_unchanged"] = np.array_equal(two_d, kiln.current_matrix())
        seen["2d_shape"] = kiln.current_matrix().shape

    pixels = render(draw)
    assert seen["moved"].shape == (4, 4)
    assert np.allclose(seen["moved"][:3, 3], (10, 20, 30))
    assert np.allclose(seen["reset"], np.eye(4))
    assert np.allclose(seen["applied"][:3, 3], (-120, 80, 0))
    assert np.allclose(seen["replaced"][:3, 3], (-60, 40, 0))
    assert seen["2d_unchanged"] and seen["2d_shape"] == (3, 3)
    col, row = project((-60, 40, 10))  # the box's front face centre, where reset_matrix put it
    assert pixels[int(row), int(col), :3].tolist() == [255, 0, 0]


def test_the_matrix_functions_inside_a_camera_refuse_a_2d_matrix():
    def draw():
        with kiln.Camera():
            with pytest.raises(ValueError, match="4x4"):
                kiln.reset_matrix(np.eye(3))
            with pytest.raises(ValueError, match="4x4"):
                kiln.apply_matrix(np.eye(3)[:2])
            bad = np.eye(4)
            bad[3] = (0, 0, 0.5, 1)
            with pytest.raises(ValueError, match="affine"):
                kiln.apply_matrix(bad)
        with pytest.raises(ValueError):
            kiln.apply_matrix(np.eye(4))  # outside a camera it is still the 2D matrix

    render(draw)


def test_points_and_wireframes_draw_in_a_camera_unshaded_without_normals():
    mesh = kiln.Mesh()
    mesh.vertices = [(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0)]

    def points():
        kiln.stroke(width=9)
        kiln.tint(255, 0, 0)
        mesh.mode = kiln.PrimitiveMode.POINTS
        with kiln.Camera():
            kiln.scale(100)
            mesh.draw()

    def wire():
        kiln.tint(0, 255, 0)
        mesh.mode = kiln.PrimitiveMode.TRIANGLES
        with kiln.Camera():
            kiln.scale(100)
            mesh.draw(wireframe=True)

    pixels = _render(points)  # lit by default, but points without normals have no surface
    col, row = project((-50, -50, 0))
    assert pixels[int(row), int(col), :3].tolist() == [255, 0, 0]
    pixels = _render(wire)
    col, row = project((0, -50, 0))  # the middle of the bottom edge
    assert pixels[int(row) - 1 : int(row) + 2, int(col), 1].sum() >= 240  # a hairline, anti-aliased
    assert pixels[H // 2 + 3, W // 2 - 3, :3].tolist() == [0, 0, 0]  # the inside stays empty
