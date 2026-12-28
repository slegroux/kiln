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
from kiln.testing import MouseMove, MousePress, MouseRelease, MouseScroll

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


def test_a_later_block_draws_over_an_earlier_one_with_the_same_camera():
    camera = kiln.Camera()

    def draw():
        with camera:
            place(cube(z=100), RED)  # nearer, in the first block
        with camera:
            place(cube(z=-100), BLUE)  # farther, in the second: a layer over the first

    assert tuple(render(draw)[H // 2, W // 2, :3]) == (0, 0, 255)


def test_a_2d_draw_between_two_blocks_changes_nothing_at_the_boxes():
    camera = kiln.Camera()

    def draw(between):
        def inner():
            with camera:
                place(cube(z=100), RED)
            if between:
                kiln.fill(0, 255, 0)
                kiln.rect(0, 0, 5, 5)  # in a corner, away from the boxes
            with camera:
                place(cube(z=-100), BLUE)

        return inner

    plain, split = render(draw(False)), render(draw(True))
    assert tuple(split[H // 2, W // 2, :3]) == (0, 0, 255)
    assert np.array_equal(plain[20:], split[20:])  # the same picture below the 2D rect


def test_a_later_block_fully_covers_a_nearer_shape_of_an_earlier_one_edges_included():
    camera = kiln.Camera()

    def draw():
        with camera:
            place(cube(z=100, size=100), RED)
        with camera:
            place(cube(z=-300, size=600), BLUE)  # wider on screen than the red box

    def red_only():
        with camera:
            place(cube(z=100, size=100), RED)

    pixels = render(draw)
    left, right, top, bottom = red_box_extent(render(red_only))
    inside = pixels[top - 2 : bottom + 3, left - 2 : right + 3, :3]
    assert np.all(inside[..., 0] == 0)  # not a trace of red, at the red box's edges either
    assert np.all(inside[..., 2] == 255)


def test_a_later_blocks_edge_blends_over_the_earlier_block_by_its_coverage():
    camera = kiln.Camera()

    def draw():
        with camera:
            place(cube(z=100, size=300), RED)  # fills the middle of the view
        with camera:
            place(cube(z=-100, size=60), BLUE)  # far behind, yet over it, with edges inside red

    pixels = render(draw)[..., :3].astype(int)
    col, row = project((0, 0, -70))
    window = pixels[int(row) - 25 : int(row) + 25, int(col) - 25 : int(col) + 25]
    # over premultiplied: result = coverage * blue + (1 - coverage) * red, so r + b stays 255
    assert np.abs(window[..., 0] + window[..., 2] - 255).max() <= 2
    assert window[..., 1].max() == 0
    assert ((window[..., 0] > 20) & (window[..., 2] > 20)).any()  # anti-aliased edge pixels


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


@pytest.mark.parametrize("call", [lambda: kiln.background(0, 255, 0), lambda: kiln.clear(0)])
def test_background_and_clear_inside_a_camera_say_to_draw_them_around_it(call):
    def draw():
        with kiln.Camera():
            kiln.box(100)
            call()

    with pytest.raises(RuntimeError, match="draw before or after `with camera:`, not inside it"):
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


def _two_blocks(mode, between):
    def draw():
        kiln.blend(mode)
        camera = kiln.Camera()
        with camera:
            place(cube(size=300), RED)
        if between:
            kiln.fill(0, 0, 0, 0)
            kiln.rect(0, 0, 1, 1)  # transparent 2D: it only splits the two blocks
        with camera:
            place(cube(size=300), BLUE)

    return draw


@pytest.mark.parametrize("mode", [kiln.Blend.ADD, kiln.Blend.SCREEN])
def test_each_block_is_a_layer_under_a_non_alpha_blend_whatever_sits_between_them(mode):
    together = render(_two_blocks(mode, between=False))
    split = render(_two_blocks(mode, between=True))
    assert np.array_equal(together, split)
    assert tuple(split[H // 2, W // 2, :3]) == (255, 0, 255)  # red and blue, each added once


def test_back_to_back_blocks_under_alpha_still_merge_into_one_pass():
    together = _draw_calls(_two_blocks(kiln.Blend.ALPHA, between=False))
    split = _draw_calls(_two_blocks(kiln.Blend.ALPHA, between=True))
    assert together < split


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


_RAW_VERTEX = """
uniform mat4 view_projection;
in vec4 position;
void main() { gl_Position = view_projection * position; }
"""


def _raw_value_in_a_camera(pixel_format):
    """The centre pixel after a raw shader writes (7.25, -3.5, 0.1234) through a camera block."""
    seen = []

    def draw():
        fbo = kiln.Fbo(32, 32, pixel_format)
        camera = kiln.Camera(position=(0, 0, 100))
        square = [[-90, -90, 0], [90, -90, 0], [90, 90, 0], [-90, 90, 0]]
        quad = kiln.Vbo(vertices=square, indices=[0, 1, 2, 0, 2, 3])
        shader = kiln.Shader(
            vertex=_RAW_VERTEX,
            fragment="out vec4 o; void main() { o = vec4(7.25, -3.5, 0.1234, 1.0); }",
        )
        shader["view_projection"] = camera.view_projection(1.0)
        with fbo, camera, shader:
            quad.draw()
        seen.append(fbo.read()[16, 16])

    render(draw)
    return seen[0]


@pytest.mark.parametrize("pixel_format", ["rgba16f", "rgba32f"])
def test_a_scene_in_a_float_fbo_keeps_values_outside_0_to_1_and_between_8_bit_steps(pixel_format):
    value = _raw_value_in_a_camera(pixel_format)
    assert value == pytest.approx([7.25, -3.5, 0.1234, 1.0], abs=1e-4)  # 16-bit steps near 0.12


def test_a_scene_in_an_8_bit_fbo_clamps_to_0_to_1():
    assert list(_raw_value_in_a_camera("rgba8")) == [255, 0, 31, 255]


def test_only_a_float_fbo_gets_16_bit_scene_images():
    def draw():
        for pixel_format in ("rgba8", "rgba16f"):
            with kiln.Fbo(32, 32, pixel_format), kiln.Camera():
                kiln.box(20)
        with kiln.Camera():
            kiln.box(20)

    _, app = render_app(draw)
    formats = [images.colour.format for images in app.renderer._scene_images.values()]
    assert sorted(formats) == ["rgba16float", "rgba8unorm", "rgba8unorm"]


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


def test_a_fully_transparent_texel_does_not_hide_what_is_drawn_behind_it_later():
    def draw():
        clear = kiln.Texture()
        clear.upload(np.zeros((4, 4, 4), np.uint8))
        with kiln.Camera():
            with clear:
                kiln.translate(0, 0, 100)
                kiln.plane(300)
            place(cube(z=-100), BLUE)

    assert tuple(render(draw, bg=(50, 50, 50))[H // 2, W // 2, :3]) == (0, 0, 255)


def test_releasing_a_texture_inside_a_camera_keeps_the_draws_made_with_it():
    def draw():
        red = kiln.Texture()
        red.upload(np.full((8, 8, 4), (255, 0, 0, 255), np.uint8))
        with kiln.Camera():
            with red:
                kiln.plane(300)
            red.release()
            blue = kiln.Texture()  # the pool hands it the slot red had
            blue.upload(np.full((8, 8, 4), (0, 0, 255, 255), np.uint8))

    assert tuple(render(draw)[H // 2, W // 2, :3]) == (255, 0, 0)


@pytest.mark.parametrize("near_first", [True, False])
def test_a_flush_inside_a_camera_keeps_the_depths_of_the_draws_before_it(near_first):
    def draw():
        with kiln.Camera():
            if near_first:
                place(cube(z=100), RED)
                _state.renderer.flush()
                place(cube(z=-100), BLUE)
            else:
                place(cube(z=-100), BLUE)
                _state.renderer.flush()
                place(cube(z=100), RED)

    assert tuple(render(draw)[H // 2, W // 2, :3]) == (255, 0, 0)


# --- bulk 3D: boxes, spheres and 3D lines ------------------------------------------------


def _draw_calls(draw) -> int:
    return render_app(draw)[1].renderer.draw_calls


def test_bulk_ten_thousand_spheres_issue_one_draw_call():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-150, 150, (10_000, 3))
    radii = rng.uniform(1, 3, 10_000)

    def one():
        with kiln.Camera():
            kiln.sphere(2, 8)

    def many():
        kiln.fill(255, 120, 0)
        with kiln.Camera():
            kiln.spheres(xyz, radii, detail=8)

    pixels, app = render_app(many)
    assert app.renderer.draw_calls == _draw_calls(one)  # the instanced draw and the composite
    assert pixels[..., 0].max() > 200  # and they are on screen


def _scatter(n, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(-90, 90, (n, 3)), rng.integers(0, 256, (n, 3))


def test_bulk_spheres_match_the_same_number_of_single_calls():
    n = 50
    xyz, colors = _scatter(n, 1)
    radii = np.random.default_rng(2).uniform(5, 18, n)

    def scene(bulk):
        def draw():
            kiln.light(0, -1, -1)  # lit: the normals and the model matrix must agree too
            with kiln.Camera():
                kiln.rotate(0.3, axis=(1, 1, 0))
                if bulk:
                    kiln.spheres(xyz, radii, colors)
                else:
                    for p, r, c in zip(xyz, radii, colors, strict=True):
                        with kiln.transform():
                            kiln.translate(*p)
                            kiln.fill(*c)
                            kiln.sphere(r)

        return _render(draw)  # not unlit: this test wants the light

    assert np.abs(scene(True).astype(int) - scene(False).astype(int)).max() <= 1


def test_bulk_boxes_match_the_same_number_of_single_calls_with_sizes_and_colours():
    n = 50
    xyz, colors = _scatter(n, 3)
    sizes = np.random.default_rng(4).uniform(5, 30, (n, 3))
    sizes[::7, 0] *= -1  # a negative side mirrors the box: the bulk form must cull the same side

    def scene(bulk):
        def draw():
            with kiln.Camera():
                kiln.rotate(0.5, axis=(0, 1, 0))
                kiln.translate(5, -4, 10)
                if bulk:
                    kiln.boxes(xyz, sizes, colors)
                else:
                    for p, s, c in zip(xyz, sizes, colors, strict=True):
                        with kiln.transform():
                            kiln.translate(*p)
                            kiln.fill(*c)
                            kiln.box(*s)

        return render(draw)

    bulk = scene(True)
    assert bulk.max() > 100
    assert np.abs(bulk.astype(int) - scene(False).astype(int)).max() <= 1


def test_bulk_forms_default_to_the_fill_and_take_one_colour_a_size_or_a_radius_for_all():
    def draw():
        kiln.fill(0, 255, 0)
        with kiln.Camera():
            kiln.boxes([[-40, 0, 0], [40, 0, 0]], 30)  # one side for every box, the fill
            kiln.spheres([[0, 40, 0]], [12], (255, 0, 0))  # one colour, an (n,) radius

    pixels = render(draw)
    x, y = project((-40, 0, 15))
    assert tuple(pixels[int(y), int(x), :3]) == (0, 255, 0)
    x, y = project((0, 40, 12))
    assert tuple(pixels[int(y), int(x), :3]) == (255, 0, 0)


def test_bulk_forms_validate_their_arguments_and_name_the_block():
    def draw():
        with kiln.Camera():
            with pytest.raises(ValueError, match=r"xyz must have shape \(n, 3\)"):
                kiln.boxes(np.zeros((4, 2)), 10)
            with pytest.raises(ValueError, match="ambiguous"):
                kiln.boxes(np.zeros((3, 3)), (1, 2, 3))
            with pytest.raises(ValueError, match="size must be"):
                kiln.boxes(np.zeros((4, 3)), np.ones((5, 3)))
            with pytest.raises(ValueError, match="color must be"):
                kiln.spheres(np.zeros((4, 3)), 5, np.zeros((3, 3)))
            with pytest.raises(ValueError, match="detail"):
                kiln.spheres(np.zeros((4, 3)), 5, detail=2)
        with pytest.raises(RuntimeError, match="with camera"):
            kiln.boxes(np.zeros((1, 3)), 10)
        with pytest.raises(RuntimeError, match="with camera"):
            kiln.spheres(np.zeros((1, 3)), 10)

    render(draw)


def _bright(pixels, threshold=127):
    return pixels[..., 0] > threshold


def test_bulk_3d_line_endpoints_land_where_the_numpy_projection_says():
    def draw():
        kiln.stroke(255, 255, 255, width=4)
        with kiln.Camera():
            kiln.line(-60, 10, 0, 60, 10, 0)

    pixels = render(draw)
    cols = np.nonzero(_bright(pixels).any(axis=0))[0]
    (x0, y0), (x1, _) = project((-60, 10, 0)), project((60, 10, 0))
    assert cols.min() == pytest.approx(x0, abs=1)
    assert cols.max() == pytest.approx(x1 - 1, abs=1)
    rows = np.nonzero(_bright(pixels).any(axis=1))[0]
    assert rows.min() <= y0 <= rows.max() + 1  # centred on the projected row


def test_bulk_3d_diagonal_line_stops_at_its_projected_ends():
    a, b = (-60.0, -30.0, 40.0), (50.0, 35.0, -80.0)

    def draw():
        kiln.stroke(255, 255, 255, width=3)
        with kiln.Camera():
            kiln.line(*a, *b)

    pixels = render(draw)
    pa, pb = np.array(project(a)), np.array(project(b))
    along = (pb - pa) / np.linalg.norm(pb - pa)
    for end, outward in ((pa, -along), (pb, along)):
        inside = end - outward * 3  # 3 px in from the end
        beyond = end + outward * 3  # 3 px past it
        assert pixels[int(inside[1]), int(inside[0]), 0] > 200
        assert pixels[int(beyond[1]), int(beyond[0]), 0] < 60


def test_bulk_3d_line_is_the_same_number_of_pixels_wide_near_and_far():
    def vertical(x, z, scale=1.0):
        with kiln.transform():
            kiln.scale(scale)
            kiln.line(x, -2000, z, x, 2000, z)

    def draw():
        kiln.stroke(255, 255, 255, width=6)
        with kiln.Camera():
            vertical(-40, 300)  # 300 away
            vertical(300, -600)  # 1200 away
            vertical(8, -100, 10.0)  # 10x scaled: the width does not grow either

    pixels = render(draw)
    row = pixels[H // 2, :, 0].astype(float) / 255
    for x in (project((-40, 0, 300))[0], project((300, 0, -600))[0], project((80, 0, -1000))[0]):
        lo = int(x) - 8
        assert row[lo : lo + 16].sum() == pytest.approx(6, abs=1)


def test_bulk_3d_line_width_is_in_points_on_a_high_density_window():
    def draw():
        kiln.stroke(255, 255, 255, width=3)
        with kiln.Camera():
            kiln.line(0, -2000, 0, 0, 2000, 0)

    pixels = render(draw, pixel_ratio=2)
    row = pixels[pixels.shape[0] // 2, :, 0].astype(float) / 255
    assert row.sum() == pytest.approx(6, abs=1)  # 3 points are 6 pixels


def test_bulk_lines_take_a_colour_each_and_hide_behind_nearer_shapes():
    def draw():
        kiln.stroke(255, 255, 255, width=3)
        with kiln.Camera():
            kiln.lines(
                [(-50, 30, 0), (-50, -30, 0), (-50, 0, 0)],
                [(50, 30, 0), (50, -30, 0), (50, 0, 0)],
                [(255, 0, 0), (0, 255, 0), (255, 255, 255)],
            )
            kiln.fill(0, 0, 255)
            kiln.box(30, 30, 30)  # the third line runs through it: hidden where inside

    pixels = render(draw)
    x, y = project((-30, 30, 0))
    assert tuple(pixels[int(y), int(x), :3]) == (255, 0, 0)
    x, y = project((-30, -30, 0))
    assert tuple(pixels[int(y), int(x), :3]) == (0, 255, 0)
    x, y = project((-30, 0, 0))
    assert tuple(pixels[int(y), int(x), :3]) == (255, 255, 255)
    x, y = project((0, 0, 15))
    assert tuple(pixels[int(y), int(x), :3]) == (0, 0, 255)  # the box's front covers it


def test_bulk_lines_issue_one_draw_call_for_n_segments():
    def lines(n):
        def draw():
            kiln.stroke(255, 255, 255, width=2)
            p1 = np.column_stack([np.full(n, -50.0), np.linspace(-40, 40, n), np.zeros(n)])
            with kiln.Camera():
                kiln.lines(p1, p1 + (100.0, 0.0, 0.0))

        return draw

    pixels, app = render_app(lines(1000))
    assert pixels[..., 0].max() == 255
    assert app.renderer.draw_calls == _draw_calls(lines(2))


def test_bulk_3d_line_crossing_the_near_plane_draws_its_visible_part():
    def draw():
        kiln.stroke(255, 255, 255, width=3)
        with kiln.Camera():  # the camera is at z = 600: this ends 600 behind it
            kiln.line(30, 0, 0, 30, 0, 1200)

    pixels = render(draw)
    x0, y0 = project((30, 0, 0))
    bright = _bright(pixels)
    assert bright[int(y0), int(x0) + 1]  # the start, where the segment begins
    cols = np.nonzero(bright.any(axis=0))[0]
    assert cols.min() >= x0 - 2  # nothing is drawn mirrored to the other side
    assert cols.max() > x0 + 10  # it runs toward the edge of the view as it nears the camera


def test_bulk_line_arguments_name_the_block():
    def draw():
        with pytest.raises(RuntimeError, match="with camera"):
            kiln.line(0, 0, 0, 10, 10, 10)
        with pytest.raises(RuntimeError, match="with camera"):
            kiln.lines(np.zeros((2, 3)), np.ones((2, 3)))
        with pytest.raises(ValueError, match=r"shape \(n, 2\)"):
            kiln.lines(np.zeros((2, 4)), np.ones((2, 4)))
        kiln.line(0, 0, 10, 10)  # 2D unchanged
        with kiln.Camera():
            with pytest.raises(ValueError, match="takes 6 numbers"):
                kiln.line(0, 0, 10, 10)
            with pytest.raises(ValueError, match="takes 6 numbers"):
                kiln.line(0, 0, 10, 10, 5)
            with pytest.raises(ValueError, match=r"p1 must have shape \(n, 3\)"):
                kiln.lines(np.zeros((2, 2)), np.ones((2, 2)))
            with pytest.raises(ValueError, match=r"p2 must have shape \(2, 3\)"):
                kiln.lines(np.zeros((2, 3)), np.ones((3, 3)))

    render(draw)


# --- orbit, world_to_screen and Fbo scenes --------------------------------------------------

DRAG = [
    (0, MousePress(kiln.MouseButton.LEFT, 30, 60)),
    (0, MouseMove(130, 60)),
    (0, MouseRelease()),
]


def look_project(point, eye, target=(0.0, 0.0, 0.0), size=(W, H)):
    """The (column, row) of a world point for a camera at ``eye`` looking at ``target``, y up."""
    p, e, t = (np.asarray(v, dtype=float) for v in (point, eye, target))
    f = (t - e) / np.linalg.norm(t - e)
    s = np.cross(f, (0.0, 1.0, 0.0))
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    rel = p - e
    depth = rel @ f
    tan = math.tan(math.radians(FOV) / 2)
    ndc_x = (rel @ s) / (depth * tan * size[0] / size[1])
    ndc_y = (rel @ u) / (depth * tan)
    return ((ndc_x + 1) / 2 * size[0], (1 - ndc_y) / 2 * size[1])


def red_centre(pixels, ratio=1.0):
    """The centroid, in points, of the mostly red pixels (pixel centres at +0.5)."""
    rows, cols = np.nonzero((pixels[..., 0] > 127) & (pixels[..., 2] < 64))
    return ((cols.mean() + 0.5) / ratio, (rows.mean() + 0.5) / ratio)


def orbit_scene(camera, at=(150.0, 0.0, 0.0)):
    """A draw function: a small red sphere at ``at`` seen through ``camera``."""

    def draw():
        kiln.fill(255, 0, 0)
        with camera:
            kiln.translate(*at)
            kiln.sphere(6)

    return draw


def test_orbit_is_off_by_default_and_registers_no_listener():
    camera = kiln.Camera()
    assert camera.orbit is False
    assert _state.mouse_hooks == []
    camera.orbit = True
    assert len(_state.mouse_hooks) == 1
    camera.orbit = False
    assert _state.mouse_hooks == []


def test_orbit_stops_listening_when_the_camera_is_collected():
    camera = kiln.Camera(orbit=True)
    assert len(_state.mouse_hooks) == 1
    del camera
    assert _state.mouse_hooks == []


def test_orbit_drag_turns_the_view_one_radian_per_100_points():
    camera = kiln.Camera(orbit=True)
    pixels = render(orbit_scene(camera), events=DRAG)
    # dragging right turns the camera about y by -0.01 rad per point: 1 rad for 100 points
    expected = (-600 * math.sin(1.0), 0.0, 600 * math.cos(1.0))
    assert camera.position == pytest.approx(expected, abs=1e-6)
    assert camera.target == (0.0, 0.0, 0.0)
    cx, cy = look_project((150, 0, 0), expected)
    x, y = red_centre(pixels)
    assert (x, y) == (pytest.approx(cx, abs=1.5), pytest.approx(cy, abs=1.5))


def test_orbit_vertical_drag_raises_the_camera_by_the_documented_angle():
    camera = kiln.Camera(orbit=True)
    drag = [(0, MousePress(kiln.MouseButton.LEFT, 80, 20)), (0, MouseMove(80, 50))]
    render(orbit_scene(camera), events=drag)
    elevation = 0.3  # 30 points down at 0.01 rad per point
    expected = (0.0, 600 * math.sin(elevation), 600 * math.cos(elevation))
    assert camera.position == pytest.approx(expected, abs=1e-6)


def test_orbit_elevation_stops_one_degree_short_of_the_poles():
    camera = kiln.Camera(position=(0, 100, 600), orbit=True)
    far_down = [(0, MousePress(kiln.MouseButton.LEFT, 10, 10)), (0, MouseMove(10, 5000))]
    render(orbit_scene(camera), events=far_down)
    r = math.sqrt(100**2 + 600**2)
    limit = math.radians(89)
    assert camera.position[1] == pytest.approx(r * math.sin(limit), abs=1e-6)
    assert camera.position[2] == pytest.approx(r * math.cos(limit), abs=1e-6)
    camera.position = (0, 100, 600)
    far_up = [(0, MousePress(kiln.MouseButton.LEFT, 10, 5000)), (0, MouseMove(10, 10))]
    render(orbit_scene(camera), events=far_up)
    assert camera.position[1] == pytest.approx(-r * math.sin(limit), abs=1e-6)


def test_orbit_keeps_the_distance_and_turns_about_the_up_axis():
    camera = kiln.Camera(position=(300, 200, 500), target=(10, 20, 30), up=(0, 0, 1), orbit=True)
    drag = [(0, MousePress(kiln.MouseButton.LEFT, 30, 60)), (0, MouseMove(60, 70))]
    render(orbit_scene(camera, at=(10, 20, 30)), events=drag)
    before = np.array([290.0, 180.0, 470.0])
    after = np.array(camera.position) - (10, 20, 30)
    assert np.linalg.norm(after) == pytest.approx(np.linalg.norm(before))
    # height above the target along up (z) changes only by the elevation: asin(z / r) + 0.1
    r = np.linalg.norm(before)
    assert after[2] == pytest.approx(r * math.sin(math.asin(before[2] / r) + 0.1), abs=1e-6)
    # azimuth about z: atan2(y, x) moves by -0.3
    assert math.atan2(after[1], after[0]) == pytest.approx(math.atan2(180, 290) - 0.3, abs=1e-9)


def test_orbit_scroll_dollies_by_a_factor_of_0_9_a_step():
    camera = kiln.Camera(orbit=True)
    render(orbit_scene(camera), events=[(0, MouseScroll(0, 2))])
    assert camera.position == pytest.approx((0.0, 0.0, 600 * 0.9**2), abs=1e-6)
    render(orbit_scene(camera), events=[(0, MouseScroll(0, -1))])
    assert camera.position == pytest.approx((0.0, 0.0, 600 * 0.9**2 / 0.9), abs=1e-6)


def test_orbit_scroll_stops_at_near_and_far():
    camera = kiln.Camera(near=5.0, far=700.0, orbit=True)
    render(orbit_scene(camera), events=[(0, MouseScroll(0, 500))])
    assert camera.position == pytest.approx((0.0, 0.0, 5.0))
    render(orbit_scene(camera), events=[(0, MouseScroll(0, -500))])
    assert camera.position == pytest.approx((0.0, 0.0, 700.0))


def test_orbit_off_ignores_drag_and_scroll():
    camera = kiln.Camera()
    render(orbit_scene(camera), events=[*DRAG, (0, MouseScroll(0, 3))])
    assert camera.position == (0.0, 0.0, 600.0)


def test_orbit_ignores_a_drag_that_started_on_a_gui_panel():
    camera = kiln.Camera(orbit=True)

    class Panelled(kiln.App):
        def setup(self):
            self.gui = kiln.Gui()  # at (16, 16); its first slider row is x 26..266, y 64..88
            self.gui.slider("amount", 0.5, 0.0, 1.0)

        def draw(self):
            orbit_scene(camera)()

    drag = [(0, MousePress(kiln.MouseButton.LEFT, 100, 76)), (0, MouseMove(200, 76))]
    kiln.testing.render_frames(Panelled(), frames=1, size=(400, 300), events=drag)
    assert camera.position == (0.0, 0.0, 600.0)


def test_world_to_screen_matches_the_drawn_pixel():
    camera = kiln.Camera(position=(200, 150, 450))
    point = (-30.0, 20.0, 10.0)
    seen = {}

    def draw():
        orbit_scene(camera, at=point)()
        seen["screen"] = camera.world_to_screen(*point)

    pixels = render(draw)
    x, y = red_centre(pixels)
    assert seen["screen"] == pytest.approx((x, y), abs=1.0)
    assert seen["screen"] == pytest.approx(look_project(point, camera.position), abs=1e-4)


def test_world_to_screen_is_the_same_in_points_at_pixel_ratio_2():
    camera = kiln.Camera(position=(200, 150, 450))
    point = (-30.0, 20.0, 10.0)
    seen = {}

    def draw():
        orbit_scene(camera, at=point)()
        seen["screen"] = camera.world_to_screen(*point)

    pixels = render(draw, pixel_ratio=2)
    assert pixels.shape[:2] == (2 * H, 2 * W)
    x, y = red_centre(pixels, ratio=2)
    assert seen["screen"] == pytest.approx((x, y), abs=1.0)
    assert seen["screen"] == pytest.approx(look_project(point, camera.position), abs=1e-4)


def test_world_to_screen_is_none_behind_the_camera():
    camera = kiln.Camera()
    seen = {}

    def draw():
        seen["behind"] = camera.world_to_screen(0, 0, 900)
        seen["ahead"] = camera.world_to_screen(0, 0, 0)

    render(draw)
    assert seen["behind"] is None
    assert seen["ahead"] == pytest.approx((W / 2, H / 2))


def test_world_to_screen_in_an_fbo_uses_the_fbos_pixels():
    camera = kiln.Camera(position=(200, 150, 450))
    seen = {}

    def draw():
        fbo = kiln.Fbo(80, 40)
        with fbo:
            seen["screen"] = camera.world_to_screen(10, 20, 0)
        seen["window"] = camera.world_to_screen(10, 20, 0)

    render(draw)
    assert seen["screen"] == pytest.approx(
        look_project((10, 20, 0), camera.position, size=(80, 40)), abs=1e-4
    )
    assert seen["window"] == pytest.approx(look_project((10, 20, 0), camera.position), abs=1e-4)


def test_a_scene_in_an_fbo_drawn_to_the_window_matches_the_scene_drawn_directly():
    camera = kiln.Camera(position=(120, 90, 400))

    def scene():
        kiln.fill(255, 0, 0)
        with camera:
            kiln.rotate(0.6, (0, 1, 0))
            kiln.box(100)

    def direct():
        scene()

    def via_fbo():
        fbo = kiln.Fbo(W, H)
        with fbo:
            scene()
        fbo.draw(0, 0, W, H)

    a = render(direct).astype(int)
    b = render(via_fbo).astype(int)
    assert np.abs(a - b).max() <= 2
    assert (a[..., 0] > 200).sum() > 500  # the box is really there


def test_an_fbo_scene_uses_the_fbos_aspect_ratio():
    camera = kiln.Camera()

    def draw():
        fbo = kiln.Fbo(200, 50)  # four times as wide as high
        with fbo:
            kiln.fill(255, 0, 0)
            with camera:
                kiln.box(100)
        fbo.draw(0, 0)

    pixels = render(draw, size=(200, 50))
    left, right, top, bottom = red_box_extent(pixels)
    aspect = 200 / 50
    t = math.tan(math.radians(FOV) / 2)
    half_w = 50 / (600 - 50) / (t * aspect) * 100  # the front face (z = 50): 50 across in 550
    assert (right - left + 1) == pytest.approx(2 * half_w, abs=2)
    assert (bottom - top + 1) == pytest.approx(2 * 50 / 550 / t * 25, abs=2)


def test_orbit_from_straight_above_comes_down_to_the_elevation_limit():
    camera = kiln.Camera(position=(0, 600, 0), orbit=True)
    drag = [(0, MousePress(kiln.MouseButton.LEFT, 10, 10)), (0, MouseMove(10, 20))]
    render(orbit_scene(camera, at=(0, 0, 0)), events=drag)
    limit = math.radians(89)
    assert np.linalg.norm(camera.position) == pytest.approx(600)
    assert camera.position[1] == pytest.approx(600 * math.sin(limit), abs=1e-6)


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


def test_bulk_3d_line_with_no_alpha_does_not_hide_what_is_drawn_behind_it_later():
    def draw():
        kiln.stroke(255, 255, 255, 0, width=60)
        with kiln.Camera():
            kiln.line(-80, 0, 100, 80, 0, 100)
            place(cube(z=-100), BLUE)

    assert tuple(render(draw)[H // 2, W // 2, :3]) == (0, 0, 255)


# --- Meshes and Vbos draw two-sided in a camera ----------------------------------------------


def quad(indices, normals=True) -> kiln.Mesh:
    mesh = kiln.Mesh()
    mesh.vertices = [(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)]
    if normals:
        mesh.normals = [(0, 0, 1)] * 4
    mesh.indices = indices
    return mesh


CLOCKWISE = [0, 2, 1, 0, 3, 2]  # seen from +z, the triangles go clockwise


def test_a_triangle_listed_clockwise_draws_inside_a_camera():
    mesh = quad(CLOCKWISE)

    def draw():
        kiln.tint(255, 0, 0)
        with kiln.Camera():
            kiln.scale(200)
            mesh.draw()
            kiln.translate(0, 0, -1)
            kiln.tint(0, 0, 255)
            kiln.scale(0.5)
            kiln.Vbo(mesh).draw()  # behind, drawn after: the depth test hides it

    assert tuple(render(draw)[H // 2, W // 2, :3]) == (255, 0, 0)


@pytest.mark.parametrize("mirrored", [False, True])
def test_a_mesh_seen_from_behind_shows_the_numpy_lambert_value_of_the_flipped_normal(mirrored):
    eye = np.array([0.0, 0.0, -600.0])
    to_light = unit((0.4, 0.3, -1.0))
    base = (180, 90, 30)
    mesh = quad([0, 1, 2, 0, 2, 3])  # counterclockwise from +z, normals +z: we see its back

    def draw():
        kiln.light(*(-to_light), ambient=0.15)
        kiln.tint(*base)
        with kiln.Camera(position=tuple(eye)):
            kiln.scale(-200 if mirrored else 200, 200, 200)
            mesh.draw()

    got = _render(draw)[H // 2, W // 2, :3].astype(np.float64)
    want = numpy_lit(base, (0, 0, -1), to_light, eye=eye)  # the normal flipped toward the viewer
    assert np.abs(got - want).max() <= 2
    assert want[0] > numpy_lit(base, (0, 0, 1), to_light, eye=eye)[0] + 20  # not the unflipped one


@pytest.mark.parametrize("from_behind", [False, True])
@pytest.mark.parametrize("mirrored", [False, True])
def test_a_flat_shaded_mesh_is_lit_by_its_normal_facing_the_viewer_mirrored_or_not(
    mirrored, from_behind
):
    mesh = quad([0, 1, 2, 0, 2, 3], normals=False)
    turn = math.radians(25)
    eye = np.array([0.0, 0.0, -600.0 if from_behind else 600.0])
    to_light = unit((0.4, 0.3, -1.0 if from_behind else 1.0))

    def draw():
        kiln.light(*(-to_light), ambient=0.15)
        kiln.tint(180, 90, 30)
        with kiln.Camera(position=tuple(eye)):
            kiln.rotate(turn, (0, 1, 0))
            kiln.scale(-200 if mirrored else 200, 200, 200)
            mesh.draw()

    got = _render(draw)[H // 2, W // 2, :3].astype(np.float64)
    toward_viewer = np.array([math.sin(turn), 0.0, math.cos(turn)]) * (-1 if from_behind else 1)
    want = numpy_lit((180, 90, 30), toward_viewer, to_light, eye=eye)
    assert np.abs(got - want).max() <= 2
    assert want[0] > numpy_lit((180, 90, 30), -toward_viewer, to_light, eye=eye)[0] + 10


@pytest.mark.parametrize("use_mesh", [True, False])
def test_a_textured_vbo_or_mesh_without_uvs_multiplies_by_texel_zero_in_a_camera_as_in_2d(use_mesh):
    mesh = quad([0, 1, 2, 0, 2, 3], normals=False)
    image = np.zeros((4, 4, 4), np.uint8)
    image[...] = (0, 255, 0, 255)  # green everywhere, texel (0, 0) included

    def draw():
        texture = kiln.Texture()
        texture.filter = kiln.TextureFilter.NEAREST
        texture.upload(image)
        kiln.tint(255, 100, 0)
        with texture, kiln.Camera():
            kiln.scale(200)
            (mesh if use_mesh else kiln.Vbo(mesh)).draw()

    # the tint times texel (0, 0), as 2D draws a mesh or Vbo without uvs under a texture
    assert tuple(render(draw)[H // 2, W // 2, :3]) == (0, 100, 0)


MATERIAL = "vec4 shade(Material m) { return vec4(1.0, 0.0, 1.0, 1.0); }"


@pytest.mark.parametrize(
    "shape",
    [
        lambda: kiln.box(50),
        lambda: kiln.boxes(np.zeros((2, 3)), 10),
        lambda: kiln.lines([(0, 0, 0)], [(10, 10, 10)]),
        lambda: kiln.Vbo(quad([0, 1, 2, 0, 2, 3])).draw(),
        lambda: quad([0, 1, 2, 0, 2, 3]).draw(),
    ],
    ids=["box", "boxes", "line", "vbo", "mesh"],
)
def test_a_material_inside_a_camera_raises_instead_of_being_ignored(shape):
    def draw():
        with kiln.Shader(MATERIAL), kiln.Camera():
            shape()

    with pytest.raises(RuntimeError, match="Materials .* don't apply inside `with camera:`"):
        render(draw)


def test_rotate_about_another_axis_outside_a_camera_says_so():
    def draw():
        kiln.rotate(0.5, axis=(1, 0, 1))

    with pytest.raises(RuntimeError, match="axis other than z only inside `with camera:`"):
        render(draw)
