"""Mesh: builders, every primitive mode, colours, textures, draw order and GPU lifetime."""

import contextlib
import time

import numpy as np
import pytest

import kiln
from kiln import _state
from kiln.graphics.renderer import SDF, TMESH
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

QUAD = [(10, 10), (50, 10), (50, 40), (10, 40)]


class Sketch(kiln.App):
    def __init__(self, fn, setup=None):
        self.fn = fn
        self._setup = setup

    def setup(self):
        if self._setup:
            self._setup(self)

    def draw(self):
        kiln.background(0)
        self.fn(self)


def render(fn, setup=None, size=(64, 64), frames=1, **kwargs):
    return render_frames(Sketch(fn, setup), frames=frames, size=size, **kwargs)


# --- Builders (no GL) ----------------------------------------------------------------


def test_builders_and_numpy_setters_agree():
    a = kiln.Mesh()
    for x, y in QUAD:
        a.add_vertex(x, y)
    a.add_color(kiln.Color(255, 0, 0))
    a.add_color((0, 255, 0, 128))
    a.add_color(7)
    for u, v in [(0, 0), (1, 0)]:
        a.add_tex_coord(u, v)
    for i in (0, 1, 2, 0, 2, 3):
        a.add_index(i)
    b = kiln.Mesh(
        vertices=QUAD,
        colors=a.get_colors(),
        tex_coords=[(0, 0), (1, 0)],
        indices=[0, 1, 2, 0, 2, 3],
    )
    assert a.vertex_count == b.vertex_count == 4
    assert a.has_colors() and a.has_tex_coords() and a.has_indices()
    np.testing.assert_array_equal(a.get_vertices(), b.get_vertices())
    np.testing.assert_array_equal(a.get_colors(), b.get_colors())
    np.testing.assert_array_equal(a.get_indices(), b.get_indices())
    assert a.get_colors()[1].tolist() == [0, 255, 0, 128] and a.get_colors()[2].tolist() == [
        7,
        7,
        7,
        255,
    ]
    assert a.get_vertices().shape == (4, 3)
    a.add_vertices([(1, 2, 3)])
    assert a.vertex_count == 5 and a.get_vertices()[4].tolist() == [1, 2, 3]
    a.clear()
    assert a.vertex_count == 0 and not a.has_colors() and not a.has_indices()


def test_primitive_mode_values_are_their_lower_case_names():
    assert [m.value for m in kiln.PrimitiveMode] == [
        "triangles",
        "triangle_strip",
        "triangle_fan",
        "lines",
        "line_strip",
        "line_loop",
        "points",
    ]
    assert kiln.PrimitiveMode.POINTS.name == "POINTS"


def test_non_integer_indices_raise():
    with pytest.raises(TypeError, match="integers"):
        kiln.Mesh(indices=[0.7, 1.9])
    with pytest.raises(TypeError, match="integers"):
        kiln.Mesh().add_indices(np.array([0.5]))
    mesh = kiln.Mesh(indices=[0, 1])
    mesh.add_indices(np.array([2], np.uint8))
    assert mesh.get_indices().ravel().tolist() == [0, 1, 2]


def test_bad_shapes_and_mismatched_attributes_raise():
    with pytest.raises(ValueError, match="vertices"):
        kiln.Mesh(vertices=[1, 2, 3])
    with pytest.raises(ValueError, match="colors"):
        kiln.Mesh().set_colors(np.zeros((2, 2)))

    def draw(app):
        kiln.Mesh(vertices=QUAD, colors=[(1, 1, 1)]).draw()

    with pytest.raises(ValueError, match="1 colors for 4 vertices"):
        render(draw)

    def draw_index(app):
        kiln.Mesh(vertices=QUAD, indices=[0, 1, 9]).draw()

    with pytest.raises(ValueError, match="out of range"):
        render(draw_index)


# --- Triangle modes ------------------------------------------------------------------


def test_an_indexed_quad_equals_draw_rectangle():
    def mesh(app):
        kiln.tint(200, 100, 50)
        kiln.Mesh(vertices=QUAD, indices=[0, 1, 2, 0, 2, 3]).draw()

    def rect(app):
        kiln.fill(200, 100, 50)
        kiln.rect(10, 10, 40, 30)

    a = render(mesh).astype(int)
    b = render(rect).astype(int)
    assert np.abs(a - b).max() <= 1
    assert a[10:40, 10:50].min() > 0


def test_strip_and_fan_cover_their_shapes():
    strip = [(10, 10), (10, 30), (30, 10), (30, 30), (50, 10), (50, 30)]
    fan = [(40, 50), (10, 40), (10, 60), (70, 60), (70, 40)]

    def draw(app):
        kiln.tint(255)
        kiln.Mesh(vertices=strip, mode=kiln.PrimitiveMode.TRIANGLE_STRIP).draw()
        kiln.Mesh(vertices=fan, mode=kiln.PrimitiveMode.TRIANGLE_FAN).draw()

    px = render(draw, size=(80, 70))[..., 0]
    assert px[20, 20] == 255 and px[20, 45] == 255  # strip, both ends
    assert px[55, 40] == 255 and px[50, 15] == 255 and px[50, 65] == 255  # fan around the hub
    assert px[5, 5] == 0 and px[35, 40] == 0


def test_vertex_colors_interpolate_and_multiply_the_tint():
    tri = [(0, 0), (60, 0), (0, 60)]

    def draw(app):
        kiln.Mesh(vertices=tri, colors=[(255, 0, 0), (0, 255, 0), (0, 0, 255)]).draw()

    px = render(draw).astype(int)
    assert px[3, 3, 0] > 200 and px[2, 52, 1] > 200 and px[52, 2, 2] > 200
    centre = px[20, 20, :3]  # near the centroid every channel is about a third
    assert (centre > 60).all() and (centre < 140).all()

    def tinted(app):
        kiln.tint(255, 0, 0)  # keeps only red
        draw(app)

    t = render(tinted).astype(int)
    assert t[3, 3, 0] > 200 and t[2, 52, 1:3].max() < 10 and t[52, 2, 1:3].max() < 10


def test_translucent_tint_fades_a_mesh():
    def draw(app):
        kiln.tint(255, 128)
        kiln.Mesh(vertices=[(0, 0), (64, 0), (0, 64)]).draw()

    assert abs(int(render(draw)[10, 10, 0]) - 128) <= 2


def test_mesh_follows_the_transform():
    def draw(app):
        kiln.translate(32, 0)
        kiln.scale(0.5, 1)
        kiln.Mesh(vertices=[(0, 0), (64, 0), (64, 64), (0, 64)], indices=[0, 1, 2, 0, 2, 3]).draw()

    px = render(draw)[..., 0]
    assert px[30, 40] == 255 and px[30, 20] == 0 and px[30, 62] == 255


def test_mesh_draw_order_with_circles_is_preserved():
    def draw(app):
        kiln.fill(255, 0, 0)
        kiln.circle(32, 32, 20)
        kiln.tint(0, 0, 255)
        kiln.Mesh(
            vertices=[(0, 20), (64, 20), (64, 44), (0, 44)], indices=[0, 1, 2, 0, 2, 3]
        ).draw()
        kiln.fill(0, 255, 0)
        kiln.circle(32, 32, 6)
        r = _state.renderer
        draw.batches = [seg[0] for seg in r.segments]

    px = render(draw)
    assert px[32, 32].tolist()[:3] == [0, 255, 0]
    assert px[32, 20].tolist()[:3] == [0, 0, 255]  # the mesh covers the first circle
    assert px[14, 32].tolist()[:3] == [255, 0, 0]
    assert draw.batches == [SDF, TMESH, SDF]


# --- Textures ------------------------------------------------------------------------


def checker():
    pixels = np.zeros((2, 2, 4), np.uint8)
    pixels[..., 3] = 255
    pixels[0, 0] = (255, 0, 0, 255)
    pixels[0, 1] = (0, 255, 0, 255)
    pixels[1, 0] = (0, 0, 255, 255)
    pixels[1, 1] = (255, 255, 255, 255)
    return pixels


def make_texture(app):
    app.texture = kiln.Texture()
    app.texture.upload(checker())


def textured_quad():
    return kiln.Mesh(
        vertices=[(0, 0), (64, 0), (64, 64), (0, 64)],
        tex_coords=[(0, 0), (1, 0), (1, 1), (0, 1)],
        indices=[0, 1, 2, 0, 2, 3],
    )


def test_a_textured_mesh_samples_the_bound_texture_then_unbind_restores_plain():
    def draw(app):
        kiln.tint(255, 255, 0)
        with app.texture:
            textured_quad().draw()
        kiln.translate(0, 0)
        kiln.Mesh(vertices=[(56, 56), (64, 56), (64, 64)]).draw()  # plain, in the yellow tint

    px = render(draw, make_texture).astype(int)
    # Corners sample the four texels, tinted by the yellow tint (r, g kept, b zeroed).
    assert px[2, 2, 0] > 240 and px[2, 2, 1] < 20  # top-left red
    assert px[2, 61, 1] > 240 and px[2, 61, 0] < 20  # top-right green
    assert px[61, 2, :3].max() < 20  # bottom-left blue is removed by the yellow tint
    assert px[61, 61, 0] > 240 and px[61, 61, 1] > 240  # bottom-right white -> yellow
    assert px[62, 62, :3].tolist() == [255, 255, 0]  # the unbound mesh is plain yellow


def test_with_texture_and_with_image_bind_and_unbind(tmp_path):
    from PIL import Image as PILImage

    path = tmp_path / "t.png"
    PILImage.fromarray(checker(), "RGBA").save(path)

    def draw(app):
        with app.texture:
            assert _state.renderer.bound_texture is app.texture
            textured_quad().draw()
        assert _state.renderer.bound_texture is None
        with app.image:
            assert _state.renderer.bound_texture is app.image.texture
        assert _state.renderer.bound_texture is None

    def setup(app):
        make_texture(app)
        app.image = kiln.Image(path)

    render(draw, setup)


def test_texture_uv_is_normalised_whatever_the_pool_image_size():
    # A 3x2 texture lives in a larger pooled image; uv 1 must still be its last column.
    pixels = np.zeros((2, 3, 4), np.uint8)
    pixels[..., :3] = (10, 20, 30)
    pixels[..., 3] = 255
    pixels[:, 2] = (250, 250, 250, 255)

    def setup(app):
        app.texture = kiln.Texture()
        app.texture.upload(pixels)

    def draw(app):
        with app.texture:
            kiln.Mesh(
                vertices=[(0, 0), (60, 0), (60, 40), (0, 40)],
                tex_coords=[(0, 0), (1, 0), (1, 1), (0, 1)],
                indices=[0, 1, 2, 0, 2, 3],
            ).draw()

    px = render(draw, setup).astype(int)
    assert px[20, 58, 0] > 240  # the far edge is the last column, not the pool's padding
    assert abs(px[20, 2, 0] - 10) <= 2


def test_textured_mesh_matches_image_draw_at_one_to_one(tmp_path):
    rng = np.random.default_rng(3)
    pixels = rng.integers(0, 256, (24, 32, 4), dtype=np.uint8)
    pixels[..., 3] = 255

    def setup(app):
        app.texture = kiln.Texture()
        app.texture.upload(pixels)

    def mesh(app):
        with app.texture:
            kiln.Mesh(
                vertices=[(8, 8), (40, 8), (40, 32), (8, 32)],
                tex_coords=[(0, 0), (1, 0), (1, 1), (0, 1)],
                indices=[0, 1, 2, 0, 2, 3],
            ).draw()

    def image(app):
        app.texture.draw(8, 8)

    a = render(mesh, setup, size=(48, 40)).astype(int)
    b = render(image, setup, size=(48, 40)).astype(int)
    assert np.abs(a - b).max() <= 2


def quadrants():
    """A 4x4 texture: red, green on top; blue, yellow below."""
    pixels = np.zeros((4, 4, 4), np.uint8)
    pixels[..., 3] = 255
    pixels[:2, :2] = (255, 0, 0, 255)
    pixels[:2, 2:] = (0, 255, 0, 255)
    pixels[2:, :2] = (0, 0, 255, 255)
    pixels[2:, 2:] = (255, 255, 0, 255)
    return pixels


def quadrant_texture(app, wrap=None, mipmaps=False):
    app.texture = kiln.Texture()
    app.texture.set_texture_min_mag_filter("nearest")
    if wrap:
        app.texture.set_texture_wrap(wrap)
    if mipmaps:
        app.texture.enable_mipmaps()
        app.texture.set_texture_min_mag_filter("nearest")
    app.texture.upload(quadrants())


def uv_quad(x0, x1, u_max, y0=0, y1=64):
    return kiln.Mesh(
        vertices=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
        tex_coords=[(0, 0), (u_max, 0), (u_max, u_max), (0, u_max)],
        indices=[0, 1, 2, 0, 2, 3],
    )


def sample(px, x, y):
    return tuple(int(v) for v in px[y, x, :3])


RED, GREEN, BLUE, YELLOW = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)


def draw_bound_quad(u_max):
    def draw(app):
        with app.texture:
            uv_quad(0, 64, u_max).draw()

    return draw


def test_repeat_on_a_mesh_tiles_the_texture():
    px = render(draw_bound_quad(2), lambda a: quadrant_texture(a, "repeat"))
    assert [sample(px, x, y) for y in (8, 24, 40, 56) for x in (8, 24, 40, 56)] == [
        RED, GREEN, RED, GREEN,
        BLUE, YELLOW, BLUE, YELLOW,
        RED, GREEN, RED, GREEN,
        BLUE, YELLOW, BLUE, YELLOW,
    ]  # fmt: skip


def test_mirrored_repeat_on_a_mesh_flips_the_second_tile():
    px = render(draw_bound_quad(2), lambda a: quadrant_texture(a, "mirrored_repeat"))
    assert [sample(px, x, y) for y in (8, 24, 40, 56) for x in (8, 24, 40, 56)] == [
        RED, GREEN, GREEN, RED,
        BLUE, YELLOW, YELLOW, BLUE,
        BLUE, YELLOW, YELLOW, BLUE,
        RED, GREEN, GREEN, RED,
    ]  # fmt: skip


def test_a_mipmapped_texture_on_a_mesh_equals_the_plain_one():
    plain = render(draw_bound_quad(1), quadrant_texture).astype(int)
    mipped = render(draw_bound_quad(1), lambda a: quadrant_texture(a, mipmaps=True)).astype(int)
    assert sample(plain, 8, 8) == RED and sample(plain, 56, 56) == YELLOW
    assert np.abs(plain - mipped).max() <= 1


def test_a_pooled_texture_on_a_mesh_does_not_bleed_past_its_edge():
    def setup(app):
        # Leave green in a pooled slot, then reuse it for a smaller red texture.
        big = kiln.Texture()
        big.upload(np.tile(np.array([0, 255, 0, 255], np.uint8), (16, 16, 1)))
        big.release()
        app.texture = kiln.Texture()
        app.texture.upload(np.tile(np.array([255, 0, 0, 255], np.uint8), (5, 5, 1)))

    def draw(app):
        with app.texture:
            kiln.Mesh(
                vertices=[(0, 0), (64, 0), (64, 64), (0, 64)],
                tex_coords=[(-0.5, -0.5), (1.5, -0.5), (1.5, 1.5), (-0.5, 1.5)],
                indices=[0, 1, 2, 0, 2, 3],
            ).draw()

    px = render(draw, setup).astype(int)
    assert px[..., 1].max() == 0 and px[..., 0].min() == 255


def test_a_sampler_change_between_two_mesh_draws_gives_both_halves_right():
    def draw(app):
        with app.texture:
            uv_quad(0, 32, 1).draw()
            app.texture.set_texture_wrap("repeat")
            uv_quad(32, 64, 2).draw()

    px = render(draw, quadrant_texture)
    assert [sample(px, x, y) for y in (8, 56) for x in (8, 24)] == [RED, GREEN, BLUE, YELLOW]
    # Right half (32 wide, 64 tall): two tiles, so a quadrant is 8 px wide and 16 tall.
    assert [sample(px, x, y) for y in (8, 24, 40, 56) for x in (36, 44, 52, 60)] == [
        RED, GREEN, RED, GREEN,
        BLUE, YELLOW, BLUE, YELLOW,
        RED, GREEN, RED, GREEN,
        BLUE, YELLOW, BLUE, YELLOW,
    ]  # fmt: skip


def test_a_binding_does_not_outlive_its_frame():
    seen = []

    def draw(app):
        seen.append(_state.renderer.bound_texture)
        contextlib.ExitStack().enter_context(app.texture)  # entered, never closed

    render(draw, make_texture, frames=3)
    assert seen == [None, None, None]


def test_nested_with_restores_the_outer_binding():
    def draw(app):
        with app.texture:
            with app.other:
                assert _state.renderer.bound_texture is app.other
            assert _state.renderer.bound_texture is app.texture
            with app.texture:
                pass
            assert _state.renderer.bound_texture is app.texture
        assert _state.renderer.bound_texture is None
        with app.image:
            with app.texture:
                assert _state.renderer.bound_texture is app.texture
            assert _state.renderer.bound_texture is app.image.texture
        assert _state.renderer.bound_texture is None

    def setup(app):
        make_texture(app)
        app.other = kiln.Texture()
        app.other.upload(checker())
        app.image = kiln.Image.from_pixels(checker())

    render(draw, setup)


def test_releasing_the_bound_texture_clears_the_binding():
    def draw(app):
        with app.texture:
            app.texture.release()
            assert _state.renderer.bound_texture is None

    render(draw, make_texture)


def test_with_exit_after_shutdown_does_not_mask_the_original_error():
    class BoomError(Exception):
        pass

    holder = {}

    def setup(app):
        make_texture(app)
        holder["texture"] = app.texture

    render(lambda app: None, setup)
    texture = holder["texture"]
    texture._previous_bindings.append(None)
    with pytest.raises(BoomError):
        try:
            raise BoomError
        finally:
            texture.__exit__(BoomError, BoomError(), None)


# --- Lines and points ----------------------------------------------------------------


def test_lines_keep_a_constant_width_under_non_uniform_scale():
    def draw(app):
        kiln.stroke(width=4)
        kiln.scale(3, 1)
        kiln.Mesh(
            vertices=[(2, 10), (20, 10), (2, 30), (2, 50)], mode=kiln.PrimitiveMode.LINES
        ).draw()

    px = render(draw, size=(80, 64))[..., 0]
    # The horizontal line is 4 points tall; the vertical one, drawn under scale(3, 1), is 4 wide.
    assert (px[:, 30] > 200).sum() == 4
    assert (px[30, :] > 200).sum() == 4


def test_line_strip_and_loop_close_or_not():
    pts = [(10, 10), (50, 10), (50, 50), (10, 50)]

    def strip(app):
        kiln.stroke(width=3)
        kiln.Mesh(vertices=pts, mode=kiln.PrimitiveMode.LINE_STRIP).draw()

    def loop(app):
        kiln.stroke(width=3)
        kiln.Mesh(vertices=pts, mode=kiln.PrimitiveMode.LINE_LOOP).draw()

    s = render(strip)[..., 0]
    lo = render(loop)[..., 0]
    assert s[30, 10] < 50 and lo[30, 10] > 200  # the closing edge only exists in the loop
    assert s[10, 30] > 200 and s[30, 50] > 200 and s[50, 30] > 200
    assert s[10, 10] > 200  # mitred corner is filled


def test_points_are_anti_aliased_dots_as_wide_as_the_line_width():
    def draw(app):
        kiln.stroke(width=10)
        kiln.scale(2, 1)  # dots stay round: only their centres move
        kiln.Mesh(vertices=[(16, 32)], mode=kiln.PrimitiveMode.POINTS).draw()

    px = render(draw)[..., 0].astype(int)
    assert px[32, 32] == 255
    assert (px[32] > 200).sum() <= 11 and (px[32] > 200).sum() >= 9
    assert ((px > 0) & (px < 255)).sum() > 8  # soft edge
    assert px[32, 26] < 10 or px[32, 38] < 10


def test_wireframe_strokes_each_edge_once():
    def draw(app):
        kiln.stroke(width=2)
        kiln.fill(255, 255, 255, 128)
        kiln.Mesh(vertices=QUAD, indices=[0, 1, 2, 0, 2, 3]).draw_wireframe()
        draw.records = len(_state.renderer.instances) // 20

    px = render(draw)[..., 0].astype(int)
    assert draw.records == 5  # 4 sides + the shared diagonal, once
    assert px[20, 45] < 5 and px[10, 30] > 40  # interior empty, edge drawn


# --- GPU lifetime and speed ---------------------------------------------------------


def test_pipeline_builds_stay_flat_over_300_frames():
    counts = []

    def setup(app):
        make_texture(app)

    def draw(app):
        textured_quad().draw()  # untextured
        with app.texture:
            textured_quad().draw()
        kiln.circle(10, 10, 5)
        r = _state.renderer
        if kiln.clock.frame in (2, 299):
            counts.append((len(r.pipelines), r.pipelines.builds, len(r.ctx.gc())))

    render(draw, setup, frames=300)
    assert counts[0] == counts[1]


@pytest.mark.perf
def test_a_10k_triangle_mesh_draws_well_within_a_frame():
    n = 100
    gx, gy = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
    xy = np.stack((gx.ravel() * 4.0, gy.ravel() * 3.0), 1)
    idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    tris = np.stack((a, b, c, a, c, d), -1).reshape(-1, 3)
    assert len(tris) == 20_000
    rng = np.random.default_rng(1)
    mesh = kiln.Mesh(vertices=xy, colors=rng.integers(0, 256, (len(xy), 3)), indices=tris[:10_000])
    times = []

    def draw(app):
        t = time.perf_counter()
        mesh.draw()
        times.append(time.perf_counter() - t)

    render(draw, size=(400, 300), frames=30)
    assert np.median(times[5:]) < 0.008  # build cost, generous: a frame is 16.7 ms
