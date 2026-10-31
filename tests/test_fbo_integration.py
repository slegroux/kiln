"""Fbos with the other GPU objects: meshes into Fbos, Fbo textures on meshes, samplers, grabs."""

import numpy as np
import pytest
from _sketch import render_app as render
from PIL import Image as PILImage

import kiln
from kiln import _state

pytestmark = pytest.mark.gpu

RED = (255, 0, 0, 255)
GREEN = (0, 255, 0, 255)
BLUE = (0, 0, 255, 255)
WHITE = (255, 255, 255, 255)

# 2x2 texels of each colour: red top-left, green top-right, blue bottom-left, white bottom-right.
QUADRANTS = np.zeros((4, 4, 4), np.uint8)
QUADRANTS[:2, :2], QUADRANTS[:2, 2:] = RED, GREEN
QUADRANTS[2:, :2], QUADRANTS[2:, 2:] = BLUE, WHITE

UNIT_QUAD = [(0, 0), (1, 0), (1, 1), (0, 1)]


def quad_mesh(x0, y0, x1, y1, uv=UNIT_QUAD):
    return kiln.Mesh(
        vertices=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
        tex_coords=uv,
        indices=[0, 1, 2, 0, 2, 3],
    )


def fill_quadrants(fbo):
    """Fills an Fbo like QUADRANTS, scaled to its size, through draws."""
    w, h = fbo.width / 2, fbo.height / 2
    with fbo:
        kiln.clear(0, 0, 0, 255)
        for color, x, y in [(RED, 0, 0), (GREEN, w, 0), (BLUE, 0, h), (WHITE, w, h)]:
            kiln.fill(*color)
            kiln.rect(x, y, w, h)


def plain_mesh():
    # Asymmetric, so a flip or a wrong size shows.
    return kiln.Mesh(vertices=[(6, 4), (58, 12), (20, 60)])


def coloured_mesh():
    return kiln.Mesh(
        vertices=[(6, 4), (58, 12), (20, 60)],
        colors=[(255, 0, 0), (0, 255, 0), (0, 0, 255)],
    )


def textured_mesh():
    return kiln.Mesh(
        vertices=[(8, 6), (56, 10), (52, 58), (4, 50)],
        tex_coords=UNIT_QUAD,
        indices=[0, 1, 2, 0, 2, 3],
    )


# --- A Mesh drawn into an Fbo is the same as on screen ---------------------------------


@pytest.mark.parametrize("kind", ["plain", "coloured", "textured"])
@pytest.mark.parametrize("ratio", [1, 2])
def test_a_mesh_drawn_into_an_fbo_matches_the_same_mesh_on_screen(kind, ratio):
    """Right size (Fbo pixels, whatever the pixel ratio) and upright, in every mesh flavour."""

    def setup(app):
        app.fbo = kiln.Fbo(64, 64)
        app.tex = kiln.Texture()
        app.tex.upload(QUADRANTS)
        app.tex.filter = kiln.TextureFilter.NEAREST
        app.mesh = {"plain": plain_mesh, "coloured": coloured_mesh, "textured": textured_mesh}[
            kind
        ]()

    def draw_mesh(app):
        if kind == "plain":
            kiln.fill(255, 200, 100)
        else:
            kiln.tint(255)
        if kind == "textured":
            with app.tex:
                app.mesh.draw()
        else:
            app.mesh.draw()

    def draw(app):
        with app.fbo:
            kiln.clear(0, 0, 0, 255)
            draw_mesh(app)
        draw_mesh(app)
        app.read = app.fbo.read()

    pixels, app = render(draw, setup, pixel_ratio=ratio)
    screen = pixels[::ratio, ::ratio] if ratio == 2 else pixels
    lit = (app.read[..., :3].max(axis=2) > 0).sum()
    assert lit > 1000
    if ratio == 1:
        # Same pipelines but the target: the same pixels, give or take rounding.
        assert np.abs(app.read.astype(int) - screen.astype(int)).max() <= 1
    else:
        # A 2x screen samples the triangles at other pixel centres: compare coverage.
        diff = (app.read[..., :3].max(axis=2) > 0) != (screen[..., :3].max(axis=2) > 0)
        assert diff.sum() < 0.05 * lit


def test_a_mesh_in_an_fbo_is_drawn_in_fbo_pixels_at_any_pixel_ratio():
    def setup(app):
        app.fbo = kiln.Fbo(40, 30)
        app.mesh = quad_mesh(10, 5, 30, 25)

    def draw(app):
        with app.fbo:
            kiln.clear(0, 0, 0, 255)
            kiln.tint(*RED)
            app.mesh.draw()
        app.read = app.fbo.read()

    reads = []
    for ratio in (1, 2):
        _, app = render(draw, setup, size=(48, 48), pixel_ratio=ratio)
        reads.append(app.read)
        lit = np.argwhere(app.read[..., 0] > 0)
        assert lit.min(axis=0).tolist() == [5, 10] and lit.max(axis=0).tolist() == [24, 29]
    assert np.array_equal(reads[0], reads[1])


# --- An Fbo's texture on a Mesh ------------------------------------------------------


def test_an_fbo_texture_bound_to_a_mesh_is_upright():
    def setup(app):
        app.fbo = kiln.Fbo(32, 32)
        app.mesh = quad_mesh(10, 20, 42, 52)

    def draw(app):
        fill_quadrants(app.fbo)
        kiln.tint(255)
        with app.fbo.texture:
            app.mesh.draw()
        app.read = app.fbo.read()

    pixels, app = render(draw, setup)
    assert tuple(pixels[24, 14]) == RED
    assert tuple(pixels[24, 38]) == GREEN
    assert tuple(pixels[48, 14]) == BLUE
    assert tuple(pixels[48, 38]) == WHITE
    # At 1:1 the mesh shows the Fbo's pixels exactly, as fbo.draw does.
    assert np.array_equal(pixels[20:52, 10:42], app.read)


def test_binding_an_fbo_texture_while_drawing_a_mesh_into_that_fbo_raises():
    def setup(app):
        app.fbo = kiln.Fbo(16, 16)
        app.mesh = quad_mesh(0, 0, 16, 16)

    def draw(app):
        texture = app.fbo.texture
        with texture:
            app.mesh.draw()  # onto the screen: fine
            with app.fbo, pytest.raises(ValueError, match="feedback"):
                app.mesh.draw()

    render(draw, setup)


def test_an_fbo_keeps_its_binding_across_allocate_and_drops_it_on_release():
    def draw(app):
        fbo = kiln.Fbo(8, 8)
        texture = fbo.texture
        with texture:
            fbo.allocate(16, 16)
            app.kept = _state.renderer.bound_texture is texture
            fbo.release()
            app.dropped = _state.renderer.bound_texture is None

    _, app = render(draw)
    assert app.kept and app.dropped


# --- Filters and wrap on an Fbo's texture ----------------------------------------------


def test_repeat_and_nearest_on_an_fbo_texture_tile_crisply_and_keep_it_exact_size():
    def setup(app):
        app.fbo = kiln.Fbo(4, 4)
        texture = app.fbo.texture
        texture.wrap = kiln.TextureWrap.REPEAT
        texture.filter = kiln.TextureFilter.NEAREST
        # Two tiles each way, with a mesh (uv 0-2) and with draw.
        app.mesh = quad_mesh(32, 0, 64, 32, [(0, 0), (2, 0), (2, 2), (0, 2)])

    def draw(app):
        fill_quadrants(app.fbo)
        kiln.fill(255)
        kiln.tint(255)
        app.fbo.texture.draw(0, 0, 32, 32, source=(0, 0, 8, 8))
        with app.fbo.texture:
            app.mesh.draw()
        app.slot_size = app.fbo._slot.size
        app.read = app.fbo.read()

    pixels, app = render(draw, setup)
    assert app.slot_size == (4, 4)
    np.testing.assert_array_equal(app.read, QUADRANTS)
    # 8 screen pixels per 2-texel quadrant; every pixel a pure colour (nearest).
    expected = np.kron(np.tile(QUADRANTS[::2, ::2], (2, 2, 1)), np.ones((8, 8, 1), np.uint8))
    np.testing.assert_array_equal(pixels[:32, :32], expected)
    np.testing.assert_array_equal(pixels[:32, 32:64], expected)


def test_a_filter_change_keeps_earlier_draws_and_the_fbo_drawable():
    def setup(app):
        app.fbo = kiln.Fbo(4, 4)
        fill_quadrants(app.fbo)

    def draw(app):
        texture = app.fbo.texture
        texture.filter = kiln.TextureFilter.LINEAR
        kiln.fill(255)
        kiln.tint(255)
        texture.draw(0, 0, 32, 32)  # linear: blends across the quadrant edges
        texture.filter = kiln.TextureFilter.NEAREST
        texture.draw(32, 0, 32, 32)
        with app.fbo:  # still a target after the change
            kiln.fill(*RED)
            kiln.rect(2, 2, 2, 2)
        app.read = app.fbo.read()

    pixels, app = render(draw, setup, frames=2)
    left, right = pixels[:32, :32, :3].reshape(-1, 3), pixels[:32, 32:64, :3].reshape(-1, 3)
    pure = {(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)}
    assert len({tuple(p) for p in right} - pure) == 0
    assert len({tuple(p) for p in left} - pure) > 10
    assert tuple(app.read[3, 3]) == RED


@pytest.mark.parametrize(
    "call",
    [
        lambda t: setattr(t, "mipmaps", True),
        lambda t: t.generate_mipmaps(),
        lambda t: setattr(t, "filter", kiln.TextureFilter.LINEAR_MIPMAP_LINEAR),
    ],
    ids=["enable", "generate", "filter"],
)
def test_mipmaps_on_an_fbo_texture_raise_and_change_nothing(call):
    def draw(app):
        fbo = kiln.Fbo(8, 8)
        fill_quadrants(fbo)
        texture = fbo.texture
        before = dict(texture._sampler)
        with pytest.raises(ValueError, match="mipmaps"):
            call(texture)
        app.same = texture._sampler == before and fbo._slot.levels == 1
        app.read = fbo.read()

    _, app = render(draw)
    assert app.same
    assert tuple(app.read[0, 0]) == RED


def test_sampler_changes_build_no_pipeline_after_the_first_frame():
    def setup(app):
        app.fbo = kiln.Fbo(16, 16)
        app.counts = []

    def draw(app):
        texture = app.fbo.texture
        texture.wrap = kiln.TextureWrap.REPEAT  # set once: later calls are no-ops
        fill_quadrants(app.fbo)
        texture.draw(0, 0)
        r = _state.renderer
        app.counts.append((r.pipelines.builds, r.textures.created))

    _, app = render(draw, setup, frames=5)
    assert app.counts[1:] == [app.counts[1]] * 4


SAMPLE_PHOTO = """
uniform sampler2D photo;
vec4 shade(Material m) { return texture(photo, m.uv); }
"""


def test_an_fbo_filter_after_draw_reaches_a_material_that_samples_it():
    def setup(app):
        app.fbo = kiln.Fbo(2, 1)  # one black texel, one white
        app.fbo.texture.upload(np.array([[[0, 0, 0, 255], [255, 255, 255, 255]]], np.uint8))
        app.shader = kiln.Shader()
        app.shader.load_material(SAMPLE_PHOTO)
        app.shader["photo"] = app.fbo
        app.frame = 0

    def draw(app):
        if app.frame == 1:  # after the first draw built the material's pipeline
            app.fbo.texture.filter = kiln.TextureFilter.NEAREST
        kiln.stroke(None)
        with app.shader:
            kiln.rect(0, 0, 200, 20)
        app.frame += 1

    pixels, _ = render(draw, setup, size=(200, 20), frames=3)
    assert int(pixels[10, 75, 0]) == 0  # nearest: the black texel, not a linear blend


# --- Readback inside an Fbo --------------------------------------------------------------


@pytest.mark.parametrize("ratio", [1, 2])
def test_grab_screen_inside_an_fbo_grabs_the_fbo_in_its_pixels(ratio):
    def setup(app):
        app.fbo = kiln.Fbo(32, 32)
        app.whole, app.part, app.window = kiln.Image(), kiln.Image(), kiln.Image()

    def draw(app):
        fill_quadrants(app.fbo)
        kiln.fill(80, 90, 100)
        kiln.rect(0, 0, 64, 64)  # the window differs from the Fbo everywhere
        with app.fbo:
            app.whole.grab_screen(0, 0, 32, 32)
            app.part.grab_screen(16, 0, 16, 16)
        app.window.grab_screen(0, 0, 16, 16)
        app.read = app.fbo.read()

    _, app = render(draw, setup, pixel_ratio=ratio)
    np.testing.assert_array_equal(app.whole.pixels, app.read)
    part = app.part.pixels
    assert part.shape == (16, 16, 4) and (part == GREEN).all()
    # Outside the Fbo, the grab is the window again, in its pixels.
    window = app.window.pixels
    assert window.shape == (16 * ratio, 16 * ratio, 4) and (window == (80, 90, 100, 255)).all()


def test_grab_screen_inside_a_float_fbo_makes_a_float_image():
    def draw(app):
        fbo = kiln.Fbo(8, 8, kiln.TextureFormat.RGBA32F)
        fbo.texture.upload(np.full((8, 8, 4), 2.5, np.float32))
        image = kiln.Image()
        with fbo:
            image.grab_screen(0, 0, 4, 4)
        app.pixels = image.pixels

    _, app = render(draw)
    assert app.pixels.dtype == np.float32 and app.pixels.shape == (4, 4, 4)
    np.testing.assert_allclose(app.pixels, 2.5)


def test_grab_screen_inside_an_fbo_outside_it_raises():
    def draw(app):
        fbo = kiln.Fbo(8, 8)
        with fbo, pytest.raises(ValueError, match="outside the Fbo"):
            kiln.Image().grab_screen(10, 10, 4, 4)

    render(draw)


def test_save_screen_inside_an_fbo_saves_the_fbo(tmp_path):
    def draw(app):
        fbo = kiln.Fbo(20, 12)
        fill_quadrants(fbo)
        with fbo:
            app.ok = kiln.save_screen(tmp_path / "fbo.png")
        app.ok_window = kiln.save_screen(tmp_path / "window.png")
        app.read = fbo.read()

    _, app = render(draw, size=(40, 40))
    assert app.ok and app.ok_window
    saved = np.asarray(PILImage.open(tmp_path / "fbo.png"))
    np.testing.assert_array_equal(saved, app.read)
    assert PILImage.open(tmp_path / "window.png").size == (40, 40)


# --- Ping-pong with a textured mesh -------------------------------------------------------


def test_ping_pong_with_a_textured_mesh_matches_numpy():
    """Each step draws one Fbo into the other through a mesh whose uvs mirror it."""
    steps = 3

    def setup(app):
        app.a, app.b = kiln.Fbo(32, 32), kiln.Fbo(32, 32)
        fill_quadrants(app.a)
        # u -> 1 - u: a horizontal mirror.
        app.mirror = quad_mesh(0, 0, 32, 32, [(1, 0), (0, 0), (0, 1), (1, 1)])
        app.start = None

    def draw(app):
        if app.start is None:
            app.start = app.a.read()
            src, dst = app.a, app.b
            kiln.fill(255)
            for _ in range(steps):
                with dst:
                    kiln.clear(0, 0, 0, 0)
                    with src.texture:
                        app.mirror.draw()
                src, dst = dst, src
            app.result = src.read()  # b, after an odd number of steps
        app.a.draw(0, 0)

    pixels, app = render(draw, setup, frames=2)
    expected = app.start
    for _ in range(steps):
        expected = expected[:, ::-1]
    np.testing.assert_array_equal(app.result, expected)
    assert tuple(app.start[0, 0]) == RED and tuple(app.result[0, 0]) == GREEN
    # a was mirrored twice: back to the start, and upright on screen.
    assert tuple(pixels[4, 4]) == RED and tuple(pixels[4, 20]) == GREEN


# --- Anti-aliasing in an Fbo does not depend on the window's pixel ratio -------


def _mesh_shapes_into_fbo(app):
    """Every MESH-batch route into a 80x60 Fbo under scale(2): outline, fill, Mesh outline."""
    with app.fbo:
        kiln.clear(0, 0, 0, 255)
        with kiln.transform():
            kiln.scale(2, 2)
            kiln.fill(255)
            kiln.tint(255)
            kiln.stroke(width=4)
            kiln.fill(None)
            kiln.stroke(255)
            with kiln.shape(close=True):
                for x, y in ((6, 6), (30, 8), (20, 24)):
                    kiln.vertex(x, y)
            kiln.fill(255)
            kiln.stroke(None)
            with kiln.shape(close=True):
                for x, y in ((24, 3), (38, 5), (34, 14)):
                    kiln.vertex(x, y)
            kiln.fill(None)
            kiln.stroke(255)
            pts = [(4, 26), (14, 18), (18, 28)]
            kiln.Mesh(vertices=pts, mode=kiln.PrimitiveMode.LINE_LOOP).draw()
    app.pixels = app.fbo.read()


@pytest.mark.parametrize("window_ratio", [2.0, 1.5])
def test_mesh_shapes_in_an_fbo_look_the_same_in_a_retina_window(window_ratio):
    def setup(app):
        app.fbo = kiln.Fbo(80, 60)

    def pixels(ratio):
        _, app = render(_mesh_shapes_into_fbo, setup, size=(40, 30), pixel_ratio=ratio)
        return app.pixels.astype(int)

    a, b = pixels(1.0), pixels(window_ratio)
    assert a[..., :3].max() == 255 and (a[..., 0] > 0).sum() > 500  # something was drawn
    # The Fbo's pixels set the fringe, not the window's ratio.
    assert np.abs(a - b).max() <= 1
