"""Shader materials: shade() on every kind of drawing, uniforms, textures, errors, caching."""

import contextlib
import gc
import math
import warnings

import numpy as np
import pytest
from _sketch import render_app as render
from conftest import TYPECHECKED, raises_bad_type
from PIL import Image as PILImage

import kiln
from kiln import _state
from kiln.graphics.renderer import MATERIAL_KINDS, VBO
from kiln.testing import MouseMove, render_frames

# Red to blue across the shape, left to right; the colour's alpha is kept.
GRADIENT = """
vec4 shade(Material m) {
    return vec4(1.0 - m.uv.x, 1.0, m.uv.x, m.color.a);
}
"""


# A material compiles into these at load; the Vbo variant waits for its first Vbo draw.
LOAD_KINDS = len(MATERIAL_KINDS) - 1


def with_shader(source, fn):
    """A setup that loads ``source`` into ``app.shader``, and a draw that runs ``fn`` in it."""

    def setup(app):
        app.shader = kiln.Shader(source)

    def draw(app):
        with app.shader:
            fn(app)

    return draw, setup


# --- shade() on every kind ------------------------------------------------------


@pytest.mark.gpu
def test_a_gradient_material_on_a_circle_keeps_its_anti_aliased_edge():
    def circle(app):
        kiln.circle(32.3, 31.7, 20)

    plain, _ = render(circle)
    shaded, _ = render(*with_shader(GRADIENT, circle))
    # The material's green is 1 everywhere, so it shows the coverage alone:
    # the same ramp as the built-in white circle.
    assert np.abs(shaded[..., 1].astype(int) - plain[..., 1].astype(int)).max() <= 1
    edge = shaded[..., 1][(shaded[..., 1] > 10) & (shaded[..., 1] < 245)]
    assert edge.size >= 20, "the edge has intermediate coverage values"
    # And the gradient runs red to blue across the circle's box.
    left, right = shaded[32, 14], shaded[32, 50]
    assert left[0] > 200 and left[2] < 60
    assert right[2] > 200 and right[0] < 60
    middle = shaded[32, 32]
    assert abs(int(middle[0]) - 127) <= 8 and abs(int(middle[2]) - 128) <= 8
    # Coverage is applied after shade(): even an opaque white material keeps the ramp.
    opaque, _ = render(*with_shader("vec4 shade(Material m) { return vec4(1.0); }", circle))
    assert np.abs(opaque.astype(int) - plain.astype(int)).max() <= 1


@pytest.mark.gpu
def test_material_uv_spans_each_shape_kind_top_left_to_bottom_right():
    uv = "vec4 shade(Material m) { return vec4(m.uv, 0.0, 1.0); }"

    def shapes(app):
        kiln.rect(4, 4, 40, 20)
        kiln.ellipse(80, 14, 20, 10)
        kiln.triangle(4, 40, 44, 40, 4, 60)

    pixels, _ = render(*with_shader(uv, shapes), size=(128, 64))
    # Rectangle 4..44 x 4..24: pixel (x, y) has uv ((x + .5 - 4) / 40, (y + .5 - 4) / 20).
    for x, y in [(4, 4), (24, 14), (43, 23)]:
        r, g = pixels[y, x, :2] / 255
        assert abs(r - (x + 0.5 - 4) / 40) < 0.02 and abs(g - (y + 0.5 - 4) / 20) < 0.03
    # The ellipse's box is 60..100 x 4..24, and its centre is uv (0.5, 0.5).
    assert np.allclose(pixels[14, 80, :2] / 255, 0.5, atol=0.03)
    # The triangle's box is 4..44 x 40..60.
    r, g = pixels[42, 6, :2] / 255
    assert r < 0.1 and abs(g - 0.1) < 0.05


@pytest.mark.gpu
def test_materials_apply_to_custom_shapes_text_and_images():
    # Everything turns orange, keeping its own alpha (coverage).
    orange = "vec4 shade(Material m) { return vec4(1.0, 0.5, 0.0, m.color.a); }"
    texture_pixels = np.full((8, 8, 4), (0, 0, 255, 255), np.uint8)

    def setup(app):
        app.shader = kiln.Shader(orange)
        app.texture = kiln.Texture()
        app.texture.upload(texture_pixels)

    def draw(app):
        with app.shader:
            with kiln.shape():
                kiln.vertex(4, 4)
                kiln.vertex(28, 4)
                kiln.vertex(16, 28)
            app.texture.draw(36, 4, 24, 24)
            kiln.text("M", 4, 40)

    pixels, app = render(draw, setup)
    assert app.renderer.draw_calls == 3  # mesh, image, text: one draw each
    assert np.array_equal(pixels[10, 16, :3], [255, 128, 0])
    assert np.array_equal(pixels[16, 48, :3], [255, 128, 0])
    glyph = pixels[30:40, 4:12]  # the text sits on its baseline, y = 40
    lit = glyph[glyph[..., 0] > 0]
    assert (
        lit.size and np.all(lit[:, 0] == 255) and np.all(np.abs(lit[:, 1].astype(int) - 128) <= 1)
    )


@pytest.mark.gpu
def test_an_image_material_sees_the_tinted_texel_and_uv_over_its_pixels():
    # A 2x2 texture lives in a larger pooled image; uv still covers its pixels.
    pixels4 = np.array(
        [[(255, 0, 0, 255), (0, 255, 0, 255)], [(0, 0, 255, 255), (255, 255, 255, 255)]],
        np.uint8,
    )
    material = """
    uniform int mode;
    vec4 shade(Material m) {
        return mode == 0 ? vec4(m.uv, 0.0, 1.0) : vec4(m.color.gbr, m.color.a);
    }
    """

    def setup(app):
        app.shader = kiln.Shader(material)
        app.texture = kiln.Texture()
        app.texture.upload(pixels4)

    def draw(app):
        kiln.tint(255, 255, 255)
        with app.shader:
            app.shader["mode"] = 0
            app.texture.draw(0, 0, 40, 40)
            app.shader["mode"] = 1
            kiln.tint(255, 255, 255, 255)
            app.texture.draw(44, 0, 20, 20)

    pixels, _ = render(draw, setup)
    assert np.allclose(pixels[0, 0, :2] / 255, 0.0125, atol=0.01)
    assert np.allclose(pixels[39, 39, :2] / 255, 0.9875, atol=0.01)
    assert np.allclose(pixels[20, 10, :2] / 255, (10.5 / 40, 20.5 / 40), atol=0.01)
    # mode 1 swizzles the texel: red (255, 0, 0) becomes (0, 0, 255).
    assert np.array_equal(pixels[1, 45, :3], [0, 0, 255])


@pytest.mark.gpu
def test_material_position_resolution_time_and_mouse():
    material = """
    uniform int which;
    vec4 shade(Material m) {
        if (which == 0) return vec4(m.position / 255.0, 0.0, 1.0);
        if (which == 1) return vec4(m.resolution / 255.0, 0.0, 1.0);
        if (which == 2) return vec4(m.mouse / 255.0, 0.0, 1.0);
        return vec4(m.time > 0.05 ? 1.0 : 0.0, 0.0, 0.0, 1.0);
    }
    """

    def draw(app):
        with app.shader:
            for which, x in enumerate((0, 20, 40, 60)):
                app.shader["which"] = which
                kiln.rect(x, 0, 16, 48)

    def setup(app):
        kiln.clock.target_fps = 30
        app.shader = kiln.Shader(material)

    for ratio in (1, 2):
        pixels, _ = render(
            draw, setup, size=(80, 48), frames=3, pixel_ratio=ratio, events=[(0, MouseMove(30, 12))]
        )
        r = ratio
        # A pixel's position is its centre, in points.
        assert np.allclose(pixels[10 * r, 5 * r, :2], (5 + 0.5 / r, 10 + 0.5 / r), atol=1)
        assert np.array_equal(pixels[5 * r, 25 * r, :2], [80, 48])
        assert np.array_equal(pixels[5 * r, 45 * r, :2], [30, 12])
        assert pixels[5 * r, 65 * r, 0] == 255  # 2 frames at 30 fps: past 0.05 s


@pytest.mark.gpu
def test_disabled_blending_writes_the_material_colour_with_crisp_edges():
    material = "vec4 shade(Material m) { return vec4(0.2, 0.4, 0.6, 0.5); }"

    def draw(app):
        kiln.blend(kiln.Blend.REPLACE)
        with app.shader:
            kiln.circle(32.3, 31.7, 20)

    pixels, _ = render(draw, lambda app: setattr(app, "shader", kiln.Shader(material)))
    values = {tuple(p) for p in pixels.reshape(-1, 4)}
    assert values == {(0, 0, 0, 255), (51, 102, 153, 128)}


# --- Uniforms -----------------------------------------------------------------------

PROBE = """
uniform float f;
uniform vec2 v2;
uniform vec3 v3;
uniform vec4 v4;
uniform int i1;
uniform ivec2 i2;
uniform ivec3 i3;
uniform ivec4 i4;
uniform uint u1;
uniform bool b1;
uniform mat2 m2;
uniform mat3 m3;
uniform mat4 m4;
uniform float arr[3];
uniform int which;

vec4 shade(Material m) {
    vec4 c = vec4(0.0, 0.0, 0.0, 1.0);
    if (which == 0) c.r = f;
    else if (which == 1) c.rg = v2;
    else if (which == 2) c.rgb = v3;
    else if (which == 3) c = v4;
    else if (which == 4) c.r = float(i1) / 255.0;
    else if (which == 5) c.rg = vec2(i2) / 255.0;
    else if (which == 6) c.rgb = vec3(i3) / 255.0;
    else if (which == 7) c = vec4(i4) / 255.0;
    else if (which == 8) c.r = float(u1) / 255.0;
    else if (which == 9) c.r = b1 ? 1.0 : 0.0;
    else if (which == 10) c.rg = m2 * vec2(0.0, 1.0);
    else if (which == 11) c.rgb = m3 * vec3(0.0, 1.0, 0.0);
    else if (which == 12) c = m4 * vec4(0.0, 0.0, 1.0, 0.0);
    else if (which == 13) c.rgb = vec3(arr[0], arr[1], arr[2]);
    return c;
}
"""

M2 = np.array([[0.1, 0.3], [0.2, 0.4]])
M3 = np.arange(9).reshape(3, 3) / 10
M4 = np.zeros((4, 4))
M4[:, 2] = (0.6, 0.2, 0.8, 1.0)
UNIFORMS = [
    ("f", (0.4,), (102, 0, 0, 255)),
    ("v2", (0.2, 0.6), (51, 153, 0, 255)),
    ("v3", (np.array([0.2, 0.4, 0.6], np.float32),), (51, 102, 153, 255)),
    ("v4", (kiln.Color(51, 102, 153, 255),), (51, 102, 153, 255)),
    ("i1", (100,), (100, 0, 0, 255)),
    ("i2", (np.int64(10), 20), (10, 20, 0, 255)),
    ("i3", (np.array([10, 20, 30], np.int64),), (10, 20, 30, 255)),
    ("i4", ([10, 20, 30, 255],), (10, 20, 30, 255)),
    ("u1", (200,), (200, 0, 0, 255)),
    ("b1", (True,), (255, 0, 0, 255)),
    # m @ (0, 1): the second column of the maths-order matrix.
    ("m2", (M2,), (77, 102, 0, 255)),
    ("m3", (M3,), (26, 102, 179, 255)),
    ("m4", (M4,), (153, 51, 204, 255)),
    ("arr", ((0.2, 0.4, 0.6),), (51, 102, 153, 255)),
]


@pytest.mark.gpu
def test_uniforms_of_every_type_and_arity_reach_the_gpu():
    def draw(app):
        with app.shader:
            for which, (name, values, _) in enumerate(UNIFORMS):
                app.shader[name] = values
                app.shader["which"] = which
                kiln.rect(which * 8, 0, 8, 8)

    pixels, app = render(
        draw, lambda app: setattr(app, "shader", kiln.Shader(PROBE)), size=(112, 8)
    )
    for which, (name, _, expected) in enumerate(UNIFORMS):
        got = pixels[4, which * 8 + 4]
        assert np.abs(got.astype(int) - expected).max() <= 1, (name, got, expected)
    assert app.renderer.draw_calls == len(UNIFORMS)


@pytest.mark.gpu
def test_flat_matrix_values_are_glsl_column_order_and_reads_give_them_back():
    def draw(app):
        with app.shader:
            app.shader["which"] = 11
            app.shader["m3"] = tuple(np.ravel(M3.T))  # columns, as GLSL lists them
            kiln.rect(0, 0, 8, 8)
            app.values = (app.shader["m3"], app.shader["v2"], app.shader["b1"], app.shader["which"])

    def setup(app):
        app.shader = kiln.Shader(PROBE)
        app.shader["v2"] = (0.25, 0.5)
        app.shader["b1"] = 1

    pixels, app = render(draw, setup, size=(8, 8))
    assert np.abs(pixels[4, 4, :3].astype(int) - (26, 102, 179)).max() <= 1
    m3, v2, b1, which = app.values
    assert np.allclose(m3, np.ravel(M3.T)) and v2 == (0.25, 0.5) and b1 is True and which == 11


@pytest.mark.gpu
@pytest.mark.kiln_messages
def test_bad_uniform_values_raise_clear_errors():
    def setup(app):
        s = kiln.Shader(PROBE)
        with pytest.raises(ValueError, match="v3 is a vec3, so it needs 3 values, got 2"):
            s["v3"] = (1.0, 2.0)
        with pytest.raises(ValueError, match=r"float\[3\], so it needs a multiple of 1, up to 3"):
            s["arr"] = [1, 2, 3, 4]
        with pytest.raises(TypeError, match="i1 is a int; it needs whole numbers"):
            s["i1"] = 1.5
        with raises_bad_type(TypeError, match="needs numbers", param="values"):
            s["f"] = "red"
        with pytest.raises(ValueError, match="negative"):
            s["u1"] = -1
        # Out of 32 bits: an error, not a silent wrap (2**40 would be stored as 0).
        with pytest.raises(ValueError, match=r"i1 is a int, -2147483648 to 2147483647"):
            s["i1"] = 2**40
        with pytest.raises(ValueError, match="2147483647"):
            s["i2"] = (1, np.int64(2**31))
        with pytest.raises(ValueError, match="u1 is a uint, 0 to 4294967295"):
            s["u1"] = 2**32
        s["u1"] = 2**32 - 1
        s["i1"] = -(2**31)
        with pytest.raises(KeyError):
            s["never_set"]  # noqa: B018
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            s["missing"] = 1.0
            s["missing"] = 2.0
        assert len(caught) == 1 and "declares no uniform 'missing'" in str(caught[0].message)
        # The line with s["missing"] = ...; beartype's wrappers shift a warning's stacklevel.
        assert caught[0].filename == __file__ or TYPECHECKED
        s["i1"] = 3.0  # a whole float is fine for an int
        app.ok = True

    _, app = render(lambda app: None, setup)
    assert app.ok


@pytest.mark.gpu
def test_changing_a_uniform_between_two_draws_gives_each_draw_its_value():
    material = "uniform vec3 c; vec4 shade(Material m) { return vec4(c, m.color.a); }"

    def draw(app):
        with app.shader:
            app.shader["c"] = (1.0, 0.0, 0.0)
            kiln.rect(0, 0, 16, 16)
            app.shader["c"] = (0.0, 1.0, 0.0)
            kiln.rect(16, 0, 16, 16)
            app.shader["c"] = (0.0, 1.0, 0.0)  # unchanged: no new draw
            kiln.rect(32, 0, 16, 16)

    pixels, app = render(
        draw, lambda app: setattr(app, "shader", kiln.Shader(material)), size=(48, 16)
    )
    assert np.array_equal(pixels[8, 8, :3], [255, 0, 0])
    assert np.array_equal(pixels[8, 24, :3], [0, 255, 0])
    assert np.array_equal(pixels[8, 40, :3], [0, 255, 0])
    assert app.renderer.draw_calls == 2


@pytest.mark.gpu
def test_a_shorter_array_zeroes_the_elements_it_leaves_out():
    material = "uniform float v[2]; vec4 shade(Material m) { return vec4(v[1], 0.0, 0.0, 1.0); }"

    def setup(app):
        app.shader = kiln.Shader(material)
        app.frame = 0

    def draw(app):
        # (0, 1) on the first frame, then (0,): the cached pipeline must not keep v[1] = 1.
        app.shader["v"] = (0.0, 1.0) if app.frame == 0 else (0.0,)
        app.frame += 1
        kiln.stroke(None)
        with app.shader:
            kiln.rect(0, 0, 32, 32)

    pixels, app = render(draw, setup, size=(32, 32), frames=3)
    assert app.shader["v"] == 0.0
    assert int(pixels[16, 16, 0]) == 0  # as (0,) draws from the start


@pytest.mark.gpu
def test_uniforms_set_outside_with_and_kept_across_frames():
    material = "uniform float k; vec4 shade(Material m) { return vec4(k, 0.0, 0.0, 1.0); }"

    def draw(app):
        if kiln.clock.frame == 0:
            app.shader["k"] = 0.5
        with app.shader:
            kiln.rect(0, 0, 8, 8)

    pixels, _ = render(draw, lambda app: setattr(app, "shader", kiln.Shader(material)), frames=3)
    assert pixels[4, 4, 0] == 128


# --- Textures -------------------------------------------------------------------------

QUAD = np.array(
    [[(255, 0, 0, 255), (0, 255, 0, 255)], [(0, 0, 255, 255), (255, 255, 0, 255)]], np.uint8
)
SAMPLE = """
uniform sampler2D photo;
vec4 shade(Material m) {
    return texture(photo, m.uv) * m.color;
}
"""


@pytest.mark.gpu
def test_a_material_texture_samples_its_own_pixels_in_uv_order(tmp_path):
    path = tmp_path / "quad.png"
    PILImage.fromarray(QUAD).save(path)

    def setup(app):
        app.shader = kiln.Shader(SAMPLE)
        app.texture = kiln.Texture()
        app.texture.upload(QUAD)
        app.image = kiln.Image(path)

    def draw(app):
        with app.shader:
            app.shader["photo"] = app.texture
            kiln.rect(0, 0, 64, 64)
            app.shader["photo"] = app.image  # an Image (anything with a texture property)
            kiln.circle(96, 32, 32)

    pixels, app = render(draw, setup, size=(128, 64))
    # Each quarter's corner is that texel, clamped at the edges as clamp_to_edge.
    assert np.array_equal(pixels[2, 2, :3], [255, 0, 0])
    assert np.array_equal(pixels[2, 61, :3], [0, 255, 0])
    assert np.array_equal(pixels[61, 2, :3], [0, 0, 255])
    assert np.array_equal(pixels[61, 61, :3], [255, 255, 0])
    # Halfway between two texels is their mix (linear filtering).
    assert np.abs(pixels[8, 32, :3].astype(int) - (128, 128, 0)).max() <= 5
    # The circle's box samples the image the same way.
    assert np.array_equal(pixels[32 - 20, 96 - 20, :3], [255, 0, 0])
    assert np.array_equal(pixels[32 + 20, 96 + 20, :3], [255, 255, 0])
    assert app.renderer.draw_calls == 2


@pytest.mark.gpu
def test_material_textures_on_text_meshes_and_images_and_two_samplers():
    material = """
    uniform sampler2D a;
    uniform sampler2D b;
    vec4 shade(Material m) {
        return vec4(texture(a, vec2(0.1)).r, texture(b, vec2(0.9)).g, 0.0, m.color.a);
    }
    """

    def setup(app):
        app.shader = kiln.Shader(material)
        app.ta, app.tb = kiln.Texture(), kiln.Texture()
        app.ta.upload(QUAD)
        app.tb.upload(QUAD)
        app.shader["a"] = app.ta
        app.shader["b"] = app.tb

    def draw(app):
        with app.shader:
            kiln.rect(0, 0, 8, 8)
            app.ta.draw(8, 0, 8, 8)
            with kiln.shape():
                kiln.vertices([(16, 0), (24, 0), (24, 8), (16, 8)])

    pixels, _ = render(draw, setup, size=(24, 8))
    for x in (4, 12, 20):
        assert np.array_equal(pixels[4, x, :3], [255, 255, 0]), x


@pytest.mark.gpu
def test_a_sampler_checks_names_and_types():
    def setup(app):
        s = kiln.Shader(SAMPLE + "\nuniform sampler2D other;\nuniform float f;\n")
        t = kiln.Texture(2, 2)
        with pytest.raises(TypeError, match="no sampler2D 'f', f is a float"):
            s["f"] = t
        with pytest.raises(TypeError, match="set it to a Texture, Image or Fbo"):
            s["photo"] = 1
        with pytest.raises(TypeError, match="set it to a Texture"):
            s["photo"] = np.zeros((2, 2))
        s["photo"] = t
        s["other"] = t  # Kiln gives each sampler its own unit
        assert s["photo"] is t and s["other"] is t
        app.ok = True

    _, app = render(lambda app: None, setup)
    assert app.ok


@pytest.mark.gpu
def test_reloading_a_bound_texture_keeps_earlier_draws():
    def setup(app):
        app.shader = kiln.Shader(SAMPLE)
        app.texture = kiln.Texture()
        app.texture.upload(QUAD[:1, :1])  # red
        app.shader["photo"] = app.texture

    def draw(app):
        with app.shader:
            kiln.rect(0, 0, 8, 8)
            app.texture.upload(np.full((3, 3, 4), (0, 0, 255, 255), np.uint8))  # blue
            kiln.rect(8, 0, 8, 8)

    pixels, _ = render(draw, setup, size=(16, 8))
    assert np.array_equal(pixels[4, 4, :3], [255, 0, 0])
    assert np.array_equal(pixels[4, 12, :3], [0, 0, 255])


# --- Errors ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_a_glsl_error_raises_shader_error_naming_the_users_line():
    undeclared = "uniform float k;\nvec4 shade(Material m) {\n    return vec4(nope, 1.0);\n}\n"
    missing_semicolon = (
        "vec4 shade(Material m) {\n    vec3 c = m.color.rgb\n    return vec4(c, 1.0);\n}\n"
    )
    errors = {}

    def setup(app):
        for name, source in (("undeclared", undeclared), ("semicolon", missing_semicolon)):
            with pytest.raises(kiln.ShaderError) as caught:
                kiln.Shader(source)
            errors[name] = caught.value

    render(lambda app: None, setup)
    e = errors["undeclared"]
    assert e.lines == [3]
    assert "line 3: " in str(e) and "undeclared identifier" in str(e) and "'nope'" in str(e)
    assert "3 |     return vec4(nope, 1.0);" in str(e)
    assert "ERROR: 1:3" in e.log  # the driver's own report, in the material's numbering
    e = errors["semicolon"]
    assert e.lines == [3]
    assert "2 |     vec3 c = m.color.rgb   <- missing ';' here?" in str(e)
    assert str(e).startswith("Your material doesn't compile:\n  line 3:")


@pytest.mark.kiln_messages
def test_a_material_without_shade_or_with_unsupported_samplers_is_refused():
    with pytest.raises(kiln.ShaderError, match="defines no shade"):
        kiln.Shader("vec4 colour(Material m) { return m.color; }")
    with pytest.raises(kiln.ShaderError, match="defines no shade"):
        kiln.Shader("// vec4 shade(Material m)\nvoid main() {}")
    with pytest.raises(kiln.ShaderError, match="samplerCube"):
        kiln.Shader("uniform samplerCube sky;\nvec4 shade(Material m) { return m.color; }")
    with raises_bad_type(TypeError, match="needs GLSL source as a str", param="material"):
        kiln.Shader(b"vec4 shade(Material m) { return m.color; }")


@pytest.mark.gpu
def test_load_material_file_names_the_file_and_version_lines_are_ignored(tmp_path):
    good = tmp_path / "good.glsl"
    good.write_text(
        "#version 330 core\nvec4 shade(Material m) { return vec4(0.0, 1.0, 0.0, 1.0); }\n"
    )
    bad = tmp_path / "bad.glsl"
    bad.write_text("#version 330 core\nvec4 shade(Material m) { return vec4(nope); }\n")

    def setup(app):
        app.shader = kiln.Shader()
        app.shader.load_material(good)
        app.from_str = kiln.Shader()
        app.from_str.load_material(str(good))  # a one-line str is a path, as for load()
        with pytest.raises(kiln.ShaderError, match=r"bad\.glsl doesn't compile") as caught:
            kiln.Shader().load_material(bad)
        app.lines = caught.value.lines

    def draw(app):
        with app.shader:
            kiln.rect(0, 0, 8, 8)

    pixels, app = render(draw, setup, size=(8, 8))
    assert np.array_equal(pixels[4, 4, :3], [0, 255, 0])
    assert app.lines == [2]
    assert app.from_str._program is not None


@pytest.mark.gpu
def test_a_material_loaded_before_the_app_compiles_at_first_with():
    shader = kiln.Shader(GRADIENT)  # no window yet: nothing compiled
    broken = kiln.Shader("vec4 shade(Material m) { return nope; }")
    assert shader.loaded and broken.loaded

    def draw(app):
        with shader:
            kiln.circle(32, 32, 20)
        with pytest.raises(kiln.ShaderError), broken:
            pass
        app.unloaded = not broken.loaded

    pixels, app = render(draw)
    assert pixels[32, 20, 0] > 150 and app.unloaded


@pytest.mark.gpu
def test_with_shader_refuses_nesting():
    def setup(app):
        a, b = kiln.Shader(GRADIENT), kiln.Shader(GRADIENT)
        with a:
            with pytest.raises(RuntimeError, match="another shader is already active"), b:
                pass
            with pytest.raises(RuntimeError, match="this shader is already active"), a:
                pass
            assert _state.renderer.current_shader is a  # the refused with left it active
        with pytest.raises(RuntimeError, match="no material loaded"), kiln.Shader():
            pass
        with pytest.raises(ZeroDivisionError), a:
            1 / 0  # noqa: B018
        assert _state.renderer.current_shader is None  # the with block ended it
        app.ok = True

    _, app = render(lambda app: None, setup)
    assert app.ok


def test_shader_calls_outside_an_app_say_what_to_do():
    shader = kiln.Shader(GRADIENT)
    with pytest.raises(RuntimeError, match="need a running App"), shader:
        pass


@pytest.mark.gpu
def test_a_frame_left_inside_with_shader_warns_and_ends_the_shader():
    def draw(app):
        if kiln.clock.frame == 0:
            contextlib.ExitStack().enter_context(app.shader)  # entered, never closed
        kiln.rect(0, 0, 8, 8)

    with pytest.warns(RuntimeWarning, match="inside a `with shader:` scope"):
        pixels, _ = render(
            draw, lambda app: setattr(app, "shader", kiln.Shader(GRADIENT)), frames=2
        )
    assert np.array_equal(pixels[4, 4, :3], [255, 255, 255])  # frame 1 drew without it


@pytest.mark.gpu
def test_a_shader_scope_left_open_every_frame_warns_once():
    stack = contextlib.ExitStack()

    def update(app):
        stack.enter_context(app.shader)  # entered every frame, never closed

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        render(
            lambda app: kiln.rect(0, 0, 8, 8),
            lambda app: setattr(app, "shader", kiln.Shader(GRADIENT)),
            frames=4,
            update=update,
        )
    leaks = [w for w in caught if "inside a `with shader:` scope" in str(w.message)]
    assert len(leaks) == 1


# --- Batching and caching ---------------------------------------------------------------


@pytest.mark.gpu
def test_a_thousand_shapes_with_one_shader_are_one_draw():
    def draw(app):
        for i in range(1000):
            kiln.circle(i % 64, i // 16, 2)

    _, app = render(*with_shader(GRADIENT, draw))
    assert app.renderer.draw_calls == 1


@pytest.mark.gpu
def test_pipeline_builds_stay_flat_over_300_frames_of_changing_uniforms():
    material = (
        "uniform float k; uniform sampler2D photo;\n"
        "vec4 shade(Material m) { return texture(photo, m.uv) * k + m.color * sin(m.time); }"
    )
    counts = []

    def setup(app):
        app.shader = kiln.Shader(material)
        app.texture = kiln.Texture()
        app.texture.upload(QUAD)
        app.shader["photo"] = app.texture

    def draw(app):
        r = app.renderer
        with app.shader:
            for i in range(3):
                app.shader["k"] = (kiln.clock.frame + i) / 300
                kiln.circle(10 + 20 * i, 10, 8)
                app.texture.draw(10 + 20 * i, 30, 10, 10)
                kiln.curve(0, 60, 10, 50, 50, 50, 60, 60)
        kiln.circle(40, 40, 4)  # and the built-in material
        counts.append(
            (len(r.pipelines), r.pipelines.builds, r.pipelines.source_builds, len(r.ctx.gc()))
        )

    render(draw, setup, frames=300)
    assert counts[2] == counts[-1]
    assert counts[-1][2] == LOAD_KINDS + 1  # the material per kind (no Vbo); the built-in SDF


@pytest.mark.gpu
def test_a_shader_released_while_cached_is_cleaned_up():
    def draw(app):
        r = app.renderer
        frame = kiln.clock.frame
        if frame == 0:
            app.before = (len(r.pipelines), r.pipelines.source_builds)
            app.shader = kiln.Shader(GRADIENT)
            app.temp = kiln.Shader(GRADIENT)
        if frame < 2:
            with app.shader:
                kiln.circle(32, 32, 10)
                kiln.curve(0, 60, 10, 50, 50, 50, 60, 60)
            with app.temp:
                kiln.circle(10, 10, 10)
        if frame == 1:
            app.cached = (len(r.pipelines), len(r.pipelines._templates))
            app.shader.release()  # mid-frame: its draws are kept
            app.after_release = (len(r.pipelines), len(r.pipelines._templates))
            assert not app.shader.loaded
            app.temp = None  # dropped without release: freed at the next frame start
            gc.collect()
        if frame == 2:
            app.after_gc = (len(r.pipelines), len(r.pipelines._templates))

    pixels, app = render(draw, frames=3)
    shader_key = app.shader._key
    # Pipelines: SDF + MESH, then SDF; templates: one per material kind for each shader.
    kinds = LOAD_KINDS
    assert app.cached[0] == 3 and app.cached[1] == 2 * kinds
    assert app.after_release == (1, kinds)
    assert app.after_gc == (0, 0)
    assert shader_key not in {k[4] for k in app.renderer.pipelines.keys()}


@pytest.mark.gpu
def test_released_draws_are_kept_and_reloading_replaces_the_material():
    red = "vec4 shade(Material m) { return vec4(1.0, 0.0, 0.0, 1.0); }"
    blue = "vec4 shade(Material m) { return vec4(0.0, 0.0, 1.0, 1.0); }"

    def draw(app):
        with app.shader:
            kiln.rect(0, 0, 8, 8)
        app.shader.release()
        app.shader.load_material(blue)
        with app.shader:
            kiln.rect(8, 0, 8, 8)
        app.shader.load_material(red)

    pixels, _ = render(draw, lambda app: setattr(app, "shader", kiln.Shader(red)), size=(16, 8))
    assert np.array_equal(pixels[4, 4, :3], [255, 0, 0])
    assert np.array_equal(pixels[4, 12, :3], [0, 0, 255])


@pytest.mark.gpu
def test_a_texture_dropped_from_the_pool_releases_the_material_pipelines_that_bind_it():
    def setup(app):
        app.shader = kiln.Shader(SAMPLE)

    def draw(app):
        r = app.renderer
        texture = kiln.Texture()
        texture.upload(QUAD)
        app.shader["photo"] = texture
        with app.shader:
            kiln.rect(0, 0, 8, 8)
        slot = texture._slot
        r.flush()
        texture.release()
        r.pipelines.release_owner(slot)  # what the pool does when it drops the image
        app.left = [k for k in r.pipelines.keys() if isinstance(k[4], tuple) and slot._key in k[4]]

    _, app = render(draw, setup, size=(8, 8))
    assert app.left == []


# --- Coverage after shade() on every kind ------------------------------------------------

OPAQUE = "vec4 shade(Material m) { return vec4(1.0); }"


def _rotated_mesh(app):
    with kiln.transform():
        kiln.translate(32, 32)
        kiln.rotate(math.radians(17))
        with kiln.shape():
            kiln.vertices([(-20, -20), (20, -20), (20, 20), (-20, 20)])


def _rotated_texture(app):
    with kiln.transform():
        kiln.translate(32, 32)
        kiln.rotate(math.radians(17))
        app.white.draw(-20, -20, 40, 40)


def _rotated_textured_mesh(app):
    with kiln.transform():
        kiln.translate(32, 32)
        kiln.rotate(math.radians(17))
        with app.white:
            kiln.Mesh(
                vertices=[(-20, -20), (20, -20), (20, 20), (-20, 20)],
                tex_coords=[(0, 0), (1, 0), (1, 1), (0, 1)],
                indices=[0, 1, 2, 0, 2, 3],
            ).draw()


@pytest.mark.gpu
@pytest.mark.parametrize("pixel_ratio", [1, 2])
@pytest.mark.parametrize(
    "shape",
    [_rotated_mesh, _rotated_texture, _rotated_textured_mesh],
    ids=["mesh", "texture", "textured-mesh"],
)
def test_an_opaque_material_keeps_the_anti_aliased_edge_of_meshes_and_images(shape, pixel_ratio):
    def setup(app, material=None):
        app.white = kiln.Texture()
        app.white.upload(np.full((8, 8, 4), 255, np.uint8))
        if material:
            app.shader = kiln.Shader(material)

    def shaded(app):
        with app.shader:
            shape(app)

    plain, _ = render(shape, setup, pixel_ratio=pixel_ratio)
    opaque, _ = render(shaded, lambda app: setup(app, OPAQUE), pixel_ratio=pixel_ratio)
    edge = (plain[..., 0] > 10) & (plain[..., 0] < 245)
    if shape is not _rotated_textured_mesh:  # Mesh triangles are not anti-aliased
        assert edge.sum() >= 40, "the rotated edge has intermediate coverage"
    assert (plain[..., 0] >= 250).sum() >= 1000, "the shape is drawn"
    # Coverage multiplies shade()'s result: vec4(1) gives exactly the built-in ramp.
    assert np.abs(opaque.astype(int) - plain.astype(int)).max() <= 1


# --- Texture lookups in a material ---------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("texture(photo, vec2(0.9))", (255, 255, 0)),
        ("texture(photo, vec2(0.9), 0.0)", (255, 255, 0)),  # with a bias
        ("textureLod(photo, vec2(0.9), 0.0)", (255, 255, 0)),
        ("textureLod(photo, vec2(0.1, 0.9), 2.0)", (0, 0, 255)),
        ("texelFetch(photo, ivec2(1, 0), 0)", (0, 255, 0)),
        ("texelFetch(photo, ivec2(0, 1), 0)", (0, 0, 255)),
        ("texelFetch(photo, ivec2(5, -3), 0)", (0, 255, 0)),  # clamped to the texture
        ("vec4(vec2(textureSize(photo, 0)) / 4.0, 0.0, 1.0)", (128, 128, 0)),  # 2x2
        ("texture(photo, texture(photo, vec2(0.1)).rg * 0.0 + vec2(0.9))", (255, 255, 0)),
        ("texture (  photo ,vec2(0.9))", (255, 255, 0)),
        ("SAMPLE(vec2(0.1))", (255, 0, 0)),  # a macro that names the sampler is fine
    ],
)
def test_texture_lookups_on_a_material_sampler_read_its_own_pixels(expression, expected):
    # QUAD is 2x2, so it sits in the corner of a larger pooled image; every
    # supported lookup must see only its pixels, in uv order (top-left first).
    material = (
        "uniform sampler2D photo;\n"
        "#define SAMPLE(uv) texture(photo, uv)\n"
        f"vec4 shade(Material m) {{ return {expression}; }}\n"
    )

    def setup(app):
        app.shader = kiln.Shader(material)
        app.texture = kiln.Texture()
        app.texture.upload(QUAD)
        app.shader["photo"] = app.texture

    def draw(app):
        with app.shader:
            kiln.rect(0, 0, 8, 8)

    pixels, app = render(draw, setup, size=(8, 8))
    assert app.texture._slot.image.size[0] > 2, "the texture shares a larger image"
    assert np.abs(pixels[4, 4, :3].astype(int) - expected).max() <= 1


@pytest.mark.gpu
def test_an_unbound_sampler_reads_transparent_black():
    material = """
    uniform sampler2D photo;
    vec4 shade(Material m) {
        vec4 t = texture(photo, m.uv);
        return vec4(vec3(0.25) + t.rgb, 1.0 - t.a);
    }
    """

    def setup(app):
        # Whatever the renderer's other stand-in images hold (uninitialised GPU
        # memory reads differently from run to run), an unbound sampler reads 0.
        _state.renderer._placeholder.write(bytes([60, 60, 60, 255]))
        app.shader = kiln.Shader(material)

    def draw(app):
        with app.shader:
            kiln.rect(0, 0, 8, 8)

    pixels, _ = render(draw, setup)
    assert np.array_equal(pixels[4, 4], [64, 64, 64, 255])


@pytest.mark.gpu
def test_a_texture_from_a_closed_window_raises_in_a_material():
    shader = kiln.Shader(SAMPLE)
    old = {}

    def first(app):
        old["texture"] = kiln.Texture()
        old["texture"].upload(QUAD)
        shader["photo"] = old["texture"]

    def draw_with_it(app):
        with shader:
            kiln.rect(0, 0, 8, 8)

    render(draw_with_it, first, size=(8, 8))
    errors = []

    def second(app):
        # A new texture would take the dead one's GL name: it must not be sampled instead.
        app.live = kiln.Texture()
        app.live.upload(np.full((2, 2, 4), (0, 255, 255, 255), np.uint8))
        with pytest.raises(RuntimeError, match="belongs to a window that has closed"):
            shader["photo"] = old["texture"]

    def draw_again(app):
        try:
            with shader:
                kiln.rect(0, 0, 8, 8)
        except RuntimeError as error:
            errors.append(str(error))

    render(draw_again, second, size=(8, 8))
    assert errors and "'photo' belongs to a window that has closed" in errors[0]


# --- The material's code stays its own -----------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize(
    "declaration",
    [
        "#define a 1.0",
        "#define c 2.0",
        "#define d 0.0",
        "#define g vec2(0.0)",
        "#define x 1.0",
        "#define p vec2(1.0)",
        "#define uv vec2(0.0)",
        "#define coverage 1.0",
        "#define texel 1.0",
        "#define threshold 1.0",
        "#define kind 0",
        "#define len 1.0",
        "float KIND_CIRCLE = 1.0;",  # Kiln's own macros are undefined for materials
        "float RECORDS_PER_ROW = 1.0;",
        "float side(vec2 a, vec2 b, vec2 c) { return 0.0; }",  # an overload is fine
    ],
)
def test_a_materials_defines_and_names_dont_reach_kilns_code(declaration):
    material = declaration + "\nvec4 shade(Material m) { return vec4(1.0, 0.0, 0.0, 1.0); }\n"

    def setup(app):
        app.shader = kiln.Shader(material)
        app.texture = kiln.Texture()
        app.texture.upload(QUAD)

    def draw(app):
        with app.shader:
            kiln.rect(0, 0, 8, 8)
            kiln.line(8, 4.5, 16, 4.5)
            with kiln.shape():
                kiln.vertices([(16, 0), (24, 0), (24, 8), (16, 8)])
            app.texture.draw(24, 0, 8, 8)
            with app.texture:
                kiln.Mesh(
                    vertices=[(32, 0), (40, 0), (40, 8), (32, 8)],
                    tex_coords=[(0, 0), (1, 0), (1, 1), (0, 1)],
                    indices=[0, 1, 2, 0, 2, 3],
                ).draw()

    pixels, _ = render(draw, setup, size=(40, 8))
    for x in (4, 12, 20, 28, 36):
        assert np.array_equal(pixels[4, x, :3], [255, 0, 0]), x


@pytest.mark.gpu
def test_a_commented_out_sampler_line_doesnt_hide_the_real_one():
    for comment in ("// uniform sampler2D old;\n", "/* uniform sampler2D old; */ "):
        material = comment + SAMPLE

        def setup(app, material=material):
            app.shader = kiln.Shader(material)
            app.texture = kiln.Texture()
            app.texture.upload(QUAD)
            app.shader["photo"] = app.texture

        def draw(app):
            with app.shader:
                kiln.rect(0, 0, 8, 8)

        pixels, _ = render(draw, setup, size=(8, 8))
        assert np.array_equal(pixels[0, 0, :3], [255, 0, 0]), comment


@pytest.mark.gpu
def test_shade_may_take_a_const_material():
    def draw(app):
        with app.shader:
            kiln.rect(0, 0, 8, 8)

    for signature in ("const Material m", "const in Material m", "in Material m"):
        material = f"vec4 shade({signature}) {{ return vec4(0.0, 1.0, 0.0, 1.0); }}"
        pixels, _ = render(draw, lambda app, s=material: setattr(app, "shader", kiln.Shader(s)))
        assert np.array_equal(pixels[4, 4, :3], [0, 255, 0]), signature


@pytest.mark.gpu
def test_errors_on_kilns_names_and_missing_braces_point_at_the_users_line():
    errors = {}
    sources = {
        "side": "vec2 side(vec2 p) { return p; }\nvec4 shade(Material m) { return m.color; }\n",
        "out_color": "vec4 out_color;\nvec4 shade(Material m) { return m.color; }\n",
        "brace": "float f(float x) { return x; }\nvec4 shade(Material m) {\n  return m.color;\n",
    }

    def setup(app):
        for name, source in sources.items():
            with pytest.raises(kiln.ShaderError) as caught:
                kiln.Shader(source)
            errors[name] = caught.value

    render(lambda app: None, setup)
    for name in ("side", "out_color"):
        assert errors[name].lines == [1]
        assert f"({name} is one of Kiln's names; rename yours)" in str(errors[name])
    brace = errors["brace"]
    assert brace.lines[0] == 2
    assert "line 2: this '{' is never closed; a '}' is missing" in str(brace)
    assert "Kiln's own code" not in str(brace)


# --- Reloading ---------------------------------------------------------------------------------


@pytest.mark.gpu
def test_a_failed_reload_keeps_the_working_material():
    red = "vec4 shade(Material m) { return vec4(1.0, 0.0, 0.0, 1.0); }"
    broken = "vec4 shade(Material m) { return vec4(nope); }"

    def draw(app):
        with pytest.raises(kiln.ShaderError, match="nope"):
            app.shader.load_material(broken)
        assert app.shader.loaded
        with app.shader:
            kiln.rect(0, 0, 8, 8)
            # Loading while active would silently end the shader: it raises instead.
            with pytest.raises(RuntimeError, match="the shader is active"):
                app.shader.load_material(red)
            kiln.rect(8, 0, 8, 8)  # still drawn with the material
        app.templates = len(app.renderer.pipelines._templates)

    pixels, app = render(draw, lambda app: setattr(app, "shader", kiln.Shader(red)), size=(16, 8))
    assert np.array_equal(pixels[4, 4, :3], [255, 0, 0])
    assert np.array_equal(pixels[4, 12, :3], [255, 0, 0])
    assert app.templates == LOAD_KINDS  # the material's; nothing of the broken one


@pytest.mark.gpu
def test_a_material_and_the_built_in_shaders_read_the_same_premultiplied_flag():
    # A plain texture whose pooled image is flagged premultiplied (the one flag, the slot's):
    # drawn plain and sampled by a material, both read (64, 0, 0, 128) as red 128 at half alpha.
    data = np.zeros((4, 4, 4), np.uint8)
    data[...] = (64, 0, 0, 128)

    def setup(app):
        app.texture = kiln.Texture()
        app.texture.upload(data)
        app.texture._slot.premultiplied = True
        app.shader = kiln.Shader(SAMPLE)
        app.shader["photo"] = app.texture

    def draw(app):
        kiln.fill(255)
        kiln.tint(255)
        app.texture.draw(0, 0)
        with app.shader:
            kiln.rect(4, 0, 4, 4)

    pixels, _ = render(draw, setup, size=(8, 4))
    plain, material = pixels[2, 2].astype(int), pixels[2, 6].astype(int)
    assert np.abs(plain - material).max() <= 1
    assert abs(plain[0] - 64) <= 1  # un-premultiplied: red 128 at half alpha; as straight, 32


# --- The Vbo variant compiles lazily ---------------------------------------------------------


def _templates(app, shader):
    """The batch kinds the renderer has compiled ``shader``'s material for."""
    return {kind for kind, program in app.renderer.pipelines._templates if program == shader._key}


@pytest.mark.gpu
def test_load_material_compiles_every_kind_but_the_vbo_variant_until_a_vbo_is_drawn():
    red = "vec4 shade(Material m) { return vec4(1.0, 0.0, 0.0, 1.0); }"
    seen = {}

    def setup(app):
        app.shader = kiln.Shader(red)
        app.vbo = kiln.Vbo(vertices=[(2, 2), (14, 2), (2, 14)])

    def draw(app):
        # Draws are batched: the Vbo draw of frame 0 compiles at the draw call.
        seen["frame 0" if kiln.clock.frame == 0 else "after"] = _templates(app, app.shader)
        with app.shader:
            app.vbo.draw()

    pixels, _ = render(draw, setup, size=(16, 16), frames=2)
    assert seen["frame 0"] == set(MATERIAL_KINDS) - {VBO}
    assert seen["after"] == set(MATERIAL_KINDS)
    assert np.array_equal(pixels[4, 4, :3], [255, 0, 0])  # the Vbo is drawn with it


@pytest.mark.gpu
def test_a_broken_material_still_raises_at_load_and_never_reaches_the_vbo_variant():
    broken = "vec4 shade(Material m) { return vec4(nope); }"

    def draw(app):
        with pytest.raises(kiln.ShaderError, match="nope"):
            kiln.Shader(broken)
        assert not any(kind == VBO for kind, _ in app.renderer.pipelines._templates)

    render(draw)


@pytest.mark.gpu
def test_a_vbo_variant_that_does_not_compile_raises_from_the_draw_call():
    red = "vec4 shade(Material m) { return vec4(1.0, 0.0, 0.0, 1.0); }"
    errors = []

    def setup(app):
        app.shader = kiln.Shader(red)
        app.vbo = kiln.Vbo(vertices=[(2, 2), (14, 2), (2, 14)])
        app.renderer = _state.renderer
        # The Vbo variant is the one kind that compiles after the load.
        app.renderer._vbo_vert = "#version 410 core\nvoid main() { nope; }\n"

    def draw(app):
        with app.shader:
            try:
                app.vbo.draw()
            except kiln.ShaderError as error:
                errors.append(error)
        assert not app.renderer.segments  # the failed draw left nothing to render

    render(draw, setup, size=(16, 16))  # the frame's end raises nothing
    assert len(errors) == 1 and "Vbos" in str(errors[0])


# --- A material's uniform names are its own on every kind ----------------


def _every_kind(app):
    """One 8x8 square per material kind, left to right: SDF, MESH, TEX, TMESH, VBO, in red."""
    kiln.fill(255, 0, 0)
    kiln.tint(255, 0, 0)
    kiln.rect(0, 0, 8, 8)
    with kiln.shape():
        kiln.vertices([(8, 0), (16, 0), (16, 8), (8, 8)])
    app.texture.draw(16, 0, 8, 8)
    with app.texture:
        app.mesh.draw()
    app.vbo.draw()


def _every_kind_setup(source, **uniforms):
    def setup(app):
        app.texture = kiln.Texture()
        app.texture.upload(QUAD)
        app.mesh = _quad_mesh(24, 0, 8, 8)
        app.vbo = kiln.Vbo(
            vertices=[(32, 0), (40, 0), (40, 8), (32, 8)], indices=[0, 1, 2, 0, 2, 3]
        )
        app.shader = kiln.Shader(source)
        for name, value in uniforms.items():
            app.shader[name] = value(app) if callable(value) else value

    def draw(app):
        with app.shader:
            _every_kind(app)

    return draw, setup


def _assert_every_kind(pixels, rgb):
    for x, kind in zip((4, 12, 20, 28, 36), ("SDF", "MESH", "TEX", "TMESH", "VBO"), strict=True):
        assert np.array_equal(pixels[4, x, :3], rgb), (kind, pixels[4, x])


# The names Kiln's own uniforms had before they became kiln_ names. None is in the source any
# more, so one stands for all: a name is the user's whatever it once was.
OLD_BUILT_IN_NAMES = [
    ("vec4 u_color", (0, 1, 0, 1), "u_color"),  # the user's value, not the current colour
]


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("declaration", "value", "use"),
    OLD_BUILT_IN_NAMES,
    ids=[case[0] for case in OLD_BUILT_IN_NAMES],
)
def test_a_material_uniform_named_like_a_built_in_one_is_the_users_on_every_kind(
    declaration, value, use
):
    name = declaration.split()[1]
    source = f"uniform {declaration};\nvec4 shade(Material m) {{ return {use}; }}\n"
    pixels, _ = render(*_every_kind_setup(source, **{name: value}), size=(40, 8))
    _assert_every_kind(pixels, [0, 255, 0])


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["u_tex"])
def test_a_material_sampler_named_like_a_built_in_one_loads_and_samples_on_every_kind(name):
    blue = np.zeros((2, 2, 4), np.uint8)
    blue[...] = (0, 0, 255, 255)

    def bound(app):
        app.blue = kiln.Texture()
        app.blue.upload(blue)
        return app.blue

    source = (
        f"uniform sampler2D {name};\nvec4 shade(Material m) {{ return texture({name}, m.uv); }}"
    )
    pixels, _ = render(*_every_kind_setup(source, **{name: bound}), size=(40, 8))
    _assert_every_kind(pixels, [0, 0, 255])


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("vec4 shade(Material m) { return vec4(nope); }", "nope"),
        ("uniform vec4 kiln_color;\nvec4 shade(Material m) { return kiln_color; }", "reserved"),
        ("uniform sampler2D kiln_tex;\nvec4 shade(Material m) { return m.color; }", "reserved"),
        ("uniform float a, kiln_size;\nvec4 shade(Material m) { return m.color; }", "reserved"),
        ("vec4 out_color;\nvec4 shade(Material m) { return m.color; }", "one of Kiln's names"),
        ("uniform vec3 v_color;\nvec4 shade(Material m) { return m.color; }", "Kiln's names"),
    ],
    ids=["undeclared", "kiln_ uniform", "kiln_ sampler", "kiln_ in a list", "out_color", "v_color"],
)
def test_a_broken_material_raises_at_load_material_and_then_draws_every_kind_with_the_old_one(
    source, message
):
    red = "vec4 shade(Material m) { return vec4(1.0, 0.0, 0.0, 1.0); }"
    draw, setup = _every_kind_setup(red)

    def load_then_draw(app):
        with pytest.raises(kiln.ShaderError, match=message):
            app.shader.load_material(source)
        draw(app)

    pixels, _ = render(load_then_draw, setup, size=(40, 8))
    _assert_every_kind(pixels, [255, 0, 0])


# --- Materials with meshes, wrap modes, mipmaps and Fbos ------------

UV = "vec4 shade(Material m) { return vec4(m.uv, 0.0, 1.0); }"


def _quad_mesh(x, y, w, h, uv=((0, 0), (1, 0), (1, 1), (0, 1))):
    return kiln.Mesh(
        vertices=[(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
        tex_coords=uv,
        indices=[0, 1, 2, 0, 2, 3],
    )


@pytest.mark.gpu
def test_a_material_on_a_textured_mesh_sees_its_texel_tint_and_uv():
    material = """
    uniform int mode;
    vec4 shade(Material m) {
        return mode == 0 ? vec4(m.uv, 0.0, 1.0) : vec4(m.color.gbr, m.color.a);
    }
    """

    def setup(app):
        app.shader = kiln.Shader(material)
        app.texture = kiln.Texture()
        app.texture.upload(QUAD)  # 2x2, inside a larger pooled image
        app.mesh = _quad_mesh(0, 0, 40, 40)
        app.small = _quad_mesh(44, 0, 20, 20)

    def draw(app):
        kiln.fill(255)
        kiln.tint(255)
        with app.shader, app.texture:
            app.shader["mode"] = 0
            app.mesh.draw()
            app.shader["mode"] = 1
            app.small.draw()

    pixels, _ = render(draw, setup)
    assert np.allclose(pixels[0, 0, :2] / 255, 0.0125, atol=0.01)
    assert np.allclose(pixels[39, 39, :2] / 255, 0.9875, atol=0.01)
    assert np.allclose(pixels[20, 10, :2] / 255, (10.5 / 40, 20.5 / 40), atol=0.01)
    # mode 1 swizzles the texel: the top-left red (255, 0, 0) becomes (0, 0, 255).
    assert np.array_equal(pixels[2, 46, :3], [0, 0, 255])


@pytest.mark.gpu
def test_a_repeat_texture_tiles_inside_a_material():
    material = """
    uniform sampler2D photo;
    uniform vec2 at;
    vec4 shade(Material m) { return texture(photo, at); }
    """

    def setup(app):
        app.shader = kiln.Shader(material)
        app.texture = kiln.Texture()
        app.texture.upload(np.repeat(np.repeat(QUAD, 4, 0), 4, 1))  # 8x8, four colours
        app.texture.filter = kiln.TextureFilter.NEAREST
        app.texture.wrap = kiln.TextureWrap.REPEAT
        app.shader["photo"] = app.texture

    def draw(app):
        with app.shader:
            app.shader["at"] = (1.25, 1.25)
            kiln.rect(0, 0, 8, 8)
            app.shader["at"] = (0.25, 0.25)
            kiln.rect(8, 0, 8, 8)
            app.shader["at"] = (1.75, 0.25)
            kiln.rect(16, 0, 8, 8)

    pixels, _ = render(draw, setup, size=(24, 8))
    assert tuple(pixels[4, 4]) == tuple(pixels[4, 12]) == (255, 0, 0, 255)
    assert tuple(pixels[4, 20]) == (0, 255, 0, 255)  # 1.75 tiles to 0.75: top-right


@pytest.mark.gpu
def test_material_uv_runs_top_left_first_on_wrapped_and_fbo_textures():
    def setup(app):
        app.shader = kiln.Shader(UV)
        app.wrapped = kiln.Texture()
        app.wrapped.wrap = kiln.TextureWrap.REPEAT
        app.wrapped.upload(QUAD)
        app.fbo = kiln.Fbo(2, 2)

    def draw(app):
        kiln.tint(255)
        with app.shader:
            app.wrapped.draw(0, 0, 40, 40)
            app.fbo.draw(44, 0, 20, 20)
            with app.fbo.texture:
                _quad_mesh(0, 44, 20, 20).draw()

    pixels, _ = render(draw, setup)
    for (y, x), (u, v) in {
        (0, 0): (0.0125, 0.0125),
        (39, 39): (0.9875, 0.9875),
        (1, 45): (0.075, 0.075),
        (18, 62): (0.925, 0.925),
        (45, 1): (0.075, 0.075),
        (62, 18): (0.925, 0.925),
    }.items():
        assert np.allclose(pixels[y, x, :2] / 255, (u, v), atol=0.012), (y, x)


@pytest.mark.gpu
def test_texture_lod_reads_a_mipmapped_images_level_one():
    # 4x4: each 2x2 block is one colour, so level 1 is one texel per block.
    image = np.repeat(np.repeat(QUAD, 2, 0), 2, 1).copy()
    image[0, 0] = (255, 255, 255, 255)  # level 0's top-left texel differs from its block
    material = """
    uniform sampler2D photo;
    uniform float lod;
    vec4 shade(Material m) { return textureLod(photo, vec2(0.125), lod); }
    """

    def setup(app):
        app.shader = kiln.Shader(material)
        app.texture = kiln.Texture()
        app.texture.upload(image)
        app.texture.filter = kiln.TextureFilter.NEAREST_MIPMAP_NEAREST
        app.shader["photo"] = app.texture

    def draw(app):
        with app.shader:
            app.shader["lod"] = 0.0
            kiln.rect(0, 0, 8, 8)
            app.shader["lod"] = 1.0
            kiln.rect(8, 0, 8, 8)

    pixels, _ = render(draw, setup, size=(16, 8))
    assert tuple(pixels[4, 4, :3]) == (255, 255, 255)  # level 0: the white texel
    # level 1 averages the top-left 2x2 block: three reds and the white.
    assert np.abs(pixels[4, 12, :3].astype(int) - (255, 64, 64)).max() <= 2


@pytest.mark.gpu
def test_a_material_inside_an_fbo_has_the_fbos_position_and_resolution_at_pixel_ratio_2():
    material = """
    uniform int which;
    vec4 shade(Material m) {
        return which == 0 ? vec4(m.position / 255.0, 0.0, 1.0)
                          : vec4(m.resolution / 255.0, 0.0, 1.0);
    }
    """

    def setup(app):
        app.shader = kiln.Shader(material)
        app.fbo = kiln.Fbo(100, 60)
        app.texture = kiln.Texture()
        app.texture.upload(np.full((2, 2, 4), 255, np.uint8))

    def draw(app):
        with app.fbo, app.shader:
            app.shader["which"] = 0
            kiln.rect(0, 0, 50, 60)
            app.texture.draw(50, 0, 25, 30)
            with app.texture:
                _quad_mesh(50, 30, 25, 30).draw()
            app.shader["which"] = 1
            with kiln.shape():
                kiln.vertices([(75, 0), (100, 0), (100, 60), (75, 60)])
        app.read = app.fbo.read()

    _, app = render(draw, setup, pixel_ratio=2)
    read = app.read.astype(int)
    # One unit per Fbo pixel, the pixel's centre, top-left first: on SDF, TEX and TMESH.
    for y, x in [(10, 5), (40, 30), (5, 60), (45, 70)]:
        assert np.abs(read[y, x, :2] - (x + 0.5, y + 0.5)).max() <= 1, (y, x)
    assert tuple(read[30, 90, :2]) == (100, 60)  # the Fbo's size, not the window's


@pytest.mark.gpu
def test_texel_fetch_on_an_fbo_texture_reads_its_top_left_first():
    material = """
    uniform sampler2D photo;
    uniform ivec2 at;
    vec4 shade(Material m) { return texelFetch(photo, at, 0); }
    """

    def setup(app):
        app.shader = kiln.Shader(material)
        app.fbo = kiln.Fbo(2, 2)
        app.fbo.texture.upload(QUAD)
        app.shader["photo"] = app.fbo

    def draw(app):
        with app.shader:
            for i, at in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
                app.shader["at"] = at
                kiln.rect(8 * i, 0, 8, 8)

    pixels, _ = render(draw, setup, size=(32, 8))
    for i, color in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]):
        assert tuple(pixels[4, 8 * i + 4, :3]) == color, i


@pytest.mark.gpu
def test_a_material_samples_an_fbo_texture_as_straight_alpha():
    material = """
    uniform sampler2D photo;
    vec4 shade(Material m) { return texture(photo, m.uv); }
    """

    def setup(app):
        app.shader = kiln.Shader(material)
        app.fbo = kiln.Fbo(8, 8)
        app.shader["photo"] = app.fbo

    def draw(app):
        kiln.background(255)
        with app.fbo:
            kiln.clear(0)
            kiln.fill(255, 0, 0, 128)  # stored premultiplied: (128, 0, 0, 128)
            kiln.rect(0, 0, 8, 8)
        kiln.fill(255)
        with app.shader:
            kiln.rect(0, 0, 8, 8)
            kiln.blend(kiln.Blend.REPLACE)  # data passes read it as stored
            kiln.rect(8, 0, 8, 8)

    pixels, _ = render(draw, setup, size=(16, 8))
    assert np.abs(pixels[4, 4].astype(int) - (255, 127, 127, 255)).max() <= 1  # as drawn directly
    assert np.abs(pixels[4, 12].astype(int) - (128, 0, 0, 128)).max() <= 1


@pytest.mark.gpu
def test_a_shader_sampling_the_fbo_being_drawn_into_raises():
    def setup(app):
        app.shader = kiln.Shader(SAMPLE)
        app.fbo = kiln.Fbo(8, 8)

    def draw(app):
        with app.fbo:
            with pytest.raises(ValueError, match="feedback loop"):
                app.shader["photo"] = app.fbo
        app.shader["photo"] = app.fbo  # fine outside it
        with app.fbo:
            with app.shader, pytest.raises(ValueError, match="feedback loop"):
                kiln.rect(0, 0, 4, 4)
        app.other = kiln.Fbo(8, 8)
        with app.other, app.shader:
            kiln.rect(0, 0, 4, 4)  # another Fbo may sample it
        app.state = _state.renderer.target_stack

    _, app = render(draw, setup)
    assert app.state == []


# --- Raw programs (Shader.load): a whole vertex + fragment program --------------------

RAW_VERT = """
in vec4 position;
in vec4 color;
uniform mat4 modelViewProjectionMatrix;
out vec4 v_color;
void main() {
    v_color = color;
    gl_Position = modelViewProjectionMatrix * position;
}
"""
RAW_FRAG = """
uniform vec4 globalColor;
in vec4 v_color;
out vec4 fragColor;
void main() {
    fragColor = v_color * globalColor;
}
"""
# Positions only, through the matrix; the fragment shader colours.
FLAT_VERT = """
in vec2 position;
uniform mat4 modelViewProjectionMatrix;
void main() {
    gl_Position = modelViewProjectionMatrix * vec4(position, 0.0, 1.0);
}
"""
TRIANGLE = [(8, 8), (56, 12), (12, 52)]


def raw_shader(vertex=RAW_VERT, fragment=RAW_FRAG):
    return kiln.Shader(vertex=vertex, fragment=fragment)


def flat(fragment_body, declarations=""):
    """A raw shader of FLAT_VERT and a fragment shader computing ``fragColor``."""
    fragment = f"{declarations}\nout vec4 fragColor;\nvoid main() {{\n{fragment_body}\n}}\n"
    return kiln.Shader(vertex=FLAT_VERT, fragment=fragment)


@pytest.mark.gpu
def test_a_raw_shader_draws_a_known_triangle():
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]

    def setup(app):
        app.vbo = kiln.Vbo(vertices=TRIANGLE, colors=colors)
        app.shader = raw_shader()

    def place():
        kiln.translate(32, 32)
        kiln.rotate(math.radians(20))
        kiln.scale(0.9, 1.1)
        kiln.translate(-32, -32)
        kiln.fill(255, 255, 255, 255)

    def builtin(app):
        place()
        app.vbo.draw()

    def raw(app):
        place()
        with app.shader:
            app.vbo.draw()

    expected, _ = render(builtin, setup)
    pixels, app = render(raw, setup)
    assert np.abs(pixels.astype(int) - expected.astype(int)).max() <= 1
    # A known triangle: its centroid is lit with all three colours, a corner is black.
    centre = pixels[24, 25]
    assert min(centre[:3]) > 40 and centre[3] == 255
    assert pixels[60, 60].tolist() == [0, 0, 0, 255]
    assert app.renderer.draw_calls == 1


@pytest.mark.gpu
def test_a_raw_shader_draws_the_vertex_colour_times_the_current_colour():
    def setup(app):
        app.vbo = kiln.Vbo(
            vertices=[(0, 0), (64, 0), (64, 64), (0, 64)], indices=[0, 1, 2, 0, 2, 3]
        )
        app.shader = raw_shader()

    def draw(app):
        kiln.tint(255, 128, 0)
        with app.shader:
            app.vbo.draw()  # no vertex colours: color reads white

    pixels, _ = render(draw, setup)
    assert np.abs(pixels[32, 32].astype(int) - (255, 128, 0, 255)).max() <= 1


@pytest.mark.gpu
@pytest.mark.parametrize("step", ["raw", "material"])
def test_raw_ping_pong_steps_of_x_plus_v_match_a_numpy_reference(step):
    # Non-square, every channel data, so a transpose, a flip or alpha handling shows.
    w, h = 16, 8
    rng = np.random.default_rng(7)
    x0 = rng.uniform(-1, 1, (h, w, 4)).astype(np.float32)
    v = rng.uniform(-1, 1, (h, w, 4)).astype(np.float32)
    raw_step = """
    uniform sampler2D x;
    uniform sampler2D v;
    uniform vec2 resolution;
    out vec4 next;
    void main() {
        ivec2 p = ivec2(gl_FragCoord.x, resolution.y - gl_FragCoord.y);  // top-left first
        next = texelFetch(x, p, 0) + texelFetch(v, p, 0);
    }
    """
    material_step = """
    uniform sampler2D x;
    uniform sampler2D v;
    vec4 shade(Material m) {
        ivec2 p = ivec2(m.position);
        return texelFetch(x, p, 0) + texelFetch(v, p, 0);
    }
    """

    def setup(app):
        f32 = kiln.TextureFormat.RGBA32F
        app.state = [kiln.Fbo(w, h, f32), kiln.Fbo(w, h, f32)]
        app.velocity = kiln.Fbo(w, h, f32)
        app.state[0].texture.upload(x0)
        app.velocity.texture.upload(v)
        if step == "raw":
            app.step = kiln.Shader(vertex=FLAT_VERT, fragment=raw_step)
            app.quad = kiln.Vbo(
                vertices=[(0, 0), (w, 0), (w, h), (0, h)], indices=[0, 1, 2, 0, 2, 3]
            )
        else:
            app.step = kiln.Shader(material_step)
        app.steps = []

    def draw(app):
        if kiln.clock.frame > 0:
            return
        for _ in range(3):
            src, dst = app.state
            app.step["x"] = src
            app.step["v"] = app.velocity
            with dst, app.step:
                kiln.blend(kiln.Blend.REPLACE)
                if step == "raw":
                    app.quad.draw()
                else:
                    kiln.rect(0, 0, w, h)
            app.state.reverse()
            app.steps.append(app.state[0].read())

    _, app = render(draw, setup, frames=2)
    reference = x0.copy()
    for got in app.steps:
        reference = reference + v
        np.testing.assert_allclose(got, reference, rtol=0, atol=1e-5)


@pytest.mark.gpu
def test_a_raw_shader_into_an_fbo_at_pixel_ratio_2():
    builtins = flat(
        "fragColor = vec4(resolution / 255.0, pixelRatio / 255.0, 1.0);",
        "uniform vec2 resolution; uniform float pixelRatio;",
    )

    def setup(app):
        app.vbo = kiln.Vbo(vertices=TRIANGLE)
        app.quad = kiln.Vbo(
            vertices=[(4, 4), (12, 4), (12, 12), (4, 12)], indices=[0, 1, 2, 0, 2, 3]
        )
        app.raw_fbo, app.builtin_fbo = kiln.Fbo(64, 40), kiln.Fbo(64, 40)
        app.shader = raw_shader()
        app.builtins = builtins

    def draw(app):
        kiln.fill(255, 200, 0)
        kiln.tint(255, 200, 0)
        with app.builtin_fbo:
            app.vbo.draw()
        with app.raw_fbo, app.shader:
            app.vbo.draw()
        app.raw = app.raw_fbo.read()
        app.builtin = app.builtin_fbo.read()
        with app.raw_fbo:
            kiln.clear(0)
            with app.builtins:
                app.quad.draw()
        app.inside = app.raw_fbo.read()
        with app.builtins:
            app.quad.draw()  # and in the window, at the window's density

    pixels, app = render(draw, setup, size=(40, 30), pixel_ratio=2)
    assert np.array_equal(app.raw, app.builtin)
    assert app.raw[20, 20].tolist() == [255, 200, 0, 255]
    # In the Fbo one unit is one pixel: the quad covers exactly pixels 4..11.
    lit = app.inside[..., 3] > 0
    assert lit[4:12, 4:12].all() and lit.sum() == 64
    assert app.inside[8, 8, :3].tolist() == [64, 40, 1]
    # In the window, units are points: pixels 8..23, resolution in pixels.
    assert pixels[16, 16, :3].tolist() == [80, 60, 2]
    assert pixels[7, 16, :3].tolist() == [0, 0, 0] and pixels[23, 23, 2] == 2


@pytest.mark.gpu
@pytest.mark.parametrize("mode", list(kiln.Blend))
def test_raw_shader_blend_modes_match_the_built_in_drawing(mode):
    shader_src = (
        FLAT_VERT,
        "uniform vec4 globalColor; out vec4 c; void main() { c = globalColor; }",
    )

    def setup(app):
        app.quad = kiln.Vbo(
            vertices=[(8, 8), (56, 8), (56, 56), (8, 56)], indices=[0, 1, 2, 0, 2, 3]
        )
        app.shader = kiln.Shader(vertex=shader_src[0], fragment=shader_src[1])

    def scene(app, raw):
        kiln.fill(90, 160, 220)
        kiln.rect(0, 0, 32, 64)
        kiln.blend(mode)
        kiln.tint(204, 102, 51, 128)
        if raw:
            with app.shader:
                app.quad.draw()
        else:
            app.quad.draw()

    expected, _ = render(lambda app: scene(app, False), setup)
    pixels, _ = render(lambda app: scene(app, True), setup)
    assert np.abs(pixels.astype(int) - expected.astype(int)).max() <= 1
    if mode != kiln.Blend.REPLACE:  # which writes the colour as is, on both
        assert not np.array_equal(pixels[32, 16], pixels[32, 48])


@pytest.mark.gpu
def test_a_raw_shader_draws_a_vbo_with_indices_and_ranges():
    def setup(app):
        verts = [(8, 8), (24, 8), (24, 24), (8, 24), (40, 40), (56, 40), (56, 56), (40, 56)]
        app.vbo = kiln.Vbo(vertices=verts, indices=[0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7])
        app.shader = flat("fragColor = vec4(1.0);")

    def draw(app):
        with app.shader:
            app.vbo.draw()
            kiln.translate(-32, 0)
            app.vbo.draw_elements(count=6, offset=6)  # the second quad, moved left

    pixels, _ = render(draw, setup)
    lit = pixels[..., 0] > 0
    expected = np.zeros_like(lit)
    expected[8:24, 8:24] = expected[40:56, 40:56] = expected[40:56, 8:24] = True
    assert np.array_equal(lit, expected)


@pytest.mark.gpu
def test_raw_uniforms_are_snapshotted_per_draw():
    def setup(app):
        app.quad = kiln.Vbo(
            vertices=[(0, 0), (16, 0), (16, 16), (0, 16)], indices=[0, 1, 2, 0, 2, 3]
        )
        app.shader = flat("fragColor = vec4(tint, 1.0);", "uniform vec3 tint;")

    def draw(app):
        with app.shader:
            for tint in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
                app.shader["tint"] = tint
                app.quad.draw()
                kiln.translate(20, 0)
            app.quad.draw()  # unchanged: the last value, no new segment
        app.segments = len(_state.renderer.segments)

    pixels, app = render(draw, setup)
    assert pixels[8, 8, :3].tolist() == [255, 0, 0]
    assert pixels[8, 28, :3].tolist() == [0, 255, 0]
    assert pixels[8, 48, :3].tolist() == [0, 0, 255]
    assert pixels[8, 62, :3].tolist() == [0, 0, 255]
    assert app.segments == 3  # the last draw joined the blue one's segment
    assert app.renderer.draw_calls == 4
    assert app.shader["tint"] == (0.0, 0.0, 1.0)


@pytest.mark.gpu
def test_a_raw_shader_sampling_the_fbo_being_drawn_into_raises():
    def setup(app):
        app.shader = flat("fragColor = texture(photo, vec2(0.5));", "uniform sampler2D photo;")
        app.fbo = kiln.Fbo(8, 8)
        app.quad = kiln.Vbo(vertices=[(0, 0), (8, 0), (8, 8)])

    def draw(app):
        with app.fbo, pytest.raises(ValueError, match="feedback loop"):
            app.shader["photo"] = app.fbo
        app.shader["photo"] = app.fbo
        with app.fbo, app.shader, pytest.raises(ValueError, match="feedback loop"):
            app.quad.draw()
        app.other = kiln.Fbo(8, 8)
        with app.other, app.shader:
            app.quad.draw()  # another Fbo may sample it
        app.stack = list(_state.renderer.target_stack)

    _, app = render(draw, setup)
    assert app.stack == []


@pytest.mark.gpu
def test_raw_texture_lookups_read_a_textures_own_pixels_top_left_first_as_stored():
    def setup(app):
        app.texture = kiln.Texture()
        app.texture.upload(QUAD)  # pooled: its pixels sit in a larger image
        app.fbo = kiln.Fbo(2, 2)
        with app.fbo:
            kiln.fill(255, 0, 0, 128)  # stored premultiplied: (128, 0, 0, 128)
            kiln.rect(0, 0, 2, 2)
        app.shader = flat(
            "ivec2 p = ivec2(gl_FragCoord.xy) / 8 % 2;"
            " fragColor = which == 0 ? texelFetch(photo, ivec2(p.x, 1 - p.y), 0)"
            " : which == 1 ? texture(photo, vec2(0.25 + 0.5 * p.x, 0.75 - 0.5 * p.y))"
            " : vec4(texelFetch(photo, ivec2(0), 0).rgb, 1.0);",
            "uniform sampler2D photo; uniform int which;",
        )
        app.quad = kiln.Vbo(
            vertices=[(0, 0), (16, 0), (16, 16), (0, 16)], indices=[0, 1, 2, 0, 2, 3]
        )

    def draw(app):
        with app.shader:
            app.shader["photo"] = app.texture
            for which in (0, 1):
                app.shader["which"] = which
                app.quad.draw()
                kiln.translate(16, 0)
            app.shader["photo"] = app.fbo
            app.shader["which"] = 2
            app.quad.draw()

    pixels, _ = render(draw, setup, size=(48, 16))
    for x0 in (0, 16):
        # 2x2 blocks of 8 points, top-left first: red, green / blue, yellow.
        assert pixels[4, x0 + 4, :3].tolist() == [255, 0, 0]
        assert pixels[4, x0 + 12, :3].tolist() == [0, 255, 0]
        assert pixels[12, x0 + 4, :3].tolist() == [0, 0, 255]
        assert pixels[12, x0 + 12, :3].tolist() == [255, 255, 0]
    # An Fbo's pixels as stored: premultiplied, not divided by alpha.
    assert np.abs(pixels[8, 40, :3].astype(int) - (128, 0, 0)).max() <= 1


@pytest.mark.gpu
def test_raw_built_in_uniforms_and_the_split_matrices():
    vertex = """
    in vec4 position;
    uniform mat4 modelViewMatrix;
    uniform mat4 projectionMatrix;
    void main() { gl_Position = projectionMatrix * modelViewMatrix * position; }
    """
    fragment = """
    uniform float time;
    uniform vec2 mouse;
    out vec4 c;
    void main() { c = vec4(mouse / 255.0, time > 0.05 ? 1.0 : 0.0, 1.0); }
    """

    def setup(app):
        kiln.clock.target_fps = 30
        app.vbo = kiln.Vbo(vertices=TRIANGLE)
        app.split = kiln.Shader(vertex=vertex, fragment=fragment)
        app.mvp = flat("fragColor = vec4(1.0);")

    def draw(app, shader):
        kiln.translate(40, 8)
        kiln.rotate(math.radians(30))
        kiln.scale(0.5)
        with getattr(app, shader):
            app.vbo.draw()

    split, _ = render(
        lambda app: draw(app, "split"), setup, frames=3, events=[(0, MouseMove(30, 12))]
    )
    whole, _ = render(lambda app: draw(app, "mvp"), setup)
    lit = split[..., 3] > 0
    assert np.array_equal(split[..., 2] > 0, whole[..., 0] > 0)  # the same coverage
    assert lit.any()
    assert split[split[..., 2] > 0][0, :3].tolist() == [30, 12, 255]


@pytest.mark.gpu
def test_a_raw_compile_error_names_the_users_line_and_stage():
    bad_vertex = "#version 330 core\nin vec4 position;\nvoid main() {\n    gl_Position = nope;\n}\n"
    bad_fragment = "out vec4 c;\nvoid main() {\n    vec3 k = vec3(1.0)\n    c = vec4(k, 1.0);\n}\n"
    errors = {}

    def setup(app):
        for name, (v, f) in {
            "vertex": (bad_vertex, RAW_FRAG),
            "fragment": (FLAT_VERT, bad_fragment),
            "link": (FLAT_VERT, RAW_FRAG),  # RAW_FRAG reads a v_color FLAT_VERT doesn't write
        }.items():
            with pytest.raises(kiln.ShaderError) as caught:
                kiln.Shader(vertex=v, fragment=f)
            errors[name] = caught.value

    render(lambda app: None, setup)
    e = errors["vertex"]
    assert e.lines == [4]
    assert str(e).startswith("Your shader's vertex shader doesn't compile:\n  line 4: ")
    assert "'nope'" in str(e) and "4 |     gl_Position = nope;" in str(e)
    e = errors["fragment"]
    assert e.lines == [4]
    assert "fragment shader doesn't compile" in str(e)
    assert "3 |     vec3 k = vec3(1.0)   <- missing ';' here?" in str(e)
    e = errors["link"]
    assert str(e).startswith("Your shader doesn't link") and "v_color" in str(e)


def test_raw_shaders_explain_unknown_attributes_and_uniforms():
    # Other inputs are named attributes (tests/test_mesh_attributes.py); a matrix isn't one.
    with pytest.raises(kiln.ShaderError, match=r"line 2: in mat3 wobble: .*split a mat3"):
        kiln.Shader(vertex="in vec4 position;\nin mat3 wobble;\nvoid main() {}", fragment=RAW_FRAG)
    with pytest.raises(kiln.ShaderError, match=r"line 1: position .*vec2, vec3 or vec4"):
        kiln.Shader(vertex="in float position;\nvoid main() {}", fragment=RAW_FRAG)
    with pytest.raises(kiln.ShaderError, match=r"location 0"):
        kiln.Shader(
            vertex="layout(location = 3) in vec4 position;\nvoid main() {}", fragment=RAW_FRAG
        )
    with pytest.raises(kiln.ShaderError, match=r"line 1: globalColor is .* vec4"):
        kiln.Shader(
            vertex=FLAT_VERT, fragment="uniform vec3 globalColor;\nout vec4 c;\nvoid main() {}"
        )
    with pytest.raises(kiln.ShaderError, match="no output"):
        kiln.Shader(vertex=FLAT_VERT, fragment="void main() {}")
    with pytest.raises(kiln.ShaderError, match="has no main"):
        kiln.Shader(vertex="in vec4 position;", fragment=RAW_FRAG)
    shader = flat("fragColor = vec4(k);", "uniform float k;")
    with pytest.warns(RuntimeWarning, match="declares no uniform 'kk'"):
        shader["kk"] = 1.0
    with pytest.raises(ValueError, match="modelViewProjectionMatrix is set by Kiln"):
        shader["modelViewProjectionMatrix"] = np.eye(4)
    shader["k"] = 0.5
    assert shader["k"] == 0.5


@pytest.mark.gpu
def test_a_shader_is_a_material_or_a_raw_program_not_both():
    with pytest.raises(TypeError, match="either a material or a raw program"):
        kiln.Shader(GRADIENT, vertex=FLAT_VERT, fragment=RAW_FRAG)
    with pytest.raises(TypeError, match="both a vertex and a fragment"):
        kiln.Shader(vertex=FLAT_VERT)
    errors = []

    def setup(app):
        app.shader = raw_shader()

    def draw(app):
        with app.shader:
            for call in (
                lambda: kiln.circle(10, 10, 5),
                lambda: kiln.text("hi", 4, 20),
                lambda: kiln.curve(0, 0, 10, 10, 20, 0, 30, 10),
            ):
                with pytest.raises(RuntimeError, match="raw shader") as caught:
                    call()
                errors.append(str(caught.value))
        kiln.circle(32, 32, 10)  # after end: built in again

    pixels, _ = render(draw, setup)
    assert len(errors) == 3 and "Vbos and Meshes" in errors[0]
    assert pixels[32, 32, 0] == 255


@pytest.mark.gpu
def test_a_raw_shader_draws_a_mesh_as_its_vbo_would():
    def setup(app):
        app.mesh = kiln.Mesh(vertices=TRIANGLE, colors=[(255, 0, 0), (0, 255, 0), (0, 0, 255)])
        app.vbo = kiln.Vbo(app.mesh)
        app.shader = raw_shader()

    def draw(app, what):
        with app.shader:
            if what == "wireframe":
                app.mesh.draw(wireframe=True)
            else:
                getattr(app, what).draw()

    via_vbo, _ = render(lambda app: draw(app, "vbo"), setup)
    via_mesh, _ = render(lambda app: draw(app, "mesh"), setup)
    wireframe, _ = render(lambda app: draw(app, "wireframe"), setup)
    assert np.array_equal(via_mesh, via_vbo)
    assert via_vbo[24, 25, :3].min() > 40
    # The wireframe: the outline only, as GPU lines.
    lit = wireframe[..., :3].max(axis=2) > 0
    assert (
        not lit[24, 25]
        and lit[8:13, 8].any()
        and lit.sum() < (via_vbo[..., :3].max(2) > 0).sum() / 4
    )


@pytest.mark.gpu
def test_a_texture_bound_with_bind_warns_once_under_a_raw_shader():
    def setup(app):
        app.texture = kiln.Texture()
        app.texture.upload(QUAD)
        app.vbo = kiln.Vbo(vertices=TRIANGLE)
        app.shader = raw_shader()

    def draw(app):
        with app.texture, app.shader:
            app.vbo.draw()
            app.vbo.draw()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        render(draw, setup, frames=2)
    messages = [str(w.message) for w in caught if "raw shader" in str(w.message)]
    assert len(messages) == 1 and "shader['name'] = texture" in messages[0]


@pytest.mark.gpu
def test_raw_load_takes_sources_or_files_and_reloads(tmp_path):
    (tmp_path / "flat.vert").write_text(FLAT_VERT)
    (tmp_path / "red.frag").write_text("out vec4 c;\nvoid main() { c = vec4(1.0, 0.0, 0.0, 1.0); }")

    def setup(app):
        app.vbo = kiln.Vbo(vertices=[(0, 0), (64, 0), (0, 64)])
        app.shader = kiln.Shader(GRADIENT)
        app.shader.load(str(tmp_path / "flat.vert"), tmp_path / "red.frag")  # file names

    def draw(app):
        with app.shader:
            app.vbo.draw()

    pixels, app = render(draw, setup)
    assert pixels[8, 8, :3].tolist() == [255, 0, 0]
    assert app.shader.loaded
    with pytest.raises(FileNotFoundError):
        app.shader.load("missing.vert", "missing.frag")


# --- GPGPU: the particle step and draw at scale ------------------------------------

PARTICLES_STEP = """
uniform sampler2D state;
vec4 shade(Material m) {
    vec4 s = texelFetch(state, ivec2(m.position), 0);   // x, y, vx, vy
    s.xy += s.zw;
    s.xy = mod(s.xy, vec2(640.0, 480.0));
    return s;
}
"""
PARTICLES_VERT = """
uniform sampler2D state;
uniform mat4 modelViewProjectionMatrix;
out vec4 v_color;
void main() {
    ivec2 size = textureSize(state, 0);
    vec4 s = texelFetch(state, ivec2(gl_VertexID % size.x, gl_VertexID / size.x), 0);
    gl_Position = modelViewProjectionMatrix * vec4(s.xy, 0.0, 1.0);
    gl_PointSize = 2.0;
    v_color = vec4(0.3, 0.6, 1.0, 0.25);
}
"""
PARTICLES_FRAG = """
in vec4 v_color;
out vec4 c;
void main() { c = v_color; }
"""


@pytest.mark.gpu
@pytest.mark.perf
def test_raw_gpgpu_250k_particles_step_and_draw_within_a_frame():
    import time

    side = 500  # 250,000 particles
    rng = np.random.default_rng(3)
    state = np.empty((side, side, 4), np.float32)
    state[..., 0] = rng.uniform(0, 640, (side, side))
    state[..., 1] = rng.uniform(0, 480, (side, side))
    state[..., 2:] = rng.normal(0, 1, (side, side, 2))
    times = []

    class Particles(kiln.App):
        def setup(self):
            f32 = kiln.TextureFormat.RGBA32F
            self.state = [kiln.Fbo(side, side, f32), kiln.Fbo(side, side, f32)]
            self.state[0].texture.upload(state)
            self.step = kiln.Shader(PARTICLES_STEP)
            self.render = kiln.Shader(vertex=PARTICLES_VERT, fragment=PARTICLES_FRAG)
            self.points = kiln.Vbo(
                vertices=np.zeros((side * side, 2)), mode=kiln.PrimitiveMode.POINTS
            )

        def draw(self):
            start = time.perf_counter()
            kiln.background(0)
            src, dst = self.state
            self.step["state"] = src
            with dst, self.step:
                kiln.blend(kiln.Blend.REPLACE)
                kiln.rect(0, 0, side, side)
            self.state.reverse()
            kiln.blend(kiln.Blend.ADD)
            self.render["state"] = self.state[0]
            with self.render:
                self.points.draw()
            _state.renderer.read_region(0, 0, 1, 1)  # waits for the GPU
            times.append(time.perf_counter() - start)

    pixels = render_frames(Particles(), frames=60, size=(640, 480))
    frame_ms = 1000 * float(np.median(times[20:]))
    print(f"250k particles, step + draw: median {frame_ms:.2f} ms")
    assert frame_ms < 16.7
    assert pixels[..., 2].mean() > 20  # the particles are there


@pytest.mark.gpu
@pytest.mark.slow
def test_raw_draws_with_churned_vbos_meshes_fbos_and_shaders_build_and_leak_nothing():
    rng = np.random.default_rng(5)
    samples = []

    def setup(app):
        app.shader = raw_shader()
        app.step = kiln.Shader(vertex=FLAT_VERT, fragment=PING_PONG_STEP)

    def draw(app):
        r = app.renderer
        n = int(rng.choice([30, 300, 3000]))
        xy = rng.uniform(0, 64, (n * 3, 2))
        vbo = kiln.Vbo(vertices=xy, colors=rng.uniform(0, 255, (n * 3, 3)))
        mesh = kiln.Mesh(vertices=xy[:30])
        fbos = [kiln.Fbo(16, 8, kiln.TextureFormat.RGBA32F) for _ in range(2)]
        quad = kiln.Vbo(vertices=[(0, 0), (16, 0), (16, 8), (0, 8)], indices=[0, 1, 2, 0, 2, 3])
        with app.shader:
            vbo.draw()
            mesh.draw()
        for _ in range(2):
            app.step["x"] = fbos[0]
            with fbos[1], app.step:
                kiln.blend(kiln.Blend.REPLACE)
                quad.draw()
            fbos.reverse()
        temp = kiln.Shader(vertex=FLAT_VERT, fragment=PING_PONG_STEP)  # dropped each frame
        with temp:
            quad.draw()
        frame = kiln.clock.frame
        if frame in (20, 299):
            gc.collect()
            samples.append((r.pipelines.builds - frame, len(r.pipelines), len(r.ctx.gc())))
        if frame in (20, 299):
            samples.append(("vbo", r.vbos.created, r.textures.created))

    render(draw, setup, frames=300)
    (b0, p0, o0), (_, v0, t0), (b1, p1, o1), (_, v1, t1) = samples
    # One temporary shader a frame builds its own pipeline (its own program), nothing else.
    assert b1 == b0 and p1 == p0 and o1 == o0
    assert (v1, t1) == (v0, t0)


PING_PONG_STEP = """
uniform sampler2D x;
uniform vec2 resolution;
out vec4 next;
void main() {
    next = texelFetch(x, ivec2(gl_FragCoord.x, resolution.y - gl_FragCoord.y), 0) + 1.0;
}
"""


# --- Raw programs (attributes, GPGPU mapping, built-ins, errors) -----

# The documented locations, written out: normal at 2 and texcoord at 3.
ATTRIBUTES_VERT = """
in vec2 position;
layout(location = 2) in vec3 normal;
layout(location = 3) in vec2 texcoord;
uniform mat4 modelViewProjectionMatrix;
out vec3 vn;
out vec2 vt;
void main() {
    vn = normal;
    vt = texcoord;
    gl_Position = modelViewProjectionMatrix * vec4(position, 0.0, 1.0);
}
"""
ATTRIBUTES_FRAG = """
in vec3 vn;
in vec2 vt;
out vec4 c;
void main() { c = vec4(vt, vn.z * 0.5, 1.0); }
"""


@pytest.mark.gpu
def test_raw_texcoord_and_normal_bind_to_their_attributes_and_default_without_data():
    quad = [(0, 0), (64, 0), (64, 64), (0, 64)]

    def setup(app):
        app.shader = kiln.Shader(vertex=ATTRIBUTES_VERT, fragment=ATTRIBUTES_FRAG)
        app.with_uv = kiln.Vbo(
            vertices=quad, tex_coords=[(0, 0), (1, 0), (1, 1), (0, 1)], indices=[0, 1, 2, 0, 2, 3]
        )
        app.without_uv = kiln.Vbo(vertices=quad, indices=[0, 1, 2, 0, 2, 3])

    def draw(app):
        with app.shader:
            app.with_uv.draw()

    def draw_without(app):
        with app.shader:
            app.without_uv.draw()

    pixels, _ = render(draw, setup)
    # uv (0.758, 0.258) at the centre of pixel (48, 16); the normal defaults to (0, 0, 1),
    # so blue is 0.5.
    assert np.abs(pixels[16, 48, :3].astype(int) - (193, 66, 128)).max() <= 1
    pixels, _ = render(draw_without, setup)
    assert np.abs(pixels[16, 48, :3].astype(int) - (0, 0, 127)).max() <= 1  # texcoord (0, 0)


@pytest.mark.gpu
def test_raw_vertex_id_maps_to_texels_row_by_row_and_padding_texels_draw_nothing():
    w, h, n = 7, 5, 30  # 35 texels, 30 particles: the last row is padded
    vertex = """
    uniform sampler2D state;
    uniform mat4 modelViewProjectionMatrix;
    void main() {
        ivec2 size = textureSize(state, 0);
        vec4 s = texelFetch(state, ivec2(gl_VertexID % size.x, gl_VertexID / size.x), 0);
        gl_Position = modelViewProjectionMatrix * vec4(s.xy, 0.0, 1.0);
        gl_PointSize = 1.0;
    }
    """
    points = np.stack(np.meshgrid(np.arange(8, 56, 2), np.arange(8, 40, 4)), -1).reshape(-1, 2)[:n]

    def setup(app):
        texels = np.zeros((h * w, 4), np.float32)
        texels[:n, :2] = points + 0.5
        texels[n:, :2] = 60.5  # the padding texels, which no vertex reads
        app.state = kiln.Fbo(w, h, kiln.TextureFormat.RGBA32F)
        app.state.texture.upload(texels.reshape(h, w, 4))
        app.shader = kiln.Shader(
            vertex=vertex, fragment="out vec4 c;\nvoid main() { c = vec4(1.0); }"
        )
        app.vbo = kiln.Vbo(vertices=np.zeros((n, 2)), mode=kiln.PrimitiveMode.POINTS)

    def draw(app):
        app.shader["state"] = app.state
        with app.shader:
            app.vbo.draw()

    pixels, _ = render(draw, setup)
    lit = {(int(x), int(y)) for y, x in np.argwhere(pixels[..., 0] > 128)}
    assert len(lit) == n
    assert lit == {(int(x), int(y)) for x, y in points}


@pytest.mark.gpu
def test_raw_unpremultiply_gives_back_straight_alpha_for_an_fbo_under_alpha_blending():
    def setup(app):
        app.fbo = kiln.Fbo(8, 8)
        with app.fbo:
            kiln.fill(255, 0, 0, 128)  # stored premultiplied: (128, 0, 0, 128)
            kiln.rect(0, 0, 8, 8)
        decl = "uniform sampler2D photo; uniform vec2 resolution;"
        uv = "gl_FragCoord.xy / resolution"
        app.raw = flat(f"fragColor = texture(photo, {uv});", decl)
        app.fixed = flat(f"fragColor = kiln_unpremultiply(texture(photo, {uv}));", decl)
        app.quad = kiln.Vbo(
            vertices=[(0, 0), (64, 0), (64, 64), (0, 64)], indices=[0, 1, 2, 0, 2, 3]
        )

    def draw(app):
        kiln.background(255)
        for shader, x in ((app.raw, 0), (app.fixed, 32)):
            with kiln.transform():
                kiln.translate(x, 0)
                kiln.scale(0.5, 1)
                with shader:
                    shader["photo"] = app.fbo
                    app.quad.draw()

    pixels, _ = render(draw, setup)
    assert np.abs(pixels[32, 48, :3].astype(int) - (255, 127, 127)).max() <= 1
    assert np.abs(pixels[32, 16, :3].astype(int) - (191, 127, 127)).max() <= 1  # as stored: darker


@pytest.mark.gpu
def test_raw_unpremultiply_is_in_the_vertex_stage_too():
    vertex = """
    uniform sampler2D state;
    uniform mat4 modelViewProjectionMatrix;
    out vec4 v;
    void main() {
        v = kiln_unpremultiply(texelFetch(state, ivec2(0), 0));
        gl_Position = modelViewProjectionMatrix * vec4(32.0, 32.0, 0.0, 1.0);
        gl_PointSize = 4.0;
    }
    """
    fragment = "in vec4 v;\nout vec4 c;\nvoid main() { c = vec4(v.rgb, 1.0); }"

    def setup(app):
        app.fbo = kiln.Fbo(2, 2)
        with app.fbo:
            kiln.fill(0, 0, 255, 128)
            kiln.rect(0, 0, 2, 2)
        app.shader = kiln.Shader(vertex=vertex, fragment=fragment)
        app.vbo = kiln.Vbo(vertices=[(0, 0)], mode=kiln.PrimitiveMode.POINTS)

    def draw(app):
        app.shader["state"] = app.fbo
        with app.shader:
            app.vbo.draw()

    pixels, _ = render(draw, setup)
    assert np.abs(pixels[32, 32, :3].astype(int) - (0, 0, 255)).max() <= 1


@pytest.mark.gpu
def test_a_user_set_kiln_built_in_wins_and_the_ones_you_leave_alone_are_still_filled():
    everything = flat(
        "fragColor = vec4(time, mouse.x, resolution.x / 100.0, 1.0);",
        "uniform float time; uniform vec2 mouse; uniform vec2 resolution;",
    )
    partly = flat(
        "fragColor = vec4(time, resolution.x / 256.0, pixelRatio / 2.0, 1.0);",
        "uniform float time; uniform vec2 resolution; uniform float pixelRatio;",
    )

    def setup(app):
        app.vbo = kiln.Vbo(
            vertices=[(0, 0), (64, 0), (0, 64), (64, 64)], indices=[0, 1, 2, 1, 3, 2]
        )

    def draw(app):
        everything["time"] = 0.25
        everything["mouse"] = (0.5, 0.0)
        everything["resolution"] = (50.0, 10.0)
        partly["time"] = 0.5
        for shader in (everything, partly):
            with shader:
                app.vbo.draw()
            kiln.translate(64, 0)

    pixels, _ = render(draw, setup, size=(128, 64), frames=3, pixel_ratio=2)
    # Set by the user: 0.25, 0.5 and 50 / 100. Left to Kiln: 256 pixels wide, ratio 2.
    assert np.abs(pixels[64, 64].astype(int) - (64, 128, 128, 255)).max() <= 1
    assert np.abs(pixels[64, 192].astype(int) - (128, 255, 255, 255)).max() <= 1


@pytest.mark.gpu
def test_a_built_in_declared_with_another_type_is_yours_and_kiln_leaves_it_alone():
    shader = flat("fragColor = vec4(resolution, 1.0);", "uniform vec3 resolution;")

    def setup(app):
        app.shader = shader
        app.vbo = kiln.Vbo(
            vertices=[(0, 0), (64, 0), (0, 64), (64, 64)], indices=[0, 1, 2, 1, 3, 2]
        )

    def draw(app):
        with app.shader:
            app.vbo.draw()

    shader["resolution"] = (0.2, 0.4, 0.6)
    pixels, _ = render(draw, setup)
    assert np.abs(pixels[32, 32, :3].astype(int) - (51, 102, 153)).max() <= 1
    assert shader["resolution"] == pytest.approx((0.2, 0.4, 0.6))


@pytest.mark.parametrize(
    "name",
    [
        "modelViewProjectionMatrix",
        "modelViewMatrix",
        "projectionMatrix",
        "textureMatrix",
        "globalColor",
    ],
)
def test_the_of_built_in_uniforms_still_refuse_user_writes_and_other_types(name):
    types = {"globalColor": "vec4"}
    declared = types.get(name, "mat4")
    shader = flat("fragColor = vec4(1.0);", f"uniform {declared} {name};")
    with pytest.raises(ValueError, match=f"{name} is set by Kiln"):
        shader[name] = np.eye(4) if declared == "mat4" else (1, 1, 1, 1)
    wrong = "float"
    with pytest.raises(kiln.ShaderError, match=f"line 1: {name} is .* {declared}"):
        flat("fragColor = vec4(1.0);", f"uniform {wrong} {name};")


@pytest.mark.gpu
def test_raw_texture_matrix_is_identity():
    shader = flat(
        "fragColor = vec4(textureMatrix[0][0], textureMatrix[1][1], textureMatrix[3][0],"
        " textureMatrix[3][3]);",
        "uniform mat4 textureMatrix;",
    )

    def setup(app):
        app.shader = shader
        app.vbo = kiln.Vbo(
            vertices=[(0, 0), (64, 0), (0, 64), (64, 64)], indices=[0, 1, 2, 1, 3, 2]
        )

    def draw(app):
        with app.shader:
            app.vbo.draw()

    pixels, _ = render(draw, setup)
    assert pixels[32, 32].tolist() == [255, 255, 0, 255]


def test_raw_load_refuses_an_empty_string_and_hints_at_a_misread_path():
    with pytest.raises(ValueError, match="empty"):
        kiln.Shader(vertex="", fragment=RAW_FRAG)
    with pytest.raises(FileNotFoundError, match=r"if this is GLSL, it needs a main\(\)") as caught:
        kiln.Shader(vertex="gl_Position = vec4(0.0)", fragment=RAW_FRAG)
    assert "pass Path(...)" in str(caught.value)


@pytest.mark.gpu
def test_a_failed_old_style_shader_says_kiln_compiles_as_330_core():
    old = "#version 120\nattribute vec4 position;\nvoid main() { gl_Position = position; }\n"
    newer = "#version 330 core\nattribute vec4 position;\nvoid main() { gl_Position = position; }\n"
    errors = {}

    def setup(app):
        for name, vertex in (("old", old), ("new", newer), ("none", newer.split("\n", 1)[1])):
            with pytest.raises(kiln.ShaderError) as caught:
                kiln.Shader(vertex=vertex, fragment=RAW_FRAG)
            errors[name] = str(caught.value)

    render(lambda app: None, setup)
    assert "compiles as #version 330 core" in errors["old"]
    assert "`in`/`out`" in errors["old"] and "attribute" in errors["old"]
    assert "compiles as #version 330 core" not in errors["new"]
    assert "compiles as #version 330 core" not in errors["none"]


ARRAYS = "uniform float arr[8]; uniform vec3 v3; uniform int n; uniform float f;"
ARRAYS += " vec4 shade(Material m) { return vec4(f + v3.x + float(n) + arr[1], 0.0, 0.0, 1.0); }"


@pytest.mark.gpu
def test_numpy_uniform_values_equal_the_same_numbers_as_a_tuple():
    def setup(app):
        s = kiln.Shader(ARRAYS)
        numbers = (0.25, 0.5, 0.75, 1.5)
        for name, values in (("arr", numbers), ("v3", numbers[:3])):
            s[name] = values
            from_tuple = s._state.values[name]
            s[name] = tuple(v + 1 for v in values)  # something else in between
            s[name] = np.array(values, np.float32)
            assert s._state.values[name] == from_tuple, name
            s[name] = np.array(values, np.float64)  # another dtype takes the general path
            assert s._state.values[name] == from_tuple, name
            assert s[name] == values
        app.ok = True

    _, app = render(lambda app: None, setup)
    assert app.ok


@pytest.mark.gpu
def test_an_unchanged_value_is_not_stored_again_and_a_changed_one_is(monkeypatch):
    changes = []
    write = kiln.Shader._writable_state

    def counting(self):
        changes.append(1)
        return write(self)

    monkeypatch.setattr(kiln.Shader, "_writable_state", counting)

    def setup(app):
        s = kiln.Shader(ARRAYS)
        s["v3"] = (0.1, 0.2, 0.3)
        s["arr"] = (1.0, 2.0)
        s["n"] = 3
        assert len(changes) == 3
        packed = s._state.values["v3"]
        for _ in range(3):
            s["v3"] = (0.1, 0.2, 0.3)
            s["arr"] = (1.0, 2.0)
            s["n"] = 3
        assert len(changes) == 3 and s._state.values["v3"] is packed
        s["v3"] = (0.1, 0.2, 0.4)
        s["arr"] = (1.0, 2.5)
        s["n"] = 4
        assert len(changes) == 6
        assert s["v3"] == pytest.approx((0.1, 0.2, 0.4)) and s["n"] == 4
        s["f"] = 0.0  # a zero is always packed: -0.0 == 0.0 but differs on the GPU
        s["f"] = -0.0
        assert s._state.values["f"] == np.float32(-0.0).tobytes()
        app.ok = True

    _, app = render(lambda app: None, setup)
    assert app.ok


@pytest.mark.gpu
@pytest.mark.kiln_messages
def test_bad_values_still_raise_after_good_ones_were_set():
    def setup(app):
        s = kiln.Shader(ARRAYS)
        s["v3"] = (0.1, 0.2, 0.3)
        s["n"] = 3
        with pytest.raises(ValueError, match="v3 is a vec3, so it needs 3 values, got 2"):
            s["v3"] = (0.1, 0.2)
        with pytest.raises(ValueError, match="v3 is a vec3, so it needs 3 values, got 2"):
            s["v3"] = np.zeros(2, np.float32)
        with pytest.raises(TypeError, match="n is a int; it needs whole numbers"):
            s["n"] = 1.5
        with pytest.raises(ValueError, match="n is a int, -2147483648 to 2147483647"):
            s["n"] = 2**40
        s["n"] = 3.0  # a whole float is fine for an int
        assert s["n"] == 3 and s["v3"] == pytest.approx((0.1, 0.2, 0.3))
        app.ok = True

    _, app = render(lambda app: None, setup)
    assert app.ok


@pytest.mark.gpu
def test_a_tuple_with_a_numpy_scalar_changed_in_place_is_sent_again():
    def setup(app):
        s = kiln.Shader(PROBE)
        a = np.array(2.0)
        s["v2"] = (1.0, a)
        a[...] = 3.0
        s["v2"] = (1.0, a)  # the same tuple, its scalar changed: not skipped as unchanged
        app.got = s["v2"]

    _, app = render(lambda app: None, setup)
    assert app.got == pytest.approx((1.0, 3.0))
