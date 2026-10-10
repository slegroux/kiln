"""Shader materials: shade() on every kind of drawing, uniforms, textures, errors, caching."""

import gc
import warnings

import numpy as np
import pytest
from PIL import Image as PILImage

import kiln
from kiln import _state
from kiln.graphics.renderer import MATERIAL_KINDS
from kiln.testing import MouseMove, render_frames

pytestmark = pytest.mark.gpu

# Red to blue across the shape, left to right; the colour's alpha is kept.
GRADIENT = """
vec4 shade(Material m) {
    return vec4(1.0 - m.uv.x, 1.0, m.uv.x, m.color.a);
}
"""


class Sketch(kiln.App):
    """Runs ``fn`` inside draw on a black background and keeps the renderer."""

    def __init__(self, fn, setup=None):
        self.fn = fn
        self._setup = setup
        self.renderer = None

    def setup(self):
        if self._setup:
            self._setup(self)

    def draw(self):
        kiln.background(0)
        self.renderer = _state.renderer
        self.fn(self)


def render(fn, setup=None, size=(64, 64), frames=1, **kwargs):
    app = Sketch(fn, setup)
    pixels = render_frames(app, frames=frames, size=size, **kwargs)
    return pixels, app


def with_shader(source, fn):
    """A setup that loads ``source`` into ``app.shader``, and a draw that runs ``fn`` in it."""

    def setup(app):
        app.shader = kiln.Shader(source)

    def draw(app):
        with app.shader:
            fn(app)

    return draw, setup


# --- shade() on every kind ------------------------------------------------------


def test_a_gradient_material_on_a_circle_keeps_its_anti_aliased_edge():
    def circle(app):
        kiln.draw_circle(32.3, 31.7, 20)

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


def test_material_uv_spans_each_shape_kind_top_left_to_bottom_right():
    uv = "vec4 shade(Material m) { return vec4(m.uv, 0.0, 1.0); }"

    def shapes(app):
        kiln.draw_rectangle(4, 4, 40, 20)
        kiln.draw_ellipse(80, 14, 40, 20)
        kiln.draw_triangle(4, 40, 44, 40, 4, 60)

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


def test_materials_apply_to_custom_shapes_text_and_images():
    # Everything turns orange, keeping its own alpha (coverage).
    orange = "vec4 shade(Material m) { return vec4(1.0, 0.5, 0.0, m.color.a); }"
    texture_pixels = np.full((8, 8, 4), (0, 0, 255, 255), np.uint8)

    def setup(app):
        app.shader = kiln.Shader(orange)
        app.texture = kiln.Texture()
        app.texture.load_data(texture_pixels)

    def draw(app):
        with app.shader:
            kiln.begin_shape()
            kiln.vertex(4, 4)
            kiln.vertex(28, 4)
            kiln.vertex(16, 28)
            kiln.end_shape()
            app.texture.draw(36, 4, 24, 24)
            kiln.draw_bitmap_string("M", 4, 40)

    pixels, app = render(draw, setup)
    assert app.renderer.draw_calls == 3  # mesh, image, text: one draw each
    assert np.array_equal(pixels[10, 16, :3], [255, 128, 0])
    assert np.array_equal(pixels[16, 48, :3], [255, 128, 0])
    glyph = pixels[30:40, 4:12]  # the text sits on its baseline, y = 40
    lit = glyph[glyph[..., 0] > 0]
    assert (
        lit.size and np.all(lit[:, 0] == 255) and np.all(np.abs(lit[:, 1].astype(int) - 128) <= 1)
    )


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
        app.texture.load_data(pixels4)

    def draw(app):
        kiln.set_color(255, 255, 255)
        with app.shader:
            app.shader["mode"] = 0
            app.texture.draw(0, 0, 40, 40)
            app.shader["mode"] = 1
            kiln.set_color(255, 255, 255, 255)
            app.texture.draw(44, 0, 20, 20)

    pixels, _ = render(draw, setup)
    assert np.allclose(pixels[0, 0, :2] / 255, 0.0125, atol=0.01)
    assert np.allclose(pixels[39, 39, :2] / 255, 0.9875, atol=0.01)
    assert np.allclose(pixels[20, 10, :2] / 255, (10.5 / 40, 20.5 / 40), atol=0.01)
    # mode 1 swizzles the texel: red (255, 0, 0) becomes (0, 0, 255).
    assert np.array_equal(pixels[1, 45, :3], [0, 0, 255])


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
                kiln.draw_rectangle(x, 0, 16, 48)

    def setup(app):
        kiln.set_frame_rate(30)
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


def test_disabled_blending_writes_the_material_colour_with_crisp_edges():
    material = "vec4 shade(Material m) { return vec4(0.2, 0.4, 0.6, 0.5); }"

    def draw(app):
        kiln.disable_blend_mode()
        with app.shader:
            kiln.draw_circle(32.3, 31.7, 20)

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


def test_uniforms_of_every_type_and_arity_reach_the_gpu():
    def draw(app):
        with app.shader:
            for which, (name, values, _) in enumerate(UNIFORMS):
                app.shader.set_uniform(name, *values)
                app.shader["which"] = which
                kiln.draw_rectangle(which * 8, 0, 8, 8)

    pixels, app = render(
        draw, lambda app: setattr(app, "shader", kiln.Shader(PROBE)), size=(112, 8)
    )
    for which, (name, _, expected) in enumerate(UNIFORMS):
        got = pixels[4, which * 8 + 4]
        assert np.abs(got.astype(int) - expected).max() <= 1, (name, got, expected)
    assert app.renderer.draw_calls == len(UNIFORMS)


def test_flat_matrix_values_are_glsl_column_order_and_reads_give_them_back():
    def draw(app):
        with app.shader:
            app.shader["which"] = 11
            app.shader.set_uniform("m3", *np.ravel(M3.T))  # columns, as GLSL lists them
            kiln.draw_rectangle(0, 0, 8, 8)
            app.values = (app.shader["m3"], app.shader["v2"], app.shader["b1"], app.shader["which"])

    def setup(app):
        app.shader = kiln.Shader(PROBE)
        app.shader["v2"] = (0.25, 0.5)
        app.shader["b1"] = 1

    pixels, app = render(draw, setup, size=(8, 8))
    assert np.abs(pixels[4, 4, :3].astype(int) - (26, 102, 179)).max() <= 1
    m3, v2, b1, which = app.values
    assert np.allclose(m3, np.ravel(M3.T)) and v2 == (0.25, 0.5) and b1 is True and which == 11


def test_bad_uniform_values_raise_clear_errors():
    def setup(app):
        s = kiln.Shader(PROBE)
        with pytest.raises(ValueError, match="v3 is a vec3, so it needs 3 values, got 2"):
            s.set_uniform("v3", 1.0, 2.0)
        with pytest.raises(ValueError, match=r"float\[3\], so it needs a multiple of 1, up to 3"):
            s.set_uniform("arr", [1, 2, 3, 4])
        with pytest.raises(TypeError, match="i1 is a int; it needs whole numbers"):
            s.set_uniform("i1", 1.5)
        with pytest.raises(TypeError, match="needs numbers"):
            s.set_uniform("f", "red")
        with pytest.raises(ValueError, match="negative"):
            s.set_uniform("u1", -1)
        # Out of 32 bits: an error, not a silent wrap (2**40 would be stored as 0).
        with pytest.raises(ValueError, match=r"i1 is a int, -2147483648 to 2147483647"):
            s.set_uniform("i1", 2**40)
        with pytest.raises(ValueError, match="2147483647"):
            s.set_uniform("i2", 1, np.int64(2**31))
        with pytest.raises(ValueError, match="u1 is a uint, 0 to 4294967295"):
            s.set_uniform("u1", 2**32)
        s.set_uniform("u1", 2**32 - 1)
        s.set_uniform("i1", -(2**31))
        with pytest.raises(KeyError):
            s["never_set"]  # noqa: B018
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            s.set_uniform("missing", 1.0)
            s["missing"] = 2.0
        assert len(caught) == 1 and "declares no uniform 'missing'" in str(caught[0].message)
        s.set_uniform("i1", 3.0)  # a whole float is fine for an int
        app.ok = True

    _, app = render(lambda app: None, setup)
    assert app.ok


def test_changing_a_uniform_between_two_draws_gives_each_draw_its_value():
    material = "uniform vec3 c; vec4 shade(Material m) { return vec4(c, m.color.a); }"

    def draw(app):
        with app.shader:
            app.shader["c"] = (1.0, 0.0, 0.0)
            kiln.draw_rectangle(0, 0, 16, 16)
            app.shader["c"] = (0.0, 1.0, 0.0)
            kiln.draw_rectangle(16, 0, 16, 16)
            app.shader["c"] = (0.0, 1.0, 0.0)  # unchanged: no new draw
            kiln.draw_rectangle(32, 0, 16, 16)

    pixels, app = render(
        draw, lambda app: setattr(app, "shader", kiln.Shader(material)), size=(48, 16)
    )
    assert np.array_equal(pixels[8, 8, :3], [255, 0, 0])
    assert np.array_equal(pixels[8, 24, :3], [0, 255, 0])
    assert np.array_equal(pixels[8, 40, :3], [0, 255, 0])
    assert app.renderer.draw_calls == 2


def test_uniforms_set_outside_begin_and_kept_across_frames():
    material = "uniform float k; vec4 shade(Material m) { return vec4(k, 0.0, 0.0, 1.0); }"

    def draw(app):
        if kiln.get_frame_num() == 0:
            app.shader["k"] = 0.5
        with app.shader:
            kiln.draw_rectangle(0, 0, 8, 8)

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


def test_a_material_texture_samples_its_own_pixels_in_uv_order(tmp_path):
    path = tmp_path / "quad.png"
    PILImage.fromarray(QUAD).save(path)

    def setup(app):
        app.shader = kiln.Shader(SAMPLE)
        app.texture = kiln.Texture()
        app.texture.load_data(QUAD)
        app.image = kiln.Image(path)

    def draw(app):
        with app.shader:
            app.shader.set_uniform_texture("photo", app.texture, 1)
            kiln.draw_rectangle(0, 0, 64, 64)
            app.shader["photo"] = app.image  # an Image (anything with get_texture)
            kiln.draw_circle(96, 32, 32)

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
        app.ta.load_data(QUAD)
        app.tb.load_data(QUAD)
        app.shader["a"] = app.ta
        app.shader["b"] = app.tb

    def draw(app):
        with app.shader:
            kiln.draw_rectangle(0, 0, 8, 8)
            app.ta.draw(8, 0, 8, 8)
            kiln.begin_shape()
            kiln.vertices([(16, 0), (24, 0), (24, 8), (16, 8)])
            kiln.end_shape()

    pixels, _ = render(draw, setup, size=(24, 8))
    for x in (4, 12, 20):
        assert np.array_equal(pixels[4, x, :3], [255, 255, 0]), x


def test_set_uniform_texture_checks_names_types_and_units():
    def setup(app):
        s = kiln.Shader(SAMPLE + "\nuniform sampler2D other;\nuniform float f;\n")
        t = kiln.Texture(2, 2)
        with pytest.raises(TypeError, match="no sampler2D 'f', f is a float"):
            s.set_uniform_texture("f", t)
        with pytest.raises(TypeError, match="use set_uniform_texture"):
            s.set_uniform("photo", 1)
        with pytest.raises(TypeError, match="needs a Texture"):
            s.set_uniform_texture("photo", np.zeros((2, 2)))
        with pytest.raises(ValueError, match="not in 0-13"):
            s.set_uniform_texture("photo", t, 14)
        s.set_uniform_texture("photo", t, 3)
        with pytest.raises(ValueError, match="unit 3 is already photo's"):
            s.set_uniform_texture("other", t, 3)
        assert s["photo"] is t
        app.ok = True

    _, app = render(lambda app: None, setup)
    assert app.ok


def test_reloading_a_bound_texture_keeps_earlier_draws():
    def setup(app):
        app.shader = kiln.Shader(SAMPLE)
        app.texture = kiln.Texture()
        app.texture.load_data(QUAD[:1, :1])  # red
        app.shader["photo"] = app.texture

    def draw(app):
        with app.shader:
            kiln.draw_rectangle(0, 0, 8, 8)
            app.texture.load_data(np.full((3, 3, 4), (0, 0, 255, 255), np.uint8))  # blue
            kiln.draw_rectangle(8, 0, 8, 8)

    pixels, _ = render(draw, setup, size=(16, 8))
    assert np.array_equal(pixels[4, 4, :3], [255, 0, 0])
    assert np.array_equal(pixels[4, 12, :3], [0, 0, 255])


# --- Errors ---------------------------------------------------------------------------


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


def test_a_material_without_shade_or_with_unsupported_samplers_is_refused():
    with pytest.raises(kiln.ShaderError, match="defines no shade"):
        kiln.Shader("vec4 colour(Material m) { return m.color; }")
    with pytest.raises(kiln.ShaderError, match="defines no shade"):
        kiln.Shader("// vec4 shade(Material m)\nvoid main() {}")
    with pytest.raises(kiln.ShaderError, match="samplerCube"):
        kiln.Shader("uniform samplerCube sky;\nvec4 shade(Material m) { return m.color; }")
    with pytest.raises(TypeError, match="needs GLSL source as a str"):
        kiln.Shader(b"vec4 shade(Material m) { return m.color; }")


def test_load_material_file_names_the_file_and_version_lines_are_ignored(tmp_path):
    good = tmp_path / "good.glsl"
    good.write_text(
        "#version 330 core\nvec4 shade(Material m) { return vec4(0.0, 1.0, 0.0, 1.0); }\n"
    )
    bad = tmp_path / "bad.glsl"
    bad.write_text("#version 330 core\nvec4 shade(Material m) { return vec4(nope); }\n")

    def setup(app):
        app.shader = kiln.Shader()
        app.shader.load_material_file(good)
        with pytest.raises(kiln.ShaderError, match=r"bad\.glsl doesn't compile") as caught:
            kiln.Shader().load_material_file(bad)
        app.lines = caught.value.lines

    def draw(app):
        with app.shader:
            kiln.draw_rectangle(0, 0, 8, 8)

    pixels, app = render(draw, setup, size=(8, 8))
    assert np.array_equal(pixels[4, 4, :3], [0, 255, 0])
    assert app.lines == [2]


def test_a_material_loaded_before_the_app_compiles_at_first_begin():
    shader = kiln.Shader(GRADIENT)  # no window yet: nothing compiled
    broken = kiln.Shader("vec4 shade(Material m) { return nope; }")
    assert shader.is_loaded() and broken.is_loaded()

    def draw(app):
        with shader:
            kiln.draw_circle(32, 32, 20)
        with pytest.raises(kiln.ShaderError):
            broken.begin()
        app.unloaded = not broken.is_loaded()

    pixels, app = render(draw)
    assert pixels[32, 20, 0] > 150 and app.unloaded


def test_begin_and_end_refuse_nesting_and_imbalance():
    def setup(app):
        a, b = kiln.Shader(GRADIENT), kiln.Shader(GRADIENT)
        with pytest.raises(RuntimeError, match="isn't active"):
            a.end()
        a.begin()
        with pytest.raises(RuntimeError, match="another shader is already active"):
            b.begin()
        with pytest.raises(RuntimeError, match="this shader is already active"):
            a.begin()
        a.end()
        with pytest.raises(RuntimeError, match="no material loaded"):
            kiln.Shader().begin()
        with pytest.raises(ZeroDivisionError), a:
            1 / 0  # noqa: B018
        assert _state.renderer.current_shader is None  # the with block ended it
        app.ok = True

    _, app = render(lambda app: None, setup)
    assert app.ok


def test_shader_calls_outside_an_app_say_what_to_do():
    shader = kiln.Shader(GRADIENT)
    with pytest.raises(RuntimeError, match="need a running App"):
        shader.begin()


def test_a_frame_left_inside_begin_warns_and_ends_the_shader():
    def draw(app):
        if kiln.get_frame_num() == 0:
            app.shader.begin()
        kiln.draw_rectangle(0, 0, 8, 8)

    with pytest.warns(RuntimeWarning, match="between Shader.begin"):
        pixels, _ = render(
            draw, lambda app: setattr(app, "shader", kiln.Shader(GRADIENT)), frames=2
        )
    assert np.array_equal(pixels[4, 4, :3], [255, 255, 255])  # frame 1 drew without it


# --- Batching and caching ---------------------------------------------------------------


def test_a_thousand_shapes_with_one_shader_are_one_draw():
    def draw(app):
        for i in range(1000):
            kiln.draw_circle(i % 64, i // 16, 2)

    _, app = render(*with_shader(GRADIENT, draw))
    assert app.renderer.draw_calls == 1


def test_pipeline_builds_stay_flat_over_300_frames_of_changing_uniforms():
    material = (
        "uniform float k; uniform sampler2D photo;\n"
        "vec4 shade(Material m) { return texture(photo, m.uv) * k + m.color * sin(m.time); }"
    )
    counts = []

    def setup(app):
        app.shader = kiln.Shader(material)
        app.texture = kiln.Texture()
        app.texture.load_data(QUAD)
        app.shader["photo"] = app.texture

    def draw(app):
        r = app.renderer
        with app.shader:
            for i in range(3):
                app.shader["k"] = (kiln.get_frame_num() + i) / 300
                kiln.draw_circle(10 + 20 * i, 10, 8)
                app.texture.draw(10 + 20 * i, 30, 10, 10)
                kiln.draw_curve(0, 60, 10, 50, 50, 50, 60, 60)
        kiln.draw_circle(40, 40, 4)  # and the built-in material
        counts.append(
            (len(r.pipelines), r.pipelines.builds, r.pipelines.source_builds, len(r.ctx.gc()))
        )

    render(draw, setup, frames=300)
    assert counts[2] == counts[-1]
    assert counts[-1][2] == len(MATERIAL_KINDS) + 1  # the material per kind; the built-in SDF


def test_a_shader_released_while_cached_is_cleaned_up():
    def draw(app):
        r = app.renderer
        frame = kiln.get_frame_num()
        if frame == 0:
            app.before = (len(r.pipelines), r.pipelines.source_builds)
            app.shader = kiln.Shader(GRADIENT)
            app.temp = kiln.Shader(GRADIENT)
        if frame < 2:
            with app.shader:
                kiln.draw_circle(32, 32, 10)
                kiln.draw_curve(0, 60, 10, 50, 50, 50, 60, 60)
            with app.temp:
                kiln.draw_circle(10, 10, 10)
        if frame == 1:
            app.cached = (len(r.pipelines), len(r.pipelines._templates))
            app.shader.release()  # mid-frame: its draws are kept
            app.after_release = (len(r.pipelines), len(r.pipelines._templates))
            assert not app.shader.is_loaded()
            app.temp = None  # dropped without release: freed at the next frame start
            gc.collect()
        if frame == 2:
            app.after_gc = (len(r.pipelines), len(r.pipelines._templates))

    pixels, app = render(draw, frames=3)
    shader_key = app.shader._key
    # Pipelines: SDF + MESH, then SDF; templates: one per material kind for each shader.
    kinds = len(MATERIAL_KINDS)
    assert app.cached[0] == 3 and app.cached[1] == 2 * kinds
    assert app.after_release == (1, kinds)
    assert app.after_gc == (0, 0)
    assert shader_key not in {k[4] for k in app.renderer.pipelines.keys()}


def test_released_draws_are_kept_and_reloading_replaces_the_material():
    red = "vec4 shade(Material m) { return vec4(1.0, 0.0, 0.0, 1.0); }"
    blue = "vec4 shade(Material m) { return vec4(0.0, 0.0, 1.0, 1.0); }"

    def draw(app):
        with app.shader:
            kiln.draw_rectangle(0, 0, 8, 8)
        app.shader.release()
        app.shader.load_material(blue)
        with app.shader:
            kiln.draw_rectangle(8, 0, 8, 8)
        app.shader.load_material(red)

    pixels, _ = render(draw, lambda app: setattr(app, "shader", kiln.Shader(red)), size=(16, 8))
    assert np.array_equal(pixels[4, 4, :3], [255, 0, 0])
    assert np.array_equal(pixels[4, 12, :3], [0, 0, 255])


def test_a_texture_dropped_from_the_pool_releases_the_material_pipelines_that_bind_it():
    def setup(app):
        app.shader = kiln.Shader(SAMPLE)

    def draw(app):
        r = app.renderer
        texture = kiln.Texture()
        texture.load_data(QUAD)
        app.shader["photo"] = texture
        with app.shader:
            kiln.draw_rectangle(0, 0, 8, 8)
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
    kiln.push_matrix()
    kiln.translate(32, 32)
    kiln.rotate_deg(17)
    kiln.begin_shape()
    kiln.vertices([(-20, -20), (20, -20), (20, 20), (-20, 20)])
    kiln.end_shape()
    kiln.pop_matrix()


def _rotated_texture(app):
    kiln.push_matrix()
    kiln.translate(32, 32)
    kiln.rotate_deg(17)
    app.white.draw(-20, -20, 40, 40)
    kiln.pop_matrix()


def _rotated_textured_mesh(app):
    kiln.push_matrix()
    kiln.translate(32, 32)
    kiln.rotate_deg(17)
    with app.white:
        kiln.Mesh(
            vertices=[(-20, -20), (20, -20), (20, 20), (-20, 20)],
            tex_coords=[(0, 0), (1, 0), (1, 1), (0, 1)],
            indices=[0, 1, 2, 0, 2, 3],
        ).draw()
    kiln.pop_matrix()


@pytest.mark.parametrize("pixel_ratio", [1, 2])
@pytest.mark.parametrize(
    "shape",
    [_rotated_mesh, _rotated_texture, _rotated_textured_mesh],
    ids=["mesh", "texture", "textured-mesh"],
)
def test_an_opaque_material_keeps_the_anti_aliased_edge_of_meshes_and_images(shape, pixel_ratio):
    def setup(app, material=None):
        app.white = kiln.Texture()
        app.white.load_data(np.full((8, 8, 4), 255, np.uint8))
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
        app.texture.load_data(QUAD)
        app.shader["photo"] = app.texture

    def draw(app):
        with app.shader:
            kiln.draw_rectangle(0, 0, 8, 8)

    pixels, app = render(draw, setup, size=(8, 8))
    assert app.texture._slot.image.size[0] > 2, "the texture shares a larger image"
    assert np.abs(pixels[4, 4, :3].astype(int) - expected).max() <= 1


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
            kiln.draw_rectangle(0, 0, 8, 8)

    pixels, _ = render(draw, setup)
    assert np.array_equal(pixels[4, 4], [64, 64, 64, 255])


def test_a_texture_from_a_closed_window_raises_in_a_material():
    shader = kiln.Shader(SAMPLE)
    old = {}

    def first(app):
        old["texture"] = kiln.Texture()
        old["texture"].load_data(QUAD)
        shader["photo"] = old["texture"]

    def draw_with_it(app):
        with shader:
            kiln.draw_rectangle(0, 0, 8, 8)

    render(draw_with_it, first, size=(8, 8))
    errors = []

    def second(app):
        # A new texture would take the dead one's GL name: it must not be sampled instead.
        app.live = kiln.Texture()
        app.live.load_data(np.full((2, 2, 4), (0, 255, 255, 255), np.uint8))
        with pytest.raises(RuntimeError, match="belongs to a window that has closed"):
            shader.set_uniform_texture("photo", old["texture"])

    def draw_again(app):
        try:
            with shader:
                kiln.draw_rectangle(0, 0, 8, 8)
        except RuntimeError as error:
            errors.append(str(error))

    render(draw_again, second, size=(8, 8))
    assert errors and "'photo' belongs to a window that has closed" in errors[0]


# --- The material's code stays its own -----------------------------------------------------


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
        app.texture.load_data(QUAD)

    def draw(app):
        with app.shader:
            kiln.draw_rectangle(0, 0, 8, 8)
            kiln.draw_line(8, 4.5, 16, 4.5)
            kiln.begin_shape()
            kiln.vertices([(16, 0), (24, 0), (24, 8), (16, 8)])
            kiln.end_shape()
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


def test_a_commented_out_sampler_line_doesnt_hide_the_real_one():
    for comment in ("// uniform sampler2D old;\n", "/* uniform sampler2D old; */ "):
        material = comment + SAMPLE

        def setup(app, material=material):
            app.shader = kiln.Shader(material)
            app.texture = kiln.Texture()
            app.texture.load_data(QUAD)
            app.shader["photo"] = app.texture

        def draw(app):
            with app.shader:
                kiln.draw_rectangle(0, 0, 8, 8)

        pixels, _ = render(draw, setup, size=(8, 8))
        assert np.array_equal(pixels[0, 0, :3], [255, 0, 0]), comment


def test_shade_may_take_a_const_material():
    def draw(app):
        with app.shader:
            kiln.draw_rectangle(0, 0, 8, 8)

    for signature in ("const Material m", "const in Material m", "in Material m"):
        material = f"vec4 shade({signature}) {{ return vec4(0.0, 1.0, 0.0, 1.0); }}"
        pixels, _ = render(draw, lambda app, s=material: setattr(app, "shader", kiln.Shader(s)))
        assert np.array_equal(pixels[4, 4, :3], [0, 255, 0]), signature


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


def test_a_failed_reload_keeps_the_working_material():
    red = "vec4 shade(Material m) { return vec4(1.0, 0.0, 0.0, 1.0); }"
    broken = "vec4 shade(Material m) { return vec4(nope); }"

    def draw(app):
        with pytest.raises(kiln.ShaderError, match="nope"):
            app.shader.load_material(broken)
        assert app.shader.is_loaded()
        with app.shader:
            kiln.draw_rectangle(0, 0, 8, 8)
            # Loading while active would silently end the shader: it raises instead.
            with pytest.raises(RuntimeError, match="the shader is active"):
                app.shader.load_material(red)
            kiln.draw_rectangle(8, 0, 8, 8)  # still drawn with the material
        app.templates = len(app.renderer.pipelines._templates)

    pixels, app = render(draw, lambda app: setattr(app, "shader", kiln.Shader(red)), size=(16, 8))
    assert np.array_equal(pixels[4, 4, :3], [255, 0, 0])
    assert np.array_equal(pixels[4, 12, :3], [255, 0, 0])
    assert app.templates == len(MATERIAL_KINDS)  # the material's; nothing of the broken one


# --- Materials with meshes, wrap modes, mipmaps and Fbos (item 4 integration) ------------

UV = "vec4 shade(Material m) { return vec4(m.uv, 0.0, 1.0); }"


def _quad_mesh(x, y, w, h, uv=((0, 0), (1, 0), (1, 1), (0, 1))):
    return kiln.Mesh(
        vertices=[(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
        tex_coords=uv,
        indices=[0, 1, 2, 0, 2, 3],
    )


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
        app.texture.load_data(QUAD)  # 2x2, inside a larger pooled image
        app.mesh = _quad_mesh(0, 0, 40, 40)
        app.small = _quad_mesh(44, 0, 20, 20)

    def draw(app):
        kiln.set_color(255)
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


def test_a_repeat_texture_tiles_inside_a_material():
    material = """
    uniform sampler2D photo;
    uniform vec2 at;
    vec4 shade(Material m) { return texture(photo, at); }
    """

    def setup(app):
        app.shader = kiln.Shader(material)
        app.texture = kiln.Texture()
        app.texture.load_data(np.repeat(np.repeat(QUAD, 4, 0), 4, 1))  # 8x8, four colours
        app.texture.set_texture_min_mag_filter(kiln.TextureFilter.NEAREST)
        app.texture.set_texture_wrap(kiln.TextureWrap.REPEAT)
        app.shader["photo"] = app.texture

    def draw(app):
        with app.shader:
            app.shader["at"] = (1.25, 1.25)
            kiln.draw_rectangle(0, 0, 8, 8)
            app.shader["at"] = (0.25, 0.25)
            kiln.draw_rectangle(8, 0, 8, 8)
            app.shader["at"] = (1.75, 0.25)
            kiln.draw_rectangle(16, 0, 8, 8)

    pixels, _ = render(draw, setup, size=(24, 8))
    assert tuple(pixels[4, 4]) == tuple(pixels[4, 12]) == (255, 0, 0, 255)
    assert tuple(pixels[4, 20]) == (0, 255, 0, 255)  # 1.75 tiles to 0.75: top-right


def test_material_uv_runs_top_left_first_on_wrapped_and_fbo_textures():
    def setup(app):
        app.shader = kiln.Shader(UV)
        app.wrapped = kiln.Texture()
        app.wrapped.set_texture_wrap(kiln.TextureWrap.REPEAT)
        app.wrapped.load_data(QUAD)
        app.fbo = kiln.Fbo(2, 2)

    def draw(app):
        kiln.set_color(255)
        with app.shader:
            app.wrapped.draw(0, 0, 40, 40)
            app.fbo.draw(44, 0, 20, 20)
            with app.fbo.get_texture():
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
        app.texture.load_data(image)
        app.texture.set_texture_min_mag_filter(kiln.TextureFilter.NEAREST_MIPMAP_NEAREST)
        app.shader["photo"] = app.texture

    def draw(app):
        with app.shader:
            app.shader["lod"] = 0.0
            kiln.draw_rectangle(0, 0, 8, 8)
            app.shader["lod"] = 1.0
            kiln.draw_rectangle(8, 0, 8, 8)

    pixels, _ = render(draw, setup, size=(16, 8))
    assert tuple(pixels[4, 4, :3]) == (255, 255, 255)  # level 0: the white texel
    # level 1 averages the top-left 2x2 block: three reds and the white.
    assert np.abs(pixels[4, 12, :3].astype(int) - (255, 64, 64)).max() <= 2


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
        app.texture.load_data(np.full((2, 2, 4), 255, np.uint8))

    def draw(app):
        with app.fbo, app.shader:
            app.shader["which"] = 0
            kiln.draw_rectangle(0, 0, 50, 60)
            app.texture.draw(50, 0, 25, 30)
            with app.texture:
                _quad_mesh(50, 30, 25, 30).draw()
            app.shader["which"] = 1
            kiln.begin_shape()
            kiln.vertices([(75, 0), (100, 0), (100, 60), (75, 60)])
            kiln.end_shape()
        app.read = app.fbo.read_to_pixels()

    _, app = render(draw, setup, pixel_ratio=2)
    read = app.read.astype(int)
    # One unit per Fbo pixel, the pixel's centre, top-left first: on SDF, TEX and TMESH.
    for y, x in [(10, 5), (40, 30), (5, 60), (45, 70)]:
        assert np.abs(read[y, x, :2] - (x + 0.5, y + 0.5)).max() <= 1, (y, x)
    assert tuple(read[30, 90, :2]) == (100, 60)  # the Fbo's size, not the window's


def test_texel_fetch_on_an_fbo_texture_reads_its_top_left_first():
    material = """
    uniform sampler2D photo;
    uniform ivec2 at;
    vec4 shade(Material m) { return texelFetch(photo, at, 0); }
    """

    def setup(app):
        app.shader = kiln.Shader(material)
        app.fbo = kiln.Fbo(2, 2)
        app.fbo.get_texture().load_data(QUAD)
        app.shader["photo"] = app.fbo

    def draw(app):
        with app.shader:
            for i, at in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
                app.shader["at"] = at
                kiln.draw_rectangle(8 * i, 0, 8, 8)

    pixels, _ = render(draw, setup, size=(32, 8))
    for i, color in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]):
        assert tuple(pixels[4, 8 * i + 4, :3]) == color, i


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
            kiln.set_color(255, 0, 0, 128)  # stored premultiplied: (128, 0, 0, 128)
            kiln.draw_rectangle(0, 0, 8, 8)
        kiln.set_color(255)
        with app.shader:
            kiln.draw_rectangle(0, 0, 8, 8)
            kiln.enable_blend_mode(kiln.BlendMode.DISABLED)  # data passes read it as stored
            kiln.draw_rectangle(8, 0, 8, 8)

    pixels, _ = render(draw, setup, size=(16, 8))
    assert np.abs(pixels[4, 4].astype(int) - (255, 127, 127, 255)).max() <= 1  # as drawn directly
    assert np.abs(pixels[4, 12].astype(int) - (128, 0, 0, 128)).max() <= 1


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
                kiln.draw_rectangle(0, 0, 4, 4)
        app.other = kiln.Fbo(8, 8)
        with app.other, app.shader:
            kiln.draw_rectangle(0, 0, 4, 4)  # another Fbo may sample it
        app.state = _state.renderer.target_stack

    _, app = render(draw, setup)
    assert app.state == []
