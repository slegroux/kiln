"""The zengl messages Renderer2D._compile reads, and that Kiln recovers from each of them.

A material or raw program is built with every uniform, texture and vertex input it may use;
what the GL compiler removes as unused, zengl refuses by message and Kiln drops and retries.
If a zengl upgrade rewords one, a valid shader stops loading, and these tests fail instead.
"""

import numpy as np
import pytest
from _sketch import render_app as render

import kiln
from kiln.graphics.renderer import RAW, SDF

pytestmark = pytest.mark.gpu

UNUSED_UNIFORM = """
uniform float unused_gain;
vec4 shade(Material m) { return vec4(1.0, 0.0, 0.0, 1.0); }
"""
UNUSED_SAMPLER = """
uniform sampler2D unused_map;
vec4 shade(Material m) { return vec4(1.0, 0.0, 0.0, 1.0); }
"""
UNUSED_INPUT_VERT = """
in vec2 position;
in vec4 color;
uniform mat4 modelViewProjectionMatrix;
void main() {
    gl_Position = modelViewProjectionMatrix * vec4(position, 0.0, 1.0);
}
"""
RED_FRAG = """
out vec4 fragColor;
void main() { fragColor = vec4(1.0, 0.0, 0.0, 1.0); }
"""
TRIANGLE = [(2, 2), (30, 2), (2, 30)]


def draw_red(app):
    with app.shader:
        kiln.circle(16, 16, 10)
    app.active = app.shader._state.program.active[SDF]


@pytest.mark.parametrize("name", ["unused_gain", "unused_map"])
def test_a_declared_but_unused_uniform_is_dropped_and_the_material_still_renders(name):
    source = UNUSED_UNIFORM if name == "unused_gain" else UNUSED_SAMPLER

    def setup(app):
        app.shader = kiln.Shader(source)  # compiles for every kind at load

    pixels, app = render(draw_red, setup, size=(32, 32), bg=0)
    uniforms, samplers = app.active
    assert name not in uniforms and name not in samplers  # the compiler removed it, Kiln dropped it
    assert tuple(pixels[16, 16, :3]) == (255, 0, 0)


def test_a_vertex_input_the_program_does_not_read_is_dropped_and_the_raw_shader_still_renders():
    def setup(app):
        app.shader = kiln.Shader(vertex=UNUSED_INPUT_VERT, fragment=RED_FRAG)
        app.vbo = kiln.Vbo(vertices=TRIANGLE, colors=[(0, 255, 0)] * 3)

    def draw(app):
        with app.shader:
            app.vbo.draw()
        app.program = app.shader._program

    pixels, app = render(draw, setup, size=(32, 32), bg=0)
    assert set(app.program.attributes) == {"position", "color"}
    assert set(app.program.active_attributes) == {"position"}  # color was never bound
    assert RAW in app.program.active
    assert tuple(pixels[8, 8, :3]) == (255, 0, 0)
    assert np.array_equal(pixels[28, 28, :3], (0, 0, 0))
