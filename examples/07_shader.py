"""A vertex shader warps a Ming jar; a fragment shader prints it in lines.

Ported from openFrameworks, MIT:
https://github.com/openframeworks/openFrameworks/tree/master/examples/gl/shaderExample
Copyright (c) 2025 - openFrameworks Community; see NOTICE in this directory.

The original draws the outlines of the word "openFrameworks" through a shader whose
vertex stage shakes every point with noise and pushes it away from the mouse, and
whose fragment stage lets only every 2nd pixel in x and 4th in y through. This one
does the same to a picture: a Ming porcelain jar painted with a dragon in cobalt blue
(public domain, see NOTICE), laid on a grid of triangles in a Vbo. The vertex shader
is the original's, noise and mouse and all. The fragment shader keeps its screen-fixed
pattern, but as anti-aliased lines whose width follows how dark the jar is, like an
engraving, instead of single pixels. Only the jar widens them: the picture's neutral
grey studio backdrop keeps the thinnest lines (a pixel whose channels differ by about
NEUTRAL_CHROMA or less counts as grey). A picture with almost no colour (a greyscale
one) would be all backdrop, so the mask turns itself off for it.

Press 's' to toggle the shader; move the mouse to push the picture around.

The shader files of the original are strings here, and the uniforms oF's example
sets by hand (time, mouse) are filled in by Kiln.

Run: uv run python examples/07_shader.py [--frames N]
"""

from pathlib import Path

import numpy as np
from _common import run_example

import kiln

JAR = Path(__file__).resolve().parent.parent / "docs/assets/images/ming-jar-dragon.jpg"
PAPER = (236, 228, 212)
WIDTH, HEIGHT = 1024, 768
SIZE = (487, 700)  # the picture, in points
CELLS = (97, 140)  # the grid's cells: about 5 points each
LINE = 5.0  # distance between two lines of the print, in points
NEUTRAL_CHROMA = 4  # a colour whose channels span this much or less (of 255) is grey

VERTEX = """
in vec4 position;
in vec2 texcoord;
uniform mat4 modelViewProjectionMatrix;
uniform float time;
uniform vec2 mouse;                       // Kiln fills this in: the mouse, in window points
out vec2 v_uv;

// A random value from four points.
vec4 rand(vec2 A, vec2 B, vec2 C, vec2 D) {
    vec2 s = vec2(12.9898, 78.233);
    vec4 tmp = vec4(dot(A, s), dot(B, s), dot(C, s), dot(D, s));
    return fract(sin(tmp) * 43758.5453) * 2.0 - 1.0;
}

// Similar to a perlin noise function.
float noise(vec2 coord, float d) {
    vec2 C[4];
    float d1 = 1.0 / d;
    C[0] = floor(coord * d) * d1;
    C[1] = C[0] + vec2(d1, 0.0);
    C[2] = C[0] + vec2(d1, d1);
    C[3] = C[0] + vec2(0.0, d1);
    vec2 p = fract(coord * d);
    vec2 q = 1.0 - p;
    vec4 w = vec4(q.x * q.y, p.x * q.y, p.x * p.y, q.x * p.y);
    return dot(vec4(rand(C[0], C[1], C[2], C[3])), w);
}

void main() {
    float timeValX = time * 0.1;
    float timeValY = -time * 0.18;
    vec2 pos = position.xy;                // window points, y down

    // Noise values from the vertex position and the time.
    float noiseAmntX = noise(vec2(-timeValX + pos.x / 1000.0, 100.0), 20.0);
    float noiseAmntY = noise(vec2(timeValY + pos.y / 1000.0, pos.x / 2000.0), 20.0);

    // Repel away from the mouse, harder the closer the vertex is.
    vec2 d = pos - mouse;
    float len = length(d);
    if (len < 300.0 && len > 0.0) {
        float pct = 1.0 - (len / 300.0) * (len / 300.0);
        pos += d / len * pct * 90.0;
    }

    pos.x += noiseAmntX * 20.0;
    pos.y += noiseAmntY * 10.0;
    v_uv = texcoord;
    gl_Position = modelViewProjectionMatrix * vec4(pos, 0.0, 1.0);
}
"""

FRAGMENT = """
in vec2 v_uv;
uniform sampler2D jar;
uniform vec2 resolution;                  // the window in pixels, as gl_FragCoord counts
uniform float pixelRatio;
uniform float line_spacing;
uniform float mask_backdrop;              // 1 drops the grey backdrop, 0 keeps it
out vec4 fragColor;

void main() {
    vec3 paper = texture(jar, v_uv).rgb;
    float darkness = 1.0 - dot(paper, vec3(0.299, 0.587, 0.114));
    // The backdrop is pure grey and the glazed porcelain is not: only the jar gets wide lines.
    float colour = max(max(paper.r, paper.g), paper.b) - min(min(paper.r, paper.g), paper.b);
    // A soft step from 0.01 to 0.03 (2.6 to 7.7 of 255), across NEUTRAL_CHROMA.
    darkness *= mix(1.0, smoothstep(0.01, 0.03, colour), mask_backdrop);

    // The pattern is fixed to the screen, like the original's every-other-pixel
    // stipple: the picture moves under it. y counts points from the top.
    float y = (resolution.y - gl_FragCoord.y) / pixelRatio;
    float s = y / line_spacing;
    float across = abs(fract(s) - 0.5) * 2.0;           // 0 on a line's middle, 1 between
    float half_width = clamp(pow(darkness, 0.7) * 1.1, 0.0, 0.95);
    float edge = fwidth(s) * 2.0;                       // one pixel, for the smooth edge
    float ink = 1.0 - smoothstep(half_width - edge, half_width + edge, across);

    // Lines take the jar's colour, a little deeper.
    fragColor = vec4(paper * 0.65, ink);
}
"""


class ShaderExample(kiln.App):
    def setup(self):
        kiln.set_frame_rate(60)
        kiln.enable_alpha_blending()
        self.use_shader = True
        self.jar = kiln.Image(JAR)
        self.shader = kiln.Shader(vertex=VERTEX, fragment=FRAGMENT)
        self.shader["jar"] = self.jar
        self.shader["line_spacing"] = LINE
        # The backdrop mask, unless nearly all the picture is grey.
        chroma = np.ptp(self.jar.get_pixels()[..., :3], axis=-1)
        has_colour = np.percentile(chroma, 95) > NEUTRAL_CHROMA
        self.shader["mask_backdrop"] = 1.0 if has_colour else 0.0

        # A grid of vertices over the picture, two triangles per cell.
        cols, rows = CELLS
        u, v = np.meshgrid(np.linspace(0, 1, cols + 1), np.linspace(0, 1, rows + 1))
        uv = np.column_stack([u.ravel(), v.ravel()])
        corner = np.arange((cols + 1) * (rows + 1)).reshape(rows + 1, cols + 1)
        a, b, c, d = corner[:-1, :-1], corner[:-1, 1:], corner[1:, 1:], corner[1:, :-1]
        indices = np.stack([a, b, c, a, c, d], -1)
        origin = ((WIDTH - SIZE[0]) / 2, (HEIGHT - SIZE[1]) / 2)
        self.grid = kiln.Vbo(vertices=uv * SIZE + origin, tex_coords=uv, indices=indices)

    def draw(self):
        kiln.background(*PAPER)
        # Time is the app's clock; setting it here lets a render pin it.
        self.shader["time"] = kiln.get_elapsed_time()
        if self.use_shader:
            with self.shader:
                self.grid.draw()
        else:
            kiln.set_color(255)
            with self.jar:
                self.grid.draw()
        kiln.set_color(28, 30, 52)
        kiln.draw_bitmap_string("'s' toggles shader\nmove the mouse to push the lines", 20, 24)

    def key_pressed(self, key):
        if key == ord("s"):
            self.use_shader = not self.use_shader


if __name__ == "__main__":
    run_example(ShaderExample(), WIDTH, HEIGHT, "shader example")
