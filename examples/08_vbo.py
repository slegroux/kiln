"""A relief of a Ming jar, twenty-five times: Mesh against Vbo.

Inspired by the openFrameworks vboExample, MIT:
https://github.com/openframeworks/openFrameworks/tree/master/examples/gl/vboExample
Copyright (c) 2025 - openFrameworks Community; see NOTICE in this directory.

The original builds a 3D mesh from an image, in which alpha is depth, and draws a 5 x 5
grid of it, turning. Hold a key and the same mesh is drawn as an ofVboMesh instead: it
lives on the GPU, so the frame rate climbs. This one is the same thing. The jar's
darkness is the height of a relief (its cobalt painting stands up from the white glaze,
and the grey backdrop stays flat), the mesh carries its picture coordinates and normals,
and a grid of 5 x 5 copies sways and tilts. The flat backdrop is the picture's neutral
grey studio backdrop: a pixel whose channels differ by NEUTRAL_CHROMA or less. A picture
with almost no colour (a greyscale one) would be all backdrop, so it keeps its relief.

Hold any key to draw the Vbo (the mesh already on the GPU) instead of the Mesh (sent to
the GPU again at every draw); look at the frame rate in the corner. The picture is a
Ming porcelain jar painted with a dragon in cobalt blue (public domain, see NOTICE).

Kiln draws in 2D, with no camera and no depth test. So the vertex shader does the 3D: it
turns each vertex with a rotation, adds the copy's offset, and flattens it to the screen,
and the copies and the mesh's rows are drawn back to front (the painter's algorithm). In
oF, ``ofVboMesh(mesh)`` is a copy of the mesh; here ``kiln.Vbo(mesh)`` is one call.

Run: uv run python examples/08_vbo.py [--frames N]
"""

import math
from pathlib import Path

import numpy as np
from _common import run_example
from PIL import Image as PilImage
from PIL import ImageFilter

import kiln

JAR = Path(__file__).resolve().parent.parent / "docs/assets/images/ming-jar-dragon.jpg"
WIDTH, HEIGHT = 1024, 768
SKIP = 2  # the mesh has a vertex every SKIP image pixels
RELIEF = 110  # how tall the tallest part is, in image pixels
ZOOM = 0.3  # image pixels to window points
GRID = 5  # GRID x GRID copies
HUD_Y, HUD_LINES = 20, 4  # the text block's first baseline, and its number of lines
PITCH = math.radians(58)  # how far the grid leans back
NEUTRAL_CHROMA = 4  # a colour whose channels span this much or less (of 255) is grey

VERTEX = """
in vec4 position;                           // x, y in image pixels from the centre; z is height
in vec3 normal;
in vec2 texcoord;
uniform mat4 modelViewProjectionMatrix;
uniform vec2 offset;                        // this copy's place in the grid, in points
uniform vec2 turn;                          // sin and cos of the sway
uniform vec2 lean;                          // sin and cos of the tilt
uniform float zoom;
uniform vec2 centre;                        // where the grid's centre is on the screen
out vec2 v_uv;
out vec3 v_normal;

// Turns about z (the sway), then about x (the lean back), as a mat3.
mat3 view() {
    mat3 sway = mat3(turn.y, turn.x, 0.0, -turn.x, turn.y, 0.0, 0.0, 0.0, 1.0);
    mat3 tilt = mat3(1.0, 0.0, 0.0, 0.0, lean.y, lean.x, 0.0, -lean.x, lean.y);
    return tilt * sway;
}

void main() {
    mat3 m = view();
    vec3 p = m * (vec3(position.xy * zoom + offset, position.z * zoom));
    v_normal = m * normal;
    v_uv = texcoord;
    gl_Position = modelViewProjectionMatrix * vec4(centre + p.xy, 0.0, 1.0);
}
"""

FRAGMENT = """
in vec2 v_uv;
in vec3 v_normal;
uniform sampler2D jar;
out vec4 fragColor;

void main() {
    vec3 n = normalize(v_normal);
    float diffuse = max(dot(n, normalize(vec3(-0.6, -0.5, 0.6))), 0.0);
    fragColor = vec4(texture(jar, v_uv).rgb * (0.18 + 0.95 * diffuse), 1.0);
}
"""


def relief_mesh(jar):
    """Builds the jar's relief: a grid of vertices, higher where the jar is darker."""
    pixels = jar.get_pixels()[..., :3].astype(float)
    dark = 1 - pixels @ [0.299, 0.587, 0.114] / 255
    chroma = np.ptp(pixels, axis=-1)
    if np.percentile(chroma, 95) > NEUTRAL_CHROMA:  # unless nearly all the picture is grey,
        dark[chroma <= NEUTRAL_CHROMA] = 0  # the backdrop (pure grey) stays flat
    # Blurred, so the relief is smooth: the picture itself carries the fine lines.
    blurred = np.asarray(
        PilImage.fromarray((dark * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(6))
    )
    height, width = dark.shape
    xs, ys = np.arange(0, width, SKIP), np.arange(0, height, SKIP)
    gx, gy = np.meshgrid(xs, ys)
    z = blurred[gy, gx] / 255 * RELIEF
    # The normal of a surface z(x, y) is (-dz/dx, -dz/dy, 1), made unit length.
    dz_dy, dz_dx = np.gradient(z, SKIP)
    normals = np.dstack((-dz_dx, -dz_dy, np.ones_like(z)))
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    vertices = np.dstack((gx - width / 2, gy - height / 2, z))
    uv = np.dstack((gx / width, gy / height))

    rows, cols = z.shape
    corner = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)).ravel()
    # Two triangles a cell, a row at a time from the top: back to front when it leans back.
    cells = np.stack(
        (corner, corner + 1, corner + cols + 1, corner, corner + cols + 1, corner + cols), 1
    )
    return kiln.Mesh(
        vertices=vertices.reshape(-1, 3),
        normals=normals.reshape(-1, 3),
        tex_coords=uv.reshape(-1, 2),
        indices=cells,
    )


class VboExample(kiln.App):
    def setup(self):
        kiln.set_frame_rate(60)
        self.jar = kiln.Image(JAR)
        self.mesh = relief_mesh(self.jar)
        self.vbo = kiln.Vbo(self.mesh)  # the same data, kept on the GPU
        self.shader = kiln.Shader(vertex=VERTEX, fragment=FRAGMENT)
        self.shader["jar"] = self.jar
        self.shader["zoom"] = ZOOM
        self.shader["lean"] = (math.sin(PITCH), math.cos(PITCH))
        self.shader["centre"] = (WIDTH / 2, HEIGHT / 2 + 20)
        self.sway = 0.0
        self.backdrop = kiln.Mesh(
            vertices=[(0, 0), (WIDTH, 0), (WIDTH, HEIGHT), (0, HEIGHT)],
            colors=[(64, 64, 72), (64, 64, 72), (0, 0, 0), (0, 0, 0)],
            indices=[0, 1, 2, 0, 2, 3],
        )
        # The copies' offsets in the grid, in points, centred on (0, 0).
        spacing = np.array([self.jar.width, self.jar.height]) * ZOOM * 1.2
        ij = np.array([(i, j) for j in range(GRID) for i in range(GRID)], float)
        self.offsets = (ij - (GRID - 1) / 2) * spacing

    def update(self):
        self.sway = 0.55 * math.sin(kiln.get_elapsed_time() * 0.5)
        self.shader["turn"] = (math.sin(self.sway), math.cos(self.sway))

    def draw(self):
        self.backdrop.draw()
        use_vbo = kiln.get_key_pressed()
        # Back to front: the copies that end up furthest from the viewer go first.
        depth = self.offsets[:, 0] * math.sin(self.sway) + self.offsets[:, 1] * math.cos(self.sway)
        shape = self.vbo if use_vbo else self.mesh
        with self.shader:
            for x, y in self.offsets[np.argsort(depth)]:
                self.shader["offset"] = (x, y)
                shape.draw()

        kiln.set_color(255)
        kiln.draw_bitmap_string(
            f"{kiln.get_frame_rate():.0f} fps\n"
            "Hold any key for Vbo mode.\n"
            f"Current mode: {'Vbo' if use_vbo else 'Mesh'}\n"
            f"{GRID * GRID} copies of {self.mesh.get_num_vertices()} vertices",
            10,
            HUD_Y,
        )


if __name__ == "__main__":
    run_example(VboExample(), WIDTH, HEIGHT, "vbo example")
