"""A pool of water that ripples where you touch it.

The surface is the damped 2D wave equation, solved on the GPU: a float texture holds the
height of the water and its height one step ago, and one draw over the texture moves
every cell to the next step (the ping-pong of the GPGPU tutorial). The steps run on
`kiln.clock.fixed_steps`, so the water behaves the same at 30 or 144 fps. The water's
slope bends the photograph of the pool's floor under it (refraction), and its curvature
gathers light into bright lines (caustics).

Mouse   click to drop a stone, move to stir the water
Keys    esc quit

Run: uv run python examples/33_ripple_pool.py [--frames N]
"""

from pathlib import Path

import numpy as np
from _common import run_example

import kiln

FLOOR = Path(__file__).resolve().parent.parent / "docs/assets/images/pool-floor.jpg"
W, H = 1280, 800  # the window, in points
GRID_W, GRID_H = 512, 320  # the water's cells: 2.5 points each, the window's shape
RATE = 240  # simulation steps per second (four per frame at 60 fps)
SPEED = 120.0  # wave speed, in cells per second: the pool is crossed in about four seconds
DAMPING = 0.002  # the share of a cell's velocity lost each step: ripples last about two seconds
K_MAX = 0.7  # the largest c*dt/dx that is stable, just under 1/sqrt(2) for a 5-point Laplacian
SPLASH = (1.0, 4.0)  # a click's height and radius, in cells
STIR = (0.03, 3.0)  # the same for a stroke of the mouse, once per frame
BEND = 170.0  # refraction: cells of the floor's lookup per unit of slope, per cell
FOCUS = 30.0  # caustics: brightness per unit of curvature


def wave_k(speed: float, rate: float = RATE) -> float:
    """The wave's step in cells, c*dt/dx, kept at or under ``K_MAX`` so the water stays stable."""
    return min(speed / rate, K_MAX)


STEP = """
uniform sampler2D state;      // r: height, g: height one step ago
uniform float k2;             // (c*dt/dx)^2
uniform float keep;           // 1 - damping
uniform vec4 poke;            // a stroke from (x, y) to (z, w), in cells
uniform vec3 shape;           // the stroke's height, radius, and whether it starts at rest
vec4 shade(Material m) {
    ivec2 p = ivec2(floor(m.position));
    vec4 s = texelFetch(state, p, 0);
    float h = s.r;
    float lap = texelFetch(state, p + ivec2(1, 0), 0).r + texelFetch(state, p - ivec2(1, 0), 0).r
              + texelFetch(state, p + ivec2(0, 1), 0).r + texelFetch(state, p - ivec2(0, 1), 0).r
              - 4.0 * h;                       // the edges read their own edge: a wall
    float next = h + (h - s.g) * keep + k2 * lap;
    vec2 a = poke.xy, ab = poke.zw - poke.xy;
    vec2 c = vec2(p) + 0.5;
    float t = clamp(dot(c - a, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
    vec2 d = c - (a + ab * t);
    float lift = shape.x * exp(-dot(d, d) / (2.0 * shape.y * shape.y));
    return vec4(next + lift, h + shape.z * lift, 0.0, 1.0);
}
"""

SHADE = """
uniform sampler2D state;      // the water: height in red
uniform sampler2D floor_pic;  // the pool's floor, a photograph
uniform float bend;           // how far the height's slope moves the floor's lookup, in cells
uniform float focus;          // how bright the water's curvature makes a caustic
float height(vec2 uv) {
    return texture(state, uv).r;
}
vec4 shade(Material m) {
    vec2 cell = 1.0 / vec2(textureSize(state, 0));
    float h = height(m.uv);
    float l = height(m.uv - vec2(cell.x, 0.0)), r = height(m.uv + vec2(cell.x, 0.0));
    float u = height(m.uv - vec2(0.0, cell.y)), d = height(m.uv + vec2(0.0, cell.y));
    vec2 slope = 0.5 * vec2(r - l, d - u);               // per cell: the surface's tilt
    float curve = l + r + u + d - 4.0 * h;               // negative on a crest: it gathers light
    vec3 floor_rgb = texture(floor_pic, m.uv - slope * bend * cell).rgb;
    float light = clamp(-curve * focus, -0.5, 3.0);
    vec3 lit = floor_rgb * (1.0 + 0.8 * light) + vec3(0.5, 0.8, 0.9) * max(light - 0.25, 0.0);
    return vec4(lit, 1.0);
}
"""

NO_POKE = (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)  # (x0, y0, x1, y1, height, radius, at_rest)


class WaveSim:
    """The water: height and previous height per cell in a float Fbo, stepped by a shader."""

    def __init__(
        self,
        width: int = GRID_W,
        height: int = GRID_H,
        speed: float = SPEED,
        damping: float = DAMPING,
        rate: float = RATE,
    ) -> None:
        f32 = kiln.TextureFormat.RGBA32F
        self.fbos = [kiln.Fbo(width, height, f32), kiln.Fbo(width, height, f32)]
        self.shader = kiln.Shader(STEP)
        self.k = wave_k(speed, rate)
        self.damping = damping

    @property
    def state(self) -> kiln.Fbo:
        """The newest state: height in red, the step before it in green."""
        return self.fbos[0]

    def step(self, poke: tuple = NO_POKE) -> None:
        """One step. ``poke`` lifts the water along a stroke, as ``NO_POKE`` shows."""
        src, dst = self.fbos
        sh = self.shader
        sh["state"] = src
        sh["k2"] = self.k * self.k
        sh["keep"] = 1.0 - self.damping
        sh["poke"] = poke[:4]
        sh["shape"] = poke[4:]
        with dst, sh:
            kiln.blend(kiln.Blend.REPLACE)
            kiln.rect(0, 0, dst.width, dst.height)
        self.fbos.reverse()

    def read(self) -> np.ndarray:
        """The state as an (h, w, 2) array: height, then the height one step before."""
        return self.state.read()[..., :2]


class RipplePool(kiln.App):
    def setup(self):
        self.sim = WaveSim()
        self.shader = kiln.Shader(SHADE)
        self.shader["floor_pic"] = kiln.Image(FLOOR)
        self.shader["bend"] = BEND
        self.shader["focus"] = FOCUS
        self.mouse = None  # where the mouse was when last seen
        self.stroke = None  # the poke waiting for the next step
        self.splash = None

    def to_cells(self, x: float, y: float) -> tuple[float, float]:
        state = self.sim.state
        return x * state.width / kiln.window.width, y * state.height / kiln.window.height

    def mouse_moved(self, x, y):
        here = self.to_cells(x, y)
        start = self.stroke[:2] if self.stroke else self.mouse  # a stroke no step has taken yet
        if start is not None and self.splash is None:
            self.stroke = (*start, *here, *STIR, 0.0)
        self.mouse = here

    def mouse_dragged(self, x, y, button):
        self.mouse_moved(x, y)

    def mouse_pressed(self, x, y, button):
        here = self.to_cells(x, y)
        self.splash = (*here, *here, *SPLASH, 1.0)
        self.mouse = here

    def update(self):
        for _ in kiln.clock.fixed_steps(RATE, max_steps=8):
            poke = self.splash or self.stroke or NO_POKE
            self.splash = self.stroke = None
            self.sim.step(poke)

    def draw(self):
        self.shader["state"] = self.sim.state
        with self.shader:
            kiln.rect(0, 0, kiln.window.width, kiln.window.height)


def main() -> None:
    run_example(RipplePool(), W, H, "ripple pool")


if __name__ == "__main__":
    main()
