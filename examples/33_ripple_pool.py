"""A pool of water that ripples where you touch it.

The surface is the damped 2D wave equation, solved on the GPU: a float texture holds the
height of the water and its height one step ago, and one draw over the texture moves
every cell to the next step (the ping-pong of the GPGPU tutorial). The steps run on
`kiln.clock.fixed_steps`, so the water behaves the same at 30 or 144 fps. The water's
slope bends the photograph of the pool's floor under it (refraction), and its curvature
gathers light into bright lines (caustics).

Camera  move in front of the camera and the water ripples where you moved: the camera's
        picture, mirrored like a selfie, becomes a mask of what moved, and the mask lifts the
        water. Standing still makes no waves. A sudden change of light (a lamp) is ignored.
Mouse   without a camera (or without the "video" extra, or the camera's permission), the
        mouse stirs the water instead, and the example says so: click to drop a stone,
        move to stir
Keys    esc quit

Run: uv run python examples/33_ripple_pool.py [--frames N]
"""

import sys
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
CAM_W, CAM_H = 160, 90  # the camera's picture, shrunk to this before anything is computed on it
SMOOTH = 0.1  # seconds: a motion fades out over about this long
THRESHOLD = 0.02  # the smoothed brightness change that counts as motion (sensor noise is ~0.01)
CONTRAST = 8.0  # the mask is 1 where the smoothed change is THRESHOLD + 1/CONTRAST or more
LIGHT_JUMP = 0.03  # a change of the picture's mean brightness this big in a frame is a light
STRENGTH = 0.8  # height lifted per second where the mask is 1
STALE = 0.5  # seconds without a camera frame before the mask is dropped


def wave_k(speed: float, rate: float = RATE) -> float:
    """The wave's step in cells, c*dt/dx, kept at or under ``K_MAX`` so the water stays stable."""
    return min(speed / rate, K_MAX)


STEP = """
uniform sampler2D state;      // r: height, g: height one step ago
uniform float k2;             // (c*dt/dx)^2
uniform float keep;           // 1 - damping
uniform vec4 poke;            // a stroke from (x, y) to (z, w), in cells
uniform vec3 shape;           // the stroke's height, radius, and whether it starts at rest
uniform sampler2D force;      // the camera's motion, over the whole pool, red channel
uniform float push;           // height lifted per step where the force is 1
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
    vec2 uv = (vec2(p) + 0.5) / vec2(textureSize(state, 0));
    next += push * texture(force, uv).r;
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
        self.push = STRENGTH / rate
        self.force = kiln.Texture(format=f32)  # what lifts the water, at any resolution
        self.set_force(np.zeros((CAM_H, CAM_W), np.float32))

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
        sh["force"] = self.force
        sh["push"] = self.push
        with dst, sh:
            kiln.blend(kiln.Blend.REPLACE)
            kiln.rect(0, 0, dst.width, dst.height)
        self.fbos.reverse()

    def set_force(self, force: np.ndarray) -> None:
        """Lifts the water where ``force`` (an (h, w) float array over the pool) is above 0."""
        self.force.upload(force)

    def read(self) -> np.ndarray:
        """The state as an (h, w, 2) array: height, then the height one step before."""
        return self.state.read()[..., :2]


LUMA = np.array([0.299, 0.587, 0.114], np.float32) / 255


class Motion:
    """Camera frames to a mask of where things moved: (CAM_H, CAM_W) floats, 0 to 1.

    A frame is shrunk to 160 x 90 and mirrored, so the water shows what the camera sees as
    a mirror would. The brightness change since the last frame, smoothed over time, is the
    motion; the mask is that, past a threshold and blurred. A frame whose mean brightness
    jumped (a lamp) counts as no change.
    """

    def __init__(self) -> None:
        self.prev: np.ndarray | None = None
        self.mean = 0.0
        self.time = 0.0
        self.smooth = np.zeros((CAM_H, CAM_W), np.float32)
        self.mask = np.zeros((CAM_H, CAM_W), np.float32)

    @staticmethod
    def shrink(rgba: np.ndarray) -> np.ndarray:
        """The frame's brightness, 0 to 1, mirrored, as (CAM_H, CAM_W): 2 x 2 samples a cell."""
        h, w = rgba.shape[:2]
        ys = ((np.arange(2 * CAM_H) + 0.5) * h / (2 * CAM_H)).astype(np.intp)
        xs = ((np.arange(2 * CAM_W) + 0.5) * w / (2 * CAM_W)).astype(np.intp)
        pixels = np.ascontiguousarray(rgba).view(np.uint32)[..., 0]  # a pixel in one gather
        taken = pixels[ys[:, None], xs[None, ::-1]].view(np.uint8).reshape(2 * CAM_H, 2 * CAM_W, 4)
        grey = taken[..., :3] @ LUMA
        return grey.reshape(CAM_H, 2, CAM_W, 2).mean(axis=(1, 3))

    def update(self, rgba: np.ndarray, now: float) -> np.ndarray:
        """Takes the camera's next frame, at time ``now`` in seconds, and returns the mask."""
        grey = self.shrink(rgba)
        mean = float(grey.mean())
        if self.prev is not None:
            moved = np.abs(grey - self.prev)
            if abs(mean - self.mean) > LIGHT_JUMP:
                moved[:] = 0.0
            fade = np.exp(-max(now - self.time, 0.0) / SMOOTH)
            self.smooth = self.smooth * fade + moved * (1.0 - fade)
            mask = np.clip((self.smooth - THRESHOLD) * CONTRAST, 0.0, 1.0)
            self.mask = blur(blur(mask))
        self.prev, self.mean, self.time = grey, mean, now
        return self.mask


def blur(a: np.ndarray) -> np.ndarray:
    """A 3 x 3 binomial blur, the edges kept."""
    p = np.pad(a, 1, mode="edge")
    a = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    return (a[:, :-2] + 2 * a[:, 1:-1] + a[:, 2:]) / 4


class RipplePool(kiln.App):
    def __init__(self, camera=None):
        self.camera = camera  # anything with .pixels and .new_frame; None opens the camera

    def setup(self):
        self.sim = WaveSim()
        self.motion = Motion()
        self.told = False
        self.seen = -1.0  # when the camera's last frame came
        if self.camera is None:
            self.camera = self.open_camera()
        self.shader = kiln.Shader(SHADE)
        self.shader["floor_pic"] = kiln.Image(FLOOR)
        self.shader["bend"] = BEND
        self.shader["focus"] = FOCUS
        self.mouse = None  # where the mouse was when last seen
        self.stroke = None  # the poke waiting for the next step
        self.splash = None

    def say(self, text: str) -> None:
        """Tells the user once, on stderr."""
        if not self.told:
            self.told = True
            print(f"ripple pool: {text}; the mouse stirs the water instead", file=sys.stderr)

    def open_camera(self):
        """The first camera, or None, saying why: no "video" extra, no camera, no permission."""
        try:
            if not kiln.Webcam.list_devices():
                raise RuntimeError("no camera found")
            return kiln.Webcam()
        except (ImportError, RuntimeError, ValueError) as error:
            self.say(str(error).splitlines()[0])

    def watch(self) -> None:
        """Turns the camera's newest frame into force on the water."""
        now = kiln.clock.time
        try:
            if self.camera.new_frame and self.camera.pixels.size:
                mask = self.motion.update(self.camera.pixels, now)
                self.sim.set_force(mask - mask.mean())  # a body moves water, it adds none
                self.seen = now
        except (RuntimeError, TimeoutError, ValueError) as error:
            self.camera = None
            self.say(f"the camera failed ({str(error).splitlines()[0]})")
        if self.camera is None or now - self.seen > STALE:  # the camera froze, or is gone
            if self.motion.mask.any():
                self.motion = Motion()
                self.sim.set_force(self.motion.mask)

    def to_cells(self, x: float, y: float) -> tuple[float, float]:
        state = self.sim.state
        return x * state.width / kiln.window.width, y * state.height / kiln.window.height

    def mouse_moved(self, x, y):
        if self.camera is not None:
            return  # the camera is the source; the mouse is only its fallback
        here = self.to_cells(x, y)
        start = self.stroke[:2] if self.stroke else self.mouse  # a stroke no step has taken yet
        if start is not None and self.splash is None:
            self.stroke = (*start, *here, *STIR, 0.0)
        self.mouse = here

    def mouse_dragged(self, x, y, button):
        self.mouse_moved(x, y)

    def mouse_pressed(self, x, y, button):
        if self.camera is not None:
            return
        here = self.to_cells(x, y)
        self.splash = (*here, *here, *SPLASH, 1.0)
        self.mouse = here

    def update(self):
        if self.camera is not None:
            self.watch()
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
