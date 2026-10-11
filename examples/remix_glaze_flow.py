"""Running Glaze: copper red melts on a shino wall and runs down it in rivulets and beads.

Inspired by Generative Design's M_1_5_02, for the idea only, as ported to Rust in nannou:
https://github.com/nannou-org/nannou/tree/master/generative_design/random_and_noise/m_1_5_02.rs
The original is by Benedikt Groß, Hartmut Bohnacker, Julia Laub and Claudius Lazzeroni,
licensed Apache-2.0; nannou is MIT OR Apache-2.0. No code from either is used.
See NOTICE in this directory.

Eight thousand agents are drops of molten glaze on the vertical wall of a pot at
peak temperature. Gravity pulls them down while a slowly changing noise relief
steers them sideways into its valleys, so they gather into rivulets, slow down
as the glaze stiffens lower on the wall, and stop in drips that end in beads.
Every agent lays down a little glaze in a float canvas, and the canvas is read
as glaze thickness, never cleared, only very slowly thinned: a thin copper red
is a pink veil over the pale shino under it, a thick one pools to deep oxblood,
and the thickness also gives the glass its relief, so the runs catch a gloss.
Agents that run down are reborn on the shoulder, where the copper red was
dipped. The mouse is a torch: where it points, the glaze runs hotter and
faster and glows on the pyrometric ramp.

Mouse   move to play a torch over the wall; drag sideways to tilt the pot
Keys    space pause   c a freshly dipped pot   h caption   esc quit

Run: uv run python examples/remix_glaze_flow.py [--frames N]
"""

import numpy as np
from _common import run_example
from _kiln_touch import caption, glaze, heat

import kiln
from kiln import BlendMode, TextureFormat

W, H = 1280, 800
N = 8000  # drops of glaze
GRID = (160, 100)  # the noise relief is worked out on this grid, then sampled
DIP = 0.26  # the copper red was dipped over the top of the wall, to here
FOOT = 0.86  # below this the foot is bare clay
GRAVITY = 46.0  # points per second, on a hot wall
STEER = 1100.0  # how hard the relief pushes drops into its valleys
DEPOSIT = 0.05  # glaze laid down per drop per frame
THIN = 1 / 255 / 4  # the canvas loses this share of its glaze a frame: a run lasts minutes
PREWARM = 420  # frames run before the first one is shown


def _vec3(rgb) -> str:
    """A 0-255 colour as a GLSL vec3 literal, 0-1."""
    r, g, b = (float(c) / 255 for c in rgb)
    return f"vec3({r:.4f}, {g:.4f}, {b:.4f})"


def _ramp_glsl(name: str, rgb: np.ndarray) -> str:
    """A colour ramp sampled into a GLSL function of t (0-1)."""
    n = len(rgb)
    stops = ", ".join(_vec3(c) for c in rgb)
    return f"""
const vec3 {name.upper()}[{n}] = vec3[{n}]({stops});
vec3 {name}(float t) {{
    float f = clamp(t, 0.0, 1.0) * {n - 1}.0;
    int i = min(int(f), {n - 2});
    return mix({name.upper()}[i], {name.upper()}[i + 1], f - float(i));
}}
"""


_T = np.linspace(0, 1, 13)
# The wall: copper red over shino, with a torch's glow on top.
WALL = (
    _ramp_glsl("heat_ramp", heat(_T))
    + _ramp_glsl("copper", glaze("copper_red", _T))
    + _ramp_glsl("shino", glaze("shino", _T))
    + f"const float DIP = {DIP};\nconst float FOOT = {FOOT};\n"
    + """
uniform sampler2D canvas;
uniform vec3 torch;          // x, y, strength
float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}
float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
}
float thickness(vec2 uv) {
    return texture(canvas, uv).r;
}
float coat(vec2 p, vec2 q) {
    // The dipped coat: thick on the shoulder, ending in a ragged dip line.
    float line = DIP + 0.05 * (vnoise(vec2(p.x * 0.01, 2.0)) - 0.5);
    return 1.6 * smoothstep(line + 0.03, line - 0.06, q.y) * (0.75 + 0.5 * vnoise(p * 0.02));
}
vec4 shade(Material m) {
    vec2 q = m.position / m.resolution;
    vec2 px = 1.0 / vec2(textureSize(canvas, 0));
    vec2 pp = vec2(m.resolution.x, m.resolution.y) * px;     // points per canvas pixel
    float t = thickness(m.uv) + coat(m.position, q);
    // The shino under it: creamy, flashed orange where the flame licked, a few iron specks.
    float mott = vnoise(m.position * 0.012) * 0.6 + vnoise(m.position * 0.05) * 0.4;
    float flash = smoothstep(0.35, 0.95, vnoise(m.position * vec2(0.004, 0.006) + 7.0));
    vec3 ground = shino(0.08 + 0.22 * mott + 0.55 * flash * q.y);
    vec2 cell = floor(m.position / 4.0);
    float speck = step(0.996, hash(cell)) * step(length(fract(m.position / 4.0) - 0.5), 0.35);
    ground = mix(ground, vec3(0.36, 0.2, 0.12), 0.6 * speck);
    // The foot is bare clay, toasted in the fire, below a wavy wax-resist line.
    float foot_line = FOOT + 0.012 * sin(q.x * 9.0 + 1.3) + 0.006 * vnoise(vec2(q.x * 40.0, 0.0));
    float foot = smoothstep(foot_line - 0.004, foot_line + 0.004, q.y);
    float below = q.y - foot_line;
    vec3 clay = mix(vec3(0.42, 0.22, 0.13), vec3(0.16, 0.09, 0.06), smoothstep(0.0, 0.08, below));
    clay = mix(clay, vec3(0.78, 0.36, 0.16), 0.7 * exp(-below * 90.0));  // the flame's blush
    clay *= 0.85 + 0.3 * mott;
    ground = mix(ground, clay, foot);
    // Copper red: a thin film is a pink veil, a thick one pools to deep oxblood, and the
    // thickest runs turn opalescent, the flambe's lavender streaks.
    float cover = 1.0 - exp(-t * 2.2);
    vec3 red = copper(0.12 + 0.88 * (1.0 - exp(-t * 0.6)));
    float streak = vnoise(m.position * vec2(0.08, 0.008));
    float opal = smoothstep(1.2, 3.5, t) * smoothstep(0.3, 0.8, streak);
    red = mix(red, vec3(0.5, 0.42, 0.62), 0.55 * opal);
    vec3 c = mix(ground, red, cover);
    // The glaze's relief catches the light: a gloss along the runs, lit from the top left.
    float tx = thickness(m.uv + vec2(px.x, 0.0)) - thickness(m.uv - vec2(px.x, 0.0));
    float ty = thickness(m.uv + vec2(0.0, px.y)) - thickness(m.uv - vec2(0.0, px.y));
    vec3 n = normalize(vec3(-tx * 5.0, -ty * 5.0, 1.0));
    vec3 l = normalize(vec3(-0.45, -0.6, 0.66));
    vec3 h = normalize(l + vec3(0.0, 0.0, 1.0));
    float spec = pow(max(dot(n, h), 0.0), 60.0) * smoothstep(0.05, 0.6, t);
    c *= 0.9 + 0.18 * dot(n, l);
    c += vec3(1.0, 0.95, 0.9) * spec * 0.5;
    // A glossy window reflection runs down the wall, and the wall curves away at the sides.
    c += vec3(1.0, 0.97, 0.92) * 0.07 * exp(-pow((q.x - 0.3) / 0.035, 2.0)) * (1.0 - foot);
    c *= 0.6 + 0.4 * pow(sin(3.14159 * q.x), 0.6);
    // The torch: molten glaze glowing on the pyrometric ramp.
    vec2 d = (m.position - torch.xy) / 150.0;
    float hot = torch.z * exp(-dot(d, d)) * (0.45 + 0.55 * cover);
    c = c * (1.0 - 0.6 * hot) + heat_ramp(hot) * hot * 1.4;
    return vec4(c, 1.0);
}
"""
)


class Remix(kiln.App):
    def setup(self):
        kiln.set_window_title("Running Glaze")
        kiln.set_frame_rate(60)
        self.rng = np.random.default_rng(1400)  # the kilns of Jingdezhen fire copper red
        self.paused = False
        self.caption = True
        self.t = 0.0
        self.steps = 0
        self.tilt = 0.0  # radians the pot leans, from dragging
        self.torch = np.array([W / 2, H / 2, 0.0])
        self.mouse_in = False
        gx, gy = GRID
        self.gx = np.linspace(0, W, gx)
        self.gy = np.linspace(0, H, gy)
        self.relief_x, self.relief_y = np.meshgrid(self.gx, self.gy)
        self.slope = np.zeros((gy, gx, 2))
        self.relief(0.0)
        self.canvas = kiln.Fbo(W, H, TextureFormat.RGBA32F)
        self.canvas.clear(0, 0, 0, 255)
        self.wall = kiln.Shader(WALL)
        self.wall["canvas"] = self.canvas
        self.dip()
        for _ in range(PREWARM):  # let the glaze run before the first frame is shown
            self.step(1 / 60)

    def dip(self):
        """A fresh pot: the glaze is all on the shoulder, every drop at the top."""
        self.pos = np.column_stack(
            [self.rng.uniform(0, W, N), self.rng.uniform(-10, H * DIP, N)]
        )  # fmt: skip
        self.size = self.rng.uniform(1.0, 3.2, N)
        # How much glaze each drop lays per step, as the red of its line: bigger drops lay more.
        amount = DEPOSIT * (0.6 + 0.4 * self.size / 3.2)
        self.colours = np.column_stack([amount * 255, np.zeros((N, 2)), np.full(N, 255.0)])
        self.stop = self.drip_ends(self.pos[:, 0])
        self.canvas.clear(0, 0, 0, 255)

    def drip_ends(self, x: np.ndarray) -> np.ndarray:
        """Where the glaze stiffens and stops: long runs in some places, short in others."""
        reach = kiln.noise(x * 0.006, self.t * 0.01)
        long_run = self.rng.random(len(x)) ** 3  # a few drops run much further
        return H * np.minimum(DIP + 0.05 + 0.4 * reach**1.5 + 0.3 * long_run, FOOT - 0.03)

    def relief(self, t: float):
        """The noise relief on the wall, and its slope, which steers the drops."""
        z = kiln.noise(self.relief_x * 0.011, self.relief_y * 0.002, t * 0.02)
        z += 0.5 * kiln.noise(self.relief_x * 0.03, self.relief_y * 0.006, t * 0.03 + 5)
        dzdy, dzdx = np.gradient(z, self.gy, self.gx)
        self.slope[..., 0], self.slope[..., 1] = dzdx, dzdy

    def sample_slope(self, p: np.ndarray) -> np.ndarray:
        """The relief's slope at points ``p``, bilinearly from the grid."""
        gx, gy = GRID
        fx = np.clip(p[:, 0] / W * (gx - 1), 0, gx - 1.001)
        fy = np.clip(p[:, 1] / H * (gy - 1), 0, gy - 1.001)
        ix, iy = fx.astype(np.int32), fy.astype(np.int32)
        ux, uy = (fx - ix)[:, None], (fy - iy)[:, None]
        s = self.slope
        top = s[iy, ix] * (1 - ux) + s[iy, ix + 1] * ux
        bottom = s[iy + 1, ix] * (1 - ux) + s[iy + 1, ix + 1] * ux
        return top * (1 - uy) + bottom * uy

    def step(self, dt: float):
        """Moves every drop and lays its glaze into the canvas."""
        self.t += dt
        self.steps += 1
        if self.steps % 12 == 0:
            self.relief(self.t)
        p = self.pos
        old = p.copy()
        # Stiffer as it nears its stop: the glaze cools as it runs down the wall.
        left = np.clip((self.stop - p[:, 1]) / (H * 0.25), 0.0, 1.0)
        fluid = 0.08 + 0.92 * left**0.7
        hot = np.zeros(N)
        if self.torch[2] > 0.01:
            d2 = ((p - self.torch[:2]) ** 2).sum(axis=1)
            hot = self.torch[2] * np.exp(-d2 / 150.0**2)
            fluid = fluid + 1.5 * hot
        slope = self.sample_slope(p)
        vx = -slope[:, 0] * STEER + np.sin(self.tilt) * GRAVITY
        vy = GRAVITY * np.cos(self.tilt) * (0.6 + 0.4 * self.size / 3.2) - slope[:, 1] * 2000
        vy = np.maximum(vy, 4.0)
        p[:, 0] += vx * fluid * dt
        p[:, 1] += vy * fluid * dt
        # Lay the glaze: one translucent line per drop, thicker where it moves slowly.
        width = self.size * (1.0 - 0.3 * hot)
        with self.canvas:
            kiln.enable_alpha_blending()
            kiln.set_color(0, 0, 0, 255 * THIN)
            kiln.draw_rectangle(0, 0, W, H)
            kiln.enable_blend_mode(BlendMode.ADD)
            for lo, hi in ((0.0, 1.4), (1.4, 2.0), (2.0, 9.0)):  # draw_lines has one width
                sel = (width >= lo) & (width < hi)
                kiln.set_line_width((lo + min(hi, 3.0)) / 2)
                kiln.draw_lines(old[sel], p[sel], self.colours[sel])
            # Drops that reached their stop leave a bead, and start again on the shoulder.
            done = (p[:, 1] >= self.stop) | (p[:, 0] < -20) | (p[:, 0] > W + 20)
            if done.any():
                beads = done & (p[:, 1] >= self.stop)
                r = self.size[beads] * 1.2
                kiln.draw_circles(p[beads], r, (DEPOSIT * 255, 0, 0, 255))
                k = int(done.sum())
                p[done] = np.column_stack(
                    [self.rng.uniform(0, W, k), self.rng.uniform(-10, H * DIP, k)]
                )  # fmt: skip
                self.stop[done] = self.drip_ends(p[done, 0])

    def update(self):
        dt = min(kiln.get_last_frame_time(), 1 / 20)
        x, y = self.mouse_x, self.mouse_y
        self.mouse_in = 0 <= x < W and 0 <= y < H
        target = 1.0 if self.mouse_in else 0.0
        self.torch[2] += (target - self.torch[2]) * min(1.0, dt * 2.0)
        if self.mouse_in:
            self.torch[:2] += (np.array([x, y]) - self.torch[:2]) * min(1.0, dt * 6.0)
        self.tilt *= 1.0 - min(1.0, dt * 0.3)  # the pot slowly rights itself
        if not self.paused:
            self.step(dt)

    def draw(self):
        self.wall["torch"] = tuple(self.torch)
        kiln.set_color(255)
        with self.wall:
            self.canvas.draw(0, 0, W, H)
        if self.caption:
            caption(
                "Running Glaze",
                f"{N:,} drops on a noise relief, copper red over shino, thick where it pools",
                "after Generative Design M_1_5_02",
            )

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("c"):
            self.dip()
        elif key == ord("h"):
            self.caption = not self.caption

    def mouse_dragged(self, x, y, button):
        dx = x - kiln.get_previous_mouse_x()
        self.tilt = float(np.clip(self.tilt + dx * 0.002, -0.5, 0.5))


if __name__ == "__main__":
    run_example(Remix(), W, H, "Running Glaze")
