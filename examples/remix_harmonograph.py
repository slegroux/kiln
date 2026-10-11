"""Luster: a damped harmonograph draws itself in gold on a tenmoku jar, then cools.

Inspired by Generative Design's M_2_3_01 and M_2_3_02, for the idea only, as ported to
Rust in nannou:
https://github.com/nannou-org/nannou/tree/master/generative_design/oscillation_figures/m_2_3_01.rs
https://github.com/nannou-org/nannou/tree/master/generative_design/oscillation_figures/m_2_3_02.rs
The originals are by Benedikt Groß, Hartmut Bohnacker, Julia Laub and Claudius
Lazzeroni, licensed Apache-2.0; nannou is MIT OR Apache-2.0. No code from either is
used. See NOTICE in this directory.

Three pendulums swing a pen: one across, one up and down, and a rotary one that
turns the table under it. Their frequencies sit near a simple ratio, a little
detuned, so the figure precesses as it closes, and every swing loses a little
to friction, so it spirals in. The whole figure is drawn again every frame, as
up to about twenty-five thousand bulk line segments added into a float canvas, while the
pen runs ahead and the ratio drifts, so the drawing breathes. It is gold luster
fired onto a tenmoku glaze: wide early swings are bright gold, and as the swing
decays the line cools on the pyrometric ramp to ember and then to dull red,
while the pen itself burns white-hot. Dense crossings build up a luster sheen.
When a figure has run down it cools away and a new ratio swings in.

Mouse   move left and right to choose the ratio (it snaps to near-simple
        fractions), up and down to detune it; click to start a new figure
Keys    space pause   h caption   esc quit

Run: uv run python examples/remix_harmonograph.py [--frames N]
"""

import math
from fractions import Fraction

import numpy as np
from _common import run_example
from _kiln_touch import EMBER, caption, glaze, heat

import kiln
from kiln import BlendMode, TextureFormat

W, H = 1280, 800
SS = 2  # the canvas has twice the window's resolution
CX, CY = W * 0.5, H * 0.47  # the figure's centre
REACH = 318.0  # the figure's radius at full swing, in points
CYCLES = 165  # swings of the fastest pendulum in one figure
SEGMENTS_PER_CYCLE = 150  # line segments per cycle of the fastest pendulum
MAX_SEGMENTS = 30_000  # a ratio steered up by the mouse is drawn a little coarser
DRAW_SECONDS = 22.0  # how long the pen takes to run a figure down
COOL_SECONDS = 4.0  # then the figure cools away
LAST = 0.05  # the swing left at the end of a figure, as a share of the first
FADE = 70  # how much of the canvas fades each frame (0-255): a short afterglow
MOUSE_IN_STILL = False  # the stills' scripted loop would keep changing the ratio
# Simple ratios a harmonograph draws beautifully, slow to fast.
RATIOS = sorted({Fraction(p, q) for p in range(1, 6) for q in range(1, 6) if 1 < p / q <= 4})
RATIO_VALUES = np.array([float(r) for r in RATIOS])
# The line's colour by swing (0 run down, 1 full): gold luster cooling to ember and dull red.
_S = np.linspace(0, 1, 256)
_GOLD = glaze("gold", 0.62 - 0.3 * _S)
_COOL = heat(0.22 + 0.25 * _S) * 0.7 + np.array(EMBER) * 0.3
_MIX = np.clip((_S - 0.18) / 0.5, 0, 1)[:, None]
LINE_RGB = (_COOL * (1 - _MIX) + _GOLD * _MIX).astype(np.float32)
HEAT_LUT = heat(_S).astype(np.float32)

# The canvas holds added light; this tone-maps it over a tenmoku glaze with hare's-fur
# streaks running down the glossy wall of a jar, breaking to rust at the lip.
TENMOKU = """
uniform vec3 deep;
uniform vec3 rust;
uniform vec3 gold;
uniform vec2 centre;
uniform float glow;
float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}
float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
}
vec4 shade(Material m) {
    vec2 q = m.position / m.resolution;
    vec2 d = m.position - centre;
    // Hare's fur: fine rust streaks running down the wall, where iron broke through.
    float fine = vnoise(vec2(m.position.x * 0.55, m.position.y * 0.004));
    float tufts = vnoise(vec2(m.position.x * 0.02, m.position.y * 0.006 + 3.0));
    float fur = smoothstep(0.5, 0.95, fine) * smoothstep(0.25, 0.8, tufts);
    fur *= 1.0 - 0.7 * smoothstep(0.3, 1.0, q.y);         // the streaks thin as they run
    // At the lip the glaze runs thin and breaks to rust; lower down it pools near black.
    float lip = smoothstep(0.09, 0.0, q.y + 0.025 * vnoise(vec2(m.position.x * 0.02, 1.0)));
    vec3 c = mix(deep, rust, fur * 0.45 + lip * 0.8);
    c *= 0.55 + 0.45 * sin(3.14159 * q.x);                  // the wall curves away at the sides
    c *= 1.1 - 0.3 * q.y;
    // The glossy wall catches a window: a soft vertical highlight.
    float shine = exp(-pow((q.x - 0.27) / 0.06, 2.0)) * (0.6 + 0.4 * fine);
    c += vec3(0.95, 0.85, 0.72) * 0.045 * shine;
    // The luster: added light, tone-mapped, a little iridescent where it is dense.
    vec3 light = 1.0 - exp(-m.color.rgb * 1.25);
    float dense = clamp(dot(m.color.rgb, vec3(0.33)) - 0.6, 0.0, 2.0);
    vec3 sheen = 0.5 + 0.5 * cos(6.28318 * (dense * 0.35 + vec3(0.0, 0.12, 0.3)));
    light = mix(light, light * (0.65 + 0.5 * sheen), 0.35 * smoothstep(0.0, 1.0, dense));
    c = c + light * (1.0 - c);                               // screen the luster over it
    c += gold * glow * 0.04 * exp(-pow(length(d) / 420.0, 2.0));
    return vec4(c, 1.0);
}
"""


class Figure:
    """One harmonograph figure: three damped pendulums and where the pen has got to."""

    def __init__(self, rng: np.random.Generator, ratio: float):
        self.ratio = ratio  # the fast pendulum's frequency over the slow one's
        self.target = ratio
        self.detune = rng.uniform(0.002, 0.006) * rng.choice([-1, 1])
        self.phase = rng.uniform(0, math.tau, 3)
        self.amp = np.array([1.0, 0.92, rng.uniform(0.18, 0.32)])
        # Each pendulum loses its swing at its own pace, all reaching about LAST by the end.
        span = math.tau * CYCLES / max(1.0, ratio)  # in swings of the slow pendulum
        self.decay = math.log(1 / LAST) / span * rng.uniform(0.8, 1.2, 3)
        self.rotary = rng.choice([-1.0, 1.0])  # the table turns at the slow pendulum's pace
        self.span = span
        self.clock = 0.0  # how far through its drawing time the figure is, 0-1
        self.pen = 0.0  # how far the pen has run, 0-1: fast through the wide early swings
        self.age = 0.0  # seconds since the figure ran down

    def curve(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The pen's positions at pendulum times ``s``, and its swing there (0-1).

        Returns:
            An (n, 2) array of points in the window and an (n,) array of the swing,
            the slowest pendulum's amplitude as a share of its first.
        """
        r = self.ratio + self.detune
        fx, fy, fr = 1.0, r, self.rotary * (1.0 + self.detune * 0.5)
        ex = np.exp(-self.decay[0] * s)
        ey = np.exp(-self.decay[1] * s)
        er = np.exp(-self.decay[2] * s) * self.amp[2]
        x = self.amp[0] * ex * np.sin(fx * s + self.phase[0]) + er * np.cos(fr * s)
        y = self.amp[1] * ey * np.sin(fy * s + self.phase[1]) + er * np.sin(fr * s)
        scale = REACH / (self.amp[0] + self.amp[2])
        xy = np.column_stack([CX + x * scale, CY + y * scale])
        return xy, np.maximum(ex, ey)


class Remix(kiln.App):
    def setup(self):
        kiln.set_window_title("Luster")
        kiln.set_frame_rate(60)
        self.rng = np.random.default_rng(1185)  # Song dynasty Jian ware, hare's fur tenmoku
        self.paused = False
        self.caption = True
        self.steer = None  # the ratio and detune the mouse asks for, or None
        self.figure = Figure(self.rng, 3 / 2)
        self.figure.clock = 0.45  # start well into the first figure
        self.figure.pen = 1.0 - (1.0 - self.figure.clock) ** 1.6
        self.canvas = kiln.Fbo(W * SS, H * SS, TextureFormat.RGBA16F)
        self.canvas.clear(0, 0, 0, 255)
        self.tenmoku = kiln.Shader(TENMOKU)
        self.tenmoku["deep"] = (0.055, 0.03, 0.022)
        self.tenmoku["rust"] = tuple(glaze("tenmoku", 0.25)[0] / 255)
        self.tenmoku["gold"] = tuple(glaze("gold", 0.3)[0] / 255)
        self.tenmoku["centre"] = (CX, CY)
        self.head = np.zeros(2)

    def new_figure(self):
        """Starts a new figure on a ratio near the last one, or the one the mouse asks for."""
        if self.steer is not None:
            ratio = self.steer[0]
        else:
            ratio = float(self.rng.choice(RATIOS))
            while abs(ratio - self.figure.ratio) < 1e-6:
                ratio = float(self.rng.choice(RATIOS))
        self.figure = Figure(self.rng, ratio)
        if self.steer is not None:
            self.figure.detune = self.steer[1]

    def update(self):
        dt = min(kiln.get_last_frame_time(), 1 / 20)
        if self.paused:
            return
        f = self.figure
        if f.clock < 1.0:
            f.clock = min(1.0, f.clock + dt / DRAW_SECONDS)
            f.pen = 1.0 - (1.0 - f.clock) ** 1.6
        else:
            f.age += dt
            if f.age > COOL_SECONDS:
                self.steer = None  # the mouse had its figure; let new ratios swing in again
                self.new_figure()
                f = self.figure
        # The ratio glides to what the mouse asks for, and the detune drifts slowly.
        if self.steer is not None:
            f.target, detune = self.steer
            f.detune += (detune - f.detune) * min(1.0, dt * 2.0)
        f.ratio += (f.target - f.ratio) * min(1.0, dt * 1.5)
        f.detune += math.sin(kiln.get_elapsed_time() * 0.13) * 0.00004

    def draw_figure(self):
        """Draws the figure so far into the canvas, as one bulk call of added light."""
        f = self.figure
        fast = max(1.0, abs(f.ratio), abs(f.rotary))
        n = int(f.span / math.tau * fast * SEGMENTS_PER_CYCLE * f.pen) + 2
        n = min(n, MAX_SEGMENTS)
        s = np.linspace(0.0, f.span * f.pen, n)
        xy, swing = f.curve(s)
        self.head = xy[-1]
        cool = 1.0 - min(1.0, f.age / COOL_SECONDS)  # 1 while drawing, 0 once cooled away
        level = np.clip((swing - LAST) / (1 - LAST), 0, 1)
        # Once the pen stops, the whole figure cools down the ramp: gold, ember, dull red, gone.
        rgb = LINE_RGB[(level * cool * 255).astype(np.int32)]
        # Each segment adds a little light: less where the loops crowd in the middle.
        alpha = (0.1 + 0.32 * level) * cool
        # The last stretch behind the pen is still hot, white heat fading back into the line.
        behind = np.clip((s[-1] - s) / (math.tau * 1.2), 0, 1)[:-1]
        hot = (1.0 - behind) ** 2 * (f.age == 0.0)
        hot_rgb = HEAT_LUT[(np.clip(0.55 + 0.45 * hot, 0, 1) * 255).astype(np.int32)]
        mix = hot[:, None]
        rgb = rgb[:-1] * (1 - mix) + hot_rgb * mix
        alpha = alpha[:-1] + 0.6 * hot
        colours = np.column_stack([rgb, np.clip(alpha, 0, 1) * 255])
        with self.canvas:
            kiln.enable_alpha_blending()
            kiln.set_color(0, 0, 0, FADE)
            kiln.draw_rectangle(0, 0, W * SS, H * SS)
            kiln.enable_blend_mode(BlendMode.ADD)
            kiln.scale(SS)
            kiln.set_line_width(1.1)
            kiln.draw_lines(xy[:-1], xy[1:], colours)

    def draw(self):
        if not self.paused:
            self.draw_figure()
        self.tenmoku["glow"] = float(self.figure.pen * (1 - min(1.0, self.figure.age)))
        kiln.set_color(255)
        with self.tenmoku:
            self.canvas.draw(0, 0, W, H)
        f = self.figure
        if f.age == 0.0:  # the pen, burning white-hot
            kiln.enable_blend_mode(BlendMode.ADD)
            x, y = self.head
            for r, a in ((26, 10), (12, 28), (5, 90), (2.2, 255)):
                kiln.set_color(*heat(0.75 + 0.25 * (r < 6))[0], a)
                kiln.draw_circle(x, y, r)
            kiln.enable_alpha_blending()
        if self.caption:
            frac = Fraction(f.target).limit_denominator(6)
            caption(
                "Luster",
                f"three damped pendulums near {frac.numerator}:{frac.denominator},"
                " gold on tenmoku, cooling as the swing decays",
                "after Generative Design M_2_3",
            )

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("h"):
            self.caption = not self.caption

    def mouse_moved(self, x, y):
        if not (0 <= x < W and 0 <= y < H):
            return
        n = len(RATIO_VALUES)
        ratio = float(RATIO_VALUES[min(n - 1, int(x / W * n))])
        detune = (y / H - 0.5) * 0.02
        self.steer = (ratio, detune)

    def mouse_exited(self, x, y):
        self.steer = None

    def mouse_pressed(self, x, y, button):
        self.mouse_moved(x, y)
        self.new_figure()


if __name__ == "__main__":
    run_example(Remix(), W, H, "Luster")
