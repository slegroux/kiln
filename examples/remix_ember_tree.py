"""Ember Tree: a charred tree, twelve forks deep, still burning at every tip.

Inspired by p5.js' Recursive Tree example, for the idea only:
https://p5js.org/examples/Repetition-Recursive-Tree/
The example is licensed CC BY-NC-SA 4.0; no code or text from it is used here.
See NOTICE in this directory.

The original draws a branch, turns, shrinks it by a third and calls itself twice,
with the turn set by the mouse. This version keeps that rule, the mouse and the
recursion, but unrolls it into numpy: each generation of branches is worked out at
once from the one before, so the tree forks twelve times (8,191 branches) and
each generation is drawn in one bulk call: tapering chains of discs for the thick
wood, lines for the twigs. It is a tree after the fire went through. The trunk is
ash-grey bark and the limbs char darker as they thin, with cracks that still glow
inside the thick wood; every tip is an ember that breathes on the pyrometric ramp
as slow waves of heat pass through the crown. Each branch grows a little crooked,
a slow wind sways the whole crown, twigs most, and sparks lift off the hottest
tips, ride the draught up and cool from yellow to dull red before they go out,
leaving trails on a canvas that fades rather than clears.

Mouse   move left and right to open or close the forks (from straight up to a
        right angle); click to fan the embers into a shower of sparks
Keys    space pause   h caption   esc quit

Run: uv run python examples/remix_ember_tree.py [--frames N]
"""

import math

import numpy as np
from _common import run_example
from _kiln_touch import CLAY, caption, heat, with_alpha

import kiln
from kiln import BlendMode, TextureFormat

W, H = 1280, 800
DEPTH = 12  # forks after the trunk: 2**13 - 1 = 8,191 branches, 4,096 tips
ROOT = (W / 2, H - 50)
TRUNK = 168.0  # the trunk's length; each branch is about two thirds of its parent
TRUNK_WIDTH = 30.0
SPARKS = 3000  # the spark pool
SPARK_FADE = 52  # how much the spark canvas fades per frame, 0-255
BARK = np.array((52, 44, 41), dtype=float)  # ash-grey bark on the trunk
CHAR = np.array((12, 7, 6), dtype=float)  # the char of the thinnest twigs
COALS = 4200
COAL_BINS = 96  # the bed breathes in this many strips
SWAY_LEVELS = 11  # generations with their own sway; finer twigs share their parent's
HEAT_LEVEL = 9  # the generation whose ends carry the crown's heat to the tips
GROUND = H - 26  # where the coal bed meets the floor
CRACKED = 6  # generations thick enough to show glowing cracks
MOUSE_IN_STILL = False  # the stills' scripted loop would hold the forks near 65 degrees


def width(k: int) -> float:
    """The stroke width of generation ``k`` (0 is the trunk)."""
    return max(0.7, TRUNK_WIDTH * 0.64**k)


HEAT_LUT = heat(np.linspace(0, 1, 256))


def ramp(t: np.ndarray) -> np.ndarray:
    """The heat ramp by table lookup: ``heat`` without its interpolation, for every frame."""
    return HEAT_LUT[(np.clip(t, 0, 1) * 255).astype(np.intp)]


def direction(angle: np.ndarray) -> np.ndarray:
    """Unit vectors for angles in radians, 0 straight up, positive clockwise (y down)."""
    return np.stack([np.sin(angle), -np.cos(angle)], axis=-1)


class Remix(kiln.App):
    def setup(self):
        kiln.set_window_title("Ember Tree")
        kiln.set_frame_rate(60)
        self.rng = np.random.default_rng(1666)
        self.t = 0.0
        self.paused = False
        self.caption = True
        self.spread = math.radians(28)  # the fork angle, eased toward the mouse's

        # Every branch keeps its own crookedness: a length ratio and a bend, fixed
        # per branch, so the tree is one individual and not a diagram.
        self.ratio = [self.rng.uniform(0.62, 0.74, 2**k) for k in range(DEPTH + 1)]
        self.bend = [self.rng.normal(0.0, 0.16, 2**k) for k in range(DEPTH + 1)]
        self.seed = [self.rng.uniform(0, 100, 2**k) for k in range(DEPTH + 1)]
        self.side = [
            np.tile([-1.0, 1.0], 2 ** (k - 1)) if k else np.zeros(1) for k in range(DEPTH + 1)
        ]
        seeds = [self.seed[min(k, SWAY_LEVELS)] for k in range(1, DEPTH + 1)]
        self.sway_seeds = np.concatenate(seeds)
        self.sway_splits = np.cumsum([len(x) for x in seeds])[:-1]

        self.pos = np.zeros((SPARKS, 2))
        self.vel = np.zeros((SPARKS, 2))
        self.temp = np.zeros(SPARKS)  # 0 is a dead spark
        self.flare = 0.0
        self.tip_heat = np.full(2**DEPTH, 0.3)
        self.canvas = kiln.Fbo(W, H, TextureFormat.RGBA16F)
        self.canvas.clear()
        self.backdrop = kiln.Image.from_pixels(self.furnace())
        self.grow()
        # Alligator char: short cracks across and along the thick wood, each with its
        # own place on its branch and its own flicker.
        self.cracks = []
        for k in range(CRACKED):
            m = (2**k, int(70 * 0.6**k) + 3)
            along = self.rng.random(m) < 0.4
            self.cracks.append(
                {
                    "s": self.rng.uniform(0.04, 0.96, m),
                    "u": self.rng.uniform(-0.75, 0.75, m),
                    "a": np.where(along, 0.0, np.pi / 2) + self.rng.normal(0, 0.35, m),
                    "len": self.rng.uniform(0.12, 0.38, m) * np.where(along, 1.8, 1.0),
                    "seed": self.rng.uniform(0, 100, m),
                }
            )
        # The bed of coals the tree stands in, hottest deep down, crusted with ash on top.
        x = self.rng.normal(0, 0.42, COALS).clip(-1, 1)
        top = 1 - x**2
        depth = self.rng.random(COALS) ** 0.7
        self.coals = np.column_stack([W / 2 + x * 320, GROUND - top * 64 * (1 - depth)])
        self.coal_r = self.rng.uniform(1.5, 4.0, COALS) * (1.2 - 0.5 * np.abs(x))
        self.coal_depth = depth
        self.coal_grain = self.rng.uniform(0.6, 1.3, COALS)  # each coal its own
        self.coal_bin = ((x + 1) / 2 * (COAL_BINS - 1)).round().astype(int)
        # Discs per thick branch: close enough that the chain reads as one stroke.
        self.discs = [
            max(3, int(TRUNK * 0.68**k / max(0.8, width(k) * 0.18))) for k in range(DEPTH + 1)
        ]

    def furnace(self) -> np.ndarray:
        """The backdrop: a kiln's glow behind the crown, fading to the clay ground."""
        y, x = np.mgrid[0:H, 0:W].astype(float)
        d = np.hypot((x - W / 2) / 1.05, (y - H * 0.43) * 1.1) / 470
        glow = np.exp(-(d**2) * 1.6) * 0.42
        floor = np.exp(-(((H - y) / 70) ** 2)) * 0.28  # the hearth under the tree
        t = np.clip(glow + floor * np.exp(-(((x - W / 2) / 360) ** 2)), 0, 1)
        rgb = heat(t.ravel()).reshape(H, W, 3) * np.clip(t * 2.8, 0, 1)[..., None]
        rgb = np.maximum(rgb, np.array(CLAY, dtype=float) * (1.05 - 0.4 * y / H)[..., None])
        return np.round(rgb).astype(np.uint8)

    def grow(self) -> None:
        """Works out every branch, a generation at a time: the recursion, unrolled."""
        t = self.t
        gust = kiln.signed_noise(3.7, t * 0.11) * 0.8 + kiln.signed_noise(9.1, t * 0.5) * 0.2
        start = np.array([ROOT])
        angle = np.array([gust * 0.02])
        length = np.array([TRUNK])
        # Noise is the costly part: one call for the whole tree, and the finest twigs
        # share their sway in fours.
        sways = np.split(kiln.signed_noise(self.sway_seeds, t * 0.35), self.sway_splits)
        self.levels = []  # (start, end, angle) per generation, trunk first
        for k in range(DEPTH + 1):
            if k:
                start = np.repeat(self.levels[-1][1], 2, axis=0)
                parent = np.repeat(self.levels[-1][2], 2)
                length = np.repeat(length, 2) * self.ratio[k]
                sway = np.repeat(sways[k - 1], 2 ** max(0, k - SWAY_LEVELS)) * 0.05 * k / DEPTH
                wind = gust * 0.035 * (0.4 + k / DEPTH)
                spread = self.spread * (1.15 - 0.035 * k)  # narrower toward the twigs
                angle = parent + self.side[k] * spread + self.bend[k] + sway + wind
            end = start + direction(angle) * length[:, None]
            self.levels.append((start, end, angle))

    def update(self):
        dt = min(kiln.get_last_frame_time(), 1 / 20)
        if self.paused:
            return
        self.t += dt
        mx = self.mouse_x
        if 0 < mx < W and 0 < self.mouse_y < H:
            target = math.radians(min(mx / W * 90, 90))
            self.spread += (target - self.spread) * min(1.0, 4 * dt)
        self.grow()

        # Embers breathe: slow waves of heat move through the crown.
        # Heat is sampled at the ends of a coarser generation and shared by its tips.
        tips = self.levels[-1][1]
        coarse = self.levels[HEAT_LEVEL][1]
        wave = kiln.noise(coarse[:, 0] * 0.004, coarse[:, 1] * 0.004 - self.t * 0.08, self.t * 0.25)
        wave = np.repeat(wave, 2 ** (DEPTH - HEAT_LEVEL))
        self.tip_heat = np.clip((wave - 0.4) * 2.1 + self.flare * 0.6, 0.17, 1.0)
        self.flare *= 1 - 1.5 * dt

        # Sparks lift off the hottest tips.
        dead = np.flatnonzero(self.temp <= 0)
        n = min(len(dead), int(self.rng.poisson(9 + 160 * self.flare)))
        if n:
            weight = self.tip_heat**4
            src = self.rng.choice(len(tips), n, p=weight / weight.sum())
            new = dead[:n]
            self.pos[new] = tips[src]
            self.vel[new] = self.rng.normal(0, 22, (n, 2)) + (0, -40)
            self.temp[new] = np.clip(self.tip_heat[src] + self.rng.uniform(0, 0.2, n), 0, 1)
        live = self.temp > 0
        p, v, temp = self.pos[live], self.vel[live], self.temp[live]
        draught = kiln.signed_noise(p[:, 0] * 0.006, p[:, 1] * 0.006, self.t * 0.3)
        v[:, 0] += (draught * 160 + kiln.signed_noise(3.7, self.t * 0.11) * 50) * dt
        v[:, 1] -= (60 + 140 * temp) * dt  # hot air rises
        v *= 1 - 0.9 * dt
        p += v * dt
        temp -= dt * (0.28 + 0.25 * self.rng.random(len(temp)))
        temp[(p[:, 1] < -20) | (p[:, 0] < -20) | (p[:, 0] > W + 20)] = 0
        self.pos[live], self.vel[live], self.temp[live] = p, v, temp

    def wood(self, k: int):
        """A thick generation as chains of discs, tapering from its width to the next's."""
        start, end, _ = self.levels[k]
        r0, r1 = width(k) / 2, width(k + 1) / 2
        n = self.discs[k]
        s = np.linspace(0, 1, n)
        xy = (start[:, None, :] + (end - start)[:, None, :] * s[None, :, None]).reshape(-1, 2)
        r = r0 + (r1 - r0) * s
        if k == 0:
            r = r * (1 + 0.6 * np.exp(-s * 9))  # the root flare
        f = np.tile((k + s) / DEPTH, len(start))
        return xy, np.tile(r, len(start)), f

    def draw_tree(self):
        """Bark to char: disc chains for the thick wood, a bulk line call per twig generation."""
        kiln.enable_alpha_blending()
        kiln.fill()
        for k, (start, end, _) in enumerate(self.levels):
            if width(k) >= 2.5:
                xy, r, f = self.wood(k)
                g = (1 - f) ** 1.3
                kiln.draw_circles(xy, r, BARK * g[:, None] + CHAR * (1 - g[:, None]))
            else:
                f = k / DEPTH
                g = (1 - f) ** 1.3
                kiln.set_line_width(max(0.7, width(k)))
                kiln.draw_lines(start, end, (*(BARK * g + CHAR * (1 - g)), 255))
        # The cracks in the char still glow.
        kiln.enable_blend_mode(BlendMode.ADD)
        for k, c in enumerate(self.cracks):
            start, end, _ = self.levels[k]
            s = c["s"]
            axis = (end - start)[:, None, :]
            unit = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
            perp = np.stack([-unit[..., 1], unit[..., 0]], axis=-1)
            r = (width(k) + (width(k + 1) - width(k)) * s) / 2
            centre = start[:, None, :] + axis * s[..., None] + perp * (c["u"] * r)[..., None]
            way = unit * np.cos(c["a"])[..., None] + perp * np.sin(c["a"])[..., None]
            half = way * (c["len"] * r)[..., None]
            glow = np.clip(kiln.noise(c["seed"], self.t * 0.5) * 1.8 - 0.7, 0, 1).ravel()
            kiln.set_line_width(max(0.7, width(k) * 0.045))
            kiln.draw_lines(
                (centre - half).reshape(-1, 2),
                (centre + half).reshape(-1, 2),
                with_alpha(ramp(0.2 + 0.55 * glow), 255 * glow**0.7),
            )

    def draw_coals(self):
        breath = kiln.noise(np.arange(COAL_BINS) * 0.1, self.t * 0.35)[self.coal_bin]
        breath = breath * self.coal_grain
        t = np.clip(0.12 + 0.75 * self.coal_depth * breath + 0.3 * self.flare, 0, 1)
        rgb = ramp(t)
        crust = np.clip(1.4 - 2.2 * self.coal_depth, 0, 1)[:, None] * 0.75  # ash on top
        rgb = rgb * (1 - crust) + np.array((38, 32, 30)) * crust
        kiln.enable_alpha_blending()
        kiln.draw_circles(self.coals, self.coal_r, with_alpha(rgb, 255))
        kiln.enable_blend_mode(BlendMode.ADD)
        hot = t > 0.45
        kiln.draw_circles(self.coals[hot], self.coal_r[hot] * 3, with_alpha(rgb[hot], 10))

    def draw_embers(self):
        tips = self.levels[-1][1]
        h = self.tip_heat
        hot = h > 0.3  # only embers with some heat in them throw a halo
        kiln.enable_blend_mode(BlendMode.ADD)
        kiln.draw_circles(
            tips[hot], 2 + 7 * h[hot] ** 2, with_alpha(ramp(h[hot] * 0.7), 4 + 14 * h[hot] ** 3)
        )
        kiln.enable_alpha_blending()
        kiln.draw_circles(tips, 0.8 + 1.4 * h, with_alpha(ramp(h * 0.95), 255))

    def draw(self):
        kiln.set_color(255)
        self.backdrop.draw(0, 0, W, H)

        live = self.temp > 0
        with self.canvas:
            kiln.enable_alpha_blending()
            kiln.set_color(0, 0, 0, SPARK_FADE)
            kiln.draw_rectangle(0, 0, W, H)
            if live.any():
                kiln.enable_blend_mode(BlendMode.ADD)
                kiln.set_line_width(1.6)
                p, v, temp = self.pos[live], self.vel[live], self.temp[live]
                kiln.draw_lines(p, p - v * 0.022, with_alpha(ramp(temp), 255 * np.sqrt(temp)))

        self.draw_tree()
        self.draw_coals()
        self.draw_embers()
        kiln.enable_blend_mode(BlendMode.ADD)
        kiln.set_color(255)
        self.canvas.draw(0, 0, W, H)
        kiln.enable_alpha_blending()  # the next frame's backdrop must not be added

        if self.caption:
            caption(
                "Ember Tree",
                f"{2 ** (DEPTH + 1) - 1:,} branches, one generation per call; "
                "the tips breathe on the heat ramp",
                "after p5.js' Recursive Tree",
                y=28,
            )

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("h"):
            self.caption = not self.caption

    def mouse_pressed(self, x, y, button):
        self.flare = 1.0


if __name__ == "__main__":
    run_example(Remix(), W, H, "Ember Tree")
