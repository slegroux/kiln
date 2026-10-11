"""Strata: octave noise laid down as a cross-section of glaze and clay, still molten at the seam.

Reworks openFrameworks' noise1dOctaveExample (MIT):
https://github.com/openframeworks/openFrameworks/tree/master/examples/math/noise1dOctaveExample
Copyright (c) 2025 - openFrameworks Community; see NOTICE in this directory.

The original records eight streams of 1D noise, each twice the frequency of the
last, and sums them, weighted by sliders, into one more organic signal. Here that
sum is geology. Every boundary between two layers is the weighted sum of eight
octaves, each drifting sideways at its own pace, so fifteen bands of glaze and clay
flow, pinch out and fold over one another; each band is shaded on its glaze's ramp,
thin where it is stretched and pooled dark where it is thick. The middle boundary
is the seam where glaze meets the clay body, and it stays molten: a thin
incandescent line traces the sum there, hottest on its crests, leaving an
afterglow as it moves. On the right, eight glazed test tiles show the octaves of
that seam one by one, with their weights; the last tile is their sum.

Mouse   hover to warm the seam below the cursor, press in the section to push the
        layers down; click or drag across a test tile to set that octave's weight
Keys    1-8 toggle an octave   0 restore the weights
        space pause   h caption   esc quit

Run: uv run python examples/remix_strata.py [--frames N]
"""

import numpy as np
from _common import run_example
from _kiln_touch import ASH, CLAY, EMBER, GLAZES, caption, glaze, heat, with_alpha

import kiln
from kiln import BlendMode, PrimitiveMode, TextureFormat

W, H = 1280, 800
OCTAVES = 8
WEIGHTS = np.array([1.0, 0.72, 0.52, 0.4, 0.3, 0.2, 0.13, 0.09])  # the starting sliders
SAMPLES = 220  # points along each boundary
# Each band, top to bottom: its glaze or clay, how deep into the ramp it starts, and
# how thick it is laid down. Band 7 is the clay body; the seam is its top.
BANDS = [
    ("shino", 0.1, 1.2),
    ("tenmoku", 0.45, 0.45),
    ("celadon", 0.05, 1.0),
    ("shino", 0.4, 0.35),
    ("copper_red", 0.15, 1.0),
    ("gold", 0.25, 0.55),
    ("cobalt", 0.15, 1.25),
    ("tenmoku", 0.55, 1.6),
    ("shino", 0.55, 0.4),
    ("turquoise", 0.15, 0.9),
    ("tenmoku", 0.45, 0.5),
    ("copper_red", 0.35, 0.8),
    ("celadon", 0.35, 1.1),
    ("gold", 0.45, 0.4),
    ("tenmoku", 0.7, 1.3),
]
BOUNDARIES = len(BANDS) + 1
SEAM = 7  # the boundary that stays molten
RIDGED = 2  # octaves from this one on are ridged: sharp crests
TILE_SAMPLES = 90  # points across a test tile
TILE_GLAZES = ["celadon", "cobalt", "tenmoku", "shino", "copper_red", "turquoise", "gold", "cobalt"]


class Remix(kiln.App):
    def setup(self):
        kiln.set_window_title("Strata")
        kiln.set_frame_rate(60)
        self.w, self.h = kiln.get_width(), kiln.get_height()
        self.k = self.h / 800
        self.paused = False
        self.caption = True
        self.t = 0.0
        self.weights = WEIGHTS.copy()
        self.saved = WEIGHTS.copy()  # what a toggled octave comes back to

        # The section on the left, the test tiles on the right.
        self.section = self.w * 0.775
        self.s = np.linspace(-0.12, 1.12, SAMPLES) * self.section
        top, bottom = 84 * self.k, self.h - 124 * self.k
        laid = np.concatenate([[0], np.cumsum([b[2] for b in BANDS])])
        self.base = top + (bottom - top) * laid / laid[-1]
        depth = np.linspace(0, 1, BOUNDARIES)
        self.amp = (34 + 46 * np.sin(np.pi * depth) ** 0.7) * self.k  # most folded mid-stack
        self.freq = 1.3 * 2.0 ** np.arange(OCTAVES) / self.section  # cycles per point
        self.drift = 0.05 * 1.6 ** np.arange(OCTAVES)  # higher octaves flow faster
        self.press = np.zeros(SAMPLES)  # where the mouse has pushed the layers down
        # Every glaze's ramp as a lookup table, so shading a band is one index.
        self.ramps = {name: glaze(name, np.linspace(0, 1, 256)) for name in GLAZES}

        # One mesh for all the bands: a strip of quads under each boundary.
        n = len(BANDS)
        i = np.arange(SAMPLES - 1)
        quad = np.stack([i, i + 1, i + 1 + SAMPLES, i, i + 1 + SAMPLES, i + SAMPLES], -1)
        offsets = (np.arange(n) * 2 * SAMPLES)[:, None, None]
        self.bands = kiln.Mesh(
            vertices=np.zeros((n * 2 * SAMPLES, 2)),
            colors=np.zeros((n * 2 * SAMPLES, 4)),
            indices=(quad[None] + offsets).ravel(),
            mode=PrimitiveMode.TRIANGLES,
        )
        self.glow = kiln.Fbo(self.w, self.h, TextureFormat.RGBA16F)
        self.glow.clear(0, 0, 0, 255)

        # The tiles' boxes: eight octaves, then the sum, taller.
        x0, tw = self.section + 22 * self.k, self.w - self.section - 44 * self.k
        gap, y = 14 * self.k, 40 * self.k
        th = (self.h - 2 * y - 34 * self.k - OCTAVES * gap) / (OCTAVES + 1.8)
        self.tiles = []
        for _ in range(OCTAVES):
            self.tiles.append((x0, y, tw, th))
            y += th + gap
        self.sum_tile = (x0, y + 6 * self.k, tw, 1.8 * th)
        # Each tile's glazed area under its curve: a strip of quads, reshaped every frame.
        i = np.arange(TILE_SAMPLES - 1)
        strip = np.stack(
            [i, i + 1, i + 1 + TILE_SAMPLES, i, i + 1 + TILE_SAMPLES, i + TILE_SAMPLES], -1
        )
        self.glazed = [
            kiln.Mesh(vertices=np.zeros((2 * TILE_SAMPLES, 2)), indices=strip.ravel())
            for _ in range(OCTAVES + 1)
        ]

    def octaves(self, s, rows):
        """Each octave's signed noise at points ``s`` along boundaries ``rows``.

        Returns:
            An array (OCTAVES, len(rows), len(s)), each value in -1..1.
        """
        f = self.freq[:, None, None]
        x = s[None, None, :] * f + self.t * self.drift[:, None, None]
        y = rows[None, :, None] * 0.11 + np.arange(OCTAVES)[:, None, None] * 17.3
        n = kiln.signed_noise(x, y)
        n[RIDGED:] = 1 - 2 * np.abs(n[RIDGED:])
        return n

    def boundaries(self):
        """Every boundary's points, (BOUNDARIES, SAMPLES, 2), and the seam's octaves."""
        rows = np.arange(BOUNDARIES, dtype=float)
        # The noise changes slowly from one boundary to the next, so work it out on every
        # other boundary and fill in between: half the cost. The seam is worked out exactly.
        some = self.octaves(self.s, np.r_[np.arange(0, BOUNDARIES + 1, 2), SEAM].astype(float))
        even, seam = some[:, :-1], some[:, -1]
        oct_ = np.empty((OCTAVES, BOUNDARIES, SAMPLES))
        oct_[:, ::2] = even[:, : (BOUNDARIES + 1) // 2]
        oct_[:, 1::2] = 0.5 * (even[:, :-1] + even[:, 1:])
        oct_[:, SEAM] = seam
        total = max(self.weights.sum(), 1e-6)
        summed = np.tensordot(self.weights, oct_, axes=1) / total
        y = self.base[:, None] - self.amp[:, None] * summed  # positive is up
        y += self.press[None, :] * np.linspace(0.3, 1.0, BOUNDARIES)[:, None]
        # The stack folds: each boundary is pushed sideways by a slow noise of its depth.
        fold = kiln.signed_noise(self.s * 0.0021, rows[:, None] * 0.05 + self.t * 0.02)
        x = self.s[None, :] + fold * 90 * self.k * np.sin(np.pi * rows / BOUNDARIES)[:, None]
        # Layers can thin to nothing but never cross: each lies on the one above it.
        floor = np.arange(BOUNDARIES)[:, None] * 1.2
        y = np.maximum.accumulate(y - floor, axis=0) + floor
        return np.stack([x, y], -1), oct_[:, SEAM], summed[SEAM]

    def update(self):
        if self.paused:
            return
        self.t += 1 / 60
        x, y = self.mouse_x, self.mouse_y
        self.press *= 0.995
        if kiln.get_mouse_pressed() and 0 <= x < self.section and 0 <= y < self.h:
            self.press += 2.2 * self.k * np.exp(-(((self.s - x) / (70 * self.k)) ** 2))
            np.minimum(self.press, 120 * self.k, out=self.press)
        for i, (tx, ty, tw, th) in enumerate(self.tiles):
            if kiln.get_mouse_pressed() and tx <= x <= tx + tw and ty <= y <= ty + th:
                self.weights[i] = self.saved[i] = float(np.clip((x - tx) / tw, 0, 1))

    def draw(self):
        k = self.k
        kiln.background(*CLAY)
        kiln.enable_alpha_blending()
        kiln.fill()
        pts, seam_octaves, seam_sum = self.boundaries()

        # The kiln above the stack: a warm breath of radiant heat at the top.
        rows = 24
        ys = np.linspace(0, 160 * k, rows, endpoint=False)
        warm = with_alpha(heat(np.full(rows, 0.22)), 60 * (1 - ys / (160 * k)) ** 2)
        kiln.draw_rectangles(
            np.column_stack([np.zeros(rows), ys]), [[self.section, 160 * k / rows]], warm
        )

        self.draw_bands(pts)

        # Fine strata lines at every boundary but the seam.
        p1 = pts[:, :-1].reshape(-1, 2)
        p2 = pts[:, 1:].reshape(-1, 2)
        kiln.set_line_width(0.8)
        kiln.draw_lines(p1, p2, (*CLAY, 150))
        gloss = np.array([0, 1.8 * k])  # the glassy lip just under each boundary
        kiln.set_line_width(0.7)
        kiln.draw_lines(p1 + gloss, p2 + gloss, (*ASH, 45))
        self.draw_seam(pts[SEAM], seam_sum)

        # The board the test tiles hang on.
        kiln.set_color(*(np.array(CLAY) * 0.75))
        kiln.draw_rectangle(self.section, 0, self.w - self.section, self.h)
        kiln.set_line_width(1)
        kiln.draw_line(
            self.section,
            0,
            self.section,
            self.h,
        )
        self.draw_tiles(seam_octaves, seam_sum)

        if self.caption:
            caption(
                "Strata",
                "eight octaves of noise, summed into glaze and clay; the seam traces the sum",
                "after openFrameworks' noise1dOctaveExample",
            )

    def draw_bands(self, pts):
        """Fills each band, shaded down its glaze: thin glaze on top, pooled below."""
        n = len(BANDS)
        top, bottom = pts[:-1], pts[1:]
        thick = bottom[..., 1] - top[..., 1]
        laid = np.diff(self.base)[:, None]
        pool = np.clip(thick / (1.5 * laid), 0, 1)
        box = np.ones(9) / 9  # soften it along the band
        pool = np.array([np.convolve(np.pad(row, 4, mode="edge"), box, "valid") for row in pool])
        verts = np.stack([top, bottom], 1).reshape(-1, 2)
        colors = np.empty((n, 2, SAMPLES, 3))
        for b, (name, depth, _) in enumerate(BANDS):
            colors[b, 0] = self.ramp(name, depth + 0.1 * pool[b])
            colors[b, 1] = self.ramp(name, depth + 0.15 + 0.5 * pool[b])
        self.bands.set_vertices(verts)
        self.bands.set_colors(with_alpha(colors.reshape(-1, 3), 255))
        kiln.set_color(255)
        self.bands.draw()

    def draw_seam(self, seam, seam_sum):
        """The molten seam: an afterglow in a fading float Fbo, then a crisp hot line."""
        mouse_near = 0.0
        if 0 <= self.mouse_x < self.section and 0 <= self.mouse_y < self.h:
            mouse_near = np.exp(-(((self.s - self.mouse_x) / (90 * self.k)) ** 2))
        temp = 0.45 + 0.4 * np.clip(seam_sum, 0, 1) ** 0.8 + 0.3 * mouse_near
        rgb = heat(temp[:-1])
        p1, p2 = seam[:-1], seam[1:]
        with self.glow:
            kiln.enable_alpha_blending()
            kiln.set_color(0, 0, 0, 30)
            kiln.draw_rectangle(0, 0, self.w, self.h)
            kiln.enable_blend_mode(BlendMode.ADD)
            kiln.set_line_width(7 * self.k)
            kiln.draw_lines(p1, p2, with_alpha(rgb, 26))
            kiln.set_line_width(2.4 * self.k)
            kiln.draw_lines(p1, p2, with_alpha(rgb, 70))
        kiln.enable_blend_mode(BlendMode.ADD)
        kiln.set_color(255)
        self.glow.draw(0, 0, self.w, self.h)
        kiln.enable_alpha_blending()
        kiln.set_line_width(1.3 * self.k)
        kiln.draw_lines(p1, p2, with_alpha(rgb, 240))

    def ramp(self, name, t):
        """A glaze's colour at each ``t`` (0-1), read from its lookup table."""
        return self.ramps[name][(np.clip(t, 0, 1) * 255).astype(int)]

    def draw_tiles(self, octaves, seam_sum):
        """Eight glazed test tiles, one per octave, with its weight; then the sum."""
        k = self.k
        idx = np.linspace(0, SAMPLES - 1, TILE_SAMPLES).astype(int)
        for i, (tx, ty, _, th) in enumerate(self.tiles):
            self.tile(i, octaves[i, idx], TILE_GLAZES[i], self.weights[i])
            kiln.set_color(*ASH, 150)
            kiln.draw_bitmap_string(f"{i + 1}", tx - 14 * k, ty + th / 2 + 4)
        self.tile(OCTAVES, seam_sum[idx], None, 1.0)
        tx, ty, tw, th = self.sum_tile
        kiln.set_color(*ASH, 150)
        kiln.draw_bitmap_string("sum", tx, ty + th + 16 * k)

    def tile(self, i, signal, name, weight):
        """Test tile ``i``: bisque, the signal glazed on below it, a weight bar along the foot."""
        k = self.k
        tx, ty, tw, th = self.sum_tile if name is None else self.tiles[i]
        bisque = self.ramp("shino", 0.05) * (0.55 + 0.35 * weight)
        kiln.set_color(*bisque)
        kiln.draw_rect_rounded(tx, ty, tw, th, 3 * k)
        xs = tx + np.linspace(0, tw, len(signal))
        level = ty + th * (0.5 - 0.4 * signal * (1 if name is None else max(weight, 0.15)))
        if name is None:  # the sum tile: its line is the seam, red hot on its crests
            temp = 0.45 + 0.4 * np.clip(signal, 0, 1) ** 0.8
            kiln.set_color(*self.ramp("tenmoku", 0.5))
            self.silhouette(i, xs, level, ty + th)
            kiln.set_line_width(1.6 * k)
            kiln.draw_lines(
                np.column_stack([xs[:-1], level[:-1]]),
                np.column_stack([xs[1:], level[1:]]),
                with_alpha(heat(temp[:-1]), 255),
            )
        else:
            kiln.set_color(*self.ramp(name, 0.25 + 0.5 * weight))
            self.silhouette(i, xs, level, ty + th)
            kiln.set_line_width(1)
            kiln.draw_lines(
                np.column_stack([xs[:-1], level[:-1]]),
                np.column_stack([xs[1:], level[1:]]),
                (*self.ramp(name, 0.95), 200),
            )
            # The weight: an ember bar along the foot of the tile.
            kiln.set_color(*EMBER, 220)
            kiln.draw_rectangle(tx, ty + th - 3 * k, tw * weight, 3 * k)

    def silhouette(self, i, xs, level, floor):
        """Fills the area under a curve, down to ``floor``, in the current colour."""
        under = np.column_stack([xs, np.full_like(xs, floor)])
        self.glazed[i].set_vertices(np.vstack([np.column_stack([xs, level]), under]))
        self.glazed[i].draw()

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("h"):
            self.caption = not self.caption
        elif ord("1") <= key <= ord("8"):
            i = key - ord("1")
            self.weights[i] = 0.0 if self.weights[i] > 0 else (self.saved[i] or WEIGHTS[i])
        elif key == ord("0"):
            self.weights = WEIGHTS.copy()
            self.saved = WEIGHTS.copy()


if __name__ == "__main__":
    run_example(Remix(), W, H, "Strata")
