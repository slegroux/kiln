"""Kunstformen der Tiefe: a living plate after Ernst Haeckel's Art Forms in Nature.

Medusae pulse and climb through the dark, trailing tentacles that sway on
noise. Radiolarians turn slowly, lattice shells cut with holes (next_contour)
and crowned with spines. Thousands of plankton drift on a noise current and
glow where the water is disturbed; marine snow falls through faint god rays.
Nothing is cleared between frames, only dimmed, so every motion leaves a
trace.

Mouse   move to stir the plankton (the medusae grow curious and follow),
        click for a flash of bioluminescence, right-click to release a medusa
Keys    space pause   t trails   h caption   esc quit

Run: uv run python examples/abyss.py [--frames N]
"""

import math

import numpy as np
from _common import run_example

import kiln
from kiln import BlendMode, Color, MouseButton

W, H = 1280, 800
DEEP_TOP = np.array((10, 24, 46), dtype=float)
DEEP_BOTTOM = np.array((2, 3, 10), dtype=float)
N_PLANKTON = 4000
N_SNOW = 1400


def ring(cx, cy, r, n):
    """Points of a circle as an (n, 2) array."""
    a = np.linspace(0.0, math.tau, n, endpoint=False)
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def glow(x, y, r, color, strength=1.0, layers=6):
    """A soft halo: stacked translucent discs, added to what is below."""
    k = np.arange(layers)
    radii = r * (0.35 + 0.65 * (k + 1) / layers) ** 1.6
    colors = np.tile(np.array(color[:3], dtype=float), (layers, 1))
    alpha = strength * 9 / (k + 1)
    kiln.circles(np.tile((x, y), (layers, 1)), radii, np.column_stack([colors, alpha]))


class Medusa:
    """A jellyfish: a pulsing bell, frilled oral arms and long tentacles."""

    def __init__(self, rng, x=None, y=None):
        self.rng = rng
        self.size = rng.uniform(26, 58)
        self.x = rng.uniform(80, W - 80) if x is None else x
        self.y = rng.uniform(150, H + 100) if y is None else y
        self.vx, self.vy = 0.0, rng.uniform(-20, 0)
        self.phase = rng.uniform(0, math.tau)
        self.rate = rng.uniform(1.6, 2.6)  # radians per second: one pulse every ~3 s
        self.seed = rng.uniform(0, 100)
        self.hue = rng.choice([118, 135, 150, 185, 200, 225])
        self.tentacles = int(rng.integers(9, 15))
        self.contraction = 0.0

    def update(self, dt, t, mouse):
        self.phase += self.rate * dt
        self.contraction = max(0.0, math.sin(self.phase)) ** 2
        scale = self.size / 40
        self.vy -= self.contraction * 70 * dt * scale  # the pulse pushes up
        self.vy += 14 * dt  # and it sinks between pulses
        self.vx += kiln.signed_noise(self.seed, t * 0.15) * 30 * dt
        if mouse is not None:
            dx, dy = mouse[0] - self.x, mouse[1] - self.y
            d = math.hypot(dx, dy)
            if 60 < d < 320:  # curious, not reckless
                self.vx += dx / d * 18 * dt
                self.vy += dy / d * 10 * dt
        drag = 1 - 0.9 * dt
        self.vx *= drag
        self.vy *= drag
        self.x += self.vx * dt
        self.y += self.vy * dt
        if self.y < -self.size * 4:
            self.y = H + self.size * 1.5
            self.x = self.rng.uniform(80, W - 80)
            self.vx = 0.0
        self.x = kiln.wrap(self.x, -100, W + 100)

    def draw(self, t):
        c = self.contraction
        s = self.size
        w = s * (1 - 0.22 * c)
        h = s * (0.78 + 0.25 * c)
        tint = Color.from_hsb(self.hue, 150, 255)
        pale = Color.from_hsb(self.hue, 60, 255)

        with kiln.transform():
            kiln.translate(self.x, self.y)
            # Lean into the direction of travel.
            kiln.rotate(kiln.clamp(math.atan2(self.vx, -self.vy) * 0.6, -0.6, 0.6))

            # Tentacles: every segment of every tentacle in one lines call,
            # fading with length.
            segs = 28
            k = np.arange(self.tentacles)[:, None]
            sgrid = np.linspace(0, 1, segs + 1)[None, :]
            base_x = w * np.linspace(-0.85, 0.85, self.tentacles)[:, None]
            length = s * (2.4 + 0.6 * np.sin(k * 1.7)) * (1 - 0.2 * c)
            sway = kiln.signed_noise(self.seed + k * 3.1, sgrid * 1.6 - t * 0.7) * s * 0.7 * sgrid
            px = base_x * (1 - 0.35 * sgrid) + sway - self.vx * sgrid * 0.6
            py = 3 + sgrid * length
            pts = np.stack([px, py], axis=-1)
            p1 = pts[:, :-1].reshape(-1, 2)
            p2 = pts[:, 1:].reshape(-1, 2)
            fade = np.tile(1 - sgrid[0, :-1], self.tentacles)
            colors = np.column_stack(
                [np.full_like(fade, tint.r), np.full_like(fade, tint.g), np.full_like(fade, tint.b),
                 150 * fade]
            )  # fmt: skip
            kiln.set_line_width(1.1)
            kiln.lines(p1, p2, colors)

            # Oral arms: four frilled Catmull-Rom curves under the bell.
            kiln.no_fill()
            kiln.set_line_width(2.2)
            kiln.set_color(pale.r, pale.g, pale.b, 90)
            kiln.curve_resolution(5)  # nine short stretches per arm: 5 points each is plenty
            for arm in range(4):
                off = (arm - 1.5) * w * 0.18
                with kiln.shape():
                    kiln.curve_vertex(off, 0)
                    for i in range(8):
                        f = i / 7
                        frill = math.sin(f * 9 + t * 2 + arm) * s * 0.12 * f
                        drift = kiln.signed_noise(self.seed + arm * 7, f - t * 0.5) * s * 0.4 * f
                        kiln.curve_vertex(off * (1 - f) + frill + drift, f * s * 1.4)
                    kiln.curve_vertex(off * 0.2, s * 1.5)

            # The bell: a dome over a scalloped margin.
            a = np.linspace(math.pi, math.tau, 30)
            dome = np.column_stack([w * np.cos(a), h * np.sin(a)])
            m = np.linspace(1, -1, 33)
            margin = np.column_stack([w * m, 2 + 5 * np.abs(np.sin(m * math.pi * 4))])
            bell = np.vstack([dome, margin])
            kiln.fill()
            kiln.set_color(tint.r, tint.g, tint.b, 22 + 30 * c)
            with kiln.shape(close=True):
                kiln.vertices(bell)
            kiln.no_fill()
            kiln.set_line_width(1.4)
            kiln.set_color(pale.r, pale.g, pale.b, 120)
            with kiln.shape(close=True):
                kiln.vertices(bell)

            # Radial canals and the four gonads, Haeckel's cross in the bell.
            canal = np.linspace(-0.8, 0.8, 9)
            tips = np.column_stack([w * canal, np.full_like(canal, 2)])
            kiln.set_line_width(0.8)
            kiln.lines(np.tile((0.0, -h * 0.9), (9, 1)), tips, (pale.r, pale.g, pale.b, 70))
            kiln.set_line_width(1.2)
            kiln.set_color(255, 220, 200, 120)
            for g in range(4):
                ang = math.pi + (g + 0.5) * math.pi / 4
                kiln.draw_ellipse(
                    w * 0.5 * math.cos(ang), h * 0.55 * math.sin(ang), s * 0.22, s * 0.12
                )

            kiln.fill()
            glow(0, -h * 0.4, s * 2.2, tint, 0.4 + 0.6 * c)


class Radiolarian:
    """A turning lattice shell: holes cut with next_contour, spines and an inner star."""

    def __init__(self, rng, x, y, r):
        self.x, self.y, self.r = x, y, r
        self.spin = rng.uniform(0.05, 0.15) * rng.choice([-1, 1])
        self.seed = rng.uniform(0, 100)
        self.spines = int(rng.integers(14, 26))
        self.points = int(rng.integers(5, 9))
        self.hue = rng.choice([20, 35, 160, 210])

    def draw(self, t, mouse):
        near = 0.0
        if mouse is not None:
            near = kiln.map(kiln.dist(self.x, self.y, *mouse), 0, 260, 1, 0, clamp=True)
        x = self.x + kiln.signed_noise(self.seed, t * 0.05) * 30
        y = self.y + kiln.signed_noise(self.seed + 9, t * 0.05) * 20
        r = self.r
        tint = Color.from_hsb(self.hue, 120, 255)

        with kiln.transform():
            kiln.translate(x, y)
            kiln.rotate(t * self.spin * (1 + 3 * near))
            kiln.scale(1 + 0.04 * math.sin(t * 0.8 + self.seed))

            # The shell with two rings of holes, filled faintly, then outlined.
            centres = [(r * 0.32 * math.cos(a), r * 0.32 * math.sin(a), r * 0.13)
                       for a in np.linspace(0, math.tau, 6, endpoint=False)]  # fmt: skip
            centres += [(r * 0.7 * math.cos(a), r * 0.7 * math.sin(a), r * 0.14)
                        for a in np.linspace(0, math.tau, 11, endpoint=False) + 0.3]  # fmt: skip
            kiln.fill()
            kiln.set_color(tint.r, tint.g, tint.b, 20 + 30 * near)
            with kiln.shape(close=True):
                kiln.vertices(ring(0, 0, r, 48))
                for hx, hy, hr in centres:
                    kiln.next_contour(True)
                    kiln.vertices(ring(hx, hy, hr, 10))
            # The outlines are circles, and circles are SDFs: crisp and nearly free.
            kiln.no_fill()
            kiln.set_line_width(1.2)
            kiln.set_color(tint.r, tint.g, tint.b, 120)
            kiln.circle(0, 0, r)
            for hx, hy, hr in centres:
                kiln.circle(hx, hy, hr)

            # Spines with beaded tips.
            a = np.linspace(0, math.tau, self.spines, endpoint=False)
            unit = np.column_stack([np.cos(a), np.sin(a)])
            reach = r * (1.5 + 0.25 * np.sin(a * 3 + t))
            kiln.set_line_width(1)
            kiln.lines(unit * r, unit * reach[:, None], (tint.r, tint.g, tint.b, 130))
            kiln.circles(unit * reach[:, None], 1.8, (255, 240, 220, 200))

            # An inner star turning the other way.
            kiln.rotate(-t * self.spin * 3)
            kiln.fill()
            kiln.set_color(255, 230, 200, 70)
            with kiln.shape(close=True):
                for i in range(self.points * 2):
                    rr = r * (0.2 if i % 2 else 0.08)
                    ang = i / (self.points * 2) * math.tau
                    kiln.vertex(rr * math.cos(ang), rr * math.sin(ang))
            glow(0, 0, r * 1.8, tint, 0.3 + 0.7 * near)


class Abyss(kiln.App):
    def setup(self):
        kiln.window.title = "Kunstformen der Tiefe"
        kiln.clock.target_fps = 60
        kiln.window.auto_clear = False
        kiln.background(*DEEP_BOTTOM)
        self.rng = np.random.default_rng(1904)  # the year Haeckel's plates were collected
        self.t = 0.0
        self.paused = False
        self.trails = True
        self.caption = True
        self.medusae = [Medusa(self.rng) for _ in range(6)]
        self.radiolaria = [
            Radiolarian(self.rng, 230, 560, 62),
            Radiolarian(self.rng, 1040, 250, 48),
            Radiolarian(self.rng, 760, 640, 34),
        ]
        self.plankton = self.rng.uniform((0, 0), (W, H), (N_PLANKTON, 2))
        self.excite = np.zeros(N_PLANKTON)
        self.snow = self.rng.uniform((0, 0), (W, H), (N_SNOW, 2))
        self.snow_size = self.rng.uniform(0.4, 1.6, N_SNOW)
        self.flashes = []  # [x, y, age]

        # The water's gradient, as horizontal bands drawn in one call.
        bands = 40
        f = np.linspace(0, 1, bands)[:, None]
        self.band_xy = np.column_stack([np.zeros(bands), np.linspace(0, H, bands, endpoint=False)])
        self.band_size = np.column_stack([np.full(bands, W), np.full(bands, H / bands)])
        self.band_rgb = DEEP_TOP * (1 - f) + DEEP_BOTTOM * f

    def mouse(self):
        """The mouse on the canvas, or None when it is outside the window."""
        x, y = kiln.mouse.x, kiln.mouse.y
        return (x, y) if 0 <= x < W and 0 <= y < H else None

    def update(self):
        dt = min(kiln.clock.dt, 1 / 20)
        if self.paused:
            return
        self.t += dt
        t = self.t
        mouse = self.mouse()

        for m in self.medusae:
            m.update(dt, t, mouse)

        # Plankton ride a slow noise current, and wrap at the edges.
        p = self.plankton
        ang = kiln.noise(p[:, 0] * 0.0025, p[:, 1] * 0.0025, t * 0.04) * math.tau * 2
        p[:, 0] += np.cos(ang) * 10 * dt
        p[:, 1] += (np.sin(ang) * 10 - 3) * dt
        np.mod(p, (W, H), out=p)

        # Moving the mouse disturbs the water: nearby plankton light up.
        self.excite *= 1 - 1.4 * dt
        if mouse is not None:
            speed = kiln.dist(
                kiln.mouse.previous_x, kiln.mouse.previous_y, *mouse
            )  # fmt: skip
            if speed > 0.5:
                d = np.hypot(p[:, 0] - mouse[0], p[:, 1] - mouse[1])
                stir = np.clip(1 - d / 110, 0, 1) * min(speed / 25, 1)
                np.maximum(self.excite, stir, out=self.excite)

        for f in self.flashes:
            f[2] += dt
            d = np.hypot(p[:, 0] - f[0], p[:, 1] - f[1])
            front = np.abs(d - f[2] * 260) < 18  # a ring of light travelling outwards
            self.excite[front] = 1.0
        self.flashes = [f for f in self.flashes if f[2] < 1.6]

        s = self.snow
        s[:, 1] += (6 + self.snow_size * 7) * dt
        s[:, 0] += kiln.signed_noise(s[:, 1] * 0.01, t * 0.1) * 6 * dt
        np.mod(s, (W, H), out=s)

    def draw(self):
        t = self.t
        mouse = self.mouse()

        # Water: redraw the gradient translucently, so the past fades, not vanishes.
        kiln.enable_alpha_blending()
        alpha = 60 if self.trails else 255
        kiln.rects(
            self.band_xy, self.band_size, np.column_stack([self.band_rgb, np.full(40, alpha)])
        )

        kiln.enable_blend_mode(BlendMode.ADD)

        # God rays from the surface, swaying.
        for i in range(5):
            x = W * (0.15 + 0.18 * i) + kiln.signed_noise(i * 5.3, t * 0.07) * 120
            spread = 60 + 50 * kiln.noise(i * 2.1, t * 0.1)
            kiln.set_color(120, 170, 220, 2)
            with kiln.shape(close=True):
                kiln.vertices(
                    [(x - 18, -10), (x + 18, -10), (x + spread * 3, H), (x - spread * 2, H)]
                )

        kiln.circles(self.snow, self.snow_size, (200, 210, 230, 70))

        for r in self.radiolaria:
            r.draw(t, mouse)

        # Plankton: dim specks that flare white-blue when excited.
        e = self.excite
        colors = np.column_stack([60 + 195 * e, 160 + 95 * e, np.full_like(e, 255), 22 + 200 * e])
        kiln.circles(self.plankton, 0.9 + 1.6 * e, colors)
        lit = e > 0.25
        if lit.any():
            halo = np.column_stack([np.full(lit.sum(), 80), np.full(lit.sum(), 200),
                                    np.full(lit.sum(), 255), 30 * e[lit]])  # fmt: skip
            kiln.circles(self.plankton[lit], 7 * e[lit], halo)

        for m in sorted(self.medusae, key=lambda m: m.size):  # small ones behind
            m.draw(t)

        kiln.enable_alpha_blending()
        if self.caption:
            kiln.set_color(170, 190, 210, 110)
            kiln.draw_bitmap_string("K U N S T F O R M E N   D E R   T I E F E", 40, H - 40)
            kiln.set_color(120, 140, 160, 90)
            kiln.draw_bitmap_string(
                "after Ernst Haeckel, 1904  -  drawn live with kiln", 40, H - 24
            )

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("t"):
            self.trails = not self.trails
        elif key == ord("h"):
            self.caption = not self.caption

    def mouse_pressed(self, x, y, button):
        if button == MouseButton.RIGHT:
            if len(self.medusae) < 14:
                self.medusae.append(Medusa(self.rng, x, y))
        else:
            self.flashes.append([x, y, 0.0])


if __name__ == "__main__":
    run_example(Abyss(), W, H, "Kunstformen der Tiefe")
