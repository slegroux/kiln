"""Pilgrim: a traveller crosses endless dunes toward a mountain of light.

Inspired by thatgamecompany's Journey (2012). A robed figure walks, surfs the
slopes and flies on a scarf that holds its energy. Singing wakes the cloth
creatures drifting over the sand; awake, they follow you, lift you and refill
the scarf. Glyphs hover over the dunes, and each one lengthens the scarf.

Every dune is a noise ridge drawn as a custom shape, at five parallax depths;
the scarf and the cloth are verlet chains drawn as SDF triangles; the sand,
its glitter and the wind are bulk numpy draws.

Keys    left / right or a / d walk   up or w jump, hold to fly (uses the scarf)
        space sing (hold for a long call)   h hide the title   esc quit
Mouse   hold the left button to walk toward the cursor (above you: fly),
        right-click to sing

Run: uv run python examples/pilgrim.py [--frames N]
"""

import math

import numpy as np
from _common import run_example

import kiln
from kiln import BlendMode, Key, MouseButton

W, H = 1280, 760
GROUND = H * 0.80
GRAVITY = 760.0
SKY_TOP = np.array((54, 40, 92), dtype=float)
SKY_HORIZON = np.array((250, 176, 120), dtype=float)
CLOTH = (176, 38, 44)
GOLD = (255, 214, 140)

# Dune layers, back to front: parallax, base height, ridge height, frequency, seed, colour.
LAYERS = [
    (0.10, H * 0.62, 70, 0.0030, 11.0, (214, 146, 134)),
    (0.25, H * 0.66, 110, 0.0024, 21.0, (226, 154, 116)),
    (0.55, H * 0.72, 100, 0.0021, 31.0, (236, 166, 108)),
]
FOREGROUND = (1.6, H * 1.06, 90, 0.0018, 41.0, (196, 116, 76))
GROUND_COLOR = (244, 182, 114)


def ridge(wx, freq, seed):
    """Sharp-crested dunes: 1 - |noise| peaks where the noise crosses zero."""
    return (1 - np.abs(kiln.signed_noise(wx * freq, seed))) ** 2


def ground_y(wx):
    """The walkable dune surface at world x (floats or arrays)."""
    return GROUND - 120 * ridge(wx, 0.0014, 3.3) - 22 * kiln.noise(wx * 0.006, 7.7)


class Chain:
    """A verlet rope: point 0 is pinned to an anchor, the rest trail in the wind."""

    def __init__(self, n, x, y, seg):
        self.seg = seg
        self.pos = np.tile((x, y), (n, 1)).astype(float) + np.column_stack(
            [np.arange(n) * -seg, np.zeros(n)]
        )
        self.prev = self.pos.copy()

    def grow(self, k):
        tail = np.tile(self.pos[-1], (k, 1))
        self.pos = np.vstack([self.pos, tail])
        self.prev = np.vstack([self.prev, tail])

    def step(self, anchor, force, dt, damping=0.97):
        vel = (self.pos - self.prev) * damping
        self.prev = self.pos.copy()
        self.pos += vel + np.asarray(force) * dt * dt
        p = self.pos
        for _ in range(3):
            p[0] = anchor
            for i in range(1, len(p)):
                dx, dy = p[i] - p[i - 1]
                d = math.hypot(dx, dy) or 1e-6
                p[i] = p[i - 1] + (dx / d * self.seg, dy / d * self.seg)

    def draw(self, cam, width, color, glow=None):
        """A tapering strip of SDF triangles; ``glow`` lights marks along it."""
        p = self.pos - cam
        n = len(p)
        kiln.set_color(*color)
        for i in range(n - 1):
            (x1, y1), (x2, y2) = p[i], p[i + 1]
            dx, dy = x2 - x1, y2 - y1
            d = math.hypot(dx, dy) or 1e-6
            nx, ny = -dy / d, dx / d
            w1 = width * (1 - i / n) + 1.2
            w2 = width * (1 - (i + 1) / n) + 1.2
            a = (x1 + nx * w1, y1 + ny * w1)
            b = (x1 - nx * w1, y1 - ny * w1)
            c = (x2 - nx * w2, y2 - ny * w2)
            e = (x2 + nx * w2, y2 + ny * w2)
            kiln.draw_triangle(*a, *b, *c)
            kiln.draw_triangle(*a, *c, *e)
        if glow is not None:
            marks = p[2::4]
            lit = np.arange(len(marks)) / max(len(marks), 1) < glow
            colors = np.where(lit[:, None], (*GOLD, 255), (120, 60, 40, 200))
            kiln.draw_rectangles(marks - 1.5, 3, colors)


class Cloth:
    """A cloth creature: a ribbon that swims in the wind, and follows you once sung to."""

    def __init__(self, rng, wx):
        self.home = np.array([wx, ground_y(wx) - rng.uniform(120, 260)])
        self.phase = rng.uniform(0, math.tau)
        self.awake = 0.0
        self.chain = Chain(12, *self.home, 7)

    def update(self, dt, t, player):
        self.awake = max(0.0, self.awake - dt * 0.06)
        if self.awake > 0.2:  # follow the traveller, a little above and behind
            target = np.array([player.x - 60 * player.facing, player.y - 90])
            self.home += (target - self.home) * min(1.0, dt * 1.2)
        head = self.home + (
            60 * math.sin(t * 0.7 + self.phase),
            25 * math.sin(t * 1.3 + self.phase * 2),
        )  # fmt: skip
        self.chain.step(head, (-120, 30), dt)

    def head(self):
        return self.chain.pos[0]


class Traveller:
    def __init__(self):
        self.x, self.y = 200.0, float(ground_y(200.0))
        self.vx = self.vy = 0.0
        self.on_ground = True
        self.facing = 1
        self.energy = 1.0
        self.walk = 0.0
        self.scarf = Chain(10, self.x, self.y - 26, 6.5)


class Pilgrim(kiln.App):
    def setup(self):
        kiln.set_window_title("Pilgrim")
        kiln.set_frame_rate(60)
        self.rng = np.random.default_rng(2012)
        self.me = Traveller()
        self.cam = np.array([self.me.x - W * 0.35, 0.0])
        self.t = 0.0
        self.title = True
        self.songs = []  # [x, y, age, strength]
        self.sing_start = None
        self.cloths = [Cloth(self.rng, 600 + i * 380) for i in range(6)]
        self.collected = set()
        self.prints = []  # [x, y, age]
        self.last_print = self.me.x
        self.spray = np.zeros((0, 5))  # x, y, vx, vy, life
        n = 2600
        self.sand = np.column_stack(
            [self.rng.uniform(0, W, n), self.rng.uniform(0, H, n), self.rng.uniform(0.2, 1.6, n)]
        )
        bands = 160
        f = (np.linspace(0, 1, bands) ** 1.4)[:, None]
        self.band_xy = np.column_stack([np.zeros(bands), np.linspace(0, H, bands, endpoint=False)])
        self.band_size = np.column_stack([np.full(bands, W), np.full(bands, H / bands)])
        self.band_rgb = np.column_stack(
            [SKY_TOP * (1 - f) + SKY_HORIZON * f, np.full(bands, 255)]
        )  # fmt: skip

    # --- simulation ----------------------------------------------------------

    def held(self, *keys):
        return any(kiln.get_key_pressed(k) for k in keys)

    def update(self):
        dt = min(kiln.get_last_frame_time(), 1 / 30) or 1 / 60
        self.t += dt
        me = self.me

        # Intent, from the keys or the held mouse.
        walk = self.held(Key.RIGHT, ord("d")) - self.held(Key.LEFT, ord("a"))
        fly = self.held(Key.UP, ord("w"))
        if kiln.get_mouse_pressed(MouseButton.LEFT):
            mx, my = self.mouse_x + self.cam[0], self.mouse_y + self.cam[1]
            if abs(mx - me.x) > 20:
                walk = 1 if mx > me.x else -1
            fly = fly or my < me.y - 120
        if walk:
            me.facing = walk

        if me.on_ground:
            slope = (ground_y(me.x + 3) - ground_y(me.x - 3)) / 6
            me.vx += walk * 520 * dt + slope * GRAVITY * 0.9 * dt  # downhill is a slide
            me.vx *= 1 - (1.2 if walk else 2.4) * dt
            me.vx = kiln.clamp(me.vx, -420, 420)
            me.x += me.vx * dt
            me.y = float(ground_y(me.x))
            me.energy = min(1.0, me.energy + 0.04 * dt)
            me.walk += abs(me.vx) * dt * 0.06
            if fly:
                me.on_ground = False
                me.vy = -360
            if abs(me.vx) > 230 and self.rng.random() < 0.6:
                self.kick_sand(me.x, me.y, -me.vx)
            if abs(me.x - self.last_print) > 16:
                self.last_print = me.x
                self.prints.append([me.x, me.y + 1, 0.0])
        else:
            me.vy += GRAVITY * dt
            if fly and me.energy > 0:
                me.vy -= 1350 * dt
                me.energy = max(0.0, me.energy - 0.3 * dt)
            me.vy = max(me.vy, -340)
            me.vx += walk * 300 * dt
            me.vx *= 1 - 0.4 * dt
            me.x += me.vx * dt
            me.y += me.vy * dt
            floor = float(ground_y(me.x))
            if me.y >= floor:
                me.y, me.vy, me.on_ground = floor, 0.0, True
                self.kick_sand(me.x, me.y, 0, 14)

        wind = (-260 - me.vx * 0.5, -30 if not me.on_ground else 60)
        me.scarf.step((me.x - 3 * me.facing, me.y - 27), wind, dt)

        # The camera trails the traveller, and rises when it flies.
        target = np.array([me.x - W * 0.38, min(0.0, me.y - H * 0.55)])
        self.cam += (target - self.cam) * min(1.0, dt * 2.5)

        for c in self.cloths:
            c.update(dt, self.t, me)
            hx, hy = c.head()
            if c.awake > 0.2 and kiln.dist(hx, hy, me.x, me.y - 20) < 40:
                me.energy = min(1.0, me.energy + 0.8 * dt)
                if not me.on_ground:
                    me.vy -= 900 * dt  # lifted on the cloth
            if hx < self.cam[0] - 600 and c.awake <= 0.2:  # left behind: send it ahead
                c.__init__(self.rng, self.cam[0] + W + self.rng.uniform(200, 900))

        for g in self.visible_glyphs():
            k, gx, gy = g
            if kiln.dist(gx, gy, me.x, me.y - 20) < 30:
                self.collected.add(k)
                me.scarf.grow(4)
                me.energy = 1.0
                self.songs.append([gx, gy, 0.0, 1.6])

        for s in self.songs:
            s[2] += dt
            radius = s[2] * 420
            for c in self.cloths:
                if abs(kiln.dist(s[0], s[1], *c.head()) - radius) < 30 * s[3]:
                    c.awake = 1.0
        self.songs = [s for s in self.songs if s[2] < 1.1 * s[3]]

        for p in self.prints:
            p[2] += dt
        self.prints = [p for p in self.prints if p[2] < 9][-160:]

        if len(self.spray):
            sp = self.spray
            sp[:, 3] += GRAVITY * 0.5 * dt
            sp[:, 0:2] += sp[:, 2:4] * dt
            sp[:, 4] -= dt
            self.spray = sp[sp[:, 4] > 0]

        # Wind-borne sand drifts left, faster the nearer it is.
        sd = self.sand
        sd[:, 0] -= 140 * sd[:, 2] * dt
        sd[:, 1] += np.sin(self.t + sd[:, 0] * 0.01) * 6 * dt
        np.mod(sd[:, :2], (W, H), out=sd[:, :2])

    def kick_sand(self, x, y, push, n=4):
        burst = np.column_stack(
            [np.full(n, x), np.full(n, y), push * 0.3 + self.rng.normal(0, 60, n),
             self.rng.uniform(-220, -80, n), self.rng.uniform(0.4, 0.9, n)]
        )  # fmt: skip
        self.spray = np.vstack([self.spray, burst])[-500:]

    def visible_glyphs(self):
        """Glyphs float every ~1,100 points of world, each at a seeded spot."""
        out = []
        first = int((self.cam[0] - 200) // 1100)
        for k in range(first, first + 3):
            if k < 1 or k in self.collected:
                continue
            gx = k * 1100 + 300 * math.sin(k * 12.9898)
            out.append((k, gx, float(ground_y(gx)) - 150 - 40 * math.sin(k * 3.7)))
        return out

    # --- drawing -------------------------------------------------------------

    def draw(self):
        t = self.t
        cx, cy = self.cam
        kiln.enable_alpha_blending()
        kiln.draw_rectangles(self.band_xy, self.band_size, self.band_rgb)

        # The sun, low and huge, and the mountain with its beam.
        kiln.enable_blend_mode(BlendMode.ADD)
        self.halo(W * 0.80, H * 0.48 - cy * 0.05, 260, (255, 190, 120), 1.2)
        mx = W * 0.70 - cx * 0.02
        my = H * 0.30 - cy * 0.04
        kiln.set_color(255, 240, 210, 26)
        for k in range(6):
            kiln.draw_rectangle(mx - 1 - k * 1.5, my - 900, 2 + k * 3, 900)
        self.halo(mx, my, 40, (255, 240, 200), 1.0 + 0.3 * math.sin(t * 2))
        kiln.enable_alpha_blending()
        kiln.set_color(178, 116, 132)
        kiln.begin_shape()
        kiln.vertices([(mx - 260, H * 0.62), (mx - 70, my + 70), (mx - 12, my + 6), (mx, my),
                       (mx + 16, my + 10), (mx + 90, my + 90), (mx + 300, H * 0.62)])  # fmt: skip
        kiln.end_shape(True)

        for layer in LAYERS:
            self.dunes(*layer)
        kiln.enable_blend_mode(BlendMode.ADD)
        far = self.sand[:, 2] < 0.8
        kiln.draw_circles(self.sand[far, :2], 0.6 * self.sand[far, 2], (255, 220, 170, 40))
        kiln.enable_alpha_blending()

        self.dunes(1.0, None, None, None, None, GROUND_COLOR)

        # Footprints sink back into the sand.
        if self.prints:
            pr = np.array(self.prints)
            alpha = 70 * (1 - pr[:, 2] / 9)
            kiln.draw_ellipses(
                pr[:, :2] - (cx, cy), [[6, 2.5]],
                np.column_stack([np.full((len(pr), 3), (170, 104, 70)), alpha]),
            )  # fmt: skip

        self.glitter()
        self.draw_glyphs()

        for c in self.cloths:
            kiln.enable_blend_mode(BlendMode.ADD)
            if c.awake > 0.05:
                self.halo(*(c.head() - self.cam), 30, GOLD, c.awake)
            kiln.enable_alpha_blending()
            c.chain.draw(self.cam, 5, (*CLOTH, 235), glow=c.awake)

        self.draw_traveller()

        kiln.enable_blend_mode(BlendMode.ADD)
        kiln.no_fill()
        for x, y, age, strength in self.songs:
            f = age / (1.1 * strength)
            kiln.set_line_width(3 * (1 - f) + 0.5)
            kiln.set_color(*GOLD, 220 * (1 - f))
            kiln.draw_circle(x - cx, y - cy, age * 420)
        kiln.fill()
        if len(self.spray):
            sp = self.spray
            kiln.draw_circles(
                sp[:, :2] - (cx, cy), 1.4,
                np.column_stack([np.full((len(sp), 3), (255, 214, 160)), 200 * sp[:, 4]]),
            )  # fmt: skip
        kiln.enable_alpha_blending()

        self.dunes(*FOREGROUND)
        kiln.enable_blend_mode(BlendMode.ADD)
        near = ~far
        kiln.draw_circles(self.sand[near, :2], 0.8 * self.sand[near, 2], (255, 226, 180, 70))
        kiln.enable_alpha_blending()

        if self.title:
            fade = kiln.clamp(1 - (t - 6) / 3, 0, 1)
            if fade > 0:
                kiln.set_color(255, 244, 228, 220 * fade)
                kiln.draw_bitmap_string("P I L G R I M", W / 2 - 104, H * 0.22, 2)
                kiln.set_color(255, 244, 228, 150 * fade)
                kiln.draw_bitmap_string(
                    "walk: arrows   fly: up   sing: space", W / 2 - 144, H * 0.22 + 28
                )  # fmt: skip

    def halo(self, x, y, r, color, strength):
        k = np.arange(7)
        radii = r * ((k + 1) / 7) ** 1.5
        alpha = strength * 14 / (k + 1)
        colors = np.column_stack([np.tile(np.array(color, dtype=float), (7, 1)), alpha])
        kiln.draw_circles(np.tile((x, y), (7, 1)), radii, colors)

    def dunes(self, p, base, amp, freq, seed, color):
        """One dune layer as a filled shape, with its sunlit slopes picked out."""
        sx = np.arange(-12.0, W + 24, 10)
        wx = sx + self.cam[0] * p
        if base is None:  # the walkable ground
            sy = ground_y(wx) - self.cam[1]
        else:
            sy = base - amp * ridge(wx, freq, seed) - self.cam[1] * p
        kiln.set_color(*color)
        kiln.begin_shape()
        kiln.vertices(np.column_stack([sx, sy]))
        kiln.vertex(W + 24, H + 400)
        kiln.vertex(-12, H + 400)
        kiln.end_shape(True)

        # Slopes that rise toward the sun catch the light; the others fall into shade.
        pts = np.column_stack([sx, sy])
        slope = np.diff(sy) / 10
        lit = np.clip(-slope * 1.6, 0, 1)
        shade = np.clip(slope * 1.6, 0, 1)
        colors = np.column_stack(
            [np.full_like(lit, 255), 236 - 30 * shade, 200 - 60 * shade, 130 * lit + 50 * shade]
        )
        kiln.set_line_width(2)
        kiln.draw_lines(pts[:-1], pts[1:], colors)

    def glitter(self):
        """Sand that sparkles: random glints just under the walkable crest."""
        n = 260
        sx = self.rng.uniform(0, W, n)
        depth = self.rng.exponential(30, n)
        sy = ground_y(sx + self.cam[0]) - self.cam[1] + 3 + depth
        alpha = self.rng.uniform(80, 255, n) * np.exp(-depth / 60)
        kiln.enable_blend_mode(BlendMode.ADD)
        kiln.draw_circles(
            np.column_stack([sx, sy]), self.rng.uniform(0.4, 1.3, n),
            np.column_stack([np.full((n, 3), (255, 250, 230)), alpha]),
        )  # fmt: skip
        kiln.enable_alpha_blending()

    def draw_glyphs(self):
        for k, gx, gy in self.visible_glyphs():
            x, y = gx - self.cam[0], gy - self.cam[1] + 6 * math.sin(self.t * 2 + k)
            kiln.enable_blend_mode(BlendMode.ADD)
            self.halo(x, y, 46, GOLD, 1.0)
            kiln.push_matrix()
            kiln.translate(x, y)
            kiln.rotate_rad(self.t * 0.6)
            kiln.set_line_width(2)
            kiln.set_color(*GOLD, 230)
            for _ in range(3):
                kiln.rotate_deg(120)
                kiln.draw_line(0, 0, 0, -12)
                kiln.draw_circle(0, -14, 2.5)
            kiln.no_fill()
            kiln.draw_circle(0, 0, 18)
            kiln.fill()
            kiln.pop_matrix()
            kiln.enable_alpha_blending()

    def draw_traveller(self):
        me = self.me
        x, y = me.x - self.cam[0], me.y - self.cam[1]
        me.scarf.draw(self.cam, 4.5, (*CLOTH, 245), glow=me.energy)

        kiln.push_matrix()
        kiln.translate(x, y)
        kiln.scale(1.3 * me.facing, 1.3)
        stride = math.sin(me.walk) * (5 if me.on_ground else 2)
        sway = kiln.clamp(-me.vx * 0.012, -6, 6) * me.facing

        kiln.set_line_width(2)
        kiln.set_color(40, 20, 24)
        kiln.draw_line(-3, -6, -3 + stride, 0)
        kiln.draw_line(3, -6, 3 - stride, 0)

        # The robe, its gold hem, the hood and the bright slit of the eyes.
        kiln.set_color(*CLOTH)
        kiln.begin_shape()
        kiln.vertices([(0, -36), (11 + sway, -4), (6, -1), (0, -4), (-6, -1), (-11 + sway, -4)])
        kiln.end_shape(True)
        kiln.set_color(*GOLD)
        kiln.draw_line(-10 + sway, -6, 10 + sway, -6)
        kiln.set_color(130, 30, 34)
        kiln.draw_triangle(-6, -32, 6, -32, 2, -46)
        kiln.draw_circle(0, -32, 6.5)
        kiln.set_color(28, 16, 20)
        kiln.draw_ellipse(1.5, -32, 7, 8)
        kiln.set_color(255, 250, 235)
        kiln.draw_rect_rounded(1, -33, 4, 1.6, 0.8)
        kiln.pop_matrix()

        if self.sing_start is not None:  # a glyph flickers over the head while singing
            hold = min(self.t - self.sing_start, 1.5)
            kiln.enable_blend_mode(BlendMode.ADD)
            self.halo(x, y - 60, 22 + hold * 20, GOLD, 0.8 + hold)
            kiln.enable_alpha_blending()

    # --- input ---------------------------------------------------------------

    def sing(self, strength):
        me = self.me
        self.songs.append([me.x, me.y - 30, 0.0, strength])
        me.energy = min(1.0, me.energy + 0.05 * strength)

    def key_pressed(self, key):
        if key == Key.SPACE and self.sing_start is None:
            self.sing_start = self.t
            self.sing(0.6)
        elif key == ord("h"):
            self.title = not self.title

    def key_released(self, key):
        if key == Key.SPACE and self.sing_start is not None:
            hold = self.t - self.sing_start
            if hold > 0.4:
                self.sing(1.0 + min(hold, 1.5))
            self.sing_start = None

    def mouse_pressed(self, x, y, button):
        if button == MouseButton.RIGHT:
            self.sing(1.4)


if __name__ == "__main__":
    run_example(Pilgrim(), W, H, "Pilgrim")
