"""Supernova: a stress scene that drives every part of Kiln as hard as it goes.

Five layers, each aimed at a different cost in the pipeline:

1. galaxy     up to millions of particles: numpy physics and one draw_circles
2. plexus     ~900 noise-driven nodes; every pair closer than 80 points is
              linked, thousands of segments in one draw_lines call
3. rain       thousands of bitmap glyphs, one draw_bitmap_string per column
4. fractal    a Pythagoras tree: thousands of immediate-mode push_matrix /
              rotate / scale / draw_rect_rounded calls from Python
5. rose       a self-crossing rose curve, re-tessellated every frame under a
              NONZERO winding rule, the costliest fill there is

The panel at the top left times each layer's Python record-building and plots
the frame time. Press ``a`` and the galaxy grows until the frame rate gives
way, then hovers near the largest count that keeps roughly 51-57 fps. The rose
fill costs about n^2 in its vertex count: at the 3,000 maximum, expect a
fraction of a second per frame.

Mouse   left button pulls the galaxy in, right button blows it apart,
        scroll changes the rose's petal count
Keys    1-5 toggle a layer   + / - particles x2 or /2   a auto-ramp to the limit
        [ / ] rose vertices   , / . fractal depth   t trails   h panel
        space pause   esc quit

Run: uv run python examples/stress.py [--frames N]
"""

import math
import time

import numpy as np
from _common import run_example

import kiln
from kiln import BlendMode, Color, MouseButton, PolyWindingMode

W, H = 1440, 900
TARGET_FPS = 60
PALETTE = np.array(  # speed -> colour, cold to white-hot
    [
        (40, 60, 160),
        (90, 70, 220),
        (230, 70, 140),
        (255, 120, 60),
        (255, 210, 120),
        (255, 255, 240),
    ],
    dtype=np.float32,
)
LAYERS = ["galaxy", "plexus", "rain", "fractal", "rose"]
PLEXUS_REACH = 80
TREE_COLORS = [Color.from_hsb(140 + d * 9, 200, min(90 + d * 15, 255), 200) for d in range(15)]
GLYPHS = np.array(list("01<>{}[]()/\\|=+*#%&@KILNkiln"))


# The palette spread over 256 entries, so colouring a million particles is one lookup.
_STOPS = np.linspace(0.0, 1.0, len(PALETTE))
LUT = np.column_stack(
    [np.interp(np.linspace(0, 1, 256), _STOPS, PALETTE[:, c]) for c in range(3)]
    + [np.full(256, 255.0)]
).astype(np.float32)


class Supernova(kiln.App):
    def setup(self):
        kiln.set_window_title("kiln stress: supernova")
        kiln.set_frame_rate(TARGET_FPS)
        kiln.set_background_auto(False)  # we fade the last frame ourselves: trails
        kiln.background(4, 4, 10)
        self.rng = np.random.default_rng(3)
        self.enabled = dict.fromkeys(LAYERS, True)
        self.timings = dict.fromkeys(LAYERS, 0.0)
        self.counts = dict.fromkeys(LAYERS, 0)
        self.frame_ms = np.zeros(240)
        self.trails = True
        self.hud = True
        self.paused = False
        self.auto = False
        self.auto_log = ""
        self.petals = 7
        self.rose_points = 300
        self.depth = 9
        self.physics_ms = 0.0
        self.t = 0.0
        self.spawn(100_000)

        # plexus nodes, in noise space
        self.nodes = 900
        self.node_seed = self.rng.uniform(0, 100, (self.nodes, 2))

        # glyph rain: one column every 10 points
        self.columns = W // 10
        self.drop_y = self.rng.uniform(-H, H, self.columns)
        self.drop_speed = self.rng.uniform(60, 260, self.columns)
        self.drop_len = self.rng.integers(8, 28, self.columns)
        self.drop_text = ["\n".join(self.rng.choice(GLYPHS, n)) for n in self.drop_len]

    def spawn(self, n):
        """A fresh galaxy of n particles (clamped to 1,000-4,000,000)."""
        n = int(np.clip(n, 1_000, 4_000_000))
        self.pos, self.vel = self.disc(n)
        self.n = n

    def disc(self, n):
        """Exactly n particles in a disc, on roughly circular orbits: (pos, vel)."""
        r = np.sqrt(self.rng.uniform(0.0, 1.0, n)).astype(np.float32) * 380 + 20
        a = self.rng.uniform(0, math.tau, n).astype(np.float32)
        pos = np.column_stack([W / 2 + r * np.cos(a), H / 2 + r * np.sin(a)])
        speed = np.sqrt(6000.0 / r) * 9
        vel = np.column_stack([-np.sin(a), np.cos(a)]) * speed[:, None]
        return pos.astype(np.float32), vel.astype(np.float32)

    # --- simulation ----------------------------------------------------------

    def update(self):
        dt = min(kiln.get_last_frame_time(), 1 / 30) or 1 / TARGET_FPS
        self.frame_ms = np.roll(self.frame_ms, -1)
        self.frame_ms[-1] = kiln.get_last_frame_time() * 1000
        if self.paused:
            self.physics_ms = 0.0
            return
        if self.auto and kiln.get_frame_num() % 45 == 0 and kiln.get_frame_num() > 60:
            self.ramp()
        start = time.perf_counter()
        self.t += dt

        # Three attractors orbit the centre; the mouse adds a fourth when held.
        wells = [
            (W / 2 + 140 * math.cos(self.t * 0.4 + k * math.tau / 3),
             H / 2 + 140 * math.sin(self.t * 0.4 + k * math.tau / 3), 1.0)
            for k in range(3)
        ]  # fmt: skip
        if kiln.get_mouse_pressed(MouseButton.LEFT):
            wells.append((self.mouse_x, self.mouse_y, 4.0))
        if kiln.get_mouse_pressed(MouseButton.RIGHT):
            wells.append((self.mouse_x, self.mouse_y, -8.0))
        acc = np.zeros_like(self.pos)
        for wx, wy, mass in wells:
            d = np.array((wx, wy), dtype=np.float32) - self.pos
            r2 = np.einsum("ij,ij->i", d, d) + 400.0
            acc += d * (mass * 9000.0 / (r2 * np.sqrt(r2)))[:, None]
        self.vel += acc * (dt * 60)
        self.vel *= 0.999
        self.pos += self.vel * dt

        # Particles flung off screen come back on a fresh orbit.
        out = (self.pos[:, 0] < -200) | (self.pos[:, 0] > W + 200)
        out |= (self.pos[:, 1] < -200) | (self.pos[:, 1] > H + 200)
        k = int(out.sum())
        if k:
            r = self.rng.uniform(40, 300, k).astype(np.float32)
            a = self.rng.uniform(0, math.tau, k).astype(np.float32)
            self.pos[out] = np.column_stack([W / 2 + r * np.cos(a), H / 2 + r * np.sin(a)])
            self.vel[out] = (
                np.column_stack([-np.sin(a), np.cos(a)]) * np.sqrt(6000 / r)[:, None] * 9
            )

        self.drop_y += self.drop_speed * dt
        wrapped = self.drop_y > H + 400
        self.drop_y[wrapped] = -400
        self.physics_ms = (time.perf_counter() - start) * 1000

    def ramp(self):
        """Auto mode: grow the galaxy while frames keep up, shrink when they don't."""
        recent = self.frame_ms[-40:]
        fps = 1000 / max(float(np.median(recent)), 1e-3)
        if fps > TARGET_FPS * 0.95:
            self.resize(self.n * 1.3)
            self.auto_log = f"{fps:.0f} fps: growing"
        elif fps < TARGET_FPS * 0.85:
            self.resize(self.n / 1.15)
            self.auto_log = f"{fps:.0f} fps: backing off"
        else:
            self.auto_log = f"holding at {self.n:,}"

    def resize(self, n):
        """Changes the particle count, keeping the particles already flying."""
        n = int(np.clip(n, 1_000, 4_000_000))
        if n <= self.n:
            self.pos, self.vel, self.n = self.pos[:n].copy(), self.vel[:n].copy(), n
        else:
            pos, vel = self.disc(n - self.n)
            self.pos = np.concatenate([self.pos, pos])
            self.vel = np.concatenate([self.vel, vel])
            self.n = n

    # --- drawing -------------------------------------------------------------

    def draw(self):
        if self.trails:
            kiln.enable_alpha_blending()
            kiln.set_color(4, 4, 10, 60)
            kiln.draw_rectangle(0, 0, *kiln.get_window_size())
        else:
            kiln.background(4, 4, 10)

        for name in LAYERS:
            if not self.enabled[name]:
                self.timings[name] = 0.0
                self.counts[name] = 0
                continue
            start = time.perf_counter()
            kiln.push_style()
            getattr(self, "draw_" + name)()
            kiln.pop_style()
            self.timings[name] = (time.perf_counter() - start) * 1000

        if self.hud:
            self.draw_hud()

    def draw_rain(self):
        kiln.enable_blend_mode(BlendMode.ADD)
        glyphs = 0
        for i in range(self.columns):
            kiln.set_color(40, 120 + (i * 37) % 100, 90, 70)
            kiln.draw_bitmap_string(self.drop_text[i], i * 10, self.drop_y[i])
            glyphs += int(self.drop_len[i])
        self.counts["rain"] = glyphs

    def draw_galaxy(self):
        kiln.enable_blend_mode(BlendMode.ADD)
        speed2 = np.einsum("ij,ij->i", self.vel, self.vel)
        idx = np.minimum(np.sqrt(speed2) * (255 / 260), 255).astype(np.int32)
        colors = LUT[idx]
        colors[:, 3] = np.clip(6e6 / self.n, 8, 70)  # dimmer as the crowd grows
        kiln.draw_circles(self.pos, 1.1, colors)
        self.counts["galaxy"] = self.n

    def draw_plexus(self):
        n = self.nodes
        drift = self.t * 0.05
        u = kiln.noise(self.node_seed[:, 0], self.node_seed[:, 1], np.full(n, drift))
        v = kiln.noise(self.node_seed[:, 1] + 50, self.node_seed[:, 0], np.full(n, drift))
        pts = np.column_stack([u * W * 1.3 - W * 0.15, v * H * 1.3 - H * 0.15]).astype(np.float32)

        # Every pair closer than PLEXUS_REACH gets a line, brighter when closer.
        # |a - b|^2 = |a|^2 + |b|^2 - 2 a.b: the n x n distances are one matmul.
        sq = np.einsum("ij,ij->i", pts, pts)
        d2 = sq[:, None] + sq[None, :] - 2 * (pts @ pts.T)
        i, j = np.nonzero(d2 < PLEXUS_REACH**2)
        keep = i < j
        i, j = i[keep], j[keep]
        closeness = 1 - np.sqrt(np.maximum(d2[i, j], 0)) / PLEXUS_REACH
        colors = np.column_stack(
            [np.full(len(i), 120), 160 + 90 * closeness, np.full(len(i), 255), 90 * closeness]
        )
        kiln.enable_blend_mode(BlendMode.ADD)
        kiln.set_line_width(1)
        kiln.draw_lines(pts[i], pts[j], colors)
        kiln.draw_circles(pts, 1.8, (180, 220, 255, 200))
        self.counts["plexus"] = len(i) + n

    def draw_fractal(self):
        """A Pythagoras tree: each square carries two smaller ones on its top edge."""
        self.squares = 0
        kiln.enable_blend_mode(BlendMode.SCREEN)
        kiln.push_matrix()
        kiln.translate(W - 230, H - 40)
        lean = 35 + 15 * math.sin(self.t * 0.7)
        self.tree(70, self.depth, lean)
        kiln.pop_matrix()
        self.counts["fractal"] = self.squares

    def tree(self, size, depth, lean):
        self.squares += 1
        kiln.set_color(TREE_COLORS[depth])
        kiln.draw_rect_rounded(0, -size, size, size, size * 0.12)
        if depth == 0:
            return
        a = math.radians(lean)
        left, right = size * math.cos(a), size * math.sin(a)
        kiln.push_matrix()
        kiln.translate(0, -size)
        kiln.rotate_rad(-a)
        self.tree(left, depth - 1, lean)
        kiln.pop_matrix()
        kiln.push_matrix()
        kiln.translate(left * math.cos(a), -size - left * math.sin(a))
        kiln.rotate_rad(math.pi / 2 - a)
        self.tree(right, depth - 1, lean)
        kiln.pop_matrix()

    def draw_rose(self):
        """r = cos(k t) for a fractional k: hundreds of self-crossings, filled NONZERO."""
        k = self.petals / 3
        th = np.linspace(0, 3 * math.tau, self.rose_points, endpoint=False)
        r = 150 * np.cos(k * th + self.t * 0.6) * (1 + 0.15 * np.sin(self.t * 2 + th * 5))
        pts = np.column_stack([230 + r * np.cos(th), H - 230 + r * np.sin(th)])
        kiln.enable_blend_mode(BlendMode.ADD)
        kiln.set_poly_mode(PolyWindingMode.NONZERO)
        kiln.set_color(255, 90, 140, 110)
        kiln.begin_shape()
        kiln.vertices(pts)
        kiln.end_shape(True)
        kiln.no_fill()
        kiln.set_line_width(1)
        kiln.set_color(255, 220, 160, 160)
        kiln.set_poly_mode(PolyWindingMode.ODD)
        kiln.begin_shape()
        kiln.vertices(pts)
        kiln.end_shape(True)
        self.counts["rose"] = self.rose_points

    def draw_hud(self):
        kiln.enable_alpha_blending()
        kiln.fill()
        kiln.set_color(8, 8, 16, 215)
        kiln.draw_rect_rounded(12, 12, 360, 262, 8)
        fps = kiln.get_frame_rate()
        warn = (255, 110, 90) if fps < TARGET_FPS * 0.9 else (140, 255, 170)
        kiln.set_color(*warn)
        kiln.draw_bitmap_string(f"{fps:5.1f} fps", 24, 40, 2)
        kiln.set_color(200, 196, 210)
        kiln.draw_bitmap_string(f"frame {self.frame_ms[-1]:5.1f} ms", 200, 34)
        python = sum(self.timings.values()) + self.physics_ms
        kiln.draw_bitmap_string(f"python {python:5.1f} ms", 200, 48)
        kiln.draw_bitmap_string(f"physics {self.physics_ms:5.1f} ms", 200, 62)

        y = 82
        for idx, name in enumerate(LAYERS):
            on = self.enabled[name]
            kiln.set_color(*((255, 200, 120) if on else (90, 86, 100)))
            kiln.draw_bitmap_string(
                f"{idx + 1} {name:8s}{self.counts[name]:>10,}  {self.timings[name]:5.1f} ms", 24, y
            )
            y += 15
        total = sum(self.counts.values())
        kiln.set_color(200, 196, 210)
        kiln.draw_bitmap_string(f"  {'total':8s}{total:>10,}  shapes", 24, y + 2)
        auto = f"auto: {self.auto_log}" if self.auto else "a: auto-ramp the galaxy"
        kiln.draw_bitmap_string(auto, 24, y + 20)

        # Frame-time graph, with the 60 fps budget as a line.
        gx, gy, gw, gh = 24, 262, 336, 70
        budget = 1000 / TARGET_FPS
        kiln.set_color(255, 255, 255, 40)
        kiln.draw_line(gx, gy - gh * budget / 50, gx + gw, gy - gh * budget / 50)
        xs = gx + np.arange(len(self.frame_ms)) * gw / (len(self.frame_ms) - 1)
        ys = gy - np.clip(self.frame_ms, 0, 50) / 50 * gh
        pts = np.column_stack([xs, ys])
        over = self.frame_ms[1:] > budget * 1.1
        colors = np.where(over[:, None], (255, 110, 90, 255), (140, 255, 170, 255))
        kiln.set_line_width(1.5)
        kiln.draw_lines(pts[:-1], pts[1:], colors)

    # --- input ---------------------------------------------------------------

    def key_pressed(self, key):
        if ord("1") <= key <= ord("5"):
            name = LAYERS[key - ord("1")]
            self.enabled[name] = not self.enabled[name]
        elif key in (ord("+"), ord("=")):
            self.resize(self.n * 2)
        elif key == ord("-"):
            self.resize(self.n / 2)
        elif key == ord("a"):
            self.auto = not self.auto
            self.auto_log = "warming up"
        elif key == ord("]"):
            self.rose_points = min(self.rose_points + 150, 3000)
        elif key == ord("["):
            self.rose_points = max(self.rose_points - 150, 150)
        elif key == ord("."):
            self.depth = min(self.depth + 1, 14)
        elif key == ord(","):
            self.depth = max(self.depth - 1, 2)
        elif key == ord("t"):
            self.trails = not self.trails
        elif key == ord("h"):
            self.hud = not self.hud
        elif key == ord(" "):
            self.paused = not self.paused

    def mouse_scrolled(self, x, y, scroll_x, scroll_y):
        self.petals = int(np.clip(self.petals + np.sign(scroll_y), 2, 19))

    def exit(self):
        print(f"supernova: {self.n:,} particles at exit, {kiln.get_frame_rate():.1f} fps")


if __name__ == "__main__":
    run_example(Supernova(), W, H, "kiln stress: supernova")
