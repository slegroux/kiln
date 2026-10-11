"""Crystalline: zinc crystals bloom like frost flowers in a honey glaze as the kiln cools.

Inspired by Generative Design's P_2_2_4_01, for the idea only, as ported to Rust in nannou:
https://github.com/nannou-org/nannou/tree/master/generative_design/shape/p_2_2_4_01.rs
The original is by Benedikt Groß, Hartmut Bohnacker, Julia Laub and Claudius Lazzeroni,
licensed Apache-2.0; nannou is MIT OR Apache-2.0. No code from either is used.
See NOTICE in this directory.

In a macro-crystalline glaze, held just below its melting point while the kiln
cools, zinc silicate crystallises out of the glass as radiating spherulites,
fans of needles with a pale halo where the crystal drew the zinc from the glass
around it. Here each crystal grows by aggregation: every frame, hundreds of
probes fall inward toward each crystal, half of them along its preferred
spokes, and where one first touches the crystal a new disc attaches to the disc
it touched, on the outside and leaning away from the seed, so chains of discs
run out as needles. A raster of disc ids answers "what is here?" for all the
probes at once, so the nearest-neighbour search is a numpy lookup. The front
advances at a steady pace, lobed a little into one petal per spoke, until the
crystals meet or reach their size. A disc is born white-hot on the growth front
and cools to its glaze, celadon, turquoise or ice blue, paler with every
generation and banded where the firing schedule wavered, over a halo of gold.
When the crystals have grown, the piece rests; then the kiln is fired again,
the needles glow red as they melt back into the glass, and new seeds start.

Mouse   click to drop a seed crystal
Keys    space pause   r refire now   h caption   esc quit

Run: uv run python examples/remix_crystalline.py [--frames N]
"""

import math

import numpy as np
from _common import run_example
from _kiln_touch import caption, glaze, heat

import kiln
from kiln import BlendMode

W, H = 1280, 800
SS = 2  # the crystal canvases have twice the window's resolution
CAPACITY = 120_000  # discs
BINS = 240  # each crystal's reach is kept per angle, in this many sectors
PROBE_STEPS = 60  # samples along each probe's fall
GROW_SECONDS = 24.0  # the crystals grow for about this long...
REST_SECONDS = 7.0  # ...the piece rests...
MELT_SECONDS = 3.5  # ...and the next firing melts them back
HOT_SECONDS = 1.3  # how long a new disc glows
PREWARM = 9.0  # seconds of growth run before the first frame
CAPTION_BOX = (0, H - 96, 560, H)  # crystals keep clear of the caption
MOUSE_IN_STILL = False
CRYSTAL_GLAZES = ["celadon", "turquoise", "cobalt"]
# Each crystal glaze as a lookup table from deep (0) to pale (1); cobalt is kept to its
# pale end, ice blue.
_S = np.linspace(0, 1, 256)
CRYSTAL_LUT = np.stack(
    [
        glaze("celadon", 0.75 - 0.72 * _S),
        glaze("turquoise", 0.7 - 0.68 * _S),
        glaze("cobalt", 0.42 - 0.42 * _S) * 0.85 + 255 * 0.15,
    ]
)
HEAT_LUT = heat(_S)
HALO = glaze("gold", 0.18)[0]

# The ground: a glossy honey tenmoku, mottled where it ran thick and thin.
GROUND = """
uniform vec3 thin;
uniform vec3 mid;
uniform vec3 thick;
float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}
float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
}
float fbm(vec2 p) {
    return 0.55 * vnoise(p) + 0.3 * vnoise(p * 2.3 + 4.1) + 0.15 * vnoise(p * 5.1 + 9.7);
}
vec4 shade(Material m) {
    vec2 q = m.position / m.resolution;
    // Deep at the edges, honey in the middle, gently mottled and streaked where it ran.
    float n = fbm(m.position * 0.004);
    float run = vnoise(m.position * vec2(0.03, 0.0025) + 3.0);
    float t = 0.35 + 0.55 * length((q - vec2(0.55, 0.45)) * vec2(1.0, 1.2));
    t += 0.18 * (n - 0.5) + 0.08 * (run - 0.5);
    t = clamp(t, 0.0, 1.0);
    vec3 c = t < 0.5 ? mix(thin, mid, t * 2.0) : mix(mid, thick, t * 2.0 - 1.0);
    // Seed crystals that never grew: tiny pale specks in the glass.
    vec2 cell = floor(m.position / 5.0);
    float speck = step(0.993, hash(cell)) * step(length(fract(m.position / 5.0) - 0.5), 0.22);
    c = mix(c, vec3(0.86, 0.84, 0.74), 0.55 * speck);
    // Glossy: the soft reflection of a window, and the glass's own depth.
    vec2 w = (q - vec2(0.7, 0.18)) * vec2(1.0, 1.6);
    c += vec3(1.0, 0.9, 0.75) * 0.05 * exp(-dot(w, w) * 18.0);
    c *= 1.0 - 0.45 * exp(-pow((q.x - 0.0) / 0.35, 2.0) - pow((q.y - 1.0) / 0.12, 2.0));
    return vec4(c, 1.0);
}
"""

# The refiring: the crystals' shapes, glowing in one colour of the heat ramp.
MELT = """
uniform vec3 tint;
vec4 shade(Material m) {
    return vec4(tint, m.color.a);
}
"""


class Remix(kiln.App):
    def setup(self):
        kiln.set_window_title("Crystalline")
        kiln.set_frame_rate(60)
        self.rng = np.random.default_rng(1887)  # a seed that spreads the first crystals well
        self.paused = False
        self.caption = True
        self.crystals = kiln.Fbo(W * SS, H * SS)
        self.halos = kiln.Fbo(W * SS, H * SS)
        self.bodies = kiln.Fbo(W * SS, H * SS)
        self.ground = kiln.Shader(GROUND)
        self.melt = kiln.Shader(MELT)
        self.ground["thin"] = tuple(glaze("tenmoku", 0.12)[0] / 255)
        self.ground["mid"] = tuple(glaze("tenmoku", 0.5)[0] / 255)
        self.ground["thick"] = tuple(glaze("tenmoku", 0.95)[0] / 255)
        r = np.arange(-5, 6)
        oy, ox = np.meshgrid(r, r, indexing="ij")
        self.stamp = np.column_stack([ox.ravel(), oy.ravel()])  # offsets for stamping discs
        self.stamp_d = np.hypot(self.stamp[:, 0], self.stamp[:, 1])
        self.fire()
        for _ in range(int(PREWARM * 60)):
            self.grow(1 / 60)
        self.birth[: self.n] -= HOT_SECONDS  # what grew before the first frame has cooled

    def fire(self):
        """A fresh firing: an empty glaze and a handful of seeds."""
        self.clock = 0.0
        self.n = 0
        self.drawn = 0  # discs already drawn into the canvases
        self.pos = np.zeros((CAPACITY, 2))
        self.rad = np.zeros(CAPACITY)
        self.seed = np.zeros(CAPACITY, np.int32)
        self.gen = np.zeros(CAPACITY, np.int32)
        self.parent = np.zeros(CAPACITY, np.int32)
        self.birth = np.zeros(CAPACITY)
        self.occupied = np.full((H, W), -1, np.int32)
        self.seeds = np.zeros((0, 2))
        self.reach = np.zeros((0, BINS))
        self.spokes = np.zeros(0, np.int32)
        self.turn = np.zeros(0)
        self.limit = np.zeros(0)
        self.planted = np.zeros(0)
        self.kind = np.zeros(0, np.int32)
        self.bands = np.zeros(0)
        self.clear = True
        self.pair = self.rng.choice(len(CRYSTAL_GLAZES), 2, replace=False)  # two glazes a firing
        for _ in range(self.rng.integers(5, 9)):
            for _attempt in range(30):  # spread them out, and keep clear of the caption
                x, y = self.rng.uniform((60, 60), (W - 60, H - 60))
                if self.place_ok(x, y):
                    self.plant(x, y)
                    break

    def place_ok(self, x: float, y: float) -> bool:
        """Whether a seed may start at (x, y): clear of the caption, the glaze and other seeds."""
        x0, y0, x1, y1 = CAPTION_BOX
        if x0 <= x <= x1 and y0 - 40 <= y <= y1:
            return False
        if len(self.seeds) and np.hypot(*(self.seeds - (x, y)).T).min() < 210:
            return False
        return self.occupied[int(y), int(x)] < 0

    def plant(self, x: float, y: float):
        """Starts a crystal at (x, y): a seed disc and its character."""
        s = len(self.seeds)
        self.seeds = np.vstack([self.seeds, (x, y)])
        self.reach = np.vstack([self.reach, np.full(BINS, 4.0)])
        self.spokes = np.append(self.spokes, self.rng.integers(5, 9))
        self.turn = np.append(self.turn, self.rng.uniform(0, math.tau))
        x0, y0, x1, y1 = CAPTION_BOX  # keep the caption clear
        room = np.hypot(max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1)) - 12
        self.limit = np.append(self.limit, min(self.rng.uniform(70, 250), max(room, 30)))
        self.planted = np.append(self.planted, self.clock)
        self.kind = np.append(self.kind, self.rng.choice(self.pair))
        self.bands = np.append(self.bands, self.rng.uniform(0.07, 0.16))
        self.add(np.array([[x, y]]), np.array([4.5]), np.array([s]), np.array([0]), np.array([-1]))

    def add(self, xy, r, seed, gen, parent):
        """Appends discs and stamps their ids into the raster."""
        k = min(len(xy), CAPACITY - self.n)
        if k <= 0:
            return
        i = np.arange(self.n, self.n + k)
        self.pos[i], self.rad[i], self.seed[i] = xy[:k], r[:k], seed[:k]
        self.gen[i], self.parent[i] = gen[:k], np.where(parent[:k] < 0, i, parent[:k])
        self.birth[i] = self.clock
        self.n += k
        cells = np.rint(xy[:k, None, :]) + self.stamp[None]
        inside = self.stamp_d[None] <= r[:k, None] + 0.8  # a little room around each
        cx = np.clip(cells[..., 0], 0, W - 1).astype(np.int32)
        cy = np.clip(cells[..., 1], 0, H - 1).astype(np.int32)
        ids = np.broadcast_to(i[:, None], inside.shape)
        self.occupied[cy[inside], cx[inside]] = ids[inside]
        # Each crystal's reach, by angle, grows to its new discs.
        d = xy[:k] - self.seeds[seed[:k]]
        b = (np.arctan2(d[:, 1], d[:, 0]) / math.tau * BINS).astype(np.int32) % BINS
        np.maximum.at(self.reach, (seed[:k], b), np.hypot(d[:, 0], d[:, 1]) + r[:k])

    def grow(self, dt: float):
        """One step of growth: probes fall onto every crystal and new discs attach."""
        self.clock += dt
        s_count = len(self.seeds)
        if s_count == 0 or self.n >= CAPACITY:
            return
        # More probes for bigger crystals: growth keeps pace along the whole front.
        size = self.reach.max(axis=1)
        probes = np.clip(12 + size * 0.6, 12, 170).astype(np.int32)
        s = np.repeat(np.arange(s_count), probes)
        m = len(s)
        if m == 0:
            return
        rng = self.rng
        # Most probes fall along a spoke, spread a little; the rest anywhere.
        spoke = rng.integers(0, 64, m) % self.spokes[s]
        along = self.turn[s] + spoke * math.tau / self.spokes[s] + rng.normal(0, 0.16, m)
        on_spoke = rng.random(m) < 0.5
        angle = np.where(on_spoke, along, rng.uniform(0, math.tau, m))
        b = (angle / math.tau * BINS).astype(np.int32) % BINS
        # Spoke probes fall from just outside the crystal; the others from anywhere inside
        # its reach, so the gaps between the spokes fill in too.
        inner = np.where(on_spoke, 1.0, 1.0 - 0.7 * rng.random(m) ** 2)
        start = self.reach[s, b] * inner + rng.uniform(2, 7, m)
        unit = np.column_stack([np.cos(angle), np.sin(angle)])
        steps = start[:, None] - np.arange(PROBE_STEPS)[None] * 1.4
        pts = self.seeds[s][:, None, :] + unit[:, None, :] * steps[..., None]
        px = np.rint(pts[..., 0]).astype(np.int32)
        py = np.rint(pts[..., 1]).astype(np.int32)
        inside = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        ids = np.where(inside, self.occupied[np.clip(py, 0, H - 1), np.clip(px, 0, W - 1)], -1)
        hit = ids >= 0
        first = hit.argmax(axis=1)
        # A probe that starts inside the crystal shows its reach there was too short.
        short = hit[:, 0] & (inner == 1.0)
        bump = np.minimum(start[short] + 2.0, self.limit[s[short]] + 8.0)
        np.maximum.at(self.reach, (s[short], b[short]), bump)
        ok = hit.any(axis=1) & (first > 0) & inside[:, 0]
        if not ok.any():
            return
        rows = np.flatnonzero(ok)
        touched = ids[rows, first[rows]]
        free = pts[rows, first[rows] - 1]
        centre = self.pos[touched]
        # Attach on the side the probe came from, leaning outward from the seed, so
        # chains of discs run radially as needles.
        out = free - centre
        out /= np.maximum(np.hypot(out[:, 0], out[:, 1]), 1e-6)[:, None]
        radial = centre - self.seeds[self.seed[touched]]
        radial /= np.maximum(np.hypot(radial[:, 0], radial[:, 1]), 1e-6)[:, None]
        out = 0.4 * out + 0.6 * radial
        out /= np.maximum(np.hypot(out[:, 0], out[:, 1]), 1e-6)[:, None]
        r = rng.uniform(1.6, 3.4, len(rows)) * (0.75 + 0.25 * rng.random(len(rows)))
        xy = centre + out * (self.rad[touched] + r)[:, None] * 0.9
        owner = self.seed[touched]
        cx = np.clip(np.rint(xy[:, 0]).astype(np.int32), 0, W - 1)
        cy = np.clip(np.rint(xy[:, 1]).astype(np.int32), 0, H - 1)
        far = np.hypot(*(xy - self.seeds[owner]).T)
        # A crystal grows at a steady pace, reaching its full size near the end of the firing.
        # The front is lobed a little, one petal per spoke, like a frost flower.
        front = 8 + (self.clock - self.planted) * self.limit / (GROW_SECONDS * 0.8)
        d = xy - self.seeds[owner]
        theta = np.arctan2(d[:, 1], d[:, 0]) - self.turn[owner]
        lobe = 1.0 + 0.035 * np.cos(theta * self.spokes[owner])
        good = (self.occupied[cy, cx] < 0) & (far < np.minimum(self.limit, front)[owner] * lobe)
        good &= (xy[:, 0] > 2) & (xy[:, 0] < W - 2) & (xy[:, 1] > 2) & (xy[:, 1] < H - 2)
        # Probes that landed on the same spot make one disc, not a pile.
        key = (cy // 3) * W + cx // 3
        _, first_of = np.unique(np.where(good, key, -1 - np.arange(len(key))), return_index=True)
        keep = np.zeros(len(key), bool)
        keep[first_of] = True
        keep &= good
        if keep.any():
            self.add(xy[keep], r[keep], owner[keep], self.gen[touched[keep]] + 1, touched[keep])

    def colours(self, i: np.ndarray) -> np.ndarray:
        """Discs' glaze colours: paler each generation, banded by the firing's wavering."""
        k = self.seed[i]
        d = np.hypot(*(self.pos[i] - self.seeds[k]).T)
        t = np.clip(self.gen[i] / 70.0, 0, 1) ** 0.8 * 0.8
        t += 0.14 * np.sin(d * self.bands[k])
        idx = (np.clip(t, 0, 1) * 255).astype(np.int32)
        return CRYSTAL_LUT[self.kind[k], idx]

    def flush(self):
        """Draws the discs born since the last frame into the halo, body and needle canvases."""
        if self.clear:
            for fbo in (self.halos, self.bodies, self.crystals):
                fbo.clear(0, 0, 0, 0)
            self.clear = False
        i = np.arange(self.drawn, self.n)
        self.drawn = self.n
        if len(i) == 0:
            return
        rgb = self.colours(i)
        with self.halos:
            kiln.scale(SS)
            kiln.enable_alpha_blending()
            kiln.draw_circles(self.pos[i], self.rad[i] * 6.5, (*HALO, 9))
        n = len(i)
        with self.bodies:  # the crystal's body, deep, under its needles
            kiln.scale(SS)
            kiln.enable_alpha_blending()
            kiln.draw_circles(
                self.pos[i], self.rad[i] * 1.7, np.column_stack([rgb * 0.62, np.full(n, 255)])
            )
        with self.crystals:
            kiln.scale(SS)
            kiln.enable_alpha_blending()
            # Needles: each disc joined to the one it grew from, pale, so the fans show.
            p = self.parent[i]
            pale = np.minimum(rgb * 1.1 + 24, 255)
            kiln.set_line_width(1.3)
            kiln.draw_lines(self.pos[p], self.pos[i], np.column_stack([pale, np.full(n, 230)]))
            kiln.draw_circles(
                self.pos[i], self.rad[i] * 0.5, np.column_stack([rgb, np.full(n, 255)])
            )

    def update(self):
        dt = min(kiln.get_last_frame_time(), 1 / 20)
        if self.paused:
            return
        if self.clock < GROW_SECONDS:
            self.grow(dt)
        else:
            self.clock += dt
            if self.clock > GROW_SECONDS + REST_SECONDS + MELT_SECONDS:
                self.fire()

    def draw(self):
        self.flush()
        kiln.set_color(255)
        with self.ground:
            kiln.draw_rectangle(0, 0, W, H)
        melt = np.clip((self.clock - GROW_SECONDS - REST_SECONDS) / MELT_SECONDS, 0, 1)
        kiln.set_color(255, 255 * (1 - melt))
        self.halos.draw(0, 0, W, H)
        kiln.set_color(255, 255 * (1 - min(1.0, melt * 1.8)))  # the bodies melt first...
        self.bodies.draw(0, 0, W, H)
        kiln.set_color(255, 255 * (1 - melt))
        self.crystals.draw(0, 0, W, H)
        kiln.enable_blend_mode(BlendMode.ADD)
        if melt > 0:  # ...and the needles glow red-hot as they go back into the glass
            glow = math.sin(melt * math.pi)
            self.melt["tint"] = tuple(heat(0.3 + 0.32 * glow)[0] / 255 * glow * 1.3)
            with self.melt:
                self.crystals.draw(0, 0, W, H)
        # The growth front: new discs born white-hot, cooling to their glaze.
        age = self.clock - self.birth[: self.n]
        hot = np.flatnonzero(age < HOT_SECONDS)
        if len(hot):
            t = 1 - age[hot] / HOT_SECONDS
            rgb = HEAT_LUT[(t * 255).astype(np.int32)]
            kiln.draw_circles(self.pos[hot], self.rad[hot] * 2.6, np.column_stack([rgb, 26 * t]))
            kiln.draw_circles(self.pos[hot], self.rad[hot], np.column_stack([rgb, 170 * t**1.5]))
        kiln.enable_alpha_blending()
        if self.caption:
            caption(
                "Crystalline",
                f"{len(self.seeds)} zinc crystals, {self.n:,} discs grown by aggregation"
                " in a honey tenmoku",
                "after Generative Design P_2_2_4_01",
            )

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("r"):
            self.clock = max(self.clock, GROW_SECONDS + REST_SECONDS)
        elif key == ord("h"):
            self.caption = not self.caption

    def mouse_pressed(self, x, y, button):
        if 0 <= x < W and 0 <= y < H and self.occupied[int(y), int(x)] < 0:
            # Keep the kiln hot long enough for it to grow: wind the firing's clock back.
            back = max(0.0, self.clock - (GROW_SECONDS - 8.0))
            self.clock -= back
            self.birth[: self.n] -= back
            self.planted -= back
            self.plant(x, y)


if __name__ == "__main__":
    run_example(Remix(), W, H, "Crystalline")
