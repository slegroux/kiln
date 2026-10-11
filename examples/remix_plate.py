"""Blue and White: a porcelain plate that paints itself in cobalt, twenty-four times over.

Inspired by p5.js' Kaleidoscope example, for the idea only:
https://p5js.org/examples/Repetition-Kaleidoscope/
The example is licensed CC BY-NC-SA 4.0; no code or text from it is used here.
See NOTICE in this directory.

The original turns the canvas around its centre and draws the mouse's last move
once per turn, and once more mirrored, so one stroke becomes a mandala. This
version keeps the mirror and makes it a plate: twelve turns and their mirror
images, inside a thrown porcelain plate with a raised rim, throwing rings, a
foot ring under the well and an iron-brown lip. A brush paints it on its own,
the way a decorator bands a plate and then fills the bands: hand-drawn double
rings first, then scrolls around the rim, petals in the well and curls in the
medallion, steered by noise, lifting between strokes, now and then switching to
copper red. Each stroke is a translucent cobalt wash under a few bristle lines,
built up in an offscreen canvas; where the brush slows the ink pools darker,
as cobalt does. The plate is shaded by its own shape, the glaze over the paint
is crazed and catches the light, and a fresh plate comes out of the kiln still
glowing, cooling to white before the brush begins.

Mouse   drag over the plate to paint with the brush, mirrored like it
Keys    c fresh plate   space pause   h caption   esc quit

Run: uv run python examples/remix_plate.py [--frames N]
"""

import math

import numpy as np
from _common import run_example
from _kiln_touch import CLAY, caption, glaze, heat, with_alpha

import kiln
from kiln import BlendMode

W, H = 1280, 800
R = 372  # the plate's radius, in points
CX, CY = W / 2, H / 2
SIDE = 2 * R  # the paint canvas is the plate's square
TURNS = 12  # rotations; each is drawn again mirrored, so 24 copies of every stroke
BRISTLES = 9
SUBSTEPS = 3  # brush moves per frame, for smooth curves
PREPAINT = 14.0  # seconds painted before the first frame
PORCELAIN = np.array((240, 241, 236), dtype=float)
LIP = glaze("tenmoku", 0.42)[0]
CRAZE = 900  # cells in the glaze's crackle
# The bands a decorator fills, each an inner and outer radius in fractions of R.
BANDS = {
    "rim": (0.885, 0.955),
    "well": (0.54, 0.8),
    "medallion": (0.03, 0.34),
}
RINGS = [0.97, 0.865, 0.845, 0.52, 0.5, 0.43, 0.415]  # banding lines, fractions of R


def mirrors() -> np.ndarray:
    """The 24 linear maps of the plate's symmetry: 12 turns, each with and without a flip."""
    maps = []
    for k in range(TURNS):
        a = 2 * math.pi * k / TURNS
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        maps.append(rot)
        maps.append(rot @ np.array([[1.0, 0.0], [0.0, -1.0]]))
    return np.array(maps)


MIRRORS = mirrors()


def kaleidoscope(points: np.ndarray) -> np.ndarray:
    """Every copy of (n, 2) points around the centre, as (24 * n, 2) canvas coordinates."""
    return np.einsum("mij,nj->mni", MIRRORS, points).reshape(-1, 2) + R


def plate_layers() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bakes the plate: its body on the ground, its shading, and the glaze's shine.

    Returns:
        The body, an (H, W, 3) RGB array; the shading to multiply over the paint and
        the glaze's light to add on top, each an (H, W) gray array; all float32, 0-1.
    """
    y, x = np.mgrid[0:H, 0:W].astype(float)
    dx, dy = x - CX, y - CY
    r = np.hypot(dx, dy)
    rho = r / R
    inside = np.clip(R + 0.5 - r, 0, 1)  # an anti-aliased edge

    # The profile: a flat floor, the curve of the well, a raised rim with throwing rings.
    well = np.clip((rho - 0.5) / 0.38, 0, 1)
    height = well * well * (3 - 2 * well) * 0.16
    rim = np.clip((rho - 0.86) / 0.14, 0, 1)
    height += np.sin(rim * math.pi) * 0.035
    height += 0.0025 * np.sin(rho * 140) * np.clip((rho - 0.55) * 4, 0, 1)
    height -= 0.012 * np.exp(-(((rho - 0.5) / 0.012) ** 2))  # the foot ring, through the floor
    slope = np.gradient(height, axis=1) * R / 6, np.gradient(height, axis=0) * R / 6
    normal = np.stack([-slope[0], -slope[1], np.ones_like(r)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    light = np.array([-0.5, -0.62, 0.6])
    light /= np.linalg.norm(light)
    lit = np.clip(normal @ light, 0, 1)
    half = light + (0, 0, 1)
    half /= np.linalg.norm(half)
    spec = np.clip(normal @ half, 0, 1) ** 60 * 0.9

    # The body: porcelain, glaze pooled faintly celadon in the well's foot, an iron lip.
    body = np.broadcast_to(PORCELAIN, (H, W, 3)).copy()
    pool = np.exp(-(((rho - 0.53) / 0.05) ** 2))[..., None] * 0.35
    body = body * (1 - pool) + glaze("celadon", 0.2)[0] * pool
    lip = np.clip((rho - 0.985) / 0.01, 0, 1)[..., None]
    body = body * (1 - lip) + LIP * lip

    # The ground: clay, a soft shadow under the plate and a faint kiln glow around it.
    ground = np.broadcast_to(np.array(CLAY, dtype=float), (H, W, 3)).copy()
    sr = np.hypot(dx - 16, dy - 22) / R
    ground *= (1 - 0.75 * np.exp(-(np.clip(sr - 0.92, 0, None) ** 2) * 90) * (sr > 0.9))[..., None]
    halo = np.exp(-np.clip(rho - 1, 0, None) * 6) * (rho > 1)
    ground += heat(0.26)[0] * 0.3 * halo[..., None]
    picture = ground * (1 - inside[..., None]) + body * inside[..., None]

    shade = 0.74 + 0.36 * lit
    shade = shade * inside + (1 - inside)
    shine = spec * inside
    window = np.exp(-(((dx + 150) / 70) ** 2) - (((dy + 170) / 40) ** 2)) * 0.22
    shine = np.clip(shine + window * inside, 0, 1)
    return (
        (np.clip(picture, 0, 255) / 255).astype(np.float32),
        np.clip(shade, 0, 1).astype(np.float32),
        shine.astype(np.float32),
    )


def crazing(rng: np.random.Generator) -> np.ndarray:
    """The glaze's crackle: the edges of Voronoi cells, as RGBA at half the plate's size."""
    n = SIDE // 2
    # Seeds on a jittered grid: cells of even size, none so small it fills in, and a
    # pixel's two nearest seeds always among the 5 x 5 grid cells around its own.
    k = int(math.sqrt(CRAZE))
    cell = n / k
    jitter = rng.uniform(-0.42, 0.42, (k, k, 2))
    seeds = np.full((k + 4, k + 4, 2), 1e6, np.float32)  # padded with seeds far away
    ij = np.stack(np.meshgrid(np.arange(k), np.arange(k), indexing="ij"), -1)
    seeds[2:-2, 2:-2] = (ij[..., ::-1] + 0.5 + jitter) * cell  # (x, y) of cell (row, col)
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    row = (y // cell).astype(int).ravel()
    col = (x // cell).astype(int).ravel()
    d = np.empty((n * n, 25), np.float32)
    for m, (di, dj) in enumerate((di, dj) for di in range(5) for dj in range(5)):
        s = seeds[row + di, col + dj]
        d[:, m] = np.hypot(s[:, 0] - x.ravel(), s[:, 1] - y.ravel())
    two = np.partition(d, 1, axis=1)[:, :2]
    gap = two[:, 1] - two[:, 0]  # second-nearest minus nearest: small on a cell's edge
    edge = np.clip(1 - gap / 0.9, 0, 1).reshape(n, n)
    rho = np.hypot(x - n / 2, y - n / 2) / (n / 2)
    edge *= np.clip((0.99 - rho) * 40, 0, 1) * (0.5 + 0.5 * kiln.noise(x * 0.03, y * 0.03))
    rgba = np.zeros((n, n, 4), np.float32)
    rgba[..., :3] = np.array((70, 64, 58)) / 255
    rgba[..., 3] = edge * 0.16
    return rgba


class Brush:
    """A decorator's brush: noise steers it through a band, and it lifts between strokes."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.seed = rng.uniform(0, 100)
        self.t = 0.0
        self.pos = np.array([0.0, -0.7])  # in fractions of R, from the centre
        self.heading = 0.0
        self.down = False
        self.left = 0.0  # seconds left in this stroke or lift
        self.band = "well"
        self.ink = "cobalt"
        self.prev = self.pos.copy()
        self.speed = 0.0
        self.plan = ["medallion", "well", "rim"]  # a decorator works from the centre out
        self.length = 1.0  # this stroke's duration, in seconds

    def pressure(self) -> float:
        """How hard the brush presses: it lands and lifts lightly, 0.25-1."""
        return max(0.25, math.sin(math.pi * np.clip(1 - self.left / self.length, 0, 1)) ** 0.6)

    def next_stroke(self):
        self.down = not self.down
        if self.down:
            if self.plan:
                self.band = self.plan.pop(0)
            else:
                self.band = self.rng.choice(list(BANDS), p=[0.3, 0.42, 0.28])
            lo, hi = BANDS[self.band]
            rho = self.rng.uniform(lo, hi)
            a = self.rng.uniform(0, 2 * math.pi)
            self.pos = rho * np.array([math.cos(a), math.sin(a)])
            self.heading = a + math.pi / 2 * self.rng.choice([-1, 1])
            self.ink = "copper_red" if self.rng.random() < 0.1 else "cobalt"
            self.left = self.rng.uniform(1.2, 3.2)
            self.length = self.left
        else:
            self.left = self.rng.uniform(0.1, 0.35)
        self.prev = self.pos.copy()

    def move(self, dt: float) -> bool:
        """Moves the brush; returns whether it is down on the plate."""
        self.t += dt
        self.left -= dt
        if self.left <= 0:
            self.next_stroke()
        if not self.down:
            return False
        lo, hi = BANDS[self.band]
        rho = float(np.hypot(*self.pos))
        radial = math.atan2(self.pos[1], self.pos[0])
        curl = {"rim": 2.0, "well": 5.5, "medallion": 7.0}[self.band]
        turn = kiln.signed_noise(self.seed, self.t * 0.7) * curl
        if self.band == "rim":  # scrolls run around the rim
            tangent = radial + math.pi / 2 * (1 if math.sin(self.heading - radial) > 0 else -1)
            turn += math.sin(tangent - self.heading) * 3
        if rho > hi:  # steer back into the band
            turn += math.sin(radial + math.pi - self.heading) * 30 * (rho - hi) / 0.05
        elif rho < lo:
            turn += math.sin(radial - self.heading) * 30 * (lo - rho) / 0.05
        self.heading += turn * dt
        scale = 0.6 if self.band == "medallion" else 1.0
        self.speed = (0.13 + 0.5 * kiln.noise(self.seed + 7, self.t * 0.9) ** 2) * scale
        self.prev = self.pos.copy()
        self.pos = self.pos + self.speed * dt * np.array(
            [math.cos(self.heading), math.sin(self.heading)]
        )
        return True


class Remix(kiln.App):
    def setup(self):
        kiln.set_window_title("Blue and White")
        kiln.set_frame_rate(60)
        self.rng = np.random.default_rng(1426)  # the Xuande reign, cobalt's best years
        self.paused = False
        self.caption = True
        body, shade, shine = plate_layers()
        self.body = kiln.Image.from_pixels(body)
        self.shade = kiln.Image.from_pixels(shade)
        self.shine = kiln.Image.from_pixels(shine)
        self.craze = kiln.Image.from_pixels(crazing(self.rng))
        self.paint = kiln.Fbo(SIDE, SIDE)
        self.brush = Brush(self.rng)
        self.fresh_plate()
        for _ in range(int(PREPAINT * 60)):
            self.paint_brush(1 / 60)
        self.warmth = 0.35  # still a little warm from the kiln

    def fresh_plate(self):
        """Clears the paint, bands the plate with double rings and brings it out hot."""
        self.paint.clear()
        self.warmth = 1.0
        self.pause_brush = 1.8  # let it cool before the brush starts
        a = np.linspace(0, 2 * math.pi / TURNS, 24)
        with self.paint:
            kiln.enable_alpha_blending()
            for rho in RINGS:
                wobble = 1 + 0.003 * np.sin(a * 37 + rho * 50)
                pts = rho * R * np.column_stack([np.cos(a), np.sin(a)]) * wobble[:, None]
                p1 = kaleidoscope(pts[:-1])
                p2 = kaleidoscope(pts[1:])
                width = 2.4 if rho > 0.96 else 1.6
                kiln.set_line_width(width * 3)
                kiln.draw_lines(p1, p2, with_alpha(glaze("cobalt", 0.3), 30))
                kiln.set_line_width(width)
                kiln.draw_lines(p1, p2, with_alpha(glaze("cobalt", 0.8), 210))

    def stroke(self, a: np.ndarray, b: np.ndarray, slow: float, ink: str, size: float):
        """Paints a brush stroke from ``a`` to ``b`` (points from the centre), all 24 copies.

        Args:
            a: The stroke's start, in points from the plate's centre.
            b: Its end.
            slow: 0 for a quick stroke, 1 for a stop: slow strokes pool darker.
            ink: A glaze name.
            size: The brush's width, in points.
        """
        d = b - a
        n = np.array([-d[1], d[0]]) / (np.hypot(*d) + 1e-9)
        spread = np.linspace(-0.5, 0.5, BRISTLES) + self.rng.normal(0, 0.06, BRISTLES)
        offsets = spread[:, None] * size * n
        p1 = kaleidoscope(a + offsets)
        p2 = kaleidoscope(b + offsets)
        copies = len(MIRRORS)
        kiln.set_line_width(size * 1.7)  # the wash that bleeds under the glaze
        kiln.draw_lines(
            kaleidoscope(a[None]), kaleidoscope(b[None]), with_alpha(glaze(ink, 0.2), 11)
        )
        bristle = self.rng.uniform(20, 95, BRISTLES)  # each bristle carries its own ink
        alpha = np.tile(bristle, copies) * (0.55 + 0.6 * slow)
        kiln.set_line_width(1.2)
        ink_rgb = np.repeat(glaze(ink, 0.5 + 0.45 * slow), len(alpha), axis=0)
        kiln.draw_lines(p1, p2, with_alpha(ink_rgb, alpha))
        if slow > 0.45 and size > 4:  # the ink pools where the brush lingers
            kiln.draw_circles(
                kaleidoscope(b[None]), size * 0.5, with_alpha(glaze(ink, 0.95), 28 * (slow - 0.4))
            )

    def paint_brush(self, dt: float):
        if self.pause_brush > 0:
            self.pause_brush -= dt
            return
        with self.paint:
            kiln.enable_alpha_blending()
            for _ in range(SUBSTEPS):
                if self.brush.move(dt / SUBSTEPS):
                    b = self.brush
                    slow = float(np.clip(1 - b.speed / 0.35, 0, 1))
                    size = (5 if b.band == "medallion" else 9) * (0.7 + 0.6 * slow) * b.pressure()
                    self.stroke(b.prev * R, b.pos * R, slow, b.ink, size)

    def update(self):
        dt = min(kiln.get_last_frame_time(), 1 / 20)
        if self.paused:
            return
        self.warmth *= math.exp(-1.1 * dt)
        self.paint_brush(dt)

    def draw(self):
        kiln.background(*CLAY)
        kiln.enable_alpha_blending()
        kiln.set_color(255)
        self.body.draw(0, 0, W, H)
        self.paint.draw(CX - R, CY - R, SIDE, SIDE)
        kiln.enable_blend_mode(BlendMode.MULTIPLY)
        self.shade.draw(0, 0, W, H)
        kiln.enable_alpha_blending()
        self.craze.draw(CX - R, CY - R, SIDE, SIDE)
        kiln.enable_blend_mode(BlendMode.ADD)
        self.shine.draw(0, 0, W, H)
        if self.warmth > 0.01:  # fresh from the kiln: the plate glows as it cools
            w = self.warmth
            k = np.arange(8)
            kiln.draw_circles(
                np.tile((CX, CY), (8, 1)),
                R * (1.01 + 0.035 * k),
                with_alpha(np.repeat(heat(0.3 + 0.3 * w), 8, axis=0), 22 * w / (1 + k * 0.5)),
            )
            # The body takes the glow's colour, then gives off light of its own.
            glow = heat(0.2 + 0.7 * w)
            a = float(np.clip((w - 0.08) * 2.2, 0, 1))
            centre = np.array([[CX, CY]])
            kiln.enable_blend_mode(BlendMode.MULTIPLY)
            kiln.draw_circles(centre, R, with_alpha(glow / glow.max() * 255, 255 * a))
            kiln.enable_blend_mode(BlendMode.ADD)
            kiln.draw_circles(centre, R, with_alpha(glow, 120 * a))
        kiln.enable_alpha_blending()
        if self.caption:
            caption(
                "Blue and White",
                "a self-painting brush, mirrored 24 times on a porcelain plate",
                "after p5.js' Kaleidoscope",
            )

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("c"):
            self.fresh_plate()
        elif key == ord("h"):
            self.caption = not self.caption

    def mouse_dragged(self, x, y, button):
        a = np.array([kiln.get_previous_mouse_x() - CX, kiln.get_previous_mouse_y() - CY])
        b = np.array([x - CX, y - CY])
        for p in (a, b):  # keep the paint on the plate
            rho = np.hypot(*p)
            if rho > R * 0.97:
                p *= R * 0.97 / rho
        speed = np.hypot(*(b - a))
        with self.paint:
            kiln.enable_alpha_blending()
            self.stroke(a, b, float(np.clip(1 - speed / 12, 0, 1)), "cobalt", 7)


if __name__ == "__main__":
    run_example(Remix(), W, H, "Blue and White")
