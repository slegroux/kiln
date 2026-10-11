"""Throwing: a bowl rises on the potter's wheel, seen from above, under your fingertip.

Reworks openFrameworks' polylineBlobsExample (MIT):
https://github.com/openframeworks/openFrameworks/tree/master/examples/graphics/polylineBlobsExample
Copyright (c) 2025 - openFrameworks Community; see NOTICE in this directory.

The original finds blobs in a camera image, turns their outlines into closed
polylines, smooths and resamples them, draws each with its normals and finds the
point of every polyline closest to the mouse. Here the closed polylines are the
throwing ridges of a bowl: 72 noisy rings of wet clay turning at wheel speed, shaded
by the slope of the wall, with a cobalt band and an iron rim. The mouse is a
fingertip: it dents the rings it passes over, finds the closest point of each ring
(an ember bead marks each) and shows the nearest ring's normals as the
edge of a rib. Pressing pulls the wall up: the rings under the finger gather, rise
and lean outward, the clay centres itself, and slip flies off the wall as droplets
glowing on the heat ramp, which land on the splash pan.

Mouse   move to touch the clay, press and hold to pull the wall up
Keys    up / down wheel speed   r re-wedge the clay
        space pause   h caption   esc quit

Run: uv run python examples/remix_throwing.py [--frames N]
"""

import math

import numpy as np
from _common import run_example
from _kiln_touch import ASH, CLAY, EMBER, caption, fade, glaze, heat, with_alpha

import kiln
from kiln import Key, PrimitiveMode

W, H = 1280, 800
RINGS = 72  # throwing ridges, centre to rim
POINTS = 256  # points per ring
LIGHT = np.array((-0.55, -0.83))  # where the light comes from, on screen
MAX_DROPS = 2400  # slip droplets in flight
MAX_SPATTER = 5000  # slip dried on the splash pan

# Wet stoneware, from shadow to the light catching a ridge; the band and the rim.
CLAY_DARK = glaze("tenmoku", 0.64)[0]
CLAY_LIGHT = glaze("shino", 0.78)[0]
SLIP = glaze("shino", 0.55)[0]


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    """Hermite step from 0 at ``e0`` to 1 at ``e1``, elementwise."""
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


class Remix(kiln.App):
    def setup(self):
        kiln.set_window_title("Throwing")
        kiln.set_frame_rate(60)
        kiln.set_background_auto(False)
        kiln.background(*CLAY)
        self.w, self.h = kiln.get_width(), kiln.get_height()
        self.k = min(self.w, self.h) / 800  # one size for the window and the test's half size
        self.cx, self.cy = self.w / 2, self.h / 2
        self.rim = 270 * self.k
        self.paused = False
        self.caption = True
        self.t = 0.0
        self.spin = 0.0
        self.omega = -2.2  # radians per second; negative turns anticlockwise on screen
        self.rng = np.random.default_rng(1590)

        self.theta = np.linspace(0, math.tau, POINTS, endpoint=False)
        self.cos, self.sin = np.cos(self.theta), np.sin(self.theta)
        self.base = self.rim * np.linspace(0.05, 1.0, RINGS) ** 0.85
        # The clay's own irregularity, fixed to the clay: noise around each ring, sampled
        # on a circle so it closes, rougher toward the rim where the wall is thin.
        ring = np.arange(RINGS)[:, None]
        rough = kiln.signed_noise(self.cos * 1.6, self.sin * 1.6, ring * 0.09)
        rough += 0.45 * kiln.signed_noise(self.cos * 5.0 + 9, self.sin * 5.0, ring * 0.21)
        self.rough = rough * (0.7 + 2.6 * (ring / RINGS) ** 2) * self.k
        self.ridge = np.sin(np.arange(RINGS) * 2.3)  # every ring a little ridge
        # Where the glazes go, by ring: a cobalt band and a hairline, and iron on the rim.
        b = self.base / self.rim
        self.band = smoothstep(0.78, 0.8, b) - smoothstep(0.86, 0.88, b)
        self.band += smoothstep(0.905, 0.915, b) - smoothstep(0.925, 0.935, b)
        self.iron = smoothstep(0.965, 0.99, b)
        self.ramps = {name: glaze(name, np.linspace(0, 1, 256)) for name in ("cobalt", "tenmoku")}
        self.wedge()

        a, b = np.meshgrid(np.arange(RINGS - 1), np.arange(POINTS), indexing="ij")
        p0 = a * POINTS + b
        p1 = a * POINTS + (b + 1) % POINTS
        quads = np.stack([p0, p1, p1 + POINTS, p0, p1 + POINTS, p0 + POINTS], -1)
        n = RINGS * POINTS
        # The bowl's triangles never change, only where its points are and their colour:
        # a Vbo keeps the indices on the GPU and takes the new data each frame.
        self.bowl = kiln.Vbo(
            vertices=np.zeros((n, 2)),
            colors=np.zeros((n, 4)),
            indices=quads.ravel(),
            mode=PrimitiveMode.TRIANGLES,
        )

        self.drops = np.zeros((0, 5))  # x, y, vx, vy, where it lands (distance from the centre)
        self.spatter = np.zeros((0, 3))  # x, y, size
        # A few old spatters from earlier pots already on the pan.
        a = self.rng.uniform(0, math.tau, 900)
        r = self.rng.uniform(self.rim * 1.24, self.rim * 1.36, 900)
        self.spatter = np.column_stack(
            [self.cx + r * np.cos(a), self.cy + r * np.sin(a), self.rng.uniform(0.6, 2.2, 900)]
        )

    def wedge(self):
        """Starts a fresh bowl: a low wall, a little off centre."""
        b = self.base / self.rim
        self.height = 0.95 * smoothstep(0.28, 0.97, b) ** 1.4
        self.height -= 0.22 * smoothstep(0.955, 1.0, b)  # the lip rolls over, outside
        self.pull = np.zeros(RINGS)  # how far each ring has been drawn in or out
        self.off = 7.0 * self.k  # off-centre wobble, in points

    def finger(self):
        """The mouse in polar coordinates around the wheel, or None off the window."""
        x, y = self.mouse_x, self.mouse_y
        if not (0 <= x < self.w and 0 <= y < self.h):
            return None
        return math.hypot(x - self.cx, y - self.cy), math.atan2(y - self.cy, x - self.cx)

    def update(self):
        if self.paused:
            return
        dt = 1 / 60
        self.t += dt
        self.spin += self.omega * dt
        touch = self.finger()
        pressing = kiln.get_mouse_pressed() and touch is not None and touch[0] < self.rim * 1.05
        if pressing:
            rf = touch[0]
            near = np.exp(-(((self.base + self.pull - rf) / (34 * self.k)) ** 2))
            self.height = np.minimum(self.height + near * 0.9 * dt, 2.0)
            self.pull += (rf - self.base - self.pull) * near * 0.9 * dt
            self.off *= 0.985  # the clay centres under the hand
            self.emit(touch)
        self.fly(dt)

    def emit(self, touch):
        """Slip flung off the wall at the fingertip, along the wheel's turn."""
        rf, af = touch
        n = 10
        a = af + self.rng.normal(0, 0.05, n)
        r = rf + self.rng.normal(0, 4, n)
        tangent = np.sign(self.omega) * np.column_stack([-np.sin(a), np.cos(a)])
        radial = np.column_stack([np.cos(a), np.sin(a)])
        speed = abs(self.omega) * r * self.rng.uniform(0.8, 1.25, n)
        v = tangent * speed[:, None] + radial * self.rng.uniform(160, 420, n)[:, None] * self.k
        xy = np.column_stack([self.cx + r * np.cos(a), self.cy + r * np.sin(a)])
        lands = self.rim * self.rng.uniform(1.23, 1.4, n)
        self.drops = np.vstack([self.drops, np.column_stack([xy, v, lands])])[-MAX_DROPS:]

    def fly(self, dt):
        """Moves the droplets; those reaching the splash pan stick there."""
        if not len(self.drops):
            return
        d = self.drops
        d[:, :2] += d[:, 2:4] * dt
        d[:, 2:4] *= 1 - 0.25 * dt
        r = np.hypot(d[:, 0] - self.cx, d[:, 1] - self.cy)
        landed = r > d[:, 4]
        if landed.any():
            size = 0.6 + 0.004 * np.hypot(d[landed, 2], d[landed, 3]) / self.k
            spots = np.column_stack([d[landed, :2], np.minimum(size, 3.2) * self.k])
            self.spatter = np.vstack([self.spatter, spots])[-MAX_SPATTER:]
        self.drops = d[~landed]

    def rings(self, touch):
        """Every ring's points on screen, (RINGS, POINTS, 2), and their light, (RINGS, POINTS)."""
        # The clay's noise turns with the wheel: read it at the clay's own angle.
        shift = (-self.spin / math.tau * POINTS) % POINTS
        i0 = int(shift)
        f = shift - i0
        rough = (1 - f) * np.roll(self.rough, i0, axis=1) + f * np.roll(self.rough, i0 + 1, axis=1)
        clay_angle = self.theta[None, :] - self.spin
        r = self.base[:, None] + self.pull[:, None] + rough
        r += self.off * np.cos(clay_angle - 0.7) * (self.base[:, None] / self.rim)

        if touch is not None:  # the fingertip dents the rings it is over, with a wake behind
            rf, af = touch
            gap = (self.theta - af + math.pi) % math.tau - math.pi
            behind = gap * np.sign(self.omega)
            along = np.where(behind > 0, np.exp(-behind / 0.5), np.exp(-((behind / 0.12) ** 2)))
            across = np.exp(-(((r - rf) / (18 * self.k)) ** 2))
            depth = (11 if kiln.get_mouse_pressed() else 4) * self.k
            r -= depth * across * along[None, :]

        # A taller wall sits closer to the eye, so from above it leans outward.
        r *= 1 + 0.16 * self.height[:, None]
        xy = np.stack([self.cx + r * self.cos, self.cy + r * self.sin], -1)

        # Light: the wall's slope against the light, and each ridge's own little slope.
        slope = np.gradient(self.height, self.base / self.rim)
        toward = self.cos * LIGHT[0] + self.sin * LIGHT[1]
        light = 0.5 - 0.5 * np.tanh(1.3 * slope)[:, None] * toward[None, :]
        light += 0.09 * self.ridge[:, None] * toward[None, :]
        return xy, np.clip(light, 0, 1)

    def colors(self, light):
        """Wet clay by its light, with the cobalt band and the iron rim glazed on."""
        body = CLAY_DARK + (CLAY_LIGHT - CLAY_DARK) * light[..., None]
        body += 120 * light[..., None] ** 7  # the sheen of wet slip
        for name, cover, thick in (("cobalt", self.band, 0.95), ("tenmoku", self.iron, 0.7)):
            rows = cover > 0  # only the rings this glaze covers
            lut = self.ramps[name]
            t = np.clip(thick - (thick - 0.2) * light[rows], 0, 1)
            w = cover[rows, None, None]
            body[rows] = body[rows] * (1 - w) + lut[(t * 255).astype(int)] * w
        return np.clip(body, 0, 255)

    def draw(self):
        k = self.k
        touch = self.finger()
        fade(self.w, self.h, 90)  # what turned last frame lingers a moment
        kiln.enable_alpha_blending()
        kiln.fill()

        # The splash pan and the wheel head.
        kiln.set_color(14, 9, 8)
        kiln.draw_circle(self.cx, self.cy, self.rim * 1.42)
        kiln.set_color(52, 46, 44, 255)
        kiln.draw_circle(self.cx, self.cy, self.rim * 1.20)
        kiln.no_fill()
        kiln.set_line_width(1)
        radii = self.rim * np.linspace(0.3, 1.18, 12)
        kiln.draw_circles(np.tile((self.cx, self.cy), (12, 1)), radii, (*ASH, 14))
        kiln.fill()
        kiln.draw_circles(self.spatter[:, :2], self.spatter[:, 2], (*SLIP, 150))

        # The wheel head's rim marks glow with its speed.
        marks = 48
        a = np.linspace(0, math.tau, marks, endpoint=False) + self.spin
        u = np.column_stack([np.cos(a), np.sin(a)])
        centre = np.array([self.cx, self.cy])
        glow = heat(np.full(marks, 0.16 + 0.12 * abs(self.omega)))
        kiln.set_line_width(1.4)
        kiln.draw_lines(
            centre + u * self.rim * 1.155, centre + u * self.rim * 1.185, with_alpha(glow, 150)
        )

        # The bowl: a floor disc, then the rings as one mesh, then the fine throwing lines.
        xy, light = self.rings(touch)
        rgb = self.colors(light)
        kiln.set_color(*(CLAY_DARK + (CLAY_LIGHT - CLAY_DARK) * 0.46))
        kiln.draw_circle(self.cx, self.cy, self.base[0] * 1.2)
        kiln.set_color(255, 255, 255, 225)  # a little of the last turn shows through
        self.bowl.set_vertex_data(xy.reshape(-1, 2).astype(np.float32))
        self.bowl.set_color_data(rgb.reshape(-1, 3))
        self.bowl.draw()

        p1 = xy.reshape(-1, 2)
        p2 = np.roll(xy, -1, axis=1).reshape(-1, 2)
        groove = rgb.reshape(-1, 3) * 0.55
        kiln.set_line_width(0.7)
        kiln.draw_lines(p1, p2, with_alpha(groove, 70))
        lit = light.reshape(-1) > 0.72
        kiln.set_line_width(0.5)
        kiln.draw_lines(p1[lit], p2[lit], (*ASH, 60))

        if touch is not None:
            self.draw_touch(xy, touch)

        # Slip in flight, hot with its speed.
        if len(self.drops):
            d = self.drops
            speed = np.hypot(d[:, 2], d[:, 3])
            kiln.set_line_width(1.8)
            kiln.draw_lines(
                d[:, :2],
                d[:, :2] - d[:, 2:4] * 0.03,
                with_alpha(heat(0.25 + speed / (650 * k)), 230),
            )

        if self.caption:
            caption(
                "Throwing",
                "72 noisy closed polylines turning at wheel speed; press to pull the wall",
                "after openFrameworks' polylineBlobsExample",
            )

    def draw_touch(self, xy, touch):
        """The fingertip: a bead on each nearby ring's closest point, a rib along the nearest."""
        mouse = np.array([self.mouse_x, self.mouse_y])
        d = np.linalg.norm(xy - mouse, axis=2)
        j = d.argmin(axis=1)
        closest = xy[np.arange(RINGS), j]
        dist = d[np.arange(RINGS), j]
        reach = dist < 70 * self.k
        if reach.any():
            alpha = 230 * (1 - dist[reach] / (70 * self.k))
            ember = np.tile(EMBER, (reach.sum(), 1))
            kiln.draw_circles(closest[reach], 1.5 * self.k, with_alpha(ember, alpha))

        # The nearest ring's normals, a short stretch either side of the finger: the rib.
        i = int(dist.argmin())
        span = (j[i] + np.arange(-14, 15)) % POINTS
        p = xy[i, span]
        tangent = xy[i, (span + 1) % POINTS] - xy[i, (span - 1) % POINTS]
        normal = np.column_stack([tangent[:, 1], -tangent[:, 0]])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-9
        kiln.set_line_width(0.8)
        kiln.draw_lines(p - normal * 7 * self.k, p + normal * 7 * self.k, (*ASH, 120))

        pressing = kiln.get_mouse_pressed()
        kiln.no_fill()
        kiln.set_line_width(1.2)
        kiln.set_color(*ASH, 200 if pressing else 110)
        kiln.draw_circle(*mouse, (9 if pressing else 13) * self.k)
        kiln.fill()

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("h"):
            self.caption = not self.caption
        elif key == ord("r"):
            self.wedge()
        elif key == Key.UP:
            self.omega = max(self.omega - 0.4, -6.0)
        elif key == Key.DOWN:
            self.omega = min(self.omega + 0.4, -0.4)


if __name__ == "__main__":
    run_example(Remix(), W, H, "Throwing")
