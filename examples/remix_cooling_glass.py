"""Cooling Glass: the Game of Life poured as molten glass, every death a slow cooling.

Inspired by p5.js' Game of Life example, for the idea only:
https://p5js.org/examples/Math-And-Physics-Game-Of-Life/
The example is licensed CC BY-NC-SA 4.0; no code or text from it is used here.
See NOTICE in this directory.

The original steps Conway's rules on a wrapping grid of square cells, black for
alive and white for dead, and a click reseeds the board. Here the rules run
unchanged on a grid of 320 x 200 cells, counted with numpy, but the board is a
slab of glass. A cell is born white-hot, and one that stays alive settles to a
steady yellow glow. A cell that dies keeps its temperature and cools, fast while
it is white-hot (it radiates, as the fourth power of its heat) and slowly in the
reds, so it walks down the pyrometric ramp, yellow, orange, cherry, dull red,
until it sets into dark glass. Gliders drag glowing comet tails and every pattern
leaves its history cooling behind it, like slag. The set glass fades only over
half a minute, so the board keeps a skin of teal and cobalt glass with a glossy
bevel at its edges, under a bloom of heat. Every second and a half or so a new
gather of molten glass drops onto the slab and breaks up into life.

Mouse   move to play a torch over the slab (it reheats the glass, but brings
        nothing to life); drag to paint live cells; click to drop a gather
Keys    space pause   c clear the slab   h caption   esc quit

Run: uv run python examples/remix_cooling_glass.py [--frames N]
"""

import numpy as np
from _common import run_example
from _kiln_touch import CLAY, caption, glaze, heat

import kiln
from kiln import BlendMode

W, H = 1280, 800
GW, GH = 320, 200  # the board, in cells: each is 4 x 4 points
CELL = W // GW
STEP_EVERY = 3  # frames per generation: 20 generations a second at 60 fps
RADIATE = 1.6  # how fast white-hot glass radiates its heat away (the T^4 term)
COOLING = 0.45  # how fast it loses the rest, per second (the linear term)
STEADY = 0.78  # the glow of a cell that has stayed alive
GLASS_FADE = 0.03  # per second: how fast the cooled glass itself fades
GATHER_EVERY = 1.6  # seconds between gathers dropped onto the slab
PREWARM = 540  # frames run before the first one is shown
MOUSE_IN_STILL = False  # the stills' scripted loop would torch a figure of eight into the slab
# The heat ramp as lookup tables, 0-1 RGB: what a cell gives off at each temperature,
# and what the bloom adds.
_T = np.linspace(0, 1, 256)
EMIT = (heat(_T) * np.clip(_T * 4 - 0.2, 0, 1)[:, None] / 255).astype(np.float32)
BLOOM = (heat(_T) * np.clip(_T * 2.5, 0, 1)[:, None] / 255).astype(np.float32)
OFFSETS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]


def live_neighbours(alive: np.ndarray) -> np.ndarray:
    """Counts each cell's eight neighbours on a board that wraps at its edges."""
    count = np.zeros(alive.shape, np.uint8)
    for dy, dx in OFFSETS:
        count += np.roll(alive, (dy, dx), axis=(0, 1))
    return count


def life(alive: np.ndarray) -> np.ndarray:
    """One generation of Conway's rules: birth on three, survival on two or three."""
    n = live_neighbours(alive)
    return ((n == 3) | ((n == 2) & (alive == 1))).astype(np.uint8)


def blur(a: np.ndarray) -> np.ndarray:
    """A cheap 3 x 3 box blur on the wrapping board."""
    out = a * 0.25
    for dy, dx in OFFSETS:
        out = out + np.roll(a, (dy, dx), axis=(0, 1)) * (0.75 / 8)
    return out


class Remix(kiln.App):
    def setup(self):
        kiln.set_window_title("Cooling Glass")
        kiln.set_frame_rate(60)
        self.rng = np.random.default_rng(1291)  # Venice moves its glassmakers to Murano
        self.paused = False
        self.caption = True
        self.frame = 0
        self.t = 0.0
        self.next_gather = 0.0
        self.torch = None
        self.torch_dist2 = None
        self.yy, self.xx = np.mgrid[0:GH, 0:GW]
        # The glass's cold colours drift across the slab, teal to cobalt, darker where thick.
        tint = kiln.noise(self.xx * 0.02, self.yy * 0.03)[..., None]
        thin = glaze("turquoise", 0.72)[0] * (1 - tint) + glaze("cobalt", 0.55)[0] * tint
        self.thin = thin.astype(np.float32)
        self.thick = (glaze("cobalt", 0.95)[0] * 0.7).astype(np.float32)
        self.ground = np.array(CLAY, np.float32)
        self.body = None
        self.clear()
        self.pour()
        for _ in range(PREWARM):  # let the first pour settle into slag before showing it
            self.step(1 / 60)
        self.image = kiln.Image.from_pixels(self.colours())
        self.image.get_texture().set_texture_min_mag_filter(kiln.TextureFilter.NEAREST)
        self.bloom = kiln.Image.from_pixels(self.glow())
        # Darkens the edges, most behind the caption, so the eye stays in the slab.
        v = np.hypot((self.xx - GW / 2) / (GW * 0.62), (self.yy - GH / 2) / (GH * 0.62))
        corner = np.exp(-(((self.xx - 40) / 70) ** 2) - (((self.yy - GH) / 18) ** 2))
        shade = np.clip(np.clip(v - 0.55, 0, 1) * 1.1 + corner * 0.75, 0, 0.9)
        rgba = np.zeros((GH, GW, 4), np.float32)
        rgba[..., :3] = np.array(CLAY) / 255
        rgba[..., 3] = shade
        self.vignette = kiln.Image.from_pixels(rgba)

    def clear(self):
        self.alive = np.zeros((GH, GW), np.uint8)
        self.temp = np.zeros((GH, GW), np.float32)  # 1 white heat, 0 cold
        self.glass = np.zeros((GH, GW), np.float32)  # where glass has set, 0-1

    def pour(self):
        """Pours a broad tongue of glass across the slab.

        Cells come alive by chance, as in the original's reset, but only where the
        pour reaches.
        """
        reach = kiln.noise(self.xx * 0.012 + self.rng.uniform(0, 50), self.yy * 0.02)
        chance = np.clip((reach - 0.45) * 3, 0, 1) * 0.35
        self.alive = (self.rng.random((GH, GW)) < chance).astype(np.uint8)
        self.temp[self.alive == 1] = 1.0

    def disc(self, cx: float, cy: float, r: float) -> np.ndarray:
        """The cells within ``r`` cells of (cx, cy), wrapping, as a mask."""
        dx = (self.xx - cx + GW / 2) % GW - GW / 2
        dy = (self.yy - cy + GH / 2) % GH - GH / 2
        return dx * dx + dy * dy <= r * r

    def gather(self, cx=None, cy=None, r=None):
        """Drops a gather of molten glass: a disc of random live cells."""
        cx = self.rng.uniform(0, GW) if cx is None else cx
        cy = self.rng.uniform(0, GH) if cy is None else cy
        r = self.rng.uniform(9, 20) if r is None else r
        mask = self.disc(cx, cy, r)
        born = mask & (self.rng.random((GH, GW)) < 0.42)
        self.alive[born] = 1
        self.temp[mask] = 1.0  # the gather lands white-hot

    def step(self, dt: float):
        """Cools the slab for ``dt`` seconds, running a generation every STEP_EVERY frames."""
        if self.frame % STEP_EVERY == 0:
            was = self.alive
            self.alive = life(was)
            self.temp[(self.alive == 1) & (was == 0)] = 1.0  # born white-hot
        self.frame += 1
        # Glass sheds heat by radiation (T^4) at white heat, then lingers in the reds.
        t = self.temp
        t -= np.float32(dt) * (RADIATE * t**4 + COOLING * t)
        np.clip(t, 0, 1, out=t)
        # A cell that stays alive settles from white heat to a steady yellow glow.
        np.maximum(t, self.alive * np.float32(STEADY), out=t)
        if self.torch is not None:
            reach = np.clip(1 - self.torch_dist2 / 80.0, 0, 1) * 0.6 * np.sqrt(self.glass)
            np.maximum(self.temp, reach.astype(np.float32), out=self.temp)
        self.glass *= np.float32(np.exp(-GLASS_FADE * dt))
        np.maximum(self.glass, self.temp, out=self.glass)

    def cool_glass(self) -> np.ndarray:
        """The set glass, 0-1 RGB: its colour by thickness and a glossy bevel."""
        g = np.clip(blur(self.glass), 0, 1)
        thick = np.clip(g * 1.3, 0, 1)[..., None]
        cold = self.thin + (self.thick - self.thin) * thick
        body = self.ground + (cold - self.ground) * (0.85 * np.sqrt(g))[..., None]
        # A bevel lit from the top left: the glass's thickness as height.
        gy, gx = np.gradient(g)
        shine = np.clip(-(gx + gy) * 2.2, 0, 1) ** 1.5 * 150
        body += shine[..., None] * np.array((0.85, 0.95, 1.0), np.float32)
        return np.clip(body / 255, 0, 1).astype(np.float32)

    def colours(self) -> np.ndarray:
        """The slab: the set glass, outshone wherever it is still hot."""
        if self.body is None or self.frame % STEP_EVERY == 0:  # glass sets slowly
            self.body = self.cool_glass()
        glow = EMIT[(self.temp * 255).astype(np.uint8)]
        return np.maximum(self.body, glow)

    def glow(self) -> np.ndarray:
        """The heat's bloom, at a quarter of the board's resolution."""
        t = self.temp.reshape(GH // 4, 4, GW // 4, 4).mean(axis=(1, 3))
        return BLOOM[(t * 255).astype(np.uint8)]

    def update(self):
        dt = min(kiln.get_last_frame_time(), 1 / 20)
        if self.paused:
            return
        self.t += dt
        x, y = self.mouse_x / CELL, self.mouse_y / CELL
        if 0 <= x < GW and 0 <= y < GH:
            self.torch = (x, y)
            self.torch_dist2 = (self.xx - x) ** 2 + (self.yy - y) ** 2
        else:
            self.torch = None
        if self.t >= self.next_gather:
            self.gather()
            self.next_gather = self.t + GATHER_EVERY * self.rng.uniform(0.6, 1.4)
        self.step(dt)
        self.image.set_from_pixels(self.colours())
        self.bloom.set_from_pixels(self.glow())

    def draw(self):
        kiln.background(*CLAY)
        kiln.set_color(255)
        self.image.draw(0, 0, W, H)
        kiln.enable_blend_mode(BlendMode.ADD)
        kiln.set_color(110)
        self.bloom.draw(0, 0, W, H)
        kiln.enable_alpha_blending()
        kiln.set_color(255)
        self.vignette.draw(0, 0, W, H)
        if self.caption:
            caption(
                "Cooling Glass",
                f"Conway's Life on {GW} x {GH} cells; the dead keep their heat and cool to glass",
                "after p5.js' Game of Life",
            )

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("c"):
            self.clear()
        elif key == ord("h"):
            self.caption = not self.caption

    def mouse_pressed(self, x, y, button):
        self.gather(x / CELL, y / CELL, 14)

    def mouse_dragged(self, x, y, button):
        mask = self.disc(x / CELL, y / CELL, 3) & (self.rng.random((GH, GW)) < 0.5)
        self.alive[mask] = 1
        self.temp[mask] = 1.0


if __name__ == "__main__":
    run_example(Remix(), W, H, "Cooling Glass")
