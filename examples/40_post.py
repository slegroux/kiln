"""Post: glowing fireflies drift in the dark, and two effects on the whole frame make them shine.

Four hundred fireflies, each an agent of one ``Firefly`` class, wander over a black night.
The sketch only draws what is there now: a small bright dot for each. The glow and the
trails are not drawn by it. They are two effect objects in one list on the window,
``kiln.window.fx``: ``kiln.Bloom`` lights a halo around everything bright, and
``kiln.Trails`` lets what moved leave a fading copy of itself, for as many frames as its
``decay`` says. The list is applied in order, and a list with nothing in it is off: the
sketch then costs what it did before.

``Bloom`` finds the bright part of the frame by luminance (green counts most, blue least),
so the fireflies are drawn in light colours; a deep blue would hardly glow.
Press the keys to switch each effect and watch the difference.

Keys    b bloom on/off   t trails on/off   space pause   h caption   esc quit

Run: uv run python examples/40_post.py [--frames N]
"""

import math

import numpy as np
from _common import run_example
from _kiln_touch import caption

import kiln
from kiln import agents

W, H = 1280, 800
N = 400
SPEED = 70.0  # the fastest a firefly flies, points per second
WANDER = 120.0  # how hard it meanders
MARGIN = 100.0  # how far from the edge it starts to turn back


class Firefly(agents.Agent):
    def step(self, dt):
        wx, wy = agents.wander(self, WANDER)
        kx, ky = agents.contain(self, ((0.0, 0.0), (W, H)), MARGIN, SPEED)
        self.vel[0] += (wx + 2 * kx) * dt
        self.vel[1] += (wy + 2 * ky) * dt
        s = math.hypot(self.vel[0], self.vel[1])
        if s > SPEED:
            self.vel[0] *= SPEED / s
            self.vel[1] *= SPEED / s
        self.pos[0] += self.vel[0] * dt
        self.pos[1] += self.vel[1] * dt


def light(hue):
    """Returns the light, pale colour of each hue (0 to 1) as (n, 3) RGB, 0-255.

    Pale (a tint of white), so its luminance is high enough for ``Bloom`` to find it.
    """
    third = np.asarray(hue)[:, None] * 6.0 + np.array([0.0, 4.0, 2.0])
    pure = np.clip(np.abs(third % 6.0 - 3.0) - 1.0, 0.0, 1.0)
    return 255.0 * (0.75 + 0.25 * pure)


class Post(kiln.App):
    def setup(self):
        kiln.window.title = "Post"
        kiln.clock.target_fps = 60
        kiln.window.background = (0, 0, 0)  # trails read best on black
        rng = self.rng = np.random.default_rng(40)  # the same seed, the same fireflies
        heading = rng.uniform(0, 2 * np.pi, N)
        self.pop = Firefly.population(
            N,
            pos=rng.uniform((0, 0), (W, H), (N, 2)),
            vel=np.column_stack([np.cos(heading), np.sin(heading)]) * SPEED / 2,
        )
        self.colours = light(rng.uniform(0, 1, N))
        self.sizes = rng.uniform(3.0, 6.5, N)
        self.bloom = kiln.Bloom(threshold=0.7, radius=12, strength=0.6)
        self.trails = kiln.Trails(decay=0.9)
        self.on = {"bloom": True, "trails": True}
        self.apply()
        self.paused = False
        self.caption = True

    def apply(self):
        """Sets the window's effects: the ones that are on, in the order they apply."""
        effects = (("trails", self.trails), ("bloom", self.bloom))
        kiln.window.fx = [fx for name, fx in effects if self.on[name]]

    def update(self):
        for dt in kiln.clock.fixed_steps(60):
            if not self.paused:
                Firefly.run(self.pop, dt, rng=self.rng)

    def draw(self):
        kiln.circles(self.pop.pos, self.sizes, self.colours)
        if self.caption:
            state = "   ".join(f"{k} {'on' if self.on[k] else 'off'}" for k in ("bloom", "trails"))
            caption(
                "Post",
                f"{N} fireflies, drawn as plain dots.  b bloom, t trails:  {state}",
                f"kiln.window.fx = {kiln.window.fx!r}",
            )

    def key_pressed(self, key):
        if key == ord("b"):
            self.on["bloom"] = not self.on["bloom"]
            self.apply()
        elif key == ord("t"):
            self.on["trails"] = not self.on["trails"]
            self.apply()
        elif key == ord(" "):
            self.paused = not self.paused
        elif key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(Post(), W, H, "Post")
