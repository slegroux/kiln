"""Foragers: three thousand moths, each written as one agent, feed on a drifting coal.

A forager is a class: its field, ``energy``, is declared with a type, and ``step`` says
what one forager does, with a plain ``if`` and ``else``. A hungry one flies straight for
the coal (``agents.seek(self, ...)``, this forager's force) and fills up when it reaches
it; a fed one wanders (``agents.wander(self, ...)``), pushed a little sideways each
step by random numbers of its own, drawn from the generator passed to ``Forager.run``,
and burns its energy as it flies, until it is hungry again. Kiln keeps the
foragers as arrays (``Forager.population`` makes an ``agents.Population``) and runs every
forager's step compiled (``Forager.run``), so the class costs no more than array code.
The first run compiles the step in a few tenths of a second; the next run of the sketch
loads it from the cache.

The coal drifts on its own and follows the mouse while the mouse is in the window. A
moth glows hotter the fuller it is, and the world wraps round its edges. The steps run
at a fixed 60 a second through ``kiln.clock.fixed_steps``.

Keys    space pause   h caption   esc quit
Mouse   move it to lead the coal

Run: uv run python examples/30_foragers.py [--frames N]
"""

import math

import numpy as np
from _common import run_example
from _kiln_touch import CLAY, EMBER, caption, heat, with_alpha

import kiln
from kiln import Blend, agents

W, H = 1200, 760
N = 3000
SPEED = 140.0  # the fastest a moth flies, points per second
WANDER = 160.0  # how hard a fed moth meanders
BURN = 0.12  # energy a moth burns per second
FULL = 2.0  # its energy once it has fed; below 1 it is hungry
EAT = 24.0  # how near the coal a moth feeds, points
FADE = 40  # how much of the last frame fades each frame, 0-255


class Forager(agents.Agent):
    energy: float = FULL

    def step(self, dt, fx, fy):
        if self.energy < 1.0:  # hungry: fly straight for the coal at full speed
            if math.hypot(fx - self.pos[0], fy - self.pos[1]) < EAT:
                self.energy = FULL
            ax, ay = agents.seek(self, (fx, fy), SPEED)
        else:  # fed: a random push, sideways to the way it flies
            ax, ay = agents.wander(self, WANDER)
        self.vel[0] += ax * dt
        self.vel[1] += ay * dt
        s = math.hypot(self.vel[0], self.vel[1])
        if s > SPEED:
            self.vel[0] *= SPEED / s
            self.vel[1] *= SPEED / s
        self.pos[0] = (self.pos[0] + self.vel[0] * dt) % W  # the world wraps around
        self.pos[1] = (self.pos[1] + self.vel[1] * dt) % H
        self.energy -= BURN * dt


class Foragers(kiln.App):
    def setup(self):
        kiln.window.title = "Foragers"
        kiln.clock.target_fps = 60
        kiln.window.background = CLAY
        rng = self.rng = np.random.default_rng(25)  # the same seed, the same moths
        heading = rng.uniform(0, 2 * np.pi, N)
        self.pop = Forager.population(
            N,
            pos=rng.uniform((0, 0), (W, H), (N, 2)),
            vel=np.column_stack([np.cos(heading), np.sin(heading)]) * SPEED / 2,
            energy=rng.uniform(0.5, FULL, N),  # some start hungry
        )
        self.time = 0.0
        self.mouse = None  # where the mouse leads the coal, while it is in the window
        self.coal = (W / 2, H / 2)
        self.paused = False
        self.caption = True

    def update(self):
        for dt in kiln.clock.fixed_steps(60):
            if self.paused:
                continue
            self.time += dt
            t = self.time * 0.15
            drift = (W / 2 + W / 3 * math.sin(t * 1.3), H / 2 + H / 3 * math.sin(t * 2.1))
            self.coal = self.mouse or drift
            Forager.run(self.pop, dt, *self.coal, rng=self.rng)

    def draw(self):
        pop = self.pop
        glow = heat(0.15 + 0.7 * np.clip(pop.energy / FULL, 0, 1))
        with kiln.style():
            kiln.blend(Blend.ADD)
            kiln.fill(*EMBER, 60)
            kiln.circle(*self.coal, EAT * 2)
            kiln.fill(*EMBER)
            kiln.circle(*self.coal, EAT / 2)
            kiln.circles(pop.pos, 4.0, with_alpha(glow, FADE))
            kiln.blend(Blend.ALPHA)
            kiln.circles(pop.pos, 1.4, with_alpha(glow, 255))
        if self.caption:
            hungry = int((pop.energy < 1.0).sum())
            caption(
                "Foragers",
                f"{N:,} moths written as one agents.Agent class, {hungry:,} hungry",
                "every moth's step compiled, kept as arrays",
            )

    def mouse_moved(self, x, y):
        self.mouse = (x, y)

    def mouse_exited(self, x, y):
        self.mouse = None

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(Foragers(), W, H, "Foragers")
