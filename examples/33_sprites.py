"""Sprites: three hundred agents flock, each wearing a figure cut from a Haeckel plate.

``kiln.cutout`` cuts the figures off a scanned plate (Ernst Haeckel, *Siphonophorae*, plate 59
of *Kunstformen der Natur*, 1899-1904, public domain; see NOTICE): each comes back as an
``Image`` with the paper transparent and its long axis along +X. Each agent wears one of them,
and ``kiln.images`` draws all the agents that wear the same figure in one call: each at its
agent's position, turned to its heading, at its own size and tinted by how crowded it is.
Which end of a figure is its head can't be known, so some swim backwards.

The figures move: ``bend="wave"`` sends a wave down the long figures from head to tail, and
``bend="pulse"`` makes the round medusae breathe, contracting toward their centres. Each
agent has its own phase, which advances with its speed, and bends as far as it is fast
(``amp``), so a swimmer at rest barely moves and a darting one thrashes. (Another example
gives agents a body clock of their own.)

Each agent follows the three rules of Craig Reynolds' boids (1987).

Keys    space pause   h caption   esc quit
Mouse   move it near the swimmers to scatter them

Run: uv run python examples/33_sprites.py [--frames N]
"""

import math
import warnings
from pathlib import Path

import numpy as np
from _common import run_example
from _kiln_touch import CLAY, caption

import kiln
from kiln import agents

W, H = 1280, 800
N = 300
PLATE = Path(__file__).resolve().parent.parent / "docs/assets/images/haeckel-siphonophorae-59.jpg"
SIGHT = 70.0  # how far a swimmer sees its neighbours, in points
SPACE = 34.0  # the personal space it keeps
SEPARATE, ALIGN, COHERE, WANDER = 3.0, 1.4, 0.3, 90.0
FEAR = 160.0  # how close the mouse must come before a swimmer flees
CRUISE = 110.0  # points per second
MAX_SPEED = 190.0
BEATS = 0.9  # cycles of the body per second at rest...
BEAT_SPEED = 0.025  # ...and more cycles a second for each point per second of speed
JELLIES = (0, 1)  # the figures, in reading order, that are round medusae: they pulse
CROWD = 10  # neighbours at which a swimmer is its brightest


class Swimmer(agents.Agent):
    crowd: float = 0.0  # how crowded the swimmer is, 0 to 1, eased

    def step(self, dt, mx, my):
        count = 0
        for _other in self.neighbours:
            count += 1
        self.crowd += (min(count / CROWD, 1.0) - self.crowd) * min(1.0, 3.0 * dt)
        ax, ay = agents.align(self, SIGHT)
        cx, cy = agents.cohere(self, SIGHT)
        sx, sy = agents.separate(self, SPACE)
        wx, wy = agents.wander(self, WANDER)
        speed = max(math.hypot(self.vel[0], self.vel[1]), 1e-9)
        ease = (CRUISE / speed - 1.0) * 0.8  # back toward cruising speed
        fx, fy = 0.0, 0.0
        if math.hypot(self.pos[0] - mx, self.pos[1] - my) < FEAR:  # nan while the mouse is away
            fx, fy = agents.flee(self, (mx, my), MAX_SPEED)
        self.vel[0] += (ALIGN * ax + COHERE * cx + SEPARATE * sx + wx + ease * self.vel[0]) * dt
        self.vel[1] += (ALIGN * ay + COHERE * cy + SEPARATE * sy + wy + ease * self.vel[1]) * dt
        self.vel[0] += 4 * fx * dt
        self.vel[1] += 4 * fy * dt
        speed = math.hypot(self.vel[0], self.vel[1])
        if speed > MAX_SPEED:
            self.vel[0] *= MAX_SPEED / speed
            self.vel[1] *= MAX_SPEED / speed
        self.pos[0] = (self.pos[0] + self.vel[0] * dt) % W  # the world wraps around
        self.pos[1] = (self.pos[1] + self.vel[1] * dt) % H


class Sprites(kiln.App):
    def setup(self):
        kiln.window.title = "Sprites"
        kiln.clock.target_fps = 60
        kiln.window.background = CLAY
        # The plate's figures, each turned along +X. Its scan edge makes cutout warn that it
        # dropped some edge noise, which is what it is for.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=r"cutout\(\): dropped a region", category=RuntimeWarning
            )
            figures = kiln.cutout(PLATE)
        # The last of the 8 is the pair of vessels sitting on a stain of the scan, a
        # paper-coloured patch, so it is left out; the count says the order is the one expected.
        assert len(figures) == 8, f"expected 8 figures on the plate, found {len(figures)}"
        self.figures = figures[:-1]
        rng = self.rng = np.random.default_rng(1987)
        heading = rng.uniform(0, 2 * np.pi, N)
        self.pop = Swimmer.population(
            N,
            pos=rng.uniform((0, 0), (W, H), (N, 2)),
            vel=np.column_stack([np.cos(heading), np.sin(heading)]) * CRUISE,
        )
        self.wears = rng.integers(0, len(self.figures), N)  # the figure each swimmer wears
        # Each swimmer's length, in proportion to its figure's size on the plate (softened, so
        # the round medusae are not dwarfed by the colony).
        extent = np.array([f.width for f in self.figures])[self.wears]
        self.width = 52 * np.sqrt(extent / 300) * rng.uniform(0.8, 1.4, N)
        self.phase = rng.uniform(0, math.tau, N)  # where in its cycle each swimmer is
        self.mouse = (math.nan, math.nan)
        self.paused = False
        self.caption = True

    def update(self):
        for dt in kiln.clock.fixed_steps(60):
            if not self.paused:
                self.pop.sense(SIGHT)
                Swimmer.run(self.pop, dt, *self.mouse, rng=self.rng)
                speed = np.hypot(*self.pop.vel.T)
                self.phase += math.tau * (BEATS + BEAT_SPEED * speed) * dt
                self.phase %= math.tau  # images() wraps it too; this keeps the numbers small

    def draw(self):
        pop = self.pop
        heading = np.arctan2(pop.vel[:, 1], pop.vel[:, 0])
        tint = 255 - pop.crowd[:, None] * np.array([0, 50, 110])  # a crowded swimmer warms
        amp = np.clip(np.hypot(*pop.vel.T) / MAX_SPEED, 0.15, 1.0)  # faster, bigger strokes
        for i, figure in enumerate(self.figures):
            mine = self.wears == i  # one call for every swimmer wearing this figure
            kiln.images(
                figure,
                pop.pos[mine],
                self.width[mine],
                heading[mine],
                tint[mine],
                bend="pulse" if i in JELLIES else "wave",
                phase=self.phase[mine],
                amp=amp[mine],
            )
        if self.caption:
            caption(
                "Sprites",
                f"{N} agents in {len(self.figures)} cut-out figures, one kiln.images call each",
                "figures cut from Haeckel, Kunstformen der Natur, 1904, public domain",
            )

    def mouse_moved(self, x, y):
        self.mouse = (x, y)

    def mouse_exited(self, x, y):
        self.mouse = (math.nan, math.nan)

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(Sprites(), W, H, "Sprites")
