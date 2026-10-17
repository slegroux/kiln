"""Currents: motes and a school drift in slow water, and their glaze drifts with them.

The water is a ``FlowField`` with a ``current``: slow eddies of noise that turn over time
and run along the walls of the tank instead of into them. Two kinds of agents live in it,
each a class whose ``step`` is written for one agent. A ``Mote`` only drifts: its step
reads the water where it is (``agents.drift(self, water)``) and moves with it, so the
motes trace the current. A ``Fish`` swims as a school (``separate``, ``align``,
``cohere``, a little ``wander``, ``contain`` to keep off the glass) and drifts as well,
and the school drags the water along behind it (``water.drag``): its wake bends the
current and turns the motes.

Each fish leaves glaze in a colour ``Field`` with three channels, which the water carries
(``paint.step(dt, flow=water)``) and fades over about ten seconds. The glaze is drawn
as light, piling up toward white where fish crowd.

Keys    space pause   h caption   esc quit

Run: uv run python examples/31_currents.py [--frames N]
"""

import math

import numpy as np
from _common import run_example
from _kiln_touch import ASH, CLAY, caption, glaze, heat, with_alpha

import kiln
from kiln import agents

W, H = 1280, 800
MOTES = 2500
FISH = 160
SIGHT = 50.0  # how far a fish sees its neighbours, in points
SPACE = 22.0  # the personal space a fish keeps
SEPARATE, ALIGN, COHERE, WANDER = 3.0, 1.0, 0.08, 60.0  # how hard each rule steers
CRUISE = 90.0  # the speed fish settle at, points per second
MAX_SPEED = 140.0
MARGIN = 120.0  # how far from the glass a fish starts to turn back
HOME = 0.15  # how hard the school is drawn back toward the middle of the tank
WATER = dict(speed=14.0, cap=40.0, wall=240.0)  # a livelier current than the default
GLAZE_LIFE = 10.0  # seconds for the glaze to fade to a third
GLAZE = 1.4  # how much glaze a fish leaves per second


class Mote(agents.Agent):
    def step(self, dt, water):
        dx, dy = agents.drift(self, water)  # the water where the mote is
        self.pos[0] = min(max(self.pos[0] + dx * dt, 0.0), W)
        self.pos[1] = min(max(self.pos[1] + dy * dt, 0.0), H)


class Fish(agents.Agent):
    def step(self, dt, water):
        sx, sy = agents.separate(self, SPACE)
        ax, ay = agents.align(self, SIGHT)
        cx, cy = agents.cohere(self, SIGHT)
        wx, wy = agents.wander(self, WANDER)
        kx, ky = agents.contain(self, ((0.0, 0.0), (W, H)), MARGIN, CRUISE)
        hx, hy = agents.seek(self, (W / 2, H / 2), CRUISE)
        self.vel[0] += (SEPARATE * sx + ALIGN * ax + COHERE * cx + wx + 2 * kx + HOME * hx) * dt
        self.vel[1] += (SEPARATE * sy + ALIGN * ay + COHERE * cy + wy + 2 * ky + HOME * hy) * dt
        speed = math.sqrt(self.vel[0] * self.vel[0] + self.vel[1] * self.vel[1])
        settle = 1.0 + 0.5 * dt * (CRUISE - speed) / max(speed, 1.0)  # ease to cruising
        if speed * settle > MAX_SPEED:
            settle = MAX_SPEED / speed
        self.vel[0] *= settle
        self.vel[1] *= settle
        dx, dy = agents.drift(self, water)  # and the water carries it
        self.pos[0] += (self.vel[0] + dx) * dt
        self.pos[1] += (self.vel[1] + dy) * dt


class Currents(kiln.App):
    def setup(self):
        kiln.window.title = "Currents"
        kiln.clock.target_fps = 60
        self.rng = rng = np.random.default_rng(31)
        self.water = agents.FlowField((40, 25), (W, H), edge="closed")
        self.water.current(**WATER)
        self.paint = agents.Field(
            (160, 100), (W, H), channels=3, decay=1 / GLAZE_LIFE, edge="closed"
        )
        self.motes = Mote.population(MOTES, pos=rng.uniform((0, 0), (W, H), (MOTES, 2)))
        heading = rng.uniform(0, 2 * np.pi, FISH)
        self.fish = Fish.population(
            FISH,
            pos=rng.normal((W / 2, H / 2), 80.0, (FISH, 2)),
            vel=CRUISE * np.column_stack([np.cos(heading), np.sin(heading)]),
        )
        # Each fish's glaze: copper red, gold or turquoise, as light (0-1 per channel).
        names = rng.choice(["copper_red", "gold", "turquoise"], FISH)
        self.colours = np.array([glaze(name, 0.4)[0] for name in names]) / 255.0
        self.paused = False
        self.caption = True

    def update(self):
        for dt in kiln.clock.fixed_steps(60):
            if self.paused:
                continue
            fish, water = self.fish, self.water
            fish.sense(SIGHT)
            Fish.run(fish, dt, water, rng=self.rng)
            water.drag(fish.pos, fish.vel, dt)  # the school drags the water along
            water.step(dt)  # the current moves on; the wakes spread and fade
            Mote.run(self.motes, dt, water)
            self.paint.deposit(fish.pos, self.colours * (GLAZE * dt))
            self.paint.step(dt, flow=water)  # the glaze rides the water, and fades

    def draw(self):
        kiln.background(*CLAY)
        self.paint.draw()  # drawn as light, added to the ground
        kiln.circles(self.motes.pos, 1.2, with_alpha(np.tile(ASH, (MOTES, 1)), 90))
        fish = self.fish
        heading = fish.vel / np.maximum(np.linalg.norm(fish.vel, axis=1), 1e-9)[:, None]
        with kiln.style():
            kiln.stroke(width=2.5)
            kiln.lines(
                fish.pos - heading * 9.0, fish.pos, with_alpha(heat(np.full(FISH, 0.85)), 230)
            )
        if self.caption:
            caption("Currents", "motes and a school drift in slow water", "kiln.agents")

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(Currents(), W, H, "Currents")
