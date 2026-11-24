"""Termites: a few wanderers wall the ground, and a crowd has to find its way round the walls.

Resnick, in *Turtles, Termites, and Traffic Jams* (MIT Press, 1994), showed how little a
colony needs to build: no plan, no leader, only agents that change the ground they walk and
walk where the ground lets them. That is stigmergy, and this is its smallest form. Each of
131 termites wanders and, as it goes, closes the ground under it a little: the ground is a
field of permeability, 1 open and 0 solid (``Field.take``). The ground opens again by itself,
slowly (``regrowth``), so a wall stands for a while and then dissolves, and the termites
build somewhere else.

A second crowd, a few thousand walkers, streams across the world toward the right. They
obey the walls (``agents.blocked``): a walker that meets one slides along it, and stops
only in a corner. They route round what the termites build, and what they build is never
planned. The termites themselves ignore the walls, or they would wall themselves in.

Each termite listens to a spike train of its own, bursts of spikes drawn from a seeded
random generator (``agents.heard``): it quickens, flashes and takes more ground when its
train fires, as if a culture of neurons were nudging it. Walls are drawn dark over the
ground, termites bright.

Each crowd is a class, and its ``step`` says what one of them does: a termite meanders,
quickens by the level of its train, moves and takes ground (``walls.take``); a walker
meanders and is pushed to the right, slides along the walls (``agents.blocked``) and, when
a corner stops it, turns to a heading of its own choosing (``self.random()``). Kiln compiles
each and runs it for every agent on all cores. The ground is the termites' to take, so the
walkers, which run after them, find the walls as they have just left them; the spike trains'
levels (``heard``) and the ground's regrowth (``walls.step``) stay calls on the world.

Keys    space pause   r start again   h caption   esc quit

Run: uv run python examples/44_termites.py [--frames N] [--still PATH]
"""

import math

import numpy as np
from _common import run_example, spike_trains
from _kiln_touch import ASH, caption, heat, with_alpha

import kiln
from kiln import Blend, agents

W, H = 1280, 720
GRID = (256, 144)  # the ground's cells: 5 points each
GROUND = (86, 62, 48)  # open ground
DT = 1 / 40  # one step a frame, in seconds
TERMITES = 131
WALKERS = 4000
TERMITE_SPEED = 25.0  # points per second
WALKER_SPEED = 60.0
WANDER = 40.0  # the sideways push of a termite's meandering, points per second squared
WALKER_WANDER = 25.0
WALKER_PUSH = 30.0  # the walkers' steady push to the right, points per second squared
TAKE = 0.25  # the permeability a termite closes in the cell it stands in, each step
REGROWTH = 0.1  # how fast the ground opens again, per second: a wall lasts about seven seconds
BOOST = 2.5  # how much faster a termite goes at the peak of a spike
HOLD = 0.35  # seconds a spike takes to fall to 1/e
SPIKE_SECONDS = 3600.0  # the length of the spike trains


class Termite(agents.Agent):
    """One termite: it meanders, quickens when its spike train fires, and closes the ground."""

    def step(self, dt, levels, walls):
        gain = 1.0 + BOOST * levels[self.id]  # its train's level, 0 to 1
        wx, wy = agents.wander(self, WANDER)
        self.vel[0] += wx * dt
        self.vel[1] += wy * dt
        speed = math.hypot(self.vel[0], self.vel[1])
        if speed > 0.0:  # a push only turns it
            self.vel[0] *= TERMITE_SPEED / speed
            self.vel[1] *= TERMITE_SPEED / speed
        self.pos += self.vel * (dt * gain)
        self.pos[0] %= W  # the world wraps round its edges
        self.pos[1] %= H
        walls.take(self.pos, TAKE * gain)  # a firing termite takes more ground


class Walker(agents.Agent):
    """One walker: it streams to the right, meandering, and slides along the walls."""

    moved: float = WALKER_SPEED  # how fast it moved last step: 0 when a corner stopped it

    def step(self, dt, walls):
        wx, wy = agents.wander(self, WALKER_WANDER)
        self.vel[0] += (wx + WALKER_PUSH) * dt
        self.vel[1] += wy * dt
        speed = math.hypot(self.vel[0], self.vel[1])
        if speed > 0.0:
            self.vel[0] *= WALKER_SPEED / speed
            self.vel[1] *= WALKER_SPEED / speed
        vx, vy = agents.blocked(self, walls, dt)
        self.moved = math.hypot(vx, vy)
        if vx == 0.0 and vy == 0.0:  # stopped in a corner: it turns at random
            around = 2.0 * math.pi * self.random()
            self.vel[0] = math.cos(around)
            self.vel[1] = math.sin(around)
        else:  # it takes the heading it slid to
            self.vel[0] = vx
            self.vel[1] = vy
        self.pos[0] += vx * dt
        self.pos[1] += vy * dt
        self.pos[0] %= W
        self.pos[1] %= H


def scatter(rng: np.random.Generator, kind: type, n: int, speed: float) -> agents.Population:
    """``n`` agents of ``kind`` spread over the world, each heading a random way at ``speed``."""
    around = rng.uniform(0, 2 * np.pi, n)
    return kind.population(
        n,
        pos=rng.uniform((0, 0), (W, H), (n, 2)),
        vel=speed * np.column_stack([np.cos(around), np.sin(around)]),
    )


class Termites(kiln.App):
    def setup(self):
        kiln.window.title = "Termites"
        kiln.clock.target_fps = 40
        kiln.window.background = GROUND
        self.rng = np.random.default_rng(131)  # the same seed, the same colony
        self.reset()
        self.paused = False
        self.caption = True

    def reset(self) -> None:
        self.termites = scatter(self.rng, Termite, TERMITES, TERMITE_SPEED)
        self.walkers = scatter(self.rng, Walker, WALKERS, WALKER_SPEED)
        self.walls = agents.Field(GRID, (W, H), regrowth=REGROWTH, cap=1.0)
        self.walls.values[:] = 1.0
        self.shade = agents.Field(GRID, (W, H))  # what is drawn: how much of each cell is wall
        self.trains = spike_trains(self.rng, TERMITES, SPIKE_SECONDS)
        self.time = 0.0
        self.level = np.zeros(TERMITES)  # how lit each termite's spike train is
        self.termite_speed = TERMITE_SPEED  # the mean speeds the agents moved at last step
        self.walker_speed = WALKER_SPEED

    def update(self):
        if self.paused:
            return
        self.time += DT
        # The termites meander, quicken when their train fires and close the ground under them.
        self.level = agents.heard(self.trains, self.time, TERMITES, HOLD)
        Termite.run(self.termites, DT, self.level, self.walls, rng=self.rng)
        gain = 1.0 + BOOST * self.level
        self.termite_speed = float(np.mean(np.linalg.norm(self.termites.vel, axis=1) * gain))
        # The walkers stream to the right, meandering, and slide along the walls.
        Walker.run(self.walkers, DT, self.walls, rng=self.rng)
        self.walker_speed = float(np.mean(self.walkers.moved))
        self.walls.step(DT)

    def draw(self):
        self.shade.values[:] = 1.0 - np.clip(self.walls.values, 0.0, 1.0)
        with kiln.style():
            kiln.tint(14, 9, 7)
            self.shade.draw(scale=1.0)
            kiln.blend(Blend.ALPHA)
            kiln.circles(self.walkers.pos, 1.6, with_alpha(np.tile(ASH, (WALKERS, 1)), 150))
            warmth = 0.55 + 0.45 * self.level
            kiln.blend(Blend.ADD)
            kiln.circles(self.termites.pos, 9.0, with_alpha(heat(warmth), 90 * self.level))
            kiln.blend(Blend.ALPHA)
            kiln.circles(self.termites.pos, 3.2, with_alpha(heat(warmth), 255))
        if self.caption:
            caption(
                "Termites",
                f"{TERMITES} termites wall the ground, {WALKERS:,} walkers route round the walls",
                "after Resnick (1994), agents.blocked",
            )

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("r"):
            self.reset()
        elif key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(Termites(), W, H, "Termites")
