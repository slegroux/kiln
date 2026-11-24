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

Keys    space pause   r start again   h caption   esc quit

Run: uv run python examples/44_termites.py [--frames N] [--still PATH]
"""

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


def scatter(rng: np.random.Generator, n: int, speed: float) -> agents.Population:
    """``n`` agents spread over the world, each heading a random way at ``speed``."""
    around = rng.uniform(0, 2 * np.pi, n)
    return agents.Population(
        n,
        pos=rng.uniform((0, 0), (W, H), (n, 2)),
        vel=speed * np.column_stack([np.cos(around), np.sin(around)]),
    )


def steady(pop: agents.Population, speed: float) -> None:
    """Sets every speed to ``speed``, keeping the headings: a push only turns an agent."""
    norm = np.linalg.norm(pop.vel, axis=1, keepdims=True)
    pop.vel *= speed / np.where(norm > 0, norm, 1.0)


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
        self.termites = scatter(self.rng, TERMITES, TERMITE_SPEED)
        self.walkers = scatter(self.rng, WALKERS, WALKER_SPEED)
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
        # The termites: meander, quicken when their train fires, close the ground under them.
        self.level = agents.heard(self.trains, self.time, TERMITES, HOLD)
        gain = 1.0 + BOOST * self.level
        termites = self.termites
        termites.vel += agents.wander(termites, WANDER, self.rng) * DT
        steady(termites, TERMITE_SPEED)
        termites.pos += termites.vel * (DT * gain)[:, None]
        np.mod(termites.pos, (W, H), out=termites.pos)
        self.walls.take(termites.pos, TAKE * gain)  # a firing termite takes more ground
        self.termite_speed = float(np.mean(np.linalg.norm(termites.vel, axis=1) * gain))
        # The walkers: stream to the right, meandering, and slide along the walls.
        walkers = self.walkers
        push = agents.wander(walkers, WALKER_WANDER, self.rng)
        push[:, 0] += WALKER_PUSH
        walkers.vel += push * DT
        steady(walkers, WALKER_SPEED)
        moved = agents.blocked(walkers, self.walls, DT)
        # One that slides takes the wall's heading, and one that was stopped turns at random.
        walkers.vel[:] = moved
        stopped = np.flatnonzero(~moved.any(axis=1))
        around = self.rng.uniform(0, 2 * np.pi, len(stopped))
        walkers.vel[stopped] = np.column_stack([np.cos(around), np.sin(around)])
        walkers.pos += moved * DT
        np.mod(walkers.pos, (W, H), out=walkers.pos)
        self.walker_speed = float(np.mean(np.linalg.norm(moved, axis=1)))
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
