"""Physarum: 400,000 slime-mould agents find their own transport network.

Each agent follows one rule, from Jones, "Characteristics of pattern formation and
evolution in approximations of Physarum transport networks", Artificial Life 16(2), 2010:
smell the trail ahead of you on the left, in the centre and on the right (``agents.sniff``),
turn toward the strongest, step forward, and leave a little trail behind
(``trail.deposit``). The trail spreads and fades on its own (``Field.step``). Nothing
draws a line: agents seed a few bright paths, the paths draw more agents in, and the thin
ones starve, until the sheet is a net of veins that keeps rearranging itself.

Outside events nudge it. Each agent listens to one of 100 spike trains, bursts of spikes
from a seeded random generator (``agents.heard``), and for a moment after its train fires
it moves faster and lays more trail, as if a culture of neurons were prodding the mould.

The rule is written for one agent, in ``Mould.step``: it sniffs, moves, wraps round the
world's edges and deposits, and Kiln compiles it and runs it for every agent on all cores.
A deposit in a step is recorded, and ``Mould.run`` adds them all to the trail once every
agent has stepped, so each agent smells the trail as the run found it. The world's own
passes stay calls on the world, between runs: the spike trains' levels (``heard``, one per
train, which each agent reads by its id) and the trail's step. ``--bench`` times the three:
``heard``, ``Mould.run`` and the trail's step, at 100,000 to a million agents, with no
window, and prints one line per count; ``N`` below is the largest count whose step leaves
room to draw within 25 ms (40 frames a second).

Keys    space pause   r scatter the agents again   h caption   esc quit

Run: uv run python examples/42_physarum.py [--frames N] [--still PATH] [--bench]
"""

import sys
import time

import numpy as np
from _common import run_example, spike_trains
from _kiln_touch import CLAY, caption, heat

import kiln
from kiln import agents

W, H = 1280, 720
GRID = (512, 288)  # the trail's cells: 2.5 points each
N = 400_000
DT = 1 / 60  # one simulation step a frame
SPEED = 150.0  # points per second: a cell a step
ANGLE = np.pi / 4  # how far to either side the sensors look
REACH = 22.5  # how far ahead they look, nine cells
TURN = np.pi / 8  # how far an agent turns toward the strongest
DEPOSIT = 1.0  # what an agent leaves in its cell each step
DIFFUSION = 45.0  # how fast the trail spreads, points squared per second
DECAY = 6.0  # and fades, per second: about a tenth a step
SCALE = 225.0  # the trail amount drawn fully lit
TRAINS = 100  # spike trains: agent i listens to train i % TRAINS
BOOST = 1.0  # how much faster an agent moves at the peak of a spike
LAY = 3.0  # and how much more it deposits
HOLD = 0.25  # seconds a spike takes to fall to 1/e
SPIKE_SECONDS = 3600.0  # the length of the spike trains


def trail_field() -> agents.Field:
    return agents.Field(GRID, (W, H), diffusion=DIFFUSION, decay=DECAY)


class Mould(agents.Agent):
    """One agent of the mould: Jones's rule, with a spike's nudge."""

    def step(self, dt, trail, levels):
        lit = levels[self.id % TRAINS]  # how lit its spike train is, 0 to 1
        self.vel = agents.sniff(self, trail, ANGLE, REACH, TURN)  # keeps its speed
        self.pos += self.vel * (dt * (1.0 + BOOST * lit))  # a spike only lengthens the step
        self.pos[0] %= W  # the world wraps round its edges
        self.pos[1] %= H
        trail.deposit(self.pos, DEPOSIT * (1.0 + LAY * lit))


def scatter(rng: np.random.Generator, n: int) -> agents.Population:
    """``n`` agents spread over the world, each heading a random way."""
    around = rng.uniform(0, 2 * np.pi, n)
    return Mould.population(
        n,
        pos=rng.uniform((0, 0), (W, H), (n, 2)),
        vel=SPEED * np.column_stack([np.cos(around), np.sin(around)]),
    )


def listen(trains, time) -> np.ndarray:
    """How lit each spike train is at ``time``, 0 to 1: asking ``heard`` for as many agents
    as there are trains gives one level per train, which agent ``i`` reads at ``i % TRAINS``."""
    return agents.heard(trains, time, TRAINS, HOLD)


def timed_step(pop, trail, rng, trains, now) -> list[float]:
    """One step at time ``now``, and the milliseconds each of its three stages took."""
    marks = [time.perf_counter()]
    levels = listen(trains, now)
    marks.append(time.perf_counter())
    Mould.run(pop, DT, trail, levels, rng=rng)
    marks.append(time.perf_counter())
    trail.step(DT)
    marks.append(time.perf_counter())
    return list(np.diff(marks) * 1e3)


def bench() -> None:
    """Prints the milliseconds a step takes, by stage, at four agent counts. No window."""
    rng = np.random.default_rng(42)
    for n in (100_000, 250_000, 400_000, 1_000_000):
        pop, trail = scatter(rng, n), trail_field()
        trains = spike_trains(rng, TRAINS, SPIKE_SECONDS)  # as long as the app's
        for step in range(30):  # compiles the kernels and lets the trail form
            timed_step(pop, trail, rng, trains, step * DT)
        ms = np.median(
            [timed_step(pop, trail, rng, trains, (30 + step) * DT) for step in range(20)], axis=0
        )
        print(
            f"{n:>9,} agents: heard {ms[0]:.2f} ms, Mould.run {ms[1]:.2f} ms, "
            f"field step {ms[2]:.2f} ms, total {ms.sum():.2f} ms"
        )


class Physarum(kiln.App):
    def setup(self):
        kiln.window.title = "Physarum"
        kiln.clock.target_fps = 40
        kiln.window.background = CLAY
        self.rng = np.random.default_rng(42)  # the same seed, the same mould
        self.pop = scatter(self.rng, N)
        self.trail = trail_field()
        self.trains = spike_trains(self.rng, TRAINS, SPIKE_SECONDS)
        self.time = 0.0
        self.paused = False
        self.caption = True

    def update(self):
        if self.paused:
            return
        self.time += DT
        Mould.run(self.pop, DT, self.trail, listen(self.trains, self.time), rng=self.rng)
        self.trail.step(DT)

    def draw(self):
        with kiln.style():
            kiln.tint(*heat(0.72)[0])
            self.trail.draw(scale=SCALE)
        if self.caption:
            caption(
                "Physarum",
                f"{N:,} agents sniff the trail ahead, turn toward the strongest, and leave more",
                "after Jones (2010), agents.sniff; spikes nudge it, agents.heard",
            )

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("r"):
            self.pop = scatter(self.rng, N)
            self.trail.values[:] = 0.0
        elif key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    if "--bench" in sys.argv:
        bench()
    else:
        run_example(Physarum(), W, H, "Physarum")
