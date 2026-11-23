"""Primordial particles: a soup of identical specks that gathers itself into cells.

Every speck follows one rule, from Schmickl, Stefanec and Crailsheim, "How a life-like
system emerges from a simple particle motion law", Scientific Reports 6:37969, 2016: turn
half a circle, plus a little more for every neighbour within reach, in the direction of the
side of your heading that holds fewer of them, then step forward a fixed distance
(``agents.primordial``). A speck alone turns back every step and stays where it is. Nothing
else is told: no field, no memory, no kinds. Yet at the paper's numbers (a half turn, 17
degrees a neighbour, a reach of 5 and 0.08 specks per unit of area) the soup gathers into
spores of about eighteen specks, the spores open into rings, and the rings swell, split in
two and die, a few hundred steps at a time.

The world is the window, scaled so that the paper's reach of 5 is ``REACH`` points and its
density holds: ``N`` follows from the window. The window wraps round its edges, but
``pop.sense`` does not, so each step senses the specks along an edge once more on the far
side of it. A speck is lit by how many neighbours it has: dim when it floats free, orange
in a spore or a ring, white-hot in the thick of a big cell.

Keys    space pause   r scatter the specks again   h caption   esc quit

Run: uv run python examples/43_primordial.py [--frames N] [--still PATH]
"""

import numpy as np
from _common import run_example
from _kiln_touch import CLAY, caption, heat, with_alpha

import kiln
from kiln import Blend, agents

W, H = 1280, 800
REACH = 14.0  # the paper's reach of 5, in points: 2.8 points a unit
SCALE = REACH / 5.0
SPEED = 0.67 * SCALE  # points a step
ALPHA = np.pi  # the turn every speck makes each step
BETA = np.radians(17)  # and the turn each neighbour adds
DENSITY = 0.08  # specks per unit of area, in the paper's units
N = round(DENSITY * W * H / SCALE**2)
STEPS = 2  # simulation steps a frame
CROWD = 36  # neighbours at which a speck glows white-hot


def scatter(rng: np.random.Generator, n: int) -> agents.Population:
    """``n`` specks spread over the world, each heading a random way."""
    around = rng.uniform(0, 2 * np.pi, n)
    return agents.Population(
        n,
        pos=rng.uniform((0, 0), (W, H), (n, 2)),
        vel=SPEED * np.column_stack([np.cos(around), np.sin(around)]),
    )


def sensed(pop: agents.Population) -> agents.Population:
    """The specks, and after them a copy of each one that lies within reach of an edge.

    The copy is shifted a window's width or height across, to where its neighbours on the far
    side can see it. Sensing this population gives the first ``len(pop)`` specks the
    neighbours they have on a wrapped world.
    """
    pos, vel = [pop.pos], [pop.vel]
    for dx in (-W, 0, W):
        for dy in (-H, 0, H):
            if dx or dy:
                shifted = pop.pos + (dx, dy)
                near = np.flatnonzero(
                    (shifted[:, 0] > -REACH)
                    & (shifted[:, 0] < W + REACH)
                    & (shifted[:, 1] > -REACH)
                    & (shifted[:, 1] < H + REACH)
                )
                pos.append(shifted[near])
                vel.append(pop.vel[near])
    ring = agents.Population(sum(len(p) for p in pos), pos=np.vstack(pos), vel=np.vstack(vel))
    ring.sense(REACH)
    return ring


def advance(pop: agents.Population) -> np.ndarray:
    """One step: every speck turns by its neighbours, moves, and wraps. Returns the counts."""
    ring = sensed(pop)
    pop.vel[:] = agents.primordial(ring, REACH, ALPHA, BETA)[: len(pop)]
    pop.pos += pop.vel
    np.mod(pop.pos, (W, H), out=pop.pos)
    return ring.senses.count[: len(pop)]


class Primordial(kiln.App):
    def setup(self):
        kiln.window.title = "Primordial particles"
        kiln.clock.target_fps = 40
        kiln.window.background = CLAY
        self.rng = np.random.default_rng(7)  # the same seed, the same soup
        self.pop = scatter(self.rng, N)
        self.count = np.zeros(N, int)
        self.paused = False
        self.caption = True

    def update(self):
        if self.paused:
            return
        for _ in range(STEPS):
            self.count = advance(self.pop)

    def draw(self):
        warmth = 0.12 + 0.88 * np.clip(self.count / CROWD, 0, 1)
        with kiln.style():
            kiln.blend(Blend.ADD)
            kiln.circles(self.pop.pos, 4.0, with_alpha(heat(warmth), 14))
            kiln.blend(Blend.ALPHA)
            kiln.circles(self.pop.pos, 1.5, with_alpha(heat(warmth), 255))
        if self.caption:
            caption(
                "Primordial particles",
                f"{N:,} specks turn by their neighbours: spores and cells gather from the soup",
                "after Schmickl, Stefanec and Crailsheim (2016), agents.primordial",
            )

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("r"):
            self.pop = scatter(self.rng, N)
            self.count = sensed(self.pop).senses.count[:N]
        elif key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(Primordial(), W, H, "Primordial particles")
