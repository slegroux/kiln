"""Down the track: a flock follows a looping path, round the rocks, inside the window.

A runner is a class, ``Runner``: its fields are its lane and its colour, and its ``step``
says what one runner does. ``follow_path`` keeps it in its own lane of the track, a band of
clay, and sends it round the loop. ``avoid`` swerves it round the round rocks that sit on
the track, and wins over the others while a rock is ahead: the step picks it with an ``if``.
``contain`` turns it back before it leaves the window. Apart from keeping a little clear of
the others (``separate``), nobody is told where the others are: the flock is a stream that
splits round a rock and meets again behind it.

Keys    esc quit

Run: uv run python examples/27_paths.py [--frames N]
"""

import math

import numpy as np
from _common import run_example
from _kiln_touch import ASH, CLAY, EMBER, heat, with_alpha

import kiln
from kiln import agents

W, H = 1000, 640
N = 260
SPEED = 130.0  # points per second
HALF = 34.0  # the track's half width, drawn
STRAY = 5.0  # how far a runner may drift from its own lane
LANES = np.linspace(-20.0, 20.0, 5)  # lane offsets from the middle line, across the band
DODGE = 4.0  # avoid's weight: it must beat the other forces while a rock is ahead
APART = 2.0  # separate's weight
SIZE = 3.0  # a runner's radius, kept clear of the rocks
MARGIN = 60.0  # how close to the window's edge the walls start to push
BOUNDS = ((0, 0), (W, H))  # contain's box: its lowest and highest corner

# The track: a lopsided loop of 36 points, as a closed path.
_a = np.linspace(0, 2 * np.pi, 36, endpoint=False)
TRACK = np.column_stack(
    [W / 2 + 380 * np.cos(_a), H / 2 + 215 * np.sin(_a) * (1 + 0.25 * np.cos(2 * _a))]
)
# Three rocks sitting on the track's middle line, and the radii avoid keeps the runners
# outside: the rock's, plus a runner's size and a little room.
CENTERS = TRACK[[0, 13, 26]]
ROCKS = np.array([24.0, 22.0, 26.0])
RADII = ROCKS + SIZE + 4
# One path per lane, the middle line pushed sideways along its normals: LANE_PATHS[k] is
# lane k's loop of 36 points.
_t = np.roll(TRACK, -1, axis=0) - np.roll(TRACK, 1, axis=0)
_n = np.column_stack([-_t[:, 1], _t[:, 0]]) / np.linalg.norm(_t, axis=1, keepdims=True)
LANE_PATHS = TRACK + LANES[:, None, None] * _n


class Runner(agents.Agent):
    lane: int = 0  # the lane it keeps to, 0 to 4 across the track
    shade: float = 0.5  # its colour on the heat ramp

    def step(self, dt):
        dx, dy = agents.avoid(self, CENTERS, RADII, look_ahead=0.8)
        if dx != 0.0 or dy != 0.0:  # a rock ahead: dodge it, and nothing else
            ax, ay = DODGE * dx, DODGE * dy
        else:
            path = LANE_PATHS[self.lane]
            px, py = agents.follow_path(self, path, STRAY, SPEED, closed=True, look_ahead=0.5)
            sx, sy = agents.separate(self, 14)
            wx, wy = agents.contain(self, BOUNDS, MARGIN, SPEED)
            ax, ay = px + APART * sx + wx, py + APART * sy + wy
        self.vel[0] += ax * dt
        self.vel[1] += ay * dt
        speed = math.sqrt(self.vel[0] * self.vel[0] + self.vel[1] * self.vel[1])
        if speed > SPEED * 1.2:  # a little over cruising speed at most
            self.vel[0] *= SPEED * 1.2 / speed
            self.vel[1] *= SPEED * 1.2 / speed
        self.pos[0] += self.vel[0] * dt
        self.pos[1] += self.vel[1] * dt


class Paths(kiln.App):
    def setup(self):
        kiln.window.title = "Down the track"
        kiln.clock.target_fps = 60
        kiln.window.background = CLAY
        rng = np.random.default_rng(27)
        lane = rng.integers(0, len(LANES), N)  # each runner keeps to one lane
        start = rng.integers(0, len(TRACK), N)
        heading = np.roll(TRACK, -1, axis=0) - TRACK
        heading = heading[start] / np.linalg.norm(heading[start], axis=1, keepdims=True)
        self.pop = Runner.population(
            N,
            pos=TRACK[start] + LANES[lane, None] * _n[start] + rng.normal(0, 4, (N, 2)),
            vel=heading * SPEED,
            lane=lane,
            shade=rng.uniform(0.3, 0.8, N),
        )

    def update(self):
        for dt in kiln.clock.fixed_steps(60):
            self.pop.sense(30)
            Runner.run(self.pop, dt)  # every runner's step, compiled

    def draw(self):
        pop = self.pop
        kiln.background(*CLAY)
        with kiln.style():
            kiln.fill(None)
            kiln.stroke(*ASH, 22)
            kiln.stroke(width=2 * HALF)
            with kiln.shape(close=True):
                kiln.vertices(TRACK)
        with kiln.style():
            kiln.stroke(None)
            kiln.fill(118, 100, 88)
            kiln.circles(CENTERS, ROCKS)
            kiln.fill(None)
            kiln.stroke(*EMBER, 120)
            kiln.stroke(width=1.5)
            kiln.circles(CENTERS, RADII)  # the radii avoid is given
        colour = heat(pop.shade)
        with kiln.style():
            kiln.stroke(width=1.8)
            kiln.lines(pop.pos - pop.vel * 0.07, pop.pos, with_alpha(colour, 150))
            kiln.circles(pop.pos, SIZE, with_alpha(heat(pop.shade + 0.2), 255))


if __name__ == "__main__":
    run_example(Paths(), W, H, "Down the track")
