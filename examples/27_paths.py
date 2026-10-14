"""Down the track: a flock follows a looping path, round the rocks, inside the window.

Three steering forces and a little separation. ``follow_path`` keeps every agent in its own
lane of the track, a band of clay, and sends it round the loop. ``avoid`` swerves it round the
round rocks that sit on the track, and wins over the others while a rock is ahead. ``contain``
turns it back before it leaves the window. Apart from keeping a little clear of each other,
nobody is told where the others are: the flock is a stream that splits round a rock and meets
again behind it.

Keys    esc quit

Run: uv run python examples/27_paths.py [--frames N]
"""

import numpy as np
from _common import run_example
from _kiln_touch import ASH, CLAY, EMBER, heat, with_alpha

import kiln
from kiln import agents

W, H = 1000, 640
N = 260
SPEED = 130.0  # points per second
HALF = 34.0  # the track's half width, drawn
STRAY = 5.0  # how far an agent may drift from its own lane
LANES = np.linspace(-20.0, 20.0, 5)  # lane offsets from the middle line, across the band
DODGE = 4.0  # avoid's weight: it must beat the other forces while a rock is ahead
APART = 2.0  # separate's weight
SIZE = 3.0  # an agent's radius, kept clear of the rocks
MARGIN = 60.0  # how close to the window's edge the walls start to push

# The track: a lopsided loop of 36 points, as a closed path.
_a = np.linspace(0, 2 * np.pi, 36, endpoint=False)
TRACK = np.column_stack(
    [W / 2 + 380 * np.cos(_a), H / 2 + 215 * np.sin(_a) * (1 + 0.25 * np.cos(2 * _a))]
)
# Three rocks sitting on the track's middle line: (x, y, radius).
ROCKS = np.column_stack([TRACK[[0, 13, 26]], [24.0, 22.0, 26.0]])
# One path per lane: the middle line pushed sideways along its normals.
_t = np.roll(TRACK, -1, axis=0) - np.roll(TRACK, 1, axis=0)
_n = np.column_stack([-_t[:, 1], _t[:, 0]]) / np.linalg.norm(_t, axis=1, keepdims=True)
LANE_PATHS = [TRACK + off * _n for off in LANES]


class Paths(kiln.App):
    def setup(self):
        kiln.window.title = "Down the track"
        kiln.clock.target_fps = 60
        kiln.window.background = CLAY
        rng = np.random.default_rng(27)
        self.lane = rng.integers(0, len(LANES), N)  # each agent keeps to one lane
        start = rng.integers(0, len(TRACK), N)
        heading = np.roll(TRACK, -1, axis=0) - TRACK
        heading = heading[start] / np.linalg.norm(heading[start], axis=1, keepdims=True)
        self.pop = agents.Population(
            N,
            pos=TRACK[start] + LANES[self.lane, None] * _n[start] + rng.normal(0, 4, (N, 2)),
            vel=heading * SPEED,
        )
        self.shade = rng.uniform(0.3, 0.8, N)  # each agent's colour on the heat ramp

    def update(self):
        pop = self.pop
        for dt in kiln.clock.fixed_steps(60):
            pop.sense(30)
            along = np.zeros_like(pop.vel)
            for k, path in enumerate(LANE_PATHS):
                lane = agents.follow_path(pop, path, STRAY, SPEED, closed=True, look_ahead=0.5)
                along[self.lane == k] = lane[self.lane == k]
            apart = APART * agents.separate(pop, 14)
            walls = agents.contain(pop, ((0, 0), (W, H)), MARGIN, SPEED)
            dodge = agents.avoid(pop, ROCKS[:, :2], ROCKS[:, 2] + SIZE + 4, look_ahead=0.8)
            others = along + apart + walls
            pop.vel += np.where(dodge.any(axis=1, keepdims=True), DODGE * dodge, others) * dt
            pop.step(dt, SPEED * 1.2)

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
            kiln.circles(ROCKS[:, :2], ROCKS[:, 2])
            kiln.fill(None)
            kiln.stroke(*EMBER, 120)
            kiln.stroke(width=1.5)
            kiln.circles(ROCKS[:, :2], ROCKS[:, 2] + SIZE + 4)
        colour = heat(self.shade)
        with kiln.style():
            kiln.stroke(width=1.8)
            kiln.lines(pop.pos - pop.vel * 0.07, pop.pos, with_alpha(colour, 150))
            kiln.circles(pop.pos, SIZE, with_alpha(heat(self.shade + 0.2), 255))


if __name__ == "__main__":
    run_example(Paths(), W, H, "Down the track")
