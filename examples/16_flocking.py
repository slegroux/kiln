"""Embers in a draught: two thousand sparks flock over the kiln floor.

Every spark follows the three rules of Craig Reynolds' boids (1987): keep clear of the
sparks closest to you, fly the way your neighbours fly, and stay with them. Nothing
leads; the flocks, their turns and their splits come from those rules alone.

The sparks are one ``agents.Population``. Each simulation step senses the neighbours
once (``pop.sense``), turns them into the three forces (``separate``, ``align``,
``cohere``), adds a little ``wander``, a pull toward cruising speed and soft walls, and
moves every spark (``pop.step``). The steps run at a fixed 60 a second through
``kiln.fixed_steps``, so the flight is the same at any frame rate. A spark glows hotter
the more neighbours crowd it, from dull red at the edge of a flock to yellow heat in its
heart, and leaves a short fading trail.

Keys    space pause   h caption   esc quit

Run: uv run python examples/16_flocking.py [--frames N]
"""

import numpy as np
from _common import run_example
from _kiln_touch import CLAY, caption, heat, with_alpha

import kiln
from kiln import BlendMode, TextureFormat, agents

W, H = 1280, 800
N = 2000
SIGHT = 40.0  # how far a spark sees its neighbours, in points
SPACE = 18.0  # the personal space it keeps
CRUISE = 130.0  # the speed sparks settle at, points per second
MAX_SPEED = 200.0
MARGIN = 160.0  # the soft walls start this far inside the window
CROWD = 24  # neighbours at which a spark glows its hottest
FADE = 40  # how much of the trails fades each frame, 0-255
STREAK = 0.05  # seconds of flight drawn behind each spark


class Flocking(kiln.App):
    def setup(self):
        kiln.set_window_title("Embers in a draught")
        kiln.set_frame_rate(60)
        kiln.set_background_color(*CLAY)
        self.trails = kiln.Fbo(W, H, TextureFormat.RGBA16F)  # floats fade out cleanly
        self.trails.clear()
        self.rng = np.random.default_rng(1987)
        heading = self.rng.uniform(0, 2 * np.pi, N)
        self.pop = agents.Population(
            N,
            pos=self.rng.uniform((MARGIN, MARGIN), (W - MARGIN, H - MARGIN), (N, 2)),
            vel=np.column_stack([np.cos(heading), np.sin(heading)]) * CRUISE,
        )
        self.glow = np.zeros(N)  # each spark's heat, eased toward its crowding
        self.paused = False
        self.caption = True
        self.steps = 0

    def step(self, dt):
        pop = self.pop
        pop.sense(SIGHT)
        force = (
            3.0 * agents.separate(pop, SPACE)
            + 1.2 * agents.align(pop, SIGHT)
            + 0.35 * agents.cohere(pop, SIGHT)
            + agents.wander(pop, 120.0, self.rng)
        )
        # Ease every spark toward cruising speed, along its own heading.
        speed = np.linalg.norm(pop.vel, axis=1, keepdims=True)
        force += (pop.vel * (CRUISE / np.maximum(speed, 1e-9)) - pop.vel) * 0.8
        # Soft walls: the deeper into the margin, the harder the push back; and a faint
        # pull toward the middle, so flocks roam the floor instead of riding the walls.
        size = np.array([W, H])
        inside = np.clip(MARGIN - pop.pos, 0, None) - np.clip(pop.pos - (size - MARGIN), 0, None)
        force += inside * 6.0 + (size / 2 - pop.pos) * 0.04
        pop.vel += force * dt
        pop.step(dt, MAX_SPEED)
        crowd = np.clip(pop.senses.count / CROWD, 0, 1)
        self.glow += (crowd - self.glow) * min(1.0, 3.0 * dt)
        self.steps += 1

    def update(self):
        for dt in kiln.fixed_steps(60):
            if not self.paused:
                self.step(dt)

    def draw(self):
        pop = self.pop
        t = 0.2 + 0.6 * self.glow
        with self.trails:
            kiln.enable_alpha_blending()
            kiln.set_color(0, 0, 0, FADE)
            kiln.draw_rectangle(0, 0, W, H)
            kiln.enable_blend_mode(BlendMode.ADD)
            kiln.set_line_width(1.6)
            kiln.draw_lines(pop.pos - pop.vel * STREAK, pop.pos, with_alpha(heat(t), 110))
        kiln.push_style()
        kiln.enable_blend_mode(BlendMode.ADD)
        kiln.set_color(255)
        self.trails.draw(0, 0, W, H)
        # A faint halo, then the spark itself, a little hotter than its trail.
        kiln.draw_circles(pop.pos, 4.5, with_alpha(heat(t), 10 + 26 * self.glow))
        kiln.enable_alpha_blending()
        kiln.draw_circles(pop.pos, 1.3, with_alpha(heat(t + 0.2), 255))
        kiln.pop_style()
        if self.caption:
            caption(
                "Embers in a draught",
                f"{N:,} sparks: separate, align, cohere, 60 steps a second",
                "after Craig Reynolds, Boids (1987)",
            )

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(Flocking(), W, H, "Embers in a draught")
