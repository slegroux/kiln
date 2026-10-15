"""Ink in the draught: agents ride a noise flow field and leave trails of light.

A ``FlowField`` is a grid of directions over the window. ``fill_noise`` turns them smoothly
from cell to cell, and moving its time argument a little each step makes the swirls drift.
``agents.follow`` steers every agent along the flow where it is, so the crowd streams along
the same currents, and an agent that has ridden for its few seconds starts again somewhere
new, or the currents would gather everyone into a few rivers. Nobody sees a neighbour.
The window never clears; each frame fades the last toward the ground, so every agent
leaves a trail that fades out behind it.

Keys    space pause   esc quit

Run: uv run python examples/28_flow_field.py [--frames N]
"""

import numpy as np
from _common import run_example
from _kiln_touch import CLAY, heat, with_alpha

import kiln
from kiln import Blend, TextureFormat, agents

W, H = 1000, 640
N = 1500
SPEED = 120.0  # points per second
SCALE = 0.004  # the noise frequency: swirls about 250 points across
DRIFT = 0.04  # how fast the swirls change, noise units per second
FADE = 14  # how much of the trails fades each frame, 0-255
LIFE = (1.5, 5.0)  # how long, in seconds, an agent rides before it starts again
PULL = 3.0  # follow's weight: how fast agents turn into the flow
STREAK = 0.04  # seconds of flight drawn behind each agent


class FlowFieldExample(kiln.App):
    def setup(self):
        kiln.window.title = "Ink in the draught"
        kiln.clock.target_fps = 60
        kiln.window.background = CLAY
        self.trails = kiln.Fbo(W, H, TextureFormat.RGBA16F)  # floats fade out cleanly
        self.trails.clear()
        self.rng = rng = np.random.default_rng(28)
        self.pop = agents.Population(N, pos=rng.uniform((0, 0), (W, H), (N, 2)))
        self.age = rng.uniform(0, LIFE[0], N)
        self.life = rng.uniform(*LIFE, N)
        self.shade = rng.uniform(0.35, 0.9, N)  # each agent's colour on the heat ramp
        self.flow = agents.FlowField((50, 32), (W, H))
        self.time = 0.0
        self.paused = False

    def update(self):
        for dt in kiln.clock.fixed_steps(60):
            if self.paused:
                continue
            self.time += dt
            self.flow.fill_noise(SCALE, self.time * DRIFT)
            pop = self.pop
            pop.vel += PULL * agents.follow(pop, self.flow, SPEED) * dt
            pop.step(dt, SPEED)
            pop.pos %= (W, H)  # the world wraps around
            self.age += dt
            old = self.age > self.life
            pop.pos[old] = self.rng.uniform((0, 0), (W, H), (int(old.sum()), 2))
            self.age[old] = 0.0

    def draw(self):
        pop = self.pop
        with self.trails:
            kiln.blend(Blend.ALPHA)
            kiln.fill(*CLAY, FADE)
            kiln.rect(0, 0, W, H)
            kiln.blend(Blend.ADD)
            kiln.stroke(width=1.4)
            kiln.lines(pop.pos - pop.vel * STREAK, pop.pos, with_alpha(heat(self.shade), 150))
        with kiln.style():
            kiln.fill(255)
            kiln.tint(255)
            self.trails.draw(0, 0, W, H)

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused


if __name__ == "__main__":
    run_example(FlowFieldExample(), W, H, "Ink in the draught")
