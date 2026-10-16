"""Ink in the draught: agents ride a noise flow field and leave trails of light.

A ``FlowField`` is a grid of directions over the window. ``fill_noise`` turns them smoothly
from cell to cell, and moving its time argument a little each step makes the swirls drift.
A rider is a class, ``Rider``, and its ``step`` says what one rider does:
``agents.follow(self, flow, ...)`` steers it along the flow where it is, the field passed
to ``Rider.run``, so the crowd streams along the same currents. A rider that has ridden for
its few seconds starts again somewhere new, at a place drawn from its own random numbers,
or the currents would gather everyone into a few rivers. Nobody sees a neighbour.
The window never clears; each frame fades the last toward the ground, so every rider
leaves a trail that fades out behind it.

Keys    space pause   esc quit

Run: uv run python examples/28_flow_field.py [--frames N]
"""

import math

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
LIFE = (1.5, 5.0)  # how long, in seconds, a rider rides before it starts again
PULL = 3.0  # follow's weight: how fast riders turn into the flow
STREAK = 0.04  # seconds of flight drawn behind each rider


class Rider(agents.Agent):
    age: float = 0.0  # how long it has ridden, in seconds
    life: float = LIFE[1]  # how long it rides before it starts again
    shade: float = 0.5  # its colour on the heat ramp

    def step(self, dt, flow):
        fx, fy = agents.follow(self, flow, SPEED)  # steer along the flow where it is
        self.vel[0] += PULL * fx * dt
        self.vel[1] += PULL * fy * dt
        speed = math.sqrt(self.vel[0] * self.vel[0] + self.vel[1] * self.vel[1])
        if speed > SPEED:
            self.vel[0] *= SPEED / speed
            self.vel[1] *= SPEED / speed
        self.pos[0] = (self.pos[0] + self.vel[0] * dt) % W  # the world wraps around
        self.pos[1] = (self.pos[1] + self.vel[1] * dt) % H
        self.age += dt
        if self.age > self.life:  # ridden long enough: start again somewhere new
            self.pos[0] = self.random() * W
            self.pos[1] = self.random() * H
            self.age = 0.0


class FlowFieldExample(kiln.App):
    def setup(self):
        kiln.window.title = "Ink in the draught"
        kiln.clock.target_fps = 60
        kiln.window.background = CLAY
        self.trails = kiln.Fbo(W, H, TextureFormat.RGBA16F)  # floats fade out cleanly
        self.trails.clear()
        self.rng = rng = np.random.default_rng(28)
        self.pop = Rider.population(
            N,
            pos=rng.uniform((0, 0), (W, H), (N, 2)),
            age=rng.uniform(0, LIFE[0], N),
            life=rng.uniform(*LIFE, N),
            shade=rng.uniform(0.35, 0.9, N),
        )
        self.flow = agents.FlowField((50, 32), (W, H))
        self.time = 0.0
        self.paused = False

    def update(self):
        for dt in kiln.clock.fixed_steps(60):
            if self.paused:
                continue
            self.time += dt
            self.flow.fill_noise(SCALE, self.time * DRIFT)
            Rider.run(self.pop, dt, self.flow, rng=self.rng)  # every rider's step, compiled

    def draw(self):
        pop = self.pop
        with self.trails:
            kiln.blend(Blend.ALPHA)
            kiln.fill(*CLAY, FADE)
            kiln.rect(0, 0, W, H)
            kiln.blend(Blend.ADD)
            kiln.stroke(width=1.4)
            kiln.lines(pop.pos - pop.vel * STREAK, pop.pos, with_alpha(heat(pop.shade), 150))
        with kiln.style():
            kiln.fill(255)
            kiln.tint(255)
            self.trails.draw(0, 0, W, H)

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused


if __name__ == "__main__":
    run_example(FlowFieldExample(), W, H, "Ink in the draught")
