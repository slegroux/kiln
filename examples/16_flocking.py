"""Embers in a draught: two thousand sparks flock over the kiln floor.

Every spark follows the three rules of Craig Reynolds' boids (1987): keep clear of the
sparks closest to you, fly the way your neighbours fly, and stay with them. Nothing
leads: the flocks, their turns and their splits come from those rules and the air.

A spark is a class, ``Spark``: its fields are declared with types, a behaviour tree whose
leaves are written for one spark decides, and its ``step`` moves it. Each simulation step
senses the neighbours once (``pop.sense``), and ``Spark.run`` ticks every spark's tree and
then runs its step, compiled. A spark that finds the mouse within reach flees it
(``agents.flee(self, ...)``), and every other spark flocks (``align`` and ``cohere``,
with a pull toward cruising speed); each leaf leaves its force in the spark's fields.
Then the step adds what every spark feels: its neighbours' push (``separate``), a little
``wander``, from random numbers of its own, a slow swirl of air that it leans into and
an oval arena that turns it back from the edges; and it moves the spark. The air bends
the flocks into ribbons; cohesion is kept weak so they stream rather than ball up. The
steps run at a fixed 60 a second through ``kiln.clock.fixed_steps``, so the flight is the
same at any frame rate. A spark glows hotter the more neighbours crowd it, from dull red
at the edge of a flock to yellow heat in its heart, and white-hot while it flees. It
leaves a short fading trail.

Keys    space pause   t the tree   h caption   esc quit
Mouse   move it near the sparks

Run: uv run python examples/16_flocking.py [--frames N]
"""

import math

import numpy as np
from _common import run_example
from _kiln_touch import ASH, CLAY, caption, heat, with_alpha

import kiln
from kiln import Blend, TextureFormat, agents

W, H = 1280, 800
N = 2000
SIGHT = 32.0  # how far a spark sees its neighbours, in points
SPACE = 18.0  # the personal space it keeps
# How hard each rule steers: keep apart, fly together, stay together, meander.
SEPARATE, ALIGN, COHERE, WANDER = 3.0, 1.2, 0.12, 120.0
FEAR = 150.0  # how close the mouse must come before a spark flees it
PANIC = 4.0  # how hard a fleeing spark runs
CRUISE = 130.0  # the speed sparks settle at, points per second
MAX_SPEED = 200.0
ARENA = 0.8  # sparks past this much of the way to the window's edge turn back
HOME = 3.0  # how hard they turn back, at the edge
DRAUGHT = 0.6  # how hard the sparks lean into the draught that swirls over the floor
CROWD = 24  # neighbours at which a spark glows its hottest
FADE = 40  # how much of the trails fades each frame, 0-255
STREAK = 0.05  # seconds of flight drawn behind each spark
FLOCK, FLEE = 0, 1  # a spark's modes


class Spark(agents.Agent):
    mode: int = FLOCK
    # The force the spark's mode asks for, set by its leaf. Every branch of the tree ends in
    # a leaf that sets it: a branch that didn't would leave the spark last step's force.
    ax: float = 0.0
    ay: float = 0.0
    crowd: float = 0.0  # how crowded the spark is, 0 to 1 (1 while it flees)
    glow: float = 0.0  # the spark's heat, eased toward its crowding
    air: float = 0.0  # the heading of the draught where the spark is, in radians

    # Leaves take run's arguments in order, each as many as it needs: dt comes first, so the
    # ones that need the mouse take dt too.
    @agents.condition
    def mouse_close(self, dt, mx, my):
        """Is the mouse within reach? (Never while it is out of the window: mx is nan.)"""
        return math.hypot(self.pos[0] - mx, self.pos[1] - my) < FEAR

    @agents.leaf
    def flee_mouse(self, dt, mx, my):
        self.mode = FLEE
        fx, fy = agents.flee(self, (mx, my), MAX_SPEED)
        self.ax, self.ay = PANIC * fx, PANIC * fy
        self.crowd = 1.0  # a fleeing spark burns white-hot
        return agents.RUNNING

    @agents.leaf
    def flock(self):
        self.mode = FLOCK
        lx, ly = agents.align(self, SIGHT)
        cx, cy = agents.cohere(self, SIGHT)
        # Ease toward cruising speed, along the spark's heading.
        ease = (CRUISE / max(math.hypot(self.vel[0], self.vel[1]), 1e-9) - 1.0) * 0.8
        self.ax = ALIGN * lx + COHERE * cx + self.vel[0] * ease
        self.ay = ALIGN * ly + COHERE * cy + self.vel[1] * ease
        count = 0
        for _other in self.neighbours:
            count += 1
        self.crowd = min(count / CROWD, 1.0)
        return agents.RUNNING

    # Flee the mouse if it is close, else flock. The Selector tries the branches in order.
    tree = agents.Selector(
        agents.Sequence(mouse_close, flee_mouse, name="avoid the mouse"), flock, name="spark"
    )

    def step(self, dt):
        """Adds what every spark feels to its mode's force, moves it, and lets it glow."""
        sx, sy = agents.separate(self, SPACE)
        wx, wy = agents.wander(self, WANDER)
        # An oval arena: a spark near its rim steers back toward the middle, harder the
        # further out, so a flock sweeps round in an arc instead of pressing on a wall.
        out = math.hypot(self.pos[0] / (W / 2) - 1.0, self.pos[1] / (H / 2) - 1.0)
        turn = min(max((out - ARENA) / (1 - ARENA), 0.0), 1.0) ** 2 * HOME
        hx, hy = agents.seek(self, (W / 2, H / 2), CRUISE)
        # The draught: a slowly changing swirl of air that the spark leans into a little.
        dx = DRAUGHT * (math.cos(self.air) * CRUISE - self.vel[0])
        dy = DRAUGHT * (math.sin(self.air) * CRUISE - self.vel[1])
        self.vel[0] += (self.ax + SEPARATE * sx + wx + turn * hx + dx) * dt
        self.vel[1] += (self.ay + SEPARATE * sy + wy + turn * hy + dy) * dt
        speed = math.sqrt(self.vel[0] * self.vel[0] + self.vel[1] * self.vel[1])
        if speed > MAX_SPEED:
            self.vel[0] *= MAX_SPEED / speed
            self.vel[1] *= MAX_SPEED / speed
        self.pos[0] += self.vel[0] * dt
        self.pos[1] += self.vel[1] * dt
        self.glow += (self.crowd - self.glow) * min(1.0, 3.0 * dt)


class Flocking(kiln.App):
    def setup(self):
        kiln.window.title = "Embers in a draught"
        kiln.clock.target_fps = 60
        kiln.window.background = CLAY
        self.trails = kiln.Fbo(W, H, TextureFormat.RGBA16F)  # floats fade out cleanly
        self.trails.clear()
        self.rng = np.random.default_rng(1987)
        heading = self.rng.uniform(0, 2 * np.pi, N)
        self.pop = Spark.population(
            N,
            pos=self.rng.uniform((0.2 * W, 0.2 * H), (0.8 * W, 0.8 * H), (N, 2)),
            vel=np.column_stack([np.cos(heading), np.sin(heading)]) * CRUISE,
        )
        self.mouse = (math.nan, math.nan)  # where the mouse is, once it has entered the window
        self.tree = Spark.tree_view(self.pop)  # the tree's nodes and counts, for the overlay
        self.paused = False
        self.caption = True
        self.show_tree = True
        self.steps = 0

    def step(self, dt):
        pop = self.pop
        pop.sense(SIGHT)
        t = self.steps * dt
        # The draught at every spark. kiln.noise runs over arrays, not inside a leaf or a
        # step, so it is found here, before the run, and the step reads self.air.
        pop.air[:] = (
            kiln.noise(pop.pos[:, 0] * 0.0025, pop.pos[:, 1] * 0.0025, t * 0.05) * 4 * np.pi
        )
        Spark.run(pop, dt, *self.mouse, rng=self.rng)  # each spark's tree decides, its step moves
        self.steps += 1

    def update(self):
        for dt in kiln.clock.fixed_steps(60):
            if not self.paused:
                self.step(dt)

    def draw(self):
        pop = self.pop
        t = 0.2 + 0.6 * pop.glow
        with self.trails:
            kiln.blend(Blend.ALPHA)
            kiln.fill(0, 0, 0, FADE)
            kiln.rect(0, 0, W, H)
            kiln.blend(Blend.ADD)
            kiln.stroke(width=1.6)
            kiln.lines(pop.pos - pop.vel * STREAK, pop.pos, with_alpha(heat(t), 110))
        with kiln.style():
            kiln.blend(Blend.ADD)
            kiln.fill(255)
            kiln.tint(255)
            self.trails.draw(0, 0, W, H)
            # A faint halo, then the spark itself, a little hotter than its trail.
            kiln.circles(pop.pos, 4.5, with_alpha(heat(t), 10 + 26 * pop.glow))
            kiln.blend(Blend.ALPHA)
            kiln.circles(pop.pos, 1.3, with_alpha(heat(t + 0.2), 255))
        if math.isfinite(self.mouse[0]):
            with kiln.style():
                kiln.fill(None)
                kiln.stroke(width=1)
                kiln.stroke(*ASH, 40)
                kiln.circle(*self.mouse, FEAR)
        if self.show_tree:
            self.tree.draw(24, 24)
        if self.caption:
            caption(
                "Embers in a draught",
                f"{N:,} sparks: flee the mouse, else flock, 60 steps a second",
                "after Craig Reynolds, Boids (1987)",
            )

    def mouse_moved(self, x, y):
        self.mouse = (x, y)

    def mouse_exited(self, x, y):
        self.mouse = (math.nan, math.nan)  # a mouse that has left is no threat

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("t"):
            self.show_tree = not self.show_tree
        elif key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(Flocking(), W, H, "Embers in a draught")
