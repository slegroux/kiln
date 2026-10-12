"""Embers in a draught: two thousand sparks flock over the kiln floor.

Every spark follows the three rules of Craig Reynolds' boids (1987): keep clear of the
sparks closest to you, fly the way your neighbours fly, and stay with them. Nothing
leads: the flocks, their turns and their splits come from those rules and the air.

The sparks are one ``agents.Population``. Each simulation step senses the neighbours
once (``pop.sense``) and ticks a behaviour tree that gives every spark a mode: a spark
that finds the mouse within reach flees it, and every other spark flocks. The modes turn
into forces (``flee``, or ``separate``, ``align`` and ``cohere``), and every spark gets a
little ``wander``, a pull toward cruising speed, a slow swirl of air that it leans into
and an oval arena that turns it back from the edges. Then ``pop.step`` moves the sparks.
The air bends the flocks into ribbons; cohesion is kept weak so they stream rather than
ball up. The steps run at a fixed 60 a second through ``kiln.fixed_steps``, so the flight
is the same at any frame rate. A spark glows hotter the more neighbours crowd it, from dull
red at the edge of a flock to yellow heat in its heart, and white-hot while it flees. It
leaves a short fading trail.

Keys    space pause   t the tree   h caption   esc quit
Mouse   move it near the sparks

Run: uv run python examples/16_flocking.py [--frames N]
"""

import numpy as np
from _common import run_example
from _kiln_touch import ASH, CLAY, caption, heat, with_alpha

import kiln
from kiln import BlendMode, TextureFormat, agents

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


@agents.condition
def mouse_close(pop, idx):
    """Is the mouse within reach of the spark? (False while it hasn't entered the window.)"""
    return np.linalg.norm(pop.pos[idx] - pop.threat, axis=1) < FEAR


@agents.leaf
def flee_mouse(pop, idx):
    pop.mode[idx] = FLEE
    return agents.Status.RUNNING


@agents.leaf
def flock(pop, idx):
    pop.mode[idx] = FLOCK
    return agents.Status.RUNNING


# Flee the mouse if it is close, else flock. The Selector tries the branches in order.
SPARK = agents.Selector(
    agents.Sequence(mouse_close, flee_mouse, name="avoid the mouse"), flock, name="spark"
)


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
            pos=self.rng.uniform((0.2 * W, 0.2 * H), (0.8 * W, 0.8 * H), (N, 2)),
            vel=np.column_stack([np.cos(heading), np.sin(heading)]) * CRUISE,
            mode=np.full(N, FLOCK, np.int8),
        )
        self.pop.threat = np.full(2, np.nan)  # the mouse, once it has entered the window
        self.tree = agents.Tree(self.pop, SPARK)
        self.glow = np.zeros(N)  # each spark's heat, eased toward its crowding
        self.paused = False
        self.caption = True
        self.show_tree = True
        self.steps = 0

    def step(self, dt):
        pop = self.pop
        pop.sense(SIGHT)
        self.tree.tick()  # every spark picks its mode
        fleeing = (pop.mode == FLEE)[:, None]
        apart = SEPARATE * agents.separate(pop, SPACE)
        together = apart + ALIGN * agents.align(pop, SIGHT) + COHERE * agents.cohere(pop, SIGHT)
        force = np.where(fleeing, apart, together) + agents.wander(pop, WANDER, self.rng)
        if fleeing.any():
            force += PANIC * agents.flee(pop, pop.threat, MAX_SPEED) * fleeing
        # Ease every spark that is not fleeing toward cruising speed, along its heading.
        speed = np.linalg.norm(pop.vel, axis=1, keepdims=True)
        force += (pop.vel * (CRUISE / np.maximum(speed, 1e-9)) - pop.vel) * 0.8 * ~fleeing
        # An oval arena: sparks near its rim steer back toward the middle, harder the
        # further out, so a flock sweeps round in an arc instead of pressing on a wall.
        centre = np.array([W, H]) / 2
        out = np.linalg.norm((pop.pos - centre) / centre, axis=1)
        turn = np.clip((out - ARENA) / (1 - ARENA), 0, 1) ** 2 * HOME
        force += turn[:, None] * agents.seek(pop, centre, CRUISE)
        # The draught: a slowly changing swirl of air that every spark leans into a little.
        t = self.steps * dt
        angle = kiln.noise(pop.pos[:, 0] * 0.0025, pop.pos[:, 1] * 0.0025, t * 0.05) * 4 * np.pi
        air = np.column_stack([np.cos(angle), np.sin(angle)]) * CRUISE
        force += DRAUGHT * (air - pop.vel)
        pop.vel += force * dt
        pop.step(dt, MAX_SPEED)
        crowd = np.where(pop.mode == FLEE, 1.0, np.clip(pop.senses.count / CROWD, 0, 1))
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
        if np.isfinite(pop.threat[0]):
            kiln.push_style()
            kiln.no_fill()
            kiln.set_line_width(1)
            kiln.set_color(*ASH, 40)
            kiln.draw_circle(*pop.threat, FEAR)
            kiln.pop_style()
        if self.show_tree:
            self.tree.draw(24, 24)
        if self.caption:
            caption(
                "Embers in a draught",
                f"{N:,} sparks: flee the mouse, else flock, 60 steps a second",
                "after Craig Reynolds, Boids (1987)",
            )

    def mouse_moved(self, x, y):
        self.pop.threat[:] = x, y

    def mouse_exited(self, x, y):
        self.pop.threat[:] = np.nan  # a mouse that has left is no threat

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("t"):
            self.show_tree = not self.show_tree
        elif key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(Flocking(), W, H, "Embers in a draught")
