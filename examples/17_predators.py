"""Shoal: a school of minnows, and the embers that hunt it.

Prey and predators are one class, ``Creature``, with two kinds,
``kinds = ("prey", "predator")``, one behaviour tree whose leaves are written for one
agent, and a ``step``. Each simulation step senses the neighbours once (``pop.sense``),
and ``Creature.run`` ticks every agent's tree and then runs its step, compiled. First
each agent looks over its neighbours for the nearest one of the other kind: a minnow sees
the nearest ember, and an ember the nearest minnow. Then a Selector branches on
``agents.is_kind``: a minnow that sees an ember close flees it (``agents.flee(self,
...)``), and the others school (``align`` and ``cohere``); an ember chases the minnow it
sees (``seek``), or answers a call (``arrive``), or prowls. Each of those leaves sets the
agent's force and top speed in its fields. Then the step adds what every agent
feels, its neighbours' push (``separate``) and the arena's turn, moves the agent, and lets
it live: it ages, an ember digests, and both take their colours. Every agent has its own
``max_speed``: minnows dart faster when they flee, and an ember is quick only when it
hunts.

A predator that reaches a minnow eats it (``pop.kill``) and is full for a few seconds. The
shoal breeds (``pop.spawn``) in proportion to its size and to the room left, so the
hunters thin it and it grows back.

``goal_x`` and ``goal_y`` are intent fields (``intent = ("goal_x", "goal_y")``): the
outside world's say in what the hunters do. A click writes them (``pop.write``), and a
predator with no prey in sight goes there. The tree never writes the goal; it reads how
old it is (``self.intent_age("goal_x")``), and a goal that is no longer fresh is dropped
for prowling. (The age runs on Kiln's clock, so a goal keeps ageing while the sketch is
paused.) The steps run at a fixed 60 a second through ``kiln.clock.fixed_steps``, so the
chase is the same at any frame rate.

Mouse   click to call the embers there (they still chase what they see)
Keys    space pause   t the tree   h caption   esc quit

Run: uv run python examples/17_predators.py [--frames N]
"""

import math

import numpy as np
from _common import run_example
from _kiln_touch import ASH, CLAY, EMBER, caption, glaze, heat, with_alpha

import kiln
from kiln import Blend, TextureFormat, agents

W, H = 1280, 800
PREY, PREDATOR = 0, 1  # indices into the population's kinds
N_PREY, N_PREDATORS = 800, 7
# Modes: what the tree decides, and the steering reads.
SCHOOL, FLEE, HUNT, GO, PROWL = range(5)

SIGHT = 180.0  # how far anyone sees, in points
SEE = 40.0  # how far a minnow looks for company to school with
FEAR = 95.0  # how close an ember must come before a minnow bolts
SPACE = 14.0  # the personal space of a minnow
# How hard each rule steers: keep apart, swim together, stay together, meander.
SEPARATE, ALIGN, COHERE, WANDER = 3.0, 1.4, 0.3, 90.0
PANIC, CHASE = 3.0, 3.5  # how hard a bolting minnow runs, and a hunting ember chases
SPEEDS = (105.0, 185.0, 220.0, 140.0, 90.0)  # the top speeds: SCHOOL, FLEE, HUNT, GO, PROWL
CATCH = 7.0  # an ember this close to a minnow eats it
FULL = 2.5  # seconds an ember is too full to hunt
GOAL_TTL = 6.0  # seconds a clicked goal stays fresh
ARENA = 0.82  # agents past this much of the way to the window's edge turn back
HOME = 3.0  # how hard they turn back, at the edge
CAP = 1000  # the shoal's room
BIRTH = 0.02  # the shoal's growth rate, per second, with room to spare
FADE = 34  # how much of the trails fades each frame, 0-255


class Creature(agents.Agent):
    kinds = ("prey", "predator")
    intent = ("goal_x", "goal_y")
    mode: int = SCHOOL
    max_speed: float = SPEEDS[SCHOOL]
    # The force the agent's mode asks for, and its top speed, set by its leaf. Every branch
    # of the tree ends in a leaf that sets them: a branch that didn't would leave the agent
    # last step's.
    ax: float = 0.0
    ay: float = 0.0
    near: float = math.inf  # how far the nearest agent of the other kind is, inf if unseen
    target_x: float = 0.0  # where the agent is heading: that agent, or the goal
    target_y: float = 0.0
    goal_x: float = math.nan  # set from outside, by a click
    goal_y: float = math.nan
    full: float = 0.0  # seconds left of being too full to hunt
    age: float = 9.0  # seconds since birth, for the newborn glimmer
    tone: float = 0.0  # a minnow's place on the glaze, from pale to deep
    glow: float = 0.0  # an ember's heat: a full ember burns lower

    @agents.leaf
    def look(self):
        """Finds the nearest neighbour of the other kind: a minnow's threat, an ember's prey."""
        self.near = math.inf
        for other in self.neighbours:
            if other.kind != self.kind and other.distance < self.near:
                self.near = other.distance
                self.target_x, self.target_y = other.pos[0], other.pos[1]
        return agents.SUCCESS

    @agents.condition
    def is_hungry(self):
        return self.full <= 0

    @agents.condition
    def prey_in_sight(self):
        return math.isfinite(self.near)

    @agents.condition
    def goal_is_fresh(self):
        # A click writes goal_x and goal_y together, so goal_x's age is the goal's.
        return self.intent_age("goal_x") < GOAL_TTL

    @agents.condition
    def predator_near(self):
        return self.near < FEAR

    @agents.leaf
    def hunt(self):
        self.mode, self.max_speed = HUNT, SPEEDS[HUNT]
        fx, fy = agents.seek(self, (self.target_x, self.target_y), self.max_speed)
        self.ax, self.ay = CHASE * fx, CHASE * fy
        return agents.RUNNING

    @agents.leaf
    def go_to_goal(self):
        self.mode, self.max_speed = GO, SPEEDS[GO]
        self.target_x, self.target_y = self.goal_x, self.goal_y
        self.ax, self.ay = agents.arrive(self, (self.goal_x, self.goal_y), self.max_speed, 140.0)
        arrived = math.hypot(self.pos[0] - self.goal_x, self.pos[1] - self.goal_y) < 24
        return agents.SUCCESS if arrived else agents.RUNNING

    @agents.leaf
    def prowl(self):
        self.mode, self.max_speed = PROWL, SPEEDS[PROWL]
        wx, wy = agents.wander(self, WANDER)
        hx, hy = agents.seek(self, (W / 2, H / 2), self.max_speed)
        # Only cruising: ease toward the top speed, along the ember's own heading.
        ease = (self.max_speed / max(math.hypot(self.vel[0], self.vel[1]), 1e-9) - 1.0) * 0.8
        self.ax = 0.5 * wx + 0.3 * hx + self.vel[0] * ease
        self.ay = 0.5 * wy + 0.3 * hy + self.vel[1] * ease
        return agents.RUNNING

    @agents.leaf
    def flee(self):
        self.mode, self.max_speed = FLEE, SPEEDS[FLEE]
        fx, fy = agents.flee(self, (self.target_x, self.target_y), self.max_speed, 2 * FEAR)
        lx, ly = agents.align(self, SEE)
        self.ax, self.ay = PANIC * fx + 0.5 * lx, PANIC * fy + 0.5 * ly
        return agents.RUNNING

    @agents.leaf
    def school(self):
        self.mode, self.max_speed = SCHOOL, SPEEDS[SCHOOL]
        lx, ly = agents.align(self, SEE)
        cx, cy = agents.cohere(self, SEE)
        wx, wy = agents.wander(self, WANDER)
        # Only cruising: ease toward the top speed, along the minnow's own heading.
        ease = (self.max_speed / max(math.hypot(self.vel[0], self.vel[1]), 1e-9) - 1.0) * 0.8
        self.ax = ALIGN * lx + COHERE * cx + wx + self.vel[0] * ease
        self.ay = ALIGN * ly + COHERE * cy + wy + self.vel[1] * ease
        return agents.RUNNING

    # Every agent looks, then picks what to do by its kind. Each kind's branch starts with
    # is_kind, so the Selector hands every agent to the branch that is its own.
    tree = agents.Sequence(
        look,
        agents.Selector(
            agents.Sequence(
                agents.is_kind("predator", name="is ember"),
                agents.Selector(  # a seen minnow first, then the outside, else stalk around
                    agents.Sequence(is_hungry, prey_in_sight, hunt, name="chase"),
                    agents.Sequence(goal_is_fresh, go_to_goal, name="answer the call"),
                    prowl,
                    name="hunt or prowl",
                ),
                name="embers",
            ),
            agents.Sequence(
                agents.is_kind("prey", name="is minnow"),
                agents.Selector(
                    agents.Sequence(predator_near, flee, name="bolt"), school, name="bolt or school"
                ),
                name="minnows",
            ),
            name="by kind",
        ),
        name="creature",
    )

    def step(self, dt):
        """Adds what every agent feels to its mode's force, moves it, and lets it live."""
        sx, sy = agents.separate(self, SPACE)  # everyone keeps clear
        # An oval arena: an agent near its rim steers back toward the middle, harder the
        # further out, so the shoal sweeps round in an arc instead of pressing on a wall.
        out = math.hypot(self.pos[0] / (W / 2) - 1.0, self.pos[1] / (H / 2) - 1.0)
        turn = min(max((out - ARENA) / (1 - ARENA), 0.0), 1.0) ** 2 * HOME
        hx, hy = agents.seek(self, (W / 2, H / 2), SPEEDS[SCHOOL])
        self.vel[0] += (self.ax + SEPARATE * sx + turn * hx) * dt
        self.vel[1] += (self.ay + SEPARATE * sy + turn * hy) * dt
        speed = math.sqrt(self.vel[0] * self.vel[0] + self.vel[1] * self.vel[1])
        if speed > self.max_speed:
            self.vel[0] *= self.max_speed / speed
            self.vel[1] *= self.max_speed / speed
        self.pos[0] += self.vel[0] * dt
        self.pos[1] += self.vel[1] * dt
        # Live: age and digest. Each minnow has its own shade of the glaze, palest while it
        # bolts and while newborn; a full ember burns lower.
        self.age += dt
        self.full = max(self.full - dt, 0.0)
        shade = 0.0 if self.mode == FLEE else 0.3 + 0.5 * (self.id * 0.618034 % 1.0)
        self.tone = shade * min(self.age / 1.5, 1.0)
        self.glow = 0.3 if self.full > 0 else 0.9


class Predators(kiln.App):
    def setup(self):
        kiln.window.title = "Shoal"
        kiln.clock.target_fps = 60
        kiln.window.background = CLAY
        self.trails = kiln.Fbo(W, H, TextureFormat.RGBA16F)  # floats fade out cleanly
        self.trails.clear()
        self.rng = np.random.default_rng(2026)
        n = N_PREY + N_PREDATORS
        heading = self.rng.uniform(0, 2 * np.pi, n)
        centre = np.array([W, H]) / 2
        self.pop = Creature.population(
            n,
            kind=np.repeat(Creature.kinds, (N_PREY, N_PREDATORS)),
            pos=centre + self.rng.normal(0, 1, (n, 2)) * (W * 0.16, H * 0.16),
            vel=np.column_stack([np.cos(heading), np.sin(heading)]) * SPEEDS[SCHOOL],
        )
        # The embers start in a ring round the shoal.
        ring = np.linspace(0, 2 * np.pi, N_PREDATORS, endpoint=False)
        self.pop.pos[N_PREY:] = centre + np.column_stack([np.cos(ring), np.sin(ring)]) * (
            W * 0.32,
            H * 0.3,
        )
        self.tree = Creature.tree_view(self.pop)  # the tree's nodes and counts, for the overlay
        self.bursts = []  # (x, y, time) where a minnow was eaten
        self.paused = False
        self.caption = True
        self.show_tree = True
        self.steps = 0
        self.time = 0.0
        self.eaten = 0

    def step(self, dt):
        pop = self.pop
        pop.sense(SIGHT)
        Creature.run(pop, dt, rng=self.rng)  # each agent's tree decides, its step moves it
        self.time += dt
        self.steps += 1
        self.eat()
        self.breed(dt)

    def eat(self):
        """Every hungry ember within reach of a minnow eats it and is full for a while."""
        pop = self.pop
        prey, dist = pop.senses.nearest_of("prey")
        ember = np.flatnonzero((pop.kind == PREDATOR) & (pop.full <= 0) & (dist < CATCH))
        if ember.size:
            eaten, first = np.unique(prey[ember], return_index=True)
            ember = ember[first]  # a minnow feeds one ember, the first to reach it
            pop.full[ember] = FULL
            self.bursts += [(*pop.pos[i], self.time) for i in eaten]
            self.eaten += eaten.size
            pop.kill(eaten)

    def breed(self, dt):
        """The shoal grows in proportion to its size and to the room left."""
        pop = self.pop
        prey = np.flatnonzero(pop.kind == PREY)
        births = self.rng.poisson(BIRTH * dt * max(len(prey), 30) * max(0.0, 1 - len(prey) / CAP))
        if births and prey.size:
            parent = self.rng.choice(prey, births)
            pop.spawn(
                births,
                kind="prey",
                pos=pop.pos[parent] + self.rng.normal(0, 5, (births, 2)),
                vel=pop.vel[parent],
                max_speed=SPEEDS[SCHOOL],
                age=0.0,
            )

    def update(self):
        for dt in kiln.clock.fixed_steps(60):
            if not self.paused:
                self.step(dt)

    def draw(self):
        pop = self.pop
        prey = pop.kind == PREY
        ember = ~prey
        fish = glaze("turquoise", pop.tone)
        glow = pop.glow
        with self.trails:
            kiln.blend(Blend.ALPHA)
            kiln.fill(0, 0, 0, FADE)
            kiln.rect(0, 0, W, H)
            kiln.blend(Blend.ADD)
            kiln.stroke(width=1.4)
            kiln.lines(
                pop.pos[prey] - pop.vel[prey] * 0.07, pop.pos[prey], with_alpha(fish[prey], 95)
            )
            kiln.stroke(width=3.0)
            kiln.lines(
                pop.pos[ember] - pop.vel[ember] * 0.22,
                pop.pos[ember],
                with_alpha(heat(0.3 * glow[ember]), 150),
            )
        with kiln.style():
            kiln.blend(Blend.ADD)
            kiln.fill(255)
            kiln.tint(255)
            self.trails.draw(0, 0, W, H)
            # A line from each hunting ember to the minnow it is after.
            hunting = pop.mode == HUNT
            if hunting.any():
                target = np.column_stack([pop.target_x, pop.target_y])
                kiln.stroke(width=1)
                kiln.lines(pop.pos[hunting], target[hunting], with_alpha(heat(0.45), 60))
            # Minnows: a faint halo, then the glint, bigger while newborn.
            newborn = np.exp(-pop.age[prey] * 2.5)
            kiln.circles(pop.pos[prey], 4.5, with_alpha(fish[prey], 9))
            kiln.blend(Blend.ALPHA)
            kiln.circles(pop.pos[prey], 1.3 + 2.2 * newborn, with_alpha(fish[prey], 255))
            # Embers: a corona of three halos around a bright core.
            kiln.blend(Blend.ADD)
            for radius, alpha in ((30, 12), (17, 26), (8, 70)):
                kiln.circles(pop.pos[ember], radius, with_alpha(heat(0.5 * glow[ember]), alpha))
            kiln.blend(Blend.ALPHA)
            kiln.circles(pop.pos[ember], 3.4, with_alpha(heat(0.55 + 0.45 * glow[ember]), 255))
            self.draw_bursts()
            self.draw_goal()
        if self.show_tree:
            self.tree.draw(24, 24)
        if self.caption:
            caption(
                "Shoal",
                f"{int(prey.sum()):,} minnows, {N_PREDATORS} embers: one population, one tree",
                f"{self.eaten:,} eaten",
            )

    def draw_bursts(self):
        """A ring of heat opens where a minnow was eaten, and fades."""
        self.bursts = [b for b in self.bursts if self.time - b[2] < 0.7]
        kiln.blend(Blend.ADD)
        kiln.fill(None)
        kiln.stroke(width=1.5)
        for x, y, born in self.bursts:
            age = (self.time - born) / 0.7
            kiln.stroke(*heat(0.9 - 0.5 * age)[0], 200 * (1 - age))
            kiln.circle(x, y, 4 + 30 * age)
        kiln.stroke(None)

    def draw_goal(self):
        """A ring where the hunters were called, closing in and fading as the goal goes stale."""
        pop = self.pop
        age = pop.intent_age("goal_x")  # goal_x and goal_y are written together
        fresh = np.flatnonzero((pop.kind == PREDATOR) & (age < GOAL_TTL))
        if not fresh.size:
            return
        i = fresh[np.argmin(age[fresh])]
        life = 1 - age[i] / GOAL_TTL
        kiln.blend(Blend.ADD)
        kiln.fill(None)
        kiln.stroke(width=1.5)
        kiln.stroke(*ASH, 150 * life)
        kiln.circle(pop.goal_x[i], pop.goal_y[i], 10 + 26 * life)
        kiln.stroke(*EMBER, 255 * life)
        kiln.circle(pop.goal_x[i], pop.goal_y[i], 3)
        kiln.stroke(None)

    def mouse_pressed(self, x, y, button):
        """A click is the outside world's intent: call every ember to this spot."""
        embers = self.pop.id[self.pop.kind == PREDATOR]
        self.pop.write(embers, goal_x=x, goal_y=y)

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("t"):
            self.show_tree = not self.show_tree
        elif key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(Predators(), W, H, "Shoal")
