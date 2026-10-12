"""Shoal: a school of minnows, and the embers that hunt it.

Prey and predators are one ``agents.Population`` with two kinds, ``("prey", "predator")``,
and one behaviour tree whose top-level Selector branches on ``agents.is_kind``. Each
simulation step senses the neighbours once (``pop.sense``): the prey read the nearest
predator from it (``senses.nearest_of("predator")``) and flee, and the predators read the
nearest prey and chase it. The tree gives every agent a mode, and the modes turn into
forces: ``flee``, ``seek``, ``arrive``, and ``separate``, ``align`` and ``cohere`` for the
school. Every agent has its own ``max_speed``: minnows dart faster when they flee, and an
ember is quick only when it hunts.

A predator that reaches a minnow eats it (``pop.kill``) and is full for a few seconds. The
shoal breeds (``pop.spawn``) in proportion to its size and to the room left, so the
hunters thin it and it grows back. The tree follows each agent through the kills and the
births by its stable id.

``goal`` is an intent field: the outside world's say in what the hunters do. A click
writes it (``pop.write``), and a predator with no prey in sight goes to it. The tree never
writes ``goal``; it reads how old it is (``pop.intent_age``), and a goal that is no longer
fresh is dropped for prowling. (The age runs on Kiln's clock, so a goal keeps ageing while
the sketch is paused.) The steps run at a fixed 60 a second through
``kiln.clock.fixed_steps``, so the chase is the same at any frame rate.

Mouse   click to call the embers there (they still chase what they see)
Keys    space pause   t the tree   h caption   esc quit

Run: uv run python examples/17_predators.py [--frames N]
"""

import numpy as np
from _common import run_example
from _kiln_touch import ASH, CLAY, EMBER, caption, glaze, heat, with_alpha

import kiln
from kiln import BlendMode, TextureFormat, agents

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
SPEEDS = {SCHOOL: 105.0, FLEE: 185.0, HUNT: 220.0, GO: 140.0, PROWL: 90.0}  # per mode
CATCH = 7.0  # an ember this close to a minnow eats it
FULL = 2.5  # seconds an ember is too full to hunt
GOAL_TTL = 6.0  # seconds a clicked goal stays fresh
ARENA = 0.82  # agents past this much of the way to the window's edge turn back
HOME = 3.0  # how hard they turn back, at the edge
CAP = 1000  # the shoal's room
BIRTH = 0.02  # the shoal's growth rate, per second, with room to spare
FADE = 34  # how much of the trails fades each frame, 0-255


@agents.condition
def is_hungry(pop, idx):
    return pop.full[idx] <= 0


@agents.condition
def prey_in_sight(pop, idx):
    return np.isfinite(pop.senses.nearest_of("prey")[1][idx])


@agents.condition
def goal_is_fresh(pop, idx):
    return pop.intent_age("goal")[idx] < GOAL_TTL


@agents.condition
def predator_near(pop, idx):
    return pop.senses.nearest_of("predator")[1][idx] < FEAR


def go(pop, idx, mode, target=None):
    """Sets the mode, the speed limit that goes with it, and where the agents are heading."""
    pop.mode[idx] = mode
    pop.max_speed[idx] = SPEEDS[mode]
    if target is not None:
        pop.target[idx] = target


@agents.leaf
def hunt(pop, idx):
    go(pop, idx, HUNT, pop.pos[pop.senses.nearest_of("prey")[0][idx]])
    return agents.Status.RUNNING


@agents.leaf
def go_to_goal(pop, idx):
    go(pop, idx, GO, pop.goal[idx])
    arrived = np.linalg.norm(pop.pos[idx] - pop.goal[idx], axis=1) < 24
    return np.where(arrived, agents.Status.SUCCESS, agents.Status.RUNNING)


@agents.leaf
def prowl(pop, idx):
    go(pop, idx, PROWL)
    return agents.Status.RUNNING


@agents.leaf
def flee(pop, idx):
    go(pop, idx, FLEE, pop.pos[pop.senses.nearest_of("predator")[0][idx]])
    return agents.Status.RUNNING


@agents.leaf
def school(pop, idx):
    go(pop, idx, SCHOOL)
    return agents.Status.RUNNING


# One tree for both kinds. Each kind's branch starts with is_kind, so the Selector hands
# every agent to the branch that is its own.
BRAIN = agents.Selector(
    agents.Sequence(
        agents.is_kind("predator", name="is ember"),
        agents.Selector(
            agents.Sequence(is_hungry, prey_in_sight, hunt, name="chase"),  # a seen minnow first
            agents.Sequence(goal_is_fresh, go_to_goal, name="answer the call"),  # then the outside
            prowl,  # else stalk around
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
)


class Predators(kiln.App):
    def setup(self):
        kiln.window.title = "Shoal"
        kiln.clock.target_fps = 60
        kiln.window.background = CLAY
        self.trails = kiln.Fbo(W, H, TextureFormat.RGBA16F)  # floats fade out cleanly
        self.trails.clear()
        self.rng = np.random.default_rng(2026)
        n = N_PREY + N_PREDATORS
        kind = np.where(np.arange(n) < N_PREY, PREY, PREDATOR)
        heading = self.rng.uniform(0, 2 * np.pi, n)
        centre = np.array([W, H]) / 2
        self.pop = agents.Population(
            n,
            kinds=("prey", "predator"),
            intent=("goal",),
            kind=kind,
            pos=centre + self.rng.normal(0, 1, (n, 2)) * (W * 0.16, H * 0.16),
            vel=np.column_stack([np.cos(heading), np.sin(heading)]) * SPEEDS[SCHOOL],
            goal=np.full((n, 2), np.nan),  # set from outside, by a click
            mode=np.full(n, SCHOOL, np.int8),
            target=np.zeros((n, 2)),
            max_speed=np.full(n, SPEEDS[SCHOOL]),
            full=np.zeros(n),  # seconds left of being too full to hunt
            age=np.full(n, 9.0),  # seconds since birth, for the newborn glimmer
        )
        # The embers start in a ring round the shoal.
        ring = np.linspace(0, 2 * np.pi, N_PREDATORS, endpoint=False)
        self.pop.pos[N_PREY:] = centre + np.column_stack([np.cos(ring), np.sin(ring)]) * (
            W * 0.32,
            H * 0.3,
        )
        self.tree = agents.Tree(self.pop, BRAIN)
        self.bursts = []  # (x, y, time) where a minnow was eaten
        self.paused = False
        self.caption = True
        self.show_tree = True
        self.steps = 0
        self.time = 0.0
        self.eaten = 0

    def forces(self):
        """The force on every agent: what its mode asks, plus the arena's turn back."""
        pop = self.pop
        mode = pop.mode[:, None]
        top = pop.max_speed
        middle = np.array([W, H]) / 2
        wander = agents.wander(pop, WANDER, self.rng)
        asks = {
            SCHOOL: ALIGN * agents.align(pop, SEE) + COHERE * agents.cohere(pop, SEE) + wander,
            FLEE: PANIC * agents.flee(pop, pop.target, top, 2 * FEAR)
            + 0.5 * agents.align(pop, SEE),
            HUNT: CHASE * agents.seek(pop, pop.target, top),
            GO: agents.arrive(pop, pop.target, top, 140.0),
            PROWL: 0.5 * wander + 0.3 * agents.seek(pop, middle, top),
        }
        force = SEPARATE * agents.separate(pop, SPACE)  # everyone keeps clear
        for m, ask in asks.items():
            force += np.where(mode == m, ask, 0.0)
        # Agents that are only cruising ease toward their speed along their own heading.
        cruising = (mode == SCHOOL) | (mode == PROWL)
        speed = np.linalg.norm(pop.vel, axis=1, keepdims=True)
        force += (pop.vel * (top[:, None] / np.maximum(speed, 1e-9)) - pop.vel) * 0.8 * cruising
        # An oval arena: agents near its rim steer back toward the middle, harder the
        # further out, so the shoal sweeps round in an arc instead of pressing on a wall.
        out = np.linalg.norm((pop.pos - middle) / middle, axis=1)
        turn = np.clip((out - ARENA) / (1 - ARENA), 0, 1) ** 2 * HOME
        return force + turn[:, None] * agents.seek(pop, middle, SPEEDS[SCHOOL])

    def step(self, dt):
        pop = self.pop
        pop.sense(SIGHT)
        self.tree.tick()  # every agent picks its mode, by its kind
        pop.vel += self.forces() * dt
        pop.step(dt, pop.max_speed)
        pop.age += dt
        pop.full[:] = np.maximum(pop.full - dt, 0.0)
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
            pop.kill(eaten)  # the tree follows the survivors by their ids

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
        mode = pop.mode
        # The minnows' colour: a glaze from pale to deep by agent, palest when they bolt.
        shade = (pop.id * 0.618034) % 1.0
        t = np.where(mode == FLEE, 0.0, 0.3 + 0.5 * shade) * np.clip(pop.age / 1.5, 0.0, 1.0)
        fish = glaze("turquoise", t)
        glow = np.where(ember & (pop.full > 0), 0.3, 0.9)  # a full ember burns lower
        with self.trails:
            kiln.enable_alpha_blending()
            kiln.fill(0, 0, 0, FADE)
            kiln.rect(0, 0, W, H)
            kiln.enable_blend_mode(BlendMode.ADD)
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
            kiln.enable_blend_mode(BlendMode.ADD)
            kiln.fill(255)
            kiln.tint(255)
            self.trails.draw(0, 0, W, H)
            # A line from each hunting ember to the minnow it is after.
            hunting = np.flatnonzero(mode == HUNT)
            if hunting.size:
                kiln.stroke(width=1)
                kiln.lines(pop.pos[hunting], pop.target[hunting], with_alpha(heat(0.45), 60))
            # Minnows: a faint halo, then the glint, bigger while newborn.
            newborn = np.exp(-pop.age[prey] * 2.5)
            kiln.circles(pop.pos[prey], 4.5, with_alpha(fish[prey], 9))
            kiln.enable_alpha_blending()
            kiln.circles(pop.pos[prey], 1.3 + 2.2 * newborn, with_alpha(fish[prey], 255))
            # Embers: a corona of three halos around a bright core.
            kiln.enable_blend_mode(BlendMode.ADD)
            for radius, alpha in ((30, 12), (17, 26), (8, 70)):
                kiln.circles(pop.pos[ember], radius, with_alpha(heat(0.5 * glow[ember]), alpha))
            kiln.enable_alpha_blending()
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
        kiln.enable_blend_mode(BlendMode.ADD)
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
        age = pop.intent_age("goal")
        fresh = np.flatnonzero((pop.kind == PREDATOR) & (age < GOAL_TTL))
        if not fresh.size:
            return
        i = fresh[np.argmin(age[fresh])]
        life = 1 - age[i] / GOAL_TTL
        kiln.enable_blend_mode(BlendMode.ADD)
        kiln.fill(None)
        kiln.stroke(width=1.5)
        kiln.stroke(*ASH, 150 * life)
        kiln.circle(*pop.goal[i], 10 + 26 * life)
        kiln.stroke(*EMBER, 255 * life)
        kiln.circle(*pop.goal[i], 3)
        kiln.stroke(None)

    def mouse_pressed(self, x, y, button):
        """A click is the outside world's intent: call every ember to this spot."""
        embers = self.pop.id[self.pop.kind == PREDATOR]
        self.pop.write(embers, goal=(x, y))

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("t"):
            self.show_tree = not self.show_tree
        elif key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(Predators(), W, H, "Shoal")
