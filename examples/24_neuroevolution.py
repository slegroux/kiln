"""Neuroevolution: foragers whose small brains evolve, generation by generation, to eat.

Every forager carries a brain, a tiny neural network (``agents.Brains``: 16 inputs, a
hidden layer of 12, 2 outputs), whose weights are its genes (``agents.Genome``). Its
inputs are 16 ray readings (``agents.rays``, cast by the foragers only): 8 rays fanned
across its view that light up as they near food, and 8 that light up as they near a
hunter. Its two outputs turn it and set
its speed (``agents.drive``). All the brains run at once, in one batched pass.

Nobody trains them. The first generation's weights are random, so most foragers spin
or wander. Each generation lives 20 seconds; a forager scores a point for each piece of
food it eats and loses two each time a hunter catches it. Then the next generation is
bred from the scores (``agents.next_generation``): the best few kept as they are, the
rest children of tournament winners, their genes crossed and mutated. Within a few
generations they turn toward food, and the mean score climbs. The hunters are a slower
pressure: the hunter rays let a brain learn to dodge them, but over the first 15
generations the catches rise from about 25 a generation to about 45, then level off,
while the food eaten climbs. A harsher penalty (5 points) with hunters nearly as fast as
the foragers didn't help over 30 generations either: the foragers learn to eat, not yet
to dodge. The graph at the right
is the best and the mean score of every generation so far.

The forager drawn with its rays is the best of the generation so far. Press F to
fast-forward: as many steps a frame as fit while it holds 60 frames a second.

Keys    f fast-forward   space pause   h caption   esc quit

Run: uv run python examples/24_neuroevolution.py [--frames N]
"""

import time

import numpy as np
from _common import run_example
from _kiln_touch import ASH, CLAY, EMBER, caption, glaze, heat, with_alpha

import kiln
from kiln import BlendMode, agents

W, H = 1280, 800
ARENA = (960, 800)  # the arena; the graph is to its right
FORAGER, FOOD, HUNTER = 0, 1, 2  # indices into the population's kinds
N_FORAGERS, N_FOOD, N_HUNTERS = 240, 90, 5
RAYS, FOV, REACH = 8, 1.5 * np.pi, 140.0  # rays per kind, the width of the fan, its length
LAYERS = (2 * RAYS, 12, 2)
GENERATION = 20.0  # seconds each generation lives
FAST = 0.009  # seconds of stepping per frame when fast-forwarding, to hold 60 fps

SPEED, TURN = 110.0, 5.0  # a forager's top speed (points/s) and fastest turn (rad/s)
EAT = 9.0  # how close a forager comes to food to eat it
SMELL, DREAD = 9.0, 16.0  # how big food and hunters look to the rays
CAUGHT = 2.0  # points a forager loses when caught
HUNTER_SPEED, HUNTER_SIGHT, CATCH, REST = 80.0, 150.0, 10.0, 1.5
ELITE, MUTATION, SIGMA = 0.05, 0.05, 0.15

# The look.
PANEL = (24, 18, 15)
FOOD_COLOR = (150, 196, 132)
GOLD = (212, 162, 72)


class World:
    """The arena and its foragers, food and hunters: numpy only, so it runs without a window."""

    def __init__(self, seed=24):
        self.rng = np.random.default_rng(seed)
        rng = self.rng
        n = N_FORAGERS + N_FOOD + N_HUNTERS
        kind = np.repeat([FORAGER, FOOD, HUNTER], [N_FORAGERS, N_FOOD, N_HUNTERS])
        self.pop = agents.Population(
            n, kinds=("forager", "food", "hunter"), kind=kind, rest=np.zeros(n)
        )
        self.forager = slice(0, N_FORAGERS)
        self.food = slice(N_FORAGERS, N_FORAGERS + N_FOOD)
        self.hunter = slice(N_FORAGERS + N_FOOD, n)
        self.pop.pos[:] = rng.uniform(0, ARENA, (n, 2))
        self.brains = agents.Brains(LAYERS)
        # Only the foragers' genes are a brain; food and hunters carry genes they never use.
        self.genome = agents.Genome(self.pop, {}, weight_count=self.brains.weight_count)
        self.genome.randomize(rng)
        self.radii = np.where(kind == HUNTER, DREAD, SMELL)
        self.score = np.zeros(N_FORAGERS)
        self.generation = 0
        self.time = 0.0  # into this generation
        self.history = []  # (best, mean) of each generation that has ended
        self.inputs = np.zeros((N_FORAGERS, 2 * RAYS))
        self.ways = np.zeros((N_FORAGERS, RAYS, 2))  # the rays' directions as they were cast
        self.is_forager = kind == FORAGER
        self.scatter()

    def scatter(self):
        """Sets the foragers off from random places, heading every which way."""
        pop, f = self.pop, self.forager
        pop.pos[f] = self.rng.uniform(20, np.subtract(ARENA, 20), (N_FORAGERS, 2))
        heading = self.rng.uniform(0, 2 * np.pi, N_FORAGERS)
        pop.vel[f] = np.column_stack([np.cos(heading), np.sin(heading)]) * SPEED * 0.5

    def step(self, dt):
        pop, f, hunter = self.pop, self.forager, self.hunter
        pop.sense(HUNTER_SIGHT)
        # The foragers read their rays, think, and steer.
        seers = self.is_forager
        self.ways = agents.ray_directions(pop, RAYS, FOV, who=seers)
        self.inputs = agents.rays(
            pop, RAYS, FOV, REACH, kinds=("food", "hunter"), radii=self.radii, who=seers
        )
        out = np.zeros((len(pop), 2))
        out[f] = self.brains.forward(self.genome.weights[f], self.inputs)
        vel = agents.drive(pop, out, dt, max_speed=SPEED, max_turn=TURN)
        pop.vel[f] = vel[f]
        # Hunters chase the nearest forager they see, and prowl when they see none.
        prey, dist = pop.senses.nearest_of("forager")
        chasing = (dist[hunter] < HUNTER_SIGHT) & (pop.rest[hunter] <= 0)
        chased = np.maximum(prey[hunter], 0)
        towards = pop.pos[chased] - pop.pos[hunter]
        towards *= HUNTER_SPEED / np.maximum(np.linalg.norm(towards, axis=1, keepdims=True), 1e-9)
        prowl = pop.vel[hunter] + self.rng.normal(0, 30, (N_HUNTERS, 2))
        want = np.where(chasing[:, None], towards, prowl * 0.4)
        pop.vel[hunter] += (want - pop.vel[hunter]) * min(1.0, 3.0 * dt)
        pop.step(dt, np.where(pop.kind == HUNTER, HUNTER_SPEED, SPEED))
        # The arena is walled: whoever hits a wall is stopped and bounces softly back.
        lo, hi = pop.pos < 0, pop.pos > ARENA
        pop.pos[:] = np.clip(pop.pos, 0, ARENA)
        pop.vel[lo | hi] *= -0.2
        # Eat: a forager reaching food eats it, and the food comes back somewhere else.
        # Two at one piece: a random one of them gets it, not the first in the rows
        # (after breeding, the elite).
        meal = pop.senses.nearest_of("food")[0]
        bite = np.linalg.norm(pop.pos[np.maximum(meal[f], 0)] - pop.pos[f], axis=1)
        ate = self.rng.permutation(np.flatnonzero((meal[f] >= 0) & (bite < EAT)))
        eaten, first = np.unique(meal[ate], return_index=True)
        self.score[ate[first]] += 1
        pop.pos[eaten] = self.rng.uniform(10, np.subtract(ARENA, 10), (len(eaten), 2))
        # Hunters catch the forager they touch; it loses points and is set down elsewhere.
        hunters = np.arange(len(pop))[hunter]
        gap = np.linalg.norm(pop.pos[chased] - pop.pos[hunter], axis=1)  # now both moved
        caught = chasing & (gap < CATCH)
        victims = np.unique(prey[hunters[caught]])
        self.score[victims] -= CAUGHT
        pop.pos[victims] = self.rng.uniform(20, np.subtract(ARENA, 20), (len(victims), 2))
        pop.rest[hunters[caught]] = REST
        pop.rest[hunter] = np.maximum(pop.rest[hunter] - dt, 0.0)
        self.time += dt
        if self.time >= GENERATION:
            self.next_generation()

    def next_generation(self):
        """Breeds the next generation of brains from this one's scores, and starts it."""
        f = self.forager
        self.history.append((self.score.max(), self.score.mean()))
        self.genome.weights[f] = agents.next_generation(
            self.genome.weights[f],
            self.score,
            self.rng,
            elite=ELITE,
            mutation=MUTATION,
            sigma=SIGMA,
        )
        self.score[:] = 0
        self.time = 0.0
        self.generation += 1
        self.scatter()


class Neuroevolution(kiln.App):
    def setup(self):
        kiln.window.title = "Neuroevolution"
        kiln.clock.target_fps = 60
        kiln.window.background = CLAY
        self.world = World()
        self.paused = False
        self.fast = False
        self.caption = True

    def update(self):
        if self.paused:
            return
        for dt in kiln.clock.fixed_steps(60):
            self.world.step(dt)
        start = time.perf_counter()
        while self.fast and time.perf_counter() - start < FAST:
            self.world.step(1 / 60)

    def draw(self):
        world = self.world
        pop, f = world.pop, world.forager
        with kiln.style():
            kiln.enable_alpha_blending()
            kiln.enable_blend_mode(BlendMode.ADD)
            food = pop.pos[world.food]
            kiln.circles(food, np.full(len(food), 7.0), (*FOOD_COLOR, 40))
            kiln.enable_alpha_blending()
            kiln.circles(food, np.full(len(food), 3.0), (*FOOD_COLOR, 230))
            # The best forager so far this generation, with its rays: green toward food,
            # red toward hunters, as long as they reach and as bright as what they see.
            best = int(np.argmax(world.score))
            ways = world.ways[best]  # as they were cast, before the brain turned it
            sees = world.inputs[best]
            start = np.repeat(pop.pos[best][None], RAYS, axis=0)
            kiln.set_line_width(1)
            kiln.lines(start, start + ways * REACH, (*ASH, 26))
            for block, color in ((sees[:RAYS], FOOD_COLOR), (sees[RAYS:], EMBER)):
                hit = block > 0
                if hit.any():
                    ends = start[hit] + ways[hit] * (REACH * (1 - block[hit]))[:, None]
                    kiln.set_line_width(2)
                    kiln.lines(start[hit], ends, with_alpha(np.tile(color, (hit.sum(), 1)), 200))
            # Foragers: a short tail along their heading, and a body as gold as their score.
            v = pop.vel[f]
            tail = pop.pos[f] - v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9) * 7
            top = max(world.score.max(), 1.0)
            shade = np.clip(world.score / top, 0, 1)
            colors = glaze("gold", 1.0 - shade)
            kiln.set_line_width(2)
            kiln.lines(tail, pop.pos[f], with_alpha(colors, 120))
            kiln.circles(pop.pos[f], 3.2 + 1.5 * shade, with_alpha(colors, 235))
            kiln.set_color(*ASH, 220)
            kiln.set_line_width(1.5)
            kiln.no_fill()
            kiln.circle(*pop.pos[best], 9)
            kiln.fill()
            # Hunters: red coals in a glow, dimmer while they rest after a catch.
            at = pop.pos[world.hunter]
            awake = pop.rest[world.hunter] <= 0
            kiln.enable_blend_mode(BlendMode.ADD)
            for grow, alpha in ((3.0, 18), (1.8, 40)):
                kiln.circles(at, 8 * grow, with_alpha(heat(0.3 + 0.1 * awake), alpha))
            kiln.enable_alpha_blending()
            kiln.circles(at, 8, with_alpha(heat(0.38), 255))
            kiln.circles(at, 3.6, with_alpha(heat(0.5 + 0.25 * awake), 255))
        self.draw_panel()
        if self.caption:
            with kiln.style():
                kiln.enable_alpha_blending()
                kiln.set_color(*CLAY, 200)
                kiln.rect(0, H - 76, ARENA[0], 76)
            caption(
                "Neuroevolution",
                f"{N_FORAGERS} foragers, generation {world.generation + 1}: 16 ray readings "
                "in, 12 hidden, 2 out; weights evolved, never trained",
                "after Montana & Davis (1989) and John Holland (1975)",
            )

    def draw_panel(self):
        """The panel to the right: the generation's clock and the fitness graph."""
        world = self.world
        x, w = ARENA[0] + 24, W - ARENA[0] - 48
        with kiln.style():
            kiln.enable_alpha_blending()
            kiln.set_color(*PANEL)
            kiln.rect(ARENA[0], 0, W - ARENA[0], H)
            kiln.set_color(*ASH, 40)
            kiln.line(ARENA[0], 0, ARENA[0], H)
            kiln.set_color(*ASH, 220)
            kiln.draw_bitmap_string(f"GENERATION {world.generation + 1}", x, 32)
            kiln.set_color(*ASH, 40)
            kiln.rect(x, 44, w, 4)
            kiln.set_color(*EMBER, 220)
            kiln.rect(x, 44, w * world.time / GENERATION, 4)
            kiln.set_color(*ASH, 130)
            now = f"this one: best {world.score.max():g}, mean {world.score.mean():.1f}"
            kiln.draw_bitmap_string(now, x, 68)
            kiln.set_color(*ASH, 220)
            kiln.draw_bitmap_string("FITNESS", x, 112)
            self.draw_graph(x, 124, w, 300)
            kiln.set_color(*GOLD)
            kiln.draw_bitmap_string("best", x, 450)
            kiln.set_color(*ASH, 170)
            kiln.draw_bitmap_string("mean", x + 60, 450)
            kiln.set_color(*ASH, 130)
            legend = (
                "food, eaten: +1",
                "caught by a hunter: -2",
                "rays: green food, red hunters",
                "ringed: the best this generation",
                "",
                f"f fast-forward{' (on)' if self.fast else ''}",
                "space pause  h caption",
            )
            for i, line in enumerate(legend):
                kiln.draw_bitmap_string(line, x, H - 132 + 16 * i)

    def draw_graph(self, x, y, w, h):
        """The best (gold) and mean (ash) score of every generation that has ended."""
        kiln.set_color(*ASH, 24)
        kiln.rect(x, y, w, h)
        history = np.array(self.world.history).reshape(-1, 2)
        if len(history) < 2:
            kiln.set_color(*ASH, 110)
            kiln.draw_bitmap_string("one point per generation", x + 8, y + h / 2)
            return
        top = max(history.max(), 1.0) * 1.1
        low = min(history.min(), 0.0)
        t = np.linspace(x, x + w, len(history))
        kiln.set_color(*ASH, 50)
        zero = y + h - (0 - low) / (top - low) * h
        kiln.line(x, zero, x + w, zero)
        for series, color in ((history[:, 1], (*ASH, 170)), (history[:, 0], (*GOLD, 240))):
            pts = np.column_stack([t, y + h - (series - low) / (top - low) * h])
            kiln.set_line_width(2)
            kiln.lines(pts[:-1], pts[1:], color)
        kiln.set_color(*ASH, 110)
        kiln.draw_bitmap_string(f"{top / 1.1:.0f}", x + w - 24, y + 14)
        done = f"{len(history)} generations"
        kiln.draw_bitmap_string(done, x + w - 8 * len(done), y + h + 18)

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("h"):
            self.caption = not self.caption
        elif key == ord("f"):
            self.fast = not self.fast


if __name__ == "__main__":
    run_example(Neuroevolution(), W, H, "Neuroevolution")
