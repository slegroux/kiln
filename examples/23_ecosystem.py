"""Meadow: grazers live, breed and die on a field of moss, and their traits drift.

The moss is an ``agents.Field`` that grows back where it was eaten and creeps a little.
Its cap is a fertility map, one per cell (``cap=fertility``), so it grows thickest on
fertile patches, which wander slowly with the seasons. Every grazer
carries genes (an ``agents.Genome``) for three traits: its size, its top speed and how
far it sees. It looks for thicker moss half a sight and a sight away, crosses bare ground
fast and slows to graze where the moss is thick, eating a share of what is under it,
more for a bigger mouth. Eating fills its ``energy``; living costs it
(``agents.metabolize``), more for a big body, a fast pace and long sight. A grazer with
energy to spare has a child (``agents.reproduce``), which gets a share of it and its
parent's genes, mutated. One that starves or grows old dies (``agents.die``), and its body
feeds the moss. Nobody chooses the traits: the ones that keep grazers fed spread, and the
histograms at the right show them drifting from where they started.

Press P to let predators in: hunters, a second kind in the same population, with the
same genes scaled up. They chase the grazers they see and eat the smaller ones they
catch, and breed and starve by the same rules, breeding less as their numbers near a
cap. Grazers that see a hunter run from it, so with hunters about, speed pays its way:
watch it climb. Size climbs with or without them: a grazer bites a share of the moss
under it, more for a bigger mouth, while a big body costs less than its size.

Both kinds are one class, ``Creature``, and its ``step`` says what one creature does: a
grazer heads for the moss it saw and runs from the nearest hunter it sees, a hunter
chases the nearest grazer it sees or prowls, and both meander, by random numbers of their
own, and keep inside the walls. What the step can't read is found over the arrays before
the run and kept in the creature's fields: its traits, from its genes, and what it sees of
the moss, which is a field of the world rather than of the creatures. Eating, paying for
living, dying and breeding stay array code between runs, since they change other
creatures and the population's size.

The meadow is walled (``FieldEdge.CLOSED``, with ``agents.contain``) rather than wrapped,
because ``pop.sense`` does not wrap: in a walled world a hunter sees everything near it,
and the moss and the agents end at the same edge.

Each grazer is drawn as big as it is and coloured by its speed, from deep amber for slow
to pale gold for fast, with a faint whisker as long as its sight. The steps run at a
fixed 60 a second through ``kiln.clock.fixed_steps``, so it lives the same at any frame rate.

Keys    p hunters in or out   space pause   h caption   esc quit

Run: uv run python examples/23_ecosystem.py [--frames N]
"""

import math

import numpy as np
from _common import run_example
from _kiln_touch import ASH, EMBER, caption, glaze, heat, with_alpha

import kiln
from kiln import Blend, agents

W, H = 1280, 800
WORLD = (1000, 800)  # the meadow; the panel of histograms is to its right
GRAZER, HUNTER = 0, 1  # indices into the population's kinds
GENES = {"size": (2.0, 7.0), "speed": (20.0, 110.0), "sight": (8.0, 70.0)}
N_GRAZERS = 600  # to start with
CELL = 8  # points per moss cell
REGROW = 0.1  # how fast the moss grows back, per second
CREEP = 30.0  # how fast it spreads, in points squared per second
PATCHES = 0.008  # how often fertile patches come, per point
SEASONS = 0.02  # how fast they wander
MARGIN = 30  # how near a wall agents start to turn back
WALL = np.subtract(WORLD, MARGIN)

# Grazers. Energy is in moss: a full cell holds 1.
BITE = 0.4  # the share of the moss under it a grazer eats per second, per point of size
LIVE = 0.085  # energy per second to be alive, times size ** 0.85: big bodies run leaner
MOVE = 5e-6  # energy per second per point of size per (point per second) squared
LOOK = 6e-4  # energy per second per point of sight
BREED = 0.5  # energy per point of size a grazer needs to have a child
SHARE = 0.4  # the share of its energy a child gets
BODY = 0.15  # moss a body leaves, per point of size
LIFESPAN = 90.0  # how long a grazer lives if nothing else kills it, on average, seconds
MUTATION, SIGMA = 0.1, 0.06  # the odds each gene changes at birth, and by how much
FORAGE = 3.0  # how hard a grazer steers to the thickest moss it sees
GRAZE = 0.5  # moss under it at which a grazer stops to eat
SPACE = 9.0  # how close grazers come to each other
FEAR = 3.0  # how hard a grazer runs from a hunter it sees
WANDER = 40.0  # how hard every creature meanders

# Hunters: bigger and hungrier, and their traits are the grazers' scaled up.
N_HUNTERS = 36  # let in at a time: a pack nearly as big as the meadow feeds
# The most hunters the meadow feeds. A hunter ready to breed does so with odds
# 1 - hunters / HUNTER_CAP: a logistic birth rule, like the shoal's CAP in example 17, so
# the pack levels off below the cap instead of booming and crashing.
HUNTER_CAP = 40
HUNTER_SIZE, HUNTER_SPEED, HUNTER_SIGHT = 1.8, 1.05, 1.6
CHASE = 3.0
MEAT = 0.5  # energy a hunter gets from a grazer, per point of the grazer's size
HUNTER_LIVE = 0.035  # as LIVE
HUNTER_BREED = 2.5  # per point of size
FULL = 3.0  # seconds a hunter rests after eating

SENSE = GENES["sight"][1] * HUNTER_SIGHT  # the widest anyone looks, for pop.sense
BOUNDS = ((0, 0), WORLD)  # the meadow's walls, for contain
# By kind, grazer then hunter: how its genes scale to its traits, and what living costs.
SCALES = np.array([[1.0, 1.0, 1.0], [HUNTER_SIZE, HUNTER_SPEED, HUNTER_SIGHT]])
LIVES = np.array([LIVE, HUNTER_LIVE])
BREEDS = np.array([BREED, HUNTER_BREED])
LIFESPANS = np.array([LIFESPAN, 2 * LIFESPAN])

# The look.
GROUND = (14, 12, 11)  # bare earth
PANEL = (22, 19, 17)
MOSS = (96, 148, 92)  # the colour of a thick patch
GOLD = (212, 162, 72)
BINS = 24  # bars per histogram
CENTERS = (np.arange(BINS) + 0.5) / BINS
HISTORY, HISTORY_EVERY = 240, 30  # points on the population chart, steps between them
LEGEND = (
    "radius: size",
    "colour: speed",
    "whisker: sight",
    "red dashes: at the start",
    "p hunters  space pause",
)


class Creature(agents.Agent):
    kinds = ("grazer", "hunter")
    energy: float = 1.0  # in moss: a full cell holds 1
    age: float = 0.0
    lifespan: float = LIFESPAN
    full: float = 0.0  # seconds a hunter still rests after eating
    # Its traits, from its genes, found before every run (the genes are the Genome's).
    size: float = 4.5
    speed: float = 65.0
    sight: float = 39.0
    # What it sees of the moss, found before every run: the moss under it, and the way
    # to the thickest it sees ahead and to either side.
    here: float = 0.0
    aim_x: float = 1.0
    aim_y: float = 0.0

    def step(self, dt):
        """A grazer forages and runs from hunters; a hunter chases or prowls. Both move."""
        v = math.sqrt(self.vel[0] * self.vel[0] + self.vel[1] * self.vel[1])
        hx, hy = 1.0, 0.0  # its heading; a still creature faces right
        if v > 1e-6:
            hx, hy = self.vel[0] / max(v, 1e-9), self.vel[1] / max(v, 1e-9)
        # The nearest creature of the other kind it sees: a grazer's hunter, a hunter's prey.
        near, tx, ty, tvx, tvy = math.inf, 0.0, 0.0, 0.0, 0.0
        for other in self.neighbours:
            if other.kind != self.kind and other.distance < near:
                near = other.distance
                tx, ty = other.pos[0], other.pos[1]
                tvx, tvy = other.vel[0], other.vel[1]
        wx, wy = agents.wander(self, WANDER)
        if self.kind == GRAZER:
            # Cross bare ground at full speed toward the moss it saw, and slow to a stop
            # on thick moss; keep a little clear of the others; run from a hunter it sees.
            pace = self.speed * min(max(1.0 - self.here / GRAZE, 0.15), 1.0)
            sx, sy = agents.separate(self, SPACE)
            ax = FORAGE * (self.aim_x * pace - self.vel[0]) + wx + 2.0 * sx
            ay = FORAGE * (self.aim_y * pace - self.vel[1]) + wy + 2.0 * sy
            if near < self.sight:
                fx, fy = agents.flee(self, (tx, ty), self.speed)
                ax += FEAR * fx
                ay += FEAR * fy
        elif near < self.sight and self.full <= 0:  # a hunter that sees prey, and is hungry
            cx, cy = agents.pursue(self, (tx, ty), (tvx, tvy), self.speed, max_lead=1.0)
            ax, ay = wx + CHASE * cx, wy + CHASE * cy
        else:  # a hunter prowls at half its speed
            ax = wx + 0.5 * (hx * self.speed * 0.5 - self.vel[0])
            ay = wy + 0.5 * (hy * self.speed * 0.5 - self.vel[1])
        kx, ky = agents.contain(self, BOUNDS, MARGIN, self.speed)
        self.vel[0] += (ax + 3.0 * kx) * dt
        self.vel[1] += (ay + 3.0 * ky) * dt
        v = math.sqrt(self.vel[0] * self.vel[0] + self.vel[1] * self.vel[1])
        if v > self.speed:
            self.vel[0] *= self.speed / v
            self.vel[1] *= self.speed / v
        self.pos[0] += self.vel[0] * dt
        self.pos[1] += self.vel[1] * dt


class World:
    """The meadow and everything living on it, without a window."""

    def __init__(self, seed=23, grazers=N_GRAZERS):
        self.rng = np.random.default_rng(seed)
        # How fertile the ground is: the moss's cap, cell by cell, which it grows back up
        # to (or fades down to, where a body fed barren ground). The fertile patches
        # wander with the seasons, so the grazers must keep finding new ones.
        nx, ny = WORLD[0] // CELL, WORLD[1] // CELL
        x = (np.arange(nx)[:, None] + 0.5) * CELL * PATCHES + seed
        y = (np.arange(ny)[None, :] + 0.5) * CELL * PATCHES
        self._xy = np.broadcast_arrays(x, y)
        self.fertile = np.empty((nx, ny))
        self.time = 0.0
        self.seasons()
        self.moss = agents.Field(
            (nx, ny),
            WORLD,
            diffusion=CREEP,
            regrowth=REGROW,
            cap=self.fertile,
            edge=agents.FieldEdge.CLOSED,
        )
        self.moss.values[:] = self.fertile
        heading = self.rng.uniform(0, 2 * np.pi, grazers)
        self.pop = Creature.population(
            grazers,
            pos=self.rng.uniform(MARGIN, np.subtract(WORLD, MARGIN), (grazers, 2)),
            vel=np.column_stack([np.cos(heading), np.sin(heading)]) * 30,
            energy=self.rng.uniform(0.5, 1.5, grazers),
            age=np.zeros(grazers),
            lifespan=self.rng.exponential(LIFESPAN, grazers),
        )
        self.genome = agents.Genome(self.pop, GENES)
        self.genome.randomize(self.rng)
        self.start = self.pop.genome.copy()  # for the dashes on the histograms
        self.steps = 0
        self.born = self.died = self.eaten = 0
        self.hunting = False  # whether hunters are let in
        self.history = np.zeros((0, 2))  # grazers and hunters, every HISTORY_EVERY steps

    def seasons(self):
        """Moves the fertile patches on: a smooth noise over the meadow, drifting in time."""
        x, y = self._xy
        t = np.clip((kiln.noise(x, y, np.full(x.shape, self.time * SEASONS)) - 0.4) / 0.35, 0, 1)
        self.fertile[:] = 0.05 + 0.95 * t * t * (3 - 2 * t)

    def traits(self):
        """Every creature's size, top speed and sight, hunters scaled up from their genes.

        Kept in the creatures' fields, for the step, and returned.
        """
        pop = self.pop
        scale = SCALES[pop.kind]
        for column, name in enumerate(GENES):
            getattr(pop, name)[:] = self.genome.trait(name) * scale[:, column]
        return pop.size, pop.speed, pop.sight

    def let_hunters_in(self):
        """Hunters come in at the walls, with fresh genes and energy to start."""
        self.hunting = True
        k = N_HUNTERS
        side = self.rng.uniform(MARGIN, np.subtract(WORLD, MARGIN), (k, 2))
        side[: k // 2, 0] = MARGIN
        side[k // 2 :, 0] = WORLD[0] - MARGIN
        self.pop.spawn(
            k,
            kind="hunter",
            pos=side,
            energy=HUNTER_BREED * GENES["size"][1] * 0.5,
            genome=self.rng.random((k, self.genome.gene_count)),
            lifespan=self.rng.exponential(LIFESPAN * 2, k),
        )

    def drive_hunters_out(self):
        self.hunting = False
        self.pop.kill(self.pop.kind == HUNTER)

    def look(self):
        """What every creature sees of the moss, kept in its fields for the step.

        The moss is a field of the world, which a step can't sample, so it is read here,
        over the arrays, before the run: the moss under each creature (``here``), and the
        way to the thickest it sees ahead and to either side, half a sight and a sight
        away (``aim_x``, ``aim_y``), if that is thicker than the moss here.
        """
        pop = self.pop
        v = np.linalg.norm(pop.vel, axis=1, keepdims=True)
        heading = pop.vel / np.maximum(v, 1e-9)
        heading[v[:, 0] <= 1e-6] = (1.0, 0.0)  # a still creature faces right
        here = self.moss.sample(pop.pos)
        best = here + 0.1
        aim = heading.copy()
        for turn in (-0.8, 0.0, 0.8):
            c, s = np.cos(turn), np.sin(turn)
            way = heading @ np.array([[c, s], [-s, c]])
            for reach in (0.5, 1.0):
                probe = pop.pos + way * (reach * pop.sight)[:, None]
                seen = self.moss.sample(probe)
                seen[((probe < MARGIN) | (probe > WALL)).any(axis=1)] = -1.0  # not past a wall
                better = seen > best
                best[better] = seen[better]
                aim[better] = way[better]
        pop.here[:] = here
        pop.aim_x[:], pop.aim_y[:] = aim.T

    def step(self, dt):
        pop = self.pop
        size, speed, sight = self.traits()
        hunter = pop.kind == HUNTER
        grazer = ~hunter
        pop.sense(SENSE if hunter.any() else SPACE)
        self.look()
        Creature.run(pop, dt, rng=self.rng)  # every creature's step, compiled
        self.moss.step(dt)
        if self.steps % 10 == 0:
            self.seasons()
            self.moss.cap = self.fertile  # the field keeps a copy, so give it the new one
        # Eat: grazers bite the moss, hunters catch the grazers they reach.
        bite = BITE * size[grazer] * self.moss.sample(pop.pos[grazer]) * dt
        pop.energy[grazer] += self.moss.take(pop.pos[grazer], bite)
        caught = np.zeros(len(pop), bool)
        if hunter.any():
            # A hunter catches a grazer it touches, if the grazer is smaller than it: the
            # nearest it sensed, at the distance between them now that both have moved.
            prey = pop.senses.nearest_of("grazer")[0]
            near = np.maximum(prey, 0)
            dist = np.linalg.norm(pop.pos[near] - pop.pos, axis=1)
            dist[prey < 0] = np.inf  # it sees no grazer
            other = size[near]
            reach = hunter & (pop.full <= 0) & (dist < size + other) & (other < size)
            hunters = np.flatnonzero(reach)
            eaten, first = np.unique(prey[hunters], return_index=True)
            hunters = hunters[first]  # a grazer feeds the first hunter to reach it
            pop.energy[hunters] += MEAT * size[eaten]
            pop.full[hunters] = FULL
            caught[eaten] = True
            self.eaten += len(eaten)
        pop.full -= dt
        pop.age += dt
        # Pay for living: a body, a pace and a pair of eyes.
        moving = np.einsum("ij,ij->i", pop.vel, pop.vel)
        cost = LIVES[pop.kind] * size**0.85 + MOVE * size * moving + LOOK * sight
        agents.metabolize(pop, dt, cost)
        # Die of hunger, old age or a hunter; a body that is not eaten feeds the moss.
        dead = caught | (pop.energy <= 0) | (pop.age > pop.lifespan)
        body = BODY * size * ~caught
        self.died += len(agents.die(pop, dead, leave=self.moss, amount=body))
        # Breed with energy to spare.
        size, hunter = size[~dead], hunter[~dead]
        ready = pop.energy > BREEDS[pop.kind] * size
        # Hunters breed less as they near their cap (the logistic rule above).
        room = 1.0 - hunter.sum() / HUNTER_CAP
        ready &= ~hunter | (self.rng.random(len(pop)) < room)
        children = agents.reproduce(
            pop, ready, rng=self.rng, share=SHARE, mutation=MUTATION, sigma=SIGMA, spread=3.0
        )
        pop.lifespan[children] = self.rng.exponential(LIFESPANS[pop.kind[children]])
        if self.hunting and not (pop.kind == HUNTER).any():
            self.let_hunters_in()  # a pack that died out is followed by another
        self.born += len(children)
        self.time += dt
        self.steps += 1
        if self.steps % HISTORY_EVERY == 0:  # a point on the population chart
            k = int((pop.kind == HUNTER).sum())
            row = [[len(pop) - k, k]]
            self.history = np.concatenate([self.history, row])[-HISTORY:]

    def run(self, steps, *, hunters_at=None):
        """Runs ``steps`` steps of 1/60 s headless, letting hunters in at step ``hunters_at``."""
        for i in range(steps):
            if i == hunters_at:
                self.let_hunters_in()
            self.step(1 / 60)


class Ecosystem(kiln.App):
    def setup(self):
        kiln.window.title = "Meadow"
        kiln.clock.target_fps = 60
        kiln.window.background = GROUND
        self.world = World()
        self.paused = False
        self.caption = True

    def update(self):
        world = self.world
        for dt in kiln.clock.fixed_steps(60):
            if self.paused:
                continue
            world.step(dt)

    def draw(self):
        world = self.world
        pop = world.pop
        size, speed, sight = world.traits()
        grazer = pop.kind == GRAZER
        hunter = ~grazer
        with kiln.style():
            kiln.blend(Blend.ALPHA)
            kiln.tint(*MOSS)
            world.moss.draw(0, 0)  # one texture, smoothed: thick moss bright, bare ground dark
            # Each grazer's sight: a faint whisker as long as it sees, along its heading.
            v = np.linalg.norm(pop.vel, axis=1, keepdims=True)
            heading = pop.vel / np.maximum(v, 1e-9)
            tips = pop.pos + heading * sight[:, None]
            kiln.stroke(width=1)
            kiln.lines(pop.pos[grazer], tips[grazer], (*ASH, 44))
            # Grazers: as big as they are, deep amber when slow and pale gold when fast.
            fast = world.genome["speed"]
            kiln.circles(pop.pos[grazer], size[grazer], with_alpha(swift(fast[grazer]), 240))
            if hunter.any():
                # Hunters: red coals in a glow, brighter while hungry.
                at, r = pop.pos[hunter], size[hunter]
                hungry = pop.full[hunter] <= 0
                kiln.blend(Blend.ADD)
                for grow, alpha in ((3.0, 16), (1.8, 36)):
                    kiln.circles(at, r * grow, with_alpha(heat(0.3 + 0.1 * hungry), alpha))
                kiln.blend(Blend.ALPHA)
                kiln.circles(at, r, with_alpha(heat(0.38), 255))
                kiln.circles(at, r * 0.45, with_alpha(heat(0.6 + 0.2 * hungry), 255))
        self.draw_panel()
        if self.caption:
            with kiln.style():
                kiln.blend(Blend.ALPHA)
                kiln.fill(*GROUND, 200)
                kiln.rect(0, H - 76, WORLD[0], 76)
            hunters = int(hunter.sum())
            caption(
                "Meadow",
                f"{int(grazer.sum()):,} grazers, {hunters} hunters: genes for size, speed and "
                "sight, handed down with mutation",
                "after John Holland (1975) and Larry Yaeger's PolyWorld (1994)",
            )

    def draw_panel(self):
        """The panel to the right: the population over time, and a histogram per trait."""
        world = self.world
        x, w = WORLD[0] + 24, W - WORLD[0] - 48
        with kiln.style():
            kiln.blend(Blend.ALPHA)
            kiln.fill(*PANEL)
            kiln.rect(WORLD[0], 0, W - WORLD[0], H)
            kiln.fill(*ASH, 40)
            kiln.line(WORLD[0], 0, WORLD[0], H)
            y = 28
            label(x, y, "POPULATION", f"{world.time / 60:.1f} min")
            self.draw_history(x, y + 12, w, 80)
            y += 130
            grazer = world.pop.kind == GRAZER
            genes = world.pop.genome[grazer]
            start = world.start
            for column, (name, (lo, hi)) in enumerate(GENES.items()):
                unit = "pt/s" if name == "speed" else "pt"
                label(x, y, name.upper(), f"{lo:g}-{hi:g} {unit}")
                color = with_alpha(swift(CENTERS), 230) if name == "speed" else (*ASH, 150)
                histogram(x, y + 12, w, 70, genes[:, column], start[:, column], color)
                y += 130
            kiln.fill(*ASH, 130)
            for i, line in enumerate(LEGEND):
                kiln.text(line, x, H - 92 + 14 * i)

    def draw_history(self, x, y, w, h):
        """Grazers (gold) and hunters (ember, ten times taller) over the last minutes."""
        kiln.fill(*ASH, 30)
        kiln.rect(x, y, w, h)
        history = self.world.history
        if len(history) < 2:
            return
        counts = history * (1, 10)
        top = max(counts.max(), 1.0)
        t = np.linspace(x, x + w, HISTORY)[-len(counts) :]
        for series, color in ((counts[:, 0], GOLD), (counts[:, 1], EMBER)):
            pts = np.column_stack([t, y + h - series / top * (h - 4)])
            kiln.stroke(width=1.5)
            kiln.lines(pts[:-1], pts[1:], (*color, 230))
        grazers, hunters = history[-1]
        kiln.fill(*GOLD)
        kiln.text(f"{int(grazers):,} grazers", x, y + h + 16)
        kiln.fill(*EMBER)
        kiln.text(f"{int(hunters)} hunters x10", x + w - 104, y + h + 16)

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("h"):
            self.caption = not self.caption
        elif key == ord("p"):
            if self.world.hunting:
                self.world.drive_hunters_out()
            else:
                self.world.let_hunters_in()


def swift(gene):
    """The colour of a speed gene: deep amber for slow, pale gold for fast, as (n, 3)."""
    return glaze("gold", 1.0 - np.asarray(gene))


def label(x, y, name, detail):
    """A histogram's title on the left and its range on the right."""
    kiln.fill(*ASH, 220)
    kiln.text(name, x, y)
    kiln.fill(*ASH, 120)
    kiln.text(detail, x + W - WORLD[0] - 48 - 8 * len(detail), y)


def histogram(x, y, w, h, genes, start, color):
    """Bars of the genes now, dashes where they started, and a mark under each mean."""
    now = np.histogram(genes, BINS, (0.0, 1.0))[0]
    was = np.histogram(start, BINS, (0.0, 1.0))[0]
    top = max(now.max(), was.max(), 1)
    step = w / BINS
    left = x + np.arange(BINS) * step
    tall = now / top * h
    corner = np.column_stack([left, y + h - tall])
    kiln.rects(corner, np.column_stack([np.full(BINS, step - 1), tall]), color)
    ghost = np.column_stack([left, y + h - was / top * h])
    kiln.stroke(width=1.5)
    kiln.lines(ghost, ghost + (step - 1, 0), (*EMBER, 170))
    kiln.fill(*ASH, 60)
    kiln.line(x, y + h + 1, x + w, y + h + 1)
    means = ((start.mean(), 90), (genes.mean(), 255)) if len(genes) else ((start.mean(), 90),)
    for mean, alpha in means:
        m = x + mean * w
        kiln.fill(*EMBER, alpha)
        kiln.triangle(m, y + h + 3, m - 4, y + h + 10, m + 4, y + h + 10)


if __name__ == "__main__":
    run_example(Ecosystem(), W, H, "Meadow")
