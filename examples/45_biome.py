"""Biome: four species, one world, and they meet only through the fields.

Slime mould, a flock of boids, a colony of termites and a soup of primordial particles share
a window. None of them sees another: each reads and writes the world's fields, and the
fields do the rest.

- ``nutrient`` is made by the primordial particles alone: each leaves a little where it is,
  and more where it is crowded, inside a colony. It spreads and fades. The slime mould and the
  boids eat it.
- ``oxygen`` grows back everywhere, slowly. Boids breathe it (``Field.take``); a boid that
  finds the air thin slows down.
- ``scent`` is the Physarum trail: every mould agent leaves some, and sniffs for it ahead
  (``agents.sniff``), with the nutrient smelling like trail. So the net grows toward the
  primordial colonies and thickens where it has eaten.
- ``walls`` is permeability, 1 open ground and 0 solid. The termites close the ground under
  them, and it opens again by itself. Everyone else keeps out of the walls
  (``agents.blocked``); the termites ignore them.

Each species keeps its own rule: the mould follows Jones (2010), the boids Reynolds (1987),
the termites Resnick (1994) and the particles Schmickl, Stefanec and Crailsheim (2016), as
in examples 42 to 44 and 16. Spike trains nudge, and never steer: a termite quickens and
flashes when its train fires (``agents.heard``), and the mould lays more trail. The boids
live on: a hungry one climbs the nutrient, a breathless one slows, and nobody dies.

Each species is a class, and its ``step`` says what one of them does, with the fields passed
to ``run``: it senses (``oxygen.sample``, ``nutrient.gradient``, ``agents.sniff``), moves
round the walls and eats or marks (``nutrient.take``, ``scent.deposit``), and Kiln compiles
it and runs it for every agent. The world's own passes stay calls on the world, in
``World.step``: the spike trains' levels (``heard``), what the mould smells (built from
``scent`` and ``nutrient``), who is near whom (``pop.sense``) and every field's step. The
species run one after another, mould, boids, particles, termites, and each one's eating and
marking show to the next one, not to itself.

The world steps at a fixed 40 a second, one step a frame, so a run is the same at any speed.
``--bench`` prints, once, the milliseconds each species' run and the fields take in a step.

Keys    space pause   r start again   h caption   1 mould   2 boids   3 particles   4 termites

Run: uv run python examples/45_biome.py [--frames N] [--still PATH] [--bench]
"""

import math
import sys
import time

import numpy as np
from _common import run_example, spike_trains
from _kiln_touch import ASH, caption, with_alpha

import kiln
from kiln import Blend, agents

W, H = 1280, 720
FINE = (512, 288)  # the trail's cells: 2.5 points each
GRID = (256, 144)  # the other fields' cells: 5 points each
GROUND = (6, 7, 10)  # open ground: near black, so the fields read as light
DT = 1 / 40  # one step a frame, in seconds
SPIKE_SECONDS = 1200.0  # the length of the spike trains

# Slime mould: the trail, after Jones (2010).
MOULD = 100_000  # a multiple of TRAINS
TRAINS = 100  # the mould's spike trains: agent i listens to train i % TRAINS
SPEED = 150.0  # points per second: a cell a step
ANGLE = np.pi / 4  # how far to either side the sensors look
REACH = 22.5  # how far ahead they look
TURN = np.pi / 8  # how far an agent turns toward the strongest
DEPOSIT = 1.0  # the trail an agent leaves each step
LAY = 3.0  # and how many times more at the peak of a spike
EAT = 0.01  # the nutrient a mould agent takes each step
FEED = 150.0  # the trail a mould agent leaves for each unit of nutrient it took
SMELL = 30.0  # how much trail a unit of nutrient smells like
SCENT_DIFFUSION, SCENT_DECAY = 45.0, 6.0
SCENT_SCALE = 70.0  # the trail amount whose haze is drawn at 63% of its light
VEIN = (32.0, 58.0)  # the trail where a vein's edge starts, and where it is fully drawn
HAZE = 0.1  # how much of the trail under a vein's edge still shows, as haze

# Boids: three flocks, after Reynolds (1987).
FLOCKS, FLOCK = 3, 1000  # flocks, boids in each
SIGHT = 40.0  # how far a boid sees its neighbours
SPACE = 16.0  # the personal space it keeps
SEPARATE, ALIGN, COHERE, WANDER = 3.0, 1.5, 0.35, 60.0  # how hard each rule steers
CRUISE = 110.0  # points per second, with air to breathe
MAX_SPEED = 135.0  # the fastest a boid goes: under a cell a step
EASE = 4.0  # how fast a boid reaches the speed its air allows, per second
HUNT = 90.0  # how hard a hungry boid steers up the nutrient gradient
BITE = 0.05  # the nutrient a boid takes each step
GAIN = 0.18  # the energy a unit of nutrient gives
FULL = 1.0  # a full boid's energy
LIVE = 0.08  # the energy a boid burns each second, before its speed
BREATH = 0.016  # the oxygen a boid breathes each step
THIN = 0.5  # the oxygen in a cell under which a boid finds the air thin
WINDED = 0.3  # the share of its speed a boid keeps with no air at all
OXYGEN_REGROWTH, OXYGEN_DIFFUSION = 0.1, 60.0

# Primordial particles, after Schmickl, Stefanec and Crailsheim (2016).
PARTICLES = 4500
DENSITY = 0.08  # per unit of area, in the paper's units
UNIT = (DENSITY * W * H / PARTICLES) ** 0.5  # points per unit of the paper's world
RADIUS = 5.0 * UNIT  # the paper's reach of 5, in points
STRIDE = 0.67 * UNIT  # points a step
ALPHA = np.pi  # the turn every particle makes each step
BETA = np.radians(17)  # and the turn each neighbour adds
CROWD = 36  # neighbours at which a particle counts as inside a colony
MAKE, MAKE_CROWDED = 0.5, 5.0  # the nutrient a particle leaves each second, alone and in a colony
NUTRIENT_DIFFUSION, NUTRIENT_DECAY = 80.0, 0.15
NUTRIENT_SCALE = 1.4  # the nutrient drawn at 63% of its light
WAKE_SCALE = 2.2  # and the boids' wake
WAKE_DIFFUSION, WAKE_DECAY = 70.0, 1.6  # the wake is only drawn: nobody senses it
# What each field glows, as red, green and blue light. Light adds up and saturates toward
# white (``Field.draw`` of three channels), so where the species meet the picture runs hot.
OCHRE = (1.7, 0.9, 0.34)  # the mould's trail
TEAL = (0.04, 0.4, 0.38)  # nutrient
ICE = (0.42, 0.52, 0.64)  # the boids' wake
INDIGO = (0.05, 0.07, 0.22)  # air gone thin
MOSS = (0.75, 1.35, 0.9)  # the particles' bodies
BODY = (1.5, 2.8)  # the bodies' field where a body's edge starts, and where it is fully drawn
BODY_DIFFUSION, BODY_DECAY = 4.0, 2.5  # it is only drawn: it holds where particles keep being
COLOURS = np.array([INDIGO, TEAL, OCHRE, ICE, MOSS])  # the glow's layers, in order
FLOCK_SPREAD = 130.0  # how far a flock starts spread over the world, points

# Termites: after Resnick (1994).
TERMITES = 131
TERMITE_SPEED = 25.0
TERMITE_WANDER = 40.0
TAKE = 0.25  # the permeability a termite closes in the cell it stands in, each step
REGROWTH = 0.3  # how fast the ground opens again, per second
BOOST = 2.5  # how much faster a termite goes at the peak of a spike
HOLD = 0.35  # seconds a spike takes to fall to 1/e


class Mould(agents.Agent):
    """One agent of the mould: smells the trail and the nutrient ahead, turns, moves, eats.

    ``step`` gets the step ``dt``, ``smell`` (what it sniffs), ``walls``, ``nutrient`` (eaten),
    ``scent`` (the trail it lays) and ``levels`` (each spike train's level).
    """

    def step(self, dt, smell, walls, nutrient, scent, levels):
        lit = levels[self.id % TRAINS]  # how lit its spike train is, 0 to 1
        self.vel = agents.sniff(self, smell, ANGLE, REACH, TURN)  # keeps its speed
        mx, my = agents.blocked(self, walls, dt)  # round the walls, sliding along them
        # blocked returns the velocity unchanged, bit for bit, when nothing is in the way
        if mx != self.vel[0] or my != self.vel[1]:  # it met a wall
            norm = math.hypot(mx, my)
            if norm > 0.0:  # it heads off along the wall at full speed
                self.vel[0] = mx * (SPEED / norm)
                self.vel[1] = my * (SPEED / norm)
            else:  # boxed in: a random heading
                around = 2.0 * math.pi * self.random()
                self.vel[0] = SPEED * math.cos(around)
                self.vel[1] = SPEED * math.sin(around)
        self.pos[0] = (self.pos[0] + mx * dt) % W  # the world wraps round its edges
        self.pos[1] = (self.pos[1] + my * dt) % H
        ate = nutrient.take(self.pos, EAT)
        scent.deposit(self.pos, DEPOSIT * (1.0 + LAY * lit) + FEED * ate)


class Boid(agents.Agent):
    """One boid: flocks, climbs the nutrient when hungry, breathes, eats, burns, slows if winded.

    ``step`` gets the step ``dt``, ``nutrient`` (climbed and eaten), ``oxygen`` (breathed),
    ``walls`` and ``wake`` (the trail it leaves, only drawn).
    """

    energy: float = FULL
    air: float = 1.0  # how much air it has, 1 at THIN or more

    def step(self, dt, nutrient, oxygen, walls, wake):
        sx, sy = agents.separate(self, SPACE)
        ax, ay = agents.align(self, SIGHT)
        cx, cy = agents.cohere(self, SIGHT)
        wx, wy = agents.wander(self, WANDER)
        fx = SEPARATE * sx + ALIGN * ax + COHERE * cx + wx
        fy = SEPARATE * sy + ALIGN * ay + COHERE * cy + wy
        # A hungry boid steers up the nutrient gradient, the hungrier the harder.
        hunger = min(max(1.0 - self.energy / FULL, 0.0), 1.0)
        gx, gy = nutrient.gradient(self.pos)
        pull = HUNT * hunger / (math.hypot(gx, gy) + 1e-3)
        fx += pull * gx
        fy += pull * gy
        # Breathe, and eat. With thin air a boid's top speed falls toward WINDED of it.
        self.air = min(max(oxygen.sample(self.pos) / THIN, 0.0), 1.0)
        oxygen.take(self.pos, BREATH)
        got = nutrient.take(self.pos, BITE)
        speed = math.hypot(self.vel[0], self.vel[1])
        burn = (LIVE + 4e-6 * speed**2) * dt
        self.energy = min(max(self.energy + GAIN * got - burn, 0.0), FULL)
        top = CRUISE * (WINDED + (1.0 - WINDED) * self.air)
        self.vel[0] += fx * dt
        self.vel[1] += fy * dt
        speed = math.hypot(self.vel[0], self.vel[1])
        ease = 1.0 + min(EASE * dt, 1.0) * (top / max(speed, 1e-9) - 1.0)
        self.vel[0] *= ease
        self.vel[1] *= ease
        speed = math.hypot(self.vel[0], self.vel[1])
        if speed > MAX_SPEED:
            self.vel[0] *= MAX_SPEED / speed
            self.vel[1] *= MAX_SPEED / speed
        self.vel = agents.blocked(self, walls, dt)  # it keeps the slower velocity of a slide
        self.pos += self.vel * dt
        self.pos[0] %= W
        self.pos[1] %= H
        wake.deposit(self.pos, 1.0)


class Particle(agents.Agent):
    """One particle: turns by its neighbours, moves, and makes nutrient where crowded.

    ``step`` gets ``dt`` (1: a step of velocity is a step), ``walls``, ``nutrient`` (made) and
    ``body`` (where it keeps being, only drawn).
    """

    ghost: bool = False  # a copy across an edge, there only to be sensed: it does nothing

    def step(self, dt, walls, nutrient, body):
        if self.ghost:
            return
        crowd = 0
        for _ in self.neighbours:  # how many are within reach (``pop.sense(RADIUS)``)
            crowd += 1
        self.vel = agents.primordial(self, RADIUS, ALPHA, BETA)  # keeps its speed
        mx, my = agents.blocked(self, walls, dt)  # a step of velocity is a step: dt is 1
        # blocked returns the velocity unchanged, bit for bit, when nothing is in the way
        if mx != self.vel[0] or my != self.vel[1]:  # it met a wall
            norm = math.hypot(mx, my)
            if norm > 0.0:  # it heads off along the wall at full speed
                self.vel[0] = mx * (STRIDE / norm)
                self.vel[1] = my * (STRIDE / norm)
            else:  # boxed in: a random heading
                around = 2.0 * math.pi * self.random()
                self.vel[0] = STRIDE * math.cos(around)
                self.vel[1] = STRIDE * math.sin(around)
        self.pos[0] = (self.pos[0] + mx * dt) % W
        self.pos[1] = (self.pos[1] + my * dt) % H
        crowded = min(crowd / CROWD, 1.0)
        nutrient.deposit(self.pos, DT * (MAKE + (MAKE_CROWDED - MAKE) * crowded))
        body.deposit(self.pos, 1.0)


class Termite(agents.Agent):
    """One termite: meanders, quickens when its spike train fires, closes the ground under it.

    ``step`` gets ``dt``, ``levels`` (each termite's spike train level) and ``walls`` (closed).
    """

    def step(self, dt, levels, walls):
        gain = 1.0 + BOOST * levels[self.id]  # its train's level, 0 to 1
        wx, wy = agents.wander(self, TERMITE_WANDER)
        self.vel[0] += wx * dt
        self.vel[1] += wy * dt
        speed = math.hypot(self.vel[0], self.vel[1])
        if speed > 0.0:  # a push only turns it
            self.vel[0] *= TERMITE_SPEED / speed
            self.vel[1] *= TERMITE_SPEED / speed
        self.pos += self.vel * (dt * gain)
        self.pos[0] %= W
        self.pos[1] %= H
        walls.take(self.pos, TAKE)  # termites ignore the walls, and build them


def scatter(rng: np.random.Generator, kind: type, n: int, speed: float, **fields):
    """``n`` agents of ``kind`` spread over the world, each heading a random way at ``speed``."""
    around = rng.uniform(0, 2 * np.pi, n)
    return kind.population(
        n,
        pos=rng.uniform((0, 0), (W, H), (n, 2)),
        vel=speed * np.column_stack([np.cos(around), np.sin(around)]),
        **fields,
    )


def fine(coarse: np.ndarray) -> np.ndarray:
    """A coarse field's cells, each repeated over the two by two fine cells it covers."""
    return np.repeat(np.repeat(coarse, 2, axis=0), 2, axis=1)


def sensed(pop: agents.Population) -> agents.Population:
    """The particles, and after them a copy of each one within reach of an edge.

    The copy is shifted a window across, to where its neighbours on the far side can see it,
    so sensing this population gives the first ``len(pop)`` particles the neighbours they
    have on a wrapped world (``pop.sense`` itself does not wrap). The copies are ``ghost``
    particles: they are sensed and do nothing else.
    """
    pos, vel = [pop.pos], [pop.vel]
    for dx in (-W, 0, W):
        for dy in (-H, 0, H):
            if dx or dy:
                shifted = pop.pos + (dx, dy)
                near = (
                    (shifted[:, 0] > -RADIUS)
                    & (shifted[:, 0] < W + RADIUS)
                    & (shifted[:, 1] > -RADIUS)
                    & (shifted[:, 1] < H + RADIUS)
                )
                pos.append(shifted[near])
                vel.append(pop.vel[near])
    total = sum(len(p) for p in pos)
    copies = Particle.population(
        total, pos=np.vstack(pos), vel=np.vstack(vel), ghost=np.arange(total) >= len(pop)
    )
    copies.sense(RADIUS)
    return copies


class World:
    """The fields and the four species, and one step of them, with no window."""

    def __init__(self, seed: int = 45):
        self.rng = np.random.default_rng(seed)  # the same seed, the same biome
        rng = self.rng
        extent = (W, H)
        self.nutrient = agents.Field(
            GRID, extent, diffusion=NUTRIENT_DIFFUSION, decay=NUTRIENT_DECAY
        )
        self.oxygen = agents.Field(
            GRID, extent, diffusion=OXYGEN_DIFFUSION, regrowth=OXYGEN_REGROWTH, cap=1.0
        )
        self.oxygen.values[:] = 1.0
        self.scent = agents.Field(FINE, extent, diffusion=SCENT_DIFFUSION, decay=SCENT_DECAY)
        self.smell = agents.Field(FINE, extent)  # what the mould sniffs: scent and nutrient
        self.walls = agents.Field(GRID, extent, regrowth=REGROWTH, cap=1.0)
        self.walls.values[:] = 1.0
        self.shade = agents.Field(GRID, extent)  # what is drawn: how much of each cell is wall
        self.wake = agents.Field(FINE, extent, diffusion=WAKE_DIFFUSION, decay=WAKE_DECAY)
        self.light = agents.Field(FINE, extent, channels=3)  # every glowing field, as colour
        self.body = agents.Field(FINE, extent, diffusion=BODY_DIFFUSION, decay=BODY_DECAY)
        self.glow = np.zeros((*FINE, 5))  # the layers the light is mixed from
        self.mould = scatter(rng, Mould, MOULD, SPEED)
        self.flocks = [self.gather(FLOCK) for _ in range(FLOCKS)]
        self.particles = scatter(rng, Particle, PARTICLES, STRIDE)
        self.termites = scatter(rng, Termite, TERMITES, TERMITE_SPEED)
        self.mould_trains = spike_trains(rng, TRAINS, SPIKE_SECONDS)
        self.termite_trains = spike_trains(rng, TERMITES, SPIKE_SECONDS)
        self.time = 0.0
        self.level = np.zeros(TERMITES)  # how lit each termite's spike train is
        self.ms: dict[str, float] = {}  # the milliseconds each part of the last step took
        self._lap = time.perf_counter()

    def gather(self, n: int) -> agents.Population:
        """A flock of ``n`` boids in a patch of the world, all heading about the same way."""
        rng = self.rng
        around = rng.uniform(0, 2 * np.pi) + rng.normal(0.0, 0.3, n)
        spread = rng.normal(0.0, FLOCK_SPREAD, (n, 2))
        centre = rng.uniform((0, 0), (W, H))
        return Boid.population(
            n,
            pos=np.mod(centre + spread, (W, H)),  # wrapped, as a step wraps
            vel=CRUISE * np.column_stack([np.cos(around), np.sin(around)]),
            energy=rng.uniform(0.3, FULL, n),
        )

    @property
    def air(self) -> np.ndarray:
        """How much air each boid has, 1 at THIN or more: flock after flock."""
        return np.concatenate([flock.air for flock in self.flocks])

    def lap(self, name: str) -> None:
        """Adds the time since the last lap to ``name``."""
        now = time.perf_counter()
        self.ms[name] = self.ms.get(name, 0.0) + (now - self._lap) * 1e3
        self._lap = now

    def step(self) -> None:
        """One step: the mould, boids and particles move, the termites build, the fields change."""
        self.ms = {}
        self._lap = time.perf_counter()
        self.time += DT
        self.move()
        self.build()
        for field in (self.nutrient, self.oxygen, self.scent, self.walls, self.wake, self.body):
            field.step(DT)
        self.lap("fields")

    def move(self) -> None:
        """The three species that keep out of the walls move, eating and leaving what they do."""
        self.crawl()
        self.fly()
        self.drift()

    def crawl(self) -> None:
        """The mould: smells the trail and the nutrient ahead, turns, moves, eats, lays trail."""
        level = agents.heard(self.mould_trains, self.time % SPIKE_SECONDS, TRAINS, HOLD)
        self.smell.values[:] = self.scent.values + SMELL * fine(self.nutrient.values)
        self.lap("mould spikes")
        Mould.run(
            self.mould,
            DT,
            self.smell,
            self.walls,
            self.nutrient,
            self.scent,
            level,
            rng=self.rng,
        )
        self.lap("mould run")

    def fly(self) -> None:
        """The boids: flock, climb the nutrient when hungry, breathe, eat, burn."""
        for flock in self.flocks:
            flock.sense(SIGHT)
            self.lap("boid sense")
            Boid.run(flock, DT, self.nutrient, self.oxygen, self.walls, self.wake, rng=self.rng)
            self.lap("boid run")

    def drift(self) -> None:
        """The particles: turn by their neighbours, move, and make nutrient where crowded."""
        particles = self.particles
        copies = sensed(particles)
        self.lap("particle sense")
        # A step of velocity is a step, so dt is 1. The copies are dropped; the particles are
        # the first rows, and are all that is kept.
        Particle.run(copies, 1.0, self.walls, self.nutrient, self.body, rng=self.rng)
        particles.pos[:] = copies.pos[:PARTICLES]
        particles.vel[:] = copies.vel[:PARTICLES]
        self.lap("particle run")

    def build(self) -> None:
        """The termites: meander, quicken when their train fires, close the ground under them."""
        self.level = agents.heard(self.termite_trains, self.time % SPIKE_SECONDS, TERMITES, HOLD)
        Termite.run(self.termites, DT, self.level, self.walls, rng=self.rng)
        self.lap("termites")


def bench() -> None:
    """Prints the milliseconds a step takes, split by species. No window."""
    world = World()
    for _ in range(40):  # compiles the kernels and lets the fields form
        world.step()
    steps = []
    for _ in range(60):
        world.step()
        steps.append(world.ms)
    ms = {name: float(np.median([s[name] for s in steps])) for name in steps[0]}
    groups = {
        "mould": [name for name in ms if name.startswith("mould")],
        "boids": [name for name in ms if name.startswith("boid")],
        "particles": [name for name in ms if name.startswith("particle")],
        "termites": ["termites"],
        "fields": ["fields"],
    }
    split = ", ".join(f"{g} {sum(ms[n] for n in names):.2f}" for g, names in groups.items())
    print(
        f"{MOULD:,} mould, {FLOCKS * FLOCK:,} boids, {PARTICLES:,} particles, {TERMITES} termites:"
    )
    print(f"update, ms a step: {split}, total {sum(ms.values()):.2f}")
    print("  " + ", ".join(f"{name} {value:.2f}" for name, value in ms.items()))


class Biome(kiln.App):
    def setup(self):
        kiln.window.title = "Biome"
        kiln.clock.target_fps = 40
        kiln.window.background = GROUND
        kiln.window.fx = [kiln.Bloom(threshold=0.6, radius=9, strength=0.25)]
        self.world = World()
        self.paused = False
        self.caption = True
        self.show = [True] * 4  # the mould, the boids, the particles, the termites

    def update(self):
        if not self.paused:
            self.world.step()

    def draw(self):
        world = self.world
        show = self.show
        # The fields are drawn as one picture of light: each adds its colour, and what piles
        # up saturates toward white. The coarse fields are spread over the fine grid's cells.
        glow = world.glow  # one layer per glowing field, each on the fine grid
        glow[..., 0] = fine(np.clip(THIN - world.oxygen.values, 0.0, 1.0))
        glow[..., 1] = fine(world.nutrient.values * (1.0 / NUTRIENT_SCALE))
        # A vein is drawn at one strength from edge to edge, so it reads as a line, not a glow.
        vein = np.clip((world.scent.values - VEIN[0]) * (1.0 / (VEIN[1] - VEIN[0])), 0.0, 1.0)
        vein += world.scent.values * (HAZE / SCENT_SCALE)
        glow[..., 2] = vein * show[0]
        glow[..., 3] = world.wake.values * (show[1] / WAKE_SCALE)
        # A particle turns about every step, so drawn as a dot it flickers. Its body is where it
        # keeps being: the field of the last half second of positions, drawn with an edge.
        body = np.clip((world.body.values - BODY[0]) * (1.0 / (BODY[1] - BODY[0])), 0.0, 1.0)
        glow[..., 4] = body * show[2]
        np.matmul(glow, COLOURS, out=world.light.values)  # layers times colours, in one pass
        with kiln.style():
            world.light.draw()
            # Walls are the dark: soft-edged, cut out of the light.
            kiln.blend(Blend.ALPHA)
            kiln.tint(2, 2, 4)
            world.shade.values[:] = np.clip((0.85 - world.walls.values) / 0.7, 0.0, 1.0)
            world.shade.draw(scale=1.25)
            if show[3]:
                kiln.blend(Blend.ADD)
                kiln.circles(
                    world.termites.pos,
                    4.5,
                    with_alpha(np.tile(ASH, (TERMITES, 1)), 70 * world.level),
                )
                kiln.circles(world.termites.pos, 1.6, (*ASH, 255))
        if self.caption:
            caption(
                "Biome",
                f"{MOULD:,} mould, {FLOCKS * FLOCK:,} boids, {PARTICLES:,} particles and "
                f"{TERMITES} termites meet only through nutrient, oxygen, scent and walls",
                "after Jones, Reynolds, Schmickl et al. and Resnick; spikes nudge, agents.heard",
            )

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("r"):
            self.world = World()
        elif key == ord("h"):
            self.caption = not self.caption
        elif ord("1") <= key <= ord("4"):
            self.show[key - ord("1")] ^= True


if __name__ == "__main__":
    if "--bench" in sys.argv:
        bench()
    else:
        run_example(Biome(), W, H, "Biome")
