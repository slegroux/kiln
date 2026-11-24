"""Biome: four species, one world, and they meet only through the fields.

Slime mould, a flock of boids, a colony of termites and a soup of primordial particles share
a window. None of them sees another: each reads and writes the world's fields, and the
fields do the rest.

- ``nutrient`` is made by the primordial particles alone: each leaves a little where it is,
  and more where it is crowded, inside a cell. It spreads and fades. The slime mould and the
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

The world steps at a fixed 40 a second, one step a frame, so a run is the same at any speed.
``--bench`` prints, once, the milliseconds each species and the fields take in a step.

Keys    space pause   r start again   h caption   1 mould   2 boids   3 particles   4 termites

Run: uv run python examples/45_biome.py [--frames N] [--still PATH] [--bench]
"""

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
CROWD = 36  # neighbours at which a particle counts as inside a cell body
MAKE, MAKE_CROWDED = 0.5, 5.0  # the nutrient a particle leaves each second, alone and in a cell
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


def scatter(rng: np.random.Generator, n: int, speed: float, **fields) -> agents.Population:
    """``n`` agents spread over the world, each heading a random way at ``speed``."""
    around = rng.uniform(0, 2 * np.pi, n)
    return agents.Population(
        n,
        pos=rng.uniform((0, 0), (W, H), (n, 2)),
        vel=speed * np.column_stack([np.cos(around), np.sin(around)]),
        **fields,
    )


def fine(coarse: np.ndarray) -> np.ndarray:
    """A coarse field's cells, each repeated over the two by two fine cells it covers."""
    return np.repeat(np.repeat(coarse, 2, axis=0), 2, axis=1)


def wrap(pos: np.ndarray) -> np.ndarray:
    """``pos`` wrapped into the window; ``np.mod`` of a tiny negative gives exactly W, so 0."""
    wrapped = np.mod(pos, (W, H))
    return np.where(wrapped < (W, H), wrapped, 0.0)


def steady(pop: agents.Population, speed: float) -> None:
    """Sets every speed to ``speed``, keeping the headings."""
    norm = np.linalg.norm(pop.vel, axis=1, keepdims=True)
    pop.vel *= speed / np.where(norm > 0, norm, 1.0)


def walk(
    pop: agents.Population,
    walls: agents.Field,
    dt: float,
    rng: np.random.Generator,
    speed: float | None = None,
) -> None:
    """Moves ``pop`` by its velocity for ``dt``, round the walls, and wraps it.

    An agent that meets a wall slides along it (``agents.blocked``). With a ``speed`` it
    then heads off along the wall at that speed, and one boxed in takes a random heading;
    without, it keeps the slower velocity of its slide and its forces speed it up again.
    """
    moved = agents.blocked(pop, walls, dt)
    # (Comparing the two columns one at a time is several times faster than any(axis=1).)
    sliding = np.flatnonzero((moved[:, 0] != pop.vel[:, 0]) | (moved[:, 1] != pop.vel[:, 1]))
    if len(sliding):
        slid = moved[sliding]
        if speed is not None:
            norm = np.linalg.norm(slid, axis=1, keepdims=True)
            around = rng.uniform(0, 2 * np.pi, len(sliding))
            random = np.column_stack([np.cos(around), np.sin(around)])
            slid = np.where(norm > 0, slid / np.where(norm > 0, norm, 1.0), random) * speed
        pop.vel[sliding] = slid
    pop.pos += moved * dt
    x, y = pop.pos[:, 0], pop.pos[:, 1]
    out = np.flatnonzero((x < 0) | (x >= W) | (y < 0) | (y >= H))  # a few cross an edge a step
    pop.pos[out] = wrap(pop.pos[out])


def sensed(pop: agents.Population) -> agents.Population:
    """The particles, and after them a copy of each one within reach of an edge.

    The copy is shifted a window across, to where its neighbours on the far side can see it,
    so sensing this population gives the first ``len(pop)`` particles the neighbours they
    have on a wrapped world (``pop.sense`` itself does not wrap).
    """
    pos, vel = [pop.pos], [pop.vel]
    for dx in (-W, 0, W):
        for dy in (-H, 0, H):
            if dx or dy:
                shifted = pop.pos + (dx, dy)
                near = np.flatnonzero(
                    (shifted[:, 0] > -RADIUS)
                    & (shifted[:, 0] < W + RADIUS)
                    & (shifted[:, 1] > -RADIUS)
                    & (shifted[:, 1] < H + RADIUS)
                )
                pos.append(shifted[near])
                vel.append(pop.vel[near])
    ring = agents.Population(sum(len(p) for p in pos), pos=np.vstack(pos), vel=np.vstack(vel))
    ring.sense(RADIUS)
    return ring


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
        self.mould = scatter(rng, MOULD, SPEED)
        self.flocks = [self.gather(FLOCK) for _ in range(FLOCKS)]
        self.particles = scatter(rng, PARTICLES, STRIDE)
        self.crowd = np.zeros(PARTICLES, int)  # each particle's neighbours, last step
        self.termites = scatter(rng, TERMITES, TERMITE_SPEED)
        self.mould_trains = spike_trains(rng, TRAINS, SPIKE_SECONDS)
        self.termite_trains = spike_trains(rng, TERMITES, SPIKE_SECONDS)
        self.time = 0.0
        self.level = np.zeros(TERMITES)  # how lit each termite's spike train is
        self.air = np.ones(FLOCKS * FLOCK)  # how much air each boid has, 1 at THIN or more
        self.ms: dict[str, float] = {}  # the milliseconds each part of the last step took
        self._lap = time.perf_counter()

    def gather(self, n: int) -> agents.Population:
        """A flock of ``n`` boids in a patch of the world, all heading about the same way."""
        rng = self.rng
        around = rng.uniform(0, 2 * np.pi) + rng.normal(0.0, 0.3, n)
        spread = rng.normal(0.0, FLOCK_SPREAD, (n, 2))
        centre = rng.uniform((0, 0), (W, H))
        return agents.Population(
            n,
            pos=wrap(centre + spread),
            vel=CRUISE * np.column_stack([np.cos(around), np.sin(around)]),
            energy=rng.uniform(0.3, FULL, n),
        )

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
        mould, rng = self.mould, self.rng
        level = agents.heard(self.mould_trains, self.time % SPIKE_SECONDS, TRAINS, HOLD)
        self.smell.values[:] = self.scent.values + SMELL * fine(self.nutrient.values)
        self.lap("mould spikes")
        mould.vel[:] = agents.sniff(mould, self.smell, ANGLE, REACH, TURN, rng)
        self.lap("mould sniff")
        walk(mould, self.walls, DT, rng, speed=SPEED)
        self.lap("mould move")
        ate = self.nutrient.take(mould.pos, EAT)
        self.lap("mould eat")
        # Agent i is in column i % TRAINS of rows of TRAINS: a spike's level broadcasts over rows.
        lay = np.tile(DEPOSIT * (1.0 + LAY * level), len(mould) // TRAINS)
        self.scent.deposit(mould.pos, lay + FEED * ate)
        self.lap("mould trail")

    def fly(self) -> None:
        """The boids: flock, climb the nutrient when hungry, breathe, eat, burn."""
        rng = self.rng
        for k, flock in enumerate(self.flocks):
            flock.sense(SIGHT)
            force = (
                SEPARATE * agents.separate(flock, SPACE)
                + ALIGN * agents.align(flock, SIGHT)
                + COHERE * agents.cohere(flock, SIGHT)
                + agents.wander(flock, WANDER, rng)
            )
            self.lap("boid sense")
            # Hungry boids steer up the nutrient gradient, the hungrier the harder.
            hunger = np.clip(1.0 - flock.energy / FULL, 0.0, 1.0)
            slope = self.nutrient.gradient(flock.pos)
            force += (HUNT * hunger / (np.linalg.norm(slope, axis=1) + 1e-3))[:, None] * slope
            # Breathe, and eat. With thin air a boid's top speed falls toward WINDED of it.
            air = np.clip(self.oxygen.sample(flock.pos) / THIN, 0.0, 1.0)
            self.air[k * FLOCK : (k + 1) * FLOCK] = air
            self.oxygen.take(flock.pos, BREATH)
            flock.energy += GAIN * self.nutrient.take(flock.pos, BITE)
            speed = np.linalg.norm(flock.vel, axis=1)
            agents.metabolize(flock, DT, LIVE + 4e-6 * speed**2)
            np.clip(flock.energy, 0.0, FULL, out=flock.energy)
            top = CRUISE * (WINDED + (1.0 - WINDED) * air)
            flock.vel += force * DT
            speed = np.linalg.norm(flock.vel, axis=1, keepdims=True)
            flock.vel *= 1.0 + min(EASE * DT, 1.0) * (top[:, None] / np.maximum(speed, 1e-9) - 1.0)
            flock.step(0.0, max_speed=MAX_SPEED)  # caps the speed, moves nothing
            self.lap("boid steer")
            walk(flock, self.walls, DT, rng)
            self.wake.deposit(flock.pos, 1.0)
            self.lap("boid move")

    def drift(self) -> None:
        """The particles: turn by their neighbours, move, and make nutrient where crowded."""
        particles = self.particles
        ring = sensed(particles)
        self.lap("particle sense")
        particles.vel[:] = agents.primordial(ring, RADIUS, ALPHA, BETA)[:PARTICLES]
        self.crowd = ring.senses.count[:PARTICLES]
        walk(particles, self.walls, 1.0, self.rng, speed=STRIDE)  # a step of velocity is a step
        self.lap("particle move")
        crowded = np.clip(self.crowd / CROWD, 0.0, 1.0)
        self.nutrient.deposit(particles.pos, DT * (MAKE + (MAKE_CROWDED - MAKE) * crowded))
        self.body.deposit(particles.pos, 1.0)
        self.lap("particle nutrient")

    def build(self) -> None:
        """The termites: meander, quicken when their train fires, close the ground under them."""
        termites = self.termites
        self.level = agents.heard(self.termite_trains, self.time % SPIKE_SECONDS, TERMITES, HOLD)
        termites.vel += agents.wander(termites, TERMITE_WANDER, self.rng) * DT
        steady(termites, TERMITE_SPEED)
        termites.pos += termites.vel * (DT * (1.0 + BOOST * self.level))[:, None]
        termites.pos[:] = wrap(termites.pos)
        self.walls.take(termites.pos, TAKE)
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
