"""Probe (not shipped): a flock written as an Agent class, against kiln.agents.

Run it through ``run.py flock [--check]``. Separation (12 units), alignment and cohesion
(25 units) in a world that grows with the agents, so each has about 10 neighbours at any
size, as in ``bench/objects_vs_arrays.py``. Every version senses with ``pop.sense(25)``
first, so the neighbour search is the same for all of them and is timed on its own.

It checks one step of the class against kiln.agents' ``separate + align + cohere`` from
the same agents, the class across all cores against the class on one, and the class
against its debug mode; then runs both 60 steps and reports how far apart they drift
(a flock is chaotic, so that number is shown, not gated). Then it times one step at 1,000
to 100,000 agents: the shared sensing, and the rest of each version.
"""

import math
import statistics
import time

import numba
import numpy as np
from agent import Agent

from kiln import agents

R, R_SEP, DT, MAX_SPEED = 25.0, 12.0, 1 / 60, 90.0
NEIGHBOURS = 10
SIZES = (1_000, 10_000, 30_000, 100_000)


def world_for(n):
    """A 16:9 world in which ``n`` agents spread evenly have about NEIGHBOURS each."""
    area = n * math.pi * R * R / NEIGHBOURS
    w = math.sqrt(area * 16 / 9)
    return w, w * 9 / 16


class Boid(Agent):
    def step(self, dt, w, h):
        sx = sy = mvx = mvy = cx = cy = 0.0
        count = 0
        for other in self.neighbours:
            d = other.distance
            count += 1
            mvx += other.vel[0]
            mvy += other.vel[1]
            cx += other.pos[0]
            cy += other.pos[1]
            if 0 < d < R_SEP:  # push apart, harder the closer
                sx += (self.pos[0] - other.pos[0]) / d * (R_SEP - d)
                sy += (self.pos[1] - other.pos[1]) / d * (R_SEP - d)
        ax, ay = sx, sy
        if count > 0:  # align with the neighbours' velocity, pull to their centre
            ax += mvx / count - self.vel[0] + cx / count - self.pos[0]
            ay += mvy / count - self.vel[1] + cy / count - self.pos[1]
        self.vel[0] += ax * dt
        self.vel[1] += ay * dt
        s = math.hypot(self.vel[0], self.vel[1])
        if s > MAX_SPEED:
            self.vel[0] *= MAX_SPEED / s
            self.vel[1] *= MAX_SPEED / s
        self.pos[0] = (self.pos[0] + self.vel[0] * dt) % w
        self.pos[1] = (self.pos[1] + self.vel[1] * dt) % h


class ParallelBoid(Boid, parallel=True):
    pass


class DebugBoid(Boid, debug=True):
    pass


def class_flock(kind, pop, w, h):
    pop.sense(R)
    kind.run(pop, DT, w, h)


def arrays_flock(pop, extent):
    pop.sense(R)
    force = agents.separate(pop, R_SEP) + agents.align(pop, R) + agents.cohere(pop, R)
    pop.vel += force * DT
    pop.step(DT, MAX_SPEED)
    pop.pos %= extent


def flock(n, seed=1):
    w, h = world_for(n)
    rng = np.random.default_rng(seed)
    pos = rng.uniform((0, 0), (w, h), (n, 2))
    angle = rng.uniform(0, 2 * np.pi, n)
    vel = np.stack([np.cos(angle), np.sin(angle)], 1) * 60
    vel[: n // 20] *= 2.0  # one in twenty starts above the speed cap
    return w, h, pos, vel


def population(kind, pos, vel):
    if kind is None:
        pop = agents.Population(len(pos))
        pop.pos[:], pop.vel[:] = pos, vel
        return pop
    return kind.population(len(pos), pos=pos, vel=vel)


def largest_difference(a, b):
    return max(float(np.abs(getattr(a, f) - getattr(b, f)).max()) for f in ("pos", "vel"))


def check(n=3_000, steps=60):
    w, h, pos, vel = flock(n)
    extent = np.array([w, h])
    pops = {k: population(k, pos, vel) for k in (None, Boid, ParallelBoid)}
    arrays_flock(pops[None], extent)
    class_flock(Boid, pops[Boid], w, h)
    class_flock(ParallelBoid, pops[ParallelBoid], w, h)
    one_step = largest_difference(pops[Boid], pops[None])
    cores = largest_difference(pops[Boid], pops[ParallelBoid])

    small = flock(400)
    fast, slow = population(Boid, *small[2:]), population(DebugBoid, *small[2:])
    for _ in range(3):
        class_flock(Boid, fast, *small[:2])
        class_flock(DebugBoid, slow, *small[:2])
    debug = largest_difference(fast, slow)
    capped = int((np.hypot(*vel.T) > MAX_SPEED).sum())

    for _ in range(steps - 1):
        arrays_flock(pops[None], extent)
        class_flock(Boid, pops[Boid], w, h)
    drift = largest_difference(pops[Boid], pops[None])
    return one_step, cores, debug, drift, capped, shared_writes_refused()


@numba.njit
def deposit(grid, k):
    grid[k] += 1.0


class AntDirect(Agent, parallel=True):
    def step(self, grid):
        grid[0] += 1.0


class AntHelper(Agent, parallel=True):
    def step(self, grid):
        deposit(grid, 0)


class AntOut(Agent, parallel=True):
    def step(self, grid):
        np.add(grid, 1.0, grid)


class AntScratch(Agent, parallel=True):  # a local array of its own is fine
    size: float = 0.0

    def step(self, grid):
        scratch = np.zeros(2)
        scratch[0] = grid[0] + 1.0
        self.size = scratch[0]


def shared_writes_refused():
    """Whether every way of writing a shared array on all cores is refused, and a step
    that writes only its own scratch array runs."""
    refused = []
    for kind in (AntDirect, AntHelper, AntOut):
        pop = kind.population(1000)
        try:
            kind.run(pop, np.zeros(4))
            refused.append(False)
        except TypeError as error:
            refused.append("on all cores" in str(error))
    pop = AntScratch.population(1000)
    AntScratch.run(pop, np.zeros(4))
    return all(refused) and bool((pop.size == 1.0).all())


def median_ms(step, most=30):
    step()
    times = []
    for _ in range(most):
        t = time.perf_counter()
        step()
        times.append(time.perf_counter() - t)
    return statistics.median(times) * 1e3


def time_flock():
    print(
        f"{'agents':>7} {'sense':>8} | rest of the step: {'arrays':>8} {'class':>8} "
        f"{'class, all cores':>17} | whole step: arrays/class, arrays/all cores"
    )
    for n in SIZES:
        w, h, pos, vel = flock(n)
        extent = np.array([w, h])
        arrays = population(None, pos, vel)
        ours = population(Boid, pos, vel)
        cores = population(ParallelBoid, pos, vel)
        sense = median_ms(lambda arrays=arrays: arrays.sense(R))
        a = median_ms(lambda arrays=arrays, extent=extent: arrays_flock(arrays, extent))
        b = median_ms(lambda ours=ours, w=w, h=h: class_flock(Boid, ours, w, h))
        c = median_ms(lambda cores=cores, w=w, h=h: class_flock(ParallelBoid, cores, w, h))
        print(
            f"{n:>7} {sense:8.3f} | {'':18}{a - sense:8.3f} {b - sense:8.3f} {c - sense:17.3f} | "
            f"{a:.2f} / {b:.2f} = {a / b:.1f}x, {a:.2f} / {c:.2f} = {a / c:.1f}x"
        )
