"""Benchmark agents kept as objects against agents kept as arrays, doing the same thing.

    uv run python bench/objects_vs_arrays.py

Each behaviour is written four ways, and every step of each is timed at 100 to 30,000
agents (the median of up to 30 steps):

- "objects": a Python class with ``__slots__`` and plain float attributes, updated in a
  loop. The fastest way to write agents as objects.
- "numpy objects": the same class holding a small numpy vector per agent
  (``self.pos = np.array(...)``), as particle code ported from other languages often
  does. Skipped above 10,000 agents, where one step takes seconds.
- "arrays": ``kiln.agents``, one row per agent, written as array expressions.
- "class": the same agent written as an ``agents.Agent`` class, one agent's step in plain
  Python, which Kiln compiles over the rows. Timed on one core and on all of them, by
  forcing ``agent._CORES_FROM`` as ``bench/agents.py`` does.

"forage" has no neighbours: hungry agents seek food, the others wander, and all of them
pay energy. It times the loop itself. "flock" adds neighbours: separation (12 units),
alignment and cohesion (25 units) in a world that grows with the agents, so each has
about 10 neighbours at any size. The object versions find neighbours with their own grid
of cells one radius wide, so their cost grows with the agents, not with their square.
Before timing, it checks that the objects, the numpy objects, the arrays and the class
compute the same flocking forces (and the same positions after one step), and exits 1 if
they differ by more than 1e-9. The forage versions wander differently (a sideways gauss, a
projected normal), so only their seeking is alike and they are not compared. The Agents
tutorial ("Why arrays, not objects") quotes these numbers. The first call of a class compiles
it, so each class is called once before it is timed; the compile is cached on disk after
that. "as run" is the faster of the class on one core and on all cores, which is where Kiln puts
it once it has timed a few runs (all cores when a run costs about 0.25 ms on one).
"""

import contextlib
import math
import os
import random
import statistics
import sys
import time

import numpy as np

from kiln import agents
from kiln.agents import agent as agent_module

R, R_SEP, DT, MAX_SPEED = 25.0, 12.0, 1 / 60, 90.0
NEIGHBOURS = 10  # the mean neighbour count the world is sized for
SIZES = (100, 300, 1_000, 3_000, 10_000, 30_000)
NUMPY_OBJECTS_MAX = 10_000
LOAD_WARN = 2.0
AGREE = 1e-9  # the versions must agree to this, or the run exits 1


def world_for(n):
    """A 16:9 world in which ``n`` agents spread evenly have about NEIGHBOURS each."""
    area = n * math.pi * R * R / NEIGHBOURS
    w = math.sqrt(area * 16 / 9)
    return w, w * 9 / 16


# Objects, plain floats.


class PlainBoid:
    __slots__ = ("x", "y", "vx", "vy", "energy")

    def __init__(self, x, y, vx, vy, energy):
        self.x, self.y, self.vx, self.vy, self.energy = x, y, vx, vy, energy


def objects_move(b, ax, ay):
    b.vx += ax * DT
    b.vy += ay * DT
    s = math.hypot(b.vx, b.vy)
    if s > MAX_SPEED:
        b.vx *= MAX_SPEED / s
        b.vy *= MAX_SPEED / s
    b.x += b.vx * DT
    b.y += b.vy * DT


def objects_forage(boids, food, rng):
    fx, fy = food
    for b in boids:
        if b.energy < 1.0:  # seek the food at full speed
            dx, dy = fx - b.x, fy - b.y
            d = math.hypot(dx, dy) or 1.0
            ax, ay = dx / d * MAX_SPEED - b.vx, dy / d * MAX_SPEED - b.vy
        else:  # wander: a random push sideways to the velocity
            s = math.hypot(b.vx, b.vy) or 1.0
            k = rng.gauss(0.0, 30.0)
            ax, ay = -b.vy / s * k, b.vx / s * k
        objects_move(b, ax, ay)
        b.energy -= 0.05 * DT


def objects_flock_forces(boids):
    cells = {}
    for b in boids:
        cells.setdefault((int(b.x // R), int(b.y // R)), []).append(b)
    forces = []
    for b in boids:
        cx, cy = int(b.x // R), int(b.y // R)
        sx = sy = mvx = mvy = px = py = 0.0
        count = 0
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for o in cells.get((cx + i, cy + j), ()):
                    if o is b:
                        continue
                    dx, dy = b.x - o.x, b.y - o.y
                    d = math.hypot(dx, dy)
                    if d < R:
                        count += 1
                        mvx += o.vx
                        mvy += o.vy
                        px += o.x
                        py += o.y
                        if 0 < d < R_SEP:
                            sx += dx / d * (R_SEP - d)
                            sy += dy / d * (R_SEP - d)
        ax, ay = sx, sy
        if count:
            ax += mvx / count - b.vx + px / count - b.x
            ay += mvy / count - b.vy + py / count - b.y
        forces.append((ax, ay))
    return forces


def objects_flock(boids, w, h):
    for b, (ax, ay) in zip(boids, objects_flock_forces(boids), strict=True):
        objects_move(b, ax, ay)
        b.x %= w
        b.y %= h


# Objects, a numpy vector each.


class VectorBoid:
    __slots__ = ("pos", "vel", "energy")

    def __init__(self, x, y, vx, vy, energy):
        self.pos, self.vel, self.energy = np.array([x, y]), np.array([vx, vy]), energy


def vectors_move(b, acc):
    b.vel += acc * DT
    s = np.linalg.norm(b.vel)
    if s > MAX_SPEED:
        b.vel *= MAX_SPEED / s
    b.pos += b.vel * DT


def vectors_forage(boids, food, rng):
    for b in boids:
        if b.energy < 1.0:
            d = food - b.pos
            acc = d / (np.linalg.norm(d) or 1.0) * MAX_SPEED - b.vel
        else:
            s = np.linalg.norm(b.vel) or 1.0
            acc = np.array([-b.vel[1], b.vel[0]]) / s * rng.gauss(0.0, 30.0)
        vectors_move(b, acc)
        b.energy -= 0.05 * DT


def vectors_flock_forces(boids):
    cells = {}
    for b in boids:
        cells.setdefault((int(b.pos[0] // R), int(b.pos[1] // R)), []).append(b)
    forces = []
    for b in boids:
        cx, cy = int(b.pos[0] // R), int(b.pos[1] // R)
        sep, mean_vel, centre, count = np.zeros(2), np.zeros(2), np.zeros(2), 0
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for o in cells.get((cx + i, cy + j), ()):
                    if o is b:
                        continue
                    diff = b.pos - o.pos
                    d = np.linalg.norm(diff)
                    if d < R:
                        count += 1
                        mean_vel += o.vel
                        centre += o.pos
                        if 0 < d < R_SEP:
                            sep += diff / d * (R_SEP - d)
        if count:
            sep += mean_vel / count - b.vel + centre / count - b.pos
        forces.append(sep.copy())
    return forces


def vectors_flock(boids, w, h):
    size = np.array([w, h])
    for b, acc in zip(boids, vectors_flock_forces(boids), strict=True):
        vectors_move(b, acc)
        b.pos %= size


# Arrays: kiln.agents.


def arrays_forage(pop, food, rng):
    hungry = pop.energy < 1.0
    force = np.where(
        hungry[:, None], agents.seek(pop, food, MAX_SPEED), agents.wander(pop, 30.0, rng)
    )
    pop.vel += force * DT
    pop.step(DT, MAX_SPEED)
    pop.energy -= 0.05 * DT


def arrays_flock_forces(pop):
    pop.sense(R)
    return agents.separate(pop, R_SEP) + agents.align(pop, R) + agents.cohere(pop, R)


def arrays_flock(pop, extent):
    pop.vel += arrays_flock_forces(pop) * DT
    pop.step(DT, MAX_SPEED)
    pop.pos %= extent


# The class: one agent's step, compiled over the rows.


class Boid(agents.Agent):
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
            if 0 < d < R_SEP:
                sx += (self.pos[0] - other.pos[0]) / d * (R_SEP - d)
                sy += (self.pos[1] - other.pos[1]) / d * (R_SEP - d)
        ax, ay = sx, sy
        if count > 0:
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


class Forager(agents.Agent):
    energy: float = 1.5

    def step(self, dt, fx, fy, wander):
        if self.energy < 1.0:  # seek the food at full speed
            dx, dy = fx - self.pos[0], fy - self.pos[1]
            d = math.hypot(dx, dy)
            k = MAX_SPEED / d if d > 0 else 0.0
            ax = dx * k - self.vel[0]
            ay = dy * k - self.vel[1]
        else:  # wander: a random push sideways to the velocity
            ax, ay = np.random.normal(0.0, 1.0), np.random.normal(0.0, 1.0)
            s = math.hypot(self.vel[0], self.vel[1])
            if s > 0:
                along = (ax * self.vel[0] + ay * self.vel[1]) / (s * s)
                ax -= along * self.vel[0]
                ay -= along * self.vel[1]
            ax *= wander
            ay *= wander
        self.vel[0] += ax * dt
        self.vel[1] += ay * dt
        s = math.hypot(self.vel[0], self.vel[1])
        if s > MAX_SPEED:
            self.vel[0] *= MAX_SPEED / s
            self.vel[1] *= MAX_SPEED / s
        self.pos[0] += self.vel[0] * dt
        self.pos[1] += self.vel[1] * dt
        self.energy -= 0.05 * dt


@contextlib.contextmanager
def cores_from(n):
    """Runs the class on all cores from ``n`` agents, instead of where its measured cost puts it."""
    was, agent_module._CORES_FROM = agent_module._CORES_FROM, n
    try:
        yield
    finally:
        agent_module._CORES_FROM = was


def class_flock(pop, w, h):
    pop.sense(R)
    Boid.run(pop, DT, w, h)


# Harness.


def start(n, seed=1):
    """The same scattered agents for every version: positions, velocities, energies."""
    w, h = world_for(n)
    rng = np.random.default_rng(seed)
    pos = rng.uniform((0, 0), (w, h), (n, 2))
    angle = rng.uniform(0, 2 * np.pi, n)
    vel = np.stack([np.cos(angle), np.sin(angle)], 1) * 60
    energy = np.where(rng.random(n) < 0.5, 0.5, 1.5)  # half of them hungry
    return w, h, pos, vel, energy


def median_ms(step, budget=4.0, most=30):
    """The median time of one call of ``step``, in ms, over up to ``most`` calls."""
    step()  # warm-up
    times = []
    end = time.perf_counter() + budget
    while len(times) < most and (len(times) < 3 or time.perf_counter() < end):
        t = time.perf_counter()
        step()
        times.append(time.perf_counter() - t)
    return statistics.median(times) * 1e3


def forces_differ(n=400):
    """The largest differences between the versions' flocking forces, and in one step.

    The class's force is read from its velocity change over one step, for the agents whose
    speed the step did not cap.

    Returns:
        The difference in the flocking forces, and in positions after one flock step.
    """
    w, h, pos, vel, energy = start(n)
    boids = [PlainBoid(*p, *v, e) for p, v, e in zip(pos, vel, energy, strict=True)]
    vboids = [VectorBoid(*p, *v, e) for p, v, e in zip(pos, vel, energy, strict=True)]
    pop = agents.Population(n)
    pop.pos[:], pop.vel[:] = pos, vel
    objects = np.array(objects_flock_forces(boids))
    forces = max(
        np.abs(objects - np.array(vectors_flock_forces(vboids))).max(),
        np.abs(objects - arrays_flock_forces(pop)).max(),
    )

    ours = Boid.population(n, pos=pos, vel=vel)
    with cores_from(1):  # all cores, to check the parallel path too
        class_flock(ours, w, h)
    uncapped = np.hypot(*ours.vel.T) < MAX_SPEED * (1 - 1e-9)
    class_forces = (ours.vel - vel) / DT
    forces = max(forces, np.abs(objects - class_forces)[uncapped].max())

    objects_flock(boids, w, h)
    steps = np.abs(np.array([[b.x, b.y] for b in boids]) - ours.pos).max()
    return float(forces), float(steps)


def time_scenario(name, n):
    w, h, pos, vel, energy = start(n)
    food = np.array([w / 2, h / 2])
    rows = list(zip(pos, vel, energy, strict=True))
    boids = [PlainBoid(*p, *v, e) for p, v, e in rows]
    rng = random.Random(0)
    if name == "forage":
        objects = median_ms(lambda: objects_forage(boids, food, rng))
    else:
        objects = median_ms(lambda: objects_flock(boids, w, h))
    vectors = None
    if n <= NUMPY_OBJECTS_MAX:
        vboids = [VectorBoid(*p, *v, e) for p, v, e in rows]
        vrng = random.Random(0)
        if name == "forage":
            vectors = median_ms(lambda: vectors_forage(vboids, food, vrng))
        else:
            vectors = median_ms(lambda: vectors_flock(vboids, w, h))
    pop = agents.Population(n, energy=energy.copy())
    pop.pos[:], pop.vel[:] = pos, vel
    arng = np.random.default_rng(0)
    extent = np.array([w, h])
    if name == "forage":
        arrays = median_ms(lambda: arrays_forage(pop, food, arng))
    else:
        arrays = median_ms(lambda: arrays_flock(pop, extent))
    classes = []
    for at in (n + 1, 1):  # one core, then all of them
        if name == "forage":
            mine = Forager.population(n, pos=pos, vel=vel, energy=energy)
            step = lambda mine=mine: Forager.run(mine, DT, *food, 30.0)  # noqa: E731
        else:
            mine = Boid.population(n, pos=pos, vel=vel)
            step = lambda mine=mine: class_flock(mine, w, h)  # noqa: E731
        with cores_from(at):
            classes.append(median_ms(step))
    return objects, vectors, arrays, classes


def main():
    load = os.getloadavg()
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}, {os.cpu_count()} cores")
    print(f"load average {load[0]:.2f} {load[1]:.2f} {load[2]:.2f}")
    if load[0] > LOAD_WARN:
        print(f"warning: load above {LOAD_WARN}; timings run high")
    forces, steps = forces_differ()
    print(f"largest difference in flocking force, across all four versions: {forces:.1e}")
    print(f"largest difference in position after one flock step, objects vs class: {steps:.1e}")
    if max(forces, steps) > AGREE:
        print(f"the versions disagree by more than {AGREE:.0e}")
        sys.exit(1)
    for name in ("forage", "flock"):
        print(f"\n{name}: ms per step (median)")
        print(
            f"{'agents':>7} {'objects':>9} {'numpy objects':>14} {'arrays':>8} "
            f"{'class 1 core':>13} {'class all':>10} {'objects/as run':>15}"
        )
        for n in SIZES:
            objects, vectors, arrays, (one, many) = time_scenario(name, n)
            shown = f"{vectors:14.2f}" if vectors is not None else f"{'-':>14}"
            print(
                f"{n:>7} {objects:9.2f} {shown} {arrays:8.2f} {one:13.2f} {many:10.2f} "
                f"{objects / min(one, many):14.0f}x"
            )


if __name__ == "__main__":
    main()
