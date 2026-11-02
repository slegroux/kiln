"""Benchmark kiln.agents: a boids step, the behaviour-tree tick, an ecosystem step and a brain.

    uv run python bench/agents.py [--ticks 300] [--check]

"boids step" runs one simulation step of 10,000 boids in a 1920 x 1080 world whose
positions wrap around (the neighbour search doesn't wrap, so boids don't see across the
edges): sense at 20 units, separate (10 units), align and cohere, then step. The boids
start scattered and begin to flock during the warm-up, so their neighbour count
(printed) grows. It reports the median and the fastest step; --check exits 1 if the
median is above BOIDS_GATE_MS.

"tree tick" ticks a 12-node tree (four branches: recharge with memory, flee, take off
with memory, perform), written as an ``agents.Agent`` class (``Flyer``), for 5,000 agents
whose leaves move them, drain and charge their batteries, so agents spread over every
branch and preempt each other. It ticks where ``run`` puts it (by its measured cost),
then again forced onto one core, and reports the median and the fastest tick of each;
--check exits 1 if the first median is above TREE_GATE_MS or the one-core median above
TREE_ONE_CORE_GATE_MS. Each tick keeps what every node
returned for the tree view, which counts it only when it is read. The header prints the
load average: above LOAD_WARN, timings run high and the gates are not trustworthy.

"ecosystem step" runs one step of 5,000 grazers on one 256 x 256 food Field over a
1024 x 1024 world: sense at 12 units, steer up the food's gradient, move, eat with
``Field.take``, metabolize, die (bodies feed the field), reproduce (while there are fewer
than 5,000) and step the field (diffuse and regrow). The cap on births keeps the
population at or just under 5,000, since agents ready to breed outnumber the dead; the
range is printed, with the births and deaths. --check exits 1 if the median is above
ECOSYSTEM_GATE_MS, or if fewer than half the timed steps have a death (CHURN): a step
with no deaths and births does not time them.

"brain forward" runs one batched forward pass of 5,000 brains of 16 -> 16 -> 4 (tanh)
from genes: in float64 (the default) from a contiguous array, in float64 from a
``Genome.weights`` view (the genes after the named ones, as an example passes them), and
in float32 (the genes cast once per generation, as ``Brains.forward`` advises). --check
exits 1 if either float64 median is above FORWARD_GATE_MS or the float32 median is above
FORWARD32_GATE_MS.

"class" runs two models written both ways, as arrays and as an ``agents.Agent`` class, at
1,000 and 10,000 agents. The flock senses at 25 units, separates within 12, aligns and
coheres, in a world that grows with the agents so each has about 10 neighbours; its rows
time the whole step, sensing included. The forager seeks the food when hungry and wanders
when fed (``seek``, ``wander`` and ``np.where`` as arrays). The class runs where ``run``
puts it (all cores once a run costs about 0.25 ms on one); at 10,000 the flock is also timed forced
onto one core and onto all of them. The flock is timed a third way, as a class whose step
calls ``agents.separate(self, ...)``, ``align`` and ``cohere`` for its forces; its row
says how it compares with the hand-written step too. The arrays and each class take
turns, one step each, so a burst of load from elsewhere lands on both; --check exits 1 if
the median of the per-step ratios, arrays over class, is below 1 for any class row.

"fluid step" runs one step of an ``agents.Fluid`` of 128 x 128 cells over a 1280 x 1280 world
with a ``current()`` on, while 200 agents ``drag`` the water, once with wrapping edges and once
closed. It times drag, the current and the solve together; --check exits 1 if either median is
above FLUID_GATE_MS.

"wide class" runs a class of 60 fields, each moved by a run argument and the field before
it, for 1,000 agents on one core, in turns with the same lines written as a loop by hand
and compiled with numba as Kiln compiles a class (bounds checked, numpy's division); --check
exits 1 if the median of the per-step ratios, class over hand-written, is above WIDE_GATE.
The class's side includes what ``run`` does in Python, so the ratio errs high.
"""

import argparse
import contextlib
import importlib.util
import math
import os
import statistics
import sys
import tempfile
import time

import numpy as np

from kiln import agents
from kiln.agents import agent as agent_module

BOIDS_GATE_MS = 5.0
BOIDS = 10_000
WORLD = np.array([1920.0, 1080.0])
TREE_GATE_MS = 0.5  # all cores: 0.08 ms at load 1.5, up to 0.16 at load 4
TREE_ONE_CORE_GATE_MS = 0.15  # one core: 0.036 ms, far less load-sensitive
TREE_AGENTS = 5_000
WARMUP = 30
ECOSYSTEM_GATE_MS = 4.0
ECO_AGENTS = 5_000
ECO_WORLD = (1024.0, 1024.0)
FORWARD_GATE_MS = 1.0
FORWARD32_GATE_MS = 0.6
CHURN = 0.5  # the least share of timed ecosystem steps that must have a death
BRAINS = 5_000
LOAD_WARN = 2.0
CLASS_SIZES = (1_000, 10_000)
R, R_SEP, MAX_SPEED = 25.0, 12.0, 90.0  # the flock's radii and speed cap
FOOD = (500.0, 500.0)
WIDE_FIELDS, WIDE_AGENTS = 60, 1_000
FLUID_GATE_MS = 6.0
FLUID_CELLS, FLUID_WORLD, FLUID_AGENTS = (128, 128), (1280.0, 1280.0), 200
WIDE_GATE = 1.2  # the wide class's step over the hand-written loop's: 2.5 before item 2


def bench_boids(steps):
    rng = np.random.default_rng(0)
    pop = agents.Population(
        BOIDS, pos=rng.uniform(0, WORLD, (BOIDS, 2)), vel=rng.normal(0, 40, (BOIDS, 2))
    )
    dt = 1 / 60
    times = []
    for i in range(steps + WARMUP):
        t0 = time.perf_counter()
        pop.sense(20.0)
        force = (
            1.5 * agents.separate(pop, 10.0)
            + agents.align(pop, 20.0)
            + 0.5 * agents.cohere(pop, 20.0)
        )
        pop.vel += force * dt
        pop.step(dt, max_speed=120.0)
        pop.pos %= WORLD  # wrapping keeps the density steady
        if i >= WARMUP:
            times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times), min(times), float(pop.senses.count.mean())


def flyers(n):
    """``Flyer``s scattered over 200 x 200 with their homes, half of them airborne."""
    rng = np.random.default_rng(0)
    pos = rng.uniform(-100, 100, (n, 2))
    home = rng.uniform(-100, 100, (n, 2))
    return Flyer.population(
        n,
        pos=pos,
        home_x=home[:, 0],
        home_y=home[:, 1],
        battery=rng.uniform(0, 1, n),
        airborne=rng.random(n) < 0.5,
    )


def bench_tree(ticks, one_core=False):
    """The bench tree's tick (``Flyer``): (median, fastest) ms, and the agents per branch.

    Args:
        ticks: How many ticks to time, after WARMUP (the first compiles, or loads the cache).
        one_core: Whether to tick on one core, instead of where ``run`` puts the agents.

    Returns:
        The median and the fastest ms, and how many agents reached recharge, flee, take off
        and perform on the last tick.
    """
    pop = flyers(TREE_AGENTS)
    view = Flyer.tree_view(pop)
    assert len(view.nodes) == 12
    times = []
    with cores_from(TREE_AGENTS + 1) if one_core else contextlib.nullcontext():
        for i in range(ticks + WARMUP):
            threat = np.cos(i * 0.05) * 60.0, np.sin(i * 0.05) * 60.0
            t0 = time.perf_counter()
            Flyer.run(pop, *threat)
            if i >= WARMUP:
                times.append((time.perf_counter() - t0) * 1000.0)
    branches = view.counts[[1, 5, 8, 11]].sum(axis=1).tolist()
    return statistics.median(times), min(times), branches


def bench_ecosystem(steps):
    rng = np.random.default_rng(0)
    n = ECO_AGENTS
    food = agents.Field((256, 256), ECO_WORLD, diffusion=20.0, regrowth=0.15, cap=1.0)
    food.values[:] = rng.uniform(0.0, 0.6, food.values.shape)
    pop = agents.Population(
        n,
        pos=rng.uniform(0, ECO_WORLD, (n, 2)),
        vel=rng.normal(0, 20, (n, 2)),
        energy=rng.uniform(0.05, 1.0, n),
    )
    genome = agents.Genome(pop, {"speed": (20.0, 60.0), "size": (1.0, 3.0)})
    genome.randomize(rng)
    dt = 1 / 60
    times, sizes = [], []
    born = died = dying = 0
    for i in range(steps + WARMUP):
        t0 = time.perf_counter()
        pop.sense(12.0)
        speed, size = genome.trait("speed"), genome.trait("size")
        pop.vel += (400.0 * food.gradient(pop.pos) + 0.5 * agents.separate(pop, 6.0)) * dt
        pop.step(dt, max_speed=speed)
        pop.pos %= ECO_WORLD
        pop.energy += food.take(pop.pos, size * dt)
        agents.metabolize(pop, dt, 0.75 * size + 2e-5 * speed**2)
        dead = agents.die(pop, pop.energy <= 0, leave=food, amount=0.2)
        ready = pop.energy > 1.2
        room = n - len(pop)
        if room <= 0:
            ready[:] = False
        elif ready.sum() > room:
            ready[np.flatnonzero(ready)[room:]] = False
        children = agents.reproduce(
            pop, ready, rng=rng, share=0.5, mutation=0.05, sigma=0.1, spread=2.0
        )
        food.step(dt)
        if i >= WARMUP:
            times.append((time.perf_counter() - t0) * 1000.0)
            sizes.append(len(pop))
            born += len(children)
            died += len(dead)
            dying += len(dead) > 0
    churn = dying / steps
    return statistics.median(times), min(times), (min(sizes), max(sizes)), (born, died), churn


def bench_forward(steps):
    rng = np.random.default_rng(0)
    brains = agents.Brains((16, 16, 4))
    weights = rng.random((BRAINS, brains.weight_count))
    inputs = rng.random((BRAINS, 16))
    single = weights.astype(np.float32)  # cast once per generation
    genome = agents.Genome(
        agents.Population(BRAINS), {"size": (1.0, 3.0)}, weight_count=brains.weight_count
    )
    genome.randomize(rng)
    view = genome.weights  # a strided view: one named gene comes first
    assert not view.flags.c_contiguous
    result = {}
    runs = (
        ("float64", weights, np.float64),
        ("view", view, np.float64),
        ("float32", single, np.float32),
    )
    for name, genes, dtype in runs:
        times = []
        for i in range(steps + WARMUP):
            t0 = time.perf_counter()
            brains.forward(genes, inputs, dtype=dtype)
            if i >= WARMUP:
                times.append((time.perf_counter() - t0) * 1000.0)
        result[name] = (statistics.median(times), min(times))
    return result


class Boid(agents.Agent):
    # The flock of tests/test_agents_class.py, copied so the bench doesn't import the
    # tests: a change to one belongs in the other.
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


class SteerBoid(agents.Agent):
    # The same flock with the steering functions (tests/test_agents_class.py has it too).
    def step(self, dt, w, h):
        sx, sy = agents.separate(self, R_SEP)
        ax, ay = agents.align(self, R)
        cx, cy = agents.cohere(self, R)
        self.vel[0] += (sx + ax + cx) * dt
        self.vel[1] += (sy + ay + cy) * dt
        s = math.hypot(self.vel[0], self.vel[1])
        if s > MAX_SPEED:
            self.vel[0] *= MAX_SPEED / s
            self.vel[1] *= MAX_SPEED / s
        self.pos[0] = (self.pos[0] + self.vel[0] * dt) % w
        self.pos[1] = (self.pos[1] + self.vel[1] * dt) % h


class Forager(agents.Agent):
    energy: float = 1.5

    def step(self, dt, fx, fy, wander):
        if self.energy < 1.0:
            dx, dy = fx - self.pos[0], fy - self.pos[1]
            d = math.hypot(dx, dy)
            k = MAX_SPEED / d if d > 0 else 0.0
            ax = dx * k - self.vel[0]
            ay = dy * k - self.vel[1]
        else:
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


class Flyer(agents.Agent):
    # The bench tree: twelve nodes, four branches.
    home_x: float = 0.0
    home_y: float = 0.0
    battery: float = 1.0
    airborne: bool = False

    @agents.condition
    def battery_low(self):
        return self.battery < 0.2

    @agents.leaf
    def fly_home(self):
        ox, oy = self.home_x - self.pos[0], self.home_y - self.pos[1]
        dist = math.hypot(ox, oy)
        k = 4.0 / max(dist, 1e-9)
        self.vel[0], self.vel[1] = ox * k, oy * k
        self.pos[0] += self.vel[0]
        self.pos[1] += self.vel[1]
        return agents.SUCCESS if dist < 4.0 else agents.RUNNING

    @agents.leaf
    def charge(self):
        self.airborne = False
        self.vel[0] = self.vel[1] = 0.0
        self.battery = min(self.battery + 0.05, 1.0)
        return agents.SUCCESS if self.battery >= 1.0 else agents.RUNNING

    @agents.condition
    def threat_near(self, tx, ty):
        return math.hypot(self.pos[0] - tx, self.pos[1] - ty) < 20.0

    @agents.leaf
    def flee(self, tx, ty):
        ax, ay = self.pos[0] - tx, self.pos[1] - ty
        k = 2.0 / max(math.hypot(ax, ay), 1e-9)
        self.pos[0] += ax * k
        self.pos[1] += ay * k
        return agents.RUNNING

    @agents.condition
    def is_grounded(self):
        return not self.airborne

    @agents.leaf
    def take_off(self):
        self.airborne = True
        return agents.SUCCESS

    @agents.leaf
    def perform(self):
        self.battery -= 0.01
        self.pos[0] += self.vel[0] * 0.1
        self.pos[1] += self.vel[1] * 0.1
        return agents.RUNNING

    tree = agents.Selector(
        agents.Sequence(battery_low, fly_home, charge, memory=True),
        agents.Sequence(threat_near, flee),
        agents.Sequence(is_grounded, take_off, memory=True),
        perform,
    )


@contextlib.contextmanager
def cores_from(n):
    """Runs the class on all cores from ``n`` agents, instead of where its measured cost puts it."""
    was, agent_module._CORES_FROM = agent_module._CORES_FROM, n
    try:
        yield
    finally:
        agent_module._CORES_FROM = was


def paired(a, b, steps):
    """Median and fastest ms of ``a`` and of ``b``, run in turns, and the median of a / b."""
    ta, tb, ratio = [], [], []
    for i in range(steps + WARMUP):
        first, second = (a, b) if i % 2 == 0 else (b, a)  # neither always goes first
        t0 = time.perf_counter()
        first()
        t1 = time.perf_counter()
        second()
        t2 = time.perf_counter()
        a_ms, b_ms = ((t1 - t0), (t2 - t1)) if i % 2 == 0 else ((t2 - t1), (t1 - t0))
        if i >= WARMUP:
            ta.append(a_ms * 1000.0)
            tb.append(b_ms * 1000.0)
            ratio.append(a_ms / b_ms)
    a_ms = (statistics.median(ta), min(ta))
    return a_ms, (statistics.median(tb), min(tb)), statistics.median(ratio)


def median_ms(step, steps):
    times = []
    for i in range(steps + WARMUP):
        t0 = time.perf_counter()
        step()
        if i >= WARMUP:
            times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times), min(times)


def bench_class(steps):
    """Median and fastest ms per step, by (model, agents, version), and the paired ratios.

    Returns:
        The timings, and arrays / class per step (median) by (model, agents, version).
    """
    dt = 1 / 60
    result, ratios = {}, {}
    for n in CLASS_SIZES:
        w = math.sqrt(n * math.pi * R * R / 10 * 16 / 9)  # about 10 neighbours each
        h = w * 9 / 16
        rng = np.random.default_rng(1)
        pos = rng.uniform((0, 0), (w, h), (n, 2))
        angle = rng.uniform(0, 2 * np.pi, n)
        vel = np.stack([np.cos(angle), np.sin(angle)], 1) * 60
        extent = np.array([w, h])

        arrays = agents.Population(n)
        arrays.pos[:], arrays.vel[:] = pos, vel

        def arrays_flock(pop=arrays, extent=extent):
            pop.sense(R)
            force = agents.separate(pop, R_SEP) + agents.align(pop, R) + agents.cohere(pop, R)
            pop.vel += force * dt
            pop.step(dt, MAX_SPEED)
            pop.pos %= extent

        def class_flock(pop, kind=Boid, w=w, h=h):
            pop.sense(R)
            kind.run(pop, dt, w, h)

        ours = Boid.population(n, pos=pos, vel=vel)
        timed = paired(arrays_flock, lambda pop=ours: class_flock(pop), steps)
        result["flock", n, "arrays"], result["flock", n, "class"] = timed[:2]
        ratios["flock", n, "class"] = timed[2]
        fresh = agents.Population(n)  # the same start as the class's, not a flock by now
        fresh.pos[:], fresh.vel[:] = pos, vel
        steering = SteerBoid.population(n, pos=pos, vel=vel)
        timed = paired(
            lambda pop=fresh: arrays_flock(pop),
            lambda pop=steering: class_flock(pop, SteerBoid),
            steps,
        )
        result["flock", n, "class, steering"] = timed[1]
        ratios["flock", n, "class, steering"] = timed[2]
        if n >= 10_000:
            for name, at in (("class, one core", n + 1), ("class, all cores", 1)):
                ours = Boid.population(n, pos=pos, vel=vel)
                with cores_from(at):
                    result["flock", n, name] = median_ms(lambda p=ours: class_flock(p), steps)

        energy = np.where(rng.random(n) < 0.5, 0.5, 1.5)
        theirs = agents.Population(n, energy=energy.copy())
        theirs.pos[:], theirs.vel[:] = pos, vel
        food = np.array(FOOD)

        def arrays_forage(pop=theirs, food=food, rng=rng):
            hungry = pop.energy < 1.0
            force = np.where(
                hungry[:, None], agents.seek(pop, food, MAX_SPEED), agents.wander(pop, 30.0, rng)
            )
            pop.vel += force * dt
            pop.step(dt, MAX_SPEED)
            pop.energy -= 0.05 * dt

        mine = Forager.population(n, pos=pos, vel=vel, energy=energy)
        timed = paired(arrays_forage, lambda pop=mine: Forager.run(pop, dt, *FOOD, 30.0), steps)
        result["forager", n, "arrays"], result["forager", n, "class"] = timed[:2]
        ratios["forager", n, "class"] = timed[2]
    return result, ratios


def bench_fluid(steps, edge):
    """Median and fastest ms of a Fluid step with a current and 200 agents dragging it."""
    rng = np.random.default_rng(1)
    water = agents.Fluid(FLUID_CELLS, FLUID_WORLD, edge=edge)
    water.current()
    pos = rng.uniform(0, FLUID_WORLD[0], (FLUID_AGENTS, 2))
    vel = rng.normal(0, 60.0, (FLUID_AGENTS, 2))
    dt = 1 / 60

    def step():
        water.drag(pos, vel, dt)
        water.step(dt)

    for _ in range(WARMUP):
        step()
    times = []
    for _ in range(steps):
        start = time.perf_counter()
        step()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times), min(times)


def bench_wide(steps):
    """Median and fastest ms of the wide class and the hand-written loop, and class / hand."""
    import numba

    k = WIDE_FIELDS
    fields = "\n".join(f"    f{j}: float = 0.0" for j in range(k))
    lines = "\n".join(
        f"        self.f{j} += dt * w[{j}] + 0.01 * self.f{(j - 1) % k}" for j in range(k)
    )
    source = f"from kiln import agents\n\n\nclass Wide(agents.Agent):\n{fields}\n\n"
    source += f"    def step(self, dt, w):\n{lines}\n"
    with tempfile.TemporaryDirectory(prefix="kiln-bench-") as folder:
        path = os.path.join(folder, "wide_class.py")
        with open(path, "w") as file:  # a class is rewritten from its file, when it is made
            file.write(source)
        spec = importlib.util.spec_from_file_location("wide_class", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    names = ", ".join(f"f{j}" for j in range(k))
    body = "\n".join(f"        f{j}[i] += dt * w[{j}] + 0.01 * f{(j - 1) % k}[i]" for j in range(k))
    space = {}
    exec(f"def hand(n, {names}, dt, w):\n    for i in range(n):\n{body}\n", space)
    hand = numba.njit(space["hand"], boundscheck=True, error_model="numpy")
    w = np.linspace(0.5, 1.5, k)
    w.flags.writeable = False  # as run passes it
    pop = module.Wide.population(WIDE_AGENTS)
    columns = [np.zeros(WIDE_AGENTS) for _ in range(k)]
    dt = 1 / 60
    with cores_from(WIDE_AGENTS + 1):
        return paired(
            lambda: module.Wide.run(pop, dt, w), lambda: hand(WIDE_AGENTS, *columns, dt, w), steps
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticks", type=int, default=300)
    parser.add_argument("--check", action="store_true", help="exit 1 if a gate fails")
    args = parser.parse_args()

    load = os.getloadavg()
    print(f"load average {load[0]:.2f} {load[1]:.2f} {load[2]:.2f}")
    if load[0] > LOAD_WARN:
        print(f"warning: load above {LOAD_WARN}; timings run high")

    median, fastest, neighbours = bench_boids(args.ticks)
    boids_ok = median <= BOIDS_GATE_MS
    print(
        f"boids step, {BOIDS} boids: median {median:.3f} ms, fastest {fastest:.3f} ms "
        f"(gate {BOIDS_GATE_MS} ms: {'pass' if boids_ok else 'FAIL'})"
    )
    print(f"  neighbours per boid within 20 units on the last step: {neighbours:.1f}")

    tree_ok = True
    for one_core, where in ((False, "where run puts it"), (True, "on one core")):
        median, fastest, branches = bench_tree(args.ticks, one_core)
        gate = TREE_ONE_CORE_GATE_MS if one_core else TREE_GATE_MS
        ok = median <= gate
        tree_ok &= ok
        print(
            f"tree tick, class ({Flyer.__name__}), {TREE_AGENTS} agents x 12 nodes, {where}: "
            f"median {median:.3f} ms, fastest {fastest:.3f} ms "
            f"(gate {gate} ms: {'pass' if ok else 'FAIL'})"
        )
    print(f"  agents reaching recharge, flee, take off, perform on the last tick: {branches}")

    median, fastest, (low, high), (born, died), churn = bench_ecosystem(args.ticks)
    eco_ok = median <= ECOSYSTEM_GATE_MS
    print(
        f"ecosystem step, {ECO_AGENTS} agents + a 256x256 field: median {median:.3f} ms, "
        f"fastest {fastest:.3f} ms (gate {ECOSYSTEM_GATE_MS} ms: {'pass' if eco_ok else 'FAIL'})"
    )
    churn_ok = churn >= CHURN
    print(
        f"  over the timed steps: {low} to {high} agents, {born} born, {died} died; "
        f"{churn:.0%} of steps had a death (gate {CHURN:.0%}: {'pass' if churn_ok else 'FAIL'})"
    )

    forward = bench_forward(args.ticks)
    median, fastest = forward["float64"]
    forward_ok = median <= FORWARD_GATE_MS
    print(
        f"brain forward, {BRAINS} brains 16-16-4, float64: median {median:.3f} ms, "
        f"fastest {fastest:.3f} ms (gate {FORWARD_GATE_MS} ms: {'pass' if forward_ok else 'FAIL'})"
    )
    median, fastest = forward["view"]
    view_ok = median <= FORWARD_GATE_MS
    print(
        f"brain forward, {BRAINS} brains 16-16-4, float64 from Genome.weights: median "
        f"{median:.3f} ms, fastest {fastest:.3f} ms "
        f"(gate {FORWARD_GATE_MS} ms: {'pass' if view_ok else 'FAIL'})"
    )
    median, fastest = forward["float32"]
    single_ok = median <= FORWARD32_GATE_MS
    print(
        f"brain forward, {BRAINS} brains 16-16-4, float32: median {median:.3f} ms, "
        f"fastest {fastest:.3f} ms (gate {FORWARD32_GATE_MS} ms: {'pass' if single_ok else 'FAIL'})"
    )
    timings, ratios = bench_class(args.ticks)
    class_ok = True
    print("class against arrays, in turns (all cores once a step costs about 0.25 ms a run):")
    for model, n, version in timings:
        median, fastest = timings[model, n, version]
        line = f"  {model}, {n} agents, {version}: median {median:.3f} ms, fastest {fastest:.3f} ms"
        if (model, n, version) in ratios:
            ratio = ratios[model, n, version]
            fast_enough = ratio >= 1.0
            class_ok &= fast_enough
            line += f" ({ratio:.2f}x the arrays, per step: {'pass' if fast_enough else 'FAIL'}"
            if version == "class, steering":
                hand = timings[model, n, "class"][0] / median
                line += f"; {hand:.2f}x the hand-written step"
            line += ")"
        print(line)
    fluid_ok = True
    for edge in ("wrap", "closed"):
        median, fastest = bench_fluid(args.ticks, edge)
        ok = median <= FLUID_GATE_MS
        fluid_ok &= ok
        print(
            f"fluid step, {FLUID_CELLS[0]}x{FLUID_CELLS[1]} cells, current on, {FLUID_AGENTS} "
            f"agents dragging, {edge}: median {median:.3f} ms, fastest {fastest:.3f} ms "
            f"(gate {FLUID_GATE_MS} ms: {'pass' if ok else 'FAIL'})"
        )
    wide, hand, ratio = bench_wide(args.ticks)
    wide_ok = ratio <= WIDE_GATE
    print(
        f"wide class, {WIDE_FIELDS} fields, {WIDE_AGENTS} agents, one core: median {wide[0]:.3f} "
        f"ms, fastest {wide[1]:.3f} ms; hand-written loop: median {hand[0]:.3f} ms "
        f"({ratio:.2f}x the hand-written loop, per step; gate {WIDE_GATE}x: "
        f"{'pass' if wide_ok else 'FAIL'})"
    )
    gates = (
        tree_ok,
        boids_ok,
        eco_ok,
        churn_ok,
        forward_ok,
        view_ok,
        single_ok,
        class_ok,
        fluid_ok,
        wide_ok,
    )
    if args.check and not all(gates):
        sys.exit(1)


if __name__ == "__main__":
    main()
