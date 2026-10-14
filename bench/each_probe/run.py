"""Probe (not shipped): agents as a class with a compiled step, against kiln.agents.

    uv run python bench/each_probe/run.py forage|flock [--check]

"flock" is in flock.py, whose docstring says what it checks.

"forage": hungry agents seek the food, the others wander, all pay energy. It checks:

- the class against kiln.agents over 60 steps, with the wander strength at 0 (so no random
  draws), sated agents close enough to hunger that many switch branch, some agents still
  and some on the food;
- the class compiled against the same class in debug mode over 10 steps with wander on,
  both random generators seeded alike;
- that ``return`` inside a loop ends the agent's step, and that a local named like a field
  or like the rewrite's own row index doesn't change the result.

Then it times one step of the class and of kiln.agents at 100 to 30,000 agents: with
wander on (half the agents draw two random numbers each), and with every agent hungry (no
random numbers, so the table shows the loop, not the generator). --check exits 1 if a
result differs by more than TOLERANCE.
"""

import argparse
import math
import os
import statistics
import sys
import time

import numba
import numpy as np
from agent import Agent

from kiln import agents

MAX_SPEED = 90.0
DT = 1 / 60
FOOD = (500.0, 500.0)
FOOD_AT = np.array(FOOD)
TOLERANCE = 1e-9
SIZES = (100, 1_000, 10_000, 30_000)


class Forager(Agent):
    energy: float = 1.5

    def step(self, dt, fx, fy, wander):
        if self.energy < 1.0:  # seek the food at full speed; on the food, stop
            dx, dy = fx - self.pos[0], fy - self.pos[1]
            d = math.hypot(dx, dy)
            k = MAX_SPEED / d if d > 0 else 0.0
            ax = dx * k - self.vel[0]
            ay = dy * k - self.vel[1]
        else:  # wander: a random push, sideways to the velocity if the agent moves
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


class DebugForager(Forager, debug=True):
    pass


class EarlyReturn(Agent):
    energy: float = 0.0

    def step(self):
        for k in range(3):
            if k == 0:
                return
        self.energy += 1.0


class SameNames(Agent):
    energy: float = 0.0

    def step(self):
        energy = self.energy  # a local named like the field
        for _i in range(2):  # a loop variable named like the old row index
            energy += 1.0
        self.energy = energy + 1.0


def arrays_forage(pop, food, wander, rng):
    hungry = pop.energy < 1.0
    force = np.where(
        hungry[:, None], agents.seek(pop, food, MAX_SPEED), agents.wander(pop, wander, rng)
    )
    pop.vel += force * DT
    pop.step(DT, MAX_SPEED)
    pop.energy -= 0.05 * DT


def arrays_seek(pop, food):
    pop.vel += agents.seek(pop, food, MAX_SPEED) * DT
    pop.step(DT, MAX_SPEED)
    pop.energy -= 0.05 * DT


@numba.njit
def seed_numba(seed):
    np.random.seed(seed)


def start(n, seed=1):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, 1000, (n, 2))
    vel = rng.normal(0, 40, (n, 2))
    energy = np.where(rng.random(n) < 0.5, 0.5, 1.5)  # half of them hungry
    return pos, vel, energy


def edge_start(n, seed=2):
    """Inputs that reach every path: branch switches, still agents, agents on the food."""
    pos, vel, energy = start(n, seed)
    rng = np.random.default_rng(seed)
    sated = energy >= 1.0
    energy[sated] = rng.uniform(1.0, 1.04, sated.sum())  # 60 steps take 0.05 off
    vel[: n // 10] = 0.0
    pos[n // 10 : n // 10 + 5] = FOOD
    return pos, vel, energy


def largest_difference(a, b):
    return max(float(np.abs(getattr(a, f) - getattr(b, f)).max()) for f in ("pos", "vel", "energy"))


def check_against_arrays(n=5_000):
    pos, vel, energy = edge_start(n)
    ours = Forager.population(n, pos=pos, vel=vel, energy=energy)
    theirs = agents.Population(n, energy=energy.copy())
    theirs.pos[:], theirs.vel[:] = pos, vel
    switched = int(((energy >= 1.0) & (energy - 60 * 0.05 * DT < 1.0)).sum())
    rng = np.random.default_rng(0)
    for _ in range(60):
        Forager.run(ours, DT, *FOOD, 0.0)
        arrays_forage(theirs, np.array(FOOD), 0.0, rng)
    return largest_difference(ours, theirs), switched


def check_debug(n=500):
    pos, vel, energy = edge_start(n)
    fast = Forager.population(n, pos=pos, vel=vel, energy=energy)
    slow = DebugForager.population(n, pos=pos, vel=vel, energy=energy)
    seed_numba(7)
    np.random.seed(7)
    for _ in range(10):
        Forager.run(fast, DT, *FOOD, 30.0)
        DebugForager.run(slow, DT, *FOOD, 30.0)
    return largest_difference(fast, slow)


def check_rewrite():
    """Max error of EarlyReturn (expect 0) and SameNames (expect 3) over 4 agents."""
    early = EarlyReturn.population(4)
    EarlyReturn.run(early)
    names = SameNames.population(4)
    SameNames.run(names)
    return float(np.abs(early.energy - 0.0).max()), float(np.abs(names.energy - 3.0).max())


def median_ms(step, most=30):
    step()
    times = []
    for _ in range(most):
        t = time.perf_counter()
        step()
        times.append(time.perf_counter() - t)
    return statistics.median(times) * 1e3


def time_forage():
    print(f"{'agents':>7} {'class':>8} {'arrays':>8} {'gain':>6}  | all hungry, no random numbers:")
    for n in SIZES:
        pos, vel, energy = start(n)
        ours = Forager.population(n, pos=pos, vel=vel, energy=energy)
        theirs = agents.Population(n, energy=energy.copy())
        theirs.pos[:], theirs.vel[:] = pos, vel
        rng = np.random.default_rng(0)
        a = median_ms(lambda ours=ours: Forager.run(ours, DT, *FOOD, 30.0))
        b = median_ms(lambda theirs=theirs, rng=rng: arrays_forage(theirs, FOOD_AT, 30.0, rng))
        hungry = np.full(n, 0.5)
        ours = Forager.population(n, pos=pos, vel=vel, energy=hungry)
        theirs = agents.Population(n, energy=hungry.copy())
        theirs.pos[:], theirs.vel[:] = pos, vel
        c = median_ms(lambda ours=ours: Forager.run(ours, DT, *FOOD, 30.0))
        d = median_ms(lambda theirs=theirs: arrays_seek(theirs, FOOD_AT))
        print(
            f"{n:>7} {a:8.3f} {b:8.3f} {b / a:5.1f}x  | "
            f"class {c:7.3f}  arrays {d:7.3f}  {d / c:5.1f}x"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scenario", choices=("forage", "flock"))
    parser.add_argument("--check", action="store_true", help="exit 1 if a result differs")
    args = parser.parse_args()
    load = os.getloadavg()
    print(f"load average {load[0]:.2f} {load[1]:.2f} {load[2]:.2f}")
    if args.scenario == "flock":
        main_flock(args.check)
        return

    t = time.perf_counter()
    pos, vel, energy = start(10)
    Forager.run(Forager.population(10, pos=pos, vel=vel, energy=energy), DT, *FOOD, 30.0)
    print(f"first run, with compiling: {(time.perf_counter() - t) * 1e3:.0f} ms")

    arrays, switched = check_against_arrays()
    debug = check_debug()
    early, names = check_rewrite()
    print(f"class vs kiln.agents, 60 steps, {switched} agents switch branch: {arrays:.1e}")
    print(f"compiled vs debug, 10 steps, wander on: {debug:.1e}")
    print(f"return inside a loop: {early:.1e}; locals named like fields or _i: {names:.1e}")
    ok = max(arrays, debug, early, names) <= TOLERANCE and switched > 0
    print(f"match ≤{TOLERANCE:.0e}: {'pass' if ok else 'FAIL'}")
    time_forage()
    if args.check and not ok:
        sys.exit(1)


def main_flock(check):
    import flock

    one_step, cores, debug, drift, capped, refused = flock.check()
    print(f"agents starting above the speed cap: {capped}")
    print(f"a shared-array write on all cores is refused: {refused}")
    print(f"one step, class vs kiln.agents: {one_step:.1e}")
    print(f"one step, class on one core vs all cores: {cores:.1e}")
    print(f"3 steps, compiled vs debug: {debug:.1e}")
    print(f"60 steps, class vs kiln.agents (chaotic, not gated): {drift:.1e}")
    ok = max(one_step, cores, debug) <= TOLERANCE and capped > 0 and refused
    print(f"match ≤{TOLERANCE:.0e}: {'pass' if ok else 'FAIL'}")
    flock.time_flock()
    if check and not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
