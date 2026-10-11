"""Benchmark kiln.agents: the behaviour-tree tick.

    uv run python bench/agents.py [--ticks 300] [--check]

"tree tick" ticks a 12-node tree (four branches: recharge with memory, flee, take off
with memory, perform) for 5,000 agents whose leaves move them, drain and charge their
batteries, so agents spread over every branch and preempt each other. It reports the
median and the fastest tick. --check exits 1 if the median is above TREE_GATE_MS. The
header prints the load average: above LOAD_WARN, timings run high and the gate is not
trustworthy.
"""

import argparse
import os
import statistics
import sys
import time

import numpy as np

from kiln import agents
from kiln.agents import Status

TREE_GATE_MS = 2.0
TREE_AGENTS = 5_000
LOAD_WARN = 2.0


class Swarm:
    """A stand-in population: the arrays the bench tree's leaves read and write."""

    def __init__(self, n, rng):
        self.pos = rng.uniform(-100, 100, (n, 2))
        self.vel = np.zeros((n, 2))
        self.home = rng.uniform(-100, 100, (n, 2))
        self.threat = np.array([0.0, 0.0])
        self.battery = rng.uniform(0, 1, n)
        self.airborne = rng.random(n) < 0.5

    def __len__(self):
        return len(self.pos)


@agents.condition
def battery_low(pop, idx):
    return pop.battery[idx] < 0.2


@agents.leaf
def fly_home(pop, idx):
    offset = pop.home[idx] - pop.pos[idx]
    dist = np.linalg.norm(offset, axis=1)
    pop.vel[idx] = offset / np.maximum(dist, 1e-9)[:, None] * 4.0
    pop.pos[idx] += pop.vel[idx]
    return np.where(dist < 4.0, Status.SUCCESS, Status.RUNNING)


@agents.leaf
def charge(pop, idx):
    pop.airborne[idx] = False
    pop.vel[idx] = 0.0
    pop.battery[idx] = np.minimum(pop.battery[idx] + 0.05, 1.0)
    return np.where(pop.battery[idx] >= 1.0, Status.SUCCESS, Status.RUNNING)


@agents.condition
def threat_near(pop, idx):
    return np.linalg.norm(pop.pos[idx] - pop.threat, axis=1) < 20.0


@agents.leaf
def flee(pop, idx):
    away = pop.pos[idx] - pop.threat
    pop.pos[idx] += away / np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None] * 2.0
    return Status.RUNNING


@agents.condition
def is_grounded(pop, idx):
    return ~pop.airborne[idx]


@agents.leaf
def take_off(pop, idx):
    pop.airborne[idx] = True
    return Status.SUCCESS


@agents.leaf
def perform(pop, idx):
    pop.battery[idx] -= 0.01
    pop.pos[idx] += pop.vel[idx] * 0.1
    return Status.RUNNING


def bench_tree(ticks):
    rng = np.random.default_rng(0)
    pop = Swarm(TREE_AGENTS, rng)
    root = agents.Selector(
        agents.Sequence(battery_low, fly_home, charge, memory=True),
        agents.Sequence(threat_near, flee),
        agents.Sequence(is_grounded, take_off, memory=True),
        perform,
    )
    tree = agents.Tree(pop, root)
    assert len(tree.nodes) == 12
    times = []
    for i in range(ticks + 30):
        pop.threat = np.array([np.cos(i * 0.05), np.sin(i * 0.05)]) * 60.0
        t0 = time.perf_counter()
        tree.tick()
        if i >= 30:  # warm-up
            times.append((time.perf_counter() - t0) * 1000.0)
    branches = (tree.counts[[1, 5, 8, 11]].sum(axis=1)).tolist()
    return statistics.median(times), min(times), branches


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticks", type=int, default=300)
    parser.add_argument("--check", action="store_true", help="exit 1 if a gate fails")
    args = parser.parse_args()

    load = os.getloadavg()
    print(f"load average {load[0]:.2f} {load[1]:.2f} {load[2]:.2f}")
    if load[0] > LOAD_WARN:
        print(f"warning: load above {LOAD_WARN}; timings run high")

    median, fastest, branches = bench_tree(args.ticks)
    ok = median <= TREE_GATE_MS
    print(
        f"tree tick, {TREE_AGENTS} agents x 12 nodes: median {median:.3f} ms, "
        f"fastest {fastest:.3f} ms (gate {TREE_GATE_MS} ms: {'pass' if ok else 'FAIL'})"
    )
    print(f"  agents reaching recharge, flee, take off, perform on the last tick: {branches}")
    if args.check and not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
