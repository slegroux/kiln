"""A deposit in a class step gives the same field on one core and on all of them.

The step records each agent's deposit and ``run`` adds them after the loop, in agent order,
so the thread split can't change a sum. A crowded population (half the agents in 2% of the
world) that sniffs the trail it lays, run after run, would show a difference of one ulp: a
sniff turns on the comparison of three reads, and the turned agents lay elsewhere.
"""

import numpy as np
import pytest

from kiln import agents
from kiln.agents import agent as agent_module

W, H = 400.0, 240.0
N = 40_000
DT = 1 / 60
RUNS = 30


class Mould(agents.Agent):
    lay: float = 1.0

    def step(self, dt, trail):
        self.vel = agents.sniff(self, trail, 0.7, 9.0, 0.4)
        self.pos += self.vel * dt
        self.pos[0] %= W
        self.pos[1] %= H
        trail.deposit(self.pos, self.lay)
        if self.pos[0] < W / 2:  # a second site, reached by some agents
            trail.deposit(self.pos, 0.5 * self.lay)


def crowd(seed):
    rng = np.random.default_rng(seed)
    pos = rng.uniform((0, 0), (W, H), (N, 2))
    pos[: N // 2] = rng.uniform((180, 108), (180 + 0.14 * W, 108 + 0.14 * H), (N // 2, 2))
    around = rng.uniform(0, 2 * np.pi, N)
    vel = 90.0 * np.column_stack([np.cos(around), np.sin(around)])
    return pos, vel, rng.uniform(0.5, 1.5, N)


def runs(cores, monkeypatch):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    pos, vel, lay = crowd(11)
    pop = Mould.population(N, pos=pos, vel=vel, lay=lay)
    trail = agents.Field((160, 96), (W, H), diffusion=20.0, decay=3.0)
    rng = np.random.default_rng(5)
    for _ in range(RUNS):
        Mould.run(pop, DT, trail, rng=rng)
        trail.step(DT)
    return trail.values.copy(), pop.pos.copy()


@pytest.mark.slow  # compiles the step twice, and 30 runs of 40,000 agents on each
def test_one_core_and_all_cores_give_the_same_field(monkeypatch):
    one_field, one_pos = runs(False, monkeypatch)
    all_field, all_pos = runs(True, monkeypatch)
    assert Mould._step.kernel_cores is not None
    assert np.array_equal(one_pos, all_pos)
    assert np.array_equal(one_field, all_field)
    assert one_field.max() > 10 * one_field.mean()  # the crowd laid a trail, and it shows


class Grazer(agents.Agent):
    energy: float = 0.0

    def step(self, dt, food):
        gx, gy = food.gradient(self.pos)
        turn = 0.6 * (self.random() - 0.5)
        c, s = np.cos(turn), np.sin(turn)
        vx = c * self.vel[0] - s * self.vel[1] + 40.0 * gx
        vy = s * self.vel[0] + c * self.vel[1] + 40.0 * gy
        self.vel[0], self.vel[1] = vx, vy
        self.pos += self.vel * dt
        self.pos[0] %= W
        self.pos[1] %= H
        hungry = self.energy < 2.0
        got = food.take(self.pos, (0.05 if hungry else 0.01) * (1.0 + self.random()))
        self.energy += got - 0.01  # reads hungry's sibling locals and draws after the take
        if hungry and self.random() < 0.1:
            self.vel[0] = -self.vel[0]


def grazes(cores, monkeypatch):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if cores else 10**12)
    pos, vel, _ = crowd(13)
    pop = Grazer.population(N, pos=pos, vel=vel)
    food = agents.Field((160, 96), (W, H), regrowth=0.5, cap=1.0, diffusion=10.0)
    food.values[:] = np.random.default_rng(4).random(food.values.shape)
    rng = np.random.default_rng(6)
    for _ in range(RUNS):
        Grazer.run(pop, DT, food, rng=rng)
        food.step(DT)
    return food.values.copy(), pop.pos.copy(), pop.energy.copy()


@pytest.mark.slow  # compiles both halves twice, and 30 runs of 40,000 agents on each
def test_one_core_and_all_cores_share_a_take_the_same(monkeypatch):
    one = grazes(False, monkeypatch)
    every = grazes(True, monkeypatch)
    assert Grazer._step.kernel_cores is not None
    assert Grazer._step.rest is not None and Grazer._step.rest.kernel_cores is not None
    for a, b in zip(one, every, strict=True):
        assert np.array_equal(a, b)
    assert one[0].min() >= 0.0
    assert one[0].min() < 0.05  # the crowd ate its cells down
