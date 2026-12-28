"""Stores a compiled step makes through Kiln's inlined functions are kept (``_aliases``).

numba's dead-code pass deleted a store into an argument made through a copy of a copy
when its alias search read the copies out of order: after ``food.gradient``, the count of
draws ``self.normal`` moves on, so the next ``self.random()`` drew the same number; and a
take's last store, so no agent reached the rest of its step. The reference is debug mode,
the same rewritten step run as Python, which draws as ``_rng`` says.
"""

import importlib
import importlib.util
import subprocess
import sys
import time
import types

import numpy as np
import pytest
from numba.core import ir_utils

from kiln import agents
from kiln.agents import _aliases, _compile, _rng
from kiln.agents import agent as agent_module

MODES = ["one core", "all cores", "debug"]


def in_mode(kind, mode, monkeypatch):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if mode == "all cores" else 10**12)
    if mode != "debug":
        return kind
    return types.new_class(kind.__name__ + "Debug", (kind,), {"debug": True})


def food(seed=4):
    field = agents.Field((40, 24), (400.0, 240.0))
    field.values[:] = np.random.default_rng(seed).random(field.values.shape)
    return field


class GradientNormalRandom(agents.Agent):
    a: float = 0.0
    b: float = 0.0

    def step(self, food):
        gx, gy = food.gradient(self.pos)
        self.a = self.normal(0.0, 1.0) + gx
        self.b = self.random()


def draws_of(kind, monkeypatch, mode, n=300):
    pos = np.random.default_rng(13).uniform((0, 0), (400, 240), (n, 2))
    kind = in_mode(kind, mode, monkeypatch)
    pop = kind.population(n, pos=pos)
    kind.run(pop, food(), rng=np.random.default_rng(6))
    return pop


def test_a_draw_after_a_gradient_and_a_normal_is_the_next_one(monkeypatch):
    # numba lost normal's count on (draws[row] = draw + 1): random() drew normal's number.
    # Compiled here, not loaded: a kernel cached with the fix passes with the fix taken out
    monkeypatch.setattr(_compile, "CACHE", False)
    pops = {m: draws_of(GradientNormalRandom, monkeypatch, m) for m in MODES}
    for mode in ("one core", "all cores"):
        assert np.array_equal(pops[mode].a, pops["debug"].a), mode
        assert np.array_equal(pops[mode].b, pops["debug"].b), mode
    key = np.random.default_rng(6).integers(2**64, dtype=np.uint64)
    second = [_rng.units(key, i, 1)[0] for i in pops["debug"].id]  # draw 1: after normal's 0
    assert np.array_equal(pops["debug"].b, second)


def test_numbas_alias_search_is_the_fixed_one():
    import numba.parfors.parfor

    assert ir_utils.find_potential_aliases is _aliases.find_potential_aliases
    assert numba.parfors.parfor.find_potential_aliases is _aliases.find_potential_aliases
    numbas = _aliases._FOUND
    assert not hasattr(numbas, "numbas")  # numba's own, not a patch of it
    importlib.reload(_aliases)  # loaded again, it wraps numba's search, not its own patch
    _aliases.install()
    assert _aliases._FOUND is numbas
    assert ir_utils.find_potential_aliases is _aliases.find_potential_aliases


# numba's fault with no Kiln code in it: an inlined overload splits a block, and the dead-code
# pass after it drops normal's take's store, so random() draws the same count again. Stock
# numba returns 3.0; with Kiln's search, 4.0. Also the report for numba upstream.
REPRO = """
import sys
import numba, numpy as np
from numba.extending import overload

if sys.argv[1] == "patched":
    from kiln.agents import _aliases
    _aliases.install()

def ov(x):
    pass

@overload(ov, inline="always")
def _ov(x):
    def impl(x):
        y = x
        for i in range(2):
            y += 1.0
        return y
    return impl

@numba.njit(inline="always")
def take(draws, row):
    draw = draws[row]
    draws[row] = draw + 1
    return draw

@numba.njit(inline="always")
def normal(draws, row, s):
    if s < 0:
        raise ValueError("neg")
    return take(draws, row)

@numba.njit(inline="always")
def random(draws, row):
    return take(draws, row)

@numba.njit
def f(draws, row, s):
    a = ov(1.0)
    b = normal(draws, row, s)
    c = random(draws, row)
    return a + b + c

print(f(np.zeros(3, np.int64), 1, 1.0))
"""


def repro(tmp_path, how: str) -> float:
    script = tmp_path / "repro.py"
    script.write_text(REPRO)
    done = subprocess.run(
        [sys.executable, str(script), how], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    return float(done.stdout.split()[-1])


def test_numbas_own_alias_search_still_loses_the_store_and_kilns_keeps_it(tmp_path):
    # A process of its own, so nothing compiled before changes the IR's block order
    assert repro(tmp_path, "patched") == 4.0
    assert repro(tmp_path, "stock") == 3.0, (
        "stock numba no longer loses the store: it finds every alias of an argument itself, "
        "so kiln/agents/_aliases.py can go (check numba's release notes)"
    )


# --- random step shapes: compiled against debug mode ------------------------------------

# A shape is `acc = 0.0`, then statements from here, each a piece of a step that inlines
# something of Kiln's: a field's read, a draw, a steering call giving a tuple, a branch.
PIECES = [
    "gx, gy = food.gradient(self.pos)\nacc += gx - gy",
    "acc += food.sample(self.pos)",
    "acc += self.random()",
    "acc += self.normal(0.0, 1.0)",
    "acc += self.normal(self.y, 0.5 + self.y * self.y)",  # sigma unknown: its check stays
    "fx, fy = agents.seek(self, (150.0, 120.0), 30.0)\nacc += fx",
    "wx, wy = agents.wander(self, 1.0)\nacc += wy",
    "px, py = agents.pursue(self, (150.0, 120.0), (3.0, -2.0), 30.0, max_lead=2.0)\nacc += px",
    "acc += self.random() if acc > 0.5 else -self.normal(0.0, 1.0)",
    "if self.random() < 0.5:\n    acc += self.normal(0.0, 1.0)",
    "self.y = acc + self.random()",
    "trail.deposit(self.pos, self.random())",
]
# At most one, at the top level: the step runs in two halves around it, acc carried across
TAKE = "acc += food.take(self.pos, (0.05 if acc > 0.0 else 0.01) * (1.0 + self.random()))"
SHAPES = 24


def shape_source(seed):
    rng = np.random.default_rng(seed)
    lines = [PIECES[k] for k in rng.integers(len(PIECES), size=rng.integers(3, 7))]
    if rng.random() < 0.4:
        lines.insert(int(rng.integers(1, len(lines) + 1)), TAKE)
    for field, use in (("food.", PIECES[1]), ("trail.", PIECES[-1])):  # run passes both
        if not any(field in line for line in lines):
            lines.insert(int(rng.integers(len(lines) + 1)), use)
    body = "\n".join(lines + ["self.x = acc"]).replace("\n", "\n        ")
    return (
        "from kiln import agents\n\n\n"
        "class Shape(agents.Agent):\n"
        "    x: float = 0.0\n"
        "    y: float = 0.0\n\n"
        "    def step(self, food, trail):\n"
        "        acc = 0.0\n"
        f"        {body}\n"
    )


def load(path, text):
    """The class in a module written to ``path``, loaded by path (so its kernel isn't cached)."""
    path.write_text(text)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Shape


def test_the_shapes_cover_both_faults():
    # Without _aliases, 13 of the 24 differ from debug mode (checked when it was written)
    sources = [shape_source(s) for s in range(SHAPES)]

    def then(first, second):  # shapes with `second` after `first`
        return sum(first in s and second in s.split(first, 1)[1] for s in sources)

    assert then("gradient", "normal") >= 2 and then("deposit", "normal") >= 3
    assert sum("take" in s and "normal" in s.split("take")[0] for s in sources) >= 3


@pytest.mark.slow  # 24 classes, each compiled for one core and all cores: about a minute cold
def test_random_step_shapes_match_debug_mode(tmp_path, monkeypatch):
    n = 64
    rng = np.random.default_rng(3)
    pos, vel = rng.uniform((0, 0), (400, 240), (n, 2)), rng.normal(0, 20, (n, 2))
    start = time.perf_counter()
    for seed in range(SHAPES):
        source = shape_source(seed)
        shape = load(tmp_path / f"shape_{seed}.py", source)
        got = {}
        for mode in MODES:
            kind = in_mode(shape, mode, monkeypatch)
            pop, meal, trail = kind.population(n, pos=pos, vel=vel), food(), food(5)
            for run in range(2):
                kind.run(pop, meal, trail, rng=np.random.default_rng(run))
            got[mode] = (pop.x, pop.y, meal.values, trail.values)
        for mode in ("one core", "all cores"):
            names = ("x", "y", "food", "trail")
            for name, mine, want in zip(names, got[mode], got["debug"], strict=True):
                assert np.array_equal(mine, want), f"{mode}, {name}, shape {seed}:\n{source}"
    print(f"{SHAPES} shapes in {time.perf_counter() - start:.1f} s")
