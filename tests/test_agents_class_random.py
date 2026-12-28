"""Random numbers inside an agent class's step: ``self.random()`` and ``self.normal()``.

A draw is a function of the run's key (taken from the ``rng`` passed to ``run``), the
agent's id and how many draws its step has made: nothing shared. So the same seed must
give the same agents on one core and on all of them, with any number of threads, compiled
or with ``debug=True``, and whether other agents were spawned or killed; each run must
draw afresh. The generator is Philox-4x32-10, checked against Random123's known answers,
and its draws against what uniform and normal numbers must look like.
"""

import hashlib
import inspect
import math
import os
import subprocess
import sys
import textwrap
import types

import numba
import numpy as np
import pytest
from conftest import raises_bad_type

from kiln import agents
from kiln.agents import _compile, _one, _rng
from kiln.agents import agent as agent_module


class Draws(agents.Agent):
    u: float = 0.0
    z: float = 0.0
    v: float = 0.0  # a draw taken only by some agents, so the agents draw unlike counts
    wx: float = 0.0

    def step(self, mu, sigma):
        self.u = self.random()
        self.z = self.normal(mu, sigma)
        if self.u < 0.5:
            self.v = self.random() + self.normal()
        self.wx, wy = agents.wander(self, 2.0)
        self.vel[1] += wy


def debug_of(kind):
    return types.new_class(kind.__name__ + "Debug", (kind,), {"debug": True})


DEBUG = {}


def in_mode(kind, mode, monkeypatch):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1 if mode == "all cores" else 10**12)
    if mode != "debug":
        return kind
    return DEBUG.setdefault(kind, debug_of(kind))


def drawn(kind, n=3_000, seed=5, runs=3, mu=1.0, sigma=2.0):
    pop = kind.population(n, vel=np.ones((n, 2)))
    rng = np.random.default_rng(seed)
    for _ in range(runs):
        kind.run(pop, mu, sigma, rng=rng)
    return np.column_stack([pop.u, pop.z, pop.v, pop.wx, pop.vel[:, 1]])


MODES = ["one core", "all cores", "debug"]


# -- the generator ------------------------------------------------------------------------

# Random123's known answers for philox4x32-10 (kat_vectors): counter, key, result
KNOWN = [
    ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    ((0xFFFFFFFF,) * 4, (0xFFFFFFFF,) * 2, (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
    (
        (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
        (0xA4093822, 0x299F31D0),
        (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
    ),
]


@pytest.mark.parametrize(("counter", "key", "want"), KNOWN)
def test_random_philox_gives_random123s_known_answers(counter, key, want):
    assert _rng.philox(*counter, *key) == want


# What a compiled step calls: the draws' twins, and Philox's rounds through their globals
UNITS = _one.compiled(_rng.gauss).py_func.__globals__["units"]
GAUSS, RANDOM, NORMAL = (_one.compiled(f) for f in (_rng.gauss, _rng.random, _rng.normal))


@numba.njit(inline="always")
def compiled_draw(key, ids, draws, out, j):
    out[j, 0], out[j, 1] = UNITS(key, ids[j], draws[j])
    out[j, 2], out[j, 3] = GAUSS(key, ids[j], draws[j])
    count = np.full(1, draws[j])
    out[j, 4] = RANDOM(key, ids[j], count, 0)
    count[0] = draws[j]
    out[j, 5] = NORMAL(key, ids[j], count, 0, -3.0, 0.5)


@numba.njit(boundscheck=True, error_model="numpy")
def compiled_draws(key, ids, draws):
    out = np.empty((len(ids), 6))
    for j in range(len(ids)):
        compiled_draw(key, ids, draws, out, j)
    return out


@numba.njit(parallel=True, boundscheck=True, error_model="numpy")
def compiled_draws_on_all_cores(key, ids, draws):
    out = np.empty((len(ids), 6))
    for j in numba.prange(len(ids)):
        compiled_draw(key, ids, draws, out, j)
    return out


def python_draws(key, ids, draws):
    rows = []
    for ident, d in zip(ids, draws, strict=True):
        rows.append(
            [
                *_rng.units(key, ident, d),
                *_rng.gauss(key, ident, d),
                _rng.random(key, ident, np.array([d]), 0),
                _rng.normal(key, ident, np.array([d]), 0, -3.0, 0.5),
            ]
        )
    return np.array(rows)


@pytest.mark.slow  # compiles the generator
def test_random_compiled_and_plain_python_draw_the_same_bits():
    # through the twins a step calls, on one core and in a prange (no draw shares state)
    rng = np.random.default_rng(3)
    ids = rng.integers(0, 2**62, 20_000)
    draws = rng.integers(0, 2**31, 20_000)
    edges = [0, 1, 2**32 - 1, 2**32, 2**32 + 1, 2**62]
    ids[: len(edges)], draws[: len(edges)] = edges, [0, 1, 2**31 - 1, 0, 7, 3]
    for key in (np.uint64(0), np.uint64(2**64 - 1), rng.integers(2**64, dtype=np.uint64)):
        want = python_draws(key, ids, draws)
        assert np.array_equal(compiled_draws(key, ids, draws), want)
        assert np.array_equal(compiled_draws_on_all_cores(key, ids, draws), want)


def test_random_units_are_53_bit_numbers_in_zero_to_one():
    u = np.array([_rng.units(9, ident, 0) for ident in range(5_000)]).ravel()
    assert 0.0 <= u.min() and u.max() < 1.0
    assert np.array_equal(u * 2.0**53, np.floor(u * 2.0**53))  # multiples of 2**-53
    assert (u * 2.0**53 % 2 == 1).any()  # and the lowest bit is used


# -- the same draws, however the agents run -----------------------------------------------


@pytest.mark.parametrize("mode", ["all cores", "debug"])
def test_random_one_core_all_cores_and_debug_draw_the_same(monkeypatch, mode):
    one = drawn(in_mode(Draws, "one core", monkeypatch))
    other = drawn(in_mode(Draws, mode, monkeypatch))
    if mode == "all cores":
        assert Draws._step.kernel_cores is not None
    assert np.array_equal(one, other)  # bit for bit


def test_random_a_draw_is_the_key_the_id_and_the_draws_number(one_core):
    pop = Draws.population(50, vel=np.ones((50, 2)))
    Draws.run(pop, 0.0, 1.0, rng=np.random.default_rng(8))
    key = np.random.default_rng(8).integers(2**64, dtype=np.uint64)
    for i, ident in enumerate(pop.id):
        assert pop.u[i] == _rng.units(key, ident, 0)[0]  # the first draw of every step: 0
        assert pop.z[i] == _rng.gauss(key, ident, 1)[0]
        if pop.u[i] < 0.5:
            v = _rng.units(key, ident, 2)[0] + _rng.gauss(key, ident, 3)[0]
            assert pop.v[i] == v
            assert pop.wx[i] != 0.0  # wander, the fifth draw


def test_random_two_runs_draw_afresh_and_the_same_seed_again_draws_the_same(one_core):
    pop = Draws.population(1_000, vel=np.ones((1_000, 2)))
    rng = np.random.default_rng(1)
    Draws.run(pop, 0.0, 1.0, rng=rng)
    first = pop.u.copy()
    Draws.run(pop, 0.0, 1.0, rng=rng)
    assert not np.isin(pop.u, first).any()
    again = Draws.population(1_000, vel=np.ones((1_000, 2)))
    Draws.run(again, 0.0, 1.0, rng=np.random.default_rng(1))
    assert np.array_equal(again.u, first)


def test_random_a_different_seed_draws_differently(one_core):
    assert not np.isin(drawn(Draws, seed=1)[:, 0], drawn(Draws, seed=2)[:, 0]).any()


@pytest.fixture
def one_core(monkeypatch):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 10**12)


def test_random_spawning_and_killing_leave_the_others_draws_alone(one_core):
    n = 2_000
    alone = Draws.population(n, vel=np.ones((n, 2)))
    crowd = Draws.population(n, vel=np.ones((n, 2)))
    crowd.kill(np.arange(n) % 3 == 0)
    crowd.spawn(500, vel=np.ones((500, 2)))  # new ids: new draws
    a, b = np.random.default_rng(4), np.random.default_rng(4)
    for _ in range(2):
        Draws.run(alone, 0.0, 1.0, rng=a)
        Draws.run(crowd, 0.0, 1.0, rng=b)
    survivors = crowd.id < n
    at = alone.index_of(crowd.id[survivors])
    for field in ("u", "z", "v", "wx"):
        assert np.array_equal(getattr(crowd, field)[survivors], getattr(alone, field)[at])
    assert not np.isin(crowd.u[~survivors], alone.u).any()


THREADS = """
import hashlib, sys
import numba, numpy as np
from kiln import agents
from kiln.agents import agent as agent_module

agent_module._CORES_FROM = 1  # all cores from the first run, whatever the step costs

class Draws(agents.Agent):
    u: float = 0.0
    z: float = 0.0

    def step(self, sigma):
        self.u = self.random()
        if self.u < 0.3:
            self.z += self.normal(0.0, sigma)
        wx, wy = agents.wander(self, 2.0)
        self.vel[0] += wx

n = 30_000
pop = Draws.population(n, vel=np.ones((n, 2)))
rng = np.random.default_rng(12)
for _ in range(4):
    Draws.run(pop, 1.5, rng=rng)
assert Draws._step.kernel_cores is not None
digest = hashlib.sha1(b"".join(a.tobytes() for a in (pop.u, pop.z, pop.vel))).hexdigest()
print(numba.get_num_threads(), digest)
"""


def draws_the_same_on(tmp_path, counts):
    script = tmp_path / "threads.py"
    script.write_text(THREADS)
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / "cache"), PYTHONDONTWRITEBYTECODE="1")
    out = {}
    for threads in counts:
        done = subprocess.run(
            [sys.executable, str(script)],
            env=dict(env, NUMBA_NUM_THREADS=str(threads)),
            capture_output=True,
            text=True,
            timeout=240,
        )
        assert done.returncode == 0, done.stderr[-3000:]
        got, digest = done.stdout.split()
        assert int(got) == threads
        out[threads] = digest
    assert len(set(out.values())) == 1, out


def test_random_draws_run_on_3_threads(tmp_path):
    draws_the_same_on(tmp_path, (3,))


@pytest.mark.slow  # a third fresh Python, on up to 12 threads
def test_random_draws_the_same_on_1_3_and_12_threads(tmp_path):
    draws_the_same_on(tmp_path, (1, 3, min(12, os.cpu_count() or 1)))


class Branchy(agents.Agent):
    a: float = 0.0
    b: float = 0.0
    c: float = 0.0
    k: int = 0

    def step(self, p):
        if self.id % 3 == 0:
            return  # before drawing
        if self.random() < p:  # a draw in a condition
            self.a = self.normal(1.0, 2.0)
        else:
            self.a = -self.random()
        s = 0.0
        for _ in range(self.id % 5):  # unlike counts of draws
            s += self.random()
        self.b = s
        while self.random() < 0.5:  # a count that depends on the draws
            self.k += 1
        x = [self.random() for _ in range(2)]
        self.c = x[0] - x[1] + self.random() * self.normal(sigma=0.5)


class InNeighbours(agents.Agent):
    s: float = 0.0
    t: float = 0.0

    def step(self, dt):
        for other in self.neighbours:
            if self.random() < 0.5:  # draws in a neighbour loop
                self.s += other.distance * self.normal()
            fx, fy = agents.seek(self, other.pos, 10.0)  # steering twice, in the loop
            gx, gy = agents.seek(self, other.pos, 20.0)
            px, py = agents.pursue(self, other.pos, other.vel, 5.0)
            self.t += fx + gx + px
            if self.t > 1e9:
                break
        wx, wy = agents.wander(self, 1.0)
        ux, uy = agents.wander(self, 2.0)
        self.vel[0] += (wx + ux) * dt
        self.vel[1] += (wy + uy) * dt


EDGES = {Branchy: (("a", "b", "c", "k"), (0.4,)), InNeighbours: (("s", "t", "vel"), (0.1,))}


def edge_run(kind, mode, n, big, monkeypatch):
    fields, args = EDGES[kind]
    run = in_mode(kind, mode, monkeypatch)
    pop = kind.population(n, vel=np.ones((n, 2)))
    if big:  # ids near 2**62: both halves of the counter's id
        pop.kill(np.ones(n, bool))
        pop._next_id = 2**62 - 3
        pop.spawn(n, vel=np.ones((n, 2)))
    pop.pos[:] = np.random.default_rng(0).uniform(0, 100, (n, 2))
    rng = np.random.default_rng(42)
    for _ in range(3):
        pop.sense(25.0)
        run.run(pop, *args, rng=rng)
    if n == 0:
        return np.zeros((0, 1))
    return np.column_stack([getattr(pop, f).astype(np.float64).reshape(n, -1) for f in fields])


@pytest.mark.parametrize("kind", [Branchy, InNeighbours])
@pytest.mark.parametrize(("n", "big"), [(0, False), (1, False), (1, True), (7, False), (7, True)])
def test_random_edge_cases_draw_the_same_in_every_mode(monkeypatch, kind, n, big):
    one = edge_run(kind, "one core", n, big, monkeypatch)
    for mode in ("all cores", "debug"):
        assert np.array_equal(one, edge_run(kind, mode, n, big, monkeypatch), equal_nan=True)


@pytest.mark.parametrize(
    ("kind", "big"),
    [
        (Branchy, False),
        pytest.param(Branchy, True, marks=pytest.mark.slow),
        pytest.param(InNeighbours, False, marks=pytest.mark.slow),
        pytest.param(InNeighbours, True, marks=pytest.mark.slow),
    ],
)
def test_random_edge_cases_on_all_cores_at_6000(monkeypatch, kind, big):
    one = edge_run(kind, "one core", 6_000, big, monkeypatch)
    assert np.array_equal(one, edge_run(kind, "all cores", 6_000, big, monkeypatch))
    assert kind._step.kernel_cores is not None


def test_random_draws_come_in_the_order_python_evaluates_them(one_core):
    pop = Branchy.population(40)
    Branchy.run(pop, 0.4, rng=np.random.default_rng(9))
    key = np.random.default_rng(9).integers(2**64, dtype=np.uint64)

    def reference(ident):
        d = -1

        def r():
            nonlocal d
            d += 1
            return _rng.units(key, ident, d)[0]

        def g(mu=0.0, sigma=1.0):
            nonlocal d
            d += 1
            return mu + sigma * _rng.gauss(key, ident, d)[0]

        if ident % 3 == 0:
            return 0.0, 0.0, 0.0, 0
        a = g(1.0, 2.0) if r() < 0.4 else -r()
        b = 0.0
        for _ in range(ident % 5):
            b += r()
        k = 0
        while r() < 0.5:
            k += 1
        x = [r() for _ in range(2)]
        return a, b, x[0] - x[1] + r() * g(0.0, 0.5), k

    for j, ident in enumerate(pop.id):
        assert reference(int(ident)) == (pop.a[j], pop.b[j], pop.c[j], pop.k[j])


class Rare(agents.Agent):
    u: float = 0.0

    def step(self, arr):
        self.u = self.random()
        if self.u > 0.9999:  # only the few agents whose draw is above it index out of range
            self.u += arr[100]


def test_random_an_error_after_a_draw_is_found_again_on_all_cores(monkeypatch):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1)
    rng = np.random.default_rng(5)
    at = line_of(Rare, "arr[100]")
    with pytest.raises(IndexError, match=rf"line {at}: `self.u \+= arr\[100\]`"):
        Rare.run(Rare.population(20_000), np.zeros(3), rng=rng)
    assert Rare._step.kernel_cores is not None
    again = np.random.default_rng(5)
    again.integers(2**64, dtype=np.uint64)
    assert rng.bit_generator.state == again.bit_generator.state  # one key: the replay took none


# -- what the draws look like ---------------------------------------------------------------


class Samples(agents.Agent):
    a: float = 0.0
    b: float = 0.0
    z0: float = 0.0
    z1: float = 0.0

    def step(self, mu, sigma):
        self.a = self.random()
        self.b = self.random()
        self.z0 = self.normal(mu, sigma)
        self.z1 = self.normal(mu, sigma)


def lag_one(x):
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


# 99 degrees of freedom, p = 0.001 (Wilson and Hilferty's approximation gives 148.3)
CHI2_99 = 148.2


def chi2(u, bins=100):
    counts = np.bincount(np.minimum((u * bins).astype(int), bins - 1), minlength=bins)
    expected = len(u) / bins
    return float(((counts - expected) ** 2 / expected).sum())


@pytest.fixture(scope="module")
def samples():
    """Two runs of 500,000 agents, four draws each: 1M uniform and 1M normal numbers a run."""
    n = 500_000
    pop = Samples.population(n)
    rng = np.random.default_rng(2026)
    runs = []
    for _ in range(2):
        Samples.run(pop, 0.0, 1.0, rng=rng)
        runs.append({f: getattr(pop, f).copy() for f in ("a", "b", "z0", "z1")})
    return runs


def test_random_uniform_draws_have_the_mean_spread_and_bins_they_should(samples):
    u = np.concatenate([samples[0]["a"], samples[0]["b"]])
    assert len(u) == 1_000_000
    assert u.mean() == pytest.approx(0.5, rel=0.01)
    assert u.std() == pytest.approx(math.sqrt(1 / 12), rel=0.01)
    assert chi2(u) < CHI2_99


def test_random_normal_draws_have_the_mean_spread_and_bins_they_should(samples):
    z = np.concatenate([samples[0]["z0"], samples[0]["z1"]])
    assert abs(z.mean()) < 0.01 and z.std() == pytest.approx(1.0, rel=0.01)
    assert abs(float(((z - z.mean()) ** 3).mean())) < 0.01  # skew
    cdf = 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))  # uniform if z is normal
    assert chi2(cdf) < CHI2_99


def test_random_draws_of_neighbouring_ids_draws_and_runs_are_uncorrelated(samples):
    first, second = samples
    for field in ("a", "z0"):
        assert abs(lag_one(first[field])) < 0.01  # agent i against agent i + 1
    assert abs(float(np.corrcoef(first["a"], first["b"])[0, 1])) < 0.01  # draw 0 against 1
    assert abs(float(np.corrcoef(first["z0"], first["z1"])[0, 1])) < 0.01
    for field in ("a", "z0"):  # run t against run t + 1, agent by agent
        assert abs(float(np.corrcoef(first[field], second[field])[0, 1])) < 0.01


def test_random_normal_scales_by_mu_and_sigma(one_core):
    pop = Samples.population(200_000)
    Samples.run(pop, 3.0, 0.5, rng=np.random.default_rng(6))
    assert pop.z0.mean() == pytest.approx(3.0, abs=0.01 * 0.5)
    assert pop.z0.std() == pytest.approx(0.5, rel=0.01)
    Samples.run(pop, 3.0, 0.0, rng=np.random.default_rng(6))
    assert (pop.z0 == 3.0).all()


# -- the cache, and numba's import ------------------------------------------------------------


def test_random_the_seed_and_the_run_are_arguments_not_compiled_in(one_core):
    pop = Draws.population(10, vel=np.ones((10, 2)))
    Draws.run(pop, 0.0, 1.0, rng=np.random.default_rng(1))
    kernel = Draws._step.kernel
    signatures = len(kernel.signatures)
    for seed in (2, 3):
        Draws.run(pop, 0.0, 1.0, rng=np.random.default_rng(seed))
    assert Draws._step.kernel is kernel and len(kernel.signatures) == signatures


def test_random_cache_key_holds_the_generators_source(monkeypatch):
    digest = hashlib.sha1(inspect.getsource(_rng).encode()).hexdigest()
    Draws.run(Draws.population(4), 0.0, 1.0, rng=np.random.default_rng(0))
    step = Draws._step
    assert f"_rng={digest}" in _compile.fingerprint(step).splitlines()
    monkeypatch.setattr(_compile, "CACHE", True)  # the key holds the fingerprint only then
    name = _compile.build(step).py_func.__name__
    monkeypatch.setattr(_compile, "_RNG", "edited")
    assert _compile.build(step).py_func.__name__ != name  # an edited _rng.py misses


@pytest.mark.slow  # a fresh Python; the fast tier's import test is in test_agents_class.py
def test_random_a_class_that_draws_imports_no_numba_until_it_runs(tmp_path):
    code = textwrap.dedent(
        """
        import sys
        import numpy as np
        from kiln import agents

        class Moth(agents.Agent):
            u: float = 0.0

            def step(self):
                self.u = self.random() + self.normal(0.0, 1.0)

        assert "numba" not in sys.modules
        Moth.run(Moth.population(3), rng=np.random.default_rng(0))
        assert "numba" in sys.modules
        """
    )
    script = tmp_path / "moth.py"  # a file: numba caches nothing for python -c
    script.write_text(code)
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / "cache"))
    done = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]


# -- mistakes ---------------------------------------------------------------------------------


def line_of(kind, text):
    lines, first = inspect.getsourcelines(kind.step)
    return first + next(i for i, s in enumerate(lines) if text in s)


class NoRng(agents.Agent):
    u: float = 0.0

    def step(self):
        self.u = 1.0
        self.u += self.random()


def test_random_a_step_that_draws_needs_the_rng():
    at = line_of(NoRng, "self.random()")
    with pytest.raises(
        TypeError,
        match=rf"line {at}: `self.random\(\)` draws random numbers, so run needs a "
        r"generator: NoRng.run\(pop, \.\.\., rng=rng\)",
    ):
        NoRng.run(NoRng.population(2))


class LongDraw(agents.Agent):
    u: float = 0.0

    def step(self):
        self.u = 1.0 + self.normal(
            0.0,
            2.0,
        )


def test_random_the_missing_rng_message_quotes_the_whole_draw():
    at = line_of(LongDraw, "self.normal(")
    with pytest.raises(TypeError, match=rf"line {at}: `self.normal\(0.0, 2.0\)` draws"):
        LongDraw.run(LongDraw.population(2))


class Plain(agents.Agent):
    u: float = 0.0

    def step(self, dt):
        self.u += dt


@pytest.mark.kiln_messages
@pytest.mark.parametrize("kind", [NoRng, Plain])
@pytest.mark.parametrize(
    "rng",
    [7, np.random.RandomState(1), np.random.default_rng],
    ids=["int", "RandomState", "uncalled"],
)
def test_random_an_rng_that_isnt_a_generator_is_refused_drawing_or_not(kind, rng):
    args = () if kind is NoRng else (0.1,)
    with raises_bad_type(  # beartype's violation under KILN_TYPECHECK=1, Kiln's otherwise
        TypeError,
        match=rf"{kind.__name__}.run: rng is a generator, made once with "
        rf"np.random.default_rng\(seed\); got {type(rng).__name__}",
        param="rng",
    ):
        kind.run(kind.population(2), *args, rng=rng)


def test_random_a_generator_given_for_a_step_parameter_is_told_to_go_by_name():
    with pytest.raises(
        TypeError, match=r"run got a generator for dt, .*; pass the generator by name, as rng=rng"
    ):
        Plain.run(Plain.population(2), np.random.default_rng(0))


def test_random_the_rng_passed_as_a_step_parameter_is_told_to_go_by_name():
    with pytest.raises(
        TypeError, match=r"run got 1 value .*; pass the generator by name, as rng=rng"
    ):
        NoRng.run(NoRng.population(2), np.random.default_rng(0))


def test_random_a_step_that_doesnt_draw_runs_without_an_rng_and_takes_none():
    class Plain(agents.Agent):
        u: float = 0.0

        def step(self):
            self.u += 1.0

    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    Plain.run(Plain.population(2))
    Plain.run(Plain.population(2), rng=rng)
    assert rng.bit_generator.state == state


@pytest.mark.parametrize("name", ["random", "normal"])
def test_random_random_and_normal_are_taken(name):
    with pytest.raises(TypeError, match=rf"{name} is taken"):
        types.new_class("Field", (agents.Agent,), {}, lambda ns: ns.update(
            __annotations__={name: float}))  # fmt: skip
    with pytest.raises(TypeError, match=rf"{name} is taken: {name}\(\) in a step draws"):
        types.new_class("Method", (agents.Agent,), {}, lambda ns: ns.update(
            {name: lambda self: 0.0}))  # fmt: skip


BODIES = {
    "random with an argument": (
        "self.u = self.random(1.0)",
        r"self.random\(1.0\): too many positional arguments; it takes self.random\(\)",
    ),
    "normal with three": (
        "self.u = self.normal(0.0, 1.0, 2.0)",
        r"too many positional arguments; it takes self.normal\(mu=0.0, sigma=1.0\)",
    ),
    "normal with a keyword it doesn't take": (
        "self.u = self.normal(scale=1.0)",
        r"unexpected keyword argument 'scale'",
    ),
    "normal starred": ("self.u = self.normal(*(0.0, 1.0))", r"write out self.normal's arguments"),
    "random on its own": (
        "f = self.random",
        r"self.random draws a random number when it is called, as self.random\(...\)",
    ),
    "a neighbour's random": (
        "for other in self.neighbours:\n            self.u = other.random()",
        r"an agent draws only its own random numbers, self.random\(...\), not other's",
    ),
}


@pytest.mark.parametrize("name", list(BODIES))
def test_random_a_draw_written_wrong_is_refused_on_its_line(tmp_path, name):
    body, says = BODIES[name]
    source = (
        "from kiln import agents\n\n\nclass Bad(agents.Agent):\n    u: float = 0.0\n\n"
        f"    def step(self):\n        {body}\n"
    )
    path = tmp_path / "bad_step.py"
    path.write_text(source)
    code = compile(source, str(path), "exec")
    with pytest.raises(TypeError, match=says) as error:
        exec(code, {"__name__": "bad_step"})
    assert f"line {body.count(chr(10)) + 8}" in str(error.value)


NESTED = {
    "a def": (
        "def f():\n            return self.random()\n        self.u = f()",
        r"line 9: a function inside step can't draw self.random\(\); draw in step and pass "
        r"the number, as x = self.random\(\), then f\(x\)",
    ),
    "a lambda": (
        "f = lambda: self.normal(0.0, 1.0)\n        self.u = f()",
        r"line 8: a function inside step can't draw self.normal\(\)",
    ),
    "a generator expression": (
        "self.u = sum(self.random() for _ in range(3))",
        r"line 8: a compiled step can't draw self.random\(\) in a generator expression; make "
        r"it a list, as sum\(\[self.random\(\) for _ in range\(3\)\]\)",
    ),
}


@pytest.mark.parametrize("name", list(NESTED))
def test_random_a_draw_in_a_nested_function_or_generator_says_what_to_do(tmp_path, name):
    body, says = NESTED[name]
    source = (
        "from kiln import agents\n\n\nclass Bad(agents.Agent):\n    u: float = 0.0\n\n"
        f"    def step(self):\n        {body}\n"
    )
    path = tmp_path / "nested_step.py"
    path.write_text(source)
    with pytest.raises(TypeError, match=says):
        exec(compile(source, str(path), "exec"), {"__name__": "nested_step"})


class ListDraws(agents.Agent):
    u: float = 0.0

    def step(self):
        self.u = sum([self.random() for _ in range(3)])


def test_random_draws_in_a_list_comprehension_run(one_core):
    pop = ListDraws.population(5)
    ListDraws.run(pop, rng=np.random.default_rng(1))
    key = np.random.default_rng(1).integers(2**64, dtype=np.uint64)
    units = [[_rng.units(key, i, d)[0] for d in range(3)] for i in pop.id]
    want = [0 + a + b + c for a, b, c in units]  # in order: Python's sum() compensates
    assert pop.u.tolist() == want


class Spread(agents.Agent):
    z: float = 0.0

    def step(self, sigma):
        self.z = self.normal(0.0, sigma)


@pytest.mark.parametrize("mode", MODES)
def test_random_a_negative_sigma_is_a_value_error_on_its_line(monkeypatch, mode):
    kind = in_mode(Spread, mode, monkeypatch)
    at = line_of(Spread, "self.normal")
    match = (
        "sigma must be 0 or more" if mode == "debug" else rf"line {at}: .*sigma must be 0 or more"
    )
    with pytest.raises(ValueError, match=match):
        kind.run(kind.population(20), -1.0, rng=np.random.default_rng(0))


def test_random_outside_a_step_is_refused():
    with pytest.raises(TypeError, match=r"self.random\(\) draws an agent's random number inside"):
        Draws().random()
    with pytest.raises(TypeError, match=r"self.normal\(mu, sigma\) draws"):
        Draws().normal(0.0, 1.0)
