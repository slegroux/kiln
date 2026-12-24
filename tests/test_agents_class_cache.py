"""agents.Agent in fresh processes: what imports numba, numba's cache on disk, a class in a
notebook cell, ``python -c`` and stdin.

Each sketch runs in a Python of its own, with numba's cache in a directory of its own.
"""

import os
import subprocess
import sys

import numpy as np
import pytest
from _class_helpers import GATE_S

from kiln import agents

pytest_plugins = ["_class_helpers"]  # the one_core and all_cores fixtures


IMPORTS = """
import sys
from kiln import agents

class Grower(agents.Agent):
    size: float = 0.0

    def step(self, dt):
        self.size += dt

assert "numba" not in sys.modules, "defining an Agent class imported numba"
pop = Grower.population(2)
Grower.run(pop, 1.0)
assert "numba" in sys.modules and pop.size.tolist() == [1.0, 1.0]
"""

CONSTS = """
import os

import numpy as np

OTHER = {other}
F32 = np.float32({f32})  # a numpy scalar
I64 = np.int64(os.environ["SKETCH_I64"])  # a numpy scalar computed at start-up
"""

PARAMS = "P = {p}\n"  # read by a helper, not by the step

WORLD = "SIZE = {size}\n"  # cfg/world.py, a package's submodule

HELPERS = """
import os

import numba
from params import P

HK = float(os.environ["HELPER_K"])


@numba.njit
def bump(x):
    return x * {bump}


@numba.njit
def from_env(x):
    return x * HK


@numba.njit
def from_params(x):
    return x * P
"""

SKETCH = """
import os
from math import hypot

import cfg.world
import consts
from helpers import bump, from_env, from_params

from kiln import agents

BONUS = {bonus}
SCALE = float(os.environ["SKETCH_SCALE"])


class Grower(agents.Agent):
    size: float = 0.0

    def step(self, dt):
        outside = consts.OTHER + consts.F32 + consts.I64 + cfg.world.SIZE + hypot(3.0, 4.0)
        helpers = bump(1.0) + from_env(1.0) + from_params(1.0)
        self.size += (BONUS + SCALE + outside + helpers) * dt
"""

RUN_SKETCH = """
import time

import sketch

pop = sketch.Grower.population(4)
t = time.perf_counter()
sketch.Grower.run(pop, 1.0)
seconds = time.perf_counter() - t
hits = sum(sketch.Grower._step.kernel.stats.cache_hits.values())

import wide  # past 30 arrays, a call numba can't inline: a module no run edits

wpop = wide.Wide.population(2)
wide.Wide.run(wpop, 1.0)
whits = sum(wide.Wide._step.kernel.stats.cache_hits.values())
print(f"{float(pop.size[0])!r} {hits} {seconds!r}", whits, wide.Wide._step.cached, wpop.f30[0])
"""

WIDE_SKETCH = """
from kiln import agents


class Wide(agents.Agent):
{fields}

    def step(self, dt):
{body}
""".format(
    fields="\n".join(f"    f{j}: float = 0.0" for j in range(31)),
    body="\n".join(f"        self.f{j} += dt" for j in range(31)),
)

# Each run changes one input (or none); the result must be their sum, plus 5 for hypot.
START = dict(
    bonus=1.0, scale=10.0, other=100.0, bump=1000.0, f32=0.5, i64=20000, size=3e5,
    henv=4e6, p=5e7,
)  # fmt: skip
EDITS = []
for what, change in (
    ("first run", {}),
    ("nothing changed", {}),
    ("environment", dict(scale=20.0)),
    ("other module's constant", dict(other=200.0)),
    ("helper in another file", dict(bump=2000.0)),
    ("helper's global from the environment", dict(henv=8e6)),
    ("helper's global from a third file", dict(p=6e7)),
    ("a numpy float32 constant", dict(f32=0.25)),
    ("a numpy int64 from the environment", dict(i64=30000)),
    ("a package submodule's constant", dict(size=4e5)),
    ("the sketch's own constant", dict(bonus=2.0)),
    ("nothing changed", {}),
):
    EDITS.append((what, {**(EDITS[-1][1] if EDITS else START), **change}))


def child(path, cache, folder, **env):
    """Runs the script at ``path`` in a fresh Python, with numba's cache in ``cache``.

    Python's .pyc files are off, so an edited module is always read again: a .pyc is
    trusted when the source's size and time in whole seconds match, which two quick
    edits of the same length do.
    """
    inherited = {k: v for k, v in os.environ.items() if k != "KILN_AGENTS_CACHE"}
    env = dict(inherited, **env, NUMBA_CACHE_DIR=str(cache), PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join([str(folder), env.get("PYTHONPATH", "")])
    done = subprocess.run(
        [sys.executable, str(path)], env=env, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout.split()


def write(path, text):
    """Writes ``text`` only if it differs, so an unchanged file keeps its time, as an
    unedited file would."""
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def sketch(folder, v):
    """Writes the sketch's files for the values ``v``; returns the environment it reads."""
    (folder / "cfg").mkdir(exist_ok=True)
    write(folder / "cfg" / "__init__.py", "")
    write(folder / "cfg" / "world.py", WORLD.format(size=v["size"]))
    write(folder / "sketch.py", SKETCH.format(bonus=v["bonus"]))
    write(folder / "consts.py", CONSTS.format(other=v["other"], f32=v["f32"]))
    write(folder / "params.py", PARAMS.format(p=v["p"]))
    write(folder / "helpers.py", HELPERS.format(bump=v["bump"]))
    write(folder / "run_sketch.py", RUN_SKETCH)
    write(folder / "wide.py", WIDE_SKETCH)
    return dict(SKETCH_SCALE=str(v["scale"]), HELPER_K=str(v["henv"]), SKETCH_I64=str(v["i64"]))


def expected(v):
    return sum(v.values()) + 5.0  # hypot(3, 4)


def test_import_and_class_load_no_numba_until_the_first_run(tmp_path):
    write(tmp_path / "imports.py", IMPORTS)
    child(tmp_path / "imports.py", tmp_path / "cache", tmp_path)


def check_the_cache_through(tmp_path, edits, timed=False):
    cache = tmp_path / "cache"
    seen = []
    for what, v in edits:
        env = sketch(tmp_path, v)
        result, hits, seconds, *wide = child(tmp_path / "run_sketch.py", cache, tmp_path, **env)
        seen.append((what, float(result), expected(v), int(hits), float(seconds)))
        # many fields: cold on the first run, then loaded from the cache on every other
        assert wide == ["0" if len(seen) == 1 else "1", "True", "1.0"], (what, wide)
    for what, result, wanted, hits, seconds in seen:
        assert result == wanted, f"{what}: stale result, {seen}"
        if what == "nothing changed":
            assert hits > 0, f"{what}: missed the cache, {seen}"
            if timed:  # a seconds gate flakes in the parallel tier: the perf test checks it
                assert seconds < GATE_S, f"{what}: warm first step took {seconds:.2f} s"
        else:
            assert hits == 0, f"{what}: loaded a kernel from before the change, {seen}"


def test_cache_cold_misses_warm_hits_and_an_edit_gives_the_new_result(tmp_path):
    # First run, nothing changed, the environment, another module's constant, a helper in
    # another file, a numpy float32 constant: one of each route to a stale kernel.
    check_the_cache_through(tmp_path, [EDITS[i] for i in (0, 1, 2, 3, 4, 7)])


@pytest.mark.perf  # serial, after the parallel run: a wall-clock gate flakes beside 5 workers
def test_a_warm_first_step_is_fast(tmp_path):
    check_the_cache_through(tmp_path, EDITS[:2], timed=True)


@pytest.mark.slow  # twelve fresh Pythons: every kind of global a step can read
def test_cache_cold_misses_warm_hits_and_every_edit_gives_the_new_result(tmp_path):
    check_the_cache_through(tmp_path, EDITS)


@pytest.mark.slow  # two fresh Pythons with the cache off; the fast tier checks the cache on
def test_cache_off_nothing_hits(tmp_path):
    env = sketch(tmp_path, START)
    for _ in range(2):
        _, hits, _, wide_hits, *_ = child(
            tmp_path / "run_sketch.py", tmp_path / "cache", tmp_path, **env, KILN_AGENTS_CACHE="0"
        )
        assert int(hits) == 0 and int(wide_hits) == 0


MAIN = """
from kiln import agents


class Grower(agents.Agent):
    size: float = 0.0

    def step(self, dt):
        self.size += dt


if __name__ == "__main__":
    pop = Grower.population(2)
    Grower.run(pop, 1.0)
    print(sum(Grower._step.kernel.stats.cache_hits.values()), Grower._step.cached)
"""


@pytest.mark.slow  # two fresh Pythons; the fast cache test runs a sketch cold, then warm
def test_cache_holds_a_sketch_run_as_main(tmp_path):
    write(tmp_path / "main.py", MAIN)
    runs = [child(tmp_path / "main.py", tmp_path / "cache", tmp_path) for _ in range(2)]
    assert runs == [["0", "True"], ["1", "True"]]


def test_cache_off_for_a_module_loaded_by_path(tmp_path):
    # numba rebuilds a cached kernel by importing its module: one that isn't registered
    # in sys.modules would save a kernel that no process could load.
    import importlib.util

    path = tmp_path / "unregistered.py"
    path.write_text(
        "from kiln import agents\n\n\n"
        "class Grower(agents.Agent):\n"
        "    size: float = 0.0\n\n"
        "    def step(self, dt):\n"
        "        self.size += dt\n\n\n"
        "Grower.run(Grower.population(2), 1.0)\n"
    )
    spec = importlib.util.spec_from_file_location("unregistered", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert "unregistered" not in sys.modules
    assert module.Grower._step.kernel is not None and not module.Grower._step.cached
    assert not list(tmp_path.rglob("*.nbi"))


CORES = """
from kiln import agents
from kiln.agents import agent

agent._CORES_FROM = 4


class Grower(agents.Agent):
    size: float = 0.0

    def step(self, dt):
        self.size += dt


small, large = Grower.population(2), Grower.population(4)
Grower.run(small, 1.0)
Grower.run(large, 1.0)
step = Grower._step
print(
    sum(step.kernel.stats.cache_hits.values()),
    sum(step.kernel_cores.stats.cache_hits.values()),
    step.kernel.py_func.__name__ != step.kernel_cores.py_func.__name__,
    float(small.size.sum() + large.size.sum()),
)
"""


@pytest.mark.slow  # two fresh Pythons, one warm
def test_cache_keeps_one_core_and_all_cores_apart(tmp_path):
    write(tmp_path / "cores.py", CORES)
    runs = [child(tmp_path / "cores.py", tmp_path / "cache", tmp_path) for _ in range(2)]
    assert runs == [["0", "0", "True", "6.0"], ["1", "1", "True", "6.0"]]


WRITER = """
import time

import numpy as np

from kiln import agents


class Ant(agents.Agent):
    def step(self, grid):
        grid[0] += 1.0


pop, grid = Ant.population(10), np.zeros(2)
t = time.perf_counter()
Ant.run(pop, grid)
seconds = time.perf_counter() - t
kernel = Ant._step.kernel
hits, misses = kernel.stats.cache_hits.values(), kernel.stats.cache_misses.values()
print(sum(hits), sum(misses), float(grid[0]), seconds)
"""


@pytest.mark.slow  # two fresh Pythons, one warm
def test_a_step_writing_into_an_array_starts_warm_from_the_cache(tmp_path):
    write(tmp_path / "ants.py", WRITER)
    cold, warm = (child(tmp_path / "ants.py", tmp_path / "cache", tmp_path) for _ in range(2))
    assert cold[:3] == ["0", "2", "10.0"]  # read-only arguments refused, then writable
    assert warm[:3] == ["1", "0", "10.0"]  # straight to the writable kernel on disk
    # how fast that is: test_a_warm_first_step_is_fast, which runs with nothing beside it


# numba's threads on macOS abort the process (rc 134, no traceback) on a parallel kernel
# inside another, or on two Python threads in parallel kernels at once: in a subprocess.
NESTED = """
import numba
import numpy as np

from kiln import agents
from kiln.agents import agent

agent._CORES_FROM = 4


@numba.njit(parallel=True)
def total(a):
    s = 0.0
    for i in numba.prange(len(a)):
        s += a[i]
    return s


class Summer(agents.Agent):
    x: float = 0.0

    def step(self, w):
        self.x = total(w)


pop = Summer.population(1000)
Summer.run(pop, np.ones(10_000))
step = Summer._step
print(step.parallel, step.kernel_cores is None, float(pop.x.min()))
"""

THREADS = """
import threading

from kiln import agents
from kiln.agents import agent

agent._CORES_FROM = 4


class Clock(agents.Agent):
    t: float = 0.0

    def step(self, dt):
        self.t += dt


pops = [Clock.population(20_000) for _ in range(2)]
Clock.run(pops[0], 0.0)  # compiled once, before the threads


def go(pop):
    for _ in range(200):
        Clock.run(pop, 1.0)


threads = [threading.Thread(target=go, args=(p,)) for p in pops]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(Clock._step.kernel_cores is not None, float(pops[0].t.min()), float(pops[1].t.max()))
"""


def test_a_step_calling_a_parallel_function_stays_on_one_core(tmp_path):
    write(tmp_path / "nested.py", NESTED)
    assert child(tmp_path / "nested.py", tmp_path / "cache", tmp_path) == [
        "True", "True", "10000.0"
    ]  # fmt: skip


def test_two_threads_running_all_cores_take_turns(tmp_path):
    write(tmp_path / "threads.py", THREADS)
    assert child(tmp_path / "threads.py", tmp_path / "cache", tmp_path) == [
        "True", "200.0", "200.0"
    ]  # fmt: skip


CFG_PAR = """
import numba

K = 1.0


@numba.njit(parallel=True)
def par(w):
    s = 0.0
    for i in numba.prange(len(w)):
        s += w[i]
    return s
"""

SKETCH_PAR = """
import numba

import cfg_par as cfg
from kiln import agents
from kiln.agents import _compile


@numba.njit
def helper(w):
    return cfg.par(w)


class Summer(agents.Agent):
    x: float = 0.0

    def step(self, w):
        self.x = cfg.K + helper(w)  # cfg reached from the step, and again from helper


print(_compile.calls_parallel(Summer._step))
"""


def parallel_found_under(tmp_path, seeds):
    write(tmp_path / "cfg_par.py", CFG_PAR)
    write(tmp_path / "sketch_par.py", SKETCH_PAR)
    found = [
        child(tmp_path / "sketch_par.py", tmp_path / "cache", tmp_path, PYTHONHASHSEED=str(seed))
        for seed in seeds
    ]
    assert found == [["True"]] * len(seeds)


def test_a_parallel_function_is_found_whatever_order_the_walk_takes(tmp_path):
    parallel_found_under(tmp_path, range(1))


@pytest.mark.slow  # ten fresh Pythons, one hash seed each
def test_a_parallel_function_is_found_under_ten_hash_seeds(tmp_path):
    parallel_found_under(tmp_path, range(10))


PASSED = (
    NESTED.replace("self.x = total(w)", "self.x = f(w)")
    .replace("def step(self, w):", "def step(self, f, w):")
    .replace("Summer.run(pop, np.ones(10_000))", "Summer.run(pop, total, np.ones(10_000))")
)
PASSED = PASSED.replace("print(step.parallel, ", "print(")


def test_a_parallel_function_passed_to_run_stays_on_one_core(tmp_path):
    write(tmp_path / "passed.py", PASSED)
    assert child(tmp_path / "passed.py", tmp_path / "cache", tmp_path) == ["True", "10000.0"]


CELL_STEP = """
import numpy as np
from kiln import agents

class Tired(agents.Agent):
    energy: float = 1.0

    def step(self, dt):
        self.energy -= dt

pop = Tired.population(4)
Tired.run(pop, 0.1)
"""

CELL_TREE = """
from kiln import agents

class Sleeper(agents.Agent):
    energy: float = 1.0

    @agents.leaf
    def tire(self, dt):
        self.energy -= dt
        return agents.SUCCESS

    tree = agents.Sequence(tire)

pop = Sleeper.population(4)
Sleeper.run(pop, 0.1)
"""


@pytest.mark.parametrize("cell", [CELL_STEP, CELL_TREE], ids=["step", "tree"])
def test_a_class_defined_in_a_notebook_cell_compiles_and_runs(cell):
    from IPython.core.interactiveshell import InteractiveShell
    from traitlets.config import Config

    # No history: a shell opens ~/.ipython/profile_default/history.sqlite, one file every
    # concurrent run shares, and waits for whoever holds it (3 s, and it writes a session row).
    config = Config()
    config.HistoryManager.enabled = False
    shell = InteractiveShell(config=config)  # its own namespace, not the process-wide one
    result = shell.run_cell(cell)
    assert result.success, result.error_in_exec or result.error_before_exec
    assert np.allclose(shell.user_ns["pop"].energy, 0.9)


# Runs a cell under a file name, its source held only in linecache, as a notebook does.
IN_LINECACHE = (
    "import linecache, sys\n"
    "name, source = sys.argv[1], sys.argv[2]\n"
    "linecache.cache[name] = (len(source), None, source.splitlines(True), name)\n"
    "space = {'__name__': '__main__'}\n"
    "exec(compile(source, name, 'exec'), space)\n"
    "print(space['pop'].energy.round(6).tolist(), space['Tired']._step.cached)\n"
)


@pytest.mark.parametrize(
    ("name", "cached"),
    [
        ("/tmp/ipykernel_4242/1234567.py", True),  # Jupyter, Quarto, VS Code: numba caches it
        # exec'd, as the docs' still-frames check does: no file on disk, as in marimo
        # (/tmp/marimo_4242/__marimo__cell_Hbol_.py), which numba refuses the same way
        ("cell.qmd", False),
    ],
)
def test_a_cell_numba_has_no_place_to_cache_runs_uncached(tmp_path, name, cached):
    # numba would refuse to compile such a cell with a cache ("no locator available for
    # file"), so Kiln compiles it without one.
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path), IPYTHONDIR=str(tmp_path / "ipython"))
    env.pop("KILN_AGENTS_CACHE", None)
    done = subprocess.run(
        [sys.executable, "-c", IN_LINECACHE, name, CELL_STEP],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.split() == ["[0.9,", "0.9,", "0.9,", "0.9]", str(cached)]


def test_a_cache_set_up_wrong_is_said_rather_than_run_uncached(monkeypatch):
    # Only numba's "no locator available" turns the cache off. Any other refusal, such as
    # NUMBA_CACHE_LOCATOR_CLASSES naming a class numba can't import, is a mistake in the
    # setup, and is raised rather than hidden by running uncached.
    import numba

    from kiln.agents import _compile

    class Rested(agents.Agent):
        energy: float = 1.0

        def step(self, dt):
            self.energy += dt

    monkeypatch.setattr(_compile, "CACHE", True)
    monkeypatch.setattr(numba.core.config, "CACHE_LOCATOR_CLASSES", "no_such_module.Locator")
    with pytest.raises(RuntimeError, match="Failed to import 'no_such_module.Locator'"):
        Rested.run(Rested.population(2), 0.1)


SOURCELESS = """
from kiln import agents

class Tired(agents.Agent):
    energy: float = 1.0
{body}
"""
# No blank line inside a class: the REPL ends it there.
SOURCELESS_BODIES = {
    "step": "    def step(self, dt):\n        self.energy -= dt\n",
    "tree": (
        "    @agents.leaf\n    def tire(self, dt):\n        self.energy -= dt\n"
        "        return agents.SUCCESS\n    tree = agents.Sequence(tire)\n"
    ),
}


# Every way to run without a file for a step; a tree's leaves are looked up the same way.
@pytest.mark.parametrize(
    ("how", "body"), [("-c", "step"), ("stdin", "step"), ("repl", "step"), ("-c", "tree")]
)
def test_a_class_without_a_source_file_is_refused_in_kilns_words(how, body):
    code = SOURCELESS.format(body=SOURCELESS_BODIES[body])
    command = {
        "-c": [sys.executable, "-c", code],
        "stdin": [sys.executable, "-"],
        "repl": [sys.executable, "-i"],  # piped: <stdin>-N, or <stdin-N> on a later 3.13
    }[how]
    done = subprocess.run(
        command,
        input=None if how == "-c" else code + "\n\n",
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode != 0 or how == "repl"  # the REPL goes on after an error
    # the last line of the error, which the REPL's prompts follow
    last = next((s for s in done.stderr.splitlines() if s.startswith("TypeError: ")), "")
    assert last.startswith("TypeError: Tired."), done.stderr[-3000:]
    assert "put the class in a .py file or a notebook cell" in last
    assert "could not get source code" not in done.stderr


FROZEN_CFG = """
K = 1.0
"""
FROZEN = """
import os

import numpy as np

import frozen_cfg as cfg
from kiln import agents

TABLE = np.array([1.0])


class Reader(agents.Agent):
    x: float = 0.0
    y: float = 0.0

    def step(self):
        self.x = TABLE[0]
        self.y = cfg.K


def read(n):
    pop = Reader.population(n)
    Reader.run(pop)
    return f"{pop.x.min()},{pop.x.max()},{pop.y.min()},{pop.y.max()}"


order = [int(n) for n in os.environ["FROZEN_ORDER"].split(",")]
seen = [read(order[0])]
TABLE[0], cfg.K = 2.0, 2.0  # in place: the values the class first ran with stay
seen += [read(n) for n in order[1:]]
print(*seen)
"""


@pytest.mark.slow  # three fresh Pythons, two sharing a cache
def test_module_values_are_frozen_at_the_first_run_for_both_kernels_and_the_cache(tmp_path):
    write(tmp_path / "frozen_cfg.py", FROZEN_CFG)
    write(tmp_path / "frozen.py", FROZEN)
    ones = "1.0,1.0,1.0,1.0"
    script, folder = tmp_path / "frozen.py", tmp_path
    # One core first, then all cores (compiled at 6,000 agents, after the change).
    small_first = child(script, tmp_path / "cache_a", folder, FROZEN_ORDER="10,6000,10")
    assert small_first == [ones] * 3
    # All cores first; the one-core kernel compiles after the change and is saved.
    big_first = child(script, tmp_path / "cache_b", folder, FROZEN_ORDER="6000,10")
    assert big_first == [ones] * 2
    # A fresh process loads that one-core kernel from the cache: it baked 1.0 too.
    fresh = child(script, tmp_path / "cache_b", folder, FROZEN_ORDER="10,6000")
    assert fresh == [ones] * 2


REARMED_PHYS = """
from numba import njit

F = 1.0


@njit
def scale(x):  # reads a module global: numba bakes F when it compiles scale
    return x * F
"""
REARMED = """
import os

import numpy as np

import frozen_cfg as cfg
import rearmed_phys as phys
from kiln import agents
from kiln.agents import agent

TABLE = np.array([1.0])
agent._CORES_FROM = 5_000  # 10 agents run on one core, 6,000 on all, whatever the step costs
agent.rearm()  # kiln.notebook arms the classes before every render, the first one too


class Reader(agents.Agent):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def step(self):
        self.x = TABLE[0]
        self.y = cfg.K
        self.z = phys.scale(1.0)


def read(n):
    pop = Reader.population(n)
    Reader.run(pop)
    columns = [getattr(pop, f) for f in "xyz"]
    return ",".join(str(c[0]) if c.min() == c.max() else "mixed" for c in columns)


TABLE[0] = cfg.K = phys.F = float(os.environ["REARM_START"])
seen = [read(10), read(6000)]
step = Reader._step
kernels = step.kernel, step.kernel_cores
agent.rearm()  # nothing changed: the same kernels
seen += [read(10), read(6000)]
assert step.kernel is kernels[0] and step.kernel_cores is kernels[1]
TABLE[0] = cfg.K = phys.F = 3.0
seen += [read(6000)]  # not armed again: the values it froze
agent.rearm()  # as kiln.notebook does before a render: both kernels read the new values
seen += [read(6000), read(10)]
hits = [sum(k.stats.cache_hits.values()) for k in (step.kernel, step.kernel_cores)]
compiled = list(phys.scale.overloads.values())
TABLE[0] = cfg.K = 4.0  # the helper's own global is unchanged: it is not compiled again
agent.rearm()
seen += [read(10)]
assert list(phys.scale.overloads.values()) == compiled, "an unchanged helper was recompiled"
print(*seen, *hits)
"""


@pytest.mark.slow  # two fresh Pythons sharing a cache
def test_rearm_freezes_both_kernels_again_and_the_cache_keys_follow(tmp_path):
    write(tmp_path / "frozen_cfg.py", FROZEN_CFG)
    write(tmp_path / "rearmed_phys.py", REARMED_PHYS)
    write(tmp_path / "rearmed.py", REARMED)
    ones, threes, fours = "1.0,1.0,1.0", "3.0,3.0,3.0", "4.0,4.0,3.0"
    script, cache = tmp_path / "rearmed.py", tmp_path / "cache"
    first = child(script, cache, tmp_path, REARM_START="1.0")
    # The step's globals and the global its @njit helper reads both follow rearm.
    assert first[:-2] == [ones] * 5 + [threes] * 2 + [fours]
    # A fresh process that starts from the new values loads both kernels the first one
    # built after rearm from the cache: their keys follow the values they froze, and the
    # helper inside them baked the same value.
    fresh = child(script, cache, tmp_path, REARM_START="3.0")
    assert fresh[:-2] == [threes] * 7 + [fours]
    assert all(int(hit) > 0 for hit in fresh[-2:]), fresh
    # With the cache off, a step armed again that reads the same keeps its kernels too
    # (the script checks it), and the values follow as with the cache on.
    off = child(script, tmp_path / "cache_off", tmp_path, REARM_START="1.0", KILN_AGENTS_CACHE="0")
    assert off[:-2] == first[:-2]
