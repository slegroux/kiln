"""Probe (not shipped): what an Agent class costs when a sketch starts, and whether the cache
ever hands back a stale kernel.

    uv run python bench/each_probe/coldstart.py [--check]

Every number comes from a fresh Python process, with numba's cache in an empty directory
of its own and Python's .pyc files off (PYTHONDONTWRITEBYTECODE), so an edited file is
always read again:

- imports: numba, then kiln, then the probe;
- the first step of each class (the flock, the flock on all cores, the forager), each in
  a process of its own: cold (compiled and saved), then warm twice (loaded). A warm first
  step includes numba's start-up for its first cached kernel in a process (about 65 ms),
  which a sketch pays once whatever its number of classes;
- a sketch whose step reads a constant of its own, a value from the environment, a
  constant from another module and a compiled helper from another file. Each run changes
  one of them; every result must be the new one, and a run that changes nothing must load
  from the cache;
- the installed size of numba and llvmlite.

--check exits 1 if a warm run misses the cache, takes 1 s or more (the plan's gate), or a
result is stale.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
GATE_MS = 1000.0

IMPORTS = """
import time
t = time.perf_counter(); import numba; a = time.perf_counter()
import kiln.agents; b = time.perf_counter()
import agent; c = time.perf_counter()
print(f"{(a - t) * 1e3:.0f} {(b - a) * 1e3:.0f} {(c - b) * 1e3:.0f}")
"""

FIRST_STEP = """
import sys, time
import flock, run
which = sys.argv[1]
if which == "forage":
    kind = run.Forager
    p, v, e = run.start(10)
    pop = kind.population(10, pos=p, vel=v, energy=e)
    go = lambda: kind.run(pop, run.DT, *run.FOOD, 30.0)
else:
    kind = flock.Boid if which == "flock" else flock.ParallelBoid
    w, h, pos, vel = flock.flock(1000)
    pop = flock.population(kind, pos, vel)
    pop.sense(flock.R)  # numpy's first sense, outside the timed step
    go = lambda: kind.run(pop, flock.DT, w, h)
t = time.perf_counter(); go(); ms = (time.perf_counter() - t) * 1e3
print(f"{ms:.0f} {sum(kind._spec.kernel.stats.cache_hits.values())}")
"""

CONSTS = "OTHER = {other}\n"

HELPERS = """
import numba


@numba.njit
def bump(x):
    return x * {bump}
"""

SKETCH = """
import os

import consts
from agent import Agent
from helpers import bump

BONUS = {bonus}
SCALE = float(os.environ["SKETCH_SCALE"])


class Grower(Agent):
    size: float = 0.0

    def step(self, dt):
        self.size += (BONUS + SCALE + consts.OTHER + bump(1.0)) * dt
"""

RUN_SKETCH = """
import sketch
pop = sketch.Grower.population(4)
sketch.Grower.run(pop, 1.0)
print(f"{float(pop.size[0])!r} {sum(sketch.Grower._spec.kernel.stats.cache_hits.values())}")
"""

# Each run changes one input (or none); the result must be their sum.
EDITS = (
    ("first run", dict(bonus=1.0, scale=10.0, other=100.0, bump=1000.0)),
    ("nothing changed", dict(bonus=1.0, scale=10.0, other=100.0, bump=1000.0)),
    ("environment", dict(bonus=1.0, scale=20.0, other=100.0, bump=1000.0)),
    ("other module's constant", dict(bonus=1.0, scale=20.0, other=200.0, bump=1000.0)),
    ("helper in another file", dict(bonus=1.0, scale=20.0, other=200.0, bump=2000.0)),
    ("the sketch's own constant", dict(bonus=2.0, scale=20.0, other=200.0, bump=2000.0)),
    ("nothing changed", dict(bonus=2.0, scale=20.0, other=200.0, bump=2000.0)),
)


def child(code, cache, args=(), extra_path=(), env=None):
    env = dict(os.environ, **(env or {}), NUMBA_CACHE_DIR=str(cache), PYTHONDONTWRITEBYTECODE="1")
    path = os.pathsep.join([str(HERE), *map(str, extra_path)])
    env["PYTHONPATH"] = path + os.pathsep + env.get("PYTHONPATH", "")
    done = subprocess.run(
        [sys.executable, "-c", code, *args], env=env, capture_output=True, text=True
    )
    if done.returncode != 0:
        sys.exit(f"child failed:\n{done.stderr}")
    return done.stdout.split()


def write(path, text):
    """Writes ``text`` only if it differs, so an unchanged file keeps its time, as an
    unedited file would."""
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def size_mb(package):
    import importlib.util

    root = Path(importlib.util.find_spec(package).origin).parent
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if a gate fails")
    args = parser.parse_args()
    load = os.getloadavg()
    print(f"load average {load[0]:.2f} {load[1]:.2f} {load[2]:.2f}")
    work = Path(tempfile.mkdtemp(prefix="kiln-each-coldstart-"))
    ok = True
    try:
        numba_ms, kiln_ms, probe_ms = child(IMPORTS, work / "imports")
        print(f"imports: numba {numba_ms} ms, kiln.agents {kiln_ms} ms, the probe {probe_ms} ms")

        print("first step, ms (cache hits): cold      warm      warm again")
        for which in ("flock", "flock on all cores", "forage"):
            cache = work / which.replace(" ", "-")
            runs = [
                child(
                    FIRST_STEP,
                    cache,
                    [which.split()[0] if which != "flock on all cores" else "cores"],
                )
                for _ in range(3)
            ]
            warm_ok = all(int(h) > 0 and float(ms) < GATE_MS for ms, h in runs[1:])
            ok &= warm_ok and int(runs[0][1]) == 0
            cells = "  ".join(f"{float(ms):5.0f} ({h})" for ms, h in runs)
            print(f"  {which:<22} {cells}{'' if warm_ok else '   <- FAIL'}")

        sketch_dir, cache = work / "sketch", work / "sketch-cache"
        sketch_dir.mkdir()
        print("edited sketch: what changed -> result (expected), cache hits")
        for what, v in EDITS:
            write(sketch_dir / "sketch.py", SKETCH.format(bonus=v["bonus"]))
            write(sketch_dir / "consts.py", CONSTS.format(other=v["other"]))
            write(sketch_dir / "helpers.py", HELPERS.format(bump=v["bump"]))
            env = {"SKETCH_SCALE": str(v["scale"])}
            result, hits = child(RUN_SKETCH, cache, extra_path=[sketch_dir], env=env)
            expected = v["bonus"] + v["scale"] + v["other"] + v["bump"]
            fresh = float(result) == expected
            hit_ok = int(hits) > 0 if what == "nothing changed" else True
            ok &= fresh and hit_ok
            mark = "" if fresh and hit_ok else "   <- FAIL"
            print(f"  {what:<26} -> {float(result):g} ({expected:g}), {hits}{mark}")

        mb = size_mb("numba") + size_mb("llvmlite")
        print(f"installed: numba + llvmlite {mb:.0f} MB")
    finally:
        shutil.rmtree(work)

    verdict = "pass" if ok else "FAIL"
    print(f"warm runs hit the cache in under {GATE_MS:.0f} ms, nothing stale: {verdict}")
    if args.check and not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
