"""agents.Agent's answers to a newcomer's mistakes, each on the line of the sketch they wrote.

Every case is a small sketch file, run as a script in a fresh Python, as a newcomer would
run it: once compiled and once with ``debug=True``. The sketches sit in a folder whose
name has a space and run from another folder, so numba names them by a relative path.
A mistake must give Kiln's message naming its line (marked ``# here``); a correct step
must run both ways, since refusing correct code is as bad as missing a mistake. All the
sketches run in parallel, once per session, and each test reads its own result.
"""

import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

HEADER = """import math
import random

import numba
import numpy as np
import kiln
from numpy import ones
from kiln import agents
{imports}
import helpers

SEEN = []
RATE = 0.5
GRID = np.linspace(0.0, 1.0, 4)
STEPS = (0.0, 0.25, 0.5)
TARGET = 3


class Grazer(agents.Agent{debug}):
    energy: float = 1.0
    target: int = -1
{fields}
    def step(self, dt{params}):
{body}

pop = Grazer.population(8, pos=np.ones((8, 2)), vel=np.ones((8, 2)))
Grazer.run(pop, 1 / 60{args})
print("ran", float(pop.energy[0]))
"""

HELPERS = """import numba


@numba.njit
def clamp(x, lo, hi):
    return min(max(x, lo), hi)
"""

BADHELP = """import numba


@numba.njit
def bad(x):
    return x + "a"
"""

# A base class's step may use the fields its subclass declares.
SUBCLASS = """from kiln import agents


class Base(agents.Agent{debug}):
    def step(self, dt):
        self.energy -= dt


class Grazer(Base):
    energy: float = 1.0


pop = Grazer.population(4)
Grazer.run(pop, 0.5)
print("ran", float(pop.energy[0]))
"""

# The checks read the step as it was when the class was made, not the file at the first
# run: here the file changes in between, and a drawing call lands on the step's line.
EDITED = """import pathlib

from kiln import agents


class Grazer(agents.Agent{debug}):
    energy: float = 1.0

    def step(self, dt):
        self.energy -= dt


path = pathlib.Path(__file__)
path.write_text(path.read_text().replace("self.energy -= dt", "kiln.circles(self.pos, 3.0)"))
pop = Grazer.population(4)
Grazer.run(pop, 0.5)
print("ran", float(pop.energy[0]))
"""

ONE_LINE = """from kiln import agents


class Grazer(agents.Agent{debug}):
    energy: float = 1.0

    def step(self, dt): self.energy = "full"  # here


pop = Grazer.population(4)
Grazer.run(pop, 0.5)
"""

KILN_CALL = "which runs only in plain Python"
NOT_AN_OBJECT = "isn't an object here"

# The eight mistakes a newcomer makes most: what each must be told, on the line marked.
MISTAKES = {
    "a drawing call in step": dict(
        body="        kiln.circles(self.pos, 3.0, (255, 255, 255))  # here",
        says=f"step calls kiln.circles, {KILN_CALL}.* Draw in draw()",
    ),
    "a list field": dict(
        fields="    trail: list = []  # here\n",
        body="        self.energy -= 0.1 * dt",
        says="field trail is a float, an int or a bool, got list.*dict keyed by the agent's id",
    ),
    "print(self)": dict(
        body="        print(self)  # here", says=f"print\\(self\\) passes .*{NOT_AN_OBJECT}"
    ),
    "keeping self": dict(
        body="        SEEN.append(self)  # here",
        says=f"SEEN.append\\(self\\) passes .*{NOT_AN_OBJECT}.*keep its id in an int field",
    ),
    "a misspelt field": dict(
        body="        self.enrgy -= 0.1 * dt  # here", says="did you mean self.energy\\?"
    ),
    # String work itself compiles (numba runs "energy " + str(self.energy)), so the mistake
    # is text where a number goes. With debug=True it is Python's own error, on the line.
    "text in a number field": dict(
        body='        self.energy = "full"  # here',
        says="a field holds numbers, and this puts text in one. Run the class with debug=True",
        debug_python="ValueError: could not convert string to float",
    ),
    "calling agents.seek": dict(
        body="        force = agents.seek(self, (0.0, 0.0), 90.0)  # here",
        says="agents.seek works on the whole population at once: call it before or after run",
    ),
    "a field without an annotation": dict(
        fields="    hunger = 0.5\n",
        body="        self.hunger += dt  # here",
        says="has a value but no type.*write hunger: float = 0.5.*make it a module constant",
    ),
}

# Correct steps close to those mistakes, and the reviewers' cases that must run.
CORRECT = {
    "random.random()": dict(body="        self.energy -= random.random() * dt"),
    "random.uniform()": dict(body="        self.energy += random.uniform(0.0, 1.0) * dt"),
    "an njit helper through its module": dict(
        body="        self.energy = helpers.clamp(self.energy, 0.0, 2.0)"
    ),
    "an njit helper imported by name": dict(
        imports="from helpers import clamp",
        body="        self.energy = clamp(self.energy + dt, 0.0, 1.0)",
    ),
    "an njit helper in the sketch": dict(
        imports="\n\n@numba.njit\ndef clamp1(x):\n    return min(max(x, 0.0), 1.0)\n",
        body="        self.energy = clamp1(self.energy + dt)",
    ),
    "from numpy import ones": dict(body="        self.energy -= ones(2)[0] * dt"),
    "from numpy import *": dict(
        imports="from numpy import *", body="        self.energy = round(abs(self.energy) + dt, 2)"
    ),
    "np.ones": dict(body="        v = np.ones(2)\n        self.energy += v[0] * dt"),
    # Neighbours arrive later (other.id); until then the id comes from a global.
    "keeping another agent's id": dict(body="        self.target = TARGET"),
    "np.random.normal": dict(body="        self.energy += np.random.normal(0.0, 1.0) * dt"),
    "math.hypot": dict(body="        self.energy = math.hypot(self.pos[0], self.pos[1])"),
    "min, max and abs": dict(body="        self.energy = min(max(abs(self.energy), 0.0), 1.0)"),
    "fields named max and sum": dict(
        fields="    max: float = 2.0\n    sum: float = 0.0\n",
        body="        self.sum = max(self.max, self.energy)",
    ),
    "a module constant": dict(body="        self.energy -= RATE * dt"),
    "a global array": dict(body="        self.energy = GRID[1]"),
    "a global tuple": dict(body="        self.energy = STEPS[1]"),
    "a local named like a global": dict(
        imports="\n\ndef push(x):\n    return x\n",
        body="        push = 2.0\n        self.energy += push * dt",
    ),
    "a parameter named like a global, called": dict(
        imports="\n\ndef push(x):\n    return x\n\n\n@numba.njit\ndef jpush(x):\n"
        "    return x * 2\n",
        params=", push",
        args=", jpush",
        body="        self.energy = push(self.energy)",
    ),
    "self.kind and self.id": dict(
        body="        if self.kind == 0 and self.id >= 0:\n            self.energy += dt"
    ),
    "numba.literally": dict(body="        self.energy += numba.literally(1) * dt"),
    "a string in a local": dict(
        body="        s = 'e' + str(self.energy)\n        self.energy -= dt"
    ),
    "a base step using a subclass's field": dict(text=SUBCLASS),
    "a sketch edited after the class is made": dict(text=EDITED),
}

# The reviewers' mistakes, beyond the eight. Left out because numba compiles them, so
# they run: try/except, an f-string in a raise, and np.percentile. Cases that use
# neighbours, or all cores, come with neighbours.
REFUSED = {
    "a plain Python helper": dict(
        imports="\n\ndef helper(x):\n    return x + 1\n",
        body="        self.energy = helper(self.energy)  # here",
        says=f"step calls helper, {KILN_CALL}.* Mark helper @numba.njit",
    ),
    "a method through an alias": dict(
        fields="    def grow(self):\n        return 1.0\n",
        body="        g = self.grow  # here\n        self.energy += g()",
        says="self.grow is a method",
    ),
    "a method call": dict(
        fields="    def grow(self):\n        return 1.0\n",
        body="        self.energy += self.grow()  # here",
        says="self.grow is a method",
    ),
    "a property": dict(
        fields="    @property\n    def tired(self):\n        return self.energy < 0.5\n",
        body="        if self.tired:  # here\n            self.energy += dt",
        says="self.tired is a property",
    ),
    "a class constant through self": dict(
        fields="    RATE = 0.5\n",
        body="        self.energy -= self.RATE * dt  # here",
        says="has a value but no type.*make it a module constant and read it as RATE",
    ),
    "an annotated name starting with _": dict(
        fields="    _t: float = 0.0\n",
        body="        self._t += dt  # here",
        says="a field's name can't start with _; name it t",
    ),
    "getattr(self, ...)": dict(
        body="        self.energy = getattr(self, 'energy') + dt  # here",
        says=f"getattr\\(self, 'energy'\\) passes .*{NOT_AN_OBJECT}",
    ),
    "self passed by keyword": dict(
        imports="\n\ndef helper(x=None):\n    return 1.0\n",
        body="        self.energy += helper(x=self)  # here",
        says=f"helper\\(x=self\\) passes .*{NOT_AN_OBJECT}",
    ),
    "self in a lambda": dict(
        body="        f = lambda: self  # here\n        self.energy += dt",
        says="a function inside step can't use self",
    ),
    "self in a comprehension": dict(
        body="        xs = [self for _ in range(2)]  # here\n        self.energy += dt",
        says=f"self on its own {NOT_AN_OBJECT}",
    ),
    "self in a function inside step": dict(
        body="        def inner():\n            return self.energy  # here\n"
        "        self.energy += inner()",
        says="a function inside step can't use self",
    ),
    "super().step()": dict(
        body="        super().step(dt)  # here",
        says="step calls super\\(\\)",
        line=False,  # refused when the class is made, before the step's lines are read
    ),
    "self.distance": dict(
        body="        self.energy += self.distance  # here",
        says="distance is how far a neighbour is",
    ),
    "from kiln import circles": dict(
        imports="from kiln import circles",
        body="        circles(self.pos, 3.0, (255, 255, 255))  # here",
        says=f"step calls circles, {KILN_CALL}.* Draw in draw()",
    ),
    "kiln.agents.seek on a field": dict(
        body="        f = kiln.agents.seek(self.pos, (0.0, 0.0), 90.0)  # here",
        says="kiln.agents.seek works on the whole population at once",
    ),
    "seek(self) imported by name": dict(
        imports="from kiln.agents import seek",
        body="        f = seek(self, (0.0, 0.0), 90.0)  # here",
        says="seek works on the whole population at once",
    ),
    "seek on a field, imported by name": dict(
        imports="from kiln.agents import seek",
        body="        f = seek(self.pos, (0.0, 0.0), 90.0)  # here",
        says="seek works on the whole population at once",
    ),
    "seek through an alias": dict(
        imports="from kiln import agents as ka",
        body="        f = ka.seek(self.pos, (0.0, 0.0), 90.0)  # here",
        says="ka.seek works on the whole population at once",
    ),
    "kiln.clamp": dict(
        body="        self.energy = kiln.clamp(self.energy, 0.0, 1.0)  # here",
        says="Call kiln.clamp before run\\(\\) and pass the result in",
    ),
    "kiln.noise": dict(
        body="        self.energy = kiln.noise(self.pos[0], self.pos[1])  # here",
        says="Call kiln.noise before run\\(\\)",
    ),
    "kiln.random": dict(
        body="        self.energy += kiln.random() * dt  # here", says="Call kiln.random before run"
    ),
    "a list global": dict(
        imports="\nTABLE = [0.0, 0.25, 0.5]",
        body="        self.energy = TABLE[1]  # here",
        says="step reads TABLE, a list",
    ),
    "a dict global": dict(
        imports="\nTABLE = {'a': 1.0}",
        body="        self.energy = TABLE['a']  # here",
        says="step reads TABLE, a dict",
    ),
    "keeping an id in a list": dict(  # what an old hint suggested
        body="        SEEN.append(self.id)  # here", says="step reads SEEN, a list"
    ),
    "a list field after a docstring that names it": dict(
        fields="    '''trail: where it went'''\n    trail: list = []  # here\n",
        body="        self.energy -= dt",
        says="field trail is a float, an int or a bool, got list",
    ),
    "a list field in a base class": dict(
        text="""from kiln import agents


class Animal(agents.Agent{debug}):
    trail: list = []  # here


class Grazer(Animal):
    \"\"\"trail: no, a docstring line\"\"\"

    energy: float = 1.0

    def step(self, dt):
        self.energy -= dt
""",
        says="Animal .* field trail is a float",
    ),
    "a local's type changes": dict(
        body="        x = 1.0\n        if self.energy > 0.5:\n            x = 'a'\n"
        "        self.energy = x  # here",
        says="Cannot unify Literal\\[str\\]\\(a\\) and float64 for x",
        debug_python="ValueError: could not convert string to float",
    ),
    "an attribute arrays don't have": dict(
        body="        self.energy = self.pos.foo  # here",
        says="Unknown attribute 'foo'",
        debug_python="AttributeError",
    ),
    "the first of two bad lines": dict(
        body='        y = np.zeros(3)\n        z = y + "a"  # here\n        self.energy = "full"',
        says="No implementation of function add for add\\(array",
        debug_python="numpy._core._exceptions._UFuncNoLoopError",
    ),
    "an njit helper in another file that doesn't compile": dict(
        imports="from badhelp import bad",
        body="        x = 1.0\n        self.energy = bad(x)  # here",
        says="No implementation of function add for add\\(float64",
    ),
    "an njit helper in the sketch that doesn't compile": dict(
        imports='\n\n@numba.njit\ndef bad(x):\n    return x + "a"  # here\n',
        body="        self.energy = bad(self.energy)",
        says="calls a function numba can't compile, .*: `return x",
    ),
    # numba has np.clip for arrays only; as plain Python a scalar clip runs.
    "np.clip on a number": dict(
        body="        self.energy = np.clip(self.energy + dt, 0.0, 1.0)  # here",
        says="No implementation of function clip for clip\\(float64, float64, float64\\)",
        debug_runs=True,
    ),
    "an njit function kept in the class": dict(
        fields="    @staticmethod\n    @numba.njit\n    def grow(x):\n        return x\n",
        body="        self.energy = self.grow(1.0)  # here",
        says="self.grow is an @numba.njit function kept in the class.*call it as grow",
    ),
    "a one-line step": dict(
        text=ONE_LINE,
        says="a field holds numbers, and this puts text in one",
        debug_python="ValueError: could not convert string to float",
    ),
    "text in a local array": dict(
        body="        a = np.zeros(2)\n        a[0] = 'x'  # here\n        self.energy = a[0]",
        says="an array holds numbers, and this puts text in one",
        debug_python="ValueError: could not convert string to float",
    ),
    "with": dict(
        body="        with open('x') as f:\n            self.energy -= dt",
        says="numba can't compile step: The 'with",
        line=False,  # numba names no line for it
        debug_python="FileNotFoundError",  # debug runs it, as Python would
    ),
}


def sketch(case: dict, debug: bool) -> tuple[str, int]:
    """The sketch's text for a case, and the line marked ``# here`` (0 if none)."""
    flag = ", debug=True" if debug else ""
    if "text" in case:
        text = case["text"].format(debug=flag)
    else:
        text = HEADER.format(
            debug=flag,
            imports=case.get("imports", ""),
            fields=case.get("fields", ""),
            params=case.get("params", ""),
            args=case.get("args", ""),
            body=case["body"],
        )
    line = next((i for i, s in enumerate(text.splitlines(), 1) if "# here" in s), 0)
    return text, line


def runs():
    """Every (group, case, debug) to run."""
    for group, cases in (("mistake", MISTAKES), ("correct", CORRECT), ("refused", REFUSED)):
        for name in cases:
            for debug in (False, True):
                yield group, name, debug


def file_name(group: str, name: str, debug: bool) -> str:
    stem = re.sub(r"\W+", "_", name).strip("_").lower()
    return f"{group}_{stem}{'_debug' if debug else ''}.py"


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Runs every sketch in a fresh Python, in parallel: each one's exit code and stderr."""
    work = tmp_path_factory.mktemp("agent errors")
    folder = work / "my sketch"  # a space in the path
    folder.mkdir()
    elsewhere = work / "elsewhere"  # run from another folder
    elsewhere.mkdir()
    (folder / "helpers.py").write_text(HELPERS)
    (folder / "badhelp.py").write_text(BADHELP)
    inherited = {k: v for k, v in os.environ.items() if k != "KILN_AGENTS_CACHE"}
    env = dict(inherited, PYTHONDONTWRITEBYTECODE="1", NUMBA_CACHE_DIR=str(work / "cache"))
    groups = {"mistake": MISTAKES, "correct": CORRECT, "refused": REFUSED}

    def run(key):
        group, name, debug = key
        text, line = sketch(groups[group][name], debug)
        path = folder / file_name(*key)
        path.write_text(text)
        done = subprocess.run(
            [sys.executable, str(path)],
            env=env,
            cwd=elsewhere,
            capture_output=True,
            text=True,
            timeout=120,
        )
        return key, (done.returncode, done.stdout, done.stderr, path.name, line)

    keys = list(runs())
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        return dict(pool.map(run, keys))


def last_error(stderr: str) -> str:
    lines = [s for s in stderr.strip().splitlines() if s.strip()]
    return next((s for s in reversed(lines) if re.match(r"^[\w.]+(Error|Exception)\b", s)), "")


def check_refused(result, case: dict, debug: bool) -> None:
    rc, _, stderr, name, line = result
    error = last_error(stderr)
    if debug and case.get("debug_runs"):
        assert rc == 0, stderr[-3000:]
        return
    assert rc != 0, f"{name} ran; it should have been refused"
    if debug and "debug_python" in case:  # Python's own error, on the user's line
        assert error.startswith(case["debug_python"]), stderr[-3000:]
        if case.get("line", True):
            assert f'{name}", line {line}' in stderr, stderr[-3000:]
        return
    assert error.startswith("TypeError: "), stderr[-3000:]
    assert re.search(case["says"], error), error
    said = error.replace(name, "")  # Kiln's own names and numba's addresses are left out
    assert "_kiln_" not in said and " at 0x" not in said, error
    if case.get("line", True):
        assert re.search(rf"{re.escape(name)}\)?, line {line}\b", error), error
    if debug:
        assert "Run the class with debug=True" not in error, error


MODES = [pytest.param(False, id="compiled"), pytest.param(True, id="debug")]


@pytest.mark.parametrize("debug", MODES)
@pytest.mark.parametrize("name", list(MISTAKES))
def test_mistake_gets_kilns_message_on_its_line(results, name, debug):
    check_refused(results["mistake", name, debug], MISTAKES[name], debug)


@pytest.mark.parametrize("debug", MODES)
@pytest.mark.parametrize("name", list(CORRECT))
def test_correct_step_runs(results, name, debug):
    rc, stdout, stderr, _, _ = results["correct", name, debug]
    assert rc == 0, stderr[-3000:]
    assert stdout.startswith("ran"), stdout


@pytest.mark.parametrize("debug", MODES)
@pytest.mark.parametrize("name", list(REFUSED))
def test_other_mistakes_are_refused_on_their_line(results, name, debug):
    check_refused(results["refused", name, debug], REFUSED[name], debug)
