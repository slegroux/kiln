"""agents.Agent's answers to a newcomer's mistakes, each on the line of the sketch they wrote.

Every case is a small sketch file, run as a script in a fresh Python, as a newcomer would
run it: once compiled and once with ``debug=True``. The sketches sit in a folder whose
name has a space and run from another folder, so numba names them by a relative path.
A mistake must give Kiln's message naming its line (marked ``# here``); a correct step
must run both ways, since refusing correct code is as bad as missing a mistake. The
sketches of the tests selected (``-k``) run in parallel, once per session, and each test
reads its own result: a sketch that times out fails its own test only.
"""

import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from kiln import agents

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
    # agents.seek(self, ...) gives this agent's force (tests/test_agents_class_steer.py);
    # the life cycle and the other functions of the population can't take the agent.
    "calling agents.metabolize": dict(
        body="        agents.metabolize(self, dt, 0.1)  # here",
        says="agents.metabolize works on the whole population at once: call it before or after",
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
    # The reviewers' idioms, which ran before Kiln's checks and must run after them.
    "array creation": dict(
        body="        a = np.zeros(2)\n        b = np.full(2, 2.0)\n        a[:] = b\n"
        "        c = np.array([1.0, 2.0]) + np.empty(2) * 0.0 + np.arange(2)\n"
        "        self.energy = a.sum() + c[1]"
    ),
    "row methods and vector updates": dict(
        body="        self.energy = self.pos.sum() + self.vel.mean() + self.pos.max()\n"
        "        self.pos += self.vel * dt\n        self.vel *= 0.9\n"
        "        self.vel[0], self.vel[1] = self.vel[1], self.vel[0]"
    ),
    "a tuple from an njit helper": dict(
        imports="\n\n@numba.njit\ndef pair(x):\n    return x, 2.0 * x\n",
        body="        a, b = pair(self.energy)\n        self.energy = a + b",
    ),
    "enumerate and zip": dict(
        body="        s = 0.0\n        for k, v in enumerate(range(3)):\n            s += k * v\n"
        "        for a, b in zip(range(3), range(3)):\n            s += a * b\n"
        "        self.energy = s"
    ),
    "np.where, np.cross and a vectorized ufunc": dict(
        imports="\n\n@numba.vectorize\ndef twice(x):\n    return 2.0 * x\n",
        body="        c = np.cross(np.ones(3), np.ones(3))\n"
        "        self.energy = np.where(self.energy > 0.5, 1.0, 0.0) + twice(c[0])",
    ),
    "a deposit into an array passed to run()": dict(
        params=", grid",
        args=", np.zeros(4)",
        body="        grid[0] += self.energy\n        self.energy = grid[0]",
    ),
    "agents.seek(self, ...)": dict(
        body="        fx, fy = agents.seek(self, (0.0, 0.0), 90.0)\n        self.energy += fx * dt"
    ),
    "kiln.agents.seek(self, ...)": dict(
        body="        f = kiln.agents.seek(self, (0.0, 0), 90.0)\n        self.energy += f[0] * dt"
    ),
    "seek(self) imported by name": dict(
        imports="from kiln.agents import seek",
        body="        fx, fy = seek(self, (0.0, 0.0), 90.0)\n        self.energy += fx * dt",
    ),
    "seek(self) through an alias": dict(
        imports="from kiln import agents as ka",
        body="        fx, fy = ka.seek(self, (0.0, 0.0), max_speed=90.0)\n"
        "        self.energy += fx * dt",
    ),
    "agents.wander(self, ...)": dict(
        body="        wx, wy = agents.wander(self, 2.0)\n        self.energy += wx * dt",
        args=", rng=np.random.default_rng(0)",
    ),
    "self.random() and self.normal(...)": dict(
        body="        if self.random() < 0.5:\n"
        "            self.energy += self.normal(sigma=0.1) + self.normal(1.0, dt)",
        args=", rng=np.random.default_rng(0)",
    ),
    "an enum, None and a numpy scalar from globals": dict(
        imports="import enum\n\n\nclass Mood(enum.IntEnum):\n    CALM = 1\n\n\n"
        "NOTHING = None\nSCALE = np.float32(0.5)\n",
        body="        if NOTHING is None and self.kind != Mood.CALM:\n"
        "            self.energy = SCALE\n        status = agents.Status.SUCCESS",
    ),
    # What the refusal of an array changed in place says to write instead.
    "a whole array passed to run(), written out": dict(
        params=", grid",
        args=", np.zeros(4)",
        body="        grid[:] = grid + self.energy\n        self.energy = grid[0]",
    ),
    # Locals set wherever they are read, which the refusal of an unset one must let run.
    "locals set on every path they are read on": dict(
        body="        if self.energy > 0.5:\n            a = 1.0\n"
        "        else:\n            a = 2.0\n"
        "        for j in range(3):\n            b = j * 1.0\n"
        "        while True:\n            c = 2.0\n            break\n"
        "        near = self.energy > 0.5\n        if near:\n            d = 1.0\n"
        "        if near:\n            self.energy += d * dt\n"
        "        if self.energy > 9.0:\n            e = 1.0\n        elif self.energy > -1.0:\n"
        "            e = 2.0\n        else:\n            raise ValueError('energy')\n"
        "        assert e > 0\n        self.energy = a + b + c + e"
    ),
    # A flag an agent's if sets is the agent's too; read only where it was set, it runs.
    "flags an agent's if sets, read where they were set": dict(
        body="        hungry = False\n        if self.energy < 0.5:\n            hungry = True\n"
        "        if hungry:\n            a = 1.0\n        if not hungry:\n            a = 2.0\n"
        "        d = self.energy\n        if d < 0.5:\n            b = 1.0\n"
        "        elif d >= 0.5:\n            b = 2.0\n"
        "        if hungry:\n            c = 1.0\n"
        "        self.energy = a + b + (c if hungry else 0.0)\n"
        "        if hungry and c > 0.0:\n            self.energy += dt\n"
        "        if not hungry or c > 0.0:\n            self.energy += dt"
    ),
    # A module constant's if takes one branch: what that branch sets is set, and a read the
    # same constant rules out is never made.
    "locals a module constant's if sets, or rules out reading": dict(
        body="        if RATE > 0:\n            k = self.energy\n        else:\n            pass\n"
        "        if RATE < 0:\n            j = 1.0\n        elif RATE < 1:\n            j = 2.0\n"
        "        if RATE < 0:\n            m = 1.0\n        if RATE < 0:\n            k = m\n"
        "        self.energy = k * j"
    ),
    "a flag's local past a break, a loop's else or an early return": dict(
        body="        tired = False\n        if self.energy < 0.5:\n            tired = True\n"
        "        for j in range(3):\n            if tired:\n                f = 1.0\n"
        "                break\n        else:\n            f = 2.0\n"
        "        if not tired:\n            g = 1.0\n        else:\n            return\n"
        "        self.energy = f + g"
    ),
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
        says="kiln.agents.seek works on the whole population at once; inside a step it takes "
        "the agent first.*kiln.agents.seek\\(self, target, max_speed\\)",
    ),
    "seek with self second": dict(
        body="        f = agents.seek((0.0, 0.0), self, 90.0)  # here",
        says="takes the agent first and gives its force, as agents.seek\\(self, target",
    ),
    "seek without its speed": dict(
        body="        fx, fy = agents.seek(self, (0.0, 0.0))  # here",
        says="missing a required argument: 'max_speed'; it takes agents.seek\\(self, target",
    ),
    "seek with a keyword it doesn't take": dict(
        body="        fx, fy = agents.seek(self, (0.0, 0.0), 90.0, speed=1.0)  # here",
        says="unexpected keyword argument 'speed'",
    ),
    "wander with an rng": dict(
        imports="RNG = np.random.default_rng(0)",
        body="        wx, wy = agents.wander(self, 2.0, RNG)  # here",
        says="draws the agent's own random numbers, from the rng passed to run\\(\\), so it "
        "takes none; write agents.wander\\(self, strength\\)",
    ),
    "a force scaled as a whole": dict(
        body="        f = agents.seek(self, (0.0, 0.0), 90.0)\n"
        "        self.energy += (f * 2.0)[0]  # here",
        says="seek gives this agent's force as a tuple, \\(fx, fy\\).*fx, fy = agents.seek",
    ),
    "a force added to a velocity": dict(
        body="        self.vel += agents.separate(self, 2.0)  # here",
        says="separate gives this agent's force as a tuple",
    ),
    "a target that isn't a point": dict(
        body="        fx, fy = agents.seek(self, 5.0, 90.0)  # here",
        says="agents.seek\\(self, target, max_speed\\) takes target: a point, \\(x, y\\)",
        debug_python="TypeError: object of type 'float' has no len()",  # plain Python's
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
        says="Compute it into a field before run\\(\\), since kiln.noise takes arrays.*read self.n",
    ),
    "kiln.random": dict(
        body="        self.energy += kiln.random() * dt  # here",
        says="Use self.random\\(\\) here, or self.normal\\(mu, sigma\\): the agent's own numbers, "
        "from the rng passed to run \\(Grazer.run\\(pop, \\.\\.\\., rng=rng\\)\\)",
    ),
    "kiln.random_gaussian": dict(
        body="        self.energy += kiln.random_gaussian(0.0, 1.0) * dt  # here",
        says="Use self.random\\(\\) here, or self.normal\\(mu, sigma\\)",
    ),
    "kiln.mouse.x": dict(
        body="        self.energy = kiln.mouse.x  # here",
        says="kiln.mouse, which changes as the sketch runs.*Pass the value to run\\(\\), e.g. "
        "Grazer.run\\(pop, dt, kiln.mouse.x, kiln.mouse.y\\)",
    ),
    "kiln.clock.time": dict(
        body="        self.energy = kiln.clock.time  # here",
        says="kiln.clock, which changes as the sketch runs.*kiln.clock.time\\)",
    ),
    "an object global": dict(
        imports="\n\nclass Cfg:\n    rate = 0.5\n\n\nCFG = Cfg()\n",
        body="        self.energy = CFG.rate  # here",
        says="step reads CFG.rate through CFG, a Cfg object.*module constant, or pass it to run",
    ),
    "a deque global": dict(
        imports="import collections\nDQ = collections.deque([1.0])",
        body="        self.energy = DQ[0]  # here",
        says="step reads DQ, a deque object",
    ),
    "a class used as a namespace": dict(
        fields="    RATE = 0.5\n",
        body="        self.energy = Grazer.RATE  # here",
        says="step reads Grazer.RATE through Grazer, a class",
    ),
    "a misspelt global": dict(
        body="        self.energy -= RAT * dt  # here",
        says="RAT isn't defined; did you mean RATE\\?",
    ),
    "a missing import": dict(
        body="        self.energy = maths.sin(dt)  # here",
        says="maths isn't defined; did you mean math\\?",
    ),
    "a module attribute that isn't there": dict(
        body="        self.energy = kiln.widht  # here", says="kiln has no widht"
    ),
    "a list inside a tuple global": dict(
        imports="\nPAIRS = ([1.0], [2.0])",
        body="        self.energy = PAIRS[0][0]  # here",
        says="step reads PAIRS, a tuple holding a list",
    ),
    "np.linalg.norm": dict(
        body="        self.energy = np.linalg.norm(self.vel)  # here",
        says="step calls np.linalg.norm; numba compiles it only with scipy.*math.hypot",
    ),
    "np.dot": dict(
        body="        self.energy = np.dot(self.vel, self.vel)  # here",
        says="step calls np.dot; numba compiles it only with scipy",
    ),
    "np.linalg.norm in an njit helper": dict(
        imports="\n\n@numba.njit\ndef length(v):\n    return np.linalg.norm(v)\n",
        body="        self.energy = length(self.vel)  # here",
        says="step calls length, which uses np.linalg, np.dot or @ .*, line \\d+\\); numba "
        "compiles it only with scipy",
    ),
    "@ on arrays": dict(
        body="        self.energy = self.vel @ self.vel  # here",
        says="step multiplies with @; numba compiles it only with scipy",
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
        # either order: 3.13's numba says the str first, 3.11's the float64
        says=r"Cannot unify (Literal\[str\]\(a\) and float64|float64 and Literal\[str\]\(a\))"
        " for x",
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
    # numba's own limit, on its line: Kiln's name checks see e as the step's own.
    "an exception's name": dict(
        body="        try:\n            self.energy -= dt\n        except Exception as e:  # here\n"
        "            raise e",
        says="Exception object cannot be stored into variable \\(e\\)",
        debug_runs=True,
    ),
    # Compiled code reads the module's arrays as fixed values; plain Python changes them.
    "a write into a module array": dict(
        body="        GRID[0] = self.energy  # here",
        says="a compiled step can't change GRID, a module array.*Pass GRID to run\\(\\)",
        debug_runs=True,
    ),
    # numba crashed inside itself on it; plain Python changes the array.
    "a whole array passed to run() changed in place": dict(
        params=", grid",
        args=", np.zeros(4)",
        body="        grid += self.energy  # here\n        self.energy = grid[0]",
        says="`grid \\+= self.energy[^`]*` changes all of grid in place.*write grid\\[:\\] = grid "
        "\\+ self.energy to change all of it",
        debug_runs=True,
    ),
    # Plain Python stops at it where the if left it unset; compiled code read another agent's.
    "a local an if sets on some paths only": dict(
        body="        if self.energy > 0.5:\n            k = 2.0\n"
        "        self.energy -= k * dt  # here",
        says="k may not be set here, since the if on line \\d+ sets it on some paths only",
    ),
    # The flag is set where the agent's if decides, so the read takes another agent's k.
    "a local an if on a flag the agent sets leaves unset": dict(
        body="        hungry = False\n        if self.energy < 0.5:\n            hungry = True\n"
        "        if hungry:\n            k = 2.0\n        self.energy -= k * dt  # here",
        says="k may not be set here, since the if on line \\d+ sets it on some paths only",
    ),
    "a local an if on a flag an agent's loop sets leaves unset": dict(
        body="        found = False\n        for j in range(int(self.energy)):\n"
        "            found = True\n        if found:\n            k = 2.0\n"
        "        self.energy -= k * dt  # here",
        says="k may not be set here, since the if on line \\d+ sets it on some paths only",
    ),
    # numba drops the branch a module constant rules out, and named no line for k.
    "a local only the branch a constant rules out sets": dict(
        body="        if RATE > 0:\n            pass\n        else:\n            k = self.energy\n"
        "        self.energy = k  # here",
        says="k may not be set here, since the if on line \\d+ sets it on some paths only",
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


GROUPS = {
    "test_mistake_gets_kilns_message_on_its_line": "mistake",
    "test_correct_step_runs": "correct",
    "test_other_mistakes_are_refused_on_their_line": "refused",
}


def runs(items):
    """Every (group, case, debug) the selected tests read."""
    for item in items:
        group = GROUPS.get(getattr(item, "originalname", ""))
        if group is not None and item.module.__name__ == __name__:
            yield group, item.callspec.params["name"], item.callspec.params["debug"]


def file_name(group: str, name: str, debug: bool) -> str:
    stem = re.sub(r"\W+", "_", name).strip("_").lower()
    return f"{group}_{stem}{'_debug' if debug else ''}.py"


@pytest.fixture(scope="module")
def results(request, tmp_path_factory):
    """Runs each selected sketch in a fresh Python, in parallel: its exit code and stderr."""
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
        try:
            done = subprocess.run(
                [sys.executable, str(path)],
                env=env,
                cwd=elsewhere,
                capture_output=True,
                text=True,
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            return key, (-9, "", f"{path.name} timed out after 120 s", path.name, line)
        return key, (done.returncode, done.stdout, done.stderr, path.name, line)

    keys = list(dict.fromkeys(runs(request.session.items)))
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


def tiered(cases):
    """The first case is in the fast tier; the rest, each a fresh Python, are slow."""
    return [pytest.param(c, marks=[] if i == 0 else pytest.mark.slow) for i, c in enumerate(cases)]


# Mistakes refused before the step runs, by a check that ignores debug (the class's own
# checks, the rewrite's, and run's checks before the kernel): the debug sketch takes the
# compiled one's path to the same message, so it runs for one case per check only. Kept
# per check: _checks.calls (the first case of each group), _checks._read (a list global),
# _checks.fields (a misspelt field), _checks.forces (a force scaled as a whole),
# _checks.steering_call (seek with self second), _checks.unset, _rewrite._inner (self in
# a lambda), super(), _rewrite.visit_Call (print(self)), visit_Name (self in a
# comprehension) and Agent._dtype (a list field). Found by which function raised.
SAID_THE_SAME_IN_DEBUG = {
    # _checks._read: a global the step reads
    "kiln.mouse.x", "kiln.clock.time", "an object global", "a deque global",
    "a class used as a namespace", "a misspelt global", "a missing import",
    "a module attribute that isn't there", "a list inside a tuple global", "a dict global",
    "keeping an id in a list",
    # _checks.calls: a call numba can't make
    "from kiln import circles", "kiln.agents.seek on a field", "seek on a field, imported by name",
    "seek through an alias", "kiln.clamp", "kiln.noise", "kiln.random", "kiln.random_gaussian",
    "np.linalg.norm", "np.dot", "@ on arrays",
    # _checks.fields: what self.<name> is
    "a field without an annotation", "a method through an alias", "a method call", "a property",
    "a class constant through self", "an annotated name starting with _", "self.distance",
    "an njit function kept in the class",
    # _checks.forces, _checks.steering_call, _rewrite._inner, _rewrite.visit_Call, Agent._dtype
    "a force added to a velocity",
    "seek without its speed", "seek with a keyword it doesn't take", "wander with an rng",
    "self in a function inside step",
    "keeping self", "calling agents.metabolize", "getattr(self, ...)", "self passed by keyword",
    "a list field after a docstring that names it", "a list field in a base class",
}  # fmt: skip


def tiered_modes(cases):
    """``tiered``, each case compiled and in debug mode, but for SAID_THE_SAME_IN_DEBUG."""
    return [
        pytest.param(c, debug, marks=[] if i == 0 else pytest.mark.slow, id=f"{c}-{mode}")
        for i, c in enumerate(cases)
        for debug, mode in ((False, "compiled"), (True, "debug"))
        if not (debug and c in SAID_THE_SAME_IN_DEBUG)
    ]


@pytest.mark.parametrize(("name", "debug"), tiered_modes(MISTAKES))
def test_mistake_gets_kilns_message_on_its_line(results, name, debug):
    check_refused(results["mistake", name, debug], MISTAKES[name], debug)


@pytest.mark.parametrize("debug", MODES)
@pytest.mark.parametrize("name", tiered(CORRECT))
def test_correct_step_runs(results, name, debug):
    rc, stdout, stderr, _, _ = results["correct", name, debug]
    assert rc == 0, stderr[-3000:]
    assert stdout.startswith("ran"), stdout


@pytest.mark.parametrize(("name", "debug"), tiered_modes(REFUSED))
def test_other_mistakes_are_refused_on_their_line(results, name, debug):
    check_refused(results["refused", name, debug], REFUSED[name], debug)


# A loop that may run no time for some agents leaves what only it sets unset for them:
# plain Python stops at the read, and compiled code read the agent before's k.
LOOP_LOCALS = {
    "for": dict(
        body="        for j in range(int(self.energy) - 1):\n            k = self.energy + j\n"
        "        self.energy = k  # here",
        says="k may not be set here, since the loop on line \\d+ may run no time",
    ),
    "while": dict(
        body="        j = 0.0\n        while j < self.energy - 1.0:\n            k = j\n"
        "            j += 1.0\n        self.energy = k  # here",
        says="k may not be set here, since the loop on line \\d+ may run no time",
    ),
    "for's own name": dict(
        body="        for j in range(int(self.energy) - 1):\n            pass\n"
        "        self.energy = j  # here",
        says="j may not be set here, since the loop on line \\d+ may run no time",
    ),
}
LOOP_LOCALS_RUN = {  # every agent loops as often: what the loop sets is set
    "a constant range": "        for j in range(3):\n            k = self.energy + j\n"
    "        self.energy = k",
    "a loop of run's arguments": "        for j in range(TARGET):\n            k = dt * j\n"
    "        self.energy -= k",
}


def _loop_local_run(tmp_path, body: str, debug: bool):
    text, line = sketch({"body": body}, debug)
    path = tmp_path / f"loop_local{'_debug' if debug else ''}.py"
    path.write_text(text)
    (tmp_path / "helpers.py").write_text(HELPERS)
    inherited = {k: v for k, v in os.environ.items() if k != "KILN_AGENTS_CACHE"}
    env = dict(inherited, PYTHONDONTWRITEBYTECODE="1", NUMBA_CACHE_DIR=str(tmp_path / "cache"))
    done = subprocess.run(
        [sys.executable, str(path)], env=env, capture_output=True, text=True, timeout=120
    )
    return done.returncode, done.stdout, done.stderr, path.name, line


@pytest.mark.parametrize("debug", MODES)
@pytest.mark.parametrize("name", list(LOOP_LOCALS))
def test_loop_local_set_only_in_a_loop_an_agent_may_skip_is_refused(tmp_path, name, debug):
    result = _loop_local_run(tmp_path, LOOP_LOCALS[name]["body"], debug)
    check_refused(result, LOOP_LOCALS[name], debug)


@pytest.mark.parametrize("name", list(LOOP_LOCALS_RUN))
def test_loop_local_set_in_a_loop_every_agent_runs_alike_runs(tmp_path, name):
    rc, stdout, stderr, _, _ = _loop_local_run(tmp_path, LOOP_LOCALS_RUN[name], False)
    assert rc == 0, stderr[-3000:]
    assert stdout.startswith("ran"), stdout


def test_every_numba_wording_kiln_matches_is_still_in_numbas_source():
    import numba

    from kiln.agents import _checks

    root = Path(numba.__file__).parent
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in root.rglob("*.py")
        if "tests" not in path.relative_to(root).parts
    )
    words = _checks.NUMBA_WORDS
    # what the checks match is all in the table, so that the table is what gets checked
    assert {*_checks._REASONS, *_checks._NOT_REASONS} <= words.keys()
    for key, wordings in words.items():
        assert all(key in wording for wording in wordings), (key, wordings)
    gone = {key: [w for w in wordings if w not in source] for key, wordings in words.items()}
    gone = {key: lost for key, lost in gone.items() if lost}
    assert not gone, f"numba {numba.__version__} no longer says {gone}: see agents/_checks.py"


class Plain(agents.Agent):
    def step(self):
        self.vel[0] += 1.0


OBJECT = object()
FROZEN = np.zeros(3)
FROZEN.flags.writeable = False


def refuses_undefined(a):
    return a + undefined_name  # noqa: F821


def refuses_untyped_global(a):
    return a + OBJECT


def refuses_missing_implementation(a):
    return np.sin("x")


def refuses_write(a):
    a[0] = 1.0


def refuses_fill(a):
    a.fill(1.0)


def refuses_star_closure(a):
    def f(*args):
        return args[0]

    pair = (a, a)
    return f(*pair)


def refuses_attribute(a):
    return a.nothing


def refuses_empty_list(a):
    x = []
    return x


# (step, argument, how numba's reason reads in Kiln's sentence, the step's line it names)
NUMBA_REFUSES = [
    (refuses_undefined, 1.0, "NameError: name 'undefined_name' is not defined", None),
    (refuses_untyped_global, 1.0, "Untyped global name 'OBJECT': Cannot determine Numba type", 1),
    (
        refuses_missing_implementation,
        1.0,
        "No implementation of function Function(<ufunc 'sin'>) for sin(",
        1,
    ),
    (refuses_write, FROZEN, "No implementation of function setitem for setitem(readonly array(", 1),
    (
        refuses_fill,
        FROZEN,
        "No implementation of function arr_fill for arr_fill(readonly array(",
        1,
    ),
    (refuses_star_closure, 1.0, "Calling a closure with *args is unsupported", 5),
    (refuses_attribute, 1.0, "Unknown attribute 'nothing' of type float64", 1),
    (refuses_empty_list, 1.0, "Cannot infer the type of variable 'x'", 1),
]


@pytest.mark.parametrize(
    "step, argument, reason, offset", NUMBA_REFUSES, ids=[s.__name__ for s, *_ in NUMBA_REFUSES]
)
def test_the_numba_errors_kiln_parses_still_have_the_shape_it_reads(step, argument, reason, offset):
    import inspect

    import numba

    from kiln.agents import _checks

    with pytest.raises(numba.core.errors.NumbaError) as caught:
        numba.njit(step)(argument)
    text = _checks.text_of(caught.value)
    assert _checks._reason(text, Plain._step).startswith(reason)
    first = inspect.getsourcelines(step)[1]
    named = _checks._lines(text, __file__)
    assert (offset is None and not named) or (offset is not None and first + offset in named)
    assert _checks.writes_shared(caught.value) == (step in (refuses_write, refuses_fill))
    assert bool(_checks._STAR_CALL.search(text)) == (step is refuses_star_closure)
