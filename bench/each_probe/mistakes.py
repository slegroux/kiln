"""Probe (not shipped): what a newcomer sees after eight typical mistakes in an Agent class,
and that correct steps close to them still run.

    uv run python bench/each_probe/mistakes.py [--markdown] [--check]

Each case is a small sketch file in a folder whose name has a space, run as a script in a
fresh process from another directory, as a newcomer would run it: once compiled, once
with ``debug=True``. In a mistake, the line at fault ends in ``# here`` (or is the field
it declares); for each run the table shows the error the user sees last, and whether the
output names that line of the sketch (``sketch.py", line N`` in a traceback, or
``sketch.py), line N`` in Kiln's message). "ran" means no error, which for a mistake is
the worst outcome. A correct case must print "ran" both ways: refusing correct code is
as bad as missing a mistake.

--markdown prints the tables as Markdown. --check exits 1 if fewer than GATE mistakes name
their line (compiled, or in debug mode), or a correct case doesn't run.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
GATE = 6  # of 8: the plan's gate (b)

HEADER = """import random

import numpy as np
import kiln
from numpy import ones
from kiln import agents
from agent import Agent
import helpers

SEEN = []


class Grazer(Agent{debug}):
    energy: float = 1.0
    target: int = -1
{fields}
    def step(self, dt):
"""

FOOTER = """

pop = Grazer.population(8, pos=np.ones((8, 2)), vel=np.ones((8, 2)))
pop.sense(5.0)
Grazer.run(pop, 1 / 60)
print("ran")
"""

HELPERS = """import numba


@numba.njit
def clamp(x, lo, hi):
    return min(max(x, lo), hi)
"""

MISTAKES = (
    ("a drawing call in step", "", "        kiln.circles(self.pos, 3.0, (255, 255, 255))  # here"),
    ("a list field", "    trail: list = []\n", "        self.energy -= 0.1 * dt  # here"),
    ("print(self)", "", "        print(self)  # here"),
    ("keeping self", "", "        SEEN.append(self)  # here"),
    ("a misspelt field", "", "        self.enrgy -= 0.1 * dt  # here"),
    # String work itself compiles (numba 0.68 runs "energy " + str(self.energy)), so the
    # mistake is text where a number goes.
    ("text in a number field", "", '        self.energy = "full"  # here'),
    ("calling agents.seek", "", "        force = agents.seek(self, (0.0, 0.0), 90.0)  # here"),
    ("a field without annotation", "    hunger = 0.5\n", "        self.hunger += dt  # here"),
)

CORRECT = (
    ("random.random()", "", "        self.energy -= random.random() * dt"),
    (
        "an @njit helper through its module",
        "",
        "        self.energy = helpers.clamp(self.energy, 0.0, 2.0)",
    ),
    ("from numpy import ones", "", "        self.energy -= ones(2)[0] * dt"),
    (
        "keeping another agent's id",
        "",
        "        for other in self.neighbours:\n            self.target = other.id",
    ),
)

# A base class's step may use a field its subclass declares.
SUBCLASS = """import numpy as np
from agent import Agent


class Base(Agent{debug}):
    def step(self, dt):
        self.energy -= dt


class Grazer(Base):
    energy: float = 1.0


pop = Grazer.population(4)
Grazer.run(pop, 0.5)
print("ran")
"""


def sketch(fields, body, debug):
    text = HEADER.format(debug=", debug=True" if debug else "", fields=fields) + body + FOOTER
    mark = "trail: list" if fields.strip().startswith("trail") else "# here"
    line = next((i for i, s in enumerate(text.splitlines(), 1) if mark in s), 0)
    return text, line


def run(text, line, work):
    folder = work / "my sketch"  # a space in the path, run from another directory
    folder.mkdir(exist_ok=True)
    (folder / "helpers.py").write_text(HELPERS)
    path = folder / "sketch.py"
    path.write_text(text)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", NUMBA_CACHE_DIR=str(work / "cache"))
    env["PYTHONPATH"] = os.pathsep.join([str(HERE), str(folder)])
    done = subprocess.run(
        [sys.executable, str(path)], env=env, capture_output=True, text=True, cwd=work
    )
    if done.returncode == 0:
        return "ran", "no error", False
    out = done.stdout + done.stderr
    last = [s for s in done.stderr.strip().splitlines() if s.strip()]
    error = next(
        (s for s in reversed(last) if re.match(r"^[\w.]+(Error|Exception)\b", s)), last[-1]
    )
    kind, _, message = error.partition(":")
    named = re.search(rf'sketch\.py(["\)])?, line {line}\b', out) is not None
    for prefix in (f"{folder.resolve()}/", f"{folder}/"):
        message = message.replace(prefix, "")
    return kind.split(".")[-1], message.strip()[:220], named


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument("--check", action="store_true", help="exit 1 below GATE")
    args = parser.parse_args()
    mistakes, correct = [], []
    with tempfile.TemporaryDirectory(prefix="kiln-each-mistakes-") as tmp:
        work = Path(tmp)
        for cases, rows in ((MISTAKES, mistakes), (CORRECT, correct)):
            for name, fields, body in cases:
                rows.append([name, *(run(*sketch(fields, body, d), work) for d in (False, True))])
        correct.append(
            [
                "a base step using a subclass's field",
                *(
                    run(SUBCLASS.format(debug=", debug=True" if d else ""), 0, work)
                    for d in (False, True)
                ),
            ]
        )
    yes = {True: "yes", False: "no"}
    if args.markdown:
        print("| mistake | compiled | names the line | debug | names the line |")
        print("|---|---|---|---|---|")
        for name, (ck, cm, cn), (dk, dm, dn) in mistakes:
            print(f"| {name} | `{ck}`: {cm} | {yes[cn]} | `{dk}`: {dm} | {yes[dn]} |")
        print("\n| correct step | compiled | debug |")
        print("|---|---|---|")
        for name, compiled, debug in correct:
            cells = [c[0] if c[0] == "ran" else f"`{c[0]}`: {c[1]}" for c in (compiled, debug)]
            print(f"| {name} | {cells[0]} | {cells[1]} |")
    else:
        for name, (ck, cm, cn), (dk, dm, dn) in mistakes:
            print(f"{name}")
            print(f"  compiled: {'line named' if cn else 'NO LINE  '}  {ck}: {cm}")
            print(f"  debug:    {'line named' if dn else 'NO LINE  '}  {dk}: {dm}")
        for name, (ck, cm, _), (dk, _dm, _) in correct:
            print(f"correct: {name}: compiled {ck} {'' if ck == 'ran' else cm}; debug {dk}")
    either = sum(1 for _, c, d in mistakes if c[2] or d[2])
    compiled = sum(1 for _, c, _ in mistakes if c[2])
    runs = sum(1 for _, c, d in correct if c[0] == d[0] == "ran")
    print(
        f"\n{either} of {len(mistakes)} mistakes name the user's line, compiled or in debug "
        f"mode ({compiled} compiled alone; gate: {GATE}); {runs} of {len(correct)} correct "
        "steps run both ways"
    )
    if args.check and (either < GATE or runs < len(correct)):
        sys.exit(1)


if __name__ == "__main__":
    main()
