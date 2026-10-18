"""What the agents_class test files share: the fixtures that pick one core or all, the loop
agent, the marked-line finder and the warm-step gate.
"""

import pytest

from kiln import agents
from kiln.agents import agent as agent_module

GATE_S = 1.0  # a warm process's first step


def marked(step) -> int:
    """The line of the step marked ``# here``."""
    return step.first + next(k for k, text in enumerate(step.source) if "# here" in text)


@pytest.fixture
def one_core(monkeypatch):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 10**12)


@pytest.fixture
def all_cores(monkeypatch):
    monkeypatch.setattr(agent_module, "_CORES_FROM", 1)


class Loops(agents.Agent):
    first: int = -1  # the first neighbour with a higher id
    seen: int = 0  # the neighbours before it, or all of them
    none: int = 0  # 1 if it has no neighbour with a higher id

    def step(self):
        for other in self.neighbours:
            if other.id < self.id:
                continue
            self.first = other.id
            break
        else:
            self.none = 1
        for _ in self.neighbours:
            self.seen += 1


class DebugLoops(Loops, debug=True):
    pass
