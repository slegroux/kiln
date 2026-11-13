"""Compiles the agents' cached kernels once, so no test pays for it.

Run with ``uv run python scripts/warm_agents.py`` (``scripts/ci_local.sh`` runs it before the
checked tests, beside the sound and tessellation warm-ups). ``Field``, ``FlowField`` and
``Fluid`` run numba kernels that live in ``kiln/agents`` and are cached on disk per source
file: after a change to those files the first test to step a fluid compiles them, 6 to 14 s
in the creep guard's report (``tests/_slow_report.py``), and six xdist workers could each do it.
One call to each public path compiles every one, on one core and on all of them, wrapped
and closed; a test then loads them from numba's cache.

An agent class is not warmed here: numba keys its loop on the class's own source, so a
class compiled in this process is no help to another test's class (measured: a fresh process
compiles a second steering class in the same 0.4 s with or without the first in the cache).
``scripts/ci_local.sh`` warms those by running the agents tests themselves, once per change.
"""

from __future__ import annotations

import numpy as np

from kiln import agents

SMALL = ((12, 8), (120.0, 80.0))
LARGE = ((96, 96), (960.0, 960.0))  # over the sizes that run a kernel on all cores


def warm_fluid() -> None:
    for (shape, extent), edge in [(SMALL, "wrap"), (SMALL, "closed"), (LARGE, "wrap")]:
        pos = np.array([[10.0, 10.0], [extent[0] / 2, extent[1] / 2]])
        push = np.array([[30.0, 5.0], [-8.0, 12.0]])
        for vorticity in (0.28, 0.0):
            water = agents.Fluid(shape, extent, edge=edge, viscosity=2.0, vorticity=vorticity)
            water.stir(pos, push)
            water.drag(pos, push, 1 / 60)
            water.step(1 / 60)
            water.curl(pos)
        water = agents.Fluid(shape, extent, edge=edge)
        water.current()
        water.stir(pos, push)
        water.step(1 / 60)


def warm_fields() -> None:
    for (shape, extent), edge in [(SMALL, "wrap"), (SMALL, "closed"), (LARGE, "wrap")]:
        pos = np.array([[10.0, 10.0], [extent[0] / 2, extent[1] / 2]])
        flow = agents.FlowField(shape, extent, edge=edge)
        flow.current()
        flow.step(1 / 60)
        for channels in (1, 3):
            field = agents.Field(shape, extent, edge=edge, channels=channels, cap=4.0, decay=0.1)
            field.deposit(pos, np.ones((2, channels)) if channels > 1 else np.ones(2))
            field.step(1 / 60, flow=flow)


if __name__ == "__main__":
    warm_fluid()
    warm_fields()
