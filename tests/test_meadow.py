"""Example 23, the Meadow, run headless: its population bands and the hunters' selection.

The runs drive the example's own ``World`` headless (its ``Creature`` class steps compiled,
and the rest is numpy), so its constants are what is checked, and nothing here opens a
window. They share one seeded run: the grazers alone for ``GRAZE`` steps, and a copy of it
taken at ``WARM`` steps into which hunters are let in for ``HUNT`` steps. The grazers-only
run over the same window is the hunters' paired control.

The bands are wide on purpose: they say what the Meadow does, not one run's numbers. Over
twelve seeds, the array version and the class version (whose wander draws each creature's
own random numbers) gave the same distributions: grazers 431 to 518 at their fewest and
at most 1,441; hunters 20 to 36 at their fewest and at most 43; the speed gene 0.075 to
0.24 higher with hunters than without.

They take a minute or more, so they are marked ``sim`` and left out of the default run
and of CI's; run them with ``uv run pytest -m sim``.
"""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import load_example

pytestmark = pytest.mark.sim

SEED = 23
GRAZE = 20_000  # steps of the grazers-only run
WARM = 2_000  # steps before the hunters come in
HUNT = 8_000  # steps with hunters
DT = 1 / 60


def speed_gene(meadow, world) -> float:
    """The mean speed gene of the grazers."""
    return world.genome["speed"][world.pop.kind == meadow.GRAZER].mean()


def counts(meadow, world) -> tuple[int, int]:
    hunters = int((world.pop.kind == meadow.HUNTER).sum())
    return len(world.pop) - hunters, hunters


@pytest.fixture(scope="module")
def runs():
    meadow = load_example("23_ecosystem.py")
    world = meadow.World(seed=SEED)
    grazed = np.empty((GRAZE, 2), np.int64)
    for i in range(GRAZE):
        if i == WARM:
            start = speed_gene(meadow, world)
            hunted = copy.deepcopy(world)  # the same meadow, from here on with hunters
        if i == WARM + HUNT:
            control = speed_gene(meadow, world)
        world.step(DT)
        grazed[i] = counts(meadow, world)
    hunted.let_hunters_in()
    hunts = np.empty((HUNT, 2), np.int64)
    for i in range(HUNT):
        hunted.step(DT)
        hunts[i] = counts(meadow, hunted)
    return SimpleNamespace(
        meadow=meadow,
        grazers=world,
        grazed=grazed,
        hunted=hunted,
        hunts=hunts,
        start=start,
        control=control,
        selected=speed_gene(meadow, hunted),
    )


def test_the_meadow_neither_dies_out_nor_explodes(runs):
    grazed = runs.grazed[:, 0]
    print(
        f"\ngrazers min {grazed.min()} max {grazed.max()}; born {runs.grazers.born}, "
        f"died {runs.grazers.died}"
    )
    assert 200 <= grazed.min() and grazed.max() <= 8_000
    assert runs.grazers.born > 2 * runs.meadow.N_GRAZERS  # generations came and went


def test_hunters_neither_die_out_nor_overrun_the_meadow(runs):
    grazers, hunters = runs.hunts.T
    print(
        f"\nwith hunters: grazers min {grazers.min()} max {grazers.max()}; hunters "
        f"{hunters.min()}..{hunters.max()}; eaten {runs.hunted.eaten}"
    )
    assert 200 <= grazers.min() and (grazers + hunters).max() <= 8_000
    assert runs.hunted.eaten > 0 and hunters.min() > 0
    assert hunters.max() <= runs.meadow.HUNTER_CAP + runs.meadow.N_HUNTERS


def test_hunters_select_faster_grazers_than_the_same_meadow_without_them(runs):
    hunted, control = runs.selected - runs.start, runs.control - runs.start
    print(f"\nspeed gene {hunted:+.3f} with hunters, {control:+.3f} without")
    assert hunted - control >= 0.05
