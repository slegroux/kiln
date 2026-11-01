"""Generations: a whole population's genes, scored, become the next population's.

Where ``reproduce`` lets agents breed one at a time as they live, ``next_generation`` is
the classic generational genetic algorithm: every agent lives a fixed time, is given a
fitness, and the next generation's genes are bred all at once from the fittest::

    for generation in range(50):
        fitness = run_one_generation(pop)  # (n,) scores: food eaten, distance run...
        pop.genome[:] = agents.next_generation(pop.genome, fitness, rng)

The best few are kept as they are (elitism), and the rest are children of parents
picked by ``Selection``, mixed by ``Crossover`` and mutated as ``reproduce`` mutates.
The algorithm is John Holland's (*Adaptation in Natural and Artificial Systems*, 1975);
tournament selection is as Goldberg and Deb compared it (1991), and elitism is
Kenneth De Jong's (1975).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from kiln._modes import Mode
from kiln.agents.genome import Crossover, check_mutation, cross, mutate


class Selection(Mode):
    """How ``next_generation`` picks each parent from the scored population.

    Attributes:
        TOURNAMENT: The fittest of a few agents drawn at random (``tournament_size``).
            It only compares fitnesses, so their scale and sign don't matter. The
            default.
        ROULETTE: An agent drawn with odds in proportion to its fitness, above the
            lowest one: the least fit is never picked, unless all are equal, when all
            are as likely. It suits fitness that is 0 or more, such as food eaten: one
            very low score (a large penalty) squeezes everyone else's odds together,
            so for signed fitness, or fitness with outliers, use ``TOURNAMENT``.

    See also: ``next_generation``, ``Genome``, ``Crossover``.
    """

    TOURNAMENT = "tournament"
    ROULETTE = "roulette"


def _parents(
    fitness: np.ndarray,
    k: int,
    how: Selection,
    tournament_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """``k`` parents' indices, picked from the population by its fitness."""
    n = len(fitness)
    if how is Selection.TOURNAMENT:
        entrants = rng.integers(0, n, (k, tournament_size))
        best = np.argmax(fitness[entrants], axis=1)
        return entrants[np.arange(k), best]
    # Scaled by the largest score first, so the odds can't overflow, whatever the scale.
    top = np.abs(fitness).max()
    scaled = fitness / top if top > 0 else fitness
    odds = scaled - scaled.min()
    total = odds.sum()
    if not total > 0:
        return rng.integers(0, n, k)
    return rng.choice(n, k, p=odds / total)


def next_generation(
    genomes: ArrayLike,
    fitness: ArrayLike,
    rng: np.random.Generator,
    *,
    elite: float = 0.05,
    selection: Selection | str = Selection.TOURNAMENT,
    crossover: Crossover | str | None = Crossover.UNIFORM,
    mutation: float = 0.03,
    sigma: float = 0.15,
    tournament_size: int = 3,
) -> np.ndarray:
    """The genes of the next generation, bred from this one's by fitness.

    The fittest ``elite`` share of the population is copied as it is, best first; that
    is ``ceil(elite * n)`` agents (with no rounding up from float error, so 0.07 of 100
    is 7), and any elite above 0 keeps at least the best. Every
    other row is a child: two parents picked by ``selection``, their genes mixed by
    ``crossover`` (or one parent's copied, with None), then mutated: each gene, with
    odds ``mutation``, moves by a normal step of ``sigma`` and is reflected back into
    [0, 1], as in ``reproduce``. A parent can be picked twice, even as its own mate.

    Args:
        genomes: (n, g) genes in [0, 1], one row per agent, such as ``pop.genome``.
        fitness: (n,) scores, higher is better; any finite numbers.
        rng: The random generator for the picks, the crossover and the mutation.
        elite: The share of the population kept unchanged, 0 to 1.
        selection: How each parent is picked, a ``Selection``.
        crossover: How two parents' genes are mixed, a ``Crossover``; None for one parent.
        mutation: The odds that each gene of a child changes, 0 to 1.
        sigma: How far a changed gene moves: the standard deviation of its step.
        tournament_size: How many agents each ``TOURNAMENT`` pick compares, 1 or more.

    Returns:
        An (n, g) float64 array of new genes: the elite first, best first, then the
        children. The rows are no longer in the population's order.

    Raises:
        ValueError: If ``genomes`` is not 2-D, ``fitness`` is not (n,) or not finite, or
            ``elite``, ``mutation``, ``sigma`` or ``tournament_size`` is out of range,
            or a mode is unknown.
    """
    genes = np.asarray(genomes, np.float64)
    if genes.ndim != 2:
        raise ValueError(f"genomes needs shape (n, genes), got {genes.shape}")
    n = len(genes)
    score = np.asarray(fitness, np.float64)
    if score.shape != (n,):
        raise ValueError(f"fitness needs one score per agent ({n},), got {score.shape}")
    if not np.isfinite(score).all():
        raise ValueError("fitness must be finite")
    if not 0 <= elite <= 1:
        raise ValueError(f"elite is a share of the population, 0 to 1, got {elite!r}")
    tournament_size = int(tournament_size)
    if tournament_size < 1:
        raise ValueError(f"tournament_size must be 1 or more, got {tournament_size}")
    how = Selection(selection)
    mix = None if crossover is None else Crossover(crossover)
    check_mutation(mutation, sigma)
    if n == 0:
        return genes.copy()
    kept = min(math.ceil(elite * n - 1e-9), n)
    best = np.argsort(-score, kind="stable")[:kept]
    k = n - kept
    child = genes[_parents(score, k, how, tournament_size, rng)]
    if mix is not None and k:
        mate = genes[_parents(score, k, how, tournament_size, rng)]
        child = cross(child, mate, mix, rng)
    mutate(child, mutation, sigma, rng)
    return np.concatenate([genes[best], child])
