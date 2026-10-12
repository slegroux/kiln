"""Genomes: the genes every agent carries, and the traits they set.

A ``Genome`` gives a population a ``genome`` field: one row of genes per agent, each a
number in [0, 1]. Named genes map through ranges to traits (a size in points, a speed in
points per second), and any columns after them are spare weights for a brain::

    genome = agents.Genome(pop, {"size": (2, 9), "speed": (20, 90), "sight": (10, 80)})
    genome.randomize(rng)
    pop.step(dt, max_speed=genome.trait("speed"))

The genes are a population field like any other, so they follow their agents through
``spawn`` and ``kill``, and ``agents.reproduce`` hands them down, mutated. Genes as fixed
strings of numbers that vary by mutation and crossover and are kept by selection follow
John Holland's genetic algorithms (*Adaptation in Natural and Artificial Systems*, 1975).
"""

from __future__ import annotations

import enum
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from kiln.agents.population import Population


class Crossover(enum.StrEnum):
    """How a child's genes are mixed from two parents.

    Attributes:
        UNIFORM: Each gene comes from one parent or the other, at even odds (Syswerda's
            uniform crossover, 1989).
    """

    UNIFORM = "uniform"


class Genome:
    """The genes of every agent of a population, and the traits they map to.

    It adds a ``genome`` field to the population, an (n, size) float64 array of genes in
    [0, 1], or adopts one the population was made with (``Population(n,
    genome=np.zeros((n, size)))``). New agents spawned without genes start with all
    zeros; ``agents.reproduce`` gives children their parent's genes, mutated.

    Each named gene maps to a trait through its range: ``lo + gene * (hi - lo)``, so a
    gene of 0 gives ``lo`` and 1 gives ``hi`` (a range can run downward). The columns
    after the named genes are ``weights``, for a brain to read.

    Args:
        pop: The population whose agents carry the genes.
        genes: The named genes in column order, each with the ``(lo, hi)`` range of its
            trait: ``{"size": (2, 9), "speed": (20, 90)}``.
        weights: How many more genes to keep after the named ones, for a brain's
            weights. 0 for none.

    Attributes:
        pop: The population.

    Raises:
        ValueError: If there are no genes at all, a range is not two finite numbers,
            ``weights`` is negative, or the population has a ``genome`` field of another
            shape or a non-float dtype.
    """

    def __init__(
        self, pop: Population, genes: Mapping[str, tuple[float, float]], *, weights: int = 0
    ):
        ranges = {}
        for name, span in genes.items():
            lo, hi = (float(v) for v in span)
            if not (math.isfinite(lo) and math.isfinite(hi)):
                raise ValueError(f"the range of {name!r} must be two finite numbers, got {span}")
            ranges[str(name)] = (lo, hi)
        weights = int(weights)
        if weights < 0:
            raise ValueError(f"weights must be 0 or more, got {weights}")
        size = len(ranges) + weights
        if size == 0:
            raise ValueError("a genome needs at least one gene or weight")
        self.pop = pop
        self._ranges = ranges
        self._column = {name: i for i, name in enumerate(ranges)}
        self._size = size
        shape = (len(pop), size)
        have = getattr(pop, "genome", None)
        if have is not None:
            if have.shape != shape or have.dtype.kind != "f":
                raise ValueError(
                    f"pop.genome is {have.dtype} of shape {have.shape}; this genome needs "
                    f"float genes of shape {shape}"
                )
        else:
            pop._attach("genome", np.zeros(shape))

    def __repr__(self) -> str:
        extra = self.size - len(self._ranges)
        spare = f" + {extra} weights" if extra else ""
        return f"<Genome {list(self._ranges)}{spare} of {len(self.pop)} agents>"

    @property
    def names(self) -> tuple[str, ...]:
        """The named genes, in column order."""
        return tuple(self._ranges)

    @property
    def ranges(self) -> dict[str, tuple[float, float]]:
        """Each named gene's trait range, ``{name: (lo, hi)}`` (a copy)."""
        return dict(self._ranges)

    @property
    def size(self) -> int:
        """The number of genes per agent: the named ones plus the weights."""
        return self._size

    @property
    def weights(self) -> np.ndarray:
        """The genes after the named ones, an (n, weights) view of ``pop.genome``."""
        return self.pop.genome[:, len(self._ranges) :]

    def _index(self, name: str) -> int:
        if name not in self._column:
            raise ValueError(f"{name!r} is not a gene of this genome: {list(self._ranges)}")
        return self._column[name]

    def gene(self, name: str) -> np.ndarray:
        """Every agent's value of one gene, in [0, 1]: an (n,) view of its column.

        Args:
            name: One of ``names``.

        Raises:
            ValueError: If ``name`` is not a gene of this genome.
        """
        return self.pop.genome[:, self._index(name)]

    def trait(self, name: str) -> np.ndarray:
        """Every agent's trait from one gene, mapped through its range: an (n,) array.

        Args:
            name: One of ``names``.

        Raises:
            ValueError: If ``name`` is not a gene of this genome.
        """
        column = self._index(name)
        lo, hi = self._ranges[name]
        return lo + self.pop.genome[:, column] * (hi - lo)

    def randomize(self, rng: np.random.Generator) -> None:
        """Gives every agent fresh genes, each uniform in [0, 1], weights included.

        Args:
            rng: The random generator, such as ``np.random.default_rng(seed)``.
        """
        self.pop.genome[:] = rng.random(self.pop.genome.shape)


def check_mutation(mutation: float, sigma: float) -> None:
    """Raises ValueError unless ``mutation`` is odds (0 to 1) and ``sigma`` a finite size."""
    if not 0 <= mutation <= 1:
        raise ValueError(f"mutation is the odds a gene changes, 0 to 1, got {mutation!r}")
    if not 0 <= sigma < math.inf:
        raise ValueError(f"sigma must be finite and 0 or more, got {sigma!r}")


def mutate(
    genes: np.ndarray, mutation: float, sigma: float, rng: np.random.Generator
) -> np.ndarray:
    """Genes changed at random: each, with odds ``mutation``, moves by N(0, sigma).

    A gene pushed past 0 or 1 is reflected back in, as often as a long step takes, so
    the genes don't pile up at the ends of the range. Genes that don't change keep their
    value exactly. ``genes`` is changed in place and returned.
    """
    check_mutation(mutation, sigma)
    if mutation and sigma and genes.size:
        hit = rng.random(genes.shape) < mutation
        moved = genes[hit] + rng.normal(0.0, sigma, genes.shape)[hit]
        out = (moved < 0.0) | (moved > 1.0)
        bounced = np.mod(moved[out], 2.0)  # a triangle wave of period 2
        moved[out] = 1.0 - np.abs(1.0 - bounced)
        genes[hit] = moved
    return genes


def cross(
    a: np.ndarray, b: np.ndarray, crossover: Crossover, rng: np.random.Generator
) -> np.ndarray:
    """Children's genes mixed from the rows of ``a`` and ``b`` (new array)."""
    if Crossover(crossover) is Crossover.UNIFORM:
        return np.where(rng.random(a.shape) < 0.5, a, b)
    raise AssertionError(crossover)  # pragma: no cover
