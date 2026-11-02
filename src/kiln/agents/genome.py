"""Genomes: the genes every agent carries, and the traits they set.

A ``Genome`` gives a population a ``genome`` field: one row of genes per agent, each a
number in [0, 1]. Named genes map through ranges to traits (a size in points, a speed in
points per second), and any columns after them are spare weights for a brain::

    genome = agents.Genome(pop, {"size": (2, 9), "speed": (20, 90), "sight": (10, 80)})
    genome.randomize(rng)
    pop.step(dt, max_speed=genome.trait("speed"))
    big = genome["size"] > 0.8  # a gene itself is in [0, 1]: a view of its column

The genes are a population field like any other, so they follow their agents through
``spawn`` and ``kill``, and ``agents.reproduce`` hands them down, mutated. Genes as fixed
strings of numbers that vary by mutation and crossover and are kept by selection follow
John Holland's genetic algorithms (*Adaptation in Natural and Artificial Systems*, 1975).
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from kiln._modes import Mode
from kiln.agents.population import Population


class Crossover(Mode):
    """How a child's genes are mixed from two parents.

    Attributes:
        UNIFORM: Each gene comes from one parent or the other, at even odds (Syswerda's
            uniform crossover, 1989).

    See also: ``Genome``, ``next_generation``, ``Selection``.
    """

    UNIFORM = "uniform"


class Genome:
    """The genes of every agent of a population, and the traits they map to.

    It adds a ``genome`` field to the population (``pop.add_field``), an (n, gene_count)
    float64 array of genes in [0, 1], or adopts one the population was made with
    (``Population(n, genome=np.zeros((n, gene_count)))``). New agents spawned without
    genes start with all zeros; ``agents.reproduce`` gives children their parent's genes,
    mutated.

    Each named gene maps to a trait through its range: ``lo + gene * (hi - lo)``, so a
    gene of 0 gives ``lo`` and 1 gives ``hi`` (a range can run downward). ``genome[name]``
    is the gene itself, a writable view of its column, and ``genome.trait(name)`` the
    trait. The columns after the named genes are ``weights``, for a brain to read.

    Args:
        pop: The population whose agents carry the genes.
        genes: The named genes in column order, each with the ``(lo, hi)`` range of its
            trait: ``{"size": (2, 9), "speed": (20, 90)}``.
        weight_count: How many more genes to keep after the named ones, for a brain's
            weights. 0 for none.

    Attributes:
        pop: The population.

    Raises:
        ValueError: If there are no genes at all, a range is not two finite numbers,
            ``weight_count`` is negative, the population has a ``genome`` field of
            another shape or a non-float dtype, or ``pop.genome`` is an attribute that is
            not a field. The population is left as it was.

    See also: ``Crossover``, ``reproduce``, ``Brains``.
    """

    def __init__(
        self,
        pop: Population,
        genes: Mapping[str, tuple[float, float]],
        *,
        weight_count: int = 0,
    ):
        ranges = {}
        for name, span in genes.items():
            lo, hi = (float(v) for v in span)
            if not (math.isfinite(lo) and math.isfinite(hi)):
                raise ValueError(f"the range of {name!r} must be two finite numbers, got {span}")
            ranges[str(name)] = (lo, hi)
        weight_count = int(weight_count)
        if weight_count < 0:
            raise ValueError(f"weight_count must be 0 or more, got {weight_count}")
        count = len(ranges) + weight_count
        if count == 0:
            raise ValueError("a genome needs at least one gene or weight")
        shape = (len(pop), count)
        if pop.has_field("genome"):
            have = pop.genome
            if have.shape != shape or have.dtype.kind != "f":
                raise ValueError(
                    f"pop.genome is {have.dtype} of shape {have.shape}; this genome needs "
                    f"float genes of shape {shape}"
                )
        else:
            pop.add_field("genome", np.zeros(shape))  # raises if pop.genome is taken
        self.pop = pop
        self._ranges = ranges
        self._column = {name: i for i, name in enumerate(ranges)}
        self._count = count

    def __repr__(self) -> str:
        extra = self._count - len(self._ranges)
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
    def gene_count(self) -> int:
        """The number of genes per agent: the named ones plus the weights."""
        return self._count

    @property
    def weight_count(self) -> int:
        """The number of genes after the named ones, kept for a brain's weights."""
        return self._count - len(self._ranges)

    @property
    def weights(self) -> np.ndarray:
        """The genes after the named ones, an (n, weight_count) view of ``pop.genome``."""
        return self.pop.genome[:, len(self._ranges) :]

    def _index(self, name: str) -> int:
        if name not in self._column:
            raise ValueError(f"{name!r} is not a gene of this genome: {list(self._ranges)}")
        return self._column[name]

    def __contains__(self, name: object) -> bool:
        return name in self._column

    def __getitem__(self, name: str) -> np.ndarray:
        """``genome[name]``: every agent's value of one gene, in [0, 1].

        It is a view of the gene's column of ``pop.genome``, so writing into it changes
        the genes: ``genome["speed"][:10] = 1.0``.

        Raises:
            KeyError: If ``name`` is not one of ``names``.
        """
        if name not in self._column:
            raise KeyError(f"{name!r} is not a gene of this genome: {list(self._ranges)}")
        return self.pop.genome[:, self._column[name]]

    def __setitem__(self, name: str, value) -> None:
        """``genome[name] = value``: sets one gene for every agent, one value or (n,).

        Raises:
            KeyError: If ``name`` is not one of ``names``.
        """
        self[name][:] = value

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
    value exactly. ``genes`` is changed in place and returned. Callers validate
    ``mutation`` and ``sigma`` with ``check_mutation`` first.
    """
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
