"""What every agent of a population perceives: its neighbours within a radius.

``Population.sense(radius)`` makes a ``Senses`` once per simulation step and keeps it in
``pop.senses``. Tree conditions, the steering functions and anything else that needs
neighbours read it, so the neighbour search runs once per step however many readers
there are.
"""

from __future__ import annotations

import functools

import numpy as np

from kiln.agents import grid


def _nearest(src, dst, dist, n):
    """The nearest ``dst`` of each ``src`` (the lowest index on a tie), and its distance."""
    nearest_dist = np.full(n, np.inf)
    np.minimum.at(nearest_dist, src, dist)
    hit = dist == nearest_dist[src]
    nearest = np.full(n, n, np.intp)
    np.minimum.at(nearest, src[hit], dst[hit])
    nearest[nearest == n] = -1
    return nearest, nearest_dist


class Senses:
    """The neighbours each agent perceives within a radius, at the time of ``sense``.

    Made by ``Population.sense``, which keeps the latest in ``pop.senses``. An agent's
    neighbours are the other agents closer than ``radius``; an agent never senses itself.
    The arrays hold one value per agent, in the population's order. They describe the
    positions at the time of ``sense``, and stop applying when agents are spawned or
    killed (``pop.senses`` is then None until the next ``sense``).

    Each array is worked out the first time it is read, so a step pays only for what it
    uses.

    Attributes:
        radius: The radius the neighbours were sensed within, in world units.
    """

    def __init__(self, pop, radius: float):
        self.radius = float(radius)
        self._n = len(pop)
        self._kind = pop.kind
        self._kinds = tuple(pop.kinds)
        self._version = pop._version
        self._i, self._j, self._d = grid.pairs(pop.pos, self.radius)
        self._of: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    @functools.cached_property
    def count(self) -> np.ndarray:
        """How many neighbours each agent has, an (n,) int array."""
        return np.bincount(self._i, minlength=self._n) + np.bincount(self._j, minlength=self._n)

    @functools.cached_property
    def _closest(self) -> tuple[np.ndarray, np.ndarray]:
        src = np.concatenate([self._i, self._j])
        dst = np.concatenate([self._j, self._i])
        return _nearest(src, dst, np.concatenate([self._d, self._d]), self._n)

    @property
    def nearest(self) -> np.ndarray:
        """Each agent's nearest neighbour, an (n,) array of indices; -1 for none."""
        return self._closest[0]

    @property
    def nearest_dist(self) -> np.ndarray:
        """The distance to each agent's nearest neighbour, an (n,) array; inf for none."""
        return self._closest[1]

    def nearest_of(self, kind: str) -> tuple[np.ndarray, np.ndarray]:
        """Each agent's nearest neighbour of one kind, and the distance to it.

        Prey look for the nearest predator with ``pop.senses.nearest_of("predator")``.
        Only neighbours within ``radius`` count. A predator does not find itself, but
        does find the other predators.

        Args:
            kind: One of the population's kinds.

        Returns:
            ``(index, distance)``, two (n,) arrays: -1 and inf for an agent with no
            neighbour of that kind.

        Raises:
            ValueError: If ``kind`` is not one of the population's kinds.
        """
        if kind not in self._kinds:
            raise ValueError(f"{kind!r} is not one of the population's kinds {list(self._kinds)}")
        if kind not in self._of:
            k = self._kinds.index(kind)
            src = np.concatenate([self._i, self._j])
            dst = np.concatenate([self._j, self._i])
            dist = np.concatenate([self._d, self._d])
            keep = self._kind[dst] == k
            self._of[kind] = _nearest(src[keep], dst[keep], dist[keep], self._n)
        return self._of[kind]

    def __repr__(self) -> str:
        return f"<Senses of {self._n} agents within {self.radius:g}: {len(self._i)} pairs>"


def current(pop, radius: float) -> Senses | None:
    """``pop.senses`` if it holds every pair closer than ``radius`` now, else None.

    It does while no agent was spawned or killed since the last ``sense``, for any
    radius up to the sensed one.
    """
    if not radius > 0:
        raise ValueError(f"the radius must be above 0, got {radius!r}")
    senses = pop.senses
    if senses is not None and senses._version == pop._version and radius <= senses.radius:
        return senses
    return None


def neighbour_pairs(pop, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pairs closer than ``radius``, from ``pop.senses`` when it holds them.

    Without such senses, it searches afresh at the current positions.
    """
    senses = current(pop, radius)
    if senses is None:
        return grid.pairs(pop.pos, radius)
    if radius == senses.radius:
        return senses._i, senses._j, senses._d
    near = np.flatnonzero(senses._d < radius)
    return senses._i[near], senses._j[near], senses._d[near]
