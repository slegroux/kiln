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


def _both_ways(i, j, d):
    return np.concatenate([i, j]), np.concatenate([j, i]), np.concatenate([d, d])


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
    The arrays hold one value per agent, in the population's order, and its kinds, at the
    time of ``sense``: they stay as they are when agents move or change kind, and stop
    applying when agents are spawned or killed (``pop.senses`` is then None until the
    next ``sense``). Neighbours are found in plain space: they don't wrap around the
    edges of a world whose positions do.

    Each array is worked out the first time it is read, so a step pays only for what it
    uses.

    With a field of view (``fov``), an agent sees only the neighbours inside a cone
    ``fov`` radians wide, centred on the way it was heading at ``sense`` (its velocity
    then): ``fov=np.pi / 2`` sees 45 degrees either side, and nothing behind. Seeing is
    one way, so an agent may see a neighbour that does not see it. An agent standing
    still has no heading and sees all around, and so does every agent with ``fov`` of
    ``2 * pi`` (which is the same as None). ``count``, ``nearest`` and
    ``nearest_of`` count only the neighbours seen, and so do ``separate``, ``align`` and
    ``cohere`` when they reuse these senses.

    Attributes:
        radius: The radius the neighbours were sensed within, in world units.
        fov: The width of the view cone in radians, or None for all around.

    See also: ``Agent``, ``Population``, ``rays``.
    """

    def __init__(self, pop, radius: float, *, fov: float | None = None):
        if fov is not None and not 0 < fov <= 2 * np.pi:
            raise ValueError(f"fov must be above 0 and at most 2 pi radians, or None, got {fov!r}")
        self.radius = float(radius)
        self.fov = None if fov is None else float(fov)
        self._n = len(pop)
        self._kind = pop.kind.copy()
        self._pos = pop.pos.copy()  # to tell whether the agents moved since
        self._kinds = tuple(pop.kinds)
        self._version = pop._version
        self._i, self._j, self._d = grid.pairs(pop.pos, self.radius)
        self._of: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._heading = None  # unit headings at the time of sense, for a view cone
        if self.fov is not None and self.fov < 2 * np.pi:  # a full circle is no cone
            speed = np.sqrt(np.einsum("ij,ij->i", pop.vel, pop.vel))
            self._heading = pop.vel / np.where(speed > 0, speed, np.inf)[:, None]
            self._still = speed == 0
            self._cos = np.cos(self.fov / 2)

    def _sees(self, pos, src, dst, dist) -> np.ndarray:
        """Which of the pairs ``src -> dst``, ``dist`` apart at ``pos``, are in view."""
        heading = self._heading
        assert heading is not None  # asked only when the sense has a view cone
        ahead = np.zeros(len(src))
        for c in range(pos.shape[1]):
            column = np.ascontiguousarray(pos[:, c])
            ahead += (column[dst] - column[src]) * heading[src, c]
        return (ahead >= self._cos * dist) | self._still[src]

    @functools.cached_property
    def _directed(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every pair seen, both ways, as (from, to, distance): one sum over ``from``."""
        src, dst, dist = _both_ways(self._i, self._j, self._d)
        if self._heading is None:
            return src, dst, dist
        seen = np.flatnonzero(self._sees(self._pos, src, dst, dist))
        return src[seen], dst[seen], dist[seen]

    @functools.cached_property
    def count(self) -> np.ndarray:
        """How many neighbours each agent has, an (n,) int array."""
        return np.bincount(self._directed[0], minlength=self._n)

    @functools.cached_property
    def _closest(self) -> tuple[np.ndarray, np.ndarray]:
        return _nearest(*self._directed, self._n)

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
            src, dst, dist = self._directed
            keep = self._kind[dst] == k
            self._of[kind] = _nearest(src[keep], dst[keep], dist[keep], self._n)
        return self._of[kind]

    def __repr__(self) -> str:
        cone = "" if self.fov is None else f" in a {self.fov:.3g} rad cone"
        return f"<Senses of {self._n} agents within {self.radius:g}{cone}: {len(self._i)} pairs>"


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


def _distances(pos: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    d2 = np.zeros(len(i))
    for c in range(pos.shape[1]):
        column = np.ascontiguousarray(pos[:, c])
        d2 += (column[i] - column[j]) ** 2
    return np.sqrt(d2)


def neighbour_pairs(pop, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pairs closer than ``radius`` now, as ``(i, j, distance)`` with ``i < j``.

    With ``pop.senses`` covering the radius, these are the sensed pairs, measured again
    at the current positions if the agents moved since: a pair that has drifted out of
    the radius is dropped, and one that came closer since is not found until the next
    ``sense``. Without such senses, it searches afresh at the current positions.
    """
    senses = current(pop, radius)
    if senses is None:
        return grid.pairs(pop.pos, radius)
    i, j, d = senses._i, senses._j, senses._d
    if not np.array_equal(pop.pos, senses._pos):
        d = _distances(pop.pos, i, j)
    elif radius == senses.radius:
        return i, j, d
    near = np.flatnonzero(d < radius)
    return i[near], j[near], d[near]


def neighbours(pop, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``neighbour_pairs`` both ways, as ``(from, to, distance, count)``.

    Every pair appears twice, once from each end, so a sum over each agent's neighbours
    is one ``bincount`` over ``from``. ``count`` is each agent's number of neighbours.
    Straight from the senses' cache when they were made at this radius and nothing moved.
    When the senses have a view cone, only the pairs seen from ``from`` are kept: the
    cones face the headings at ``sense``, from where the agents are now.
    """
    senses = current(pop, radius)
    if senses is not None and radius == senses.radius and np.array_equal(pop.pos, senses._pos):
        return (*senses._directed, senses.count)
    src, dst, dist = _both_ways(*neighbour_pairs(pop, radius))
    if senses is not None and senses._heading is not None:
        seen = np.flatnonzero(senses._sees(pop.pos, src, dst, dist))
        src, dst, dist = src[seen], dst[seen], dist[seen]
    return src, dst, dist, np.bincount(src, minlength=len(pop))
