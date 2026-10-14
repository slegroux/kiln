"""The life cycle: agents spend energy, breed when they have plenty and die without.

Energy is a population field the sketch declares (``Population(n, energy=...)``), in
whatever units its food comes in. One simulation step eats, pays, breeds and buries::

    for dt in kiln.clock.fixed_steps(60):
        ...
        pop.energy += food.take(pop.pos, bite * dt)
        agents.metabolize(pop, dt, cost=0.05 + 1e-5 * speed**2)
        agents.reproduce(pop, pop.energy > 2.0, rng=rng, mutation=0.1, sigma=0.05)
        agents.die(pop, pop.energy <= 0, leave=food, amount=0.5)

Energy is never made here: a child's energy is its parent's share, and only food and the
cost of living change the total. With a ``Genome``, children inherit their parent's
genes, mutated, so the traits that keep agents fed and breeding spread. The cycle (energy
from the world, paid out to live, split to breed, and a body that feeds the world)
follows Larry Yaeger's PolyWorld (1994); the inheritance follows Holland's genetic
algorithms (see ``kiln.agents.genome``).

Every step is a few numpy operations over the whole population, without a loop over
agents, and none of it needs a window.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from kiln.agents.fields import Field
from kiln.agents.genome import Crossover, check_mutation, cross, mutate
from kiln.agents.population import Population


def _energy(pop: Population, what: str) -> np.ndarray:
    if not pop.has_field("energy"):
        raise ValueError(
            f"{what} needs an energy field: make the population with "
            "Population(n, energy=np.ones(n), ...)"
        )
    energy = pop.energy
    if energy.dtype.kind != "f":
        raise ValueError(f"{what} needs a float energy field, not {energy.dtype}")
    return energy


def _indices(pop: Population, mask: ArrayLike) -> np.ndarray:
    """The agents a mask picks, as indices: a boolean mask of len(pop), or indices."""
    mask = np.asarray(mask)
    if mask.dtype == bool:
        if mask.shape != (len(pop),):
            raise ValueError(f"a boolean mask needs shape ({len(pop)},), got {mask.shape}")
        return np.flatnonzero(mask)
    if mask.size == 0:
        return np.zeros(0, np.intp)
    if mask.dtype.kind not in "iu" or mask.ndim != 1:
        raise ValueError(f"pick agents with a boolean mask or a 1-D array of indices, not {mask!r}")
    if mask.min() < 0 or mask.max() >= len(pop):
        raise IndexError(f"agent indices must be 0 to {len(pop) - 1}")
    return np.unique(mask)


def _per_agent(name: str, value: ArrayLike, n: int) -> np.ndarray:
    """``value`` as floats, one number or one per agent, each finite and 0 or more."""
    value = np.asarray(value, np.float64)
    if value.ndim and value.shape != (n,):
        raise ValueError(f"{name} must be one number or one per agent ({n},), got {value.shape}")
    if not (np.isfinite(value).all() and (value >= 0).all()):  # NaN fails both
        raise ValueError(f"{name} must be finite and 0 or more, got {value!r}")
    return value


def metabolize(pop: Population, dt: float, cost: ArrayLike) -> None:
    """Takes the cost of living out of every agent's energy: ``energy -= cost * dt``.

    The cost can be one rate for all agents or one each, built from their traits and how
    they live: a big, fast agent burns more than a small, slow one::

        speed = np.linalg.norm(pop.vel, axis=1)
        agents.metabolize(pop, dt, cost=0.02 + 4e-6 * size * speed**2)

    Args:
        pop: A population with an ``energy`` field.
        dt: The step length in seconds, 0 or more.
        cost: Energy per second: one for all agents, or (n,). Finite, 0 or more.

    Raises:
        ValueError: If the population has no ``energy`` field, ``dt`` is negative, or a
            cost is negative, not finite, or not one per agent.
    """
    energy = _energy(pop, "metabolize")
    if not dt >= 0:
        raise ValueError(f"dt must be 0 or more, got {dt!r}")
    energy -= _per_agent("cost", cost, len(pop)) * dt


def reproduce(
    pop: Population,
    mask: ArrayLike,
    *,
    rng: np.random.Generator,
    share: float = 0.5,
    mutation: float = 0.05,
    sigma: float = 0.1,
    crossover: Crossover | str | None = None,
    mates: ArrayLike | None = None,
    spread: float = 0.0,
) -> np.ndarray:
    """Each agent the mask picks has one child, and gives it a share of its energy.

    The child gets ``share`` of its parent's energy and the parent keeps the rest, so
    their energies add up to the parent's before. The energy is split as it is: a parent
    at 0 or below has a child at 0 or below, which the usual ``energy <= 0`` death rule
    takes at once, so pick parents with energy to spare. The child is spawned at the end
    of the population (``pop.spawn``) near its parent, of its kind and moving with its
    velocity; its other fields start at zero, as with ``spawn``, so set them from the
    returned indices. Spawning clears ``pop.senses``.

    When the population carries genes (a ``Genome``'s ``genome`` field), the child
    inherits its parent's, mutated: each gene, with odds ``mutation``, moves by a normal
    step of ``sigma`` and is reflected back into [0, 1]. With a ``crossover``, the genes
    are first mixed with the parent's mate, who pays nothing. The mate is its nearest
    neighbour of its own kind as seen at the last ``pop.sense``
    (``pop.senses.nearest_of``): one in its field of view, if the sense had one, and of
    the kind and at the place it had then. A parent with no such neighbour breeds alone.

    ``spawn``, ``kill`` and ``die`` clear ``pop.senses``, so a crossover after any of them
    in the same step needs the mates chosen before. Keep their ids, and turn them back
    into indices once the dead are gone (a dead mate's ``-1`` means breeding alone)::

        near = pop.senses.nearest_of("grazer")[0]
        mate = np.where(near >= 0, pop.id[near], -1)[~dead]
        agents.die(pop, dead)
        agents.reproduce(pop, ready, rng=rng, crossover="uniform", mates=pop.index_of(mate))

    Args:
        pop: A population with a float ``energy`` field.
        mask: The parents: a boolean mask of ``len(pop)``, or their indices.
        rng: The random generator for the positions and the genes.
        share: The fraction of a parent's energy its child gets, between 0 and 1.
        mutation: The odds that each gene changes, 0 to 1.
        sigma: How far a changed gene moves: the standard deviation of the step, in gene
            units (the whole range is 1).
        crossover: How the genes are mixed with the mate's, a ``Crossover``; None for no
            mate.
        mates: Each agent's mate, as one index per agent of the population, (n,), of
            which the parents' are used; -1 for none. None takes the mates from
            ``pop.senses``. Needs a ``crossover``.
        spread: How far from the parent the child appears: the standard deviation of
            its offset on each axis, in world units. 0 puts it on its parent.

    Returns:
        The children's indices, at the end of the population.

    Raises:
        ValueError: If the population has no float ``energy`` field, its ``genome`` field
            is not float, ``share``, ``mutation``, ``sigma`` or ``spread`` is out of
            range, ``crossover`` is not a ``Crossover``, ``mates`` is not one index per
            agent or comes without a ``crossover``, or a crossover of genes needs mates
            from ``pop.senses`` and there are none. Nothing is changed then.
        IndexError: If a parent's index or a mate's index is out of range.
    """
    energy = _energy(pop, "reproduce")
    if not 0 < share < 1:
        raise ValueError(f"share is the fraction a child gets, between 0 and 1, got {share!r}")
    if not 0 <= spread < np.inf:
        raise ValueError(f"spread must be finite and 0 or more, got {spread!r}")
    how = None if crossover is None else Crossover(crossover)
    check_mutation(mutation, sigma)
    genes = pop.genome if pop.has_field("genome") else None
    if genes is not None and genes.dtype.kind != "f":
        raise ValueError(
            f"reproduce mutates genes in [0, 1]: pop.genome must be float, not {genes.dtype}"
        )
    if mates is not None:
        if how is None:
            raise ValueError("mates are for a crossover: give crossover= too")
        mates = np.asarray(mates)
        if mates.shape != (len(pop),) or (mates.size and mates.dtype.kind not in "iu"):
            raise ValueError(
                f"mates takes one index per agent ({len(pop)},), -1 for none, got {mates!r}"
            )
        if mates.size and (mates.min() < -1 or mates.max() >= len(pop)):
            raise IndexError(f"mate indices must be -1 to {len(pop) - 1}")
    elif how is not None and genes is not None and pop.senses is None:
        raise ValueError(
            "crossover finds mates in pop.senses, which spawn, kill and die clear: call "
            "pop.sense after them, or choose the mates before and pass mates= (see "
            "reproduce)"
        )
    parents = _indices(pop, mask)
    k = len(parents)
    if k == 0:
        return np.arange(len(pop), len(pop))
    given = energy[parents] * share
    energy[parents] -= given
    values = {
        "energy": given,
        "pos": pop.pos[parents] + (rng.normal(0.0, spread, (k, pop.dim)) if spread else 0.0),
        "vel": pop.vel[parents],
    }
    if genes is not None:
        child = genes[parents].copy()
        if how is not None:
            if mates is not None:
                mate = mates[parents].astype(np.intp)
            else:
                mate = np.full(k, -1)
                kinds = pop.kind[parents]
                senses = pop.senses
                assert senses is not None  # checked above
                for kind in np.unique(kinds):
                    found = senses.nearest_of(pop.kinds[kind])[0][parents]
                    mate = np.where(kinds == kind, found, mate)
            paired = mate >= 0
            child[paired] = cross(child[paired], genes[mate[paired]], how, rng)
        values["genome"] = mutate(child, mutation, sigma, rng)
    return pop.spawn(k, kind=pop.kind[parents], **values)


def die(
    pop: Population, mask: ArrayLike, *, leave: Field | None = None, amount: ArrayLike = 1.0
) -> np.ndarray:
    """Kills the agents the mask picks, and leaves their bodies in a field.

    Each body adds ``amount`` to ``leave`` where it died (``Field.deposit``), so the dead
    feed the living: what a body is worth is the sketch's choice, such as its size. The
    agents are removed with ``pop.kill``, which keeps the survivors in order and clears
    ``pop.senses``: a crossover later in the step needs its mates chosen before (see
    ``reproduce``).

    Args:
        pop: The population.
        mask: The agents to kill: a boolean mask of ``len(pop)``, or their indices.
        leave: The field their bodies go into; None to leave nothing.
        amount: What each body adds to ``leave``: one for all, or one per agent of the
            population, (n,), of which the dead ones' are used. Finite, 0 or more;
            checked even with no ``leave``.

    Returns:
        Where they died: a (k, dim) array of the dead agents' positions.

    Raises:
        ValueError: If ``mask`` is neither a boolean mask of ``len(pop)`` nor indices,
            or an amount is negative, not finite, or not one per agent.
        IndexError: If an index is out of range.
    """
    dead = _indices(pop, mask)
    body = _per_agent("amount", amount, len(pop))
    where = pop.pos[dead]
    if leave is not None and len(dead):
        leave.deposit(where, body[dead] if body.ndim else body)
    pop.kill(dead)
    return where
