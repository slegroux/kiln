"""Steering behaviours after Craig Reynolds: each returns a force for every agent at once.

Every function takes the population and returns an (n, dim) array of forces, which a
step adds up, weighs and applies to the velocities::

    for dt in kiln.fixed_steps(60):
        pop.sense(40)
        force = 1.5 * agents.separate(pop, 16) + agents.align(pop, 40) + agents.cohere(pop, 40)
        pop.vel += force * dt
        pop.step(dt, max_speed=120)

A force is an acceleration, in world units per second squared, built with a response time
of one second: ``seek`` asks for the velocity change that reaches the agent's desired
velocity in about a second, and ``cohere`` pulls like a spring that closes a gap of 1
world unit at 1 unit per second squared. Weights scale them: a weight of 4 turns about
four times as fast.

``separate``, ``align`` and ``cohere`` use the neighbours from the last
``pop.sense(radius)`` when it was made at that radius or a larger one since the last
spawn or kill, so a step that senses first searches for neighbours once; otherwise they
search at the current positions. Sensed pairs are measured again where the agents are
now if they moved since ``sense``: a pair that drifted out of the radius gives no force.
An agent without neighbours gets no force from them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from kiln.agents.senses import neighbour_pairs, neighbours

if TYPE_CHECKING:
    from kiln.agents.population import Population


def _per_agent(value: ArrayLike) -> np.ndarray:
    """A scalar, or an (n,) array as an (n, 1) column, ready to scale (n, dim) rows."""
    value = np.asarray(value, np.float64)
    return value[:, None] if value.ndim == 1 else value


def _speed(max_speed: ArrayLike) -> np.ndarray:
    speed = np.asarray(max_speed, np.float64)
    if (speed < 0).any():
        raise ValueError(f"max_speed must be 0 or more, got {max_speed!r}")
    return speed


def _positive(value: ArrayLike, what: str) -> np.ndarray:
    """``value`` as floats, a scalar or an (n,) array, every entry above 0 or ValueError."""
    out = np.asarray(value, np.float64)
    if out.ndim > 1 or not (out > 0).all():  # also rejects nan
        raise ValueError(f"{what} must be above 0, got {value!r}")
    return out


def _towards(offset: np.ndarray, speed: ArrayLike) -> np.ndarray:
    """Velocities of length ``speed`` along each row of ``offset``; zero where it is."""
    length = np.sqrt(np.einsum("ij,ij->i", offset, offset))[:, None]
    return offset * (_per_agent(speed) / np.where(length > 0, length, np.inf))


def seek(pop: Population, target: ArrayLike, max_speed: ArrayLike) -> np.ndarray:
    """Steers each agent toward a target at full speed.

    The force is ``desired - vel``, where the desired velocity points at the target with
    length ``max_speed``. Agents overshoot and turn back; ``arrive`` slows down instead.

    Args:
        pop: The population.
        target: One point for all agents, shape (dim,), or one per agent, (n, dim).
        max_speed: The desired speed, world units per second: one, or (n,).

    Returns:
        (n, dim) forces in world units per second squared.

    Raises:
        ValueError: If a ``max_speed`` is negative.
    """
    return _towards(np.asarray(target, np.float64) - pop.pos, _speed(max_speed)) - pop.vel


def arrive(
    pop: Population, target: ArrayLike, max_speed: ArrayLike, slow_radius: ArrayLike
) -> np.ndarray:
    """Steers each agent toward a target, slowing down to stop on it.

    Like ``seek``, but within ``slow_radius`` of the target the desired speed falls in
    proportion to the distance, reaching zero at the target.

    Args:
        pop: The population.
        target: One point for all agents, shape (dim,), or one per agent, (n, dim).
        max_speed: The desired speed far from the target, world units per second.
        slow_radius: The distance at which agents start slowing down, world units, above
            0: one, or (n,).

    Returns:
        (n, dim) forces in world units per second squared.

    Raises:
        ValueError: If a ``max_speed`` is negative, a ``slow_radius`` is not above 0, or
            ``slow_radius`` is an array whose length is not ``len(pop)``.
    """
    slow_radius = _positive(slow_radius, "slow_radius")
    if slow_radius.ndim == 1 and slow_radius.shape[0] not in (1, len(pop)):
        raise ValueError(
            f"slow_radius must be one value or one per agent, shape (n,) = ({len(pop)},), "
            f"got shape {slow_radius.shape}"
        )
    offset = np.asarray(target, np.float64) - pop.pos
    dist = np.sqrt(np.einsum("ij,ij->i", offset, offset))
    speed = _speed(max_speed) * np.minimum(dist / slow_radius, 1.0)
    return _towards(offset, speed) - pop.vel


def flee(
    pop: Population, threat: ArrayLike, max_speed: ArrayLike, radius: float = np.inf
) -> np.ndarray:
    """Steers each agent within ``radius`` of a threat straight away from it at full speed.

    The opposite of ``seek``. Agents at ``radius`` or further get no force.

    Args:
        pop: The population.
        threat: One point for all agents, shape (dim,), or one per agent, (n, dim).
        max_speed: The speed to flee at, world units per second: one, or (n,).
        radius: How close the threat must be to be fled, world units; no limit by default.

    Returns:
        (n, dim) forces in world units per second squared.

    Raises:
        ValueError: If a ``max_speed`` is negative.
    """
    offset = pop.pos - np.asarray(threat, np.float64)
    force = _towards(offset, _speed(max_speed)) - pop.vel
    force[np.einsum("ij,ij->i", offset, offset) >= radius**2] = 0.0
    return force


def wander(pop: Population, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Turns each agent a little at random, so it meanders.

    The force pushes sideways to the agent's velocity (a still agent, in any direction),
    by a random amount drawn afresh from ``rng`` at every call, so headings drift in a
    random walk while speeds stay as they are. The same ``rng`` state gives the same
    forces.

    Args:
        pop: The population.
        strength: The size of the push, world units per second squared (the standard
            deviation along each axis).
        rng: The random generator, such as ``np.random.default_rng(seed)``.

    Returns:
        (n, dim) forces in world units per second squared.
    """
    push = rng.standard_normal(pop.vel.shape)
    speed = np.sqrt(np.einsum("ij,ij->i", pop.vel, pop.vel))[:, None]
    heading = pop.vel / np.where(speed > 0, speed, np.inf)
    push -= np.einsum("ij,ij->i", push, heading)[:, None] * heading
    return push * strength


def separate(pop: Population, radius: float, mask: ArrayLike | None = None) -> np.ndarray:
    """Pushes neighbours apart, harder the closer they are.

    Each neighbour closer than ``radius`` pushes the agent straight away from it by
    ``radius - distance``: a soft contact, zero at ``radius``, ``radius`` units per second
    squared when they touch. The pushes add up. Agents at the same point don't push.

    With a ``mask``, only the agents it selects take part: a pair pushes only when both
    of its agents are in the mask, and an agent outside the mask gets no force and gives
    none. The result is the force the masked agents would get if they were a population
    of their own. For an agent in the mask it equals the full ``separate`` minus the
    pushes from neighbours outside the mask; for an agent outside it is zero.

    Args:
        pop: The population.
        radius: The personal space, world units.
        mask: Which agents take part: a boolean array of ``len(pop)``. All of them by
            default. The neighbour search still covers the whole population, so the cost
            follows ``len(pop)``, not the number of agents in the mask.

    Returns:
        (n, dim) forces in world units per second squared.

    Raises:
        ValueError: If ``mask`` is not a boolean array of ``len(pop)``.
    """
    n = len(pop)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != (n,):
            raise ValueError(
                f"mask must be a boolean array of {n} agents, "
                f"got {mask.dtype} of shape {mask.shape}"
            )
    i, j, d = neighbour_pairs(pop, radius)
    if mask is not None:
        both = mask[i] & mask[j]
        i, j, d = i[both], j[both], d[both]
    out = np.zeros((n, pop.pos.shape[1]))
    scale = (radius - d) / np.where(d > 0, d, np.inf)
    for c in range(out.shape[1]):
        column = np.ascontiguousarray(pop.pos[:, c])  # gathers from a contiguous copy run faster
        push = (column[i] - column[j]) * scale
        out[:, c] = np.bincount(i, push, n) - np.bincount(j, push, n)
    return out


def _neighbour_mean(pop: Population, values: np.ndarray, radius: float):
    """The mean of ``values`` over each agent's neighbours, and who has any."""
    src, dst, _, count = neighbours(pop, radius)
    n = len(pop)
    mean = np.empty((n, values.shape[1]))
    for c in range(values.shape[1]):
        column = np.ascontiguousarray(values[:, c])  # gathers from a contiguous copy run faster
        mean[:, c] = np.bincount(src, column[dst], n)
    mean /= np.maximum(count, 1)[:, None]  # sums of zero stay zero
    return mean, count > 0


def align(pop: Population, radius: float) -> np.ndarray:
    """Steers each agent toward the mean velocity of its neighbours.

    The force is ``mean_vel - vel`` over the neighbours closer than ``radius``.

    Args:
        pop: The population.
        radius: How far an agent sees its neighbours, world units.

    Returns:
        (n, dim) forces in world units per second squared.
    """
    mean, has = _neighbour_mean(pop, pop.vel, radius)
    return np.where(has[:, None], mean - pop.vel, 0.0)


def cohere(pop: Population, radius: float) -> np.ndarray:
    """Pulls each agent toward the centre of its neighbours.

    The force is ``centre - pos`` over the neighbours closer than ``radius``: a spring of
    one per second squared.

    Args:
        pop: The population.
        radius: How far an agent sees its neighbours, world units.

    Returns:
        (n, dim) forces in world units per second squared.
    """
    mean, has = _neighbour_mean(pop, pop.pos, radius)
    return np.where(has[:, None], mean - pop.pos, 0.0)
