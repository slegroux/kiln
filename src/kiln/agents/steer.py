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
Senses with a field of view (``pop.sense(radius, fov=...)``) keep only the neighbours
each agent sees. An agent without neighbours gets no force from them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from kiln.agents.senses import current, neighbour_pairs, neighbours

if TYPE_CHECKING:
    from kiln.agents.fields import FlowField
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
    pop: Population, target: ArrayLike, max_speed: ArrayLike, slow_radius: float
) -> np.ndarray:
    """Steers each agent toward a target, slowing down to stop on it.

    Like ``seek``, but within ``slow_radius`` of the target the desired speed falls in
    proportion to the distance, reaching zero at the target.

    Args:
        pop: The population.
        target: One point for all agents, shape (dim,), or one per agent, (n, dim).
        max_speed: The desired speed far from the target, world units per second.
        slow_radius: The distance at which agents start slowing down, world units,
            above 0.

    Returns:
        (n, dim) forces in world units per second squared.

    Raises:
        ValueError: If a ``max_speed`` is negative or ``slow_radius`` is not above 0.
    """
    if not slow_radius > 0:
        raise ValueError(f"slow_radius must be above 0, got {slow_radius!r}")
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


def separate(pop: Population, radius: float) -> np.ndarray:
    """Pushes neighbours apart, harder the closer they are.

    Each neighbour closer than ``radius`` pushes the agent straight away from it by
    ``radius - distance``: a soft contact, zero at ``radius``, ``radius`` units per second
    squared when they touch. The pushes add up. Agents at the same point don't push.

    Args:
        pop: The population.
        radius: The personal space, world units.

    Returns:
        (n, dim) forces in world units per second squared.
    """
    n = len(pop)
    out = np.zeros((n, pop.pos.shape[1]))
    senses = current(pop, radius)
    if senses is not None and senses.fov is not None:
        # Seeing is one way: each agent is pushed only by the neighbours it sees.
        src, dst, d, _ = neighbours(pop, radius)
        scale = (radius - d) / np.where(d > 0, d, np.inf)
        for c in range(out.shape[1]):
            column = np.ascontiguousarray(pop.pos[:, c])
            out[:, c] = np.bincount(src, (column[src] - column[dst]) * scale, n)
        return out
    i, j, d = neighbour_pairs(pop, radius)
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


def follow(pop: Population, flow: FlowField, max_speed: ArrayLike) -> np.ndarray:
    """Steers each agent along a flow field, at full speed.

    The desired velocity points along the flow where the agent is, with length
    ``max_speed``; the force is ``desired - vel``, as in ``seek``. Where the flow is
    zero, the desired velocity is too, so agents there slow down. After Reynolds,
    Steering Behaviors For Autonomous Characters (1999), flow field following.

    Args:
        pop: The population, in 2D.
        flow: The ``FlowField``.
        max_speed: The desired speed, world units per second: one, or (n,).

    Returns:
        (n, 2) forces in world units per second squared.

    Raises:
        ValueError: If a ``max_speed`` is negative or the population is not 2D.
    """
    return _towards(flow.sample(pop.pos), _speed(max_speed)) - pop.vel


def _ahead(offset: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """How long, in seconds, each agent takes to cover ``offset`` at ``speed``; 0 if still."""
    dist = np.sqrt(np.einsum("ij,ij->i", offset, offset))
    return dist / np.where(speed > 0, speed, np.inf)


def pursue(
    pop: Population, target: ArrayLike, target_vel: ArrayLike, max_speed: ArrayLike
) -> np.ndarray:
    """Steers each agent toward where a moving target will be, at full speed.

    Like ``seek``, aimed at the target's predicted position: ``target + target_vel *
    t``, where ``t`` is the time the agent takes to cover the distance at ``max_speed``.
    Far targets are led a lot and near ones hardly at all, so a pursuer cuts a corner
    that a seeker follows round. After Reynolds, Steering Behaviors For Autonomous
    Characters (1999).

    Args:
        pop: The population.
        target: Where the target is: one point for all agents, (dim,), or one per
            agent, (n, dim), such as ``pop.pos[prey]``.
        target_vel: The target's velocity, world units per second, shaped as ``target``.
        max_speed: The desired speed, world units per second: one, or (n,).

    Returns:
        (n, dim) forces in world units per second squared.

    Raises:
        ValueError: If a ``max_speed`` is negative.
    """
    speed = _speed(max_speed)
    target = np.asarray(target, np.float64)
    t = _ahead(target - pop.pos, speed)
    predicted = target + np.asarray(target_vel, np.float64) * t[:, None]
    return _towards(predicted - pop.pos, speed) - pop.vel


def evade(
    pop: Population,
    threat: ArrayLike,
    threat_vel: ArrayLike,
    max_speed: ArrayLike,
    radius: float = np.inf,
) -> np.ndarray:
    """Steers each agent within ``radius`` of a moving threat away from where it will be.

    The opposite of ``pursue``: like ``flee``, from the threat's predicted position,
    ``threat + threat_vel * t``, where ``t`` is the time the agent would take to cover the
    distance at ``max_speed``. Agents at ``radius`` or further from the threat (where it
    is now) get no force. After Reynolds, Steering Behaviors For Autonomous Characters
    (1999).

    Args:
        pop: The population.
        threat: Where the threat is: one point for all agents, (dim,), or one per
            agent, (n, dim).
        threat_vel: The threat's velocity, world units per second, shaped as ``threat``.
        max_speed: The speed to evade at, world units per second: one, or (n,).
        radius: How close the threat must be to be evaded, world units; no limit by
            default.

    Returns:
        (n, dim) forces in world units per second squared.

    Raises:
        ValueError: If a ``max_speed`` is negative.
    """
    speed = _speed(max_speed)
    threat = np.asarray(threat, np.float64)
    offset = threat - pop.pos
    predicted = threat + np.asarray(threat_vel, np.float64) * _ahead(offset, speed)[:, None]
    force = _towards(pop.pos - predicted, speed) - pop.vel
    force[np.einsum("ij,ij->i", offset, offset) >= radius**2] = 0.0
    return force


def follow_path(
    pop: Population,
    path: ArrayLike,
    radius: float,
    max_speed: ArrayLike,
    *,
    closed: bool = False,
    look_ahead: float = 0.25,
) -> np.ndarray:
    """Steers each agent along a path of line segments, keeping within ``radius`` of it.

    Each agent looks where it will be in ``look_ahead`` seconds and finds the nearest
    point of the path to there. While that is within ``radius``, it cruises along the
    path, in the order of its points, at ``max_speed``. Once it would stray further, it
    steers toward a point ``radius`` further along the path from that nearest point.
    Past the end of an open path, agents turn back round its last point. After
    Reynolds, Steering Behaviors For Autonomous Characters (1999), path following.

    It costs one distance per agent and segment, so keep paths to tens of points.

    Args:
        pop: The population.
        path: The path's points in order, (m, dim) with m of 2 or more.
        radius: The path's half width, world units, above 0.
        max_speed: The desired speed, world units per second: one, or (n,).
        closed: Whether the path loops from its last point back to its first.
        look_ahead: How far ahead agents look, in seconds of their current velocity.

    Returns:
        (n, dim) forces in world units per second squared.

    Raises:
        ValueError: If the path has fewer than 2 points or another dimension than the
            population, ``radius`` is not above 0, or a ``max_speed`` is negative.
    """
    path = np.asarray(path, np.float64)
    if path.ndim != 2 or len(path) < 2 or path.shape[1] != pop.pos.shape[1]:
        raise ValueError(f"path must be (m, {pop.pos.shape[1]}) with m >= 2, got {path.shape}")
    if not radius > 0:
        raise ValueError(f"radius must be above 0, got {radius!r}")
    speed = _speed(max_speed)
    start = path if closed else path[:-1]
    seg = (np.roll(path, -1, axis=0) if closed else path[1:]) - start
    length2 = np.einsum("ij,ij->i", seg, seg)
    future = pop.pos + pop.vel * look_ahead

    # The nearest point of every segment to every agent's future position, (n, k).
    rel = [future[:, c, None] - start[None, :, c] for c in range(path.shape[1])]
    along = sum(r * seg[:, c] for c, r in enumerate(rel))
    t = np.clip(along / np.where(length2 > 0, length2, np.inf), 0.0, 1.0)
    d2 = sum((r - t * seg[:, c]) ** 2 for c, r in enumerate(rel))
    best = np.argmin(d2, axis=1)
    rows = np.arange(len(pop))
    nearest = start[best] + t[rows, best][:, None] * seg[best]
    tangent = _towards(seg[best], 1.0)
    straying = d2[rows, best] >= radius**2

    desired = tangent * _per_agent(speed)
    if straying.any():
        aim = nearest + tangent * radius - pop.pos
        desired[straying] = _towards(aim, speed)[straying]
    return desired - pop.vel


def contain(pop: Population, bounds: ArrayLike, margin: float, max_speed: ArrayLike) -> np.ndarray:
    """Turns each agent back from the walls of a box before it reaches them.

    Within ``margin`` of a wall, an agent wants to move away from it at ``max_speed``,
    along that axis, keeping its velocity along the others; elsewhere it gets no force.
    The weight sets how hard the walls turn agents: one heading straight at a wall turns
    round within about ``0.3 * max_speed / weight`` world units, so keep the margin
    above that. After
    Reynolds, Steering Behaviors For Autonomous Characters (1999), containment.

    Args:
        pop: The population.
        bounds: The box, as its lowest and highest corners: ``((0, 0), (width,
            height))``.
        margin: How far from a wall agents start to turn, world units, 0 or more.
        max_speed: The speed to turn back at, world units per second: one, or (n,).

    Returns:
        (n, dim) forces in world units per second squared.

    Raises:
        ValueError: If ``bounds`` is not two corners of the population's dimension, the
            margin is negative, or a ``max_speed`` is negative.
    """
    lo, hi = np.asarray(bounds, np.float64)
    if lo.shape != (pop.pos.shape[1],) or hi.shape != lo.shape:
        raise ValueError(f"bounds must be two corners of {pop.pos.shape[1]} values")
    if not margin >= 0:
        raise ValueError(f"margin must be 0 or more, got {margin!r}")
    speed = _per_agent(_speed(max_speed))
    vel = pop.vel
    desired = np.where(pop.pos < lo + margin, np.maximum(vel, speed), vel)
    desired = np.where(pop.pos > hi - margin, np.minimum(desired, -speed), desired)
    return desired - vel


def avoid(pop: Population, centres: ArrayLike, radii: ArrayLike, look_ahead: float) -> np.ndarray:
    """Steers each agent round the round obstacles ahead of it.

    Each agent looks along its velocity as far as it will go in ``look_ahead`` seconds.
    If that line runs into obstacles, it turns, at its current speed, to graze the
    nearest of them on the side it is already heading for: along the tangent from the
    agent to the obstacle's edge. Head on, it picks a side. An agent inside an obstacle
    heads straight out. Agents standing still get no force. After Reynolds, Steering
    Behaviors For Autonomous Characters (1999), obstacle avoidance.

    Agents graze the edge, and may cut a hair inside it while they turn: add their own
    size to the radii to keep them clear. Give avoiding priority over other forces
    (``np.where(dodge.any(axis=1, keepdims=True), dodge, others)``) rather than adding
    them up, or the others pull agents into the obstacles.

    It costs one test per agent and obstacle.

    Args:
        pop: The population, in 2 or more dimensions.
        centres: The obstacles' centres, (k, dim).
        radii: Their radii, world units: one for all, or (k,).
        look_ahead: How far ahead agents look, in seconds of their current velocity.

    Returns:
        (n, dim) forces in world units per second squared.

    Raises:
        ValueError: If ``centres`` is not (k, dim) or a radius is negative.
    """
    dim = pop.pos.shape[1]
    centres = np.asarray(centres, np.float64)
    if centres.ndim != 2 or centres.shape[1] != dim:
        raise ValueError(f"centres must be (k, {dim}), got shape {centres.shape}")
    radii = np.broadcast_to(np.asarray(radii, np.float64), (len(centres),))
    if (radii < 0).any():
        raise ValueError("radii must be 0 or more")
    n = len(pop)
    force = np.zeros((n, dim))
    if n == 0 or len(centres) == 0:
        return force
    vel = pop.vel
    speed = np.sqrt(np.einsum("ij,ij->i", vel, vel))
    heading = vel / np.where(speed > 0, speed, np.inf)[:, None]

    # Every agent against every obstacle, (n, k): which ones its look-ahead runs into.
    rel = [centres[None, :, c] - pop.pos[:, c, None] for c in range(dim)]
    along = sum(r * heading[:, c, None] for c, r in enumerate(rel))
    d2 = sum(r**2 for r in rel)
    r2 = radii**2
    side2 = d2 - along**2
    reach = (speed * look_ahead)[:, None]
    ahead = (side2 < r2) & (along > 0) & (along - np.sqrt(np.maximum(r2 - side2, 0)) < reach)
    hit = (ahead | (d2 < r2)) & (speed > 0)[:, None]
    gap = np.where(hit, np.sqrt(d2) - radii, np.inf)
    who = np.flatnonzero(hit.any(axis=1))
    if len(who) == 0:
        return force
    which = np.argmin(gap[who], axis=1)

    to = centres[which] - pop.pos[who]
    dist = np.sqrt(np.einsum("ij,ij->i", to, to))
    u = to / np.where(dist > 0, dist, np.inf)[:, None]
    h = heading[who]
    # The side the agent is already heading for: its heading, less the part toward the
    # obstacle. Head on, any direction square to the obstacle's.
    side = h - np.einsum("ij,ij->i", h, u)[:, None] * u
    head_on = np.einsum("ij,ij->i", side, side) < 1e-18
    if head_on.any():
        axis = np.eye(dim)[np.argmin(np.abs(u[head_on]), axis=1)]
        side[head_on] = axis - np.einsum("ij,ij->i", axis, u[head_on])[:, None] * u[head_on]
    side = _towards(side, 1.0)
    inside = dist <= radii[which]
    angle = np.arcsin(np.minimum(radii[which] / np.where(inside, 1.0, dist), 1.0))
    direction = np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * side
    direction[inside] = -u[inside]
    force[who] = direction * speed[who, None] - vel[who]
    return force
