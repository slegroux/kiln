"""Steering behaviours after Craig Reynolds: each returns a force for every agent at once.

Every function takes the population and returns an (n, dim) array of forces, which a
step adds up, weighs and applies to the velocities::

    for dt in kiln.clock.fixed_steps(60):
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

Inside an ``Agent``'s ``step``, the same functions called with ``self`` first give that one
agent's force, compiled, as a tuple ``(fx, fy)``: ``fx, fy = agents.seek(self, target,
max_speed)``.

``drift`` is the one that gives a velocity, not a force: the flow where each agent is, which
carries it along.
"""

from __future__ import annotations

import math
from typing import cast

import numpy as np
from numpy.typing import ArrayLike

from kiln.agents._range import check_dt
from kiln.agents._vec import _headings, _norms
from kiln.agents.fields import Field, FieldEdge, FlowField
from kiln.agents.population import Population
from kiln.agents.senses import current, neighbour_pairs, neighbours


def _column(value: ArrayLike) -> np.ndarray:
    """A scalar, or an (n,) array as an (n, 1) column, ready to scale (n, dim) rows."""
    value = np.asarray(value, np.float64)
    return value[:, None] if value.ndim == 1 else value


def _speed(max_speed: ArrayLike) -> np.ndarray:
    speed = np.asarray(max_speed, np.float64)
    if not (speed >= 0).all():  # also rejects NaN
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
    length = _norms(offset)[:, None]
    return offset * (_column(speed) / np.where(length > 0, length, np.inf))


def seek(pop: Population, target: ArrayLike, max_speed: ArrayLike) -> np.ndarray:
    """Steers each agent toward a target at full speed.

    The force is ``desired - vel``, where the desired velocity points at the target with
    length ``max_speed``. Agents overshoot and turn back; ``arrive`` slows down instead.

    Inside an ``Agent``'s ``step``, ``agents.seek(self, target, max_speed)`` gives this
    agent's force, as a tuple ``(fx, fy)``.

    Args:
        pop: The population.
        target: One point for all agents, shape (dim,), or one per agent, (n, dim).
        max_speed: The desired speed, world units per second: one, or (n,); 0 or more, never NaN.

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

    Inside an ``Agent``'s ``step``, ``agents.arrive(self, target, max_speed,
    slow_radius)`` gives this agent's force, as a tuple ``(fx, fy)``.

    Args:
        pop: The population.
        target: One point for all agents, shape (dim,), or one per agent, (n, dim).
        max_speed: The desired speed far from the target, world units per second: one, or (n,);
            0 or more, never NaN.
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
    dist = _norms(offset)
    speed = _speed(max_speed) * np.minimum(dist / slow_radius, 1.0)
    return _towards(offset, speed) - pop.vel


def flee(
    pop: Population, threat: ArrayLike, max_speed: ArrayLike, radius: float = np.inf
) -> np.ndarray:
    """Steers each agent within ``radius`` of a threat straight away from it at full speed.

    The opposite of ``seek``. Agents at ``radius`` or further get no force.

    Inside an ``Agent``'s ``step``, ``agents.flee(self, threat, max_speed)`` gives this
    agent's force, as a tuple ``(fx, fy)``.

    Args:
        pop: The population.
        threat: One point for all agents, shape (dim,), or one per agent, (n, dim).
        max_speed: The speed to flee at, world units per second: one, or (n,); 0 or more, never NaN.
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


# The step rate wander's strength is set at: a dt given scales the push from here.
_WANDER_DT = 1 / 60


def wander(
    pop: Population, strength: float, rng: np.random.Generator, *, dt: float = _WANDER_DT
) -> np.ndarray:
    """Turns each agent a little at random, so it meanders.

    The force pushes sideways to the agent's velocity (a still agent, in any direction),
    by a random amount drawn afresh from ``rng`` at every call, so headings drift in a
    random walk while speeds stay as they are. The same ``rng`` state gives the same
    forces.

    Give the step's ``dt`` when stepping at another rate than 60 Hz: the push is then
    scaled by ``sqrt((1/60) / dt)``, so headings spread as fast per second at any rate
    (without it, a push drawn every step spreads them twice as fast at 30 Hz as at 60).
    At 60 Hz, and by default, the push is ``strength`` as it is.

    Inside an ``Agent``'s ``step``, ``agents.wander(self, strength)`` gives this agent's
    force, as a tuple ``(fx, fy)``, drawn from the agent's own random numbers, from the
    ``rng`` passed to ``run`` (``Moth.run(pop, ..., rng=rng)``): it takes no ``rng`` itself.

    Args:
        pop: The population.
        strength: The size of the push, world units per second squared (the standard
            deviation along each axis).
        rng: The random generator, such as ``np.random.default_rng(seed)``.
        dt: The step length the force is applied over, seconds (1/60 by default); 0 or
            more, and finite. At 0 the force is 0.

    Returns:
        (n, dim) forces in world units per second squared.

    Raises:
        ValueError: If ``dt`` is negative or not finite.
    """
    check_dt(dt)
    push = rng.standard_normal(pop.vel.shape)
    _, heading = _headings(pop.vel)
    push -= np.einsum("ij,ij->i", push, heading)[:, None] * heading
    return push * (strength * _wander_scale(dt))


def _wander_scale(dt: float) -> float:
    """How much a push drawn every ``dt`` seconds is scaled, for the same spread per second."""
    return math.sqrt(_WANDER_DT / dt) if dt > 0 else 0.0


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

    Inside an ``Agent``'s ``step``, ``agents.separate(self, radius)`` gives this agent's
    force, as a tuple ``(fx, fy)``, from the neighbours of the last ``pop.sense``, at a
    radius up to that sense's.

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
    out = np.zeros((n, pop.pos.shape[1]))
    senses = current(pop, radius)
    if senses is not None and senses._heading is not None:
        # Seeing is one way: each agent is pushed only by the neighbours it sees.
        src, dst, d, _ = neighbours(pop, radius)
        if mask is not None:
            both = mask[src] & mask[dst]
            src, dst, d = src[both], dst[both], d[both]
        scale = (radius - d) / np.where(d > 0, d, np.inf)
        for c in range(out.shape[1]):
            column = np.ascontiguousarray(pop.pos[:, c])
            out[:, c] = np.bincount(src, (column[src] - column[dst]) * scale, n)
        return out
    i, j, d = neighbour_pairs(pop, radius)
    if mask is not None:
        both = mask[i] & mask[j]
        i, j, d = i[both], j[both], d[both]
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

    Inside an ``Agent``'s ``step``, ``agents.align(self, radius)`` gives this agent's
    force, as a tuple ``(fx, fy)``, from the neighbours of the last ``pop.sense``, at a
    radius up to that sense's.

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

    Inside an ``Agent``'s ``step``, ``agents.cohere(self, radius)`` gives this agent's
    force, as a tuple ``(fx, fy)``, from the neighbours of the last ``pop.sense``, at a
    radius up to that sense's.

    Args:
        pop: The population.
        radius: How far an agent sees its neighbours, world units.

    Returns:
        (n, dim) forces in world units per second squared.
    """
    mean, has = _neighbour_mean(pop, pop.pos, radius)
    return np.where(has[:, None], mean - pop.pos, 0.0)


def follow(pop: Population, flow: FlowField, max_speed: ArrayLike) -> np.ndarray:
    """Steers each agent along a flow field, as fast as the flow is strong.

    The desired velocity points along the flow where the agent is; the force is
    ``desired - vel``, as in ``seek``. A flow of length 1 or more asks for
    ``max_speed``, and a weaker one for that fraction of it: where the flow is 0.5 long,
    agents go at half speed, and where it is zero, they slow down to a stop. After
    Reynolds, Steering Behaviors For Autonomous Characters (1999), flow field following.

    Inside an ``Agent``'s ``step``, ``agents.follow(self, flow, max_speed)`` gives this
    agent's force, as a tuple ``(fx, fy)``, with the ``FlowField`` passed to ``run``.

    Args:
        pop: The population, in 2D.
        flow: The ``FlowField``.
        max_speed: The desired speed, world units per second: one, or (n,); 0 or more, never NaN.

    Returns:
        (n, 2) forces in world units per second squared.

    Raises:
        ValueError: If a ``max_speed`` is negative or the population is not 2D.
    """
    speed = _column(_speed(max_speed))
    along = flow.sample(pop.pos)
    length = _norms(along)[:, None]
    return along * (speed / np.maximum(length, 1.0)) - pop.vel


def drift(pop: Population, flow: FlowField) -> np.ndarray:
    """The flow where each agent is: the velocity it drifts at, carried by water or wind.

    Not a force, unlike the other steering functions: add it to where the agent moves,
    so it swims or flies as it likes and is carried along as well::

        pop.step(dt, max_speed=80.0)  # its own velocity
        pop.pos += agents.drift(pop, water) * dt  # and the water's

    It is ``flow.sample(pop.pos)``: the flow's ``vectors`` plus its wakes. Inside an
    ``Agent``'s ``step``, ``dx, dy = agents.drift(self, flow)`` gives this agent's, as a
    tuple, with the ``FlowField`` passed to ``run``.

    Args:
        pop: The population, in 2D.
        flow: The ``FlowField``.

    Returns:
        (n, 2) velocities in world units per second.

    Raises:
        ValueError: If the population is not 2D, or a position is not finite.
    """
    return flow.sample(pop.pos)


def sniff(
    pop: Population,
    field: Field,
    angle: float,
    reach: float,
    turn: float,
    rng: np.random.Generator,
    channel: int = 0,
) -> np.ndarray:
    """Turns each agent toward the strongest of three samples of a field ahead of it.

    Each agent samples ``field`` at three points ``reach`` away from it: straight ahead
    along its velocity, and ``angle`` to its left and to its right. Then, after Jones,
    "Characteristics of pattern formation and evolution in approximations of Physarum
    transport networks", Artificial Life 16(2), 2010:

    - the centre is the strongest: it keeps its heading;
    - the centre is the weakest (both sides are stronger): it turns ``turn`` to the left or
      to the right, by a coin of its own;
    - one side is stronger than the other: it turns ``turn`` toward that side;
    - otherwise, such as on a flat field, it keeps its heading.

    Two samples are equal when they differ by no more than rounding (one part in a billion
    of their sum), so a flat field turns no one, though bilinear reads of it differ in the
    last digits.

    Agents that deposit on the field they sniff and move at a fixed speed grow the
    branching networks of the slime mould *Physarum polycephalum*::

        pop.vel[:] = agents.sniff(pop, trail, angle=0.35, reach=9.0, turn=0.35, rng=rng)
        pop.step(dt, max_speed=speed)
        pop.pos %= extent
        trail.deposit(pop.pos, 5.0 * dt)
        trail.step(dt)

    Speed is kept: the result is each velocity rotated, so an agent that stands still
    stays still. Angles are in radians, and in Kiln's axes (x right, y down) a positive
    turn is clockwise on the screen: to the right of the heading. The samples are bilinear
    between cell centres, like ``Field.sample``, wrapped or clamped at the edges by the
    field's ``FieldEdge``. One compiled pass over all cores; the first call compiles it
    (or loads it from numba's cache). The coins are drawn from each agent's id and a key
    taken from ``rng``, so the same seed gives the same run on any number of cores.

    Deliberately not as in Jones: many agents may share a cell, an agent deposits whether
    or not it moved (that is the sketch's ``deposit``), and the trail spreads by
    ``Field.step``'s 5-point diffusion, not by a 3 x 3 mean.

    Inside an ``Agent``'s ``step``, ``vx, vy = agents.sniff(self, trail, angle, reach,
    turn)`` gives this agent's new velocity, as a tuple, with the ``Field`` passed to
    ``run``. Its coin is the agent's own next random number, drawn as ``self.random()``
    draws it, only when the centre is the weakest: on such a tie it may turn the other way
    from the array form's, whose coin is drawn from the call's key, though the same seed
    gives the same turns on one core or all of them. Elsewhere the two agree.

    Args:
        pop: The population, in 2D.
        field: The ``Field`` to sniff.
        angle: How far to either side of the heading the side samples lie, radians, 0 or more.
        reach: How far ahead of the agent the three samples lie, world units, above 0.
        turn: How far an agent turns, radians, 0 or more. With 0, nothing turns.
        rng: The sketch's random generator, such as ``np.random.default_rng(seed)``. One
            number is taken from it for each call.
        channel: Which channel of the field to sniff, from 0.

    Returns:
        (n, 2) velocities in world units per second, the same lengths as ``pop.vel``.

    Raises:
        ValueError: If the population is not 2D, a position is not finite, ``angle``,
            ``reach`` or ``turn`` is not finite or is out of its range, or ``channel`` is
            not a channel of ``field``.
    """
    if pop.pos.shape[1] != 2:
        raise ValueError(f"sniff needs a 2D population, got {pop.pos.shape[1]} dimensions")
    if not np.isfinite(pop.pos).all():
        raise ValueError("positions must be finite to sniff")
    if not (np.isfinite(angle) and angle >= 0):
        raise ValueError(f"angle must be finite and 0 or more, got {angle!r}")
    if not (np.isfinite(reach) and reach > 0):
        raise ValueError(f"reach must be finite and above 0, got {reach!r}")
    if not (np.isfinite(turn) and turn >= 0):
        raise ValueError(f"turn must be finite and 0 or more, got {turn!r}")
    if isinstance(channel, bool) or int(channel) != channel or not 0 <= channel < field.channels:
        raise ValueError(
            f"channel must be a whole number from 0 to {field.channels - 1}, got {channel!r}"
        )
    key = rng.integers(2**64, dtype=np.uint64)  # one number a call, as Agent.run takes its key
    if len(pop) == 0:
        return np.zeros((0, 2))
    from kiln.agents import _sniff  # numba loads here, not when kiln.agents does
    from kiln.agents._cores import _ALL_CORES

    with _ALL_CORES:
        return _sniff.sniff(
            pop.pos,
            pop.vel,
            pop.id,
            key,
            field.values.reshape(*field.shape, -1),
            int(channel),
            np.asarray(field.cell),
            field.edge is FieldEdge.WRAP,
            float(angle),
            float(reach),
            float(turn),
        )


def primordial(pop: Population, radius: float, alpha: float, beta: float) -> np.ndarray:
    """Turns each agent by a fixed angle plus a share for every neighbour, away from the crowd.

    Each agent counts the neighbours it has within ``radius``, ``N``, and how many of them
    lie to the right of its heading and how many to the left. It turns by ``alpha``, and by
    ``beta`` more for each neighbour, in the direction of the side that holds fewer of them:
    away from the more crowded side. In Kiln's axes (x right, y down), where a positive turn
    is clockwise on the screen, to the right of the heading as in ``sniff``, an agent turns
    by::

        alpha + beta * N * sign(L - R)

    with ``L`` its neighbours on the left of its heading and ``R`` those on the right: one
    neighbour on the right turns it by ``alpha - beta``, one on the left by ``alpha + beta``,
    and none by ``alpha`` alone. A neighbour exactly ahead, behind or on the same point lies
    on neither side: it counts in ``N`` and in neither ``L`` nor ``R``.

    This is the motion law of Schmickl, Stefanec and Crailsheim, "How a life-like system
    emerges from a simple particle motion law", Scientific Reports 6:37969, 2016, their
    Eq. 1 read in their axes (y up, the heading a counter-clockwise angle). Read literally,
    their wording that "a positive change of the heading is a turn to the right" mirrors
    the sign, and the particles then do not gather. With ``alpha`` of 180 degrees, ``beta``
    of 17 degrees, speed 0.67 per step, a radius of 5 and about 0.08 agents per unit area,
    a random soup gathers into colonies, round, oblong or merged, that grow and merge (the
    paper's ring-shaped cells that split are not reproduced yet)::

        pop.vel[:] = agents.primordial(pop, 5.0, np.pi, np.radians(17))
        pop.pos += pop.vel
        pop.pos %= world_size

    Speed is kept: the result is each velocity rotated, so an agent that stands still stays
    still. Angles are in radians. The neighbours are those of the last ``pop.sense`` when it
    was made at this radius or a larger one, measured again where the agents are now, with
    the sense's ``fov`` limiting who counts; otherwise they are searched afresh, as for
    ``separate``. They are found in plain space, so in the snippet above an agent near an
    edge does not see the neighbours across it: for a wrapped world, sense a tiling of it,
    as ``examples/43_primordial.py`` does. One vectorised pass over the neighbour pairs.
    Unlike the paper, which moves the particles one at a time in a random order, all agents
    turn at once, and the particles still gather.

    Inside an ``Agent``'s ``step``, ``vx, vy = agents.primordial(self, radius, alpha,
    beta)`` gives this agent's new velocity, as a tuple, for a radius up to the last
    ``pop.sense``'s, from the neighbours where they were when ``run`` began, as
    ``separate`` reads them.

    Args:
        pop: The population, in 2D.
        radius: How far a neighbour may be, world units, above 0.
        alpha: The turn every agent makes each step, radians.
        beta: The turn for each neighbour, radians.

    Returns:
        (n, 2) velocities in the population's units, the same lengths as ``pop.vel``.

    Raises:
        ValueError: If the population is not 2D, ``radius`` is not finite and above 0, or
            ``alpha`` or ``beta`` is not finite.
    """
    if pop.pos.shape[1] != 2:
        raise ValueError(f"primordial needs a 2D population, got {pop.pos.shape[1]} dimensions")
    if not (np.isfinite(radius) and radius > 0):
        raise ValueError(f"radius must be finite and above 0, got {radius!r}")
    if not (np.isfinite(alpha) and np.isfinite(beta)):
        raise ValueError(f"alpha and beta must be finite, got {alpha!r} and {beta!r}")
    if len(pop) == 0:
        return np.zeros((0, 2))
    src, dst, _, count = neighbours(pop, radius)
    n = len(pop)
    heading = pop.vel[src]
    # Which side of its heading each neighbour lies: the sign of heading x offset. With y
    # down, a positive cross is clockwise on the screen, to the right.
    side = heading[:, 0] * (pop.pos[dst, 1] - pop.pos[src, 1]) - heading[:, 1] * (
        pop.pos[dst, 0] - pop.pos[src, 0]
    )
    right = np.bincount(src, side > 0, n)
    left = np.bincount(src, side < 0, n)
    angle = alpha + beta * count * np.sign(left - right)
    cos, sin = np.cos(angle), np.sin(angle)
    return np.column_stack(
        [pop.vel[:, 0] * cos - pop.vel[:, 1] * sin, pop.vel[:, 0] * sin + pop.vel[:, 1] * cos]
    )


def _cells(cell: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The column and row of the cell each of ``pos`` lies in."""
    i = np.floor(pos[:, 0] / cell[0]).astype(np.intp)
    j = np.floor(pos[:, 1] / cell[1]).astype(np.intp)
    return i, j


def _solid_at(solid: np.ndarray, wrap: bool, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Which cells ``(i, j)`` are solid; with ``wrap`` False, the outside is wall."""
    nx, ny = solid.shape
    if wrap:
        return solid[i % nx, j % ny]
    outside = (i < 0) | (i >= nx) | (j < 0) | (j >= ny)
    return outside | solid[np.clip(i, 0, nx - 1), np.clip(j, 0, ny - 1)]


def _in_wall(solid: np.ndarray, cell: np.ndarray, wrap: bool, pos: np.ndarray) -> np.ndarray:
    """Which of ``pos`` lie in a solid cell; with ``wrap`` False, the outside is wall."""
    return _solid_at(solid, wrap, *_cells(cell, pos))


def blocked(
    pop: Population, walls: Field, dt: float, below: float = 0.5, channel: int = 0
) -> np.ndarray:
    """Keeps each agent out of the cells of a field that are walls, sliding it along them.

    ``walls`` is a field of permeability: 1 where the ground is open and 0 where it is
    solid. A cell is a wall where its value is under ``below``. Each agent looks at the
    cell it would reach in ``dt`` seconds, ``pos + vel * dt``:

    - in an open cell, its velocity is unchanged, unless the step crosses a corner of
      two wall cells that touch only at a point, which counts as a corner below;
    - in a wall, it tries the move without its x component, then the move without its y
      component, and keeps the one that lands in an open cell, the one that leaves it more
      speed if both do (without y on a tie): it slides along the wall;
    - if neither does, as in a corner, its velocity is zero, and so it has no heading:
      give it one if it should move off.

    The result is the velocity to move with. Cap the speed first and move with the same
    ``dt``, since a step that is longer or shorter than the one looked at can end
    elsewhere. ``pop.step(0.0, max_speed=speed)`` caps the velocities and moves nothing::

        pop.step(0.0, max_speed=speed)
        pop.vel[:] = agents.blocked(pop, walls, dt)
        pop.pos += pop.vel * dt

    Walls are the cells themselves, not their bilinear blend: a cell is solid or open, so
    a wall has crisp edges, however the field is drawn. The cell of a position is the one
    it lies in, wrapped or, when ``walls.edge`` is ``FieldEdge.CLOSED``, with the whole
    outside of the world counting as wall. An agent that is already in a wall, because it
    was placed there or the wall grew over it, keeps its velocity, so it can walk out.

    The agent moves ``|vel| * dt`` in a step. At any speed, no agent that starts a step
    outside a wall ends it inside one; but a step longer than a cell can pass over a thin
    wall, since only where it ends is looked at.

    Inside an ``Agent``'s ``step``, ``vx, vy = agents.blocked(self, walls, dt)`` gives this
    agent's velocity, as a tuple, with the ``Field`` passed to ``run``: cap the speed and
    move with it in the same step.

    Args:
        pop: The population, in 2D.
        walls: The ``Field`` of permeability.
        dt: The time of the step the velocities are for, seconds, finite and 0 or more.
        below: A cell with less than this is a wall, above 0 and finite.
        channel: Which channel of the field holds the permeability, from 0.

    Returns:
        (n, 2) velocities in world units per second, one per agent.

    Raises:
        ValueError: If the population is not 2D, a position is not finite, ``dt`` is
            negative or not finite, ``below`` is not finite and above 0, or ``channel``
            is not a channel of ``walls``.
    """
    if pop.pos.shape[1] != 2:
        raise ValueError(f"blocked needs a 2D population, got {pop.pos.shape[1]} dimensions")
    if not np.isfinite(pop.pos).all():
        raise ValueError("positions must be finite to find their cells")
    check_dt(dt)
    if not (np.isfinite(below) and below > 0):
        raise ValueError(f"below must be finite and above 0, got {below!r}")
    if isinstance(channel, bool) or int(channel) != channel or not 0 <= channel < walls.channels:
        raise ValueError(
            f"channel must be a whole number from 0 to {walls.channels - 1}, got {channel!r}"
        )
    out = pop.vel.copy()
    if len(pop) == 0:
        return out
    solid = walls.values.reshape(*walls.shape, -1)[..., channel] < below
    cell, wrap = np.asarray(walls.cell), walls.edge is FieldEdge.WRAP
    pos, vel = pop.pos, pop.vel
    # Only the agents about to enter a wall from open ground need the slide.
    i0, j0 = _cells(cell, pos)
    i1, j1 = _cells(cell, pos + vel * dt)
    start, end = _solid_at(solid, wrap, i0, j0), _solid_at(solid, wrap, i1, j1)
    hit = end & ~start
    # An open diagonal cell between two walls that meet at a corner is no way through.
    diagonal = np.flatnonzero((i1 != i0) & (j1 != j0) & ~start & ~end)
    pinched = _solid_at(solid, wrap, i1[diagonal], j0[diagonal]) & _solid_at(
        solid, wrap, i0[diagonal], j1[diagonal]
    )
    hit[diagonal[pinched]] = True
    stuck = np.flatnonzero(hit)
    if len(stuck) == 0:
        return out
    p, v = pos[stuck], vel[stuck]
    keep_y = ~_in_wall(solid, cell, wrap, p + np.column_stack([np.zeros(len(v)), v[:, 1]]) * dt)
    keep_x = ~_in_wall(solid, cell, wrap, p + np.column_stack([v[:, 0], np.zeros(len(v))]) * dt)
    # Keeping x drops y; on a tie it wins.
    take_x = keep_x & (~keep_y | (np.abs(v[:, 0]) >= np.abs(v[:, 1])))
    take_y = keep_y & ~take_x
    out[stuck, 0] = np.where(take_x, v[:, 0], 0.0)
    out[stuck, 1] = np.where(take_y, v[:, 1], 0.0)
    return out


def _ahead(offset: np.ndarray, speed: np.ndarray, max_lead: float | None) -> np.ndarray:
    """How long, in seconds, each agent takes to cover ``offset`` at ``speed``; 0 if still.

    At most ``max_lead`` seconds, unless that is None.
    """
    dist = _norms(offset)
    lead = dist / np.where(speed > 0, speed, np.inf)
    if max_lead is not None:
        if not max_lead >= 0:
            raise ValueError(f"max_lead must be 0 or more, or None, got {max_lead!r}")
        np.minimum(lead, max_lead, out=lead)
    return lead


def pursue(
    pop: Population,
    target: ArrayLike,
    target_vel: ArrayLike,
    max_speed: ArrayLike,
    *,
    max_lead: float | None = None,
) -> np.ndarray:
    """Steers each agent toward where a moving target will be, at full speed.

    Like ``seek``, aimed at the target's predicted position: ``target + target_vel *
    t``, where ``t`` is the time the agent takes to cover the distance at ``max_speed``.
    Far targets are led a lot and near ones hardly at all, so a pursuer cuts a corner
    that a seeker follows round. ``max_lead`` caps ``t``, so a far or slow pursuer
    doesn't aim at a point the target won't reach for ages. After Reynolds, Steering
    Behaviors For Autonomous Characters (1999).

    Inside an ``Agent``'s ``step``, ``agents.pursue(self, target, target_vel,
    max_speed)`` gives this agent's force, as a tuple ``(fx, fy)``: a neighbour is
    pursued as ``agents.pursue(self, other.pos, other.vel, max_speed)``.

    Args:
        pop: The population.
        target: Where the target is: one point for all agents, (dim,), or one per
            agent, (n, dim), such as ``pop.pos[prey]``.
        target_vel: The target's velocity, world units per second, shaped as ``target``.
        max_speed: The desired speed, world units per second: one, or (n,); 0 or more, never NaN.
        max_lead: The furthest ahead to aim, in seconds of the target's velocity; None,
            the default, for no limit.

    Returns:
        (n, dim) forces in world units per second squared.

    Raises:
        ValueError: If a ``max_speed`` or ``max_lead`` is negative.
    """
    speed = _speed(max_speed)
    target = np.asarray(target, np.float64)
    t = _ahead(target - pop.pos, speed, max_lead)
    predicted = target + np.asarray(target_vel, np.float64) * t[:, None]
    return _towards(predicted - pop.pos, speed) - pop.vel


def evade(
    pop: Population,
    threat: ArrayLike,
    threat_vel: ArrayLike,
    max_speed: ArrayLike,
    radius: float = np.inf,
    *,
    max_lead: float | None = None,
) -> np.ndarray:
    """Steers each agent within ``radius`` of a moving threat away from where it will be.

    The opposite of ``pursue``: like ``flee``, from the threat's predicted position,
    ``threat + threat_vel * t``, where ``t`` is the time the agent would take to cover the
    distance at ``max_speed``, at most ``max_lead``. Agents at ``radius`` or further from
    the threat (where it is now) get no force. After Reynolds, Steering Behaviors For
    Autonomous Characters (1999).

    Inside an ``Agent``'s ``step``, ``agents.evade(self, threat, threat_vel,
    max_speed)`` gives this agent's force, as a tuple ``(fx, fy)``: a neighbour is
    evaded as ``agents.evade(self, other.pos, other.vel, max_speed)``.

    Args:
        pop: The population.
        threat: Where the threat is: one point for all agents, (dim,), or one per
            agent, (n, dim).
        threat_vel: The threat's velocity, world units per second, shaped as ``threat``.
        max_speed: The speed to evade at, world units per second: one, or (n,); 0 or more,
            never NaN.
        radius: How close the threat must be to be evaded, world units; no limit by
            default.
        max_lead: The furthest ahead to look, in seconds of the threat's velocity; None,
            the default, for no limit.

    Returns:
        (n, dim) forces in world units per second squared.

    Raises:
        ValueError: If a ``max_speed`` or ``max_lead`` is negative.
    """
    speed = _speed(max_speed)
    threat = np.asarray(threat, np.float64)
    offset = threat - pop.pos
    lead = _ahead(offset, speed, max_lead)
    predicted = threat + np.asarray(threat_vel, np.float64) * lead[:, None]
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

    Inside an ``Agent``'s ``step``, ``agents.follow_path(self, path, radius,
    max_speed)`` gives this agent's force, as a tuple ``(fx, fy)``.

    Args:
        pop: The population.
        path: The path's points in order, (m, dim) with m of 2 or more.
        radius: The path's half width, world units, above 0.
        max_speed: The desired speed, world units per second: one, or (n,); 0 or more, never NaN.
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
    d2 = cast(np.ndarray, sum((r - t * seg[:, c]) ** 2 for c, r in enumerate(rel)))
    best = np.argmin(d2, axis=1)
    rows = np.arange(len(pop))
    nearest = start[best] + t[rows, best][:, None] * seg[best]
    tangent = _towards(seg[best], 1.0)
    straying = d2[rows, best] >= radius**2

    desired = tangent * _column(speed)
    if straying.any():
        aim = nearest + tangent * radius - pop.pos
        desired[straying] = _towards(aim, speed)[straying]
    return desired - pop.vel


def contain(pop: Population, bounds: ArrayLike, margin: float, max_speed: ArrayLike) -> np.ndarray:
    """Turns each agent back from the walls of a box before it reaches them.

    Within ``margin`` of a wall, an agent wants to move away from it, along that axis,
    at a speed that grows from 0 at the margin's inner edge to ``max_speed`` at the wall:
    ``max_speed * (1 - gap / margin)``, where ``gap`` is its distance from the wall. It
    keeps any faster speed away from the wall, and its velocity along the other axes.
    Elsewhere it gets no force.

    The walls push like springs, so other forces that push agents outward settle them
    inside the margin, where the two balance, rather than jittering at its edge; a target
    inside the margin is reached only as far as the forces balance. An agent heading
    straight at a wall at ``max_speed`` turns round about halfway into a margin of
    ``max_speed / weight`` world units, and just short of the wall in one of half that.
    After Reynolds, Steering Behaviors For Autonomous Characters (1999), containment.

    Inside an ``Agent``'s ``step``, ``agents.contain(self, bounds, margin, max_speed)``
    gives this agent's force, as a tuple ``(fx, fy)``.

    Args:
        pop: The population.
        bounds: The box, as its lowest and highest corners: ``((0, 0), (width,
            height))``.
        margin: How far from a wall agents start to turn, world units: 0 or more, and
            at most half the box's narrowest side. With 0, only agents outside the box
            turn back, at ``max_speed``.
        max_speed: The speed to turn back at, world units per second: one, or (n,); 0 or more,
            never NaN.

    Returns:
        (n, dim) forces in world units per second squared.

    Raises:
        ValueError: If ``bounds`` is not two finite corners of the population's
            dimension with the lowest below the highest, the margin is negative or
            more than half the box, or a ``max_speed`` is negative.
    """
    lo, hi = np.asarray(bounds, np.float64)
    if lo.shape != (pop.pos.shape[1],) or hi.shape != lo.shape:
        raise ValueError(f"bounds must be two corners of {pop.pos.shape[1]} values")
    if not (np.isfinite(lo).all() and np.isfinite(hi).all() and (lo < hi).all()):
        raise ValueError(f"bounds must be finite, the lowest corner below the highest: {bounds!r}")
    if not 0 <= margin <= (hi - lo).min() / 2:
        raise ValueError(
            f"margin must be 0 or more and at most half the box, {(hi - lo).min() / 2:g}, "
            f"got {margin!r}"
        )
    speed = _column(_speed(max_speed))
    vel = pop.vel
    if margin > 0:
        push_lo = np.clip(1 - (pop.pos - lo) / margin, 0.0, 1.0)
        push_hi = np.clip(1 - (hi - pop.pos) / margin, 0.0, 1.0)
    else:
        push_lo = (pop.pos < lo).astype(np.float64)
        push_hi = (pop.pos > hi).astype(np.float64)
    desired = np.where(push_lo > 0, np.maximum(vel, speed * push_lo), vel)
    desired = np.where(push_hi > 0, np.minimum(desired, -speed * push_hi), desired)
    return desired - vel


def avoid(
    pop: Population, centers: ArrayLike, radii: ArrayLike, *, look_ahead: float = 1.0
) -> np.ndarray:
    """Steers each agent round the round obstacles ahead of it.

    Each agent looks along its velocity as far as it will go in ``look_ahead`` seconds.
    If that line runs into obstacles, it turns, at its current speed, to graze the one
    the line enters first on the side it is already heading for: along the tangent from
    the agent to the obstacle's edge. Head on, it picks a side. An agent inside an
    obstacle heads straight out (out of the one it is deepest in), or, at its very
    centre, keeps its heading. Agents standing still get no force. After Reynolds,
    Steering Behaviors For Autonomous Characters (1999), obstacle avoidance.

    Agents graze the edge, and may cut a hair inside it while they turn: add their own
    size to the radii to keep them clear. Give avoiding priority over other forces
    (``np.where(dodge.any(axis=1, keepdims=True), dodge, others)``) rather than adding
    them up, or the others pull agents into the obstacles.

    It costs one test per agent and obstacle.

    Inside an ``Agent``'s ``step``, ``agents.avoid(self, centers, radii)`` gives this
    agent's force, as a tuple ``(fx, fy)``.

    Args:
        pop: The population, in 2 or more dimensions.
        centers: The obstacles' centres, (k, dim).
        radii: Their radii, world units: one for all, or (k,).
        look_ahead: How far ahead agents look, in seconds of their current velocity.

    Returns:
        (n, dim) forces in world units per second squared.

    Raises:
        ValueError: If ``centers`` is not (k, dim) or a radius is negative.
    """
    dim = pop.pos.shape[1]
    centers = np.asarray(centers, np.float64)
    if centers.ndim != 2 or centers.shape[1] != dim:
        raise ValueError(f"centers must be (k, {dim}), got shape {centers.shape}")
    radii = np.broadcast_to(np.asarray(radii, np.float64), (len(centers),))
    if (radii < 0).any():
        raise ValueError("radii must be 0 or more")
    n = len(pop)
    force = np.zeros((n, dim))
    if n == 0 or len(centers) == 0:
        return force
    vel = pop.vel
    speed, heading = _headings(vel)

    # Every agent against every obstacle, (n, k): which ones its look-ahead runs into,
    # and how far along it each one starts. One it is inside started behind it, the
    # further the deeper it is.
    rel = [centers[None, :, c] - pop.pos[:, c, None] for c in range(dim)]
    along = sum(r * heading[:, c, None] for c, r in enumerate(rel))
    d2 = sum(r**2 for r in rel)
    r2 = radii**2
    side2 = d2 - along**2
    entry = along - np.sqrt(np.maximum(r2 - side2, 0))
    inside = d2 < r2
    reach = (speed * look_ahead)[:, None]
    ahead = (side2 < r2) & (along > 0) & (entry < reach)
    hit = (ahead | inside) & (speed > 0)[:, None]
    first = np.where(inside, np.sqrt(d2) - radii, entry)
    who = np.flatnonzero(hit.any(axis=1))
    if len(who) == 0:
        return force
    which = np.argmin(np.where(hit[who], first[who], np.inf), axis=1)

    to = centers[which] - pop.pos[who]
    dist = _norms(to)
    h = heading[who]
    # At an obstacle's very centre, out is the way the agent is heading.
    u = np.where((dist > 0)[:, None], to / np.where(dist > 0, dist, 1.0)[:, None], -h)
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
