"""Sensors: what each agent reads along a fan of rays, as inputs for a brain.

``rays`` casts ``k`` rays from every agent, spread across a field of view centred on its
heading, and reads two kinds of thing along them: how close the first agent of some
kind (food, a hunter) is along each ray, and what a field holds at each ray's tip. The
readings come back as one (n, inputs) array, ready for ``Brains.forward``::

    inputs = agents.rays(pop, 8, np.pi, 120, kinds=("food", "hunter"), fields=(scent,))

A ray reads closeness: 0 when it sees nothing within its reach, rising to 1 as what it
sees comes to touch the agent, so a brain's inputs are quiet until something is near.
The hits are found from the neighbour pairs of the uniform grid (the same search as
``pop.sense``), so the cost grows with the pairs within reach, not with ``n`` squared,
and there is no loop over agents. ``ray_directions`` gives the rays' directions, to
draw them as they were cast.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from kiln.agents import grid
from kiln.agents.fields import Field, FlowField
from kiln.agents.population import Population


def _seers(pop: Population, who: ArrayLike | None) -> np.ndarray:
    """The indices of the agents that cast rays: all of them, or those ``who`` marks."""
    n = len(pop)
    if who is None:
        return np.arange(n)
    mask = np.asarray(who)
    if mask.dtype != np.bool_ or mask.shape != (n,):
        raise ValueError(f"who must be a boolean mask, one per agent ({n},), got {mask.shape}")
    return np.flatnonzero(mask)


def _fan(pop: Population, k: object, fov: float) -> int:
    """Checks the population, ``k`` and ``fov`` for a fan of rays; returns ``k``."""
    if pop.dim != 2:
        raise ValueError(f"rays are cast in 2D, not {pop.dim}D")
    try:
        # Any object: a non-integer's TypeError is the check.
        k = operator.index(k)  # pyright: ignore[reportArgumentType]
    except TypeError:
        raise ValueError(f"k is the number of rays, a whole number, got {k!r}") from None
    if k < 1:
        raise ValueError(f"k is the number of rays, 1 or more, got {k}")
    if not 0 < fov <= 2 * np.pi:
        raise ValueError(f"fov must be above 0 and at most 2 pi radians, got {fov!r}")
    return k


def ray_directions(
    pop: Population, k: int, fov: float, *, who: ArrayLike | None = None
) -> np.ndarray:
    """The unit direction of each of the ``k`` rays that ``rays`` casts from each agent.

    The rays fan out across ``fov`` radians centred on each agent's heading (the way its
    velocity points; +x for an agent with no velocity), each in the middle of an equal
    slice of the view, so ``k=1`` looks straight ahead, an odd ``k`` always has a ray
    straight ahead, and ``fov=2 * np.pi`` looks evenly all around. Ray 0 is the one
    turned furthest toward -y (counter-clockwise on screen, where y points down), and
    the rest follow in order. Take them in the same step as ``rays`` to draw the rays an
    agent sensed with: its heading changes once it is driven.

    Args:
        pop: A 2D population.
        k: The number of rays per agent, a whole number, 1 or more.
        fov: The width of the fan in radians, above 0 and at most ``2 * pi``.
        who: A boolean mask, one per agent, of the agents whose rays to give; None for all.

    Returns:
        An (n, k, 2) float64 array of unit vectors, or one row per agent ``who`` marks.

    Raises:
        ValueError: If the population is not 2D, ``k`` or ``fov`` is out of range, or
            ``who`` is not a boolean mask of one per agent.
    """
    k = _fan(pop, k, fov)
    vel = pop.vel[_seers(pop, who)]
    angle = np.arctan2(vel[:, 1], vel[:, 0])[:, None] + ((np.arange(k) + 0.5) / k - 0.5) * fov
    return np.stack([np.cos(angle), np.sin(angle)], axis=-1)


def _hits(
    pos: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    row: np.ndarray,
    radii: np.ndarray,
    ways: np.ndarray,
    reach: float,
) -> np.ndarray:
    """(m, k) distance along each seer's rays to the first disc of the pairs it hits.

    ``src`` are the seers' agent indices and ``row`` maps an agent to its row in ``ways``.
    """
    m, k = ways.shape[:2]
    nearest = np.full((m, k), reach)
    if len(src) == 0:
        return nearest
    ox = pos[dst, 0] - pos[src, 0]
    oy = pos[dst, 1] - pos[src, 1]
    r = radii[dst] if radii.ndim else np.full(len(dst), float(radii))
    r2 = r * r
    d2 = ox * ox + oy * oy
    seer = row[src]
    along = ox[:, None] * ways[seer, :, 0] + oy[:, None] * ways[seer, :, 1]  # (p, k)
    # How far the disc reaches past the ray's line, squared: below 0 is a miss.
    room = r2[:, None] - (d2[:, None] - along * along)
    inside = d2 <= r2
    hit = np.flatnonzero(((room >= 0) & (along >= 0)) | inside[:, None])
    pair, ray = np.divmod(hit, k)
    t = along.ravel()[hit] - np.sqrt(np.maximum(room.ravel()[hit], 0.0))
    t[inside[pair]] = 0.0
    np.minimum.at(nearest.reshape(-1), seer[pair] * k + ray, np.minimum(t, reach))
    return nearest


def rays(
    pop: Population,
    k: int,
    fov: float,
    reach: float,
    *,
    kinds: Sequence[str] = (),
    fields: Sequence[Field] = (),
    radii: ArrayLike = 1.0,
    who: ArrayLike | None = None,
) -> np.ndarray:
    """What each agent reads along ``k`` rays: how close agents of some kinds are, and fields.

    The rays fan out from each agent's position across ``fov`` radians centred on its
    heading, as ``ray_directions`` gives them: ray 0 is turned furthest toward -y, and an
    agent with no velocity looks along +x. Rays are thin: a body between two rays is not
    seen, so give small bodies a larger ``radii`` or use more rays.

    For each kind in ``kinds``, a ray reads its closeness to the body of the first agent
    of that kind it meets (a disc of radius ``radii``): ``1 - distance / reach``, so 0 is
    nothing within ``reach`` and 1 is touching. An agent standing inside a body reads 1,
    and never sees its own. The search is in plain space, as ``pop.sense`` is: rays
    don't wrap around the edges of the world.

    For each field in ``fields``, a ray reads the field at its tip, ``reach`` from the
    agent (``Field.sample``), as it is. A tip past the field's world follows the field's
    ``edge``: it wraps round with ``FieldEdge.WRAP`` and reads the edge cells with
    ``FieldEdge.CLOSED``.

    Args:
        pop: A 2D population.
        k: The number of rays per agent, a whole number, 1 or more.
        fov: The width of the fan in radians, above 0 and at most ``2 * pi``.
        reach: The length of each ray in world units, above 0.
        kinds: The kinds of agent the rays see, each read separately, each once.
        fields: The ``Field``s read at the rays' tips (not ``FlowField``s).
        radii: The radius of every agent's body, as the rays see it: one for all, or
            (n,). 0 or more.
        who: A boolean mask, one per agent, of the agents that cast rays; None for all.
            Agents left out are still seen, and cost nothing to sense for.

    Returns:
        An (n, k * (len(kinds) + len(fields))) float64 array, or one row per agent
        ``who`` marks, in order: ``k`` columns per kind, in the order given, then ``k``
        per field.

    Raises:
        ValueError: If the population is not 2D, ``k``, ``fov``, ``reach`` or ``radii``
            is out of range, a kind is not one of the population's or is given twice, a
            field is a ``FlowField``, ``who`` is not a boolean mask of one per agent, or
            a position is not finite.
    """
    k = _fan(pop, k, fov)
    if not 0 < reach < np.inf:
        raise ValueError(f"reach must be finite and above 0, got {reach!r}")
    unknown = [kind for kind in kinds if kind not in pop.kinds]
    if unknown:
        raise ValueError(f"{unknown} are not kinds of this population {list(pop.kinds)}")
    if len(set(kinds)) != len(kinds):
        raise ValueError(f"kinds must each be given once, got {list(kinds)}")
    for field in fields:
        if isinstance(field, FlowField):
            raise ValueError(
                "rays read a Field's values at their tips; a FlowField holds directions "
                "(use its sample, or a Field)"
            )
    radii = np.asarray(radii, np.float64)
    n = len(pop)
    if radii.ndim and radii.shape != (n,):
        raise ValueError(f"radii must be one number or one per agent ({n},), got {radii.shape}")
    if not (np.isfinite(radii).all() and (radii >= 0).all()):
        raise ValueError("radii must be finite and 0 or more")
    seers = _seers(pop, who)
    m = len(seers)
    ways = ray_directions(pop, k, fov, who=who)  # (m, k, 2)
    columns = []
    if kinds and m:
        ids = [pop.kinds.index(kind) for kind in kinds]
        seen = np.isin(pop.kind, ids)
        widest = float(radii[seen].max(initial=0.0)) if radii.ndim else float(radii)
        i, j, _ = grid.pairs(pop.pos, reach + widest + 1e-9)
        sees = np.zeros(n, np.bool_)
        sees[seers] = True
        row = np.full(n, -1)
        row[seers] = np.arange(m)
        # Each pair both ways, but only from a seer to an agent of a kind it looks for.
        ahead, back = sees[i] & seen[j], sees[j] & seen[i]
        src = np.concatenate([i[ahead], j[back]])
        dst = np.concatenate([j[ahead], i[back]])
        dst_kind = pop.kind[dst]
        for kind_id in ids:
            keep = dst_kind == kind_id
            near = _hits(pop.pos, src[keep], dst[keep], row, radii, ways, reach)
            columns.append(1.0 - near / reach)
    elif kinds:
        columns.append(np.zeros((m, k * len(kinds))))
    if fields:
        tips = (pop.pos[seers, None, :] + ways * reach).reshape(-1, 2)
        for field in fields:
            columns.append(field.sample(tips).reshape(m, k))
    if not columns:
        return np.zeros((m, 0))
    return np.concatenate(columns, axis=1)
