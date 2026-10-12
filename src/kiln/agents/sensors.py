"""Sensors: what each agent reads along a fan of rays, as inputs for a brain.

``rays`` casts ``k`` rays from every agent, spread across a field of view centred on its
heading, and reads two kinds of thing along them: how far each ray goes before it hits
an agent of some kind (food, a hunter), and what a field holds at each ray's tip. The
readings come back as one (n, inputs) array, ready for ``Brains.forward``::

    inputs = agents.rays(pop, 8, np.pi, 120, kinds=("food", "hunter"), fields=(scent,))

The hits are found from the neighbour pairs of the uniform grid (the same search as
``pop.sense``), so the cost grows with the pairs within reach, not with ``n`` squared,
and there is no loop over agents.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from kiln.agents import grid

if TYPE_CHECKING:
    from kiln.agents.fields import Field
    from kiln.agents.population import Population


def _hits(
    pos: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    radii: np.ndarray,
    ways: np.ndarray,
    reach: float,
    n: int,
) -> np.ndarray:
    """(n, k) distance along each agent's rays to the first disc of the pairs it hits."""
    k = ways.shape[1]
    nearest = np.full((n, k), reach)
    if len(src) == 0:
        return nearest
    ox = pos[dst, 0] - pos[src, 0]
    oy = pos[dst, 1] - pos[src, 1]
    r = radii[dst] if radii.ndim else np.full(len(dst), float(radii))
    r2 = r * r
    d2 = ox * ox + oy * oy
    along = ox[:, None] * ways[src, :, 0] + oy[:, None] * ways[src, :, 1]  # (p, k)
    # How far the disc reaches past the ray's line, squared: below 0 is a miss.
    room = r2[:, None] - (d2[:, None] - along * along)
    inside = d2 <= r2
    hit = np.flatnonzero(((room >= 0) & (along >= 0)) | inside[:, None])
    pair, ray = np.divmod(hit, k)
    t = along.ravel()[hit] - np.sqrt(np.maximum(room.ravel()[hit], 0.0))
    t[inside[pair]] = 0.0
    np.minimum.at(nearest.reshape(-1), src[pair] * k + ray, np.minimum(t, reach))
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
) -> np.ndarray:
    """What each agent reads along ``k`` rays: hits of agents of some kinds, and fields.

    The rays fan out from each agent's position across ``fov`` radians centred on its
    heading (the way its velocity points; +x for an agent with no velocity), each in
    the middle of an equal slice of the view, so ``k=1`` looks straight ahead, an odd
    ``k`` always has a ray straight ahead, and ``fov=2 * np.pi`` looks evenly all
    around. Ray 0 is the one turned furthest toward -y (counter-clockwise on screen,
    where y points down), and the rest follow in order. Rays are thin: a body between
    two rays is not seen, so give small bodies a larger ``radii`` or use more rays.

    For each kind in ``kinds``, a ray reads how far it goes, from the agent, before it
    meets the body of an agent of that kind (a disc of radius ``radii``), as a fraction
    of ``reach``: 0 is touching, and 1 is nothing within ``reach``. An agent standing
    inside a body reads 0, and never sees its own. The search is in plain space, as
    ``pop.sense`` is: rays don't wrap around the edges of the world. For a brain,
    ``1 - rays(...)`` is often the better input: 0 when nothing is seen, rising as
    something nears.

    For each field in ``fields``, a ray reads the field at its tip, ``reach`` from the
    agent (``Field.sample``), as it is.

    Args:
        pop: A 2D population.
        k: The number of rays per agent, 1 or more.
        fov: The width of the fan in radians, above 0 and at most ``2 * pi``.
        reach: The length of each ray in world units, above 0.
        kinds: The kinds of agent the rays see, each read separately.
        fields: The fields read at the rays' tips.
        radii: The radius of every agent's body, as the rays see it: one for all, or
            (n,). 0 or more.

    Returns:
        An (n, k * (len(kinds) + len(fields))) float64 array: ``k`` columns per kind, in
        the order given, then ``k`` per field.

    Raises:
        ValueError: If the population is not 2D, ``k``, ``fov``, ``reach`` or ``radii``
            is out of range, a kind is not one of the population's, or a position is not
            finite.
    """
    if pop.dim != 2:
        raise ValueError(f"rays are cast in 2D, not {pop.dim}D")
    k = int(k)
    if k < 1:
        raise ValueError(f"k is the number of rays, 1 or more, got {k}")
    if not 0 < fov <= 2 * np.pi:
        raise ValueError(f"fov must be above 0 and at most 2 pi radians, got {fov!r}")
    if not 0 < reach < np.inf:
        raise ValueError(f"reach must be finite and above 0, got {reach!r}")
    unknown = [kind for kind in kinds if kind not in pop.kinds]
    if unknown:
        raise ValueError(f"{unknown} are not kinds of this population {list(pop.kinds)}")
    radii = np.asarray(radii, np.float64)
    n = len(pop)
    if radii.ndim and radii.shape != (n,):
        raise ValueError(f"radii must be one number or one per agent ({n},), got {radii.shape}")
    if not (np.isfinite(radii).all() and (radii >= 0).all()):
        raise ValueError("radii must be finite and 0 or more")
    columns = []
    heading = np.arctan2(pop.vel[:, 1], pop.vel[:, 0])
    angle = heading[:, None] + ((np.arange(k) + 0.5) / k - 0.5) * fov  # (n, k)
    ways = np.stack([np.cos(angle), np.sin(angle)], axis=-1)  # (n, k, 2)
    if kinds:
        widest = float(radii.max()) if radii.size else 0.0
        i, j, _ = grid.pairs(pop.pos, reach + widest + 1e-9)
        src = np.concatenate([i, j])
        dst = np.concatenate([j, i])
        for kind in kinds:
            keep = pop.kind[dst] == pop.kinds.index(kind)
            near = _hits(pop.pos, src[keep], dst[keep], radii, ways, reach, n)
            columns.append(near / reach)
    for field in fields:
        tips = pop.pos[:, None, :] + ways * reach
        columns.append(field.sample(tips.reshape(-1, 2)).reshape(n, k))
    if not columns:
        return np.zeros((n, 0))
    return np.concatenate(columns, axis=1)
