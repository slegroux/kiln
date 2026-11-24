"""Turns each agent toward the strongest of three field samples ahead of it, compiled: what
``agents.sniff`` runs.

One ``prange`` pass over the agents: each samples the field at three points ``reach``
ahead of its heading (left, centre, right), reads them as ``kiln.agents.fields`` does
(bilinear between cell centres, wrapped, or clamped to the outermost centres when
closed), and rotates its velocity by Jones's rule. The reads and the rule are
``_cell.turn``'s, which ``agents.sniff(self, ...)`` in a step runs too. The coin for the
centre being the weakest, which turns it left or right, is its own draw from
``kiln.agents._rng``: a function of the run's key and the agent's id.

This module imports numba, so ``steer`` imports it at the first call, and numba compiles
it then (or loads it from its cache).
"""

from __future__ import annotations

import math

import numba

from kiln.agents import _cell, _rng

# Linked into the cached kernel below, which is named after ``_rng``'s and ``_cell``'s
# source (``_cell.keyed``): an edit there misses the cache.
_units = numba.njit(_rng._units_u64)


@numba.njit(cache=True, parallel=True)
@_cell.keyed(_rng)
def sniff(pos, vel, ident, key, values, channel, cell, wrap, angle, reach, turn):
    """The new velocities (n, 2) of agents at ``pos`` with ``vel``, after sensing
    ``values`` (nx, ny, c) at ``reach`` ahead, ``angle`` to either side, and turning by
    ``turn``; the sign of an angle is the direction of rotation of ``(x, y)``."""
    n = pos.shape[0]
    out = vel.copy()
    ca, sa = math.cos(angle), math.sin(angle)
    ct, st = math.cos(turn), math.sin(turn)
    for p in numba.prange(n):
        vx, vy = vel[p, 0], vel[p, 1]
        side = _cell.turn(values, channel, pos[p, 0], pos[p, 1], vx, vy, reach, ca, sa, cell, wrap)
        if side == _cell.TIE:  # the centre is the weakest: the agent's coin
            side = 1.0 if _units(key, ident[p], 0)[0] < 0.5 else -1.0
        if side != 0.0:  # +1 turns right (+turn), -1 left
            s = side * st
            out[p, 0] = vx * ct - vy * s
            out[p, 1] = vx * s + vy * ct
    return out
