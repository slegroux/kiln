"""Turns each agent toward the strongest of three field samples ahead of it, compiled: what
``agents.sniff`` runs.

One ``prange`` pass over the agents: each samples the field at three points ``reach``
ahead of its heading (left, centre, right), reads them as ``kiln.agents.fields`` does
(bilinear between cell centres, wrapped, or clamped to the outermost centres when
closed), and rotates its velocity by Jones's rule. The coin for the centre being the
weakest, which turns it left or right, is its own draw from ``kiln.agents._rng``: a
function of the run's key and the agent's id.

This module imports numba, so ``steer`` imports it at the first call, and numba compiles
it then (or loads it from its cache).
"""

from __future__ import annotations

import math

import numba

from kiln.agents import _rng
from kiln.agents._advect import _corners

# Linked into the cached kernel below: after an edit to ``_rng.py``, clear numba's cache.
_units = numba.njit(_rng._units_u64)


@numba.njit(cache=True, inline="always")
def _read(values, channel, x, y, cell, wrap):
    """The field at ``(x, y)``, bilinear between cell centres."""
    nx, ny = values.shape[0], values.shape[1]
    i0, i1, j0, j1, fx, fy = _corners(x / cell[0] - 0.5, y / cell[1] - 0.5, nx, ny, wrap)
    return (
        values[i0, j0, channel] * (1 - fx) * (1 - fy)
        + values[i1, j0, channel] * fx * (1 - fy)
        + values[i0, j1, channel] * (1 - fx) * fy
        + values[i1, j1, channel] * fx * fy
    )


@numba.njit(cache=True, parallel=True)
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
        speed = math.sqrt(vx * vx + vy * vy)
        if speed > 0:
            hx, hy = reach * vx / speed, reach * vy / speed
            x, y = pos[p, 0], pos[p, 1]
            centre = _read(values, channel, x + hx, y + hy, cell, wrap)
            left = _read(values, channel, x + hx * ca + hy * sa, y - hx * sa + hy * ca, cell, wrap)
            right = _read(values, channel, x + hx * ca - hy * sa, y + hx * sa + hy * ca, cell, wrap)
            # Equal to within rounding is equal: bilinear reads of a flat field differ by
            # a few ulps, which must not turn anyone.
            tol = 1e-9 * (abs(centre) + abs(left) + abs(right))
            side = 0.0  # +1 turns right (+turn), -1 left
            if centre - left > tol and centre - right > tol:
                pass
            elif left - centre > tol and right - centre > tol:
                side = 1.0 if _units(key, ident[p], 0)[0] < 0.5 else -1.0
            elif right - left > tol:
                side = 1.0
            elif left - right > tol:
                side = -1.0
            if side != 0.0:
                s = side * st
                out[p, 0] = vx * ct - vy * s
                out[p, 1] = vx * s + vy * ct
    return out
