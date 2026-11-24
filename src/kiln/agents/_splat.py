"""Adds amounts to a field's cells, compiled: what ``Field.deposit`` runs, and what ``run``
adds after a class's step deposited (``trail.deposit(self.pos, amount)``).

Each position's four cells and weights are found once, as ``Field._corners`` finds them,
and applied to all the channels in one pass. This module imports numba, so ``fields``
imports it at the first deposit, and numba compiles it then (or loads it from its cache).
"""

from __future__ import annotations

import numba
import numpy as np


@numba.njit(cache=True, inline="always")
def _add(flat, cell, w, amounts, p, cap):
    """Adds ``w`` times position ``p``'s amounts to ``cell``; the cell, if it gets some,
    is then held to ``cap``."""
    for k in range(flat.shape[1]):
        added = w * amounts[p, k]
        if added > 0:
            held = flat[cell, k] + added
            if cap.size == 1:
                held = min(held, cap[0])
            elif cap.size > 1:
                held = min(held, cap[cell])
            flat[cell, k] = held


@numba.njit(cache=True)
def splat(flat, pos, amounts, nx, ny, cw, ch, wrap, cap):
    """Adds to the (cells, c) ``flat`` of an ``(nx, ny)`` grid of ``(cw, ch)`` cells each
    position's ``amounts`` (n, c), split bilinearly over its four cells, in order; a cell
    that gets some is then held to ``cap`` (one per cell, or one for all; empty for none).

    A position's cells and weights are ``Field._corners``' for it, the same operations in
    the same order, so they are the same to the bit. Amounts of 0 (an agent that didn't
    reach a deposit in its step) add nothing.
    """
    top_i, top_j = float(max(nx - 2, 0)), float(max(ny - 2, 0))
    for p in range(pos.shape[0]):
        u = pos[p, 0] / cw - 0.5
        v = pos[p, 1] / ch - 0.5
        if wrap:
            fu, fv = np.floor(u), np.floor(v)
            fx, fy = u - fu, v - fv
            i0, j0 = int(fu) % nx, int(fv) % ny
            i1, j1 = (i0 + 1) % nx, (j0 + 1) % ny
        else:
            u = min(max(u, 0.0), nx - 1.0)
            v = min(max(v, 0.0), ny - 1.0)
            fu, fv = min(max(np.floor(u), 0.0), top_i), min(max(np.floor(v), 0.0), top_j)
            fx, fy = u - fu, v - fv
            i0, j0 = int(fu), int(fv)
            i1, j1 = min(i0 + 1, nx - 1), min(j0 + 1, ny - 1)
        _add(flat, i0 * ny + j0, (1 - fx) * (1 - fy), amounts, p, cap)
        _add(flat, i1 * ny + j0, fx * (1 - fy), amounts, p, cap)
        _add(flat, i0 * ny + j1, (1 - fx) * fy, amounts, p, cap)
        _add(flat, i1 * ny + j1, fx * fy, amounts, p, cap)
