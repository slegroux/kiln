"""Adds amounts to a field's cells, compiled: what ``Field.deposit`` runs.

Each position's four cells and weights are looked up once and applied to all the
channels in one pass. ``splat_records`` does the same for what a class's step recorded
(``trail.deposit(self.pos, amount)``), finding each point's cells and weights as
``Field._corners`` does, to the bit. This module imports numba, so ``fields`` imports it
at the first deposit, and numba compiles it then (or loads it from its cache).
"""

from __future__ import annotations

import numba
import numpy as np


@numba.njit(cache=True, inline="always")
def _add(flat, cell, w, amounts, p, first, cap):
    """Adds ``w`` times position ``p``'s amounts (``amounts[p, first:]``) to ``cell``; the
    cell, if it gets some, is then held to ``cap``."""
    for k in range(flat.shape[1]):
        added = w * amounts[p, first + k]
        if added > 0:
            held = flat[cell, k] + added
            if cap.size == 1:
                held = min(held, cap[0])
            elif cap.size > 1:
                held = min(held, cap[cell])
            flat[cell, k] = held


@numba.njit(cache=True)
def splat(flat, index, weight, amounts, cap):
    """Adds to the (cells, c) ``flat`` each position's ``amounts`` (n, c), split over its
    four ``index`` cells by ``weight`` (both (4, n)); a cell that gets some is then held
    to ``cap`` (one per cell, or one for all; empty for no limit)."""
    for p in range(amounts.shape[0]):
        for corner in range(4):
            _add(flat, index[corner, p], weight[corner, p], amounts, p, 0, cap)


@numba.njit(cache=True)
def splat_records(flat, records, nx, ny, cw, ch, wrap, cap):
    """``splat`` for records, ``(n, 2 + c)``: each row a point, then its amount per channel.

    A row's cells and weights are ``Field._corners``' for its point, the same operations
    in the same order, so the field gains what ``Field.deposit`` of the points and amounts
    adds, to the bit. A row of amounts 0 (an agent that didn't reach the deposit) adds
    nothing.
    """
    top_i, top_j = float(max(nx - 2, 0)), float(max(ny - 2, 0))
    for p in range(records.shape[0]):
        u = records[p, 0] / cw - 0.5
        v = records[p, 1] / ch - 0.5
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
        _add(flat, i0 * ny + j0, (1 - fx) * (1 - fy), records, p, 2, cap)
        _add(flat, i1 * ny + j0, fx * (1 - fy), records, p, 2, cap)
        _add(flat, i0 * ny + j1, (1 - fx) * fy, records, p, 2, cap)
        _add(flat, i1 * ny + j1, fx * fy, records, p, 2, cap)
