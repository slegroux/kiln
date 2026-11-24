"""Adds amounts to a field's cells, compiled: what ``Field.deposit`` runs.

Each position's four cells and weights are looked up once and applied to all the
channels in one pass. This module imports numba, so ``fields`` imports it at the first
deposit, and numba compiles it then (or loads it from its cache).
"""

from __future__ import annotations

import numba


@numba.njit(cache=True)
def splat(flat, index, weight, amounts, cap):
    """Adds to the (cells, c) ``flat`` each position's ``amounts`` (n, c), split over its
    four ``index`` cells by ``weight`` (both (4, n)); a cell that gets some is then held
    to ``cap`` (one per cell, or one for all; empty for no limit)."""
    n, nc = amounts.shape
    for p in range(n):
        for corner in range(4):
            cell = index[corner, p]
            w = weight[corner, p]
            for k in range(nc):
                added = w * amounts[p, k]
                if added > 0:
                    held = flat[cell, k] + added
                    if cap.size == 1:
                        held = min(held, cap[0])
                    elif cap.size > 1:
                        held = min(held, cap[cell])
                    flat[cell, k] = held
