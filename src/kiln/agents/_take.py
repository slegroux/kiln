"""Shares a field's cells out between asks, compiled: what ``Field.take`` runs, and what
``run`` shares out between the two halves of a class's step that takes.

``share`` is one serial pass in agent order, as ``np.bincount`` adds: each ask's cell, found
as ``Field._cells`` finds it, then what each cell is asked for in all, then each ask's
grant, with the expressions numpy's version used, so the grants are the same to the bit.
``debit`` then takes what was granted out of the cells, in place, once the caller is ready
(``run``: after the whole step). This module imports numba, so ``fields`` imports it at the
first take, and numba compiles it then (or loads it from its cache).
"""

from __future__ import annotations

import numba
import numpy as np


@numba.njit(cache=True, inline="always")
def _held(v):
    """``np.maximum(v, 0.0)`` as numpy's arrays give it: nan stays nan, and -0.0 is 0.0
    (numba's scalar ``np.maximum`` keeps -0.0)."""
    return v if v > 0.0 or v != v else 0.0


@numba.njit(cache=True, inline="always")
def _least(a, b):
    """``np.minimum(a, b)`` as numpy's arrays give it: nan if either is, and -0.0 below
    0.0 (numba's scalar ``np.minimum`` gives ``a`` on a tie)."""
    if a != a or a < b:
        return a
    if b != b or b < a:
        return b
    return a if np.signbit(a) else b


@numba.njit(cache=True)
def share(flat, pos, asked, nx, ny, cw, ch, wrap):
    """What each position (n, 2) asking ``asked`` (n, c) gets of the (cells, c) ``flat`` of
    an ``(nx, ny)`` grid of ``(cw, ch)`` cells, and what each cell is asked for in all.

    When a cell is asked for more than it holds (0 if it holds less), each ask gets its
    part of what it holds, in proportion; otherwise each gets what it asked for.

    Returns:
        ``(got, wanted)``: (n, c) and (cells, c).
    """
    n, c = asked.shape
    cells = np.empty(n, np.int64)
    for p in range(n):
        i = np.int64(np.floor(pos[p, 0] / cw))
        j = np.int64(np.floor(pos[p, 1] / ch))
        if wrap:
            i, j = i % nx, j % ny
        else:
            i, j = min(max(i, 0), nx - 1), min(max(j, 0), ny - 1)
        cells[p] = i * ny + j
    wanted = np.zeros((flat.shape[0], c))
    for p in range(n):
        for k in range(c):
            wanted[cells[p], k] += asked[p, k]
    got = np.empty((n, c))
    for p in range(n):
        cell = cells[p]
        for k in range(c):
            held = _held(flat[cell, k])
            part = held / wanted[cell, k] if wanted[cell, k] > held else 1.0
            got[p, k] = _least(asked[p, k] * part, held)
    return got, wanted


@numba.njit(cache=True)
def debit(flat, wanted):
    """Takes out of each cell of ``flat`` what ``share`` granted from it, given what it was
    asked for in all: a cell asked for more than it holds keeps nothing it held (one holding
    less than 0 is left as it is), any other loses what it was asked for."""
    for cell in range(flat.shape[0]):
        for k in range(flat.shape[1]):
            v = flat[cell, k]
            held = _held(v)
            flat[cell, k] = v - held if wanted[cell, k] > held else v - wanted[cell, k]
