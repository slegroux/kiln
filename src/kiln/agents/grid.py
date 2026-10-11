"""Neighbour search on a uniform grid, in numpy.

``pairs(pos, radius)`` finds every pair of agents closer than ``radius``. It drops the
agents into square (or cubic) cells one radius wide, so an agent's neighbours can only be
in its own cell or the cells around it. The agents are sorted by cell, with the cells of
a row (along the last axis) next to each other, so the three cells of a row hold one run
of sorted agents. Each agent is then checked against the agents after it in its own cell,
the next cell of its row, and the three cells of every row after its own (one row in 2D,
four in 3D): the rows before it check it from their side, so each pair is looked at once.
All of it runs on whole arrays, with no Python loop over agents or cells.

Internal to ``kiln.agents``: ``Population.sense`` builds the grid once per step and the
steering functions reuse its pairs.
"""

from __future__ import annotations

import itertools

import numpy as np

# The cell keys are int64: worlds so large, or radii so small, that the cells would
# overflow them get wider cells. A wider cell finds the same pairs, after checking more.
_MAX_CELLS = 2**60


def _empty() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.empty(0, np.intp), np.empty(0, np.intp), np.empty(0, np.float64)


def _cell_keys(pos: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Each agent's cell as one int64 key, and the key offsets of the rows after a row.

    Cell coordinates are padded by one cell on every side, so stepping to a cell next to
    a real cell never wraps around onto another real cell.
    """
    dim = pos.shape[1]
    lo = pos.min(axis=0)
    span = pos.max(axis=0) - lo
    size = float(radius)
    while True:
        extent = np.floor(span / size).astype(np.int64) + 3  # cells 1..n plus the padding
        if np.prod(extent.astype(float)) <= _MAX_CELLS:
            break
        size *= 2.0
    coords = np.floor((pos - lo) / size).astype(np.int64) + 1
    strides = np.ones(dim, np.int64)
    for d in range(dim - 2, -1, -1):
        strides[d] = strides[d + 1] * extent[d + 1]
    # Neighbour rows differ by -1, 0 or 1 cell along each axis but the last. Each stride
    # is more than twice the sum of the strides after it, so a row offset's key has the
    # sign of its first non-zero step: the positive ones are the rows after.
    steps = np.array(list(itertools.product((-1, 0, 1), repeat=dim - 1)), np.int64)
    rows = steps.reshape(-1, dim - 1) @ strides[:-1]
    return coords @ strides, np.sort(rows[rows > 0])


def pairs(pos: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Finds every pair of points closer than ``radius`` to each other.

    Args:
        pos: Positions, an (n, dim) float array of finite values.
        radius: The search radius, above 0.

    Returns:
        ``(i, j, d)``: for each pair, the two indices (``i < j``) and their distance, which
        is below ``radius``. A point is never paired with itself. The pairs come in an
        order fixed by the positions alone, so the same positions give the same arrays.

    Raises:
        ValueError: If ``radius`` is not above 0 or a position is not finite.
    """
    if not radius > 0:
        raise ValueError(f"the radius must be above 0, got {radius!r}")
    pos = np.asarray(pos, np.float64)
    n = len(pos)
    if n < 2:
        return _empty()
    if not np.isfinite(pos).all():
        raise ValueError("positions must be finite to find neighbours")
    keys, rows = _cell_keys(pos, radius)
    order = np.argsort(keys, kind="stable")
    keys = keys[order]

    # Each sorted agent's runs of sorted agents to check: from the next agent to the end
    # of the next cell in its row, then the three cells around it in each row after.
    here = np.arange(n)
    starts = [here + 1]
    ends = [np.searchsorted(keys, keys + 1, "right")]
    if len(rows):
        centres = keys[:, None] + rows[None, :]
        starts.append(np.searchsorted(keys, centres - 1, "left"))
        ends.append(np.searchsorted(keys, centres + 1, "right"))
    starts = np.column_stack(starts).ravel()
    counts = np.column_stack(ends).ravel() - starts
    total = int(counts.sum())
    a = np.repeat(np.repeat(here, len(rows) + 1), counts)
    b = np.repeat(starts - (np.cumsum(counts) - counts), counts) + np.arange(total)

    d2 = np.zeros(total)
    for c in range(pos.shape[1]):
        column = pos[order, c]  # contiguous, so the gathers below run faster
        d2 += (column[a] - column[b]) ** 2
    near = np.flatnonzero(d2 < float(radius) ** 2)
    i, j = order[a[near]], order[b[near]]
    return np.minimum(i, j), np.maximum(i, j), np.sqrt(d2[near])
