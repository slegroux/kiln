"""Neighbour search on a uniform grid, in numpy.

``pairs(pos, radius)`` finds every pair of agents closer than ``radius``. It drops the
agents into square (or cubic) cells one radius wide, so an agent's neighbours can only be
in its own cell or the cells around it. The agents are sorted by cell, with the cells of
a row (along the last axis) next to each other, so the three cells of a row hold one run
of sorted agents, found in a table of where each cell starts. Each agent is then checked
against the agents after it in its own cell, the next cell of its row, and the three
cells of every row after its own (one row in 2D, four in 3D): the rows before it check
it from their side, so each pair is looked at once. All of it runs on whole arrays, with
no Python loop over agents or cells.

Internal to ``kiln.agents``: ``Population.sense`` builds the grid once per step and the
steering functions reuse its pairs.
"""

from __future__ import annotations

import itertools

import numpy as np


def _empty() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.empty(0, np.intp), np.empty(0, np.intp), np.empty(0, np.float64)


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
    n, dim = pos.shape
    if n < 2:
        return _empty()
    columns = [np.ascontiguousarray(pos[:, c]) for c in range(dim)]  # faster to gather from
    if not all(np.isfinite(column).all() for column in columns):
        raise ValueError("positions must be finite to find neighbours")
    lo = np.array([column.min() for column in columns])
    with np.errstate(over="ignore"):  # a span past the largest float is caught below
        span = np.array([column.max() for column in columns]) - lo
    if not np.isfinite(span).all():
        raise ValueError("positions span more than a float can hold")

    # Cells one radius wide, padded by one cell on every side so that stepping to a cell
    # next to a real cell never wraps onto another one. A world so sparse that it would
    # have more cells than about four per agent gets wider cells: they find the same
    # pairs after checking a few more, and keep the table of cells small. Cells are a
    # hair wider than the radius, so that rounding can't put two points less than a
    # radius apart into cells two apart.
    size = float(radius) * (1 + 1e-6)
    while np.prod(np.floor(span / size) + 3) > 4 * n + 64:
        size *= 2.0
    extent = np.floor(span / size).astype(np.int64) + 3
    cells = int(np.prod(extent))
    strides = np.ones(dim, np.int64)
    for d in range(dim - 2, -1, -1):
        strides[d] = strides[d + 1] * extent[d + 1]
    keys = np.zeros(n, np.int64)
    for c, column in enumerate(columns):
        keys += (np.floor((column - lo[c]) / size).astype(np.int64) + 1) * strides[c]
    # Neighbour rows differ by -1, 0 or 1 cell along each axis but the last. Each stride
    # is more than twice the sum of the strides after it, so a row offset's key has the
    # sign of its first non-zero step: the positive ones are the rows after.
    steps = np.array(list(itertools.product((-1, 0, 1), repeat=dim - 1)), np.int64)
    rows = steps.reshape(3 ** (dim - 1), dim - 1) @ strides[:-1]
    rows = np.sort(rows[rows > 0])

    # Sorting small keys as uint16 takes numpy's radix sort, many times faster.
    order = np.argsort(keys.astype(np.uint16) if cells <= 2**16 else keys, kind="stable")
    keys = keys[order]
    start = np.zeros(cells + 1, np.int64)  # where each cell starts among the sorted agents
    np.cumsum(np.bincount(keys, minlength=cells), out=start[1:])

    # Each sorted agent's runs of sorted agents to check: from the next agent to the end
    # of the next cell in its row, then the three cells around it in each row after.
    here = np.arange(n)
    starts = [here + 1]
    ends = [start[keys + 2]]
    for row in rows:
        starts.append(start[keys + (row - 1)])
        ends.append(start[keys + (row + 2)])
    starts = np.column_stack(starts).ravel()
    counts = np.column_stack(ends).ravel() - starts
    total = int(counts.sum())
    a = np.repeat(np.repeat(here, len(rows) + 1), counts)
    b = np.repeat(starts - (np.cumsum(counts) - counts), counts) + np.arange(total)

    d2 = np.zeros(total)
    for column in columns:
        column = column[order]
        d2 += (column[a] - column[b]) ** 2
    near = np.flatnonzero(d2 < float(radius) ** 2)
    i, j = order[a[near]], order[b[near]]
    return np.minimum(i, j), np.maximum(i, j), np.sqrt(d2[near])
