"""Neighbour search on a uniform grid, in numpy.

``pairs(pos, radius)`` finds every pair of agents closer than ``radius``. It drops the
agents into square (or cubic) cells one radius wide, so an agent's neighbours can only be
in its own cell or the cells around it. The agents are sorted by cell, with the cells of
a row (along the last axis) next to each other, so the three cells of a row hold one run
of sorted agents, found in a table of where each cell starts. A world with many more
cells than agents, such as one agent far from the rest, keeps only the cells that hold
agents, with each axis's gaps of empty cells shrunk to one, and finds a cell's start
among the sorted keys instead (``np.searchsorted``), so the work stays linear. That is for
a crowd in a much bigger world; agents spread evenly over a big world use wider cells and
the table, which is faster.

Each agent is then checked against the agents after it in its own cell, the next cell
of its row, and the three cells of every row after its own (one row in 2D, four in 3D):
the rows before it check it from their side, so each pair is looked at once. All of it
runs on whole arrays, with no Python loop over agents or cells.

Internal to ``kiln.agents``: ``Population.sense`` builds the grid once per step and the
steering functions reuse its pairs.
"""

from __future__ import annotations

import itertools

import numpy as np


def _empty() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.empty(0, np.intp), np.empty(0, np.intp), np.empty(0, np.float64)


# Wider cells are fine while the agents they hold have this many candidate pairs each or
# fewer; above it, cells one radius wide with a search for each cell are faster.
_CANDIDATES_PER_AGENT = 32


def _candidates(per_cell: np.ndarray, extent: np.ndarray) -> int:
    """About how many pairs a table of cells with ``per_cell`` agents each would check.

    Each cell's agents against the agents of the cells around it, from sums along each axis,
    without sorting or gathering anything.
    """
    near = per_cell.reshape(extent)
    for axis in range(len(extent)):  # the padding cells make room for the shorter result
        take = [slice(None)] * len(extent)
        take[axis] = slice(0, near.shape[axis] - 2)
        sums = near[tuple(take)].copy()
        for step in (1, 2):
            take[axis] = slice(step, near.shape[axis] - 2 + step)
            sums += near[tuple(take)]
        near = sums
    inner = per_cell.reshape(extent)[(slice(1, -1),) * len(extent)]
    return (int((inner * near).sum()) - int(per_cell.sum())) // 2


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
    # next to a real cell never wraps onto another one. Cells are a hair wider than the
    # radius, so that rounding can't put two points less than a radius apart into cells
    # two apart.
    size = float(radius) * (1 + 1e-6)
    narrow, wide = size, False

    def keys_of(places: list[np.ndarray], extent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        strides = np.ones(dim, np.int64)
        for d in range(dim - 2, -1, -1):
            strides[d] = strides[d + 1] * extent[d + 1]
        keys = np.zeros(n, np.int64)
        for c, place in enumerate(places):
            keys += (place + 1) * strides[c]
        return keys, strides

    # A table of every cell; if it has more than about four per agent (a big world and a
    # small radius), wider cells, which find the same pairs after checking a few more.
    while np.prod(np.floor(span / size) + 3) > 4 * n + 64:
        size *= 2.0
        wide = True
    extent = np.floor(span / size).astype(np.int64) + 3
    places = [
        np.floor((column - lo[c]) / size).astype(np.int64) for c, column in enumerate(columns)
    ]
    keys, strides = keys_of(places, extent)
    cells = int(np.prod(extent))
    sparse = False
    per_cell = np.bincount(keys, minlength=cells) if wide else None
    limit = _CANDIDATES_PER_AGENT * n
    # No cell has more than 3**dim / 2 times its square in candidates (a pair of cells
    # shares c_i * c_j <= (c_i**2 + c_j**2) / 2), which settles an even spread of agents.
    if (
        per_cell is not None
        and 3**dim * int(per_cell @ per_cell) > 2 * limit
        and _candidates(per_cell, extent) > limit
    ):
        # The agents crowd into a few of the wider cells, as when a few agents far from the
        # rest made the cells grow: every pair in a crowded cell is a candidate (501 MB at
        # 5,000 agents). The cells stay one radius wide instead; along each axis, a gap of
        # empty cells shrinks to one, which keeps cells next to each other next to each
        # other and the others apart, and the keys small. A cell's start is then found
        # among the sorted keys rather than in a table.
        sparse_places = []
        for c, column in enumerate(columns):
            cell, which = np.unique(np.floor((column - lo[c]) / narrow), return_inverse=True)
            steps = np.minimum(np.diff(cell), 2).astype(np.int64)
            sparse_places.append(np.concatenate([[0], np.cumsum(steps)])[which])
        sparse_extent = np.array([place.max() for place in sparse_places]) + 3
        # Else the keys would pass an int64, and the wider cells stay.
        if np.prod(sparse_extent.astype(np.float64)) <= 2.0**62:
            sparse, extent, cells = True, sparse_extent, int(np.prod(sparse_extent))
            keys, strides = keys_of(sparse_places, extent)

    # Neighbour rows differ by -1, 0 or 1 cell along each axis but the last. Each stride
    # is more than twice the sum of the strides after it, so a row offset's key has the
    # sign of its first non-zero step: the positive ones are the rows after.
    steps = np.array(list(itertools.product((-1, 0, 1), repeat=dim - 1)), np.int64)
    rows = steps.reshape(3 ** (dim - 1), dim - 1) @ strides[:-1]
    rows = np.sort(rows[rows > 0])

    # Sorting small keys as uint16 takes numpy's radix sort, many times faster.
    order = np.argsort(keys.astype(np.uint16) if cells <= 2**16 else keys, kind="stable")
    keys = keys[order]
    if sparse:  # where each cell starts among the sorted agents

        def start(key: np.ndarray) -> np.ndarray:
            return np.searchsorted(keys, key)
    else:
        table = np.zeros(cells + 1, np.int64)
        if per_cell is None:
            per_cell = np.bincount(keys, minlength=cells)
        np.cumsum(per_cell, out=table[1:])

        def start(key: np.ndarray) -> np.ndarray:
            return table[key]

    # Each sorted agent's runs of sorted agents to check: from the next agent to the end
    # of the next cell in its row, then the three cells around it in each row after.
    here = np.arange(n)
    starts = [here + 1]
    ends = [start(keys + 2)]
    for row in rows:
        starts.append(start(keys + (row - 1)))
        ends.append(start(keys + (row + 2)))
    starts = np.column_stack(starts).ravel()
    runs = np.column_stack(ends).ravel() - starts
    total = int(runs.sum())
    a = np.repeat(np.repeat(here, len(rows) + 1), runs)
    b = np.repeat(starts - (np.cumsum(runs) - runs), runs) + np.arange(total)

    d2 = np.zeros(total)
    for column in columns:
        column = column[order]
        d2 += (column[a] - column[b]) ** 2
    near = np.flatnonzero(d2 < float(radius) ** 2)
    i, j = order[a[near]], order[b[near]]
    return np.minimum(i, j), np.maximum(i, j), np.sqrt(d2[near])
