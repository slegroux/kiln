"""Carries a field's values on a flow, compiled: what ``Field.step(dt, flow=flow)`` runs.

Semi-Lagrangian advection: each cell centre looks back along the flow where it is, to
where its contents were ``dt`` seconds ago, and takes the values there, interpolated
bilinearly. It is stable for any ``dt``; the bilinear reads blur a little at every step.
Both grids are read as ``kiln.agents.fields`` reads them: cell centres at ``(i + 0.5) *
cell``, wrapped, or closed: the flow is clamped to the outermost centres, and the values
upstream of a closed wall read 0, so nothing flows in through it.

This module imports numba, so ``fields`` imports it at the first step with a flow, and
numba compiles it then (or loads it from its cache).
"""

from __future__ import annotations

import math

import numba


@numba.njit(cache=True, inline="always")
def _corners(u, v, nx, ny, wrap):
    """The cells round grid coordinates ``(u, v)`` and the weights toward the second ones."""
    if wrap:
        u, v = u - nx * math.floor(u / nx), v - ny * math.floor(v / ny)  # in range, however far
        fu, fv = math.floor(u), math.floor(v)
        i0, j0 = int(fu) % nx, int(fv) % ny
        return i0, (i0 + 1) % nx, j0, (j0 + 1) % ny, u - fu, v - fv
    u = min(max(u, 0.0), nx - 1.0)
    v = min(max(v, 0.0), ny - 1.0)
    fu = min(math.floor(u), max(nx - 2, 0))
    fv = min(math.floor(v), max(ny - 2, 0))
    i0, j0 = int(fu), int(fv)
    return i0, min(i0 + 1, nx - 1), j0, min(j0 + 1, ny - 1), u - fu, v - fv


@numba.njit(cache=True)
def _column(i, values, out, flow, flow_cell, flow_wrap, cell, wrap, dt, keep):
    """Writes into ``out`` the column ``i`` of cells: one backtrace and one set of
    weights per cell, applied to all the channels."""
    nx, ny, nc = values.shape
    fnx, fny = flow.shape[0], flow.shape[1]
    x = (i + 0.5) * cell[0]
    for j in range(ny):
        y = (j + 0.5) * cell[1]
        a0, a1, b0, b1, fx, fy = _corners(
            x / flow_cell[0] - 0.5, y / flow_cell[1] - 0.5, fnx, fny, flow_wrap
        )
        w00, w10 = (1 - fx) * (1 - fy), fx * (1 - fy)
        w01, w11 = (1 - fx) * fy, fx * fy
        vx = flow[a0, b0, 0] * w00 + flow[a1, b0, 0] * w10
        vx += flow[a0, b1, 0] * w01 + flow[a1, b1, 0] * w11
        vy = flow[a0, b0, 1] * w00 + flow[a1, b0, 1] * w10
        vy += flow[a0, b1, 1] * w01 + flow[a1, b1, 1] * w11
        # Where this cell's contents were dt seconds ago, in this grid's coordinates.
        u, v = i - vx * dt / cell[0], j - vy * dt / cell[1]
        if wrap:
            i0, i1, j0, j1, fx, fy = _corners(u, v, nx, ny, wrap)
            w00, w10 = (1 - fx) * (1 - fy), fx * (1 - fy)
            w01, w11 = (1 - fx) * fy, fx * fy
        else:
            # Beyond a closed wall there is nothing: those corners read 0, so no
            # inflow, and the cell fades toward 0 over the cell nearest the wall.
            u, v = min(max(u, -1.0), float(nx)), min(max(v, -1.0), float(ny))
            fu, fv = math.floor(u), math.floor(v)
            fx, fy = u - fu, v - fv
            i0, j0 = int(fu), int(fv)
            i1, j1 = i0 + 1, j0 + 1
            wx0 = (1 - fx) if 0 <= i0 < nx else 0.0
            wx1 = fx if 0 <= i1 < nx else 0.0
            wy0 = (1 - fy) if 0 <= j0 < ny else 0.0
            wy1 = fy if 0 <= j1 < ny else 0.0
            i0, i1 = min(max(i0, 0), nx - 1), min(max(i1, 0), nx - 1)
            j0, j1 = min(max(j0, 0), ny - 1), min(max(j1, 0), ny - 1)
            w00, w10, w01, w11 = wx0 * wy0, wx1 * wy0, wx0 * wy1, wx1 * wy1
        a00, a10, a01, a11 = w00 * keep, w10 * keep, w01 * keep, w11 * keep
        for k in range(nc):
            out[i, j, k] = (
                values[i0, j0, k] * a00
                + values[i1, j0, k] * a10
                + values[i0, j1, k] * a01
                + values[i1, j1, k] * a11
            )


@numba.njit(cache=True)
def advect(values, out, flow, flow_cell, flow_wrap, cell, wrap, dt, keep):
    """Writes into ``out`` the (nx, ny, c) ``values`` carried ``dt`` seconds on ``flow``,
    times ``keep``, serial.

    ``flow`` is the (fx, fy, 2) velocity on its own grid of ``flow_cell`` cells, read
    with its own edge (``flow_wrap``); ``values`` has ``cell`` cells and ``wrap``.
    """
    for i in range(values.shape[0]):
        _column(i, values, out, flow, flow_cell, flow_wrap, cell, wrap, dt, keep)
    return out


@numba.njit(cache=True, parallel=True)
def advect_parallel(values, out, flow, flow_cell, flow_wrap, cell, wrap, dt, keep):
    """``advect`` on all cores, a column of cells each: the same values.

    Not for two Python threads at once: macOS's workqueue layer aborts the process.
    """
    for i in numba.prange(values.shape[0]):
        _column(i, values, out, flow, flow_cell, flow_wrap, cell, wrap, dt, keep)
    return out
