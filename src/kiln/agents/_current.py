"""A ``FlowField``'s current, compiled: what ``FlowField._flow_now`` runs.

The same maths as the numpy version it replaced: a stream function of two octaves of
``kiln.signed_noise`` on the cells' corners (four blended copies when the edges wrap, ramps
to the walls when closed), the curl of it at the cell centres, and a soft cap on the speed.
The 3D simplex noise is ``kiln.math._noise3`` written for numba. The stream function is
the cost (up to eight noise evaluations per corner when wrapping), so a grid of about 2,500
corners or more computes it on all cores.

This module imports numba, so ``fields`` imports it at the first current, and numba
compiles it then (or loads it from its cache).
"""

from __future__ import annotations

import math

import numba

from kiln.math import _PERM_NP

_PERM = _PERM_NP
_F3 = 1.0 / 3.0
_G3 = 1.0 / 6.0


@numba.njit(cache=True, inline="always")
def _grad3(h, x, y, z):
    h &= 15
    u = x if h < 8 else y
    v = y if h < 4 else (x if h == 12 or h == 14 else z)
    return (-u if h & 1 else u) + (-v if h & 2 else v)


@numba.njit(cache=True)
def _noise3(x, y, z):
    """Simplex noise in [-1, 1], as ``kiln.signed_noise(x, y, z)``."""
    s = (x + y + z) * _F3
    i = math.floor(x + s)
    j = math.floor(y + s)
    k = math.floor(z + s)
    t = (i + j + k) * _G3
    x0 = x - (i - t)
    y0 = y - (j - t)
    z0 = z - (k - t)
    if x0 >= y0:
        if y0 >= z0:
            i1, j1, k1, i2, j2, k2 = 1, 0, 0, 1, 1, 0
        elif x0 >= z0:
            i1, j1, k1, i2, j2, k2 = 1, 0, 0, 1, 0, 1
        else:
            i1, j1, k1, i2, j2, k2 = 0, 0, 1, 1, 0, 1
    elif y0 < z0:
        i1, j1, k1, i2, j2, k2 = 0, 0, 1, 0, 1, 1
    elif x0 < z0:
        i1, j1, k1, i2, j2, k2 = 0, 1, 0, 0, 1, 1
    else:
        i1, j1, k1, i2, j2, k2 = 0, 1, 0, 1, 1, 0
    x1, y1, z1 = x0 - i1 + _G3, y0 - j1 + _G3, z0 - k1 + _G3
    x2, y2, z2 = x0 - i2 + 2.0 * _G3, y0 - j2 + 2.0 * _G3, z0 - k2 + 2.0 * _G3
    x3, y3, z3 = x0 - 1.0 + 3.0 * _G3, y0 - 1.0 + 3.0 * _G3, z0 - 1.0 + 3.0 * _G3
    ii = i & 255
    jj = j & 255
    kk = k & 255
    n = 0.0
    t0 = 0.6 - x0 * x0 - y0 * y0 - z0 * z0
    if t0 > 0.0:
        t0 *= t0
        n += t0 * t0 * _grad3(_PERM[ii + _PERM[jj + _PERM[kk]]], x0, y0, z0)
    t1 = 0.6 - x1 * x1 - y1 * y1 - z1 * z1
    if t1 > 0.0:
        t1 *= t1
        n += t1 * t1 * _grad3(_PERM[ii + i1 + _PERM[jj + j1 + _PERM[kk + k1]]], x1, y1, z1)
    t2 = 0.6 - x2 * x2 - y2 * y2 - z2 * z2
    if t2 > 0.0:
        t2 *= t2
        n += t2 * t2 * _grad3(_PERM[ii + i2 + _PERM[jj + j2 + _PERM[kk + k2]]], x2, y2, z2)
    t3 = 0.6 - x3 * x3 - y3 * y3 - z3 * z3
    if t3 > 0.0:
        t3 *= t3
        n += t3 * t3 * _grad3(_PERM[ii + 1 + _PERM[jj + 1 + _PERM[kk + 1]]], x3, y3, z3)
    return 32.0 * n


@numba.njit(cache=True, inline="always")
def _octaves(x, y, k, t):
    """The two octaves of noise at ``(x, y)``, for the eddy size ``1 / k`` and time ``t``."""
    return _noise3(x * k, y * k, 0.025 * t) + 0.4 * _noise3(
        2.3 * k * x + 7.1, 2.3 * k * y, 0.06 * t
    )


@numba.njit(cache=True, inline="always")
def _ramp(d, wall):
    s = min(max(d / wall, 0.0), 1.0) if wall > 0 else 1.0
    return s * s * (3.0 - 2.0 * s)


@numba.njit(cache=True, inline="always")
def _column(psi, i, cw, ch, w, h, t, scale, speed, wall, push, wrap):
    """Writes into ``psi`` the stream function on the corners of column ``i``."""
    ny = psi.shape[1] - 1
    k = 1.0 / scale
    x = i * cw
    for j in range(ny + 1):
        y = j * ch
        if wrap:
            u, v = x / w, y / h
            u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)  # flat at the edges: no kink
            value = (
                _octaves(x, y, k, t) * (1 - u) * (1 - v)
                + _octaves(x - w, y, k, t) * u * (1 - v)
                + _octaves(x, y - h, k, t) * (1 - u) * v
                + _octaves(x - w, y - h, k, t) * u * v
            ) * (speed * scale)
            # Averaging noises weakens them: as strong in the middle as at the edges.
            psi[i, j] = value / math.sqrt(((1 - u) ** 2 + u**2) * ((1 - v) ** 2 + v**2))
        else:
            value = _octaves(x, y, k, t) * (speed * scale) + push * (y - h / 2)
            psi[i, j] = (
                value * _ramp(x, wall) * _ramp(w - x, wall) * _ramp(y, wall) * _ramp(h - y, wall)
            )


@numba.njit(cache=True)
def stream(psi, cell, extent, t, scale, speed, wall, push, wrap):
    """The stream function on the cell corners (nx + 1, ny + 1), serial."""
    for i in range(psi.shape[0]):
        _column(psi, i, cell[0], cell[1], extent[0], extent[1], t, scale, speed, wall, push, wrap)


@numba.njit(cache=True, parallel=True)
def stream_parallel(psi, cell, extent, t, scale, speed, wall, push, wrap):
    """``stream`` on all cores, a column of corners each: the same values, in any order.

    Not for two Python threads at once: macOS's workqueue layer aborts the process.
    """
    for i in numba.prange(psi.shape[0]):
        _column(psi, i, cell[0], cell[1], extent[0], extent[1], t, scale, speed, wall, push, wrap)


@numba.njit(cache=True)
def curl(flow, psi, cell, cap, push, wrap):
    """Writes into ``flow`` (nx, ny, 2) the curl of the stream function ``psi`` at the cell
    centres, plus the sideways ``push`` when wrapping, softly capped at ``cap``."""
    nx, ny = flow.shape[0], flow.shape[1]
    cw, ch = cell[0], cell[1]
    for i in range(nx):
        for j in range(ny):
            fx = (psi[i, j + 1] + psi[i + 1, j + 1] - psi[i, j] - psi[i + 1, j]) / (2 * ch)
            fy = -(psi[i + 1, j] + psi[i + 1, j + 1] - psi[i, j] - psi[i, j + 1]) / (2 * cw)
            if wrap:
                fx += push
            fast = math.sqrt(fx * fx + fy * fy) / cap
            damp = math.sqrt(1.0 + fast * fast)
            flow[i, j, 0] = fx / damp
            flow[i, j, 1] = fy / damp
