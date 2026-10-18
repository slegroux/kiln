"""The stencil kernels of ``agents.Fluid``, compiled: advection, the cell-centre sync, curl.

``Fluid`` keeps its velocity on a staggered (MAC) grid of wrapping cells: ``u[i, j]`` is the
x-velocity on the left face of cell ``(i, j)``, at ``(i * cw, (j + 0.5) * ch)``, and
``v[i, j]`` the y-velocity on its top face, at ``((i + 0.5) * cw, j * ch)``. Positions in
these kernels are in cells: ``(x, y)`` is ``(X / cw, Y / ch)``, and a face array sits at
``(i + ox, j + oy)`` for its offset ``(ox, oy)``.

The kernels are serial: a ``parallel=True`` launch costs about 250 us on macOS's workqueue
layer, more than a 128 x 128 sweep. They give the same output for the same input.

This module imports numba, so ``fluid`` imports it at the first step, and numba compiles
it then (or loads it from its cache).
"""

from __future__ import annotations

import math

import numba


@numba.njit(cache=True, inline="always")
def _read(a, x, y):
    """``a`` at grid coordinates ``(x, y)`` wrapped, bilinear, and the least and greatest
    of the four values it blends."""
    nx, ny = a.shape
    fu, fv = math.floor(x), math.floor(y)
    fx, fy = x - fu, y - fv
    i0, j0 = int(fu % nx), int(fv % ny)  # in range before it is an index, however far
    i1, j1 = i0 + 1, j0 + 1
    if i1 == nx:
        i1 = 0
    if j1 == ny:
        j1 = 0
    a00, a10, a01, a11 = a[i0, j0], a[i1, j0], a[i0, j1], a[i1, j1]
    value = (a00 * (1 - fx) + a10 * fx) * (1 - fy) + (a01 * (1 - fx) + a11 * fx) * fy
    return value, min(min(a00, a10), min(a01, a11)), max(max(a00, a10), max(a01, a11))


@numba.njit(cache=True, inline="always")
def _back(u, v, x, y, sx, sy):
    """Where the point ``(x, y)`` was ``sx / sy`` cells of flow ago (negative: will be),
    by a midpoint (RK2) trace on the velocity ``u``, ``v``."""
    ux = _read(u, x, y - 0.5)[0]
    vy = _read(v, x - 0.5, y)[0]
    xm, ym = x - 0.5 * sx * ux, y - 0.5 * sy * vy
    ux = _read(u, xm, ym - 0.5)[0]
    vy = _read(v, xm - 0.5, ym)[0]
    return x - sx * ux, y - sy * vy


@numba.njit(cache=True)
def advect(src, fwd, out, u, v, ox, oy, sx, sy):
    """Writes into ``out`` the face array ``src`` (offset ``ox, oy``) carried on ``u``, ``v``.

    Limited MacCormack: a semi-Lagrangian step forward into ``fwd``, one back from it, and
    the error between the back step and ``src`` added half to ``fwd``, held within the
    values the backtrace read, so it sharpens without overshooting. ``sx = dt / cw`` and
    ``sy = dt / ch`` are the cells the flow moves in a step per unit velocity.
    """
    nx, ny = src.shape
    for i in range(nx):
        for j in range(ny):
            x, y = i + ox, j + oy
            xb, yb = _back(u, v, x, y, sx, sy)
            fwd[i, j] = _read(src, xb - ox, yb - oy)[0]
    for i in range(nx):
        for j in range(ny):
            x, y = i + ox, j + oy
            xb, yb = _back(u, v, x, y, sx, sy)
            xf, yf = _back(u, v, x, y, -sx, -sy)
            _, low, high = _read(src, xb - ox, yb - oy)
            back = _read(fwd, xf - ox, yf - oy)[0]
            out[i, j] = min(max(fwd[i, j] + 0.5 * (src[i, j] - back), low), high)


@numba.njit(cache=True)
def centre(u, v, out):
    """Writes the velocity at the cell centres into ``out`` (nx, ny, 2): the mean of a
    cell's two faces on each axis."""
    nx, ny = u.shape
    for i in range(nx):
        ip = i + 1 if i + 1 < nx else 0
        for j in range(ny):
            jp = j + 1 if j + 1 < ny else 0
            out[i, j, 0] = 0.5 * (u[i, j] + u[ip, j])
            out[i, j, 1] = 0.5 * (v[i, j] + v[i, jp])


@numba.njit(cache=True)
def faces(c, u, v, scale):
    """Adds ``scale * c`` (a cell-centre field, (nx, ny, 2)) to the faces: each face takes
    the mean of the two cells it lies between. The sum over the faces keeps the sum over
    the cells."""
    nx, ny = u.shape
    for i in range(nx):
        im = i - 1 if i > 0 else nx - 1
        for j in range(ny):
            jm = j - 1 if j > 0 else ny - 1
            u[i, j] += 0.5 * scale * (c[im, j, 0] + c[i, j, 0])
            v[i, j] += 0.5 * scale * (c[i, jm, 1] + c[i, j, 1])


@numba.njit(cache=True)
def curl(c, out, icx, icy):
    """Writes into ``out`` the curl ``dv/dx - du/dy`` of the centre field ``c`` (nx, ny, 2),
    by central differences, wrapped. ``icx`` and ``icy`` are ``1 / (2 * cell)``."""
    nx, ny = out.shape
    for i in range(nx):
        im, ip = (i - 1) % nx, (i + 1) % nx
        for j in range(ny):
            jm, jp = (j - 1) % ny, (j + 1) % ny
            out[i, j] = (c[ip, j, 1] - c[im, j, 1]) * icx - (c[i, jp, 0] - c[i, jm, 0]) * icy


@numba.njit(cache=True)
def confine(w, out, icx, icy, gain):
    """Writes into ``out`` (nx, ny, 2) the vorticity-confinement acceleration for the curl
    ``w``: ``gain * w`` along the direction that turns toward where ``|w|`` is greater,
    which puts back the swirl that advection smooths out."""
    nx, ny = w.shape
    for i in range(nx):
        im, ip = (i - 1) % nx, (i + 1) % nx
        for j in range(ny):
            jm, jp = (j - 1) % ny, (j + 1) % ny
            gx = (abs(w[ip, j]) - abs(w[im, j])) * icx
            gy = (abs(w[i, jp]) - abs(w[i, jm])) * icy
            norm = math.sqrt(gx * gx + gy * gy) + 1e-12
            out[i, j, 0] = gain * w[i, j] * gy / norm
            out[i, j, 1] = -gain * w[i, j] * gx / norm
