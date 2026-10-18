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
import numpy as np


@numba.njit(cache=True, inline="always")
def _read(a, x, y, wrap):
    """``a`` at grid coordinates ``(x, y)`` (wrapped, or clamped to the array), bilinear, and
    the least and greatest of the four values it blends."""
    mx, my = a.shape
    if wrap:
        fu, fv = math.floor(x), math.floor(y)
        fx, fy = x - fu, y - fv
        i0, j0 = int(fu % mx), int(fv % my)  # in range before it is an index, however far
        i1, j1 = i0 + 1, j0 + 1
        if i1 == mx:
            i1 = 0
        if j1 == my:
            j1 = 0
    else:
        x = min(max(x, 0.0), mx - 1.0)
        y = min(max(y, 0.0), my - 1.0)
        fu = min(math.floor(x), max(mx - 2, 0))
        fv = min(math.floor(y), max(my - 2, 0))
        fx, fy = x - fu, y - fv
        i0, j0 = int(fu), int(fv)
        i1, j1 = min(i0 + 1, mx - 1), min(j0 + 1, my - 1)
    a00, a10, a01, a11 = a[i0, j0], a[i1, j0], a[i0, j1], a[i1, j1]
    value = (a00 * (1 - fx) + a10 * fx) * (1 - fy) + (a01 * (1 - fx) + a11 * fx) * fy
    return value, min(min(a00, a10), min(a01, a11)), max(max(a00, a10), max(a01, a11))


@numba.njit(cache=True, inline="always")
def _back(u, v, x, y, sx, sy, wrap):
    """Where the point ``(x, y)`` was ``sx / sy`` cells of flow ago (negative: will be),
    by a midpoint (RK2) trace on the velocity ``u``, ``v``."""
    ux = _read(u, x, y - 0.5, wrap)[0]
    vy = _read(v, x - 0.5, y, wrap)[0]
    xm, ym = x - 0.5 * sx * ux, y - 0.5 * sy * vy
    ux = _read(u, xm, ym - 0.5, wrap)[0]
    vy = _read(v, xm - 0.5, ym, wrap)[0]
    return x - sx * ux, y - sy * vy


@numba.njit(cache=True)
def advect(src, fwd, out, u, v, ox, oy, sx, sy, wrap):
    """Writes into ``out`` the face array ``src`` (offset ``ox, oy``) carried on ``u``, ``v``.

    Limited MacCormack: a semi-Lagrangian step forward into ``fwd``, one back from it, and
    the error between the back step and ``src`` added half to ``fwd``, held within the
    values the backtrace read, so it sharpens without overshooting. ``sx = dt / cw`` and
    ``sy = dt / ch`` are the cells the flow moves in a step per unit velocity. With
    ``wrap`` False the arrays hold the walls' faces too, and a point traced past a wall is
    taken at the wall; the caller zeroes the wall faces afterwards.
    """
    mx, my = src.shape
    for i in range(mx):
        for j in range(my):
            x, y = i + ox, j + oy
            xb, yb = _back(u, v, x, y, sx, sy, wrap)
            fwd[i, j] = _read(src, xb - ox, yb - oy, wrap)[0]
    for i in range(mx):
        for j in range(my):
            x, y = i + ox, j + oy
            xb, yb = _back(u, v, x, y, sx, sy, wrap)
            xf, yf = _back(u, v, x, y, -sx, -sy, wrap)
            _, low, high = _read(src, xb - ox, yb - oy, wrap)
            back = _read(fwd, xf - ox, yf - oy, wrap)[0]
            out[i, j] = min(max(fwd[i, j] + 0.5 * (src[i, j] - back), low), high)


@numba.njit(cache=True)
def centre(u, v, out):
    """Writes the velocity at the cell centres into ``out`` (nx, ny, 2): the mean of a
    cell's two faces on each axis (wrapped arrays have one face per cell, closed ones one
    more, the far wall's)."""
    nx, ny = out.shape[0], out.shape[1]
    for i in range(nx):
        ip = i + 1 if i + 1 < u.shape[0] else 0
        for j in range(ny):
            jp = j + 1 if j + 1 < v.shape[1] else 0
            out[i, j, 0] = 0.5 * (u[i, j] + u[ip, j])
            out[i, j, 1] = 0.5 * (v[i, j] + v[i, jp])


@numba.njit(cache=True)
def faces(c, u, v, scale, wrap):
    """Adds ``scale * c`` (a cell-centre field, (nx, ny, 2)) to the faces: each face takes
    the mean of the two cells it lies between. The sum over the faces keeps the sum over
    the cells. A wall's faces (``wrap`` False) take nothing."""
    nx, ny = c.shape[0], c.shape[1]
    lo_i = 0 if wrap else 1
    lo_j = 0 if wrap else 1
    for i in range(lo_i, nx):
        im = i - 1 if i > 0 else nx - 1
        for j in range(ny):
            u[i, j] += 0.5 * scale * (c[im, j, 0] + c[i, j, 0])
    for i in range(nx):
        for j in range(lo_j, ny):
            jm = j - 1 if j > 0 else ny - 1
            v[i, j] += 0.5 * scale * (c[i, jm, 1] + c[i, j, 1])


@numba.njit(cache=True, inline="always")
def _around(i, n, wrap):
    """The cells before and after ``i`` and the number of cells between them: wrapped, or
    clamped at the walls (one-sided there)."""
    if wrap:
        return (i - 1) % n, (i + 1) % n, 2
    low, high = max(i - 1, 0), min(i + 1, n - 1)
    return low, high, high - low


@numba.njit(cache=True)
def curl(c, out, cw, ch, wrap):
    """Writes into ``out`` the curl ``dv/dx - du/dy`` of the centre field ``c`` (nx, ny, 2),
    by central differences (one-sided at a wall)."""
    nx, ny = out.shape
    for i in range(nx):
        im, ip, si = _around(i, nx, wrap)
        for j in range(ny):
            jm, jp, sj = _around(j, ny, wrap)
            out[i, j] = (c[ip, j, 1] - c[im, j, 1]) / (si * cw) - (c[i, jp, 0] - c[i, jm, 0]) / (
                sj * ch
            )


@numba.njit(cache=True)
def confine(w, out, cw, ch, gain, wrap):
    """Writes into ``out`` (nx, ny, 2) the vorticity-confinement acceleration for the curl
    ``w``: ``gain * w`` along the direction that turns toward where ``|w|`` is greater,
    which puts back the swirl that advection smooths out."""
    nx, ny = w.shape
    for i in range(nx):
        im, ip, si = _around(i, nx, wrap)
        for j in range(ny):
            jm, jp, sj = _around(j, ny, wrap)
            gx = (abs(w[ip, j]) - abs(w[im, j])) / (si * cw)
            gy = (abs(w[i, jp]) - abs(w[i, jm])) / (sj * ch)
            norm = math.sqrt(gx * gx + gy * gy) + 1e-12
            out[i, j, 0] = gain * w[i, j] * gy / norm
            out[i, j, 1] = -gain * w[i, j] * gx / norm


# Closed walls: the staggered arrays are (nx + 1, ny) for u and (nx, ny + 1) for v, whose
# outermost faces lie on the walls and stay 0.


@numba.njit(cache=True)
def diffuse(a, rx, ry, wall_x):
    """Backward-Euler diffusion of the face array ``a`` along x then y, in place.

    ``rx = nu * dt / cw**2`` and ``ry = nu * dt / ch**2``. Each line is a tridiagonal solve
    (Thomas), stable for any ``dt``. Along the axis the faces are normal to (``wall_x``
    True for u, along x; False for v, along y) the outermost faces are walls, held at 0;
    along the other axis the cells end at the wall with no flux (free-slip).
    """
    mx, my = a.shape
    n = max(mx, my)
    cp = np.empty(n)
    dp = np.empty(n)
    for axis in range(2):
        m = mx if axis == 0 else my
        r = rx if axis == 0 else ry
        fixed = wall_x if axis == 0 else not wall_x
        lines = my if axis == 0 else mx
        first = 1 if fixed else 0
        last = m - 1 if fixed else m  # the unknowns are first .. last - 1
        for line in range(lines):
            for k in range(first, last):
                diag = 1.0 + 2.0 * r
                if not fixed and (k == 0 or k == m - 1):
                    diag = 1.0 + r  # a wall with no flux: the missing neighbour is itself
                rhs = a[k, line] if axis == 0 else a[line, k]
                if k == first:
                    cp[k] = -r / diag
                    dp[k] = rhs / diag
                else:
                    den = diag + r * cp[k - 1]
                    cp[k] = -r / den
                    dp[k] = (rhs + r * dp[k - 1]) / den
            x = 0.0
            for k in range(last - 1, first - 1, -1):
                x = dp[k] - cp[k] * x
                if axis == 0:
                    a[k, line] = x
                else:
                    a[line, k] = x


@numba.njit(cache=True)
def divergence(u, v, out, icw, ich):
    """Writes into ``out`` (nx, ny) the divergence of the closed-wall faces ``u``, ``v``."""
    nx, ny = out.shape
    for i in range(nx):
        for j in range(ny):
            out[i, j] = (u[i + 1, j] - u[i, j]) * icw + (v[i, j + 1] - v[i, j]) * ich


@numba.njit(cache=True)
def subtract_gradient(u, v, p, icw, ich):
    """Subtracts the gradient of the pressure ``p`` from the faces; a wall's faces stay 0."""
    nx, ny = p.shape
    for i in range(1, nx):
        for j in range(ny):
            u[i, j] -= (p[i, j] - p[i - 1, j]) * icw
    for i in range(nx):
        for j in range(1, ny):
            v[i, j] -= (p[i, j] - p[i, j - 1]) * ich


@numba.njit(cache=True)
def smooth(p, b, wx, wy, color):
    """One red-black Gauss-Seidel sweep of the pressure equation ``sum w (p_nb - p) = b``
    with no flux through the walls; ``color`` 0 or 1 picks the cells to update."""
    nx, ny = p.shape
    for i in range(nx):
        for j in range((i + color) & 1, ny, 2):
            s = 0.0
            c = 0.0
            if i > 0:
                s += wx * p[i - 1, j]
                c += wx
            if i < nx - 1:
                s += wx * p[i + 1, j]
                c += wx
            if j > 0:
                s += wy * p[i, j - 1]
                c += wy
            if j < ny - 1:
                s += wy * p[i, j + 1]
                c += wy
            p[i, j] = (s - b[i, j]) / c


@numba.njit(cache=True)
def residual(p, b, wx, wy, r):
    """Writes into ``r`` what ``p`` leaves of ``b``: ``b - sum w (p_nb - p)``."""
    nx, ny = p.shape
    for i in range(nx):
        for j in range(ny):
            s = 0.0
            if i > 0:
                s += wx * (p[i - 1, j] - p[i, j])
            if i < nx - 1:
                s += wx * (p[i + 1, j] - p[i, j])
            if j > 0:
                s += wy * (p[i, j - 1] - p[i, j])
            if j < ny - 1:
                s += wy * (p[i, j + 1] - p[i, j])
            r[i, j] = b[i, j] - s


@numba.njit(cache=True)
def restrict(r, out):
    """Writes into ``out`` (half the size) the mean of each 2 x 2 block of ``r``."""
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = 0.25 * (
                r[2 * i, 2 * j]
                + r[2 * i + 1, 2 * j]
                + r[2 * i, 2 * j + 1]
                + r[2 * i + 1, 2 * j + 1]
            )


@numba.njit(cache=True)
def prolong_add(p, e):
    """Adds to ``p`` the coarse correction ``e`` (half the size), interpolated bilinearly."""
    mx, my = e.shape
    for i in range(p.shape[0]):
        ci = i >> 1
        ni = min(max(ci - 1 if i % 2 == 0 else ci + 1, 0), mx - 1)
        for j in range(p.shape[1]):
            cj = j >> 1
            nj = min(max(cj - 1 if j % 2 == 0 else cj + 1, 0), my - 1)
            p[i, j] += (9.0 * e[ci, cj] + 3.0 * e[ni, cj] + 3.0 * e[ci, nj] + e[ni, nj]) / 16.0


@numba.njit(cache=True)
def norm2(a):
    """The sum of squares of ``a``, in a fixed order."""
    total = 0.0
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            total += a[i, j] * a[i, j]
    return total
