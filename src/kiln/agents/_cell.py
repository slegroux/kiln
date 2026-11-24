"""A ``Field``'s grid read at one point, compiled: what ``agents.sniff`` and a step's
``food.sample(self.pos)`` both run.

The grid is read as ``kiln.agents.fields`` reads it: cell centres at ``(i + 0.5) * cell``,
bilinear between the four around a point, wrapped, or clamped to the outermost centres
when the edges are closed. ``values`` is a field's own array, ``(nx, ny)`` for one channel
or ``(nx, ny, channels)``; ``cell`` is the cell's width and height.

Each function is ``@numba.njit(inline="always")``, so the kernels that call them (the
array ``sniff``, ``Field.step``'s advection, an agent class's step) hold their code, and
none of them keeps a copy of its own. numba's cache of a kernel knows only the kernel's
own file, so the kernels of ``_sniff`` and ``_advect`` are named after this file's source
(``keyed``): after an edit here they miss the cache and compile again. An agent class's
step holds this file's source in its cache key (``_compile.fingerprint``).

This module imports numba, so only the compile path imports it.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import sys
import types
from collections.abc import Callable

import numba
import numpy as np
from numba.extending import overload

from kiln.agents import _aliases

_aliases.install()  # before any kernel compiles: numba deleted stores it couldn't see alias

TIE = 2.0  # what ``turn`` gives when the centre is the weakest: the caller's coin decides


def keyed(*modules: types.ModuleType) -> Callable:
    """Names a function for numba's cache after this file's source and ``modules``'.

    numba keys a cached kernel on its own file only, and code inlined into it from here
    (or from ``modules``) doesn't change that file: with their digest in its name, an
    edited source misses the cache instead of loading the kernel compiled from the old.
    ``_aliases``' source is in the digest too: a kernel built under another alias search
    may have lost stores.
    """
    sources = [inspect.getsource(m) for m in (sys.modules[__name__], _aliases, *modules)]
    digest = hashlib.sha1("".join(sources).encode()).hexdigest()[:12]

    def name(function: Callable) -> Callable:
        function.__qualname__ = f"{function.__qualname__}_{digest}"
        return function

    return name


@numba.njit(cache=True, inline="always")
def corners(u, v, nx, ny, wrap):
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


def channels(values):
    """How many channels the field's array holds: 1 for ``(nx, ny)``."""
    return 1 if values.ndim == 2 else values.shape[2]


@overload(channels, inline="always")
def _channels_compiled(values):
    if values.ndim == 2:
        return lambda values: 1
    return lambda values: values.shape[2]


def value(values, i, j, k):
    """Cell ``(i, j)``'s amount of channel ``k``; a field of one channel has only ``k`` 0."""
    return values[i, j] if values.ndim == 2 else values[i, j, k]


@overload(value, inline="always")
def _value_compiled(values, i, j, k):
    if values.ndim == 2:
        return lambda values, i, j, k: values[i, j]
    return lambda values, i, j, k: values[i, j, k]


@numba.njit(cache=True, inline="always")
def read(values, channel, x, y, cell, wrap):
    """The field's channel at ``(x, y)``, bilinear between cell centres."""
    nx, ny = values.shape[0], values.shape[1]
    i0, i1, j0, j1, fx, fy = corners(x / cell[0] - 0.5, y / cell[1] - 0.5, nx, ny, wrap)
    return (
        value(values, i0, j0, channel) * (1 - fx) * (1 - fy)
        + value(values, i1, j0, channel) * fx * (1 - fy)
        + value(values, i0, j1, channel) * (1 - fx) * fy
        + value(values, i1, j1, channel) * fx * fy
    )


@numba.njit(cache=True, inline="always")
def _slopes(values, channel, i, j, cell, wrap):
    """The central differences at cell ``(i, j)``, along x and y, as ``Field.gradient``.

    Across the edges, the neighbours are the diffusion's: wrapped, or with closed edges the
    edge cell itself in place of the missing one.
    """
    nx, ny = values.shape[0], values.shape[1]
    if wrap:
        before_i, after_i = (i - 1) % nx, (i + 1) % nx
        before_j, after_j = (j - 1) % ny, (j + 1) % ny
    else:
        before_i, after_i = max(i - 1, 0), min(i + 1, nx - 1)
        before_j, after_j = max(j - 1, 0), min(j + 1, ny - 1)
    gx = (value(values, after_i, j, channel) - value(values, before_i, j, channel)) / (2 * cell[0])
    gy = (value(values, i, after_j, channel) - value(values, i, before_j, channel)) / (2 * cell[1])
    return gx, gy


@numba.njit(cache=True, inline="always")
def slope(values, channel, x, y, cell, wrap):
    """The field's channel's slope at ``(x, y)``, ``(gx, gy)``: the cells' central
    differences, bilinear between cell centres."""
    nx, ny = values.shape[0], values.shape[1]
    i0, i1, j0, j1, fx, fy = corners(x / cell[0] - 0.5, y / cell[1] - 0.5, nx, ny, wrap)
    w00, w10, w01, w11 = (1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy
    ax, ay = _slopes(values, channel, i0, j0, cell, wrap)
    bx, by = _slopes(values, channel, i1, j0, cell, wrap)
    cx, cy = _slopes(values, channel, i0, j1, cell, wrap)
    dx, dy = _slopes(values, channel, i1, j1, cell, wrap)
    return ax * w00 + bx * w10 + cx * w01 + dx * w11, ay * w00 + by * w10 + cy * w01 + dy * w11


@numba.njit(cache=True, inline="always")
def turn(values, channel, x, y, vx, vy, reach, ca, sa, cell, wrap):
    """Which way ``agents.sniff`` turns an agent at ``(x, y)`` moving at ``(vx, vy)``.

    It reads the field ``reach`` ahead and ``angle`` to either side (its cosine and sine,
    ``ca`` and ``sa``) and gives 0.0 to keep the heading, 1.0 to turn right, -1.0 left, or
    ``TIE`` where the centre is the weakest, for the caller's coin. A still agent keeps
    its heading.
    """
    speed = math.sqrt(vx * vx + vy * vy)
    if not speed > 0:
        return 0.0
    hx, hy = reach * vx / speed, reach * vy / speed
    centre = read(values, channel, x + hx, y + hy, cell, wrap)
    left = read(values, channel, x + hx * ca + hy * sa, y - hx * sa + hy * ca, cell, wrap)
    right = read(values, channel, x + hx * ca - hy * sa, y + hx * sa + hy * ca, cell, wrap)
    # Equal to within rounding is equal: bilinear reads of a flat field differ by a few
    # ulps, which must not turn anyone.
    tol = 1e-9 * (abs(centre) + abs(left) + abs(right))
    if centre - left > tol and centre - right > tol:
        return 0.0
    if left - centre > tol and right - centre > tol:
        return TIE
    if right - left > tol:
        return 1.0
    if left - right > tol:
        return -1.0
    return 0.0


def sampled(values, x, y, cell, wrap):
    """The field at ``(x, y)``: a number, or for a field of channels an array of one each."""
    if values.ndim == 2:
        return read(values, 0, x, y, cell, wrap)
    return np.array([read(values, k, x, y, cell, wrap) for k in range(values.shape[2])])


@overload(sampled, inline="always")
def _sampled_compiled(values, x, y, cell, wrap):
    if values.ndim == 2:
        return lambda values, x, y, cell, wrap: read(values, 0, x, y, cell, wrap)

    def each(values, x, y, cell, wrap):
        out = np.empty(values.shape[2])
        for k in range(values.shape[2]):
            out[k] = read(values, k, x, y, cell, wrap)
        return out

    return each


def sloped(values, x, y, cell, wrap):
    """The field's slope at ``(x, y)``: ``(gx, gy)``, or for channels a (channels, 2) array."""
    if values.ndim == 2:
        return slope(values, 0, x, y, cell, wrap)
    return np.array([slope(values, k, x, y, cell, wrap) for k in range(values.shape[2])])


@overload(sloped, inline="always")
def _sloped_compiled(values, x, y, cell, wrap):
    if values.ndim == 2:
        return lambda values, x, y, cell, wrap: slope(values, 0, x, y, cell, wrap)

    def each(values, x, y, cell, wrap):
        out = np.empty((values.shape[2], 2))
        for k in range(values.shape[2]):
            out[k, 0], out[k, 1] = slope(values, k, x, y, cell, wrap)
        return out

    return each
