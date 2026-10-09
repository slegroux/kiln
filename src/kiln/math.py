"""Random numbers, simplex noise and number helpers, named after openFrameworks' ofMath.

Noise is Stefan Gustavson's public-domain simplex noise (the algorithm oF's
ofNoise uses) in one to four dimensions. Every ``noise`` call accepts plain
floats, or numpy arrays of any common shape, in which case it returns an array
of the same shape computed with numpy instead of a Python loop.
"""

import math as _math
import random as _random

import numpy as np

_rng = _random.Random()

# A float or a numpy array of floats.
Arr = float | np.ndarray


# --- random -----------------------------------------------------------------


def random(a: float, b: float | None = None) -> float:
    """Returns a random float. Equivalent to ofRandom.

    ``random(max)`` returns a value in [0, max). ``random(min, max)`` returns a
    value in [min, max).

    Args:
        a: The upper bound, or the lower bound when ``b`` is given.
        b: The upper bound, when ``a`` is the lower bound.

    Returns:
        A uniformly distributed float.
    """
    if b is None:
        return _rng.uniform(0.0, a)
    return _rng.uniform(a, b)


def random_uniform(low: float = 0.0, high: float = 1.0) -> float:
    """Returns a uniformly distributed random float in [low, high]. Equivalent to ofRandomuf.

    With no arguments it is ofRandomuf, a value in [0, 1]; ``random_uniform(-1)``
    is ofRandomf.

    Args:
        low: Lower bound.
        high: Upper bound.

    Returns:
        A uniformly distributed float.
    """
    return _rng.uniform(low, high)


def seed_random(seed: int) -> None:
    """Seeds the random generator, making ``random`` calls repeatable. Equivalent to ofSeedRandom.

    Args:
        seed: The seed.
    """
    _rng.seed(seed)


def random_gaussian(mean: float = 0.0, std_dev: float = 1.0) -> float:
    """Returns a normally distributed random float. Kiln-specific, no oF equivalent.

    Args:
        mean: The mean.
        std_dev: The standard deviation.

    Returns:
        A float drawn from a normal distribution.
    """
    return _rng.gauss(mean, std_dev)


# --- simplex noise ----------------------------------------------------------

_PERM_BASE = (
    151, 160, 137, 91, 90, 15, 131, 13, 201, 95, 96, 53, 194, 233, 7, 225, 140, 36, 103, 30,
    69, 142, 8, 99, 37, 240, 21, 10, 23, 190, 6, 148, 247, 120, 234, 75, 0, 26, 197, 62, 94,
    252, 219, 203, 117, 35, 11, 32, 57, 177, 33, 88, 237, 149, 56, 87, 174, 20, 125, 136, 171,
    168, 68, 175, 74, 165, 71, 134, 139, 48, 27, 166, 77, 146, 158, 231, 83, 111, 229, 122, 60,
    211, 133, 230, 220, 105, 92, 41, 55, 46, 245, 40, 244, 102, 143, 54, 65, 25, 63, 161, 1,
    216, 80, 73, 209, 76, 132, 187, 208, 89, 18, 169, 200, 196, 135, 130, 116, 188, 159, 86,
    164, 100, 109, 198, 173, 186, 3, 64, 52, 217, 226, 250, 124, 123, 5, 202, 38, 147, 118,
    126, 255, 82, 85, 212, 207, 206, 59, 227, 47, 16, 58, 17, 182, 189, 28, 42, 223, 183, 170,
    213, 119, 248, 152, 2, 44, 154, 163, 70, 221, 153, 101, 155, 167, 43, 172, 9, 129, 22, 39,
    253, 19, 98, 108, 110, 79, 113, 224, 232, 178, 185, 112, 104, 218, 246, 97, 228, 251, 34,
    242, 193, 238, 210, 144, 12, 191, 179, 162, 241, 81, 51, 145, 235, 249, 14, 239, 107, 49,
    192, 214, 31, 181, 199, 106, 157, 184, 84, 204, 176, 115, 121, 50, 45, 127, 4, 150, 254,
    138, 236, 205, 93, 222, 114, 67, 29, 24, 72, 243, 141, 128, 195, 78, 66, 215, 61, 156, 180,
)  # fmt: skip
_PERM = _PERM_BASE * 2
_PERM_NP = np.array(_PERM, dtype=np.int64)

_F2 = 0.366025403  # (sqrt(3) - 1) / 2
_G2 = 0.211324865  # (3 - sqrt(3)) / 6
_F3 = 1.0 / 3.0
_G3 = 1.0 / 6.0
_F4 = 0.309016994  # (sqrt(5) - 1) / 4
_G4 = 0.138196601  # (5 - sqrt(5)) / 20


def _grad1(h, x):
    h &= 15
    g = 1.0 + (h & 7)
    return (-g if h & 8 else g) * x


def _grad2(h, x, y):
    h &= 7
    u, v = (x, y) if h < 4 else (y, x)
    return (-u if h & 1 else u) + (-2.0 * v if h & 2 else 2.0 * v)


def _grad3(h, x, y, z):
    h &= 15
    u = x if h < 8 else y
    v = y if h < 4 else (x if h == 12 or h == 14 else z)
    return (-u if h & 1 else u) + (-v if h & 2 else v)


def _grad4(h, x, y, z, t):
    h &= 31
    u = x if h < 24 else y
    v = y if h < 16 else z
    w = z if h < 8 else t
    return (-u if h & 1 else u) + (-v if h & 2 else v) + (-w if h & 4 else w)


def _noise1(x):
    i0 = _math.floor(x)
    x0 = x - i0
    x1 = x0 - 1.0
    i0 &= 255
    t0 = 1.0 - x0 * x0
    t0 *= t0
    t1 = 1.0 - x1 * x1
    t1 *= t1
    n0 = t0 * t0 * _grad1(_PERM[i0], x0)
    n1 = t1 * t1 * _grad1(_PERM[i0 + 1], x1)
    return 0.395 * (n0 + n1)


def _noise2(x, y):
    s = (x + y) * _F2
    i = _math.floor(x + s)
    j = _math.floor(y + s)
    t = (i + j) * _G2
    x0 = x - (i - t)
    y0 = y - (j - t)
    i1, j1 = (1, 0) if x0 > y0 else (0, 1)
    x1 = x0 - i1 + _G2
    y1 = y0 - j1 + _G2
    x2 = x0 - 1.0 + 2.0 * _G2
    y2 = y0 - 1.0 + 2.0 * _G2
    ii = i & 255
    jj = j & 255
    n = 0.0
    t0 = 0.5 - x0 * x0 - y0 * y0
    if t0 > 0.0:
        t0 *= t0
        n += t0 * t0 * _grad2(_PERM[ii + _PERM[jj]], x0, y0)
    t1 = 0.5 - x1 * x1 - y1 * y1
    if t1 > 0.0:
        t1 *= t1
        n += t1 * t1 * _grad2(_PERM[ii + i1 + _PERM[jj + j1]], x1, y1)
    t2 = 0.5 - x2 * x2 - y2 * y2
    if t2 > 0.0:
        t2 *= t2
        n += t2 * t2 * _grad2(_PERM[ii + 1 + _PERM[jj + 1]], x2, y2)
    return 45.23065 * n


def _noise3(x, y, z):
    s = (x + y + z) * _F3
    i = _math.floor(x + s)
    j = _math.floor(y + s)
    k = _math.floor(z + s)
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
    x1 = x0 - i1 + _G3
    y1 = y0 - j1 + _G3
    z1 = z0 - k1 + _G3
    x2 = x0 - i2 + 2.0 * _G3
    y2 = y0 - j2 + 2.0 * _G3
    z2 = z0 - k2 + 2.0 * _G3
    x3 = x0 - 1.0 + 3.0 * _G3
    y3 = y0 - 1.0 + 3.0 * _G3
    z3 = z0 - 1.0 + 3.0 * _G3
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


def _noise4(x, y, z, w):
    s = (x + y + z + w) * _F4
    i = _math.floor(x + s)
    j = _math.floor(y + s)
    k = _math.floor(z + s)
    m = _math.floor(w + s)
    t = (i + j + k + m) * _G4
    x0 = x - (i - t)
    y0 = y - (j - t)
    z0 = z - (k - t)
    w0 = w - (m - t)
    # Rank each coordinate by how many others it exceeds; this is the order in
    # which the simplex walks the axes (Gustavson's lookup table, computed).
    c1, c2, c3 = x0 > y0, x0 > z0, y0 > z0
    c4, c5, c6 = x0 > w0, y0 > w0, z0 > w0
    rx = c1 + c2 + c4
    ry = (not c1) + c3 + c5
    rz = (not c2) + (not c3) + c6
    rw = (not c4) + (not c5) + (not c6)
    i1, j1, k1, l1 = rx >= 3, ry >= 3, rz >= 3, rw >= 3
    i2, j2, k2, l2 = rx >= 2, ry >= 2, rz >= 2, rw >= 2
    i3, j3, k3, l3 = rx >= 1, ry >= 1, rz >= 1, rw >= 1
    ii = i & 255
    jj = j & 255
    kk = k & 255
    ll = m & 255
    corners = (
        (x0, y0, z0, w0, 0, 0, 0, 0),
        (x0 - i1 + _G4, y0 - j1 + _G4, z0 - k1 + _G4, w0 - l1 + _G4, i1, j1, k1, l1),
        (
            x0 - i2 + 2.0 * _G4,
            y0 - j2 + 2.0 * _G4,
            z0 - k2 + 2.0 * _G4,
            w0 - l2 + 2.0 * _G4,
            i2,
            j2,
            k2,
            l2,
        ),
        (
            x0 - i3 + 3.0 * _G4,
            y0 - j3 + 3.0 * _G4,
            z0 - k3 + 3.0 * _G4,
            w0 - l3 + 3.0 * _G4,
            i3,
            j3,
            k3,
            l3,
        ),
        (
            x0 - 1.0 + 4.0 * _G4,
            y0 - 1.0 + 4.0 * _G4,
            z0 - 1.0 + 4.0 * _G4,
            w0 - 1.0 + 4.0 * _G4,
            1,
            1,
            1,
            1,
        ),
    )
    n = 0.0
    for cx, cy, cz, cw, di, dj, dk, dl in corners:
        tc = 0.6 - cx * cx - cy * cy - cz * cz - cw * cw
        if tc > 0.0:
            tc *= tc
            h = _PERM[ii + di + _PERM[jj + dj + _PERM[kk + dk + _PERM[ll + dl]]]]
            n += tc * tc * _grad4(h, cx, cy, cz, cw)
    return 62.77772 * n


# --- numpy versions (same arithmetic, element-wise) -------------------------


def _vgrad1(h, x):
    h = h & 15
    g = 1.0 + (h & 7)
    return np.where(h & 8, -g, g) * x


def _vgrad2(h, x, y):
    h = h & 7
    lo = h < 4
    u = np.where(lo, x, y)
    v = np.where(lo, y, x)
    return np.where(h & 1, -u, u) + np.where(h & 2, -2.0 * v, 2.0 * v)


def _vgrad3(h, x, y, z):
    h = h & 15
    u = np.where(h < 8, x, y)
    v = np.where(h < 4, y, np.where((h == 12) | (h == 14), x, z))
    return np.where(h & 1, -u, u) + np.where(h & 2, -v, v)


def _vgrad4(h, x, y, z, t):
    h = h & 31
    u = np.where(h < 24, x, y)
    v = np.where(h < 16, y, z)
    w = np.where(h < 8, z, t)
    return np.where(h & 1, -u, u) + np.where(h & 2, -v, v) + np.where(h & 4, -w, w)


def _vcontrib(t, h_fn):
    """Corner contribution: (max(t, 0))^4 times the gradient, zero where t <= 0."""
    t = np.maximum(t, 0.0)
    t *= t
    return t * t * h_fn


def _vnoise1(x):
    i0 = np.floor(x)
    x0 = x - i0
    x1 = x0 - 1.0
    i0 = i0.astype(np.int64) & 255
    t0 = 1.0 - x0 * x0
    t1 = 1.0 - x1 * x1
    n0 = (t0 * t0) ** 2 * _vgrad1(_PERM_NP[i0], x0)
    n1 = (t1 * t1) ** 2 * _vgrad1(_PERM_NP[i0 + 1], x1)
    return 0.395 * (n0 + n1)


def _vnoise2(x, y):
    s = (x + y) * _F2
    fi = np.floor(x + s)
    fj = np.floor(y + s)
    t = (fi + fj) * _G2
    x0 = x - (fi - t)
    y0 = y - (fj - t)
    first = x0 > y0
    i1 = first.astype(np.int64)
    j1 = 1 - i1
    x1 = x0 - i1 + _G2
    y1 = y0 - j1 + _G2
    x2 = x0 - 1.0 + 2.0 * _G2
    y2 = y0 - 1.0 + 2.0 * _G2
    ii = fi.astype(np.int64) & 255
    jj = fj.astype(np.int64) & 255
    p = _PERM_NP
    g0 = _vgrad2(p[ii + p[jj]], x0, y0)
    g1 = _vgrad2(p[ii + i1 + p[jj + j1]], x1, y1)
    g2 = _vgrad2(p[ii + 1 + p[jj + 1]], x2, y2)
    n = (
        _vcontrib(0.5 - x0 * x0 - y0 * y0, g0)
        + _vcontrib(0.5 - x1 * x1 - y1 * y1, g1)
        + _vcontrib(0.5 - x2 * x2 - y2 * y2, g2)
    )
    return 45.23065 * n


def _vnoise3(x, y, z):
    s = (x + y + z) * _F3
    fi = np.floor(x + s)
    fj = np.floor(y + s)
    fk = np.floor(z + s)
    t = (fi + fj + fk) * _G3
    x0 = x - (fi - t)
    y0 = y - (fj - t)
    z0 = z - (fk - t)
    xy, yz, xz = x0 >= y0, y0 >= z0, x0 >= z0
    # Which of the six simplices we are in (same decision tree as the scalar version).
    nxy, nyz, nxz = ~xy, ~yz, ~xz
    ca = xy & yz  # corners (1,0,0), (1,1,0)
    cb = xy & nyz & xz  # (1,0,0), (1,0,1)
    cc = xy & nyz & nxz  # (0,0,1), (1,0,1)
    ce = nxy & nyz  # (0,0,1), (0,1,1)
    cf = nxy & yz & nxz  # (0,1,0), (0,1,1)
    cg = nxy & yz & xz  # (0,1,0), (1,1,0)
    i1 = (ca | cb).astype(np.int64)
    j1 = (cf | cg).astype(np.int64)
    k1 = (cc | ce).astype(np.int64)
    i2 = (ca | cb | cc | cg).astype(np.int64)
    j2 = (ca | ce | cf | cg).astype(np.int64)
    k2 = (cb | cc | ce | cf).astype(np.int64)
    x1, y1, z1 = x0 - i1 + _G3, y0 - j1 + _G3, z0 - k1 + _G3
    x2, y2, z2 = x0 - i2 + 2.0 * _G3, y0 - j2 + 2.0 * _G3, z0 - k2 + 2.0 * _G3
    x3, y3, z3 = x0 - 1.0 + 3.0 * _G3, y0 - 1.0 + 3.0 * _G3, z0 - 1.0 + 3.0 * _G3
    ii = fi.astype(np.int64) & 255
    jj = fj.astype(np.int64) & 255
    kk = fk.astype(np.int64) & 255
    p = _PERM_NP
    g0 = _vgrad3(p[ii + p[jj + p[kk]]], x0, y0, z0)
    g1 = _vgrad3(p[ii + i1 + p[jj + j1 + p[kk + k1]]], x1, y1, z1)
    g2 = _vgrad3(p[ii + i2 + p[jj + j2 + p[kk + k2]]], x2, y2, z2)
    g3 = _vgrad3(p[ii + 1 + p[jj + 1 + p[kk + 1]]], x3, y3, z3)
    n = (
        _vcontrib(0.6 - x0 * x0 - y0 * y0 - z0 * z0, g0)
        + _vcontrib(0.6 - x1 * x1 - y1 * y1 - z1 * z1, g1)
        + _vcontrib(0.6 - x2 * x2 - y2 * y2 - z2 * z2, g2)
        + _vcontrib(0.6 - x3 * x3 - y3 * y3 - z3 * z3, g3)
    )
    return 32.0 * n


def _vnoise4(x, y, z, w):
    s = (x + y + z + w) * _F4
    fi = np.floor(x + s)
    fj = np.floor(y + s)
    fk = np.floor(z + s)
    fl = np.floor(w + s)
    t = (fi + fj + fk + fl) * _G4
    x0, y0, z0, w0 = x - (fi - t), y - (fj - t), z - (fk - t), w - (fl - t)
    c1, c2, c3 = (x0 > y0).astype(np.int64), (x0 > z0).astype(np.int64), (y0 > z0).astype(np.int64)
    c4, c5, c6 = (x0 > w0).astype(np.int64), (y0 > w0).astype(np.int64), (z0 > w0).astype(np.int64)
    rx = c1 + c2 + c4
    ry = (1 - c1) + c3 + c5
    rz = (1 - c2) + (1 - c3) + c6
    rw = (1 - c4) + (1 - c5) + (1 - c6)
    ii = fi.astype(np.int64) & 255
    jj = fj.astype(np.int64) & 255
    kk = fk.astype(np.int64) & 255
    ll = fl.astype(np.int64) & 255
    p = _PERM_NP
    n = 0.0
    for level in (0, 1, 2, 3, 4):
        if level == 0:
            di = dj = dk = dl = 0
            off = 0.0
        elif level == 4:
            di = dj = dk = dl = 1
            off = 4.0 * _G4
        else:
            di = (rx >= 4 - level).astype(np.int64)
            dj = (ry >= 4 - level).astype(np.int64)
            dk = (rz >= 4 - level).astype(np.int64)
            dl = (rw >= 4 - level).astype(np.int64)
            off = level * _G4
        cx, cy, cz, cw = x0 - di + off, y0 - dj + off, z0 - dk + off, w0 - dl + off
        h = p[ii + di + p[jj + dj + p[kk + dk + p[ll + dl]]]]
        n = n + _vcontrib(0.6 - cx * cx - cy * cy - cz * cz - cw * cw, _vgrad4(h, cx, cy, cz, cw))
    return 62.77772 * n


def signed_noise(x: Arr, y: Arr | None = None, z: Arr | None = None, w: Arr | None = None) -> Arr:
    """Returns simplex noise in [-1, 1] at a 1D to 4D position. Equivalent to ofSignedNoise.

    The dimension is the number of coordinates given. Pass floats for a float
    back, or numpy arrays (any shape; they are broadcast together) for an
    array back with the same values as the scalar version, to within 1e-6.
    The result is deterministic and continuous.

    Args:
        x: First coordinate.
        y: Second coordinate, for 2D noise and up.
        z: Third coordinate, for 3D noise and up.
        w: Fourth coordinate, for 4D noise.

    Returns:
        The noise value, a float or an ndarray.
    """
    coords = [c for c in (x, y, z, w) if c is not None]
    if any(isinstance(c, np.ndarray) for c in coords):
        arrays = [np.asarray(c, dtype=np.float64) for c in np.broadcast_arrays(*coords)]
        out = (_vnoise1, _vnoise2, _vnoise3, _vnoise4)[len(coords) - 1](*arrays)
        return np.clip(out, -1.0, 1.0)
    out = (_noise1, _noise2, _noise3, _noise4)[len(coords) - 1](*(float(c) for c in coords))
    return max(-1.0, min(1.0, out))


def noise(x: Arr, y: Arr | None = None, z: Arr | None = None, w: Arr | None = None) -> Arr:
    """Returns simplex noise in [0, 1] at a 1D to 4D position. Equivalent to ofNoise.

    The dimension is the number of coordinates given. Pass floats for a float
    back, or numpy arrays (any shape; they are broadcast together) for an
    array back with the same values as the scalar version, to within 1e-6.
    Nearby inputs give nearby outputs, so scaling the coordinates sets the
    feature size: ``noise(x * 0.01)`` is smooth over about a hundred units.

    Args:
        x: First coordinate.
        y: Second coordinate, for 2D noise and up.
        z: Third coordinate, for 3D noise and up.
        w: Fourth coordinate, for 4D noise.

    Returns:
        The noise value, a float or an ndarray.
    """
    return signed_noise(x, y, z, w) * 0.5 + 0.5


# --- helpers ----------------------------------------------------------------

_EPSILON = 1.1920929e-07  # FLT_EPSILON, as in oF


def map(  # noqa: A001
    value: Arr, in_min: float, in_max: float, out_min: float, out_max: float, clamp: bool = False
) -> Arr:
    """Maps a value from one range to another. Equivalent to ofMap.

    This shadows the builtin ``map`` only inside the kiln namespace. Works on
    numpy arrays too when ``clamp`` is False; with ``clamp`` use scalars.

    Args:
        value: The value to map.
        in_min: Lower end of the input range.
        in_max: Upper end of the input range.
        out_min: Lower end of the output range.
        out_max: Upper end of the output range. May be below ``out_min``.
        clamp: Keep the result between ``out_min`` and ``out_max``.

    Returns:
        The mapped value. If the input range is empty, ``out_min``.
    """
    if abs(in_min - in_max) < _EPSILON:
        return out_min
    result = (value - in_min) / (in_max - in_min) * (out_max - out_min) + out_min
    if clamp:
        lo, hi = (out_min, out_max) if out_min < out_max else (out_max, out_min)
        result = lo if result < lo else hi if result > hi else result
    return result


def clamp(value: float, low: float, high: float) -> float:
    """Limits a value to [low, high]. Equivalent to ofClamp.

    Args:
        value: The value.
        low: Lower limit.
        high: Upper limit.

    Returns:
        ``low``, ``high`` or ``value``.
    """
    return low if value < low else high if value > high else value


def lerp(start: Arr, stop: Arr, amount: Arr) -> Arr:
    """Linearly interpolates between two values, without clamping. Equivalent to ofLerp.

    Args:
        start: Value at ``amount`` 0.
        stop: Value at ``amount`` 1.
        amount: Interpolation position; outside [0, 1] extrapolates.

    Returns:
        ``start + (stop - start) * amount``.
    """
    return start + (stop - start) * amount


def dist(x1: float, y1: float, x2: float, y2: float) -> float:
    """Returns the distance between two 2D points. Equivalent to ofDist.

    Args:
        x1: First point x.
        y1: First point y.
        x2: Second point x.
        y2: Second point y.

    Returns:
        The Euclidean distance.
    """
    return _math.hypot(x2 - x1, y2 - y1)


def dist_squared(x1: float, y1: float, x2: float, y2: float) -> float:
    """Returns the squared distance between two 2D points. Equivalent to ofDistSquared.

    Args:
        x1: First point x.
        y1: First point y.
        x2: Second point x.
        y2: Second point y.

    Returns:
        The squared Euclidean distance, which skips the square root.
    """
    return (x2 - x1) ** 2 + (y2 - y1) ** 2


def deg_to_rad(degrees: Arr) -> Arr:
    """Converts degrees to radians. Equivalent to ofDegToRad.

    Args:
        degrees: An angle in degrees.

    Returns:
        The angle in radians.
    """
    return degrees * (_math.pi / 180.0)


def rad_to_deg(radians: Arr) -> Arr:
    """Converts radians to degrees. Equivalent to ofRadToDeg.

    Args:
        radians: An angle in radians.

    Returns:
        The angle in degrees.
    """
    return radians * (180.0 / _math.pi)


def wrap(value: float, low: float, high: float) -> float:
    """Wraps a value into [low, high), like a clock face. Equivalent to ofWrap.

    Args:
        value: The value.
        low: Lower end of the range.
        high: Upper end of the range.

    Returns:
        The value wrapped into the range; ``low`` if the range is empty.
    """
    if low > high:
        low, high = high, low
    span = high - low
    if span == 0:
        return low
    return low + (value - low) % span


def normalize(value: float, low: float, high: float) -> float:
    """Returns where a value sits in a range. Equivalent to ofNormalize.

    0 is at ``low`` and 1 at ``high``.

    Args:
        value: The value.
        low: Lower end of the range.
        high: Upper end of the range.

    Returns:
        ``(value - low) / (high - low)``, not clamped; 0 if the range is empty.
    """
    if abs(high - low) < _EPSILON:
        return 0.0
    return (value - low) / (high - low)


def in_range(value: float, low: float, high: float) -> bool:
    """Tells whether a value lies in [low, high]. Equivalent to ofInRange.

    Args:
        value: The value.
        low: Lower end of the range.
        high: Upper end of the range.

    Returns:
        True when ``low <= value <= high``.
    """
    return low <= value <= high


def sign(value: float) -> int:
    """Returns the sign of a number. Equivalent to ofSign.

    Args:
        value: The number.

    Returns:
        -1 for negative, 1 for positive and 0 for zero.
    """
    return -1 if value < 0 else 1 if value > 0 else 0


def is_power_of_two(n: int) -> bool:
    """Tells whether an integer is a power of two. Equivalent to ofIsPow2.

    Args:
        n: The integer.

    Returns:
        True for 1, 2, 4, 8, and so on.
    """
    return n > 0 and (n & (n - 1)) == 0


def next_pow2(n: int) -> int:
    """Returns the smallest power of two that is at least ``n``. Equivalent to ofNextPow2.

    Args:
        n: A positive integer.

    Returns:
        The power of two, 1 for ``n`` of 1 or less.
    """
    return 1 if n <= 1 else 1 << (int(n) - 1).bit_length()
