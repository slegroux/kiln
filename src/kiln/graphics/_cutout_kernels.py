"""The compiled loops behind ``cutout``: labelling, dilation and hole filling.

Kept apart from ``cutout.py`` so that importing Kiln does not import Numba: ``cutout``
imports this module at its first call. The first call compiles the loops (a second or
two); later runs load them from Numba's cache.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def label(mask: np.ndarray, eight: bool) -> tuple[np.ndarray, int]:
    """Labels the connected True regions of a 2-D mask 1, 2, ... (0 is background).

    Args:
        mask: A 2-D boolean array.
        eight: True to join pixels that touch at a corner, False for edges only.

    Returns:
        The (h, w) int32 labels and the number of regions.
    """
    h, w = mask.shape
    out = np.zeros((h, w), np.int32)
    stack = np.empty(h * w, np.int64)
    count = 0
    for start in range(h * w):
        if not mask[start // w, start % w] or out[start // w, start % w]:
            continue
        count += 1
        out[start // w, start % w] = count
        top = 0
        stack[0] = start
        top = 1
        while top:
            top -= 1
            p = stack[top]
            y, x = p // w, p % w
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    if (dx == 0 and dy == 0) or (not eight and dx != 0 and dy != 0):
                        continue
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not out[ny, nx]:
                        out[ny, nx] = count
                        stack[top] = ny * w + nx
                        top += 1
    return out, count


@njit(cache=True)
def grow(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilates a boolean mask by a disk of the given radius (in pixels)."""
    h, w = mask.shape
    reach = np.empty(radius + 1, np.int64)  # how far the disk reaches sideways at each row
    for dy in range(radius + 1):
        reach[dy] = int(np.floor(np.sqrt(radius * radius + radius - dy * dy + 0.0)))
    diff = np.zeros((h, w + 1), np.int32)
    for y in range(h):
        for x in range(w):
            if mask[y, x]:
                for dy in range(-radius, radius + 1):
                    yy = y + dy
                    if 0 <= yy < h:
                        r = reach[abs(dy)]
                        diff[yy, max(0, x - r)] += 1
                        diff[yy, min(w, x + r + 1)] -= 1
    out = np.zeros((h, w), np.bool_)
    for y in range(h):
        run = 0
        for x in range(w):
            run += diff[y, x]
            out[y, x] = run > 0
    return out


@njit(cache=True)
def spread(labels: np.ndarray, allowed: np.ndarray, band: int) -> np.ndarray:
    """Lets labelled regions flow outward over the ``allowed`` pixels of the outer ``band``.

    A pixel takes the label of its neighbour on the side toward the page's centre, so a
    region reaches the edge across the band and never runs along it.
    """
    h, w = labels.shape
    out = labels.copy()
    for _ in range(band):
        before = out.copy()
        for y in range(h):
            for x in range(w):
                if out[y, x] != 0 or not allowed[y, x]:
                    continue
                found = 0
                if y < band and before[y + 1, x]:
                    found = before[y + 1, x]
                elif y >= h - band and before[y - 1, x]:
                    found = before[y - 1, x]
                elif x < band and before[y, x + 1]:
                    found = before[y, x + 1]
                elif x >= w - band and before[y, x - 1]:
                    found = before[y, x - 1]
                out[y, x] = found
    return out


@njit(cache=True)
def fill_holes(mask: np.ndarray, largest: int) -> np.ndarray:
    """Returns the mask with its holes of at most ``largest`` pixels set True.

    A hole is a region of False that does not reach the mask's edge.
    """
    outside, count = label(~mask, False)
    h, w = mask.shape
    size = np.zeros(count + 1, np.int64)
    for y in range(h):
        for x in range(w):
            size[outside[y, x]] += 1
    for x in range(w):
        size[outside[0, x]] = largest + 1
        size[outside[h - 1, x]] = largest + 1
    for y in range(h):
        size[outside[y, 0]] = largest + 1
        size[outside[y, w - 1]] = largest + 1
    out = mask.copy()
    for y in range(h):
        for x in range(w):
            if outside[y, x] and size[outside[y, x]] <= largest:
                out[y, x] = True
    return out
