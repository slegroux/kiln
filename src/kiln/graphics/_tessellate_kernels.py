"""The compiled loops behind the small-polygon fill of ``tessellate``.

Kept apart from ``tessellate.py`` so that importing Kiln does not import Numba:
``tessellate`` imports this module at the first short fill. The first call compiles the loops
(a second or two); later runs load them from Numba's cache. Each kernel gives the numbers the
plain-Python ``_clean_list`` / ``_is_simple_small`` / ``_fill_small`` path gives, operation for
operation, so the blocks are identical.
"""

import numpy as np
from numba import njit

from kiln.graphics.tessellate import _REL_TOL, _S2_LIMIT, SMALL


@njit(cache=True)
def _simple(xs, ys, n):
    """``_is_simple_small`` on the ring (xs, ys) of n points."""
    ex = np.empty(n)
    ey = np.empty(n)
    el = np.empty(n)
    longest = 0.0
    for i in range(n):
        j = i + 1 if i + 1 < n else 0
        ex[i] = xs[j] - xs[i]
        ey[i] = ys[j] - ys[i]
        el[i] = np.sqrt((xs[j] - xs[i]) ** 2 + (ys[j] - ys[i]) ** 2)
        if el[i] > longest:
            longest = el[i]
    tol = _REL_TOL * longest
    for i in range(n):
        h = i - 1
        if (
            abs(ex[h] * ey[i] - ey[h] * ex[i]) <= tol * el[h]
            and ex[h] * ex[i] + ey[h] * ey[i] < 0.0
        ):
            return False
    for i in range(n - 2):
        ax = xs[i]
        ay = ys[i]
        bx = xs[i + 1]
        by = ys[i + 1]
        fx = ex[i]
        fy = ey[i]
        ti = tol * el[i]
        for j in range(i + 2, n if i else n - 1):
            cx = xs[j]
            cy = ys[j]
            k = j + 1 if j + 1 < n else 0
            dx = xs[k]
            dy = ys[k]
            o1 = fx * (cy - ay) - fy * (cx - ax)
            o2 = fx * (dy - ay) - fy * (dx - ax)
            if (o1 > ti and o2 > ti) or (o1 < -ti and o2 < -ti):
                continue
            gx = ex[j]
            gy = ey[j]
            tj = tol * el[j]
            o3 = gx * (ay - cy) - gy * (ax - cx)
            o4 = gx * (by - cy) - gy * (bx - cx)
            if (o3 > tj and o4 > tj) or (o3 < -tj and o4 < -tj):
                continue
            if abs(o1) <= ti and abs(o2) <= ti:
                l2 = el[i] * el[i]
                tc = ((cx - ax) * fx + (cy - ay) * fy) / l2
                td = ((dx - ax) * fx + (dy - ay) * fy) / l2
                slack = tol / el[i]
                if max(tc, td) < -slack or min(tc, td) > 1.0 + slack:
                    continue
            return False
    return True


@njit(cache=True)
def inset(flat, m00, m01, m10, m11, tx, ty, fringe):
    """The inner and outer rings of a short simple polygon's fill, or an empty array.

    Args:
        flat: x0, y0, x1, y1, ... of one contour in local coordinates.
        m00, m01, m10, m11, tx, ty: The transform (``x * m00 + y * m01 + tx`` is the world x).
        fringe: Half the anti-aliasing fringe, in points.

    Returns:
        A (2n, 2) array: the n inset points (coverage 1), then the n outer ones (coverage 0),
        the ring turned to run positive. Empty (0, 2) when the polygon is not a short simple
        ring at least a pixel thick, which is left to the general path.
    """
    # Transform, drop non-finite points and consecutive duplicates (``_clean_list``).
    xs = np.empty(len(flat) // 2)
    ys = np.empty(len(flat) // 2)
    n = 0
    for k in range(0, len(flat), 2):
        x = flat[k]
        y = flat[k + 1]
        wx = x * m00 + y * m01 + tx
        wy = x * m10 + y * m11 + ty
        if wx - wx == 0.0 and wy - wy == 0.0:
            if n == 0 or wx != xs[n - 1] or wy != ys[n - 1]:
                xs[n] = wx
                ys[n] = wy
                n += 1
    while n > 1 and xs[n - 1] == xs[0] and ys[n - 1] == ys[0]:
        n -= 1
    if n < 3 or n > SMALL or not _simple(xs, ys, n):
        return np.empty((0, 2))
    a2 = 0.0
    for i in range(n):
        h = i - 1 if i else n - 1  # (xs and ys may hold more than n points)
        a2 += xs[h] * ys[i] - xs[i] * ys[h]
    if a2 < 0.0:
        xs[:n] = xs[:n][::-1].copy()
        ys[:n] = ys[:n][::-1].copy()
        a2 = -a2
    nx = np.empty(n)
    ny = np.empty(n)
    perimeter = 0.0
    for i in range(n):
        j = i + 1 if i + 1 < n else 0
        dx = xs[j] - xs[i]
        dy = ys[j] - ys[i]
        length = np.sqrt(dx * dx + dy * dy)
        perimeter += length
        nx[i] = -dy / length
        ny[i] = dx / length
    if a2 < 2.0 * perimeter * fringe:
        return np.empty((0, 2))
    ring = np.empty((2 * n, 2))
    for i in range(n):
        sx = nx[i - 1] + nx[i]
        sy = ny[i - 1] + ny[i]
        s2 = sx * sx + sy * sy
        k = 2.0 / (s2 if s2 > _S2_LIMIT else _S2_LIMIT) * fringe
        sx *= k
        sy *= k
        ring[i, 0] = xs[i] + sx
        ring[i, 1] = ys[i] + sy
        ring[n + i, 0] = xs[i] - sx
        ring[n + i, 1] = ys[i] - sy
    return ring


@njit(cache=True)
def block(ring, tri, check, r, g, b, a):
    """The (m, 8) float32 fill block of ``inset``'s rings and earcut's triangles, or empty.

    Args:
        ring: ``inset``'s (2n, 2) array.
        tri: earcut's indices into the inner ring.
        check: True to give up (empty block) when the inset ring crosses itself, which
            shows as earcut's triangles outweighing it.
        r, g, b, a: The fill colour.
    """
    n = len(ring) // 2
    if check:
        ring2 = 0.0
        for i in range(n):
            h = i - 1 if i else n - 1  # (the outer ring follows the inner one in ``ring``)
            ring2 += ring[h, 0] * ring[i, 1] - ring[i, 0] * ring[h, 1]
        ring2 = abs(ring2)
        tri2 = 0.0
        for k in range(0, len(tri), 3):
            ta = tri[k]
            tb = tri[k + 1]
            tc = tri[k + 2]
            tri2 += abs(
                (ring[tb, 0] - ring[ta, 0]) * (ring[tc, 1] - ring[ta, 1])
                - (ring[tb, 1] - ring[ta, 1]) * (ring[tc, 0] - ring[ta, 0])
            )
        if abs(tri2 - ring2) > 1e-6 * ring2 + 2e-9:
            return np.empty((0, 8), np.float32)
    out = np.empty((6 * n + len(tri), 8), np.float32)
    for i in range(n):
        j = i + 1 if i + 1 < n else 0
        # Fringe quad: inner i, outer i, outer j, inner i, outer j, inner j.
        for v in range(6):
            if v == 0 or v == 3:
                p = i
            elif v == 1:
                p = n + i
            elif v == 5:
                p = j
            else:
                p = n + j
            row = 6 * i + v
            out[row, 0] = ring[p, 0]
            out[row, 1] = ring[p, 1]
            out[row, 2] = 1.0 if p < n else 0.0
    for t in range(len(tri)):
        q = tri[t]
        row = 6 * n + t
        out[row, 0] = ring[q, 0]
        out[row, 1] = ring[q, 1]
        out[row, 2] = 1.0
    out[:, 3] = -1.0
    out[:, 4] = r
    out[:, 5] = g
    out[:, 6] = b
    out[:, 7] = a
    return out


@njit(cache=True)
def _edge_dist(px, py, ax, ay, abx, aby, ab2):
    """Distance from the point (px, py) to the edge from (ax, ay) along (abx, aby)."""
    qx = px - ax
    qy = py - ay
    u = (qx * abx + qy * aby) / ab2
    u = min(max(u, 0.0), 1.0)
    gx = qx - u * abx
    gy = qy - u * aby
    return np.sqrt(gx * gx + gy * gy)


@njit(cache=True)
def is_thin(tri, a, ends, fringe):
    """``tessellate._is_thin``: True when no point of the group lies ``fringe`` from its outline.

    Args:
        tri: The group's triangles as (3k, 2) vertices.
        a: The group's rings joined, (E, 2) points.
        ends: Where each ring ends in ``a`` (cumulative lengths).
        fringe: Half the anti-aliasing fringe, in points.
    """
    edges = len(a)
    abx = np.empty(edges)
    aby = np.empty(edges)
    start = 0
    for r in range(len(ends)):
        stop = ends[r]
        for e in range(start, stop):
            nxt = e + 1 if e + 1 < stop else start
            abx[e] = a[nxt, 0] - a[e, 0]
            aby[e] = a[nxt, 1] - a[e, 1]
        start = stop
    ab2 = np.empty(edges)
    for e in range(edges):
        ab2[e] = max(abx[e] * abx[e] + aby[e] * aby[e], 1e-300)
    near = min(4, edges)
    budget = 2_000_000
    t = tri.reshape(-1, 3, 2).copy()
    centre = np.empty(edges)
    corner = np.empty((3, edges))
    chosen = np.empty(near, np.int64)
    while len(t):
        budget -= 4 * len(t) * edges
        if budget < 0:
            return False
        keep = np.empty(len(t), np.bool_)
        for k in range(len(t)):
            cx = (t[k, 0, 0] + t[k, 1, 0] + t[k, 2, 0]) / 3
            cy = (t[k, 0, 1] + t[k, 1, 1] + t[k, 2, 1]) / 3
            deepest = np.inf
            for e in range(edges):
                centre[e] = _edge_dist(cx, cy, a[e, 0], a[e, 1], abx[e], aby[e], ab2[e])
                deepest = min(deepest, centre[e])
            if deepest >= fringe:
                return False
            for c in range(3):
                for e in range(edges):
                    corner[c, e] = _edge_dist(
                        t[k, c, 0], t[k, c, 1], a[e, 0], a[e, 1], abx[e], aby[e], ab2[e]
                    )
            bound = np.inf
            for e in range(edges):
                bound = min(bound, max(corner[0, e], corner[1, e], corner[2, e]))
            # The `near` edges nearest the centre (the lowest index wins a tie).
            for s in range(near):
                best = -1
                for e in range(edges):
                    taken = False
                    for u in range(s):
                        if chosen[u] == e:
                            taken = True
                    if not taken and (best < 0 or centre[e] < centre[best]):
                        best = e
                chosen[s] = best
            for s in range(near):
                for u in range(s + 1, near):
                    e = chosen[s]
                    f = chosen[u]
                    worst = max(
                        corner[0, e] + corner[0, f],
                        corner[1, e] + corner[1, f],
                        corner[2, e] + corner[2, f],
                    )
                    bound = min(bound, 0.5 * worst)
            keep[k] = bound >= fringe
        survivors = int(keep.sum())
        halves = np.empty((2 * survivors, 3, 2))
        out = 0
        for k in range(len(t)):
            if not keep[k]:
                continue
            # Halve across the longest edge (the first wins a tie): p, q, r start at its tail.
            longest = -1.0
            first = 0
            for c in range(3):
                n1 = (c + 1) % 3
                dx = t[k, n1, 0] - t[k, c, 0]
                dy = t[k, n1, 1] - t[k, c, 1]
                length = dx * dx + dy * dy
                if length > longest:
                    longest = length
                    first = c
            p = first
            q = (first + 1) % 3
            r = (first + 2) % 3
            mx = 0.5 * (t[k, p, 0] + t[k, q, 0])
            my = 0.5 * (t[k, p, 1] + t[k, q, 1])
            halves[out, 0, 0] = t[k, p, 0]
            halves[out, 0, 1] = t[k, p, 1]
            halves[out, 1, 0] = mx
            halves[out, 1, 1] = my
            halves[out, 2, 0] = t[k, r, 0]
            halves[out, 2, 1] = t[k, r, 1]
            halves[out + 1, 0, 0] = mx
            halves[out + 1, 0, 1] = my
            halves[out + 1, 1, 0] = t[k, q, 0]
            halves[out + 1, 1, 1] = t[k, q, 1]
            halves[out + 1, 2, 0] = t[k, r, 0]
            halves[out + 1, 2, 1] = t[k, r, 1]
            out += 2
        t = halves
    return True
