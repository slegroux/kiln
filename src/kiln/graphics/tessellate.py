"""CPU tessellation for the mesh batch: winding-rule fills, mitred strokes, fringe AA.

Everything here works in window points, after the current transform, so
stroke widths and the anti-aliasing fringe stay constant whatever the scale.
The output is a block of triangle vertices, an (m, 8) float32 array of
``[x, y, coverage, stroke_px, r, g, b, a]`` that the mesh batch draws as is.
``stroke_px`` is the stroke width in pixels (-1 for fills); with
Blend.REPLACE, mesh.frag thresholds coverage with it as sdf.frag does.

Anti-aliasing is nanovg-style fringe AA: every edge of a fill or stroke gets
an extra one-pixel quad strip whose per-vertex coverage ramps from 1 to 0, so
an edge pixel is half covered exactly where the SDF shapes are (coverage 0.5
on the outline). Fills are inset half a pixel before triangulation, so the
fill triangles and the fringe meet without overlapping. Two kinds of group
can't be inset:

- A group thinner than a pixel everywhere (a sliver) would turn inside out.
  It fills its exact outline at coverage ``t / (1 + t)``, t its mean
  thickness ``2 * area / perimeter`` in pixels, with a fringe ramping to 0
  one pixel outside it. That is a sliver's box filter: its brightness is
  right, and stays steady as it moves by sub-pixel steps. Strokes thinner
  than a pixel follow the same box filter.
- Any other group whose inset ring crosses itself (a loop pinched at a
  vertex, a blob with spikes) fills its exact outline with a half fringe
  (0.5 to 0) outside it.

A group whose area is under a quarter of a pixel draws nothing, as
for a zero-area shape.

Strokes are quad strips built in window points. Joins are mitred up to
MITER_LIMIT and bevelled beyond it. On the inner side of a join the exact
miter point is used while it lies within both segments; otherwise both
segments end square there and overlap, which never leaves a gap. The overlap
shows on a translucent stroke, and on any stroke under ADD, SCREEN, SUBTRACT
or MULTIPLY, as overlapping GL lines do.

Fills follow the five winding rules of ``Winding`` exactly, including
self-intersecting and self-touching paths:

- A single contour of at most 12 points whose edges never touch takes a
  plain-Python path (numpy's per-call cost dominates such small shapes). A fill with no
  stroke goes further, to compiled loops (``fill_flat``) once a sketch has drawn enough
  of them; they give the same blocks.
- When no two edges touch or cross, each contour is either a boundary of the
  filled area or not, decided by the winding numbers on its two sides.
- Otherwise the edges are split wherever they cross or touch: at proper
  crossings, where a vertex lies on another edge, and at both ends of a
  shared stretch. Points closer than about 1e-9 of the shape's size merge
  into one, and coincident pieces count once. The winding number on each
  side of each piece decides whether it bounds the fill, and the bounding
  pieces are traced back into loops. This costs O(edges^2) for the winding
  test, plus the pieces every crossing adds: a scribble of 80 points that
  crosses itself everywhere takes 60-100 ms to fill.

The boundary loops are then triangulated with earcut, outer loops with their
holes. Winding numbers are counted as libtess2 counts them (with an
automatic normal): the orientation that gives the shape a positive total
signed area counts as positive, so a single contour has winding +1 whichever
way it is drawn.
"""

import math
import threading
import warnings
from array import array

import mapbox_earcut
import numpy as np

# Joins whose miter is longer than MITER_LIMIT half-widths become bevels (the
# SVG default ratio). The same limit caps the fill inset at sharp spikes.
MITER_LIMIT = 4.0
_COS_LIMIT = 1.0 / MITER_LIMIT
_S2_LIMIT = 4.0 * _COS_LIMIT * _COS_LIMIT

# Largest offset of the winding-number probes from an edge, in points.
_PROBE = 1e-5

# Contours of at most this many points take the plain-Python paths.
SMALL = 12

# Contact tolerance relative to the shape's size.
_REL_TOL = 1e-9

# Winding rules by Winding value (a Winding is its string).
_RULES = {
    "odd": lambda w: (w & 1) != 0,
    "nonzero": lambda w: w != 0,
    "positive": lambda w: w > 0,
    "negative": lambda w: w < 0,
    "abs_geq_two": lambda w: np.abs(w) >= 2,
}

# The rules that fill a simple contour (winding +1), the ones ``fill_flat`` serves.
FILLS_SIMPLE = frozenset(mode for mode, rule in _RULES.items() if rule(1))

# The compiled loops. A sketch that makes only a few such fills never loads them: the first
# _COLD_FILLS calls take the plain path, so Numba is imported only by a sketch that draws enough
# to gain from it. Then one background thread imports and compiles them (a few seconds on a cold
# cache) while the plain path keeps drawing, and ``_kernels`` is set once all are ready.
_kernels = None
_COLD_FILLS = 200
_cold_fills = 0
_warm_thread: threading.Thread | None = None  # the warm-up, once started; it never restarts
_warm_lock = threading.Lock()

# The stroke_px value of fill vertices.
_FILL_PX = -1.0

# Triangles joining the 4 points of stroke section a (0..3) to those of b (4..7):
# outer fringe, core, other fringe.
_STRIP = np.array([0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6])
# Coverage of the 6 vertices of a fill fringe quad (inner, outer, outer', inner, outer', inner').
_FRINGE_COV = np.array((1.0, 0.0, 0.0, 1.0, 0.0, 1.0))
_LEFT = np.array((-1.0, 1.0))  # (x, y)[::-1] * _LEFT is (-y, x), the left normal

_ENDS: dict[int, np.ndarray] = {}  # earcut ring ends of a single ring, by its length
_QUADS: dict[int, np.ndarray] = {}  # small-fill fringe quad indices, by ring length
_STRIPS: dict[int, np.ndarray] = {}  # stroke strip indices, by sections (negative: closed)
_TRIANGLE = np.array((1, 2, 0))  # earcut's triangulation of a positive triangle

# Shifted copies of a ring. np.roll costs ~10x a concatenate on small arrays.


def _next(p: np.ndarray) -> np.ndarray:
    return np.concatenate((p[1:], p[:1]))


def _prev(p: np.ndarray) -> np.ndarray:
    return np.concatenate((p[-1:], p[:-1]))


def _unit_left(d: np.ndarray) -> np.ndarray:
    """Unit left normals (-dy, dx) / |d| of direction vectors d."""
    n = d[:, ::-1] * _LEFT
    return n / np.sqrt(np.einsum("ij,ij->i", n, n))[:, None]


def clean(p: np.ndarray, closed: bool) -> np.ndarray:
    """Drops consecutive duplicate points, and the closing duplicate of a closed path."""
    if len(p) < 2:
        return p
    if closed:
        keep = (p != _next(p)).any(axis=1)
    else:
        keep = np.ones(len(p), bool)
        keep[1:] = (p[1:] != p[:-1]).any(axis=1)
    return p if keep.all() else p[keep]


def _area(p: np.ndarray) -> float:
    q = _next(p)
    return 0.5 * float(p[:, 0] @ q[:, 1] - q[:, 0] @ p[:, 1])


def _perimeter(p: np.ndarray) -> float:
    d = _next(p) - p
    return float(np.sqrt(np.einsum("ij,ij->i", d, d)).sum())


def _miters(p: np.ndarray) -> np.ndarray:
    """Per-vertex miter vectors of a closed ring, on the left of its direction.

    Each has length 1 / cos(half turn), capped at MITER_LIMIT, so ``p + m * w``
    lies ``w`` from both adjacent edges (up to the cap). A vertex where the
    ring turns straight back gets a zero vector.
    """
    n = _unit_left(_next(p) - p)
    s = _prev(n) + n
    # |s| = 2 cos(half turn), so m = s / (2 cos^2) = s * 2 / |s|^2.
    s2 = np.maximum(np.einsum("ij,ij->i", s, s), _S2_LIMIT)
    return s * (2.0 / s2)[:, None]


def _tri_area(t: np.ndarray) -> float:
    """Total unsigned area of triangles given as (3k, 2) vertices."""
    a = t[0::3]
    u = t[1::3] - a
    v = t[2::3] - a
    return 0.5 * float(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum())


def _is_convex(d: np.ndarray) -> bool:
    """True for a convex ring with edge vectors d: every turn the same way, one full turn."""
    e = _next(d)
    cross = d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]
    if not ((cross >= 0.0).all() or (cross <= 0.0).all()):
        return False
    turning = np.arctan2(np.abs(cross), np.einsum("ij,ij->i", d, e)).sum()
    return bool(abs(turning - math.tau) < 1e-6)


def _is_simple_small(pts: list[list[float]]) -> bool:
    """True when no two edges of a small closed ring touch or cross (plain Python, O(n^2)).

    Any contact counts: a crossing, a vertex on another edge, two equal
    vertices, a shared stretch, or an edge running straight back along the
    previous one. Distances within 1e-9 of the longest edge count as zero.
    """
    n = len(pts)
    ex = []
    ey = []
    el = []
    for i in range(n):
        ax, ay = pts[i]
        bx, by = pts[i + 1 if i + 1 < n else 0]
        ex.append(bx - ax)
        ey.append(by - ay)
        el.append(math.sqrt((bx - ax) ** 2 + (by - ay) ** 2))
    tol = _REL_TOL * max(el)
    for i in range(n):
        # A turn straight back along the previous edge overlaps it.
        h = i - 1
        if (
            abs(ex[h] * ey[i] - ey[h] * ex[i]) <= tol * el[h]
            and ex[h] * ex[i] + ey[h] * ey[i] < 0.0
        ):
            return False
    for i in range(n - 2):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        fx = ex[i]
        fy = ey[i]
        ti = tol * el[i]
        for j in range(i + 2, n if i else n - 1):
            cx, cy = pts[j]
            dx, dy = pts[j + 1 if j + 1 < n else 0]
            # Sides of c and d relative to edge i, then of a and b relative to edge j.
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
                # Collinear: they meet only if their stretches overlap.
                l2 = el[i] * el[i]
                tc = ((cx - ax) * fx + (cy - ay) * fy) / l2
                td = ((dx - ax) * fx + (dy - ay) * fy) / l2
                slack = tol / el[i]
                if max(tc, td) < -slack or min(tc, td) > 1.0 + slack:
                    continue
            return False
    return True


def _winding(q: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Winding numbers of points ``q`` (P, 2) around the edges a[i] -> b[i]."""
    kernels = _compiled()
    if kernels is not None:
        return kernels.winding(q, a, b)
    out = np.empty(len(q), np.int64)
    ax, ay, bx, by = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
    for k in range(0, len(q), 256):
        qx = q[k : k + 256, 0:1]
        qy = q[k : k + 256, 1:2]
        side = (bx - ax) * (qy - ay) - (qx - ax) * (by - ay)
        up = (ay <= qy) & (by > qy) & (side > 0)
        down = (ay > qy) & (by <= qy) & (side < 0)
        out[k : k + 256] = up.sum(axis=1) - down.sum(axis=1)
    return out


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def _dot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1]


def _contacts(a: np.ndarray, b: np.ndarray, nxt: np.ndarray, tol: float):
    """Where edges a[i] -> b[i] cross or touch.

    Consecutive edges (``nxt[i] == j``) meeting only at their shared vertex
    don't count; one running back along the other does. Distances within
    ``tol`` count as zero.

    Returns:
        None when no two edges meet. Otherwise ``(edge, param, point)``
        arrays of the points that split an edge strictly inside it (possibly
        none): proper crossings, vertices lying on the edge, and the ends of
        stretches it shares with another edge.
    """
    n = len(a)
    xmin = np.minimum(a[:, 0], b[:, 0])
    xmax = np.maximum(a[:, 0], b[:, 0])
    order = np.argsort(xmin, kind="stable")
    hi = np.searchsorted(xmin[order], xmax[order] + tol, side="right")
    count = hi - np.arange(n) - 1
    total = int(count.sum())
    if total == 0:
        return None
    ii = np.repeat(np.arange(n), count)
    jj = ii + 1 + np.arange(total) - np.repeat(np.cumsum(count) - count, count)
    i = order[ii]
    j = order[jj]
    ylo = np.minimum(a[:, 1], b[:, 1])
    yhi = np.maximum(a[:, 1], b[:, 1])
    near = (ylo[i] <= yhi[j] + tol) & (ylo[j] <= yhi[i] + tol)
    i = i[near]
    j = j[near]
    if not len(i):
        return None
    elen = np.hypot(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1])
    p, c = a[i], a[j]
    r, s = b[i] - p, b[j] - c
    lr, ls = elen[i], elen[j]
    qa, qb = c - p, b[j] - p  # j's ends from i's start
    pa, pb = -qa, b[i] - c  # i's ends from j's start
    # Signed distances of each edge's ends from the other's line, within tol counted as 0.
    dists = (_cross(r, qa) / lr, _cross(r, qb) / lr, _cross(s, pa) / ls, _cross(s, pb) / ls)
    dj0, dj1, di0, di1 = (np.where(np.abs(d) <= tol, 0.0, d) for d in dists)
    collinear = ((dj0 == 0) & (dj1 == 0)) | ((di0 == 0) & (di1 == 0))
    # Each edge's ends as parameters along the other one.
    tj0 = _dot(qa, r) / (lr * lr)
    tj1 = _dot(qb, r) / (lr * lr)
    ui0 = _dot(pa, s) / (ls * ls)
    ui1 = _dot(pb, s) / (ls * ls)
    overlap = (np.minimum(np.maximum(tj0, tj1), 1.0) - np.maximum(np.minimum(tj0, tj1), 0.0)) * lr
    straddle = (np.sign(dj0) * np.sign(dj1) <= 0) & (np.sign(di0) * np.sign(di1) <= 0)
    meet = np.where(collinear, overlap >= -tol, straddle)
    consecutive = (nxt[i] == j) | (nxt[j] == i)
    meet &= ~consecutive | (collinear & (overlap > tol))
    if not meet.any():
        return None
    proper = meet & ~collinear & (dj0 != 0) & (dj1 != 0) & (di0 != 0) & (di1 != 0)
    t = di0[proper] / (di0[proper] - di1[proper])
    u = dj0[proper] / (dj0[proper] - dj1[proper])
    crossing = p[proper] + r[proper] * t[:, None]
    on = meet & collinear
    on_j0, on_j1 = meet & (on | (dj0 == 0)), meet & (on | (dj1 == 0))
    on_i0, on_i1 = meet & (on | (di0 == 0)), meet & (on | (di1 == 0))
    edge = np.concatenate((i[proper], j[proper], i[on_j0], i[on_j1], j[on_i0], j[on_i1]))
    param = np.concatenate((t, u, tj0[on_j0], tj1[on_j1], ui0[on_i0], ui1[on_i1]))
    point = np.concatenate((crossing, crossing, c[on_j0], b[j][on_j1], p[on_i0], b[i][on_i1]))
    along = param * elen[edge]
    inside = (along > tol) & (along < elen[edge] - tol)
    return edge[inside], param[inside], point[inside]


def _snap(points: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Merges points within ``tol`` of each other on both axes.

    Returns:
        An id per point, and the coordinates of each id (its first point).
    """
    kernels = _compiled()
    if kernels is not None:
        return kernels.snap(points, tol)
    inv = 1.0 / tol
    cells: dict[tuple[int, int], list[int]] = {}
    xy: list[tuple[float, float]] = []
    ids = []
    for x, y in points.tolist():
        cx = math.floor(x * inv)
        cy = math.floor(y * inv)
        found = -1
        for kx in (cx, cx - 1, cx + 1):
            for ky in (cy, cy - 1, cy + 1):
                for k in cells.get((kx, ky), ()):
                    px, py = xy[k]
                    if abs(px - x) <= tol and abs(py - y) <= tol:
                        found = k
                        break
                if found >= 0:
                    break
            if found >= 0:
                break
        if found < 0:
            found = len(xy)
            xy.append((x, y))
            cells.setdefault((cx, cy), []).append(found)
        ids.append(found)
    return np.array(ids), np.array(xy)


def _probe_offsets(d: np.ndarray) -> np.ndarray:
    """Left offsets of the winding probes for pieces with directions d.

    _PROBE long, or a thousandth of a shorter piece, so the probe stays next
    to its own piece and clear of the edges leaving its ends.
    """
    length = np.hypot(d[:, 0], d[:, 1])
    h = np.minimum(_PROBE, 1e-3 * length) / length
    return np.column_stack((-d[:, 1] * h, d[:, 0] * h))


def _boundary_loops(loops: list[np.ndarray], rule) -> list[np.ndarray]:
    """The loops bounding the filled area, each with the filled side on its left.

    Outer boundaries come out with positive area and holes with negative area.
    """
    areas = [_area(p) for p in loops]
    contact = None
    if len(loops) > 1 or len(loops[0]) <= SMALL or not _is_convex(_next(loops[0]) - loops[0]):
        a = np.concatenate(loops)
        b = np.concatenate([_next(p) for p in loops])
        sizes = np.array([len(p) for p in loops])
        nxt = np.arange(1, len(a) + 1)
        nxt[np.cumsum(sizes) - 1] = np.cumsum(sizes) - sizes
        extent = float((a.max(axis=0) - a.min(axis=0)).max())
        tol = max(_REL_TOL * extent, 1e-13 * float(np.abs(a).max()))
        contact = _contacts(a, b, nxt, tol)
    if contact is None and len(loops) == 1:
        # Normalised winding: +1 inside, 0 outside.
        if not rule(1):
            return []
        return [loops[0] if areas[0] > 0 else loops[0][::-1]]
    # Contours whose areas cancel out (a symmetric figure-8) count as drawn,
    # rather than by the rounding noise of their sum.
    sign = -1 if sum(areas) < -_REL_TOL * extent * extent else 1
    if contact is None:
        # Each contour bounds the fill or not as a whole; probe its longest edge.
        mids = []
        dirs = []
        for p in loops:
            d = _next(p) - p
            k = int(np.argmax(np.einsum("ij,ij->i", d, d)))
            mids.append(p[k] + 0.5 * d[k])
            dirs.append(d[k])
        mids = np.array(mids)
        offsets = _probe_offsets(np.array(dirs))
        w = sign * _winding(np.concatenate((mids + offsets, mids - offsets)), a, b)
        k = len(loops)
        left = rule(w[:k])
        right = rule(w[k:])
        pairs = zip(loops, left, right, strict=True)
        return [p if lf else p[::-1] for p, lf, rt in pairs if lf != rt]

    # Split every edge where it meets another, into pieces between merged points.
    edge, param, point = contact
    n = len(a)
    ids, xy = _snap(np.concatenate((a, point)), 2.0 * tol)
    ida = ids[:n]
    seq = np.concatenate((np.arange(n), edge, np.arange(n)))
    t = np.concatenate((np.zeros(n), param, np.ones(n)))
    pid = np.concatenate((ida, ids[n:], ida[nxt]))
    order = np.lexsort((t, seq))
    seq = seq[order]
    pid = pid[order]
    same = seq[1:] == seq[:-1]
    s0 = pid[:-1][same]
    s1 = pid[1:][same]
    keep = s0 != s1
    s0 = s0[keep]
    s1 = s1[keep]
    # Coincident pieces count once: the probes beside it see every edge along it.
    _, first = np.unique(np.minimum(s0, s1) * len(xy) + np.maximum(s0, s1), return_index=True)
    s0 = s0[first]
    s1 = s1[first]
    start = xy[s0]
    d = xy[s1] - start
    mid = start + 0.5 * d
    offsets = _probe_offsets(d)
    w = sign * _winding(np.concatenate((mid + offsets, mid - offsets)), a, b)
    k = len(mid)
    left = rule(w[:k])
    right = rule(w[k:])
    bound = left != right
    flip = right[bound]
    s0 = s0[bound]
    s1 = s1[bound]
    return _trace(np.where(flip, s1, s0).tolist(), np.where(flip, s0, s1).tolist(), xy)


def _trace(s0: list[int], s1: list[int], xy: np.ndarray) -> list[np.ndarray]:
    """Links directed pieces s0[k] -> s1[k] (point ids into ``xy``) into closed loops.

    Where several pieces leave a point, the loop takes the first one clockwise
    from the way it came in, which keeps the filled region on its left and
    separates regions that only touch at that point. A walk that can't get
    back to its start is dropped rather than closed with a made-up edge.
    """
    kernels = _compiled()
    if kernels is not None:
        ids, lengths = kernels.trace(np.array(s0, np.int64), np.array(s1, np.int64), xy)
        return [xy[loop] for loop in np.split(ids, np.cumsum(lengths)[:-1])] if len(lengths) else []
    outgoing: dict[int, list[int]] = {}
    for k, p in enumerate(s0):
        outgoing.setdefault(p, []).append(k)
    pos = xy.tolist()
    used = [False] * len(s0)
    loops = []
    for k0 in range(len(s0)):
        if used[k0]:
            continue
        loop = []
        k = k0
        closed = False
        while True:
            used[k] = True
            loop.append(s0[k])
            at = s1[k]
            options = [c for c in outgoing.get(at, ()) if not used[c] or c == k0]
            if not options:
                break
            if len(options) > 1:
                ax, ay = pos[at]
                fx, fy = pos[s0[k]]
                back = math.atan2(fy - ay, fx - ax)

                def clockwise(c, back=back, ax=ax, ay=ay):
                    tx, ty = pos[s1[c]]
                    turn = (back - math.atan2(ty - ay, tx - ax)) % math.tau
                    return turn if turn > 0.0 else math.tau

                options.sort(key=clockwise)
            k = options[0]
            if k == k0:
                closed = True
                break
        if closed and len(loop) >= 3:
            loops.append(xy[loop])
    return loops


def _group_holes(loops: list[np.ndarray]) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """Pairs each outer loop (positive area) with the holes (negative area) inside it."""
    outers = []
    holes = []
    for p in loops:
        (outers if _area(p) > 0 else holes).append(p)
    groups = [(p, []) for p in outers]
    if len(groups) == 1:
        groups[0][1].extend(holes)
        return groups
    sizes = [_area(p) for p in outers]
    for h in holes:
        # A probe just left of the hole's longest edge lies in its parent's fill.
        d = _next(h) - h
        k = int(np.argmax(np.einsum("ij,ij->i", d, d)))
        probe = h[k] + 0.5 * d[k] + _probe_offsets(d[k : k + 1])
        best = None
        for g, p in enumerate(outers):
            if _winding(probe, p, _next(p))[0] != 0 and (best is None or sizes[g] < sizes[best]):
                best = g
        if best is not None:
            groups[best][1].append(h)
    return groups


def _is_thin(tri: np.ndarray, rings: list[np.ndarray], fringe: float) -> bool:
    """True when no point of a group lies ``fringe`` or more from its outline.

    Branch and bound over the group's triangles ``tri`` (3k, 2). The depth
    of a point is at most its distance to any outline edge e, and at most
    the mean of its distances to two edges e and f. Both are convex, so over
    a triangle they peak at its corners: that settles the long thin
    triangles of a sliver at once. Triangles that could still hold a deep
    point are halved across their longest edge, until a centre is found deep
    (thick) or none could be. A group too large to check cheaply counts as
    thick.
    """
    a = np.concatenate(rings)
    kernels = _compiled()
    if kernels is not None:
        ends = np.cumsum([len(r) for r in rings])
        return kernels.is_thin(tri, a, ends, fringe)
    ab = np.concatenate([_next(r) for r in rings]) - a
    ab2 = np.maximum((ab * ab).sum(-1), 1e-300)

    def distances(q):  # (P, 2) points to every outline edge: (P, E)
        aq = q[:, None] - a
        u = np.clip((aq * ab).sum(-1) / ab2, 0.0, 1.0)
        gap = aq - u[..., None] * ab
        return np.sqrt((gap * gap).sum(-1))

    near = min(4, len(a))  # edges paired up for the mean bound: the centre's nearest
    pairs = [(e, f) for e in range(near) for f in range(e + 1, near)]
    budget = 2_000_000
    t = tri.reshape(-1, 3, 2)
    while len(t):
        budget -= 4 * len(t) * len(a)
        if budget < 0:
            return False
        centre = distances(t.mean(axis=1))
        if (centre.min(axis=1) >= fringe).any():
            return False
        corner = distances(t.reshape(-1, 2)).reshape(len(t), 3, -1)
        bound = corner.max(axis=1).min(axis=1)
        nearest = np.argpartition(centre, near - 1, axis=1)[:, :near]
        c = np.take_along_axis(corner, nearest[:, None, :], axis=2)  # (T, 3, near)
        for e, f in pairs:
            bound = np.minimum(bound, 0.5 * (c[:, :, e] + c[:, :, f]).max(axis=1))
        t = t[bound >= fringe]
        # Halve each remaining triangle across its longest edge.
        d = np.roll(t, -1, axis=1) - t  # edges a->b, b->c, c->a
        k = (d * d).sum(-1).argmax(axis=1)
        order = (k[:, None] + np.arange(3)) % 3
        p, q, r = np.take_along_axis(t, order[..., None], axis=1).transpose(1, 0, 2)
        m = 0.5 * (p + q)
        t = np.stack((p, m, r, m, q, r), 1).reshape(-1, 3, 2)
    return True


def _triangulate(verts: np.ndarray, ends: np.ndarray, area: float) -> np.ndarray:
    """earcut's triangles, as (3k, 2) vertices, of valid rings that enclose ``area``.

    In rare near-degenerate roundings earcut bridges a hole wrongly and
    over-covers; the same rings moved to the origin round differently, so
    they get a second try.
    """
    tri = verts[mapbox_earcut.triangulate_float64(verts, ends)]
    err = abs(_tri_area(tri) - area)
    if err > 1e-6 * area + 1e-9:
        centred = verts - 0.5 * (verts.min(axis=0) + verts.max(axis=0))
        retry = verts[mapbox_earcut.triangulate_float64(centred, ends)]
        if abs(_tri_area(retry) - area) < err:
            tri = retry
    return tri


def _ring_ends(n: int) -> np.ndarray:
    ends = _ENDS.get(n)
    if ends is None:
        ends = _ENDS[n] = np.array([n], np.uint32)
    return ends


def _fill_index(n: int, tri: np.ndarray) -> np.ndarray:
    """Point indices of a small fill: the fringe quads of ``_fill_groups``, then the triangles.

    Inner points are 0..n-1 and outer ones n..2n-1; ``tri`` is earcut's
    answer for the inner ring.
    """
    quads = _QUADS.get(n)
    if quads is None:
        i = np.arange(n)
        j = (i + 1) % n
        quads = _QUADS[n] = np.stack((i, n + i, n + j, i, n + j, j), 1).reshape(-1)
    return np.concatenate((quads, tri))


def _fill_small(pts: list[list[float]], fringe: float, color) -> np.ndarray | None:
    """The fill block of a small simple ring, in plain Python.

    Gives the same block as ``_fill_groups`` on the ring, or None to leave
    the rare cases to it: a ring thinner than a pixel (which includes zero
    area), or one whose inset ring crosses itself.
    """
    n = len(pts)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    a2 = 0.0
    for i in range(n):
        a2 += xs[i - 1] * ys[i] - xs[i] * ys[i - 1]
    if a2 < 0.0:
        xs.reverse()
        ys.reverse()
        a2 = -a2
    nx = [0.0] * n
    ny = [0.0] * n
    perimeter = 0.0
    for i in range(n):
        j = i + 1 if i + 1 < n else 0
        dx = xs[j] - xs[i]
        dy = ys[j] - ys[i]
        length = math.sqrt(dx * dx + dy * dy)
        perimeter += length
        nx[i] = -dy / length
        ny[i] = dx / length
    # Thinner than a pixel: 2 * area / perimeter < 2 * fringe.
    if a2 < 2.0 * perimeter * fringe:
        return None
    # Inner (inset, coverage 1) points 0..n-1, then outer (coverage 0) points n..2n-1.
    flat = [0.0] * (6 * n)
    for i in range(n):
        sx = nx[i - 1] + nx[i]
        sy = ny[i - 1] + ny[i]
        s2 = sx * sx + sy * sy
        k = 2.0 / (s2 if s2 > _S2_LIMIT else _S2_LIMIT) * fringe
        sx *= k
        sy *= k
        x = xs[i]
        y = ys[i]
        flat[3 * i] = x + sx
        flat[3 * i + 1] = y + sy
        flat[3 * i + 2] = 1.0
        flat[3 * (n + i)] = x - sx
        flat[3 * (n + i) + 1] = y - sy
    points = np.frombuffer(array("d", flat)).reshape(2 * n, 3)
    if n == 3:
        idx = _fill_index(3, _TRIANGLE)
    else:
        tri = mapbox_earcut.triangulate_float64(points[:n, :2], _ring_ends(n))
        # The inset ring crosses itself when earcut's triangles outweigh it.
        ix = flat[0 : 3 * n : 3]
        iy = flat[1 : 3 * n : 3]
        ring2 = 0.0
        for i in range(n):
            ring2 += ix[i - 1] * iy[i] - ix[i] * iy[i - 1]
        ring2 = abs(ring2)
        tri2 = 0.0
        t = tri.tolist()
        for k in range(0, len(t), 3):
            p, q, r = t[k], t[k + 1], t[k + 2]
            tri2 += abs((ix[q] - ix[p]) * (iy[r] - iy[p]) - (iy[q] - iy[p]) * (ix[r] - ix[p]))
        if abs(tri2 - ring2) > 1e-6 * ring2 + 2e-9:
            return None
        idx = _fill_index(n, tri)
    out = np.empty((len(idx), 8), np.float32)
    out[:, :3] = points[idx]
    out[:, 3] = _FILL_PX
    out[:, 4:] = color
    return out


def _fill_groups(bounds: list[np.ndarray], fringe: float, color) -> np.ndarray | None:
    """Triangulates boundary loops (filled side on their left) with their AA fringe."""
    quads = []  # (n, 6, 2) fringe quads per ring: inner edge (coverage c) to outer (coverage 0)
    quad_cov = []  # (quads, c) per group
    tris = []
    tri_cov = []  # (vertices, coverage) per group
    # A lone boundary loop is always an outer one: holes need an outer around them.
    for outer, holes in [(bounds[0], [])] if len(bounds) == 1 else _group_holes(bounds):
        rings = [outer, *holes]
        area = sum(_area(r) for r in rings)  # holes count negative
        if area < fringe * fringe:
            continue  # (nearly) zero area draws nothing
        perimeter = sum(_perimeter(r) for r in rings)
        ends = np.cumsum([len(r) for r in rings], dtype=np.uint32)
        exact = np.concatenate(rings) if holes else outer
        miters = [_miters(ring) * fringe for ring in rings]
        # Mean thickness 2 * area / perimeter, in pixels (a pixel is 2 * fringe).
        thick = area / (perimeter * fringe)
        tri = None
        if thick < 1.0:
            tri = _triangulate(exact, ends, area)
            # A thin mean can hide a thick part (a blob with long spikes), so
            # only a group thin everywhere is filled as a sliver.
            if not _is_thin(tri, rings, fringe):
                tri = None
        if tri is not None:
            # Thinner than a pixel: the inset would turn it inside out. Fill the
            # exact outline at coverage t / (1 + t), ramping to 0 one pixel
            # outside it: the box filter of a sliver t pixels thick.
            fill_c = thick / (1.0 + thick)
            k_in, k_out, edge_c = 0.0, 2.0, fill_c
        else:
            fill_c = 1.0
            if holes:
                verts = np.concatenate([r + m for r, m in zip(rings, miters, strict=True)])
                inset = abs(sum(_area(r) for r in np.split(verts, ends[:-1])))
            else:
                verts = outer + miters[0]
                inset = abs(_area(verts))
            tri = verts[mapbox_earcut.triangulate_float64(verts, ends)]
            if abs(_tri_area(tri) - inset) > 1e-6 * inset + 1e-9:
                # The inset ring crosses itself, which earcut over-covers: fill
                # the exact outline with a half fringe (coverage 0.5 to 0) outside.
                tri = _triangulate(exact, ends, area)
                k_in, k_out, edge_c = 0.0, 0.5, 0.5
            else:
                k_in, k_out, edge_c = 1.0, 1.0, 1.0
        for ring, m in zip(rings, miters, strict=True):
            inner = ring + m * k_in if k_in else ring
            out = ring - m * k_out
            quads.append(np.stack((inner, out, _next(out), inner, _next(out), _next(inner)), 1))
        quad_cov.append((len(exact), edge_c))
        if len(tri):
            tris.append(tri)
            tri_cov.append((len(tri), fill_c))
    if not quads:
        return None
    quads = quads[0] if len(quads) == 1 else np.concatenate(quads)
    tris = tris[0] if len(tris) == 1 else np.concatenate(tris) if tris else np.empty((0, 2))
    nq = 6 * len(quads)
    out = np.empty((nq + len(tris), 8), np.float32)
    out[:nq, :2] = quads.reshape(-1, 2)
    cov = out[:nq].reshape(-1, 6, 8)[:, :, 2]
    cov[:] = _FRINGE_COV
    if any(c != 1.0 for _, c in quad_cov):
        cov *= np.repeat([c for _, c in quad_cov], [n for n, _ in quad_cov])[:, None]
    out[nq:, :2] = tris
    if tri_cov:
        out[nq:, 2] = np.repeat([c for _, c in tri_cov], [n for n, _ in tri_cov])
    out[:, 3] = _FILL_PX
    out[:, 4:] = color
    return out


def fill(contours: list[np.ndarray], mode: str, fringe: float, color) -> np.ndarray | None:
    """Triangulates the area enclosed by ``contours`` under a winding rule.

    Args:
        contours: (n, 2) float64 arrays of window points, implicitly closed.
        mode: A Winding value.
        fringe: Half a pixel, in points: the inset of the fill and half the
            width of its anti-aliasing fringe.
        color: Straight-alpha RGBA floats.

    Returns:
        The triangle vertex block, or None when nothing is filled.
    """
    if len(contours) == 1 and len(contours[0]) <= SMALL:
        return fill_points(contours[0].tolist(), mode, fringe, color)
    loops = []
    for c in contours:
        c = clean(c, True)
        if len(c) >= 3:
            loops.append(c)
    if not loops:
        return None
    bounds = _boundary_loops(loops, _RULES[mode])
    return _fill_groups(bounds, fringe, color) if bounds else None


def outline(paths: list[tuple[np.ndarray, bool]], mode: str) -> list[tuple[np.ndarray, bool]]:
    """The paths that a shape's stroke outlines under a winding rule other than ODD.

    The outline follows the boundary of the
    area ``fill`` would fill, so ``NONZERO`` outlines the union of overlapping
    contours and ``ABS_GEQ_TWO`` their intersection. (Under ODD every edge
    bounds the fill, so the contours are outlined as drawn and this is not
    called.) A contour that bounds the filled area whole keeps its own
    open or closed outline; where contours cross or overlap, the boundary is
    traced into closed loops. Contours that bound nothing are dropped.

    Args:
        paths: ``(points, closed)`` pairs, points as (n, 2) float64 window points.
        mode: A Winding value.

    Returns:
        The ``(points, closed)`` pairs to stroke.
    """
    rule = _RULES[mode]
    if len(paths) == 1 and len(paths[0][0]) <= SMALL:
        q = _clean_list(paths[0][0].tolist(), True)
        if len(q) < 3:
            return []
        if _is_simple_small(q):
            # A simple contour has winding +1 inside (normalised), 0 outside.
            return list(paths) if rule(1) else []
    loops = []
    owners = []  # the index in ``paths`` of each loop
    for i, (points, _) in enumerate(paths):
        c = clean(points, True)
        if len(c) >= 3:
            loops.append(c)
            owners.append(i)
    if not loops:
        return []
    out = []
    for b in _boundary_loops(loops, rule):
        # A loop that bounds the fill whole comes back as itself or reversed.
        k = next((k for k, c in enumerate(loops) if np.shares_memory(b, c)), None)
        out.append((b, True) if k is None else paths[owners[k]])
    return out


def fill_points(points: list[list[float]], mode: str, fringe: float, color) -> np.ndarray | None:
    """``fill`` for a single contour given as a list of ``[x, y]`` window points.

    A short simple contour, the most common custom shape, is tessellated in
    plain Python, which is several times faster than numpy for so few points.
    """
    q = _clean_list(points, True)
    if len(q) < 3:
        return None
    rule = _RULES[mode]
    if len(q) <= SMALL and _is_simple_small(q):
        # A simple contour has winding +1 inside (normalised), 0 outside.
        if not rule(1):
            return None
        block = _fill_small(q, fringe, color)
        if block is not None:
            return block
        p = np.array(q)
        bounds = [p if _area(p) > 0 else p[::-1]]
    else:
        bounds = _boundary_loops([np.array(q)], rule)
    return _fill_groups(bounds, fringe, color) if bounds else None


def _compiled():
    """The compiled loops, or None until a sketch has made enough fills to gain from them.

    The call that passes the gate starts their warm-up on a daemon thread and, like every call
    until it ends, returns None: the plain Python path draws meanwhile. A warm-up that fails
    leaves Kiln on that path for good.
    """
    global _cold_fills
    if _kernels is None and _warm_thread is None:
        _cold_fills += 1
        if _cold_fills > _COLD_FILLS:
            _start_warm_up()
    return _kernels


def _start_warm_up() -> None:
    global _warm_thread
    with _warm_lock:
        if _warm_thread is None:
            _warm_thread = threading.Thread(target=_warm_up, name="kiln-tessellate", daemon=True)
            _warm_thread.start()


def _warm_up() -> None:
    """Imports the compiled loops and calls each once, then publishes them."""
    global _kernels
    try:
        from kiln.graphics import _tessellate_kernels

        _tessellate_kernels.warm_up()
    except Exception as error:
        warnings.warn(
            f"Kiln could not load its compiled tessellation ({error!r}); "
            "it keeps drawing shapes on the slower Python path.",
            RuntimeWarning,
            stacklevel=1,
        )
        return
    _kernels = _tessellate_kernels  # last, in one assignment: the loops are all ready


def fill_flat(
    flat: list[float], matrix: tuple[float, float, float, float, float, float], fringe: float, color
) -> np.ndarray | None:
    """The fill block of one short simple polygon given in local coordinates, or None.

    Gives the block ``fill_points`` gives for the same polygon after the transform, in
    compiled loops. None means the polygon is not a short simple ring at least a pixel thick,
    or the loops are not loaded yet, and is left to ``fill_points``.

    Args:
        flat: x0, y0, x1, y1, ... of the contour in local coordinates.
        matrix: The transform (m00, m01, m10, m11, tx, ty).
        fringe: Half the anti-aliasing fringe, in points.
        color: The fill colour.
    """
    kernels = _compiled()
    if kernels is None:
        return None
    ring = kernels.inset(flat, *matrix, fringe)
    n = len(ring) // 2
    if not n:
        return None
    if n == 3:
        block = kernels.block(ring, _TRIANGLE, False, *color)
    else:
        tri = mapbox_earcut.triangulate_float64(ring[:n], _ring_ends(n))
        block = kernels.block(ring, tri, True, *color)
    return block if len(block) else None


def _clean_list(points: list[list[float]], closed: bool) -> list[list[float]]:
    """``clean`` for a list of points."""
    q = points[:1]
    for p in points:
        if p != q[-1]:
            q.append(p)
    if closed:
        while len(q) > 1 and q[-1] == q[0]:
            q.pop()
    return q


def _strip_index(sections: int, closed: bool) -> np.ndarray:
    """Point indices of the quad strips joining consecutive stroke sections (4 points each)."""
    key = -sections if closed else sections
    idx = _STRIPS.get(key)
    if idx is None:
        idx = (4 * np.arange(sections if closed else sections - 1)[:, None] + _STRIP).reshape(-1)
        if closed:
            idx %= 4 * sections
        _STRIPS[key] = idx
    return idx


def _stroke_small(pts: list[list[float]], closed: bool, width: float, fringe: float, color):
    """The stroke block of one short path, in plain Python: the same block as ``_stroke_paths``."""
    q = _clean_list(pts, closed)
    n = len(q)
    if n < 2:
        return None
    closed = closed and n >= 3
    peak = min(width / (2.0 * fringe), 1.0)
    hw = 0.5 * width
    o_out = hw + fringe
    o_in = abs(hw - fringe)
    segs = n if closed else n - 1
    ux = [0.0] * segs
    uy = [0.0] * segs
    ln = [0.0] * segs
    for i in range(segs):
        x0, y0 = q[i]
        x1, y1 = q[i + 1 if i + 1 < n else 0]
        dx = x1 - x0
        dy = y1 - y0
        length = math.sqrt(dx * dx + dy * dy)
        ln[i] = length
        ux[i] = dx / length
        uy[i] = dy / length
    sections = []  # (x, y, left normal x, y, right normal x, y, core coverage)
    if not closed:
        x, y = q[0]
        a0 = min(fringe, 0.5 * ln[0])
        nx, ny = -uy[0], ux[0]
        sections.append((x - ux[0] * fringe, y - uy[0] * fringe, nx, ny, nx, ny, 0.0))
        sections.append((x + ux[0] * a0, y + uy[0] * a0, nx, ny, nx, ny, peak))
    for v in range(n) if closed else range(1, n - 1):
        x, y = q[v]
        h = v - 1  # the segment into v (-1 wraps round for closed paths)
        n0x, n0y, n1x, n1y = -uy[h], ux[h], -uy[v], ux[v]
        sx = n0x + n1x
        sy = n0y + n1y
        s2 = sx * sx + sy * sy
        k = 2.0 / max(s2, 1e-12)
        mx = sx * k
        my = sy * k
        bevel = s2 < _S2_LIMIT
        tan_half = math.sqrt(max(4.0 - s2, 0.0) / max(s2, 1e-12))
        inner_ok = o_out * tan_half <= min(ln[h], ln[v])
        if bevel or not inner_ok:
            # Two sections, each with its own segment's normal where the join splits.
            turn_left = n0x * n1y - n0y * n1x > 0.0
            for ox, oy in ((n0x, n0y), (n1x, n1y)):
                ix, iy = (mx, my) if inner_ok else (ox, oy)
                if not bevel:
                    ox, oy = mx, my
                if turn_left:
                    sections.append((x, y, ix, iy, ox, oy, peak))
                else:
                    sections.append((x, y, ox, oy, ix, iy, peak))
        else:
            sections.append((x, y, mx, my, mx, my, peak))
    if not closed:
        x, y = q[-1]
        a1 = min(fringe, 0.5 * ln[-1])
        nx, ny = -uy[-1], ux[-1]
        sections.append((x - ux[-1] * a1, y - uy[-1] * a1, nx, ny, nx, ny, peak))
        sections.append((x + ux[-1] * fringe, y + uy[-1] * fringe, nx, ny, nx, ny, 0.0))
    # Four points per section: left fringe, left core, right core, right fringe.
    flat = []
    for x, y, lx, ly, rx, ry, c in sections:
        flat += (
            x + lx * o_out, y + ly * o_out, 0.0, x + lx * o_in, y + ly * o_in, c,
            x - rx * o_in, y - ry * o_in, c, x - rx * o_out, y - ry * o_out, 0.0,
        )  # fmt: skip
    points = np.frombuffer(array("d", flat)).reshape(-1, 3)
    idx = _strip_index(len(sections), closed)
    out = np.empty((len(idx), 8), np.float32)
    out[:, :3] = points[idx]
    out[:, 3] = width / (2.0 * fringe)
    out[:, 4:] = color
    return out


def _stroke_paths(paths: list[tuple[np.ndarray, bool]], width: float, fringe: float, color):
    """``stroke`` for any number of paths of any length, in numpy."""
    # Strokes thinner than a pixel fade instead of thinning, like the SDF strokes.
    peak = min(width / (2.0 * fringe), 1.0)
    hw = 0.5 * width
    o_out = hw + fringe
    # The core band between the fringes. A stroke thinner than a pixel gets a
    # band 1 - width pixels wide at coverage ``peak``: its box filter.
    o_in = abs(hw - fringe)
    pos = []
    cov = []
    for points, closed in paths:
        p = clean(points, closed)
        if len(p) < 2:
            continue
        closed = closed and len(p) >= 3
        d = (_next(p) - p) if closed else (p[1:] - p[:-1])
        length = np.sqrt(np.einsum("ij,ij->i", d, d))
        u = d / length[:, None]
        n = u[:, ::-1] * _LEFT
        if closed:
            sv, n0, n1 = p, _prev(n), n
        else:
            sv, n0, n1 = p[1:-1], n[:-1], n[1:]
        s = n0 + n1
        # |s|^2 = 4 cos^2(half turn), so the miter point offset per unit width is s * 2 / |s|^2.
        s2 = np.einsum("ij,ij->i", s, s)
        miter = s * (2.0 / np.maximum(s2, 1e-12))[:, None]
        # Outer side: mitred up to the limit, else bevelled (each segment's own normal).
        bevel = s2 < _S2_LIMIT
        # Inner side: the exact miter point while it lies within both segments
        # (it is o * tan(half turn) along each); otherwise each segment keeps its
        # own square end there and the two overlap, so the band never has a gap.
        if closed:
            l0, l1 = _prev(length), length
        else:
            l0, l1 = length[:-1], length[1:]
        tan_half = np.sqrt(np.maximum(4.0 - s2, 0.0) / np.maximum(s2, 1e-12))
        inner_ok = o_out * tan_half <= np.minimum(l0, l1)
        left = right = miter
        split = bevel | ~inner_ok
        if split.any():
            # Two sections where the join splits: section A ends the previous
            # segment, section B starts the next one.
            k = np.repeat(np.arange(len(sv)), 1 + split)
            first = np.ones(len(k), bool)
            first[1:] = k[1:] != k[:-1]
            own = np.where(first[:, None], n0[k], n1[k])
            inner = np.where(inner_ok[k][:, None], miter[k], own)
            outer = np.where(bevel[k][:, None], own, miter[k])
            # Turning left (towards +n), the outer side is the right one.
            turn_left = (n0[:, 0] * n1[:, 1] - n0[:, 1] * n1[:, 0] > 0.0)[k][:, None]
            left = np.where(turn_left, inner, outer)
            right = np.where(turn_left, outer, inner)
            sv = sv[k]
        sc = np.full(len(sv), peak)
        if not closed:
            # Butt ends: the coverage ramps to 0 across one pixel centred on each end point.
            a0 = min(fringe, 0.5 * length[0])
            a1 = min(fringe, 0.5 * length[-1])
            ends = np.array(
                (p[0] - u[0] * fringe, p[0] + u[0] * a0, p[-1] - u[-1] * a1, p[-1] + u[-1] * fringe)
            )
            normals = np.array((n[0], n[0], n[-1], n[-1]))
            sv = np.concatenate((ends[:2], sv, ends[2:]))
            left = np.concatenate((normals[:2], left, normals[2:]))
            right = np.concatenate((normals[:2], right, normals[2:]))
            sc = np.concatenate(((0.0, peak), sc, (peak, 0.0)))
        # Four points per section: left fringe, left core, right core, right fringe.
        pts = np.stack(
            (sv + left * o_out, sv + left * o_in, sv - right * o_in, sv - right * o_out), 1
        ).reshape(-1, 2)
        pc = np.zeros((len(sv), 4))
        pc[:, 1] = sc
        pc[:, 2] = sc
        # Section i's points are 4i..4i+3, so the strip to section i + 1 is 4i + _STRIP.
        idx = _strip_index(len(sv), closed)
        pos.append(pts[idx])
        cov.append(pc.reshape(-1)[idx])
    if not pos:
        return None
    out = np.empty((sum(len(q) for q in pos), 8), np.float32)
    out[:, :2] = pos[0] if len(pos) == 1 else np.concatenate(pos)
    out[:, 2] = cov[0] if len(cov) == 1 else np.concatenate(cov)
    out[:, 3] = width / (2.0 * fringe)
    out[:, 4:] = color
    return out


def stroke(paths: list[tuple[np.ndarray, bool]], width: float, fringe: float, color):
    """Builds the outline of each path, ``width`` points wide, with mitred joins.

    Joins sharper than MITER_LIMIT become bevels. Open paths have butt ends at
    their end points, like GL lines.

    Args:
        paths: ``(points, closed)`` pairs, points as (n, 2) float64 window points.
        width: Stroke width in points.
        fringe: Half a pixel, in points: half the width of the anti-aliasing fringe.
        color: Straight-alpha RGBA floats.

    Returns:
        The triangle vertex block, or None when nothing is drawn.
    """
    if width <= 0.0:
        return None
    if len(paths) == 1 and len(paths[0][0]) <= SMALL:
        return _stroke_small(paths[0][0].tolist(), paths[0][1], width, fringe, color)
    return _stroke_paths(paths, width, fringe, color)


def stroke_points(points: list[list[float]], closed: bool, width: float, fringe: float, color):
    """``stroke`` for a single path given as a list of ``[x, y]`` window points."""
    if width <= 0.0:
        return None
    if len(points) <= SMALL:
        return _stroke_small(points, closed, width, fringe, color)
    return _stroke_paths([(np.array(points), closed)], width, fringe, color)
