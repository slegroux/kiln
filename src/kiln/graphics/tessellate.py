"""CPU tessellation for the mesh batch: winding-rule fills, mitred strokes, fringe AA.

Everything here works in window points, after the current transform, so
stroke widths and the anti-aliasing fringe stay constant whatever the scale.
The output is a block of triangle vertices, an (m, 8) float32 array of
``[x, y, coverage, stroke_px, r, g, b, a]`` that the mesh batch draws as is.
``stroke_px`` is the stroke width in pixels (-1 for fills); with
BlendMode.DISABLED, mesh.frag thresholds coverage with it as sdf.frag does.

Anti-aliasing is nanovg-style fringe AA: every edge of a fill or stroke gets
an extra one-pixel quad strip whose per-vertex coverage ramps from 1 to 0, so
an edge pixel is half covered exactly where the SDF shapes are (coverage 0.5
on the outline). Fills are inset half a pixel before triangulation, so the
fill triangles and the fringe meet without overlapping. Where a feature is
thinner than about a pixel the inset ring would cross itself; such a group
fills its exact outline instead, with a half fringe (0.5 to 0) outside it.

Strokes are quad strips built in window points. Joins are mitred up to
MITER_LIMIT and bevelled beyond it. On the inner side of a join the exact
miter point is used while it lies within both segments; otherwise both
segments end square there and overlap, which never leaves a gap (a
translucent stroke shows the overlap, as oF's GL lines do).

Fills follow the five winding rules of ``PolyWindingMode`` exactly, including
self-intersecting paths:

- When no two edges cross (the common case), each contour is either a
  boundary of the filled area or not, decided by the winding numbers on its
  two sides.
- When edges cross, the edges are split at every crossing, the winding number
  on each side of each piece decides whether it bounds the fill, and the
  bounding pieces are traced back into loops. This costs O(edges^2) for the
  winding test, so very large self-intersecting shapes are slower.

The boundary loops are then triangulated with earcut, outer loops with their
holes. Winding numbers are counted like oF's tessellator (libtess2 with an
automatic normal): the orientation that gives the shape a positive total
signed area counts as positive, so a single contour has winding +1 whichever
way it is drawn.
"""

import math

import mapbox_earcut
import numpy as np

# Joins whose miter is longer than MITER_LIMIT half-widths become bevels (the
# SVG default ratio). The same limit caps the fill inset at sharp spikes.
# oF's outlines are GL lines with no joins at all, so oF has no equivalent.
MITER_LIMIT = 4.0
_COS_LIMIT = 1.0 / MITER_LIMIT

# Offset of the winding-number probes from an edge, in points.
_PROBE = 1e-5

# Winding rules by PolyWindingMode value: ODD, NONZERO, POSITIVE, NEGATIVE, ABS_GEQ_TWO.
_RULES = (
    lambda w: (w & 1) != 0,
    lambda w: w != 0,
    lambda w: w > 0,
    lambda w: w < 0,
    lambda w: np.abs(w) >= 2,
)

# Triangles joining the 4 points of stroke section a (0..3) to those of b (4..7):
# outer fringe, core, other fringe.
_STRIP = np.array([0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6])
# Coverage of the 6 vertices of a fill fringe quad (inner, outer, outer', inner, outer', inner').
_FRINGE_COV = np.array((1.0, 0.0, 0.0, 1.0, 0.0, 1.0))
_LEFT = np.array((-1.0, 1.0))  # (x, y)[::-1] * _LEFT is (-y, x), the left normal

# The stroke_px value of fill vertices.
_FILL_PX = -1.0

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


def _miters(p: np.ndarray) -> np.ndarray:
    """Per-vertex miter vectors of a closed ring, on the left of its direction.

    Each has length 1 / cos(half turn), capped at MITER_LIMIT, so ``p + m * w``
    lies ``w`` from both adjacent edges (up to the cap). A vertex where the
    ring turns straight back gets a zero vector.
    """
    n = _unit_left(_next(p) - p)
    s = _prev(n) + n
    # |s| = 2 cos(half turn), so m = s / (2 cos^2) = s * 2 / |s|^2.
    s2 = np.maximum(np.einsum("ij,ij->i", s, s), 4.0 * _COS_LIMIT * _COS_LIMIT)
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
    return abs(turning - math.tau) < 1e-6


def _is_simple_small(pts: list[list[float]]) -> bool:
    """True when no two edges of a small closed ring cross (plain Python, O(n^2))."""
    n = len(pts)
    for i in range(n - 2):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        ex = bx - ax
        ey = by - ay
        for j in range(i + 2, n if i else n - 1):
            cx, cy = pts[j]
            dx, dy = pts[(j + 1) % n]
            fx = dx - cx
            fy = dy - cy
            if (ex * (cy - ay) - ey * (cx - ax)) * (ex * (dy - ay) - ey * (dx - ax)) < 0.0 and (
                fx * (ay - cy) - fy * (ax - cx)
            ) * (fx * (by - cy) - fy * (bx - cx)) < 0.0:
                return False
    return True


def _winding(q: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Winding numbers of points ``q`` (P, 2) around the edges a[i] -> b[i]."""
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


def _crossings(a: np.ndarray, b: np.ndarray):
    """Proper crossings between edges a[i] -> b[i]: (i, j, t on i, u on j, point)."""
    n = len(a)
    xmin = np.minimum(a[:, 0], b[:, 0])
    xmax = np.maximum(a[:, 0], b[:, 0])
    order = np.argsort(xmin, kind="stable")
    hi = np.searchsorted(xmin[order], xmax[order], side="right")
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
    near = (ylo[i] <= yhi[j]) & (ylo[j] <= yhi[i])
    i = i[near]
    j = j[near]
    p = a[i]
    r = b[i] - p
    s = b[j] - a[j]
    qp = a[j] - p
    den = r[:, 0] * s[:, 1] - r[:, 1] * s[:, 0]
    scale = np.hypot(r[:, 0], r[:, 1]) * np.hypot(s[:, 0], s[:, 1])
    ok = np.abs(den) > 1e-12 * scale
    den = np.where(ok, den, 1.0)
    t = (qp[:, 0] * s[:, 1] - qp[:, 1] * s[:, 0]) / den
    u = (qp[:, 0] * r[:, 1] - qp[:, 1] * r[:, 0]) / den
    eps = 1e-9
    ok &= (t > eps) & (t < 1 - eps) & (u > eps) & (u < 1 - eps)
    if not ok.any():
        return None
    t = t[ok]
    return i[ok], j[ok], t, u[ok], p[ok] + r[ok] * t[:, None]


def _boundary_loops(loops: list[np.ndarray], rule) -> list[np.ndarray]:
    """The loops bounding the filled area, each with the filled side on its left.

    Outer boundaries come out with positive area and holes with negative area.
    """
    if len(loops) == 1:
        p = loops[0]
        d = _next(p) - p
        areas = [0.5 * float(p[:, 0] @ d[:, 1] - p[:, 1] @ d[:, 0])]
    else:
        areas = [_area(p) for p in loops]
    if len(loops) == 1 and (_is_simple_small(p.tolist()) if len(p) <= 12 else _is_convex(d)):
        crossing = None
    else:
        a = np.concatenate(loops)
        b = np.concatenate([_next(p) for p in loops])
        crossing = _crossings(a, b)
    if crossing is None:
        if len(loops) == 1:
            # Normalised winding: +1 inside, 0 outside.
            if not rule(1):
                return []
            return [loops[0] if areas[0] > 0 else loops[0][::-1]]
    sign = 1 if sum(areas) >= 0.0 else -1
    if crossing is None:
        # Each contour bounds the fill or not as a whole; probe one edge per contour.
        mids = []
        normals = []
        for p in loops:
            e = p[1] - p[0]
            mids.append(p[0] + 0.5 * e)
            normals.append((-e[1], e[0]))
        mids = np.array(mids)
        normals = np.array(normals, float)
        normals /= np.hypot(normals[:, 0], normals[:, 1])[:, None]
        probes = np.concatenate((mids + normals * _PROBE, mids - normals * _PROBE))
        w = sign * _winding(probes, a, b)
        k = len(loops)
        left = rule(w[:k])
        right = rule(w[k:])
        pairs = zip(loops, left, right, strict=True)
        return [p if lf else p[::-1] for p, lf, rt in pairs if lf != rt]

    # Split every edge at its crossings, into pieces start -> end.
    i, j, t, u, pts = crossing
    edge = np.concatenate((np.arange(len(a)), i, j))
    param = np.concatenate((np.zeros(len(a)), t, u))
    start = np.concatenate((a, pts, pts))
    order = np.lexsort((param, edge))
    edge = edge[order]
    start = start[order]
    same = np.zeros(len(edge), bool)
    same[:-1] = edge[1:] == edge[:-1]
    end = np.where(same[:, None], _next(start), b[edge])
    d = end - start
    length = np.hypot(d[:, 0], d[:, 1])
    keep = length > 0.0
    start, end, d, length = start[keep], end[keep], d[keep], length[keep]
    mid = start + 0.5 * d
    normal = np.column_stack((-d[:, 1], d[:, 0])) / length[:, None] * _PROBE
    w = sign * _winding(np.concatenate((mid + normal, mid - normal)), a, b)
    k = len(mid)
    left = rule(w[:k])
    right = rule(w[k:])
    bound = left != right
    flip = right[bound]
    s0 = np.where(flip[:, None], end[bound], start[bound]).tolist()
    s1 = np.where(flip[:, None], start[bound], end[bound]).tolist()
    return _trace([tuple(p) for p in s0], [tuple(p) for p in s1])


def _trace(s0: list[tuple], s1: list[tuple]) -> list[np.ndarray]:
    """Links directed pieces s0[k] -> s1[k] into closed loops.

    Where several pieces leave a vertex, the loop takes the first one clockwise
    from the way it came in, which keeps the filled region on its left and
    separates regions that only touch at that vertex.
    """
    outgoing: dict[tuple, list[int]] = {}
    for k, p in enumerate(s0):
        outgoing.setdefault(p, []).append(k)
    used = [False] * len(s0)
    loops = []
    for k0 in range(len(s0)):
        if used[k0]:
            continue
        loop = []
        k = k0
        while True:
            used[k] = True
            loop.append(s0[k])
            at = s1[k]
            options = [c for c in outgoing.get(at, ()) if not used[c] or c == k0]
            if not options:
                break
            if len(options) > 1:
                back = math.atan2(s0[k][1] - at[1], s0[k][0] - at[0])

                def clockwise(c, back=back, at=at):
                    to = s1[c]
                    turn = (back - math.atan2(to[1] - at[1], to[0] - at[0])) % math.tau
                    return turn if turn > 0.0 else math.tau

                options.sort(key=clockwise)
            k = options[0]
            if k == k0:
                break
        if len(loop) >= 3:
            loops.append(np.array(loop))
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
        # A probe just left of the hole's first edge lies in its parent's fill.
        e = h[1] - h[0]
        probe = (h[0] + 0.5 * e + np.array((-e[1], e[0])) / math.hypot(*e) * _PROBE)[None]
        best = None
        for g, p in enumerate(outers):
            if _winding(probe, p, _next(p))[0] != 0 and (best is None or sizes[g] < sizes[best]):
                best = g
        if best is not None:
            groups[best][1].append(h)
    return groups


def fill(contours: list[np.ndarray], mode: int, fringe: float, color) -> np.ndarray | None:
    """Triangulates the area enclosed by ``contours`` under a winding rule.

    Args:
        contours: (n, 2) float64 arrays of window points, implicitly closed.
        mode: A PolyWindingMode value.
        fringe: Half a pixel, in points: the inset of the fill and half the
            width of its anti-aliasing fringe.
        color: Straight-alpha RGBA floats.

    Returns:
        The triangle vertex block, or None when nothing is filled.
    """
    loops = []
    for c in contours:
        c = clean(c, True)
        if len(c) >= 3:
            loops.append(c)
    if not loops:
        return None
    fringes = []  # (n, 6, 2) quads per ring: inner edge (coverage c) to outer (coverage 0)
    halves = []  # True for rings whose fringe starts at coverage 0.5 (see below)
    fills = []
    bounds = _boundary_loops(loops, _RULES[mode])
    # A lone boundary loop is always an outer one: holes need an outer around them.
    for outer, holes in [(bounds[0], [])] if len(bounds) == 1 else _group_holes(bounds):
        rings = [outer, *holes]
        miters = [_miters(ring) * fringe for ring in rings]
        if holes:
            ends = np.cumsum([len(r) for r in rings], dtype=np.uint32)
            verts = np.concatenate([r + m for r, m in zip(rings, miters, strict=True)])
            area = abs(sum(_area(r) for r in np.split(verts, ends[:-1])))
        else:
            ends = np.array([len(outer)], np.uint32)
            verts = outer + miters[0]
            area = abs(_area(verts))
        tri = verts[mapbox_earcut.triangulate_float64(verts, ends)]
        # Exact AA insets the fill half a pixel. Features thinner than about a
        # pixel make the inset ring cross itself, which earcut over-covers; the
        # triangles then outweigh the ring's area, and the group falls back to
        # filling its exact outline with a half fringe (coverage 0.5 to 0) outside.
        half = abs(_tri_area(tri) - area) > 1e-6 * area + 1e-9
        if half:
            verts = np.concatenate(rings)
            tri = verts[mapbox_earcut.triangulate_float64(verts, ends)]
            miters = [0.5 * m for m in miters]
        for ring, m in zip(rings, miters, strict=True):
            inner = ring if half else ring + m
            out = ring - m
            fringes.append(np.stack((inner, out, _next(out), inner, _next(out), _next(inner)), 1))
            halves.append(np.full(len(ring), half))
        if len(tri):
            fills.append(tri)
    if not fringes:
        return None
    quads = fringes[0] if len(fringes) == 1 else np.concatenate(fringes)
    tris = fills[0] if len(fills) == 1 else np.concatenate(fills) if fills else np.empty((0, 2))
    nq = 6 * len(quads)
    out = np.empty((nq + len(tris), 8), np.float32)
    out[:nq, :2] = quads.reshape(-1, 2)
    cov = out[:nq].reshape(-1, 6, 8)[:, :, 2]
    cov[:] = _FRINGE_COV
    if any(h[0] for h in halves):
        cov[np.concatenate(halves)] *= 0.5
    out[nq:, :2] = tris
    out[nq:, 2] = 1.0
    out[:, 3] = _FILL_PX
    out[:, 4:] = color
    return out


def stroke(paths: list[tuple[np.ndarray, bool]], width: float, fringe: float, color):
    """Builds the outline of each path, ``width`` points wide, with mitred joins.

    Joins sharper than MITER_LIMIT become bevels. Open paths have butt ends at
    their end points, like oF's GL lines.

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
    # Strokes thinner than a pixel fade instead of thinning, like the SDF strokes.
    peak = min(width / (2.0 * fringe), 1.0)
    hw = 0.5 * width
    o_out = hw + fringe
    o_in = max(hw - fringe, 0.0)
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
        bevel = s2 < 4.0 * _COS_LIMIT * _COS_LIMIT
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
        idx = (4 * np.arange(len(sv) if closed else len(sv) - 1)[:, None] + _STRIP).reshape(-1)
        if closed:
            idx %= len(pts)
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
