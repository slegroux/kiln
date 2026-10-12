"""Custom shapes: ``with shape()``, vertices, curves, beziers and contours.

Named after openFrameworks' ofBeginShape family. A shape is collected in
local coordinates and tessellated on the CPU at the end of the ``with
shape()`` block, with the transform current at that moment, into the
renderer's mesh batch. Fills are triangulated under the current
``Winding``; outlines are mitred strokes ``stroke(width=)`` points
wide whatever the scale, drawn over the fill when a stroke colour is set.
Both get a one-pixel anti-aliased fringe, so their edges match the SDF
shapes.
"""

from collections.abc import Iterable

import numpy as np

from kiln import _state
from kiln.graphics import tessellate
from kiln.graphics._style import Winding, WindingValue
from kiln.graphics.renderer import MESH


class _Shape:
    """The shape being built: finished contours plus the current one."""

    __slots__ = ("contours", "points", "curve", "active")

    def __init__(self) -> None:
        self.reset()
        self.active = False  # inside a ``with shape():`` block

    def reset(self) -> None:
        self.contours: list[tuple[list[float], bool]] = []
        self.points: list[float] = []  # x0, y0, x1, y1, ... of the current contour
        self.curve: list[tuple[float, float]] = []  # pending curve_vertex points

    def next_contour(self, close: bool) -> None:
        if self.points:
            self.contours.append((self.points, close))
        self.points = []
        self.curve = []


_shape = _Shape()


def _catmull_rom(points: list[float], p0, p1, p2, p3, resolution: int) -> None:
    """Appends oF's Catmull-Rom segment from p1 to p2 (ofPolyline::curveTo) to ``points``."""
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = p0, p1, p2, p3
    ax = -x0 + 3.0 * x1 - 3.0 * x2 + x3
    ay = -y0 + 3.0 * y1 - 3.0 * y2 + y3
    bx = 2.0 * x0 - 5.0 * x1 + 4.0 * x2 - x3
    by = 2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3
    cx = x2 - x0
    cy = y2 - y0
    steps = max(resolution - 1, 1)
    for i in range(resolution):
        t = i / steps
        points.append(0.5 * (2.0 * x1 + t * (cx + t * (bx + t * ax))))
        points.append(0.5 * (2.0 * y1 + t * (cy + t * (by + t * ay))))


def _bezier(points: list[float], cx1, cy1, cx2, cy2, x, y, resolution: int) -> None:
    """Appends a cubic bezier from the last point of ``points`` (ofPolyline::bezierTo)."""
    x0 = points[-2]
    y0 = points[-1]
    for i in range(1, resolution + 1):
        t = i / resolution
        s = 1.0 - t
        a = s * s * s
        b = 3.0 * s * s * t
        c = 3.0 * s * t * t
        d = t * t * t
        points.append(a * x0 + b * cx1 + c * cx2 + d * x)
        points.append(a * y0 + b * cy1 + c * cy2 + d * y)


def _draw(contours: list[tuple[list[float], bool]]) -> None:
    """Tessellates contours (local coordinates) with the current style and transform.

    The shape is filled in the ``fill`` colour and then outlined in the
    ``stroke`` colour, each when it is not None. NaN and infinite points are
    dropped, so the rest of the shape still draws.
    """
    r = _state.renderer
    s = r.style
    fill_rgba = s._fill_rgba
    line_rgba = s._stroke_rgba
    if fill_rgba is None and line_rgba is None:
        return
    m00, m01, m10, m11, tx, ty = r.matrix
    # Half a pixel of the target (the window's or the Fbo's): the anti-aliasing fringe's half width.
    fringe = r.fringe()
    stroked = line_rgba is not None
    blocks = []
    if len(contours) == 1 and len(contours[0][0]) <= 2 * tessellate.SMALL:
        # A short single contour, the common case, stays in plain Python.
        pts, closed = contours[0]
        world = []
        for k in range(0, len(pts), 2):
            x = pts[k]
            y = pts[k + 1]
            wx = x * m00 + y * m01 + tx
            wy = x * m10 + y * m11 + ty
            if wx - wx == 0.0 and wy - wy == 0.0:  # false for NaN and infinities
                world.append([wx, wy])
        if fill_rgba is not None:
            blocks.append(tessellate.fill_points(world, s.winding, fringe, fill_rgba))
        if stroked and s.winding == Winding.ODD:
            blocks.append(
                tessellate.stroke_points(world, closed, s.stroke_width, fringe, line_rgba)
            )
        elif stroked:
            paths = tessellate.outline([(np.array(world).reshape(-1, 2), closed)], s.winding)
            if paths:
                blocks.append(tessellate.stroke(paths, s.stroke_width, fringe, line_rgba))
    else:
        flat = np.array([v for pts, _ in contours for v in pts]) if len(contours) > 1 else None
        local = (np.array(contours[0][0]) if flat is None else flat).reshape(-1, 2)
        counts = [len(pts) // 2 for pts, _ in contours]
        finite = np.isfinite(local).all(axis=1)
        if not finite.all():
            counts = np.add.reduceat(finite, np.cumsum([0, *counts[:-1]])).tolist()
            local = local[finite]
        world = local @ np.array(((m00, m10), (m01, m11))) + (tx, ty)
        parts = [world] if len(contours) == 1 else np.split(world, np.cumsum(counts)[:-1])
        if fill_rgba is not None:
            blocks.append(tessellate.fill(parts, s.winding, fringe, fill_rgba))
        if stroked:
            paths = list(zip(parts, [c for _, c in contours], strict=True))
            if s.winding != Winding.ODD:
                paths = tessellate.outline(paths, s.winding)
            if paths:
                blocks.append(tessellate.stroke(paths, s.stroke_width, fringe, line_rgba))
    for block in blocks:
        if block is not None:
            if r.open_batch != MESH:
                r.open_segment(MESH)
            r.push_mesh(block)


class _ShapeScope:
    """What ``shape()`` returns: collects the shape in the block, draws it at the end."""

    __slots__ = ("close",)

    def __init__(self, close: bool) -> None:
        self.close = close

    def __enter__(self) -> "_ShapeScope":
        if _shape.active:
            raise RuntimeError(
                "with shape(): shapes don't nest; end the outer shape first, or use "
                "next_contour() for another contour of the same shape"
            )
        _shape.reset()
        _shape.active = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        _shape.active = False
        if exc_type is not None:
            _shape.reset()  # the block raised: its half-built shape is dropped, not drawn
            return
        s = _shape
        s.next_contour(self.close)
        contours = s.contours
        s.contours = []
        if contours:
            _draw(contours)


def shape(close: bool = False) -> _ShapeScope:
    """Builds a custom shape in a ``with`` block and draws it at the block's end.

    Equivalent to ofBeginShape and ofEndShape. Add points inside the block
    with ``vertex`` and friends; anything collected before the block is
    discarded::

        with kiln.shape(close=True):
            kiln.vertex(10, 10)
            kiln.vertex(90, 10)
            kiln.vertex(50, 80)

    If the block raises, the shape is dropped and nothing is drawn.

    With a ``fill`` colour the shape is filled (every contour is implicitly
    closed) following the current ``winding`` rule. With a ``stroke`` colour it
    is outlined ``stroke(width=)`` points wide with mitred corners, on top of
    its fill; ``close`` joins the last contour's end back to its start (the
    outline is open unless ``close``). With the default
    ``Winding.ODD`` each contour is outlined as drawn. With another
    rule the outline follows the boundary of what that rule fills, as oF's
    ofPath does: ``NONZERO`` outlines the union of overlapping contours and
    ``ABS_GEQ_TWO`` their intersection, with no interior edges. The transform
    is the one current at the end of the block, as in oF's ofEndShape.

    Filling contours that cross or touch costs O(edges^2) or more, since
    every crossing splits edges: a scribble of 20 points that crosses itself
    everywhere takes about 5 ms to fill, 80 points 60-100 ms and 160 points
    several hundred, where a simple contour of the same size takes under a
    millisecond. Outlining such a shape under a rule other than ODD costs
    about a tenth of that. Keep heavily self-crossing shapes small, or few
    per frame.

    Args:
        close: Close the outline of the last contour.

    Returns:
        A context manager.
    """
    return _ShapeScope(close)


def next_contour(close: bool = False) -> None:
    """Ends the current contour and starts a new one in the same shape. Equivalent to ofNextContour.

    Contours are filled together, so a contour inside another one makes a
    hole (under the default ``Winding.ODD``).

    Args:
        close: Close the outline of the contour being ended.
    """
    _shape.next_contour(close)


def vertex(x: float, y: float, z: float = 0.0) -> None:
    """Adds a corner point to the current shape. Equivalent to ofVertex.

    Args:
        x: Point x.
        y: Point y.
        z: Accepted for oF parity and ignored: Kiln is 2D.
    """
    s = _shape
    s.points.append(x)
    s.points.append(y)
    if s.curve:
        s.curve = []


def vertices(points: Iterable[Iterable[float]] | np.ndarray) -> None:
    """Adds many corner points to the current shape at once. Equivalent to ofVertices.

    Args:
        points: An (n, 2) array-like of (x, y), or (n, 3) with z ignored.
    """
    p = np.asarray(points, dtype=np.float64)
    if p.size == 0:
        return
    if p.ndim != 2 or p.shape[1] not in (2, 3):
        raise ValueError(f"vertices() needs an (n, 2) or (n, 3) array of points, got {p.shape}")
    s = _shape
    s.points.extend(p[:, :2].ravel().tolist())
    s.curve = []


def curve_vertex(x: float, y: float, z: float = 0.0) -> None:
    """Adds a point of a smooth Catmull-Rom curve to the current shape. Equivalent to ofCurveVertex.

    As in oF, the curve passes through every curve point except the first and
    the last, which only steer its start and end: four curve points draw the
    stretch between the second and the third. ``curve_resolution`` sets
    the number of points per stretch. A ``vertex`` or ``bezier_vertex`` ends
    the curve.

    Args:
        x: Point x.
        y: Point y.
        z: Accepted for oF parity and ignored: Kiln is 2D.
    """
    s = _shape
    c = s.curve
    c.append((x, y))
    if len(c) == 4:
        _catmull_rom(s.points, *c, _state.renderer.style.curve_resolution)
        del c[0]


def bezier_vertex(cx1: float, cy1: float, cx2: float, cy2: float, x: float, y: float) -> None:
    """Adds a cubic bezier from the shape's last point to (x, y). Equivalent to ofBezierVertex.

    (cx1, cy1) and (cx2, cy2) are the control points: the curve leaves the
    last point towards the first and arrives at (x, y) from the second. As in
    oF, it needs a previous point in the contour (start with ``vertex``) and
    is ignored otherwise. ``curve_resolution`` sets its number of points.

    Args:
        cx1: First control point x.
        cy1: First control point y.
        cx2: Second control point x.
        cy2: Second control point y.
        x: End point x.
        y: End point y.
    """
    s = _shape
    s.curve = []
    if s.points:
        _bezier(s.points, cx1, cy1, cx2, cy2, x, y, _state.renderer.style.curve_resolution)


def bezier(
    x0: float, y0: float, x1: float, y1: float, x2: float, y2: float, x3: float, y3: float
) -> None:
    """Draws a cubic bezier from (x0, y0) to (x3, y3). Equivalent to ofDrawBezier.

    (x1, y1) and (x2, y2) are the control points. Like oF it follows the fill
    state: use ``fill(None)`` and a ``stroke`` colour for a curve line; with a
    fill colour it fills the area between the curve and its chord.

    Args:
        x0: Start x.
        y0: Start y.
        x1: First control point x.
        y1: First control point y.
        x2: Second control point x.
        y2: Second control point y.
        x3: End x.
        y3: End y.
    """
    points = [x0, y0]
    _bezier(points, x1, y1, x2, y2, x3, y3, _state.renderer.style.curve_resolution)
    _draw([(points, False)])


def curve(
    x0: float, y0: float, x1: float, y1: float, x2: float, y2: float, x3: float, y3: float
) -> None:
    """Draws a Catmull-Rom curve from (x1, y1) to (x2, y2). Equivalent to ofDrawCurve.

    (x0, y0) and (x3, y3) are control points that set the curve's direction
    at its ends; the curve does not reach them. Like oF it follows the fill
    state: use ``fill(None)`` and a ``stroke`` colour for a curve line.

    Args:
        x0: Start control point x.
        y0: Start control point y.
        x1: Start x.
        y1: Start y.
        x2: End x.
        y2: End y.
        x3: End control point x.
        y3: End control point y.
    """
    points: list[float] = []
    _catmull_rom(
        points, (x0, y0), (x1, y1), (x2, y2), (x3, y3), _state.renderer.style.curve_resolution
    )
    _draw([(points, False)])


def winding(mode: Winding | WindingValue) -> None:
    """Sets the winding rule that decides what a custom shape fills. Equivalent to ofSetPolyMode.

    Matters where contours overlap, touch or cross themselves. The default,
    ``Winding.ODD``, makes a contour inside another one a hole and
    leaves the centre of a self-crossing star empty; ``NONZERO`` fills them.

    ``POSITIVE`` and ``NEGATIVE`` depend on which direction counts as
    positive: as in oF, the one that gives the whole shape a positive total
    area. When the areas cancel out, as for a symmetric figure-8, neither
    direction wins. oF then picks one by rounding noise; Kiln counts the
    contours as drawn, so a part traced clockwise on screen is positive.
    Nearly cancelling areas can still tip either way.

    The rule also shapes the outlines (see ``shape``). Contours
    that cross or touch are split at every contact, which costs O(edges^2)
    or more: a scribble of 80 points that crosses itself everywhere takes
    60-100 ms to fill (see ``shape``).

    Args:
        mode: A ``Winding`` member or its name (``"nonzero"``).

    Raises:
        ValueError: An unknown rule name; the message lists the valid ones.
    """
    _state.renderer.style.winding = Winding(mode)


__all__ = [
    "shape",
    "bezier_vertex",
    "curve_vertex",
    "bezier",
    "curve",
    "next_contour",
    "winding",
    "vertex",
    "vertices",
]
