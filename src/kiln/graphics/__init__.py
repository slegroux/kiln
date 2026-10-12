"""Immediate-mode 2D drawing functions, named after openFrameworks' ofGraphics.

None of these call GL: they update the current renderer's state or append to
its batches, which are flushed once per frame.
"""

import math
from collections.abc import Iterable, Sequence

import numpy as np

from kiln import _state
from kiln.color import Color
from kiln.graphics import matrix as _m
from kiln.graphics._shape import (
    bezier,
    bezier_vertex,
    curve,
    curve_vertex,
    next_contour,
    shape,
    vertex,
    vertices,
    winding,
)
from kiln.graphics._style import BlendMode, PolyWindingMode, RectMode, Style
from kiln.graphics.bulk import circles, draw_ellipses, lines, rects
from kiln.graphics.renderer import (
    KIND_CIRCLE,
    KIND_ELLIPSE,
    KIND_GLYPH,
    KIND_LINE,
    KIND_RECT,
    KIND_RECT_ROUNDED,
    KIND_TRIANGLE,
    SDF,
    STROKE_FILL,
)

_INV255 = 1.0 / 255.0


def _color255(r, g, a) -> tuple[float, float, float, float]:
    """``set_color``'s colour as four 0-255 numbers, for every form but (r, g, b[, a]).

    Accepts (gray), (gray, alpha), or an iterable (r, g, b[, a]) as ``r`` with
    an optional alpha override in ``g``.
    """
    if hasattr(r, "__iter__"):
        c = tuple(r)
        return (c[0], c[1], c[2], g if g is not None else (c[3] if len(c) > 3 else 255))
    return (r, r, r, a if g is None else g)


def _rgba(r, g, b, a) -> tuple[float, float, float, float]:
    """Converts oF-style colour arguments (0-255) to four floats, without clamping.

    Accepts (r, g, b[, a]), (gray), (gray, alpha), or an iterable (r, g, b[, a])
    as ``r`` with an optional alpha override in ``g``.
    """
    if b is not None:
        return (r * _INV255, g * _INV255, b * _INV255, a * _INV255)
    if hasattr(r, "__iter__"):
        c = tuple(r)
        alpha = g if g is not None else (c[3] if len(c) > 3 else 255)
        return (c[0] * _INV255, c[1] * _INV255, c[2] * _INV255, alpha * _INV255)
    v = r * _INV255
    return (v, v, v, (a if g is None else g) * _INV255)


def background(
    r: float | Iterable[float], g: float | None = None, b: float | None = None, a: float = 255
) -> None:
    """Sets the background colour and clears the screen to it. Equivalent to ofBackground.

    Like oF, it erases everything drawn so far this frame, and the colour is
    reused for the automatic clear at the start of every frame. Channel values
    are not clamped; the 8-bit target clamps them to 0-255. Inside an Fbo
    (``with fbo:``) it clears the Fbo instead, in order
    with the draws around it, and leaves the window's background colour alone.

    Args:
        r: Red (0-255), or the gray level when ``g`` and ``b`` are omitted, or
            an iterable (r, g, b[, a]).
        g: Green, or the alpha of ``background(gray, alpha)`` or
            ``background(color, alpha)``.
        b: Blue.
        a: Alpha, used with ``background(gray)`` and ``background(r, g, b, a)``.
    """
    _state.renderer.set_background(_rgba(r, g, b, a))


def set_color(
    r: float | Iterable[float], g: float | None = None, b: float | None = None, a: float = 255
) -> None:
    """Sets the colour for subsequent drawing. Equivalent to ofSetColor.

    Accepts ``set_color(gray)``, ``set_color(gray, alpha)``,
    ``set_color(r, g, b[, a])`` or ``set_color(color[, alpha])`` where
    ``color`` is a ``kiln.Color`` or any iterable of 0-255 channels (r, g, b[, a]). The
    ``(gray, alpha)`` form is a Kiln extension: oF has it only on ofBackground.
    Channel values are not clamped; out-of-range values reach the GPU and the
    8-bit target clamps the result.

    Args:
        r: Red (0-255), or the gray level when ``g`` and ``b`` are omitted, or
            an iterable (r, g, b[, a]).
        g: Green, or the alpha of ``set_color(gray, alpha)`` or
            ``set_color(color, alpha)``.
        b: Blue.
        a: Alpha, used with ``set_color(gray)`` and ``set_color(r, g, b, a)``.
    """
    c = (r, g, b, a) if b is not None else _color255(r, g, a)
    style = _state.renderer.style
    style.color = c
    style._rgba = (c[0] * _INV255, c[1] * _INV255, c[2] * _INV255, c[3] * _INV255)


def set_hex_color(hex_color: int, a: float = 255) -> None:
    """Sets the colour for subsequent drawing from a 0xRRGGBB integer. Equivalent to ofSetHexColor.

    Args:
        hex_color: The colour as 0xRRGGBB.
        a: Alpha, 0-255. oF's version takes only the hex value and is opaque.
    """
    set_color((hex_color >> 16) & 255, (hex_color >> 8) & 255, hex_color & 255, a)


def fill() -> None:
    """Fills subsequent shapes. Equivalent to ofFill.

    With a stroke colour set (``set_stroke_color``), shapes are filled and
    then outlined in it.
    """
    _state.renderer.style.fill = True


def no_fill() -> None:
    """Draws only the outline of subsequent shapes. Equivalent to ofNoFill.

    The outline is in the stroke colour when one is set (``set_stroke_color``),
    otherwise in the ``set_color`` colour, as in oF.
    """
    _state.renderer.style.fill = False


def set_stroke_color(
    r: float | Iterable[float] | None,
    g: float | None = None,
    b: float | None = None,
    a: float = 255,
) -> None:
    """Outlines subsequent shapes in this colour, on top of their fill.

    Kiln-specific, no oF equivalent (oF fills or outlines in one colour). Once
    a stroke colour is set, ``fill()`` shapes are filled in
    the ``set_color`` colour and then outlined in the stroke colour, and
    ``no_fill()`` shapes are only outlined, in the stroke colour. Lines and
    curve lines are strokes, so they take it too. The outline is
    ``set_line_width`` points wide (1 by default), centred on the shape's
    edge, so a translucent stroke shows the fill through its inner half, as
    in SVG. ``no_stroke`` goes back to oF's one colour. Text,
    images, meshes and Vbos keep the ``set_color`` colour. Accepts the same
    forms as ``set_color``; channel values are not clamped.
    ``set_stroke_color(None)`` is ``no_stroke()``.

    Under a material, ``shade()`` runs once for the fill and once for the
    stroke, with ``m.color`` set to each colour in turn, so a stroked shape
    costs two material passes.

    Args:
        r: Red (0-255), or the gray level when ``g`` and ``b`` are omitted, or
            an iterable (r, g, b[, a]), or None for ``no_stroke()``.
        g: Green, or the alpha of ``set_stroke_color(gray, alpha)`` or
            ``set_stroke_color(color, alpha)``.
        b: Blue.
        a: Alpha, used with ``set_stroke_color(gray)`` and
            ``set_stroke_color(r, g, b, a)``.
    """
    if r is None:
        no_stroke()
        return
    c = (r, g, b, a) if b is not None else _color255(r, g, a)
    style = _state.renderer.style
    style.stroke_color = c
    style._stroke_rgba = (c[0] * _INV255, c[1] * _INV255, c[2] * _INV255, c[3] * _INV255)


def no_stroke() -> None:
    """Forgets the stroke colour: shapes are filled or outlined, as in oF.

    Kiln-specific, no oF equivalent. Undoes ``set_stroke_color``:
    ``fill()`` shapes are filled only, and ``no_fill()`` shapes are outlined
    in the ``set_color`` colour, as oF's ``ofNoFill`` does. This is the default.
    """
    style = _state.renderer.style
    style.stroke_color = None
    style._stroke_rgba = None


def set_line_width(width: float) -> None:
    """Sets the stroke width for outlines and lines. Equivalent to ofSetLineWidth.

    As in oF, the width is in points on screen whatever the current
    transform (scale, rotation, non-uniform scale or shear). Negative
    widths are clamped to 0, and a width of 0 draws no outline at all.

    Args:
        width: Stroke width in points.
    """
    _state.renderer.style.line_width = max(float(width), 0.0)


def _stroked(r, s, kind, g0, g1, g2, g3, g4, g5, g6, g7) -> None:
    """Appends a shape outlined in the stroke colour, after its fill under ``fill()``.

    The SDF draw functions' path when a stroke colour is set: two records
    (the fill, then the stroke over it) or one (the outline). The stroke
    record repeats the fill record's matrix and geometry, copied from the
    array itself, which is cheaper than converting those 14 floats again.
    """
    inst = r.instances
    if s.fill:
        inst.extend((*r.matrix, g0, g1, g2, g3, g4, g5, g6, g7, *s._rgba, kind, STROKE_FILL))
        # The fill record is the last 20 floats: nothing may append or flush
        # between the two extends.
        inst.extend(inst[-20:-6])
        inst.extend((*s._stroke_rgba, kind, s.line_width))
    else:
        inst.extend(
            (*r.matrix, g0, g1, g2, g3, g4, g5, g6, g7, *s._stroke_rgba, kind, s.line_width)
        )


def clear(
    r: float | Iterable[float],
    g: float | None = None,
    b: float | None = None,
    a: float | None = None,
) -> None:
    """Clears the screen to a colour, alpha included. Equivalent to ofClear.

    Unlike ``background``, the background colour is unchanged. Like oF,
    ``clear(gray)`` clears to a *transparent* gray (alpha 0) unless an alpha
    is given (``clear(gray, alpha)`` or ``clear(gray, a=alpha)``), while
    ``clear(r, g, b)`` and ``clear(color)`` use alpha 255 unless given.
    Channel values are not clamped. Inside an Fbo it clears the Fbo, in
    order with the draws around it.

    Args:
        r: Red (0-255), or the gray level when ``g`` and ``b`` are omitted, or
            an iterable (r, g, b[, a]).
        g: Green, or the alpha of ``clear(gray, alpha)``.
        b: Blue.
        a: Alpha of ``clear(r, g, b, a)`` (255 when omitted) or of
            ``clear(gray, a=alpha)`` (0 when omitted).
    """
    if b is not None:
        rgba = _rgba(r, g, b, 255 if a is None else a)
    elif hasattr(r, "__iter__") or g is not None:
        rgba = _rgba(r, g, b, 255)
    else:
        rgba = _rgba(r, None, None, 0 if a is None else a)
    _state.renderer.clear(rgba)


def clear_alpha() -> None:
    """Makes the whole screen opaque, keeping its colours. Equivalent to ofClearAlpha.

    Useful after drawing with ``BlendMode.DISABLED`` or ``clear(gray)``, which
    leave alpha below 255. Inside an Fbo it makes the Fbo opaque.
    """
    _state.renderer.clear_alpha()


def enable_alpha_blending() -> None:
    """Blends shapes with what is drawn by their alpha. Equivalent to ofEnableAlphaBlending.

    Same as ``enable_blend_mode(BlendMode.ALPHA)``. This is the default.
    """
    _state.renderer.set_blend_mode(BlendMode.ALPHA)


def disable_alpha_blending() -> None:
    """Turns blending off: shapes replace what is drawn. Equivalent to ofDisableAlphaBlending.

    Same as ``disable_blend_mode``. openFrameworks has no function that
    returns the current blend mode; read ``current_style().blend_mode``.
    """
    _state.renderer.set_blend_mode(BlendMode.DISABLED)


def enable_blend_mode(mode: BlendMode) -> None:
    """Sets how subsequent shapes blend with what is drawn. Equivalent to ofEnableBlendMode.

    Args:
        mode: The blend mode, a ``BlendMode`` member.
    """
    _state.renderer.set_blend_mode(BlendMode(mode))


def disable_blend_mode() -> None:
    """Turns blending off: shapes replace what is drawn. Equivalent to ofDisableBlendMode.

    Same as ``enable_blend_mode(BlendMode.DISABLED)``.
    """
    _state.renderer.set_blend_mode(BlendMode.DISABLED)


def circle(x: float, y: float, radius: float) -> None:
    """Draws a circle centred on (x, y). Equivalent to ofDrawCircle.

    Filled or outlined according to ``fill``/``no_fill``, and outlined on top
    of the fill once ``set_stroke_color`` is set; outlines are
    ``set_line_width`` points wide and centred on the circle's edge.

    Args:
        x: Centre x.
        y: Centre y.
        radius: Radius.
    """
    r = _state.renderer
    if r.open_batch != SDF:
        r.open_segment(SDF)
    s = r.style
    if s._stroke_rgba is not None:
        _stroked(r, s, KIND_CIRCLE, x, y, radius, 0.0, 0.0, 0.0, 0.0, 0.0)
        return
    r.instances.extend(
        (
            *r.matrix,
            x,
            y,
            radius,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            *s._rgba,
            KIND_CIRCLE,
            STROKE_FILL if s.fill else s.line_width,
        )
    )


def draw_ellipse(x: float, y: float, w: float, h: float) -> None:
    """Draws an ellipse centred on (x, y). Equivalent to ofDrawEllipse.

    ``w`` and ``h`` are the full width and height. The ellipse is always
    centred on (x, y), whatever the rect mode, as in oF. The outline stays an
    even ``set_line_width`` points wide all the way round.

    Args:
        x: Centre x.
        y: Centre y.
        w: Full width.
        h: Full height.
    """
    r = _state.renderer
    if r.open_batch != SDF:
        r.open_segment(SDF)
    s = r.style
    if s._stroke_rgba is not None:
        _stroked(r, s, KIND_ELLIPSE, x, y, w * 0.5, h * 0.5, 0.0, 0.0, 0.0, 0.0)
        return
    r.instances.extend(
        (
            *r.matrix,
            x,
            y,
            w * 0.5,
            h * 0.5,
            0.0,
            0.0,
            0.0,
            0.0,
            *s._rgba,
            KIND_ELLIPSE,
            STROKE_FILL if s.fill else s.line_width,
        )
    )


def rect(x: float, y: float, w: float, h: float) -> None:
    """Draws a rectangle. Equivalent to ofDrawRectangle.

    (x, y) is the top-left corner, or the centre after
    ``rect_mode(RectMode.CENTER)``. Outlines have sharp (mitred) corners.
    A negative ``w`` or ``h`` extends the rectangle the other way.

    Args:
        x: Corner or centre x, per the rect mode.
        y: Corner or centre y, per the rect mode.
        w: Width.
        h: Height.
    """
    r = _state.renderer
    if r.open_batch != SDF:
        r.open_segment(SDF)
    s = r.style
    hw = w * 0.5
    hh = h * 0.5
    if s.rect_mode != RectMode.CENTER:
        x += hw
        y += hh
    if s._stroke_rgba is not None:
        _stroked(r, s, KIND_RECT, x, y, hw, hh, 0.0, 0.0, 0.0, 0.0)
        return
    r.instances.extend(
        (
            *r.matrix,
            x,
            y,
            hw,
            hh,
            0.0,
            0.0,
            0.0,
            0.0,
            *s._rgba,
            KIND_RECT,
            STROKE_FILL if s.fill else s.line_width,
        )
    )


def draw_rect_rounded(x: float, y: float, w: float, h: float, r: float) -> None:
    """Draws a rectangle with all four corners rounded by radius ``r``.

    Equivalent to ofDrawRectRounded(x, y, w, h, r). It follows the rect mode,
    like ``rect``. The radius is clamped to half the shorter side,
    and a negative radius counts as 0 (a sharp corner).
    For a different radius per corner use ``draw_rect_rounded_corners``.

    Args:
        x: Corner or centre x, per the rect mode.
        y: Corner or centre y, per the rect mode.
        w: Width.
        h: Height.
        r: Corner radius.
    """
    rd = _state.renderer
    if rd.open_batch != SDF:
        rd.open_segment(SDF)
    s = rd.style
    hw = w * 0.5
    hh = h * 0.5
    if s.rect_mode != RectMode.CENTER:
        x += hw
        y += hh
    if s._stroke_rgba is not None:
        _stroked(rd, s, KIND_RECT_ROUNDED, x, y, hw, hh, r, r, r, r)
        return
    rd.instances.extend(
        (
            *rd.matrix,
            x,
            y,
            hw,
            hh,
            r,
            r,
            r,
            r,
            *s._rgba,
            KIND_RECT_ROUNDED,
            STROKE_FILL if s.fill else s.line_width,
        )
    )


def draw_rect_rounded_corners(
    x: float,
    y: float,
    w: float,
    h: float,
    top_left: float,
    top_right: float,
    bottom_right: float,
    bottom_left: float,
) -> None:
    """Draws a rectangle with a radius per corner.

    Equivalent to ofDrawRectRounded(x, y, w, h, topLeft, topRight, bottomRight,
    bottomLeft). It is a separate function from ``draw_rect_rounded`` (oF
    overloads one name) so neither has to branch on its arguments. Radii are
    clamped to half the shorter side, and negative radii count as 0.

    Args:
        x: Corner or centre x, per the rect mode.
        y: Corner or centre y, per the rect mode.
        w: Width.
        h: Height.
        top_left: Top-left radius.
        top_right: Top-right radius.
        bottom_right: Bottom-right radius.
        bottom_left: Bottom-left radius.
    """
    rd = _state.renderer
    if rd.open_batch != SDF:
        rd.open_segment(SDF)
    s = rd.style
    hw = w * 0.5
    hh = h * 0.5
    if s.rect_mode != RectMode.CENTER:
        x += hw
        y += hh
    if s._stroke_rgba is not None:
        _stroked(
            rd, s, KIND_RECT_ROUNDED, x, y, hw, hh, top_left, top_right, bottom_right, bottom_left
        )
        return
    rd.instances.extend(
        (
            *rd.matrix,
            x,
            y,
            hw,
            hh,
            top_left,
            top_right,
            bottom_right,
            bottom_left,
            *s._rgba,
            KIND_RECT_ROUNDED,
            STROKE_FILL if s.fill else s.line_width,
        )
    )


def line(x1: float, y1: float, x2: float, y2: float) -> None:
    """Draws a line segment from (x1, y1) to (x2, y2). Equivalent to ofDrawLine.

    Lines are always stroked with ``set_line_width`` points (1 by default),
    whether or not ``fill`` is on, and have flat (butt) ends like oF's GL lines.
    They are drawn in the stroke colour when one is set (``set_stroke_color``),
    otherwise in the ``set_color`` colour.

    Args:
        x1: Start x.
        y1: Start y.
        x2: End x.
        y2: End y.
    """
    r = _state.renderer
    if r.open_batch != SDF:
        r.open_segment(SDF)
    s = r.style
    r.instances.extend(
        (
            *r.matrix,
            x1,
            y1,
            x2,
            y2,
            0.0,
            0.0,
            0.0,
            0.0,
            *(s._stroke_rgba or s._rgba),
            KIND_LINE,
            s.line_width,
        )
    )


def triangle(x1: float, y1: float, x2: float, y2: float, x3: float, y3: float) -> None:
    """Draws a triangle through three points. Equivalent to ofDrawTriangle.

    Either winding works. Outline corners are rounded (the stroke is the
    exact distance band around the edges).

    Args:
        x1: First vertex x.
        y1: First vertex y.
        x2: Second vertex x.
        y2: Second vertex y.
        x3: Third vertex x.
        y3: Third vertex y.
    """
    r = _state.renderer
    if r.open_batch != SDF:
        r.open_segment(SDF)
    s = r.style
    if s._stroke_rgba is not None:
        _stroked(r, s, KIND_TRIANGLE, x1, y1, x2, y2, x3, y3, 0.0, 0.0)
        return
    r.instances.extend(
        (
            *r.matrix,
            x1,
            y1,
            x2,
            y2,
            x3,
            y3,
            0.0,
            0.0,
            *s._rgba,
            KIND_TRIANGLE,
            STROKE_FILL if s.fill else s.line_width,
        )
    )


def rect_mode(mode: RectMode) -> None:
    """Sets how rectangle coordinates are read. Equivalent to ofSetRectMode.

    Affects ``rect``, ``draw_rect_rounded`` and
    ``draw_rect_rounded_corners``; ellipses and circles are always centred.

    Args:
        mode: A ``RectMode`` member.
    """
    _state.renderer.style.rect_mode = RectMode(mode)


def get_rect_mode() -> RectMode:
    """Returns the current rect mode. Equivalent to ofGetRectMode.

    Returns:
        The current ``RectMode``.
    """
    return _state.renderer.style.rect_mode


def curve_resolution(n: int) -> None:
    """Sets how many points make up each curve. Equivalent to ofSetCurveResolution.

    Used by ``curve_vertex`` (points per stretch), ``bezier_vertex``,
    ``curve`` and ``bezier``. The default is 20, as in oF. Rounded
    rectangles are signed distance fields and are smooth whatever the value.

    Args:
        n: Points per curve, at least 1 (smaller values are raised to 1).
    """
    _state.renderer.style.curve_resolution = max(int(n), 1)


class _Transform:
    """The scope ``transform()`` returns: saves the transform on entry, restores it on exit.

    Entering it again while it is active raises rather than keeping a stack: ``transform()``
    returns a new object for every block, so a second enter of the same one is a bug (it would
    lose the first saved transform), and a stack would cost every block a list.
    """

    __slots__ = ("_renderer", "_matrix")

    def __init__(self) -> None:
        self._renderer = None

    def __enter__(self) -> "_Transform":
        if self._renderer is not None:
            raise RuntimeError(
                "with transform(): this scope is already active; call transform() again for a "
                "nested block"
            )
        r = self._renderer = _state.renderer
        self._matrix = r.matrix
        return self

    def __exit__(self, *exc) -> None:
        self._renderer.matrix = self._matrix
        self._renderer = None


def transform() -> _Transform:
    """Saves the transform for a ``with`` block. Equivalent to ofPushMatrix and ofPopMatrix.

    Think of it as "save the coordinate system": inside the block, move, turn
    or scale freely; when the block ends, even through an exception or a
    ``return``, the transform is back to what it was::

        with kiln.transform():
            kiln.translate(x, y)
            kiln.rotate(angle)
            kiln.rect(-10, -10, 20, 20)

    The transform is reset to identity at the start of every frame. A scope
    that spans methods (entered in ``update``, left in ``draw``) goes through
    ``contextlib.ExitStack``.

    Returns:
        A context manager.
    """
    return _Transform()


def translate(x: float, y: float, z: float = 0.0) -> None:
    """Moves the origin of the coordinate system. Equivalent to ofTranslate.

    Args:
        x: Offset along x, in the current (possibly rotated or scaled) axes.
        y: Offset along y.
        z: Accepted for oF parity and ignored: Kiln is 2D.
    """
    r = _state.renderer
    r.matrix = _m.then_translate(r.matrix, x, y)


def rotate(radians: float) -> None:
    """Rotates the coordinate system around the origin, in radians. Equivalent to ofRotateRad.

    As in oF, a positive angle turns clockwise on screen, because y points down:
    after ``rotate(math.radians(90))`` a circle drawn at (50, 0) lands at (0, 50),
    below the origin. To rotate around a point, ``translate`` there first.

    Args:
        radians: Angle in radians (``math.radians`` converts degrees).
    """
    r = _state.renderer
    r.matrix = _m.then_rotate(r.matrix, radians)


def scale(x: float, y: float | None = None) -> None:
    """Scales the coordinate system around the origin. Equivalent to ofScale.

    Outline and line widths do not scale: ``set_line_width`` is in points on
    screen whatever the transform, including a non-uniform scale or a shear,
    so every edge of a stretched shape keeps the same thickness (as in oF).

    Args:
        x: Scale along x (and along y when ``y`` is omitted).
        y: Scale along y; None means uniform.
    """
    r = _state.renderer
    r.matrix = _m.then_scale(r.matrix, x, x if y is None else y)


def reset_matrix(m: np.ndarray | Sequence[Sequence[float]] | None = None) -> None:
    """Resets the transform to identity, or replaces it with ``m``.

    Equivalent to ofLoadIdentityMatrix and ofLoadMatrix. Inside
    ``with transform():`` the end of the block still restores the transform
    from before it.

    Args:
        m: None for the identity, or a 3x3 (last row 0, 0, 1) or 2x3 array-like,
            column-vector convention, as returned by ``current_matrix``.

    Raises:
        ValueError: ``m`` is not an affine 3x3 or 2x3 matrix.
    """
    _state.renderer.matrix = _m.IDENTITY if m is None else _m.from_array(m)


def current_matrix() -> np.ndarray:
    """Returns the current transform. Equivalent to ofGetCurrentMatrix(OF_MATRIX_MODELVIEW).

    Returns:
        A new 3x3 float64 numpy array in the column-vector convention,
        ``[[m00, m01, tx], [m10, m11, ty], [0, 0, 1]]``: a point (x, y) is
        placed at ``(M @ [x, y, 1])[:2]``. Editing it does not change the
        transform; pass it to ``reset_matrix``.
    """
    return _m.to_array(_state.renderer.matrix)


def apply_matrix(m: np.ndarray | Sequence[Sequence[float]]) -> None:
    """Applies a matrix inside the current coordinate system. Equivalent to ofMultMatrix.

    The current transform becomes ``current @ m``, like ``translate`` and friends.

    Args:
        m: A 3x3 (last row 0, 0, 1) or 2x3 array-like, column-vector convention,
            as returned by ``current_matrix``.

    Raises:
        ValueError: ``m`` is not an affine 3x3 or 2x3 matrix.
    """
    r = _state.renderer
    r.matrix = _m.multiply(r.matrix, _m.from_array(m))


def current_style() -> Style:
    """Returns a copy of the current drawing style. Equivalent to ofGetStyle.

    Returns:
        A ``Style``; editing it does not change the current style until you
        pass it to ``style``.
    """
    return _state.renderer.style.copy()


class _StyleScope:
    """What ``style()`` returns: the style from before the call, restored when a ``with`` ends."""

    __slots__ = ("_renderer", "_saved", "_state")

    def __init__(self, renderer, saved: Style) -> None:
        self._renderer = renderer
        self._saved = saved
        self._state = 0  # 0: not entered, 1: inside the block, 2: left

    def __enter__(self) -> "_StyleScope":
        if self._state:
            raise RuntimeError(
                "with style(): this scope was already entered; it holds the style from its "
                "own call, so call style() again for another block"
            )
        self._state = 1
        return self

    def __exit__(self, *exc) -> None:
        if self._state != 1:
            raise RuntimeError("with style(): this scope is not active")
        self._state = 2
        self._renderer.restore_style(self._saved)


_STYLE_FIELDS = frozenset(
    (
        "color",
        "fill",
        "line_width",
        "rect_mode",
        "blend_mode",
        "poly_mode",
        "curve_resolution",
        "stroke_color",
    )
)


def style(s: Style | None = None, /, **settings) -> _StyleScope:
    """Sets the drawing style, for good or for a ``with`` block. Equivalent to ofSetStyle,
    ofPushStyle and ofPopStyle.

    Called on its own, it applies ``s`` (a ``Style``, typically from
    ``current_style``), then the keyword settings, and they stay applied.
    Used with ``with``, the style from before the call comes back when the
    block ends, even through an exception or a ``return``::

        kiln.style(line_width=2)              # from now on
        with kiln.style(fill=False, color=(255, 0, 0)):
            kiln.circle(50, 50, 20)           # outlined in red
        # filled again, in the colour from before

    ``with kiln.style():`` with no settings only saves and restores. The
    saved style lives in the returned object, not on a stack, so a call
    without ``with`` leaves nothing behind.

    The settings are the fields of ``Style``, checked as their setters check
    them: ``color`` may be any 0-255 colour ``set_color`` takes as one
    argument (a ``kiln.Color`` or an (r, g, b[, a]) iterable), and
    ``stroke_color`` too or None (no stroke colour); ``line_width`` is
    clamped to 0 or more and ``curve_resolution`` to 1 or more; a plain int
    ``rect_mode``, ``blend_mode`` or ``poly_mode`` becomes its enum member.

    Args:
        s: A ``Style`` to apply first, or None to start from the current one. It is copied.
        **settings: ``Style`` fields to set: ``color``, ``fill``, ``line_width``,
            ``rect_mode``, ``blend_mode``, ``poly_mode``, ``curve_resolution``,
            ``stroke_color``.

    Returns:
        A context manager that restores the style from before the call.

    Raises:
        TypeError: A setting is not a ``Style`` field.
        ValueError: A mode is not a member of its enum.
    """
    if s is not None and not isinstance(s, Style):
        raise TypeError(f"style() takes a Style or None, not {type(s).__name__}")
    r = _state.renderer
    saved = r.style.copy()
    if s is not None or settings:
        unknown = settings.keys() - _STYLE_FIELDS
        if unknown:
            raise TypeError(
                f"style() got unknown settings {sorted(unknown)}; "
                f"the settings are {sorted(_STYLE_FIELDS)}"
            )
        new = (saved if s is None else s).copy()
        for name, value in settings.items():
            setattr(new, name, value)
        c = new.color = _color255(new.color, None, 255)
        new._rgba = (c[0] * _INV255, c[1] * _INV255, c[2] * _INV255, c[3] * _INV255)
        if new.stroke_color is None:
            new._stroke_rgba = None
        else:
            c = new.stroke_color = _color255(new.stroke_color, None, 255)
            new._stroke_rgba = (c[0] * _INV255, c[1] * _INV255, c[2] * _INV255, c[3] * _INV255)
        new.line_width = max(float(new.line_width), 0.0)
        new.curve_resolution = max(int(new.curve_resolution), 1)
        new.rect_mode = RectMode(new.rect_mode)
        new.blend_mode = BlendMode(new.blend_mode)
        new.poly_mode = PolyWindingMode(new.poly_mode)
        r.restore_style(new)
    return _StyleScope(r, saved)


# --- bitmap text (item 10) ---------------------------------------------------

_FONT_SIZE = 8.0
_LINE_HEIGHT = _FONT_SIZE * 1.7  # oF's leading
_TAB_COLUMNS = 8
_QUESTION_MARK = ord("?")


def draw_bitmap_string(text: object, x: float, y: float, scale: float = 1.0) -> None:
    """Draws text in the built-in 8x8 pixel font. Equivalent to ofDrawBitmapString.

    The text is drawn in the current colour and follows the current matrix, as
    in oF's default ``OF_BITMAPMODE_SIMPLE`` (rotating the matrix rotates the
    text; ``scale`` and the matrix scale multiply). y is the baseline of the
    first line: each glyph's 8x8 cell is the 8 rows just above it (y - 8 to
    y - 1), so capitals end at y - 2 and nothing, not even a descender, goes
    below y. The font is font8x8, not oF's 8x13 bitmap font, so the glyph
    shapes differ and text ported from oF (whose glyphs span y - 11 to y + 2)
    sits about 3 points higher; the advance, line height, tabs and the
    highlight box are oF's. As in oF, (x, y) is truncated to whole points and
    the glyphs are sampled without smoothing, so they are crisp at ``scale``
    1, 2, 3... on an untransformed matrix, and jagged when rotated or scaled
    by a fraction. A glyph is 8 points wide and lines are 13.6 points apart
    (both times ``scale``).

    ``"\\n"`` starts a new line at the original x. ``"\\t"`` moves to the next
    multiple of 8 columns. Other control characters (below 32) are skipped, and
    characters above 127, which the font does not have, draw as ``?``.
    Anything that is not a ``str`` is converted with ``str()``.

    Args:
        text: The text, or any object to show with ``str()``.
        x: Left edge of the first column.
        y: Baseline of the first line.
        scale: Kiln-specific size multiplier (2 and 3 give crisp big pixels).

    Raises:
        ValueError: ``scale`` is not a positive finite number.
    """
    if not 0.0 < scale < math.inf:
        raise ValueError(f"scale must be a positive finite number, got {scale!r}")
    if text.__class__ is not str:
        text = str(text)
    r = _state.renderer
    if r.open_batch != SDF:
        r.open_segment(SDF)
    m = r.matrix
    c = r.style._rgba
    sx = x = float(int(x))
    sy = float(int(y)) - _FONT_SIZE * scale
    step = _FONT_SIZE * scale
    line = _LINE_HEIGHT * scale
    column = 0
    buf = []
    for ch in text:
        code = ord(ch)
        if code == 10:
            sy += line
            sx = x
            column = 0
        elif code == 9:
            out = column + _TAB_COLUMNS - column % _TAB_COLUMNS
            sx += step * (out - column)
            column = out
        elif code >= 32:
            if code != 32:
                buf.extend(
                    (*m, sx, float(int(sy)), code if code < 128 else _QUESTION_MARK, scale)
                    + (0.0, 0.0, 0.0, 0.0, *c, KIND_GLYPH, STROKE_FILL)
                )
            sx += step
            column += 1
    r.instances.extend(buf)


def draw_bitmap_string_highlight(
    text: object,
    x: float,
    y: float,
    background: Iterable[float] = Color.BLACK,
    foreground: Iterable[float] = Color.WHITE,
    scale: float = 1.0,
) -> None:
    """Draws text on a filled box. Equivalent to ofDrawBitmapStringHighlight.

    The box is the text's bounds plus 4 points of padding, drawn in the
    ``background`` colour, and the text on top in ``foreground``. Position,
    transforms, tabs and non-ASCII characters behave as in ``draw_bitmap_string``.
    The current colour is left unchanged. The defaults are oF's: white text on black.

    Args:
        text: The text, or any object to show with ``str()``.
        x: Left edge of the first column of text.
        y: Baseline of the first line.
        background: Box colour (``kiln.Color`` or (r, g, b[, a]), 0-255).
        foreground: Text colour.
        scale: Kiln-specific size multiplier.

    Raises:
        ValueError: ``scale`` is not a positive finite number.
    """
    if not 0.0 < scale < math.inf:
        raise ValueError(f"scale must be a positive finite number, got {scale!r}")
    if text.__class__ is not str:
        text = str(text)
    lines = text.split("\n")
    longest = 0
    for ln in lines:
        n = 0
        for ch in ln:
            n += _TAB_COLUMNS - n % _TAB_COLUMNS if ch == "\t" else 1
        longest = max(longest, n)
    pad = 4.0 * scale
    height = int(len(lines) * _LINE_HEIGHT * scale - 1)
    width = longest * _FONT_SIZE * scale
    r = _state.renderer
    saved = r.style.color, r.style._rgba
    x = float(int(x))
    y = float(int(y))
    bg = tuple(background)
    fg = tuple(foreground)
    set_color(bg)
    if r.open_batch != SDF:
        r.open_segment(SDF)
    hw = (width + 2 * pad) * 0.5
    hh = (height + 2 * pad) * 0.5
    r.instances.extend(
        (
            *r.matrix,
            x - pad + hw,
            y - (pad + _FONT_SIZE * scale + 2 * scale) + hh,
            hw,
            hh,
            0.0,
            0.0,
            0.0,
            0.0,
            *r.style._rgba,
            KIND_RECT,
            STROKE_FILL,
        )
    )
    set_color(fg)
    draw_bitmap_string(text, x, y, scale)
    r.style.color, r.style._rgba = saved


# --- end bitmap text -----------------------------------------------------------


__all__ = [
    "apply_matrix",
    "background",
    "bezier",
    "bezier_vertex",
    "circle",
    "circles",
    "clear",
    "clear_alpha",
    "current_matrix",
    "current_style",
    "curve",
    "curve_resolution",
    "curve_vertex",
    "disable_alpha_blending",
    "disable_blend_mode",
    "draw_bitmap_string",
    "draw_bitmap_string_highlight",
    "draw_ellipse",
    "draw_ellipses",
    "draw_rect_rounded",
    "draw_rect_rounded_corners",
    "enable_alpha_blending",
    "enable_blend_mode",
    "fill",
    "get_rect_mode",
    "line",
    "lines",
    "next_contour",
    "no_fill",
    "no_stroke",
    "rect",
    "rect_mode",
    "rects",
    "reset_matrix",
    "rotate",
    "scale",
    "set_color",
    "set_hex_color",
    "set_line_width",
    "set_stroke_color",
    "shape",
    "style",
    "transform",
    "translate",
    "triangle",
    "vertex",
    "vertices",
    "winding",
]
