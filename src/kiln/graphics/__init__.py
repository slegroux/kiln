"""Immediate-mode 2D drawing functions, named after openFrameworks' ofGraphics.

None of these call GL: they update the current renderer's state or append to
its batches, which are flushed once per frame.
"""

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, overload

import numpy as np

from kiln import _state
from kiln.color import ColorLike, to_rgba255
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

if TYPE_CHECKING:
    from kiln.graphics.truetype import Font

_INV255 = 1.0 / 255.0


def _rgba(r, g, b, a) -> tuple[float, float, float, float]:
    """Any colour form (0-255, see ``fill``) as four floats in [0, 1], without clamping."""
    if b is not None:
        return (r * _INV255, g * _INV255, b * _INV255, a * _INV255)
    # ``a`` is the default alpha of a gray level; a colour keeps its own unless ``g`` is given
    c = (
        to_rgba255(r, g)
        if r.__class__ is str or hasattr(r, "__iter__")
        else to_rgba255(r, g, None, a)
    )
    return (c[0] * _INV255, c[1] * _INV255, c[2] * _INV255, c[3] * _INV255)


def _unit(c) -> tuple[float, float, float, float]:
    return (c[0] * _INV255, c[1] * _INV255, c[2] * _INV255, c[3] * _INV255)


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
            a colour: a ``kiln.Color``, an iterable (r, g, b[, a]) or a colour
            string (``"#rrggbb[aa]"`` or a name such as ``"tomato"``).
        g: Green, or the alpha of ``background(gray, alpha)`` or
            ``background(color, alpha)``.
        b: Blue.
        a: Alpha, used with ``background(gray)`` and ``background(r, g, b, a)``.

    Raises:
        TypeError: ``a`` given with a colour (give its alpha as ``g``).
    """
    if a != 255 and b is None and (r.__class__ is str or hasattr(r, "__iter__")):
        raise TypeError("background(color, alpha): give the alpha as the second argument")
    _state.renderer.set_background(_rgba(r, g, b, a))


_KEEP = object()  # ``stroke(width=3)``: the colour argument left out


@overload
def fill(gray: float, /) -> None: ...
@overload
def fill(gray: float, alpha: float, /) -> None: ...
@overload
def fill(r: float, g: float, b: float, a: float = 255, /) -> None: ...
@overload
def fill(color: ColorLike, alpha: float | None = None, /) -> None: ...
@overload
def fill(color: None, /) -> None: ...
def fill(r, g=None, b=None, a=None, /) -> None:
    """Sets the fill colour of subsequent shapes and text, or None for no fill.

    Equivalent to ofSetColor plus ofFill (p5's ``fill``). Shapes (``circle``,
    ``rect``, ``triangle``, ``with shape()`` and the rest) are filled in it and then
    outlined in the ``stroke`` colour; text is drawn in it; lines take it when the
    stroke is None. ``fill(None)`` stops filling (ofNoFill): with no stroke either,
    shapes and text draw nothing. Images, textures, Fbos, meshes, Vbos and fields
    take ``tint`` instead.

    The colour forms (every colour argument in Kiln takes them): ``fill(gray)``,
    ``fill(gray, alpha)``, ``fill(r, g, b[, a])``, and ``fill(color[, alpha])``
    where ``color`` is a ``kiln.Color``, an iterable (r, g, b[, a]), a hex string
    ``"#rrggbb"`` or ``"#rrggbbaa"``, or the lower-case name of a ``Color``
    constant (``"tomato"``, ``"sky_blue"``). Channels are 0-255 and not clamped;
    the 8-bit target clamps the result.

    Args:
        r: Red, the gray level, a colour, or None.
        g: Green, or the alpha of ``fill(gray, alpha)`` or ``fill(color, alpha)``.
        b: Blue.
        a: Alpha of ``fill(r, g, b, a)``, 255 when omitted.

    Raises:
        TypeError: Not a colour.
        ValueError: An unknown colour string.
    """
    style = _state.renderer.style
    if b is not None:
        c = (r, g, b, 255 if a is None else a)
    elif r is None:
        style.fill = style._fill_rgba = None
        return
    else:
        c = to_rgba255(r, g, None, a)
    style.fill = c
    style._fill_rgba = (c[0] * _INV255, c[1] * _INV255, c[2] * _INV255, c[3] * _INV255)


@overload
def stroke(gray: float, /, *, width: float | None = None) -> None: ...
@overload
def stroke(gray: float, alpha: float, /, *, width: float | None = None) -> None: ...
@overload
def stroke(
    r: float, g: float, b: float, a: float = 255, /, *, width: float | None = None
) -> None: ...
@overload
def stroke(
    color: ColorLike, alpha: float | None = None, /, *, width: float | None = None
) -> None: ...
@overload
def stroke(color: None, /, *, width: float | None = None) -> None: ...
@overload
def stroke(*, width: float) -> None: ...
def stroke(r=_KEEP, g=None, b=None, a=None, /, *, width=None) -> None:
    """Sets the outline colour and width of subsequent shapes and lines, or None for none.

    Equivalent to p5's ``stroke`` and ``strokeWeight`` (ofSetColor plus ofNoFill and
    ofSetLineWidth). Shapes are filled in ``fill`` and then outlined in this colour,
    ``width`` points wide (1 by default), centred on the shape's edge, so a
    translucent stroke shows the fill through its inner half, as in SVG. Lines take
    this colour, or the fill colour when it is None. Text is never outlined.
    ``stroke(None)`` is the default: no outline. ``stroke(width=3)`` alone changes
    only the width, keeping the colour. The colour forms are ``fill``'s.

    The width is in points on screen whatever the current transform (as oF's
    ofSetLineWidth); a negative width counts as 0, which draws no outline.

    Under a material, ``shade()`` runs once for the fill and once for the stroke,
    with ``m.color`` set to each colour in turn, so a stroked shape costs two
    material passes.

    Args:
        r: Red, the gray level, a colour, or None; left out to keep the colour.
        g: Green, or the alpha of ``stroke(gray, alpha)`` or ``stroke(color, alpha)``.
        b: Blue.
        a: Alpha of ``stroke(r, g, b, a)``, 255 when omitted.
        width: The stroke width in points, or None to keep it.

    Raises:
        TypeError: Not a colour, or neither a colour nor ``width``.
        ValueError: An unknown colour string.
    """
    style = _state.renderer.style
    if r is _KEEP:
        if width is None:
            raise TypeError("stroke() takes a colour, None or width=")
        style.stroke_width = max(float(width), 0.0)
        return
    if width is not None:
        style.stroke_width = max(float(width), 0.0)
    if b is not None:
        c = (r, g, b, 255 if a is None else a)
    elif r is None:
        style.stroke = style._stroke_rgba = None
        return
    else:
        c = to_rgba255(r, g, None, a)
    style.stroke = c
    style._stroke_rgba = (c[0] * _INV255, c[1] * _INV255, c[2] * _INV255, c[3] * _INV255)


@overload
def tint(gray: float, /) -> None: ...
@overload
def tint(gray: float, alpha: float, /) -> None: ...
@overload
def tint(r: float, g: float, b: float, a: float = 255, /) -> None: ...
@overload
def tint(color: ColorLike, alpha: float | None = None, /) -> None: ...
def tint(r, g=None, b=None, a=None, /) -> None:
    """Sets the colour that multiplies images, textures, Fbos, meshes, Vbos and fields.

    Equivalent to p5's ``tint`` (in oF, ofSetColor before ofImage::draw). Every
    ``.draw()`` of an ``Image``, ``Texture``, ``Fbo``, ``Mesh`` (its vertex colours
    too), ``Vbo`` and agents ``Field`` is multiplied by it: white, the default,
    leaves them as they are, and an alpha below 255 fades them. Shapes and text
    take ``fill`` and ``stroke`` instead. The colour forms are ``fill``'s.

    Args:
        r: Red, the gray level, or a colour.
        g: Green, or the alpha of ``tint(gray, alpha)`` or ``tint(color, alpha)``.
        b: Blue.
        a: Alpha of ``tint(r, g, b, a)``, 255 when omitted.

    Raises:
        TypeError: Not a colour (None included: white is "no tint").
        ValueError: An unknown colour string.
    """
    style = _state.renderer.style
    if b is not None:
        c = (r, g, b, 255 if a is None else a)
    elif r is None:
        raise TypeError("tint() takes a colour; tint(255) is no tint")
    else:
        c = to_rgba255(r, g, None, a)
    style.tint = c
    style._tint_rgba = (c[0] * _INV255, c[1] * _INV255, c[2] * _INV255, c[3] * _INV255)


def _stroked(r, s, kind, g0, g1, g2, g3, g4, g5, g6, g7) -> None:
    """Appends a shape outlined in the stroke colour, after its fill when there is one.

    The SDF draw functions' path when a stroke colour is set: two records
    (the fill, then the stroke over it) or one (the outline). The stroke
    record repeats the fill record's matrix and geometry, copied from the
    array itself, which is cheaper than converting those 14 floats again.
    """
    if r.open_batch != SDF:
        r.open_segment(SDF)
    inst = r.instances
    if s._fill_rgba is not None:
        inst.extend((*r.matrix, g0, g1, g2, g3, g4, g5, g6, g7, *s._fill_rgba, kind, STROKE_FILL))
        # The fill record is the last 20 floats: nothing may append or flush
        # between the two extends.
        inst.extend(inst[-20:-6])
        inst.extend((*s._stroke_rgba, kind, s.stroke_width))
    else:
        inst.extend(
            (*r.matrix, g0, g1, g2, g3, g4, g5, g6, g7, *s._stroke_rgba, kind, s.stroke_width)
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
    returns the current blend mode; read ``current_style().blend``.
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

    Filled in the ``fill`` colour, then outlined in the ``stroke`` colour, each
    when it is not None; outlines are ``stroke(width=)`` points wide and centred
    on the circle's edge.

    Args:
        x: Centre x.
        y: Centre y.
        radius: Radius.
    """
    r = _state.renderer
    s = r.style
    if s._stroke_rgba is not None:
        _stroked(r, s, KIND_CIRCLE, x, y, radius, 0.0, 0.0, 0.0, 0.0, 0.0)
        return
    f = s._fill_rgba
    if f is None:
        return
    if r.open_batch != SDF:
        r.open_segment(SDF)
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
            *f,
            KIND_CIRCLE,
            STROKE_FILL,
        )
    )


def draw_ellipse(x: float, y: float, w: float, h: float) -> None:
    """Draws an ellipse centred on (x, y). Equivalent to ofDrawEllipse.

    ``w`` and ``h`` are the full width and height. The ellipse is always
    centred on (x, y), whatever the rect mode, as in oF. The outline stays an
    even ``stroke(width=)`` points wide all the way round.

    Args:
        x: Centre x.
        y: Centre y.
        w: Full width.
        h: Full height.
    """
    r = _state.renderer
    s = r.style
    if s._stroke_rgba is not None:
        _stroked(r, s, KIND_ELLIPSE, x, y, w * 0.5, h * 0.5, 0.0, 0.0, 0.0, 0.0)
        return
    f = s._fill_rgba
    if f is None:
        return
    if r.open_batch != SDF:
        r.open_segment(SDF)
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
            *f,
            KIND_ELLIPSE,
            STROKE_FILL,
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
    s = r.style
    hw = w * 0.5
    hh = h * 0.5
    if s.rect_mode != RectMode.CENTER:
        x += hw
        y += hh
    if s._stroke_rgba is not None:
        _stroked(r, s, KIND_RECT, x, y, hw, hh, 0.0, 0.0, 0.0, 0.0)
        return
    f = s._fill_rgba
    if f is None:
        return
    if r.open_batch != SDF:
        r.open_segment(SDF)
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
            *f,
            KIND_RECT,
            STROKE_FILL,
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
    s = rd.style
    hw = w * 0.5
    hh = h * 0.5
    if s.rect_mode != RectMode.CENTER:
        x += hw
        y += hh
    if s._stroke_rgba is not None:
        _stroked(rd, s, KIND_RECT_ROUNDED, x, y, hw, hh, r, r, r, r)
        return
    f = s._fill_rgba
    if f is None:
        return
    if rd.open_batch != SDF:
        rd.open_segment(SDF)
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
            *f,
            KIND_RECT_ROUNDED,
            STROKE_FILL,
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
    f = s._fill_rgba
    if f is None:
        return
    if rd.open_batch != SDF:
        rd.open_segment(SDF)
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
            *f,
            KIND_RECT_ROUNDED,
            STROKE_FILL,
        )
    )


def line(x1: float, y1: float, x2: float, y2: float) -> None:
    """Draws a line segment from (x1, y1) to (x2, y2). Equivalent to ofDrawLine.

    Lines are ``stroke(width=)`` points wide (1 by default) and have flat (butt)
    ends like oF's GL lines. They are drawn in the stroke colour, or in the fill
    colour when the stroke is None (a line has no inside, and Kiln's default has no
    stroke); with neither, nothing is drawn.

    Args:
        x1: Start x.
        y1: Start y.
        x2: End x.
        y2: End y.
    """
    r = _state.renderer
    s = r.style
    c = s._stroke_rgba or s._fill_rgba
    if c is None:
        return
    if r.open_batch != SDF:
        r.open_segment(SDF)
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
            *c,
            KIND_LINE,
            s.stroke_width,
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
    s = r.style
    if s._stroke_rgba is not None:
        _stroked(r, s, KIND_TRIANGLE, x1, y1, x2, y2, x3, y3, 0.0, 0.0)
        return
    f = s._fill_rgba
    if f is None:
        return
    if r.open_batch != SDF:
        r.open_segment(SDF)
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
            *f,
            KIND_TRIANGLE,
            STROKE_FILL,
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

    Outline and line widths do not scale: ``stroke(width=)`` is in points on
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


_STYLE_FIELDS = (
    "fill",
    "stroke",
    "stroke_width",
    "tint",
    "blend",
    "rect_mode",
    "winding",
    "curve_resolution",
)


def _set_style_field(st: Style, name: str, value) -> None:
    """Sets one ``Style`` field on ``st`` as its setter function would, checked."""
    if name == "fill" or name == "stroke":
        if value is None:
            c = u = None
        else:
            c = to_rgba255(value)
            u = (c[0] * _INV255, c[1] * _INV255, c[2] * _INV255, c[3] * _INV255)
        if name == "fill":
            st.fill, st._fill_rgba = c, u
        else:
            st.stroke, st._stroke_rgba = c, u
    elif name == "tint":
        if value is None:
            raise TypeError("style(tint=None): tint takes a colour; 255 is no tint")
        c = st.tint = to_rgba255(value)
        st._tint_rgba = (c[0] * _INV255, c[1] * _INV255, c[2] * _INV255, c[3] * _INV255)
    elif name == "stroke_width":
        st.stroke_width = max(float(value), 0.0)
    elif name == "curve_resolution":
        st.curve_resolution = max(int(value), 1)
    elif name == "rect_mode":
        st.rect_mode = RectMode(value)
    elif name == "blend":
        st.blend = BlendMode(value)
    elif name == "winding":
        st.winding = PolyWindingMode(value)
    else:
        raise TypeError(
            f"style() got an unknown setting {name!r}; the settings are {list(_STYLE_FIELDS)}"
        )


def style(s: Style | None = None, /, **settings) -> _StyleScope:
    """Sets the drawing style, for good or for a ``with`` block. Equivalent to ofSetStyle,
    ofPushStyle and ofPopStyle.

    Called on its own, it applies ``s`` (a ``Style``, typically from
    ``current_style``), then the keyword settings, and they stay applied.
    Used with ``with``, the style from before the call comes back when the
    block ends, even through an exception or a ``return``::

        kiln.style(stroke_width=2)            # from now on
        with kiln.style(fill=None, stroke="red"):
            kiln.circle(50, 50, 20)           # outlined in red
        # filled again, in the colour from before

    ``with kiln.style():`` with no settings only saves and restores. The
    saved style lives in the returned object, not on a stack, so a call
    without ``with`` leaves nothing behind.

    The settings are the fields of ``Style``, each named as its setter
    function and checked as it checks it: ``fill`` and ``stroke`` take any
    colour ``fill()`` takes as one argument, or None; ``tint`` a colour;
    ``stroke_width`` is clamped to 0 or more and ``curve_resolution`` to 1 or
    more; ``rect_mode``, ``blend`` and ``winding`` become their enum member.

    Args:
        s: A ``Style`` to apply first, or None to start from the current one. It is copied.
        **settings: ``Style`` fields to set: ``fill``, ``stroke``, ``stroke_width``,
            ``tint``, ``blend``, ``rect_mode``, ``winding``, ``curve_resolution``.

    Returns:
        A context manager that restores the style from before the call.

    Raises:
        TypeError: A setting is not a ``Style`` field, or a colour is not a colour.
        ValueError: A mode is not a member of its enum, or a colour string is unknown.
    """
    r = _state.renderer
    if s is None:
        if not settings:
            return _StyleScope(r, r.style.copy())
        # The current style object becomes the saved one, untouched from here on, and a copy
        # takes the settings: one copy, and only the passed settings are checked.
        saved = r.style
        new = saved.copy()
    elif isinstance(s, Style):
        saved = r.style
        new = s.copy()
        for name in _STYLE_FIELDS:
            _set_style_field(new, name, getattr(new, name))
    else:
        raise TypeError(f"style() takes a Style or None, not {type(s).__name__}")
    for name, value in settings.items():
        _set_style_field(new, name, value)
    r.restore_style(new)
    return _StyleScope(r, saved)


# --- bitmap text (item 10) ---------------------------------------------------

_FONT_SIZE = 8.0
_LINE_HEIGHT = _FONT_SIZE * 1.7  # oF's leading
_TAB_COLUMNS = 8
_QUESTION_MARK = ord("?")


def _box(r, left: float, top: float, right: float, bottom: float, color) -> None:
    """A filled rectangle in ``color`` (0-1 floats), whatever the current fill and stroke."""
    if r.open_batch != SDF:
        r.open_segment(SDF)
    hw = (right - left) * 0.5
    hh = (bottom - top) * 0.5
    r.instances.extend(
        (*r.matrix, left + hw, top + hh, hw, hh, 0.0, 0.0, 0.0, 0.0, *color, KIND_RECT, STROKE_FILL)
    )


def text(
    s: object,
    /,
    x: float,
    y: float,
    *,
    font: "Font | None" = None,
    scale: float = 1.0,
    background: ColorLike | None = None,
) -> None:
    """Draws text in the fill colour. Equivalent to ofDrawBitmapString and
    ofTrueTypeFont::drawString (p5's ``text``).

    Text follows the current matrix and takes the ``fill`` colour; it is never
    outlined, and with ``fill(None)`` it is not drawn (a ``background`` box still
    is). ``"\\n"`` starts a new line at the original x. Anything that is not a
    ``str`` is converted with ``str()``.

    With ``font=None``, the built-in 8x8 pixel font: as in oF's default
    ``OF_BITMAPMODE_SIMPLE``, y is the baseline of the first line, and each glyph's
    8x8 cell is the 8 rows just above it (y - 8 to y - 1), so capitals end at
    y - 2 and nothing, not even a descender, goes below y. The font is font8x8,
    not oF's 8x13 bitmap font, so text ported from oF sits about 3 points higher;
    the advance, line height, tabs and the highlight box are oF's. (x, y) is
    truncated to whole points and the glyphs are sampled without smoothing, so
    they are crisp at ``scale`` 1, 2, 3... on an untransformed matrix. A glyph is
    8 points wide and lines are 13.6 points apart (both times ``scale``).
    ``"\\t"`` moves to the next multiple of 8 columns; other control characters
    are skipped, and characters above 127 draw as ``?``.

    With a ``kiln.Font``, its glyphs: (x, y) is the pen on the baseline of the first
    line; ``"\\t"`` advances by four spaces; on an untransformed matrix every glyph
    lands on whole device pixels. Text drawn in a row is one draw call, whatever its
    fonts. The font's metrics (``text_width``, ``text_bounds``, ``line_height``)
    measure it. A ``scale`` other than 1 scales the glyphs as drawn, so they are no
    longer pixel-snapped: for crisp scaled text, load the font at ``size * scale``.

    Args:
        s: The text, or any object to show with ``str()``.
        x: Left edge of the first column (the pen, for a Font).
        y: Baseline of the first line.
        font: A ``kiln.Font``, or None for the built-in 8x8 bitmap font.
        scale: Size multiplier (2 and 3 give the bitmap font crisp big pixels).
        background: A colour to draw a box behind the text in (ofDrawBitmapStringHighlight):
            the text's bounds plus 4 points of padding (times ``scale``).

    Raises:
        ValueError: ``scale`` is not a positive finite number.
    """
    if not 0.0 < scale < math.inf:
        raise ValueError(f"scale must be a positive finite number, got {scale!r}")
    if s.__class__ is not str:
        s = str(s)
    r = _state.renderer
    if font is not None:
        if background is not None:
            bounds = font.text_bounds(s, x, y)
            pad = 4.0 * scale
            sx = lambda v: x + (v - x) * scale  # noqa: E731
            sy = lambda v: y + (v - y) * scale  # noqa: E731
            _box(
                r,
                sx(bounds.x) - pad,
                sy(bounds.y) - pad,
                sx(bounds.x + bounds.width) + pad,
                sy(bounds.y + bounds.height) + pad,
                _rgba(background, None, None, None),
            )
        if r.style._fill_rgba is None:
            return
        if scale == 1.0:
            font._draw(s, x, y)
        else:
            m = r.matrix
            r.matrix = _m.then_scale(_m.then_translate(m, x, y), scale, scale)
            try:
                font._draw(s, 0.0, 0.0)
            finally:
                r.matrix = m
        return
    if background is not None:
        lines = s.split("\n")
        longest = 0
        for ln in lines:
            n = 0
            for ch in ln:
                n += _TAB_COLUMNS - n % _TAB_COLUMNS if ch == "\t" else 1
            longest = max(longest, n)
        pad = 4.0 * scale
        height = int(len(lines) * _LINE_HEIGHT * scale - 1)
        width = longest * _FONT_SIZE * scale
        left = float(int(x)) - pad
        top = float(int(y)) - (pad + _FONT_SIZE * scale + 2 * scale)
        _box(
            r,
            left,
            top,
            left + width + 2 * pad,
            top + height + 2 * pad,
            _rgba(background, None, None, None),
        )
    c = r.style._fill_rgba
    if c is None:
        return
    if r.open_batch != SDF:
        r.open_segment(SDF)
    m = r.matrix
    sx = x = float(int(x))
    sy = float(int(y)) - _FONT_SIZE * scale
    step = _FONT_SIZE * scale
    line = _LINE_HEIGHT * scale
    column = 0
    buf = []
    for ch in s:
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
    "rect",
    "rect_mode",
    "rects",
    "reset_matrix",
    "rotate",
    "scale",
    "shape",
    "stroke",
    "style",
    "text",
    "tint",
    "transform",
    "translate",
    "triangle",
    "vertex",
    "vertices",
    "winding",
]
