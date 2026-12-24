"""Immediate-mode 2D drawing functions.

None of these call GL: they update the current renderer's state or append to
its batches, which are flushed once per frame.
"""

import math
import numbers
import struct
from collections.abc import Iterable, Sequence
from contextlib import AbstractContextManager
from itertools import accumulate, repeat
from os import PathLike, fspath
from typing import Any, cast, overload

import numpy as np
from numpy.typing import ArrayLike

from kiln import _state
from kiln.color import ColorLike, to_rgba255
from kiln.graphics import matrix as _m
from kiln.graphics import matrix3d as _m3
from kiln.graphics import primitives3d
from kiln.graphics._cutout import cutout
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
from kiln.graphics._style import (
    _RGBA,
    Blend,
    BlendValue,
    Light,
    RectMode,
    RectModeValue,
    Style,
    Winding,
)
from kiln.graphics.bulk import (
    _per_shape,
    _points3,
    _sizes3,
    circles,
    ellipses,
    images,
    line3d,
    lines,
    rects,
    scene_instances,
)
from kiln.graphics.primitives3d import BOX, PLANE
from kiln.graphics.realistic import Surface, room
from kiln.graphics.renderer import (
    _INV255,
    _PACK,
    _PACK_HEAD,
    _PACK_TAIL,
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
from kiln.graphics.truetype import Font

_PACK_MATRIX = struct.Struct("6f").pack  # a glyph record: the matrix, then x, y, code, scale,
_PACK_GLYPH = struct.Struct("4f").pack  # then the colour half
_PACK_COLOR = struct.Struct("10f").pack


def _unit(c) -> tuple[float, float, float, float]:
    """A 0-255 colour as four floats in [0, 1], without clamping."""
    return (c[0] * _INV255, c[1] * _INV255, c[2] * _INV255, c[3] * _INV255)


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
    return _unit(c)


def background(
    r: ColorLike | Iterable[float],
    g: float | None = None,
    b: float | None = None,
    a: float = 255,
) -> None:
    """Sets the background colour and clears the screen to it.

    It erases everything drawn so far this frame, and the colour is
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
        RuntimeError: Called inside ``with camera:`` (draw it before or after the block).
    """
    if a != 255 and b is None and (r.__class__ is str or hasattr(r, "__iter__")):
        raise TypeError("background(color, alpha): give the alpha as the second argument")
    _state.renderer.set_background(_rgba(r, g, b, a))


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
def fill(
    r: ColorLike | None, g: float | None = None, b: float | None = None, a: float | None = None, /
) -> None:
    """Sets the fill colour of subsequent shapes and text, or None for no fill.

    Shapes (``circle``, ``rect``, ``triangle``, ``with shape()`` and the rest) are filled in it
    and then outlined in the ``stroke`` colour; text is drawn in it; lines take it when the
    stroke is None. ``fill(None)`` stops filling: with no stroke either, shapes and text draw
    nothing. Images, textures, Fbos, meshes, Vbos and fields take ``tint`` instead.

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
    if b is not None:  # (r, g, b[, a]): four numbers, the overloads say
        c = cast(_RGBA, (r, g, b, 255 if a is None else a))
    elif r is None:
        style.fill = style._fill_rgba = None
        return
    else:
        c = to_rgba255(r, g, None, a)
    style.fill = c
    style._fill_rgba = _unit(c)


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
def stroke(*color: ColorLike | None, width: float | None = None) -> None:
    """Sets the outline colour and width of subsequent shapes and lines, or None for none.

    Shapes are filled in ``fill`` and then outlined in this colour,
    ``width`` points wide (1 by default), centred on the shape's edge, so a
    translucent stroke shows the fill through its inner half, as in SVG. Lines take
    this colour, or the fill colour when it is None. Text is never outlined.
    ``stroke(None)`` is the default: no outline. ``stroke(width=3)`` alone changes
    only the width, keeping the colour. The colour forms are ``fill``'s.

    The width is in points on screen whatever the current transform; a negative
    width counts as 0, which draws no outline.

    Under a material, ``shade()`` runs once for the fill and once for the stroke,
    with ``m.color`` set to each colour in turn, so a stroked shape costs two
    material passes.

    Args:
        *color: The colour, in any of ``fill``'s forms: ``(r, g, b[, a])``, ``(gray[, alpha])``
            or ``(color[, alpha])``; None for no outline; left out to keep the colour.
        width: The stroke width in points, or None to keep it.

    Raises:
        TypeError: Not a colour, or neither a colour nor ``width``.
        ValueError: An unknown colour string.
    """
    style = _state.renderer.style
    if not color:
        if width is None:
            raise TypeError("stroke() takes a colour, None or width=")
        style.stroke_width = max(float(width), 0.0)
        return
    if len(color) > 4:
        raise TypeError(f"stroke() takes at most 4 numbers (r, g, b, a), got {len(color)}")
    r, g, b, a = (*color, None, None, None)[:4]
    if width is not None:
        style.stroke_width = max(float(width), 0.0)
    if b is not None:  # (r, g, b[, a]): four numbers, the overloads say
        c = cast(_RGBA, (r, g, b, 255 if a is None else a))
    elif r is None:
        style.stroke = style._stroke_rgba = None
        return
    else:
        c = to_rgba255(r, g, None, a)
    style.stroke = c
    style._stroke_rgba = _unit(c)


@overload
def tint(gray: float, /) -> None: ...
@overload
def tint(gray: float, alpha: float, /) -> None: ...
@overload
def tint(r: float, g: float, b: float, a: float = 255, /) -> None: ...
@overload
def tint(color: ColorLike, alpha: float | None = None, /) -> None: ...
def tint(
    r: ColorLike | None, g: float | None = None, b: float | None = None, a: float | None = None, /
) -> None:
    """Sets the colour that multiplies images, textures, Fbos, meshes, Vbos and fields.

    Every ``.draw()`` of an ``Image``, ``Texture``, ``Fbo``, ``Mesh`` (its vertex colours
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
    if b is not None:  # (r, g, b[, a]): four numbers, the overloads say
        c = cast(_RGBA, (r, g, b, 255 if a is None else a))
    elif r is None:
        raise TypeError("tint() takes a colour; tint(255) is no tint")
    else:
        c = to_rgba255(r, g, None, a)
    style.tint = c
    style._tint_rgba = _unit(c)


def _stroked(r, s, kind, g0, g1, g2, g3, g4, g5, g6, g7) -> None:
    """Appends a shape outlined in the stroke colour, after its fill when there is one.

    The SDF draw functions' path when a stroke colour is set: two records
    (the fill, then the stroke over it) or one (the outline). The stroke
    record repeats the fill record's matrix and geometry, reusing the
    packed bytes, which is cheaper than converting those 14 floats again.
    """
    if r.open_batch != SDF:
        r.open_segment(SDF)
    head = _PACK_HEAD(*r.matrix, g0, g1, g2, g3, g4, g5, g6, g7)
    if s._fill_rgba is not None:
        r.instances.frombytes(
            head
            + _PACK_TAIL(*s._fill_rgba, kind, STROKE_FILL)
            + head
            + _PACK_TAIL(*s._stroke_rgba, kind, s.stroke_width)
        )
    else:
        r.instances.frombytes(head + _PACK_TAIL(*s._stroke_rgba, kind, s.stroke_width))


def clear(
    r: float | Iterable[float],
    g: float | None = None,
    b: float | None = None,
    a: float | None = None,
) -> None:
    """Clears the screen to a colour, alpha included.

    Unlike ``background``, the background colour is unchanged.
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

    Raises:
        RuntimeError: Called inside ``with camera:`` (draw it before or after the block).
    """
    if b is not None:
        rgba = _rgba(r, g, b, 255 if a is None else a)
    elif hasattr(r, "__iter__") or g is not None:
        rgba = _rgba(r, g, b, 255)
    else:
        rgba = _rgba(r, None, None, 0 if a is None else a)
    _state.renderer.clear(rgba)


def clear_alpha() -> None:
    """Makes the whole screen opaque, keeping its colours.

    Useful after drawing with ``Blend.REPLACE`` or ``clear(gray)``, which
    leave alpha below 255. Inside an Fbo it makes the Fbo opaque.
    """
    _state.renderer.clear_alpha()


def blend(mode: Blend | BlendValue | None) -> None:
    """Sets how subsequent shapes blend with what is drawn.

    ``kiln.blend(Blend.ADD)`` and ``kiln.blend("add")`` are the same.
    ``Blend.ALPHA`` is the default; ``None`` turns blending off, which is
    ``Blend.REPLACE`` (shapes replace what is drawn). Read the current mode
    from ``current_style().blend``.

    Args:
        mode: A ``Blend`` member or its name, or None for ``Blend.REPLACE``.

    Raises:
        ValueError: An unknown mode name; the message lists the valid ones.
    """
    _state.renderer.set_blend_mode(Blend.REPLACE if mode is None else Blend(mode))


def circle(x: float, y: float, radius: float) -> None:
    """Draws a circle centred on (x, y).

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
    r.instances.frombytes(
        _PACK(*r.matrix, x, y, radius, 0.0, 0.0, 0.0, 0.0, 0.0, *f, KIND_CIRCLE, STROKE_FILL)
    )


def ellipse(x: float, y: float, rx: float, ry: float) -> None:
    """Draws an ellipse centred on (x, y).

    ``rx`` and ``ry`` are the radii, as ``circle`` takes a radius: ``ellipse(x, y,
    r, r)`` is ``circle(x, y, r)``. (Some frameworks take the full width and height,
    twice these.) The ellipse is always centred on (x, y), whatever the rect
    mode. The outline stays an even ``stroke(width=)`` points wide all the way
    round.

    Args:
        x: Centre x.
        y: Centre y.
        rx: Horizontal radius.
        ry: Vertical radius.
    """
    r = _state.renderer
    s = r.style
    if s._stroke_rgba is not None:
        _stroked(r, s, KIND_ELLIPSE, x, y, rx, ry, 0.0, 0.0, 0.0, 0.0)
        return
    f = s._fill_rgba
    if f is None:
        return
    if r.open_batch != SDF:
        r.open_segment(SDF)
    r.instances.frombytes(
        _PACK(*r.matrix, x, y, rx, ry, 0.0, 0.0, 0.0, 0.0, *f, KIND_ELLIPSE, STROKE_FILL)
    )


def rect(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    radius: float | tuple[float, float, float, float] | None = None,
) -> None:
    """Draws a rectangle, with sharp or rounded corners.

    (x, y) is the top-left corner, or the centre after
    ``rect_mode(RectMode.CENTER)``. Outlines have sharp (mitred) corners.
    A negative ``w`` or ``h`` extends the rectangle the other way.

    ``radius`` rounds the corners: one radius for all four,
    or ``(top_left, top_right, bottom_right, bottom_left)``. Radii are clamped
    to half the shorter side, and a negative radius counts as 0 (a sharp
    corner).

    Args:
        x: Corner or centre x, per the rect mode.
        y: Corner or centre y, per the rect mode.
        w: Width.
        h: Height.
        radius: The corner radius, or one per corner; None for sharp corners.

    Raises:
        ValueError: ``radius`` is a sequence of other than 4 radii.
        TypeError: A corner radius is not a number.
    """
    r = _state.renderer
    s = r.style
    hw = w * 0.5
    hh = h * 0.5
    if s.rect_mode != RectMode.CENTER:
        x += hw
        y += hh
    if radius is None:
        kind, tl, tr, br, bl = KIND_RECT, 0.0, 0.0, 0.0, 0.0
    elif isinstance(radius, numbers.Real):
        kind, tl, tr, br, bl = KIND_RECT_ROUNDED, radius, radius, radius, radius
    else:
        # Not a number, so a sequence: pyright doesn't see float as a numbers.Real.
        corners = tuple(radius)  # pyright: ignore[reportArgumentType]
        if len(corners) != 4:
            raise ValueError(
                "rect(radius=) takes one radius or 4, (top_left, top_right, bottom_right, "
                f"bottom_left); got {len(corners)}"
            )
        if not all(isinstance(c, numbers.Real) for c in corners):
            raise TypeError(f"rect(radius=) corners must be numbers, got {corners!r}")
        kind, (tl, tr, br, bl) = KIND_RECT_ROUNDED, corners
    if s._stroke_rgba is not None:
        _stroked(r, s, kind, x, y, hw, hh, tl, tr, br, bl)
        return
    f = s._fill_rgba
    if f is None:
        return
    if r.open_batch != SDF:
        r.open_segment(SDF)
    # pyright narrows ``isinstance(radius, numbers.Real)`` to "a tuple that is also a Real".
    record = _PACK(*r.matrix, x, y, hw, hh, tl, tr, br, bl, *f, kind, STROKE_FILL)  # pyright: ignore[reportArgumentType]
    r.instances.frombytes(record)


def line(x1: float, y1: float, x2: float, y2: float, *more: float) -> None:
    """Draws a line segment from (x1, y1) to (x2, y2).

    Lines are ``stroke(width=)`` points wide (1 by default) and have flat (butt)
    ends. They are drawn in the stroke colour, or in the fill
    colour when the stroke is None (a line has no inside, and Kiln's default has no
    stroke); with neither, nothing is drawn.

    Inside ``with camera:`` a line takes six numbers, ``line(x1, y1, z1, x2, y2, z2)``,
    points in the world (moved by the current 3D transform). It is unlit, depth-tested and
    anti-aliased, and ``stroke(width=)`` is still points wide on screen, whatever the
    distance or the transform. The part of a segment behind the camera is cut off at the
    near plane.

    Args:
        x1: Start x.
        y1: Start y.
        x2: End x, or, inside ``with camera:``, start z.
        y2: End y, or, inside ``with camera:``, end x.
        *more: Inside ``with camera:``, end y and end z.

    Raises:
        ValueError: Inside ``with camera:`` and not six numbers.
        RuntimeError: Six numbers outside ``with camera:``.
    """
    r = _state.renderer
    if more or r._scene is not None:
        line3d((x1, y1, x2, y2, *more))
        return
    s = r.style
    c = s._stroke_rgba or s._fill_rgba
    if c is None:
        return
    if r.open_batch != SDF:
        r.open_segment(SDF)
    r.instances.frombytes(
        _PACK(*r.matrix, x1, y1, x2, y2, 0.0, 0.0, 0.0, 0.0, *c, KIND_LINE, s.stroke_width)
    )


def triangle(x1: float, y1: float, x2: float, y2: float, x3: float, y3: float) -> None:
    """Draws a triangle through three points.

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
    r.instances.frombytes(
        _PACK(*r.matrix, x1, y1, x2, y2, x3, y3, 0.0, 0.0, *f, KIND_TRIANGLE, STROKE_FILL)
    )


def rect_mode(mode: RectMode | RectModeValue) -> None:
    """Sets how rectangle coordinates are read.

    Affects ``rect``, rounded or not; ellipses and circles are always centred.

    Args:
        mode: A ``RectMode`` member or its name (``"corner"``, ``"center"``).
            Read the current one from ``current_style().rect_mode``.

    Raises:
        ValueError: An unknown mode name; the message lists the valid ones.
    """
    _state.renderer.style.rect_mode = RectMode(mode)


def curve_resolution(n: int) -> None:
    """Sets how many points make up each curve.

    Used by ``curve_vertex`` (points per stretch), ``bezier_vertex``,
    ``curve`` and ``bezier``. The default is 20. Rounded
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

    __slots__ = ("_renderer", "_matrix", "_matrix3d")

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
        self._matrix3d = r.matrix3d
        return self

    def __exit__(self, *exc) -> None:
        r, self._renderer = self._renderer, None
        if r is not None:  # always, after __enter__
            r.matrix = self._matrix
            r.matrix3d = self._matrix3d


def transform() -> AbstractContextManager:
    """Saves the transform for a ``with`` block.

    Think of it as "save the coordinate system": inside the block, move, turn
    or scale freely; when the block ends, even through an exception or a
    ``return``, the transform is back to what it was::

        with kiln.transform():
            kiln.translate(x, y)
            kiln.rotate(angle)
            kiln.rect(-10, -10, 20, 20)

    The same block saves the 3D transform inside ``with camera:``, and the 2D
    one around it.

    The transform is reset to identity at the start of every frame. A scope
    that spans methods (entered in ``update``, left in ``draw``) goes through
    ``contextlib.ExitStack``.

    Returns:
        A context manager.
    """
    return _Transform()


def translate(x: float, y: float, z: float = 0.0) -> None:
    """Moves the origin of the coordinate system.

    Inside ``with camera:`` the move is in 3D. Outside it the sketch is 2D and
    ``z`` is accepted and ignored.

    Args:
        x: Offset along x, in the current (possibly rotated or scaled) axes.
        y: Offset along y.
        z: Offset along z (toward the viewer for the default camera); ignored outside
            ``with camera:``.
    """
    r = _state.renderer
    if r._scene is None:
        r.matrix = _m.then_translate(r.matrix, x, y)
    else:
        r.matrix3d = _m3.then_translate(r.matrix3d, x, y, z)


_Z_AXIS = (0.0, 0.0, 1.0)


def rotate(angle: float, axis: Sequence[float] = _Z_AXIS) -> None:
    """Rotates the coordinate system around the origin, in radians.

    Outside ``with camera:`` the rotation is about z. A positive angle turns
    clockwise on screen, because y points down: after ``rotate(math.radians(90))``
    a circle drawn at (50, 0) lands at (0, 50), below the origin. To rotate around
    a point, ``translate`` there first.

    Inside ``with camera:`` the rotation is about ``axis`` through the origin, and a
    positive angle turns counterclockwise looking down the axis toward the origin
    (y points up in 3D).

    Args:
        angle: Angle in radians (``math.radians`` converts degrees).
        axis: The axis to turn about, any length but zero; only z is allowed outside
            ``with camera:``.

    Raises:
        ValueError: ``axis`` has no length.
        RuntimeError: ``axis`` is not along z outside ``with camera:``.
    """
    r = _state.renderer
    if r._scene is None and axis is _Z_AXIS:  # the 2D fast path
        r.matrix = _m.then_rotate(r.matrix, angle)
        return
    if r._scene is not None:
        r.matrix3d = _m3.then_rotate(r.matrix3d, angle, axis)
        return
    x, y, z = axis
    if x == 0 and y == 0 and z != 0:
        r.matrix = _m.then_rotate(r.matrix, angle if z > 0 else -angle)
    elif x == 0 and y == 0:
        raise ValueError("The rotation axis has no length")
    else:
        raise RuntimeError(
            "kiln.rotate(axis=) turns about an axis other than z only inside `with camera:`; "
            "outside it the sketch is 2D and turns about z"
        )


def scale(x: float, y: float | None = None, z: float | None = None) -> None:
    """Scales the coordinate system around the origin.

    Outline and line widths do not scale: ``stroke(width=)`` is in points on
    screen whatever the transform, including a non-uniform scale or a shear,
    so every edge of a stretched shape keeps the same thickness.

    Inside ``with camera:`` the scale is in 3D, and a negative factor mirrors
    (shapes still draw with their front side out). Outside it the sketch is 2D
    and ``z`` is accepted and ignored.

    Args:
        x: Scale along x (and along y and z when they are omitted).
        y: Scale along y; None means uniform.
        z: Scale along z; None means uniform when ``y`` is omitted and no scaling
            (1) when ``y`` is given. Ignored outside ``with camera:``.
    """
    r = _state.renderer
    if r._scene is None:
        r.matrix = _m.then_scale(r.matrix, x, x if y is None else y)
    else:
        sz = (x if y is None else 1.0) if z is None else z
        r.matrix3d = _m3.then_scale(r.matrix3d, x, x if y is None else y, sz)


def _scene_shape(name: str, kind: int, sx: float, sy: float, sz: float) -> None:
    """Draws the scene primitive ``kind`` scaled by (sx, sy, sz) at the current 3D matrix.

    It takes the fill colour, or, under ``with texture:``, the texture's texels times the tint.
    """
    r = _state.renderer
    if r._scene is None:
        raise RuntimeError(f"kiln.{name}() draws inside `with camera:`; open a block with a Camera")
    tex = r.bound_texture
    if tex is not None and (tex._slot is None or tex._renderer is not r):
        tex = None
    rgba = r.style._fill_rgba if tex is None else r.style._tint_rgba
    if rgba is None:
        return
    r.scene_draw(kind, _m3.then_scale(r.matrix3d, sx, sy, sz), rgba, tex)


def box(w: float, h: float | None = None, d: float | None = None) -> None:
    """Draws a box centred on the origin, in the current fill colour.

    Valid only inside ``with camera:`` (see ``kiln.Camera``). The box is lit by
    ``kiln.light`` (flat coloured after ``kiln.light(None)``), anti-aliased and hidden behind
    nearer shapes. Under ``with texture:`` each face shows the texture, tinted by ``tint``.

    Args:
        w: Width (along x), and the height and depth too when they are omitted.
        h: Height (along y); None means ``w``.
        d: Depth (along z); None means ``w``.

    Raises:
        RuntimeError: Not inside ``with camera:``.
    """
    _scene_shape("box", BOX, w, w if h is None else h, w if d is None else d)


def sphere(r: float, detail: int = 24) -> None:
    """Draws a sphere of radius ``r`` centred on the origin, in the current fill colour.

    Valid only inside ``with camera:``, lit and textured as ``box`` is. Under
    ``with texture:`` the texture wraps around it, its top row at the north pole (+y).

    Args:
        r: The radius.
        detail: Segments around the sphere (3 to 256); there are half as many rings from
            pole to pole (at least 2). A sphere has ``2 * detail * (max(detail // 2, 2) - 1)``
            triangles.

    Raises:
        RuntimeError: Not inside ``with camera:``.
        ValueError: ``detail`` is not a whole number from 3 to 256.
    """
    d = _detail(detail)
    _scene_shape("sphere", primitives3d.sphere_kind(d), 2 * r, 2 * r, 2 * r)


def plane(w: float, h: float | None = None) -> None:
    """Draws a flat rectangle of width ``w`` (x) and height ``h`` (y) in the plane z = 0.

    Valid only inside ``with camera:``, lit and textured as ``box`` is. It faces +z, toward
    the default camera, and is seen from both sides, lit on the side that faces the viewer.
    Under ``with texture:`` the texture covers it, upright.

    Args:
        w: Width (along x), and the height too when it is omitted.
        h: Height (along y); None means ``w``.

    Raises:
        RuntimeError: Not inside ``with camera:``.
    """
    _scene_shape("plane", PLANE, w, w if h is None else h, 1.0)


def cylinder(r: float, h: float, detail: int = 24) -> None:
    """Draws a cylinder of radius ``r`` and height ``h`` along y, centred on the origin.

    Valid only inside ``with camera:``, lit and textured as ``box`` is. Under
    ``with texture:`` the texture wraps around the side and each cap shows it as a disc.

    Args:
        r: The radius.
        h: The height (along y).
        detail: Sides around the cylinder (3 to 256); it has ``4 * detail`` triangles.

    Raises:
        RuntimeError: Not inside ``with camera:``.
        ValueError: ``detail`` is not a whole number from 3 to 256.
    """
    d = _detail(detail)
    _scene_shape("cylinder", primitives3d.cylinder_kind(d), 2 * r, h, 2 * r)


def _detail(detail: Any) -> int:
    """Returns ``detail`` if it is a usable detail.

    Raises:
        ValueError: ``detail`` is not a whole number from 3 to 256.
    """
    try:
        whole = int(detail) == detail
    except (TypeError, ValueError, OverflowError):  # a string, nan, inf
        whole = False
    if not whole or not primitives3d.MIN_DETAIL <= detail <= primitives3d.MAX_DETAIL:
        raise ValueError(
            f"detail takes a whole number from {primitives3d.MIN_DETAIL} to "
            f"{primitives3d.MAX_DETAIL}, got {detail!r}"
        )
    return int(detail)


def _bulk_scene(name: str) -> None:
    """Raises unless a ``with camera:`` block is open (for the bulk 3D forms)."""
    if _state.renderer._scene is None:
        raise RuntimeError(f"kiln.{name}() draws inside `with camera:`; open a block with a Camera")


def boxes(
    xyz: ArrayLike,
    size: ArrayLike,
    color: ArrayLike | None = None,
    turn: ArrayLike | None = None,
) -> None:
    """Draws many boxes in one call, one draw call for all of them.

    The picture is the one n calls of ``translate(x, y, z)`` and ``box(w, h, d)`` (each in
    its own ``transform()`` block) make, in the current 3D transform, light and texture, but
    built with numpy and drawn instanced. Valid only inside ``with camera:``.

    Args:
        xyz: Centres, an array of shape (n, 3).
        size: One side for every box, or an array of shape (n,) or (n, 1) with one side per
            box (cubes), (n, 3) for (w, h, d) per box, or ``[[w, h, d]]`` (shape (1, 3)) for
            one (w, h, d) for every box. A bare triple ``(w, h, d)`` raises ValueError,
            because with three boxes it could also mean one side each.
        color: None for the current fill colour (the tint under ``with texture:``), one
            colour, or an array of shape (n, 3) or (n, 4) with one colour per box, 0-255
            like ``fill``.
        turn: How each box is turned round its centre: an array of shape (n, 4), a quaternion
            ``(w, x, y, z)`` per box, as physics engines give them, or one for every box.
            None, the default, turns none.

    Raises:
        RuntimeError: Not inside ``with camera:``.
        ValueError: If an argument has the wrong shape or is None.
    """
    _bulk_scene("boxes")
    xyz = _points3("xyz", xyz)
    scene_instances(BOX, xyz, _sizes3("size", size, len(xyz)), color, turn)


def spheres(xyz: ArrayLike, r: ArrayLike, color: ArrayLike | None = None, detail: int = 24) -> None:
    """Draws many spheres in one call, one draw call for all of them.

    The picture is the one n calls of ``translate(x, y, z)`` and ``sphere(r, detail)`` make
    (see ``boxes``), built with numpy and drawn instanced. Valid only inside
    ``with camera:``.

    Args:
        xyz: Centres, an array of shape (n, 3).
        r: One radius for every sphere, or an array of shape (n,) or (n, 1) with one radius
            per sphere.
        color: None for the current fill colour (the tint under ``with texture:``), one
            colour, or an array of shape (n, 3) or (n, 4) with one colour per sphere, 0-255
            like ``fill``.
        detail: Segments around each sphere (3 to 256), as for ``sphere``. All the spheres
            of a call share it; the default 24 gives 1,104 triangles each, so 10,000 spheres
            are 11 million triangles: lower it for a swarm of small ones.

    Raises:
        RuntimeError: Not inside ``with camera:``.
        ValueError: If an argument has the wrong shape or is None, or ``detail`` is not a
            whole number from 3 to 256.
    """
    _bulk_scene("spheres")
    xyz = _points3("xyz", xyz)
    n = len(xyz)
    diameter = 2.0 * _per_shape("r", r, n, allow_pairs=False)
    d = _detail(detail)
    scene_instances(primitives3d.sphere_kind(d), xyz, np.broadcast_to(diameter, (n, 3)), color)


def light(
    x: float | None,
    y: float | None = None,
    z: float | None = None,
    color: ColorLike = "white",
    ambient: float = 0.15,
    shadow: float | None = None,
) -> None:
    """Sets the one directional light that lights 3D shapes.

    A light is on by default, so shapes in a ``with camera:`` block are shaded without
    calling this: it shines from the upper front left (direction (0.4, -0.8, -0.6)), so a
    box seen from the front shows its top brightest, then its front, then its left side. A
    shape's colour times ``color`` is lit by ``ambient + (1 - ambient) * cos`` of the angle
    between its surface and the light (a surface facing the light shows its own colour, one
    facing away shows ``ambient`` of it), plus a modest white highlight where the surface
    mirrors the light toward the camera. The light is in world space, so it does not move
    with the camera.

    With ``shadow``, the shapes, meshes and Vbos of a ``with camera:`` block cast shadows on
    each other, in the plain shading as under ``kiln.environment``. Points, lines, raw shaders
    and what is more than half see-through cast none, and one block casts none on another.

    The light is part of the style: shapes drawn after the call use it, inside the block or
    later, and ``with kiln.style():`` restores the one from before. ``light(None)`` turns the
    light off: shapes draw in their flat fill colour.

    Under ``kiln.environment`` this light is added to the room's, like a lamp or the sun: the
    room does what ``ambient`` does, so ``ambient`` is not used, and ``light(None)`` leaves the
    room's light alone.

    Args:
        x: The x of the direction the light travels along (``light(0, -1, 0)`` shines
            straight down), or None for no light.
        y: The y of the direction.
        z: The z of the direction (the viewer is at positive z).
        color: The light's colour, anything ``fill`` takes as one argument; its alpha is ignored.
        ambient: The share of the light's colour that reaches a surface facing away
            from it, from 0 (black) to 1 (no shading); clamped.
        shadow: How soft the shadows are that shapes cast on each other: 0 is sharp, like the
            midday sun's, 0.3 a lamp's and 1 very soft; clamped. A shadow is softer the
            farther it falls. None, the default, casts none.

    Raises:
        ValueError: The direction is not three finite numbers, or has no length, or ``ambient``
            or ``shadow`` is not finite.
    """
    style = _state.renderer.style
    if x is None:
        style.light = None
        return
    if y is None or z is None:
        raise ValueError("light takes a direction (x, y, z), or None for no light")
    direction = (float(x), float(y), float(z))
    length = math.sqrt(sum(c * c for c in direction))
    if not math.isfinite(length) or length == 0.0:
        raise ValueError(f"light needs a finite direction with a length, got {(x, y, z)}")
    ambient = float(ambient)
    if not math.isfinite(ambient):
        raise ValueError(f"light needs a finite ambient, got {ambient!r}")
    if shadow is not None:
        shadow = float(shadow)
        if not math.isfinite(shadow):
            raise ValueError(f"light needs a finite shadow or None, got {shadow!r}")
        shadow = min(max(shadow, 0.0), 1.0)
    r, g, b, _ = _unit(to_rgba255(color))
    style.light = Light(
        (direction[0] / length, direction[1] / length, direction[2] / length),
        (r, g, b),
        min(max(ambient, 0.0), 1.0),
        shadow,
    )


def _room_name(name: str | PathLike | None) -> str | None:
    """Checks an environment's name, reading its picture on first use."""
    if name is None:
        return None
    name = fspath(name)
    room(name)
    return name


def environment(name: str | PathLike | None) -> None:
    """Lights 3D shapes realistically, by the room around them.

    A shape in a ``with camera:`` block then gathers light from every side of the room and
    mirrors it, as much as its ``kiln.material`` does: polished metal shows the room, chalk
    only takes its light. ``kiln.light`` adds its own light on top, like a lamp or the sun.
    Bright light rolls off softly to white, as on film.

    The room is not drawn: the background is still yours. Shapes, meshes and Vbos are lit by
    it; ``kiln.lines`` and raw shaders are not. Without a call there is no environment, and
    shapes have the plain shading ``kiln.light`` describes.

    The environment is part of the style: shapes drawn after the call use it, and
    ``with kiln.style():`` restores the one from before. A picture is read the first time it
    is named, which takes up to a few seconds for a large one, so name it once in ``setup``.

    Args:
        name: ``"studio"``, a dim photographer's studio with three soft lamps; or the path of a
            panorama in Radiance .hdr format, twice as wide as it is tall, with the sky at the
            top, brought to the studio's mean brightness; or None for the plain shading.

    Raises:
        OSError: The picture can't be opened.
        ValueError: It isn't a .hdr picture.

    See also: ``material``, ``light``, ``Camera``.
    """
    _state.renderer.style.environment = _room_name(name)


def material(metal: float = 0.0, rough: float = 0.5) -> None:
    """Sets what the next 3D shapes are made of, under a ``kiln.environment``.

    Their colour is still ``fill``'s (``tint``'s for a Mesh or Vbo): of metal, it is the colour
    of what the metal mirrors, such as gold's yellow. The material is part of the style, and
    ``material()`` sets the default again. Without an environment it changes nothing.

    Args:
        metal: 1 for metal, 0 for anything else (paint, wood, stone, skin). Clamped to 0-1.
        rough: From 0, polished like a mirror, to 1, dull like chalk. Clamped to 0-1.

    Raises:
        ValueError: A value is not finite.

    See also: ``environment``, ``light``, ``fill``.
    """
    metal, rough = float(metal), float(rough)
    if not (math.isfinite(metal) and math.isfinite(rough)):
        raise ValueError(f"material needs finite numbers, got metal={metal!r}, rough={rough!r}")
    _state.renderer.style.surface = Surface(min(max(metal, 0.0), 1.0), min(max(rough, 0.0), 1.0))


def reset_matrix(m: np.ndarray | Sequence[Sequence[float]] | None = None) -> None:
    """Resets the transform to identity, or replaces it with ``m``.

    Inside ``with transform():`` the end of the block still restores the transform
    from before it. Inside ``with camera:`` it is the 3D transform that is reset, and
    ``m`` is a 4x4 matrix.

    Args:
        m: None for the identity, or a 3x3 (last row 0, 0, 1) or 2x3 array-like,
            column-vector convention, as returned by ``current_matrix``; inside
            ``with camera:`` a 4x4 one (last row 0, 0, 0, 1).

    Raises:
        ValueError: ``m`` is not an affine 3x3 or 2x3 matrix (4x4 inside ``with camera:``).
    """
    r = _state.renderer
    if r._scene is None:
        r.matrix = _m.IDENTITY if m is None else _m.from_array(m)
    else:
        r.matrix3d = _m3.IDENTITY4 if m is None else _m3.from_array(m)


def current_matrix() -> np.ndarray:
    """Returns the current transform.

    Returns:
        A new 3x3 float64 numpy array in the column-vector convention,
        ``[[m00, m01, tx], [m10, m11, ty], [0, 0, 1]]``: a point (x, y) is
        placed at ``(M @ [x, y, 1])[:2]``. Inside ``with camera:`` it is the 3D
        transform, a 4x4 array placing a point (x, y, z) at
        ``(M @ [x, y, z, 1])[:3]``. Editing it does not change the
        transform; pass it to ``reset_matrix``.
    """
    r = _state.renderer
    return _m.to_array(r.matrix) if r._scene is None else _m3.to_array(r.matrix3d)


def apply_matrix(m: np.ndarray | Sequence[Sequence[float]]) -> None:
    """Applies a matrix inside the current coordinate system.

    The current transform becomes ``current @ m``, like ``translate`` and friends.

    Inside ``with camera:`` it applies to the 3D transform, and ``m`` is 4x4.

    Args:
        m: A 3x3 (last row 0, 0, 1) or 2x3 array-like, column-vector convention,
            as returned by ``current_matrix``; inside ``with camera:`` a 4x4 one
            (last row 0, 0, 0, 1).

    Raises:
        ValueError: ``m`` is not an affine 3x3 or 2x3 matrix (4x4 inside ``with camera:``).
    """
    r = _state.renderer
    if r._scene is None:
        r.matrix = _m.multiply(r.matrix, _m.from_array(m))
    else:
        r.matrix3d = _m3.multiply(r.matrix3d, _m3.from_array(m))


def current_style() -> Style:
    """Returns a copy of the current drawing style.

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
    "light",
    "environment",
    "surface",
)


def _set_style_field(st: Style, name: str, value) -> None:
    """Sets one ``Style`` field on ``st`` as its setter function would, checked."""
    if name == "fill" or name == "stroke":
        if value is None:
            c = u = None
        else:
            c = to_rgba255(value)
            u = _unit(c)
        if name == "fill":
            st.fill, st._fill_rgba = c, u
        else:
            st.stroke, st._stroke_rgba = c, u
    elif name == "tint":
        if value is None:
            raise TypeError("style(tint=None): tint takes a colour; 255 is no tint")
        c = st.tint = to_rgba255(value)
        st._tint_rgba = _unit(c)
    elif name == "stroke_width":
        st.stroke_width = max(float(value), 0.0)
    elif name == "curve_resolution":
        st.curve_resolution = max(int(value), 1)
    elif name == "rect_mode":
        st.rect_mode = RectMode(value)
    elif name == "blend":
        st.blend = Blend.REPLACE if value is None else Blend(value)
    elif name == "winding":
        st.winding = Winding(value)
    elif name == "light":
        if value is not None and not isinstance(value, Light):
            raise TypeError(
                "style(light=...) takes a light from kiln.current_style().light, or None; "
                "kiln.light() sets one"
            )
        st.light = value
    elif name == "environment":
        st.environment = _room_name(value)
    elif name == "surface":
        if not isinstance(value, Surface):
            raise TypeError(
                "style(surface=...) takes a surface from kiln.current_style().surface; "
                "kiln.material() sets one"
            )
        st.surface = value
    else:
        raise TypeError(
            f"style() got an unknown setting {name!r}; the settings are {list(_STYLE_FIELDS)}"
        )


def style(s: Style | None = None, /, **settings: Any) -> AbstractContextManager:
    """Sets the drawing style, for good or for a ``with`` block.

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
    more; ``rect_mode``, ``blend`` and ``winding`` become their enum member, and
    ``blend=None`` is ``Blend.REPLACE``, as ``blend(None)`` is.

    Args:
        s: A ``Style`` to apply first, or None to start from the current one. It is copied.
        **settings: ``Style`` fields to set: ``fill``, ``stroke``, ``stroke_width``,
            ``tint``, ``blend``, ``rect_mode``, ``winding``, ``curve_resolution``, ``light``,
            ``environment``, ``surface``.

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


# --- bitmap text ---------------------------------------------------

_FONT_SIZE = 8.0
_LINE_HEIGHT = _FONT_SIZE * 1.7  # the leading
_TAB_COLUMNS = 8
_QUESTION_MARK = ord("?")


_LAYOUTS: dict[tuple[str, float], tuple[int, list[tuple[float, int, int]]]] = {}
_LAYOUTS_MAX = 1024  # strings; changing text (a counter, a log) mustn't grow it forever
_LAYOUT_GLYPHS_MAX = 65536
_layout_glyphs = 0


def _bitmap_layout(s: str, scale: float) -> tuple[int, list[tuple[float, int, int]]]:
    """Lays ``s`` out in the 8x8 font: its line count and each visible glyph's (dx, line, code).

    ``dx`` is the glyph's offset from the text's x; the layout depends on nothing else, so
    strings drawn again (labels, a HUD) are laid out once.
    """
    global _layout_glyphs
    layout = _LAYOUTS.get((s, scale))
    if layout is not None:
        return layout
    step = _FONT_SIZE * scale
    sx = 0.0
    row = 0
    column = 0
    glyphs = []
    for ch in s:
        code = ord(ch)
        if code == 10:
            row += 1
            sx = 0.0
            column = 0
        elif code == 9:
            out = column + _TAB_COLUMNS - column % _TAB_COLUMNS
            sx += step * (out - column)
            column = out
        elif code >= 32:
            if code != 32:
                glyphs.append((sx, row, code if code < 128 else _QUESTION_MARK))
            sx += step
            column += 1
    layout = row + 1, glyphs
    if len(glyphs) > _LAYOUT_GLYPHS_MAX:  # one huge text isn't kept: it would outlive the bound
        return layout
    if len(_LAYOUTS) >= _LAYOUTS_MAX or _layout_glyphs >= _LAYOUT_GLYPHS_MAX:
        _LAYOUTS.clear()
        _layout_glyphs = 0
    _LAYOUTS[s, scale] = layout
    _layout_glyphs += len(glyphs)
    return layout


def _box(r, left: float, top: float, right: float, bottom: float, color) -> None:
    """A filled rectangle in ``color`` (0-1 floats), whatever the current fill and stroke."""
    if r.open_batch != SDF:
        r.open_segment(SDF)
    hw = (right - left) * 0.5
    hh = (bottom - top) * 0.5
    r.instances.frombytes(
        _PACK(
            *r.matrix,
            left + hw,
            top + hh,
            hw,
            hh,
            0.0,
            0.0,
            0.0,
            0.0,
            *color,
            KIND_RECT,
            STROKE_FILL,
        )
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
    """Draws text in the fill colour.

    Text follows the current matrix and takes the ``fill`` colour; it is never
    outlined, and with ``fill(None)`` it is not drawn (a ``background`` box still
    is). ``"\\n"`` starts a new line at the original x. Anything that is not a
    ``str`` is converted with ``str()``.

    With ``font=None``, the built-in 8x8 pixel font: y is the baseline of the first line, and
    each glyph's 8x8 cell is the 8 rows just above it (y - 8 to y - 1), so capitals end at y - 2
    and nothing, not even a descender, goes below y. The font is font8x8. (x, y) is truncated to
    whole points and the glyphs are sampled without smoothing, so they are crisp at ``scale`` 1,
    2, 3... on an untransformed matrix. A glyph is 8 points wide and lines are 13.6 points apart
    (both times ``scale``). ``"\\t"`` moves to the next multiple of 8 columns; other control
    characters are skipped, and characters above 127 draw as ``?``.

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
        background: A colour to draw a box behind the text in:
            the text's bounds plus 4 points of padding (times ``scale``).

    Raises:
        ValueError: ``scale`` is not a positive finite number.
    """
    if not 0.0 < scale < math.inf:
        raise ValueError(f"scale must be a positive finite number, got {scale!r}")
    scale = float(scale)  # a slider's Parameter or a 0-d array: the layout cache keys on it
    s = str(s)  # the same object when it is already a str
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
    rows, glyphs = _bitmap_layout(s, scale)
    m = r.matrix
    x = float(int(x))
    y = float(int(y)) - _FONT_SIZE * scale
    # Each line's y is accumulated the way the lines were laid out one by one, so a
    # fraction cannot move a glyph by a point.
    ys = [float(int(v)) for v in accumulate(repeat(_LINE_HEIGHT * scale, rows - 1), initial=y)]
    head = _PACK_MATRIX(*m)
    tail = _PACK_COLOR(0.0, 0.0, 0.0, 0.0, *c, KIND_GLYPH, STROKE_FILL)
    buf = bytearray()
    for dx, row, code in glyphs:
        buf += head + _PACK_GLYPH(x + dx, ys[row], code, scale) + tail
    r.instances.frombytes(buf)


__all__ = [
    "apply_matrix",
    "background",
    "bezier",
    "bezier_vertex",
    "blend",
    "box",
    "boxes",
    "circle",
    "circles",
    "clear",
    "clear_alpha",
    "current_matrix",
    "current_style",
    "curve",
    "curve_resolution",
    "curve_vertex",
    "cutout",
    "cylinder",
    "ellipse",
    "ellipses",
    "environment",
    "fill",
    "images",
    "light",
    "line",
    "lines",
    "material",
    "next_contour",
    "plane",
    "rect",
    "rect_mode",
    "rects",
    "reset_matrix",
    "rotate",
    "scale",
    "shape",
    "sphere",
    "spheres",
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
