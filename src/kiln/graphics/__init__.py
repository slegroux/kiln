"""Immediate-mode 2D drawing functions, named after openFrameworks' ofGraphics.

None of these call GL: they update the current renderer's state or append to
its batches, which are flushed once per frame.
"""

from collections.abc import Iterable

from kiln import _state
from kiln.graphics.renderer import (
    KIND_CIRCLE,
    KIND_ELLIPSE,
    KIND_LINE,
    KIND_RECT,
    KIND_RECT_ROUNDED,
    KIND_TRIANGLE,
    SDF,
    STROKE_FILL,
)
from kiln.graphics.style import BlendMode, RectMode

_INV255 = 1.0 / 255.0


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
    are not clamped; the 8-bit target clamps them to 0-255.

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
    _state.renderer.style.color = _rgba(r, g, b, a)


def set_hex_color(hex_color: int, a: float = 255) -> None:
    """Sets the colour for subsequent drawing from a 0xRRGGBB integer. Equivalent to ofSetHexColor.

    Args:
        hex_color: The colour as 0xRRGGBB.
        a: Alpha, 0-255. oF's version takes only the hex value and is opaque.
    """
    _state.renderer.style.color = (
        ((hex_color >> 16) & 255) * _INV255,
        ((hex_color >> 8) & 255) * _INV255,
        (hex_color & 255) * _INV255,
        a * _INV255,
    )


def fill() -> None:
    """Fills subsequent shapes. Equivalent to ofFill."""
    _state.renderer.style.fill = True


def no_fill() -> None:
    """Draws only the outline of subsequent shapes. Equivalent to ofNoFill."""
    _state.renderer.style.fill = False


def set_line_width(width: float) -> None:
    """Sets the stroke width for outlines and lines. Equivalent to ofSetLineWidth.

    As in oF, the width is in points whatever the current scale. Negative
    widths are clamped to 0, and a width of 0 draws no outline at all.

    Args:
        width: Stroke width in points.
    """
    _state.renderer.style.line_width = max(float(width), 0.0)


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


def draw_circle(x: float, y: float, radius: float) -> None:
    """Draws a circle centred on (x, y). Equivalent to ofDrawCircle.

    Filled or outlined according to ``fill``/``no_fill``; outlines are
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
            *s.color,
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
            *s.color,
            KIND_ELLIPSE,
            STROKE_FILL if s.fill else s.line_width,
        )
    )


def draw_rectangle(x: float, y: float, w: float, h: float) -> None:
    """Draws a rectangle. Equivalent to ofDrawRectangle.

    (x, y) is the top-left corner, or the centre after
    ``set_rect_mode(RectMode.CENTER)``. Outlines have sharp (mitred) corners.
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
    if s.rect_mode is not RectMode.CENTER:
        x += hw
        y += hh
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
            *s.color,
            KIND_RECT,
            STROKE_FILL if s.fill else s.line_width,
        )
    )


def draw_rect_rounded(x: float, y: float, w: float, h: float, r: float) -> None:
    """Draws a rectangle with all four corners rounded by radius ``r``.

    Equivalent to ofDrawRectRounded(x, y, w, h, r). It follows the rect mode,
    like ``draw_rectangle``. The radius is clamped to half the shorter side.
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
    if s.rect_mode is not RectMode.CENTER:
        x += hw
        y += hh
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
            *s.color,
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
    clamped to half the shorter side.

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
    if s.rect_mode is not RectMode.CENTER:
        x += hw
        y += hh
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
            *s.color,
            KIND_RECT_ROUNDED,
            STROKE_FILL if s.fill else s.line_width,
        )
    )


def draw_line(x1: float, y1: float, x2: float, y2: float) -> None:
    """Draws a line segment from (x1, y1) to (x2, y2). Equivalent to ofDrawLine.

    Lines are always stroked with ``set_line_width`` points (1 by default),
    whether or not ``fill`` is on, and have flat (butt) ends like oF's GL lines.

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
        (*r.matrix, x1, y1, x2, y2, 0.0, 0.0, 0.0, 0.0, *s.color, KIND_LINE, s.line_width)
    )


def draw_triangle(x1: float, y1: float, x2: float, y2: float, x3: float, y3: float) -> None:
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
            *s.color,
            KIND_TRIANGLE,
            STROKE_FILL if s.fill else s.line_width,
        )
    )


def set_rect_mode(mode: RectMode) -> None:
    """Sets how rectangle coordinates are read. Equivalent to ofSetRectMode.

    Affects ``draw_rectangle``, ``draw_rect_rounded`` and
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


def set_circle_resolution(n: int) -> None:
    """Accepted for oF parity; has no effect. Equivalent to ofSetCircleResolution.

    Kiln draws circles and ellipses as signed distance fields, which are
    smooth at any size, so there is no segment count to set.

    Args:
        n: Ignored.
    """


def set_curve_resolution(n: int) -> None:
    """Accepted for oF parity; has no effect. Equivalent to ofSetCurveResolution.

    Kiln draws rounded corners as signed distance fields, which are smooth at
    any size, so there is no curve segment count to set.

    Args:
        n: Ignored.
    """


__all__ = [
    "background",
    "disable_blend_mode",
    "draw_circle",
    "draw_ellipse",
    "draw_line",
    "draw_rect_rounded",
    "draw_rect_rounded_corners",
    "draw_rectangle",
    "draw_triangle",
    "enable_blend_mode",
    "fill",
    "get_rect_mode",
    "no_fill",
    "set_circle_resolution",
    "set_color",
    "set_hex_color",
    "set_curve_resolution",
    "set_line_width",
    "set_rect_mode",
]
