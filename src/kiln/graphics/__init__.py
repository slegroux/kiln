"""Immediate-mode 2D drawing functions, named after openFrameworks' ofGraphics.

None of these call GL: they update the current renderer's state or append to
its batches, which are flushed once per frame.
"""

from collections.abc import Iterable

from kiln import _state
from kiln.graphics.renderer import KIND_CIRCLE, SDF, STROKE_FILL
from kiln.graphics.style import BlendMode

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


__all__ = [
    "background",
    "disable_blend_mode",
    "draw_circle",
    "enable_blend_mode",
    "fill",
    "no_fill",
    "set_color",
    "set_hex_color",
    "set_line_width",
]
