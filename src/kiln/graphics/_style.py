"""Drawing style: colour, fill, line width, blend mode and custom-shape settings."""

from dataclasses import dataclass, field
from enum import IntEnum


class BlendMode(IntEnum):
    """How new shapes combine with what is already drawn. Equivalent to ofBlendMode.

    Values match openFrameworks' OF_BLENDMODE_* constants. With colour ``src``,
    alpha ``a`` and the colour already drawn ``dst``:

    - ``DISABLED``: ``src`` replaces ``dst``, alpha included (no anti-aliasing).
      A pixel is drawn when the shape covers at least half of it, and a
      stroke thinner than one pixel (1 pt, or 0.5 pt on a Retina display)
      when it covers half its own width, so a thin line still shows (one
      pixel wide). The target's alpha becomes ``src``'s,
      so drawing a translucent colour leaves translucent pixels; call
      ``clear_alpha`` to make them opaque again.
    - ``ALPHA``: ``src * a + dst * (1 - a)``, the default.
    - ``ADD``: ``dst + src * a``.
    - ``SUBTRACT``: ``dst - src * a``.
    - ``MULTIPLY``: ``dst * (1 - a + a * src)``, which is ``src * dst`` at full alpha.
    - ``SCREEN``: ``dst + src * a * (1 - dst)``.
    """

    __module__ = "kiln"  # documented and pickled as kiln.BlendMode

    DISABLED = 0
    ALPHA = 1
    ADD = 2
    SUBTRACT = 3
    MULTIPLY = 4
    SCREEN = 5


class RectMode(IntEnum):
    """How ``rect`` and ``draw_rect_rounded`` read their x, y. Equivalent to ofRectMode.

    Values match openFrameworks' OF_RECTMODE_* constants. Ellipses and circles
    are always centred on (x, y) whatever the rect mode, as in oF.

    - ``CORNER``: (x, y) is the top-left corner, the default.
    - ``CENTER``: (x, y) is the centre.
    """

    __module__ = "kiln"  # documented and pickled as kiln.RectMode

    CORNER = 0
    CENTER = 1


class PolyWindingMode(IntEnum):
    """Which parts of a custom shape are filled. Equivalent to ofPolyWindingMode.

    Values match openFrameworks' OF_POLY_WINDING_* constants. The winding
    number of a point counts how many times the shape's contours go around
    it, with the direction that gives the whole shape a positive area counted
    as positive (so a single contour is +1 whichever way it is drawn). A point
    is filled when its winding number ``w`` is:

    - ``ODD``: odd, the default. Inner contours make holes and the centre of
      a self-crossing star is empty.
    - ``NONZERO``: not zero. Overlaps and the star's centre are filled.
    - ``POSITIVE``: above zero.
    - ``NEGATIVE``: below zero (a contour drawn against the shape's main
      direction).
    - ``ABS_GEQ_TWO``: two or more in absolute value, i.e. only where
      contours overlap.

    All five are exact, for overlapping and self-crossing contours too.
    """

    __module__ = "kiln"  # documented and pickled as kiln.PolyWindingMode

    ODD = 0
    NONZERO = 1
    POSITIVE = 2
    NEGATIVE = 3
    ABS_GEQ_TWO = 4


@dataclass(slots=True)
class Style:
    """The current drawing style. Equivalent to ofStyle.

    ``current_style`` returns a copy and ``style`` applies one, so a style can
    be kept, compared and restored. A style is plain data: edit a copy's
    fields, then pass it to ``style``. ``with style():`` saves and restores
    every field (through ``copy``).

    Attributes:
        color: Draw colour as four numbers in 0-255 (r, g, b, a), like
            ``set_color``, not clamped.
        fill: Fill shapes when True, stroke their outlines when False.
        line_width: Stroke width in points (>= 0) on screen, whatever the
            current transform.
        rect_mode: Whether rectangle coordinates are the corner or the centre.
        blend_mode: How shapes blend with the target. Change it only through
            Renderer2D.set_blend_mode or Renderer2D.restore_style, which keep
            draw segments in order.
        poly_mode: The winding rule that fills custom shapes.
        curve_resolution: Points per curve_vertex stretch and per bezier (>= 1).
        stroke_color: The outline colour as four numbers in 0-255, like
            ``set_stroke_color``, or None (``no_stroke``, the default). When
            set, shapes are outlined in it, on top of their fill under
            ``fill``; when None, outlines are drawn in ``color`` and only
            under ``no_fill``, as in oF.
    """

    __module__ = "kiln"  # documented and pickled as kiln.Style

    color: tuple[float, float, float, float] = (255, 255, 255, 255)
    fill: bool = True
    line_width: float = 1.0
    rect_mode: RectMode = RectMode.CORNER
    blend_mode: BlendMode = BlendMode.ALPHA
    poly_mode: PolyWindingMode = PolyWindingMode.ODD
    curve_resolution: int = 20
    stroke_color: tuple[float, float, float, float] | None = None
    # ``color`` as four floats in [0, 1], the form the draw records hold, kept
    # by set_color and style() so the hot path never converts from 0-255.
    _rgba: tuple[float, float, float, float] = field(
        default=(1.0, 1.0, 1.0, 1.0), init=False, repr=False, compare=False
    )
    # ``stroke_color`` the same way, or None, kept by set_stroke_color and style().
    _stroke_rgba: tuple[float, float, float, float] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def copy(self) -> "Style":
        """Returns an independent copy with every field. Kiln-specific, no oF equivalent.

        (oF copies an ofStyle by value.) Built field by field because
        style() calls it on the hot path (dataclasses.replace is ~5x
        slower). A new field must be added here; tests/test_transform_render.py
        checks that every field is copied.

        Returns:
            A new Style equal to this one.
        """
        style = Style(
            self.color,
            self.fill,
            self.line_width,
            self.rect_mode,
            self.blend_mode,
            self.poly_mode,
            self.curve_resolution,
            self.stroke_color,
        )
        style._rgba = self._rgba
        style._stroke_rgba = self._stroke_rgba
        return style
