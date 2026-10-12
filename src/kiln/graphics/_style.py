"""Drawing style: fill, stroke, tint, blend mode and custom-shape settings."""

from dataclasses import dataclass, field
from typing import Literal

from kiln._modes import Mode


class Blend(Mode):
    """How new shapes combine with what is already drawn. Equivalent to ofBlendMode.

    ``kiln.blend(Blend.ADD)`` and ``kiln.blend("add")`` are the same. With
    colour ``src``, alpha ``a`` and the colour already drawn ``dst``:

    - ``REPLACE``: ``src`` replaces ``dst``, alpha included (no anti-aliasing;
      oF's OF_BLENDMODE_DISABLED). A pixel is drawn when the shape covers at
      least half of it, and a stroke thinner than one pixel (1 pt, or 0.5 pt
      on a Retina display) when it covers half its own width, so a thin line
      still shows (one pixel wide). The target's alpha becomes ``src``'s,
      so drawing a translucent colour leaves translucent pixels; call
      ``clear_alpha`` to make them opaque again.
    - ``ALPHA``: ``src * a + dst * (1 - a)``, the default.
    - ``ADD``: ``dst + src * a``.
    - ``SUBTRACT``: ``dst - src * a``.
    - ``MULTIPLY``: ``dst * (1 - a + a * src)``, which is ``src * dst`` at full alpha.
    - ``SCREEN``: ``dst + src * a * (1 - dst)``.
    """

    __module__ = "kiln"  # documented and pickled as kiln.Blend

    REPLACE = "replace"
    ALPHA = "alpha"
    ADD = "add"
    SUBTRACT = "subtract"
    MULTIPLY = "multiply"
    SCREEN = "screen"


class RectMode(Mode):
    """How ``rect`` and ``draw_rect_rounded`` read their x, y. Equivalent to ofRectMode.

    Ellipses and circles are always centred on (x, y) whatever the rect mode,
    as in oF.

    - ``CORNER``: (x, y) is the top-left corner, the default.
    - ``CENTER``: (x, y) is the centre.
    """

    __module__ = "kiln"  # documented and pickled as kiln.RectMode

    CORNER = "corner"
    CENTER = "center"


class Winding(Mode):
    """Which parts of a custom shape are filled. Equivalent to ofPolyWindingMode.

    The winding number of a point counts how many times the shape's contours
    go around it, with the direction that gives the whole shape a positive
    area counted as positive (so a single contour is +1 whichever way it is
    drawn). A point is filled when its winding number ``w`` is:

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

    __module__ = "kiln"  # documented and pickled as kiln.Winding

    ODD = "odd"
    NONZERO = "nonzero"
    POSITIVE = "positive"
    NEGATIVE = "negative"
    ABS_GEQ_TWO = "abs_geq_two"


# The modes' values, for typing: ``blend(mode: Blend | BlendValue)`` accepts ``"add"`` and lets a
# type checker catch ``"ad"``. tests/test_modes.py checks they match the enums.
BlendValue = Literal["replace", "alpha", "add", "subtract", "multiply", "screen"]
RectModeValue = Literal["corner", "center"]
WindingValue = Literal["odd", "nonzero", "positive", "negative", "abs_geq_two"]


_RGBA = tuple[float, float, float, float]


@dataclass(slots=True)
class Style:
    """The current drawing style. Equivalent to ofStyle.

    ``current_style`` returns a copy and ``style`` applies one, so a style can
    be kept, compared and restored. A style is plain data: edit a copy's
    fields, then pass it to ``style``. ``with style():`` saves and restores
    every field (through ``copy``).

    Shapes are filled in ``fill`` and then outlined in ``stroke``; lines take
    ``stroke``, else ``fill``; text takes ``fill`` and is never outlined; an
    ``Image``, ``Texture``, ``Fbo``, ``Mesh``, ``Vbo`` or ``Field`` ``.draw()``
    takes ``tint``. A colour of None draws nothing.

    Attributes:
        fill: The fill colour as four numbers in 0-255 (r, g, b, a), not
            clamped, or None for no fill. ``style()`` accepts every form
            ``fill()`` does.
        stroke: The outline colour the same way, or None (the default) for
            no outline.
        stroke_width: Outline and line width in points (>= 0) on screen,
            whatever the current transform.
        tint: The colour that multiplies images, textures, Fbos, meshes,
            Vbos and fields as they are drawn, 0-255; white by default.
        blend: How shapes blend with the target. Change it only through
            Renderer2D.set_blend_mode or Renderer2D.restore_style, which keep
            draw segments in order.
        rect_mode: Whether rectangle coordinates are the corner or the centre.
        winding: The winding rule that fills custom shapes.
        curve_resolution: Points per curve_vertex stretch and per bezier (>= 1).
    """

    __module__ = "kiln"  # documented and pickled as kiln.Style

    fill: _RGBA | None = (255, 255, 255, 255)
    stroke: _RGBA | None = None
    stroke_width: float = 1.0
    tint: _RGBA = (255, 255, 255, 255)
    blend: Blend = Blend.ALPHA
    rect_mode: RectMode = RectMode.CORNER
    winding: Winding = Winding.ODD
    curve_resolution: int = 20
    # The colours as four floats in [0, 1] (or None), the form the draw records hold, kept by
    # fill/stroke/tint and style() so the hot path never converts from 0-255.
    _fill_rgba: _RGBA | None = field(
        default=(1.0, 1.0, 1.0, 1.0), init=False, repr=False, compare=False
    )
    _stroke_rgba: _RGBA | None = field(default=None, init=False, repr=False, compare=False)
    _tint_rgba: _RGBA = field(default=(1.0, 1.0, 1.0, 1.0), init=False, repr=False, compare=False)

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
            self.fill,
            self.stroke,
            self.stroke_width,
            self.tint,
            self.blend,
            self.rect_mode,
            self.winding,
            self.curve_resolution,
        )
        style._fill_rgba = self._fill_rgba
        style._stroke_rgba = self._stroke_rgba
        style._tint_rgba = self._tint_rgba
        return style
