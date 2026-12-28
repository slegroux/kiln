"""Drawing style: fill, stroke, tint, blend mode and custom-shape settings."""

import math
from dataclasses import dataclass, field
from typing import NamedTuple

from kiln._modes import BlendValue, Mode, RectModeValue, WindingValue
from kiln.color import ColorLike
from kiln.graphics.realistic import DEFAULT_SURFACE, Surface


class Blend(Mode):
    """How new shapes combine with what is already drawn.

    ``kiln.blend(Blend.ADD)`` and ``kiln.blend("add")`` are the same. With
    colour ``src``, alpha ``a`` and the colour already drawn ``dst``:

    - ``REPLACE``: ``src`` replaces ``dst``, alpha included (no anti-aliasing).
      A pixel is drawn when the shape covers at least half of it, and a stroke
      thinner than one pixel (1 pt, or 0.5 pt on a Retina display) when it
      covers half its own width, so a thin line still shows (one pixel wide).
      The target's alpha becomes ``src``'s, so drawing a translucent colour
      leaves translucent pixels; call ``clear_alpha`` to make them opaque again.
    - ``ALPHA``: ``src * a + dst * (1 - a)``, the default.
    - ``ADD``: ``dst + src * a``.
    - ``SUBTRACT``: ``dst - src * a``.
    - ``MULTIPLY``: ``dst * (1 - a + a * src)``, which is ``src * dst`` at full alpha.
    - ``SCREEN``: ``dst + src * a * (1 - dst)``.

    See also: ``blend``, ``Style``, ``tint``.
    """

    __module__ = "kiln"  # documented and pickled as kiln.Blend

    REPLACE = "replace"
    ALPHA = "alpha"
    ADD = "add"
    SUBTRACT = "subtract"
    MULTIPLY = "multiply"
    SCREEN = "screen"


class RectMode(Mode):
    """How ``rect`` and ``image.draw`` read their x, y.

    Ellipses and circles are always centred on (x, y), whatever the rect mode.

    - ``CORNER``: (x, y) is the top-left corner, the default.
    - ``CENTER``: (x, y) is the centre.

    See also: ``rect_mode``, ``rect``, ``Style``.
    """

    __module__ = "kiln"  # documented and pickled as kiln.RectMode

    CORNER = "corner"
    CENTER = "center"


class Winding(Mode):
    """Which parts of a custom shape are filled.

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

    See also: ``winding``, ``shape``, ``next_contour``.
    """

    __module__ = "kiln"  # documented and pickled as kiln.Winding

    ODD = "odd"
    NONZERO = "nonzero"
    POSITIVE = "positive"
    NEGATIVE = "negative"
    ABS_GEQ_TWO = "abs_geq_two"


_RGBA = tuple[float, float, float, float]


class Light(NamedTuple):
    """The directional light of 3D shapes (``kiln.light`` makes one).

    Attributes:
        direction: The unit vector the light travels along, in world space.
        color: The light's colour as three floats in [0, 1].
        ambient: How much of its colour reaches a surface facing away from it, in [0, 1].
        shadow: How soft its shadows are, from 0 (sharp) to 1, or None for no shadows.
    """

    direction: tuple[float, float, float]
    color: tuple[float, float, float]
    ambient: float
    shadow: float | None = None


def _default_light() -> Light:
    # From the upper front left: a box seen from the front shows its top brightest, its front
    # next and its left side darkest, so its three faces are told apart.
    x, y, z = 0.4, -0.8, -0.6
    n = math.sqrt(x * x + y * y + z * z)
    return Light((x / n, y / n, z / n), (1.0, 1.0, 1.0), 0.15)


DEFAULT_LIGHT = _default_light()


@dataclass(slots=True)
class Style:
    """The current drawing style.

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
        blend: How shapes blend with the target.
        rect_mode: Whether rectangle coordinates are the corner or the centre.
        winding: The winding rule that fills custom shapes.
        curve_resolution: Points per curve_vertex stretch and per bezier (>= 1).
        light: The light of 3D shapes, or None for flat colours. A light is on by default;
            ``kiln.light`` sets it.
        environment: The room that lights 3D shapes realistically, ``"studio"`` or the path of
            a .hdr picture, or None (the default) for the plain light.
        surface: What 3D shapes are made of under an environment; ``kiln.material`` sets it.

    See also: ``style``, ``current_style``, ``Blend``.
    """

    __module__ = "kiln"  # documented and pickled as kiln.Style

    # A Style made by hand takes every form style() does; style() stores the colours as
    # four numbers and the modes as their enums.
    fill: ColorLike | None = (255, 255, 255, 255)
    stroke: ColorLike | None = None
    stroke_width: float = 1.0
    tint: ColorLike = (255, 255, 255, 255)
    # Change blend only through Renderer2D.set_blend_mode or Renderer2D.restore_style, which
    # keep draw segments in order.
    blend: Blend | BlendValue = Blend.ALPHA
    rect_mode: RectMode | RectModeValue = RectMode.CORNER
    winding: Winding | WindingValue = Winding.ODD
    curve_resolution: int = 20
    light: Light | None = DEFAULT_LIGHT
    environment: str | None = None
    surface: Surface = DEFAULT_SURFACE
    # The colours as four floats in [0, 1] (or None), the form the draw records hold, kept by
    # fill/stroke/tint and style() so the hot path never converts from 0-255.
    _fill_rgba: _RGBA | None = field(
        default=(1.0, 1.0, 1.0, 1.0), init=False, repr=False, compare=False
    )
    _stroke_rgba: _RGBA | None = field(default=None, init=False, repr=False, compare=False)
    _tint_rgba: _RGBA = field(default=(1.0, 1.0, 1.0, 1.0), init=False, repr=False, compare=False)

    def copy(self) -> "Style":
        """Returns an independent copy with every field.

        Returns:
            A new Style equal to this one.
        """
        # Built field by field because style() calls it on the hot path (dataclasses.replace is
        # ~5x slower). A new field must be added here; tests/test_transform_render.py checks that
        # every field is copied.
        style = object.__new__(Style)  # not __init__: a copy takes the fields as they are
        style.fill = self.fill
        style.stroke = self.stroke
        style.stroke_width = self.stroke_width
        style.tint = self.tint
        style.blend = self.blend
        style.rect_mode = self.rect_mode
        style.winding = self.winding
        style.curve_resolution = self.curve_resolution
        style.light = self.light
        style.environment = self.environment
        style.surface = self.surface
        style._fill_rgba = self._fill_rgba
        style._stroke_rgba = self._stroke_rgba
        style._tint_rgba = self._tint_rgba
        return style
