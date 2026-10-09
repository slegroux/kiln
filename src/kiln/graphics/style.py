"""Drawing style: colour, fill, line width and blend mode."""

from dataclasses import dataclass
from enum import IntEnum


class BlendMode(IntEnum):
    """How new shapes combine with what is already drawn. Equivalent to ofBlendMode.

    Values match openFrameworks' OF_BLENDMODE_* constants. With colour ``src``,
    alpha ``a`` and the colour already drawn ``dst``:

    - ``DISABLED``: ``src`` replaces ``dst``, alpha included (no anti-aliasing).
      A pixel is drawn when the shape covers at least half of it, and a
      stroke thinner than 0.5 pt when it covers half its own width, so a thin
      line still shows (one pixel wide). The target's alpha becomes ``src``'s,
      so drawing a translucent colour leaves translucent pixels; call
      ``clear_alpha`` to make them opaque again.
    - ``ALPHA``: ``src * a + dst * (1 - a)``, the default.
    - ``ADD``: ``dst + src * a``.
    - ``SUBTRACT``: ``dst - src * a``.
    - ``MULTIPLY``: ``dst * (1 - a + a * src)``, which is ``src * dst`` at full alpha.
    - ``SCREEN``: ``dst + src * a * (1 - dst)``.
    """

    DISABLED = 0
    ALPHA = 1
    ADD = 2
    SUBTRACT = 3
    MULTIPLY = 4
    SCREEN = 5


class RectMode(IntEnum):
    """How ``draw_rectangle`` and ``draw_rect_rounded`` read their x, y. Equivalent to ofRectMode.

    Values match openFrameworks' OF_RECTMODE_* constants. Ellipses and circles
    are always centred on (x, y) whatever the rect mode, as in oF.

    - ``CORNER``: (x, y) is the top-left corner, the default.
    - ``CENTER``: (x, y) is the centre.
    """

    CORNER = 0
    CENTER = 1


@dataclass(slots=True)
class Style:
    """The current drawing style. Equivalent to ofStyle.

    ``get_style`` returns a copy and ``set_style`` applies one, so a style can
    be kept, compared and restored. A style is plain data: edit a copy's
    fields, then ``set_style`` it. ``push_style`` and ``pop_style`` save and
    restore every field (through ``copy``).

    Attributes:
        color: Draw colour as four floats in [0, 1] (r, g, b, a), not clamped.
        fill: Fill shapes when True, stroke their outlines when False.
        line_width: Stroke width in points (>= 0) on screen, whatever the
            current transform.
        rect_mode: Whether rectangle coordinates are the corner or the centre.
        blend_mode: How shapes blend with the target. Change it only through
            Renderer2D.set_blend_mode or Renderer2D.restore_style, which keep
            draw segments in order.
    """

    color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    fill: bool = True
    line_width: float = 1.0
    rect_mode: RectMode = RectMode.CORNER
    blend_mode: BlendMode = BlendMode.ALPHA

    def copy(self) -> "Style":
        """Returns an independent copy with every field.

        Built field by field because push_style calls it on the hot path
        (dataclasses.replace is ~5x slower). A new field must be added here;
        tests/test_transform_render.py checks that every field is copied.
        """
        return Style(self.color, self.fill, self.line_width, self.rect_mode, self.blend_mode)
