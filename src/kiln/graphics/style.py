"""Drawing style: colour, fill, line width and blend mode."""

from dataclasses import dataclass
from enum import IntEnum


class BlendMode(IntEnum):
    """How new shapes combine with what is already drawn. Equivalent to ofBlendMode.

    Values match openFrameworks' OF_BLENDMODE_* constants. With colour ``src``,
    alpha ``a`` and the colour already drawn ``dst``:

    - ``DISABLED``: ``src`` replaces ``dst``, alpha included (no anti-aliasing).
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


@dataclass(slots=True)
class Style:
    """The current drawing style. Equivalent to ofStyle.

    Private for now: push_style/pop_style will define its public role.

    Attributes:
        color: Draw colour as four floats in [0, 1] (r, g, b, a), not clamped.
        fill: Fill shapes when True, stroke their outlines when False.
        line_width: Stroke width in points (>= 0), whatever the current scale.
        blend_mode: How shapes blend with the target. Change it only through
            Renderer2D.set_blend_mode or Renderer2D.restore_style, which keep
            draw segments in order.
    """

    color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    fill: bool = True
    line_width: float = 1.0
    blend_mode: BlendMode = BlendMode.ALPHA
