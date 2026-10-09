"""Drawing style: colour, fill, line width and blend mode."""

from dataclasses import dataclass
from enum import IntEnum


class BlendMode(IntEnum):
    """How new shapes combine with what is already drawn. Equivalent to ofBlendMode.

    Values match openFrameworks' OF_BLENDMODE_* constants.
    """

    DISABLED = 0
    ALPHA = 1


@dataclass(slots=True)
class Style:
    """The current drawing style. Equivalent to ofStyle.

    Attributes:
        color: Draw colour as four floats in [0, 1] (r, g, b, a).
        fill: Fill shapes when True, stroke their outlines when False.
        line_width: Stroke width in points, in the shape's local units.
        blend_mode: How shapes blend with the target.
    """

    color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    fill: bool = True
    line_width: float = 1.0
    blend_mode: BlendMode = BlendMode.ALPHA
