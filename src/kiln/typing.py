"""Kiln's type aliases, for annotating code that calls Kiln.

Each ``*Value`` alias is the ``Literal`` of a mode's lower-case values, which every setter
takes in place of the member: ``blend("add")`` is ``blend(Blend.ADD)``, and a type checker
catches ``blend("ad")``. ``ColorLike`` is anything ``fill``, ``stroke`` and ``Color`` take.

    from kiln.typing import BlendValue, ColorLike

    def glow(colour: ColorLike, mode: kiln.Blend | BlendValue = "add") -> None: ...
"""

from __future__ import annotations

from kiln.color import ColorLike
from kiln.graphics._style import BlendValue, RectModeValue, WindingValue
from kiln.graphics.mesh import PrimitiveModeValue
from kiln.graphics.texture import TextureFilterValue, TextureFormatValue, TextureWrapValue
from kiln.graphics.vbo import BufferUsageValue

__all__ = [
    "BlendValue",
    "BufferUsageValue",
    "ColorLike",
    "PrimitiveModeValue",
    "RectModeValue",
    "TextureFilterValue",
    "TextureFormatValue",
    "TextureWrapValue",
    "WindingValue",
]
