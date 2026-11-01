"""The base of Kiln's modes: a StrEnum whose unknown values name the valid ones."""

from __future__ import annotations

import enum
from typing import Literal, Self, cast


class Mode(enum.StrEnum):
    """A ``StrEnum`` that, given an unknown value, raises a ValueError listing the valid ones.

    A member is its lower-case name (``Blend.ADD == "add"``), and the lookup ignores case
    (``Blend("ADD") is Blend.ADD``).
    """

    @classmethod
    def _missing_(cls, value: object) -> Self:
        if isinstance(value, str):
            member = cls._value2member_map_.get(value.lower())
            if member is not None:
                return cast("Self", member)
        valid = ", ".join(repr(m.value) for m in cls)
        article = "an" if cls.__name__[0] in "AEIOU" else "a"
        raise ValueError(f"{value!r} is not {article} {cls.__name__}: use one of {valid}")


# The modes' values, for typing: ``blend(mode: Blend | BlendValue)`` accepts ``"add"`` and lets
# a type checker catch ``"ad"``; tests/test_modes.py checks they match the enums. They live
# here, not beside their enums, so that KILN_TYPECHECK's beartype (set up in kiln/__init__.py
# before the other modules load) can read them: a mode name is checked by its enum's lookup,
# which ignores case and lists the valid names, so beartype only checks that it is a str.
BlendValue = Literal["replace", "alpha", "add", "subtract", "multiply", "screen"]
"""A ``Blend`` mode as its lower-case name, which ``blend()`` and ``style()`` accept."""
RectModeValue = Literal["corner", "center"]
"""A ``RectMode`` as its lower-case name, which ``rect_mode()`` and ``style()`` accept."""
WindingValue = Literal["odd", "nonzero", "positive", "negative", "abs_geq_two"]
"""A ``Winding`` rule as its lower-case name, which ``winding()`` and ``style()`` accept."""
TextureFormatValue = Literal["rgba8", "rgba16f", "rgba32f"]
"""A ``TextureFormat`` as its lower-case name, which ``Texture`` and ``Fbo`` accept."""
TextureFilterValue = Literal[
    "nearest",
    "linear",
    "nearest_mipmap_nearest",
    "linear_mipmap_nearest",
    "nearest_mipmap_linear",
    "linear_mipmap_linear",
]
"""A ``TextureFilter`` as its lower-case name, which ``Texture.filter`` accepts."""
TextureWrapValue = Literal["clamp_to_edge", "repeat", "mirrored_repeat"]
"""A ``TextureWrap`` as its lower-case name, which ``Texture.wrap`` accepts."""
BufferUsageValue = Literal["static", "dynamic", "stream"]
"""A ``BufferUsage`` as its lower-case name, which ``Vbo`` accepts."""
PrimitiveModeValue = Literal[
    "triangles", "triangle_strip", "triangle_fan", "lines", "line_strip", "line_loop", "points"
]
"""A ``PrimitiveMode`` as its lower-case name, which ``Mesh`` and ``Vbo`` accept."""
VALUE_ALIASES = (
    BlendValue,
    RectModeValue,
    WindingValue,
    TextureFormatValue,
    TextureFilterValue,
    TextureWrapValue,
    BufferUsageValue,
    PrimitiveModeValue,
)
