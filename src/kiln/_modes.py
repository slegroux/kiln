"""The base of Kiln's modes: a StrEnum whose unknown values name the valid ones."""

from __future__ import annotations

import enum
from typing import Self, cast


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
