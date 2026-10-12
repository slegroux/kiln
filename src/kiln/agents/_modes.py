"""The base of the agents' modes: a StrEnum whose unknown values name the valid ones."""

from __future__ import annotations

import enum


class Mode(enum.StrEnum):
    """A ``StrEnum`` that, given an unknown value, raises a ValueError listing the valid ones."""

    @classmethod
    def _missing_(cls, value: object) -> Mode:
        valid = ", ".join(repr(m.value) for m in cls)
        article = "an" if cls.__name__[0] in "AEIOU" else "a"
        raise ValueError(f"{value!r} is not {article} {cls.__name__}: use one of {valid}")
