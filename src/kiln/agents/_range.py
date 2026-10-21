"""One rule for integers stored in a narrower or unsigned dtype: in range, never wrapped."""

from __future__ import annotations

import numpy as np


def refuse_out_of_range(name: str, value: np.ndarray, dtype: np.dtype) -> None:
    """ValueError if an integer ``value`` has an entry ``dtype`` cannot hold.

    ``astype`` would wrap it around (300 into uint8 stores 44), so the caller checks first.
    Anything but integers into an integer dtype is left to the caller's own rule.
    """
    if dtype.kind not in "iu" or value.dtype.kind not in "iu" or not value.size:
        return
    info = np.iinfo(dtype)
    if value.min() < info.min or value.max() > info.max:
        raise ValueError(f"{name} holds {dtype} values, {info.min} to {info.max}")


def check_dt(dt: float) -> None:
    """ValueError unless ``dt`` is finite and 0 or more: infinity or NaN would poison positions."""
    if not 0 <= dt < float("inf"):
        raise ValueError(f"dt must be 0 or more and finite, got {dt!r}")
