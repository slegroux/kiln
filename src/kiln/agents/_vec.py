"""Row-wise vector helpers and the per-agent number check shared by the agents modules."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _norms(a: np.ndarray) -> np.ndarray:
    """The length of each row of an (n, dim) array, as an (n,) array."""
    return np.sqrt(np.einsum("ij,ij->i", a, a))


def _headings(vel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each row's speed, (n,), and its unit direction, (n, dim); zero where it is still."""
    speed = _norms(vel)
    return speed, vel / np.where(speed > 0, speed, np.inf)[:, None]


def _per_agent(name: str, value: ArrayLike, n: int) -> np.ndarray:
    """``value`` as floats, one number or one per agent, each finite and 0 or more."""
    value = np.asarray(value, np.float64)
    if value.ndim and value.shape != (n,):
        raise ValueError(f"{name} must be one number or one per agent ({n},), got {value.shape}")
    bad = ~(np.isfinite(value) & (value >= 0))  # NaN fails both
    if bad.any():
        if value.ndim:
            i = int(np.flatnonzero(bad)[0])
            raise ValueError(
                f"{name} must be finite and 0 or more, got {float(value[i])} for agent {i}"
            )
        raise ValueError(f"{name} must be finite and 0 or more, got {float(value)}")
    return value
