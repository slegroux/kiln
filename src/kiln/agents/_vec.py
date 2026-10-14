"""Row-wise vector helpers shared by the agents modules."""

from __future__ import annotations

import numpy as np


def _norms(a: np.ndarray) -> np.ndarray:
    """The length of each row of an (n, dim) array, as an (n,) array."""
    return np.sqrt(np.einsum("ij,ij->i", a, a))


def _headings(vel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each row's speed, (n,), and its unit direction, (n, dim); zero where it is still."""
    speed = _norms(vel)
    return speed, vel / np.where(speed > 0, speed, np.inf)[:, None]
