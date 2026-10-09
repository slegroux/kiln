"""Immediate-mode 2D drawing functions, named after openFrameworks' ofGraphics.

None of these call GL: they update the current renderer's state or append to
its batches, which are flushed once per frame.
"""

from kiln import _state

_INV255 = 1.0 / 255.0


def _rgba(r, g, b, a) -> tuple[float, float, float, float]:
    """Converts oF-style colour arguments (0-255) to four floats in [0, 1].

    Accepts (r, g, b[, a]), (gray), (gray, alpha), or an iterable (r, g, b[, a])
    as ``r`` with an optional alpha override in ``g``.
    """
    if b is not None:
        return (r * _INV255, g * _INV255, b * _INV255, a * _INV255)
    if hasattr(r, "__iter__"):
        c = tuple(r)
        alpha = g if g is not None else (c[3] if len(c) > 3 else 255)
        return (c[0] * _INV255, c[1] * _INV255, c[2] * _INV255, alpha * _INV255)
    v = r * _INV255
    return (v, v, v, (a if g is None else g) * _INV255)


def background(r, g=None, b=None, a=255) -> None:
    """Sets the background colour and clears the screen to it. Equivalent to ofBackground.

    Accepts ``background(gray)``, ``background(gray, alpha)``,
    ``background(r, g, b[, a])`` or ``background(color)`` with 0-255 channels.
    Like oF, it erases everything drawn so far this frame, and the colour is
    reused for the automatic clear at the start of every frame.
    """
    _state.renderer.set_background(_rgba(r, g, b, a))


__all__ = ["background"]
