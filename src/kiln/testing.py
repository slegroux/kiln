"""Helpers for testing sketches: render an App offscreen and read the pixels."""

import numpy as np

from kiln.window import GlfwWindow


def render_frames(
    app,
    frames: int = 1,
    size: tuple[int, int] = (256, 256),
    *,
    pixel_ratio: float = 1.0,
) -> np.ndarray:
    """Runs ``app`` for ``frames`` frames in a hidden window and returns the last frame.

    Kiln-specific, no oF equivalent (closest: ofSaveScreen into an ofPixels).
    The app's full lifecycle runs: setup, then update and draw per frame, then exit.

    Args:
        app: The App to run.
        frames: Number of frames to render.
        size: Window size in points, (width, height).
        pixel_ratio: Pixels per point of the render target; 2 emulates Retina.

    Returns:
        The final frame as an (h, w, 4) uint8 RGBA array, top row first, where
        h and w are ``size`` scaled by ``pixel_ratio``.
    """
    window = GlfwWindow(
        size[0], size[1], title="kiln-test", visible=False, vsync=False, pixel_ratio=pixel_ratio
    )
    try:
        window.loop(app, frames=frames)
        return window.renderer.read_pixels()
    finally:
        window.close()
