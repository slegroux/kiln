"""Helpers for testing sketches: render an App offscreen and read the pixels."""

from collections.abc import Callable

import numpy as np

from kiln.app import App
from kiln.window import GlfwWindow


def render_frames(
    app: App,
    frames: int = 1,
    size: tuple[int, int] = (256, 256),
    *,
    pixel_ratio: float = 1.0,
    on_frame: Callable[[np.ndarray], None] | None = None,
) -> np.ndarray:
    """Runs ``app`` for ``frames`` frames in a hidden window and returns the last frame.

    Kiln-specific, no oF equivalent (closest: ofSaveScreen into an ofPixels).
    The app's full lifecycle runs: setup, then update and draw per frame, then
    exit. To keep every frame, for an animation, pass ``on_frame``:

        frames = []
        render_frames(MyApp(), frames=60, on_frame=frames.append)

    Args:
        app: The App to run.
        frames: Number of frames to render, at least 1.
        size: Window size in points, (width, height).
        pixel_ratio: Pixels per point of the render target; 2 emulates Retina.
        on_frame: Called after each frame with that frame's pixels, in the same
            format as the return value.

    Returns:
        The final frame as an (h, w, 4) uint8 RGBA array, top row first, where
        h and w are ``size`` scaled by ``pixel_ratio``.

    Raises:
        ValueError: ``frames`` is less than 1.
        RuntimeError: No OpenGL 4.1 context is available (no GUI session).
    """
    if frames < 1:
        raise ValueError(f"render_frames needs at least 1 frame, got {frames}")
    window = GlfwWindow(
        size[0], size[1], title="kiln-test", visible=False, vsync=False, pixel_ratio=pixel_ratio
    )
    try:
        window.loop(app, frames=frames, on_frame=on_frame)
        return window.renderer.read_pixels()
    finally:
        window.close()
