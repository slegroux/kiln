"""Renderer2D: the offscreen target, frame clearing and (later) the draw batches.

All GL work in Kiln lives in this module, so a different backend is a one-file
swap. Drawing functions never call GL; they append to CPU batches that
``end_frame`` flushes.
"""

import numpy as np

_INV255 = 1.0 / 255.0

# openFrameworks' default background, ofColor(60).
DEFAULT_BACKGROUND = (60 * _INV255, 60 * _INV255, 60 * _INV255, 1.0)


class Renderer2D:
    """Batches 2D drawing and renders it into a persistent offscreen image.

    Equivalent to ofGLProgrammableRenderer. The target is an ``rgba8unorm``
    image at framebuffer resolution that is blitted to the screen each frame;
    nothing clears it except the background, so turning the automatic
    background off keeps previous frames.

    Args:
        ctx: The zengl context.
        size: Logical size (window points), used for the projection.
        pixel_size: Target size in pixels.

    Attributes:
        bg_color: Background colour as four floats in [0, 1].
        background_auto: Clear to ``bg_color`` at the start of every frame.
    """

    def __init__(self, ctx, size: tuple[int, int], pixel_size: tuple[int, int]) -> None:
        self.ctx = ctx
        self.bg_color = DEFAULT_BACKGROUND
        self.background_auto = True
        self.target = None
        self._clear_pending = True
        self.resize(size, pixel_size)

    def resize(self, size: tuple[int, int], pixel_size: tuple[int, int]) -> None:
        """Matches the target to a new window and framebuffer size."""
        self.size = (max(int(size[0]), 1), max(int(size[1]), 1))
        pixel_size = (max(int(pixel_size[0]), 1), max(int(pixel_size[1]), 1))
        if self.target is not None and self.target.size == pixel_size:
            return
        if self.target is not None:
            self.ctx.release(self.target)
        self.target = self.ctx.image(pixel_size, "rgba8unorm")
        self._clear_pending = True

    def set_background(self, color: tuple[float, float, float, float]) -> None:
        """Sets the background colour and clears the target to it.

        Like ofBackground, this erases everything drawn so far this frame.
        """
        self.bg_color = color
        self._clear_pending = True

    def begin_frame(self) -> None:
        """Starts a frame: schedules the automatic clear."""
        if self.background_auto:
            self._clear_pending = True

    def end_frame(self) -> None:
        """Flushes the frame into the target."""
        if self._clear_pending:
            self.target.clear_value = self.bg_color
            self.target.clear()
            self._clear_pending = False

    def present(self, framebuffer_size: tuple[int, int]) -> None:
        """Blits the target to the window's default framebuffer."""
        if tuple(framebuffer_size) == self.target.size:
            self.target.blit()
        else:
            self.target.blit(size=tuple(framebuffer_size), filter=True)

    def read_pixels(self) -> np.ndarray:
        """Returns the target as an (h, w, 4) uint8 array, top row first."""
        w, h = self.target.size
        data = np.frombuffer(self.target.read(), dtype=np.uint8).reshape(h, w, 4)
        return data[::-1].copy()
