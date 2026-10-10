"""Texture: an image on the GPU that can be drawn as a tinted quad, like oF's ofTexture."""

import warnings
from enum import IntEnum

import numpy as np

from kiln import _state
from kiln.graphics.pipeline_cache import next_owner_key
from kiln.graphics.renderer import TEX
from kiln.graphics.style import RectMode


class TextureFormat(IntEnum):
    """How a texture stores its pixels. Equivalent to the GL formats ofTexture::allocate takes.

    Values are the OpenGL internal-format constants oF passes (``GL_RGBA8``,
    ``GL_RGBA16F``, ``GL_RGBA32F``).

    - ``RGBA8``: four 8-bit channels, 0-255. The default, and what images use.
    - ``RGBA16F``: four half floats, for values outside 0-1 (offscreen
      accumulation, GPGPU).
    - ``RGBA32F``: four 32-bit floats.
    """

    RGBA8 = 0x8058
    RGBA16F = 0x881A
    RGBA32F = 0x8814


_ZENGL_FORMAT = {
    TextureFormat.RGBA8: "rgba8unorm",
    TextureFormat.RGBA16F: "rgba16float",
    TextureFormat.RGBA32F: "rgba32float",
}
_DTYPE = {
    TextureFormat.RGBA8: np.uint8,
    TextureFormat.RGBA16F: np.float16,
    TextureFormat.RGBA32F: np.float32,
}


def _rgba(pixels: np.ndarray, format: TextureFormat) -> np.ndarray:
    """Converts (h, w[, 1|2|3|4]) uint8 or float pixels to contiguous RGBA in ``format``'s dtype.

    uint8 is 0-255 and floats are 0-1 (any value, for the float formats). Gray
    fills r, g and b; a missing alpha is opaque.
    """
    pixels = np.asarray(pixels)
    if pixels.ndim == 2:
        pixels = pixels[:, :, None]
    if pixels.ndim != 3 or pixels.shape[2] not in (1, 2, 3, 4) or 0 in pixels.shape[:2]:
        raise ValueError(
            f"load_data() needs (h, w) or (h, w, 1|2|3|4) pixels, got shape {pixels.shape}"
        )
    if pixels.dtype == np.uint8:
        floats = format != TextureFormat.RGBA8
        if floats:
            pixels = pixels.astype(np.float32) / 255.0
    elif np.issubdtype(pixels.dtype, np.floating):
        floats = True
    else:
        raise TypeError(f"load_data() needs uint8 or float pixels, got {pixels.dtype}")
    channels = pixels.shape[2]
    if channels != 4:
        rgba = np.empty((*pixels.shape[:2], 4), pixels.dtype)
        rgba[..., :3] = pixels[..., :1] if channels <= 2 else pixels
        if channels == 2:
            rgba[..., 3] = pixels[..., 1]
        else:
            rgba[..., 3] = 1.0 if floats else 255
        pixels = rgba
    if floats and format == TextureFormat.RGBA8:
        pixels = np.clip(np.rint(pixels * 255.0), 0, 255)
    return np.ascontiguousarray(pixels, _DTYPE[format])


class Texture:
    """Pixels on the GPU, drawn as a quad tinted by the current colour. Equivalent to ofTexture.

    A texture belongs to the window that was open when it was allocated, so
    create it in ``App.setup`` (or later). ``Image`` keeps its pixels in
    memory too and is the easier way to draw a picture; use a Texture when
    the pixels only need to live on the GPU.

    Drawing many quads of one texture in a row costs a single draw call.
    Sampling is linear and clamps at the edges (oF's defaults), so an image
    drawn at its own size on whole-number coordinates is pixel exact.

    Args:
        width: Width in pixels; with ``height``, allocates right away.
        height: Height in pixels.
        format: How the pixels are stored.

    Attributes:
        width: Width in pixels (0 until allocated).
        height: Height in pixels (0 until allocated).
        format: The TextureFormat.
    """

    def __init__(
        self, width: int = 0, height: int = 0, format: TextureFormat = TextureFormat.RGBA8
    ) -> None:
        self._key = next_owner_key()
        self._image = None
        self._renderer = None
        self.width = 0
        self.height = 0
        self.format = TextureFormat(format)
        # oF's defaults: linear filtering, clamped at the edges.
        self._sampler = {
            "min_filter": "linear",
            "mag_filter": "linear",
            "wrap_x": "clamp_to_edge",
            "wrap_y": "clamp_to_edge",
        }
        # Texture coordinates of the drawn quad's top-left and bottom-right corners.
        self._uv = (0.0, 0.0, 1.0, 1.0)
        # (x, y, is_percent), or None when no anchor is set.
        self._anchor = None
        if width and height:
            self.allocate(width, height, format)

    def allocate(
        self, width: int, height: int, format: TextureFormat = TextureFormat.RGBA8
    ) -> None:
        """Creates (or recreates) the texture's GPU storage, transparent black.

        Equivalent to ofTexture::allocate.

        Args:
            width: Width in pixels, at least 1.
            height: Height in pixels, at least 1.
            format: How the pixels are stored.

        Raises:
            ValueError: A size below 1.
            RuntimeError: No App is running (call it from setup, update or draw).
        """
        width, height = int(width), int(height)
        if width < 1 or height < 1:
            raise ValueError(f"Texture.allocate() needs at least 1x1 pixels, got {width}x{height}")
        renderer = _state.renderer
        ctx = renderer.ctx  # NOT_RUNNING raises a RuntimeError that says what to do
        self.release()
        self.format = TextureFormat(format)
        self._image = ctx.image((width, height), _ZENGL_FORMAT[self.format])
        self._renderer = renderer
        self.width, self.height = width, height

    def load_data(self, pixels: np.ndarray) -> None:
        """Uploads pixels, allocating the texture first if it isn't, or is another size.

        Equivalent to ofTexture::loadData.

        Args:
            pixels: An (h, w) or (h, w, c) array with c = 1 (gray), 2 (gray,
                alpha), 3 (RGB) or 4 (RGBA), top row first. uint8 values are
                0-255; float values are 0-1 (and may exceed it in a float
                texture).

        Draws of the texture made earlier in the frame keep the old pixels.

        Raises:
            ValueError: The array has another shape.
            TypeError: The array is neither uint8 nor floating point.
        """
        pixels = np.asarray(pixels)
        h, w = pixels.shape[:2]
        if self._renderer is not _state.renderer or (w, h) != (self.width, self.height):
            self.allocate(w, h, self.format)
        else:
            self._renderer.flush_if_used(self)  # earlier draws keep the old pixels
        self._image.write(_rgba(pixels, self.format))

    def is_allocated(self) -> bool:
        """Returns whether the texture is ready to draw. Equivalent to ofTexture::isAllocated.

        Returns:
            True once allocated, until released or its window closes.
        """
        return self._image is not None and self._renderer is _state.renderer

    def draw(self, x: float, y: float, w: float | None = None, h: float | None = None) -> None:
        """Draws the texture as a quad, tinted by the current colour. Equivalent to ofTexture::draw.

        (x, y) is the top-left corner, or the centre after
        ``set_rect_mode(RectMode.CENTER)``, then moved by the anchor (see
        ``set_anchor_percent``), as in oF. The current transform applies. The
        tint multiplies every pixel, so ``set_color(255)`` (the default)
        draws the texture as it is and ``set_color(255, 128)`` at half
        opacity. Drawing an unallocated texture warns and draws nothing.

        Args:
            x: Left (or centre) x.
            y: Top (or centre) y.
            w: Drawn width; defaults to the texture's width.
            h: Drawn height; defaults to the texture's height.

        Raises:
            RuntimeError: The texture was made in a window that has closed.
        """
        r = _state.renderer
        if self._renderer is not r:
            self._unusable("draw")
            return
        if w is None:
            w = self.width
        if h is None:
            h = self.height
        if r.open_batch != TEX or r.open_texture is not self:
            r.open_segment(TEX, self)
        s = r.style
        if s.rect_mode == RectMode.CENTER:
            x -= w * 0.5
            y -= h * 0.5
        anchor = self._anchor
        if anchor is not None:
            ax, ay, percent = anchor
            if percent:
                x -= ax * w
                y -= ay * h
            else:
                x -= ax
                y -= ay
        r.instances.extend((*r.matrix, x, y, x + w, y + h, *self._uv, *s._rgba, 0.0, 0.0))

    def _unusable(self, call: str) -> None:
        if self._image is not None:
            raise RuntimeError(
                f"Texture.{call}(): this texture belongs to a window that has closed; "
                "create textures in App.setup"
            )
        warnings.warn(
            f"Texture.{call}(): the texture is not allocated; call allocate() or load_data() first",
            RuntimeWarning,
            stacklevel=3,
        )

    def set_anchor_percent(self, x_pct: float, y_pct: float) -> None:
        """Draws from a fraction of the drawn size. Equivalent to ofTexture::setAnchorPercent.

        ``set_anchor_percent(0.5, 0.5)`` centres the texture on (x, y).

        Args:
            x_pct: Fraction of the drawn width, from the left.
            y_pct: Fraction of the drawn height, from the top.
        """
        self._anchor = (float(x_pct), float(y_pct), True)

    def set_anchor_point(self, x: float, y: float) -> None:
        """Draws from an offset in points. Equivalent to ofTexture::setAnchorPoint.

        Args:
            x: Offset from the left edge.
            y: Offset from the top edge.
        """
        self._anchor = (float(x), float(y), False)

    def reset_anchor(self) -> None:
        """Draws from the top-left corner again. Equivalent to ofTexture::resetAnchor."""
        self._anchor = None

    def release(self) -> None:
        """Frees the texture's GPU storage and its cached pipelines. Equivalent to ofTexture::clear.

        Draws of it made earlier in the frame are kept. The texture can be
        allocated again afterwards. Textures are also released when garbage
        collected, and with their window.
        """
        if self._image is None:
            return
        r = self._renderer
        if r is _state.renderer:  # otherwise the window closed and took the image with it
            r.release_owner(self)
            r.ctx.release(self._image)
        self._image = None
        self._renderer = None
        self.width = self.height = 0

    def __del__(self) -> None:
        try:
            if self._image is not None and self._renderer is _state.renderer:
                self.release()
        except Exception:  # never raise from a finaliser (at exit, say)
            pass
