"""Image: pixels loaded from a file, kept in memory and on the GPU, like oF's ofImage."""

import warnings
from os import PathLike

import numpy as np
from PIL import Image as _PILImage

from kiln import _state
from kiln.graphics.texture import Texture, TextureFormat

# Pillow modes kept as they are; everything else is converted (see _pixels_from_pil).
_KEPT_MODES = {"L": 1, "RGB": 3, "RGBA": 4}


def _gray_to_8_bits(picture: _PILImage.Image) -> np.ndarray:
    """Scales a 16-bit, 32-bit integer or float gray image to (h, w, 1) uint8.

    Pillow's own conversion to 8 bits clips (60000 becomes 255), which turns
    most 16-bit images white. 16-bit values keep their top 8 bits (``>> 8``),
    whatever the image holds. 32-bit integers in the 16-bit range are
    treated the same way, floats in 0-1 are scaled by 255 (Kiln's float
    convention), and anything else is stretched from its minimum to its
    maximum.
    """
    values = np.asarray(picture)
    mode = picture.mode
    if mode.startswith("I;16"):
        gray = values.astype(np.uint16) >> 8
    else:
        lo, hi = values.min(), values.max()
        if mode == "I" and lo >= 0 and hi <= 0xFFFF:
            gray = values.astype(np.int64) >> 8
        elif mode == "F" and lo >= 0 and hi <= 1:
            gray = np.rint(values * 255.0)
        elif hi > lo:
            gray = np.rint((values - float(lo)) * (255.0 / (float(hi) - float(lo))))
        else:
            gray = np.zeros(values.shape)
    return gray.astype(np.uint8).reshape(picture.height, picture.width, 1)


def _pixels_from_pil(picture: _PILImage.Image) -> np.ndarray:
    """Returns a Pillow image as (h, w, 1|3|4) uint8, top row first.

    Gray stays gray (16-bit and float gray scaled to 8 bits, see
    ``_gray_to_8_bits``), RGB stays RGB, and anything with transparency (a
    palette with a transparent colour, gray + alpha) becomes RGBA.
    """
    mode = picture.mode
    if mode in ("I", "F") or mode.startswith("I;16"):
        return _gray_to_8_bits(picture)
    if mode not in _KEPT_MODES:
        if "A" in mode or "a" in mode or "transparency" in picture.info:
            mode = "RGBA"
        elif mode == "1":
            mode = "L"
        else:
            mode = "RGB"
        picture = picture.convert(mode)
    pixels = np.asarray(picture, dtype=np.uint8)
    return pixels.reshape(picture.height, picture.width, _KEPT_MODES[mode]).copy()


def _save_pixels(path, pixels: np.ndarray, who: str) -> bool:
    """Writes (h, w, c) uint8 or float pixels to ``path``; False and a warning on failure."""
    if pixels.dtype != np.uint8:
        pixels = np.clip(np.rint(pixels * 255.0), 0, 255).astype(np.uint8)
    if str(path).lower().endswith((".jpg", ".jpeg")) and pixels.shape[2] in (2, 4):
        pixels = pixels[..., : pixels.shape[2] - 1]  # JPEG has no alpha
    picture = _PILImage.fromarray(pixels[..., 0] if pixels.shape[2] == 1 else pixels)
    try:
        picture.save(path)
    except (OSError, ValueError, KeyError) as error:
        warnings.warn(f"{who}: couldn't write {path!s}: {error}", RuntimeWarning, stacklevel=3)
        return False
    return True


def save_screen(path: str | PathLike) -> bool:
    """Saves the frame drawn so far to an image file. Equivalent to ofSaveScreen.

    Draws made so far this frame are rendered first. The file has the
    framebuffer's pixels, so at a pixel ratio of 2 it is twice the window's
    size in points. Inside ``Fbo.begin``/``end`` it saves the Fbo instead
    (its pixels, float values clipped to 0-1). The format comes from the
    extension.

    Args:
        path: The file to write, e.g. ``"frame.png"``.

    Returns:
        True if it was written; False, with a warning, if it couldn't be.

    Raises:
        RuntimeError: No App is running.
    """
    r = _state.renderer
    fbo = r.current_target
    if fbo is not None:
        return _save_pixels(path, fbo.read_to_pixels(), "save_screen()")
    r.flush()
    return _save_pixels(path, r.read_pixels(), "save_screen()")


class Image:
    """A picture loaded from a file, kept in memory and drawn as a Texture. Equivalent to ofImage.

    ``load`` reads PNG, JPEG, GIF, BMP, TIFF and anything else Pillow reads.
    The pixels stay in memory, so the image can be drawn in any window: the
    texture is uploaded on the first draw in a window (and again in a new
    window). Drawing is tinted by the current colour, as in oF. At a pixel
    ratio of 1, an image drawn at its own size on whole-number coordinates is
    pixel exact. Edit pixels with ``get_pixels`` and ``update``, or replace them
    with ``set_from_pixels``. On a 2x (Retina) display, one image pixel per point means
    each pixel is magnified to 2x2 screen pixels with linear filtering, so
    draw it at half its size to keep it pixel for pixel (see ``Texture``).
    EXIF orientation is ignored, as in oF: a phone photo loads the way its
    camera stored it, possibly sideways.

        class Sketch(kiln.App):
            def setup(self):
                self.photo = kiln.Image("photo.png")

            def draw(self):
                kiln.set_color(255)
                self.photo.draw(10, 10)

    Args:
        path: An image file to load right away, like ``load(path)``.

    Attributes:
        width: Width in pixels, 0 before loading and after ``release``
            (read-only; equivalent to ofImage::getWidth).
        height: Height in pixels, like ``width`` (equivalent to ofImage::getHeight).
    """

    def __init__(self, path: str | PathLike | None = None) -> None:
        # (h, w, c) uint8 or float32 with c = 1 (gray), 2, 3 (RGB) or 4 (RGBA), or None.
        self._pixels = None
        self._texture = Texture(format=TextureFormat.RGBA8)
        if path is not None:
            self.load(path)

    def load(self, path: str | PathLike) -> bool:
        """Reads an image file into memory and uploads it. Equivalent to ofImage::load.

        As in oF, a file that can't be read leaves the image as it was and
        returns False (with a warning) instead of raising.

        Args:
            path: The file to read.

        Returns:
            True if the file was read.
        """
        try:
            with _PILImage.open(path) as picture:
                pixels = _pixels_from_pil(picture)
        except (OSError, ValueError) as error:
            message = f"Image.load(): couldn't read {path!s}: {error}"
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            return False
        self._pixels = pixels
        if _state.window is not None:
            self._upload()
        return True

    def _upload(self) -> None:
        """Sends the pixels to the texture, in the open window."""
        pixels = self._pixels
        if pixels is not None:
            texture = self._texture
            wanted = TextureFormat.RGBA8 if pixels.dtype == np.uint8 else TextureFormat.RGBA32F
            if texture.format != wanted:
                texture.release()
                texture.format = wanted
            texture.load_data(pixels)

    def get_pixels(self) -> np.ndarray:
        """Returns the image's pixels for reading or editing. Equivalent to ofImage::getPixels.

        The array is the image's own, so edit it in place and call ``update``
        to show the change.

        Returns:
            An (h, w, c) array, top row first, with c = 1 (gray), 3 (RGB) or
            4 (RGBA) for loaded files; uint8 (0-255) or float32 (0-1) as it
            was set. Empty (0, 0, 4) before the image is loaded.
        """
        if self._pixels is None:
            return np.zeros((0, 0, 4), np.uint8)
        return self._pixels

    def set_from_pixels(self, pixels: np.ndarray) -> None:
        """Replaces the pixels with a copy of an array. Equivalent to ofImage::setFromPixels.

        The image is uploaded right away when a window is open, so the next
        ``draw`` shows the new pixels, even in the same frame.

        Args:
            pixels: An (h, w) or (h, w, c) array with c = 1 (gray), 2 (gray,
                alpha), 3 (RGB) or 4 (RGBA), top row first. uint8 values are
                0-255; float values are 0-1 and make a float image (stored in
                a ``RGBA32F`` texture, so values may exceed 1).

        Raises:
            ValueError: The array has another shape.
            TypeError: The array is neither uint8 nor floating point.
        """
        pixels = np.asarray(pixels)
        if pixels.ndim == 2:
            pixels = pixels[:, :, None]
        if pixels.ndim != 3 or pixels.shape[2] not in (1, 2, 3, 4) or 0 in pixels.shape:
            raise ValueError(
                f"set_from_pixels() needs (h, w) or (h, w, 1|2|3|4) pixels, got {pixels.shape}"
            )
        if pixels.dtype != np.uint8:
            if not np.issubdtype(pixels.dtype, np.floating):
                raise TypeError(f"set_from_pixels() needs uint8 or float, got {pixels.dtype}")
            pixels = pixels.astype(np.float32)
        self._pixels = np.array(pixels, order="C", copy=True)
        if _state.window is not None:
            self._upload()

    @staticmethod
    def from_pixels(pixels: np.ndarray) -> "Image":
        """Makes an image from a numpy array. Kiln-specific, no oF equivalent.

        oF builds one with ``allocate`` and ``setFromPixels``.

        Args:
            pixels: As for ``set_from_pixels``.

        Returns:
            The new Image.
        """
        image = Image()
        image.set_from_pixels(pixels)
        return image

    def update(self) -> None:
        """Sends the pixels to the GPU again. Equivalent to ofImage::update.

        Call it after editing the array from ``get_pixels``. Draws made earlier
        in the frame keep the old pixels. Without an open window it does
        nothing: the first draw uploads.
        """
        if _state.window is not None:
            self._upload()

    def save(self, path: str | PathLike) -> bool:
        """Writes the image to a file. Equivalent to ofImage::save.

        The format comes from the extension (PNG, JPEG, BMP, TIFF, ...). Float
        pixels are saved as 8 bits (0-1 becomes 0-255). JPEG has no alpha, so
        it is dropped.

        Args:
            path: The file to write.

        Returns:
            True if it was written; False, with a warning, for an empty image
            or a file Pillow can't write.
        """
        if self._pixels is None:
            warnings.warn("Image.save(): the image is not loaded", RuntimeWarning, stacklevel=2)
            return False
        return _save_pixels(path, self._pixels, "Image.save()")

    def grab_screen(self, x: float, y: float, w: float, h: float) -> None:
        """Copies a rectangle of the screen into the image. Equivalent to ofImage::grabScreen.

        Draws made so far this frame are rendered first, so the grab includes
        them. Unlike oF, ``x``, ``y``, ``w`` and ``h`` are in points, the same
        units as drawing, with the origin at the window's top-left, while the
        image has the rectangle's pixels: ``w * pixel_ratio`` wide. Drawing it
        back at ``(x, y, w, h)`` therefore covers what was grabbed, at any pixel
        ratio. The rectangle is clipped to the window.

        Inside ``Fbo.begin``/``end`` it grabs from the Fbo instead, in the
        Fbo's units (one per pixel), so the image is exactly ``w`` x ``h``;
        a float Fbo makes a float image.

        Args:
            x: Left edge in points.
            y: Top edge in points.
            w: Width in points.
            h: Height in points.

        Raises:
            ValueError: The rectangle is empty or outside the window (or Fbo).
            RuntimeError: No App is running.
        """
        self.set_from_pixels(_state.renderer.read_region(x, y, w, h))

    @property
    def width(self) -> int:
        """Width in pixels, 0 before loading. Equivalent to ofImage::getWidth."""
        return 0 if self._pixels is None else self._pixels.shape[1]

    @property
    def height(self) -> int:
        """Height in pixels, 0 before loading. Equivalent to ofImage::getHeight."""
        return 0 if self._pixels is None else self._pixels.shape[0]

    def is_allocated(self) -> bool:
        """Returns whether the image holds pixels. Equivalent to ofImage::isAllocated.

        Returns:
            True once loaded.
        """
        return self._pixels is not None

    def get_texture(self) -> Texture:
        """Returns the texture the image draws with. Equivalent to ofImage::getTexture.

        The texture is uploaded first if the open window doesn't have it yet.

        Returns:
            The image's Texture.
        """
        if self._texture._renderer is not _state.renderer:
            self._upload()
        return self._texture

    def draw(self, x: float, y: float, w: float | None = None, h: float | None = None) -> None:
        """Draws the image, tinted by the current colour. Equivalent to ofImage::draw.

        (x, y) is the top-left corner, or the centre after
        ``set_rect_mode(RectMode.CENTER)``, then moved by the anchor, as in
        oF. The current transform applies. Drawing an image that isn't loaded
        warns and draws nothing, as in oF.

        Args:
            x: Left (or centre) x.
            y: Top (or centre) y.
            w: Drawn width; defaults to the image's width.
            h: Drawn height; defaults to the image's height.
        """
        texture = self._texture
        if texture._renderer is not _state.renderer:  # the first draw in this window
            if self._pixels is None:
                warnings.warn(
                    "Image.draw(): the image is not loaded; call load() first",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return
            self._upload()
        texture.draw(x, y, w, h)

    def draw_subsection(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        sx: float,
        sy: float,
        sw: float | None = None,
        sh: float | None = None,
    ) -> None:
        """Draws part of the image. Equivalent to ofImage::drawSubsection.

        See ``Texture.draw_subsection``; (sx, sy, sw, sh) are in image pixels.

        Args:
            x: Left (or centre) x.
            y: Top (or centre) y.
            w: Drawn width.
            h: Drawn height.
            sx: Left edge of the section, in image pixels.
            sy: Top edge of the section.
            sw: Section width; defaults to ``w``.
            sh: Section height; defaults to ``h``.
        """
        texture = self._texture
        if texture._renderer is not _state.renderer:
            if self._pixels is None:
                warnings.warn(
                    "Image.draw_subsection(): the image is not loaded; call load() first",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return
            self._upload()
        texture.draw_subsection(x, y, w, h, sx, sy, sw, sh)

    def bind(self) -> None:
        """Makes ``Mesh.draw`` sample this image. Equivalent to ofImage::bind.

        See ``Texture.bind``. ``with image:`` binds, then restores the previous binding.
        Binding an image that isn't loaded warns and leaves the binding as it was.
        """
        if self._unloaded("bind"):
            return
        self.get_texture().bind()

    def _unloaded(self, call: str) -> bool:
        """Warns, naming the Image, if it holds no pixels; returns whether it does not."""
        if self._pixels is not None:
            return False
        warnings.warn(
            f"Image.{call}(): the image is not loaded; call load() first",
            RuntimeWarning,
            stacklevel=3,
        )
        return True

    def release(self) -> None:
        """Frees the image's pixels and its texture. Equivalent to ofImage::clear.

        Draws of it made earlier in the frame are kept. The texture's GPU
        image goes back to the pool (see ``Texture.release``). Afterwards the
        image is empty (``width`` 0, ``is_allocated`` False) until it is
        loaded or set again.
        """
        self._pixels = None
        self._texture.release()

    def unbind(self) -> None:
        """Stops texturing meshes with this image. Equivalent to ofImage::unbind."""
        self._texture.unbind()

    def __enter__(self) -> "Image":
        if not self._unloaded("bind"):
            self.get_texture().__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self._texture.__exit__(*exc)

    def set_anchor_percent(self, x_pct: float, y_pct: float) -> None:
        """Draws from a fraction of the drawn size. Equivalent to ofImage::setAnchorPercent.

        ``set_anchor_percent(0.5, 0.5)`` centres the image on (x, y).

        Args:
            x_pct: Fraction of the drawn width, from the left.
            y_pct: Fraction of the drawn height, from the top.
        """
        self._texture.set_anchor_percent(x_pct, y_pct)

    def set_anchor_point(self, x: float, y: float) -> None:
        """Draws from an offset in points. Equivalent to ofImage::setAnchorPoint.

        Args:
            x: Offset from the left edge.
            y: Offset from the top edge.
        """
        self._texture.set_anchor_point(x, y)

    def reset_anchor(self) -> None:
        """Draws from the top-left corner again. Equivalent to ofImage::resetAnchor."""
        self._texture.reset_anchor()
