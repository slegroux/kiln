"""Image: pixels loaded from a file, kept in memory and on the GPU."""

import warnings
from os import PathLike

import numpy as np
from PIL import Image as _PILImage

from kiln import _state
from kiln.graphics.texture import _SKIP, Texture, TextureFormat, _check_pixels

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
    """Saves the frame drawn so far to an image file.

    Draws made so far this frame are rendered first. The file has the
    framebuffer's pixels, so at a pixel ratio of 2 it is twice the window's
    size in points. With ``window.fx`` set, it is the frame with the effects
    applied, as shown. Inside ``with fbo:`` it saves the Fbo instead
    (its pixels, float values clipped to 0-1), as drawn so far and without the
    Fbo's own ``fx``, which run when the block ends. The format comes from the
    extension.

    Over a transparent background (``clear(0)``) the file has straight
    alpha: an anti-aliased white circle is white at its edge, not darker.
    This holds when everything was drawn with ``Blend.ALPHA`` after the
    last clear; a frame with ``Blend.REPLACE`` pixels, or other blend
    modes over a coloured transparent background, is saved as stored. To
    be sure of a transparent capture, draw into an Fbo and save that.
    Over a background that is not opaque, getting straight alpha costs a
    pass over the frame, about 70 ms at 1920 by 1080: a sketch that saves
    every frame should use an opaque background, or an Fbo.

    Args:
        path: The file to write, e.g. ``"frame.png"``.

    Returns:
        True if it was written; False, with a warning, if it couldn't be.

    Raises:
        RuntimeError: No sketch is running.
    """
    r = _state.renderer
    fbo = r.current_target
    if fbo is not None:
        return _save_pixels(path, fbo.read(), "save_screen()")
    r.flush()
    return _save_pixels(path, r.read_pixels(), "save_screen()")


class Image:
    """A picture loaded from a file, kept in memory and drawn as a Texture.

    ``load`` reads PNG, JPEG, GIF, BMP, TIFF and anything else Pillow reads.
    The pixels stay in memory, so the image can be drawn in any window: the
    texture is uploaded on the first draw in a window (and again in a new
    window). Drawing is tinted by the current ``tint``. At a pixel
    ratio of 1, an image drawn at its own size on whole-number coordinates is
    pixel exact. Edit ``pixels`` in place and call ``update``, or replace them
    by setting ``pixels``. On a 2x (Retina) display, one image pixel per point means
    each pixel is magnified to 2x2 screen pixels with linear filtering, so
    draw it at half its size to keep it pixel for pixel (see ``Texture``).
    EXIF orientation is ignored: a phone photo loads the way its
    camera stored it, possibly sideways.

        class Sketch(kiln.App):
            def setup(self):
                self.photo = kiln.Image("photo.png")

            def draw(self):
                kiln.tint(255)
                self.photo.draw(10, 10)

    Args:
        path: An image file to load right away, like ``load(path)``.

    Attributes:
        width: Width in pixels, 0 before loading and after ``release``
            (read-only).
        height: Height in pixels, like ``width``.

    See also: ``Texture``, ``images``, ``cutout``.
    """

    def __init__(self, path: str | PathLike | None = None) -> None:
        # (h, w, c) uint8 or float32 with c = 1 (gray), 2, 3 (RGB) or 4 (RGBA), or None.
        self._pixels = None
        self._texture = Texture(format=TextureFormat.RGBA8)
        if path is not None:
            self.load(path)

    def load(self, path: str | PathLike) -> bool:
        """Reads an image file into memory and uploads it.

        A file that can't be read leaves the image as it was and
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
            texture.upload(pixels)

    @property
    def pixels(self) -> np.ndarray:
        """The image's pixels, for reading, editing or replacing.

        Reading gives the image's own array, so edit it in place and call
        ``update`` to show the change: an (h, w, c) array, top row first, with
        c = 1 (gray), 3 (RGB) or 4 (RGBA) for loaded files; uint8 (0-255) or
        float32 (0-1) as it was set. Empty (0, 0, 4) before the image is loaded.

        Setting it stores a copy of an (h, w) or (h, w,
        c) array with c = 1 (gray), 2 (gray, alpha), 3 (RGB) or 4 (RGBA), top
        row first: uint8 values are 0-255; float values are 0-1 and make a float
        image (stored in a ``RGBA32F`` texture, so values may exceed 1). The
        image is uploaded right away when a window is open, so the next
        ``draw`` shows the new pixels, even in the same frame.

        Raises:
            ValueError: A set array has another shape.
            TypeError: A set array is neither uint8 nor floating point.
        """
        if self._pixels is None:
            return np.zeros((0, 0, 4), np.uint8)
        return self._pixels

    @pixels.setter
    def pixels(self, pixels: np.ndarray) -> None:
        pixels = _check_pixels(
            pixels,
            "Image.pixels needs (h, w) or (h, w, 1|2|3|4) pixels, got {}",
            "Image.pixels needs uint8 or float, got {}",
        )
        if pixels.dtype != np.uint8:
            pixels = pixels.astype(np.float32)
        self._pixels = np.array(pixels, order="C", copy=True)
        if _state.window is not None:
            self._upload()

    @staticmethod
    def from_pixels(pixels: np.ndarray) -> "Image":
        """Makes an image from a numpy array.

        Args:
            pixels: As ``Image.pixels`` takes them.

        Returns:
            The new Image.
        """
        image = Image()
        image.pixels = pixels
        return image

    def update(self) -> None:
        """Sends the pixels to the GPU again.

        Call it after editing the array ``pixels`` gives. Draws made earlier
        in the frame keep the old pixels. Without an open window it does
        nothing: the first draw uploads.
        """
        if _state.window is not None:
            self._upload()

    def save(self, path: str | PathLike) -> bool:
        """Writes the image to a file.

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
        """Copies a rectangle of the screen into the image.

        Draws made so far this frame are rendered first, so the grab includes
        them. ``x``, ``y``, ``w`` and ``h`` are in points, the same
        units as drawing, with the origin at the window's top-left, while the
        image has the rectangle's pixels: ``w * pixel_ratio`` wide. Drawing it
        back at ``(x, y, w, h)`` therefore covers what was grabbed, at any pixel
        ratio. The rectangle is clipped to the window. Over a transparent
        background the pixels are straight alpha, as ``save_screen``
        saves them. It grabs the canvas without the effects of ``window.fx``,
        so drawing the grab back does not apply them twice (``save_screen``
        has them).

        Inside ``with fbo:`` it grabs from the Fbo instead, in the
        Fbo's units (one per pixel), so the image is exactly ``w`` x ``h``;
        a float Fbo makes a float image.

        Args:
            x: Left edge in points.
            y: Top edge in points.
            w: Width in points.
            h: Height in points.

        Raises:
            ValueError: The rectangle is empty or outside the window (or Fbo).
            RuntimeError: No sketch is running.
        """
        self.pixels = _state.renderer.read_region(x, y, w, h)

    @property
    def width(self) -> int:
        """Width in pixels, 0 before loading."""
        return 0 if self._pixels is None else self._pixels.shape[1]

    @property
    def height(self) -> int:
        """Height in pixels, 0 before loading."""
        return 0 if self._pixels is None else self._pixels.shape[0]

    @property
    def allocated(self) -> bool:
        """Returns whether the image holds pixels.

        Returns:
            True once loaded.
        """
        return self._pixels is not None

    @property
    def texture(self) -> Texture:
        """Returns the texture the image draws with.

        The texture is uploaded first if the open window doesn't have it yet.

        Returns:
            The image's Texture.
        """
        if self._texture._renderer is not _state.renderer:
            self._upload()
        return self._texture

    def draw(
        self,
        x: float,
        y: float,
        w: float | None = None,
        h: float | None = None,
        *,
        source: tuple[float, float] | tuple[float, float, float, float] | None = None,
    ) -> None:
        """Draws the image, tinted by the current ``tint``.

        (x, y) is the top-left corner, or the centre after ``rect_mode(RectMode.CENTER)``, then
        moved by the anchor. The current transform applies. Drawing an image that isn't loaded
        warns and draws nothing.

        ``source=(sx, sy, sw, sh)`` draws only that part of the image, in image
        pixels; see ``Texture.draw``.

        Args:
            x: Left (or centre) x.
            y: Top (or centre) y.
            w: Drawn width; defaults to the image's width.
            h: Drawn height; defaults to the image's height.
            source: The part to draw, ``(sx, sy)`` or ``(sx, sy, sw, sh)`` in
                image pixels; ``sw`` and ``sh`` default to the drawn size.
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
        texture.draw(x, y, w, h, source=source)

    def _unloaded(self, call: str) -> bool:
        """Warns, naming the Image, if it holds no pixels; returns whether it does not."""
        if self._pixels is not None:
            return False
        warnings.warn(
            f"{'with image' if call == 'with' else f'Image.{call}()'}: the image is not loaded; "
            "call load() first",
            RuntimeWarning,
            stacklevel=3,
        )
        return True

    def release(self) -> None:
        """Frees the image's pixels and its texture.

        Draws of it made earlier in the frame are kept. The texture's GPU
        image goes back to the pool (see ``Texture.release``). Afterwards the
        image is empty (``width`` 0, ``allocated`` False) until it is
        loaded or set again.
        """
        self._pixels = None
        self._texture.release()

    def __enter__(self) -> "Image":
        """Makes ``Mesh.draw`` sample this image until the ``with`` block ends.

        The end of the block restores the previous binding. An image that isn't loaded warns and
        leaves the binding as it was.
        """
        if self._unloaded("with"):
            self._texture._previous_bindings.append(_SKIP)
        else:
            self.texture.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self._texture.__exit__(*exc)

    @property
    def anchor(self) -> tuple[float, float] | None:
        """Where ``draw`` places (x, y), as fractions of the drawn size. See ``Texture.anchor``.

        ``image.anchor = (0.5, 0.5)`` centres the image on (x, y); ``None``
        draws from the top-left corner again. Setting it clears ``anchor_point``.
        """
        return self._texture.anchor

    @anchor.setter
    def anchor(self, fractions: tuple[float, float] | None) -> None:
        self._texture.anchor = fractions

    @property
    def anchor_point(self) -> tuple[float, float] | None:
        """Where ``draw`` places (x, y), as an offset in points. See ``Texture.anchor_point``."""
        return self._texture.anchor_point

    @anchor_point.setter
    def anchor_point(self, offset: tuple[float, float] | None) -> None:
        self._texture.anchor_point = offset
