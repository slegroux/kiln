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
    most 16-bit images white. As FreeImage does for oF, 16-bit values keep
    their top 8 bits (``>> 8``). 32-bit integers in the 16-bit range are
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


class Image:
    """A picture loaded from a file, kept in memory and drawn as a Texture. Equivalent to ofImage.

    ``load`` reads PNG, JPEG, GIF, BMP, TIFF and anything else Pillow reads.
    The pixels stay in memory, so the image can be drawn in any window: the
    texture is uploaded on the first draw in a window (and again in a new
    window). Drawing is tinted by the current colour, as in oF. At a pixel
    ratio of 1, an image drawn at its own size on whole-number coordinates is
    pixel exact. On a 2x (Retina) display, one image pixel per point means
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
    """

    def __init__(self, path: str | PathLike | None = None) -> None:
        # (h, w, c) uint8 with c = 1 (gray), 3 (RGB) or 4 (RGBA), or None.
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
        if self._pixels is not None:
            self._texture.load_data(self._pixels)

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

    def bind(self) -> None:
        """Makes ``Mesh.draw`` sample this image. Equivalent to ofImage::bind.

        See ``Texture.bind``. ``with image:`` binds and unbinds for you.
        """
        self.get_texture().bind()

    def unbind(self) -> None:
        """Stops texturing meshes with this image. Equivalent to ofImage::unbind."""
        self._texture.unbind()

    def __enter__(self) -> "Image":
        self.bind()
        return self

    def __exit__(self, *exc) -> None:
        self.unbind()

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
