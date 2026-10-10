"""Fbo: an offscreen image you draw into and then use as a texture, like oF's ofFbo."""

import numpy as np

from kiln import _state
from kiln.graphics import clear as _clear
from kiln.graphics.texture import _DTYPE, _ZENGL_FORMAT, Texture, TextureFormat, _rgba


class _FboTexture(Texture):
    """The texture view of an Fbo's pixels, returned by ``Fbo.get_texture``.

    It draws like any Texture. The pixels belong to the Fbo: allocating or
    releasing the texture allocates or releases the Fbo, and ``load_data``
    writes into the Fbo (same size only). Fbo images are stored bottom row
    first, as GL renders them, so the texture coordinates are flipped and
    pixel transfers flip rows.
    """

    def __init__(self, fbo) -> None:
        super().__init__()
        self._fbo = fbo  # keeps the Fbo (and so its image) alive while the texture lives

    def allocate(
        self, width: int, height: int, format: TextureFormat = TextureFormat.RGBA8
    ) -> None:
        """Allocates the Fbo this texture belongs to. See ``Fbo.allocate``."""
        self._fbo.allocate(width, height, format)

    def load_data(self, pixels: np.ndarray) -> None:
        """Writes pixels into the Fbo, top row first. Equivalent to ofTexture::loadData.

        Args:
            pixels: An array as ``Texture.load_data`` takes, of the Fbo's size.

        Raises:
            ValueError: The pixels are another size than the Fbo, or the array
                has another shape.
            TypeError: The array is neither uint8 nor floating point.
            RuntimeError: The Fbo is not allocated in the running App.
        """
        fbo = self._fbo
        data = _rgba(pixels, self.format)
        h, w = data.shape[:2]
        fbo._check_usable("get_texture().load_data")
        if (w, h) != (fbo.width, fbo.height):
            raise ValueError(
                f"load_data() into an Fbo's texture needs {fbo.width}x{fbo.height} pixels, "
                f"got {w}x{h}; allocate the Fbo at the new size first"
            )
        fbo._flush_if_used()
        self._slot.image.write(np.ascontiguousarray(data[::-1]), size=(w, h), offset=(0, 0))

    def read_to_pixels(self) -> np.ndarray:
        """Returns the Fbo's pixels. See ``Fbo.read_to_pixels``."""
        return self._fbo.read_to_pixels()

    def _reconfigure(self, sampler: dict, mipmaps: bool) -> None:
        """Changes the filters or wrap modes in place: an Fbo keeps its exact-size image.

        Raises:
            ValueError: Mipmaps were asked for (see ``Fbo``).
        """
        if mipmaps:
            raise ValueError(
                "an Fbo's texture has no mipmaps: Kiln would have to rebuild them after every "
                "pass. Allocate the Fbo at the size you draw it, or copy it once into a "
                "Texture with mipmaps (texture.load_data(fbo.read_to_pixels()))"
            )
        new = {**self._sampler, **sampler}
        if new == self._sampler:
            return
        self._sampler = new
        fbo = self._fbo
        if fbo.is_allocated():
            fbo._resample()

    def release(self) -> None:
        """Releases the Fbo this texture belongs to. See ``Fbo.release``."""
        self._fbo.release()

    def __del__(self) -> None:
        pass  # the Fbo owns the image


class Fbo:
    """An offscreen image to draw into, then draw or sample. Equivalent to ofFbo.

    Draw into it between ``begin()`` and ``end()``, or in a ``with fbo:``
    block, then show it with ``draw`` or use ``get_texture()`` anywhere a
    Texture goes. Drawing into an Fbo and drawing it to the screen in the
    same frame just works, in the order you wrote it.

        fbo = kiln.Fbo(200, 200)          # in setup
        with fbo:                          # in draw (or update, or setup)
            kiln.clear(0)
            kiln.draw_circle(100, 100, 80)
        fbo.draw(0, 0)
        fbo.draw(200, 0, 100, 100)         # reuse it, scaled

    Inside the Fbo, the origin is its top-left corner, y points down and one
    unit is one of its pixels, whatever the window's pixel ratio: a 200 x 200
    Fbo is 200 x 200 pixels on any display, and ``read_to_pixels`` returns
    exactly that. ``draw`` defaults to its size in points, so on a 2x display
    it is magnified like a Texture; allocate it at twice the size and draw it
    at half size for Retina-crisp results.

    An Fbo keeps its pixels until you clear them: the automatic background
    clears only the window. ``clear``, ``background`` and ``clear_alpha``
    inside ``begin``/``end`` apply to the Fbo, in order with your draws; a
    new Fbo starts transparent black.

    Drawing an Fbo into itself raises ``ValueError``: GPUs can't read and
    write one image at once. For feedback effects use two Fbos and swap them
    each frame (ping-pong). The same goes for binding its texture to a
    Mesh drawn into it.

    Its texture takes ``set_texture_min_mag_filter`` and
    ``set_texture_wrap`` like any Texture (``NEAREST`` for crisp pixels,
    ``REPEAT`` to tile with ``draw_subsection`` or mesh texture
    coordinates), but not mipmaps, which raise ``ValueError``. Inside
    ``begin``/``end``, ``Image.grab_screen`` and ``kiln.save_screen`` read
    the Fbo rather than the window, in its pixels.

    Args:
        width: Width in pixels; with ``height``, allocates right away.
        height: Height in pixels.
        format: How the pixels are stored. ``RGBA16F`` and ``RGBA32F`` keep
            values outside 0-1 (glow accumulation, simulations).

    Attributes:
        width: Width in pixels, 0 until allocated and after ``release``.
        height: Height in pixels, like ``width``.
        format: The TextureFormat.
    """

    def __init__(
        self, width: int = 0, height: int = 0, format: TextureFormat = TextureFormat.RGBA8
    ) -> None:
        # The pooled exact-size image (a renderer.TextureSlot), or None. The
        # slot owns the pipelines that draw into it, so they outlive the Fbo
        # and serve the next Fbo of the same size and format.
        self._slot = None
        self._renderer = None
        self.width = 0
        self.height = 0
        self.format = TextureFormat(format)
        self._texture = _FboTexture(self)
        if width and height:
            self.allocate(width, height, format)

    def allocate(
        self, width: int, height: int, format: TextureFormat = TextureFormat.RGBA8
    ) -> None:
        """Creates (or recreates) the Fbo's image, transparent black. Equivalent to ofFbo::allocate.

        Args:
            width: Width in pixels, at least 1.
            height: Height in pixels, at least 1.
            format: How the pixels are stored.

        Raises:
            ValueError: A size below 1.
            RuntimeError: No App is running, or the Fbo is being drawn into.
        """
        width, height = int(width), int(height)
        if width < 1 or height < 1:
            raise ValueError(f"Fbo.allocate() needs at least 1x1 pixels, got {width}x{height}")
        format = TextureFormat(format)
        renderer = _state.renderer
        pool = renderer.textures  # NOT_RUNNING raises a RuntimeError that says what to do
        texture = self._texture
        was_bound = renderer.bound_texture is texture
        self.release()  # clears a binding; allocating again keeps it
        slot, _ = pool.acquire(width, height, _ZENGL_FORMAT[format], texture._sampler, exact=True)
        slot.image.clear_value = (0.0, 0.0, 0.0, 0.0)
        slot.image.clear()
        self._slot, self._renderer = slot, renderer
        self.width, self.height, self.format = width, height, format
        texture._slot, texture._renderer = slot, renderer
        texture.width, texture.height, texture.format = width, height, format
        # Rows are stored bottom first: the top-left corner samples v = 1.
        texture._uv = (0.0, 1.0, 1.0, 0.0)
        # Negative: the image is exactly the Fbo, so the sampler clamps or wraps by itself.
        texture._uv_max = (-1.0, -1.0)
        if was_bound:
            renderer.bound_texture = texture

    def _resample(self) -> None:
        """Applies the texture's new sampler to the Fbo's image, keeping its pixels.

        Pipelines bake the sampler in, so the ones that sample the image are
        dropped (after rendering draws already made); the ones that draw into
        it don't sample it and stay.
        """
        self._flush_if_used()
        slot, sampler = self._slot, self._texture._sampler
        size, zformat, _, levels = slot.key
        slot.sampler = dict(sampler)
        slot.key = (size, zformat, tuple(sorted(sampler.items())), levels)
        k = slot._key
        self._renderer.pipelines.release_where(lambda key: key[3] == k)

    def is_allocated(self) -> bool:
        """Returns whether the Fbo can be drawn into. Equivalent to ofFbo::isAllocated.

        Returns:
            True once allocated, until released or its window closes.
        """
        return self._slot is not None and self._renderer is _state.renderer

    def _check_usable(self, call: str) -> None:
        r = _state.renderer
        if self._renderer is r and self._slot is not None:
            return
        if r is _state.NOT_RUNNING:
            r.ctx  # noqa: B018 (raises the "need a running App" RuntimeError)
        if self._slot is not None:
            raise RuntimeError(
                f"Fbo.{call}(): this Fbo belongs to a window that has closed; "
                "create Fbos in App.setup"
            )
        raise RuntimeError(f"Fbo.{call}(): the Fbo is not allocated; call allocate() first")

    def _in_use_as_target(self) -> bool:
        r = self._renderer
        return r is not None and (
            r.current_target is self or any(entry[0] is self for entry in r.target_stack)
        )

    def _flush_if_used(self) -> None:
        """Renders pending draws that draw into or sample this Fbo."""
        r = self._renderer
        r.flush_if_used(self)
        r.flush_if_used(self._texture)

    def begin(self) -> None:
        """Starts drawing into the Fbo. Equivalent to ofFbo::begin.

        Until ``end()``, every draw goes to the Fbo, with its own coordinates:
        the origin at its top-left corner, y down, one unit per Fbo pixel. The
        transform starts from identity, as ``ofFbo::begin`` sets up the
        screen, and ``end`` brings back the transform and style from before.
        Calls nest: begin another Fbo inside, and its ``end`` returns here.
        ``with fbo:`` does the same and ends it even if the block raises.

        Raises:
            RuntimeError: The Fbo is not allocated, or no App is running.
        """
        self._check_usable("begin")
        self._renderer.begin_target(self)

    def end(self) -> None:
        """Stops drawing into the Fbo, back to the previous target. Equivalent to ofFbo::end.

        Raises:
            RuntimeError: This Fbo is not the one begun last.
        """
        r = _state.renderer
        if self._renderer is not r:
            self._check_usable("end")
        r.end_target(self)

    def __enter__(self) -> "Fbo":
        self.begin()
        return self

    def __exit__(self, *exc) -> None:
        self.end()

    def clear(
        self,
        r: float = 0,
        g: float | None = None,
        b: float | None = None,
        a: float | None = None,
    ) -> None:
        """Clears the Fbo's pixels, in order with the draws around it.

        Equivalent to ofFbo::clearColorBuffer (oF's ``ofFbo::clear`` frees
        the storage; that is ``release`` here). Takes the arguments of
        ``kiln.clear``, so ``fbo.clear()`` clears to transparent black and
        ``fbo.clear(255, 0, 0)`` to opaque red. Works with or without
        ``begin``.

        Args:
            r: Red (0-255), or the gray level when ``g`` and ``b`` are omitted,
                or an iterable (r, g, b[, a]).
            g: Green, or the alpha of ``clear(gray, alpha)``.
            b: Blue.
            a: Alpha, as in ``kiln.clear``.

        Raises:
            RuntimeError: The Fbo is not allocated, or no App is running.
        """
        with self:
            _clear(r, g, b, a)

    def draw(self, x: float, y: float, w: float | None = None, h: float | None = None) -> None:
        """Draws the Fbo's pixels as a textured quad. Equivalent to ofFbo::draw.

        It draws like ``Texture.draw``: tinted by the current colour, placed
        by ``RectMode``, and transformed; ``w`` and ``h`` default to the Fbo's
        size, in points.

        Args:
            x: Left (or centre) x.
            y: Top (or centre) y.
            w: Drawn width.
            h: Drawn height.

        Raises:
            ValueError: The Fbo is the one being drawn into (a feedback loop).
            RuntimeError: No App is running, or the Fbo's window has closed.
        """
        self._texture.draw(x, y, w, h)

    def get_texture(self) -> Texture:
        """Returns the Fbo's pixels as a Texture. Equivalent to ofFbo::getTexture.

        The same object every time, and it stays valid when the Fbo is
        allocated again. It draws, and can be bound, like any Texture, and
        always shows the Fbo's current pixels.

        Returns:
            The Fbo's Texture.
        """
        return self._texture

    def read_to_pixels(self) -> np.ndarray:
        """Returns the Fbo's pixels, top row first. Equivalent to ofFbo::readToPixels.

        Draws into the Fbo made earlier in the frame are rendered first.

        Returns:
            An (height, width, 4) RGBA array: uint8 (0-255) for ``RGBA8``,
            float32 for the float formats, with values outside 0-1 kept.

        Raises:
            RuntimeError: The Fbo is not allocated, or no App is running.
        """
        self._check_usable("read_to_pixels")
        self._flush_if_used()
        w, h = self.width, self.height
        data = self._slot.image.read(size=(w, h), offset=(0, 0))
        return np.frombuffer(data, dtype=_DTYPE[self.format]).reshape(h, w, 4)[::-1].copy()

    def release(self) -> None:
        """Frees the Fbo's image. Equivalent to ofFbo::clear.

        Draws made earlier in the frame that use it are kept. Like a
        Texture's, the image goes back to a pool, with its pipelines, for the
        next Fbo of the same size and format, so creating Fbos often is
        cheap. Fbos are also released when garbage collected, and with their
        window. The Fbo can be allocated again afterwards.

        Raises:
            RuntimeError: The Fbo is being drawn into (between begin and end).
        """
        slot = self._slot
        if slot is None:
            return
        r = self._renderer
        if r is _state.renderer:  # otherwise the window closed and took the image with it
            if self._in_use_as_target():
                raise RuntimeError("Fbo.release(): the Fbo is being drawn into; call end() first")
            self._flush_if_used()
            if r.bound_texture is self._texture:
                r.bound_texture = None
            r.textures.release(slot)
        self._slot = self._renderer = None
        self.width = self.height = 0
        texture = self._texture
        texture._slot = texture._renderer = None
        texture.width = texture.height = 0

    def __del__(self) -> None:
        try:
            slot = self._slot
            if slot is not None and self._renderer is _state.renderer:
                # No GL calls in a finaliser: the pool takes the image back at the
                # next frame start (a collected Fbo has no pending draws).
                self._renderer.textures.release_later(slot)
        except Exception:  # never raise from a finaliser (at exit, say)
            pass
