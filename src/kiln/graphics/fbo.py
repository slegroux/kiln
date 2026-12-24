# pyright: reportOptionalMemberAccess=false
# Typing debt: an Fbo's slot and renderer are None until it is first drawn into, and after release;
# the code reads them only once they are set.
"""Fbo: an offscreen image you draw into and then use as a texture."""

import warnings
import weakref

import numpy as np

from kiln import _state
from kiln.graphics import clear as _clear
from kiln.graphics.post import PostChain, check_effects
from kiln.graphics.renderer import premultiply_rgba8, unpremultiply_rgba8
from kiln.graphics.texture import (
    _DEFAULT_SAMPLER,
    _DTYPE,
    _ZENGL_FORMAT,
    Texture,
    TextureFormat,
    TextureFormatValue,
    _release_on_collect,
    _rgba,
)


class _FboTexture(Texture):
    """The texture view of an Fbo's pixels, returned by ``Fbo.texture``.

    It draws like any Texture. The pixels belong to the Fbo: allocating or
    releasing the texture allocates or releases the Fbo, and ``upload``
    writes into the Fbo (same size only). Fbo images are stored bottom row
    first, as GL renders them, so the texture coordinates are flipped and
    pixel transfers flip rows. Its pixels are premultiplied colour, which the
    shaders that sample it account for.

    Its state (image, size, sampler, anchor) is the Fbo's, read through
    properties, so a view made again after the last one was dropped is the
    same texture. The view keeps the Fbo alive; the Fbo holds the view only
    weakly, so the two form no reference cycle and a dropped Fbo is freed at
    once, by reference counting.
    """

    # Whether its pixels are premultiplied is the slot's flag (Fbo.allocate sets it),
    # read by the built-in shaders and by materials alike.
    # Rows are stored bottom first: the top-left corner samples v = 1.
    _uv = (0.0, 1.0, 1.0, 0.0)
    # Negative: the image is exactly the Fbo, so the sampler clamps or wraps by itself.
    _uv_max = (-1.0, -1.0)
    _mipmaps = False
    _who, _noun, _allocate = "Fbo", "Fbo", "allocate()"

    def __init__(self, fbo) -> None:
        # Not Texture.__init__: every other attribute is the Fbo's (see the properties).
        self._fbo = fbo  # keeps the Fbo (and so its image) alive while the texture lives
        self._previous_bindings = []

    _slot = property(lambda self: self._fbo._slot)
    _renderer = property(lambda self: self._fbo._renderer)
    width = property(lambda self: self._fbo.width)
    height = property(lambda self: self._fbo.height)
    format = property(lambda self: self._fbo.format)

    @property
    def _sampler(self) -> dict:
        return self._fbo._sampler

    @_sampler.setter
    def _sampler(self, sampler: dict) -> None:
        self._fbo._sampler = sampler

    @property
    def _anchor(self):
        return self._fbo._anchor

    @_anchor.setter
    def _anchor(self, anchor) -> None:
        self._fbo._anchor = anchor

    def allocate(
        self,
        width: int,
        height: int,
        format: TextureFormat | TextureFormatValue = TextureFormat.RGBA8,
    ) -> None:
        """Allocates the Fbo this texture belongs to. See ``Fbo.allocate``."""
        self._fbo.allocate(width, height, format)

    def upload(self, pixels: np.ndarray) -> None:
        """Writes pixels into the Fbo, top row first.

        Straight-alpha pixels, as for any texture: an ``RGBA8`` Fbo stores
        them premultiplied, so ``read`` gives them back (within
        rounding at low alpha). A float Fbo stores them as given.

        Args:
            pixels: An array as ``Texture.upload`` takes, of the Fbo's size.

        Raises:
            ValueError: The pixels are another size than the Fbo, or the array
                has another shape.
            TypeError: The array is neither uint8 nor floating point.
            RuntimeError: The Fbo is not allocated in the running App.
        """
        fbo = self._fbo
        data = _rgba(pixels, self.format)
        h, w = data.shape[:2]
        fbo._check_usable("texture.upload")
        if (w, h) != (fbo.width, fbo.height):
            raise ValueError(
                f"upload() into an Fbo's texture needs {fbo.width}x{fbo.height} pixels, "
                f"got {w}x{h}; allocate the Fbo at the new size first"
            )
        fbo._flush_if_used()
        if data.dtype == np.uint8:
            data = premultiply_rgba8(data)
        fbo._draw.image.write(np.ascontiguousarray(data[::-1]), size=(w, h), offset=(0, 0))
        if fbo._fx:  # the pixels are the Fbo's own: the effects see them as a finished block
            fbo._renderer.queue_fbo_post(fbo)

    def read(self) -> np.ndarray:
        """Returns the Fbo's pixels. See ``Fbo.read``."""
        return self._fbo.read()

    def _reconfigure(self, sampler: dict, mipmaps: bool) -> None:
        """Changes the filters or wrap modes in place: an Fbo keeps its exact-size image.

        Raises:
            ValueError: Mipmaps were asked for (see ``Fbo``).
        """
        if mipmaps:
            raise ValueError(
                "an Fbo's texture has no mipmaps: Kiln would have to rebuild them after every "
                "pass. Allocate the Fbo at the size you draw it, or copy it once into a "
                "Texture with mipmaps (texture.upload(fbo.read()))"
            )
        fbo = self._fbo
        new = {**fbo._sampler, **sampler}
        if new == fbo._sampler:
            return
        fbo._sampler = new
        if fbo.allocated:
            fbo._resample()

    def release(self) -> None:
        """Releases the Fbo this texture belongs to. See ``Fbo.release``."""
        self._fbo.release()

    def __del__(self) -> None:
        pass  # the Fbo owns the image


def _label(call: str) -> str:
    """How an error names the call: ``with fbo`` or ``Fbo.read()``."""
    return "with fbo" if call == "with" else f"Fbo.{call}()"


class Fbo:
    """An offscreen image to draw into, then draw or sample.

    Draw into it in a ``with fbo:`` block, then show it with ``draw`` or use ``texture`` anywhere a
    Texture goes. Drawing into an Fbo and drawing it to the screen in the
    same frame just works, in the order you wrote it.

        fbo = kiln.Fbo(200, 200)          # in setup
        with fbo:                          # in draw (or update, or setup)
            kiln.clear(0)
            kiln.circle(100, 100, 80)
        fbo.draw(0, 0)
        fbo.draw(200, 0, 100, 100)         # reuse it, scaled

    Inside the Fbo, the origin is its top-left corner, y points down and one
    unit is one of its pixels, whatever the window's pixel ratio: a 200 x 200
    Fbo is 200 x 200 pixels on any display, and ``read`` returns
    exactly that. ``draw`` defaults to its size in points, so on a 2x display
    it is magnified like a Texture; allocate it at ``kiln.window.pixel_size``
    and draw it at ``kiln.window.size`` for Retina-crisp results.

    An Fbo keeps its pixels until you clear them: the automatic background
    clears only the window. ``clear``, ``background`` and ``clear_alpha``
    inside ``with fbo:`` apply to the Fbo, in order with your draws; a
    new Fbo starts transparent black.

    Blended drawing stores premultiplied colour (colour times alpha) in the
    Fbo, which is what blending computes. Kiln knows, so a semi-transparent
    shape drawn into a transparent Fbo looks the same once the Fbo is drawn
    as drawn directly, and ``read`` of an ``RGBA8`` Fbo returns
    straight alpha, ready for a PNG. Float Fbos read back their stored,
    premultiplied values. For data rather than pictures (simulations), keep
    alpha at 255 or draw with ``Blend.REPLACE``, which stores and copies
    values unchanged on the GPU. Reading an ``RGBA8`` Fbo back always
    un-premultiplies, so to read four independent 8-bit values per pixel keep
    alpha at 255, or use a float Fbo, which reads back exactly what it stores.

    Drawing an Fbo into itself raises ``ValueError``: GPUs can't read and
    write one image at once. For a fading trail or a glow set ``fx``
    (``fbo.fx = [kiln.Trails()]``); for any other feedback use two Fbos and swap them
    each frame (ping-pong). The same goes for binding its texture to a
    Mesh drawn into it.

    Its texture takes ``filter`` and
    ``wrap`` like any Texture (``NEAREST`` for crisp pixels,
    ``REPEAT`` to tile with ``draw(source=)`` or mesh texture
    coordinates), but not mipmaps, which raise ``ValueError``. Inside
    ``with fbo:``, ``Image.grab_screen`` and ``kiln.save_screen`` read
    the Fbo rather than the window, in its pixels.

    Args:
        width: Width in pixels; with ``height``, allocates right away.
        height: Height in pixels.
        format: How the pixels are stored. ``RGBA16F`` and ``RGBA32F`` keep
            values outside 0-1 (glow accumulation, simulations). A ``with camera:``
            block drawn into either keeps them at 16 bits a channel.

    Attributes:
        width: Width in pixels, 0 until allocated and after ``release``.
        height: Height in pixels, like ``width``.
        format: The TextureFormat.
        fx: Post effects applied at the end of each ``with fbo:`` block; empty by default.

    See also: ``Texture``, ``Shader``, ``save_screen``, ``Bloom``, ``Trails``.
    """

    def __init__(
        self,
        width: int = 0,
        height: int = 0,
        format: TextureFormat | TextureFormatValue = TextureFormat.RGBA8,
    ) -> None:
        # The pooled exact-size image (a renderer.TextureSlot), or None. The
        # slot owns the pipelines that draw into it, so they outlive the Fbo
        # and serve the next Fbo of the same size and format.
        self._slot = None
        self._renderer = None
        # The image draws go to: _slot, or with effects the canvas (see Renderer2D, "Post
        # effects"); effects (fx) and what they need, all empty or None without fx.
        self._draw = None
        self._fx: list | tuple = ()
        self._canvas = None
        self._post: PostChain | None = None
        self._post_step = 0
        self.width = 0
        self.height = 0
        self.format = TextureFormat(format)
        # The texture's state lives here, so it survives its view (see _FboTexture).
        self._sampler = dict(_DEFAULT_SAMPLER)
        self._anchor = None
        # The view that ``texture`` returns, held weakly: a strong reference would
        # make a cycle (the view holds the Fbo), freed only by the cyclic GC.
        self._texture_ref = None
        if width and height:
            self.allocate(width, height, format)

    def allocate(
        self,
        width: int,
        height: int,
        format: TextureFormat | TextureFormatValue = TextureFormat.RGBA8,
    ) -> None:
        """Creates (or recreates) the Fbo's image, transparent black.

        Args:
            width: Width in pixels, at least 1.
            height: Height in pixels, at least 1.
            format: How the pixels are stored.

        Raises:
            ValueError: A size below 1.
            RuntimeError: No sketch is running, or the Fbo is being drawn into.
        """
        width, height = int(width), int(height)
        if width < 1 or height < 1:
            raise ValueError(f"Fbo.allocate() needs at least 1x1 pixels, got {width}x{height}")
        format = TextureFormat(format)
        renderer = _state.renderer
        pool = renderer.textures  # NOT_RUNNING raises a RuntimeError that says what to do
        bound = renderer.bound_texture if self._owns(renderer.bound_texture) else None
        self.release()  # clears a binding; allocating again keeps it
        slot, _ = pool.acquire(width, height, _ZENGL_FORMAT[format], self._sampler, exact=True)
        slot.premultiplied = True  # blending stores colour times alpha
        slot.bottom_up = True  # as GL renders
        slot.image.clear_value = (0.0, 0.0, 0.0, 0.0)
        slot.image.clear()
        self._slot = self._draw = slot
        self._renderer = renderer
        self.width, self.height, self.format = width, height, format
        if self._fx:  # the effects outlast the image: a new one gets its canvas and chain
            renderer.attach_fbo_post(self)
        if bound is not None:
            renderer.bound_texture = bound

    def _owns(self, texture) -> bool:
        """Returns whether ``texture`` is a view of this Fbo."""
        return isinstance(texture, _FboTexture) and texture._fbo is self

    def _live_texture(self):
        """Returns the view ``texture`` made, if someone still holds it, else None."""
        ref = self._texture_ref
        return None if ref is None else ref()

    def _resample(self) -> None:
        """Applies the texture's new sampler to the Fbo's image, keeping its pixels.

        Pipelines bake the sampler in, so the ones that sample the image are
        dropped (after rendering draws already made); the ones that draw into
        it don't sample it and stay.
        """
        self._flush_if_used()
        slot, sampler = self._slot, self._sampler
        size, zformat, _, levels = slot.key
        slot.sampler = dict(sampler)
        slot.key = (size, zformat, tuple(sorted(sampler.items())), levels)
        self._renderer.pipelines.release_sampling(slot._key)

    @property
    def allocated(self) -> bool:
        """Returns whether the Fbo can be drawn into.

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
                f"{_label(call)}: this Fbo belongs to a window that has closed; "
                "create Fbos in App.setup"
            )
        raise RuntimeError(f"{_label(call)}: the Fbo is not allocated; call allocate() first")

    def _in_use_as_target(self) -> bool:
        r = self._renderer
        return r is not None and (
            r.current_target is self or any(entry[0] is self for entry in r.target_stack)
        )

    def _flush_if_used(self) -> None:
        """Renders pending draws that draw into or sample this Fbo."""
        r = self._renderer
        r.flush_if_used(self)
        texture = self._live_texture()  # a dropped view has no pending draws
        if texture is not None:
            r.flush_if_used(texture)

    def __enter__(self) -> "Fbo":
        """Draws into the Fbo until the ``with`` block ends.

        Inside ``with fbo:``, every draw goes to the Fbo, with its own coordinates: the
        origin at its top-left corner, y down, one unit per Fbo pixel. The transform
        starts from identity, and the end of
        the block brings back the target, transform and style from before,
        even if the block raises (along with any Fbo entered inside, letting
        the exception through). Blocks nest: a ``with`` of another Fbo inside
        returns here when it ends. A scope that spans methods goes through
        ``contextlib.ExitStack``; an Fbo still being drawn into when the frame
        ends is ended then, with a warning.

        Raises:
            RuntimeError: The Fbo is not allocated, or no sketch is running.
        """
        self._check_usable("with")
        self._renderer.begin_target(self)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            r = _state.renderer
            if self._renderer is not r:
                self._check_usable("with")
            r.end_target(self)
            return
        # The block raised: end this Fbo and any entered inside it, quietly, and
        # let the original exception propagate.
        try:
            r = _state.renderer
            if self._renderer is r:
                r.unwind_target(self)
        except RuntimeError:
            pass  # the sketch has shut down: nothing to unwind

    def clear(
        self,
        r: float = 0,
        g: float | None = None,
        b: float | None = None,
        a: float | None = None,
    ) -> None:
        """Clears the Fbo's pixels, in order with the draws around it.

        Takes the arguments of ``kiln.clear``, so ``fbo.clear()`` clears to transparent black
        and ``fbo.clear(255, 0, 0)`` to opaque red. Works inside ``with fbo:`` or outside it.

        Args:
            r: Red (0-255), or the gray level when ``g`` and ``b`` are omitted,
                or an iterable (r, g, b[, a]).
            g: Green, or the alpha of ``clear(gray, alpha)``.
            b: Blue.
            a: Alpha, as in ``kiln.clear``.

        With ``fx`` set a clear is not a ``with fbo:`` block: it runs no effects and steps no
        ``Trails``, so ``fbo.clear()`` before a block, or a bare one, is the same as one inside
        it. The Fbo shows its last result until the next block ends.

        Raises:
            RuntimeError: The Fbo is not allocated, or no sketch is running.
        """
        self._check_usable("with")
        renderer = self._renderer
        renderer.begin_target(self)
        try:
            _clear(r, g, b, a)
        finally:
            renderer.end_target(self, post=False)  # a clear is not a block: no effects step

    def draw(self, x: float, y: float, w: float | None = None, h: float | None = None) -> None:
        """Draws the Fbo's pixels as a textured quad.

        It draws like ``Texture.draw``: tinted by the current ``tint``, placed
        by ``RectMode`` and the anchor set on ``texture``, and
        transformed; ``w`` and ``h`` default to the Fbo's size, in points. A
        negative ``w`` or ``h`` mirrors it (``x`` becomes its right edge).

        Args:
            x: Left (or centre) x.
            y: Top (or centre) y.
            w: Drawn width. Negative mirrors left to right.
            h: Drawn height. Negative mirrors top to bottom.

        Raises:
            ValueError: The Fbo is the one being drawn into (a feedback loop).
            RuntimeError: No sketch is running, or the Fbo's window has closed.
        """
        self.texture.draw(x, y, w, h)

    @property
    def texture(self) -> Texture:
        """Returns the Fbo's pixels as a Texture.

        The same object for as long as anything holds it, and it stays valid
        when the Fbo is allocated again. It draws, and can be bound, like any
        Texture, and always shows the Fbo's current pixels. Its filters, wrap
        modes and anchor are the Fbo's, so they last even if you don't keep it.

        Returns:
            The Fbo's Texture.
        """
        texture = self._live_texture()
        if texture is None:
            texture = _FboTexture(self)
            self._texture_ref = weakref.ref(texture)
        return texture

    @property
    def fx(self) -> list:
        """The post effects of this Fbo, in order (a copy: assign a list to change them).

        The same list as ``kiln.window.fx``, and empty by default, when nothing is made and
        nothing is drawn differently:

            fbo.fx = [kiln.Bloom(radius=8), kiln.Trails(0.9)]

        At the end of every ``with fbo:`` block the effects run, in list order, over what the
        Fbo holds, and ``draw``, ``texture`` and ``read`` show the result; between blocks it
        stays as it was. A block per agent or per shape therefore pays the whole chain each
        time it ends, and steps a ``Trails`` each time: draw everything into the Fbo in one
        block. The Fbo keeps its own pixels underneath: the next block draws on them,
        not on the glow, so an Fbo that is not cleared keeps accumulating its art. Setting
        ``fx`` applies the new effects to what the Fbo holds now, and emptying it shows those
        pixels as they are. The list may be set before the Fbo is allocated and stays across
        ``allocate``.

        A ``Bloom`` radius is in the Fbo's pixels. A ``Trails`` steps once per ``with fbo:``
        block, not once per frame: an Fbo that is not drawn into some frames does not fade in
        them, and two blocks in one frame step it twice. ``fbo.clear()`` is not a block, inside
        one or outside, so it steps nothing. It fades towards transparent black (clear the Fbo
        before or at the start of the block to see a trail). An effect can be in the list of
        the window and of Fbos at once: each list has its own history. Changing an effect's
        values takes effect at the next block. Drawing an Fbo with ``fx`` into itself still
        raises ``ValueError``.

        A ``Shader`` in the list is an effect of your own, as in ``kiln.window.fx``: ``m.color``
        is the Fbo's pixel, a ``uniform sampler2D frame;`` reads the rest of it, and
        ``m.position`` and ``m.resolution`` are in its pixels.

        Inside a block, ``read``, ``kiln.grab_screen`` and ``read_region`` return the Fbo as
        drawn so far, without the effects, as from the window they read the canvas without its
        own; the effects show once the block has ended. A block that raises runs no effects
        and steps no ``Trails``.

        Raises:
            TypeError: The value is not a list of effects.
            ValueError: An effect appears twice in the list.
            ShaderError: A Shader in the list doesn't compile.
            RuntimeError: The Fbo is being drawn into (set it outside its ``with fbo:``), or
                a Shader in the list has no material loaded, or is a raw program.
        """
        return list(self._fx)

    @fx.setter
    def fx(self, effects: object) -> None:
        effects = check_effects(effects)
        r = self._renderer
        if r is not _state.renderer or self._slot is None:  # not allocated: kept for allocate
            if _state.renderer is not _state.NOT_RUNNING:  # a Shader's errors show here, not later
                _state.renderer._fx_states(effects, set())
            self._fx = effects
            return
        if self._in_use_as_target():
            raise RuntimeError(
                "Fbo.fx: the Fbo is being drawn into; set it after its `with fbo:` block"
            )
        r.set_fbo_fx(self, effects)

    def read(self) -> np.ndarray:
        """Returns the Fbo's pixels, top row first.

        Draws into the Fbo made earlier in the frame are rendered first. With ``fx`` set,
        this is the result with the effects, as ``draw`` shows it; inside the Fbo's own
        ``with fbo:`` block it is what has been drawn so far, without the effects (they run
        when the block ends), as without ``fx``.

        Returns:
            An (height, width, 4) RGBA array: uint8 (0-255) for ``RGBA8``,
            straight alpha (the stored premultiplied colour divided by its
            alpha, as a PNG wants it); float32 for the float formats, the
            stored values as they are (premultiplied where drawn blended),
            values outside 0-1 kept. If the Fbo isn't allocated, a warning
            and an empty (0, 0, 4) uint8 array, as for a Texture (drawing it
            warns and draws nothing too).

        Raises:
            RuntimeError: No sketch is running, or the Fbo's window has closed.
        """
        if self._slot is None and _state.renderer is not _state.NOT_RUNNING:
            warnings.warn(
                "Fbo.read(): the Fbo is not allocated; call allocate() first",
                RuntimeWarning,
                stacklevel=2,
            )
            return np.zeros((0, 0, 4), np.uint8)
        self._check_usable("read")
        self._flush_if_used()
        w, h = self.width, self.height
        image = self._draw.image if self._in_use_as_target() else self._slot.image
        data = image.read(size=(w, h), offset=(0, 0))
        pixels = np.frombuffer(data, dtype=_DTYPE[self.format]).reshape(h, w, 4)[::-1]
        if pixels.dtype == np.uint8:
            return unpremultiply_rgba8(pixels)
        return pixels.copy()

    def release(self) -> None:
        """Frees the Fbo's image.

        Draws made earlier in the frame that use it are kept. Like a
        Texture's, the image goes back to a pool, with its pipelines, for the
        next Fbo of exactly the same size and format, so an Fbo of the same
        size created every frame costs no new GPU objects. An Fbo of a new
        size every frame costs a new image and new pipelines each time (the
        pool keeps a few, and warns about the churn): keep one Fbo of a fixed
        size instead. Fbos are also released when garbage collected, and with
        their window. The Fbo can be allocated again afterwards.

        Raises:
            RuntimeError: The Fbo is being drawn into (inside ``with fbo:``).
        """
        slot = self._slot
        if slot is None:
            return
        r = self._renderer
        if r is _state.renderer:  # otherwise the window closed and took the image with it
            if self._in_use_as_target():
                raise RuntimeError(
                    "Fbo.release(): the Fbo is being drawn into; release it after its "
                    "`with fbo:` block"
                )
            self._flush_if_used()
            if self._owns(r.bound_texture):
                r.bound_texture = None
            r.release_fbo_post(self)
            r.textures.release(slot)
        self._slot = self._renderer = self._draw = self._canvas = self._post = None
        self.width = self.height = 0

    @property
    def _spares(self) -> list:
        """The slots besides ``_slot`` that a collected Fbo hands back (``_release_on_collect``)."""
        return [] if self._canvas is None else [self._canvas]

    def __del__(self) -> None:
        _release_on_collect(self)
        try:  # a chain's images are freed at the next frame start: a finaliser makes no GL calls
            post = self._post
            if post is not None and self._renderer is _state.renderer:
                self._renderer.post_collected.append(post)
        except Exception:  # never raise from a finaliser (at exit, say)
            pass
