# pyright: reportOptionalMemberAccess=false
# Typing debt: a Texture's slot and renderer are None until it is first uploaded, and after release;
# the code reads them only once they are set.
"""Texture: an image on the GPU that can be drawn as a tinted quad."""

import warnings

import numpy as np

from kiln import _state
from kiln._modes import Mode, TextureFilterValue, TextureFormatValue, TextureWrapValue
from kiln.graphics._style import RectMode
from kiln.graphics.renderer import TEX

# What ``with texture:`` saves when it binds nothing (an unusable texture): nothing to restore.
_SKIP = object()

# A texture drawn in the last few frames writes each upload into the next of 1 + _SPARES
# pooled images, so the write never targets one the GPU may still be reading. Two spares were
# measured (a 300x100 image, the GPU two frames behind): with 2 images in turn the write
# still waits about 1 ms, with 3 it costs 0.05 ms.
_SPARES = 2
# A texture drawn this many frames ago or fewer may still be read by the GPU: a lag of 2
# frames was measured, and one more is margin.
_DRAWN_FRAMES = 3
# Frames without an upload after which a streaming texture gives its spare images back.
_IDLE_FRAMES = 8


class TextureFormat(Mode):
    """How a texture stores its pixels.

    The members stand for the OpenGL internal formats (``GL_RGBA8``,
    ``GL_RGBA16F``, ``GL_RGBA32F``); ``"rgba8"`` works as well as ``TextureFormat.RGBA8``.

    - ``RGBA8``: four 8-bit channels, 0-255. The default, and what images use.
    - ``RGBA16F``: four half floats, for values outside 0-1 (offscreen
      accumulation, GPGPU). 16-bit-float precision is requested, but the
      pixels are stored as 32-bit floats (like ``RGBA32F``, at twice the
      memory) until zengl fixes its ``rgba16float`` transfers, which in
      zengl 2.7.3 move 16 bytes per pixel for an 8-byte format.
    - ``RGBA32F``: four 32-bit floats.

    See also: ``Texture``, ``Fbo``, ``TextureFilter``.
    """

    __module__ = "kiln"  # documented and pickled as kiln.TextureFormat

    RGBA8 = "rgba8"
    RGBA16F = "rgba16f"
    RGBA32F = "rgba32f"


class TextureFilter(Mode):
    """How a texture is sampled when it is drawn smaller or larger than it is.

    - ``NEAREST``: the closest texel: crisp, blocky pixels when magnified.
    - ``LINEAR``: a blend of the four closest texels (the default).
    - The ``*_MIPMAP_*`` filters, for shrinking only, pick from (and for
      ``LINEAR_MIPMAP_LINEAR`` blend between) pre-shrunk copies of the
      texture, so detailed images shrink without shimmering. They need
      mipmaps, which Kiln turns on for you (see ``Texture.mipmaps``).

    See also: ``Texture``, ``TextureWrap``, ``TextureFormat``.
    """

    __module__ = "kiln"  # documented and pickled as kiln.TextureFilter

    NEAREST = "nearest"
    LINEAR = "linear"
    NEAREST_MIPMAP_NEAREST = "nearest_mipmap_nearest"
    LINEAR_MIPMAP_NEAREST = "linear_mipmap_nearest"
    NEAREST_MIPMAP_LINEAR = "nearest_mipmap_linear"
    LINEAR_MIPMAP_LINEAR = "linear_mipmap_linear"


class TextureWrap(Mode):
    """What a texture does for coordinates outside it. Equivalent to the GL wrap constants.

    The members stand for the GL wrap constants;
    ``"repeat"`` works as well as ``TextureWrap.REPEAT``.

    - ``CLAMP_TO_EDGE``: repeat the edge texels (the default).
    - ``REPEAT``: tile the texture.
    - ``MIRRORED_REPEAT``: tile it, flipping every other copy.

    See also: ``Texture``, ``TextureFilter``, ``Shader``.
    """

    __module__ = "kiln"  # documented and pickled as kiln.TextureWrap

    CLAMP_TO_EDGE = "clamp_to_edge"
    REPEAT = "repeat"
    MIRRORED_REPEAT = "mirrored_repeat"


# A min filter without mipmaps and its mipmapped twin, and back.
_MIPMAPPED = {"nearest": "nearest_mipmap_nearest", "linear": "linear_mipmap_linear"}
_UNMIPMAPPED = {
    "nearest_mipmap_nearest": "nearest",
    "linear_mipmap_nearest": "linear",
    "nearest_mipmap_linear": "nearest",
    "linear_mipmap_linear": "linear",
}


# zengl 2.7.3's "rgba16float" declares 8 bytes per pixel but transfers with
# GL_FLOAT (16 bytes), so uploads read past the data and reads overflow the
# destination (_zengl.py, the 'rgba16float' row of the format table). RGBA16F
# is stored as rgba32float until that is fixed.
_ZENGL_FORMAT = {
    TextureFormat.RGBA8: "rgba8unorm",
    TextureFormat.RGBA16F: "rgba32float",
    TextureFormat.RGBA32F: "rgba32float",
}
_DTYPE = {
    TextureFormat.RGBA8: np.uint8,
    TextureFormat.RGBA16F: np.float32,
    TextureFormat.RGBA32F: np.float32,
}


# The sampler defaults: linear filtering, clamped at the edges.
_DEFAULT_SAMPLER = {
    "min_filter": "linear",
    "mag_filter": "linear",
    "wrap_x": "clamp_to_edge",
    "wrap_y": "clamp_to_edge",
}


def _check_pixels(pixels, shape_error: str, dtype_error: str) -> np.ndarray:
    """Returns ``pixels`` as an (h, w, 1|2|3|4) uint8 or float array, (h, w) given a channel.

    Raises the ValueError ``shape_error`` or the TypeError ``dtype_error``, each formatted
    with the shape or dtype given.
    """
    pixels = np.asarray(pixels)
    if pixels.ndim == 2:
        pixels = pixels[:, :, None]
    if pixels.ndim != 3 or pixels.shape[2] not in (1, 2, 3, 4) or 0 in pixels.shape:
        raise ValueError(shape_error.format(pixels.shape))
    if pixels.dtype != np.uint8 and not np.issubdtype(pixels.dtype, np.floating):
        raise TypeError(dtype_error.format(pixels.dtype))
    return pixels


def _release_on_collect(self) -> None:
    """A Texture's and an Fbo's ``__del__``: hands the image back to the pool, never raises.

    No GL calls in a finaliser: the pool takes the image back at the next frame start
    (a collected texture or Fbo has no pending draws).
    """
    try:
        slot = self._slot
        if slot is not None and self._renderer is _state.renderer:
            self._renderer.textures.release_later(slot)
            for spare in getattr(self, "_spares", ()):
                self._renderer.textures.release_later(spare)
    except Exception:  # never raise from a finaliser (at exit, say)
        pass


def _rgba(pixels: np.ndarray, format: TextureFormat) -> np.ndarray:
    """Converts (h, w[, 1|2|3|4]) uint8 or float pixels to contiguous RGBA in ``format``'s dtype.

    uint8 is 0-255 and floats are 0-1 (any value, for the float formats). Gray
    fills r, g and b; a missing alpha is opaque.
    """
    pixels = _check_pixels(
        pixels,
        "upload() needs (h, w) or (h, w, 1|2|3|4) pixels, got shape {}",
        "upload() needs uint8 or float pixels, got {}",
    )
    if pixels.dtype == np.uint8:
        floats = format != TextureFormat.RGBA8
        if floats:
            pixels = pixels.astype(np.float32) / 255.0
    else:
        floats = True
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


def _name(value, enum, what: str) -> str:
    """Returns the zengl name of a filter or wrap given as an enum member or its string.

    A ``TextureFilter``'s and a ``TextureWrap``'s values are zengl's names.
    """
    try:
        return enum(value).value
    except ValueError:
        valid = [m.value for m in enum]
        raise ValueError(f"unknown texture {what} {value!r}; use one of {valid}") from None


class Texture:
    """Pixels on the GPU, drawn as a quad tinted by the current ``tint``.

    A texture belongs to the window that was open when it was allocated, so
    create it in ``App.setup`` (or later). ``Image`` keeps its pixels in
    memory too and is the easier way to draw a picture; use a Texture when
    the pixels only need to live on the GPU.

    Drawing many quads of one texture in a row costs a single draw call.
    Sampling is linear and clamps at the edges (change that with
    ``filter`` and ``wrap``). At a pixel
    ratio of 1, a texture drawn at its own size on whole-number coordinates
    is pixel exact. On a 2x (Retina) display a point is two pixels, so the
    same draw magnifies each texel to 2x2 pixels with linear filtering, which
    softens it slightly; draw it at half its size for one texel per pixel, or
    use ``TextureFilter.NEAREST`` for crisp magnified pixels.
    Quad edges are anti-aliased, so a rotated texture has smooth edges, and a
    draw on whole pixels still covers them exactly.

    Released textures give their GPU image back to a pool that the next
    texture of a similar size reuses, along with its pipelines, so creating
    and releasing a texture every frame costs no new GPU objects. A texture
    that repeats, mirrors or has mipmaps needs an image of exactly its size,
    reused only by one of the same size: at the same size that is free too,
    but varying sizes cost a new image and new pipelines each time.

    Args:
        width: Width in pixels; with ``height``, allocates right away.
        height: Height in pixels.
        format: How the pixels are stored.

    Attributes:
        width: Width in pixels: 0 until allocated, and again after
            ``release``. A texture whose window has closed keeps its size,
            though ``allocated`` is then False.
        height: Height in pixels, like ``width``.
        format: The TextureFormat.

    See also: ``Image``, ``Fbo``, ``Shader``.
    """

    # The frame a draw last sampled the texture (set by Renderer2D.open_segment and
    # Shader._segment_state).
    _drawn = None

    def __init__(
        self,
        width: int = 0,
        height: int = 0,
        format: TextureFormat | TextureFormatValue = TextureFormat.RGBA8,
    ) -> None:
        # The pooled image the pixels live in (a renderer.TextureSlot), or None.
        self._slot = None
        self._renderer = None
        # The other pooled images a streamed texture writes in turn (oldest first), and
        # the frame of its last upload; see upload().
        self._spares = []
        self._upload_frame = None
        self._previous_bindings = []  # what each active ``with`` block restores
        self.width = 0
        self.height = 0
        self.format = TextureFormat(format)
        self._sampler = dict(_DEFAULT_SAMPLER)
        self._mipmaps = False
        # Texture coordinates of the drawn quad's top-left and bottom-right
        # corners, and of the last texel centre (the pixels' clamp edge).
        self._uv = (0.0, 0.0, 1.0, 1.0)
        self._uv_max = (1.0, 1.0)
        # (x, y, is_percent), or None when no anchor is set.
        self._anchor = None
        if width and height:
            self.allocate(width, height, format)

    def allocate(
        self,
        width: int,
        height: int,
        format: TextureFormat | TextureFormatValue = TextureFormat.RGBA8,
    ) -> None:
        """Creates (or recreates) the texture's GPU storage, transparent black.

        Args:
            width: Width in pixels, at least 1.
            height: Height in pixels, at least 1.
            format: How the pixels are stored.

        Raises:
            ValueError: A size below 1.
            RuntimeError: No sketch is running (call it from setup, update or draw).
        """
        width, height = int(width), int(height)
        if width < 1 or height < 1:
            raise ValueError(f"Texture.allocate() needs at least 1x1 pixels, got {width}x{height}")
        if self._store(width, height, TextureFormat(format)):
            image = self._slot.image  # a reused image: make it transparent black
            image.clear_value = (0.0, 0.0, 0.0, 0.0)
            image.clear()
            if self._mipmaps:
                image.mipmaps()

    def _store(self, width: int, height: int, format: TextureFormat, rotate: bool = False) -> bool:
        """Points the texture at a pooled image for ``width`` x ``height`` pixels.

        Keeps the current image when the new size fits it, or takes one from
        the pool. Draws made earlier in the frame are flushed first.
        ``rotate`` makes a kept image the next one in turn (see ``_rotate``).

        Returns:
            True if the image held other pixels before (reused), False if new.

        Raises:
            RuntimeError: No sketch is running.
        """
        renderer = _state.renderer
        pool = renderer.textures  # NOT_RUNNING raises a RuntimeError that says what to do
        zformat = _ZENGL_FORMAT[format]
        sampler = self._sampler
        # Wrapping and mipmaps need an image of exactly the texture's size: hardware
        # wrapping repeats the image, and mipmaps would average in the spare area.
        exact = (
            self._mipmaps
            or sampler["wrap_x"] != "clamp_to_edge"
            or (sampler["wrap_y"] != "clamp_to_edge")
        )
        levels = max(width, height).bit_length() if self._mipmaps else 1
        slot = self._slot
        if self._renderer is renderer and slot.key == pool.key_for(
            width, height, zformat, sampler, levels, exact
        ):
            if rotate:
                self._rotate()
            else:
                renderer.flush_if_used(self)  # earlier draws keep the old pixels
            slot = self._slot
            reused = True
        else:
            was_bound = renderer.bound_texture is self
            self.release()  # clears a binding; reallocating keeps it
            slot, reused = pool.acquire(width, height, zformat, sampler, levels, exact)
            self._slot = slot
            self._renderer = renderer
            if was_bound:
                renderer.bound_texture = self
        self.format = format
        self.width, self.height = width, height
        sw, sh = slot.size
        self._uv = (0.0, 0.0, width / sw, height / sh)
        # Negative: tex.frag does not clamp (the image is the texture, the sampler wraps).
        self._uv_max = (-1.0, -1.0) if exact else ((width - 0.5) / sw, (height - 0.5) / sh)
        return reused

    def upload(self, pixels: np.ndarray) -> None:
        """Uploads pixels, allocating the texture first if it isn't, or is another size.

        Args:
            pixels: An (h, w) or (h, w, c) array with c = 1 (gray), 2 (gray,
                alpha), 3 (RGB) or 4 (RGBA), top row first. uint8 values are
                0-255; float values are 0-1 (and may exceed it in a float
                texture).

        Draws of the texture made earlier in the frame keep the old pixels.
        Pixels that are rejected leave the texture as it was.

        A texture that is drawn while it is uploaded, a video's or a field's
        say, takes turns between several GPU images, so the upload never
        waits for the GPU to finish drawing the previous frames' pixels. The
        extra images go back to the pool once the uploads stop; a texture
        uploaded once keeps one.

        Raises:
            ValueError: The array has another shape.
            TypeError: The array is neither uint8 nor floating point.
            RuntimeError: No sketch is running.
        """
        data = _rgba(pixels, self.format)  # validate before touching the texture
        h, w = data.shape[:2]
        now = _state.frame_num
        drawn = self._drawn
        rotate = drawn is not None and 0 <= now - drawn <= _DRAWN_FRAMES  # the GPU may read it
        if self._renderer is not _state.renderer or (w, h) != (self.width, self.height):
            self._store(w, h, self.format, rotate)
        elif rotate:
            self._rotate()
        else:
            self._renderer.flush_if_used(self)  # earlier draws keep the old pixels
        self._upload_frame = now
        self._write(data)

    def _rotate(self) -> None:
        """Makes the texture's image the next one in turn, allocating up to ``_SPARES`` extra.

        Draws made earlier in the frame are flushed first, so they keep the image they drew.
        """
        renderer = self._renderer
        renderer.flush_if_used(self)
        old, spares = self._slot, self._spares
        if len(spares) < _SPARES:
            new, _ = renderer.textures.acquire(
                self.width, self.height, old.format, old.sampler, old.levels, old.exact
            )
        else:
            new = spares.pop(0)
        spares.append(old)
        self._slot = new
        renderer.streaming.add(self)

    def _end_stream_if_idle(self, now: int) -> None:
        """Gives the extra images back to the pool when no upload came for ``_IDLE_FRAMES``.

        Called by the renderer at the start of each frame for the textures it
        tracks. No pending draw uses a spare (``_rotate`` flushes before it
        swaps), so nothing needs flushing.
        """
        last = self._upload_frame
        if last is not None and 0 <= now - last <= _IDLE_FRAMES:
            return
        renderer = self._renderer
        renderer.streaming.discard(self)
        if renderer is _state.renderer:
            for spare in self._spares:
                renderer.textures.release(spare)
        self._spares = []

    def _write(self, data: np.ndarray) -> None:
        """Writes RGBA ``data`` of the texture's size into its image, and its mipmaps."""
        h, w = data.shape[:2]
        image = self._slot.image
        image.write(data, size=(w, h), offset=(0, 0))
        if self._mipmaps:
            image.mipmaps()

    def read(self) -> np.ndarray:
        """Returns the texture's pixels as a numpy array.

        Reads only the texture's own pixels, not the spare area of the (pooled)
        GPU image behind it. A call stalls until the GPU has finished.

        Returns:
            An (h, w, 4) array, top row first: uint8 for ``RGBA8``, float32
            for the float formats. If the texture isn't allocated, a warning
            and an empty (0, 0, 4) uint8 array, as for drawing it (which
            warns and draws nothing).

        Raises:
            RuntimeError: No sketch is running, or the texture's window has closed.
        """
        r = _state.renderer
        if self._renderer is not r:
            self._unusable("read", r)
            return np.zeros((0, 0, 4), np.uint8)
        raw = self._slot.image.read(size=(self.width, self.height), offset=(0, 0))
        return np.frombuffer(raw, _DTYPE[self.format]).reshape(self.height, self.width, 4).copy()

    @property
    def filter(self) -> tuple[TextureFilter, TextureFilter]:
        """The sampling filters, ``(min, mag)``.

        Set one filter for both (``texture.filter = "nearest"`` magnifies
        without blur, for pixel art) or a ``(min, mag)`` pair: ``min`` is used
        when the texture is drawn smaller than it is, ``mag`` when larger. A
        mipmap minification filter turns mipmaps on (see ``mipmaps``), and its
        ``mag`` defaults to its unmipmapped version. The texture keeps its pixels.

        Raises:
            ValueError: An unknown filter, a mipmap filter as ``mag``, or a sequence
                that is not a pair.
        """
        return (
            TextureFilter(self._sampler["min_filter"]),
            TextureFilter(self._sampler["mag_filter"]),
        )

    @filter.setter
    def filter(
        self,
        value: TextureFilter
        | TextureFilterValue
        | tuple[TextureFilter | TextureFilterValue, TextureFilter | TextureFilterValue],
    ) -> None:
        if isinstance(value, (tuple, list)) and len(value) != 2:
            raise ValueError(
                f"texture.filter takes one value or a (min, mag) pair, got {len(value)} values"
            )
        min_filter, mag_filter = value if isinstance(value, (tuple, list)) else (value, None)
        lo = _name(min_filter, TextureFilter, "filter")
        mag = lo
        if mag_filter is not None:
            mag = _name(mag_filter, TextureFilter, "filter")
        if mag in _UNMIPMAPPED:
            if mag_filter is not None:
                raise ValueError("the magnification filter must be NEAREST or LINEAR")
            mag = _UNMIPMAPPED[mag]
        mipmaps = self._mipmaps or lo in _UNMIPMAPPED
        self._reconfigure({"min_filter": lo, "mag_filter": mag}, mipmaps)

    @property
    def wrap(self) -> tuple[TextureWrap, TextureWrap]:
        """What the texture does outside its edges, ``(s, t)``.

        Set one mode for both axes (``texture.wrap = "repeat"``) or an ``(s,
        t)`` pair. ``REPEAT`` and ``MIRRORED_REPEAT`` tile when a draw reaches
        past the texture (see ``draw``'s ``source``). Such a texture gets a GPU
        image of exactly its own size. The texture keeps its pixels.

        Changing the filters, the wrap mode or the mipmaps moves the pixels to
        another pooled image, which reads them back from the GPU. Set them once,
        in ``setup``, not every frame. An Fbo's texture is the exception: its
        image already has exactly its size, so the change applies in place,
        keeping the pixels without a read back (only the pipelines that sample
        it are rebuilt).

        Raises:
            ValueError: An unknown wrap mode, or a sequence that is not a pair.
        """
        return TextureWrap(self._sampler["wrap_x"]), TextureWrap(self._sampler["wrap_y"])

    @wrap.setter
    def wrap(
        self,
        value: TextureWrap
        | TextureWrapValue
        | tuple[TextureWrap | TextureWrapValue, TextureWrap | TextureWrapValue],
    ) -> None:
        if isinstance(value, (tuple, list)) and len(value) != 2:
            raise ValueError(
                f"texture.wrap takes one value or a (s, t) pair, got {len(value)} values"
            )
        wrap_s, wrap_t = value if isinstance(value, (tuple, list)) else (value, None)
        s = _name(wrap_s, TextureWrap, "wrap mode")
        t = s if wrap_t is None else _name(wrap_t, TextureWrap, "wrap mode")
        self._reconfigure({"wrap_x": s, "wrap_y": t}, self._mipmaps)

    @property
    def mipmaps(self) -> bool:
        """Whether the texture keeps pre-shrunk copies.

        Drawing a detailed image much smaller than it is makes plain linear
        filtering shimmer and alias; with mipmaps it stays smooth. Turning them
        on makes the minification filter ``LINEAR_MIPMAP_LINEAR`` (or
        ``NEAREST_MIPMAP_NEAREST`` if it was ``NEAREST``), and off its
        unmipmapped version. Kiln then rebuilds the copies after every
        ``upload``, and the texture gets a GPU image of exactly its size plus a
        third more memory. Turning them on moves the pixels to another pooled
        image, which reads them back from the GPU: do it once, in ``setup``.
        """
        return self._mipmaps

    @mipmaps.setter
    def mipmaps(self, on: bool) -> None:
        min_name = self._sampler["min_filter"]
        if on:
            self._reconfigure({"min_filter": _MIPMAPPED.get(min_name, min_name)}, True)
        else:
            self._reconfigure({"min_filter": _UNMIPMAPPED.get(min_name, min_name)}, False)

    def generate_mipmaps(self) -> None:
        """Rebuilds the mipmaps from the current pixels.

        Turns mipmaps on first if they aren't. Needed only after the pixels
        changed some other way; ``upload`` already does it.
        """
        if not self._mipmaps:
            self.mipmaps = True
        elif self.allocated:
            self._renderer.flush_if_used(self)
            self._slot.image.mipmaps()

    def _reconfigure(self, sampler: dict, mipmaps: bool) -> None:
        """Changes the sampler and mipmap settings, moving the pixels to a matching pooled image.

        The sampler is part of an image's pool key (its pipelines bake it in),
        so the texture gives its image back and takes another one.
        """
        new = {**self._sampler, **sampler}
        if new == self._sampler and mipmaps == self._mipmaps:
            return
        pixels = self.read() if self.allocated else None
        self._sampler, self._mipmaps = new, mipmaps
        if pixels is not None:
            self._store(self.width, self.height, self.format)  # releases the old image first
            self._write(pixels)

    @property
    def allocated(self) -> bool:
        """Returns whether the texture is ready to draw.

        Returns:
            True once allocated, until released or its window closes.
        """
        return self._slot is not None and self._renderer is _state.renderer

    def draw(
        self,
        x: float,
        y: float,
        w: float | None = None,
        h: float | None = None,
        *,
        source: tuple[float, float] | tuple[float, float, float, float] | None = None,
    ) -> None:
        """Draws the texture as a quad, tinted by the current ``tint``.

        (x, y) is the top-left corner, or the centre after
        ``rect_mode(RectMode.CENTER)``, then moved by the anchor (see
        ``anchor``). The current transform applies. The
        tint multiplies every pixel, so ``tint(255)`` (the default)
        draws the texture as it is and ``tint(255, 128)`` at half
        opacity. Drawing an unallocated texture warns and draws nothing.

        At a pixel ratio of 1, a draw at the texture's own size on whole
        coordinates is pixel exact; on a 2x display it is magnified 2x with
        linear filtering (see the class docstring). Edges are anti-aliased.

        A negative ``w`` or ``h`` mirrors the texture: ``draw(x, y, -w, h)``
        flips it left to right, drawn from ``x`` leftwards (``x`` becomes its
        right edge).

        ``source=(sx, sy, sw, sh)`` draws only that part of the texture, in
        texture pixels; ``sw`` and ``sh`` default to
        the drawn size. With ``TextureWrap.REPEAT`` or ``MIRRORED_REPEAT`` the
        part may reach past the texture, which tiles it: ``draw(0, 0, 400, 300,
        source=(0, 0, 1600, 1200))`` repeats a texture so that each copy is a
        quarter of its drawn size. With the default clamping it repeats the
        edge texels.

        Args:
            x: Left (or centre) x.
            y: Top (or centre) y.
            w: Drawn width; defaults to the texture's width. Negative mirrors.
            h: Drawn height; defaults to the texture's height. Negative mirrors.
            source: The part to draw, ``(sx, sy)`` or ``(sx, sy, sw, sh)`` in
                texture pixels; the whole texture if omitted.

        Raises:
            RuntimeError: No sketch is running, or the texture was made in a window
                that has closed.
        """
        r = _state.renderer
        if self._renderer is not r:
            self._unusable("draw", r)
            return
        if w is None:
            w = self.width
        if h is None:
            h = self.height
        uv = self._uv
        if source is not None:
            if len(source) not in (2, 4):
                raise ValueError(
                    f"draw(source=) takes (sx, sy) or (sx, sy, sw, sh), got {len(source)} values"
                )
            sx, sy, sw, sh = (*source, w, h) if len(source) == 2 else source
            # Through _uv, so a flipped texture (an Fbo's) is upright too.
            u0, v0, u1, v1 = uv
            ku, kv = (u1 - u0) / self.width, (v1 - v0) / self.height
            uv = (u0 + sx * ku, v0 + sy * kv, u0 + (sx + sw) * ku, v0 + (sy + sh) * kv)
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
        r.instances.extend((*r.matrix, x, y, x + w, y + h, *uv, *s._tint_rgba, *self._uv_max))

    def __enter__(self) -> "Texture":
        """Makes ``Mesh.draw`` sample this texture until the ``with`` block ends.

        Inside ``with texture:``, triangle meshes are textured with their texture
        coordinates, normalised so that (0, 0) is the top-left corner and
        (1, 1) the bottom-right. The vertex
        colours, or the current ``tint``, tint the texels. The end of the block
        restores the previous binding, so blocks nest. A binding kept open
        past the frame (through ``contextlib.ExitStack``) ends with it: each
        frame starts unbound. Binding an unallocated texture warns.

        Raises:
            RuntimeError: No sketch is running, or the texture was made in a window
                that has closed.
        """
        r = _state.renderer
        if self._renderer is not r:
            self._unusable("with", r)
            self._previous_bindings.append(_SKIP)
            return self
        self._previous_bindings.append(r.bound_texture)
        r.bound_texture = self
        return self

    def __exit__(self, *exc) -> None:
        previous = self._previous_bindings.pop() if self._previous_bindings else None
        if previous is _SKIP:
            return
        try:
            r = _state.renderer
            if r.bound_texture is self:
                r.bound_texture = previous
        except RuntimeError:
            pass  # the sketch has shut down: nothing to restore, and don't mask the original error

    # How messages name the object (an Fbo's texture names the Fbo), and what allocates it.
    _who, _noun, _allocate = "Texture", "texture", "allocate() or upload()"

    def _label(self, call: str) -> str:
        """How a message names the call: ``with texture`` or ``Texture.draw()``."""
        if call == "with":
            return "with fbo.texture" if self._who == "Fbo" else "with texture"
        return f"{self._who}.{call}()"

    def _unusable(self, call: str, renderer) -> None:
        """Raises for a closed window or no sketch; warns for an unallocated texture."""
        if renderer is _state.NOT_RUNNING:
            renderer.ctx  # noqa: B018 (raises the "need a running App" RuntimeError)
        if self._slot is not None:
            raise RuntimeError(
                f"{self._label(call)}: this {self._noun} belongs to a window that has closed; "
                f"create {self._noun}s in App.setup"
            )
        warnings.warn(
            f"{self._label(call)}: the {self._noun} is not allocated; call {self._allocate} first",
            RuntimeWarning,
            stacklevel=3,
        )

    @property
    def anchor(self) -> tuple[float, float] | None:
        """Where ``draw`` places (x, y), in fractions of the size.

        ``texture.anchor = (0.5, 0.5)`` centres the texture on (x, y); ``None``
        (the default) draws from the top-left corner again. Setting it clears
        ``anchor_point``. Reads None while the anchor is set in points.

        ``None`` removes the anchor whichever kind is set,
        so ``t.anchor = t.anchor`` drops an anchor set in points: copy
        ``anchor_point`` too to keep it.
        """
        anchor = self._anchor
        return anchor[:2] if anchor is not None and anchor[2] else None

    @anchor.setter
    def anchor(self, fractions: tuple[float, float] | None) -> None:
        if fractions is None:
            self._anchor = None
            return
        fx, fy = fractions
        self._anchor = (float(fx), float(fy), True)

    @property
    def anchor_point(self) -> tuple[float, float] | None:
        """Where ``draw`` places (x, y), as an offset in points.

        ``(x, y)`` from the top-left edge, or ``None`` for none. Setting it
        clears ``anchor``. Reads None while the anchor is set in fractions.
        ``None`` removes the anchor whichever kind is set, as for ``anchor``.
        """
        anchor = self._anchor
        return anchor[:2] if anchor is not None and not anchor[2] else None

    @anchor_point.setter
    def anchor_point(self, offset: tuple[float, float] | None) -> None:
        if offset is None:
            self._anchor = None
            return
        x, y = offset
        self._anchor = (float(x), float(y), False)

    def release(self) -> None:
        """Frees the texture's GPU storage.

        Draws of it made earlier in the frame are kept. The storage goes back
        to a pool for the next texture of a similar size (and is freed for
        good when the pool is full, or with the window), so releasing and
        creating textures every frame is cheap. The texture can be allocated
        again afterwards. Textures are also released when garbage collected,
        and with their window.
        """
        slot = self._slot
        if slot is None:
            return
        r = self._renderer
        r.streaming.discard(self)  # pure Python: fine for a renderer that is not current
        if r is _state.renderer:  # otherwise the window closed and took the image with it
            if r.bound_texture is self:
                r.bound_texture = None
            r.flush_if_used(self)
            r.textures.release(slot)
            for spare in self._spares:
                r.textures.release(spare)
        self._slot = None
        self._renderer = None
        self._spares = []
        self._upload_frame = None
        self._drawn = None
        self.width = self.height = 0

    __del__ = _release_on_collect
