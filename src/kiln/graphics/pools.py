"""The pools: GPU images and buffers kept for reuse when a Texture, Fbo or Vbo lets go of them.

zengl keeps memory for every pipeline it ever makes, so Kiln gives freed images and buffers,
with the pipelines built on them, to the next one of the same size class instead of making new
ones. ``TexturePool`` hands out ``TextureSlot``s and ``VboPool`` hands out ``VboStorage``s; a
``VboBinding`` is what one Vbo draw's pipeline is keyed by. ``Renderer2D`` owns one of each
pool, and nothing here knows the renderer.
"""

import warnings

import zengl

from kiln import _state
from kiln.graphics.pipeline_cache import next_owner_key

_MAX_TEXTURE_SIDE = 16384

# Texture pool: free images kept for reuse, up to this many bytes (the most
# recently freed image is always kept), and a one-time warning after this many
# images have been dropped to stay under it.
_POOL_BYTES = 64 << 20
_POOL_CHURN_WARNING = 256
# Free images of an exact size (Fbos, and wrapping or mipmapped Textures) only
# serve that same size again: at most this many are kept, oldest dropped first,
# and a one-time warning follows this many dropped of different sizes within
# _EXACT_CHURN_FRAMES frames.
_POOL_EXACT_FREE = 32
_EXACT_CHURN_SIZES = 32
_EXACT_CHURN_FRAMES = 300
_BYTES_PER_PIXEL = {"rgba8unorm": 4, "rgba32float": 16}


def _size_class(n: int) -> int:
    """Rounds a texture side up to its pool size class: 16, or 4 steps per octave above.

    17-20 -> 20, 390 -> 448, 560 -> 640, 1920 -> 2048: at most 25% more per side.
    """
    size = _count_class(n)
    return size if size <= _MAX_TEXTURE_SIDE else n


def _count_class(n: int) -> int:
    """Rounds an element count up to its buffer size class: 16, or 4 steps per octave above."""
    if n <= 16:
        return 16
    step = (1 << ((n - 1).bit_length() - 1)) // 4
    return -(-n // step) * step


class TextureSlot:
    """A pooled zengl image that Textures store their pixels in.

    A slot belongs to one Texture at a time, which uses its top-left corner.
    It owns the TEX pipelines that sample it (it has a pipeline-cache
    ``_key``), so those pipelines outlive the Texture and serve the next one.

    Attributes:
        image: The zengl image.
        size: The image's (width, height), a size class per side.
        format: The zengl format, ``"rgba8unorm"`` or ``"rgba32float"``.
        sampler: The zengl sampler settings, a dict.
        levels: Mipmap levels (1 without mipmaps).
        key: The pool key, ``(size, format, sampler items, levels)``.
        premultiplied: The pixels are premultiplied colour (an Fbo's), not
            straight alpha (an image's).
        bottom_up: The rows are stored bottom first (an Fbo's), which
            Material.uv corrects for.
        exact: The image was made for an exact size (an Fbo's, or a wrapping
            or mipmapped Texture's), not a size class.
    """

    __slots__ = (
        "_key",
        "exact",
        "image",
        "size",
        "format",
        "sampler",
        "levels",
        "key",
        "premultiplied",
        "bottom_up",
    )

    def __init__(self, image, key, exact: bool = False) -> None:
        self._key = next_owner_key()
        self.exact = exact
        self.image = image
        self.key = key
        self.size, self.format, sampler, self.levels = key
        self.sampler = dict(sampler)
        # The pixels hold premultiplied colour, stored bottom row first (an
        # Fbo's); see "Textured quads".
        self.premultiplied = False
        self.bottom_up = False


class TexturePool:
    """Reuses the zengl images of released Textures.

    zengl keeps about 2 KB of memory per pipeline it builds, even after
    release, so a texture created and released every frame must not build a
    pipeline every frame. Instead, released (and garbage-collected) textures
    give their ``TextureSlot`` back here, keyed by size class, format and
    sampler settings, and the next texture of a compatible size takes it, with
    the pipelines already built for it. Free slots are kept up to
    ``_POOL_BYTES``, oldest dropped first. The cap is soft: the most recently
    released image is always kept, however big. Evicting it instead would make
    a big texture created and released every frame build a new image and
    pipeline each frame, which leaks (about 2 KB of pipeline memory, plus the
    image's churn) and costs far more than holding one image until the next
    release.

    A free image of an exact size (an Fbo's, or a wrapping or mipmapped
    Texture's) serves only that size again, so at most ``_POOL_EXACT_FREE`` of
    them are kept, oldest dropped first: Fbos of a new size every frame keep a
    bounded number of images and pipelines, though each new size still builds
    its own. Dropping ``_EXACT_CHURN_SIZES`` of different sizes within
    ``_EXACT_CHURN_FRAMES`` frames warns once.

    Args:
        ctx: The zengl context.
        pipelines: The renderer's PipelineCache, to drop a slot's pipelines.

    Attributes:
        created: How many images the pool has created, for tests.
        dropped: How many free images it has released to stay in budget.
    """

    def __init__(self, ctx, pipelines) -> None:
        self.ctx = ctx
        self.pipelines = pipelines
        self.created = 0
        self.dropped = 0
        self._free = {}  # key -> [slot, ...], most recent last
        self._lru = {}  # slot -> None, oldest first (dicts keep insertion order)
        self._exact = {}  # the free slots with slot.exact, the same way
        self._bytes = 0
        self._bytes_dropped = 0  # to stay under _POOL_BYTES, for its warning
        self._exact_drops = {}  # exact size -> frame it was last dropped
        self._exact_warned = False
        # Slots of textures collected by the GC, freed at the next safe point
        # (finalisers make no GL calls and touch no dict).
        self._collected = []

    @staticmethod
    def key_for(
        width: int, height: int, format: str, sampler: dict, levels: int = 1, exact: bool = False
    ) -> tuple:
        """Returns the pool key of a ``width`` x ``height`` texture.

        ``exact`` asks for an image of exactly that size (for wrapping and
        mipmaps), not a size class.
        """
        size = (width, height) if exact else (_size_class(width), _size_class(height))
        return size, format, tuple(sorted(sampler.items())), levels

    def acquire(
        self,
        width: int,
        height: int,
        format: str,
        sampler: dict,
        levels: int = 1,
        exact: bool = False,
    ):
        """Returns ``(slot, reused)``: a free slot that fits, or a new one.

        Args:
            width: The texture's width in pixels.
            height: The texture's height in pixels.
            format: The zengl format.
            sampler: The zengl sampler settings.
            levels: Mipmap levels.
            exact: Make the image exactly ``width`` x ``height`` rather than a
                size class (an Fbo renders into its whole image; wrapping and
                mipmaps need it too).
        """
        self.drain()
        key = self.key_for(width, height, format, sampler, levels, exact)
        free = self._free.get(key)
        if free:
            slot = free.pop()
            del self._lru[slot]
            self._exact.pop(slot, None)
            self._bytes -= self._nbytes(slot)
            slot.premultiplied = slot.bottom_up = False  # an Fbo sets them again
            return slot, True
        self.created += 1
        return TextureSlot(self.ctx.image(key[0], format, levels=levels), key, exact), False

    def release(self, slot: TextureSlot) -> None:
        """Takes back a slot no Texture uses any more."""
        self._free.setdefault(slot.key, []).append(slot)
        self._lru[slot] = None
        if slot.exact:
            self._exact[slot] = None
            if len(self._exact) > _POOL_EXACT_FREE:
                self._drop(next(iter(self._exact)))
        self._bytes += self._nbytes(slot)
        while self._bytes > _POOL_BYTES and len(self._lru) > 1:
            self._drop(next(iter(self._lru)))
            self._bytes_dropped += 1
            if self._bytes_dropped == _POOL_CHURN_WARNING:
                warnings.warn(
                    f"Kiln has freed {self._bytes_dropped} pooled textures to stay under "
                    f"{_POOL_BYTES >> 20} MB: textures are being created faster than they can "
                    "be reused, and each new one costs a pipeline build. Keep a Texture and "
                    "upload() into it instead. (Warned once.)",
                    RuntimeWarning,
                    stacklevel=4,
                )

    def _drop(self, slot: TextureSlot) -> None:
        """Releases a free slot's image and pipelines; warns once on exact-size churn."""
        del self._lru[slot]
        free = self._free[slot.key]
        free.remove(slot)
        if not free:
            del self._free[slot.key]
        self._bytes -= self._nbytes(slot)
        self.pipelines.release_owner(slot)
        self.ctx.release(slot.image)
        self.dropped += 1
        if self._exact.pop(slot, False) is None and not self._exact_warned:
            now = _state.frame_num
            drops = self._exact_drops
            drops[slot.size] = now
            if len(drops) >= _EXACT_CHURN_SIZES:
                for size, frame in list(drops.items()):
                    if frame < now - _EXACT_CHURN_FRAMES:
                        del drops[size]
            if len(drops) >= _EXACT_CHURN_SIZES:
                self._exact_warned = True
                warnings.warn(
                    f"Kiln has freed pooled images of {len(drops)} different exact sizes in "
                    f"{_EXACT_CHURN_FRAMES} frames. An Fbo (or a Texture that repeats, mirrors "
                    "or has mipmaps) gets an image of exactly its size, and every new size "
                    "costs a new image and pipelines: give it a fixed size and keep it, rather "
                    "than one sized to each frame's content. (Warned once.)",
                    RuntimeWarning,
                    stacklevel=5,
                )

    def release_later(self, slot: TextureSlot) -> None:
        """Takes back the slot of a garbage-collected Texture, at the next ``drain``."""
        self._collected.append(slot)

    def drain(self) -> None:
        """Takes back the slots of collected textures (from ``begin_frame`` and ``acquire``)."""
        collected = self._collected
        while collected:
            self.release(collected.pop())

    @staticmethod
    def _nbytes(slot: TextureSlot) -> int:
        n = slot.size[0] * slot.size[1] * _BYTES_PER_PIXEL[slot.format]
        return n * 4 // 3 if slot.levels > 1 else n


class VboStorage:
    """The pooled GPU buffers of a Vbo.

    Like a ``TextureSlot`` it belongs to one Vbo at a time and owns the
    pipelines that draw it (it has a pipeline-cache ``_key``), so they
    outlive the Vbo and serve the next one.

    Attributes:
        key: The pool key, ``(vertex capacity, index capacity, attributes,
            access)``; ``attributes`` is a sorted tuple of ``(buffer, zengl
            format)`` for the buffers besides vertices and indices.
        buffers: The zengl buffers by name: ``"vertices"`` (float32x3),
            ``"colors"`` (unorm8x4, straight alpha), ``"tex_coords"``
            (float32x2), ``"normals"`` (float32x3), ``"@" + name`` for a named
            attribute, and ``"indices"`` (uint32); all but the vertices only if
            the key has them. Each holds its capacity's elements.
        formats: The zengl format of each buffer but the indices; a per-instance
            one ends ``" /i"``.
        generations: Per buffer rewritten mid-frame, every generation of it
            (see "Vbo batch"); ``buffers`` holds the current one.
        current: The buffers whose current generation isn't 0, name -> index.
        read_serial: The frame serial of the last draw of this storage.
        read_gens: The ``VboBinding.gens`` that frame's draws read.
    """

    __slots__ = (
        "_key",
        "key",
        "buffers",
        "formats",
        "generations",
        "current",
        "read_serial",
        "read_gens",
    )

    def __init__(self, key, buffers) -> None:
        self._key = next_owner_key()
        self.key = key
        self.buffers = buffers
        self.formats = {"vertices": "3f", **dict(key[3])}
        self.generations = {}
        self.current = {}
        self.read_serial = -1
        self.read_gens = set()


class VboBinding:
    """What a Vbo segment's pipeline bakes in.

    Its ``_key`` is the pipeline-cache key part ``(storage key, texture slot
    key or 0, mode, indexed, gens)``; the first two are owners, so releasing
    either releases the pipelines.

    Attributes:
        storage: The VboStorage drawn.
        slot: The TextureSlot sampled, or None.
        mode: The PrimitiveMode value, zengl's name of the topology.
        indexed: Drawn with the storage's index buffer.
        gens: The storage's ``current`` generations when drawn, as sorted
            ``(buffer, generation)`` pairs; ``()`` when all are 0.
    """

    __slots__ = ("storage", "slot", "mode", "indexed", "gens", "_key")

    def __init__(self, storage, slot, mode: str, indexed: bool) -> None:
        self.storage = storage
        self.slot = slot
        self.mode = mode
        self.indexed = indexed
        self.gens = tuple(sorted(storage.current.items())) if storage.current else ()
        self._key = (storage._key, 0 if slot is None else slot._key, mode, indexed, self.gens)

    def buffer(self, name: str):
        """The zengl buffer ``name`` of the generation this draw reads."""
        generations = self.storage.generations.get(name)
        if generations is None:
            return self.storage.buffers[name]
        return generations[dict(self.gens).get(name, 0)]

    def __eq__(self, other) -> bool:
        return type(other) is VboBinding and other._key == self._key

    def __hash__(self) -> int:
        return hash(self._key)


# The bytes per element of each built-in Vbo buffer, and their zengl formats.
_VBO_STRIDE = {"vertices": 12, "colors": 4, "tex_coords": 8, "normals": 12, "indices": 4}
_VBO_FORMAT = {"vertices": "3f", "colors": "4nu1", "tex_coords": "2f", "normals": "3f"}
# Free Vbo storages kept for reuse, up to this many bytes (the most recently freed is always kept).
_VBO_POOL_BYTES = 128 << 20
# At most this many generations of one buffer per frame (see "Vbo batch"); a rewrite
# beyond them renders the frame so far first instead.
_MAX_GENERATIONS = 16


class VboPool:
    """Reuses the GPU buffers of released Vbos.

    The same idea as ``TexturePool``: zengl keeps memory for every pipeline it
    builds, and a pipeline bakes in its buffers, so a Vbo created and dropped
    every frame must not build pipelines every frame. A released or
    garbage-collected Vbo gives its ``VboStorage`` back here, keyed by size
    class and attributes, and the next compatible Vbo takes it with the
    pipelines already built.

    Args:
        ctx: The zengl context.
        pipelines: The renderer's PipelineCache, to drop an evicted storage's pipelines.

    Attributes:
        created: How many storages the pool has created, for tests.
        dropped: How many free storages it has released to stay in budget.
    """

    def __init__(self, ctx, pipelines) -> None:
        self.ctx = ctx
        self.pipelines = pipelines
        self.created = 0
        self.dropped = 0
        self._free = {}  # key -> [storage, ...], most recent last
        self._lru = {}  # storage -> None, oldest first
        self._bytes = 0
        self._collected = []  # storages of collected Vbos, freed at the next safe point

    @staticmethod
    def key_for(
        vertices: int, indices: int, instances: int, attributes: dict, access: str
    ) -> tuple:
        """Returns the pool key for a Vbo of these element counts and buffers.

        Args:
            vertices: The vertex count.
            indices: The index count.
            instances: The largest per-instance attribute's count (0: none).
            attributes: Buffer name -> zengl format, for the buffers besides
                the vertices and indices (per-instance formats end ``" /i"``).
            access: The zengl buffer access hint.
        """
        return (
            _count_class(vertices),
            _count_class(indices) if indices else 0,
            _count_class(instances) if instances else 0,
            tuple(sorted(attributes.items())),
            access,
        )

    def acquire(self, key: tuple) -> VboStorage:
        """Returns a free storage with this key, or a new one (``created`` counts those)."""
        self.drain()
        free = self._free.get(key)
        if free:
            storage = free.pop()
            del self._lru[storage]
            self._bytes -= self._nbytes(storage)
            return storage
        self.created += 1
        cap, index_cap, instance_cap, attributes, access = key
        make = self.ctx.buffer
        buffers = {"vertices": make(size=cap * 12, access=access)}
        for name, layout in attributes:
            n = instance_cap if layout.endswith("/i") else cap
            buffers[name] = make(size=n * zengl.calcsize(layout), access=access)
        if index_cap:
            buffers["indices"] = make(size=index_cap * 4, access=access, index=True)
        return VboStorage(key, buffers)

    def release(self, storage: VboStorage) -> None:
        """Takes back a storage no Vbo uses any more, at generation 0."""
        for name in storage.current:
            storage.buffers[name] = storage.generations[name][0]
        storage.current.clear()
        storage.read_serial = -1
        storage.read_gens = set()
        self._free.setdefault(storage.key, []).append(storage)
        self._lru[storage] = None
        self._bytes += self._nbytes(storage)
        while self._bytes > _VBO_POOL_BYTES and len(self._lru) > 1:
            oldest = next(iter(self._lru))
            del self._lru[oldest]
            free = self._free[oldest.key]
            free.remove(oldest)
            if not free:
                del self._free[oldest.key]
            self._bytes -= self._nbytes(oldest)
            self.pipelines.release_owner(oldest)
            for name, buffer in oldest.buffers.items():
                for generation in oldest.generations.get(name, (buffer,)):
                    self.ctx.release(generation)
            self.dropped += 1

    def rewrite_target(self, storage: VboStorage, name: str, serial: int):
        """Returns the buffer a whole rewrite of ``name`` writes into (see "Vbo batch").

        It is the lowest generation of the buffer that no draw of frame
        ``serial`` has read, made on first use, and becomes the current one.
        Returns None when ``_MAX_GENERATIONS`` are all read this frame.
        """
        read = set()
        if storage.read_serial == serial:
            read = {dict(gens).get(name, 0) for gens in storage.read_gens}
        generation = 0
        while generation in read:
            generation += 1
        if generation >= _MAX_GENERATIONS:
            return None
        generations = storage.generations.get(name)
        if generations is None:
            if generation == 0:
                return storage.buffers[name]  # the usual case: no draw read it this frame
            # buffers[name] is generation 0 until a first switch.
            generations = storage.generations[name] = [storage.buffers[name]]
        while len(generations) <= generation:
            size = generations[0].size
            index = name == "indices"
            generations.append(self.ctx.buffer(size=size, access=storage.key[-1], index=index))
        storage.buffers[name] = generations[generation]
        if generation:
            storage.current[name] = generation
        else:
            storage.current.pop(name, None)
        return generations[generation]

    def release_later(self, storage: VboStorage) -> None:
        """Takes back the storage of a garbage-collected Vbo, at the next ``drain``."""
        self._collected.append(storage)

    def drain(self) -> None:
        """Takes back the storages of collected Vbos (from ``begin_frame`` and ``acquire``)."""
        collected = self._collected
        while collected:
            self.release(collected.pop())

    @staticmethod
    def _nbytes(storage: VboStorage) -> int:
        buffers = storage.buffers
        extra = sum(b.size for gens in storage.generations.values() for b in gens[1:])
        return sum(b.size for b in buffers.values()) + extra
