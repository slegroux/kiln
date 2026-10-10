"""PipelineCache: every zengl pipeline the renderer draws with, built once on first use.

A pipeline bakes in its program, blend state, framebuffer and sampled images,
and zengl keeps about 1-1.5 KB of memory per pipeline it creates, even after
release. So the renderer never builds pipelines per frame: it asks this cache
for the one a segment needs, keyed by

    (kind, blend, target, texture, shader)

- ``kind``: the batch (``SDF``, ``MESH``, ``TEX``, ...), which picks the builder.
- ``blend``: the ``BlendMode``.
- ``target``, ``texture``, ``shader``: the owner objects' ``_key`` (a serial
  number from ``next_owner_key``), or None for the window's render target, no
  texture and the built-in shader.

Owners are keyed by serial number, not by the object, so the cache never
keeps a ``Texture`` (or, later, an ``Fbo`` or ``Shader``) alive. An owner
releases its pipelines with ``release_owner`` when it is released.

zengl 2.7.3 cannot point an existing pipeline's sampler at a different image
(resources become a fixed descriptor set at creation, and ``Pipeline`` exposes
only its counts, viewport and uniforms), so a texture is part of the key
rather than a binding slot. The count stays bounded: pipelines exist only for
the (texture, blend) pairs actually drawn, and die with their texture.

Builds after the first for a ``(kind, shader)`` pass the first pipeline as
zengl's ``template``, which reuses the compiled program (~55 us instead of
~370 us).
"""

import itertools

_owner_keys = itertools.count(1)


def next_owner_key() -> int:
    """Returns a new serial number for an object that owns cached pipelines."""
    return next(_owner_keys)


def _key(owner) -> int | None:
    return None if owner is None else owner._key


class PipelineCache:
    """Gets or builds the zengl pipelines of the renderer. Kiln-specific, no oF equivalent.

    Each kind registers a builder, ``build(blend, target, texture, shader,
    template) -> Pipeline``, which must pass every per-key setting
    (resources, uniforms, blend, framebuffer, viewport, vertex buffers)
    explicitly, because ``template`` may come from a pipeline with other
    owners.

    Args:
        ctx: The zengl context.

    Attributes:
        builds: How many pipelines have been built so far, for tests.
    """

    def __init__(self, ctx) -> None:
        self.ctx = ctx
        self.builds = 0
        self._builders = {}
        # key -> (pipeline, writable int view of its u_base uniform, or None)
        self._entries = {}
        # (kind, shader key) -> the key of a live entry to use as a template
        self._templates = {}

    def register(self, kind: int, build) -> None:
        """Sets the builder for ``kind``.

        Args:
            kind: A batch constant.
            build: ``build(blend, target, texture, shader, template)``, returning
                a new zengl pipeline. ``template`` is None or a live pipeline
                with the same program.
        """
        self._builders[kind] = build

    def get(self, kind: int, blend, target=None, texture=None, shader=None):
        """Returns the pipeline for this key, building it on first use.

        Args:
            kind: The batch.
            blend: The blend mode, or None for kinds that don't blend.
            target: The render target's owner (None: the window's target).
            texture: The sampled texture, or None.
            shader: The user shader, or None for the built-in one.

        Returns:
            ``(pipeline, u_base)``: the pipeline and a writable int view of its
            ``u_base`` uniform, or None if it has none.
        """
        key = (kind, blend, _key(target), _key(texture), _key(shader))
        entry = self._entries.get(key)
        if entry is None:
            program = (kind, key[4])
            template_key = self._templates.get(program)
            template = None if template_key is None else self._entries[template_key][0]
            pipeline = self._builders[kind](blend, target, texture, shader, template)
            uniforms = pipeline.uniforms
            base = uniforms["u_base"].cast("i") if uniforms and "u_base" in uniforms else None
            entry = self._entries[key] = (pipeline, base)
            if template_key is None:
                self._templates[program] = key
            self.builds += 1
        return entry

    def keys(self) -> list[tuple]:
        """Returns the keys of the live pipelines."""
        return list(self._entries)

    def items(self):
        """Returns ``(key, pipeline)`` for every live pipeline."""
        return [(key, entry[0]) for key, entry in self._entries.items()]

    def __len__(self) -> int:
        return len(self._entries)

    def release_where(self, predicate) -> None:
        """Releases every pipeline whose key satisfies ``predicate(key)``.

        Args:
            predicate: Called with each key ``(kind, blend, target, texture,
                shader)``, owners as serial numbers or None.
        """
        doomed = [key for key in self._entries if predicate(key)]
        for key in doomed:
            pipeline, _ = self._entries.pop(key)
            self.ctx.release(pipeline)
        if doomed:
            self._templates = {
                program: key for program, key in self._templates.items() if key in self._entries
            }
            # Promote another live pipeline of the same program, if any.
            for key in self._entries:
                self._templates.setdefault((key[0], key[4]), key)

    def release_owner(self, owner) -> None:
        """Releases every pipeline that draws into, samples or runs ``owner``.

        Args:
            owner: A Texture (or, later, an Fbo or Shader) with a ``_key``.
        """
        k = owner._key
        self.release_where(lambda key: k in (key[2], key[3], key[4]))

    def clear(self) -> None:
        """Releases every pipeline."""
        self.release_where(lambda key: True)
