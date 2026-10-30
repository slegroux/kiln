"""PipelineCache: every zengl pipeline the renderer draws with, built once on first use.

A pipeline bakes in its program, blend state, framebuffer and sampled images,
and zengl keeps about 1-1.5 KB of memory per pipeline it creates, even after
release. So the renderer never builds pipelines per frame: it asks this cache
for the one a segment needs, keyed by

    (kind, blend, target, texture, shader)

- ``kind``: the batch (``SDF``, ``MESH``, ``TEX``, ...), which picks the builder.
- ``blend``: the ``Blend``.
- ``target``, ``texture``, ``shader``: the owner objects' ``_key`` (a serial
  number from ``next_owner_key``), or None for the window's render target, no
  texture and the built-in shader.

Owners are keyed by serial number, not by the object, so the cache never keeps a
Texture, Fbo, Vbo or Shader alive. An owner releases its pipelines with
``release_owner`` when it is released.

zengl 2.7.3 cannot point an existing pipeline's sampler at a different image
(resources become a fixed descriptor set at creation, and ``Pipeline`` exposes
only its counts, viewport and uniforms), so a texture is part of the key
rather than a binding slot. The count stays bounded: pipelines exist only for
the (texture, blend) pairs actually drawn, and a texture's "owner" is the
pooled image it draws from (``TextureSlot`` in renderer.py), which outlives
the Texture and is reused by the next texture of a compatible size. So a
texture created and released every frame reuses the same pipelines.

A Vbo draw bakes in its buffers, primitive mode and indexing as well, so for
the ``VBO`` and ``RAW`` kinds the ``texture`` part is a tuple ``(storage key, texture slot key
or 0, mode, indexed, buffer generations)``, whose first two items are owners
(``VboBinding`` in renderer.py).

Each ``(kind, shader)`` program is compiled once: the cache pins a template
pipeline per program, built from source against permanent placeholder
resources and never released with an owner, and every pipeline is then built
from that template, which reuses the compiled program (~55 us instead of
~370 us, and none of the ~48 KB zengl and the driver keep per program link).
"""

import itertools

_owner_keys = itertools.count(1)


def next_owner_key() -> int:
    """Returns a new serial number for an object that owns cached pipelines."""
    return next(_owner_keys)


def _key(owner) -> int | tuple | None:  # an owner's key: an int, or a Vbo draw's tuple
    return None if owner is None else owner._key


def _program(shader_key):
    """The program part of a shader key: a user shader's state keys as (shader, bound slots...)."""
    return shader_key[0] if type(shader_key) is tuple else shader_key


def _uses(key: tuple, k: int) -> bool:
    texture, shader = key[3], key[4]
    if type(texture) is tuple:  # a Vbo draw's (storage key, texture slot key, mode, ...)
        texture = k if k in texture[:2] else None
    return k in (key[2], texture, shader) or (type(shader) is tuple and k in shader)


class PipelineCache:
    """Gets or builds the zengl pipelines of the renderer.

    Each kind registers a builder, ``build(blend, target, texture, shader,
    template) -> Pipeline``. Called with ``template=None`` (and blend, target
    and texture None), it returns the kind's template: a pipeline built from
    source against permanent resources, never rendered. Otherwise it builds
    from ``template`` and must pass every per-key setting (resources,
    uniforms, blend, framebuffer, viewport, vertex buffers) explicitly.

    Args:
        ctx: The zengl context.

    Attributes:
        builds: How many cached pipelines have been built so far, for tests.
        source_builds: How many templates have been compiled from source, for
            tests: one per ``(kind, shader)`` for the life of the context.
    """

    def __init__(self, ctx) -> None:
        self.ctx = ctx
        self.builds = 0
        self.source_builds = 0
        self._builders = {}
        # key -> (pipeline, writable int view of its kiln_base uniform, or None)
        self._entries = {}
        # (kind, shader key) -> the pinned template pipeline of that program
        self._templates = {}
        # Keys of owners collected by the GC, released at the next ``drain``.
        self._collected = []

    def register(self, kind: int, build) -> None:
        """Sets the builder for ``kind``.

        Args:
            kind: A batch constant.
            build: ``build(blend, target, texture, shader, template)``, returning
                a new zengl pipeline; see the class docstring.
        """
        self._builders[kind] = build

    def get(self, kind: int, blend, target=None, texture=None, shader=None):
        """Returns the pipeline for this key, building it on first use.

        Args:
            kind: The batch.
            blend: The blend mode, or None for kinds that don't blend.
            target: The render target's owner (None: the window's target).
            texture: The sampled texture's owner, or None.
            shader: The user shader, or None for the built-in one.

        Returns:
            ``(pipeline, kiln_base)``: the pipeline and a writable int view of its
            ``kiln_base`` uniform, or None if it has none.
        """
        key = (kind, blend, _key(target), _key(texture), _key(shader))
        entry = self._entries.get(key)
        if entry is None:
            template = self.template(kind, shader)
            pipeline = self._builders[kind](blend, target, texture, shader, template)
            uniforms = pipeline.uniforms
            base = uniforms["kiln_base"].cast("i") if uniforms and "kiln_base" in uniforms else None
            entry = self._entries[key] = (pipeline, base)
            self.builds += 1
        return entry

    def template(self, kind: int, shader=None):
        """Returns the pinned template of ``(kind, shader)``, compiling it on first use.

        A user shader's key may be a tuple ``(shader key, bound slot keys...)``
        (its uniforms bind textures); the program, and so the template, is
        the first item's.

        Args:
            kind: The batch.
            shader: The user shader (state), or None for the built-in one.
        """
        program = (kind, _program(_key(shader)))
        template = self._templates.get(program)
        if template is None:
            template = self._builders[kind](None, None, None, shader, None)
            self._templates[program] = template
            self.source_builds += 1
        return template

    def keys(self) -> list[tuple]:
        """Returns the keys of the live pipelines (templates aside)."""
        return list(self._entries)

    def items(self):
        """Returns ``(key, pipeline)`` for every live pipeline (templates aside)."""
        return [(key, entry[0]) for key, entry in self._entries.items()]

    def __len__(self) -> int:
        return len(self._entries)

    def release_where(self, predicate) -> None:
        """Releases every pipeline whose key satisfies ``predicate(key)``.

        Templates are kept, so later builds still skip compiling.

        Args:
            predicate: Called with each key ``(kind, blend, target, texture,
                shader)``, owners as serial numbers or None.
        """
        # A list first: a finaliser running during the scan must not change the dict.
        doomed = [key for key in list(self._entries) if predicate(key)]
        for key in doomed:
            entry = self._entries.pop(key, None)
            if entry is not None:
                self.ctx.release(entry[0])

    def release_sampling(self, k: int) -> None:
        """Releases the pipelines that sample the texture slot keyed ``k``.

        Pipelines bake in the slot's sampler, so they go when it changes: those that
        draw with it as their texture, and those of a shader that samples it (the slot
        keys after the shader's own, in the shader part). Pipelines that draw into the
        slot stay.
        """

        def samples(key: tuple) -> bool:
            texture, shader = key[3], key[4]
            if texture == k or (type(texture) is tuple and texture[1] == k):
                return True
            return type(shader) is tuple and k in shader[1:]

        self.release_where(samples)

    def release_owner(self, owner) -> None:
        """Releases every pipeline that draws into, samples or runs ``owner``.

        A shader owner's template goes too, since nothing can use it again.

        Args:
            owner: A TextureSlot, Fbo, Vbo storage or Shader with a ``_key``.
        """
        self._release_key(owner._key)

    def release_later(self, k: int) -> None:
        """Releases the pipelines of the owner keyed ``k`` at the next ``drain``.

        For finalisers, which must not touch GL or the cache's dicts.
        """
        self._collected.append(k)

    def drain(self) -> None:
        """Releases the pipelines of owners collected since the last call (each frame start)."""
        collected = self._collected
        while collected:
            self._release_key(collected.pop())

    def _release_key(self, k: int) -> None:
        self.release_where(lambda key: _uses(key, k))
        for program in [p for p in self._templates if p[1] == k]:
            self.ctx.release(self._templates.pop(program))

    def clear(self) -> None:
        """Releases every pipeline, templates included."""
        self.release_where(lambda key: True)
        for template in self._templates.values():
            self.ctx.release(template)
        self._templates.clear()
