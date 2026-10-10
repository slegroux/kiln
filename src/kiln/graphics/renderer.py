"""Renderer2D: the offscreen target and the per-frame draw batches.

All GL work in Kiln lives in this module, so a different backend is a one-file
swap. Drawing functions never call GL; they append to CPU batches that
``end_frame`` flushes in a handful of draws.

SDF instance records
--------------------

The SDF instance batch is an ``array('f')`` of 20-float records, one per shape:

    [m00 m01 m10 m11 tx ty | g0 g1 g2 g3 g4 g5 g6 g7 | r g b a | kind stroke_w]

- ``m00 m01 m10 m11 tx ty``: the 2x3 matrix that maps shape-local coordinates
  to window points, ``world = (m00 x + m01 y + tx, m10 x + m11 y + ty)``.
- ``g0..g7``: the shape's geometry in local coordinates, per kind (table below).
- ``r g b a``: the colour, straight (not premultiplied) alpha, in [0, 1]
  (the style's private ``_rgba``; the public ``Style.color`` is 0-255).
- ``kind``: one of the ``KIND_*`` values; it selects the bounding quad in
  ``sdf.vert`` and the signed distance function in ``sdf.frag``.
- ``stroke_w``: ``-1`` fills the shape (``STROKE_FILL``); a value ``>= 0``
  strokes its outline that many points wide, centred on the outline, whatever
  the matrix's scale (as in oF). Width 0 draws nothing.

Geometry slots per kind (the single source of truth; unused slots are 0):

    | Kind         | g0 | g1 | g2   | g3    | g4   | g5   | g6   | g7   |
    |--------------|----|----|------|-------|------|------|------|------|
    | circle       | cx | cy | r    |       |      |      |      |      |
    | ellipse      | cx | cy | rx   | ry    |      |      |      |      |
    | rect         | cx | cy | hw   | hh    |      |      |      |      |
    | rounded rect | cx | cy | hw   | hh    | r_tl | r_tr | r_br | r_bl |
    | line         | x1 | y1 | x2   | y2    |      |      |      |      |
    | triangle     | x1 | y1 | x2   | y2    | x3   | y3   |      |      |
    | glyph        | x  | y  | code | scale |      |      |      |      |

``(cx, cy)`` is a centre and ``hw``/``hh`` are half extents, so ``RectMode`` is
resolved in Python. A rounded rect with one radius repeats it in all four
corner slots (top-left, top-right, bottom-right, bottom-left, in window
orientation before any transform). A triangle keeps its three vertices in
local space: the matrix stays in the record, so transforms, stroke width and
AA match every other kind. A line is always stroked (its SDF is unsigned), so
its record carries the line width in ``stroke_w`` even under ``fill()``.

Every kind's ``KIND_*`` value is pre-assigned in ``_KINDS`` below (circle 0,
ellipse 1, rect 2, rounded rect 3, line 4, triangle 5, glyph 6), so slices that
add kinds in parallel never collide. Implementing a kind means a ``case`` in
``sdf.vert`` (its oriented bounding quad) and a ``case`` in ``sdf.frag`` (its
signed distance). ``KIND_*`` are floats in the record and ints in the shaders'
``#define``.

The distance must be a true Euclidean distance near the outline
(``|grad d|`` close to 1), not just correct at its zero set: the stroke band
and the AA ramp are measured in ``d`` units, so a scaled approximation such as
``(length(p / r) - 1) * min(rx, ry)`` for an ellipse makes the stroke width
vary along the outline. Use an exact SDF (e.g. iq's ellipse, box, rounded box,
segment and triangle) or normalise ``d`` by its gradient.

Strokes stay ``stroke_w`` points wide on screen under any matrix (rotation,
non-uniform scale, shear): ``sdf.frag`` divides ``d`` by its screen-space
gradient to measure it in pixels, and ``sdf.vert`` grows each quad side by
half the stroke on screen. A line is the exception that proves the rule: its
ends go through the matrix in ``sdf.vert`` and it is built in window points.

Records reach the GPU through a texture, not a vertex buffer: ``end_frame``
uploads the whole frame's records once into an ``rgba32float`` image, 5 texels
(20 floats) per record and ``RECORDS_PER_ROW`` records per row, and
``sdf.vert`` reads record ``gl_InstanceID + u_base`` with ``texelFetch``. Each
segment sets ``u_base`` to its first record, so no buffer is rewritten between
draws (GL 4.1 has no base instance, and rewriting a buffer that an earlier draw
in the same frame still reads stalls the GPU on macOS). A mid-frame flush
(``load_data`` or ``release`` of a drawn texture, ``clear_alpha``) uploads only
the records added since the last upload, at their own rows: the frame keeps
an upload watermark, reset by ``begin_frame``, so records and mesh vertices
already drawn are never overwritten within a frame.

Mesh batch
----------

Custom shapes (``end_shape``, ``draw_bezier``, ``draw_curve``) are tessellated
on the CPU into triangles already in window points, 8 floats per vertex:
``[x y coverage stroke_px r g b a]``, colour straight alpha. ``coverage`` is 1
inside and ramps to 0 across the one-pixel anti-aliasing fringe.
``stroke_px`` is the stroke width in pixels, or -1 for fills: with
``BlendMode.DISABLED``, mesh.frag thresholds a stroke thinner than a pixel at
half its width, as sdf.frag does, so it doesn't vanish. ``end_frame``
uploads the frame's vertices once into one vertex buffer (a mid-frame flush
appends at the watermark, as for records), and each MESH segment is one draw
of its range with ``first_vertex`` and ``vertex_count``.

Textured quads (TEX)
--------------------

``Texture.draw`` (and ``Image.draw``) appends one 20-float record per quad to
the same instance array as the SDF shapes, so it is uploaded with them, once
per frame:

    [m00 m01 m10 m11 tx ty | x0 y0 x1 y1 u0 v0 u1 v1 | r g b a | u_max v_max]

- ``x0 y0 x1 y1``: the quad's top-left and bottom-right corners in local
  coordinates (``RectMode`` and the texture's anchor are resolved in Python).
- ``u0 v0 u1 v1``: the texture coordinates at those corners. Pixel rows are
  uploaded top row first, so ``v = 0`` is the image's top row.
- ``r g b a``: the tint, the current colour as for every shape (oF tints
  images with ``ofSetColor``), straight alpha in [0, 1].
- ``u_max v_max``: the last texel centre of the texture's pixels, in texture
  coordinates. A texture's pixels sit in the top-left corner of a pooled
  image that may be larger (see ``TexturePool``), so ``tex.frag`` clamps
  sampling to ``[half a texel, (u_max, v_max)]``: that is exactly
  ``clamp_to_edge`` for the pixels, whatever the pooled image's size.

``tex.vert`` builds the quad from the record (``u_base`` + ``gl_InstanceID``,
as ``sdf.vert`` does), grown by one pixel on screen, and ``tex.frag`` outputs
``texel * tint`` times the quad's analytic edge coverage, premultiplied: a
quad drawn on whole pixels covers its pixels exactly (coverage 1 inside, 0
in the grown fringe), and a rotated or fractional edge is anti-aliased like
every other shape. ``BlendMode.DISABLED`` writes the tinted texel as is
wherever coverage is at least one half. TEX segments count records, like SDF
ones, and are keyed by the texture's ``TextureSlot``.

Materials (user shaders)
------------------------

Every built-in fragment shader (``sdf.frag``, ``mesh.frag``, ``tex.frag``)
includes ``shaders/material.glsl`` as ``"kiln_material"`` and passes the
colour it computed (straight alpha) through ``kiln_shade(color, uv)``, which
fills a ``Material`` and calls ``vec4 shade(Material m)``. Coverage is applied
to shade()'s result afterwards, premultiplied, with the DISABLED rule, so a
material keeps every shape's anti-aliased edge. ``shade()`` itself is the
``"kiln_shade"`` include, at the very end of each frag, after ``main()`` (the
prelude forward-declares it). The built-in shade() returns ``m.color``, which
the compiler folds away. A ``Shader`` (shader.py) puts its user code there
instead, so nothing the user defines (a ``#define`` above all) reaches Kiln's
code. ``MATERIAL_KINDS`` lists the batches that run materials; every one of
them must include both. A Shader's segments carry a
``ShaderState``, an immutable snapshot of its uniform values and bound
textures: changing a uniform between draws starts a new segment, as oF's
immediate-mode ``setUniform`` would. A state's cache key is the shader's
``_key``, or ``(shader key, bound TextureSlot keys...)`` when its uniforms
bind textures, since samplers are baked into pipelines; the program, and so
the template, is the shader's. Material uv per batch: the shape's local
bounding box (SDF; lines run along and across), the texture's pixels (TEX),
0 (MESH, which has no texture coordinates yet).

Segments and blending
---------------------

Draw order across batches and blend modes is kept by the segment list: each
segment is ``[batch, blend_mode, first, count, target, texture, shader]``,
where ``first`` and ``count`` are measured in that batch's own units (records
for SDF and TEX, vertices for MESH). ``target`` (None: the window's target),
``texture`` (TEX only) and ``shader`` (None: built in) complete the key that
picks the segment's pipeline from the ``PipelineCache``. A new segment starts
whenever any part of the key changes, so consecutive draws of one texture
share one segment and one draw call, and draws of alternating textures take
one each. ``set_blend_mode`` and ``restore_style`` are the only ways to change
the blend mode, and both close the open segment when the mode changes.

Shaders output premultiplied colour, ``(rgb * a * coverage, a * coverage)``, so
anti-aliasing coverage weights every blend mode (see ``_BLEND``).
``BlendMode.DISABLED`` writes the colour unchanged, as glDisable(GL_BLEND)
does, and thresholds coverage at 0.5 instead of writing partial alpha.
"""

import re
import warnings
from array import array
from pathlib import Path

import numpy as np
import zengl

from kiln import _state
from kiln.graphics import bitmap_font
from kiln.graphics.matrix import IDENTITY
from kiln.graphics.pipeline_cache import PipelineCache, next_owner_key
from kiln.graphics.style import BlendMode, Style

_INV255 = 1.0 / 255.0

# openFrameworks' default background, ofColor(60).
DEFAULT_BACKGROUND = (60 * _INV255, 60 * _INV255, 60 * _INV255, 1.0)


# Batches a segment can belong to; register each one's length in Renderer2D._batch_len.
SDF = 1
MESH = 2  # custom-shape triangles, counted in vertices
TEX = 3  # textured quads, records in the SDF instance array
_OPAQUE = 4  # the clear_alpha pass (not a batch: never in a segment)
# The batches that run materials (see "Materials"), and how ShaderError names
# them. Each one's fragment shader includes "kiln_material" and "kiln_shade",
# and Shader compiles a material for every kind listed here when it loads.
MATERIAL_KINDS = {SDF: "shapes", MESH: "custom shapes", TEX: "images and textures"}

# The stroke_w value that marks a filled shape.
STROKE_FILL = -1.0

# SDF shape kinds; the shaders get the same values through the "kiln_kinds" include.
KIND_CIRCLE = 0.0
KIND_ELLIPSE = 1.0
KIND_RECT = 2.0
KIND_RECT_ROUNDED = 3.0
KIND_LINE = 4.0
KIND_TRIANGLE = 5.0
KIND_GLYPH = 6.0
_KINDS = {
    "KIND_CIRCLE": KIND_CIRCLE,
    "KIND_ELLIPSE": KIND_ELLIPSE,
    "KIND_RECT": KIND_RECT,
    "KIND_RECT_ROUNDED": KIND_RECT_ROUNDED,
    "KIND_LINE": KIND_LINE,
    "KIND_TRIANGLE": KIND_TRIANGLE,
    "KIND_GLYPH": KIND_GLYPH,
}

FLOATS_PER_INSTANCE = 20
FLOATS_PER_MESH_VERTEX = 8
_TEXELS_PER_RECORD = FLOATS_PER_INSTANCE // 4
# GL 4.1 guarantees textures at least 16384 texels wide; 2048 records use 10240.
RECORDS_PER_ROW = 2048
_TEXELS_PER_ROW = RECORDS_PER_ROW * _TEXELS_PER_RECORD
_FLOATS_PER_ROW = RECORDS_PER_ROW * FLOATS_PER_INSTANCE

_SHADER_DIR = Path(__file__).parent / "shaders"

# The material hook (see "Materials"): the prelude every fragment shader
# includes, the built-in shade(), and the first binding of a material's textures.
MATERIAL_PRELUDE = (_SHADER_DIR / "material.glsl").read_text()
BUILTIN_SHADE = "\nvec4 shade(Material m) {\n    return m.color;\n}\n"
MATERIAL_SAMPLER_BINDING = 2
# The macros Kiln's shaders define ("kiln_kinds"); a material's code #undefs them.
SHADER_MACROS = {**{k: int(v) for k, v in _KINDS.items()}, "RECORDS_PER_ROW": RECORDS_PER_ROW}

# The render target grows in steps of this many pixels per side, and shrinks
# after this many frames at under half its area (see Renderer2D.resize).
_TARGET_STEP = 256
_SHRINK_AFTER_FRAMES = 120


def _round_up(n: int) -> int:
    return min(-(-n // _TARGET_STEP) * _TARGET_STEP, 16384)


# Texture pool: free images kept for reuse, up to this many bytes (the most
# recently freed image is always kept), and a one-time warning after this many
# images have been dropped to stay under it.
_POOL_BYTES = 64 << 20
_POOL_CHURN_WARNING = 256
_BYTES_PER_PIXEL = {"rgba8unorm": 4, "rgba32float": 16}
_MAX_TEXTURE_SIDE = 16384


def _size_class(n: int) -> int:
    """Rounds a texture side up to its pool size class: 16, or 4 steps per octave above.

    17-20 -> 20, 390 -> 448, 560 -> 640, 1920 -> 2048: at most 25% more per side.
    """
    if n <= 16:
        return 16
    step = (1 << ((n - 1).bit_length() - 1)) // 4
    size = -(-n // step) * step
    return size if size <= _MAX_TEXTURE_SIDE else n


class TextureSlot:
    """A pooled zengl image that Textures store their pixels in. Kiln-specific, no oF equivalent.

    A slot belongs to one Texture at a time, which uses its top-left corner.
    It owns the TEX pipelines that sample it (it has a pipeline-cache
    ``_key``), so those pipelines outlive the Texture and serve the next one.

    Attributes:
        image: The zengl image.
        size: The image's (width, height), a size class per side.
        format: The zengl format, ``"rgba8unorm"`` or ``"rgba32float"``.
        sampler: The zengl sampler settings, a dict.
        key: The pool key, ``(size, format, sampler items)``.
    """

    __slots__ = ("_key", "image", "size", "format", "sampler", "key")

    def __init__(self, image, key) -> None:
        self._key = next_owner_key()
        self.image = image
        self.key = key
        self.size, self.format, sampler = key
        self.sampler = dict(sampler)


class TexturePool:
    """Reuses the zengl images of released Textures. Kiln-specific, no oF equivalent.

    zengl keeps about 2 KB of memory per pipeline it builds, even after
    release, so a texture created and released every frame must not build a
    pipeline every frame. Instead, released (and garbage-collected) textures
    give their ``TextureSlot`` back here, keyed by size class, format and
    sampler settings, and the next texture of a compatible size takes it, with
    the pipelines already built for it. Free slots are kept up to
    ``_POOL_BYTES`` (the most recent one always), oldest dropped first.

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
        self._bytes = 0
        # Slots of textures collected by the GC, freed at the next safe point
        # (finalisers make no GL calls and touch no dict).
        self._collected = []

    @staticmethod
    def key_for(width: int, height: int, format: str, sampler: dict) -> tuple:
        """Returns the pool key of a ``width`` x ``height`` texture."""
        return (_size_class(width), _size_class(height)), format, tuple(sorted(sampler.items()))

    def acquire(self, width: int, height: int, format: str, sampler: dict):
        """Returns ``(slot, reused)``: a free slot that fits, or a new one.

        Args:
            width: The texture's width in pixels.
            height: The texture's height in pixels.
            format: The zengl format.
            sampler: The zengl sampler settings.
        """
        self.drain()
        key = self.key_for(width, height, format, sampler)
        free = self._free.get(key)
        if free:
            slot = free.pop()
            del self._lru[slot]
            self._bytes -= self._nbytes(slot)
            return slot, True
        self.created += 1
        return TextureSlot(self.ctx.image(key[0], format), key), False

    def release(self, slot: TextureSlot) -> None:
        """Takes back a slot no Texture uses any more."""
        self._free.setdefault(slot.key, []).append(slot)
        self._lru[slot] = None
        self._bytes += self._nbytes(slot)
        while self._bytes > _POOL_BYTES and len(self._lru) > 1:
            oldest = next(iter(self._lru))
            del self._lru[oldest]
            self._free[oldest.key].remove(oldest)
            self._bytes -= self._nbytes(oldest)
            self.pipelines.release_owner(oldest)
            self.ctx.release(oldest.image)
            self.dropped += 1
            if self.dropped == _POOL_CHURN_WARNING:
                warnings.warn(
                    f"Kiln has freed {self.dropped} pooled textures to stay under "
                    f"{_POOL_BYTES >> 20} MB: textures are being created faster than they can "
                    "be reused, and each new one costs a pipeline build. Keep a Texture and "
                    "load_data() into it instead. (Warned once.)",
                    RuntimeWarning,
                    stacklevel=4,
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
        return slot.size[0] * slot.size[1] * _BYTES_PER_PIXEL[slot.format]


# Blend state per mode, for premultiplied shader output (k = a * coverage).
# The alpha channel always composes "over", so the target stays opaque over an
# opaque background. At k = 1 every mode equals openFrameworks' blend settings.
_ALPHA_OVER = {"src_alpha": "one", "dst_alpha": "one_minus_src_alpha", "op_alpha": "add"}
_BLEND = {
    BlendMode.DISABLED: None,
    # src * k + dst * (1 - k)
    BlendMode.ALPHA: {
        "enable": True,
        "src_color": "one",
        "dst_color": "one_minus_src_alpha",
        "op_color": "add",
        **_ALPHA_OVER,
    },
    # dst + src * k
    BlendMode.ADD: {
        "enable": True,
        "src_color": "one",
        "dst_color": "one",
        "op_color": "add",
        **_ALPHA_OVER,
    },
    # dst - src * k
    BlendMode.SUBTRACT: {
        "enable": True,
        "src_color": "one",
        "dst_color": "one",
        "op_color": "reverse_subtract",
        **_ALPHA_OVER,
    },
    # dst * (1 - k + k * src): no bright halo at AA edges
    BlendMode.MULTIPLY: {
        "enable": True,
        "src_color": "dst_color",
        "dst_color": "one_minus_src_alpha",
        "op_color": "add",
        **_ALPHA_OVER,
    },
    # dst + src * k * (1 - dst)
    BlendMode.SCREEN: {
        "enable": True,
        "src_color": "one_minus_dst_color",
        "dst_color": "one",
        "op_color": "add",
        **_ALPHA_OVER,
    },
}


_FULLSCREEN_VERT = """#version 330 core
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""
_OPAQUE_ALPHA_FRAG = """#version 330 core
layout (location = 0) out vec4 out_color;
void main() {
    out_color = vec4(0.0, 0.0, 0.0, 1.0);
}
"""


class Renderer2D:
    """Batches 2D drawing and renders it into a persistent offscreen image.

    Equivalent to ofGLProgrammableRenderer. The target is an ``rgba8unorm``
    image at least as large as the framebuffer; each frame draws into its
    ``pixel_size`` corner, which is blitted to the screen. Nothing clears it
    except the background, so turning the automatic background off keeps
    previous frames.

    Args:
        ctx: The zengl context.
        size: Logical size (window points), used for the projection.
        pixel_size: Target size in pixels.

    Attributes:
        bg_color: Background colour as four floats in [0, 1].
        size: The frame's size in points (the projection).
        pixel_size: The frame's size in pixels, the drawn corner of ``target``.
        target: The render target image, possibly larger than ``pixel_size``.
        background_auto: Clear to ``bg_color`` at the start of every frame.
        style: The current style. Change its blend mode only through
            ``set_blend_mode`` or ``restore_style``, and its colour only
            together with its ``_rgba`` (``set_color`` does both).
        matrix: The current 2x3 transform as six floats (m00, m01, m10, m11, tx, ty).
        matrix_stack: Matrices saved by push_matrix and not yet popped.
        style_stack: Styles saved by push_style and not yet popped.
        warned_underflow: A pop without a matching push has been warned about.
        instances: This frame's SDF and TEX instance records.
        mesh_blocks: This frame's mesh vertex blocks not uploaded yet, (m, 8)
            float32 arrays.
        segments: This frame's draw segments, in order.
        open_batch: The batch of the last segment, or None when the next draw
            must start a new segment.
        open_texture: The Texture of the last segment (TEX), else None.
        current_target: The owner of the target draws go to; None is the
            window's target.
        current_shader: The user shader draws run; None is the built-in one.
        pipelines: The PipelineCache every segment's pipeline comes from.
        textures: The TexturePool that Textures store their pixels in.
        draw_calls: Draws issued so far this frame (after the frame: in it).
    """

    def __init__(self, ctx, size: tuple[int, int], pixel_size: tuple[int, int]) -> None:
        self.ctx = ctx
        self.bg_color = DEFAULT_BACKGROUND
        self.background_auto = True
        self.style = Style()
        self.matrix = IDENTITY
        self.matrix_stack = []
        self.style_stack = []
        self._warned_unbalanced = False
        self.warned_underflow = False
        self.instances = array("f")
        self.segments = []
        self.open_batch = None
        self.open_texture = None
        # The owners (Textures, later Fbos and Shaders) the pending segments use;
        # it also keeps a drawn Texture alive until its draws are rendered.
        self._used = set()
        # Records and mesh vertices already uploaded this frame (the watermark).
        self._records_uploaded = 0
        self._mesh_uploaded = 0
        self.current_target = None
        self.current_shader = None
        self.draw_calls = 0
        self.target = None
        self.size = None
        self.pixel_size = None
        self._oversized_frames = 0
        self._clear_pending = True
        # The pending clear's colour. None (the start-up and resize clears) means
        # bg_color as it is at end_frame, so with the automatic background off a
        # set_background_color in setup still colours the first frame.
        self._clear_color = None
        # Each batch's current length in its own units, for segment first/count.
        self._batch_len = {SDF: self._sdf_len, MESH: self._mesh_len, TEX: self._sdf_len}
        self._includes = {
            "kiln_kinds": "\n".join(f"#define {k} {v}" for k, v in SHADER_MACROS.items()),
            "kiln_material": MATERIAL_PRELUDE,
            # The built-in material (see "Materials"); a Shader replaces it.
            "kiln_shade": BUILTIN_SHADE,
        }
        self._sdf_vert = (_SHADER_DIR / "sdf.vert").read_text()
        self._sdf_frag = (_SHADER_DIR / "sdf.frag").read_text()
        self._records = ctx.image((_TEXELS_PER_ROW, 1), "rgba32float")
        # --- glyph kind (item 10): the bitmap font atlas, created once ---
        self._glyph_atlas = ctx.image(bitmap_font.ATLAS_SIZE, "r8unorm", bitmap_font.atlas_pixels())
        # --- end glyph kind ---
        # Mesh batch state.
        self.mesh_blocks = []
        self._mesh_count = 0
        self._mesh_vert = (_SHADER_DIR / "mesh.vert").read_text()
        self._mesh_frag = (_SHADER_DIR / "mesh.frag").read_text()
        self._mesh_buffer = ctx.buffer(size=4096 * FLOATS_PER_MESH_VERTEX * 4)
        self._tex_vert = (_SHADER_DIR / "tex.vert").read_text()
        self._tex_frag = (_SHADER_DIR / "tex.frag").read_text()
        # Permanent stand-ins that the pipeline templates are built against.
        self._placeholder = ctx.image((1, 1), "rgba8unorm")
        # What a material's unbound sampler2D reads: transparent black.
        self._blank = ctx.image((1, 1), "rgba8unorm", bytes(4))
        self._placeholder_buffer = ctx.buffer(size=FLOATS_PER_MESH_VERTEX * 4)
        # Every pipeline is built on its first use and kept across frames.
        self.pipelines = PipelineCache(ctx)
        self.textures = TexturePool(ctx, self.pipelines)
        self.pipelines.register(SDF, self._build_sdf)
        self.pipelines.register(MESH, self._build_mesh)
        self.pipelines.register(TEX, self._build_tex)
        self.pipelines.register(_OPAQUE, self._build_opaque)
        self.resize(size, pixel_size)
        if self.target is None:
            raise ValueError(f"Renderer2D needs a non-empty size, got {size} / {pixel_size}")

    def resize(self, size: tuple[int, int], pixel_size: tuple[int, int]) -> None:
        """Matches the target and projection to a new window and framebuffer size.

        A zero width or height (a minimised window) is ignored, so the target
        and its contents survive until the window is restored. A new pixel
        size clears the target, as a new framebuffer would.

        The target image only grows: a frame draws into its bottom-left
        ``pixel_size`` corner through each pipeline's viewport, and
        ``present`` and ``read_pixels`` crop to it. So resizing within the
        image's size just updates uniforms and viewports. The image is
        replaced, and the cached pipelines that draw into it dropped (each
        rebuilds on its next use), only when the frame outgrows it, growing each
        side to a multiple of ``_TARGET_STEP`` pixels so a window dragged
        larger rebuilds every few hundred pixels rather than on every event.
        An image left more than twice the size it needs (after leaving
        fullscreen, say) shrinks at the start of a frame once it has stayed
        that way for ``_SHRINK_AFTER_FRAMES`` frames, so sizes that jump
        back and forth don't rebuild either. zengl keeps about 36 KB of
        memory per rebuild of the pipelines, which rebuilding on every resize
        event turned into a leak.

        Args:
            size: Window size in points.
            pixel_size: Framebuffer size in pixels.
        """
        size = (int(size[0]), int(size[1]))
        pixel_size = (int(pixel_size[0]), int(pixel_size[1]))
        if min(*size, *pixel_size) <= 0:
            return
        if self.target is not None and self.pixel_size == pixel_size and self.size == size:
            return
        self.size = size
        if self.pixel_size != pixel_size:
            self.pixel_size = pixel_size
            self._clear_pending = True
            self._clear_color = None
        w, h = pixel_size
        if self.target is None:
            self._new_target(pixel_size)
            return
        cw, ch = self.target.size
        if w <= cw and h <= ch:
            self._update_viewports()
        else:
            # Grow each side to a whole step, never narrowing a side.
            self._new_target((max(_round_up(w), cw), max(_round_up(h), ch)))

    def _new_target(self, size: tuple[int, int]) -> None:
        """Replaces the target with a ``size`` image, keeping the frame drawn so far."""
        old = self.target
        self.target = self.ctx.image(size, "rgba8unorm")
        if old is not None and not self._clear_pending:
            w, h = self.pixel_size
            old.blit(self.target, offset=(0, 0), size=(w, h), crop=(0, 0, w, h))
        self._oversized_frames = 0
        self._release_target_pipelines()
        if old is not None:
            self.ctx.release(old)

    def _release_target_pipelines(self) -> None:
        """Drops the cached pipelines that draw into the window's target, for a new target."""
        self.pipelines.release_where(lambda key: key[2] is None)

    def _shrink_if_oversized(self) -> None:
        """Shrinks the target once it has been over twice the needed size for a while."""
        w, h = _round_up(self.pixel_size[0]), _round_up(self.pixel_size[1])
        cw, ch = self.target.size
        if cw * ch <= 2 * w * h:
            self._oversized_frames = 0
            return
        self._oversized_frames += 1
        if self._oversized_frames >= _SHRINK_AFTER_FRAMES:
            self._new_target((w, h))

    def _update_viewports(self) -> None:
        """Points every pipeline at the current size, without rebuilding any."""
        viewport = (0, 0, *self.pixel_size)
        ratio = self.pixel_size[0] / self.size[0]
        for key, pipeline in self.pipelines.items():
            if key[2] is not None:
                continue  # an offscreen target keeps its own size
            pipeline.viewport = viewport
            uniforms = pipeline.uniforms or {}
            if "u_size" in uniforms:
                uniforms["u_size"].cast("f")[:] = array("f", self.size)
            if "u_pixel_ratio" in uniforms:
                uniforms["u_pixel_ratio"].cast("f")[0] = ratio

    # --- Pipeline builders (see PipelineCache) -----------------------------------

    def _target_settings(self, blend) -> dict:
        """The settings every built-in pipeline into the window's target shares."""
        return {
            "blend": _BLEND[blend],
            "framebuffer": [self.target],
            "viewport": (0, 0, *self.pixel_size),
        }

    def _template_settings(self) -> dict:
        """The placeholder settings a template is built with (it is never rendered)."""
        return {"framebuffer": [self._placeholder], "viewport": (0, 0, 1, 1)}

    def _records_sampler(self, image=None) -> dict:
        return {
            "type": "sampler",
            "binding": 0,
            "image": self._records if image is None else image,
            "min_filter": "nearest",
            "mag_filter": "nearest",
        }

    def _build_sdf(self, blend, target, texture, shader, template):
        if template is None:
            return self._compile(
                SDF,
                shader,
                vertex_shader=self._sdf_vert,
                fragment_shader=self._sdf_frag,
                includes=self._includes,
                layout=[
                    {"name": "u_records", "binding": 0},
                    {"name": "u_atlas", "binding": 1},  # glyph kind (item 10)
                ],
                resources=[
                    self._records_sampler(self._placeholder),
                    {"type": "sampler", "binding": 1, "image": self._glyph_atlas},
                ],
                topology="triangle_strip",
                vertex_count=4,
                **self._template_settings(),
            )
        kwargs = self._target_settings(blend)
        kwargs["resources"] = [
            self._records_sampler(),
            # glyph kind (item 10): the bitmap font atlas, sampled with texelFetch
            {"type": "sampler", "binding": 1, "image": self._glyph_atlas},
        ]
        kwargs["uniforms"] = {
            "u_size": self.size,
            # Strokes are measured in pixels in sdf.frag: points times this ratio.
            "u_pixel_ratio": self.pixel_size[0] / self.size[0],
            "u_base": 0,
            "u_blend_disabled": int(blend == BlendMode.DISABLED),
        }
        self._material_settings(SDF, shader, kwargs)
        # The template's compiled program is reused (~55 us vs ~370 us per pipeline).
        return self.ctx.pipeline(template=template, **kwargs)

    def _build_mesh(self, blend, target, texture, shader, template):
        layout = "2f 1f 1f 4f"
        if template is None:
            return self._compile(
                MESH,
                shader,
                vertex_shader=self._mesh_vert,
                fragment_shader=self._mesh_frag,
                includes=self._includes,
                topology="triangles",
                vertex_buffers=zengl.bind(self._placeholder_buffer, layout, 0, 1, 2, 3),
                **self._template_settings(),
            )
        kwargs = self._target_settings(blend)
        kwargs["uniforms"] = {
            "u_size": self.size,
            "u_blend_disabled": int(blend == BlendMode.DISABLED),
        }
        kwargs["vertex_buffers"] = zengl.bind(self._mesh_buffer, layout, 0, 1, 2, 3)
        self._material_settings(MESH, shader, kwargs)
        return self.ctx.pipeline(template=template, **kwargs)

    def _build_tex(self, blend, target, slot, shader, template):
        if template is None:
            return self._compile(
                TEX,
                shader,
                vertex_shader=self._tex_vert,
                fragment_shader=self._tex_frag,
                includes=self._includes,
                layout=[{"name": "u_records", "binding": 0}, {"name": "u_texture", "binding": 1}],
                resources=[
                    self._records_sampler(self._placeholder),
                    {"type": "sampler", "binding": 1, "image": self._placeholder},
                ],
                topology="triangle_strip",
                vertex_count=4,
                **self._template_settings(),
            )
        kwargs = self._target_settings(blend)
        kwargs["resources"] = [
            self._records_sampler(),
            {"type": "sampler", "binding": 1, "image": slot.image, **slot.sampler},
        ]
        kwargs["uniforms"] = {
            "u_size": self.size,
            # The anti-aliased edge is measured in pixels: points times this ratio.
            "u_pixel_ratio": self.pixel_size[0] / self.size[0],
            "u_base": 0,
            "u_blend_disabled": int(blend == BlendMode.DISABLED),
        }
        self._material_settings(TEX, shader, kwargs)
        return self.ctx.pipeline(template=template, **kwargs)

    # --- Materials (item 4): a Shader's code in the built-in pipelines -------------

    def _compile(self, kind: int, state, **kwargs):
        """Builds ``kind``'s template from source: built in, or with ``state``'s material.

        For a material, the user's ``shade()`` replaces the built-in one, its
        sampler2D uniforms get the bindings after the built-in ones (stand-ins
        until a texture is bound), and the uniforms the compiled program
        actually uses are found once and kept on the program for the
        pipelines built from this template. A compile error raises
        ShaderError, with the user's line numbers.
        """
        if state is None:
            return self.ctx.pipeline(**kwargs)
        program = state.program
        kwargs["includes"] = {**self._includes, "kiln_shade": program.include}
        layout, resources = kwargs.get("layout", []), kwargs.get("resources", [])
        # Every uniform the pipelines may set, and every texture. Those the
        # compiler removed (unused) raise KeyError or ValueError: drop them and retry.
        candidates = dict.fromkeys(
            ("u_size", "u_pixel_ratio", "u_base", "u_blend_disabled", *program.uniform_names)
        )
        samplers = {name: MATERIAL_SAMPLER_BINDING + i for i, name in enumerate(program.samplers)}
        while True:
            kwargs["layout"] = layout + [{"name": n, "binding": b} for n, b in samplers.items()]
            kwargs["resources"] = resources + [
                {"type": "sampler", "binding": b, "image": self._placeholder}
                for b in samplers.values()
            ]
            try:
                pipeline = self.ctx.pipeline(uniforms=candidates, **kwargs)
                break
            except KeyError as error:
                name = re.search(r'Uniform "([^"]+)" does not exist', str(error))
                if name is None or name.group(1) not in candidates:
                    raise
                del candidates[name.group(1)]
            except ValueError as error:
                name = re.search(r'Cannot set layout binding for "([^"]+)"', str(error))
                if name is None or name.group(1) not in samplers:
                    raise program.error(str(error), MATERIAL_KINDS[kind]) from None
                del samplers[name.group(1)]
        program.active[kind] = (frozenset(candidates), frozenset(samplers))
        return pipeline

    def _material_settings(self, kind: int, state, kwargs: dict) -> None:
        """Gives a pipeline built from a material's template its textures and uniforms.

        A no-op for the built-in material (``state`` None). The uniforms are
        the ones the program uses (see ``_compile``); ShaderState.apply
        writes their values before each of the pipeline's draws.
        """
        if state is None:
            return
        active, active_samplers = state.program.active[kind]
        given = kwargs["uniforms"]
        given.setdefault("u_pixel_ratio", self.pixel_size[0] / self.size[0])
        kwargs["uniforms"] = {name: given.get(name) for name in active}
        samplers = []
        for i, (name, slot) in enumerate(zip(state.program.samplers, state.slots, strict=True)):
            if name not in active_samplers:
                continue  # unused by this kind's compiled program
            sampler = {"type": "sampler", "binding": MATERIAL_SAMPLER_BINDING + i}
            if slot is None:
                sampler["image"] = self._blank
            else:
                sampler.update(image=slot.image, **slot.sampler)
            samplers.append(sampler)
        kwargs["resources"] = kwargs.get("resources", []) + samplers

    # --- end materials -------------------------------------------------------------

    def _build_opaque(self, blend, target, texture, shader, template):
        if template is None:
            return self.ctx.pipeline(
                vertex_shader=_FULLSCREEN_VERT,
                fragment_shader=_OPAQUE_ALPHA_FRAG,
                # rgb = dst, alpha = 1: the fragment's alpha replaces the target's.
                blend={
                    "enable": True,
                    "src_color": "zero",
                    "dst_color": "one",
                    "op_color": "add",
                    "src_alpha": "one",
                    "dst_alpha": "zero",
                    "op_alpha": "add",
                },
                topology="triangles",
                vertex_count=3,
                **self._template_settings(),
            )
        return self.ctx.pipeline(
            template=template, framebuffer=[self.target], viewport=(0, 0, *self.pixel_size)
        )

    def _sdf_len(self) -> int:
        return len(self.instances) // FLOATS_PER_INSTANCE

    def append_records(self, block: np.ndarray) -> None:
        """Appends a block of SDF records to the current segment, in order.

        Args:
            block: A C-contiguous float32 array of shape (n, 20) laid out as in
                the module docstring.
        """
        if len(block) == 0:
            return
        if self.open_batch != SDF:
            self.open_segment(SDF)
        # The memoryview shares the block's memory, so this is the only copy.
        self.instances.frombytes(memoryview(block).cast("B"))

    def _discard_batches(self) -> None:
        """Empties the frame's batches and resets the upload watermark (a new frame)."""
        del self.instances[:]
        self._records_uploaded = 0
        self._mesh_count = self._mesh_uploaded = 0
        self._discard_pending()

    def _discard_pending(self) -> None:
        """Drops the draws not rendered yet, keeping the records already uploaded."""
        del self.instances[self._records_uploaded * FLOATS_PER_INSTANCE :]
        self.mesh_blocks.clear()
        self._mesh_count = self._mesh_uploaded
        self._segments_done()

    def _segments_done(self) -> None:
        self.segments.clear()
        self._used.clear()
        self.open_batch = None
        self.open_texture = None

    def open_segment(self, batch: int, texture=None) -> None:
        """Starts a draw segment for ``batch`` with the current blend mode, target and shader.

        A segment that received no draws is dropped, and when the segment
        before it has the same key it is reopened instead, so toggling a mode
        back and forth without drawing costs no extra draw.

        Args:
            batch: The batch the next draws append to (``SDF``, ``MESH`` or ``TEX``).
            texture: The Texture the next TEX draws sample; None for other batches.
                The segment keeps its ``TextureSlot``.
        """
        segments = self.segments
        if segments:
            self._close_segment()
            if segments[-1][3] == 0:
                segments.pop()
        self.open_texture = texture
        blend = self.style.blend_mode
        target, shader = self.current_target, self.current_shader
        used = self._used
        if texture is not None:
            used.add(texture)
            texture = texture._slot
        if target is not None:
            used.add(target)
        if shader is not None:
            used.add(shader)
            # The snapshot of its uniforms and textures (Materials, item 4).
            shader = shader._segment_state(used)
        last = segments[-1] if segments else None
        if not (
            last
            and last[0] == batch
            and last[1] == blend
            and last[4] is target
            and last[5] is texture
            and last[6] is shader
        ):
            segments.append([batch, blend, self._batch_len[batch](), 0, target, texture, shader])
        self.open_batch = batch

    def _close_segment(self) -> None:
        if self.segments:
            seg = self.segments[-1]
            seg[3] = self._batch_len[seg[0]]() - seg[2]

    def set_blend_mode(self, mode: BlendMode) -> None:
        """Sets the blend mode for subsequent draws, starting a new segment if it changes.

        Args:
            mode: The new blend mode.
        """
        if mode != self.style.blend_mode:
            self.style.blend_mode = mode
            self.open_batch = None

    def restore_style(self, style: Style) -> None:
        """Makes ``style`` current, starting a new segment if the blend mode changes.

        Args:
            style: The style to restore, typically one saved by push_style. Its
                ``_rgba`` must match its ``color`` (``set_style`` makes sure).
        """
        if style.blend_mode != self.style.blend_mode:
            self.open_batch = None
        self.style = style

    def set_background(self, color: tuple[float, float, float, float]) -> None:
        """Sets the background colour and clears the target to it.

        Like ofBackground, this erases everything drawn so far this frame.

        Args:
            color: The colour as four floats in [0, 1].
        """
        self.bg_color = color
        self.clear(color)

    def set_background_color(self, color: tuple[float, float, float, float]) -> None:
        """Sets the colour the automatic clear uses, without clearing now.

        Args:
            color: The colour as four floats in [0, 1].
        """
        self.bg_color = color

    def clear(self, color: tuple[float, float, float, float]) -> None:
        """Clears the target to ``color``, alpha included, erasing this frame's draws so far.

        Like ``set_background`` but leaves the background colour alone.

        Args:
            color: The colour as four floats in [0, 1].
        """
        self._clear_color = color
        self._clear_pending = True
        self._discard_pending()

    def clear_alpha(self) -> None:
        """Makes every pixel of the target opaque, keeping its colour.

        Draws made so far this frame are flushed first, so they are kept.
        """
        self.flush()
        self.pipelines.get(_OPAQUE, None)[0].render()
        self.draw_calls += 1

    def flush(self) -> None:
        """Renders this frame's draws so far into the target, mid-frame."""
        # Unpopped pushes are normal mid-frame, so don't warn about them.
        warned = self._warned_unbalanced
        self._warned_unbalanced = True
        try:
            self.end_frame()
        finally:
            self._warned_unbalanced = warned

    def flush_if_used(self, owner) -> None:
        """Renders this frame's draws so far if any of them uses ``owner``.

        Call it before changing or freeing a Texture (later an Fbo or Shader),
        so draws already made keep what they drew, as in oF's immediate mode.
        It is a set lookup, so calling it often is cheap.

        Args:
            owner: A Texture (or, later, an Fbo or Shader).
        """
        if owner in self._used:
            self.flush()

    def release_owner(self, owner) -> None:
        """Releases the cached pipelines of a Texture (later an Fbo or Shader) being released.

        Draws of ``owner`` already made this frame are rendered first, so
        releasing it right after drawing it keeps the drawing, as in oF.

        Args:
            owner: The object being released, with a ``_key``.
        """
        self.flush_if_used(owner)
        self.pipelines.release_owner(owner)

    def begin_frame(self) -> None:
        """Starts a frame: resets the transform and batches, schedules the automatic clear."""
        self.textures.drain()
        self.pipelines.drain()
        if self.current_shader is not None:
            self._warn_at_draw(
                "A frame ended between Shader.begin() and Shader.end(); "
                "the shader was ended for you."
            )
            self.current_shader = None
        self._shrink_if_oversized()
        self.draw_calls = 0
        self.matrix = IDENTITY
        self.matrix_stack.clear()
        self.style_stack.clear()
        self._discard_batches()
        if self.background_auto:
            # As in oF, the frame's colour is fixed now; a later
            # set_background_color applies from the next frame.
            self._clear_color = self.bg_color
            self._clear_pending = True

    def end_frame(self) -> None:
        """Flushes the frame into the target: the clear, then each segment in order.

        Each batch is uploaded once (from the watermark, after a mid-frame
        flush); each segment is then one draw over its range of the batch
        (``u_base`` and ``instance_count`` for SDF and TEX records,
        ``first_vertex`` and ``vertex_count`` for mesh vertices), with the
        pipeline the cache keeps for the segment's key.
        Warns once if the frame left a push_matrix or push_style unpopped.
        """
        if (self.matrix_stack or self.style_stack) and not self._warned_unbalanced:
            self._warned_unbalanced = True
            self._warn_at_draw(
                f"Frame {_state.frame_num} ended with {len(self.matrix_stack)} unpopped "
                f"push_matrix and {len(self.style_stack)} unpopped push_style calls; every "
                "push needs a pop in the same frame. (Warned once.)"
            )
        if self._clear_pending:
            color = self._clear_color
            self.target.clear_value = self.bg_color if color is None else color
            self.target.clear()
            self._clear_pending = False
            self._clear_color = None
        if not self.segments:
            return
        self._close_segment()
        self._upload_records()
        self._upload_mesh()
        get = self.pipelines.get
        draws = 0
        for batch, blend, first, count, target, texture, shader in self.segments:
            if count == 0:
                continue
            pipeline, base = get(batch, blend, target, texture, shader)
            if shader is not None:
                shader.apply(pipeline)  # the segment's uniform values (Materials, item 4)
            if batch == MESH:
                pipeline.first_vertex = first
                pipeline.vertex_count = count
            else:
                base[0] = first
                pipeline.instance_count = count
            pipeline.render()
            draws += 1
        self.draw_calls += draws
        self._segments_done()

    @staticmethod
    def _warn_at_draw(message: str) -> None:
        """Warns with the running App's ``draw`` as the location, not Kiln's frame loop."""
        code = getattr(getattr(type(_state.app), "draw", None), "__code__", None)
        if code is None:
            warnings.warn(message, RuntimeWarning, stacklevel=3)
        else:
            warnings.warn_explicit(
                message, RuntimeWarning, code.co_filename, code.co_firstlineno, module="kiln"
            )

    def _upload_records(self) -> None:
        """Uploads the records added since the watermark, at their own rows."""
        start, end = self._records_uploaded, self._sdf_len()
        if end <= start:
            return
        self._reserve_rows(-(-end // RECORDS_PER_ROW))
        write = self._records.write
        with memoryview(self.instances) as view:
            i = start
            while i < end:
                row, col = divmod(i, RECORDS_PER_ROW)
                if col == 0 and end - i >= RECORDS_PER_ROW:  # whole rows in one write
                    rows = (end - i) // RECORDS_PER_ROW
                    n, size = rows * RECORDS_PER_ROW, (_TEXELS_PER_ROW, rows)
                else:  # the rest of one row
                    n = min(end - i, RECORDS_PER_ROW - col)
                    size = (n * _TEXELS_PER_RECORD, 1)
                with view[i * FLOATS_PER_INSTANCE : (i + n) * FLOATS_PER_INSTANCE] as chunk:
                    write(chunk, size=size, offset=(col * _TEXELS_PER_RECORD, row))
                i += n
        self._records_uploaded = end

    def _reserve_rows(self, rows: int) -> None:
        height = self._records.size[1]
        if rows <= height:
            return
        while height < rows:
            height *= 2
        # The SDF and TEX pipelines sample the records image. Records already
        # uploaded this frame have been drawn, so the new image needs none of them.
        self.pipelines.release_where(lambda key: key[0] in (SDF, TEX))
        self.ctx.release(self._records)
        self._records = self.ctx.image((_TEXELS_PER_ROW, height), "rgba32float")

    # --- Mesh batch ------------------------------------------------------------

    def push_mesh(self, block: np.ndarray) -> None:
        """Appends triangle vertices to the mesh batch.

        Call ``open_segment(MESH)`` first when ``open_batch`` is not MESH.

        Args:
            block: An (m, 8) array of ``[x y coverage stroke_px r g b a]``
                vertices in window points, m a multiple of 3 (see "Mesh
                batch" above). Other dtypes and layouts are converted to
                contiguous float32.

        Raises:
            ValueError: If block is not (m, 8) with m a multiple of 3.
        """
        block = np.ascontiguousarray(block, np.float32)
        if block.ndim != 2 or block.shape[1] != FLOATS_PER_MESH_VERTEX or len(block) % 3:
            raise ValueError(
                f"push_mesh() needs an (m, {FLOATS_PER_MESH_VERTEX}) block of triangle vertices "
                f"with m a multiple of 3, got {block.shape}"
            )
        self.mesh_blocks.append(block)
        self._mesh_count += len(block)

    def _mesh_len(self) -> int:
        return self._mesh_count

    def _upload_mesh(self) -> None:
        """Uploads the vertices added since the watermark, at their own offset."""
        blocks = self.mesh_blocks
        if not blocks:
            return
        data = blocks[0] if len(blocks) == 1 else np.concatenate(blocks)
        vertex_bytes = FLOATS_PER_MESH_VERTEX * 4
        end = self._mesh_count * vertex_bytes
        if end > self._mesh_buffer.size:
            size = self._mesh_buffer.size
            while size < end:
                size *= 2
            # Vertices already uploaded this frame have been drawn: none to copy.
            self.pipelines.release_where(lambda key: key[0] == MESH)
            self.ctx.release(self._mesh_buffer)
            self._mesh_buffer = self.ctx.buffer(size=size)
        self._mesh_buffer.write(data, offset=self._mesh_uploaded * vertex_bytes)
        self._mesh_uploaded = self._mesh_count
        blocks.clear()

    # ---------------------------------------------------------------------------

    def present(self, framebuffer_size: tuple[int, int]) -> None:
        """Blits the frame (the target's ``pixel_size`` corner) to the window's framebuffer.

        Args:
            framebuffer_size: The window's framebuffer size in pixels.
        """
        framebuffer_size = tuple(framebuffer_size)
        if framebuffer_size == self.pixel_size == self.target.size:
            self.target.blit()
        else:
            self.target.blit(
                size=framebuffer_size,
                crop=(0, 0, *self.pixel_size),
                filter=framebuffer_size != self.pixel_size,
            )

    def read_pixels(self) -> np.ndarray:
        """Returns the frame's pixels. Equivalent to ofGrabScreen into an ofPixels.

        Returns:
            An (h, w, 4) uint8 RGBA array of ``pixel_size``, top row first.
        """
        w, h = self.pixel_size
        data = self.target.read(size=(w, h), offset=(0, 0))
        return np.frombuffer(data, dtype=np.uint8).reshape(h, w, 4)[::-1].copy()
