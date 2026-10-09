"""Renderer2D: the offscreen target and the per-frame draw batches.

All GL work in Kiln lives in this module, so a different backend is a one-file
swap. Drawing functions never call GL; they append to CPU batches that
``end_frame`` flushes in a handful of draws.

The SDF instance batch is an ``array('f')`` of 16-float records, one per shape:

    [m00 m01 m10 m11 tx ty | cx cy p0 p1 | r g b a | kind stroke_w]

The 2x3 matrix maps shape-local coordinates to window points, ``(cx, cy)`` is
the shape's local centre, ``p0``/``p1`` are kind-specific parameters (a
circle's radius in ``p0``), the colour is straight-alpha in [0, 1], ``kind``
selects the signed distance function and ``stroke_w`` is 0 for a fill or the
stroke width.

Draw order across batches and blend modes is kept by the segment list: each
segment is ``[batch, blend_mode, first, count]`` and a new one starts whenever
the batch or the blend mode changes.
"""

from array import array
from pathlib import Path

import numpy as np
import zengl

from kiln.graphics.style import BlendMode, Style

_INV255 = 1.0 / 255.0

# openFrameworks' default background, ofColor(60).
DEFAULT_BACKGROUND = (60 * _INV255, 60 * _INV255, 60 * _INV255, 1.0)

IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)

# Batches a segment can belong to.
SDF = 1

# SDF shape kinds; the shaders get the same values through the "kiln_kinds" include.
KIND_CIRCLE = 0.0
_KINDS = {"KIND_CIRCLE": KIND_CIRCLE}

FLOATS_PER_INSTANCE = 16
_INSTANCE_BYTES = FLOATS_PER_INSTANCE * 4
_INSTANCE_LAYOUT = "4f 2f 4f 4f 2f"
_INITIAL_INSTANCES = 1024

_SHADER_DIR = Path(__file__).parent / "shaders"

_BLEND = {
    BlendMode.DISABLED: None,
    # Straight alpha over; the alpha channel accumulates coverage ("over" operator).
    BlendMode.ALPHA: {
        "enable": True,
        "src_color": "src_alpha",
        "dst_color": "one_minus_src_alpha",
        "src_alpha": "one",
        "dst_alpha": "one_minus_src_alpha",
    },
}


class Renderer2D:
    """Batches 2D drawing and renders it into a persistent offscreen image.

    Equivalent to ofGLProgrammableRenderer. The target is an ``rgba8unorm``
    image at framebuffer resolution that is blitted to the screen each frame;
    nothing clears it except the background, so turning the automatic
    background off keeps previous frames.

    Args:
        ctx: The zengl context.
        size: Logical size (window points), used for the projection.
        pixel_size: Target size in pixels.

    Attributes:
        bg_color: Background colour as four floats in [0, 1].
        background_auto: Clear to ``bg_color`` at the start of every frame.
        style: The current Style.
        matrix: The current 2x3 transform as six floats (m00, m01, m10, m11, tx, ty).
        instances: This frame's SDF instance records.
        segments: This frame's draw segments, in order.
        open_batch: The batch of the last segment, or None when the next draw
            must start a new segment.
    """

    def __init__(self, ctx, size: tuple[int, int], pixel_size: tuple[int, int]) -> None:
        self.ctx = ctx
        self.bg_color = DEFAULT_BACKGROUND
        self.background_auto = True
        self.style = Style()
        self.matrix = IDENTITY
        self.instances = array("f")
        self.segments = []
        self.open_batch = None
        self.target = None
        self._clear_pending = True
        self._kinds_include = "\n".join(f"#define {k} {int(v)}" for k, v in _KINDS.items())
        self._sdf_vert = (_SHADER_DIR / "sdf.vert").read_text()
        self._sdf_frag = (_SHADER_DIR / "sdf.frag").read_text()
        self._sdf_buffer = ctx.buffer(size=_INITIAL_INSTANCES * _INSTANCE_BYTES)
        self._sdf_pipelines = {}
        self.resize(size, pixel_size)

    def resize(self, size: tuple[int, int], pixel_size: tuple[int, int]) -> None:
        """Matches the target and projection to a new window and framebuffer size."""
        size = (max(int(size[0]), 1), max(int(size[1]), 1))
        pixel_size = (max(int(pixel_size[0]), 1), max(int(pixel_size[1]), 1))
        if self.target is not None and self.target.size == pixel_size and self.size == size:
            return
        self.size = size
        if self.target is None or self.target.size != pixel_size:
            if self.target is not None:
                self.ctx.release(self.target)
            self.target = self.ctx.image(pixel_size, "rgba8unorm")
            self._clear_pending = True
        self._build_pipelines()

    def _build_pipelines(self) -> None:
        for pipeline in self._sdf_pipelines.values():
            self.ctx.release(pipeline)
        self._sdf_pipelines = {
            mode: self.ctx.pipeline(
                vertex_shader=self._sdf_vert,
                fragment_shader=self._sdf_frag,
                includes={"kiln_kinds": self._kinds_include},
                uniforms={"u_size": self.size},
                blend=blend,
                framebuffer=[self.target],
                vertex_buffers=zengl.bind(
                    self._sdf_buffer, _INSTANCE_LAYOUT, 0, 1, 2, 3, 4, instance=True
                ),
                topology="triangle_strip",
                vertex_count=4,
            )
            for mode, blend in _BLEND.items()
        }

    def _discard_batches(self) -> None:
        del self.instances[:]
        self.segments.clear()
        self.open_batch = None

    def open_segment(self, batch: int) -> None:
        """Starts a new draw segment for ``batch`` in the current blend mode."""
        self._close_segment()
        first = len(self.instances) // FLOATS_PER_INSTANCE
        self.segments.append([batch, self.style.blend_mode, first, 0])
        self.open_batch = batch

    def _close_segment(self) -> None:
        if self.segments:
            seg = self.segments[-1]
            seg[3] = len(self.instances) // FLOATS_PER_INSTANCE - seg[2]

    def set_background(self, color: tuple[float, float, float, float]) -> None:
        """Sets the background colour and clears the target to it.

        Like ofBackground, this erases everything drawn so far this frame.
        """
        self.bg_color = color
        self._clear_pending = True
        self._discard_batches()

    def begin_frame(self) -> None:
        """Starts a frame: resets the transform and batches, schedules the automatic clear."""
        self.matrix = IDENTITY
        self._discard_batches()
        if self.background_auto:
            self._clear_pending = True

    def end_frame(self) -> None:
        """Flushes the frame into the target: the clear, then each segment in order."""
        if self._clear_pending:
            self.target.clear_value = self.bg_color
            self.target.clear()
            self._clear_pending = False
        if not self.segments:
            return
        self._close_segment()
        self._reserve(len(self.instances) * 4)
        with memoryview(self.instances) as view:
            for batch, blend, first, count in self.segments:
                if count == 0 or batch != SDF:
                    continue
                # GL 4.1 has no base instance, so each segment is written at offset 0.
                start = first * FLOATS_PER_INSTANCE
                with view[start : start + count * FLOATS_PER_INSTANCE] as chunk:
                    self._sdf_buffer.write(chunk)
                pipeline = self._sdf_pipelines[blend]
                pipeline.instance_count = count
                pipeline.render()
        self._discard_batches()

    def _reserve(self, nbytes: int) -> None:
        if nbytes <= self._sdf_buffer.size:
            return
        capacity = self._sdf_buffer.size
        while capacity < nbytes:
            capacity *= 2
        self.ctx.release(self._sdf_buffer)
        self._sdf_buffer = self.ctx.buffer(size=capacity)
        self._build_pipelines()

    def present(self, framebuffer_size: tuple[int, int]) -> None:
        """Blits the target to the window's default framebuffer."""
        if tuple(framebuffer_size) == self.target.size:
            self.target.blit()
        else:
            self.target.blit(size=tuple(framebuffer_size), filter=True)

    def read_pixels(self) -> np.ndarray:
        """Returns the target as an (h, w, 4) uint8 array, top row first."""
        w, h = self.target.size
        data = np.frombuffer(self.target.read(), dtype=np.uint8).reshape(h, w, 4)
        return data[::-1].copy()
