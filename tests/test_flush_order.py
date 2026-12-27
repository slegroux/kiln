"""Mid-pass flushes keep every draw and apply every clear once, in order, in any target."""

import numpy as np
import pytest
from _sketch import render_app

import kiln
from kiln import _state
from kiln.graphics import pools
from kiln.graphics import renderer as renderer_module
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

CLEAR_RGB = (0, 0, 100)
FRAMES = 2
# Rows of the pattern drawn in a pass (see FlushSketch.pass_draws).
ROW_BEFORE_CLEAR, ROW_VBO_BEFORE, ROW_VBO_AFTER, ROW_AFTER = 4, 10, 20, 30
# Rows the outer Fbo of the nested case draws itself, in columns 0-31.
ROW_OUTER_AFTER_CLEAR, ROW_OUTER_AFTER_INNER = 36, 40
POINTS = [(i + 0.5, 0.5) for i in range(8)]


class FlushSketch(kiln.App):
    """One pass draws the pattern, with ``cause`` forcing a mid-pass flush between Vbo draws.

    ``target``: "window", "fbo" (a 64x64 Fbo drawn to the window) or "nested"
    (the pass is in a 32x64 Fbo drawn at x=32 into a 64x64 Fbo, which has a
    clear and draws of its own in columns 0-31).
    """

    def __init__(self, target, clear, cause):
        self.target, self.clear, self.cause = target, clear, cause
        self.flushes = []
        self.reads = []

    def setup(self):
        self.vbo = kiln.Vbo(vertices=POINTS, mode=kiln.PrimitiveMode.POINTS)
        self.outer = kiln.Fbo(64, 64)
        self.inner = kiln.Fbo(32, 64)

    def apply_clear(self, fbo):
        if self.clear == "background":
            kiln.background(*CLEAR_RGB)
        elif self.clear == "clear":
            if fbo is None:
                kiln.clear(*CLEAR_RGB)
            else:
                fbo.clear(*CLEAR_RGB)

    def flush_cause(self, fbo):
        vbo = self.vbo
        if self.cause == "partial":
            vbo.write_vertices([(16.5, 0.5)], offset=0)
        elif self.cause == "resize":
            vbo.upload_vertices([(i + 0.5, 0.5) for i in range(24)])
        elif self.cause == "read":
            if fbo is None:
                image = kiln.Image()
                image.grab_screen(0, 0, 64, 64)
                self.reads.append(image.pixels[..., :3].copy())
            else:
                self.reads.append(fbo.read()[..., :3].copy())
        elif self.cause == "generations":
            for _ in range(pools._MAX_GENERATIONS):
                vbo.upload_vertices(POINTS)
                with kiln.transform():
                    kiln.translate(0, ROW_VBO_BEFORE)
                    vbo.draw()

    def pass_draws(self, fbo):
        kiln.fill(255)
        kiln.rect(0, ROW_BEFORE_CLEAR, 64, 2)
        self.apply_clear(fbo)
        kiln.fill(255)
        kiln.tint(255)
        with kiln.transform():
            kiln.translate(0, ROW_VBO_BEFORE)
            self.vbo.draw()
        before = flush_count[0]
        self.flush_cause(fbo)
        self.flushes.append(flush_count[0] - before)
        with kiln.transform():
            kiln.translate(0, ROW_VBO_AFTER)
            self.vbo.draw()
        kiln.rect(0, ROW_AFTER, 64, 2)

    def draw(self):
        # Each frame starts from the same data, in a buffer of the small size class.
        if self.cause == "resize":
            self.vbo.release()
            self.vbo = kiln.Vbo(vertices=POINTS, mode=kiln.PrimitiveMode.POINTS)
        else:
            self.vbo.upload_vertices(POINTS)
        kiln.fill(255)
        if self.target == "window":
            self.pass_draws(None)
        elif self.target == "fbo":
            with self.outer:
                self.pass_draws(self.outer)
            kiln.tint(255)
            self.outer.draw(0, 0)
        else:
            outer, inner = self.outer, self.inner
            with outer:
                kiln.fill(255)
                kiln.rect(0, ROW_BEFORE_CLEAR, 64, 2)
                self.apply_clear(outer)
                kiln.fill(255)
                kiln.rect(0, ROW_OUTER_AFTER_CLEAR, 32, 2)
                with inner:
                    self.pass_draws(inner)
                kiln.fill(255)
                inner.draw(32, 0)
                kiln.rect(0, ROW_OUTER_AFTER_INNER, 32, 2)
            kiln.fill(255)
            outer.draw(0, 0)


flush_count = [0]
clears = [0]


@pytest.fixture
def counted(monkeypatch):
    """Counts flushes, and the clears the renderer applies (the frame clear and ordered ones)."""
    flush_count[0] = clears[0] = 0
    real_flush = renderer_module.Renderer2D.flush
    real_render = renderer_module.Renderer2D._render_segments

    def flush(self):
        flush_count[0] += 1
        real_flush(self)

    def render(self):
        clears[0] += bool(self._clear_pending) + sum(
            seg[0] == renderer_module.CLEAR for seg in self.segments
        )
        real_render(self)

    monkeypatch.setattr(renderer_module.Renderer2D, "flush", flush)
    monkeypatch.setattr(renderer_module.Renderer2D, "_render_segments", render)


def lit_columns(px, row):
    return set(np.flatnonzero(px[row, :, 0] > 128).tolist())


@pytest.mark.parametrize("cause", ["partial", "resize", "read", "generations"])
@pytest.mark.parametrize("clear", ["background", "clear", "none"])
@pytest.mark.parametrize("target", ["window", "fbo", "nested"])
def test_a_mid_pass_flush_keeps_every_draw_and_each_clear_applies_once(
    counted, target, clear, cause
):
    app = FlushSketch(target, clear, cause)
    px = render_frames(app, frames=FRAMES, size=(64, 64))

    assert app.flushes == [1] * FRAMES  # the cause really rendered mid-pass, once
    x0 = 32 if target == "nested" else 0  # where the pass lands in the window
    first = {x0 + i for i in range(8)}
    after = {
        "partial": {x0 + 16} | first - {x0},
        "resize": {x0 + i for i in range(24)},
        "read": first,
        "generations": first,
    }[cause]
    width = 32 if target == "nested" else 64
    full = set(range(x0, x0 + width))

    # Every draw survives, the ones before the flush with the data they drew.
    assert lit_columns(px, ROW_VBO_BEFORE) & full == first
    assert lit_columns(px, ROW_VBO_AFTER) & full == after
    assert lit_columns(px, ROW_AFTER) & full == full
    # The clear erased what was drawn before it, and nothing after it.
    if clear == "none":
        assert lit_columns(px, ROW_BEFORE_CLEAR) & full == full
    else:
        assert lit_columns(px, ROW_BEFORE_CLEAR) & full == set()
        assert tuple(px[ROW_BEFORE_CLEAR, x0, :3]) == CLEAR_RGB
        assert tuple(px[50, x0 + width - 1, :3]) == CLEAR_RGB
    if target == "nested":
        outer = set(range(32))
        assert lit_columns(px, ROW_OUTER_AFTER_CLEAR) & outer == outer
        assert lit_columns(px, ROW_OUTER_AFTER_INNER) & outer == outer
        if clear == "none":
            assert lit_columns(px, ROW_BEFORE_CLEAR) & outer == outer
        else:
            assert lit_columns(px, ROW_BEFORE_CLEAR) & outer == set()
            assert tuple(px[50, 0, :3]) == CLEAR_RGB
    # A pixel read mid-pass sees the pass so far: the clear applied, the first draw kept.
    for read in app.reads:  # the target's own pixels: column 0 is the pass's first
        assert read[ROW_VBO_BEFORE, 0, 0] > 128
        if clear != "none":  # (without a clear, an Fbo keeps the last frame's pixels)
            assert read[ROW_VBO_AFTER, 0, 0] < 128
            assert tuple(read[ROW_BEFORE_CLEAR, 0]) == CLEAR_RGB

    # Each clear is applied exactly once per frame: the window's frame clear,
    # plus one ordered clear per Fbo pass that clears.
    ordered = {"window": 0, "fbo": 1, "nested": 2}[target] if clear != "none" else 0
    assert clears[0] == FRAMES * (1 + ordered)


def test_a_render_error_drops_the_unrendered_draws_and_the_next_draws_are_clean(monkeypatch):
    seen = []

    def draw(app):
        r = _state.renderer
        if kiln.clock.frame == 1:
            kiln.fill(255, 255, 255)
            kiln.circle(48, 48, 8)
            return
        real, calls = r.pipelines.get, []

        def failing(*args):  # the second segment's pipeline fails to build
            calls.append(args)
            if len(calls) == 2:
                raise RuntimeError("pipeline failed")
            return real(*args)

        monkeypatch.setattr(r.pipelines, "get", failing)
        kiln.stroke(None)
        kiln.fill(255, 0, 0, 128)
        kiln.circle(16, 16, 8)
        kiln.blend(kiln.Blend.ADD)
        kiln.fill(0, 255, 0)
        kiln.circle(48, 16, 8)
        with pytest.raises(RuntimeError, match="pipeline failed"):
            r.flush()
        seen.append((len(r.segments), len(r._used), r.open_batch))
        kiln.blend(kiln.Blend.ALPHA)
        kiln.fill(0, 0, 255)
        kiln.circle(16, 48, 8)

    frames = []
    render_app(draw, size=(64, 64), frames=2, on_frame=lambda f: frames.append(f.copy()))
    assert seen == [(0, 0, None)]  # nothing of the frame is left half-flushed
    first, second = frames
    assert tuple(first[16, 16, :3]) == (128, 0, 0)  # drawn once, before the failure
    assert tuple(first[16, 48, :3]) == (0, 0, 0)  # the draw the failure cut is gone, not retried
    assert tuple(first[48, 16, :3]) == (0, 0, 255)  # the draws after the error render
    assert tuple(second[48, 48, :3]) == (255, 255, 255)
    assert not second[..., :3][:32].any()  # and nothing else survives into the next frame
