"""Window resizes: a grow-only target, so resizing rebuilds no pipelines and leaks nothing."""

import gc
import tracemalloc

import numpy as np

import kiln
from kiln import _state
from kiln.graphics import renderer as renderer_module
from kiln.window import GlfwWindow


class Disc(kiln.App):
    """A red disc at the centre of whatever size the frame has."""

    def draw(self):
        kiln.background(0)
        kiln.set_color(255, 0, 0)
        w, h = _state.renderer.size  # the simulated size, not the real window's
        kiln.draw_circle(w / 2, h / 2, 10)


def count_rebuilds(monkeypatch):
    calls = []
    original = renderer_module.Renderer2D._build_pipelines

    def spy(self):
        calls.append(self.target.size)
        original(self)

    monkeypatch.setattr(renderer_module.Renderer2D, "_build_pipelines", spy)
    return calls


def test_resizes_within_the_target_rebuild_nothing_and_leak_nothing(monkeypatch):
    window = GlfwWindow(200, 150, visible=False, vsync=False, pixel_ratio=1.0)
    try:
        r = window.renderer
        rebuilds = count_rebuilds(monkeypatch)
        for i in range(20):  # warm up
            r.resize((100 + i, 80), (100 + i, 80))
        gc.collect()
        tracemalloc.start()
        before = tracemalloc.take_snapshot()
        for i in range(200):
            r.resize((100 + i % 100, 60 + i % 90), (100 + i % 100, 60 + i % 90))
        gc.collect()
        grown = sum(s.size_diff for s in tracemalloc.take_snapshot().compare_to(before, "filename"))
        tracemalloc.stop()
        assert rebuilds == []
        # Rebuilding the pipelines on each of these used to keep ~36 KB each (7 MB).
        assert grown < 50_000
        assert r.target.size == (200, 150) and r.pixel_size == (199, 79)
    finally:
        window.close()


def test_growing_rounds_the_target_up_so_a_drag_rebuilds_rarely(monkeypatch):
    window = GlfwWindow(100, 100, visible=False, vsync=False, pixel_ratio=1.0)
    try:
        r = window.renderer
        rebuilds = count_rebuilds(monkeypatch)
        for w in range(100, 701):  # a window dragged 600 pixels wider, 1 px per event
            r.resize((w, 100), (w, 100))
        assert rebuilds == [(256, 256), (512, 256), (768, 256)]
    finally:
        window.close()


def test_frames_render_right_after_shrinking_and_growing():
    class Resizing(Disc):
        sizes = [(120, 90), (60, 40), (90, 140)]

        def update(self):
            n = kiln.get_frame_num()
            if n < len(self.sizes):
                w, h = self.sizes[n]
                _state.renderer.resize((w, h), (2 * w, 2 * h))

    frames = []
    window = GlfwWindow(100, 80, visible=False, vsync=False, pixel_ratio=2.0)
    try:
        window.loop(Resizing(), frames=3, on_frame=frames.append)
    finally:
        window.close()
    for (w, h), pixels in zip(Resizing.sizes, frames, strict=True):
        assert pixels.shape == (2 * h, 2 * w, 4)
        assert tuple(pixels[h, w, :3]) == (255, 0, 0)  # the disc is centred
        assert tuple(pixels[2, 2, :3]) == (0, 0, 0)
        assert tuple(pixels[-3, -3, :3]) == (0, 0, 0)
        # Nothing but the disc: no stale content from a larger earlier frame.
        assert (pixels[..., 0] > 0).sum() < 4 * 3.3 * 10 * 10 * 1.2


def test_an_oversized_target_shrinks_later_and_keeps_the_picture(monkeypatch):
    monkeypatch.setattr(renderer_module, "_SHRINK_AFTER_FRAMES", 3)
    kept = []

    class Trails(kiln.App):
        def setup(self):
            kiln.set_background_auto(False)
            kiln.background(0, 0, 80)

        def update(self):
            if kiln.get_frame_num() == 1:
                _state.renderer.resize((40, 30), (40, 30))

        def draw(self):
            if kiln.get_frame_num() == 1:
                kiln.set_color(255, 0, 0)
                kiln.draw_rectangle(5, 5, 10, 10)  # drawn once, kept by the trails
            kept.append(_state.renderer.target.size)

    window = GlfwWindow(600, 400, visible=False, vsync=False, pixel_ratio=1.0)
    try:
        window.loop(Trails(), frames=7)
        pixels = window.renderer.read_pixels()
    finally:
        window.close()
    # Shrunk at the start of the third frame after the resize, not on the resize.
    assert kept == [(600, 400)] * 3 + [(256, 256)] * 4
    assert tuple(pixels[10, 10, :3]) == (255, 0, 0)
    assert tuple(pixels[25, 30, :3]) == (0, 0, 80)
    assert np.array_equal(pixels.shape, (30, 40, 4))
