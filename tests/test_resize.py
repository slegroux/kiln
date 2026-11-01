"""Window resizes: a grow-only target, so resizing rebuilds no pipelines and leaks nothing."""

import gc
import tracemalloc

import glfw
import numpy as np
import pytest

import kiln
from kiln import _state
from kiln._window import GlfwWindow
from kiln.graphics import renderer as renderer_module

pytestmark = pytest.mark.gpu


class Disc(kiln.App):
    """A red disc at the centre of whatever size the frame has."""

    def draw(self):
        kiln.background(0)
        kiln.fill(255, 0, 0)
        w, h = _state.renderer.size  # the simulated size, not the real window's
        kiln.circle(w / 2, h / 2, 10)


def count_rebuilds(monkeypatch):
    calls = []
    original = renderer_module.Renderer2D._release_target_pipelines

    def spy(self):
        calls.append(self.target.size)
        original(self)

    monkeypatch.setattr(renderer_module.Renderer2D, "_release_target_pipelines", spy)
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
            n = kiln.clock.frame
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
            kiln.window.auto_clear = False
            kiln.background(0, 0, 80)

        def update(self):
            if kiln.clock.frame == 1:
                _state.renderer.resize((40, 30), (40, 30))

        def draw(self):
            if kiln.clock.frame == 1:
                kiln.fill(255, 0, 0)
                kiln.rect(5, 5, 10, 10)  # drawn once, kept by the trails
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


def scene():
    """Draws with the mesh, SDF, alpha-clear and blend pipelines, in an 80 x 60 frame."""
    kiln.background(10, 20, 30)
    kiln.fill(255, 0, 0)
    kiln.circle(20, 20, 12)
    kiln.fill(None)
    kiln.stroke(width=3)
    kiln.stroke(0, 255, 0)
    with kiln.shape(close=False):
        for p in [(5, 40), (30, 58), (45, 42), (60, 58)]:
            kiln.vertex(*p)
    kiln.stroke(None)
    kiln.fill(0, 0, 255, 200)
    with kiln.shape(close=True):
        for p in [(50, 35), (75, 35), (62, 55)]:
            kiln.vertex(*p)
    kiln.blend(kiln.Blend.ALPHA)
    kiln.clear_alpha()


class Scene(kiln.App):
    """Resizes on the frames in ``plan`` ({frame: (size, pixel_size)}), then draws the scene."""

    def __init__(self, plan):
        self.plan = plan

    def update(self):
        step = self.plan.get(kiln.clock.frame)
        if step:
            _state.renderer.resize(*step)

    def draw(self):
        scene()


def run_scene(init, plan, frames, ratio=1.0, on_present=None):
    """Runs the scene in a hidden window; returns the frames read back."""
    out = []
    window = GlfwWindow(*init, visible=False, vsync=False, pixel_ratio=ratio)
    try:
        if on_present:
            on_present(window)
        window.loop(Scene(plan), frames=frames, on_frame=out.append)
    finally:
        window.close()
    return out


class Offscreen:
    """Stands in for the target: a blit to the screen lands in ``dest`` instead."""

    def __init__(self, target, dest):
        self._target, self._dest = target, dest

    def __getattr__(self, name):
        return getattr(self._target, name)

    def blit(self, *args, **kwargs):
        return self._target.blit(self._dest, *args, **kwargs)


@pytest.mark.parametrize("ratio", [1.0, 2.0])
def test_present_shows_the_frame_not_the_oversized_target(ratio):
    """What present() blits to the screen equals read_pixels, after a grow then a shrink.

    zengl has no way to read the default framebuffer, so the target is wrapped
    to send the blit that present() issues into an offscreen image of the frame's
    size instead. The blit's crop and size arguments are unchanged, so this
    checks the same arithmetic that reaches the window. Without the crop, a
    frame smaller than the target is stretched from the whole target.
    """
    f = int(ratio)
    plan = {
        1: ((500, 400), (500 * f, 400 * f)),
        2: ((80, 60), (80 * f, 60 * f)),
    }
    shown = []

    def hook(window):
        renderer = window.renderer
        original = renderer.present

        def present(_framebuffer_size):
            w, h = renderer.pixel_size
            dest = window.ctx.image((w, h), "rgba8unorm")
            real = renderer.target
            renderer.target = Offscreen(real, dest)
            try:
                original((w, h))  # a framebuffer the size of the frame
            finally:
                renderer.target = real
            shown.append(np.frombuffer(dest.read(), np.uint8).reshape(h, w, 4)[::-1].copy())

        renderer.present = present

    read = run_scene((80, 60), plan, 3, ratio, on_present=hook)
    assert read[2].shape == (60 * f, 80 * f, 4)  # a shrink, inside the grown target
    assert len(shown) == 3
    for on_screen, pixels in zip(shown, read, strict=True):
        assert np.array_equal(on_screen, pixels)


@pytest.mark.parametrize("ratio", [1.0, 2.0])
def test_shapes_and_alpha_clear_render_as_in_a_fresh_window_after_a_shrink(ratio):
    f = int(ratio)
    fresh = run_scene((80, 60), {}, 1, ratio)[0]
    plan = {
        1: ((80, 60), (80 * f, 60 * f)),  # shrink in place
        2: ((500, 400), (500 * f, 400 * f)),
        3: ((80, 60), (80 * f, 60 * f)),
    }
    frames = run_scene((200, 160), plan, 4, ratio)
    for pixels in (frames[1], frames[3]):
        assert pixels.shape == fresh.shape
        assert np.abs(pixels.astype(int) - fresh).max() <= 1


def test_clear_alpha_stays_inside_the_frame_after_a_shrink():
    class Clear(kiln.App):
        def update(self):
            if kiln.clock.frame == 0:
                _state.renderer.resize((60, 40), (60, 40))

        def draw(self):
            kiln.clear(10, 20, 30, 0)  # alpha 0 over the whole target
            kiln.clear_alpha()

    window = GlfwWindow(300, 200, visible=False, vsync=False, pixel_ratio=1.0)
    try:
        window.loop(Clear(), frames=1)
        r = window.renderer
        tw, th = r.target.size
        full = np.frombuffer(r.target.read(), np.uint8).reshape(th, tw, 4)
        assert full[:40, :60, 3].min() == 255
        assert full[40:, :, 3].max() == 0 and full[:, 60:, 3].max() == 0
    finally:
        window.close()


def test_several_window_size_events_in_one_frame_resize_once(monkeypatch):
    sizes = []

    class Watch(kiln.App):
        def window_resized(self, w, h):
            sizes.append((w, h))

    window = GlfwWindow(100, 80, visible=False, vsync=False, pixel_ratio=1.0)
    try:
        resizes = []
        original = window.renderer.resize
        monkeypatch.setattr(
            window.renderer, "resize", lambda *a: (resizes.append(a), original(*a))[1]
        )
        for w, h in [(110, 90), (130, 100), (150, 120), (140, 110)]:
            glfw.set_window_size(window._handle, w, h)
            glfw.poll_events()
            window._on_resize(window._handle, w, h)  # in case GLFW defers the event
        assert resizes == [] and sizes == []  # the callbacks only note the change
        window.loop(Watch(), frames=1)
        assert len(resizes) == 1
        assert sizes == [(140, 110)]
    finally:
        window.close()


def test_both_size_callbacks_are_registered_as_on_resize():
    window = GlfwWindow(100, 80, visible=False, vsync=False, pixel_ratio=1.0)
    try:
        # pyGLFW's setters return the callback they replace: put it straight back.
        for setter in (glfw.set_window_size_callback, glfw.set_framebuffer_size_callback):
            previous = setter(window._handle, None)
            setter(window._handle, previous)
            assert previous == window._on_resize
    finally:
        window.close()


def test_read_pixels_is_top_first_writable_and_follows_the_size():
    class Corner(kiln.App):
        def draw(self):
            kiln.background(0, 0, 80)
            kiln.fill(255, 0, 0)
            kiln.rect(0, 0, 10, 5)  # top left only

    window = GlfwWindow(64, 48, visible=False, vsync=False, pixel_ratio=1.0)
    try:
        window.loop(Corner(), frames=1)
        first = window.renderer.read_pixels()
        window.renderer.resize((40, 30), (40, 30))
        window.loop(Corner(), frames=1)
        second = window.renderer.read_pixels()
    finally:
        window.close()
    for pixels, shape in ((first, (48, 64, 4)), (second, (30, 40, 4))):
        assert pixels.shape == shape
        assert pixels.dtype == np.uint8
        assert pixels.flags.c_contiguous and pixels.flags.writeable
        assert tuple(pixels[2, 3, :3]) == (255, 0, 0)  # top row first
        assert tuple(pixels[-2, 3, :3]) == (0, 0, 80)
    first[0, 0] = 1  # a copy of its own: the next read is not affected
