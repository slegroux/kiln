"""Post effects: ``kiln.window.fx = [kiln.Bloom()]`` on the window's finished frame."""

import math

import numpy as np
import pytest

import kiln
from kiln import _state
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

SIZE = (200, 160)
SQUARE = (80, 60, 40, 40)  # x, y, w, h of the white square on black


class Scene(kiln.App):
    """A white square on black, with the effects and the extra frames the test asks for."""

    def __init__(self, fx=None, *, gui=False, square=SQUARE):
        self.fx_list = fx
        self.square = square
        self.gui = None
        self.has_gui = gui

    def setup(self):
        if self.fx_list is not None:
            kiln.window.fx = self.fx_list
        if self.has_gui:
            self.gui = kiln.Gui("Controls", 8, 8, 70)
            self.gui.slider("amount", 0.5, 0.0, 1.0)

    def draw(self):
        kiln.background(0)
        kiln.stroke(None)
        kiln.fill(255)
        kiln.rect(*self.square)


def render(fx=None, **kwargs):
    return render_frames(Scene(fx, **kwargs), frames=2, size=SIZE)


# --- the numpy reference: threshold, mean-halving, Gaussian, bilinear up, add ---------------


def reference(frame, threshold, radius, strength, ratio=1.0):
    """Bloom of an (h, w, 4) uint8 frame, written from the description in post.py."""
    h, w = frame.shape[:2]
    rgb = frame[..., :3].astype(np.float64) / 255.0
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722])
    keep = np.clip((luma - threshold) / max(1.0 - threshold, 1e-3), 0.0, 1.0)
    level = rgb * keep[..., None]

    sigma = max(radius * ratio, 0.5)
    halvings = min(max(round(math.log2(sigma / 2.0)), 1), 5)
    sigma /= 2**halvings
    for _ in range(halvings):  # mean of each 2 x 2 block, the last row and column repeated
        lh, lw = level.shape[:2]
        padded = np.pad(level, ((0, lh % 2), (0, lw % 2), (0, 0)), mode="edge")
        level = padded.reshape(padded.shape[0] // 2, 2, padded.shape[1] // 2, 2, 3).mean((1, 3))

    reach = math.ceil(3.0 * sigma)
    taps = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    taps /= taps.sum()
    for axis in (1, 0):
        padded = np.pad(level, [(reach, reach) if a == axis else (0, 0) for a in range(3)], "edge")
        n = level.shape[axis]
        level = sum(t * np.take(padded, np.arange(i, i + n), axis=axis) for i, t in enumerate(taps))

    def up(array, axis, size):  # bilinear read of texel centres (k + 0.5) * 2 ** halvings
        n = array.shape[axis]
        at = np.clip((np.arange(size) + 0.5) / 2**halvings, 0.5, n - 0.5) - 0.5
        lo = np.floor(at).astype(int)
        hi = np.minimum(lo + 1, n - 1)
        t = (at - lo).reshape([-1 if a == axis else 1 for a in range(3)])
        return np.take(array, lo, axis=axis) * (1 - t) + np.take(array, hi, axis=axis) * t

    glow = up(up(level, 0, h), 1, w)
    return np.clip(rgb + strength * glow, 0.0, 1.0) * 255.0


def test_bloom_lights_pixels_around_a_square_and_matches_the_numpy_reference():
    bloom = kiln.Bloom(threshold=0.5, radius=12, strength=0.6)
    plain = render()
    glowing = render([bloom])
    x, y, w, h = SQUARE

    outside = np.ones(SIZE[::-1], bool)
    outside[y : y + h, x : x + w] = False
    near = glowing[..., 0][outside] > plain[..., 0][outside]
    assert near.sum() > 500, "the glow lit pixels around the square"
    assert glowing[y + h // 2, x + w + 4, 0] > 20, "just outside the square's edge"
    assert np.array_equal(glowing[..., 3], plain[..., 3])

    expected = reference(plain, 0.5, 12, 0.6)
    error = np.abs(glowing[..., :3].astype(np.float64) - expected)
    assert error.max() <= 3.0, f"max difference from the reference {error.max():.2f}/255"
    # The square itself is white either way, and a pixel far from it stays 0 (the glow's
    # reach is 3 sigma = 36 pixels at this size, and the corner is beyond it).
    assert (glowing[y + h // 2, x + w // 2] == 255).all()
    assert (glowing[: y - 40, x + w + 50 :, :3] == 0).all()
    assert (glowing[-1, 0, :3] == 0).all()


def test_bloom_matches_the_reference_at_an_odd_size_and_a_large_radius():
    # Odd sides repeat the last row and column when halved; radius 40 halves four times.
    size = (201, 157)
    bloom = kiln.Bloom(threshold=0.3, radius=40, strength=1.0)
    plain = render_frames(Scene(), frames=2, size=size)
    glowing = render_frames(Scene([bloom]), frames=2, size=size)
    error = np.abs(glowing[..., :3].astype(np.float64) - reference(plain, 0.3, 40, 1.0))
    assert error.max() <= 3.0, f"max difference from the reference {error.max():.2f}/255"


def test_bloom_strength_threshold_and_radius_change_the_glow():
    base = render([kiln.Bloom(threshold=0.5, radius=12, strength=0.6)])[..., 0].astype(int)
    off = render([kiln.Bloom(threshold=0.5, radius=12, strength=0.0)])
    assert np.array_equal(off, render())
    wide = render([kiln.Bloom(threshold=0.5, radius=24, strength=0.6)])[..., 0].astype(int)
    assert wide[10, 100] > base[10, 100]
    high = render([kiln.Bloom(threshold=1.0, radius=12, strength=0.6)])[..., 0].astype(int)
    assert high.sum() <= base.sum()
    strong = render([kiln.Bloom(threshold=0.5, radius=12, strength=1.2)])[..., 0].astype(int)
    assert strong[60, 125] > base[60, 125]


def test_bloom_radius_is_in_points_so_a_retina_frame_glows_to_the_same_look():
    one = render_frames(Scene([kiln.Bloom(radius=12)]), frames=2, size=SIZE, pixel_ratio=1.0)
    two = render_frames(Scene([kiln.Bloom(radius=12)]), frames=2, size=SIZE, pixel_ratio=2.0)
    assert two.shape[:2] == (SIZE[1] * 2, SIZE[0] * 2)
    # The same glow at a point just right of the square, at either density.
    x, y, w, h = SQUARE
    a = one[y + h // 2, x + w + 8, 0].astype(int)
    b = two[2 * (y + h // 2), 2 * (x + w + 8), 0].astype(int)
    assert abs(a - b) <= 6


def test_a_gui_panel_is_not_processed():
    # Threshold 0 and full strength make everything bright glow, so a panel that went
    # through the effect would differ from one that did not, inside it and around it.
    bloom = kiln.Bloom(threshold=0.0, radius=6, strength=1.0)
    square = (150, 100, 30, 30)
    with_fx = render_frames(
        Scene([bloom], gui=True, square=square), frames=3, size=SIZE, with_gui=True
    )
    without = render_frames(
        Scene(None, gui=True, square=square), frames=3, size=SIZE, with_gui=True
    )
    panel = (slice(0, 70), slice(0, 100))  # the panel at (8, 8, 70) and 24 pixels around it
    assert not np.array_equal(without[panel], np.zeros_like(without[panel])), "a panel is drawn"
    assert np.array_equal(with_fx[panel], without[panel])
    assert not np.array_equal(with_fx, without), "the square's glow is there"


def test_an_empty_fx_list_renders_the_same_bytes_as_never_setting_it():
    never = render()
    assert np.array_equal(render([]), never)

    class SetThenClear(Scene):
        def draw(self):
            if kiln.clock.frame == 0:
                kiln.window.fx = [kiln.Bloom()]
            else:
                kiln.window.fx = []
            super().draw()

    assert np.array_equal(render_frames(SetThenClear(), frames=3, size=SIZE), never)


def test_no_chain_exists_until_an_effect_is_set_and_it_is_released_when_cleared():
    seen = {}

    class Watch(Scene):
        def draw(self):
            super().draw()
            r = _state.renderer
            frame = kiln.clock.frame
            if frame == 0:
                seen["off"] = r._post
                kiln.window.fx = [kiln.Bloom()]
            if frame == 1:
                seen["on"] = r._post
                seen["on_chain"] = r._post
                seen["images"] = len(r._post._images)
                seen["pipelines"] = len(r._post._pipelines)
                kiln.window.fx = []
                seen["cleared"] = r._post
                seen["cleared_images"] = len(seen["on_chain"]._images)
                seen["cleared_pipelines"] = len(seen["on_chain"]._pipelines)

    render_frames(Watch(), frames=3, size=SIZE)
    assert seen["off"] is None
    assert seen["on"] is not None
    assert seen["images"] >= 5 and seen["pipelines"] >= 5
    assert seen["cleared"] is None
    assert seen["cleared_images"] == seen["cleared_pipelines"] == 0


def test_read_pixels_and_save_screen_return_the_processed_frame(tmp_path):
    from PIL import Image

    path = tmp_path / "frame.png"
    frames = {}

    class Reads(Scene):
        def draw(self):
            super().draw()
            if kiln.clock.frame == 1:
                kiln.save_screen(path)
                frames["read"] = _state.renderer.read_pixels()

    shown = render_frames(Reads([kiln.Bloom()]), frames=2, size=SIZE)
    plain = render()
    assert not np.array_equal(shown, plain)
    assert np.array_equal(frames["read"], shown)
    assert np.array_equal(np.asarray(Image.open(path).convert("RGBA")), shown)


def test_grab_screen_reads_the_canvas_without_the_effects():
    grabbed = {}

    class Grab(Scene):
        def draw(self):
            super().draw()
            image = kiln.Image()
            image.grab_screen(0, 0, *SIZE)
            grabbed["pixels"] = image.pixels

    render_frames(Grab([kiln.Bloom()]), frames=1, size=SIZE)
    assert np.array_equal(grabbed["pixels"], render())


def test_a_transparent_window_with_a_glow_reads_back_as_straight_alpha():
    class Clear(kiln.App):
        def setup(self):
            kiln.window.fx = [kiln.Bloom(threshold=0.5, radius=8, strength=1.0)]

        def draw(self):
            kiln.clear(0)
            kiln.stroke(None)
            kiln.fill(255)
            kiln.rect(*SQUARE)

    frame = render_frames(Clear(), frames=2, size=SIZE)
    x, y, w, h = SQUARE
    edge = frame[y + h // 2, x + w + 3]
    assert 0 < edge[3] < 255, "the glow adds coverage outside the square"
    assert (edge[:3] >= 250).all(), "white glow reads back white, not a dark premultiplied grey"


@pytest.mark.parametrize(
    "value, error",
    [
        (kiln.Bloom(), TypeError),
        ("bloom", TypeError),
        (3, TypeError),
        ([3], TypeError),
        (["bloom"], TypeError),
    ],
)
def test_fx_must_be_a_list_of_effects(value, error):
    class Bad(kiln.App):
        def setup(self):
            with pytest.raises(error, match="fx takes"):
                kiln.window.fx = value

    render_frames(Bad(), frames=1, size=SIZE)


def test_an_effect_cannot_appear_twice_and_the_list_read_back_is_a_copy():
    class Twice(kiln.App):
        def setup(self):
            bloom = kiln.Bloom()
            with pytest.raises(ValueError, match="only appear once"):
                kiln.window.fx = [bloom, bloom]
            kiln.window.fx = (bloom,)
            listed = kiln.window.fx
            assert listed == [bloom]
            listed.clear()
            assert kiln.window.fx == [bloom]

    render_frames(Twice(), frames=1, size=SIZE)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": -0.1},
        {"threshold": 1.5},
        {"threshold": float("nan")},
        {"radius": 0},
        {"radius": -3},
        {"strength": -1},
        {"strength": float("nan")},
    ],
)
def test_bloom_rejects_values_out_of_range(kwargs):
    with pytest.raises(ValueError, match="Bloom"):
        kiln.Bloom(**kwargs)


def test_bloom_values_can_be_changed_after_it_is_made():
    bloom = kiln.Bloom()
    bloom.strength = 2
    bloom.radius = 5
    bloom.threshold = 0.2
    assert (bloom.threshold, bloom.radius, bloom.strength) == (0.2, 5.0, 2.0)
    assert "radius=5.0" in repr(bloom)
