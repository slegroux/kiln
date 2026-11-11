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
    """Bloom of an (h, w, 4) uint8 frame (top row first), written from the description in post.py.

    The shader's images start at the bottom row, so an odd side repeats its last row at the
    frame's top: the reference works bottom row first and flips back.
    """
    frame = frame[::-1]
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
    return (np.clip(rgb + strength * glow, 0.0, 1.0) * 255.0)[::-1]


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
    assert error.max() <= 1.0, f"max difference from the reference {error.max():.2f}/255"
    # The square itself is white either way, and a pixel far from it stays 0 (the glow's
    # reach is 3 sigma = 36 pixels at this size, and the corner is beyond it).
    assert (glowing[y + h // 2, x + w // 2] == 255).all()
    assert (glowing[: y - 40, x + w + 50 :, :3] == 0).all()
    assert (glowing[-1, 0, :3] == 0).all()


def test_bloom_matches_the_reference_at_an_odd_size_and_a_large_radius():
    # Odd sides repeat the last row and column when halved; radius 40 halves four times.
    # The squares touch the top row and the right column, where the repeat is.
    size = (201, 157)
    bloom = kiln.Bloom(threshold=0.3, radius=40, strength=1.0)
    for square in [(150, 0, 51, 30), (20, 0, 40, 20)]:
        plain = render_frames(Scene(square=square), frames=2, size=size)
        glowing = render_frames(Scene([bloom], square=square), frames=2, size=size)
        error = np.abs(glowing[..., :3].astype(np.float64) - reference(plain, 0.3, 40, 1.0))
        assert error.max() <= 1.0, f"max difference from the reference {error.max():.2f}/255"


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


# --- reading the frame after the draw, with the chain's run count and its stored pixels ------


def run_frames(app, frames, size=SIZE, **kwargs):
    """Runs ``app``; returns per frame (pixels read, chain runs so far, stored result).

    The stored result is the effects' image as the shader wrote it (premultiplied, before
    ``read_pixels`` converts it), top row first.
    """
    seen = []

    def on_frame(pixels):
        r = _state.renderer
        w, h = r.pixel_size
        image = r._frame_image()
        raw = np.frombuffer(image.read(), np.uint8).reshape(image.size[1], image.size[0], 4)
        runs = r._post.runs if r._post is not None else 0
        seen.append((pixels, runs, raw[:h, :w][::-1].copy()))

    render_frames(app, frames=frames, size=size, on_frame=on_frame, **kwargs)
    return seen


class Once(kiln.App):
    """Draws the square on frame 0 only and never clears again; ``changes`` runs by frame."""

    def __init__(self, fx, changes=None):
        self.fx_list = fx
        self.changes = changes or {}

    def setup(self):
        kiln.window.auto_clear = False
        kiln.window.fx = self.fx_list

    def update(self):
        self.changes.get(kiln.clock.frame, lambda: None)()

    def draw(self):
        if kiln.clock.frame == 0:
            kiln.background(0)
            kiln.stroke(None)
            kiln.fill(255)
            kiln.rect(*SQUARE)


HALO = (SQUARE[1] + SQUARE[3] // 2, SQUARE[0] + SQUARE[2] + 4)  # row, column just right of it


def test_changing_a_bloom_shows_on_a_canvas_that_is_not_redrawn():
    bloom = kiln.Bloom(threshold=0.5, radius=12, strength=0.6)
    changes = {
        2: lambda: setattr(bloom, "strength", 0.0),
        4: lambda: setattr(bloom, "strength", 1.0),
        6: lambda: setattr(bloom, "radius", 24),
        8: lambda: setattr(bloom, "threshold", 1.0),
    }
    seen = run_frames(Once([bloom], changes), frames=10)
    halo = [int(pixels[HALO][0]) for pixels, _, _ in seen]
    runs = [r for _, r, _ in seen]
    assert halo[0] > 0 and halo[1] == halo[0]
    assert halo[2] == halo[3] == 0, "strength 0 adds nothing"
    assert halo[4] > halo[0] and halo[5] == halo[4], "strength 1 glows more"
    assert halo[6] != halo[5] and halo[7] == halo[6], "a wider radius changes the halo"
    assert halo[8] == halo[9] == 0, "threshold 1 keeps nothing"
    # Run once per change (and once at the start), not once per frame: a frame that has
    # nothing new, with the same effects, reuses the result.
    assert runs == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]


def test_no_glow_piles_up_when_the_background_is_not_cleared():
    # Nothing is drawn after frame 0 and the chain never writes the canvas, so every frame
    # shows frame 0's glow once, however many frames ran.
    seen = run_frames(Once([kiln.Bloom(threshold=0.5, radius=12, strength=0.6)]), frames=4)
    assert seen[0][0][HALO][0] > 0
    for pixels, _, _ in seen[1:]:
        assert np.array_equal(pixels, seen[0][0])
    assert seen[-1][1] == 1


def test_a_translucent_clear_reads_back_as_stored_and_is_lit_by_the_glow():
    class Translucent(kiln.App):
        def __init__(self, fx):
            self.fx_list = fx

        def setup(self):
            if self.fx_list is not None:
                kiln.window.fx = self.fx_list

        def draw(self):
            kiln.clear(40, 20, 10, 128)
            kiln.stroke(None)
            kiln.fill(255)
            kiln.rect(*SQUARE)

    ((glowing, _, stored),) = run_frames(Translucent([kiln.Bloom(threshold=0.5)]), frames=1)[-1:]
    ((plain, _, _),) = run_frames(Translucent(None), frames=1)[-1:]
    assert np.array_equal(glowing, stored), "no straight-alpha correction over this clear"
    row, col = HALO
    assert glowing[row, col, 0] > plain[row, col, 0]
    assert glowing[row, col, 3] > plain[row, col, 3], "the glow adds coverage"
    assert tuple(glowing[2, 2]) == tuple(plain[2, 2]) == (40, 20, 10, 128), "far from the shape"


def test_a_transparent_black_clear_stores_valid_premultiplied_pixels_and_reads_the_glow_colour():
    class Orange(kiln.App):
        def setup(self):
            kiln.window.fx = [kiln.Bloom(threshold=0.3, radius=8, strength=1.0)]

        def draw(self):
            kiln.clear(0)
            kiln.stroke(None)
            kiln.fill(255, 128, 0)
            kiln.circle(100, 80, 25.5)  # an anti-aliased edge: coverage between 0 and 1

    ((read, _, stored),) = run_frames(Orange(), frames=1)
    assert (stored[..., :3].astype(int) <= stored[..., 3:].astype(int)).all(), (
        "no stored pixel has colour above alpha"
    )
    ring = read[80, 100 + 25 + 3]  # in the halo, outside the circle
    assert 20 < ring[3] < 255, "the halo has partial alpha"
    assert ring[0] >= 250 and abs(int(ring[1]) / ring[0] - 128 / 255) < 0.06 and ring[2] <= 8, (
        f"the glow's orange, not clamped white: {tuple(ring)}"
    )
    assert read[80, 100, 3] == 255 and read[80, 100, 0] == 255, "the disc stays opaque"
    far = read[2, 2]
    assert tuple(far) == (0, 0, 0, 0)


def test_two_blooms_in_one_chain_run_one_after_the_other():
    first, second = (0.3, 8, 0.8), (0.4, 20, 0.6)
    chain = [kiln.Bloom(*first), kiln.Bloom(*second)]
    plain = render()
    glowing = render(chain)
    once = np.round(reference(plain, *first)).astype(np.uint8)
    twice = reference(np.dstack([once, plain[..., 3]]), *second)
    error = np.abs(glowing[..., :3].astype(np.float64) - twice)
    assert error.max() <= 2.0, f"max difference from the reference {error.max():.2f}/255"
    only_first = render([kiln.Bloom(*first)])
    assert not np.array_equal(glowing, only_first)


def test_a_gui_panel_is_not_processed_at_pixel_ratio_2():
    bloom = kiln.Bloom(threshold=0.0, radius=6, strength=1.0)
    square = (150, 100, 30, 30)
    kwargs = {"frames": 3, "size": SIZE, "with_gui": True, "pixel_ratio": 2.0}
    with_fx = render_frames(Scene([bloom], gui=True, square=square), **kwargs)
    without = render_frames(Scene(None, gui=True, square=square), **kwargs)
    assert with_fx.shape[:2] == (SIZE[1] * 2, SIZE[0] * 2)
    panel = (slice(0, 140), slice(0, 200))
    assert not np.array_equal(without[panel], np.zeros_like(without[panel])), "a panel is drawn"
    assert np.array_equal(with_fx[panel], without[panel])
    assert not np.array_equal(with_fx, without), "the square's glow is there"


def test_the_effects_follow_a_window_that_shrinks_grows_and_outgrows_its_target():
    sizes = [(201, 161), (101, 81), (151, 121), (301, 261)]  # the last passes the pooled target

    class Resizing(kiln.App):
        def __init__(self, fx):
            self.fx_list = fx

        def setup(self):
            if self.fx_list is not None:
                kiln.window.fx = self.fx_list

        def update(self):
            n = kiln.clock.frame
            if 0 < n < len(sizes):
                w, h = sizes[n]
                _state.renderer.resize((w, h), (w, h))

        def draw(self):
            w, h = _state.renderer.size
            kiln.background(0)
            kiln.stroke(None)
            kiln.fill(255)
            kiln.rect(w // 2 - 20, 0, 40, 30)  # on the top row, where an odd side repeats

    with_fx = [p for p, _, _ in run_frames(Resizing([kiln.Bloom(0.3, 12, 0.8)]), 4, sizes[0])]
    without = [p for p, _, _ in run_frames(Resizing(None), 4, sizes[0])]
    for (w, h), glowing, plain in zip(sizes, with_fx, without, strict=True):
        assert glowing.shape == plain.shape == (h, w, 4)
        error = np.abs(glowing[..., :3].astype(np.float64) - reference(plain, 0.3, 12, 0.8))
        assert error.max() <= 1.0, f"{w}x{h}: max difference {error.max():.2f}/255"
        assert glowing[..., :3].sum() > plain[..., :3].sum()


def test_images_the_chain_no_longer_needs_are_released():
    near, far = kiln.Bloom(radius=6), kiln.Bloom(radius=40)  # 2 and 4 halvings
    second = kiln.Bloom(radius=6)
    names = []

    class Changing(Scene):
        def update(self):
            n = kiln.clock.frame
            if n == 1:
                kiln.window.fx = [far]
            if n == 2:
                kiln.window.fx = [near]
            if n == 3:
                kiln.window.fx = [near, second]
            if n == 4:
                kiln.window.fx = [near]

    def on_frame(_):
        post = _state.renderer._post
        names.append((sorted(post._images), len(post._pipelines)))

    render_frames(Changing([near]), frames=5, size=SIZE, on_frame=on_frame)
    small = ["blur2", "level1", "level2", "out0"]
    large = ["blur4", "level1", "level2", "level3", "level4", "out0"]
    assert [images for images, _ in names] == [
        small,
        large,
        small,
        small + ["out1"],
        small,
    ]
    pipelines = [count for _, count in names]
    assert pipelines[2] == pipelines[0] == pipelines[4] and pipelines[1] > pipelines[0]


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
