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


# --- Trails ----------------------------------------------------------------------------------

DISC = (100, 80)  # the disc's centre, in points
COLOR = (200, 120, 40)


class Flash(kiln.App):
    """A disc in frame 0 only, over ``background``; ``changes`` runs by frame, in update."""

    def __init__(self, fx, *, background=0, color=COLOR, changes=None, auto_clear=True):
        self.fx_list = fx
        self.background = background
        self.color = color
        self.changes = changes or {}
        self.auto_clear = auto_clear

    def setup(self):
        kiln.window.auto_clear = self.auto_clear
        kiln.window.background = self.background
        kiln.window.fx = self.fx_list

    def update(self):
        self.changes.get(kiln.clock.frame, lambda: None)()

    def draw(self):
        if self.auto_clear or kiln.clock.frame == 0:
            kiln.background(self.background)
        kiln.stroke(None)
        if kiln.clock.frame == 0:
            kiln.fill(*self.color)
            kiln.circle(*DISC, 30)


def frames_of(app, count, **kwargs):
    """Every frame's pixels, top row first, and the chain's run count after each."""
    seen = []

    def on_frame(pixels):
        post = _state.renderer._post
        seen.append((pixels, post.runs if post is not None else 0))

    render_frames(app, frames=count, size=kwargs.pop("size", SIZE), on_frame=on_frame, **kwargs)
    return [p for p, _ in seen], [r for _, r in seen]


def disc_pixel(pixels, ratio=1):
    return pixels[DISC[1] * ratio, DISC[0] * ratio].astype(np.float64)


def test_a_disc_drawn_in_frame_one_reads_decay_to_the_power_of_k_minus_one_in_frame_k():
    decay = 0.9
    frames, _ = frames_of(Flash([kiln.Trails(decay)]), 6)
    color = np.array(COLOR, np.float64)
    for k, pixels in enumerate(frames, start=1):  # frame k is the (k - 1)th fade
        expected = color * decay ** (k - 1)
        assert np.abs(disc_pixel(pixels)[:3] - expected).max() <= 2.0, f"frame {k}"
        assert disc_pixel(pixels)[3] == 255
        assert (pixels[5, 5] == (0, 0, 0, 255)).all(), "away from the disc: the background"
    assert tuple(disc_pixel(frames[0])[:3]) == COLOR, "the first frame is the plain frame"


def test_the_fade_is_per_frame_so_it_does_not_depend_on_the_clock_rate():
    slow, _ = frames_of(Flash([kiln.Trails(0.8)]), 4, fps=30)
    fast, _ = frames_of(Flash([kiln.Trails(0.8)]), 4, fps=240)
    for a, b in zip(slow, fast, strict=True):
        assert np.array_equal(a, b)


def test_a_frame_that_did_not_change_still_steps_the_fade():
    # The canvas is cleared to black in frame 1 and never touched again (the automatic
    # background is off): frames 2.. are the same canvas as frame 1, and the disc fades on.
    decay = 0.85

    class ClearInOne(Flash):
        def draw(self):
            if kiln.clock.frame == 1:
                kiln.background(0)
            elif kiln.clock.frame == 0:
                super().draw()

    app = ClearInOne([kiln.Trails(decay)], auto_clear=False)
    frames, runs = frames_of(app, 7)
    color = np.array(COLOR, np.float64)
    assert tuple(disc_pixel(frames[0])[:3]) == COLOR
    for k in range(1, 7):
        assert np.abs(disc_pixel(frames[k])[:3] - color * decay**k).max() <= 2.0, f"frame {k}"
    assert runs == list(range(1, 8)), "the effect ran once for every frame"


def test_a_stateless_effect_still_skips_a_frame_that_did_not_change():
    seen = run_frames(Once([kiln.Bloom(0.5, 12, 0.6)]), frames=4)
    assert [r for _, r, _ in seen] == [1, 1, 1, 1]


@pytest.mark.parametrize(
    "background, color",
    [(0, (200, 120, 40)), (255, (0, 0, 0)), (60, (255, 255, 255)), (60, (10, 10, 10))],
    ids=["light on black", "ink on white", "light on grey", "dark on grey"],
)
def test_a_trail_fades_to_the_background_whichever_it_is(background, color):
    decay = 0.9
    frames, _ = frames_of(Flash([kiln.Trails(decay)], background=background, color=color), 6)
    c, b = np.array(color, np.float64), float(background)
    for k, pixels in enumerate(frames):
        expected = b + (c - b) * decay**k  # by hand: the difference from the background fades
        assert np.abs(disc_pixel(pixels)[:3] - expected).max() <= 2.0, f"frame {k + 1}"
        assert (pixels[5, 5, :3] == background).all()


def test_light_drawn_additively_every_frame_does_not_pile_up():
    class Glow(kiln.App):
        def setup(self):
            kiln.window.fx = [kiln.Trails(0.9)]

        def draw(self):
            kiln.background(0)
            kiln.stroke(None)
            kiln.blend(kiln.Blend.ADD)
            kiln.fill(90, 90, 90)
            kiln.circle(100, 80, 30)  # two stacked discs: 180 where they overlap
            kiln.circle(110, 80, 30)
            kiln.blend(kiln.Blend.ALPHA)

    frames, _ = frames_of(Glow(), 12)
    for pixels in frames:  # every frame is exactly what that frame drew
        assert pixels[80, 75, 0] == 90 and pixels[80, 105, 0] == 180 and pixels[80, 135, 0] == 90
    plain = render_frames(Glow(), frames=1, size=SIZE)
    assert np.array_equal(frames[-1], plain), "a steady picture is its own trail"


def test_a_trail_reaches_the_background_exactly_not_a_faint_ghost():
    # Rounded to 8 bits each frame, a fade by 0.95 stalls at 10/255 forever (10 * 0.95 rounds
    # back to 10). The history is a float, so the visible value must go all the way down.
    for background, color, final in [(0, (255, 255, 255), 0), (255, (0, 0, 0), 255)]:
        app = Flash([kiln.Trails(0.95)], background=background, color=color)
        frames, _ = frames_of(app, 150)
        trace = [int(f[DISC[1], DISC[0], 0]) for f in frames]
        assert trace[0] == color[0]
        step = -np.diff(trace) if background == 255 else np.diff(trace)
        assert (step <= 0).all(), "the value never turns back"
        assert any(abs(v - background) < 10 for v in trace), "it went below the 8-bit stall"
        assert trace[-1] == final
        assert (frames[-1] == frames[-1][5, 5]).all(), "the whole frame is the background"


def test_trails_then_bloom_and_bloom_then_trails_differ_as_described():
    decay = 0.7
    bloom = (0.4, 10, 0.9)

    class Square(Scene):
        def draw(self):
            kiln.background(0)
            kiln.stroke(None)
            if kiln.clock.frame == 0:
                kiln.fill(255)
                kiln.rect(*SQUARE)

    first = render_frames(Square(), frames=1, size=SIZE).astype(np.float64)  # the plain frame 0
    a, _ = frames_of(Square([kiln.Trails(decay), kiln.Bloom(*bloom)]), 2)
    b, _ = frames_of(Square([kiln.Bloom(*bloom), kiln.Trails(decay)]), 2)

    # [Trails, Bloom]: the trailed frame (decay times frame 0) is what blooms.
    after_trails = reference(first * decay, *bloom)
    assert np.abs(a[1][..., :3] - after_trails).max() <= 1.5
    # [Bloom, Trails]: the bloomed frame 0 is what fades.
    after_bloom = reference(first, *bloom) * decay
    assert np.abs(b[1][..., :3] - after_bloom).max() <= 2.0
    assert np.abs(a[1][..., :3].astype(float) - b[1][..., :3]).max() > 8, "the order matters"
    assert np.array_equal(a[0], b[0]), "the first frame has no history, in either order"


def test_removing_trails_and_listing_it_again_starts_clean():
    trails = kiln.Trails(0.9)
    other = kiln.Bloom()

    left = []

    def swap():  # out and back in with no frame between: no run could have released it
        kiln.window.fx = [other]
        left.append(sorted(_state.renderer._post._images))  # the history goes the moment it leaves
        kiln.window.fx = [trails]

    def empty():
        kiln.window.fx = []

    def back():
        kiln.window.fx = [trails]

    changes = {2: swap, 4: empty, 5: back}
    frames, _ = frames_of(Flash([trails], changes=changes), 7)
    color = np.array(COLOR, np.float64)
    assert np.abs(disc_pixel(frames[1])[:3] - color * 0.9).max() <= 2.0
    assert left == [[]]
    assert (disc_pixel(frames[2])[:3] == 0).all(), "the swap dropped the trail"
    assert (disc_pixel(frames[4])[:3] == 0).all(), "fx = [] shows the plain frame"
    assert (disc_pixel(frames[5])[:3] == 0).all() and (disc_pixel(frames[6])[:3] == 0).all()


def test_clearing_fx_mid_run_returns_the_next_frame_to_plain_and_frees_the_images():
    seen = {}

    class Clearing(Flash):
        def draw(self):
            super().draw()
            post = _state.renderer._post
            if kiln.clock.frame == 1:
                seen["images"] = sorted(post._images)
            if kiln.clock.frame == 2:
                kiln.window.fx = []
                seen["after"] = _state.renderer._post

    frames, _ = frames_of(Clearing([kiln.Trails(0.9)]), 4)
    assert seen["images"] == ["trail0", "trail0_prev"]
    assert seen["after"] is None
    assert np.abs(disc_pixel(frames[1])[:3] - np.array(COLOR) * 0.9).max() <= 2.0
    assert (disc_pixel(frames[2])[:3] == 0).all() and (disc_pixel(frames[3])[:3] == 0).all()


def test_decay_can_change_between_frames():
    trails = kiln.Trails(0.9)
    frames, _ = frames_of(Flash([trails], changes={2: lambda: setattr(trails, "decay", 0.5)}), 4)
    color = np.array(COLOR, np.float64)
    expected = [color, color * 0.9, color * 0.9 * 0.5, color * 0.9 * 0.5 * 0.5]
    for k, want in enumerate(expected):
        assert np.abs(disc_pixel(frames[k])[:3] - want).max() <= 2.0, f"frame {k + 1}"


def test_decay_zero_is_the_plain_frame():
    plain, _ = frames_of(Flash([]), 3)
    zero, _ = frames_of(Flash([kiln.Trails(0)]), 3)
    for a, b in zip(plain, zero, strict=True):
        assert np.array_equal(a, b)


def test_reading_a_frame_twice_does_not_step_the_fade_twice():
    class Reads(Flash):
        def draw(self):
            super().draw()
            if kiln.clock.frame == 2:
                _state.renderer.flush()
                _state.renderer.read_pixels()  # a mid-frame read: the effect runs on part of it
                kiln.fill(255)
                kiln.rect(0, 0, 4, 4)  # and the frame changes after it
                _state.renderer.flush()
                _state.renderer.read_pixels()

    frames, _ = frames_of(Reads([kiln.Trails(0.9)]), 4)
    expected = np.array(COLOR, np.float64) * 0.9**2
    assert np.abs(disc_pixel(frames[2])[:3] - expected).max() <= 2.0
    assert np.abs(disc_pixel(frames[3])[:3] - expected * 0.9).max() <= 2.0


def test_trails_at_pixel_ratio_2_fade_the_same():
    one, _ = frames_of(Flash([kiln.Trails(0.9)]), 4, pixel_ratio=1.0)
    two, _ = frames_of(Flash([kiln.Trails(0.9)]), 4, pixel_ratio=2.0)
    assert two[0].shape[:2] == (SIZE[1] * 2, SIZE[0] * 2)
    for a, b in zip(one, two, strict=True):
        assert np.abs(disc_pixel(a) - disc_pixel(b, 2)).max() <= 2.0


def test_trails_start_again_when_the_window_changes_size():
    sizes = [(200, 160), (120, 100), (260, 220)]  # the last passes the pooled target

    class Resizing(Flash):
        def update(self):
            n = kiln.clock.frame
            if 0 < n < len(sizes):
                w, h = sizes[n]
                _state.renderer.resize((w, h), (w, h))

    frames, _ = frames_of(Resizing([kiln.Trails(0.9)]), 3)
    assert [f.shape[:2] for f in frames] == [(h, w) for w, h in sizes]
    assert tuple(disc_pixel(frames[0])[:3]) == COLOR
    assert (frames[1][80, 100, :3] == 0).all() and (frames[2][80, 100, :3] == 0).all(), (
        "no ghost of the old size's history"
    )


def test_a_transparent_window_keeps_valid_premultiplied_pixels_and_fades_alpha():
    decay = 0.8

    class Clear(kiln.App):
        def setup(self):
            kiln.window.fx = [kiln.Trails(decay)]

        def draw(self):
            kiln.clear(0)
            kiln.stroke(None)
            if kiln.clock.frame == 0:
                kiln.fill(255, 128, 0)
                kiln.circle(*DISC, 25.5)  # an anti-aliased edge

    stored, reads = [], []

    def on_frame(pixels):
        r = _state.renderer
        reads.append(pixels)
        w, h = r.pixel_size
        image = r._frame_image()
        raw = np.frombuffer(image.read(), np.float32).reshape(image.size[1], image.size[0], 4)
        stored.append(raw[:h, :w].astype(np.float64))

    render_frames(Clear(), frames=4, size=SIZE, on_frame=on_frame)
    for k, (raw, read) in enumerate(zip(stored, reads, strict=True)):
        assert (raw[..., :3] <= raw[..., 3:] + 1e-3).all(), f"frame {k + 1}: colour above alpha"
        centre = read[DISC[1], DISC[0]].astype(np.float64)
        assert abs(centre[3] - 255 * decay**k) <= 3, f"alpha of frame {k + 1}"
        assert abs(centre[0] - 255) <= 4 and abs(centre[1] - 128) <= 4, "straight colour stays"
        assert tuple(read[5, 5]) == (0, 0, 0, 0)


@pytest.mark.parametrize("decay", [-0.1, 1.0, 1.5, float("nan")])
def test_trails_rejects_a_decay_outside_zero_to_one(decay):
    with pytest.raises(ValueError, match="Trails decay"):
        kiln.Trails(decay)


def test_trails_decay_is_settable_and_listed_with_the_other_effects():
    trails = kiln.Trails()
    assert trails.decay == 0.9 and "decay=0.9" in repr(trails)
    trails.decay = 0
    assert trails.decay == 0.0
    with pytest.raises(ValueError, match="Trails decay"):
        trails.decay = 1

    class Listed(kiln.App):
        def setup(self):
            both = [kiln.Bloom(), trails]
            kiln.window.fx = both
            assert kiln.window.fx == both

    render_frames(Listed(), frames=1, size=SIZE)
