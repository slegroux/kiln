"""Post effects: ``kiln.window.fx = [kiln.Bloom()]`` on the window's finished frame."""

import gc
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


def reference(frame, threshold, radius, strength, ratio=1.0, clip=True):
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
    result = rgb + strength * glow
    return (np.clip(result, 0.0, 1.0) * 255.0 if clip else result * 255.0)[::-1]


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


def test_a_background_that_changes_is_the_new_one_at_once_and_a_shape_still_fades():
    decay, grey = 0.9, 100
    color = (60, 30, 10)

    class Shift(kiln.App):
        def setup(self):
            kiln.window.fx = [kiln.Trails(decay)]

        def draw(self):
            kiln.background(0 if kiln.clock.frame < 2 else grey)
            kiln.stroke(None)
            if kiln.clock.frame == 0:
                kiln.fill(*color)
                kiln.circle(*DISC, 30)

    frames, _ = frames_of(Shift(), 6)
    for k, pixels in enumerate(frames):
        assert (
            pixels[5, 5] == (0 if k < 2 else grey, 0 if k < 2 else grey, 0 if k < 2 else grey, 255)
        ).all()
        bg = 0 if k < 2 else grey
        expected = bg + np.array(color, np.float64) * decay**k  # its difference from black, faded
        assert np.abs(disc_pixel(pixels)[:3] - expected).max() <= 2.0, f"frame {k + 1}"


@pytest.mark.parametrize("clear", [(255, 0, 0, 128), (30, 60, 90), (0, 0, 0, 0)])
def test_a_static_picture_keeps_every_pixel_the_window_stores_whatever_the_clear(clear):
    class Static(kiln.App):
        def setup(self):
            kiln.window.fx = [kiln.Trails(0.8)]

        def draw(self):
            kiln.clear(*clear)

    stored = []

    def on_frame(_):
        r = _state.renderer
        w, h = r.pixel_size
        plain = np.frombuffer(r.target.read(), np.uint8).reshape(r.target.size[1], -1, 4)
        image = r._frame_image()
        result = np.frombuffer(image.read(), np.float32).reshape(image.size[1], -1, 4)
        stored.append((plain[:h, :w], np.round(result[:h, :w] * 255).astype(np.uint8)))

    render_frames(Static(), frames=4, size=SIZE, on_frame=on_frame)
    for k, (plain, result) in enumerate(stored):
        assert np.array_equal(plain, result), f"frame {k + 1}: {plain[5, 5]} became {result[5, 5]}"


def test_a_trail_over_a_translucent_clear_keeps_the_untouched_pixels_and_valid_colour():
    class Over(kiln.App):
        def setup(self):
            kiln.window.fx = [kiln.Trails(0.8)]

        def draw(self):
            kiln.clear(255, 0, 0, 128)
            kiln.stroke(None)
            if kiln.clock.frame == 0:
                kiln.fill(255)
                kiln.circle(*DISC, 25.5)

    stored = []

    def on_frame(_):
        r = _state.renderer
        w, h = r.pixel_size
        image = r._frame_image()
        raw = np.frombuffer(image.read(), np.float32).reshape(image.size[1], -1, 4)
        stored.append(raw[:h, :w].astype(np.float64))

    render_frames(Over(), frames=4, size=SIZE, on_frame=on_frame)
    clear = np.array([255, 0, 0, 128]) / 255
    for k, raw in enumerate(stored):
        assert np.abs(raw[5, 5] - clear).max() <= 1e-6, f"frame {k + 1}: the clear itself"
        limit = np.maximum(raw[..., 3:], clear[:3])  # alpha, or the clear's own value
        assert (raw[..., :3] <= limit + 1e-6).all(), f"frame {k + 1}: colour above both"
    assert stored[1][DISC[1], DISC[0], 3] > clear[3] + 0.05, "the trail is there"


def test_a_read_in_update_after_draws_does_not_become_the_next_frames_history():
    decay = 0.9

    def read_after_a_draw():
        kiln.fill(255)
        kiln.rect(0, 0, 10, 10)
        _state.renderer.flush()
        _state.renderer.read_pixels()

    frames, _ = frames_of(Flash([kiln.Trails(decay)], changes={2: read_after_a_draw}), 6)
    color = np.array(COLOR, np.float64)
    for k, pixels in enumerate(frames):
        assert np.abs(disc_pixel(pixels)[:3] - color * decay**k).max() <= 2.0, f"frame {k + 1}"
        assert (pixels[5, 5] == (0, 0, 0, 255)).all(), f"frame {k + 1}: the update's rect"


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


# --- fbo.fx ----------------------------------------------------------------------------------


class FboScene(kiln.App):
    """Draws into an Fbo on the frames ``blocks`` names, shows it on the window, and reads it.

    ``paint`` is the content of a block (black, and a disc in frame 0 only, by default);
    ``reads`` collects ``fbo.read()`` at the end of every frame.
    """

    def __init__(self, fx=None, blocks=None, paint=None, size=SIZE, fmt=kiln.TextureFormat.RGBA8):
        self.fx_list = fx
        self.blocks = blocks
        self.paint = paint or self.flash
        self.size = size
        self.fmt = fmt
        self.reads = []
        self.raws = []  # the canvas's own pixels at the end of each frame, when it has one
        self.fbo = None

    def flash(self, frame):
        kiln.background(0)
        kiln.stroke(None)
        if frame == 0:
            kiln.fill(*COLOR)
            kiln.circle(*DISC, 30)

    def setup(self):
        self.fbo = kiln.Fbo(*self.size, self.fmt)
        if self.fx_list is not None:
            self.fbo.fx = self.fx_list

    def draw(self):
        frame = kiln.clock.frame
        kiln.background(0)
        if self.blocks is None or frame in self.blocks:
            with self.fbo:
                self.paint(frame)
        self.fbo.draw(0, 0)
        self.reads.append(self.fbo.read())
        if self.fbo._canvas is not None and self.fmt == kiln.TextureFormat.RGBA8:
            w, h = self.size
            raw = np.frombuffer(self.fbo._canvas.image.read(), np.uint8)
            self.raws.append(raw.reshape(h, w, 4)[::-1].copy())


def squares(frame):
    kiln.background(0)
    kiln.stroke(None)
    kiln.fill(255)
    kiln.rect(*SQUARE)


def fbo_read(app, frames=1, **kwargs):
    """Runs ``app``; returns the window's last frame and ``app.reads`` (the Fbo each frame)."""
    window = render_frames(app, frames=frames, size=kwargs.pop("size", SIZE), **kwargs)
    return window, app.reads


def test_bloom_on_an_fbo_matches_the_numpy_reference_and_the_same_shapes_on_the_window():
    bloom = kiln.Bloom(0.5, 12, 0.6)
    plain_window = render()  # the white square on black, no effects
    bloomed_window = render([bloom])
    window, reads = fbo_read(FboScene([bloom], paint=squares))
    expected = reference(plain_window, 0.5, 12, 0.6)
    assert np.abs(reads[0][..., :3].astype(np.float64) - expected).max() <= 1.0
    assert np.abs(window[..., :3].astype(np.float64) - bloomed_window[..., :3]).max() <= 3.0
    assert np.array_equal(window, reads[0]), "draw shows what read returns"
    assert (reads[0][..., 3] == 255).all()


def test_an_fbo_keeps_its_own_pixels_under_the_effects():
    bloom = kiln.Bloom(0.5, 12, 0.6)
    bars = [(10, 10, 30, 30), (140, 100, 30, 30)]

    def paint(frame):
        if frame == 0:
            kiln.background(0)
        kiln.stroke(None)
        kiln.fill(255)
        kiln.rect(*bars[frame])

    app = FboScene([bloom], paint=paint)
    _, shown = fbo_read(app, frames=2)
    plain_app = FboScene([], paint=paint)
    _, plain = fbo_read(plain_app, frames=2)
    # The Fbo is never cleared after frame 0: frame 1's block draws on the squares of frame 0,
    # not on frame 0's glow, so the result is the glow of both squares.
    for k in (0, 1):
        error = np.abs(shown[k][..., :3].astype(np.float64) - reference(plain[k], 0.5, 12, 0.6))
        assert error.max() <= 1.0, f"frame {k}"
    assert not np.array_equal(shown[0], plain[0])
    assert np.array_equal(app.raws[1], plain[1]), "the canvas holds the Fbo's pixels, glow-free"


def test_an_fbo_without_fx_makes_nothing_and_draws_into_its_own_image():
    seen = {}

    class Plain(FboScene):
        def draw(self):
            pool = _state.renderer.textures
            before = pool.created
            fbo = kiln.Fbo(*SIZE)
            seen["slots"] = pool.created - before
            seen["state"] = (fbo._canvas, fbo._post, fbo._draw is fbo._slot, fbo.fx, fbo._fx)
            posts = []
            original = _state.renderer._run_fbo_post
            _state.renderer._run_fbo_post = lambda *a: posts.append(a)
            try:
                with fbo:
                    squares(0)
                fbo.draw(0, 0)
                fbo.read()
            finally:
                _state.renderer._run_fbo_post = original
            seen["posts"] = posts
            seen["pixels"] = fbo.read()
            seen["chains"] = _state.renderer.post_collected

    render_frames(Plain(), frames=1, size=SIZE)
    assert seen["slots"] == 1, "one pooled image for the Fbo"
    assert seen["state"] == (None, None, True, [], ())
    assert seen["posts"] == [] and seen["chains"] == []
    assert np.array_equal(seen["pixels"], render()), "the same pixels as the shapes on the window"


def test_an_fbo_with_fx_has_a_canvas_and_a_chain_that_go_when_the_list_is_emptied():
    seen = {}

    class Toggle(FboScene):
        def draw(self):
            fbo, pool = self.fbo, _state.renderer.textures
            n = kiln.clock.frame
            if n == 1:
                seen["with"] = (
                    fbo._canvas is not None,
                    fbo._post is not None,
                    fbo._draw is fbo._canvas,
                )
                seen["free"] = len(pool._lru)
                fbo.fx = []
                seen["off"] = (fbo._canvas, fbo._post, fbo._draw is fbo._slot, len(pool._lru))
            super().draw()

    app = Toggle([kiln.Bloom(0.5, 12, 0.6)], blocks=[0], paint=squares)
    _, reads = fbo_read(app, frames=3)
    assert seen["with"] == (True, True, True)
    assert seen["off"][:3] == (None, None, True)
    assert seen["off"][3] == seen["free"] + 1, "the canvas went back to the pool"
    plain = render()
    assert not np.array_equal(reads[0], plain), "frame 0 shows the glow"
    assert np.array_equal(reads[1], plain) and np.array_equal(reads[2], plain), (
        "emptied in frame 1: the Fbo shows its own pixels"
    )


def test_setting_fx_on_an_fbo_that_has_pixels_applies_the_effects_to_them():
    class Late(FboScene):
        def draw(self):
            if kiln.clock.frame == 1:
                self.fbo.fx = [kiln.Bloom(0.5, 12, 0.6)]  # no block in this frame
            super().draw()

    _, reads = fbo_read(Late([], blocks=[0], paint=squares), frames=2)
    plain = render()
    assert np.array_equal(reads[0], plain)
    error = np.abs(reads[1][..., :3].astype(np.float64) - reference(plain, 0.5, 12, 0.6))
    assert error.max() <= 1.0


def test_fx_set_before_the_fbo_is_allocated_stays_across_allocate():
    class Early(kiln.App):
        def setup(self):
            self.fbo = kiln.Fbo()
            self.fbo.fx = [kiln.Bloom(0.5, 12, 0.6)]
            assert len(self.fbo.fx) == 1
            self.fbo.allocate(*SIZE)

        def draw(self):
            with self.fbo:
                squares(0)
            if kiln.clock.frame == 1:
                self.glow = self.fbo.read()
                self.fbo.allocate(*SIZE)  # again: the effects stay
            if kiln.clock.frame == 2:
                with self.fbo:
                    squares(0)
                self.again = self.fbo.read()

    app = Early()
    render_frames(app, frames=3, size=SIZE)
    expected = reference(render(), 0.5, 12, 0.6)
    for pixels in (app.glow, app.again):
        assert np.abs(pixels[..., :3].astype(np.float64) - expected).max() <= 1.0


def test_an_fbo_with_fx_drawn_into_itself_still_raises():
    class Loop(kiln.App):
        def setup(self):
            self.fbo = kiln.Fbo(*SIZE)
            self.fbo.fx = [kiln.Bloom()]

        def draw(self):
            with self.fbo:
                with pytest.raises(ValueError, match="feedback loop"):
                    self.fbo.draw(0, 0)
                with pytest.raises(RuntimeError, match="being drawn into"):
                    self.fbo.fx = []

    render_frames(Loop(), frames=1, size=SIZE)


@pytest.mark.parametrize(
    "value, error",
    [(kiln.Bloom(), TypeError), ("bloom", TypeError), (3, TypeError), ([3], TypeError)],
)
def test_fbo_fx_checks_its_list_as_the_window_does(value, error):
    class Bad(kiln.App):
        def setup(self):
            fbo = kiln.Fbo(*SIZE)
            with pytest.raises(error, match="fx takes") as on_fbo:
                fbo.fx = value
            with pytest.raises(error, match="fx takes") as on_window:
                kiln.window.fx = value
            assert str(on_fbo.value) == str(on_window.value)
            same = kiln.Bloom()
            with pytest.raises(ValueError, match="only appear once"):
                fbo.fx = [same, same]
            fbo.fx = (same,)
            listed = fbo.fx
            listed.clear()
            assert fbo.fx == [same], "the list read back is a copy"

    render_frames(Bad(), frames=1, size=SIZE)


def test_trails_on_an_fbo_step_once_per_block_not_once_per_frame():
    decay = 0.8
    # Blocks at frames 0, 3 and 4: the Fbo is not drawn into in frames 1 and 2, so it does
    # not fade in them; each block that clears it fades the disc one step further.
    app = FboScene([kiln.Trails(decay)], blocks=[0, 3, 4])
    _, reads = fbo_read(app, frames=6)
    color = np.array(COLOR, np.float64)
    expected = [color, color, color, color * decay, color * decay**2, color * decay**2]
    for k, want in enumerate(expected):
        got = reads[k][DISC[1], DISC[0], :3].astype(np.float64)
        assert np.abs(got - want).max() <= 2.0, f"frame {k}"


class ClearThenBlock(FboScene):
    """Each frame an ``fbo.clear()`` and a block that draws the disc once (``inside``: in it)."""

    inside = False

    def draw(self):
        frame = kiln.clock.frame
        kiln.background(0)
        if not self.inside:
            self.fbo.clear()
        with self.fbo:
            if self.inside:
                self.fbo.clear()
            kiln.stroke(None)
            if frame == 0:
                kiln.fill(*COLOR)
                kiln.circle(*DISC, 30)
        self.reads.append(self.fbo.read())


@pytest.mark.parametrize("inside", [False, True], ids=["clear then block", "clear in the block"])
def test_clearing_an_fbo_is_not_a_block_so_trails_steps_once_a_frame(inside):
    decay = 0.5
    app = ClearThenBlock([kiln.Trails(decay)])
    app.inside = inside
    _, reads = fbo_read(app, frames=5)
    alpha = [r[DISC[1], DISC[0], 3] for r in reads]
    assert [abs(a - 255 * decay**k) <= 2 for k, a in enumerate(alpha)] == [True] * 5, alpha


def test_a_clear_outside_a_block_runs_no_effects():
    class OnlyClears(FboScene):
        def draw(self):
            self.runs = [self.fbo._post.runs]
            self.fbo.clear()
            self.fbo.clear(255, 0, 0)
            self.fbo.read()  # renders the clears
            self.runs.append(self.fbo._post.runs)

    app = OnlyClears([kiln.Bloom(), kiln.Trails()])
    render_frames(app, frames=1, size=SIZE)
    assert app.runs[0] == app.runs[1]


def test_one_trails_in_the_window_and_in_an_fbo_keeps_a_history_for_each():
    trails = kiln.Trails(0.8)
    small = (100, 80)
    mid = (50, 40)

    def corner_disc(frame):
        kiln.background(0)
        kiln.stroke(None)
        if frame == 0:
            kiln.fill(*COLOR)
            kiln.circle(*mid, 20)

    class Both(FboScene):
        def setup(self):
            super().setup()
            kiln.window.fx = [trails]

        def draw(self):
            frame = kiln.clock.frame
            kiln.background(0)
            kiln.stroke(None)
            if frame == 0:
                kiln.fill(*COLOR)
                kiln.circle(30, 120, 20)  # the window's own disc, away from the Fbo's corner
            if frame in (0, 3):
                with self.fbo:
                    self.paint(frame)
            self.fbo.draw(100, 0)  # the Fbo's 100 x 80 corner, top right
            self.reads.append(self.fbo.read())

    app = Both([trails], size=small, paint=corner_disc)
    frames = []
    render_frames(app, frames=5, size=SIZE, on_frame=frames.append)
    color = np.array(COLOR, np.float64)
    for k, pixels in enumerate(frames):  # the window's history steps every frame
        window_disc = pixels[120, 30, :3].astype(np.float64)
        assert np.abs(window_disc - color * 0.8**k).max() <= 2.0, f"window frame {k}"
    # The Fbo's steps with its blocks (frames 0 and 3): whole until the second block.
    fbo_values = [int(r[mid[1], mid[0], 0]) for r in app.reads]
    assert fbo_values[:3] == [COLOR[0]] * 3
    assert abs(fbo_values[3] - COLOR[0] * 0.8) <= 2 and abs(fbo_values[4] - COLOR[0] * 0.8) <= 2


def test_nested_fbos_each_apply_their_own_effects_in_order():
    inner_bloom, outer_bloom = (0.5, 6, 0.8), (0.3, 14, 0.7)
    inner_size, at = (100, 80), (50, 40)
    square = (30, 20, 30, 30)

    class Nested(kiln.App):
        def setup(self):
            self.inner = kiln.Fbo(*inner_size)
            self.outer = kiln.Fbo(*SIZE)
            self.inner.fx = [kiln.Bloom(*inner_bloom)]
            self.outer.fx = [kiln.Bloom(*outer_bloom)]

        def draw(self):
            with self.outer:
                kiln.background(0)
                with self.inner:
                    kiln.background(0)
                    kiln.stroke(None)
                    kiln.fill(255)
                    kiln.rect(*square)
                self.inner.draw(*at)
            self.result = self.outer.read()

    app = Nested()
    render_frames(app, frames=1, size=SIZE)

    inner_plain = np.zeros((inner_size[1], inner_size[0], 4), np.uint8)
    inner_plain[..., 3] = 255
    x, y, w, h = square
    inner_plain[y : y + h, x : x + w, :3] = 255
    inner_done = reference(inner_plain, *inner_bloom)
    placed = np.zeros((SIZE[1], SIZE[0], 4), np.float64)
    placed[..., 3] = 255
    placed[at[1] : at[1] + inner_size[1], at[0] : at[0] + inner_size[0], :3] = inner_done
    expected = reference(placed, *outer_bloom)
    error = np.abs(app.result[..., :3].astype(np.float64) - expected)
    assert error.max() <= 3.0, f"max difference {error.max():.2f}/255"


def test_a_float_fbo_keeps_its_range_through_the_effects():
    bloom = kiln.Bloom(0.5, 12, 0.6)
    app = FboScene([bloom], paint=squares, fmt=kiln.TextureFormat.RGBA16F)
    _, reads = fbo_read(app)
    assert reads[0].dtype == np.float32
    expected = reference(render(), 0.5, 12, 0.6, clip=False) / 255.0
    assert np.abs(reads[0][..., :3] - expected).max() <= 2.0 / 255.0
    assert reads[0].max() > 1.3, "white plus its glow stays above 1 in a float Fbo"


def test_releasing_an_fbo_with_fx_frees_its_canvas_and_chain_and_a_collected_one_does_too():
    seen = {}

    class Releasing(FboScene):
        def draw(self):
            pool = _state.renderer.textures
            n = kiln.clock.frame
            if n == 0:
                seen["free_before"] = len(pool._lru)
                chain = self.fbo._post
                with self.fbo:
                    squares(0)
                self.fbo.release()
                seen["released"] = (self.fbo._canvas, self.fbo._post, len(pool._lru), chain)
                kiln.background(0)
                return
            if n == 1:
                lost = kiln.Fbo(*SIZE)
                lost.fx = [kiln.Trails()]
                with lost:
                    squares(0)
                seen["chain"] = lost._post
                _state.renderer.flush()  # the pending draws hold the Fbo until they are rendered
                del lost
                gc.collect()
                seen["pending"] = list(_state.renderer.post_collected)
            kiln.background(0)

    app = Releasing([kiln.Bloom()])
    render_frames(app, frames=3, size=SIZE)
    canvas, post, free, chain = seen["released"]
    assert canvas is None and post is None
    assert free == seen["free_before"] + 2, "the Fbo's image and its canvas went back to the pool"
    assert chain._images == {} and chain._pipelines == {}
    assert seen["pending"] == [seen["chain"]]
    assert seen["chain"]._images == {}, "freed at the next frame's start"


def test_uploading_into_an_fbo_with_fx_shows_the_effects_of_the_pixels():
    plain = render()

    class Upload(kiln.App):
        def setup(self):
            self.fbo = kiln.Fbo(*SIZE)
            self.fbo.fx = [kiln.Bloom(0.5, 12, 0.6)]

        def draw(self):
            self.fbo.texture.upload(plain)
            self.result = self.fbo.read()

    app = Upload()
    render_frames(app, frames=1, size=SIZE)
    error = np.abs(app.result[..., :3].astype(np.float64) - reference(plain, 0.5, 12, 0.6))
    assert error.max() <= 1.0


# --- the cost guard: no effects, no cost -----------------------------------------------------


def objects_by_frame(app, frames, *, only=None):
    """Runs ``app``; returns {frame: zengl objects alive} read after each frame was presented."""
    counts = {}

    def on_frame(_):
        frame = kiln.clock.frame
        if only is None or frame in only:
            counts[frame] = len(_state.renderer.ctx.gc())

    render_frames(app, frames=frames, size=SIZE, on_frame=on_frame)
    return counts


@pytest.fixture
def chains(monkeypatch):
    """Counts the chains made and the effects run, for the window and for any Fbo."""
    from kiln.graphics import fbo, renderer

    made, ran = [], []

    class Counting(renderer.PostChain):
        def __init__(self, *args, **kwargs):
            made.append(self)
            super().__init__(*args, **kwargs)

        def run(self, *args, **kwargs):
            ran.append(self)
            return super().run(*args, **kwargs)

    monkeypatch.setattr(renderer, "PostChain", Counting)
    monkeypatch.setattr(fbo, "PostChain", Counting)
    return made, ran


def test_no_cost_a_window_without_fx_makes_no_chain_image_or_pipeline_in_30_frames(chains):
    made, ran = chains
    seen = []

    class Plain(Scene):
        def update(self):
            r = _state.renderer
            seen.append((r._post, r._post_image, r._post_valid, r._frame_image() is r.target))

    plain = objects_by_frame(Plain(), 30, only={4, 29})
    assert made == [] and ran == [], "a chain was made or run for a sketch with no effects"
    assert seen == [(None, None, False, True)] * 30
    assert plain[4] == plain[29], "the zengl objects grow while no effects are set"
    with_bloom = objects_by_frame(Scene([kiln.Bloom()]), 30, only={29})
    assert plain[29] < with_bloom[29], "the count cannot tell a chain's images from none"


def test_no_cost_an_fbo_without_fx_makes_no_chain_canvas_or_pass_in_30_frames(chains):
    made, ran = chains
    seen = []

    class Plain(FboScene):
        def draw(self):
            super().draw()
            pool = _state.renderer.textures
            seen.append(
                (self.fbo._post, self.fbo._canvas, pool.created, len(_state.renderer.ctx.gc()))
            )

    app = Plain(None, paint=squares)
    render_frames(app, frames=30, size=SIZE)
    assert made == [] and ran == [], "a chain was made or run for an Fbo with no effects"
    assert {post for post, _, _, _ in seen} == {None}
    assert {canvas for _, canvas, _, _ in seen} == {None}
    assert len({(created, alive) for _, _, created, alive in seen[3:]}) == 1, (
        "the Fbo's cost grows frame by frame"
    )

    seen.clear()
    render_frames(Plain([kiln.Bloom()], paint=squares), frames=30, size=SIZE)
    assert len(made) == 1 and ran, "the guard cannot see a chain"
    assert seen[-1][0] is not None and seen[-1][1] is not None


class Toggling(Scene):
    """Sets ``effects`` in the update of every fourth frame and empties ``fx`` two frames on."""

    def __init__(self, effects):
        super().__init__(None)
        self.effects = effects

    def update(self):
        phase = kiln.clock.frame % 4
        if phase == 2:
            kiln.window.fx = self.effects
        elif phase == 0:
            kiln.window.fx = []


def test_no_cost_setting_then_clearing_window_fx_over_200_frames_frees_every_image():
    effects = [kiln.Bloom(), kiln.Trails(0.9)]
    cleared = {f for f in range(60, 200) if f % 4 in (0, 1)}
    holding = {f for f in range(60, 200) if f % 4 in (2, 3)}
    counts = objects_by_frame(Toggling(effects), 200, only=cleared | holding)
    baseline = objects_by_frame(Scene(None), 200, only={199})[199]
    assert {counts[f] for f in cleared} == {baseline}, "an emptied fx leaves objects behind"
    assert len({counts[f] for f in holding}) == 1, "each time fx is set it makes more"
    assert counts[min(holding)] > baseline, "the count cannot tell a chain's images from none"


def test_no_cost_the_chain_of_an_emptied_window_fx_holds_nothing():
    made = {}

    class Watching(Toggling):
        def update(self):
            super().update()
            post = _state.renderer._post
            made.setdefault("last", post)
            if post is not None:
                made[id(post)] = post
            made["last"] = post

    render_frames(Watching([kiln.Bloom(), kiln.Trails(0.9)]), frames=13, size=SIZE)
    assert made.pop("last") is None  # emptied in frame 12
    assert len(made) == 3  # made in frames 2, 6 and 10
    assert all(not chain._images and not chain._pipelines for chain in made.values())


class TogglingFbo(FboScene):
    """Sets the Fbo's effects every fourth frame and empties them two frames on."""

    def __init__(self, effects):
        super().__init__(None, paint=squares)
        self.effects = effects
        self.counts = {}

    def draw(self):
        phase = kiln.clock.frame % 4
        if phase == 2:
            self.fbo.fx = self.effects
        elif phase == 0:
            self.fbo.fx = []
        super().draw()
        pool = _state.renderer.textures
        self.counts[kiln.clock.frame] = (len(_state.renderer.ctx.gc()), len(pool._lru))


def test_no_cost_setting_then_clearing_fbo_fx_over_200_frames_frees_every_image():
    app = TogglingFbo([kiln.Bloom(), kiln.Trails(0.9)])
    render_frames(app, frames=200, size=SIZE)
    cleared = {app.counts[f] for f in range(60, 200) if f % 4 in (0, 1)}
    holding = {app.counts[f] for f in range(60, 200) if f % 4 in (2, 3)}
    plain = FboScene(None, paint=squares)
    render_frames(plain, frames=200, size=SIZE)
    assert len(cleared) == 1, f"an emptied fbo.fx leaves objects behind: {sorted(cleared)}"
    assert len(holding) <= 2, f"each time fx is set it makes more: {sorted(holding)}"
    assert min(holding) > min(cleared), "the count cannot tell a chain's images from none"


# --- review fixes: reads after a frame, float range, reads in a block, a block that raises ---


def test_render_frames_returns_the_frame_shown_last_and_reads_between_frames_repeat_it():
    shown, between = [], []

    class ReadsBetween(Flash):
        def update(self):
            if kiln.clock.frame in (2, 3):  # after the last present: a key handler's save_screen
                r = _state.renderer
                between.append((kiln.clock.frame, r.read_pixels(), r.read_pixels()))

        def draw(self):
            super().draw()
            if kiln.clock.frame == 1:  # a read in draw, with nothing drawn after it
                _state.renderer.flush()
                between.append((1, _state.renderer.read_pixels(), None))

    result = render_frames(
        ReadsBetween([kiln.Trails(0.8)]), frames=5, size=SIZE, on_frame=shown.append
    )
    assert np.array_equal(result, shown[-1]), "the returned frame is the one last shown"
    for frame, first, second in between:
        before = shown[frame - 1] if frame > 1 else shown[1]
        assert np.array_equal(first, before), f"frame {frame}: the read is the frame shown"
        if second is not None:
            assert np.array_equal(first, second), f"frame {frame}: two reads differ"
    assert disc_pixel(shown[-1])[0] < disc_pixel(shown[-2])[0], "and Trails still fades each frame"


def test_trails_on_a_float_fbo_keeps_values_above_one():
    def additive(frame):
        kiln.background(0)
        kiln.stroke(None)
        kiln.blend(kiln.Blend.ADD)
        kiln.fill(255)
        for _ in range(3):
            kiln.rect(*SQUARE)
        kiln.blend(kiln.Blend.ALPHA)

    x, y = SQUARE[0] + 20, SQUARE[1] + 20
    plain = fbo_read(FboScene(None, paint=additive, fmt=kiln.TextureFormat.RGBA16F))[1][0]
    app = FboScene([kiln.Trails(0.5)], paint=additive, fmt=kiln.TextureFormat.RGBA16F)
    reads = fbo_read(app, frames=2)[1]
    assert plain[y, x, 0] == pytest.approx(3.0)
    assert reads[0][y, x, 0] == pytest.approx(3.0), "the first frame is what was drawn"
    assert reads[1][y, x, 0] == pytest.approx(3.0), "light drawn again each frame stays as bright"


def test_trails_on_a_float_fbo_fade_a_value_above_one_by_the_decay():
    def once(frame):
        kiln.background(0)
        kiln.stroke(None)
        if frame == 0:
            kiln.blend(kiln.Blend.ADD)
            kiln.fill(255)
            for _ in range(3):
                kiln.rect(*SQUARE)
            kiln.blend(kiln.Blend.ALPHA)

    x, y = SQUARE[0] + 20, SQUARE[1] + 20
    app = FboScene([kiln.Trails(0.5)], paint=once, fmt=kiln.TextureFormat.RGBA16F)
    reads = fbo_read(app, frames=3)[1]
    assert [reads[k][y, x, 0] for k in range(3)] == pytest.approx([3.0, 1.5, 0.75], abs=0.02)


class ReadsInBlock(FboScene):
    """Reads the Fbo at the end of its block, then after it (``inside`` and ``reads``)."""

    def __init__(self, fx=None):
        super().__init__(fx, paint=self.square_then_read)
        self.inside = []

    def square_then_read(self, frame):
        squares(frame)
        self.inside.append(self.fbo.read())
        self.inside.append(self.fbo.texture.read())


@pytest.mark.parametrize(
    "fx", [None, [kiln.Trails(0.8)], [kiln.Bloom(0.5, 12, 0.6)]], ids=["none", "trails", "bloom"]
)
def test_an_fbo_read_in_its_own_block_is_what_was_drawn_so_far_and_after_it_has_the_effects(fx):
    app = ReadsInBlock(fx)
    fbo_read(app)
    cx, cy = SQUARE[0] + 20, SQUARE[1] + 20
    near = (cy, SQUARE[0] - 6)  # just outside the square: only a glow reaches it
    plain = ReadsInBlock(None)
    fbo_read(plain)
    for pixels in app.inside:
        assert (pixels[cy, cx] == (255, 255, 255, 255)).all(), "the square drawn so far"
        assert np.array_equal(pixels, plain.inside[0]), "the canvas, without the effects"
    after = app.reads[0]
    assert (after[cy, cx] == (255, 255, 255, 255)).all()
    if fx is not None and isinstance(fx[0], kiln.Bloom):
        assert after[near][0] > 0 and app.inside[0][near][0] == 0, "the glow shows after"


def test_an_exception_inside_an_fbo_block_does_not_step_trails():
    class Raises(FboScene):
        def draw(self):
            try:
                super().draw()
            except ValueError:
                self.reads.append(self.fbo.read())

    def paint(frame):
        FboScene.flash(None, frame)
        if frame == 1:
            raise ValueError("the block did not complete")

    app = Raises([kiln.Trails(0.8)], paint=paint)
    reads = fbo_read(app, frames=3)[1]
    color = np.array(COLOR, np.float64)
    for k, want in enumerate([color, color, color * 0.8]):  # the aborted block steps nothing
        got = reads[k][DISC[1], DISC[0], :3].astype(np.float64)
        assert np.abs(got - want).max() <= 2.0, f"frame {k}"


def test_a_bloom_of_strength_zero_runs_no_pass_and_changes_nothing(monkeypatch):
    from kiln.graphics import post

    passes = []
    original = post.PostChain._pass

    def counting(self, *args, **kwargs):
        passes.append(args[0])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(post.PostChain, "_pass", counting)
    plain = render()
    assert np.array_equal(render([kiln.Bloom(strength=0)]), plain)
    assert passes == []


def test_a_3d_scene_drawn_in_an_fbo_with_effects_is_in_its_result():
    # A `with camera:` block inside `with fbo:` draws into the Fbo's canvas, the image its
    # effects read. Drawn into the shown image instead, the effects' result would cover it.
    centres = {}

    def scene(effects):
        class Sketch(kiln.App):
            def setup(self):
                self.cam = kiln.Camera(position=(0, 0, 400), target=(0, 0, 0))
                self.fbo = kiln.Fbo(64, 64)
                self.fbo.fx = effects

            def draw(self):
                with self.fbo:
                    kiln.background(0, 0, 0)
                    with self.cam:
                        kiln.light(None)
                        kiln.fill(255, 255, 255)
                        kiln.sphere(60)
                centres[bool(effects)] = self.fbo.read()[32, 32, :3].astype(int)

        render_frames(Sketch(), frames=2, size=(64, 64))

    scene([])
    scene([kiln.Trails(0.9)])
    assert centres[False].min() > 200
    assert np.abs(centres[True] - centres[False]).max() <= 2


# --- a Shader of the user's own in the list ---------------------------------------------------

INVERT = "vec4 shade(Material m) { return vec4(1.0 - m.color.rgb, m.color.a); }"
MIRROR = """
uniform sampler2D frame;
vec4 shade(Material m) { return texture(frame, vec2(1.0 - m.uv.x, m.uv.y)); }
"""
TINT = "uniform vec3 tint; vec4 shade(Material m) { return vec4(tint, 1.0); }"


@pytest.mark.parametrize("ratio", [1, 2])
def test_a_shader_in_window_fx_gets_the_frame_top_left_first(ratio):
    def frame(source):
        fx = None if source is None else [kiln.Shader(source)]
        return render_frames(Scene(fx, square=(10, 20, 40, 30)), 2, size=SIZE, pixel_ratio=ratio)

    plain = frame(None)
    assert np.array_equal(frame("vec4 shade(Material m) { return m.color; }"), plain)
    inverted = frame(INVERT)
    assert np.array_equal(inverted[..., :3], 255 - plain[..., :3])
    assert np.array_equal(frame(MIRROR), plain[:, ::-1])
    texel = "uniform sampler2D frame; vec4 shade(Material m) { "
    texel += f"return texelFetch(frame, ivec2(m.position * {ratio}.0), 0); }}"
    assert np.array_equal(frame(texel), plain), "m.position is in points from the top left"
    size = "vec4 shade(Material m) { return vec4(m.uv * m.resolution / 255.0, 0.0, 1.0); }"
    corner = frame(size)[-1, -1, :2]
    assert np.abs(corner.astype(int) - np.array(SIZE)).max() <= 1


@pytest.mark.parametrize("order", ["shader first", "shader last", "between trails and bloom"])
def test_a_shader_runs_in_list_order_with_bloom_and_trails(order):
    bloom = kiln.Bloom(threshold=0.5, radius=12, strength=0.6)
    if order == "shader first":  # a glow around what the mirror left
        got, want = render([kiln.Shader(MIRROR), bloom]), reference(render()[:, ::-1], 0.5, 12, 0.6)
    elif order == "shader last":
        got, want = render([bloom, kiln.Shader(MIRROR)]), render([bloom])[:, ::-1, :3]
    else:
        got = render([kiln.Trails(0.9), kiln.Shader(MIRROR), kiln.Shader(INVERT), bloom])
        want = reference(255 - render()[:, ::-1], 0.5, 12, 0.6)
    assert np.abs(got[..., :3].astype(float) - want).max() <= 1.0


def test_a_shader_effects_uniforms_can_change_between_frames_and_between_reads():
    class Changing(Scene):
        def setup(self):
            self.shader = kiln.Shader(TINT)
            self.seen = []
            kiln.window.fx = [self.shader]

        def draw(self):
            self.shader["tint"] = (1.0, 0.0, 0.0) if kiln.clock.frame % 2 else (0.0, 1.0, 0.0)
            super().draw()
            self.seen.append(_state.renderer.read_pixels()[0, 0, :3].tolist())
            self.shader["tint"] = (0.0, 0.0, 1.0)
            self.seen.append(_state.renderer.read_pixels()[0, 0, :3].tolist())

    app = Changing()
    last = render_frames(app, frames=2, size=SIZE)
    assert sorted(app.seen[::2]) == [[0, 255, 0], [255, 0, 0]]
    assert app.seen[1::2] == [[0, 0, 255]] * 2
    assert last[0, 0].tolist() == [0, 0, 255, 255]


def test_a_shader_effect_runs_every_frame_on_a_canvas_that_is_not_redrawn():
    shader = kiln.Shader("vec4 shade(Material m) { return vec4(vec3(m.time / 100.0), 1.0); }")

    def later():
        _state.start_time -= 50.0  # as if 50 seconds went by

    seen = run_frames(Once([shader], {3: later}), frames=5)
    assert [runs for _, runs, _ in seen] == [1, 2, 3, 4, 5]
    grays = [int(pixels[0, 0, 0]) for pixels, _, _ in seen]
    assert max(grays[:3]) < 20 and min(grays[3:]) > 120


def test_a_shader_effect_reads_a_texture_of_its_own_and_follows_a_new_one():
    source = "uniform sampler2D map; vec4 shade(Material m) { return texture(map, m.uv); }"

    class Mapped(Scene):
        def setup(self):
            self.shader = kiln.Shader(source)
            kiln.window.fx = [self.shader]

        def draw(self):
            super().draw()
            fbo = kiln.Fbo(8, 8)
            with fbo:
                kiln.clear(*((0, 200, 0) if kiln.clock.frame % 2 else (200, 0, 0)))
            self.shader["map"] = fbo

    got = {tuple(render_frames(Mapped(), n, size=SIZE)[0, 0, :3].tolist()) for n in (2, 3)}
    assert got == {(200, 0, 0), (0, 200, 0)}


def test_a_shader_on_an_fbo_keeps_straight_alpha_and_the_uniforms_of_each_block():
    class Blocks(kiln.App):
        def setup(self):
            self.shader = kiln.Shader(
                "uniform float k;"
                "vec4 shade(Material m) { return vec4(m.color.rgb * k, m.color.a); }"
            )
            self.a, self.b = kiln.Fbo(20, 10), kiln.Fbo(20, 10)
            self.shader["k"] = 1.0
            self.a.fx = self.b.fx = [self.shader]

        def draw(self):
            for fbo, k in ((self.a, 1.0), (self.b, 0.5)):
                self.shader["k"] = k
                with fbo:
                    kiln.clear(0)
                    kiln.stroke(None)
                    kiln.fill(200, 100, 0, 128)
                    kiln.rect(0, 0, 10, 10)
            self.read = [f.read() for f in (self.a, self.b)]

    app = Blocks()
    render_frames(app, frames=2, size=SIZE)
    for pixels, k in zip(app.read, (1.0, 0.5), strict=True):
        want = np.array([200 * k, 100 * k, 0, 128])
        assert np.abs(pixels[5, 5].astype(float) - want).max() <= 2
        assert (pixels[5, 15] == 0).all(), "nothing drawn stays transparent"


def test_a_shader_that_cannot_be_an_effect_says_why_and_leaves_the_list():
    class Bad(kiln.App):
        def setup(self):
            fbo = kiln.Fbo(8, 8)
            kept = kiln.Bloom()
            raw = kiln.Shader(
                vertex="in vec4 position; void main() { gl_Position = position; }",
                fragment="out vec4 c; void main() { c = vec4(1.0); }",
            )
            for owner in (kiln.window, fbo):
                owner.fx = [kept]
                for shader, why in ((raw, "raw program"), (kiln.Shader(), "nothing is loaded")):
                    with pytest.raises(RuntimeError, match=why):
                        owner.fx = [shader]
                assert owner.fx == [kept]

    render_frames(Bad(), frames=1, size=SIZE)


def test_a_shader_made_before_the_window_reports_its_error_when_the_list_is_set():
    shader = kiln.Shader("vec4 shade(Material m) {\n    return nope;\n}")

    class Late(kiln.App):
        def setup(self):
            with pytest.raises(kiln.ShaderError, match="nope"):
                kiln.window.fx = [shader]
            assert kiln.window.fx == []

    render_frames(Late(), frames=1, size=SIZE)


def test_no_cost_toggling_a_shader_effect_frees_its_images_and_pipelines():
    counts = []

    class Toggle(Scene):
        def setup(self):
            self.shader = kiln.Shader(MIRROR)

        def draw(self):
            super().draw()
            on = kiln.clock.frame % 4 < 2
            kiln.window.fx = [self.shader] if on else []
            if not on:
                counts.append(len(_state.renderer.pipelines))

    render_frames(Toggle(), frames=40, size=SIZE)
    assert len(set(counts[2:])) == 1, counts


def test_a_shader_effect_follows_a_window_that_grows_past_its_target():
    class Grow(Scene):
        def draw(self):
            super().draw()

        def update(self):
            if kiln.clock.frame == 2:
                _state.renderer.resize((700, 600), (700, 600))

    def final(fx):
        pixels = run_frames(Grow(fx), 4)[-1][0]
        assert pixels.shape == (600, 700, 4)
        return pixels

    plain = final(None)
    assert np.array_equal(final([kiln.Shader(MIRROR)]), plain[:, ::-1])


def test_a_shader_released_while_an_fbo_lists_it_raises_and_draws_go_back_to_the_window():
    class Released(kiln.App):
        def setup(self):
            self.fbo = kiln.Fbo(32, 32)
            self.effect = kiln.Shader("vec4 shade(Material m) { return m.color; }")
            self.fbo.fx = [self.effect]
            self.effect.release()

        def draw(self):
            kiln.background(0)
            with pytest.raises(RuntimeError, match="nothing is loaded"), self.fbo:
                kiln.background(0, 255, 0)
            kiln.fill(255, 0, 0)
            kiln.rect(0, 0, 64, 64)
            self.fbo.fx = []  # not "being drawn into"

    pixels = render_frames(Released(), size=(64, 64))
    assert (pixels[32, 32] == (255, 0, 0, 255)).all()


@pytest.mark.parametrize(
    "source, error",
    [("vec4 shade(Material m) { return nope; }", kiln.ShaderError), (None, RuntimeError)],
)
def test_an_unallocated_fbo_refuses_a_bad_shader_and_keeps_its_list(source, error):
    class Unallocated(kiln.App):
        def setup(self):
            fbo = kiln.Fbo()
            bloom = kiln.Bloom()
            fbo.fx = [bloom]
            with pytest.raises(error):
                fbo.fx = [kiln.Shader(source) if source else kiln.Shader()]
            assert fbo.fx == [bloom]

    render_frames(Unallocated(), size=(16, 16))
