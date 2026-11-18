"""A texture uploaded while it is drawn never makes the CPU wait for the GPU."""

import gc
import time

import numpy as np
import pytest
from _sketch import render_app

import kiln
from kiln import _state
from kiln.graphics import texture as texture_module
from kiln.graphics.texture import _IDLE_FRAMES, _SPARES
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

FRAMES = 200
WARMUP = 30  # frames left out of the timings: pipelines build, the GPU gets ahead
LOAD = 100  # full-window draws of the image per frame: enough for the GPU to run behind
WINDOW = (1000, 800)
# An update this long (p95, ms) is a stall; a bound relative to the control keeps a busy machine
# from failing the test.
P95_LIMIT_MS = 2.0
MEDIAN_LIMIT_MS = 0.5
IMAGES = 1 + _SPARES

# Which frames bring a new picture, at 60 Hz: every frame (a simulation), every 3rd (a 20 fps
# video), and 24 fps (gaps of 2, 3, 2, 3...).
CADENCES = {
    "every frame": lambda f: True,
    "every 3rd frame": lambda f: f % 3 == 0,
    "24 fps": lambda f: (f * 24) // 60 != ((f - 1) * 24) // 60,
}


class Stream(kiln.App):
    """Updates a 300x100 image on some frames under a heavy draw and times each update.

    Args:
        images: How many images take turns; 1 updates the same image every time.
        cadence: Whether a frame brings a new picture, by frame number.
    """

    def __init__(self, images: int, cadence) -> None:
        self.images = images
        self.cadence = cadence
        self.times = []  # milliseconds each update took, for the frames after the warm-up
        self.turn = 0

    def setup(self):
        self.pool = [kiln.Image() for _ in range(self.images)]
        self.pixels = np.random.default_rng(0).integers(0, 255, (100, 300, 4), dtype=np.uint8)
        for image in self.pool:
            image.pixels = self.pixels

    def draw(self):
        kiln.background(0)
        frame = kiln.clock.frame
        if self.cadence(frame):
            self.turn += 1
            self.pixels[:, :, 0] = frame * 7 % 256
            start = time.perf_counter()
            self.pool[self.turn % self.images].pixels = self.pixels
            if frame >= WARMUP:
                self.times.append((time.perf_counter() - start) * 1e3)
        kiln.tint(255, 255, 255, 40)
        for _ in range(LOAD):
            self.pool[self.turn % self.images].draw(0, 0, WINDOW[0], WINDOW[1])


def upload_ms(images: int, cadence=CADENCES["every frame"]) -> tuple[float, float]:
    """Returns the median and p95 of the update time of ``Stream(images, cadence)``, in ms."""
    app = Stream(images, cadence)
    render_frames(app, frames=FRAMES, size=WINDOW)
    times = np.array(app.times)
    return float(np.median(times)), float(np.percentile(times, 95))


@pytest.fixture(scope="module")
def control():
    """The update time with nothing to wait for: plain images taking turns (rotation off, so
    its own cost is not in the baseline), so the GPU is never still reading the one written."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(texture_module, "_DRAWN_FRAMES", -1)
        return upload_ms(IMAGES)


@pytest.mark.gpu_timing
@pytest.mark.slow
@pytest.mark.gpu_heavy
@pytest.mark.parametrize("name", CADENCES)
def test_an_image_updated_while_drawn_costs_no_more_than_images_taking_turns(
    name, control, monkeypatch
):
    cadence = CADENCES[name]
    control_median, control_p95 = control
    with monkeypatch.context() as patch:
        patch.setattr(texture_module, "_DRAWN_FRAMES", -1)  # rotation off
        stalled_median, stalled_p95 = upload_ms(1, cadence)
    median, p95 = upload_ms(1, cadence)
    print(
        f"\n{name}, upload ms: without rotation median {stalled_median:.2f} p95 {stalled_p95:.2f}; "
        f"rotating median {median:.2f} p95 {p95:.2f}; "
        f"{IMAGES} images taking turns median {control_median:.2f} p95 {control_p95:.2f}"
    )
    if stalled_median < 10 * control_median:
        pytest.skip("the GPU is not behind enough here for an image written while drawn to stall")
    assert p95 <= max(P95_LIMIT_MS, 5 * control_p95)
    assert median <= max(MEDIAN_LIMIT_MS, 5 * control_median)


# --- The rotation ------------------------------------------------------------------


def solid(value, size=(4, 4)):
    """Opaque pixels of grey ``value``."""
    pixels = np.full((*size, 4), value, np.uint8)
    pixels[..., 3] = 255
    return pixels


def free_images(renderer):
    return sum(len(slots) for slots in renderer.textures._free.values())


def distinct_images(texture):
    return len({id(slot) for slot in [texture._slot, *texture._spares]})


def stream(frames, on, drawn=True, size=lambda frame: (4, 4)):
    """Uploads a texture on the frames in ``on`` and draws it every frame if ``drawn``.

    Returns:
        The app, and the number of images the texture held after each frame.
    """
    held = []

    def setup(app):
        app.texture = kiln.Texture()

    def draw(app):
        if _state.frame_num in on:
            app.texture.upload(solid(10 + _state.frame_num, size(_state.frame_num)))
        if drawn and app.texture is not None:
            app.texture.draw(0, 0)
        if app.texture is not None:
            held.append(1 + len(app.texture._spares))

    _, app = render_app(draw, setup=setup, frames=frames)
    return app, held


def test_a_texture_uploaded_once_keeps_one_image():
    app, held = stream(6, on={0})
    assert held == [1] * 6


def test_a_texture_uploaded_every_frame_takes_turns_between_distinct_images():
    app, held = stream(8, on=set(range(8)))
    assert held == [1, 2, 3, 3, 3, 3, 3, 3]
    assert distinct_images(app.texture) == IMAGES


@pytest.mark.parametrize("name", ["every 3rd frame", "24 fps"])
def test_a_video_cadence_rotates_while_it_is_drawn_every_frame(name):
    on = {f for f in range(60) if CADENCES[name](f)}
    app, held = stream(60, on=on)
    assert held[-1] == IMAGES
    assert distinct_images(app.texture) == IMAGES
    assert app.renderer.textures.created == IMAGES


def test_a_texture_that_is_never_drawn_keeps_one_image():
    app, held = stream(8, on=set(range(8)), drawn=False)
    assert held == [1] * 8


def test_two_uploads_in_one_frame_do_not_grow_past_the_rotation():
    held = []

    def draw(app):
        app.texture.upload(solid(1))
        app.texture.draw(0, 0)
        app.texture.upload(solid(2))
        held.append(1 + len(app.texture._spares))

    render_app(draw, setup=lambda app: setattr(app, "texture", kiln.Texture()), frames=6)
    assert max(held) == IMAGES


def test_a_texture_that_stops_streaming_gives_its_extra_images_back_when_idle():
    frames = 4 + _IDLE_FRAMES + 3
    app, held = stream(frames, on={0, 1, 2, 3})
    assert held[3 : 4 + _IDLE_FRAMES] == [IMAGES] * (1 + _IDLE_FRAMES)  # kept while it may resume
    assert held[-1] == 1
    assert free_images(app.renderer) == _SPARES
    assert app.texture._slot is not None


def test_release_gives_every_image_back_to_the_pool():
    def draw(app):
        app.texture.upload(solid(_state.frame_num))
        app.texture.draw(0, 0)
        if _state.frame_num == 4:
            app.texture.release()

    _, app = render_app(draw, setup=lambda app: setattr(app, "texture", kiln.Texture()), frames=5)
    assert app.texture._spares == [] and not app.texture.allocated
    assert free_images(app.renderer) == IMAGES


def test_a_streamed_texture_that_is_collected_gives_every_image_back():
    def draw(app):
        if _state.frame_num < 5:
            app.texture.upload(solid(_state.frame_num))
            app.texture.draw(0, 0)
        elif _state.frame_num == 5:
            app.texture = None
            gc.collect()
        elif _state.frame_num == 7:
            app.free = free_images(_state.renderer)

    _, app = render_app(draw, setup=lambda app: setattr(app, "texture", kiln.Texture()), frames=8)
    assert app.free == IMAGES


def test_a_size_change_to_another_size_class_returns_the_old_images_to_the_pool():
    app, held = stream(10, on=set(range(10)), size=lambda f: (4, 4) if f < 4 else (40, 40))
    assert distinct_images(app.texture) == IMAGES
    assert free_images(app.renderer) == IMAGES  # the three 4x4 images
    assert app.renderer.textures.created == 2 * IMAGES


def test_a_size_change_within_a_size_class_keeps_rotating():
    app, held = stream(10, on=set(range(10)), size=lambda f: (30, 30) if f % 2 else (31, 31))
    assert held[-1] == IMAGES
    assert distinct_images(app.texture) == IMAGES
    assert app.renderer.textures.created == IMAGES


def test_a_streamed_texture_does_not_allocate_beyond_its_images():
    app, _ = stream(30, on=set(range(30)))
    assert app.renderer.textures.created == IMAGES


def test_draws_made_before_an_upload_keep_the_old_pixels_while_streaming():
    frames, latest = [], []

    def draw(app):
        n = _state.frame_num
        app.texture.upload(solid(20 * n + 10))
        kiln.tint(255)
        app.texture.draw(0, 0, 16, 16)  # drawn with these pixels...
        app.texture.upload(solid(20 * n + 20))  # ...which this upload leaves alone
        app.texture.draw(16, 0, 16, 16)
        latest.append(int(app.texture.read()[0, 0, 0]))

    render_app(
        draw,
        setup=lambda app: setattr(app, "texture", kiln.Texture()),
        frames=8,
        size=(32, 16),
        on_frame=frames.append,
    )
    for n, frame in enumerate(frames):
        assert frame[8, 8, 0] == 20 * n + 10
        assert frame[8, 24, 0] == 20 * n + 20
        assert latest[n] == 20 * n + 20


def test_a_streamed_mipmapped_texture_regenerates_its_mipmaps_and_samples_the_latest_pixels():
    def setup(app):
        app.texture = kiln.Texture()
        app.texture.mipmaps = True

    def draw(app):
        n = _state.frame_num
        app.texture.upload(solid(20 * n + 10, (16, 16)))
        kiln.tint(255)
        app.texture.draw(0, 0, 4, 4)  # shrunk: samples a mip level

    pixels = render_app(
        draw,
        setup=setup,
        frames=6,
        size=(8, 8),
    )[0]
    assert abs(int(pixels[2, 2, 0]) - (20 * 5 + 10)) <= 1


def test_a_streamed_texture_is_sampled_by_mesh_draws_inside_with():
    def setup(app):
        app.texture = kiln.Texture()
        app.mesh = kiln.Mesh(
            vertices=[(0, 0), (8, 0), (8, 8), (0, 8)],
            tex_coords=[(0, 0), (1, 0), (1, 1), (0, 1)],
            indices=[0, 1, 2, 0, 2, 3],
        )

    def draw(app):
        app.texture.upload(solid(20 * _state.frame_num + 10))
        kiln.tint(255)
        with app.texture:
            app.mesh.draw()

    pixels = render_app(draw, setup=setup, frames=6, size=(8, 8))[0]
    assert int(pixels[4, 4, 0]) == 20 * 5 + 10


def test_a_texture_sampled_only_by_a_shader_uniform_rotates_and_shows_the_latest_pixels():
    sample = """
    uniform sampler2D photo;
    vec4 shade(Material m) {
        return texture(photo, m.uv) * m.color;
    }
    """
    held = []

    def setup(app):
        app.shader = kiln.Shader(sample)
        app.texture = kiln.Texture()
        app.texture.upload(solid(5))
        app.shader["photo"] = app.texture

    def draw(app):
        app.texture.upload(solid(10 * _state.frame_num + 10))
        with app.shader:
            kiln.rect(0, 0, 16, 16)
        held.append(1 + len(app.texture._spares))

    frames = []
    render_app(draw, setup=setup, frames=8, size=(16, 16), on_frame=frames.append)
    assert held == [1, 2, 3, 3, 3, 3, 3, 3]
    assert [int(frame[8, 8, 0]) for frame in frames] == [10 * n + 10 for n in range(8)]


def test_a_texture_kept_across_two_windows_streams_in_each():
    shared = kiln.Texture()
    infos = []

    def draw(app):
        shared.upload(solid(_state.frame_num + 1))
        shared.draw(0, 0)
        if _state.frame_num == 5:
            pool = _state.renderer.textures
            free = sum(len(slots) for slots in pool._free.values())
            infos.append(
                (1 + len(shared._spares), len(_state.renderer.streaming), pool.created, free)
            )

    for _ in range(2):  # the second window is a new renderer: the old images went with it
        render_app(draw, frames=8)
    assert infos == [(IMAGES, 1, IMAGES, 0)] * 2
    assert distinct_images(shared) == IMAGES


def test_releasing_a_streamed_texture_takes_it_out_of_the_sweep():
    def draw(app):
        app.texture.upload(solid(_state.frame_num))
        app.texture.draw(0, 0)

    _, app = render_app(draw, setup=lambda app: setattr(app, "texture", kiln.Texture()), frames=4)
    old = app.renderer
    assert len(old.streaming) == 1
    app.texture.release()  # the window is closed: its renderer is not the current one
    assert len(old.streaming) == 0


def test_a_motion_texture_drawn_every_frame_rotates_as_its_pictures_arrive():
    from test_motion import FakeCamera, sweep

    motion = kiln.Motion(FakeCamera(sweep))
    held = []

    def draw(app):
        motion.texture.draw(0, 0)
        held.append(1 + len(motion._texture._spares))

    from kiln.testing import pinned_clock

    with pinned_clock(60):
        render_app(draw, frames=20, size=(64, 64))
    assert held[-1] == IMAGES
