"""An Image whose pixels change every frame never makes the CPU wait for the GPU."""

import time

import numpy as np
import pytest
from _sketch import render_app

import kiln
from kiln import _state
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

FRAMES = 150
WARMUP = 30  # frames left out of the timings: pipelines build, the GPU gets ahead
LOAD = 100  # full-window draws of the image per frame: enough for the GPU to run behind
WINDOW = (1000, 800)
# An update this long (p95, ms) is a stall; a bound relative to the control keeps a busy machine
# from failing the test.
P95_LIMIT_MS = 2.0
MEDIAN_LIMIT_MS = 0.5


class Stream(kiln.App):
    """Updates a 300x100 image every frame under a heavy draw and times each update.

    Args:
        images: How many images take turns; 1 updates the same image every frame.
    """

    def __init__(self, images: int) -> None:
        self.images = images
        self.times = []  # milliseconds the pixels assignment of each frame took

    def setup(self):
        self.pool = [kiln.Image() for _ in range(self.images)]
        self.pixels = np.random.default_rng(0).integers(0, 255, (100, 300, 4), dtype=np.uint8)
        for image in self.pool:
            image.pixels = self.pixels

    def draw(self):
        kiln.background(0)
        image = self.pool[kiln.clock.frame % self.images]
        self.pixels[:, :, 0] = kiln.clock.frame * 7 % 256
        start = time.perf_counter()
        image.pixels = self.pixels
        self.times.append((time.perf_counter() - start) * 1e3)
        kiln.tint(255, 255, 255, 40)
        for _ in range(LOAD):
            image.draw(0, 0, WINDOW[0], WINDOW[1])


def upload_ms(images: int) -> tuple[float, float]:
    """Returns the median and p95 of the update time of ``Stream(images)``, in ms."""
    app = Stream(images)
    render_frames(app, frames=FRAMES, size=WINDOW)
    times = np.array(app.times[WARMUP:])
    return float(np.median(times)), float(np.percentile(times, 95))


@pytest.mark.slow
def test_an_image_updated_every_frame_costs_no_more_than_two_images_taking_turns():
    # Three Images taking turns is the control: the GPU is never still reading the one written.
    control_median, control_p95 = upload_ms(3)
    median, p95 = upload_ms(1)
    print(
        f"\nupload ms: one image median {median:.2f} p95 {p95:.2f}; "
        f"three images median {control_median:.2f} p95 {control_p95:.2f}"
    )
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


def uploads(frames, on):
    """Uploads a texture on the frames in ``on``; returns the app and its image count per frame."""
    held = []

    def setup(app):
        app.texture = kiln.Texture()

    def draw(app):
        if _state.frame_num in on:
            app.texture.upload(solid(10 + _state.frame_num))
        held.append(1 + len(app.texture._spares))

    _, app = render_app(draw, setup=setup, frames=frames)
    return app, held


def test_a_texture_uploaded_once_keeps_one_image():
    app, held = uploads(6, on={0})
    assert held == [1] * 6


def test_a_texture_uploaded_every_frame_takes_turns_between_three_images():
    app, held = uploads(8, on=set(range(8)))
    assert held == [1, 2, 3, 3, 3, 3, 3, 3]


def test_an_upload_skipping_one_frame_still_streams():
    app, held = uploads(8, on={0, 2, 4, 6})
    assert held[-1] == 3


def test_two_uploads_in_one_frame_do_not_rotate():
    held = []

    def draw(app):
        app.texture.upload(solid(1))
        app.texture.upload(solid(2))
        held.append(1 + len(app.texture._spares))

    render_app(draw, setup=lambda app: setattr(app, "texture", kiln.Texture()), frames=4)
    assert held == [1, 2, 3, 3]


def test_a_texture_that_stops_streaming_gives_its_extra_images_back():
    app, held = uploads(10, on={0, 1, 2, 3, 9})
    assert held[4:9] == [3] * 5  # kept while idle, until the next upload
    assert held[9] == 1
    assert free_images(app.renderer) == 2


def test_release_gives_every_image_back_to_the_pool():
    def draw(app):
        app.texture.upload(solid(_state.frame_num))
        if _state.frame_num == 4:
            app.texture.release()

    _, app = render_app(draw, setup=lambda app: setattr(app, "texture", kiln.Texture()), frames=5)
    assert app.texture._spares == [] and not app.texture.allocated
    assert free_images(app.renderer) == 3


def test_a_resize_or_format_change_keeps_the_images_in_the_pool_not_leaked():
    def draw(app):
        size = (4, 4) if _state.frame_num < 4 else (40, 40)
        app.texture.upload(solid(_state.frame_num, size))

    _, app = render_app(draw, setup=lambda app: setattr(app, "texture", kiln.Texture()), frames=10)
    # 4x4 and 40x40 are different size classes: three images each at most, the first three free.
    assert app.renderer.textures.created <= 6
    assert 1 + len(app.texture._spares) == 3


def test_a_streamed_texture_does_not_allocate_beyond_its_three_images():
    app, _ = uploads(30, on=set(range(30)))
    assert app.renderer.textures.created == 3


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
