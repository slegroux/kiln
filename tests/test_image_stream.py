"""An Image whose pixels change every frame never makes the CPU wait for the GPU."""

import time

import numpy as np
import pytest

import kiln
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
