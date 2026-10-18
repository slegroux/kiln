"""kiln.Motion offline: a fake camera with a moving blob stands in for the device.

Window tests are marked ``gpu``; the rest need neither a window nor a camera.
"""

import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

import kiln
from kiln import _state
from kiln import video as video_module
from kiln.testing import pinned_clock, render_frames

gpu = pytest.mark.gpu

CAM = (640, 360)  # the fake camera's picture


class FakePictures:
    """A source that sees a bright blob on a grey wall: what ``Webcam`` and ``Video`` offer.

    ``path(t)`` gives the blob's centre in the picture as fractions of its size at time t,
    or None for no blob. ``lamp(t)`` adds to the whole picture's brightness. ``until`` is
    the time the pictures stop coming. A picture arrives every other clock frame (30 a
    second at 60 fps), with a little sensor noise, as a real camera has.
    """

    def __init__(
        self, path=lambda t: None, lamp=lambda t: 0, size=CAM, until=float("inf"), radius=28 / 360
    ):
        self.path, self.lamp, self.size, self.until = path, lamp, size, until
        self.radius = radius  # of the blob, as a fraction of the picture's height
        self.rng = np.random.default_rng(3)
        w, h = size
        self.yy, self.xx = np.mgrid[0:h, 0:w]
        # What a Webcam keeps, so its own pixels, new_frame, texture, draw, width, device,
        # blind and release run on the stand-in too; only _sync is the stand-in's.
        video_module._Frames.__init__(self)
        self._device, self._size = None, size
        self._capture = SimpleNamespace(
            name="Fake Camera", black=False, thread=None, stop=lambda wait=True: None
        )
        self.frame = -1
        self.pictures = self.dark = 0

    def _picture(self, t):
        w, h = self.size
        grey = np.full((h, w), 90.0) + self.lamp(t)
        at = self.path(t)
        if at is not None:
            x, y = at[0] * w, at[1] * h
            grey[(self.xx - x) ** 2 + (self.yy - y) ** 2 < (h * self.radius) ** 2] = 220.0
        grey += self.rng.integers(-2, 3, grey.shape)
        rgba = np.repeat(np.clip(grey, 0, 255).astype(np.uint8)[..., None], 4, axis=2)
        rgba[..., 3] = 255
        rgba.flags.writeable = False
        return rgba

    def _sync(self):
        n = _state.frame_num
        if n != self.frame and n % 2 == 0 and n / 60 < self.until:
            rgba = self._picture(n / 60)
            self._show(rgba)
            self.pictures += 1
            if self.pictures <= video_module._BLACK_FRAMES:  # Webcam's own black-frame check
                self.dark += int(rgba[..., :3].max()) <= video_module._BLACK
                self._capture.black = self.pictures == self.dark == video_module._BLACK_FRAMES
        self.frame = n


class FakeCamera(FakePictures, kiln.Webcam):
    """A stand-in for ``kiln.Webcam``: it never opens a device."""

    def __init__(self, *args, **kwargs):  # not Webcam's: nothing is opened
        FakePictures.__init__(self, *args, **kwargs)


class FakeVideo(FakePictures, kiln.Video):
    """A stand-in for ``kiln.Video``: it never opens a file."""

    def __init__(self, *args, **kwargs):
        FakePictures.__init__(self, *args, **kwargs)


def sweep(t):  # across the picture, left to right, in one second, three quarters of the way down
    return (0.15 + 0.7 * min(t, 1.0), 0.75)


@pytest.fixture
def tick(monkeypatch):
    """Moves Kiln's clock by hand: ``tick(n)`` is clock frame n, at n / 60 seconds."""
    clock = SimpleNamespace(time=0.0)
    monkeypatch.setattr(kiln.utils, "clock", clock)

    def at(n):
        monkeypatch.setattr(_state, "frame_num", n)
        clock.time = n / 60

    return at


def play(motion, tick, frames, each=None):
    """Runs the clock for ``frames`` frames, reading the mask in each; returns the last."""
    for n in range(frames):
        tick(n)
        mask = motion.mask
        if each:
            each(n, mask)
    return mask


def test_motion_a_still_scene_makes_no_mask(tick):
    motion = kiln.Motion(FakeCamera(lambda t: (0.5, 0.5)))
    assert play(motion, tick, 90).max() == 0.0  # sensor noise is below the threshold


def test_motion_a_moving_blob_leaves_a_mask_along_its_path_and_nowhere_else(tick):
    motion = kiln.Motion(FakeCamera(sweep))
    seen = []
    play(motion, tick, 61, lambda n, mask: seen.append(mask))
    w, h = motion.size
    path = np.max(seen, axis=0)  # everywhere the mask ever was
    assert path.dtype == np.float32 and path.shape == (h, w)
    assert path.max() > 0.9  # a person-sized blob is a mask of 1
    rows = slice(int(0.75 * h) - 12, int(0.75 * h) + 12)
    assert path[rows].sum() > 0.95 * path.sum()  # all of it along the path...
    assert path[: h // 2].max() == 0.0  # ...and the top half never moved


def test_motion_the_picture_is_mirrored_like_a_selfie_unless_asked_not_to(tick):
    def centre(mirror):
        motion = kiln.Motion(FakeCamera(sweep), mirror=mirror)
        mask = play(motion, tick, 30)  # the blob is in the left half of the camera's picture
        return (mask.sum(axis=0) * np.arange(mask.shape[1])).sum() / mask.sum() / mask.shape[1]

    assert centre(True) > 0.5 > centre(False)


def test_motion_a_still_blob_leaves_no_mask_after_half_a_second(tick):
    motion = kiln.Motion(FakeCamera(sweep))  # moves for a second (60 frames), then stands still
    masks = []
    play(motion, tick, 150, lambda n, mask: masks.append(mask.max()))
    assert max(masks[40:60]) > 0.5
    assert max(masks[60 + 30 :]) == 0.0


def test_motion_smoothing_sets_how_long_a_movement_lasts(tick):
    def last_seen(smoothing):
        motion = kiln.Motion(FakeCamera(sweep), smoothing=smoothing)
        masks = []
        play(motion, tick, 150, lambda n, mask: masks.append(mask.max()))
        return max(n for n, m in enumerate(masks) if m > 0)

    assert last_seen(0.4) > last_seen(0.1)


def test_motion_a_brightness_jump_is_ignored(tick):
    motion = kiln.Motion(FakeCamera(lamp=lambda t: 70.0 if t >= 0.5 else 0.0))
    assert play(motion, tick, 90).max() == 0.0


def test_motion_stops_when_the_source_stops_sending_pictures(tick):
    motion = kiln.Motion(FakeCamera(sweep, until=0.5))  # the camera freezes at half a second
    masks = []
    play(motion, tick, 120, lambda n, mask: masks.append(mask.max()))
    assert max(masks[15:30]) > 0  # moving until it froze
    assert max(masks[30 + 31 :]) == 0.0  # the last movement does not stay on forever


def test_motion_crops_the_picture_to_the_masks_shape(tick):
    # A 4:3 camera: for a 16:10 mask the top and bottom tenth of the picture is cropped away.
    def flicker(y):  # a small blob jumping about at height y, as a fraction of the picture
        return lambda t: (0.5 + 0.1 * (int(t * 30) % 2), y)

    top = kiln.Motion(FakeCamera(flicker(0.04), size=(640, 480), radius=0.02))
    assert play(top, tick, 60).max() == 0.0  # it moves in the cropped-away band
    middle = kiln.Motion(FakeCamera(flicker(0.5), size=(640, 480), radius=0.02))
    assert play(middle, tick, 60).max() > 0.2


def test_motion_a_size_sets_the_masks_shape(tick):
    motion = kiln.Motion(FakeCamera(sweep), size=(32, 18))
    mask = play(motion, tick, 20)
    assert mask.shape == (18, 32)
    with pytest.raises(ValueError, match="size"):
        kiln.Motion(FakeCamera(), size=(1, 5))
    with pytest.raises(ValueError, match="smoothing"):
        kiln.Motion(FakeCamera(), smoothing=0)


def test_motion_reads_a_video_as_well_as_a_webcam(tick):
    motion = kiln.Motion(FakeVideo(sweep))
    assert play(motion, tick, 40).max() > 0.5


def test_motion_the_mask_is_read_only_and_new_frame_says_when_it_changed(tick):
    motion = kiln.Motion(FakeCamera(sweep))
    news = []
    play(motion, tick, 10, lambda n, mask: news.append(motion.new_frame))
    assert news == [n % 2 == 0 for n in range(10)]
    with pytest.raises(ValueError):
        motion.mask[0, 0] = 1.0


def test_motion_a_source_that_fails_raises_its_error_each_time(tick):
    class Failing(FakeCamera):
        def _sync(self):
            raise RuntimeError("camera stopped sending frames")

    motion = kiln.Motion(Failing())
    tick(0)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="stopped sending"):
            _ = motion.mask


def test_motion_after_a_gap_in_reads_the_first_mask_is_not_the_whole_gaps_change(tick):
    reads = []
    motion = kiln.Motion(
        FakeCamera(lambda t: (0.3 + 0.02 * t, 0.5))
    )  # drifts 2% of the width a second
    for n in range(240):
        tick(n)
        if n < 60 or n >= 180:  # nobody reads the mask for two seconds
            reads.append(motion.mask.max())
    assert max(reads[:60]) < 0.2
    assert reads[60] < 0.2  # not 1.0: the picture before the gap is not diffed with this one
    assert max(reads) < 0.2


def test_motion_two_readers_of_one_source_do_not_cost_it_pictures(tick):
    alone = kiln.Motion(FakeCamera(sweep))
    shared_camera = FakeCamera(sweep)
    shared = kiln.Motion(shared_camera)
    for n in range(90):
        tick(n)
        _ = shared_camera.pixels  # another reader (a draw) takes the picture first
        assert np.array_equal(shared.mask, alone.mask), n


def test_motion_size_and_mirror_are_read_only_and_smoothing_is_checked(tick):
    motion = kiln.Motion(FakeCamera(sweep))
    for name, value in (("size", (64, 40)), ("mirror", False)):
        with pytest.raises(AttributeError):
            setattr(motion, name, value)
    for bad in (0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="smoothing"):
            motion.smoothing = bad
    assert motion.smoothing == 0.1
    motion.smoothing = 0.3
    assert motion.smoothing == 0.3


def test_the_stand_in_camera_is_a_whole_webcam(tick):
    camera = FakeCamera(sweep)
    tick(0)
    assert camera.new_frame and camera.pixels.shape == (360, 640, 4)
    assert (camera.width, camera.height, camera.device) == (640, 360, "Fake Camera")
    assert "Fake Camera" in repr(camera) and not camera.blind
    camera.release()


@pytest.mark.perf
def test_motion_a_1280_by_720_frame_takes_under_a_millisecond(tick):
    pictures = [
        np.random.default_rng(i).integers(0, 255, (720, 1280, 4), dtype=np.uint8) for i in (1, 2)
    ]

    class Noise(FakeCamera):
        @property
        def pixels(self):
            return pictures[_state.frame_num % 2]

    motion = kiln.Motion(Noise())
    took = []
    for n in range(300):
        tick(n)
        start = time.perf_counter()
        _ = motion.mask
        took.append((time.perf_counter() - start) * 1000)
    median = float(np.median(took[10:]))
    print(f"motion mask from a 1280 x 720 frame: median {median:.3f} ms")
    assert median < 1.0


def test_import_kiln_and_motion_without_the_video_extra():
    code = "import sys; sys.modules['av'] = None\nimport kiln\nassert kiln.Motion and kiln.Webcam\n"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0


@gpu
def test_motion_kept_across_two_runs_uploads_its_texture_again(tick):
    camera = FakeCamera(sweep, until=0.1)
    motion = kiln.Motion(camera)

    class Reader(kiln.App):
        def draw(self):
            self.texture = motion.texture
            self.red = self.texture.read()[..., 0]

    first = Reader()
    with pinned_clock(60):
        render_frames(first, frames=8, size=(64, 64))
    camera.until = -1.0  # in the second run no new picture comes
    second = Reader()
    with pinned_clock(60):
        render_frames(
            second, frames=3, size=(64, 64)
        )  # the first read must not use a closed window
    assert second.red.shape == (90, 144)


@gpu
def test_motion_texture_holds_the_mask_in_its_red_channel():
    class Reader(kiln.App):
        def setup(self):
            self.motion = kiln.Motion(FakeCamera(sweep))
            self.pairs = []

        def draw(self):
            mask = self.motion.mask
            self.pairs.append((mask, self.motion.texture.read()[..., 0]))

    app = Reader()
    with pinned_clock(60):
        render_frames(app, frames=40, size=(64, 64))
    for mask, red in app.pairs:
        assert np.array_equal(mask, red)
    assert app.pairs[-1][0].max() > 0.5
