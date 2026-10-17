"""kiln.Webcam offline: a fake camera stands in for the device, so none is ever opened.

The tests marked ``camera`` open a real one; they are skipped unless asked for
(``uv run pytest -m camera``).
"""

import queue
import threading
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import kiln
from kiln import _state
from kiln import video as video_module
from kiln.testing import render_frames

pytest.importorskip("av")

SIZE = (32, 24)


def numbered(n: int) -> np.ndarray:
    """A frame filled with the value n (n below 256), opaque."""
    rgba = np.full((SIZE[1], SIZE[0], 4), n, np.uint8)
    rgba[..., 3] = 255
    return rgba


class FakeCamera:
    """A camera whose frames the test pushes; ``read`` gives None when none is waiting."""

    def __init__(self, name="Fake Camera", hang: threading.Event | None = None):
        self.name = name
        self.frames: queue.SimpleQueue = queue.SimpleQueue()
        self.closed = threading.Event()
        self.hang = hang
        self.opened_with = None

    def open(self, device, size, fps):
        self.opened_with = (device, size, fps)
        if self.hang is not None:
            self.hang.wait()  # as the FaceTime camera does with its lid closed
        return self

    def push(self, *numbers):
        for n in numbers:
            self.frames.put(numbered(n))

    def read(self):
        try:
            return self.frames.get_nowait()
        except queue.Empty:
            return None

    def close(self):
        self.closed.set()


@pytest.fixture
def fake(monkeypatch):
    camera = FakeCamera()
    monkeypatch.setattr(video_module, "_open_camera", camera.open)
    return camera


@pytest.fixture
def frame(monkeypatch):
    """Moves Kiln's clock frame by hand: ``frame(n)``."""
    return lambda n: monkeypatch.setattr(_state, "frame_num", n)


def wait_until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.002)


def caught_up(camera: kiln.Webcam, fake: FakeCamera, count: int):
    """Waits until the worker has read every pushed frame and holds frame ``count``."""
    wait_until(lambda: (slot := camera._capture.slot) is not None and slot[0] == count)
    assert fake.frames.empty()


def shown(camera: kiln.Webcam) -> int | None:
    pixels = camera.pixels
    return int(pixels[0, 0, 0]) if pixels.size else None


def test_only_the_newest_frame_shows_and_new_frame_is_true_once(fake, frame):
    frame(0)
    camera = kiln.Webcam("fake", size=SIZE, fps=30)
    try:
        assert fake.opened_with == ("fake", SIZE, 30.0)
        assert shown(camera) is None and not camera.new_frame  # nothing yet: no waiting
        assert camera.pixels.shape == (0, 0, 4)
        assert (camera.width, camera.height) == SIZE  # the size asked for, until a frame
        wait_until(lambda: camera.device == "Fake Camera")

        frame(1)
        fake.push(1, 2, 3)
        caught_up(camera, fake, 3)
        assert shown(camera) == 3  # 1 and 2 were never shown
        assert camera.new_frame and camera.new_frame  # all through the frame

        frame(2)
        assert shown(camera) == 3 and not camera.new_frame  # the same picture again

        frame(3)
        fake.push(4)
        caught_up(camera, fake, 4)
        assert shown(camera) == 4 and camera.new_frame
        fake.push(5)
        caught_up(camera, fake, 5)
        assert shown(camera) == 4  # one picture per clock frame: 5 waits for the next

        frame(4)
        assert shown(camera) == 5 and camera.new_frame
        assert "Fake Camera" in repr(camera)
    finally:
        camera.release()
    assert fake.closed.is_set()


def test_the_open_never_blocks_and_a_hung_one_times_out(monkeypatch, frame):
    release = threading.Event()
    fake = FakeCamera(hang=release)
    monkeypatch.setattr(video_module, "_open_camera", fake.open)
    monkeypatch.setattr(video_module, "_OPEN_TIMEOUT", 0.2)
    baseline = threading.active_count()
    frame(0)
    started = time.monotonic()
    camera = kiln.Webcam("FaceTime HD Camera")
    try:
        assert camera.pixels.shape == (0, 0, 4)
        assert time.monotonic() - started < 0.15  # the sketch went on
        assert camera.device is None
        time.sleep(0.3)
        with pytest.raises(TimeoutError, match="'FaceTime HD Camera' didn't open within 0.2 s"):
            camera.pixels  # noqa: B018
        with pytest.raises(TimeoutError):  # and at every read after
            camera.draw(0, 0)
    finally:
        release.set()  # the stuck open returns: the worker closes the camera and ends
    wait_until(lambda: threading.active_count() == baseline)
    assert fake.closed.is_set()


def test_an_open_that_fails_raises_at_the_next_read(monkeypatch, frame):
    def broken(device, size, fps):
        raise OSError("Input/output error")

    monkeypatch.setattr(video_module, "_open_camera", broken)
    frame(0)
    camera = kiln.Webcam("EMEET")
    wait_until(lambda: camera._capture is None or camera._capture.error is not None)
    with pytest.raises(RuntimeError, match="couldn't open camera 'EMEET': Input/output error"):
        camera.pixels  # noqa: B018


def test_black_frames_warn_where_to_allow_the_camera(fake, frame, monkeypatch):
    monkeypatch.setattr(video_module, "_BLACK_FRAMES", 5)
    frame(0)
    camera = kiln.Webcam()
    try:
        fake.push(0, 0, 0, 0, 0)
        caught_up(camera, fake, 5)
        frame(1)
        with pytest.warns(RuntimeWarning, match="Privacy & Security > Camera"):
            camera.pixels  # noqa: B018
        frame(2)
        fake.push(9)
        caught_up(camera, fake, 6)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # it warns once only
            camera.pixels  # noqa: B018
    finally:
        camera.release()


def test_a_camera_that_shows_a_picture_does_not_warn(fake, frame, monkeypatch):
    monkeypatch.setattr(video_module, "_BLACK_FRAMES", 3)
    frame(0)
    camera = kiln.Webcam()
    try:
        fake.push(0, 0, 40)
        caught_up(camera, fake, 3)
        frame(1)
        assert shown(camera) == 40
        assert not camera._capture.black
    finally:
        camera.release()


def test_the_worker_stops_at_the_end_of_a_run_and_a_read_starts_it_again(fake, frame):
    baseline = threading.active_count()
    frame(0)
    camera = kiln.Webcam()
    assert threading.active_count() == baseline + 1
    video_module._end_of_run()
    assert threading.active_count() == baseline
    assert fake.closed.is_set() and camera._capture is None
    frame(1)
    camera.pixels  # noqa: B018 (opens it again)
    assert threading.active_count() == baseline + 1
    camera.release()
    assert threading.active_count() == baseline


def test_cameras_are_found_by_name_part_of_one_or_index():
    names = ["EMEET PIXY", "OBS Virtual Camera", "FaceTime HD Camera", "Capture screen 0"]
    find = video_module._find_camera
    assert find(None, names) == "EMEET PIXY"
    assert find("FaceTime HD Camera", names) == "FaceTime HD Camera"
    assert find("facetime", names) == "FaceTime HD Camera"
    assert find("camera", names) == "OBS Virtual Camera"  # the first that matches
    assert find("capture screen 0", names) == "Capture screen 0"
    assert find(2, names) == "FaceTime HD Camera"
    with pytest.raises(ValueError, match=r"no camera matching 'Nope'; cameras: \['EMEET"):
        find("Nope", names)
    with pytest.raises(ValueError, match="no camera 4; there are 4"):
        find(4, names)
    with pytest.raises(RuntimeError, match="no camera found"):
        find(None, [])


class FakeContainer:
    """What ``av.open`` gives for avfoundation: demux raises EAGAIN until a frame is due."""

    def __init__(self, ready: int):
        self.ready = ready  # EAGAINs before each frame
        self.eagains = 0
        self.closed = False
        self.streams = SimpleNamespace(video=["stream"])

    def demux(self, stream):
        if self.eagains < self.ready:
            self.eagains += 1
            raise BlockingIOError(35, "Resource temporarily unavailable")
        self.eagains = 0
        frame = SimpleNamespace(to_ndarray=lambda format: numbered(7))
        yield SimpleNamespace(decode=lambda: [frame])

    def close(self):
        self.closed = True


def test_the_device_opens_by_its_full_name_and_reads_through_eagain(monkeypatch, frame):
    import av

    opened = []
    container = FakeContainer(ready=3)

    def fake_open(file, format=None, options=None):
        opened.append((file, format, options))
        return container

    names = ["EMEET PIXY", "FaceTime HD Camera"]
    monkeypatch.setattr(video_module, "_camera_names", lambda: names)
    monkeypatch.setattr(av, "open", fake_open)
    assert kiln.Webcam.list_devices() == names
    frame(0)
    camera = kiln.Webcam("facetime", size=(640, 480), fps=15)
    try:
        wait_until(lambda: camera._capture.slot is not None)
        frame(1)
        assert shown(camera) == 7
        assert camera.device == "FaceTime HD Camera"
        assert opened == [
            (
                "FaceTime HD Camera",
                "avfoundation",
                {"video_size": "640x480", "framerate": "15", "pixel_format": "nv12"},
            )
        ]
    finally:
        camera.release()
    assert container.closed


@pytest.mark.gpu
def test_draw_shows_the_newest_frame_and_threads_end_with_the_app(fake):
    baseline = threading.active_count()
    seen = []

    class Sketch(kiln.App):
        def setup(self):
            self.camera = kiln.Webcam("fake", size=SIZE)

        def update(self):
            n = kiln.clock.frame
            if n in (1, 3):
                fake.push(10 * n, 10 * n + 1, 10 * n + 2)
                caught_up(self.camera, fake, 3 if n == 1 else 6)

        def draw(self):
            kiln.background(0)
            self.camera.draw(0, 0)
            seen.append((shown(self.camera), self.camera.new_frame))

    screens = []
    render_frames(Sketch(), frames=5, size=SIZE, on_frame=screens.append)
    assert seen == [(None, False), (12, True), (12, False), (32, True), (32, False)]
    assert [int(s[0, 0, 0]) for s in screens] == [0, 12, 12, 32, 32]
    assert threading.active_count() == baseline  # the run's end stopped the worker
    assert fake.closed.is_set()
