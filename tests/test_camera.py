"""kiln.Webcam offline: a fake camera stands in for the device, so none is ever opened.

The tests marked ``camera`` open a real one; they are skipped unless asked for
(``uv run pytest -m camera``).
"""

import gc
import queue
import threading
import time
import warnings
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import LIVE_CAMERA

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
            frame = self.frames.get_nowait()
        except queue.Empty:
            return None
        if isinstance(frame, BaseException):
            raise frame
        return frame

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
        assert not camera.blind  # no frame yet
        fake.push(0, 0, 0, 0, 0)
        caught_up(camera, fake, 5)
        frame(1)
        with pytest.warns(RuntimeWarning, match="privacy shutter.*Privacy & Security > Camera"):
            assert camera.blind  # the same check as the warning: only black so far
        frame(2)
        fake.push(9)
        caught_up(camera, fake, 6)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # it warns once only
            assert camera.blind  # and it stays so for this run of the camera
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
        assert not camera.blind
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


def test_pixels_are_read_only(fake, frame):
    frame(0)
    camera = kiln.Webcam()
    try:
        fake.push(1)
        caught_up(camera, fake, 1)
        frame(1)
        assert not camera.pixels.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            camera.pixels[0, 0] = 0
    finally:
        camera.release()


def test_new_frame_is_not_carried_into_the_next_run(fake, frame):
    frame(5)
    camera = kiln.Webcam()
    try:
        fake.push(1)
        caught_up(camera, fake, 1)
        frame(6)
        assert shown(camera) == 1 and camera.new_frame
        video_module._end_of_run()
        _state.start_frame_loop()  # a new App: frame numbers start again
        frame(6)
        assert shown(camera) == 1 and not camera.new_frame  # no picture yet in this run
    finally:
        camera.release()


def test_restarts_leave_no_worker_behind(fake, frame):
    frame(0)
    camera = kiln.Webcam()
    captures = []
    for n in range(10):
        frame(n)
        camera.pixels  # noqa: B018 (opens it again)
        captures.append(weakref.ref(camera._capture))
        camera.release()
    gc.collect()
    assert all(ref() is None for ref in captures)


def test_a_camera_that_opens_but_sends_nothing_times_out(fake, frame, monkeypatch):
    monkeypatch.setattr(video_module, "_OPEN_TIMEOUT", 0.2)
    frame(0)
    camera = kiln.Webcam()
    try:
        wait_until(lambda: camera.device == "Fake Camera")
        assert camera.pixels.shape == (0, 0, 4)
        time.sleep(0.3)
        with pytest.raises(TimeoutError, match="'Fake Camera' opened but sent no frame"):
            camera.pixels  # noqa: B018
    finally:
        camera.release()


def test_a_camera_that_fails_mid_stream_says_so(fake, frame):
    frame(0)
    camera = kiln.Webcam()
    try:
        fake.push(1)
        fake.frames.put(OSError(5, "Input/output error"))
        wait_until(lambda: camera._capture.error is not None)
        with pytest.raises(RuntimeError, match="'Fake Camera' stopped sending frames"):
            camera.pixels  # noqa: B018
    finally:
        camera.release()


def test_a_failed_camera_opens_again_after_release(monkeypatch, frame):
    def broken(device, size, fps):
        raise OSError("Input/output error")

    monkeypatch.setattr(video_module, "_open_camera", broken)
    frame(0)
    camera = kiln.Webcam()
    wait_until(lambda: camera._capture is None or camera._capture.error is not None)
    with pytest.raises(RuntimeError, match="couldn't open"):
        camera.pixels  # noqa: B018
    camera.release()
    fake = FakeCamera()
    monkeypatch.setattr(video_module, "_open_camera", fake.open)
    try:
        frame(1)
        assert camera.pixels.shape == (0, 0, 4)  # opening again, no error
        fake.push(4)
        caught_up(camera, fake, 1)
        frame(2)
        assert shown(camera) == 4
    finally:
        camera.release()


def log_lines(*lines):
    """Logs ``lines`` through FFmpeg's log, as an FFmpeg input does: (level, text) pairs."""
    import av

    for level, text in lines:
        av.logging.log(level, "AVFoundation indev", text + "\n")


def test_the_device_list_leaves_out_screens_and_microphones(monkeypatch):
    import av

    monkeypatch.delenv("KILN_CAMERA", raising=False)  # conftest's "none" would list nothing

    opened = []

    def listing(file, format=None, options=None):
        opened.append((file, format, options))
        info = av.logging.INFO
        log_lines(
            (info, "AVFoundation video devices:"),
            (info, "[0] EMEET PIXY"),
            (info, "[1] Sylvain\u2019s iPhone Camera"),
            (info, "[2] Capture screen 0"),
            (info, "AVFoundation audio devices:"),
            (info, "[0] MacBook Pro Microphone"),
        )
        raise OSError(5, "Input/output error")  # the listing always ends this way

    monkeypatch.setattr(av, "open", listing)
    before = av.logging.get_level()
    assert kiln.Webcam.list_devices() == ["EMEET PIXY", "Sylvain\u2019s iPhone Camera"]
    assert opened == [("", "avfoundation", {"list_devices": "true"})]
    assert av.logging.get_level() == before  # put back


def test_a_hung_camera_open_does_not_block_the_device_list(monkeypatch):
    import av

    monkeypatch.delenv("KILN_CAMERA", raising=False)  # conftest's "none" would list nothing
    release = threading.Event()
    inside = threading.Event()

    def open_(file, format=None, options=None):
        if options and options.get("list_devices"):
            raise OSError(5, "Input/output error")
        inside.set()
        release.wait(10)  # the camera with the lid closed
        raise OSError(5, "gave up")

    monkeypatch.setattr(video_module, "_find_camera", lambda device, names: "EMEET PIXY")
    monkeypatch.setattr(av, "open", open_)
    before = av.logging.get_level()
    outcome = []

    def opening():
        try:
            video_module._open_camera(None, (640, 480), 30)
        except BaseException as error:
            outcome.append(error)

    opener = threading.Thread(target=opening, daemon=True)
    opener.start()
    try:
        assert inside.wait(5)
        listed = threading.Thread(target=kiln.Webcam.list_devices, daemon=True)
        listed.start()
        listed.join(2)
        assert not listed.is_alive(), "list_devices() waits for the hung open"
    finally:
        release.set()
        opener.join(5)
    assert [type(error) for error in outcome] == [OSError]
    assert av.logging.get_level() == before


def test_listings_at_the_same_time_each_get_every_camera(monkeypatch):
    """PyAV drops a log line the same as the one before it, from any thread: listings
    must not overlap, or each loses cameras to the other."""
    import av

    monkeypatch.delenv("KILN_CAMERA", raising=False)  # conftest's "none" would list nothing
    lines = [
        (av.logging.INFO, "AVFoundation video devices:"),
        (av.logging.INFO, "[0] FaceTime HD Camera"),
        (av.logging.INFO, "[1] EMEET PIXY"),
        (av.logging.INFO, "AVFoundation audio devices:"),
        (av.logging.INFO, "[0] MacBook Pro Microphone"),
    ]

    def listing(file, format=None, options=None):
        for level, text in lines:
            log_lines((level, text))
            time.sleep(0.0005)  # FFmpeg lets go of the GIL between lines
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(av, "open", listing)
    for _ in range(20):
        found = [None, None]

        def list_(i, found=found):
            found[i] = video_module._camera_names()

        threads = [threading.Thread(target=list_, args=(i,)) for i in (0, 1)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert found == [["FaceTime HD Camera", "EMEET PIXY"]] * 2


def test_an_unsupported_mode_error_says_what_the_camera_supports(monkeypatch):
    import av

    def refused(file, format=None, options=None):
        error = av.logging.ERROR
        log_lines(
            (error, "Selected framerate (240.000000) is not supported by the device."),
            (error, "Supported modes:"),
            (error, "  1280x720@[30.000000 30.000000]fps"),
        )
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(video_module, "_camera_names", lambda: ["EMEET PIXY"])
    monkeypatch.setattr(av, "open", refused)
    with pytest.raises(RuntimeError) as raised:
        video_module._open_camera(None, (1280, 720), 240)
    message = str(raised.value)
    assert "couldn't open camera 'EMEET PIXY'" in message
    assert "Supported modes:" in message and "1280x720@[30.000000 30.000000]fps" in message


def test_the_app_end_stops_all_workers_at_once(monkeypatch, frame):
    """Workers that can't stop (stuck opening) cost one wait in all, not one each."""
    release = threading.Event()
    monkeypatch.setattr(video_module, "_open_camera", FakeCamera(hang=release).open)
    monkeypatch.setattr(video_module, "_JOIN", 0.2)
    frame(0)
    cameras = [kiln.Webcam() for _ in range(3)]
    try:
        started = time.monotonic()
        video_module._end_of_run()
        took = time.monotonic() - started
        assert 0.15 < took < 0.35, took  # one 0.2 s wait, not three
    finally:
        release.set()
        for camera in cameras:
            camera.release()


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


CAMERA = LIVE_CAMERA  # part of the camera's name; env KILN_CAMERA_DEVICE, default "EMEET PIXY"
LIVE_SECONDS = 5.0
LIVE_WARMUP = 15  # frames before the shader and the texture are warm, left out of the timings

TINT = "vec4 shade(Material m) { return vec4(m.color.rgb * vec3(1.0, 0.9, 0.8), m.color.a); }"


def raw_latency(device: str, seconds: float = 3.0) -> tuple[float, float, float, list[float]]:
    """Opens the camera as the worker does and reads for ``seconds``.

    Returns the time from the open to the first frame, the time from ``av.open`` returning
    to the first frame, the rate the camera itself delivers (from the frames' own
    timestamps), and, for the frames after the first 15, how long each had been
    waiting (the host clock when the array was ready, minus the frame's own timestamp).
    """
    started = time.monotonic()
    source = video_module._open_camera(device, (1280, 720), 30)
    opened = time.monotonic()
    container, stream = source._container, source._stream  # type: ignore[attr-defined]
    scale = float(stream.time_base)
    first, ages, count, stamps = None, [], 0, []
    try:
        while time.monotonic() - opened < seconds:
            try:
                packet = next(container.demux(stream))
            except BlockingIOError:
                time.sleep(0.002)
                continue
            frames = packet.decode()
            if not frames:
                continue
            frames[-1].to_ndarray(format="rgba")
            ready = time.monotonic()
            count += 1
            stamps.append(frames[-1].pts * scale)
            if first is None:
                first = ready - started
            if count > LIVE_WARMUP:
                ages.append(ready - frames[-1].pts * scale)
    finally:
        source.close()
    assert first is not None, "the camera sent no frame"
    rate = (len(stamps) - 1) / (stamps[-1] - stamps[0])
    return first, first - (opened - started), rate, ages


@pytest.mark.camera
def test_the_real_camera_streams_at_speed_and_the_sketch_keeps_its_frame_time(monkeypatch):
    """A real window draws the camera through a shader for about five seconds.

    Needs the device (env KILN_CAMERA_DEVICE, default "EMEET PIXY"), macOS camera permission and
    ``KILN_BACKGROUND=1`` (the test suite sets it) so the window never takes focus. Prints
    the numbers it measured; run it with ``-s`` to see them.
    """
    pytest.importorskip("av")
    monkeypatch.delenv("KILN_CAMERA", raising=False)  # conftest's "none" hides every camera
    names = kiln.Webcam.list_devices()
    if not any(CAMERA.lower() in name.lower() for name in names):
        pytest.skip(f"no camera named {CAMERA!r}: {names}")

    # Camera to array, measured on the camera's own timestamps: only if they share the
    # host's monotonic clock (checked: the age of a frame is small and positive).
    first_raw, first_after_open, camera_fps, ages = raw_latency(CAMERA)

    class Sketch(kiln.App):
        def setup(self):
            self.shader = kiln.Shader(TINT)
            self.t0 = time.perf_counter()
            self.camera = kiln.Webcam(CAMERA, (1280, 720), 30)
            self.first_at: float | None = None
            self.arrived: list[float] = []
            self.work: list[float] = []
            self.dt: list[float] = []
            self.frame_start = 0.0

        def update(self):
            self.frame_start = time.perf_counter()
            if self.camera.new_frame:
                now = time.perf_counter()
                if self.first_at is None:
                    self.first_at = now - self.t0
                self.arrived.append(now)
            if self.first_at is not None and time.perf_counter() - self.t0 > (
                self.first_at + LIVE_SECONDS
            ):
                kiln.exit()

        def draw(self):
            kiln.background(0)
            with self.shader:
                self.camera.draw(kiln.window.width, 0, -kiln.window.width, kiln.window.height)
            if self.first_at is not None and len(self.dt) < 10**5:
                self.work.append((time.perf_counter() - self.frame_start) * 1000)
                self.dt.append(kiln.clock.dt * 1000)

    sketch = Sketch()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kiln.run(sketch, 960, 540, title="camera test")

    assert sketch.first_at is not None, "no frame arrived"
    span = sketch.arrived[-1] - sketch.arrived[0]
    fps = (len(sketch.arrived) - 1) / span
    work = np.array(sketch.work[LIVE_WARMUP:])
    dt = np.array(sketch.dt[LIVE_WARMUP:])
    stale = float(np.mean(np.diff(sketch.arrived) > 0.1))
    ages_ms = np.array(ages) * 1000
    print(
        f"\ncamera: {CAMERA!r} at 1280x720"
        f"\n  the camera's own rate (frame timestamps, no Kiln): {camera_fps:.1f} fps"
        f"\n  frames reaching the sketch: {len(sketch.arrived)} in {span:.2f} s = {fps:.1f} fps"
        f"  (gaps over 100 ms: {stale:.1%})"
        f"\n  sketch work per frame (update+draw): median {np.median(work):.2f} ms,"
        f" p95 {np.percentile(work, 95):.2f} ms, max {work.max():.2f} ms ({len(work)} frames)"
        f"\n  wall time per frame: median {np.median(dt):.2f} ms,"
        f" p95 {np.percentile(dt, 95):.2f} ms"
        f"\n  Webcam(...) to first frame in the sketch: {sketch.first_at:.2f} s"
        f"\n  raw open + first frame: {first_raw:.2f} s"
        f" (av.open {first_raw - first_after_open:.2f} s,"
        f" then {first_after_open:.2f} s to the first frame)"
    )
    if len(ages_ms) and 0 <= np.median(ages_ms) < 500:
        print(
            f"  camera-to-array: frame timestamp to RGBA array ready: median"
            f" {np.median(ages_ms):.0f} ms, p95 {np.percentile(ages_ms, 95):.0f} ms"
            " (the timestamp is taken when FFmpeg receives the frame, so the sensor and USB"
            " time before it is not in this number)"
        )
    else:
        print(
            "  camera-to-array latency: not measurable, the timestamps don't share the host clock"
        )

    assert not [w for w in caught if "black" in str(w.message)], "the black-frame warning fired"
    assert sketch.first_at < video_module._OPEN_TIMEOUT
    assert fps >= 0.95 * camera_fps, (
        f"Kiln lost frames: {fps:.1f} fps of the camera's {camera_fps:.1f}"
    )
    # The gate is relative: the camera's own rate depends on the light (many cameras slow
    # down in a dim room), and Kiln's job is to keep every frame the camera sends.
    assert np.median(work) < 1000 / 60, f"median frame work {np.median(work):.2f} ms"


def test_kiln_camera_none_lists_no_cameras_without_asking_the_system(monkeypatch):
    def system():
        raise AssertionError("the system was asked")

    monkeypatch.setenv("KILN_CAMERA", "none")
    monkeypatch.setattr(video_module, "_av", system)
    assert kiln.Webcam.list_devices() == []


class BlockingCamera(FakeCamera):
    """A camera whose read blocks until ``unblock`` is set (a read stuck in the driver)."""

    def __init__(self, interruptible=False):
        super().__init__()
        self.unblock = threading.Event()
        self.reading = threading.Event()
        self.opens = 0
        if interruptible:
            self.interrupt = self.unblock.set

    def open(self, device, size, fps):
        self.opens += 1
        return super().open(device, size, fps)

    def read(self):
        self.reading.set()
        self.unblock.wait()
        return None


def test_release_while_a_read_is_blocked_does_not_reopen_until_it_lets_go(monkeypatch, frame):
    monkeypatch.setattr(video_module, "_JOIN", 0.05)
    monkeypatch.setattr(video_module, "_REOPEN_WAIT", 0.05)
    cam = BlockingCamera()
    monkeypatch.setattr(video_module, "_open_camera", cam.open)
    frame(0)
    camera = kiln.Webcam("fake", size=SIZE, fps=30)
    assert cam.reading.wait(5)
    camera.release()  # the worker is still blocked in the read, holding the camera
    assert not cam.closed.is_set()
    frame(1)
    with pytest.raises(RuntimeError, match="still held"):
        _ = camera.pixels
    assert cam.opens == 1  # no second capture of the same device
    frame(1)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="still held"):
        _ = camera.pixels
    assert time.monotonic() - started < 0.04  # the wait was spent once, not on every read
    cam.unblock.set()
    wait_until(cam.closed.is_set)
    frame(2)
    _ = camera.pixels
    assert cam.opens == 2
    camera.release()


def test_release_interrupts_a_blocked_read_when_the_camera_can(monkeypatch):
    monkeypatch.setattr(video_module, "_JOIN", 5.0)
    cam = BlockingCamera(interruptible=True)
    monkeypatch.setattr(video_module, "_open_camera", cam.open)
    camera = kiln.Webcam("fake", size=SIZE, fps=30)
    assert cam.reading.wait(5)
    camera.release()
    assert cam.closed.is_set()
