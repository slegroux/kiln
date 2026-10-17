"""Video and Webcam: a movie file or the live camera, drawn like a picture.

Needs the optional "video" extra (``pip install "kiln-gl[video]"``), which brings PyAV.
PyAV is imported when a ``Video`` or a ``Webcam`` is made, so ``import kiln`` doesn't
load it.

Each object has one worker thread. A Video's decodes ahead into a small ring of RGBA
frames; a Webcam's keeps only the newest frame, in a slot it overwrites. A worker writes
its own ring or slot and nothing else: the main thread picks the frame to show and uploads
it to the texture, the first time the sketch reads ``draw``, ``texture`` or ``pixels`` in
a frame, so at most once per ``kiln.clock.frame``. Workers are daemon threads, stopped and
joined when the App ends; the next read starts them again.
"""

import math
import os
import threading
import time
import warnings
import weakref
from collections import deque
from os import PathLike
from typing import Any

import numpy as np

from kiln import _state
from kiln.graphics.texture import Texture, TextureFormat

EXTRA_MESSAGE = (
    'Kiln video needs the optional "video" extra: pip install "kiln-gl[video]" '
    '(uv: uv add "kiln-gl[video]")'
)

_RING = 4  # frames a Video's worker decodes ahead (4 RGBA frames are 133 MB at 4K)
_EPS = 1e-6  # seconds: slack for comparing times (sums of frame durations drift in floats)
_WAIT = 2.0  # seconds the main thread waits for a frame the decoder hasn't reached yet
_JOIN = 2.0  # seconds to wait for a worker to stop
_OPEN_TIMEOUT = 10.0  # seconds a Webcam may take to open before it is an error
_RETRY = 0.008  # seconds between reads while the camera has no new frame
_BLACK_FRAMES = 60  # a Webcam whose first this many frames are all black warns
_BLACK = 2  # the brightest channel value a black frame may have
_PERMISSION = (
    "if camera access was denied, allow it for the app running Python (Terminal, iTerm, "
    "VS Code) in System Settings > Privacy & Security > Camera, then restart that app"
)

_live: weakref.WeakSet = weakref.WeakSet()  # every Video and Webcam, for the hooks


def _av() -> Any:
    """The ``av`` module; ImportError naming the install line without the extra."""
    try:
        import av
    except ImportError:
        raise ImportError(EXTRA_MESSAGE) from None
    return av


def _end_of_run() -> None:
    """Reset hook: every Video and Webcam stops its worker, and videos pause."""
    for media in tuple(_live):
        media._end_run()


def _advance_all() -> None:
    """Frame hook: every playing Video moves on by the last frame's duration."""
    for media in tuple(_live):
        if isinstance(media, Video) and media._playing:
            media._advance()
            media._drain()


def _register(media: "_Frames") -> None:
    """Adds ``media`` to the hooks, and the hooks to Kiln's lists if they are missing."""
    _live.add(media)
    if _end_of_run not in _state.reset_hooks:
        _state.reset_hooks.append(_end_of_run)
    if _advance_all not in _state.frame_hooks:
        _state.frame_hooks.append(_advance_all)


def _join(thread: threading.Thread) -> None:
    """Waits a moment for ``thread`` to end, unless it is the calling thread."""
    if thread is not threading.current_thread():
        thread.join(_JOIN)


class _Frames:
    """What a Video and a Webcam share: the frame shown, its texture, and how they draw."""

    def __init__(self) -> None:
        self._rgba: np.ndarray | None = None  # the frame shown, (h, w, 4) uint8
        self._uploaded: np.ndarray | None = None  # the frame the texture holds
        self._new_at = -1  # the clock frame in which the frame shown changed
        self._texture = Texture(format=TextureFormat.RGBA8)

    def _sync(self) -> None:
        """Picks the frame to show in this clock frame (main thread)."""
        raise NotImplementedError

    def _show(self, rgba: np.ndarray) -> None:
        """Shows ``rgba`` from now on; ``new_frame`` reads True for the rest of the frame."""
        if rgba is not self._rgba:
            self._rgba = rgba
            self._new_at = _state.frame_num

    @property
    def pixels(self) -> np.ndarray:
        """The frame shown, as an (h, w, 4) uint8 RGBA array, top row first.

        Each frame is a new array, so it can be kept, edited or handed to numpy, OpenCV,
        PyTorch or MLX; editing it doesn't change what ``draw`` shows. Reading it needs no
        window. Empty (0, 0, 4) while there is no frame yet.
        """
        self._sync()
        return np.zeros((0, 0, 4), np.uint8) if self._rgba is None else self._rgba

    @property
    def new_frame(self) -> bool:
        """Whether the frame shown changed in this clock frame.

        True in the frame where a new picture appears, False in the frames that show the
        same one again, so work on ``pixels`` can run once per picture.
        """
        self._sync()
        return self._new_at == _state.frame_num

    @property
    def texture(self) -> Texture:
        """The texture holding the frame shown, uploaded on first use in each frame.

        Use it like any texture: ``with video.texture:`` for a mesh or shader. Needs a
        running App.
        """
        self._sync()
        rgba, texture = self._rgba, self._texture
        if rgba is not None and (
            texture._renderer is not _state.renderer or self._uploaded is not rgba
        ):
            texture.upload(rgba)
            self._uploaded = rgba
        return texture

    def draw(
        self,
        x: float,
        y: float,
        w: float | None = None,
        h: float | None = None,
        *,
        source: tuple[float, float] | tuple[float, float, float, float] | None = None,
    ) -> None:
        """Draws the frame shown, tinted by the current ``tint``, as ``Image.draw`` does.

        Draws nothing while there is no frame yet (a camera still opening).

        Args:
            x: Left (or centre) x.
            y: Top (or centre) y.
            w: Drawn width; defaults to the frame's width.
            h: Drawn height; defaults to the frame's height.
            source: The part to draw, ``(sx, sy)`` or ``(sx, sy, sw, sh)`` in pixels.
        """
        texture = self.texture
        if self._rgba is not None:
            texture.draw(x, y, w, h, source=source)

    def _end_run(self) -> None:
        """Stops the worker at the end of a run (main thread)."""
        raise NotImplementedError


class _Decoder:
    """A Video's worker thread: decodes ahead into ``ring``, from ``at`` seconds on.

    It shares, under ``cond``: ``ring`` (``(position, rgba)`` pairs in decode order, at
    most ``_RING``), ``seek_to`` (a seek it hasn't made yet, or None), ``done`` (the end
    of the file, not looping), ``error``, ``stopping``; and, read without the lock,
    ``wanted`` (the position the main thread shows: frames before it need no conversion)
    and ``loop``. A position is seconds from the video's start, plus ``duration`` per lap
    when looping, so looped frames keep their order. It never touches the Video.
    """

    def __init__(self, container: Any, stream: Any, info: "_Info", at: float, loop: bool):
        self.cond = threading.Condition()
        self.ring: deque = deque()
        self.peak = 0  # the most frames the ring has held
        self.seek_to: float | None = at
        self.done = False
        self.error: BaseException | None = None
        self.stopping = False
        self.wanted = at
        self.loop = loop
        self._container, self._stream, self._info = container, stream, info
        self.thread = threading.Thread(target=self._run, name="kiln-video", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        """Stops the worker and waits for it (it closes the file)."""
        with self.cond:
            self.stopping = True
            self.cond.notify_all()
        _join(self.thread)

    def _seek(self, at: float) -> Any:
        """Seeks to the keyframe at or before ``at`` and returns a new frame iterator."""
        info, stream = self._info, self._stream
        offset = int((at + info.start) / info.time_base) if info.time_base else 0
        self._container.seek(max(offset, 0), stream=stream, backward=True, any_frame=False)
        return self._container.decode(stream)

    def _push(self, position: float, frame: Any) -> None:
        """Converts ``frame`` to RGBA and adds it to the ring, waiting while it is full."""
        rgba = frame.to_ndarray(format="rgba")
        with self.cond:
            while len(self.ring) >= _RING and not self.stopping and self.seek_to is None:
                self.cond.wait()
            if self.stopping or self.seek_to is not None:
                return  # stopped, or the main thread seeked: the frame is stale
            self.ring.append((position, rgba))
            self.peak = max(self.peak, len(self.ring))
            self.cond.notify_all()

    def _run(self) -> None:
        info = self._info
        frames = None
        pending: tuple[float, Any] | None = None  # decoded, kept until the next one shows
        lap = 0
        skip_until = 0.0
        lap_frames = 0  # frames decoded in this lap (a file with none must not loop)
        try:
            while True:
                with self.cond:
                    while not self.stopping and self.seek_to is None and self.done:
                        self.cond.wait()
                    if self.stopping:
                        return
                    if self.seek_to is not None:
                        skip_until, self.seek_to = self.seek_to, None
                        frames, pending, lap, lap_frames = None, None, 0, 0
                if frames is None:
                    frames = self._seek(skip_until)
                frame = next(frames, None)
                if frame is None:  # the end of the file
                    if pending is not None:
                        self._push(*pending)
                        pending = None
                    if self.loop and lap_frames and info.duration > 0:
                        lap, lap_frames = lap + 1, 0
                        frames = self._seek(0.0)
                        continue
                    with self.cond:
                        if self.seek_to is None:
                            self.done = True
                            self.cond.notify_all()
                    continue
                if frame.time is None:
                    continue
                lap_frames += 1
                position = lap * info.duration + (frame.time - info.start)
                # The frame before is skipped, not converted, when this one already
                # replaces it: at or before a seek's target, or the time shown.
                if pending is not None and position > max(skip_until, self.wanted) + _EPS:
                    self._push(*pending)
                pending = (position, frame)
        except Exception as error:
            with self.cond:
                self.error = error
                self.done = True
                self.cond.notify_all()
        finally:
            self._container.close()


class _Info:
    """What a video file says about itself, read once when it opens."""

    def __init__(self, stream: Any, container: Any) -> None:
        self.time_base = float(stream.time_base or 0)
        self.start = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
        if stream.duration and stream.time_base:
            duration = float(stream.duration * stream.time_base)
        elif container.duration:
            duration = container.duration / 1_000_000  # AV_TIME_BASE
        elif stream.frames and stream.average_rate:
            duration = stream.frames / float(stream.average_rate)
        else:
            duration = 0.0
        self.duration = duration
        self.width = int(stream.codec_context.width)
        self.height = int(stream.codec_context.height)


def _open_video(path: str) -> tuple[Any, Any]:
    """Opens ``path`` for decoding, on VideoToolbox if it opens, in software if not."""
    av = _av()
    try:
        from av.codec.hwaccel import HWAccel

        container = av.open(path, hwaccel=HWAccel(device_type="videotoolbox"))
    except Exception:
        container = av.open(path)  # software decode; a missing file raises here
    if not container.streams.video:
        container.close()
        raise ValueError(f"Video: {path} has no video stream")
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"  # frame threads: 4x faster for H.264
    return container, stream


class Video(_Frames):
    """A movie file, played on Kiln's clock and drawn like a picture.

    Reads what FFmpeg reads (MP4, MOV, MKV, WebM; H.264, HEVC, ProRes, VP9, AV1), on
    the hardware decoder where it can. Needs the "video" extra:
    ``pip install "kiln-gl[video]"``. The sound track isn't played.

        class Sketch(kiln.App):
            def setup(self):
                self.movie = kiln.Video("clip.mp4")
                self.movie.loop = True
                self.movie.play()

            def draw(self):
                self.movie.draw(0, 0, kiln.window.width, kiln.window.height)

    Its ``time`` follows ``kiln.clock``: while it plays, each frame moves it on by the
    duration of the frame before (``kiln.clock.dt``), times ``speed``, and the frame shown
    is the last one whose timestamp is at or before ``time``. A slow ``draw`` therefore
    skips video frames instead of slowing the video down, and under
    ``kiln.testing.pinned_clock`` the same frame shows on every run. A worker thread
    decodes a few frames ahead; when it falls behind (after a seek), reading the frame
    waits for it.

    ``draw``, ``texture`` and ``pixels`` show the same frame all through a clock frame,
    and the texture is uploaded at most once per frame, on first use: no ``update`` call
    is needed.

    Args:
        path: The video file.

    Raises:
        ImportError: The "video" extra is not installed.
        FileNotFoundError: There is no such file.
        ValueError: The file has no video stream.
    """

    def __init__(self, path: str | PathLike) -> None:
        super().__init__()
        self._path = os.fspath(path)
        container, stream = _open_video(self._path)
        self._info = _Info(stream, container)
        self._time = 0.0
        self._lap = 0  # loops completed since the last seek
        self._speed = 1.0
        self._loop = False
        self._playing = False
        self._ended = False
        self._frame = _state.frame_num  # the clock frame ``time`` was last moved on in
        self._dirty = True  # ``time`` moved since the frame shown was picked
        self._seeked = False  # a seek since: the frame shown is stale
        self._warned = False
        self._decoder: _Decoder | None = None
        self._start_decoder(container, stream)
        _register(self)

    def __repr__(self) -> str:
        state = "playing" if self._playing else "ended" if self._ended else "paused"
        return (
            f"<Video {self._path!r} {self.width}x{self.height}, "
            f"{self._time:.2f}/{self.duration:.2f} s, {state}>"
        )

    def _start_decoder(self, container: Any, stream: Any) -> _Decoder:
        self._lap = 0
        decoder = _Decoder(container, stream, self._info, self._time, self._loop)
        self._decoder = decoder
        weakref.finalize(self, decoder.stop)
        return decoder

    def _running(self) -> _Decoder:
        """The decoder, started again (from ``time``) if the run that had it ended."""
        decoder = self._decoder
        if decoder is None:
            decoder = self._start_decoder(*_open_video(self._path))
            _register(self)
        return decoder

    def _position(self) -> float:
        """The position to show: ``time``, plus a duration per loop since the last seek."""
        d = self._info.duration
        # A video at its end shows its last frame, not the first of a lap decoded ahead.
        return self._lap * d + (min(self._time, d - 2 * _EPS) if d > 0 else self._time)

    def _advance(self) -> None:
        """Moves ``time`` on by the last frame's duration, once per clock frame."""
        n = _state.frame_num
        if self._frame == n:
            return
        self._frame = n
        if not self._playing:
            return
        self._time += _state.last_frame_time * self._speed
        self._dirty = True
        d = self._info.duration
        if self._time < d - _EPS:
            return
        if self._loop and d > 0:
            while self._time >= d - _EPS:
                self._time -= d
                self._lap += 1
            self._time = max(self._time, 0.0)
            decoder = self._decoder
            if decoder is not None and decoder.done:  # it reached the end before loop was set
                self._seek(self._time)
        else:
            self._time = d
            self._playing = False
            self._ended = True

    def _drain(self) -> None:
        """Drops the frames the time has passed, so the worker never waits on them."""
        decoder = self._decoder
        if decoder is None:
            return
        position = self._position()
        decoder.wanted = position
        with decoder.cond:
            ring = decoder.ring
            if len(ring) >= 2 and ring[1][0] <= position + _EPS:
                while len(ring) >= 2 and ring[1][0] <= position + _EPS:
                    ring.popleft()
                decoder.cond.notify_all()

    def _sync(self) -> None:
        self._advance()
        if self._dirty or self._rgba is None:
            self._dirty = False
            self._pick()

    def _pick(self) -> None:
        """Shows the last frame at or before the position, waiting for the decoder if needed."""
        decoder = self._running()
        position = self._position()
        decoder.wanted = position
        shown = None
        # With nothing to show (the first read, or a seek), the first frame decoded shows
        # even if it starts after the position.
        anything = self._rgba is None or self._seeked
        deadline = time.monotonic() + _WAIT
        with decoder.cond:
            ring = decoder.ring
            while True:
                while ring and (ring[0][0] <= position + _EPS or (anything and shown is None)):
                    shown = ring.popleft()[1]
                decoder.cond.notify_all()
                # Shown once a later frame is decoded (or the file ends): only then is it
                # the last frame at or before the position.
                if ring or decoder.done:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if not self._warned:
                        self._warned = True
                        warnings.warn(
                            f"Video {self._path!r}: the decoder fell behind; showing an "
                            "earlier frame",
                            RuntimeWarning,
                            stacklevel=4,
                        )
                    break
                decoder.cond.wait(remaining)
        if decoder.error is not None:
            raise RuntimeError(
                f"Video {self._path!r}: decoding failed: {decoder.error}"
            ) from decoder.error
        if shown is not None:
            self._seeked = False
            self._show(shown)

    def _seek(self, at: float) -> None:
        """Shows the frame at ``at`` seconds from the next read on."""
        self._time = at
        self._lap = 0
        self._ended = False
        self._dirty = True
        self._seeked = True
        decoder = self._decoder
        if decoder is not None:
            with decoder.cond:
                decoder.seek_to = at
                decoder.wanted = at
                decoder.ring.clear()
                decoder.done = False
                decoder.cond.notify_all()

    def _end_run(self) -> None:
        self._playing = False
        self._frame = -1
        decoder, self._decoder = self._decoder, None
        if decoder is not None:
            decoder.stop()

    def play(self) -> None:
        """Plays from ``time``; a video that has ended starts again from the beginning.

        Time starts moving in the next frame, so a video played in ``setup`` shows its
        first frame in the first frame.
        """
        self._advance()
        if self._ended:
            self._seek(0.0)
        self._playing = True

    def pause(self) -> None:
        """Stops at the frame shown; ``play`` goes on from there."""
        self._advance()
        self._playing = False

    def stop(self) -> None:
        """Stops and goes back to the beginning."""
        self._advance()
        self._playing = False
        self._seek(0.0)

    def release(self) -> None:
        """Stops the worker thread, closes the file and frees the texture.

        Draws of it made earlier in the frame are kept. Reading a frame afterwards opens
        the file again, at ``time``.
        """
        self._end_run()
        self._rgba = self._uploaded = None
        self._texture.release()

    @property
    def time(self) -> float:
        """The video's time in seconds, from 0 to ``duration``; set it to seek.

        A seek lands on the exact frame (decoding on from the keyframe before it), so
        the next read can wait for the decoder.
        """
        self._advance()
        return self._time

    @time.setter
    def time(self, seconds: float) -> None:
        seconds = float(seconds)
        if math.isnan(seconds):
            raise ValueError("Video.time cannot be NaN")
        self._advance()  # this frame's step is taken, so it doesn't move the new time on
        self._seek(min(max(seconds, 0.0), self._info.duration))

    @property
    def speed(self) -> float:
        """How fast it plays: 1 (the default) is real time, 2 twice as fast, 0 holds still.

        Raises:
            ValueError: A negative or NaN speed (it plays forwards only).
        """
        return self._speed

    @speed.setter
    def speed(self, speed: float) -> None:
        speed = float(speed)
        if not speed >= 0 or math.isinf(speed):
            raise ValueError(f"Video.speed needs a finite number of 0 or more, got {speed}")
        self._advance()  # frames until now went at the old speed
        self._speed = speed

    @property
    def loop(self) -> bool:
        """Whether it starts again from the beginning when it reaches the end (off by default)."""
        return self._loop

    @loop.setter
    def loop(self, loop: bool) -> None:
        self._loop = bool(loop)
        if self._decoder is not None:
            self._decoder.loop = self._loop

    @property
    def duration(self) -> float:
        """The length in seconds, as the file gives it (0.0 if it doesn't)."""
        return self._info.duration

    @property
    def playing(self) -> bool:
        """Whether ``time`` is moving; False after ``pause``, ``stop`` and the end."""
        self._advance()
        return self._playing

    @property
    def ended(self) -> bool:
        """Whether it stopped at its end (never while looping); ``play`` starts it again."""
        self._advance()
        return self._ended

    @property
    def width(self) -> int:
        """Width in pixels."""
        return self._info.width

    @property
    def height(self) -> int:
        """Height in pixels."""
        return self._info.height


class _AvCamera:
    """The camera through FFmpeg's avfoundation input: ``read`` gives a frame or None."""

    def __init__(self, container: Any, name: str) -> None:
        self._container = container
        self._stream = container.streams.video[0]
        self.name = name

    def read(self) -> np.ndarray | None:
        """The next frame as RGBA, or None when none is ready yet."""
        try:
            packet = next(self._container.demux(self._stream))
        except BlockingIOError:  # EAGAIN: avfoundation has no new frame yet
            return None
        frames = packet.decode()
        return frames[-1].to_ndarray(format="rgba") if frames else None

    def close(self) -> None:
        self._container.close()


def _camera_names() -> list[str]:
    """The cameras' names, in the order the system lists them."""
    av = _av()
    devices = av.enumerate_input_devices("avfoundation")
    return [d.description for d in devices if "video" in d.media_types]


def _find_camera(device: str | int | None, names: list[str]) -> str:
    """Resolves ``device`` (None, an index, or a name or part of one) to a camera's name."""
    if not names:
        raise RuntimeError("Webcam: no camera found")
    if device is None:
        return names[0]
    if isinstance(device, int):
        if not 0 <= device < len(names):
            raise ValueError(f"Webcam: no camera {device}; there are {len(names)}: {names}")
        return names[device]
    wanted = device.lower()
    for name in names:
        if name.lower() == wanted:
            return name
    for name in names:
        if wanted in name.lower():
            return name
    raise ValueError(f"Webcam: no camera matching {device!r}; cameras: {names}")


def _open_camera(device: str | int | None, size: tuple[int, int], fps: float) -> Any:
    """Opens the camera ``device`` (on the worker thread: it can hang)."""
    av = _av()
    name = _find_camera(device, _camera_names())
    options = {
        "video_size": f"{size[0]}x{size[1]}",
        "framerate": f"{fps:g}",
        "pixel_format": "nv12",
    }
    return _AvCamera(av.open(name, format="avfoundation", options=options), name)


class _Capture:
    """A Webcam's worker thread: opens the camera, then keeps its newest frame in ``slot``.

    The main thread reads ``slot`` (``(count, rgba)``, replaced whole, never edited),
    ``name``, ``opened``, ``error`` and ``black``; the worker writes them and nothing else.
    """

    def __init__(self, device: str | int | None, size: tuple[int, int], fps: float) -> None:
        self.slot: tuple[int, np.ndarray] | None = None
        self.name: str | None = None
        self.opened = False
        self.error: BaseException | None = None
        self.black = False  # the first frames were all black
        self.started = time.monotonic()
        self._stopping = threading.Event()
        self._device, self._size, self._fps = device, size, fps
        self.thread = threading.Thread(target=self._run, name="kiln-webcam", daemon=True)
        self.thread.start()

    def stop(self, wait: bool = True) -> None:
        """Stops the worker (it closes the camera), and waits for it unless told not to.

        A worker stuck opening the camera can't be stopped; it closes the camera if the
        open ever returns.
        """
        self._stopping.set()
        if wait:
            _join(self.thread)

    def _run(self) -> None:
        try:
            source = _open_camera(self._device, self._size, self._fps)
        except Exception as error:
            self.error = error
            return
        try:
            if self._stopping.is_set():
                return
            self.name = source.name
            self.opened = True
            count = dark = 0
            while not self._stopping.is_set():
                rgba = source.read()
                if rgba is None:
                    self._stopping.wait(_RETRY)
                    continue
                count += 1
                if count <= _BLACK_FRAMES:
                    dark += int(rgba[::8, ::8, :3].max()) <= _BLACK
                    self.black = count == dark == _BLACK_FRAMES
                self.slot = (count, rgba)
        except Exception as error:
            self.error = error
        finally:
            source.close()


class Webcam(_Frames):
    """The live camera, drawn like a picture: always its newest frame.

    Opens a camera through the system's capture input (macOS AVFoundation). Needs the
    "video" extra: ``pip install "kiln-gl[video]"``.

        class Sketch(kiln.App):
            def setup(self):
                self.camera = kiln.Webcam("FaceTime")

            def draw(self):
                self.camera.draw(0, 0, kiln.window.width, kiln.window.height)

    Name the camera, or part of its name (``Webcam.list_devices()`` lists them):
    indices change as cameras come and go, names don't. The camera opens on a worker
    thread, so the sketch never waits for it: until the first frame arrives, ``draw``
    draws nothing and ``pixels`` is empty. A camera that doesn't open within 10 seconds
    raises a TimeoutError at the next read. The worker keeps only the newest frame, so a
    slow ``draw`` skips frames instead of falling behind. ``new_frame`` says when one has
    arrived.

    macOS asks for camera permission for the app running Python (Terminal, iTerm, VS
    Code), not for Python. A denied permission gives black frames instead of an error,
    so a camera whose first frames are all black warns, saying where to allow it.

    Args:
        device: The camera: part of its name (case-insensitive), its index in
            ``list_devices()``, or None for the first.
        size: The frame size asked for, (width, height) in pixels; the camera must
            offer it.
        fps: The frame rate asked for; the camera must offer it.

    Raises:
        ImportError: The "video" extra is not installed.
    """

    def __init__(
        self,
        device: str | int | None = None,
        size: tuple[int, int] = (1280, 720),
        fps: float = 30,
    ) -> None:
        super().__init__()
        _av()
        self._device = device
        self._size = (int(size[0]), int(size[1]))
        self._fps = float(fps)
        self._frame = -1  # the clock frame the newest frame was last picked in
        self._warned = False
        self._failed: BaseException | None = None
        self._capture: _Capture | None = None
        self._running()

    def __repr__(self) -> str:
        name = self.device if self.device is not None else self._device
        return f"<Webcam {name!r} {self.width}x{self.height}>"

    @staticmethod
    def list_devices() -> list[str]:
        """The names of the cameras, in the order the system lists them.

        A name, or part of one, is what ``Webcam(device)`` takes.

        Raises:
            ImportError: The "video" extra is not installed.
        """
        return _camera_names()

    def _running(self) -> _Capture:
        """The worker, started again if the run that had it ended."""
        capture = self._capture
        if capture is None:
            capture = _Capture(self._device, self._size, self._fps)
            self._capture = capture
            weakref.finalize(self, capture.stop, False)
            _register(self)
        return capture

    def _sync(self) -> None:
        if self._failed is not None:
            raise self._failed
        capture = self._running()
        if capture.error is not None:
            error = capture.error
            if not isinstance(error, (ValueError, RuntimeError)):
                error = RuntimeError(f"Webcam: couldn't open camera {self._asked}: {error}")
                error.__cause__ = capture.error
            self._fail(error)
        if not capture.opened and time.monotonic() - capture.started > _OPEN_TIMEOUT:
            self._fail(
                TimeoutError(
                    f"Webcam: camera {self._asked} didn't open within {_OPEN_TIMEOUT:g} s; "
                    "it may be in use by another app or unavailable (a closed laptop lid "
                    "turns the built-in camera off). Webcam.list_devices() lists the cameras."
                )
            )
        n = _state.frame_num
        if self._frame == n:
            return
        self._frame = n
        if capture.black and not self._warned:
            self._warned = True
            warnings.warn(
                f"Webcam: camera {capture.name!r} sends only black frames; {_PERMISSION}",
                RuntimeWarning,
                stacklevel=4,
            )
        slot = capture.slot
        if slot is not None:
            self._show(slot[1])

    @property
    def _asked(self) -> str:
        return "(the first)" if self._device is None else repr(self._device)

    def _fail(self, error: BaseException) -> None:
        """Stops the worker without waiting (it may be stuck), and raises ``error`` from now on."""
        self._failed = error
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.stop(wait=False)
        raise error

    def _end_run(self) -> None:
        self._frame = -1
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.stop()

    def release(self) -> None:
        """Stops the worker thread, closes the camera and frees the texture.

        Draws of it made earlier in the frame are kept. Reading a frame afterwards opens
        the camera again.
        """
        self._end_run()
        self._rgba = self._uploaded = None
        self._texture.release()

    @property
    def device(self) -> str | None:
        """The name of the camera opened, or None until it has opened."""
        capture = self._capture
        return None if capture is None else capture.name

    @property
    def width(self) -> int:
        """Width in pixels of the newest frame; the size asked for until one arrives."""
        rgba = self._rgba
        return self._size[0] if rgba is None else rgba.shape[1]

    @property
    def height(self) -> int:
        """Height in pixels, like ``width``."""
        rgba = self._rgba
        return self._size[1] if rgba is None else rgba.shape[0]
