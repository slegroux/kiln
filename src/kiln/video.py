"""Video and Webcam: a movie file or the live camera, drawn like a picture.

Needs the optional "video" extra (``pip install "kiln-gl[video]"``), which brings PyAV.
PyAV is imported when a ``Video`` or a ``Webcam`` is made, so ``import kiln`` doesn't
load it.

Each object has one worker thread. A Video's decodes ahead into a small ring of RGBA
frames; a Webcam's keeps only the newest frame, in a slot it overwrites. A worker writes
its own ring or slot and nothing else: the main thread picks the frame to show and uploads
it to the texture, the first time the sketch reads ``draw``, ``texture`` or ``pixels`` in
a frame, so at most once per ``kiln.clock.frame``. Frames are handed over read-only.
Workers are daemon threads, stopped and joined when the App ends; the next read starts
them again.
"""

import math
import os
import re
import stat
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
_EPS = 1e-3  # seconds: the most slack for comparing times (Matroska rounds them to ms)
_FIRST_WAIT = 0.5  # seconds live playback waits for the first frame after an open
_PINNED_WAIT = 30.0  # seconds a pinned clock waits for the exact frame before it is an error
_CATCH_UP = 1.0  # seconds the decoder may fall behind the time shown before it seeks ahead
_JOIN = 2.0  # seconds to wait for the workers to stop
_OPEN_TIMEOUT = 10.0  # seconds a Webcam may take to open, then to send a frame
_REOPEN_WAIT = 0.25  # seconds a read waits for a stuck old worker before it raises
_RETRY = 0.008  # seconds between reads while the camera has no new frame
_BLACK_FRAMES = 60  # a Webcam whose first this many frames are all black warns
_BLACK = 2  # the brightest channel value a black frame may have
_PERMISSION = (
    "camera access may be denied: allow it for the app running Python (Terminal, iTerm, "
    "VS Code) in System Settings > Privacy & Security > Camera, then restart that app"
)

_live: weakref.WeakSet = weakref.WeakSet()  # every Video and Webcam, for the hooks
_logging = threading.Lock()  # guards _levels and the (global) log level, not held across opens
_levels: list[int] = []  # the levels of the captures running, one each
_level_before: int | None = None  # the log level before the first of them
_listing = threading.Lock()  # one camera listing at a time (see _camera_names)


def _av() -> Any:
    """The ``av`` module; ImportError naming the install line without the extra."""
    try:
        import av  # pyright: ignore[reportMissingImports]
    except ImportError:
        raise ImportError(EXTRA_MESSAGE) from None
    return av


def _end_of_run() -> None:
    """Reset hook: every Video and Webcam stops its worker, and videos pause.

    All the workers are told to stop first, then joined, so the wait is the longest one's.
    """
    threads = [media._end_run(wait=False) for media in tuple(_live)]
    deadline = time.monotonic() + _JOIN
    for thread in threads:
        if thread is not None and thread is not threading.current_thread():
            thread.join(max(deadline - time.monotonic(), 0.0))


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


def _ffmpeg_log(level: int) -> Any:
    """A context manager collecting FFmpeg's log lines, ``(level, name, text)``, from this
    thread at ``level`` or more urgent (PyAV drops them otherwise); while another capture
    runs at a more verbose level, less urgent lines come too, so filter by level."""
    from contextlib import contextmanager

    from av import logging as avlog  # pyright: ignore[reportMissingImports]

    @contextmanager
    def capture() -> Any:
        # The lock covers only the level: a camera open can hang, and a lock held
        # across it would stall the other captures (``list_devices()``) with it.
        global _level_before
        with _logging:
            if not _levels:
                _level_before = avlog.get_level()
            _levels.append(level)
            avlog.set_level(max(_levels))
        try:
            with avlog.Capture() as logs:
                yield logs
        finally:
            with _logging:
                _levels.remove(level)
                avlog.set_level(max(_levels) if _levels else _level_before)

    return capture()


class _Frames:
    """What a Video and a Webcam share: the frame shown, its texture, and how they draw."""

    def __init__(self) -> None:
        self._rgba: np.ndarray | None = None  # the frame shown, (h, w, 4) uint8
        self._uploaded: np.ndarray | None = None  # the frame the texture holds
        self._new_at: tuple[int, int] | None = None  # (run, clock frame) the frame changed in
        self._finalizer: Any = None  # stops the worker if this object is collected
        self._texture = Texture(format=TextureFormat.RGBA8)

    def _sync(self) -> None:
        """Picks the frame to show in this clock frame (main thread)."""
        raise NotImplementedError

    def _show(self, rgba: np.ndarray) -> None:
        """Shows ``rgba`` from now on; ``new_frame`` reads True for the rest of the frame."""
        if rgba is not self._rgba:
            self._rgba = rgba
            self._new_at = (_state.run_id, _state.frame_num)

    @property
    def pixels(self) -> np.ndarray:
        """The frame shown, as a read-only (h, w, 4) uint8 RGBA array, top row first.

        Each picture is a new array, so it can be kept or handed to numpy, OpenCV, PyTorch
        or MLX. It is the array ``draw`` shows, so it can't be edited: take
        ``pixels.copy()`` to change it. Reading it needs no window. Empty (0, 0, 4) while
        there is no frame yet.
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
        return self._new_at == (_state.run_id, _state.frame_num)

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

    def _end_run(self, wait: bool = True) -> threading.Thread | None:
        """Stops the worker at the end of a run (main thread), waiting for it unless told
        not to; returns its thread, if there was one."""
        raise NotImplementedError

    def _forget_worker(self) -> None:
        """Drops the finalizer of a worker stopped, so the worker can be collected."""
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None


def _is_file(path: str) -> bool:
    """Whether ``path`` is a regular file: one that opens again at its start."""
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except OSError:
        return False


class _Decoder:
    """A Video's worker thread: decodes ahead into ``ring``, from ``at`` seconds on.

    It shares, under ``cond``: ``ring`` (``(position, rgba)`` pairs in decode order, at
    most ``_RING``), ``seek_to`` (a seek it hasn't made yet, or None), ``landed_at`` (the
    target of the last frame it pushed as a seek's landing, the last frame at or before
    it: pushed once the frame after it is decoded), ``done`` (the end of the file, not
    looping), ``error``, ``stopping``; and, read without the lock,
    ``wanted`` (the position the main thread shows: frames before it need no conversion)
    and ``loop``. A position is seconds from the video's start, plus ``duration`` per lap
    when looping, so looped frames keep their order. It never touches the Video.

    ``start`` is ``(frames, first)``: a frame iterator already at the file's start and
    the frame taken from it, if any, for a decoder starting at 0 without a seek. ``path``
    is the file, opened again where it can't seek.
    """

    def __init__(
        self,
        container: Any,
        stream: Any,
        info: "_Info",
        at: float,
        loop: bool,
        start: tuple[Any, Any] | None = None,
        path: str | None = None,
    ):
        self.cond = threading.Condition()
        self.ring: deque = deque()
        self.peak = 0  # the most frames the ring has held
        self.seek_to: float | None = None if start is not None else at
        self.landed_at: float | None = None
        self.done = False
        self.error: BaseException | None = None
        self.stopping = False
        self.wanted = at
        self.loop = loop
        self._container, self._stream, self._info = container, stream, info
        self._start = start
        self._path = path if path is not None and _is_file(path) else None
        self.thread = threading.Thread(target=self._run, name="kiln-video", daemon=True)
        self.thread.start()

    def stop(self, wait: bool = True) -> None:
        """Stops the worker, drops its frames, and waits for it unless told not to (it
        closes the file)."""
        with self.cond:
            self.stopping = True
            self.ring.clear()
            self.cond.notify_all()
        if wait:
            _join(self.thread)

    def _seek(self, at: float, reopen: bool = True) -> Any:
        """Seeks to the keyframe at or before ``at`` and returns a new frame iterator.

        A regular file that can't seek (a raw .h264) is opened again and read from the
        start, for the caller to decode on to ``at``. A pipe has no start to read from
        again, and with ``reopen`` off any file, this raises RuntimeError instead.
        """
        info, stream = self._info, self._stream
        offset = int((at + info.start) / info.time_base) if info.time_base else 0
        try:
            self._container.seek(max(offset, 0), stream=stream, backward=True, any_frame=False)
        except OSError as error:  # a raw stream (.h264), a pipe
            if not reopen or self._path is None:
                raise RuntimeError(f"the file can't seek ({error})") from error
            self._container.close()
            self._container, self._stream = _open_video(self._path)
        return self._container.decode(self._stream)

    def _push(self, position: float, frame: Any, lands: float | None = None) -> tuple[float, Any]:
        """Converts ``frame`` to read-only RGBA, upright, adds it to the ring (see ``_put``)
        and returns it, as ``(position, rgba)``."""
        rgba = frame.to_ndarray(format="rgba")
        if self._info.turns:
            rgba = np.ascontiguousarray(np.rot90(rgba, self._info.turns))
        rgba.flags.writeable = False
        item = (position, rgba)
        self._put(item, lands)
        return item

    def _put(self, item: tuple[float, Any], lands: float | None = None) -> None:
        """Adds a frame to the ring, waiting while it is full. A seek made meanwhile drops
        it, unless it is the landing of the seek under way, to ``lands``: the main thread
        shows that one first."""
        with self.cond:
            while len(self.ring) >= _RING and not self.stopping and self.seek_to is None:
                self.cond.wait()
            if self.stopping or (self.seek_to is not None and lands is None):
                return  # stopped, or the main thread seeked: the frame is stale
            self.ring.append(item)
            if lands is not None:
                self.landed_at = lands
            self.peak = max(self.peak, len(self.ring))
            self.cond.notify_all()

    def _run(self) -> None:
        info = self._info
        frames, queued = self._start or (None, None)
        self._start = None
        pending: tuple[float, Any] | None = None  # decoded, kept until the next one shows
        lap = 0
        skip_until = 0.0  # the target of the last seek, a position
        lap_frames = 0  # frames decoded in this lap (a file with none must not loop)
        last = step = 0.0  # the last frame's position, and the gap before it
        stamp: float | None = None  # the last frame's time in the file, in this lap
        key_at: float | None = None  # the last keyframe's position since a seek
        gop = 0.0  # the longest gap between keyframes seen
        catch_up = True  # off once a seek ahead fails (a file that can't seek)
        later: float | None = None  # a seek waiting for the one under way to land
        landed = False  # the frame of the last seek's target went to the ring
        # That frame, while it is the last one pushed and ``pending`` the one after it.
        landing: tuple[float, Any] | None = None
        try:
            while True:
                with self.cond:
                    while not self.stopping and self.seek_to is None and self.done:
                        self.cond.wait()
                    if self.stopping:
                        return
                    if self.seek_to is not None:
                        later, self.seek_to = self.seek_to, None
                # A seek waits for the one under way to land, so that seeking every frame
                # (a scrub) shows each landing instead of starting again each time.
                under_way = frames is not None and not landed
                if later is not None and abs(later - skip_until) <= info.eps:
                    if under_way:
                        later = None  # on its way there already
                    elif landing is not None:  # just landed: the frame again, not a seek
                        with self.cond:  # the main thread's clear may have come before it
                            again = not (self.ring and self.ring[-1] is landing)
                        if again:
                            self._put(landing, lands=skip_until)
                        later = None
                if later is not None and not under_way:
                    to, later, landing = later, None, None
                    # Ahead of the frames decoded, with no keyframe known in between (or,
                    # not knowing the GOP, within a second): decode on to it rather than
                    # start again from the keyframe.
                    on = (
                        frames is not None
                        and key_at is not None
                        and lap == 0
                        and last <= to + info.eps
                        and (to <= key_at + gop or (gop <= 0 and to - last <= _CATCH_UP))
                    )
                    skip_until, landed = to, False
                    if not on:
                        frames, queued, pending, lap, lap_frames = None, None, None, 0, 0
                        key_at = stamp = None
                if frames is None:
                    frames = self._seek(skip_until - lap * info.duration)
                frame = queued if queued is not None else next(frames, None)
                queued = None
                if frame is None:  # the end of the file
                    landing = None  # no frame after it: a seek to it decodes it again
                    if pending is not None:
                        self._push(*pending, lands=None if landed else skip_until)
                        pending, landed = None, True
                    if info.duration <= 0 and lap_frames:  # the header gave none: learn it
                        info.duration = last + step
                    if self.loop and lap_frames and info.duration > 0:
                        lap, lap_frames, stamp = lap + 1, 0, None
                        frames = self._seek(0.0)
                        continue
                    frames = None  # spent: the next seek can't decode on from it
                    with self.cond:
                        if self.seek_to is None and later is None:
                            self.done = True
                            self.cond.notify_all()
                    continue
                # A raw stream (.h264) has no timestamps: its frames come at the frame rate.
                at = frame.time
                if at is None:
                    at = info.start if stamp is None else stamp + info.period
                stamp = at
                lap_frames += 1
                position = lap * info.duration + (at - info.start)
                step, last = position - last, position
                if frame.key_frame:
                    if key_at is not None and position > key_at:
                        gop = max(gop, position - key_at)
                    key_at = position
                wanted = self.wanted
                # The frame before is skipped, not converted, when this one already
                # replaces it: at or before a seek's target, or the time shown. Behind the
                # time shown, it still goes in an empty ring: the newest frame to show.
                fresh = None  # the landing, if this frame lands the seek: kept as ``landing``
                if pending is not None and position > skip_until + info.eps:
                    if position > wanted + info.eps or not self.ring:
                        item = self._push(*pending, lands=None if landed else skip_until)
                        fresh = None if landed else item
                        landed = True
                landing, pending = fresh, (position, frame)
                # Fallen behind by more than a second, with a keyframe in between: seek
                # ahead to the time shown rather than decode every frame up to it. Not
                # with a seek waiting: the main thread sets it before ``wanted``.
                if (
                    catch_up
                    and self.seek_to is None
                    and later is None
                    and position >= skip_until
                    and key_at is not None
                    and gop > 0
                    and wanted - position > _CATCH_UP
                    and wanted > key_at + gop
                ):
                    to_lap = int(wanted // info.duration) if self.loop and info.duration > 0 else 0
                    try:
                        frames = self._seek(wanted - to_lap * info.duration, reopen=False)
                    except RuntimeError:
                        catch_up = False  # it can't seek: decode on
                        continue
                    skip_until, pending, lap, lap_frames = wanted, None, to_lap, 0
                    key_at = stamp = landing = None  # a new seek: no landing yet
                    landed = False
        except Exception as error:
            with self.cond:
                self.error = error
                self.done = True
                self.cond.notify_all()
        finally:
            self._container.close()


class _Info:
    """What a video file says about itself, read once when it opens.

    ``duration`` is 0.0 while unknown (a raw stream, a browser recording), and set by the
    decoder when it reaches the end. ``turns`` is the quarter turns counterclockwise that
    show the frames upright (a phone's portrait video); ``width`` and ``height`` are the
    upright size.
    """

    def __init__(self, stream: Any, container: Any, first: Any) -> None:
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
        rate = stream.guessed_rate or stream.average_rate
        self.period = 1 / float(rate) if rate else 1 / 30  # seconds a frame lasts
        self.eps = min(_EPS, self.period / 4)  # slack for comparing times, under a frame
        self.turns = round((first.rotation if first is not None else 0) / 90) % 4
        width, height = int(stream.codec_context.width), int(stream.codec_context.height)
        self.width, self.height = (height, width) if self.turns % 2 else (width, height)


def _open_video(path: str) -> tuple[Any, Any]:
    """Opens ``path`` for decoding, on VideoToolbox if it opens, in software if not."""
    av = _av()
    try:
        from av.codec.hwaccel import HWAccel  # pyright: ignore[reportMissingImports]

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
    skips video frames instead of slowing the video down. A worker thread decodes a few
    frames ahead, and reading the frame never waits for it: when it falls behind (after a
    seek, or on a file too heavy to decode in real time) the newest frame it has decoded
    shows until it catches up, and a decoder more than a second behind skips ahead. Only
    the first read after opening the file waits, briefly, for its frame; after a seek the
    frame before stays up until the new one is decoded.
    Under ``kiln.testing.pinned_clock`` reading waits for the exact frame instead, so
    the same frame shows on every run.

    ``draw``, ``texture`` and ``pixels`` show the same frame all through a clock frame,
    and the texture is uploaded at most once per frame, on first use: no ``update`` call
    is needed.

    Rotation metadata is honoured: a phone's portrait video shows upright, and
    ``width`` and ``height`` are its upright size.

    A raw stream such as ``.h264`` has no index to seek in. It loops, seeks and replays
    after ``stop()`` by decoding from the start, which is slow on a long file. A pipe or
    a URL that can't seek plays once; looping, seeking or replaying it raises.

    **Playback.**

    | Member | What it does |
    |---|---|
    | ``play()``, ``pause()``, ``stop()`` | ``stop`` pauses and goes back to the start. |
    | ``time`` | Seconds from the start. Set it to seek: ``video.time = 1.5``. |
    | ``speed`` | 1.0 is real time; 2.0 doubles it, 0.5 halves it. |
    | ``loop`` | True starts again at the end; False stops on the last frame. |
    | ``duration``, ``width``, ``height`` | The length in seconds and the size in pixels. |
    | ``playing``, ``ended`` | Moving; reached the end (not looping). |
    | ``new_frame`` | True in the frame where a new picture appears, else False. |

    Setting ``time`` to where the video already is does nothing, so a slider that writes
    it every frame is fine.

    **Pixels elsewhere.** ``pixels`` is a read-only ``(h, w, 4)`` uint8 RGBA array that
    goes to other libraries without a conversion step, one line each (the libraries are
    yours to install):

        bgr = cv2.cvtColor(video.pixels, cv2.COLOR_RGBA2BGR)  # OpenCV wants BGR
        t = torch.from_numpy(video.pixels.copy())  # PyTorch; a copy, as it is read-only
        x = mx.array(video.pixels)  # MLX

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
        try:
            frames = container.decode(stream)
            first = next(frames, None)  # its rotation says which way up the video is
        except Exception:
            container.close()
            raise
        self._info = _Info(stream, container, first)
        self._time = 0.0
        self._lap = 0  # loops completed since the last seek
        self._speed = 1.0
        self._loop = False
        self._playing = False
        self._ended = False
        self._frame = _state.frame_num  # the clock frame ``time`` was last moved on in
        self._dirty = True  # the frame shown may not be the exact one for ``time`` yet
        self._picked = -1  # the clock frame the frame shown was last picked in
        self._first = True  # the time changed (an open, a seek): pick again, even in this frame
        self._seeked = False  # a seek since: the frame shown is stale
        self._target = 0.0  # the time of the last seek
        # The frame shown is the one for every position from ``_shown_at`` to ``_exact_to``
        # (the last exact pick's), or None: not known.
        self._shown_at: float | None = None
        self._exact_to: float | None = None
        # The furthest position read since the last seek: frames up to it may be dropped.
        self._reach = 0.0
        self._decoder: _Decoder | None = None
        self._start_decoder(container, stream, (frames, first))
        _register(self)

    def __repr__(self) -> str:
        state = "playing" if self._playing else "ended" if self._ended else "paused"
        return (
            f"<Video {self._path!r} {self.width}x{self.height}, "
            f"{self._time:.2f}/{self._info.duration:.2f} s, {state}>"
        )

    def _start_decoder(
        self, container: Any, stream: Any, start: tuple[Any, Any] | None = None
    ) -> _Decoder:
        self._lap = 0
        self._first = True
        self._shown_at = self._exact_to = None
        self._reach = self._time
        if start is None and self._time <= 0.0:
            start = (container.decode(stream), None)  # at the start already: no seek
        decoder = _Decoder(container, stream, self._info, self._time, self._loop, start, self._path)
        self._decoder = decoder
        self._finalizer = weakref.finalize(self, decoder.stop)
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
        eps = self._info.eps
        return self._lap * d + (min(self._time, d - 2 * eps) if d > 0 else self._time)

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
        d, eps = self._info.duration, self._info.eps
        if d <= 0 or self._time < d - eps:  # an unknown duration ends with the decoder
            return
        if self._loop and d > 0:
            laps, self._time = divmod(self._time + eps, d)
            self._time = max(self._time - eps, 0.0)
            self._lap += int(laps)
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
        if decoder is None or self._seeked:  # a seek's frame yet to show is never dropped
            return
        position, eps = self._position(), self._info.eps
        decoder.wanted = position
        self._reach = max(self._reach, position)
        with decoder.cond:
            ring = decoder.ring
            if len(ring) >= 2 and ring[1][0] <= position + eps:
                while len(ring) >= 2 and ring[1][0] <= position + eps:
                    ring.popleft()
                decoder.cond.notify_all()

    def _sync(self) -> None:
        self._advance()
        # Picked at most once per clock frame, so draw, texture and pixels agree, except
        # right after a seek; picked again in later frames until the exact frame shows.
        if self._first or self._rgba is None or (self._dirty and self._picked != _state.frame_num):
            self._pick()

    def _pick(self) -> None:
        """Shows the last frame decoded at or before the position.

        Under a pinned clock it waits for the exact frame: the one at or before the
        position, with a later frame (or the end of the file) decoded behind it. Live,
        it waits only while nothing has been shown yet (after an open), and briefly;
        otherwise it shows the newest frame decoded so far, or keeps the one shown, and
        leaves the frame dirty, to pick again in the next clock frame.
        """
        decoder = self._running()
        position, eps = self._position(), self._info.eps
        at, to = self._shown_at, self._exact_to
        if position < self._reach - eps and not (
            at is not None and to is not None and at - eps <= position <= to + eps
        ):
            # Behind frames the reads may have dropped (a time set back, then played on
            # slower), and not proven to be the frame shown: seek, so none is missing.
            self._seek(self._time)
            position = self._position()
        decoder.wanted = position
        self._reach = max(self._reach, position)
        pinned = _state.clock_pinned is not None
        # Live, it waits only while there is nothing to show: after a seek the frame
        # before stays up until the new one is decoded.
        wait = _PINNED_WAIT if pinned else _FIRST_WAIT if self._rgba is None else 0.0
        self._first = False
        self._picked = _state.frame_num
        shown: tuple[float, np.ndarray] | None = None
        # With nothing to show (the first read, or a seek), the first frame decoded shows
        # even if it starts after the position.
        anything = self._rgba is None or self._seeked
        # At the target of the last seek, its landing frame is the exact one. Seeks and
        # ``landed_at`` are positions in lap 0: a looped position never matches one.
        at_target = self._lap == 0 and abs(position - self._target) <= eps
        deadline = time.monotonic() + wait
        with decoder.cond:
            ring = decoder.ring
            while True:
                while ring and (ring[0][0] <= position + eps or (anything and shown is None)):
                    shown = ring.popleft()
                decoder.cond.notify_all()
                # Exact once a later frame is decoded (or the file ends): only then is the
                # frame shown the last one at or before the position. Or once the frame
                # shown is the landing of the seek to the position: frames after it in the
                # ring come after the target. A landing is popped in the same pass that
                # sees ``landed_at`` set, so it is ``shown``. It must not lie past the
                # target: the first frame decoded after a seek can (a stream whose first
                # timestamp is past 0, leading pictures of an open GOP).
                landed = decoder.landed_at
                exact = (
                    bool(ring)
                    or decoder.done
                    or (
                        at_target
                        and shown is not None
                        and shown[0] <= position + eps
                        and landed is not None
                        and abs(landed - position) <= eps
                    )
                )
                remaining = deadline - time.monotonic()
                if exact or (shown is not None and not pinned) or remaining <= 0:
                    break
                decoder.cond.wait(remaining)
            if pinned and not exact and shown is not None:
                ring.appendleft(shown)  # not shown: it may not be the frame for the position
        if decoder.error is not None:
            raise RuntimeError(
                f"Video {self._path!r}: decoding failed: {decoder.error}"
            ) from decoder.error
        if pinned and not exact:
            self._picked = -1  # a read again in this frame waits again
            raise TimeoutError(
                f"Video {self._path!r}: the decoder didn't reach {position:.3f} s within "
                f"{_PINNED_WAIT:g} s"
            )
        if shown is not None:
            self._seeked = False
            self._shown_at = shown[0]
            self._show(shown[1])
        self._dirty = not exact
        at = self._shown_at
        self._exact_to = position if exact and at is not None and at <= position + eps else None

    def _seek(self, at: float) -> None:
        """Shows the frame at ``at`` seconds from the next read on."""
        decoder = self._decoder
        self._time = self._target = self._reach = at
        self._lap = 0
        self._ended = False
        self._dirty = self._first = True
        self._shown_at = self._exact_to = None
        if decoder is not None:
            with decoder.cond:
                ring = decoder.ring
                if self._seeked and ring:  # the last seek landed unread: show it first
                    self._show(ring.popleft()[1])
                decoder.seek_to = at
                decoder.wanted = at
                decoder.ring.clear()
                decoder.done = False
                decoder.cond.notify_all()
        self._seeked = True

    def _end_run(self, wait: bool = True) -> threading.Thread | None:
        self._playing = False
        self._frame = self._picked = -1
        self._forget_worker()
        decoder, self._decoder = self._decoder, None
        if decoder is None:
            return None
        decoder.stop(wait)
        return decoder.thread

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

        A seek lands on the exact frame, decoding on from the keyframe before it. Reading
        doesn't wait for it: the frame before stays up until it is decoded. A step forward
        of up to a second decodes on from where the decoder is, as playing does, and
        setting the time it already has does nothing, so setting ``time`` every frame
        (scrubbing, a slider) never makes the decoder start again from the keyframe.
        Under ``kiln.testing.pinned_clock`` any other new time (a step back) is a seek,
        and reading waits for the exact frame, so a render shows the same frames on every
        run.

        Raises:
            ValueError: If the time set is inf or nan.
        """
        self._advance()
        return self._time

    @time.setter
    def time(self, seconds: float) -> None:
        seconds = float(seconds)
        if not math.isfinite(seconds):
            raise ValueError(f"Video.time needs a finite number, got {seconds}")
        self._advance()  # this frame's step is taken, so it doesn't move the new time on
        d = self._info.duration
        at = min(max(seconds, 0.0), d) if d > 0 else max(seconds, 0.0)
        eps, now = self._info.eps, self._position()
        if not self._ended and abs(at - self._time) <= eps:
            return  # the same time: a slider held still
        position = self._lap * d + (min(at, d - 2 * eps) if d > 0 else at)
        shown_at, exact_to = self._shown_at, self._exact_to
        # No seek back to a keyframe where the decoder can go on from where it is. At the
        # end the decoder is done and its frames spent: always a seek.
        if self._ended or not (
            # The target of the seek under way (playing moved the time on since).
            (self._seeked and self._lap == 0 and abs(at - self._target) <= eps)
            # A step forward, as playing makes, past every frame the reads may have dropped.
            or max(now, self._reach) - eps <= position <= now + _CATCH_UP
            # The frame shown is this time's (a slider held still while it plays). Playing
            # on from there may need frames already dropped: ``_pick`` seeks then.
            or (
                exact_to is not None
                and shown_at is not None
                and shown_at - eps <= position <= exact_to + eps
            )
        ):
            self._seek(at)
            return
        self._time = at
        self._dirty = self._first = True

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
        if not self._loop and self._lap > 0:
            # Positions of a later lap: the decoder may stop at the end of the file before
            # them. Back to lap 0, where the frames come from wherever the decoder is.
            self._seek(self._time)

    @property
    def duration(self) -> float:
        """The length in seconds, as the file gives it.

        0.0 while unknown: a file whose header doesn't say (a raw ``.h264`` stream, some
        browser recordings) plays until its last frame, and its duration is known from
        then on.
        """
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
        """Width in pixels, upright (after the file's rotation)."""
        return self._info.width

    @property
    def height(self) -> int:
        """Height in pixels, upright (after the file's rotation)."""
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
        if not frames:
            return None
        rgba = frames[-1].to_ndarray(format="rgba")
        rgba.flags.writeable = False
        return rgba

    def close(self) -> None:
        self._container.close()


def _camera_names() -> list[str]:
    """The cameras' names, in the order the system lists them, screens left out.

    FFmpeg's avfoundation input logs its devices when opened with ``list_devices``, as
    ``av.enumerate_input_devices`` does; opening it with ``av.open`` lets go of the GIL,
    where PyAV's own listing holds it (about half a second the first time), which would
    stall the sketch while a Webcam's worker lists the cameras.

    ``KILN_CAMERA=none`` in the environment lists no cameras, without touching the system
    (tests and docs renders set it so that no run opens a real camera; any other value
    is not looked at here).
    """
    if os.environ.get("KILN_CAMERA") == "none":
        return []
    av = _av()
    # PyAV drops a log line equal to the one before it, from any thread: two listings
    # at once would lose lines to each other. (Not held by camera opens, which can hang.)
    with _listing, _ffmpeg_log(av.logging.INFO) as logs:
        try:
            av.open("", format="avfoundation", options={"list_devices": "true"}).close()
        except OSError:
            pass  # the listing ends the open with an error, by design
    names: list[str] = []
    video = False
    for _, _, text in logs:
        text = text.strip()
        if text.endswith("devices:"):
            video = "video devices" in text.lower()
        elif video and (match := re.match(r"\[\d+\] (.+)", text)):
            if not match[1].startswith("Capture screen"):  # the screen, not a camera
                names.append(match[1])
    return names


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
    """Opens the camera ``device`` (on the worker thread: it can hang).

    A failed open's error carries FFmpeg's own explanation, such as the sizes and frame
    rates the camera supports.
    """
    av = _av()
    name = _find_camera(device, _camera_names())
    options = {
        "video_size": f"{size[0]}x{size[1]}",
        "framerate": f"{fps:g}",
        "pixel_format": "nv12",
    }
    with _ffmpeg_log(av.logging.ERROR) as logs:
        try:
            container = av.open(name, format="avfoundation", options=options)
        except OSError as error:
            said = "\n".join(
                text.rstrip()
                for level, _, text in logs
                if level <= av.logging.ERROR and text.strip()
            )
            if not said:
                raise
            raise RuntimeError(
                f"Webcam: couldn't open camera {name!r}: {error}\nFFmpeg says:\n{said}"
            ) from error
    return _AvCamera(container, name)


class _Capture:
    """A Webcam's worker thread: opens the camera, then keeps its newest frame in ``slot``.

    The main thread reads ``slot`` (``(count, rgba)``, replaced whole, never edited),
    ``name``, ``opened``, ``opened_at``, ``error`` and ``black``; the worker writes them
    and nothing else.
    """

    def __init__(self, device: str | int | None, size: tuple[int, int], fps: float) -> None:
        self.slot: tuple[int, np.ndarray] | None = None
        self.name: str | None = None
        self.opened = False
        self.opened_at = 0.0  # time.monotonic() when the camera opened
        self.error: BaseException | None = None
        self.black = False  # the first frames were all black
        self.started = time.monotonic()
        self._stopping = threading.Event()
        self._source: Any = None
        self._device, self._size, self._fps = device, size, fps
        self.thread = threading.Thread(target=self._run, name="kiln-webcam", daemon=True)
        self.thread.start()

    def stop(self, wait: bool = True) -> None:
        """Stops the worker (it closes the camera), and waits for it unless told not to.

        A worker stuck opening the camera can't be stopped; it closes the camera if the
        open ever returns. A worker blocked in a read is told to give it up when the camera
        has an ``interrupt()`` (the FFmpeg camera has none, so it ends when the read returns).
        """
        self._stopping.set()
        self.slot = None
        interrupt = getattr(self._source, "interrupt", None)
        if interrupt is not None:
            try:
                interrupt()
            except Exception:  # a camera that can't be interrupted just ends later
                pass
        if wait:
            _join(self.thread)

    def _run(self) -> None:
        try:
            source = _open_camera(self._device, self._size, self._fps)
        except Exception as error:
            self.error = error
            return
        self._source = source
        try:
            if self._stopping.is_set():
                return
            self.name = source.name
            self.opened_at = time.monotonic()
            self.opened = True
            count = dark = 0
            while not self._stopping.is_set():
                rgba = source.read()
                if rgba is None:
                    self._stopping.wait(_RETRY)
                    continue
                rgba.flags.writeable = False
                count += 1
                if count <= _BLACK_FRAMES:
                    dark += int(rgba[::8, ::8, :3].max()) <= _BLACK
                    self.black = count == dark == _BLACK_FRAMES
                self.slot = (count, rgba)
        except Exception as error:
            self.error = error
        finally:
            self._source = None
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
    draws nothing and ``pixels`` is empty. A camera that doesn't open within 10 seconds,
    or sends no frame in the 10 seconds after, raises a TimeoutError at the next read.
    The worker keeps only the newest frame, so a slow ``draw`` skips frames instead of
    falling behind. ``new_frame`` says when one has arrived. Screen capture devices are
    not cameras, and are left out.

    macOS asks for camera permission for the app running Python (Terminal, iTerm, VS
    Code), not for Python. A denied permission gives black frames instead of an error,
    as do a covered lens and a closed privacy shutter, so a camera whose first frames are
    all black warns, saying where to allow it.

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
        self._stuck: threading.Thread | None = None  # an ended worker that has not let go yet
        self._stuck_until: float | None = None  # when reads stop waiting for it
        self._running()

    def __repr__(self) -> str:
        name = self.device if self.device is not None else self._device
        return f"<Webcam {name!r} {self.width}x{self.height}>"

    @staticmethod
    def list_devices() -> list[str]:
        """The names of the cameras, in the order the system lists them.

        A name, or part of one, is what ``Webcam(device)`` takes. Screen capture devices
        are left out. With ``KILN_CAMERA=none`` in the environment the list is empty and
        no camera is touched: set it for tests and scripted renders, so they never open
        the real camera. A ``Webcam`` made anyway raises "no camera found" at its first
        read.

        Raises:
            ImportError: The "video" extra is not installed.
        """
        return _camera_names()

    def _running(self) -> _Capture:
        """The worker, started again if the run that had it ended."""
        capture = self._capture
        if capture is None:
            stuck = self._stuck
            if stuck is not None:  # never two owners of one camera
                if stuck is not threading.current_thread():
                    now = time.monotonic()
                    if self._stuck_until is None:  # wait once; later reads only check
                        self._stuck_until = now + _REOPEN_WAIT
                    stuck.join(max(0.0, self._stuck_until - now))
                if stuck.is_alive():
                    raise RuntimeError(
                        "Webcam: the camera is still held by the worker of the run that ended "
                        "(blocked opening or reading); it can open again once that returns"
                    )
                self._stuck = self._stuck_until = None
            capture = _Capture(self._device, self._size, self._fps)
            self._capture = capture
            self._finalizer = weakref.finalize(self, capture.stop, False)
            _register(self)
        return capture

    def _sync(self) -> None:
        if self._failed is not None:
            raise self._failed
        capture = self._running()
        if capture.error is not None:
            error = capture.error
            if capture.opened:  # it opened, then failed: unplugged, or taken by another app
                error = RuntimeError(
                    f"Webcam: camera {capture.name!r} stopped sending frames (unplugged?): {error}"
                )
                error.__cause__ = capture.error
            elif not isinstance(error, (ValueError, RuntimeError)):
                error = RuntimeError(f"Webcam: couldn't open camera {self._asked}: {error}")
                error.__cause__ = capture.error
            self._fail(error)
        now = time.monotonic()
        if not capture.opened and now - capture.started > _OPEN_TIMEOUT:
            self._fail(
                TimeoutError(
                    f"Webcam: camera {self._asked} didn't open within {_OPEN_TIMEOUT:g} s; "
                    "it may be in use by another app or unavailable (a closed laptop lid "
                    "turns the built-in camera off). Webcam.list_devices() lists the cameras."
                )
            )
        if capture.opened and capture.slot is None and now - capture.opened_at > _OPEN_TIMEOUT:
            self._fail(
                TimeoutError(
                    f"Webcam: camera {capture.name!r} opened but sent no frame within "
                    f"{_OPEN_TIMEOUT:g} s; it may be in use by another app, or asleep"
                )
            )
        n = _state.frame_num
        if self._frame == n:
            return
        self._frame = n
        if capture.black and not self._warned:
            self._warned = True
            warnings.warn(
                f"Webcam: camera {capture.name!r} sends only black frames: its lens may "
                f"be covered or its privacy shutter closed, or {_PERMISSION}",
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
        self._forget_worker()
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.stop(wait=False)
            self._stuck, self._stuck_until = capture.thread, None
        raise error

    def _end_run(self, wait: bool = True) -> threading.Thread | None:
        self._frame = -1
        self._forget_worker()
        capture, self._capture = self._capture, None
        if capture is None:
            return None
        capture.stop(wait)
        self._stuck = capture.thread if capture.thread.is_alive() else None
        self._stuck_until = None
        return capture.thread

    def release(self) -> None:
        """Stops the worker thread, closes the camera and frees the texture.

        Draws of it made earlier in the frame are kept. Reading a frame afterwards opens
        the camera again, also after an error, unless the old worker is stuck opening or
        reading and still holds the camera: the read then raises RuntimeError until it lets go.
        """
        self._end_run()
        self._failed = None
        self._rgba = self._uploaded = None
        self._texture.release()

    @property
    def device(self) -> str | None:
        """The name of the camera opened, or None until it has opened."""
        capture = self._capture
        return None if capture is None else capture.name

    @property
    def blind(self) -> bool:
        """Whether the camera's first 60 frames (about two seconds) were all black.

        What a denied permission, a closed privacy shutter or a covered lens gives: the
        same check as the warning. False until 60 frames have arrived, and for a camera
        that showed any light in them; once True it stays True until the camera opens
        again, even if the shutter opens later. A sketch can fall back to something else
        (the mouse) when it is True.

        Raises:
            RuntimeError, TimeoutError: As reading ``pixels`` does, when the camera fails.
        """
        self._sync()
        capture = self._capture
        return capture is not None and capture.black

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
