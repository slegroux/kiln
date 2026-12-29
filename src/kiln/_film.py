"""``kiln.film``: a sketch rendered to a video file, with its sound.

The window, the clock and the sound are the ones tests use: a hidden window, a pinned clock
(``kiln.testing.pinned_clock``) and the offline sound engine (``kiln.sound.offline``), so a
film is the same every time and never drops a frame. PyAV, from the "video" extra, encodes;
it is imported when ``film`` is called.
"""

import contextlib
import itertools
import math
import os
import sys
from fractions import Fraction
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from kiln import _state
from kiln._window import GlfwWindow, _require_main_thread
from kiln.app import App, check_sketch, start_values
from kiln.video import _av

_WARM = 1.0  # seconds drawn, and not kept, before a film that starts part way
_FILE_RATE = 48000  # samples a second of the film's sound, when it comes from a file
_AAC_FRAME = 1024  # samples in one packet of AAC


class _FileSound:
    """A sound file, read from ``skip`` samples in (or after ``-skip`` samples of silence)."""

    def __init__(self, path: Path, skip: int) -> None:
        av = _av()
        self._file = av.open(str(path))
        if not self._file.streams.audio:
            self._file.close()
            raise ValueError(f"{path} has no sound in it")
        # One channel stays one here, and is copied to both sides in _read: the resampler would
        # turn it down by 3 dB on the way.
        self._mono = self._file.streams.audio[0].codec_context.channels == 1
        self._resampler = av.AudioResampler("fltp", "mono" if self._mono else "stereo", _FILE_RATE)
        self._chunks = self._read()
        self._left = np.zeros((max(-skip, 0), 2), np.float32)
        while skip > 0:
            chunk = next(self._chunks, None)
            if chunk is None:
                break
            self._left = chunk[skip:]
            skip -= len(chunk)

    def _read(self):
        for frame in itertools.chain(self._file.decode(audio=0), [None]):  # None: what is left
            for part in self._resampler.resample(frame):
                samples = part.to_ndarray().T
                yield np.repeat(samples, 2, axis=1) if self._mono else samples

    def take(self, count: int) -> np.ndarray:
        """The next ``count`` samples, (count, 2); silence once the file is over."""
        parts, have = [self._left], len(self._left)
        while have < count:
            chunk = next(self._chunks, None)
            if chunk is None:
                chunk = np.zeros((count - have, 2), np.float32)
            parts.append(chunk)
            have += len(chunk)
        samples = np.concatenate(parts)
        self._left = samples[count:]
        return samples[:count]

    def close(self) -> None:
        self._file.close()


def _render_sound(count: int, rate: int) -> np.ndarray:
    """The next ``count`` samples the sketch's own instruments make, (count, 2)."""
    from kiln.sound import _shared, offline

    try:
        _shared.require_sound_extra()
    except ImportError:  # nothing can have made a sound
        return np.zeros((count, 2), np.float32)
    out = offline.render(count / rate)
    return out[:, :2] if out.shape[1] >= 2 else np.repeat(out, 2, axis=1)


class _Encoder:
    """An .mp4 being written: H.264 pictures and AAC sound, fed one frame's worth at a time."""

    def __init__(self, path: Path, width: int, height: int, fps: int, rate: int) -> None:
        self._av = av = _av()
        self._out = av.open(str(path), "w", format="mp4", options={"movflags": "faststart"})
        self._video: Any = self._out.add_stream("libx264", rate=fps, options={"crf": "18"})
        self._video.width, self._video.height = width, height
        self._video.pix_fmt = "yuv420p"
        # BT.709, in the file's tags as in the pixels: players guess it from the size otherwise,
        # and a small film's colours would shift.
        self._709 = av.video.reformatter.Colorspace.ITU709
        self._limited = av.video.reformatter.ColorRange.MPEG
        context = self._video.codec_context
        context.color_primaries = context.color_trc = context.colorspace = 1
        context.color_range = int(self._limited)
        self._audio: Any = self._out.add_stream("aac", rate=rate, layout="stereo")
        self._audio.bit_rate = 256_000
        self._waiting = av.AudioFifo()
        self._rate, self._fps = rate, fps
        self.frames = self._samples = 0

    def write(self, pixels: np.ndarray, sound: np.ndarray) -> None:
        rgb = np.ascontiguousarray(pixels[..., :3])
        frame = self._av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(
            format="yuv420p", dst_colorspace=self._709, dst_color_range=self._limited
        )
        frame.pts, frame.time_base = self.frames, Fraction(1, self._fps)
        self._out.mux(self._video.encode(frame))
        self.frames += 1
        if len(sound):
            planes = np.ascontiguousarray(np.clip(sound, -1.0, 1.0).T, dtype=np.float32)
            block = self._av.AudioFrame.from_ndarray(planes, format="fltp", layout="stereo")
            block.sample_rate, block.pts = self._rate, self._samples
            block.time_base = Fraction(1, self._rate)
            self._samples += len(sound)
            self._waiting.write(block)
        self._encode_sound(partial=False)

    def _encode_sound(self, *, partial: bool) -> None:
        while (block := self._waiting.read(_AAC_FRAME, partial=partial)) is not None:
            self._out.mux(self._audio.encode(block))

    def finish(self) -> None:
        self._out.mux(self._video.encode(None))
        self._encode_sound(partial=True)
        self._out.mux(self._audio.encode(None))
        self._out.close()

    def abandon(self) -> None:
        with contextlib.suppress(Exception):  # its trailer may not write; the file goes anyway
            self._out.close()


@contextlib.contextmanager
def _offline_sound():
    """No instrument opens the audio device in the block, and one already open is closed."""
    before = os.environ.get("KILN_AUDIO")
    os.environ["KILN_AUDIO"] = "offline"
    try:
        from kiln.sound import SoundStream, offline

        SoundStream().close()
        offline.reset()
        with offline.rendering():
            yield
    finally:
        if before is None:
            del os.environ["KILN_AUDIO"]
        else:
            os.environ["KILN_AUDIO"] = before


def film(
    app: App,
    path: str | PathLike,
    seconds: float,
    size: tuple[int, int] = (1920, 1080),
    *,
    sound: str | PathLike | None = None,
    sound_at: float = 0.0,
    start: float = 0.0,
    fade: float = 0.0,
    fps: int = 60,
    pixel_ratio: float = 1.0,
) -> None:
    """Films a sketch: runs it for ``seconds`` and writes an .mp4 with its sound.

    Every frame is drawn, however long it takes, so a scene too heavy to run live still
    makes a smooth film, and a light one is filmed faster than it plays::

        kiln.film(Show(), "show.mp4", seconds=90)                       # with the sound Kiln makes
        kiln.film(Show(), "show.mp4", seconds=90, sound="song.wav")     # with a sound file

    No window shows and nothing is heard meanwhile. The clock is pinned to ``fps``
    (``kiln.testing.pinned_clock``), so filming twice gives the same film. A sketch that
    follows Ableton Live films a recording of it: make its set with
    ``kiln.live.Set.replay("take.jsonl")`` and give Live's export of the song as ``sound``.

    Without ``sound`` the film has what the sketch's own instruments play, silence if it has
    none. Start notes and sequencers in ``setup`` or ``update``: the sound begins from
    silence, so one started before ``film`` is called stops. If the audio device is open it is
    closed, and opens again with the next instrument you make.

    To film one part, give its ``start``: the sketch still runs from its beginning, so
    everything is where it would be, but it is not drawn until a second before ``start``, which
    is much quicker. What a sketch works out in ``draw``, or gathers in an ``Fbo`` for longer
    than that second, differs from the whole film there.

    The Gui is left out. A sketch that calls ``kiln.exit()`` ends the film there. Needs the
    "video" extra: ``pip install "kiln-gl[video]"``.

    Args:
        app: The sketch to film.
        path: The file to write, ending in .mp4; replaced if it exists, once the film is whole.
        seconds: How long the film is, in seconds.
        size: The window's size in points, (width, height).
        sound: A sound file to use in place of the sketch's own sound (WAV, AIFF, FLAC, MP3...).
        sound_at: When in the sketch's time, in seconds, the sound file starts. Below 0 its
            beginning is cut. It stays lined up whatever ``start`` is.
        start: When in the sketch's time, in seconds, the film starts.
        fade: Seconds the picture and the sound take to fade out at the film's end, to black
            and silence.
        fps: Frames per second.
        pixel_ratio: Pixels per point, as in ``kiln.testing.render_frames``: 2 films a
            960 x 540 sketch at 1920 x 1080.

    Raises:
        TypeError: ``app`` is not a sketch: its class, say, without the ``()``.
        ImportError: The "video" extra is not installed.
        FileNotFoundError: There is no ``sound`` file, or no folder to write ``path`` in.
        ValueError: ``path`` does not end in .mp4, ``sound`` has no sound in it, the picture's
            width or height is odd in pixels, or a number is out of range.
        RuntimeError: Called off the main thread or while a sketch runs, no OpenGL 4.1 context
            is available, or the sketch ended before ``start``.

    See also: ``kiln.live.Set.replay``, ``kiln.testing.render_frames``, ``save_screen``.
    """
    check_sketch(app, "kiln.film")
    _av()
    _require_main_thread()
    if _state.window is not None:
        raise RuntimeError("a sketch is running: call kiln.film outside it, in place of kiln.run")
    path = Path(path)
    if path.suffix.lower() != ".mp4":
        raise ValueError(f"film writes an .mp4, got {str(path)!r}")
    if not path.parent.is_dir():
        raise FileNotFoundError(f"there is no folder {str(path.parent)!r} to write the film in")
    if not (math.isfinite(seconds) and seconds > 0):
        raise ValueError(f"seconds is how long the film is, above 0, got {seconds!r}")
    if not (math.isfinite(start) and start >= 0):
        raise ValueError(f"start is a time in seconds, 0 or more, got {start!r}")
    if not (math.isfinite(fade) and fade >= 0):
        raise ValueError(f"fade is a time in seconds, 0 or more, got {fade!r}")
    if not math.isfinite(sound_at):
        raise ValueError(f"sound_at is a time in seconds, got {sound_at!r}")
    if fps < 1:
        raise ValueError(f"fps is at least 1, got {fps!r}")
    width, height = (round(side * pixel_ratio) for side in size)
    if width < 2 or height < 2 or width % 2 or height % 2:
        raise ValueError(f"an .mp4 needs an even width and height, got {width} x {height} pixels")
    if sound is not None and not Path(sound).is_file():
        raise FileNotFoundError(f"there is no sound file {str(sound)!r}")

    first = round(start * fps)  # the film's first frame, in the sketch's frames
    total = first + max(round(seconds * fps), 1)
    part = path.with_name(path.name + ".part")  # a film cut short leaves no broken .mp4
    recorded = None
    encoder = None
    count = 0

    def on_frame(pixels: np.ndarray | None = None) -> None:
        nonlocal encoder, count
        rate = int(sys.modules["kiln.sound"].SoundStream().sample_rate)
        # Kiln's sound is rendered even when a file replaces it: sequencers and the heard clock,
        # which a drawing may follow, move only as it is.
        own = _render_sound(round((count + 1) * rate / fps) - round(count * rate / fps), rate)
        count += 1
        if count <= first:
            return
        assert pixels is not None
        n = count - 1 - first
        if encoder is None:
            encoder = _Encoder(
                part, pixels.shape[1], pixels.shape[0], fps, _FILE_RATE if recorded else rate
            )
        if recorded is not None:
            own = recorded.take(round((n + 1) * _FILE_RATE / fps) - round(n * _FILE_RATE / fps))
        if (left := total - count) < fade * fps:  # frames after this one; the last is black
            pixels = np.rint(pixels * (left / (fade * fps))).astype(np.uint8)
            until = left + 1 - np.arange(len(own)) / max(len(own), 1)  # frames to the film's end
            own = own * np.minimum(until / (fade * fps), 1.0)[:, None]
        encoder.write(pixels, own)

    from kiln.testing import pinned_clock

    try:
        if sound is not None:
            recorded = _FileSound(Path(sound), round((start - sound_at) * _FILE_RATE))
        with pinned_clock(fps), _offline_sound():
            window = GlfwWindow(
                size[0],
                size[1],
                title="kiln-film",
                visible=False,
                vsync=False,
                pixel_ratio=pixel_ratio,
            )
            try:
                start_values(None, None, True, None)
                window.loop(
                    app,
                    frames=total,
                    on_frame=on_frame,
                    mouse=(-1.0, -1.0),
                    undrawn=max(first - round(_WARM * fps), 0),
                )
            finally:
                window.close()
        if encoder is None:
            raise RuntimeError(f"the sketch ended before the film's start, {start} s")
        encoder.finish()
        encoder = None
        os.replace(part, path)
    finally:
        if encoder is not None:
            encoder.abandon()
        if recorded is not None:
            recorded.close()
        part.unlink(missing_ok=True)
