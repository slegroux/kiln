"""Docs helpers: render a Kiln sketch offscreen and show it inline.

Used by the executed code cells in the tutorials, so each cell stays short:

    from _render import clip, still
    still(draw_fn)                  # one frame as a PNG
    clip(MyApp(), frames=60)        # an animation as a looping MP4

A page sets its video defaults once, in its hidden setup cell:
``compact_video("page-name")``. Each animation is then written to ``media/``
next to the page as an H.264 file with a poster frame, and embedded as a
muted, looping ``<video>``; Quarto copies the files with the site.

Every render runs on a pinned clock, so ``kiln.clock.time``,
``Material.time`` and the like depend only on the frame number: the same
page renders to the same bytes every time.

Sound pages record instead (see "Sound" below): ``record``, ``wait``,
``record_app``, ``record_visual`` and ``save_frame``.
"""

import base64
import io
import os
import re
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from IPython.display import HTML, Image, display
from PIL import Image as PILImage

import kiln
from kiln.testing import pinned_clock, render_frames

# clip's settings for the page being rendered (one kernel per page).
_video = {"frames": 60, "fps": 30, "page": None, "count": 0}

STILL_FPS = 60  # the clock `still` pins: frame n is at n / 60 seconds


class _DrawApp(kiln.App):
    """Wraps a plain draw function in an App."""

    def __init__(self, draw_fn):
        self._draw_fn = draw_fn

    def draw(self):
        self._draw_fn()


def _as_app(app_or_draw_fn):
    return app_or_draw_fn if isinstance(app_or_draw_fn, kiln.App) else _DrawApp(app_or_draw_fn)


def _png(pixels: np.ndarray) -> bytes:
    buf = io.BytesIO()
    PILImage.fromarray(pixels, "RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _scaled(frames, width: int | None) -> list:
    """RGBA ``frames`` as RGB images, scaled down (Lanczos) to ``width`` pixels across if wider."""
    images = [PILImage.fromarray(f, "RGBA").convert("RGB") for f in frames]
    if width is not None and width < images[0].width:
        height = round(images[0].height * width / images[0].width)
        images = [im.resize((width, height), PILImage.Resampling.LANCZOS) for im in images]
    return images


def still(
    app_or_draw_fn,
    frames: int = 1,
    size: tuple[int, int] = (400, 300),
    events=(),
    pixel_ratio: float = 1.0,
    with_gui: bool = False,
    jpeg_quality: int | None = None,
    width: int | None = None,
) -> None:
    """Renders an App (or a plain draw function) and displays the last frame as a PNG.

    ``events`` scripts input, as in ``kiln.testing.render_frames``. ``pixel_ratio=2`` renders
    at Retina density and displays at ``size``, for pages where detail matters (images).
    ``with_gui=True`` shows the ``kiln.Gui`` panels too (``render_frames`` leaves them out).
    ``jpeg_quality`` shows a JPEG of that quality instead, for busy full-window frames
    where a PNG would weigh megabytes; ``width`` then scales it down to that many pixels
    across. The clock is pinned at 60 fps (see ``pinned_clock``).
    """
    with pinned_clock(STILL_FPS):
        pixels = render_frames(
            _as_app(app_or_draw_fn),
            frames=frames,
            size=size,
            events=events,
            pixel_ratio=pixel_ratio,
            with_gui=with_gui,
        )
    if jpeg_quality is None:
        display(Image(data=_png(pixels), format="png", width=size[0]))
        return
    (image,) = _scaled([pixels], width)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    display(Image(data=buf.getvalue(), format="jpeg", width=width or size[0]))


def compact_video(page: str, frames: int = 30, fps: int = 15) -> None:
    """Sets this page's video defaults: call it once, in the page's hidden setup cell.

    From then on ``clip`` defaults to ``frames`` frames at ``fps``, and writes
    the n-th animation of the page to ``media/<page>-<n>.mp4`` (with a poster,
    ``media/<page>-<n>.jpg``) next to the page. Commit those files with the page's freeze.
    """
    _video.update(frames=frames, fps=fps, page=page, count=0)


def _encode_mp4(
    images: list, fps: int, path: Path, audio: Path | None = None, crf: int = 25
) -> None:
    """Writes ``images`` (RGB) to ``path`` as H.264, yuv420p, with the index up front.

    Tagged BT.709 so every browser reads the colours the same way, and bit-exact
    (no encoder version, no timestamps) on one thread, so the same frames give
    the same bytes. ``audio``, a sound file, adds an AAC track (mono, 64 kbps),
    cut to the video's length. ``crf`` is x264's quality: higher is smaller and softer.
    """
    width, height = images[0].size
    sound = ["-an"]
    if audio is not None:
        sound = ["-i", str(audio), "-c:a", "aac", "-b:a", "64k", "-ac", "1", "-shortest"]
        sound += ["-flags:a", "+bitexact"]
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        *("-loglevel", "error", "-y"),
        *("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}"),
        *("-framerate", str(fps), "-i", "-", *sound),
        # Even sides (yuv420p needs them), full-range RGB to BT.709 limited-range YUV.
        *("-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=out_color_matrix=bt709:out_range=tv"),
        *("-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryslow", "-crf", str(crf)),
        *("-threads", "1"),
        *("-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"),
        *("-movflags", "+faststart", "-fflags", "+bitexact", "-flags:v", "+bitexact"),
        *("-map_metadata", "-1", str(path)),
    ]
    subprocess.run(command, input=b"".join(im.tobytes() for im in images), check=True)


def _video_frames(frames: int, start: int, every: int) -> tuple[int, range]:
    """How many frames ``clip`` renders, and which of them it records."""
    if frames < 1 or start < 0 or every < 1:
        raise ValueError(
            f"need frames >= 1, start >= 0 and every >= 1, got {frames}, {start}, {every}"
        )
    rendered = start + (frames - 1) * every + 1
    return rendered, range(start, rendered, every)


def clip(
    app_or_draw_fn,
    frames: int | None = None,
    size: tuple[int, int] = (400, 300),
    fps: int | None = None,
    events=(),
    width: int | None = None,
    with_gui: bool = False,
    crf: int = 25,
    start: int = 0,
    every: int = 1,
    poster: str = "middle",
) -> None:
    """Renders ``frames`` frames of an App and displays them as a looping MP4.

    ``frames`` and ``fps`` default to 60 at 30 fps, or to ``compact_video``'s settings.
    The clock is pinned to the playback speed: frame n starts at n / fps seconds (see
    ``pinned_clock``). ``width`` scales the video down to that many pixels across.
    ``with_gui=True`` includes the ``kiln.Gui`` panels, as in ``still``.

    ``crf`` is the H.264 quality (x264's constant rate factor): 25 by default, 28 or 30
    for busy clips that would otherwise weigh too much. ``start`` renders that many
    frames before the video begins, so a clip can end at a later moment (a still's, say).
    ``every=n`` keeps every n-th frame from there, a time-lapse n times faster than real
    time: the clock still runs at ``fps``, so a ``kiln.clock.fixed_steps`` simulation keeps its
    pace. ``events`` count every rendered frame, from 0, the skipped ones included.

    The video is a muted, looping, autoplaying ``<video>`` with a poster frame, the
    shown one before it plays: ``poster="middle"`` (the default) or ``"last"`` (the moment
    the clip ends on, for a gallery piece whose clip ends at its picture). It is written
    to ``media/`` next to the page when the page called ``compact_video``, and embedded
    in the page otherwise or if the file can't be written.
    """
    if poster not in ("middle", "last"):
        raise ValueError(f'poster is "middle" or "last", got {poster!r}')
    frames = _video["frames"] if frames is None else frames
    fps = _video["fps"] if fps is None else fps
    rendered, kept = _video_frames(frames, start, every)
    pixels: list[np.ndarray] = []
    count = [0]

    def keep(frame: np.ndarray) -> None:
        n, count[0] = count[0], count[0] + 1
        if n in kept:
            pixels.append(frame)

    with pinned_clock(fps):
        render_frames(
            _as_app(app_or_draw_fn),
            frames=rendered,
            size=size,
            on_frame=keep,
            events=events,
            with_gui=with_gui,
        )
    images = _scaled(pixels, width)
    frame = images[-1] if poster == "last" else images[len(images) // 2]
    poster_jpeg = io.BytesIO()
    frame.save(poster_jpeg, format="JPEG", quality=80, optimize=True)
    shown, high = images[0].size
    video_src = poster_src = None
    if _video["page"] is not None:
        _video["count"] += 1
        name = f"{_video['page']}-{_video['count']}"
        try:
            # The kernel runs in the page's folder; Quarto says so too.
            folder = Path(os.environ.get("QUARTO_DOCUMENT_PATH", ".")) / "media"
            folder.mkdir(exist_ok=True)
            # Known exception to byte-identical files: gallery's Blue and White pre-paints about
            # 670k translucent lines in one draw, and on this GPU a draw that large changes 1 to
            # 2 levels on about a dozen pixels from run to run, with identical inputs (no Kiln
            # state carries over). x264 turns that into different mp4 bytes. Keep the committed
            # mp4 when the decoded frames are within 2 levels on at most 0.01% of the pixels.
            _encode_mp4(images, fps, folder / f"{name}.mp4", crf=crf)
            (folder / f"{name}.jpg").write_bytes(poster_jpeg.getvalue())
        except OSError:
            pass  # fall back to embedding it
        else:
            video_src, poster_src = f"media/{name}.mp4", f"media/{name}.jpg"
    if video_src is None:
        with tempfile.TemporaryDirectory() as folder:
            _encode_mp4(images, fps, Path(folder) / "clip.mp4", crf=crf)
            data = (Path(folder) / "clip.mp4").read_bytes()
        video_src = "data:video/mp4;base64," + base64.b64encode(data).decode()
        poster_src = "data:image/jpeg;base64," + base64.b64encode(poster_jpeg.getvalue()).decode()
    display(
        HTML(
            f'<video class="kiln-video" width="{shown}" height="{high}" autoplay loop muted '
            f'playsinline preload="metadata" poster="{poster_src}" aria-label="animation" '
            f'style="max-width: 100%; height: auto">'
            f'<source src="{video_src}" type="video/mp4"></video>'
        )
    )


# --- A camera for pages ------------------------------------------------------------


class BlobCamera(kiln.Webcam):
    """A camera that sees a bright blob on a grey wall: a ``kiln.Webcam`` that opens nothing.

    ``path(t)`` gives the blob's centre as fractions of the picture at time ``t`` in
    seconds, or ``None`` for no blob; ``lamp(t)`` adds to the whole picture's brightness.
    A picture comes with every frame of the clock (``new_frame``, ``pixels``), so a page's
    animation is the same on every render; ``picture(t)`` gives the one at time ``t``.
    No camera is opened.
    """

    def __init__(self, path, lamp=lambda t: 0, size=(320, 180)):  # not Webcam's: no device
        kiln.video._Frames.__init__(self)  # the real pixels, new_frame, texture and draw
        self.path, self.lamp, self.size = path, lamp, size
        self._device, self._size, self._capture = None, size, None
        self.rng = np.random.default_rng(3)
        self.yy, self.xx = np.mgrid[0 : size[1], 0 : size[0]]
        self._rgba = self.picture(0.0)
        self.frame = -1

    def picture(self, t: float) -> np.ndarray:
        """The RGBA picture at time ``t``: a grey wall, a blob, a little sensor noise."""
        w, h = self.size
        grey = np.full((h, w), 90.0) + self.lamp(t)
        at = self.path(t)
        if at is not None:
            grey[(self.xx - at[0] * w) ** 2 + (self.yy - at[1] * h) ** 2 < (h / 7) ** 2] = 220.0
        grey += self.rng.integers(-2, 3, grey.shape)
        rgba = np.repeat(np.clip(grey, 0, 255).astype(np.uint8)[..., None], 4, axis=2)
        rgba[..., 3] = 255
        rgba.flags.writeable = False
        return rgba

    def _sync(self) -> None:
        if kiln.clock.frame != self.frame:
            self.frame = kiln.clock.frame
            self._show(self.picture(kiln.clock.time))


# --- Sound -------------------------------------------------------------------------
#
# Sound cells render offline, with the same kernel the audio device runs, and save
# their sound as files beside the page (never base64):
#
#     sound_page("sound")           # once per page: names its files sound-1.mp3, ...
#     with record():                # everything inside is recorded, then shown
#         synth = kiln.Synth()
#         synth.note_on(220)
#         wait(1.0)                 # let a second of sound go by
#     record_app(MyApp(), frames=240)      # a sketch's sound, 1/60 s per frame
#     record_visual(MyApp(), frames=240)   # its animation and its sound, as one MP4
#
# Each recording writes media/<page>-<n>.mp3 (mono, AUDIO_KBPS, at the engine's rate) and a
# waveform or spectrogram PNG (a 64-colour palette), and shows an <audio> player and the
# picture. MP3 plays in every browser and keeps the repository small; where libsndfile
# cannot write MP3, the sound is saved as FLAC instead. Sketches run on the pinned clock,
# as ``clip`` does. soundfile (the docs group) loads on the first recording.
#
# Every page that renders sound must call ``sound_page()``: besides naming the files it
# installs the hook that resets the engine before each cell. Without it a cell's sound
# depends on the cells that ran before it.

# Instruments made on a docs page never open the audio device.
os.environ.setdefault("KILN_AUDIO", "offline")
# ...and no real camera is opened.
os.environ["KILN_CAMERA"] = "none"
# ...and no MIDI port of this machine: pages that use MIDI talk to the fake backend.
os.environ.setdefault("KILN_MIDI_BACKEND", "fake")


def _bring_up_the_window_system_quietly():
    """Initialise GLFW once with file descriptor 2 parked on /dev/null.

    The first window system call on macOS starts AppKit, which may print a one-line notice
    about saved application state (``ApplePersistenceIgnoreState: ...``) straight to the
    process's stderr. Jupyter captures that descriptor, so the line would land in the
    first cell of every page that opens a window, and in its freeze. GLFW's init is
    idempotent, so Kiln's own later call finds it done.
    """
    import glfw

    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        glfw.init()
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


_bring_up_the_window_system_quietly()

_SOUND_MEDIA = Path("media")  # relative to the page: Quarto runs cells in its folder
_sound = {"page": "sound", "count": 0, "clip": None}


def reset_sound(*_) -> None:
    """Puts the offline engine back to silence at sample 0 (``kiln.sound.offline._reset``)."""
    from kiln.sound.offline import _reset

    _reset()


class _Previous(tuple):
    """What ``sound_page`` replaces. A cell that ends with that call shows nothing for it."""

    def _ipython_display_(self) -> None:
        pass


def sound_page(slug: str, count: int = 0) -> tuple[str, int]:
    """Names this page's sound files ``media/<slug>-<n>.mp3``, counting from 1.

    ``count`` is how many files this slug has named already. It returns the slug and count it
    replaces, so a page that gives some of its clips a slug of their own can go back::

        previous = sound_page("gallery-fired")
        ...
        sound_page(*previous)   # the next clip is <old slug>-<old count + 1>, not a second -1

    Also resets the offline engine before every later code cell, so a cell renders the
    same whatever the cells before it played (the sample clock seeds the notes' phases,
    and effect tails and held notes carry over). It runs as an IPython ``pre_run_cell``
    hook, which Quarto's Jupyter kernel fires, and so before a cell's first engine call.
    Instruments, effects and settings made by earlier cells stay. IPython swallows (and
    prints) an exception raised in ``pre_run_cell``, so a failed reset would not stop the
    cell; it can only fail while a live stream runs, which never happens in the docs.
    """
    previous = _Previous((_sound["page"], _sound["count"]))
    _sound["page"] = slug
    _sound["count"] = count
    from IPython import get_ipython

    shell = get_ipython()
    if shell is not None and reset_sound not in shell.events.callbacks["pre_run_cell"]:
        shell.events.register("pre_run_cell", reset_sound)
    return previous


def wait(seconds: float) -> None:
    """Lets ``seconds`` of sound go by: renders it offline into the current recording."""
    from kiln.sound.offline import render

    audio = render(seconds)
    if _sound["clip"] is not None:
        _sound["clip"].append(audio)


@contextmanager
def record(view: str = "waveform", stereo: bool = False):
    """Records the sound made inside the ``with`` block and shows a player and a picture.

    ``view`` is ``"waveform"`` or ``"spectrogram"``. ``stereo`` keeps left and right (for
    clips where the stereo is the point; the waveform then shows both, left on top).
    """
    _sound["clip"] = []
    try:
        yield
    finally:
        clip, _sound["clip"] = _sound["clip"], None
    _show_sound(np.concatenate(clip) if clip else np.zeros((0, 1), np.float32), view, stereo)


def record_app(app, frames: int = 240, fps: int = 60, events=(), view: str = "waveform"):
    """Runs an App offscreen for ``frames`` frames and shows the sound it made.

    The run is an offline render in progress (``offline.rendering``), so a ``Rhythm``
    follows the heard clock, as it would with the device playing.
    """
    from kiln.sound import offline

    with record(view), pinned_clock(fps), offline.rendering():
        render_frames(app, frames=frames, events=events, on_frame=lambda _: wait(1 / fps))


def _show_sound(audio: np.ndarray, view: str, stereo: bool = False) -> None:
    from kiln.sound import _shared

    rate = int(_shared.block[_shared.H_SR])
    mono = audio[:, 0] if audio.ndim == 2 else audio
    pair = audio[:, :2] if stereo and audio.ndim == 2 and audio.shape[1] >= 2 else None
    gain = _listening_gain(mono if pair is None else pair.reshape(-1))
    mono = mono * gain
    _sound["count"] += 1
    name = f"{_sound['page']}-{_sound['count']}"
    _SOUND_MEDIA.mkdir(exist_ok=True)
    sound = mono if pair is None else pair * gain
    audio_file = _write_audio(_SOUND_MEDIA / name, np.clip(sound, -1, 1), rate)
    if view == "spectrogram":
        picture = _spectrogram(mono if pair is None else pair.mean(axis=1) * gain, rate)
    elif pair is None:
        picture = _waveform(mono)
    else:  # left above right
        top = _waveform(pair[:, 0] * gain, height=120)
        bottom = _waveform(pair[:, 1] * gain, height=120)
        picture = PILImage.new("RGB", (top.width, top.height + bottom.height))
        picture.paste(top, (0, 0))
        picture.paste(bottom, (0, top.height))
    # A two-colour gradient needs few colours; octree keeps the PNG about 5x smaller.
    picture = picture.quantize(64, method=PILImage.Quantize.FASTOCTREE)
    picture.save(_SOUND_MEDIA / f"{name}.png", optimize=True)
    display(
        HTML(
            f'<audio controls preload="none" src="media/{audio_file}"></audio><br>'
            f'<img src="media/{name}.png" width="{picture.width // 2}" alt="{view} of the sound">'
        )
    )


AUDIO_KBPS = 64  # docs media budget: lean clips, mono, 64 kbps
# Instruments keep headroom (a default note peaks near -14 dBFS at volume 1, so chords
# don't clip), which would make clips quiet and waveforms flat. Each clip is raised to
# peak near LISTEN_PEAK, by at most LISTEN_GAIN_MAX; levels within a clip keep their
# proportions.
LISTEN_PEAK = 0.7
LISTEN_GAIN_MAX = 4.0


def _listening_gain(mono: np.ndarray) -> float:
    peak = float(np.abs(mono).max()) if len(mono) else 0.0
    return min(LISTEN_GAIN_MAX, LISTEN_PEAK / peak) if peak > 0.0 else 1.0


def _write_audio(stem: Path, mono: np.ndarray, rate: int, kbps: int = AUDIO_KBPS) -> str:
    """Writes ``stem.mp3`` (mono, or stereo from (n, 2); ``kbps`` constant), else ``stem.flac``.

    Returns the file's name.
    """
    import soundfile

    if "MP3" in soundfile.available_formats():
        path = stem.with_suffix(".mp3")
        # libsndfile maps compression 0..1 to 320..32 kbps for MPEG-1 rates (32 kHz and up).
        soundfile.write(
            path,
            mono,
            rate,
            format="MP3",
            subtype="MPEG_LAYER_III",
            bitrate_mode="CONSTANT",
            compression_level=(320 - kbps) / (320 - 32),
        )
    else:
        path = stem.with_suffix(".flac")
        soundfile.write(path, mono, rate, format="FLAC", subtype="PCM_16")
    return path.name


_INK = (20, 20, 28)
_EMBER = (255, 107, 82)


def _waveform(x: np.ndarray, width: int = 1200, height: int = 200) -> PILImage.Image:
    """Min-max envelope per column, -1..1 top to bottom."""
    image = PILImage.new("RGB", (width, height), _INK)
    pixels = np.asarray(image).copy()
    if len(x):
        cols = np.array_split(x, width)
        mid = height // 2
        for i, c in enumerate(cols):
            if len(c) == 0:
                continue
            top = int(mid - c.max() * (mid - 2))
            bottom = int(mid - c.min() * (mid - 2))
            pixels[min(top, bottom) : max(top, bottom) + 1, i] = _EMBER
        pixels[mid, :] = np.maximum(pixels[mid, :], 60)
    return PILImage.fromarray(pixels)


def _spectrogram(x: np.ndarray, rate: int, height: int = 300, top_hz: float = 8000.0):
    """Log-magnitude STFT up to ``top_hz``, low frequencies at the bottom, 60 dB range."""
    size, hop = 2048, 256
    if len(x) < size:
        x = np.pad(x, (0, size - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[::hop] * np.hanning(size)
    spec = np.abs(np.fft.rfft(frames, axis=1)).T
    spec = spec[: int(top_hz * size / rate)]
    db = 20 * np.log10(spec / (spec.max() + 1e-12) + 1e-12)
    level = np.clip((db + 60) / 60, 0, 1)[::-1]
    rows = np.linspace(0, level.shape[0] - 1, height).astype(int)
    level = level[rows]
    rgb = np.array(_INK) + level[..., None] * (np.array(_EMBER) - np.array(_INK))
    image = PILImage.fromarray(rgb.astype(np.uint8), "RGB")
    return image.resize((1200, height), PILImage.Resampling.BILINEAR)


def measure_loudness(wav: Path) -> tuple[float, float]:
    """The integrated loudness (LUFS) and true peak (dBFS) of a sound file, by ffmpeg's ebur128."""
    out = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostats",
            "-i",
            str(wav),
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    summary = out[out.rindex("Summary:") :]
    loud = float(re.search(r"\bI:\s+(-?[\d.]+) LUFS", summary).group(1))
    peak = float(re.search(r"Peak:\s+(-?[\d.]+) dBFS", summary).group(1))
    return loud, peak


def _loudness_gain(audio: np.ndarray, rate: int, target: float, ceiling: float = -1.0) -> float:
    """One linear gain to ``target`` LUFS, held under a ``ceiling`` dBFS true peak."""
    import soundfile

    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "measure.wav"
        soundfile.write(wav, np.clip(audio, -1, 1), rate, subtype="FLOAT")
        loud, peak = measure_loudness(wav)
    return 10 ** (min(target - loud, ceiling - peak) / 20)


def record_visual(
    app,
    frames: int = 240,
    size: tuple[int, int] = (480, 270),
    fps: int = 60,
    video_fps: int = 30,
    events=(),
    width: int | None = None,
    crf: int = 25,
    with_gui: bool = False,
    loudness: float | None = None,
):
    """Runs an App offscreen and shows one video: its animation with the sound it made.

    The sketch runs at ``fps`` on the pinned clock, 1/``fps`` s of sound per frame. The
    video keeps every ``fps // video_fps``-th frame and the sound as an AAC track, and is
    written with ``clip``'s encoder to ``media/<page>-<n>.mp4``, with a poster
    (``media/<page>-<n>.jpg``, the middle frame). It plays with controls, not by itself,
    because it has sound. ``width`` scales the video down to that many pixels across,
    ``crf`` is the H.264 quality (higher is smaller and softer), and ``with_gui=True``
    includes the ``kiln.Gui`` panels, as in ``still``. ``loudness`` (LUFS, e.g. -18) applies
    one fixed gain that brings the sound to that integrated loudness, never above a -1 dBFS
    true peak; ``None`` (the default) keeps the engine's level. The run is an offline render
    in progress (``offline.rendering``), so a ``Rhythm`` follows the heard clock and its
    ``Voices`` breathe in phase on screen. The sound track is mono: it takes channel 0 of
    the engine's output. ``fps`` must be a positive multiple of ``video_fps``.
    """
    if fps <= 0 or video_fps <= 0 or fps % video_fps:
        raise ValueError(f"fps must be a positive multiple of video_fps, got {fps} and {video_fps}")
    import soundfile

    from kiln.sound import _shared, offline

    pixels: list[np.ndarray] = []

    def on_frame(frame):
        pixels.append(frame)
        wait(1 / fps)

    _sound["clip"] = []
    try:
        with pinned_clock(fps), offline.rendering():  # sound in use: rhythms follow it
            render_frames(
                app, frames=frames, size=size, events=events, on_frame=on_frame, with_gui=with_gui
            )
    finally:
        clip, _sound["clip"] = _sound["clip"], None
    _sound["count"] += 1
    name = f"{_sound['page']}-{_sound['count']}"
    _SOUND_MEDIA.mkdir(exist_ok=True)
    rate = int(_shared.block[_shared.H_SR])
    audio = np.concatenate(clip)[:, 0]
    if loudness is not None:
        audio = audio * _loudness_gain(audio, rate, loudness)
    audio = np.clip(audio, -1, 1)
    images = _scaled(pixels[:: fps // video_fps], width)
    poster = images[len(images) // 2]
    poster.save(_SOUND_MEDIA / f"{name}.jpg", format="JPEG", quality=80, optimize=True)
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "sound.wav"
        soundfile.write(wav, audio, rate, subtype="PCM_16")
        _encode_mp4(images, video_fps, _SOUND_MEDIA / f"{name}.mp4", audio=wav, crf=crf)
    shown, high = images[0].size
    display(
        HTML(
            f'<video controls loop preload="metadata" width="{shown}" height="{high}" '
            f'poster="media/{name}.jpg" style="max-width: 100%; height: auto">'
            f'<source src="media/{name}.mp4" type="video/mp4"></video>'
        )
    )


def save_frame(
    app, name: str, frames: int = 1, size: tuple[int, int] = (960, 540), events=()
) -> None:
    """Runs an App (sound included) and shows its last frame as media/<name>.png, a file."""
    with pinned_clock(STILL_FPS):
        pixels = render_frames(
            _as_app(app),
            frames=frames,
            size=size,
            events=events,
            on_frame=lambda _: wait(1 / STILL_FPS),
        )
    _SOUND_MEDIA.mkdir(exist_ok=True)
    picture = PILImage.fromarray(pixels, "RGBA").convert("RGB")
    picture = picture.quantize(128, method=PILImage.Quantize.FASTOCTREE)
    picture.save(_SOUND_MEDIA / f"{name}.png", optimize=True)
    display(HTML(f'<img src="media/{name}.png" width="{size[0] // 2 + 200}" alt="{name}">'))
