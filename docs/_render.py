"""Docs helpers: render a Kiln sketch offscreen and show it inline.

Used by the executed code cells in the tutorials, so each cell stays short:

    from _render import show
    show(draw_fn)                 # one frame as a PNG
    show_gif(MyApp(), frames=60)  # an animation as a GIF
"""

import base64
import io

import numpy as np
from IPython.display import HTML, Image, display
from PIL import Image as PILImage

import kiln
from kiln.testing import render_frames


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


def show(app_or_draw_fn, frames: int = 1, size: tuple[int, int] = (400, 300), events=()) -> None:
    """Renders an App (or a plain draw function) and displays the last frame as a PNG.

    ``events`` scripts input, as in ``kiln.testing.render_frames``.
    """
    pixels = render_frames(_as_app(app_or_draw_fn), frames=frames, size=size, events=events)
    display(Image(data=_png(pixels), format="png", width=size[0]))


def show_gif(
    app_or_draw_fn,
    frames: int = 60,
    size: tuple[int, int] = (400, 300),
    fps: int = 30,
    events=(),
) -> None:
    """Renders ``frames`` frames of an App and displays them as an animated GIF."""
    pixels: list[np.ndarray] = []
    render_frames(
        _as_app(app_or_draw_fn), frames=frames, size=size, on_frame=pixels.append, events=events
    )
    images = [PILImage.fromarray(f, "RGBA").convert("RGB") for f in pixels]
    buf = io.BytesIO()
    images[0].save(
        buf, format="GIF", save_all=True, append_images=images[1:], duration=1000 // fps, loop=0
    )
    # Jupyter has no image/gif output type, so embed the GIF in an HTML <img>.
    data = base64.b64encode(buf.getvalue()).decode()
    display(HTML(f'<img src="data:image/gif;base64,{data}" width="{size[0]}" alt="animation">'))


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
#     record_app(MyApp(), frames=240)   # a sketch's sound, 1/60 s per frame
#
# Each recording writes media/<page>-<n>.mp3 (mono, 128 kbps, at the engine's rate) and a
# waveform or spectrogram PNG (a 64-colour palette), and shows an <audio> player and the
# picture. MP3 plays in every browser and keeps the repository small; where libsndfile
# cannot write MP3, the sound is saved as FLAC instead.

import contextlib  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

import soundfile  # noqa: E402

# Instruments made on a docs page never open the audio device.
os.environ.setdefault("KILN_AUDIO", "offline")

_SOUND_MEDIA = Path("media")  # relative to the page: Quarto runs cells in its folder
_sound = {"page": "sound", "count": 0, "clip": None}


def sound_page(slug: str) -> None:
    """Names this page's sound files ``media/<slug>-<n>.mp3``, counting from 1."""
    _sound["page"] = slug
    _sound["count"] = 0


def wait(seconds: float) -> None:
    """Lets ``seconds`` of sound go by: renders it offline into the current recording."""
    from kiln.sound.offline import render

    audio = render(seconds)
    if _sound["clip"] is not None:
        _sound["clip"].append(audio)


@contextlib.contextmanager
def record(view: str = "waveform"):
    """Records the sound made inside the ``with`` block and shows a player and a picture.

    ``view`` is ``"waveform"`` or ``"spectrogram"``.
    """
    _sound["clip"] = []
    try:
        yield
    finally:
        clip, _sound["clip"] = _sound["clip"], None
    _show_sound(np.concatenate(clip) if clip else np.zeros((0, 1), np.float32), view)


def record_app(app, frames: int = 240, fps: int = 60, events=(), view: str = "waveform"):
    """Runs an App offscreen for ``frames`` frames and shows the sound it made."""
    with record(view):
        render_frames(app, frames=frames, events=events, on_frame=lambda _: wait(1 / fps))


def _show_sound(audio: np.ndarray, view: str) -> None:
    from kiln.sound import _shared

    rate = int(_shared.block[_shared.H_SR])
    mono = audio[:, 0] if audio.ndim == 2 else audio
    _sound["count"] += 1
    name = f"{_sound['page']}-{_sound['count']}"
    _SOUND_MEDIA.mkdir(exist_ok=True)
    audio_file = _write_audio(_SOUND_MEDIA / name, np.clip(mono, -1, 1), rate)
    picture = _spectrogram(mono, rate) if view == "spectrogram" else _waveform(mono)
    # A two-colour gradient needs few colours; octree keeps the PNG about 5x smaller.
    picture = picture.quantize(64, method=PILImage.Quantize.FASTOCTREE)
    picture.save(_SOUND_MEDIA / f"{name}.png", optimize=True)
    display(
        HTML(
            f'<audio controls preload="none" src="media/{audio_file}"></audio><br>'
            f'<img src="media/{name}.png" width="{picture.width // 2}" alt="{view} of the sound">'
        )
    )


def _write_audio(stem: Path, mono: np.ndarray, rate: int) -> str:
    """Writes ``stem.mp3`` (mono, 128 kbps constant), or ``stem.flac`` without MP3 support.

    Returns the file's name.
    """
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
            compression_level=(320 - 128) / (320 - 32),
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


# --- Sound and picture together ----------------------------------------------------
#
#     record_visual(MyApp(), frames=240)   # the animation and the sound it makes
#
# Renders the sketch once, 1/60 s of sound per frame, and saves one video,
# media/<page>-<n>.mp4 (every other frame, with the sound), a file beside the page.


def record_visual(
    app,
    frames: int = 240,
    size: tuple[int, int] = (480, 270),
    fps: int = 60,
    video_fps: int = 30,
    events=(),
):
    """Runs an App offscreen and shows one video: its animation with the sound it made.

    Writes ``media/<page>-<n>.mp4`` (H.264 and AAC at 64 kbps, through imageio-ffmpeg's
    bundled ffmpeg), a file beside the page.
    """
    import subprocess
    import tempfile

    import imageio_ffmpeg

    from kiln.sound import _shared

    pixels: list[np.ndarray] = []

    def on_frame(frame):
        pixels.append(frame)
        wait(1 / fps)

    _sound["clip"] = []
    try:
        render_frames(app, frames=frames, size=size, events=events, on_frame=on_frame)
    finally:
        clip, _sound["clip"] = _sound["clip"], None
    _sound["count"] += 1
    name = f"{_sound['page']}-{_sound['count']}.mp4"
    _SOUND_MEDIA.mkdir(exist_ok=True)
    rate = int(_shared.block[_shared.H_SR])
    audio = np.clip(np.concatenate(clip)[:, 0], -1, 1)
    rgb = [np.ascontiguousarray(f[..., :3]) for f in pixels[:: fps // video_fps]]
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "sound.wav"
        soundfile.write(wav, audio, rate, subtype="PCM_16")
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
            "-r", str(video_fps), "-i", "-", "-i", str(wav),
            "-c:v", "libx264", "-preset", "slow", "-crf", "30", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "64k", "-ac", "1",
            "-movflags", "+faststart", "-shortest", str(_SOUND_MEDIA / name),
        ]  # fmt: skip
        subprocess.run(command, input=b"".join(f.tobytes() for f in rgb), check=True)
    display(
        HTML(
            f'<video controls preload="metadata" loop width="{size[0]}" src="media/{name}">'
            "</video>"
        )
    )


def save_frame(
    app, name: str, frames: int = 1, size: tuple[int, int] = (960, 540), events=()
) -> None:
    """Runs an App (sound included) and shows its last frame as media/<name>.png, a file."""
    pixels = render_frames(
        _as_app(app), frames=frames, size=size, events=events, on_frame=lambda _: wait(1 / 60)
    )
    _SOUND_MEDIA.mkdir(exist_ok=True)
    picture = PILImage.fromarray(pixels, "RGBA").convert("RGB")
    picture = picture.quantize(128, method=PILImage.Quantize.FASTOCTREE)
    picture.save(_SOUND_MEDIA / f"{name}.png", optimize=True)
    display(HTML(f'<img src="media/{name}.png" width="{size[0] // 2 + 200}" alt="{name}">'))
