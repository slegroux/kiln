"""Docs helpers: render a Kiln sketch offscreen and show it inline.

Used by the executed code cells in the tutorials, so each cell stays short:

    from _render import show
    show(draw_fn)                   # one frame as a PNG
    show_video(MyApp(), frames=60)  # an animation as a looping MP4

A page sets its video defaults once, in its hidden setup cell:
``compact_video("page-name")``. Each animation is then written to ``media/``
next to the page as an H.264 file with a poster frame, and embedded as a
muted, looping ``<video>``; Quarto copies the files with the site.

Every render runs on a pinned clock, so ``kiln.get_elapsed_time()``,
``Material.time`` and the like depend only on the frame number: the same
page renders to the same bytes every time.
"""

import base64
import io
import os
import subprocess
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import imageio_ffmpeg
import numpy as np
from IPython.display import HTML, Image, display
from PIL import Image as PILImage

import kiln
from kiln import _state, utils
from kiln.testing import render_frames

# show_video's settings for the page being rendered (one kernel per page).
_video = {"frames": 60, "fps": 30, "page": None, "count": 0}

STILL_FPS = 60  # the clock `show` pins: frame n is at n / 60 seconds


class _DrawApp(kiln.App):
    """Wraps a plain draw function in an App."""

    def __init__(self, draw_fn):
        self._draw_fn = draw_fn

    def draw(self):
        self._draw_fn()


def _as_app(app_or_draw_fn):
    return app_or_draw_fn if isinstance(app_or_draw_fn, kiln.App) else _DrawApp(app_or_draw_fn)


@contextmanager
def pinned_clock(fps: float):
    """Runs Kiln's clock off the frame number: frame n starts at ``n / fps`` seconds.

    Inside the block ``get_elapsed_time``, ``get_elapsed_time_millis``,
    ``Material.time`` (a shader's ``kiln_time``) and the frame start are
    ``frame / fps``, whatever the renderer's speed, and frames are not paced
    (``set_frame_rate`` waits for nothing). ``get_frame_rate`` reads ``fps``.
    On exit, the clock's state is as it was before the block.
    """

    def start_run():
        _state.start_time = _state.frame_start = 0.0
        _state.frame_num = 0
        _state.frame_rate = float(fps)
        _state.last_frame_time = 0.0

    def restart_frame_clock():
        _state.frame_start = _state.frame_num / fps

    def finish_frame():
        _state.frame_num += 1
        _state.frame_start = _state.frame_num / fps
        _state.last_frame_time = 1.0 / fps
        _state.frame_rate = float(fps)

    clock = SimpleNamespace(perf_counter=lambda: _state.frame_num / fps)
    names = ("start_time", "frame_start", "frame_num", "frame_rate", "last_frame_time")
    saved = {name: getattr(_state, name) for name in names}

    def restore():
        for name, value in saved.items():
            setattr(_state, name, value)

    with ExitStack() as stack:
        stack.callback(restore)
        stack.enter_context(mock.patch.object(_state, "start_run", start_run))
        stack.enter_context(mock.patch.object(_state, "restart_frame_clock", restart_frame_clock))
        stack.enter_context(mock.patch.object(_state, "finish_frame", finish_frame))
        stack.enter_context(mock.patch.object(utils, "time", clock))
        yield


def _png(pixels: np.ndarray) -> bytes:
    buf = io.BytesIO()
    PILImage.fromarray(pixels, "RGBA").save(buf, format="PNG")
    return buf.getvalue()


def show(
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
    image = PILImage.fromarray(pixels, "RGBA").convert("RGB")
    if width is not None and width < image.width:
        height = round(image.height * width / image.width)
        image = image.resize((width, height), PILImage.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    display(Image(data=buf.getvalue(), format="jpeg", width=width or size[0]))


def compact_video(page: str, frames: int = 30, fps: int = 15) -> None:
    """Sets this page's video defaults: call it once, in the page's hidden setup cell.

    From then on ``show_video`` defaults to ``frames`` frames at ``fps``, and writes
    the n-th animation of the page to ``media/<page>-<n>.mp4`` (with a poster,
    ``media/<page>-<n>.jpg``) next to the page. Commit those files with the page's freeze.
    """
    _video.update(frames=frames, fps=fps, page=page, count=0)


def _encode_mp4(images: list, fps: int, path: Path) -> None:
    """Writes ``images`` (RGB) to ``path`` as H.264, yuv420p, with the index up front.

    Tagged BT.709 so every browser reads the colours the same way, and bit-exact
    (no encoder version, no timestamps) on one thread, so the same frames give
    the same bytes.
    """
    width, height = images[0].size
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        *("-loglevel", "error", "-y"),
        *("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}"),
        *("-framerate", str(fps), "-i", "-", "-an"),
        # Even sides (yuv420p needs them), full-range RGB to BT.709 limited-range YUV.
        *("-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=out_color_matrix=bt709:out_range=tv"),
        *("-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryslow", "-crf", "25"),
        *("-threads", "1"),
        *("-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"),
        *("-movflags", "+faststart", "-fflags", "+bitexact", "-flags:v", "+bitexact"),
        *("-map_metadata", "-1", str(path)),
    ]
    subprocess.run(command, input=b"".join(im.tobytes() for im in images), check=True)


def show_video(
    app_or_draw_fn,
    frames: int | None = None,
    size: tuple[int, int] = (400, 300),
    fps: int | None = None,
    events=(),
    width: int | None = None,
    with_gui: bool = False,
) -> None:
    """Renders ``frames`` frames of an App and displays them as a looping MP4.

    ``frames`` and ``fps`` default to 60 at 30 fps, or to ``compact_video``'s settings.
    The clock is pinned to the playback speed: frame n starts at n / fps seconds (see
    ``pinned_clock``). ``width`` scales the video down to that many pixels across.
    ``with_gui=True`` includes the ``kiln.Gui`` panels, as in ``show``.
    The video is a muted, looping, autoplaying ``<video>`` with a poster frame (the
    middle one), written to ``media/`` next to the page when the page called
    ``compact_video``, and embedded in the page otherwise or if the file can't be written.
    """
    frames = _video["frames"] if frames is None else frames
    fps = _video["fps"] if fps is None else fps
    pixels: list[np.ndarray] = []
    with pinned_clock(fps):
        render_frames(
            _as_app(app_or_draw_fn),
            frames=frames,
            size=size,
            on_frame=pixels.append,
            events=events,
            with_gui=with_gui,
        )
    images = [PILImage.fromarray(f, "RGBA").convert("RGB") for f in pixels]
    if width is not None and width < images[0].width:
        height = round(images[0].height * width / images[0].width)
        images = [im.resize((width, height), PILImage.Resampling.LANCZOS) for im in images]
    poster = io.BytesIO()
    images[len(images) // 2].save(poster, format="JPEG", quality=80, optimize=True)
    shown, high = images[0].size
    video_src = poster_src = None
    if _video["page"] is not None:
        _video["count"] += 1
        name = f"{_video['page']}-{_video['count']}"
        try:
            # The kernel runs in the page's folder; Quarto says so too.
            folder = Path(os.environ.get("QUARTO_DOCUMENT_PATH", ".")) / "media"
            folder.mkdir(exist_ok=True)
            _encode_mp4(images, fps, folder / f"{name}.mp4")
            (folder / f"{name}.jpg").write_bytes(poster.getvalue())
        except OSError:
            pass  # fall back to embedding it
        else:
            video_src, poster_src = f"media/{name}.mp4", f"media/{name}.jpg"
    if video_src is None:
        with tempfile.TemporaryDirectory() as folder:
            _encode_mp4(images, fps, Path(folder) / "clip.mp4")
            data = (Path(folder) / "clip.mp4").read_bytes()
        video_src = "data:video/mp4;base64," + base64.b64encode(data).decode()
        poster_src = "data:image/jpeg;base64," + base64.b64encode(poster.getvalue()).decode()
    display(
        HTML(
            f'<video class="kiln-video" width="{shown}" height="{high}" autoplay loop muted '
            f'playsinline preload="metadata" poster="{poster_src}" aria-label="animation" '
            f'style="max-width: 100%; height: auto">'
            f'<source src="{video_src}" type="video/mp4"></video>'
        )
    )
