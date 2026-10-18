"""The docs' render helpers: animations as MP4s, on a clock pinned to the frame number."""

import hashlib
import subprocess

import pytest

import kiln
from kiln import _state


class Clocked(kiln.App):
    """Reads every clock in draw, and uses the material's time, which is pinned too."""

    def __init__(self):
        self.seen = []

    def setup(self):
        kiln.clock.target_fps = 240  # a real clock would wait for this
        self.shader = kiln.Shader(
            "vec4 shade(Material m) { return vec4(fract(m.time * 1.7), m.uv.x, 0.5, 1.0); }"
        )

    def draw(self):
        kiln.background(10)
        self.seen.append(
            (
                kiln.clock.frame,
                kiln.clock.time,
                int(kiln.clock.time * 1000),
                _state.frame_start - _state.start_time,
                kiln.clock.fps,
            )
        )
        with self.shader:
            kiln.circle(40, 30, 20)


def test_the_docs_pinned_clock_is_kilns(render_module):
    assert render_module.pinned_clock is kiln.testing.pinned_clock  # tested in test_testing.py


@pytest.mark.gpu
def test_show_video_writes_the_same_h264_file_every_time(render_module, tmp_path, monkeypatch):
    monkeypatch.setenv("QUARTO_DOCUMENT_PATH", str(tmp_path))

    def render() -> tuple[str, str]:
        render_module.compact_video("page", frames=12, fps=10)
        render_module.show_video(Clocked(), size=(80, 60))
        video, poster = tmp_path / "media/page-1.mp4", tmp_path / "media/page-1.jpg"
        return (
            hashlib.md5(video.read_bytes()).hexdigest(),
            hashlib.md5(poster.read_bytes()).hexdigest(),
        )

    first, second = render(), render()
    assert first == second
    info = subprocess.run(
        [render_module.imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", "media/page-1.mp4"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    ).stderr
    assert "h264" in info and "yuv420p" in info and "80x60" in info and "10 fps" in info
    assert not list(tmp_path.glob("media/*.gif"))


class Counter(kiln.App):
    """Paints each frame a grey level of ten times its frame number."""

    def draw(self):
        kiln.background(kiln.clock.frame * 10)


@pytest.mark.gpu
def test_show_video_starts_late_keeps_every_nth_frame_and_passes_crf(
    render_module, tmp_path, monkeypatch
):
    monkeypatch.setenv("QUARTO_DOCUMENT_PATH", str(tmp_path))
    encoded = {}

    def encode(images, fps, path, audio=None, crf=25):
        encoded.update(levels=[im.getpixel((0, 0))[0] for im in images], fps=fps, crf=crf)
        path.write_bytes(b"")

    monkeypatch.setattr(render_module, "_encode_mp4", encode)
    render_module.compact_video("page", fps=10)
    render_module.show_video(Counter(), frames=4, size=(40, 30), start=2, every=3, crf=30)
    assert encoded == {"levels": [20, 50, 80, 110], "fps": 10, "crf": 30}


@pytest.mark.gpu
def test_show_video_poster_is_the_middle_or_the_last_frame(render_module, tmp_path, monkeypatch):
    monkeypatch.setenv("QUARTO_DOCUMENT_PATH", str(tmp_path))
    monkeypatch.setattr(render_module, "_encode_mp4", lambda images, fps, path, **kw: None)
    render_module.compact_video("page", fps=10)
    levels = []
    for n, poster in enumerate(("middle", "last"), start=1):
        render_module.show_video(Counter(), frames=5, size=(40, 30), poster=poster)
        jpeg = render_module.PILImage.open(tmp_path / f"media/page-{n}.jpg")
        levels.append(jpeg.convert("L").getpixel((20, 15)))
    assert levels[0] == pytest.approx(20, abs=2) and levels[1] == pytest.approx(40, abs=2)
    with pytest.raises(ValueError):
        render_module.show_video(Counter(), frames=2, size=(40, 30), poster="first")
