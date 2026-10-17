"""kiln.Video on synthetic clips: the clock, the frame shown, playback, seeking, threads."""

import subprocess
import sys
import threading

import numpy as np
import pytest
from conftest import clip_colour, clip_frame, write_clip

import kiln
from kiln.testing import pinned_clock, render_frames

pytest.importorskip("av")

SIZE = (64, 48)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """One second at 30 fps: frame n has colour n."""
    return write_clip(tmp_path_factory.mktemp("clips") / "clip.mp4", frames=30)


def shown(video: kiln.Video) -> int:
    return clip_frame(video.pixels[0, 0])


def play(path, frames, *, fps=30, pinned=True, setup=None, each=None, size=SIZE):
    """Plays ``path`` from frame 0 and returns, per frame, ``each(app, frame)`` or the
    frame number shown, with the frame number drawn on screen."""
    seen = []
    drawn = []

    class Sketch(kiln.App):
        def setup(self):
            self.video = kiln.Video(path)
            if setup is not None:
                setup(self.video)
            self.video.play()

        def draw(self):
            self.video.draw(0, 0)
            seen.append(shown(self.video) if each is None else each(self, kiln.clock.frame))

    app = Sketch()

    def keep(pixels):
        drawn.append(clip_frame(pixels[0, 0]))

    if pinned:
        with pinned_clock(fps):
            render_frames(app, frames=frames, size=size, on_frame=keep)
    else:
        render_frames(app, frames=frames, size=size, on_frame=keep)
    return seen, drawn, app


def test_import_kiln_loads_no_av_and_video_names_the_extra():
    code = (
        "import sys\n"
        "import kiln\n"
        "assert 'av' not in sys.modules, 'import kiln imported av'\n"
        "sys.modules['av'] = None  # as if the extra were not installed\n"
        "for make in (lambda: kiln.Video('clip.mp4'),):\n"
        "    try:\n"
        "        make()\n"
        "    except ImportError as error:\n"
        "        assert 'pip install \"kiln-gl[video]\"' in str(error), str(error)\n"
        "    else:\n"
        "        raise AssertionError('no ImportError')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        kiln.Video(tmp_path / "nothing.mp4")


def test_the_file_says_its_size_and_duration(clip):
    video = kiln.Video(clip)
    try:
        assert (video.width, video.height) == SIZE
        assert video.duration == pytest.approx(1.0)
        assert not video.playing and not video.ended and video.time == 0.0
        assert video.pixels.shape == (48, 64, 4) and video.pixels.dtype == np.uint8
        assert shown(video) == 0  # pixels need no window
        assert "clip.mp4" in repr(video)
    finally:
        video.release()


def test_release_stops_the_worker_and_a_read_starts_it_again(clip):
    baseline = threading.active_count()
    video = kiln.Video(clip)
    video.time = 12 / 30
    assert shown(video) == 12
    video.release()
    assert threading.active_count() == baseline
    assert video.pixels.shape == (48, 64, 4)  # opened again, at the same time
    assert shown(video) == 12
    video.release()
    assert threading.active_count() == baseline


@pytest.mark.gpu
def test_frame_n_shows_colour_n_the_same_on_every_run(clip):
    first, drawn, _ = play(clip, 30)
    second, drawn_again, _ = play(clip, 30)
    assert first == list(range(30))
    assert drawn == first  # what draw put on screen
    assert second == first and drawn_again == drawn


@pytest.mark.gpu
def test_pixels_are_the_frame_drawn(clip):
    pixels = []

    class Sketch(kiln.App):
        def setup(self):
            self.video = kiln.Video(clip)
            self.video.play()

        def draw(self):
            self.video.draw(0, 0)
            pixels.append(self.video.pixels.copy())

    screens = []
    with pinned_clock(30):
        render_frames(Sketch(), frames=5, size=SIZE, on_frame=screens.append)
    assert [clip_frame(p[0, 0]) for p in pixels] == list(range(5))
    for screen, frame in zip(screens, pixels, strict=True):
        assert np.array_equal(screen, frame)


@pytest.mark.gpu
def test_120_frames_upload_at_most_120_times(clip, monkeypatch):
    uploads = []
    upload = kiln.Texture.upload

    def counted(texture, pixels):
        uploads.append(kiln.clock.frame)
        upload(texture, pixels)

    monkeypatch.setattr(kiln.Texture, "upload", counted)

    def each(app, frame):
        for _ in range(3):  # every way of reading, several times a frame
            app.video.draw(0, 0, 32, 24)
            _ = app.video.texture, app.video.pixels
        return shown(app.video)

    seen, _, _ = play(clip, 120, setup=lambda v: setattr(v, "loop", True), each=each)
    assert seen == [n % 30 for n in range(120)]
    assert len(uploads) <= 120
    assert len(set(uploads)) == len(uploads)  # never twice in one frame


@pytest.mark.gpu
def test_worker_threads_stop_when_the_app_ends(clip):
    baseline = threading.active_count()
    seen, _, app = play(clip, 3)
    assert threading.active_count() == baseline
    assert seen == [0, 1, 2]
    # A later read starts the worker again, from where it was.
    assert shown(app.video) == 2
    app.video.release()
    assert threading.active_count() == baseline


def test_the_frame_colours_survive_the_encoder(clip):
    """The fixture's own check: every frame decodes to its colour, give or take 4."""
    import av

    with av.open(str(clip)) as container:
        for n, frame in enumerate(container.decode(video=0)):
            rgb = frame.to_ndarray(format="rgb24")[0, 0].astype(int)
            assert np.abs(rgb - clip_colour(n)).max() <= 4, n
            assert frame.time == pytest.approx(n / 30)
