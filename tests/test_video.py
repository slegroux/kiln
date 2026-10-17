"""kiln.Video on synthetic clips: the clock, the frame shown, playback, seeking, threads."""

import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from conftest import clip_colour, clip_frame, write_clip

import kiln
from kiln import video as video_module
from kiln.testing import pinned_clock, render_frames

pytest.importorskip("av")

SIZE = (64, 48)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """One second at 30 fps: frame n has colour n."""
    return write_clip(tmp_path_factory.mktemp("clips") / "clip.mp4", frames=30)


@pytest.fixture(scope="module")
def long_clip(tmp_path_factory):
    """Three seconds at 30 fps, keyframes every 12 frames."""
    return write_clip(tmp_path_factory.mktemp("clips") / "long.mp4", frames=90)


@pytest.fixture(scope="module")
def long_gop_clip(tmp_path_factory):
    """Three seconds at 30 fps with one keyframe, the first: a seek decodes on from it."""
    return write_clip(tmp_path_factory.mktemp("clips") / "gop.mp4", frames=90, keyframes=300)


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
        "for make in (lambda: kiln.Video('clip.mp4'), kiln.Webcam):\n"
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


def test_seeking_lands_on_the_exact_frame_after_a_long_gop(long_gop_clip):
    video = kiln.Video(long_gop_clip)
    try:
        for frame in (47, 10, 89, 0, 61, 60):
            video.time = frame / 30
            assert shown(video) == frame, frame
            assert video.time == pytest.approx(frame / 30)
        video.time = 0.5 / 30  # between two frames: the one before
        assert shown(video) == 0
        video.time = 99.0  # clamped to the end: the last frame
        assert video.time == video.duration
        assert shown(video) == 89
        assert video._decoder.peak <= video_module._RING
    finally:
        video.release()


def test_speed_and_time_reject_bad_values(clip):
    video = kiln.Video(clip)
    try:
        for bad in (-1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                video.speed = bad
        with pytest.raises(ValueError):
            video.time = float("nan")
        video.time = -3.0
        assert video.time == 0.0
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
def test_time_follows_the_clock_and_new_frame_marks_each_picture(clip):
    def each(app, frame):
        return (app.video.time, app.video.new_frame, shown(app.video))

    seen, _, _ = play(clip, 12, setup=lambda v: setattr(v, "speed", 0.5), each=each)
    assert [t for t, _, _ in seen] == pytest.approx([n / 60 for n in range(12)])
    assert [n for _, _, n in seen] == [n // 2 for n in range(12)]
    assert [new for _, new, _ in seen] == [n % 2 == 0 for n in range(12)]


@pytest.mark.gpu
def test_at_speed_2_it_ends_at_half_its_duration(clip):
    def each(app, frame):
        video = app.video
        return (shown(video), video.playing, video.ended, video.time)

    seen, _, _ = play(clip, 20, setup=lambda v: setattr(v, "speed", 2), each=each)
    for frame, (n, playing, ended, t) in enumerate(seen):
        if frame < 15:
            assert (n, playing, ended) == (2 * frame, True, False), frame
            assert t == pytest.approx(2 * frame / 30)
        else:  # 0.5 s: the end, holding the last frame
            assert (n, playing, ended, t) == (29, False, True, 1.0), frame


@pytest.mark.gpu
def test_with_loop_it_wraps(clip):
    seen, drawn, app = play(clip, 75, setup=lambda v: setattr(v, "loop", True))
    assert seen == [n % 30 for n in range(75)]
    assert drawn == seen
    assert app.video._decoder is None  # the run's end stopped the worker


@pytest.mark.gpu
def test_loop_set_after_the_decoder_reached_the_end_still_wraps(clip):
    def each(app, frame):
        if frame == 20:
            app.video.loop = True
        return shown(app.video)

    seen, _, _ = play(clip, 40, each=each)
    assert seen == [n % 30 for n in range(40)]


@pytest.mark.gpu
def test_pause_stop_play_and_play_after_the_end(clip):
    def each(app, frame):
        video = app.video
        if frame == 10:
            video.pause()
        if frame == 15:
            video.play()
        if frame == 20:
            video.stop()
        if frame == 22:
            video.time = 25 / 30
            video.play()
        if frame == 32:
            assert video.ended
            video.play()  # from the beginning again
        return (shown(video), video.playing)

    seen, _, _ = play(clip, 36, each=each)
    expected = (
        [(n, True) for n in range(10)]
        + [(10, False)] * 5
        + [(10 + n, True) for n in range(5)]  # played on from 10 in frame 15
        + [(0, False)] * 2
        + [(25 + n, True) for n in range(5)]  # frames 22-26
        + [(29, False)] * 5  # ended at frame 27
        + [(n, True) for n in range(4)]  # frame 32: from 0
    )
    assert seen == expected


@pytest.mark.gpu
def test_a_busy_draw_drops_frames_instead_of_slowing_the_video(long_clip):
    start = []

    def each(app, frame):
        video = app.video
        now = kiln.clock.time
        if not start:
            start.append(now - video.time)
        lag = (now - start[0]) - video.time
        n = shown(video)
        time.sleep(0.05)
        return (lag, n, video.time)

    seen, _, app = play(long_clip, 20, pinned=False, each=each)
    for lag, n, t in seen:
        assert abs(lag) <= 1 / 30, seen
        assert n == int(t * 30 + 1e-6), seen
    assert seen[-1][1] >= 25  # 20 frames of 50 ms: about 30 video frames, many dropped


@pytest.mark.gpu
def test_the_ring_never_holds_more_than_its_bound(long_clip, monkeypatch):
    peaks = []

    def each(app, frame):
        peaks.append(app.video._decoder.peak)
        if frame % 7 == 3:
            time.sleep(0.03)
        return shown(app.video)

    seen, _, _ = play(long_clip, 60, each=each)
    assert seen == list(range(60))
    assert max(peaks) <= video_module._RING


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
