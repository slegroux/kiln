"""kiln.Video on synthetic clips: the clock, the frame shown, playback, seeking, threads."""

import gc
import subprocess
import sys
import threading
import time
import weakref

import numpy as np
import pytest
from conftest import clip_colour, clip_frame, write_clip

import kiln
from kiln import _state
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


def play_app(path, frames, *, fps=30, setup=None, each=None, size=SIZE):
    """Plays ``path`` from frame 0 in an App on a pinned clock and returns, per frame,
    ``each(app, frame)`` or the frame number shown, with the frame number drawn on screen."""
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

    with pinned_clock(fps):
        render_frames(app, frames=frames, size=size, on_frame=keep)
    return seen, drawn, app


def play(path, frames, *, fps=30, setup=None, each=None):
    """Plays ``path`` from frame 0 on a pinned clock without a window, moving the clock by
    hand as an App does (``setup`` in frame 0, then each frame the frame hook, then the
    reads). Returns, per frame, ``each(video, frame)`` or the frame number shown."""
    seen = []
    with pinned_clock(fps):
        _state.frame_num, _state.last_frame_time = 0, 0.0
        video = kiln.Video(path)
        try:
            if setup is not None:
                setup(video)
            video.play()
            for n in range(frames):
                if n:
                    _state.frame_num, _state.last_frame_time = n, 1 / fps
                video_module._advance_all()
                seen.append(shown(video) if each is None else each(video, n))
        finally:
            video.release()
    return seen


class SlowContainer:
    """A container whose decoding takes ``delay`` seconds a frame."""

    def __init__(self, container, delay):
        self._container, self._delay = container, delay

    def __getattr__(self, name):
        return getattr(self._container, name)

    def decode(self, *args):
        for frame in self._container.decode(*args):
            time.sleep(self._delay)
            yield frame


@pytest.fixture
def frame(monkeypatch):
    """Moves Kiln's clock frame by hand: ``frame(n)``."""
    return lambda n: monkeypatch.setattr(_state, "frame_num", n)


@pytest.fixture
def slow_decoder(monkeypatch):
    """``slow_decoder(delay)``: Videos made after it decode at ``delay`` seconds a frame."""
    open_video = video_module._open_video

    def slow(delay):
        def opened(path):
            container, stream = open_video(path)
            return SlowContainer(container, delay), stream

        monkeypatch.setattr(video_module, "_open_video", opened)

    return slow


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
    with pinned_clock(30):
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
    with pinned_clock(30):
        video = kiln.Video(clip)
        video.time = 12 / 30
        assert shown(video) == 12
        video.release()
        assert threading.active_count() == baseline
        assert video.pixels.shape == (48, 64, 4)  # opened again, at the same time
        assert shown(video) == 12
        video.release()
    assert threading.active_count() == baseline


def test_restarts_leave_no_decoder_behind(clip):
    decoders = []
    with pinned_clock(30):
        video = kiln.Video(clip)
        for _ in range(10):
            video.pixels  # noqa: B018 (opens it again)
            decoders.append(weakref.ref(video._decoder))
            video.release()
        video.pixels  # noqa: B018
        decoders.append(weakref.ref(video._decoder))
    gc.collect()
    assert sum(ref() is not None for ref in decoders) <= 1  # only the one running
    video.release()
    gc.collect()
    assert all(ref() is None for ref in decoders)


def test_pixels_are_read_only(clip):
    video = kiln.Video(clip)
    try:
        pixels = video.pixels
        assert not pixels.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            pixels[0, 0] = 0
        mine = pixels.copy()
        mine[0, 0] = 0  # a copy can be edited
        assert shown(video) == 0
    finally:
        video.release()


def test_frame_n_shows_frame_n_the_same_on_every_run(clip):
    first = play(clip, 30)
    assert first == list(range(30))
    assert play(clip, 30) == first


def test_time_follows_the_clock_and_new_frame_marks_each_picture(clip):
    def each(video, frame):
        return (video.time, video.new_frame, shown(video), video.new_frame)

    seen = play(clip, 12, setup=lambda v: setattr(v, "speed", 0.5), each=each)
    assert [t for t, _, _, _ in seen] == pytest.approx([n / 60 for n in range(12)])
    assert [n for _, _, n, _ in seen] == [n // 2 for n in range(12)]
    assert [new for _, new, _, _ in seen] == [n % 2 == 0 for n in range(12)]
    assert all(new == again for _, new, _, again in seen)  # all through the frame


def test_at_speed_2_it_ends_at_half_its_duration(clip):
    def each(video, frame):
        return (shown(video), video.playing, video.ended, video.time)

    seen = play(clip, 20, setup=lambda v: setattr(v, "speed", 2), each=each)
    for frame, (n, playing, ended, t) in enumerate(seen):
        if frame < 15:
            assert (n, playing, ended) == (2 * frame, True, False), frame
            assert t == pytest.approx(2 * frame / 30)
        else:  # 0.5 s: the end, holding the last frame
            assert (n, playing, ended, t) == (29, False, True, 1.0), frame


def test_with_loop_it_wraps(clip):
    assert play(clip, 75, setup=lambda v: setattr(v, "loop", True)) == [n % 30 for n in range(75)]


def test_loop_set_after_the_decoder_reached_the_end_still_wraps(clip):
    def each(video, frame):
        if frame == 20:
            video.loop = True
        return shown(video)

    assert play(clip, 40, each=each) == [n % 30 for n in range(40)]


def test_pause_stop_play_and_play_after_the_end(clip):
    def each(video, frame):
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

    expected = (
        [(n, True) for n in range(10)]
        + [(10, False)] * 5
        + [(10 + n, True) for n in range(5)]  # played on from 10 in frame 15
        + [(0, False)] * 2
        + [(25 + n, True) for n in range(5)]  # frames 22-26
        + [(29, False)] * 5  # ended at frame 27
        + [(n, True) for n in range(4)]  # frame 32: from 0
    )
    assert play(clip, 36, each=each) == expected


def test_the_ring_never_holds_more_than_its_bound(long_clip):
    peaks = []

    def each(video, frame):
        peaks.append(video._decoder.peak)
        if frame % 7 == 3:
            time.sleep(0.03)
        return shown(video)

    assert play(long_clip, 60, each=each) == list(range(60))
    assert max(peaks) <= video_module._RING


def test_a_decoder_error_raises_at_the_next_read(clip, monkeypatch):
    def broken(self, at):
        raise OSError("the disk went away")

    with pinned_clock(30):
        video = kiln.Video(clip)
        try:
            video.time = 0.5
            assert shown(video) == 15  # the decoder is past 0.25 s
            monkeypatch.setattr(video_module._Decoder, "_seek", broken)
            video.time = 0.25  # back, behind the decoder: a seek
            with pytest.raises(RuntimeError, match="decoding failed: the disk went away"):
                video.pixels  # noqa: B018
        finally:
            video.release()


def live_frames(video, seconds):
    """Plays ``video`` on Kiln's live clock, without a window, for ``seconds`` of wall time,
    each frame about 16 ms long. Returns per frame (wall time, video time, frame shown,
    seconds the read took)."""
    rows = []
    _state.frame_num, _state.last_frame_time = 0, 0.0
    video.pixels  # noqa: B018 (the first read may wait)
    video.play()
    start = last = time.perf_counter()
    n = 0
    while last - start < seconds:
        time.sleep(1 / 60)
        now = time.perf_counter()
        n += 1
        _state.frame_num, _state.last_frame_time = n, now - last
        last = now
        video_module._advance_all()
        before = time.perf_counter()
        frame = shown(video)
        rows.append((now - start, video.time, frame, time.perf_counter() - before))
    return rows


def test_a_busy_draw_drops_frames_instead_of_slowing_the_video(long_clip, monkeypatch):
    monkeypatch.setattr(_state, "frame_num", 0)
    video = kiln.Video(long_clip)
    try:
        _state.last_frame_time = 0.0
        video.pixels  # noqa: B018
        video.play()
        seen = []
        for n in range(1, 21):
            _state.frame_num, _state.last_frame_time = n, 0.05  # a 50 ms draw
            video_module._advance_all()
            time.sleep(0.05)  # the decoder had the whole draw to catch up
            seen.append((video.time, shown(video)))
        for t, n in seen:
            assert n == int(t * 30 + 1e-6), seen
        assert seen[-1][1] == 30  # 20 frames of 50 ms: 30 video frames, many dropped
    finally:
        video.release()


def test_live_reads_never_wait_for_a_slow_decoder(tmp_path, slow_decoder, monkeypatch):
    """A decoder slower than real time (50 ms a frame on a 30 fps clip): reads stay
    instant, time follows the clock, and the frame shown lags by a bounded amount."""
    slow_decoder(0.05)
    monkeypatch.setattr(video_module, "_CATCH_UP", 0.5)
    monkeypatch.setattr(_state, "frame_num", 0)
    clip = write_clip(tmp_path / "slow.mp4", frames=150)
    video = kiln.Video(clip)
    try:
        rows = live_frames(video, 2.5)
    finally:
        video.release()
    reads = sorted(took for _, _, _, took in rows)
    print(
        f"{len(reads)} reads: median {reads[len(reads) // 2] * 1e3:.3f} ms, "
        f"p95 {reads[int(0.95 * len(reads))] * 1e3:.3f} ms, max {reads[-1] * 1e3:.3f} ms"
    )
    assert reads[int(0.95 * len(reads))] < 0.005 and reads[-1] < 0.025
    for wall, t, _, _ in rows:
        assert t == pytest.approx(wall, abs=0.02)  # the time is the clock's
    lags = [t - n / 30 for _, t, n, _ in rows]
    print(f"lag of the frame shown: max {max(lags):.2f} s, last {lags[-1]:.2f} s")
    # It falls behind by up to _CATCH_UP, then seeks ahead (a GOP of 12 frames to decode).
    assert max(lags) < 0.5 + 12 * 0.05 + 0.3
    assert rows[-1][2] >= 45  # it kept moving: 2.5 s would be frame 75


def test_a_pinned_clock_waits_for_the_exact_frame_of_a_slow_decoder(clip, slow_decoder):
    slow_decoder(0.02)
    assert play(clip, 12) == list(range(12))
    assert play(clip, 12, setup=lambda v: setattr(v, "speed", 3)) == [3 * n for n in range(10)] + [
        29,
        29,
    ]


def test_a_pinned_clock_raises_when_the_decoder_never_gets_there(clip, slow_decoder, monkeypatch):
    slow_decoder(0.3)
    monkeypatch.setattr(video_module, "_PINNED_WAIT", 0.05)
    with pinned_clock(30), pytest.raises(TimeoutError, match="didn't reach 0.500 s within 0.05 s"):
        _state.frame_num = 0
        video = kiln.Video(clip)
        try:
            video.time = 0.5
            video.pixels  # noqa: B018
        finally:
            video.release()


def test_a_seek_still_shows_its_frame_once_decoded_while_paused(long_gop_clip, slow_decoder, frame):
    """Live, a seek waits only briefly; the frame shown is picked again in later frames
    until the exact one arrives, even paused."""
    slow_decoder(0.01)
    frame(0)
    video = kiln.Video(long_gop_clip)
    try:
        assert shown(video) == 0
        video_module._FIRST_WAIT, wait = 0.0, video_module._FIRST_WAIT
        try:
            frame(1)
            video.time = 80 / 30  # 80 frames to decode from the keyframe: 0.8 s
            assert shown(video) == 0  # not decoded yet: the frame before stays up
        finally:
            video_module._FIRST_WAIT = wait
        time.sleep(1.2)
        frame(2)
        assert shown(video) == 80 and video.new_frame and video.time == pytest.approx(80 / 30)
        frame(3)
        assert shown(video) == 80 and not video.new_frame
    finally:
        video.release()


def assert_reads_never_wait(reads):
    """Reads that never wait for the decoder: under 5 ms, give or take one GIL switch (5 ms)
    while the worker converts a frame; a wait would be a frame's decode or more."""
    reads = sorted(reads)
    assert reads[int(0.95 * len(reads))] < 0.005 and reads[-1] < 0.025, reads


def set_time_every_frame(video, frame, times):
    """Live, at about 30 fps: sets ``video.time = times[n]`` in frame n, then reads the
    frame. Returns (frames shown, seconds each read took)."""
    seen, reads = [], []
    for n, t in enumerate(times, start=1):
        frame(n)
        video.time = t
        before = time.perf_counter()
        seen.append(shown(video))
        reads.append(time.perf_counter() - before)
        time.sleep(1 / 30)
    return seen, reads


def test_a_time_held_still_every_frame_never_waits(long_gop_clip, slow_decoder, frame):
    """A slider held still sets the same time every frame: one seek, and no read waits
    for it; the frame before stays up until the target is decoded."""
    slow_decoder(0.01)
    frame(0)
    video = kiln.Video(long_gop_clip)
    try:
        assert shown(video) == 0
        seen, reads = set_time_every_frame(video, frame, [45 / 30] * 40)
    finally:
        video.release()
    assert_reads_never_wait(reads)
    assert set(seen) == {0, 45} and seen[-1] == 45, seen  # 45 frames at 10 ms to decode
    assert seen == sorted(seen)


def test_scrubbing_forward_every_frame_never_waits_and_moves_on(long_gop_clip, slow_decoder, frame):
    """Scrubbing one frame forward per frame on a clip with one keyframe: the decoder goes
    on from where it is instead of starting again from the keyframe each frame."""
    slow_decoder(0.01)
    frame(0)
    video = kiln.Video(long_gop_clip)
    try:
        assert shown(video) == 0
        seen, reads = set_time_every_frame(video, frame, [(15 + n) / 30 for n in range(60)])
    finally:
        video.release()
    assert_reads_never_wait(reads)
    assert seen == sorted(seen), seen  # never back
    assert len(set(seen)) >= 40 and seen[-1] >= 70, seen  # it kept up: the target ends at 74


def test_scrubbing_back_every_frame_shows_each_seek_that_lands(long_clip, slow_decoder, frame):
    """Scrubbing one frame back per frame, each seek decoding up to a GOP (12 frames at
    10 ms, longer than a frame): a seek waits for the one under way to land, so pictures
    keep coming, each one a frame the sketch asked for, and no read waits."""
    slow_decoder(0.01)
    frame(0)
    video = kiln.Video(long_clip)
    try:
        assert shown(video) == 0
        targets = [80 - n for n in range(60)]
        seen, reads = set_time_every_frame(video, frame, [t / 30 for t in targets])
    finally:
        video.release()
    assert_reads_never_wait(reads)
    later = [n for n in seen if n != 0]
    assert set(later) <= set(targets), seen
    assert len(set(later)) >= 8, seen  # about one landing per GOP decoded


def test_a_time_held_still_while_playing_never_waits(long_clip, slow_decoder, frame):
    """``time`` set to the same value every frame of a playing video (the clock moves it
    on, the sketch sets it back): the frame stays that time's, and no read waits."""
    slow_decoder(0.01)
    frame(0)
    video = kiln.Video(long_clip)
    try:
        assert shown(video) == 0
        video.play()
        seen, reads = [], []
        for n in range(1, 41):
            frame(n)
            _state.last_frame_time = 1 / 30
            video_module._advance_all()
            video.time = 45 / 30
            before = time.perf_counter()
            seen.append(shown(video))
            reads.append(time.perf_counter() - before)
            time.sleep(1 / 30)
    finally:
        video.release()
    assert_reads_never_wait(reads)
    assert set(seen) <= {0, 45} and seen[-10:] == [45] * 10, seen


def test_a_seek_ahead_decodes_on_when_no_keyframe_lies_between(tmp_path, monkeypatch):
    """Under a pinned clock, a step forward of up to a second, or a seek ahead with no
    keyframe before it, decodes on rather than seek; setting the same time does nothing."""
    clip = write_clip(tmp_path / "gop60.mp4", frames=180, keyframes=60)  # keyframes 0, 2, 4 s
    seeks = []
    seek = video_module._Decoder._seek

    def counted(decoder, at):
        seeks.append(round(at * 30))
        return seek(decoder, at)

    monkeypatch.setattr(video_module._Decoder, "_seek", counted)
    with pinned_clock(30):
        video = kiln.Video(clip)
        try:
            assert shown(video) == 0
            for frame in (27, 54, 63):  # steps forward: decoded on, past the keyframe at 2 s
                video.time = frame / 30
                assert shown(video) == frame
            assert seeks == []
            video.time = 105 / 30  # 1.4 s ahead, the next keyframe at 4 s: decoded on
            assert shown(video) == 105
            assert seeks == []
            video.time = 165 / 30  # the keyframe at 4 s lies between: a seek
            assert shown(video) == 165
            video.time = 165 / 30  # the same time again: no seek
            assert shown(video) == 165
            assert seeks == [165]
            video.time = 30 / 30  # back: a seek
            assert shown(video) == 30
            assert seeks == [165, 30]
        finally:
            video.release()


def test_a_raw_stream_with_no_duration_plays_to_its_end(tmp_path):
    clip = write_clip(tmp_path / "raw.h264", frames=20, format="h264")
    durations = []

    def each(video, frame):
        durations.append(video.duration)
        return (shown(video), video.ended)

    seen = play(clip, 24, each=each)
    assert durations[0] == 0.0  # not known until the decoder reaches the end
    assert durations[-1] == pytest.approx(20 / 30)
    assert seen[:20] == [(n, False) for n in range(20)]
    assert seen[-1] == (19, True)


def test_a_file_with_no_duration_plays_to_its_end_and_loops(tmp_path):
    """A Matroska file written live, as a browser's MediaRecorder writes WebM. At 25 fps,
    as its timestamps are in milliseconds."""
    clip = write_clip(tmp_path / "live.mkv", 20, 25, container_options={"live": "1"})
    video = kiln.Video(clip)
    assert video.duration == 0.0
    video.release()
    seen = play(clip, 24, fps=25)
    assert seen[:20] == list(range(20)) and seen[-1] == 19
    looped = play(clip, 45, fps=25, setup=lambda v: setattr(v, "loop", True))
    assert looped == [n % 20 for n in range(45)]


def test_a_30_fps_matroska_file_shows_each_frame_once(tmp_path):
    """Matroska keeps milliseconds, so frame 1 of a 30 fps file sits at 0.033 s, just past
    1/30: the pick must forgive that rounding or it shows frame 0 twice and skips one."""
    clip = write_clip(tmp_path / "ms.mkv", 30, 30)
    assert play(clip, 30, fps=30) == list(range(30))


def test_a_1000_fps_clip_shows_each_frame_once(tmp_path):
    """Frames 1 ms apart: the slack for comparing times must be less than a frame, or
    each frame shows one frame early."""
    clip = write_clip(tmp_path / "fast.mp4", 60, 1000)
    assert play(clip, 60, fps=1000) == list(range(60))


def write_marked_clip(path, rotation):
    """Three frames, black with a red square in the top left corner as stored, rotated by
    ``rotation`` degrees counterclockwise on display."""
    import av

    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30, options={"crf": "10"})
        stream.width, stream.height = SIZE
        stream.pix_fmt = "yuv444p"
        stream.set_display_rotation(rotation)
        rgb = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        rgb[:16, :16] = (255, 0, 0)
        for _ in range(3):
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


@pytest.mark.parametrize(
    "rotation, corner",
    [(90, (-1, 0)), (180, (-1, -1)), (270, (0, -1)), (0, (0, 0))],
)
def test_rotation_metadata_shows_the_video_upright(tmp_path, rotation, corner):
    """A phone's portrait video: the red corner lands where FFmpeg's player puts it
    (90 degrees counterclockwise takes the top left corner to the bottom left)."""
    video = kiln.Video(write_marked_clip(tmp_path / f"r{rotation}.mp4", rotation))
    try:
        upright = SIZE[::-1] if rotation % 180 else SIZE
        assert (video.width, video.height) == upright
        pixels = video.pixels
        assert pixels.shape == (upright[1], upright[0], 4)
        y, x = corner
        assert pixels[y, x, 0] > 200 and pixels[y, x, 1] < 60, pixels[y, x]
        assert pixels.flags.c_contiguous
    finally:
        video.release()


@pytest.mark.gpu
def test_frame_n_shows_colour_n_the_same_on_every_run(clip):
    first, drawn, _ = play_app(clip, 30)
    second, drawn_again, _ = play_app(clip, 30)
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

    seen, _, _ = play_app(clip, 120, setup=lambda v: setattr(v, "loop", True), each=each)
    assert seen == [n % 30 for n in range(120)]
    assert len(uploads) <= 120
    assert len(set(uploads)) == len(uploads)  # never twice in one frame


@pytest.mark.gpu
def test_worker_threads_stop_when_the_app_ends(clip):
    baseline = threading.active_count()
    seen, _, app = play_app(clip, 3)
    assert threading.active_count() == baseline
    assert app.video._decoder is None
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
