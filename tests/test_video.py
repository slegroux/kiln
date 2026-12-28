"""kiln.Video on synthetic clips: the clock, the frame shown, playback, seeking, threads."""

import gc
import math
import random
import subprocess
import sys
import threading
import time
import weakref
from types import SimpleNamespace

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


class NoKeyFrame:
    """A decoded frame that doesn't say it is a keyframe."""

    key_frame = False

    def __init__(self, frame):
        self._frame = frame

    def __getattr__(self, name):
        return getattr(self._frame, name)


class NoKeyContainer(SlowContainer):
    """A container whose frames never carry the key flag (an open-GOP stream with no IDR)."""

    def __init__(self, container):
        super().__init__(container, 0.0)

    def decode(self, *args):
        for frame in self._container.decode(*args):
            yield NoKeyFrame(frame)


class HeldContainer(SlowContainer):
    """A container whose decoding after a seek stops before frame ``hold`` (of a 30 fps
    clip) until ``go`` is set, then takes ``delay`` seconds a frame. The first decode, from
    the open, stops only ``from_open``."""

    def __init__(self, container, hold, delay=0.0, from_open=False):
        super().__init__(container, 0.0)
        self.hold, self.later, self.go, self.opened = hold, delay, threading.Event(), False
        self.from_open = from_open

    def decode(self, *args):
        first, self.opened = not self.opened, True
        for frame in self._container.decode(*args):
            if (self.from_open or not first) and frame.time * 30 > self.hold - 0.5:
                self.go.wait(10)
                time.sleep(self.later)
            yield frame


@pytest.fixture
def container(monkeypatch):
    """``container(wrap)``: Videos made after it read their file through ``wrap(container)``."""
    open_video = video_module._open_video

    def wrapped(wrap):
        def opened(path):
            container, stream = open_video(path)
            return wrap(container), stream

        monkeypatch.setattr(video_module, "_open_video", opened)

    return wrapped


@pytest.fixture
def seeks(monkeypatch):
    """Records seeks as frame numbers at 30 fps: ``seeks.video`` each new time the Video
    passes to its decoder, ``seeks.decoder`` each time the decoder goes back to a keyframe."""
    record = SimpleNamespace(video=[], decoder=[])
    video_seek, decoder_seek = video_module.Video._seek, video_module._Decoder._seek

    def on_video(video, at):
        record.video.append(round(at * 30))
        return video_seek(video, at)

    def on_decoder(decoder, at):
        record.decoder.append(round(at * 30))
        return decoder_seek(decoder, at)

    monkeypatch.setattr(video_module.Video, "_seek", on_video)
    monkeypatch.setattr(video_module._Decoder, "_seek", on_decoder)
    return record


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


def live_frames(video, seconds, scale=None):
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
        time.sleep((SCALE if scale is None else scale) / 60)
        now = time.perf_counter()
        n += 1
        _state.frame_num, _state.last_frame_time = n, now - last
        last = now
        video_module._advance_all()
        before = time.perf_counter()
        frame = shown(video)
        rows.append((now - start, video.time, frame, time.perf_counter() - before))
    return rows


@pytest.mark.perf  # the decoder thread must keep up in real time: serial, after the parallel run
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
            time.sleep(0.05 * SCALE)  # the decoder had the whole draw to catch up
            seen.append((video.time, shown(video)))
        for t, n in seen:
            assert n == int(t * 30 + 1e-6), seen
        assert seen[-1][1] == 30  # 20 frames of 50 ms: 30 video frames, many dropped
    finally:
        video.release()


@pytest.mark.perf  # a read-time bound: serial, after the parallel run
def test_live_reads_never_wait_for_a_slow_decoder(tmp_path, slow_decoder, monkeypatch):
    """A decoder slower than real time (50 ms a frame on a 30 fps clip): reads stay
    instant, time follows the clock, and the frame shown lags by a bounded amount. At real
    time, not scaled: a scaled decoder is no longer behind the clock, and a read that waited
    for one frame would then pass the bound."""
    slow_decoder(0.05)
    monkeypatch.setattr(video_module, "_CATCH_UP", 0.5)
    monkeypatch.setattr(_state, "frame_num", 0)
    clip = write_clip(tmp_path / "slow.mp4", frames=120)  # 4 s: longer than the 2.5 s played
    video = kiln.Video(clip)
    try:
        rows = live_frames(video, 2.5, scale=1.0)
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
    assert max(lags) < (0.5 + 12 * 0.05) + 0.3 + 0.03
    assert rows[-1][2] >= 45  # it kept moving: 0.5 s would be frame 15


def test_a_pinned_clock_waits_for_the_exact_frame_of_a_slow_decoder(clip, slow_decoder):
    slow_decoder(0.02 * SCALE)
    assert play(clip, 12) == list(range(12))
    assert play(clip, 12, setup=lambda v: setattr(v, "speed", 3)) == [3 * n for n in range(10)] + [
        29,
        29,
    ]


def test_a_pinned_clock_raises_when_the_decoder_never_gets_there(clip, slow_decoder, monkeypatch):
    slow_decoder(0.1)
    monkeypatch.setattr(video_module, "_PINNED_WAIT", 0.05)
    with pinned_clock(30), pytest.raises(TimeoutError, match="didn't reach 0.500 s within 0.05 s"):
        _state.frame_num = 0
        video = kiln.Video(clip)
        try:
            video.time = 0.5
            video.pixels  # noqa: B018
        finally:
            video.release()


def test_a_pinned_read_tried_again_after_a_timeout_waits_again(long_clip, container, monkeypatch):
    """A pinned read that timed out with the next frame decoded but not yet known to be
    exact, read again in the same frame once the decoder goes on: the exact frame."""
    held = []
    container(lambda c: held.append(HeldContainer(c, hold=64)) or held[-1])
    monkeypatch.setattr(video_module, "_PINNED_WAIT", 0.3)
    with pinned_clock(30):
        _state.frame_num, _state.last_frame_time = 0, 0.0
        video = kiln.Video(long_clip)
        try:
            assert shown(video) == 0
            video.time = 61 / 30  # from the keyframe at 60; it stops with 63 decoded
            assert shown(video) == 61
            video.play()
            _state.frame_num, _state.last_frame_time = 1, 1 / 30
            video_module._advance_all()
            with pytest.raises(TimeoutError):  # 62 is decoded, 63 not converted yet
                video.pixels  # noqa: B018
            held[-1].go.set()
            assert shown(video) == 62
        finally:
            held[-1].go.set()
            video.release()


def test_a_seek_still_shows_its_frame_once_decoded_while_paused(long_gop_clip, slow_decoder, frame):
    """Live, a seek waits only briefly; the frame shown is picked again in later frames
    until the exact one arrives, even paused."""
    slow_decoder(DECODE)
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
        deadline = time.monotonic() + 10  # 80 frames at DECODE take 0.16 s, more under load
        while video._decoder.landed_at != pytest.approx(80 / 30) and time.monotonic() < deadline:
            time.sleep(0.01)
        frame(2)
        assert shown(video) == 80 and video.new_frame and video.time == pytest.approx(80 / 30)
        frame(3)
        assert shown(video) == 80 and not video.new_frame
    finally:
        video.release()


# The live tests run at 0.2 of real time: a frame of the sketch lasts TICK (a 30 fps sketch's
# 33 ms), the test decoders take DECODE a frame (10 ms), keeping the decoder's speed against the
# sketch's. The read bounds (5 and 8 ms: a GIL switch, not a decode) don't scale.
SCALE = 0.2
TICK = SCALE / 30
DECODE = SCALE * 0.01


def assert_reads_never_wait(reads):
    """Reads that never wait for the decoder: under 5 ms, give or take one GIL switch (5 ms)
    while the worker converts a frame. Under 8 ms, so a wait for a seek's frames (12 or
    more at DECODE) fails. A wait for one frame (2 ms here) passes: the real-time 50 ms decoder
    test and the 40 ms one catch that."""
    reads = sorted(reads)
    assert reads[int(0.95 * len(reads))] < 0.005 and reads[-1] < 0.008, reads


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
        time.sleep(TICK)
    return seen, reads


@pytest.mark.perf  # a read-time bound: serial, after the parallel run
def test_a_time_held_still_every_frame_never_waits(long_gop_clip, slow_decoder, frame):
    """A slider held still sets the same time every frame: one seek, and no read waits
    for it; the frame before stays up until the target is decoded."""
    slow_decoder(DECODE)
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


@pytest.mark.perf  # a read-time bound: serial, after the parallel run
def test_scrubbing_forward_every_frame_never_waits_and_moves_on(long_gop_clip, slow_decoder, frame):
    """Scrubbing one frame forward per frame on a clip with one keyframe: the decoder goes
    on from where it is instead of starting again from the keyframe each frame."""
    slow_decoder(DECODE)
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


@pytest.mark.perf  # a read-time bound: serial, after the parallel run
def test_scrubbing_back_every_frame_shows_each_seek_that_lands(long_clip, slow_decoder, frame):
    """Scrubbing one frame back per frame, each seek decoding up to a GOP (12 frames at
    10 ms, longer than a frame): a seek waits for the one under way to land, so pictures
    keep coming, each one a frame the sketch asked for, and no read waits."""
    slow_decoder(DECODE)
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


@pytest.mark.perf  # a read-time bound: serial, after the parallel run
def test_a_time_held_still_while_playing_never_waits(long_clip, slow_decoder, frame, seeks):
    """``time`` set to the same value every frame of a playing video (the clock moves it
    on, the sketch sets it back): the frame stays that time's, and no read waits."""
    slow_decoder(DECODE)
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
            time.sleep(TICK)
    finally:
        video.release()
    assert_reads_never_wait(reads)
    assert set(seen) <= {0, 45} and seen[-10:] == [45] * 10, seen
    assert seeks.video == [45], seeks  # the frame landing at 45 is known to be exact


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


def test_held_still_paused_seeks_once(long_gop_clip, slow_decoder, frame, seeks):
    """The same time set every frame: one seek, then nothing."""
    slow_decoder(DECODE)
    frame(0)
    video = kiln.Video(long_gop_clip)
    try:
        shown(video)
        seen, _ = set_time_every_frame(video, frame, [45 / 30] * 30)
    finally:
        video.release()
    assert seeks.video == [45] and seeks.decoder == [45], seeks
    assert seen[-1] == 45


@pytest.mark.perf  # a read-time bound: serial, after the parallel run
def test_scrubbing_back_on_a_long_gop_shows_seeks_landing(long_gop_clip, slow_decoder, frame):
    """Back one frame per frame on a clip with one keyframe: each seek decodes from frame 0
    (most of a second), so a seek waits for the one under way to land, and pictures come."""
    slow_decoder(DECODE)
    frame(0)
    video = kiln.Video(long_gop_clip)
    try:
        assert shown(video) == 0
        targets = [80 - n for n in range(75)]
        seen, reads = set_time_every_frame(video, frame, [t / 30 for t in targets])
    finally:
        video.release()
    assert_reads_never_wait(reads)
    later = [n for n in seen if n != 0]
    assert set(later) <= set(targets) and len(set(later)) >= 2, seen


@pytest.mark.perf  # a read-time bound: serial, after the parallel run
def test_jumping_between_two_times_shows_both(long_gop_clip, slow_decoder, frame):
    """A/B compare: 0.3 s and 2.7 s in turn, every frame, on a clip with one keyframe."""
    slow_decoder(DECODE)
    frame(0)
    video = kiln.Video(long_gop_clip)
    try:
        assert shown(video) == 0
        seen, reads = set_time_every_frame(video, frame, [(0.3, 2.7)[n % 2] for n in range(45)])
    finally:
        video.release()
    assert_reads_never_wait(reads)
    assert {9, 81} <= set(seen) <= {0, 9, 81}, seen


def test_a_target_set_again_as_it_lands_is_not_decoded_again(long_clip, container, frame, seeks):
    """45, then 80, then 45 again before the decoder took 80: the frame for 45 is already
    decoded, so the decoder shows it again rather than go back to the keyframe."""
    held = []
    container(lambda c: held.append(HeldContainer(c, hold=46)) or held[-1])
    frame(0)
    video = kiln.Video(long_clip)
    try:
        assert shown(video) == 0
        frame(1)
        video.time = 45 / 30
        time.sleep(0.3 * SCALE)  # the decoder decodes 45, then stops before 46
        frame(2)
        video.time = 80 / 30
        video.time = 45 / 30
        held[-1].go.set()  # 46 decoded: 45 lands, then the decoder takes the seek to 45
        time.sleep(0.3 * SCALE)
        ring = list(video._decoder.ring)
        assert all(a[1] is not b[1] for a, b in zip(ring, ring[1:], strict=False)), ring
        frame(3)
        assert shown(video) == 45
        assert seeks.video == [45, 80, 45] and seeks.decoder == [45], seeks
    finally:
        held[-1].go.set()
        video.release()


def test_a_far_seek_made_while_another_decodes_lets_it_land(long_clip, container, frame, seeks):
    """A seek to 42, then to 87 before 42 is decoded: the decoder doesn't skip ahead to 87
    (more than a second away) before 42 lands, so both show."""
    held = []
    container(lambda c: held.append(HeldContainer(c, hold=40, delay=0.03 * SCALE)) or held[-1])
    frame(0)
    video = kiln.Video(long_clip)
    try:
        assert shown(video) == 0
        video.time = 0.3  # decoded on past the keyframe at 12: the GOP is known
        deadline = time.monotonic() + 2
        n = 0
        while shown(video) != 9 and time.monotonic() < deadline:
            n += 1
            frame(n)  # a read is kept for the frame: the next frame picks the decoded one
            time.sleep(0.01 * SCALE)
        assert shown(video) == 9
        time.sleep(0.2 * SCALE)
        n += 1
        frame(n)
        video.time = 1.4  # from the keyframe at 36: stops before 40
        time.sleep(0.2 * SCALE)
        video.time = 2.9
        held[-1].go.set()
        seen = []
        while time.monotonic() < deadline + 2 and (not seen or seen[-1] != 87):
            n += 1
            frame(n)
            seen.append(shown(video))
            time.sleep(0.005 * SCALE)
    finally:
        held[-1].go.set()
        video.release()
    assert 42 in seen and seen[-1] == 87, seen
    assert seeks.decoder == [42, 87], seeks


def test_live_time_set_back_then_nudged_into_dropped_frames_shows_the_right_one(long_clip, frame):
    """Live, a playing video set back to 1 s every frame while the clock moves it 0.1 s on
    (the frames it passes are dropped), then paused and nudged to 1.05 s: frame 31 shows,
    not frame 30 kept as if it were exact."""
    frame(0)
    video = kiln.Video(long_clip)
    try:
        video.play()
        shown(video)
        for n in range(1, 8):
            frame(n)
            _state.last_frame_time = 0.1
            video_module._advance_all()
            video.time = 1.0
            shown(video)
            time.sleep(0.05 * SCALE)  # the decoder fills its ring
        frame(8)
        video_module._advance_all()
        video.time = 1.0
        video.pause()
        shown(video)
        frame(9)
        video.time = 1.05
        for n in range(10, 30):
            frame(n)
            seen = shown(video)
            time.sleep(0.02 * SCALE)
    finally:
        video.release()
    assert seen == 31 and not video._dirty


@pytest.mark.parametrize("loop", [False, True])
def test_a_stream_without_key_flags_seeks_back_on_a_pinned_clock(long_clip, container, loop):
    """Frames that never say they are keyframes (an open-GOP stream without IDR frames):
    a seek back still seeks."""
    container(NoKeyContainer)
    with pinned_clock(30):
        _state.frame_num = 0
        video = kiln.Video(long_clip)
        video.loop = loop
        try:
            video.time = 2.5
            assert shown(video) == 75
            video.time = 0.5
            assert shown(video) == 15
            video.time = 0.9
            assert shown(video) == 27
        finally:
            video.release()


def test_a_stream_without_key_flags_seeks_back_and_plays_on_live(long_clip, container, frame):
    container(NoKeyContainer)
    frame(0)
    video = kiln.Video(long_clip)
    try:
        shown(video)
        seen, _ = set_time_every_frame(video, frame, [2.5] * 15)
        assert seen[-1] == 75, seen
        seen, _ = set_time_every_frame(video, frame, [0.5] * 15)
        assert seen[-1] == 15 and not video._dirty, seen
        rows = live_frames(video, 0.6 * SCALE)  # and the decoder isn't stuck on a full ring
        assert rows[-1][2] >= 15 + 10 * SCALE, rows
    finally:
        video.release()


@pytest.mark.parametrize("fps, speed", [(24, 2), (30, 2)])
@pytest.mark.parametrize("decoder", ["ahead", "behind"])
def test_a_pinned_time_set_back_and_on_shows_the_exact_frame_on_every_run(
    long_clip, slow_decoder, fps, speed, decoder
):
    """On a pinned clock, a playing video set back to 1 s every frame (the clock moves it
    on and the frames it passes are dropped), then nudged into those frames, in the same
    frame or after a pause: the exact frame, on every run, whether the decoder had time to
    run ahead or fell behind."""
    if decoder == "behind":
        slow_decoder(0.005 * SCALE)
    rest = 0.05 * SCALE if decoder == "ahead" else 0.0

    def run():
        seen = []
        with pinned_clock(fps):
            _state.frame_num, _state.last_frame_time = 0, 0.0
            video = kiln.Video(long_clip)
            try:
                video.speed = speed
                video.play()
                shown(video)
                for n in range(1, 10):
                    _state.frame_num, _state.last_frame_time = n, 1 / fps
                    video_module._advance_all()
                    video.time = 1.0
                    if n == 6:
                        video.time = 1.05  # in the same frame, playing
                    elif n == 7:
                        video.pause()
                    elif n >= 8:
                        video.time = 1.05  # after a pause, in the next frame
                    seen.append(shown(video))
                    time.sleep(rest)
            finally:
                video.release()
        return seen

    expected = [30] * 5 + [31, 30, 31, 31]
    assert run() == expected
    assert run() == expected


class JitterContainer(SlowContainer):
    """A container whose decoding takes a random 0 to 1 ms a frame, drawn from ``rng``;
    with ``nokey``, its frames never say they are keyframes."""

    def __init__(self, container, rng, nokey=False):
        super().__init__(container, 0.0)
        self.rng, self.nokey = rng, nokey

    def decode(self, *args):
        for frame in self._container.decode(*args):
            time.sleep(self.rng.choice((0.0, 0.0, 0.0, 0.0002, 0.0005, 0.001)))
            yield NoKeyFrame(frame) if self.nokey else frame


def exact_frame(t, frames=90, fps=30, eps=1e-3):
    """The frame of a ``write_clip`` clip at time ``t``: the last whose timestamp is at
    or before it (within the slack), the last frame from the end on."""
    d = frames / fps
    position = min(max(t, 0.0), d - 2 * eps)
    return min(math.floor((position + eps) * fps + 1e-9), frames - 1)


def random_pinned_run(clip, nokey, seed, delay_seed, frames=12):
    """Renders ``frames`` frames of a 3 s, 30 fps ``write_clip`` clip on a pinned clock,
    with ``time`` set as drawn from ``seed`` (held, stepped forward a little or a lot, back,
    jumps, set back and nudged, paused, played, sped up or not, looped or not, stopped,
    released), the decoder taking random times drawn from ``delay_seed``. Returns per
    frame (the time, the frame shown), or None for a frame not read."""
    plan = random.Random(seed)
    fps, speed = plan.choice((24, 30)), plan.choice((1.0, 2.5))
    kinds = ("none", "hold", "step", "far", "back", "jump", "nudge", "pause", "play", "speed")
    kinds += ("loop", "stop", "release")
    steps = [(plan.choice(kinds), plan.random(), plan.random() < 0.15) for _ in range(frames)]
    delays = random.Random(delay_seed)
    open_video = video_module._open_video
    video_module._open_video = lambda path: (
        lambda opened: (JitterContainer(opened[0], delays, nokey), opened[1])
    )(open_video(path))
    seen = []
    try:
        with pinned_clock(fps):
            _state.frame_num, _state.last_frame_time = 0, 0.0
            video = kiln.Video(clip)
            try:
                video.speed = speed
                video.play()
                held = 0.0

                def set_time(seconds):
                    video.time = seconds
                    assert video.time == min(max(seconds, 0.0), 3.0), (seed, seconds)
                    return seconds

                for n, (kind, r, unread) in enumerate(steps, start=1):
                    _state.frame_num, _state.last_frame_time = n, 1 / fps
                    video_module._advance_all()
                    t = video.time
                    if kind == "hold":
                        set_time(held)
                    elif kind == "step":
                        held = set_time(t + 0.01 + 0.2 * r)
                    elif kind == "far":
                        held = set_time(t + 0.5 + r)
                    elif kind == "back":
                        held = set_time(t - 0.01 - r)
                    elif kind == "jump":
                        held = set_time(3.2 * r)
                    elif kind == "nudge":  # set back to the time held, then on a little
                        set_time(held)
                        held = set_time(held + 0.01 + 0.1 * r)
                    elif kind == "loop":
                        video.loop = not video.loop
                    elif kind == "stop":
                        video.stop()
                    elif kind == "release":
                        video.release()  # the read opens it again
                    elif kind == "pause":
                        video.pause()
                    elif kind == "play":
                        video.play()
                    elif kind == "speed":
                        video.speed = 3.5 - video.speed
                    if unread:
                        seen.append(None)
                    else:
                        seen.append((video.time, shown(video)))
                    time.sleep(delays.choice((0.0, 0.0, 0.001, 0.003)))  # the decoder runs on
            finally:
                video.release()
    finally:
        video_module._open_video = open_video
    return seen


@pytest.fixture(scope="module")
def gop30_clip(tmp_path_factory):
    """Three seconds at 30 fps, keyframes every 30 frames."""
    return write_clip(tmp_path_factory.mktemp("clips") / "gop30.mp4", frames=90, keyframes=30)


def test_a_pinned_clock_shows_the_exact_frame_whatever_the_times_set(
    gop30_clip, long_gop_clip, long_clip
):
    """Random sequences of times set, on clips with keyframes every 30 frames, one
    keyframe, and no key flags: every frame read is the exact one for its time, under
    two different sets of decoder timings."""
    clips = [(gop30_clip, False), (long_gop_clip, False), (long_clip, True)]
    for seed in range(6):
        clip, nokey = clips[seed % 3]
        first = random_pinned_run(clip, nokey, seed, delay_seed=2 * seed)
        for t_and_frame in first:
            if t_and_frame is not None:
                t, frame = t_and_frame
                assert frame == exact_frame(t), (seed, first)
        assert random_pinned_run(clip, nokey, seed, delay_seed=2 * seed + 1) == first, seed


def test_a_pinned_time_set_back_then_played_slower_shows_the_exact_frame(long_clip):
    """On a pinned clock at 24 fps, playing at speed 2.5 drops frames 1 and 2 on the way
    to 0.104 s; set back to 0 (the frame shown), then played on at speed 1 to 1/24 s:
    frame 1, which a set back without a seek would have lost."""
    with pinned_clock(24):
        _state.frame_num, _state.last_frame_time = 0, 0.0
        video = kiln.Video(long_clip)
        try:
            video.speed = 2.5
            video.play()
            assert shown(video) == 0
            time.sleep(0.05 * SCALE)  # the decoder fills its ring
            _state.frame_num, _state.last_frame_time = 1, 1 / 24
            video_module._advance_all()
            video.time = 0.0
            assert shown(video) == 0
            video.speed = 1
            _state.frame_num = 2
            video_module._advance_all()
            assert shown(video) == 1
        finally:
            video.release()


def test_a_pinned_time_held_still_while_playing_neither_seeks_nor_marks_a_new_frame(
    long_gop_clip,
):
    """On a pinned clock, a playing video set to 0.9 s every frame (a slider left alone
    during a render): no seek, one new picture, the same under two decoder timings."""

    def run(delay_seed):
        delays = random.Random(delay_seed)
        open_video, seek = video_module._open_video, video_module._Decoder._seek
        seeks = []
        video_module._open_video = lambda path: (
            lambda opened: (JitterContainer(opened[0], delays), opened[1])
        )(open_video(path))
        video_module._Decoder._seek = lambda decoder, at: seeks.append(at) or seek(decoder, at)
        try:
            with pinned_clock(30):
                _state.frame_num, _state.last_frame_time = 0, 0.0
                video = kiln.Video(long_gop_clip)
                try:
                    shown(video)
                    video.play()
                    seen = []
                    for n in range(1, 13):
                        _state.frame_num, _state.last_frame_time = n, 1 / 30
                        video_module._advance_all()
                        video.time = 0.9
                        seen.append((shown(video), video.new_frame))
                        time.sleep(delays.choice((0.0, 0.002)))
                finally:
                    video.release()
        finally:
            video_module._open_video, video_module._Decoder._seek = open_video, seek
        return seen, seeks

    expected = ([(27, True)] + [(27, False)] * 11, [])
    assert run(1) == expected
    assert run(2) == expected


@pytest.mark.parametrize("rest", [0.0, 0.03 * SCALE])
def test_loop_turned_off_as_it_wraps_plays_the_next_lap_to_its_end(clip, rest):
    """Loop on, 10 fps pinned clock on a 1 s clip; loop turned off in the frame the video
    wraps: the second lap plays to its end, whether or not the decoder had reached the
    end of the file before."""
    with pinned_clock(10):
        _state.frame_num, _state.last_frame_time = 0, 0.0
        video = kiln.Video(clip)
        try:
            video.loop = True
            video.play()
            shown(video)
            seen = []
            for n in range(1, 16):
                _state.frame_num, _state.last_frame_time = n, 0.1
                video_module._advance_all()
                if video.loop and n == 10:
                    video.loop = False  # it wrapped in this frame
                seen.append((round(video.time, 2), shown(video)))
                time.sleep(rest)
        finally:
            video.release()
    assert seen[9:] == [(0.0, 0), (0.1, 3), (0.2, 6), (0.3, 9), (0.4, 12), (0.5, 15)], seen


@pytest.mark.perf  # the decoder thread must keep up in real time: serial, after the parallel run
def test_live_loop_turned_off_as_it_wraps_moves_on(clip, container, frame):
    """Live, loop turned off after the video wrapped, before the decoder reached the end
    of the file (held before frame 29): the second lap plays on, rather than frame 29
    staying up as if exact."""
    held = []
    container(lambda c: held.append(HeldContainer(c, hold=29, from_open=True)) or held[-1])
    frame(0)
    video = kiln.Video(clip)
    try:
        video.loop = True
        video.play()
        shown(video)
        for n in range(1, 11):
            frame(n)
            _state.last_frame_time = 0.1
            video_module._advance_all()
            shown(video)
            time.sleep(0.01 * SCALE)
        assert video._lap == 1
        video.loop = False
        held[-1].go.set()
        seen = []
        for n in range(11, 16):
            frame(n)
            _state.last_frame_time = 0.1
            video_module._advance_all()
            time.sleep(0.03 * SCALE)
            seen.append(shown(video))
        deadline = time.monotonic() + 10
        while (seen[-1] != 15 or video._dirty) and time.monotonic() < deadline:
            time.sleep(0.005)  # poll for the decoder to land frame 15, not a fixed sleep
            seen.append(shown(video))
    finally:
        held[-1].go.set()
        video.release()
    assert seen[-1] == 15 and not video._dirty, seen


@pytest.mark.perf  # a read-time bound: serial, after the parallel run
def test_live_reads_never_wait_on_a_decoder_slower_than_a_frame(long_clip, slow_decoder, frame):
    """At 40 ms a frame, a read that waited for one frame would take more than 40 ms: held
    still, scrubbed forward and back, jumps, and held still while playing, no read takes
    8 ms."""
    slow_decoder(0.04)
    frame(0)
    video = kiln.Video(long_clip)
    try:
        shown(video)
        times = [45 / 30] * 8 + [(46 + n) / 30 for n in range(8)]
        times += [(70 - n) / 30 for n in range(8)] + [(0.3, 2.7)[n % 2] for n in range(8)]
        _, reads = set_time_every_frame(video, frame, times)
        video.play()
        for n in range(len(times) + 1, len(times) + 9):
            frame(n)
            _state.last_frame_time = 1 / 30
            video_module._advance_all()
            video.time = 1.0
            before = time.perf_counter()
            shown(video)
            reads.append(time.perf_counter() - before)
            time.sleep(1 / 30)
    finally:
        video.release()
    assert max(reads) < 0.008, sorted(reads)[-5:]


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


@pytest.fixture(scope="module")
def raw_clip(tmp_path_factory):
    return write_clip(tmp_path_factory.mktemp("raw") / "raw.h264", frames=20, format="h264")


def test_a_raw_stream_that_cannot_seek_loops_by_reading_again_from_the_start(raw_clip):
    seen = play(raw_clip, 45, setup=lambda v: setattr(v, "loop", True))
    assert seen == [n % 20 for n in range(45)]


def test_a_raw_stream_seeks_by_reading_forward(raw_clip):
    def each(video, frame):
        if frame == 10:
            video.time = 0.2  # frame 6
        return shown(video)

    assert play(raw_clip, 14, each=each)[10:] == [6, 7, 8, 9]


def test_a_raw_stream_stops_to_its_first_frame_and_plays_again_after_its_end(raw_clip):
    def each(video, frame):
        if frame == 10:
            video.stop()
        return shown(video)

    assert play(raw_clip, 14, each=each)[10:] == [0, 0, 0, 0]

    def again(video, frame):
        if frame == 24:
            video.play()
        return shown(video)

    seen = play(raw_clip, 28, each=again)
    assert seen[19:24] == [19] * 5
    assert seen[24:] == [0, 1, 2, 3]


def test_a_raw_stream_reads_again_after_release_at_a_later_time(raw_clip):
    with pinned_clock(30):
        _state.frame_num, _state.last_frame_time = 0, 0.0
        video = kiln.Video(raw_clip)
        try:
            video.time = 0.2
            video.release()
            assert shown(video) == 6
        finally:
            video.release()


def test_time_rejects_infinity_like_nan(clip):
    video = kiln.Video(clip)
    try:
        for bad in (math.inf, -math.inf, math.nan):
            with pytest.raises(ValueError, match="Video.time"):
                video.time = bad
    finally:
        video.release()


def test_a_huge_speed_wraps_the_loop_at_once(clip):
    with pinned_clock(30):
        _state.frame_num, _state.last_frame_time = 0, 0.0
        video = kiln.Video(clip)
        try:
            video.loop = True
            video.speed = 1e12
            video.play()
            _state.frame_num, _state.last_frame_time = 1, 1 / 30
            start = time.perf_counter()
            video_module._advance_all()
            assert time.perf_counter() - start < 0.5  # the old loop took minutes
            # 1e12 / 30 s into a 1 s clip: 33333333333 laps and a third of a second.
            assert video._lap == 33333333333
            assert video._time == pytest.approx(1 / 3, abs=2e-3)
        finally:
            video.release()


@pytest.mark.timeout(30)
def test_a_stream_that_is_not_a_file_raises_instead_of_opening_again(raw_clip, tmp_path):
    """A pipe has no start to read from again: reopening it would wait for a new writer."""
    import os

    fifo = tmp_path / "pipe.h264"
    os.mkfifo(fifo)
    data = raw_clip.read_bytes()

    def write():
        with open(fifo, "wb") as pipe:
            pipe.write(data)

    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    with pinned_clock(30):
        _state.frame_num, _state.last_frame_time = 0, 0.0
        video = kiln.Video(fifo)
        try:
            video.loop = True
            video.play()
            with pytest.raises(RuntimeError, match="can't seek"):
                for n in range(1, 60):
                    _state.frame_num, _state.last_frame_time = n, 1 / 30
                    video_module._advance_all()
                    _ = video.pixels
                    time.sleep(0.02)
        finally:
            video.release()
    writer.join(5)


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
