"""kiln.Sample, the sample player: files rendered offline, compared sample for sample."""

import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile

import kiln
from kiln.sound import _shared
from kiln.sound._shared import KIND_SAMPLE, V_ACTIVE, V_KIND, VOICE_W
from kiln.sound.offline import _reset, render
from kiln.sound.sequencer import VELOCITY

SR = 48000
BUFFER = 256  # offline renders run in buffers of this many frames; a play starts on one
block = _shared.block
voices = block[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(-1, VOICE_W)


def noise(frames: int, channels: int = 1, level: float = 0.1, seed: int = 1) -> np.ndarray:
    """Quiet noise (far below the limiter's ceiling) with no exact zeros, as float32."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.2, 1.0, (frames, channels)) * rng.choice((-level, level), (frames, 1))
    return x.astype(np.float32)


def write(path, audio: np.ndarray, rate: int = SR, subtype: str = "FLOAT"):
    soundfile.write(path, audio, rate, subtype=subtype)
    return path


def heard(seconds: float) -> np.ndarray:
    """``seconds`` of output from now, with the limiter's lookahead taken off, as float64."""
    latency = _shared.limiter_latency()
    return render(seconds + latency / SR)[latency:].astype(np.float64)


def sample_voices() -> int:
    return int(((voices[:, V_ACTIVE] != 0.0) & (voices[:, V_KIND] == KIND_SAMPLE)).sum())


def test_a_mono_wav_plays_sample_for_sample_at_volume_1_speed_1_centre(tmp_path):
    x = noise(4800)
    sample = kiln.Sample.load(write(tmp_path / "a.wav", x))
    assert sample.duration == pytest.approx(0.1)
    sample.play()
    out = heard(0.15)
    # Identical: a mono bus at the centre has unity gain, so every sample is the file's.
    assert np.array_equal(out[:4800, 0], x[:, 0]) and np.array_equal(out[:4800, 1], x[:, 0])
    assert not out[4800:].any()  # and it stops at the end of the file
    assert sample_voices() == 0 and not sample.playing


def test_a_stereo_wav_keeps_its_channels_at_the_centre(tmp_path):
    x = noise(4800, channels=2)
    sample = kiln.Sample.load(write(tmp_path / "stereo.wav", x))
    sample.play()
    out = heard(0.15)
    # Each channel is scaled by 1/sqrt(2) in the voice and sqrt(2) by its hard-panned
    # bus: equal to the file within float32 rounding (a last-bit difference at most).
    np.testing.assert_allclose(out[:4800], x, rtol=0, atol=1e-7)
    assert not out[4800:].any()


def test_speed_2_plays_every_other_frame_in_half_the_length(tmp_path):
    x = noise(4801)
    sample = kiln.Sample.load(write(tmp_path / "a.wav", x))
    sample.speed = 2.0
    sample.play()
    out = heard(0.15)[:, 0]
    assert np.count_nonzero(out) == 2401  # ceil(4801 / 2)
    assert np.array_equal(out[:2401], x[::2, 0])


def test_speed_between_frames_interpolates_smoothly(tmp_path):
    t = np.arange(9600) / SR
    x = (0.3 * np.sin(2 * np.pi * 3000.0 * t)).astype(np.float32)[:, None]
    sample = kiln.Sample.load(write(tmp_path / "sine.wav", x))
    sample.speed = 1.5
    sample.play()
    out = heard(0.25)[:, 0]
    assert out[6399] != 0.0 and not out[6400:].any()  # 9600 frames at 1.5 a sample
    expected = 0.3 * np.sin(2 * np.pi * 4500.0 * np.arange(6400) / SR)
    # Cubic, on a high sine (the last frames read past the end of the file, as silence):
    # the error is 1.7e-4 where linear interpolation, halfway between frames, is off by 5.8e-3.
    assert np.abs(out[:6390] - expected[:6390]).max() < 1e-3


def test_eight_overlapping_plays_sum(tmp_path):
    x = noise(4800, level=0.05)
    sample = kiln.Sample.load(write(tmp_path / "a.wav", x))
    latency = _shared.limiter_latency()
    out = []
    for _ in range(8):  # one play at the start of each buffer
        sample.play()
        out.append(render(BUFFER / SR))
    out.append(render(0.15))
    out = np.concatenate(out)[latency:, 0].astype(np.float64)
    expected = np.zeros(8 * BUFFER + 4800)
    for k in range(8):
        expected[k * BUFFER : k * BUFFER + 4800] += x[:, 0]
    np.testing.assert_allclose(out[: len(expected)], expected, rtol=0, atol=1e-6)
    assert np.abs(out).max() > 0.2  # the plays overlap: louder than any one


def test_eight_plays_in_one_frame_start_together(tmp_path):
    x = noise(2400, level=0.05)
    sample = kiln.Sample.load(write(tmp_path / "a.wav", x))
    for _ in range(8):
        sample.play()
    out = heard(0.1)[:, 0]
    np.testing.assert_allclose(out[:2400], 8.0 * x[:, 0], rtol=0, atol=1e-6)


def test_a_file_larger_than_the_free_pool_raises_with_the_sizes(tmp_path, monkeypatch):
    path = write(tmp_path / "big.wav", noise(48000))
    monkeypatch.setattr(_shared, "_free_pool", [(0, 1000)])  # 4 kB free
    monkeypatch.setattr(_shared, "_pending_samples", [])  # the real ones stay for later
    with pytest.raises(ValueError, match=r"big\.wav needs 0\.2 MB of the sample pool"):
        kiln.Sample.load(path)
    with pytest.raises(ValueError, match=r"has 0\.0 MB of 32 MB free"):
        kiln.Sample.load(path)


def test_free_space_in_pieces_is_named(monkeypatch, tmp_path):
    path = write(tmp_path / "a.wav", noise(1000))
    monkeypatch.setattr(_shared, "_free_pool", [(0, 600), (2000, 600)])
    monkeypatch.setattr(_shared, "_pending_samples", [])
    with pytest.raises(ValueError, match="not in one piece"):
        kiln.Sample.load(path)


def test_loop_wraps_at_the_end_of_the_file(tmp_path):
    x = noise(1000)
    sample = kiln.Sample.load(write(tmp_path / "a.wav", x), loop=True)
    assert sample.loop
    sample.play()
    out = heard(2500 / SR)[:, 0]
    assert np.array_equal(out[:2500], np.tile(x[:, 0], 3)[:2500])
    assert sample.playing
    sample.stop()
    render(0.02)
    assert sample_voices() == 0


def test_loop_at_a_fractional_speed_reads_across_the_seam(tmp_path):
    t = np.arange(1000) / SR  # 10 periods of 480 Hz: the loop is seamless
    x = (0.3 * np.sin(2 * np.pi * 480.0 * t)).astype(np.float32)[:, None]
    sample = kiln.Sample.load(write(tmp_path / "loop.wav", x), loop=True)
    sample.speed = 0.73
    sample.play()
    out = heard(3000 / SR)[:, 0]
    expected = 0.3 * np.sin(2 * np.pi * 480.0 * 0.73 * np.arange(3000) / SR)
    # 3000 frames at 0.73 cross the seam twice; the cubic taps wrap around the file.
    assert np.abs(out - expected).max() < 1e-5


def test_turning_loop_off_lets_a_play_end(tmp_path):
    sample = kiln.Sample.load(write(tmp_path / "a.wav", noise(1000)), loop=True)
    sample.play()
    render(0.05)
    sample.loop = False
    render(0.05)
    assert sample_voices() == 0 and not sample.playing


def test_stop_ends_every_play_with_a_short_fade(tmp_path):
    x = noise(48000, level=0.05)
    sample = kiln.Sample.load(write(tmp_path / "a.wav", x))
    for _ in range(3):
        sample.play()
        render(BUFFER / SR)
    assert sample_voices() == 3 and sample.playing
    sample.stop()
    assert not sample.playing  # at once, though the voices fade out over 5 ms
    out = heard(0.05)[:, 0]
    fade = round(_shared.SAMPLE_RELEASE_S * SR)
    assert np.abs(out[:fade]).max() > 0.0
    assert not out[fade + 1 :].any()
    assert sample_voices() == 0


def test_a_play_and_a_stop_in_the_same_frame_sound_one_buffer(tmp_path):
    sample = kiln.Sample.load(write(tmp_path / "a.wav", noise(4800)))
    sample.play()
    sample.stop()
    out = heard(0.05)[:, 0]
    assert np.count_nonzero(out) > 0
    assert sample_voices() == 0


def test_a_flac_loads(tmp_path):
    x = noise(4800, channels=2)
    path = write(tmp_path / "a.flac", x, subtype="PCM_16")
    stored, rate = soundfile.read(path, dtype="float32")  # 16-bit, as the file holds it
    sample = kiln.Sample.load(path)
    sample.play()
    out = heard(0.15)
    np.testing.assert_allclose(out[:4800], stored, rtol=0, atol=1e-7)


def test_a_44100_hz_file_is_resampled_once_to_the_stream_rate(tmp_path):
    frames = 44100
    t = np.arange(frames) / 44100
    x = (0.3 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)[:, None]
    sample = kiln.Sample.load(write(tmp_path / "a.wav", x, rate=44100))
    assert sample.duration == pytest.approx(1.0)
    frames = block[_shared.param(sample._voices._slot, _shared.P_CTRL + _shared.SM_FRAMES)]
    assert frames == 48000  # round(44100 * 48000 / 44100)
    sample.play()
    out = heard(1.1)[:, 0]
    assert np.count_nonzero(out) == 48000
    expected = 0.3 * np.sin(2 * np.pi * 1000.0 * np.arange(48000) / SR)
    # The same tone at the new rate, apart from the filter's settling at either end.
    assert np.abs(out[200:47800] - expected[200:47800]).max() < 1e-3


def test_a_looped_44100_hz_file_has_no_seam_after_resampling(tmp_path):
    t = np.arange(44100) / 44100  # 1000 periods: the file loops seamlessly
    x = (0.5 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)[:, None]
    path = write(tmp_path / "loop.wav", x, rate=44100)
    sample = kiln.Sample.load(path, loop=True)
    sample.play()
    out = heard(1.0)[:48000, 0]
    expected = 0.5 * np.sin(2 * np.pi * 1000.0 * np.arange(48000) / SR)
    # Taps past either end read the other end, so the seam is as clean as the middle.
    assert np.abs(out - expected).max() < 1e-3
    assert np.abs(out[:100] - expected[:100]).max() < 1e-3
    assert np.abs(out[-100:] - expected[-100:]).max() < 1e-3


def test_volume_and_pan_on_a_mono_file(tmp_path):
    x = noise(2400)
    sample = kiln.Sample.load(write(tmp_path / "a.wav", x))
    sample.volume = 0.5
    sample.pan = -1.0
    assert sample.volume == 0.5 and sample.pan == -1.0
    sample.play()
    out = heard(0.1)
    # Equal power, unity at the centre: hard left is sqrt(2) on the left, nothing right.
    np.testing.assert_allclose(out[:2400, 0], 0.5 * math.sqrt(2.0) * x[:, 0], atol=1e-6)
    assert np.abs(out[:, 1]).max() < 1e-9


def test_pan_on_a_stereo_file_turns_the_other_channel_down(tmp_path):
    x = noise(2400, channels=2)
    sample = kiln.Sample.load(write(tmp_path / "a.wav", x))
    sample.pan = 1.0
    sample.play()
    out = heard(0.1)
    assert np.abs(out[:, 0]).max() < 1e-7
    np.testing.assert_allclose(out[:2400, 1], math.sqrt(2.0) * x[:, 1], atol=1e-6)


def test_settings_are_clamped_and_nan_is_refused(tmp_path):
    sample = kiln.Sample.load(write(tmp_path / "a.wav", noise(100)))
    sample.speed = 100.0
    sample.volume = 3.0
    sample.pan = -5.0
    assert (sample.speed, sample.volume, sample.pan) == (16.0, 1.0, -1.0)
    for name in ("speed", "volume", "pan"):
        with pytest.raises(ValueError, match="NaN"):
            setattr(sample, name, math.nan)


def test_load_errors_are_clear(tmp_path):
    with pytest.raises(FileNotFoundError):
        kiln.Sample.load(tmp_path / "missing.wav")
    with pytest.raises(ValueError, match="3 channels"):
        kiln.Sample.load(write(tmp_path / "three.wav", noise(100, channels=3)))
    with pytest.raises(TypeError, match="Sample.load"):
        kiln.Sample()


def test_a_dropped_samples_pool_run_is_reused(tmp_path):
    path = write(tmp_path / "a.wav", noise(48000, channels=2))
    _shared.reclaim_samples()
    free = list(_shared._free_pool)
    sample = kiln.Sample.load(path)
    first = sample._run
    sample.play()
    render(0.05)
    del sample  # its play fades out; then its run of the pool is free again
    render(0.05)
    again = kiln.Sample.load(path)
    assert again._run == first
    del again
    _shared.reclaim_samples()
    assert _shared._free_pool == free


def test_a_run_a_voice_still_reads_is_not_reused(tmp_path):
    path = write(tmp_path / "a.wav", noise(48000))
    sample = kiln.Sample.load(path)
    run = sample._run
    sample.play()
    render(0.01)
    del sample  # the kernel has not rendered its fade yet: the voice still reads the run
    other = kiln.Sample.load(path)
    assert other._run != run
    render(0.05)
    _shared.reclaim_samples()
    start, length = run
    assert any(s <= start and start + length <= s + n for s, n in _shared._free_pool)


def test_running_out_of_slots_says_samples_and_instruments_share_them(tmp_path, monkeypatch):
    stereo = write(tmp_path / "s.wav", noise(100, channels=2))
    mono = write(tmp_path / "m.wav", noise(100))
    monkeypatch.setattr(_shared, "_free_slots", list(_shared._free_slots[:1]))  # one left
    with pytest.raises(RuntimeError, match=r"share 64 slots.*stereo.*2"):
        kiln.Sample.load(stereo)  # needs two
    kept = kiln.Sample.load(mono)  # the failed load gave its slot back: this takes it
    with pytest.raises(RuntimeError, match="share 64 slots"):
        kiln.Sample.load(mono)
    del kept


def test_the_size_is_checked_before_the_file_is_read(tmp_path, monkeypatch):
    path = write(tmp_path / "big.wav", noise(48000))
    monkeypatch.setattr(_shared, "_free_pool", [(0, 1000)])
    monkeypatch.setattr(_shared, "_pending_samples", [])

    def read(*args, **kwargs):
        raise AssertionError("the whole file was read before its size was checked")

    monkeypatch.setattr(soundfile, "read", read)
    with pytest.raises(ValueError, match=r"big\.wav needs 0\.2 MB"):
        kiln.Sample.load(path)


def test_a_corrupt_file_raises_soundfiles_error(tmp_path):
    path = tmp_path / "bad.wav"
    path.write_bytes(b"not a sound file at all")
    with pytest.raises(soundfile.LibsndfileError):
        kiln.Sample.load(path)


def sample_voice(sample):
    """The state index and voice offset of ``sample``'s only sounding voice."""
    k = int(np.flatnonzero((voices[:, V_ACTIVE] != 0) & (voices[:, V_KIND] == KIND_SAMPLE))[0])
    return _shared.VOICE_OFF + k * VOICE_W


@pytest.mark.parametrize(
    "what, value",
    [
        ("SV_FRAMES", 2.0**62),  # frames * channels wraps negative in int64
        ("SV_FRAMES", 2.0**63),
        ("SV_POS", math.nan),
        ("SV_POS", math.inf),
        ("SV_POS", -1e30),
    ],
)
def test_a_corrupt_voice_is_stopped_and_releases_its_run(tmp_path, what, value):
    sample = kiln.Sample.load(write(tmp_path / "a.wav", noise(48000, channels=2)))
    sample.play()
    render(0.005)
    v = sample_voice(sample)
    block[v + _shared.V_STATE + getattr(_shared, what)] = value
    render(0.01)
    assert block[v + V_ACTIVE] == 0.0
    del sample
    _shared.reclaim_samples()  # nothing holds the run any more
    assert not _shared._pending_samples


def test_reset_gives_dropped_samples_their_runs_back(tmp_path):
    from kiln.sound.offline import _reset

    sample = kiln.Sample.load(write(tmp_path / "a.wav", noise(4800)))
    sample.play()
    render(0.05)
    run = sample._run
    del sample
    _reset()
    assert not _shared._pending_samples
    assert any(s <= run[0] and run[0] + run[1] <= s + n for s, n in _shared._free_pool)


def test_no_pool_before_the_first_load(tmp_path):
    path = write(tmp_path / "a.wav", noise(100))
    code = f"""
import kiln
from kiln.sound import _shared
from kiln.sound.offline import _reset, render
from kiln.sound.sequencer import VELOCITY
synth = kiln.Synth()
synth.note_on(220)
render(0.05)
assert _shared.pool is None and _shared.block[_shared.H_POOL] == 0.0
sample = kiln.Sample.load({str(path)!r})
assert _shared.pool is not None and _shared.pool.nbytes == 32 * 2**20
assert _shared.block[_shared.H_POOL] == _shared.pool.ctypes.data
"""
    subprocess.run(
        [sys.executable, "-c", code], check=True, env={**os.environ, "KILN_AUDIO": "offline"}
    )


# --- on the device, under a draw load --------------------------------------------------

LIVE_FRAMES = 360  # 6 s at 60 fps
LIVE_MASTER = 0.05  # they play on real speakers: quiet


def tone(frames: int, channels: int, rate: int, hz: float, level: float = 0.3) -> np.ndarray:
    t = np.arange(frames) / rate
    x = level * np.sin(2 * np.pi * hz * t)
    return np.stack([x, x * 0.7][:channels], axis=1).astype(np.float32)


def lost_buffers() -> tuple[float, float]:
    """(buffers lost, span in seconds) since the stream opened, against the stream clock."""
    from kiln.sound._shared import H_CALLS, H_SR, H_T0, H_TLAST

    time.sleep(0.05)
    span = block[H_TLAST] - block[H_T0]
    return span * block[H_SR] / block[_shared.H_BUFFER] + 1 - block[H_CALLS], span


def draw_with_10k_circles(frames: int, each_frame=None) -> None:
    """A real window (never taking focus) drawing 10k circles for ``frames`` frames."""
    pts = np.random.default_rng(0).uniform(0, 640, (10_000, 2)).tolist()

    class Load(kiln.App):
        def draw(self):
            if each_frame is not None:
                each_frame(kiln.clock.frame)
            kiln.fill(255, 160, 60)
            kiln.stroke(None)
            for x, y in pts:
                kiln.circle(x, y, 2.0)

    kiln.run(Load(), 640, 480, frames=frames)


def live_scenario(directory) -> tuple[float, float]:
    """Plays 8 Samples under the draw load, loading a resampled file at frame 90.

    Returns (lost buffers, span). The stream is rendering before the first load, so in a
    fresh process the pool's allocation happens live (before the draw load starts).
    """
    from kiln.sound._shared import H_CALLS

    kiln.master.volume = LIVE_MASTER
    kiln.SoundStream().open(sample_rate=48000, buffer_size=256)
    deadline = time.perf_counter() + 2.0
    while block[H_CALLS] < 2:  # the callback has run: the first load lands on a live stream
        assert time.perf_counter() < deadline, "the stream never called back"
        time.sleep(0.002)
    specs = [  # (channels, file rate, Hz, loop, speed, pan)
        (1, 48000, 220.0, True, 1.0, -0.8),
        (2, 48000, 330.0, True, 0.5, 0.0),
        (1, 44100, 440.0, True, 1.5, 0.6),
        (2, 22050, 262.0, True, 1.0, 0.3),
        (1, 48000, 523.0, False, 2.0, -0.2),
        (2, 44100, 392.0, False, 0.73, 0.9),
        (1, 48000, 294.0, True, 1.25, 0.0),
        (2, 48000, 349.0, False, 1.0, -0.5),
    ]
    samples = []
    for i, (channels, rate, hz, loop, speed, pan) in enumerate(specs):
        path = write(directory / f"s{i}.wav", tone(rate, channels, rate, hz), rate)
        sample = kiln.Sample.load(path, loop=loop)
        sample.volume, sample.speed, sample.pan = 0.15, speed, pan
        samples.append(sample)
    long_path = write(directory / "long.wav", tone(3 * 44100, 2, 44100, 180.0), 44100)
    loaded = []
    heard = []

    def each_frame(frame):
        if frame == 1:
            for sample in samples:
                sample.play()
        elif frame == 90:
            loaded.append(kiln.Sample.load(long_path))  # resamples 3 s, stereo, while playing
            loaded[0].volume = 0.15
            loaded[0].play()
        elif frame == 100:  # 3 s long: still sounding 10 frames later
            heard.append(loaded[0].playing)
        elif frame % 40 == 0:  # the non-looping ones are hit again
            for sample in samples:
                if not sample.loop:
                    sample.play()

    draw_with_10k_circles(LIVE_FRAMES, each_frame)
    lost, span = lost_buffers()
    assert heard == [True]
    for sample in samples + loaded:
        sample.stop()
    time.sleep(0.05)
    return lost, span


@pytest.fixture
def live(monkeypatch):
    """The device (conftest keeps it closed); a quiet master."""
    monkeypatch.delenv("KILN_AUDIO", raising=False)
    yield
    kiln.SoundStream().close()
    kiln.master.volume = 1.0


@pytest.mark.audio
@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.gpu_heavy
def test_8_samples_and_a_load_during_play_lose_no_buffers_under_the_10k_circle_load(live, tmp_path):
    from _overload import inconclusive_if_overloaded

    lost, span = live_scenario(tmp_path)
    print(f"\n8 Samples + a load while playing, 10k circles: span {span:.2f} s, lost {lost:.1f}")
    assert span > 4.0
    if abs(lost) >= 1.0:
        inconclusive_if_overloaded(f"lost buffers {lost:.1f}")
    assert abs(lost) < 1.0


@pytest.mark.audio
@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.gpu_heavy
def test_the_very_first_load_of_a_process_while_a_stream_runs_loses_no_buffers(tmp_path):
    """A fresh interpreter: the pool is allocated (32 MB, every page touched) on the live stream."""
    here = Path(__file__).parent
    code = f"""
import sys
sys.path.insert(0, {str(here)!r})
from pathlib import Path
import test_sound_player as t
from kiln.sound import _shared
assert _shared.pool is None
lost, span = t.live_scenario(Path({str(tmp_path)!r}))
t.kiln.SoundStream().close()
print("RESULT", lost, span)
"""
    env = {k: v for k, v in os.environ.items() if k != "KILN_AUDIO"}
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env
    )
    assert done.returncode == 0, done.stderr
    lost, span = map(float, done.stdout.split("RESULT")[1].split())
    print(f"\nfirst load of the process, live: span {span:.2f} s, lost {lost:.1f}")
    assert span > 4.0
    if abs(lost) >= 1.0:
        from _overload import inconclusive_if_overloaded

        inconclusive_if_overloaded(f"lost buffers {lost:.1f}")
    assert abs(lost) < 1.0


@pytest.mark.audio
def test_dropped_samples_memory_comes_back_only_after_the_stream_passed_the_release(live, tmp_path):
    from kiln.sound._shared import H_FRAMES

    kiln.master.volume = LIVE_MASTER
    kiln.SoundStream().open(sample_rate=48000, buffer_size=256)
    wait = _shared.SAMPLE_RELEASE_S * SR + _shared.RECLAIM_BUFFERS * BUFFER
    path = write(tmp_path / "a.wav", tone(48000, 2, 48000, 300.0))

    def free(offset, length) -> bool:
        return any(s <= offset and offset + length <= s + n for s, n in _shared._free_pool)

    # The window is about 16 ms: a pause between the drop and the check can let it pass, so
    # try a few drops and require that at least one was checked inside it.
    checked = 0
    for _ in range(5):
        sample = kiln.Sample.load(path, loop=True)
        sample.volume = 0.1
        sample.play()
        time.sleep(0.1)
        offset, length = sample._run
        del sample  # dropped while playing
        (dropped,) = [d for o, _, d in _shared._pending_samples if o == offset]
        _shared.reclaim_samples()
        advanced = block[H_FRAMES] - dropped  # read after: the call saw no more than this
        if advanced < wait:  # the release has not passed: nothing may come back yet
            assert any(o == offset for o, _, _ in _shared._pending_samples)
            assert not free(offset, length)
            checked += 1
            break
    assert checked, "every drop was checked after its release window had passed"
    deadline = time.perf_counter() + 2.0
    while block[H_FRAMES] - dropped < wait + 4 * BUFFER:
        assert time.perf_counter() < deadline, "the stream stopped rendering"
        time.sleep(0.002)
    _shared.reclaim_samples()
    assert not _shared._pending_samples and free(offset, length)


def test_a_dropped_samples_memory_is_kept_while_the_engine_is_busy(tmp_path, monkeypatch):
    """A given-up stream may still call back (#46): the engine is busy, and the clock does not
    say the release passed, so nothing is freed until it is not busy."""
    from kiln.sound import _engine

    sample = kiln.Sample.load(write(tmp_path / "a.wav", tone(4800, 1, 48000, 300.0)))
    sample.play()
    render(0.05)
    offset, length = sample._run
    monkeypatch.setattr(_engine, "_busy", lambda: True)
    assert _shared.engine_running()
    del sample
    _shared.reclaim_samples()
    assert len(_shared._pending_samples) == 1
    assert not any(s <= offset and offset + length <= s + n for s, n in _shared._free_pool)
    monkeypatch.undo()
    render(0.02)  # the dropped Sample's voices stop
    _shared.reclaim_samples()
    assert not _shared._pending_samples


def test_the_pool_outlives_module_teardown_at_exit():
    """A given-up stream may call back while the interpreter clears the modules, after the
    block's other holders may be gone: the pool is pinned by a reference no module owns."""
    import gc
    import weakref

    _shared._make_pool()
    alive = weakref.ref(_shared.pool)
    _shared.pool = None  # the module's reference goes, as at exit
    gc.collect()
    kept = alive()
    _shared.pool = kept  # put it back for the other tests, however this ends
    del kept
    assert alive() is not None


def test_a_voice_failure_that_is_not_slot_exhaustion_reaches_the_caller(tmp_path, monkeypatch):
    from kiln.sound import player

    def no_device(*args, **kwargs):
        raise RuntimeError("no default output audio device")

    monkeypatch.setattr(player, "_Voices", no_device)
    with pytest.raises(RuntimeError, match="no default output audio device"):
        kiln.Sample.load(write(tmp_path / "m.wav", noise(100)))


def test_a_device_error_after_the_last_slot_is_taken_reaches_the_caller(tmp_path, monkeypatch):
    from kiln.sound import instrument

    def no_device():
        raise RuntimeError("no default output audio device")

    monkeypatch.setattr(_shared, "_free_slots", list(_shared._free_slots[:1]))  # one left
    monkeypatch.setattr(instrument, "_ensure_output", no_device)
    with pytest.raises(RuntimeError, match="no default output audio device"):
        kiln.Sample.load(write(tmp_path / "m.wav", noise(100)))


@pytest.mark.parametrize("channels", [1, 2])
def test_a_sequencer_plays_a_sample_to_its_end(tmp_path, channels):
    x = noise(9000, channels)  # longer than a step (6000 frames at 120 bpm), so two hits overlap
    clap = kiln.Sample.load(write(tmp_path / "clap.wav", x))
    seq = kiln.Sequencer(bpm=120)
    seq.pattern(clap, "xX..............", gate=0.1)
    _reset()
    seq.start()
    out = heard(0.5)
    want = np.zeros((24000, 2))
    want[:9000] += VELOCITY * x
    want[6000:15000] += x
    assert np.allclose(out, want, atol=1e-6)
    assert [(h.instrument, h.step) for h in seq.heard()] == [(clap, 0), (clap, 1)]
    seq.stop()


def test_a_sequencer_holds_a_looping_sample_for_its_gate(tmp_path):
    pad = kiln.Sample.load(write(tmp_path / "pad.wav", noise(1000)), loop=True)
    seq = kiln.Sequencer(bpm=120)
    seq.pattern(pad, "x...............", gate=0.5)
    _reset()
    seq.start()
    out = heard(0.25)
    assert np.abs(out[:3000]).min() > 0.0  # half a step
    assert not out[3000 + 480 :].any()  # then its short fade
    seq.stop()


@pytest.mark.parametrize("channels", [1, 2])
def test_a_ramp_moves_a_samples_controls(tmp_path, channels):
    pad = kiln.Sample.load(write(tmp_path / "pad.wav", noise(1000, channels)), loop=True)
    seq = kiln.Sequencer(bpm=240)
    seq.ramp(pad, "pan", 0.0, 1.0, bars=1)
    seq.ramp(pad, "volume", 1.0, 0.5, bars=1)
    _reset()
    pad.play()
    seq.start()
    out = heard(1.3)
    assert np.abs(out[:2000, 0]).max() > 0.05 and np.abs(out[-2000:, 0]).max() < 1e-3
    assert np.abs(out[-2000:, 1]).max() > 0.0
    assert (pad.pan, pad.volume) == (1.0, 0.5)
    with pytest.raises(ValueError, match="it has pan, speed, volume"):
        seq.ramp(pad, "cutoff", 1.0, 2.0, bars=1)
    seq.stop()
    pad.stop()
    render(0.05)
