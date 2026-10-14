"""Analysis of the sound: master.spectrum and master.level, offline."""

import math

import numpy as np
import pytest
from conftest import raises_bad_type

import kiln
from kiln.sound import _shared, offline
from kiln.sound import analysis as an

SR = 48000


_moved: list = []  # (H_RING_POS, H_FRAMES) as a test found them, once it moves them by hand


@pytest.fixture(autouse=True)
def fresh():
    an._reset()
    _shared.block[_shared.RING_OFF : _shared.RING_OFF + 2 * _shared.RING_LEN] = 0.0
    _moved.clear()
    try:
        yield
    finally:  # a test that moved the ring counter or the clock by hand puts them back
        if _moved:
            ring_pos, frames = _moved[0]
            _shared.block[_shared.H_RING_POS] = ring_pos
            _shared.block[_shared.H_FRAMES] = frames
        an._reset()


def play_sine(freq: float, amplitude: float, seconds: float = 0.2) -> np.ndarray:
    """Renders ``seconds`` of a sine through the kernel's mix bus, as an instrument would.

    The kernel only knows instruments, so this writes the sine straight into the ring
    the way ``mix`` does, in buffer-sized steps.
    """
    from kiln.sound._shared import H_BUFFER, H_FRAMES, H_RING_POS, RING_LEN, RING_OFF, block

    if not _moved:
        _moved.append((block[H_RING_POS], block[H_FRAMES]))
    buffer = int(block[H_BUFFER])
    total = int(seconds * SR)
    start = int(block[H_FRAMES])
    t = (start + np.arange(total)) / SR
    x = amplitude * np.sin(2 * math.pi * freq * t)
    for i in range(0, total, buffer):
        chunk = x[i : i + buffer]
        pos = int(block[H_RING_POS])
        idx = (pos + np.arange(len(chunk))) % RING_LEN
        block[RING_OFF + idx] = chunk
        block[H_RING_POS] = pos + len(chunk)
        block[H_FRAMES] += len(chunk)
    return x


def test_sine_peaks_in_the_band_that_contains_it():
    play_sine(1000.0, 0.5)
    bands = kiln.master.spectrum(64)
    edges = an._band_edges(64, SR)
    expected = int(np.searchsorted(edges, 1000.0) - 1)
    assert edges[expected] <= 1000.0 < edges[expected + 1]
    # The window's skirt can spill one band either side, but the peak is the sine's band.
    assert int(np.argmax(bands)) in (expected, expected + 1, expected - 1)
    assert bands[int(np.argmax(bands))] > 0.85  # -6 dBFS is 0.925 on the 0..1 scale
    assert bands[0] < 0.2 and bands[-1] < 0.2  # far from the sine: quiet
    assert 0.0 <= bands.min() and bands.max() <= 1.0


def test_sine_peak_band_holds_at_other_resolutions():
    for n_bands in (16, 128):
        an._reset()
        play_sine(1000.0, 0.5)
        bands = kiln.master.spectrum(n_bands)
        edges = an._band_edges(n_bands, SR)
        peak = int(np.argmax(bands))
        assert edges[peak] <= 1000.0 * 1.06 and edges[peak + 1] >= 1000.0 / 1.06


def test_band_edges_are_log_spaced_from_40_to_16k():
    edges = an._band_edges(128, SR)
    assert edges[0] == pytest.approx(40.0) and edges[-1] == pytest.approx(16000.0)
    assert np.allclose(np.diff(np.log(edges)), np.diff(np.log(edges))[0])


def test_level_of_a_minus_6_dbfs_sine():
    play_sine(1000.0, 10 ** (-6 / 20))
    assert kiln.master.level() == pytest.approx(0.354, rel=0.02)


def test_silence_reads_zero():
    assert kiln.master.level() == 0.0
    assert kiln.master.spectrum(32).max() == 0.0


def test_values_fall_back_slowly():
    play_sine(1000.0, 0.5)
    loud = kiln.master.level()
    play_sine(1000.0, 0.0, seconds=0.12)  # silence for about one time constant
    quieter = kiln.master.level()
    assert 0.25 * loud < quieter < 0.5 * loud  # 1/e = 0.37


def test_reads_the_newest_sample_the_counter_announces():
    """Offline, the newest sample read is the one the ring's write counter points at."""
    play_sine(440.0, 0.5, seconds=0.05)
    samples, pos = an._latest("output", 256)
    assert pos == int(_shared.block[_shared.H_FRAMES])
    expected = 0.5 * np.sin(2 * math.pi * 440.0 * (pos - 1) / SR)
    assert samples[-1] == pytest.approx(expected, abs=1e-9)


def test_reads_the_samples_the_kernel_wrote():
    synth = kiln.Synth()
    synth.note_on(220)
    audio = offline.render(0.1)
    samples, pos = an._latest("output", 1024)
    assert np.allclose(samples, audio[-1024:, 0], atol=1e-6)
    assert pos == int(_shared.block[_shared.H_FRAMES])
    assert kiln.master.level() > 0.02
    assert kiln.master.spectrum(16).max() > 0.2
    del synth


def test_input_source_is_silent_without_a_microphone():
    offline.render(0.05)
    assert kiln.mic.level() == 0.0
    assert kiln.mic.spectrum(8).max() == 0.0


def test_bad_arguments():
    with pytest.raises(ValueError, match="source"):
        an._level("speaker")
    with pytest.raises(ValueError, match="bands"):
        kiln.master.spectrum(0)


@pytest.mark.audio
def test_spectrum_follows_the_running_device_stream(monkeypatch):
    """On the device (silent: gain 0), the spectrum reads the live ring while the stream runs."""
    monkeypatch.delenv("KILN_AUDIO", raising=False)  # setup opens the device
    import time

    kiln.master.volume = 0.0
    stream = kiln.SoundStream()
    stream.open(sample_rate=48000, buffer_size=256)
    try:
        synth = kiln.Synth()
        synth.cutoff = 8000
        synth.note_on(440)
        deadline = time.perf_counter() + 1.0
        seen = []
        while time.perf_counter() < deadline:
            time.sleep(1 / 60)
            seen.append((kiln.master.level(), kiln.master.spectrum(32)))
        level, bands = seen[-1]
        assert level > 0.02
        # 440 Hz sits in the lower half of 40 Hz-16 kHz, in log spacing (band 15 of 32 is ~800 Hz).
        assert int(np.argmax(bands)) < 20
        assert bands.max() > 0.5
        synth.note_off()
    finally:
        stream.close()
        kiln.master.volume = 1.0


def test_kernel_survives_an_empty_input_buffer():
    """An open input whose buffer is NULL or empty reads as silence, not a crash."""
    from kiln.sound._kernel import mix

    block = _shared.block
    block[_shared.H_IN_CH] = 1
    try:
        out = np.zeros(2 * 256, dtype=np.float32)
        mix(block, out, np.zeros(0, dtype=np.float32), 256, 0.0, 0.0)
        samples, _ = an._latest("input", 256)
        assert not samples.any()
    finally:
        block[_shared.H_IN_CH] = 0


def test_waveform_starts_at_a_rising_zero_crossing():
    x = play_sine(440.0, 0.5, seconds=0.1)
    wave = kiln.master.waveform(256)
    assert wave.shape == (256,)
    # The trigger is the rising crossing of the window's own mean (a partial cycle leaves
    # an offset of up to ~0.03 here, set by the start phase), so the line starts at the
    # first sample at or above that mean, less than one sample step (2 pi f A / sr) above
    # it, and on the way up.
    mean = x[-512:].mean()
    step = 2 * math.pi * 440.0 * 0.5 / SR
    assert 0.0 <= wave[0] - mean < step and wave[1] > wave[0]
    # It is the ring's own samples, in order: a stretch of the sine just played.
    assert np.isin(np.round(wave, 9), np.round(x[-512:], 9)).all()


def test_waveform_of_silence_and_bad_sizes():
    assert not kiln.master.waveform(64).any()
    with pytest.raises(ValueError, match="n must"):
        kiln.master.waveform(1)
    with pytest.raises(ValueError, match="source"):
        an._waveform(64, "speaker")


@pytest.mark.slow
@pytest.mark.gpu
def test_audio_reactive_example_draws_the_sound_and_follows_the_mouse(pinned_clock):
    import importlib.util
    import sys
    from pathlib import Path

    from kiln.testing import MouseMove, render_frames

    examples = Path(__file__).resolve().parent.parent / "examples"
    sys.path.insert(0, str(examples))
    try:
        spec = importlib.util.spec_from_file_location("ex11", examples / "11_audio_reactive.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(examples))

    def run(mouse_y):
        an._reset()
        app = module.AudioReactiveExample()
        app.levels = []

        def on_frame(_):
            offline.render(1 / 60)
            app.levels.append(app.level)

        events = [(0, MouseMove(320, mouse_y))]
        pixels = render_frames(app, frames=90, size=(640, 480), events=events, on_frame=on_frame)
        return app, pixels

    dark, pixels = run(480)  # bottom edge: the darkest filter
    assert pixels[..., :3].any()
    bright, _ = run(0)  # top edge: the brightest
    # The pinned clock makes every frame 1/60 s, the same as the audio rendered per frame. The
    # level still depends on the notes' starting phases, which the kernel seeds from the sample
    # clock the test starts at (it varies with the tests before this one): the dark filter's
    # level in the last half second ranged 0.0047 to 0.0103 over 32 start clocks. So the gate
    # is "not silent" (silence reads 0), not a level the dark filter may not reach.
    assert max(dark.levels[-30:]) > 0.002 and max(bright.levels[-30:]) > 0.002
    assert dark.cutoff == pytest.approx(module.DARK_HZ)
    assert bright.cutoff == pytest.approx(module.BRIGHT_HZ)
    # The picture follows the sound: opening the filter lifts the upper half of the spectrum.
    assert bright.bands[32:].sum() > 1.2 * dark.bands[32:].sum()


def test_waveform_never_reads_the_chunk_being_written():
    """The writer may be filling MAX_FRAMES samples ahead of the counter: a read keeps clear."""
    from kiln.sound._shared import MAX_FRAMES, RING_LEN, RING_OFF, block

    assert 2 * an.MAX_WAVEFORM + MAX_FRAMES <= RING_LEN
    with pytest.raises(ValueError, match="n must"):
        kiln.master.waveform(an.MAX_WAVEFORM + 1)
    # A chunk half written: the samples before the counter are a ramp, the chunk ahead of it
    # (what the writer is filling) is garbage. The widest read must see only the ramp.
    pos = int(block[_shared.H_RING_POS])
    ramp = np.arange(2 * an.MAX_WAVEFORM) - an.MAX_WAVEFORM  # crosses zero going up
    idx = (pos - len(ramp) + np.arange(len(ramp))) % RING_LEN
    block[RING_OFF + idx] = ramp / an.MAX_WAVEFORM
    ahead = (pos + np.arange(MAX_FRAMES)) % RING_LEN
    block[RING_OFF + ahead] = 99.0
    wave = kiln.master.waveform(an.MAX_WAVEFORM)
    assert wave.shape == (an.MAX_WAVEFORM,) and np.abs(wave).max() <= 1.0


@pytest.mark.slow
def test_reader_never_tears_against_a_paced_writer():
    """A thread writes 256-frame chunks every 5.3 ms, as the audio thread does; reads stay whole."""
    import threading
    import time

    from kiln.sound._atomics import publish
    from kiln.sound._shared import H_RING_POS, RING_LEN, RING_OFF, block

    chunk, period = 256, 256 / SR
    stop = threading.Event()
    start = int(block[H_RING_POS])

    def writer():
        pos = start
        due = time.perf_counter()
        while not stop.is_set():
            idx = (pos + np.arange(chunk)) % RING_LEN
            block[RING_OFF + idx] = pos + np.arange(chunk)  # each sample is its own index
            publish(block, H_RING_POS, float(pos + chunk))
            pos += chunk
            due += period
            time.sleep(max(0.0, due - time.perf_counter()))

    thread = threading.Thread(target=writer)
    thread.start()
    reads = tears = 0
    try:
        deadline = time.perf_counter() + 1.5
        while time.perf_counter() < deadline:
            out = np.zeros(2048)
            pos = an._read_ring(block, 0, out)
            if pos - start < 2048:  # the window still holds what was in the ring before
                continue
            reads += 1
            tears += int(not np.array_equal(np.diff(out), np.ones(2047)))
    finally:
        stop.set()
        thread.join()
        block[H_RING_POS] = start  # the writer moved the counter; put it back
    assert reads > 1000
    assert tears == 0


@pytest.mark.audio
def test_device_data_is_at_most_a_buffer_and_a_frame_old(monkeypatch):
    """On the running device (gain 0), the ring's counter tracks the clock to within a buffer."""
    monkeypatch.delenv("KILN_AUDIO", raising=False)  # setup opens the device
    import time

    kiln.master.volume = 0.0
    stream = kiln.SoundStream()
    stream.open(sample_rate=48000, buffer_size=256)
    try:
        synth = kiln.Synth()
        synth.note_on(220)
        time.sleep(0.3)
        samples = []
        for _ in range(120):
            time.sleep(1 / 60)
            frames = int(_shared.block[_shared.H_FRAMES])  # read first: the counter only grows
            _, pos = an._latest("output", 64)
            samples.append((time.perf_counter(), frames, pos))
        # (Earlier tests moved the counter without the frame clock: compare to the first lead.)
        lead = samples[0][2] - samples[0][1]
        for _, frames, pos in samples:
            assert 0 <= (pos - frames) - lead + 256 <= 512  # within a buffer either way
        # The counter keeps real time: against the wall clock it never lags or leads by more
        # than one buffer plus one 60 fps frame (the sampling interval).
        t = np.array([s[0] for s in samples])
        p = np.array([s[2] for s in samples], dtype=float)
        drift = p - (t - t[0]) * SR
        drift -= np.median(drift)
        assert np.abs(drift).max() <= 256 + SR / 60
        synth.note_off()
    finally:
        stream.close()
        kiln.master.volume = 1.0


def test_volume_is_clamped_and_does_not_blank_the_analysis():
    try:
        kiln.master.volume = 2.0
        assert kiln.master.volume == 1.0
        kiln.master.volume = -1.0
        assert kiln.master.volume == 0.0
        synth = kiln.Synth()
        synth.note_on(220)
        audio = offline.render(0.1)
        assert not audio.any()  # muted
        assert kiln.master.level() > 0.02  # but the ring was written before the gain
        del synth
    finally:
        kiln.master.volume = 1.0


def test_bands_must_be_an_int():
    with raises_bad_type(ValueError, match="bands", param="bands"):
        kiln.master.spectrum(8.5)
