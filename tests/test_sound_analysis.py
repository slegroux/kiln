"""Analysis of the sound: get_spectrum and get_level, offline."""

import math

import numpy as np
import pytest

import kiln
from kiln.sound import _shared, offline
from kiln.sound import analysis as an

SR = 48000


@pytest.fixture(autouse=True)
def fresh():
    an._reset()
    _shared.block[_shared.RING_OFF : _shared.RING_OFF + 2 * _shared.RING_LEN] = 0.0
    yield
    an._reset()


def play_sine(freq: float, amplitude: float, seconds: float = 0.2) -> np.ndarray:
    """Renders ``seconds`` of a sine through the kernel's mix bus, as an instrument would.

    The kernel only knows instruments, so this writes the sine straight into the ring
    the way ``mix`` does, in buffer-sized steps.
    """
    from kiln.sound._shared import H_BUFFER, H_FRAMES, H_RING_POS, RING_LEN, RING_OFF, block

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
    bands = kiln.get_spectrum(64)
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
        bands = kiln.get_spectrum(n_bands)
        edges = an._band_edges(n_bands, SR)
        peak = int(np.argmax(bands))
        assert edges[peak] <= 1000.0 * 1.06 and edges[peak + 1] >= 1000.0 / 1.06


def test_band_edges_are_log_spaced_from_40_to_16k():
    edges = an._band_edges(128, SR)
    assert edges[0] == pytest.approx(40.0) and edges[-1] == pytest.approx(16000.0)
    assert np.allclose(np.diff(np.log(edges)), np.diff(np.log(edges))[0])


def test_level_of_a_minus_6_dbfs_sine():
    play_sine(1000.0, 10 ** (-6 / 20))
    assert kiln.get_level() == pytest.approx(0.354, rel=0.02)


def test_silence_reads_zero():
    assert kiln.get_level() == 0.0
    assert kiln.get_spectrum(32).max() == 0.0


def test_values_fall_back_slowly():
    play_sine(1000.0, 0.5)
    loud = kiln.get_level()
    play_sine(1000.0, 0.0, seconds=0.12)  # silence for about one time constant
    quieter = kiln.get_level()
    assert 0.25 * loud < quieter < 0.5 * loud  # 1/e = 0.37


def test_data_is_at_most_a_buffer_and_a_frame_old():
    play_sine(440.0, 0.5, seconds=0.05)
    samples, pos = an._latest("output", 256)
    block = _shared.block
    buffer = block[_shared.H_BUFFER]
    # The counter is the number of samples ever written, so the newest sample read is
    # the newest one the audio thread had published.
    assert pos == int(block[_shared.H_FRAMES])
    age = (block[_shared.H_FRAMES] - pos) / SR  # seconds the data lags the stream clock
    assert age <= (buffer + 1) / SR + 1 / 60
    expected = 0.5 * np.sin(2 * math.pi * 440.0 * (pos - 1) / SR)
    assert samples[-1] == pytest.approx(expected, abs=1e-9)


def test_reads_the_samples_the_kernel_wrote():
    synth = kiln.Synth()
    synth.note_on(220)
    audio = offline.render(0.1)
    samples, pos = an._latest("output", 1024)
    assert np.allclose(samples, audio[-1024:, 0], atol=1e-6)
    assert pos == int(_shared.block[_shared.H_FRAMES])
    assert kiln.get_level() > 0.02
    assert kiln.get_spectrum(16).max() > 0.2
    del synth


def test_input_source_is_silent_without_a_microphone():
    offline.render(0.05)
    assert kiln.get_level("input") == 0.0
    assert kiln.get_spectrum(8, "input").max() == 0.0


def test_bad_arguments():
    with pytest.raises(ValueError, match="source"):
        kiln.get_level("speaker")
    with pytest.raises(ValueError, match="n_bands"):
        kiln.get_spectrum(0)


@pytest.mark.audio
def test_spectrum_follows_the_running_device_stream():
    """On the device (silent: gain 0), the spectrum reads the live ring while the stream runs."""
    import time

    block = _shared.block
    block[_shared.H_OUT_GAIN] = 0.0
    stream = kiln.SoundStream()
    stream.setup(sample_rate=48000, buffer_size=256)
    try:
        synth = kiln.Synth()
        synth.cutoff = 8000
        synth.note_on(440)
        deadline = time.perf_counter() + 1.0
        seen = []
        while time.perf_counter() < deadline:
            time.sleep(1 / 60)
            seen.append((kiln.get_level(), kiln.get_spectrum(32)))
        level, bands = seen[-1]
        assert level > 0.02
        # 440 Hz sits in the lower half of 40 Hz-16 kHz, in log spacing (band 15 of 32 is ~800 Hz).
        assert int(np.argmax(bands)) < 16
        assert bands.max() > 0.5
        synth.note_off()
    finally:
        stream.close()
        block[_shared.H_OUT_GAIN] = 1.0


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
    wave = kiln.get_waveform(256)
    assert wave.shape == (256,)
    assert wave[0] >= 0.0 and wave[1] > wave[0]  # on the way up
    assert abs(wave[0]) < 0.5 * math.sin(2 * math.pi * 440.0 / SR) * 1.01  # within a sample of zero
    # It is the ring's own samples, in order: a stretch of the sine just played.
    assert np.isin(np.round(wave, 9), np.round(x[-512:], 9)).all()


def test_waveform_of_silence_and_bad_sizes():
    assert not kiln.get_waveform(64).any()
    with pytest.raises(ValueError, match="n must"):
        kiln.get_waveform(1)
    with pytest.raises(ValueError, match="source"):
        kiln.get_waveform(64, "speaker")


def test_audio_reactive_example_draws_the_sound_and_follows_the_mouse():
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
        pixels = render_frames(
            app,
            frames=90,
            size=(640, 480),
            events=[(0, MouseMove(320, mouse_y))],
            on_frame=lambda _: offline.render(1 / 60),
        )
        return app, pixels

    dark, pixels = run(480)  # bottom edge: the darkest filter
    assert pixels[..., :3].any()
    bright, _ = run(0)  # top edge: the brightest
    assert dark.level > 0.01 and bright.level > 0.01
    assert dark.cutoff == pytest.approx(module.DARK_HZ)
    assert bright.cutoff == pytest.approx(module.BRIGHT_HZ)
    # The picture follows the sound: opening the filter lifts the upper half of the spectrum.
    assert bright.bands[32:].sum() > 1.2 * dark.bands[32:].sum()
