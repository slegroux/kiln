"""Kiln's DSP units and the analog Synth voice, measured against their analytic behaviour.

Every gate of the plan's item 3 is here, on the units directly and through
``offline.render`` (the real-time kernel, no audio device). Run with ``-s`` to
see the measured values.
"""

import math

import numpy as np
import pytest
from numba import njit

import kiln
from kiln.sound.dsp import env, lfo, osc
from kiln.sound.dsp import filter as flt
from kiln.sound.dsp.delay import delay_l
from kiln.sound.offline import render

SR = 48000
SR2 = 2 * SR  # the analog voice's oversampled rate


# --- Unit drivers: run a unit over a whole signal, compiled ----------------------------


@njit
def _osc_decimated(shape, freq, width, n):
    """``n`` samples at SR of a waveform made at 4x and decimated twice, as the voice does."""
    st = np.zeros(14)
    out = np.empty(n)
    dt = freq / (4 * SR)
    t = 0.0
    for i in range(n):
        y = np.zeros(2)
        for h in range(2):
            x = np.zeros(2)
            for q in range(2):
                x[q] = osc.wave(shape, t, dt, width)
                t += dt
                t -= math.floor(t)
            y[h] = flt.halfband_down(st, 8, x[0], x[1], flt.HALFBAND_4X_EVEN, flt.HALFBAND_4X_ODD)
        out[i] = flt.halfband_down(st, 0, y[0], y[1], flt.HALFBAND_EVEN, flt.HALFBAND_ODD)
    return out


@njit
def _osc_plain(shape, freq, width, sr, n):
    out = np.empty(n)
    dt = freq / sr
    t = 0.0
    for i in range(n):
        out[i] = osc.wave(shape, t, dt, width)
        t += dt
        t -= math.floor(t)
    return out


@njit
def _filter(kind, x, g, param):
    """kind 0..2: SVF mode with damping ``param``; 3: ladder with feedback ``param``."""
    st = np.zeros(4)
    out = np.empty(len(x))
    for i in range(len(x)):
        if kind == 3:
            out[i] = flt.ladder(st, 0, x[i], g, param)
        else:
            out[i] = flt.svf(st, 0, x[i], g, param, kind)
    return out


@njit
def _decimate(x):
    st = np.zeros(8)
    out = np.empty(len(x) // 2)
    for i in range(len(out)):
        out[i] = flt.halfband_down(
            st, 0, x[2 * i], x[2 * i + 1], flt.HALFBAND_EVEN, flt.HALFBAND_ODD
        )
    return out


@njit
def _adsr(attack, decay, sustain, release, sr, hold, n):
    """Level and stage per sample: gate on at 0, off at ``hold``."""
    st = np.zeros(3)
    level = np.empty(n)
    stage = np.empty(n)
    a = env.rc_coef(attack, sr, env.ATTACK_RATIO)
    d = env.rc_coef(decay, sr, env.DECAY_RATIO)
    r = env.rc_coef(release, sr, env.RELEASE_RATIO)
    env.adsr_gate(st, 0, True)
    for i in range(n):
        if i == hold:
            env.adsr_gate(st, 0, False)
        level[i] = env.adsr(st, 0, a, d, sustain, r)
        stage[i] = st[1]
    return level, stage


@njit
def _noise(n, color, seed):
    st = np.zeros(8)
    osc.seed(st, 0, seed)
    out = np.empty(n)
    for i in range(n):
        w = osc.white(st, 0)
        out[i] = osc.pink(st, 1, w) if color == 1 else w
    return out


@njit
def _drift(n, sr, seed):
    st = np.zeros(2)
    osc.seed(st, 0, seed)
    a, scale = osc.drift_coefs(sr)
    out = np.empty(n)
    for i in range(n):
        out[i] = osc.drift(st, 1, osc.white(st, 0), a, scale)
    return out


@njit
def _lfo(rate, shape, sr, n):
    st = np.zeros(3)
    osc.seed(st, 2, 1)
    out = np.empty(n)
    for i in range(n):
        out[i] = lfo.lfo(st, 0, rate / sr, shape, 2)
    return out


@njit
def _delay(x, length, delay):
    st = np.zeros(length + 1)
    out = np.empty(len(x))
    for i in range(len(x)):
        out[i] = delay_l(st, 0, length, x[i], delay)
    return out


# --- Measurement helpers -------------------------------------------------------------


def spectrum(x, sr):
    """Power spectrum (Blackman-Harris window) and its frequencies."""
    n = len(x)
    k = np.arange(n)
    w = (
        0.35875
        - 0.48829 * np.cos(2 * np.pi * k / n)
        + 0.14128 * np.cos(4 * np.pi * k / n)
        - 0.01168 * np.cos(6 * np.pi * k / n)
    )
    return np.abs(np.fft.rfft(x * w)) ** 2, np.fft.rfftfreq(n, 1 / sr)


def harmonic_db(x, sr, f0, harmonics):
    """Level of each harmonic of ``f0``, dB, from the summed power around its bin."""
    power, freqs = spectrum(x, sr)
    bw = 6 * sr / len(x)
    return np.array(
        [10 * np.log10(power[np.abs(freqs - h * f0) < bw].sum() + 1e-300) for h in harmonics]
    )


def alias_db(x, sr, f0, top=20000.0):
    """Energy outside the harmonics of ``f0``, 20 Hz to ``top``, relative to the fundamental."""
    power, freqs = spectrum(x, sr)
    bw = 6 * sr / len(x)
    harmonic = np.zeros(len(freqs), bool)
    for h in range(1, int(sr / 2 / f0) + 1):
        harmonic |= np.abs(freqs - h * f0) < bw
    fundamental = power[np.abs(freqs - f0) < bw].sum()
    alias = power[~harmonic & (freqs > 20) & (freqs < top)].sum()
    return 10 * np.log10(alias / fundamental)


def peak_hz(x, sr):
    """The strongest frequency, refined by parabolic interpolation of the log spectrum."""
    power, freqs = spectrum(x, sr)
    i = int(np.argmax(power[1:])) + 1
    a, b, c = np.log(power[i - 1 : i + 2] + 1e-300)
    return (i + 0.5 * (a - c) / (a - 2 * b + c)) * sr / len(x)


def gain_at(x, y, freq, sr):
    """The gain of ``y`` over ``x`` at ``freq`` (both steady sines), by projection."""
    t = np.arange(len(x)) / sr
    basis = np.exp(-2j * np.pi * freq * t)
    return abs(np.dot(y, basis)) / abs(np.dot(x, basis))


def inst_freq(x, sr, lo, hi):
    """Instantaneous frequency of the partial between ``lo`` and ``hi`` Hz (analytic signal)."""
    n = len(x)
    spec = np.fft.fft(x)
    freqs = np.fft.fftfreq(n, 1 / sr)
    h = np.where((freqs >= lo) & (freqs <= hi), 2.0, 0.0)  # one-sided, band-limited
    phase = np.unwrap(np.angle(np.fft.ifft(spec * h)))
    return np.diff(phase) * sr / (2 * np.pi)


def smooth(x, n):
    return np.convolve(x, np.ones(n) / n, mode="valid")


def report(name, value):
    print(f"\n  {name}: {value}")


def mono(audio):
    return audio[:, 0].astype(np.float64)


@pytest.fixture
def synth():
    """A plain Synth for measuring: one oscillator, no drift, an open filter, instant envelopes."""
    s = kiln.Synth()
    s.osc2_level = 0.0
    s.drift = 0.0
    s.attack = 0.0
    s.release = 0.0
    yield s
    s.note_off()
    render(0.05)


# --- Oscillators ---------------------------------------------------------------------

# 4 kHz itself divides 48 kHz, so every alias would land on a harmonic and hide; measure
# just around it.
ALIAS_FREQS = (3951.07, 4100.0, 4186.01)


@pytest.mark.parametrize("shape", [osc.SAW, osc.PULSE])
def test_4khz_saw_and_pulse_aliases_below_minus_40_db(shape):
    worst = max(alias_db(_osc_decimated(shape, f, 0.5, 1 << 16), SR, f) for f in ALIAS_FREQS)
    narrow = max(alias_db(_osc_decimated(shape, f, 0.1, 1 << 16), SR, f) for f in ALIAS_FREQS)
    report(f"{'saw' if shape == osc.SAW else 'pulse'} alias, worst near 4 kHz (dB)", worst)
    if shape == osc.PULSE:
        report("pulse width 0.1 alias (dB)", narrow)
        assert narrow < -40
    assert worst < -40


@pytest.mark.parametrize("wave", ["saw", "pulse"])
def test_4khz_synth_aliases_below_minus_40_db(synth, wave):
    synth.osc1_wave = wave
    synth.filter_type = "lp"
    synth.cutoff = 20000
    synth.resonance = 0.0
    synth.drive = 0.0
    worst = -999.0
    for f in ALIAS_FREQS:
        synth.note_on(f)
        render(0.05)
        worst = max(worst, alias_db(mono(render(1.0)), SR, f))
        synth.note_off()
        render(0.05)
    report(f"Synth {wave} alias near 4 kHz (dB)", worst)
    assert worst < -40


def test_triangle_odd_harmonics_fall_12_db_per_octave():
    f0 = 220.0
    harmonics = np.arange(1, 16, 2)
    for x in (_osc_plain(osc.TRIANGLE, f0, 0.5, SR, SR), _osc_decimated(osc.TRIANGLE, f0, 0.5, SR)):
        db = harmonic_db(x, SR, f0, harmonics)
        slope = np.polyfit(np.log2(harmonics), db, 1)[0]
        report("triangle slope (dB/octave)", slope)
        assert slope == pytest.approx(-12, abs=1)
        even = harmonic_db(x, SR, f0, [2, 4, 6])
        assert np.all(even < db[0] - 80)


@pytest.mark.parametrize("width", [0.1, 0.5])
def test_pwm_harmonics_match_the_analytic_amplitudes(width):
    f0 = 220.0
    x = _osc_decimated(osc.PULSE, f0, width, SR)
    n = np.arange(1, 16)
    analytic = 4 / (n * np.pi) * np.abs(np.sin(n * np.pi * width))
    keep = analytic > 0.05  # skip the nulls (every 10th harmonic at 10%, the even ones at 50%)
    # The window's coherent gain cancels in the ratio to a sine of known amplitude.
    ref = harmonic_db(np.sin(2 * np.pi * f0 * np.arange(SR) / SR), SR, f0, [1])[0]
    measured = harmonic_db(x, SR, f0, n[keep]) - ref
    error = measured - 20 * np.log10(analytic[keep])
    report(f"pulse {width:.0%} harmonic error (dB)", np.round(error, 3))
    assert np.all(np.abs(error) < 1)


def test_pink_noise_falls_3_db_per_octave_and_white_is_flat():
    centres = 50 * 2 ** np.arange(0, 8.5, 0.5)  # 50 Hz to 11 kHz

    def slope(x):
        power, freqs = spectrum(x, SR)
        db = [
            10 * np.log10(power[(freqs >= c / 2**0.25) & (freqs < c * 2**0.25)].mean())
            for c in centres
        ]
        return np.polyfit(np.log2(centres), db, 1)[0]

    pink = _noise(SR * 20, 1, 3)
    white = _noise(SR * 20, 0, 3)
    report("pink slope (dB/octave)", slope(pink))
    report("white slope (dB/octave)", slope(white))
    assert slope(pink) == pytest.approx(-3, abs=0.5)
    assert slope(white) == pytest.approx(0, abs=0.5)
    assert np.all(np.abs(white) <= 1)
    assert 0.25 < np.std(pink) / np.std(white) < 4


def test_drift_unit_stays_in_range_and_wanders():
    d = _drift(SR * 120, SR, 5)
    report("drift unit range over 2 minutes", (d.min(), d.max(), d.std()))
    assert np.all(np.abs(d) < 1)
    assert d.std() > 0.2 and d.max() > 0.5 and d.min() < -0.5


def test_synth_drift_stays_within_its_cents(synth):
    synth.osc1_wave = "sine"
    synth.filter_type = "lp"
    synth.cutoff = 20000
    synth.drift = 10.0
    freq = 440.0
    synth.note_on(freq)
    render(0.1)
    # 20 ms averages; the first and last 0.25 s ring from the FFT band limit, so drop them.
    track = smooth(inst_freq(mono(render(10.0)), SR, 300, 600), 960)[12000:-12000]
    cents = 1200 * np.log2(track / freq)
    report("Synth drift 10 cents: range over 10 s (cents)", (cents.min(), cents.max()))
    assert np.abs(cents).max() <= 10.2  # 0.2 cents of measurement slack
    assert cents.max() - cents.min() > 3  # and it does wander


# --- Filters -------------------------------------------------------------------------


def svf_analytic(mode, f, fc, damping):
    s = 1j * f / fc
    den = s * s + 2 * damping * s + 1
    return abs((1, s, s * s)[mode] / den)


def ladder_analytic(f, fc, k):
    s = 1j * f / fc
    return abs((1 + k / 2) / ((1 + s) ** 4 + k))


@pytest.mark.parametrize("fc", [250.0, 1000.0, 4000.0])
def test_svf_and_ladder_at_low_drive_match_their_analytic_responses(fc):
    g = flt.prewarp(fc, SR2)
    worst = 0.0
    for ratio in (0.5, 1.0, 2.0):
        f = fc * ratio
        n = int(SR2 * 0.5)
        x = 1e-3 * np.sin(2 * np.pi * f * np.arange(n) / SR2)
        tail = slice(n // 2, n)  # steady state
        for mode in (flt.LOWPASS, flt.BANDPASS, flt.HIGHPASS):
            for res in (0.0, 0.5):
                damping = flt.svf_damping(res)
                y = _filter(mode, x, g, damping)
                got = 20 * np.log10(gain_at(x[tail], y[tail], f, SR2))
                want = 20 * np.log10(svf_analytic(mode, f, fc, damping))
                worst = max(worst, abs(got - want))
        for res in (0.0, 0.5, 0.9):
            k = flt.LADDER_K_MAX * res
            y = _filter(3, x, g, k)
            got = 20 * np.log10(gain_at(x[tail], y[tail], f, SR2))
            want = 20 * np.log10(ladder_analytic(f, fc, k))
            worst = max(worst, abs(got - want))
    report(f"cutoff {fc:.0f} Hz: worst error vs analytic (dB)", worst)
    assert worst < 1.0


@pytest.mark.parametrize("fc", [220.0, 1000.0, 5000.0])
def test_ladder_self_oscillates_at_the_cutoff_as_a_bounded_sine(fc):
    n = SR2 * 2
    x = np.zeros(n)
    x[:8] = 0.1  # a kick to start it
    y = _filter(3, x, flt.prewarp(fc, SR2), flt.LADDER_K_MAX)
    late = _decimate(y[n // 2 :])
    f = peak_hz(late, SR)
    db = harmonic_db(late, SR, f, [1, 2, 3, 5])
    report(f"self-oscillation at cutoff {fc:.0f} Hz", (f, np.round(db - db[0], 1)))
    assert f == pytest.approx(fc, rel=0.02)
    assert np.all(db[1:] - db[0] < -30)  # a sine: every harmonic 30 dB down
    assert np.abs(late).max() > 0.3  # it sustains
    assert np.abs(y).max() <= 1 + flt.LADDER_K_MAX / 2


def test_synth_ladder_self_oscillates_at_the_cutoff(synth):
    synth.osc1_level = 0.0
    synth.noise_level = 0.002  # analog noise floor to start it
    synth.resonance = 1.0
    synth.cutoff = 1000.0
    synth.note_on(220)
    render(1.0)
    f = peak_hz(mono(render(1.0)), SR)
    report("Synth ladder at resonance 1, cutoff 1000 Hz, oscillates at", f)
    assert f == pytest.approx(1000, rel=0.02)


@pytest.mark.parametrize("filter_type", ["ladder", "lp"])
def test_raising_drive_raises_the_third_harmonic(synth, filter_type):
    synth.osc1_wave = "sine"
    synth.filter_type = filter_type
    synth.cutoff = 8000.0
    synth.resonance = 0.0
    f0 = 200.0
    synth.note_on(f0)
    h3 = []
    for drive in (0.0, 0.25, 0.5, 0.75, 1.0):
        synth.drive = drive
        render(0.1)
        db = harmonic_db(mono(render(1.0)), SR, f0, [1, 3])
        h3.append(db[1] - db[0])
    report(f"{filter_type}: 3rd harmonic re fundamental by drive (dB)", np.round(h3, 1))
    assert np.all(np.diff(h3) > 0.1)


@pytest.mark.slow
def test_output_finite_at_maximum_resonance_and_drive(synth):
    synth.osc1_level = 0.0
    synth.noise_level = 1.0
    synth.resonance = 1.0
    synth.drive = 1.0
    synth.note_on(110)
    for filter_type in ("ladder", "lp", "bp", "hp"):
        synth.filter_type = filter_type
        for cutoff in (100.0, 2000.0, 20000.0):
            synth.cutoff = cutoff
            audio = mono(render(10.0 / 3))
            peak = np.abs(audio).max()
            assert np.all(np.isfinite(audio)), filter_type
            assert 0.01 < peak < 0.99, (filter_type, cutoff, peak)  # under the master clip
        report(f"{filter_type} at max resonance and drive: peak over 10 s of white noise", peak)


def test_filters_stay_bounded_on_loud_noise_at_maximum_resonance():
    noise = np.random.default_rng(1).uniform(-1, 1, SR2 * 10)
    peaks = {}
    for fc in (100.0, 2000.0, 20000.0, 40000.0):
        g = flt.prewarp(fc, SR2)
        for mode in (flt.LOWPASS, flt.BANDPASS, flt.HIGHPASS):
            y = _filter(mode, np.tanh(16 * noise), g, flt.svf_damping(1.0))
            peaks[("svf", mode, fc)] = np.abs(y).max()
        y = _filter(3, 16 * noise, g, flt.LADDER_K_MAX)
        peaks[("ladder", fc)] = np.abs(y).max()
    report("worst peak over 10 s of loud noise, SVF and ladder", max(peaks.values()))
    assert all(np.isfinite(p) and p < 5 for p in peaks.values()), peaks


def test_halfband_decimator_passes_audio_and_stops_the_upper_band():
    n = SR2
    t = np.arange(n) / SR2
    for f, want in ((1000.0, 0.0), (15000.0, 0.0), (19000.0, 0.0)):
        y = _decimate(np.sin(2 * np.pi * f * t))[SR // 2 :]
        got = 20 * np.log10(np.std(y) * np.sqrt(2))
        assert got == pytest.approx(want, abs=0.01), (f, got)
    for f in (28000.0, 36000.0, 47000.0):
        y = _decimate(np.sin(2 * np.pi * f * t))[SR // 2 :]
        got = 20 * np.log10(np.std(y) * np.sqrt(2))
        assert got < -95, (f, got)


# --- Envelopes, LFO, modulation ------------------------------------------------------


def fit_exponential(y):
    """R^2 of the best ``a + b * exp(-t / tau)`` fit (tau by search, a and b by least squares)."""
    t = np.arange(len(y), dtype=np.float64)
    best = -np.inf
    for tau in np.geomspace(len(y) / 200, len(y) * 20, 400):
        basis = np.column_stack([np.ones_like(t), np.exp(-t / tau)])
        coef = np.linalg.lstsq(basis, y, rcond=None)[0]
        r2 = 1 - np.sum((y - basis @ coef) ** 2) / np.sum((y - y.mean()) ** 2)
        best = max(best, r2)
    return best


def test_envelope_segments_are_exponential_with_exact_stage_times():
    attack, decay, sustain, release = 0.01, 0.05, 0.4, 0.1
    hold = int(0.2 * SR)
    level, stage = _adsr(attack, decay, sustain, release, SR, hold, int(0.4 * SR))
    peak = int(np.argmax(stage == env.DECAY))  # the sample the attack reached 1
    settled = int(np.argmax(stage == env.SUSTAIN))
    ended = int(np.argmax(stage[hold:] == env.IDLE)) + hold
    times = (peak + 1 - attack * SR, settled - peak - decay * SR, ended - hold + 1 - release * SR)
    report("stage time errors, samples (attack, decay, release)", times)
    assert all(abs(e) <= 1 for e in times)
    fits = (
        fit_exponential(level[: peak + 1]),
        fit_exponential(level[peak:settled]),
        fit_exponential(level[hold:ended]),
    )
    report("segment R^2 (attack, decay, release)", fits)
    assert all(r2 > 0.999 for r2 in fits)
    assert level[peak] == 1.0 and level[settled] == sustain and level[ended] == 0.0
    assert np.all(np.diff(level[:peak]) > 0)  # convex charge, rising all the way


def test_release_from_the_middle_of_the_attack_starts_where_it_is():
    level, stage = _adsr(0.1, 0.1, 1.0, 0.05, SR, int(0.03 * SR), SR)
    at_release = level[int(0.03 * SR) - 1]
    assert 0.2 < at_release < 0.9
    assert level[int(0.03 * SR)] < at_release and stage[-1] == env.IDLE


def test_filter_envelope_moves_the_cutoff_by_its_amount(synth):
    # The self-oscillating ladder sings at its cutoff, so its pitch shows the cutoff.
    synth.osc1_level = 0.0
    synth.noise_level = 0.002
    synth.resonance = 1.0
    synth.cutoff = 500.0
    synth.filter_attack = 0.0
    synth.filter_sustain = 1.0
    synth.note_on(220)
    render(1.0)
    base = peak_hz(mono(render(1.0)), SR)
    errors = []
    for amount in (1.0, -1.0, 2.5):
        synth.filter_env_amount = amount
        render(0.5)
        moved = peak_hz(mono(render(1.0)), SR)
        errors.append(moved / base / 2**amount - 1)
    report("filter env amount error (ratio)", np.round(errors, 4))
    assert np.all(np.abs(errors) < 0.02)


def test_lfo_at_5_hz_modulates_pitch_at_5_hz(synth):
    synth.osc1_wave = "sine"
    synth.filter_type = "lp"
    synth.cutoff = 20000
    synth.lfo_rate = 5.0
    synth.lfo_to_pitch = 1.0  # a semitone of vibrato
    synth.note_on(440)
    render(0.1)
    track = smooth(inst_freq(mono(render(4.0)), SR, 300, 600), 96)[12000:-12000]
    centred = track - track.mean()
    ups = np.flatnonzero((centred[:-1] < 0) & (centred[1:] >= 0))
    rate = SR / np.mean(np.diff(ups))
    cents = 1200 * np.log2(track / 440)
    t = np.arange(len(cents)) / SR
    depth = 2 * abs(np.mean(cents * np.exp(-2j * np.pi * rate * t)))  # the 5 Hz component
    report("vibrato rate (Hz), depth (cents)", (rate, depth))
    assert rate == pytest.approx(5.0, rel=0.01)
    assert depth == pytest.approx(100, rel=0.05)


@pytest.mark.parametrize("shape", [lfo.SINE, lfo.TRIANGLE, lfo.SAW, lfo.SQUARE, lfo.SAMPLE_HOLD])
def test_lfo_shapes_have_the_rate_and_range(shape):
    x = _lfo(5.0, shape, SR, SR * 2)
    assert np.all(np.abs(x) <= 1)
    if shape != lfo.SAMPLE_HOLD:
        assert x.max() == pytest.approx(1, abs=1e-3) and x.min() == pytest.approx(-1, abs=1e-3)
        assert peak_hz(x - x.mean(), SR) == pytest.approx(5.0, rel=0.01)
    else:
        assert len(np.unique(x)) == 11  # ten new values in 2 s, plus the first


def test_pitch_envelope_bends_by_its_amount(synth):
    synth.osc1_wave = "sine"
    synth.filter_type = "lp"
    synth.cutoff = 20000
    synth.filter_attack = 0.0
    synth.filter_sustain = 1.0
    synth.pitch_env_amount = 12.0
    synth.note_on(220)
    render(0.1)
    f = peak_hz(mono(render(1.0)), SR)
    report("pitch env +12 semitones on 220 Hz", f)
    assert f == pytest.approx(440, rel=0.005)


def test_glide_slides_between_notes(synth):
    synth.osc1_wave = "sine"
    synth.filter_type = "lp"
    synth.cutoff = 20000
    synth.glide = 0.1
    synth.note_on(220)
    render(0.5)
    synth.note_on(440)  # legato: held, so it glides
    track = smooth(inst_freq(mono(render(1.0)), SR, 150, 600), 48)
    # An RC on pitch: after one time constant 63% of the octave, after five it has arrived.
    one_tau = 1200 * np.log2(track[int(0.1 * SR)] / 220)
    report("glide: cents after one time constant", one_tau)
    assert one_tau == pytest.approx(1200 * (1 - math.exp(-1)), abs=30)
    assert track[int(0.8 * SR)] == pytest.approx(440, rel=0.002)


def test_choices_read_back_as_names(synth):
    synth.filter_type = "bp"
    assert synth.filter_type == "bp"
    synth.control_change("osc1_wave", "pulse")
    assert synth.osc1_wave == "pulse"
    synth.lfo_shape = "sample_hold"
    assert synth.lfo_shape == "sample_hold"
    with pytest.raises(ValueError, match="ladder"):
        synth.filter_type = "moog"
    with pytest.raises(ValueError, match="sample_hold"):
        synth.lfo_shape = 4  # names only: one way to choose


def test_every_waveform_and_filter_renders(synth):
    for wave in ("sine", "triangle", "saw", "pulse"):
        for filter_type in ("ladder", "lp", "bp", "hp"):
            synth.osc1_wave = wave
            synth.filter_type = filter_type
            synth.note_on(330)
            audio = mono(render(0.1))
            assert np.all(np.isfinite(audio)) and np.abs(audio[2400:]).max() > 0.01, (
                wave,
                filter_type,
            )


def test_sub_oscillator_is_an_octave_below(synth):
    synth.osc1_level = 0.0
    synth.sub_level = 1.0
    synth.filter_type = "lp"
    synth.cutoff = 400.0
    synth.note_on(220)
    render(0.1)
    f = peak_hz(mono(render(1.0)), SR)
    assert f == pytest.approx(110, rel=0.005)


def test_delay_line_reads_fractional_delays():
    x = np.zeros(64)
    x[0] = 1.0
    y = _delay(x, 32, 10.25)
    assert y[10] == pytest.approx(0.75) and y[11] == pytest.approx(0.25)
    assert np.sum(np.abs(y)) == pytest.approx(1.0)
    assert _delay(x, 32, 0.0)[0] == 1.0
