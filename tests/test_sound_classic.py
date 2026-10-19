"""The classic-synth features of kiln.Synth, rendered offline (no audio device).

Oscillators: osc3, the octave (footage) switches, mixed waves, and the tri_saw and
reverse_saw shapes, measured against their Fourier series; and goldens proving that a
patch which uses none of them sounds exactly as before.

Goldens: ``tests/data/classic_goldens/<patch>.npy`` hold six representative patches as
rendered by the sound code of main before the classic-synth work (``e1fc2c9``), by
``write_goldens()`` below: the left channel of a 0.4 s render, every ``GOLDEN_STRIDE``-th
sample, float32 (about 10 kB each). Any change to the voice's arithmetic moves nearly every
sample, so the subsample catches it. Regenerate them only for a deliberate change of the
existing sound: ``uv run python -c "import tests.test_sound_classic as t; t.write_goldens()"``.
"""

import math
from pathlib import Path

import numpy as np
import pytest
from numba import njit

import kiln
from kiln.sound.dsp import filter as flt
from kiln.sound.dsp import osc
from kiln.sound.instrument import WAVES
from kiln.sound.offline import _reset, render

SR = 48000
GOLDENS = Path(__file__).parent / "data" / "classic_goldens"
GOLDEN_STRIDE = 8
# float32 output; the same code on the same machine is bit-identical. The tolerance,
# -120 dBFS, only allows for a different CPU or LLVM rounding a last bit differently.
GOLDEN_TOLERANCE = 1e-6


# --- Goldens: existing patches, unchanged -----------------------------------------------


def _plain_saws_ladder():
    synth = kiln.Synth()
    synth.cutoff, synth.resonance = 1500.0, 0.3
    synth.note_on(110.0)
    synth.note_on(164.8, 0.7)
    head = render(0.3)
    synth.note_off()
    return synth, np.concatenate([head, render(0.1)])


def _pulse_pwm():
    synth = kiln.Synth()
    synth.osc1_wave, synth.osc2_wave = "pulse", "pulse"
    synth.pulse_width, synth.lfo_to_pwm, synth.lfo_rate = 0.3, 0.25, 4.0
    synth.detune, synth.drive = -5.0, 0.6
    synth.note_on(196.0)
    head = render(0.3)
    synth.note_off()
    return synth, np.concatenate([head, render(0.1)])


def _sub_noise():
    synth = kiln.Synth()
    synth.osc2_wave, synth.sub_level = "triangle", 0.8
    synth.noise_level, synth.noise_color = 0.3, "pink"
    synth.filter_type, synth.cutoff, synth.resonance = "lp", 900.0, 0.5
    synth.note_on(73.4)
    head = render(0.3)
    synth.note_off()
    return synth, np.concatenate([head, render(0.1)])


def _glide_mono():
    synth = kiln.Synth(polyphony=1)
    synth.glide, synth.drift = 0.08, 12.0
    synth.note_on(220.0)
    first = render(0.15)
    synth.note_on(330.0)  # legato: slides
    second = render(0.15)
    synth.note_off()
    return synth, np.concatenate([first, second, render(0.1)])


def _filter_env():
    synth = kiln.Synth()
    synth.osc1_wave = "sine"
    synth.filter_type, synth.cutoff, synth.resonance = "bp", 300.0, 0.6
    synth.filter_env_amount, synth.pitch_env_amount, synth.keytrack = 4.0, 2.0, 0.5
    synth.filter_decay, synth.filter_sustain, synth.sustain = 0.12, 0.1, 0.6
    synth.note_on(261.6)
    head = render(0.3)
    synth.note_off()
    return synth, np.concatenate([head, render(0.1)])


def _lfo():
    synth = kiln.Synth()
    synth.osc2_wave, synth.filter_type = "sine", "hp"
    synth.lfo_shape, synth.lfo_rate = "sample_hold", 9.0
    synth.lfo_to_pitch, synth.lfo_to_cutoff, synth.cutoff = 0.4, 1.5, 400.0
    synth.attack, synth.release = 0.05, 0.05
    synth.note_on(440.0)
    head = render(0.3)
    synth.note_off()
    return synth, np.concatenate([head, render(0.1)])


GOLDEN_PATCHES = {
    "plain_saws_ladder": _plain_saws_ladder,
    "pulse_pwm": _pulse_pwm,
    "sub_noise": _sub_noise,
    "glide_mono": _glide_mono,
    "filter_env": _filter_env,
    "lfo": _lfo,
}


def _golden(name: str) -> np.ndarray:
    """Renders patch ``name`` from silence at sample 0, as its golden holds it."""
    _reset(collect=True)
    synth, audio = GOLDEN_PATCHES[name]()
    del synth
    _reset(collect=True)
    return np.ascontiguousarray(audio[::GOLDEN_STRIDE, 0], dtype=np.float32)


def write_goldens() -> None:
    """Renders every golden patch and saves it (see the module docstring for when)."""
    import os

    os.environ.setdefault("KILN_AUDIO", "offline")
    GOLDENS.mkdir(parents=True, exist_ok=True)
    for name in GOLDEN_PATCHES:
        np.save(GOLDENS / f"{name}.npy", _golden(name))


@pytest.mark.parametrize("name", sorted(GOLDEN_PATCHES))
def test_existing_patch_matches_its_golden(name):
    expected = np.load(GOLDENS / f"{name}.npy")
    actual = _golden(name)
    assert actual.shape == expected.shape
    assert np.abs(expected).max() > 1e-3  # the golden is sound, not silence
    worst = float(np.abs(actual.astype(np.float64) - expected).max())
    print(f"\n  {name}: max |difference| {worst:.3g}, bit-identical {worst == 0.0}")
    assert worst <= GOLDEN_TOLERANCE


# --- Oscillator shapes, measured as the voice makes them --------------------------------


@njit
def _osc_decimated(number, freq, width, n):
    """``n`` samples at SR of waveform ``number`` (a shape, or MIX + bits), as the voice makes it.

    8x, with corrections spread over four 8x samples (``2 * dt``), then decimated
    8x -> 4x -> 2x -> 1x through the voice's half-bands (as ``test_sound_dsp`` does).
    """
    st = np.zeros(20)
    out = np.empty(n)
    dt = freq / (8 * SR)
    t = 0.0
    for i in range(n):
        y2 = np.zeros(2)
        for h in range(2):
            y4 = np.zeros(2)
            for q in range(2):
                x = np.zeros(2)
                for r in range(2):
                    if number < osc.MIX:
                        x[r] = osc.wave(number, t, 2 * dt, width)
                    else:
                        x[r] = osc.mixed(number - osc.MIX, t, 2 * dt, width)
                    t += dt
                    t -= math.floor(t)
                y4[q] = flt.halfband_down(
                    st, 14, x[0], x[1], flt.HALFBAND_4X_EVEN, flt.HALFBAND_4X_ODD
                )
            y2[h] = flt.halfband_down(
                st, 8, y4[0], y4[1], flt.HALFBAND_4X_EVEN, flt.HALFBAND_4X_ODD
            )
        out[i] = flt.halfband_down(st, 0, y2[0], y2[1], flt.HALFBAND_EVEN, flt.HALFBAND_ODD)
    return out


def _coefficients(shape: str, k: np.ndarray, width: float) -> np.ndarray:
    """The complex Fourier coefficients ``c_k`` of a shape (phase 0 as dsp.osc starts it).

    The waveform is ``sum over k of 2 |c_k| cos(2 pi k f t + arg c_k)``: amplitude ``2 |c_k|``.
    Saw ``2t - 1``: ``i / (pi k)`` (amplitudes ``2 / (pi k)``); reverse_saw its negative;
    triangle (-1 at phase 0): ``-4 / (pi k)**2`` on odd ``k``; pulse (+1 for ``width`` of
    the cycle, DC removed): ``(1 - exp(-2 pi i k width)) / (i pi k)``, and in a mix delayed
    by ``1 - width`` cycles (high at the top of the saw's ramp); sine ``-i / 2`` at ``k = 1``;
    tri_saw half the triangle's plus half the saw's.
    """
    k = k.astype(float)
    if shape == "sine":
        return np.where(k == 1, -0.5j, 0.0)
    if shape == "saw":
        return 1j / (np.pi * k)
    if shape == "reverse_saw":
        return -1j / (np.pi * k)
    if shape == "triangle":
        return np.where(k % 2 == 1, -4.0 / (np.pi * k) ** 2, 0.0).astype(complex)
    if shape == "pulse":
        return (1.0 - np.exp(-2j * np.pi * k * width)) / (1j * np.pi * k)
    if shape == "late pulse":  # a mix's pulse: high over the cycle's last ``width``
        return _coefficients("pulse", k, width) * np.exp(-2j * np.pi * k * (1.0 - width))
    assert shape == "tri_saw"
    return 0.5 * (_coefficients("triangle", k, width) + _coefficients("saw", k, width))


def _number(wave: str) -> int:
    """The kernel's number for a wave name or a ``+`` mix (as ``Synth`` stores it)."""
    names = wave.split("+")
    if len(names) == 1:
        return WAVES.index(wave)
    return osc.MIX + sum(1 << WAVES.index(name) for name in names)


def _expected_amplitudes(wave: str, k: np.ndarray, width: float) -> np.ndarray:
    names = wave.split("+")
    late = ["late pulse" if name == "pulse" and len(names) > 1 else name for name in names]
    total = sum(_coefficients(name, k, width) for name in late)
    return 2.0 * np.abs(total) / math.sqrt(len(names))


def _measured_amplitudes(x: np.ndarray, f0: float, k: np.ndarray) -> np.ndarray:
    """Each harmonic's amplitude, by projection over a whole number of cycles."""
    t = np.arange(len(x)) / SR
    return np.array([2.0 * abs(np.dot(x, np.exp(-2j * np.pi * h * f0 * t))) / len(x) for h in k])


SPECTRUM_F0 = 375.0  # 375 whole cycles a second: every harmonic falls on a bin
HARMONICS = np.arange(1, 13)  # to 4.5 kHz
SPECTRUM_DB = 0.1  # each harmonic within this of its Fourier series (above -60 dB)
SHAPES = list(WAVES) + ["saw+pulse", "saw+triangle+pulse", "sine+tri_saw", "triangle+reverse_saw"]


@pytest.mark.parametrize("wave", SHAPES)
def test_shape_spectrum_matches_its_fourier_series(wave):
    width = 0.3  # a pulse that has every harmonic
    x = _osc_decimated(_number(wave), SPECTRUM_F0, width, SR + 4800)[4800:]  # settled
    expected = _expected_amplitudes(wave, HARMONICS, width)
    measured = _measured_amplitudes(x, SPECTRUM_F0, HARMONICS)
    loud = expected > 1e-3
    error_db = 20 * np.log10(measured[loud] / expected[loud])
    print(f"\n  {wave}: worst harmonic error {np.abs(error_db).max():.3f} dB")
    assert np.abs(error_db).max() < SPECTRUM_DB
    # The harmonics it should not have (the triangle's even ones) are absent.
    assert (measured[~loud] < 1e-3 * measured.max()).all()


# 4 kHz itself divides 48 kHz, so every alias would land on a harmonic and hide; measure
# just around it (as test_sound_dsp does).
ALIAS_FREQS = (3951.07, 4100.0, 4186.01)


def _alias_db(x: np.ndarray, f0: float) -> float:
    """Energy outside the harmonics of ``f0``, 20 Hz to 20 kHz, relative to the fundamental."""
    n = len(x)
    i = np.arange(n)
    window = (
        0.35875
        - 0.48829 * np.cos(2 * np.pi * i / n)
        + 0.14128 * np.cos(4 * np.pi * i / n)
        - 0.01168 * np.cos(6 * np.pi * i / n)
    )
    power = np.abs(np.fft.rfft(x * window)) ** 2
    freqs = np.fft.rfftfreq(n, 1 / SR)
    bw = 6 * SR / n
    harmonic = np.zeros(len(freqs), bool)
    for h in range(1, int(SR / 2 / f0) + 1):
        harmonic |= np.abs(freqs - h * f0) < bw
    fundamental = power[np.abs(freqs - f0) < bw].sum()
    alias = power[~harmonic & (freqs > 20) & (freqs < 20000)].sum()
    return float(10 * np.log10(alias / fundamental))


@pytest.mark.parametrize("wave", SHAPES)
def test_4khz_aliases_below_minus_60_db(wave):
    number = _number(wave)
    worst = max(_alias_db(_osc_decimated(number, f, 0.3, 1 << 16), f) for f in ALIAS_FREQS)
    print(f"\n  {wave}: worst alias near 4 kHz {worst:.1f} dB")
    assert worst < -60


def test_reverse_saw_is_the_saw_upside_down_and_tri_saw_their_shark_fin():
    t = np.linspace(0.0, 1.0, 64, endpoint=False) + 1 / 128
    dt = 1e-4
    saw = np.array([osc.wave(osc.SAW, x, dt, 0.5) for x in t])
    tri = np.array([osc.wave(osc.TRIANGLE, x, dt, 0.5) for x in t])
    assert np.allclose([osc.wave(osc.REVERSE_SAW, x, dt, 0.5) for x in t], -saw)
    assert saw[1] > saw[0]  # kiln's saw ramps up, then drops
    shark = np.array([osc.wave(osc.TRI_SAW, x, dt, 0.5) for x in t])
    assert np.allclose(shark, 0.5 * (tri + saw))
    assert abs(t[shark.argmax()] - 0.5) < 0.02 and shark.max() == pytest.approx(0.5, abs=0.02)


# --- Through the Synth: osc3, octaves, mixes --------------------------------------------


def _peak_hz(x: np.ndarray) -> float:
    """The strongest frequency above 1 Hz, refined by parabolic interpolation (Hann window)."""
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    lo = max(int(len(x) / SR), 1) + 1
    i = lo + int(np.argmax(power[lo:]))
    a, b, c = np.log(power[i - 1 : i + 2] + 1e-300)
    return (i + 0.5 * (a - c) / (a - 2 * b + c)) * SR / len(x)


@pytest.fixture
def bare():
    """One sine oscillator heard plainly: no drift, an open filter, no drive, instant envelopes."""
    s = kiln.Synth()
    s.osc1_wave = s.osc2_wave = s.osc3_wave = "sine"
    s.osc2_level = 0.0
    s.drift = 0.0
    s.filter_type, s.cutoff, s.drive = "lp", 20000.0, 0.0
    s.attack = s.release = 0.0
    yield s
    s.note_off()
    render(0.05)


def _note_hz(synth, freq: float, seconds: float = 1.0) -> float:
    synth.note_on(freq)
    render(0.05)
    hz = _peak_hz(render(seconds)[:, 0].astype(np.float64))
    synth.note_off()
    render(0.05)
    return hz


@pytest.mark.parametrize("octave", [-2, -1, 1, 2])
@pytest.mark.parametrize("osc_n", [1, 2, 3])
def test_octave_shifts_the_pitch_exactly(bare, osc_n, octave):
    bare.osc1_level = 1.0 if osc_n == 1 else 0.0
    bare.osc2_level = 1.0 if osc_n == 2 else 0.0
    bare.osc3_level = 1.0 if osc_n == 3 else 0.0
    bare.detune = 0.0
    setattr(bare, f"osc{osc_n}_octave", octave)
    assert getattr(bare, f"osc{osc_n}_octave") == octave
    hz = _note_hz(bare, 220.0)
    assert hz == pytest.approx(220.0 * 2.0**octave, rel=1e-4)


def test_osc3_detune_is_cents_above_osc1(bare):
    bare.osc1_level, bare.osc3_level, bare.osc3_detune = 0.0, 1.0, 700.0
    assert _note_hz(bare, 220.0) == pytest.approx(220.0 * 2.0 ** (7 / 12), rel=1e-4)


def test_osc3_track_off_holds_its_free_rate_across_notes(bare):
    # Off the keyboard, osc3 runs at OSC3_FREE_HZ * 2 ** (octave + detune / 1200): 16 Hz here.
    bare.osc1_level, bare.osc3_level = 0.0, 1.0
    bare.osc3_track = False
    bare.osc3_octave, bare.osc3_detune = 2, 1200.0
    assert bare.osc3_track is False
    low, high = _note_hz(bare, 110.0, 4.0), _note_hz(bare, 440.0, 4.0)
    print(f"\n  osc3 untracked: {low:.4f} Hz at 110, {high:.4f} Hz at 440")
    assert low == pytest.approx(16.0, rel=2e-3) and high == pytest.approx(16.0, rel=2e-3)
    bare.osc3_track = True  # back on the keyboard: two octaves and 1200 cents above osc1
    assert _note_hz(bare, 110.0) == pytest.approx(110.0 * 8.0, rel=1e-4)


def test_mixed_wave_through_the_synth_holds_each_shape(bare):
    # "triangle+saw": the saw brings the even harmonics the triangle lacks, at 1/sqrt(2).
    bare.osc1_wave = "triangle+saw"
    bare.osc1_level = 0.1  # the drive's tanh (before the filter) stays near linear
    bare.note_on(SPECTRUM_F0)
    render(0.1)
    x = render(1.0)[:, 0].astype(np.float64)
    bare.note_off()
    measured = _measured_amplitudes(x, SPECTRUM_F0, HARMONICS[:8])
    expected = _expected_amplitudes("triangle+saw", HARMONICS[:8], 0.5)
    shape_db = 20 * np.log10((measured / measured[0]) / (expected / expected[0]))
    print(f"\n  triangle+saw through the Synth: harmonics vs series {np.round(shape_db, 2)} dB")
    assert np.abs(shape_db).max() < 0.2


def test_osc3_settings_at_level_0_leave_the_sound_bit_exact():
    # The plain-saws golden's patch, with every osc3 setting moved but its level.
    expected = np.load(GOLDENS / "plain_saws_ladder.npy")
    _reset(collect=True)
    synth = kiln.Synth()
    synth.osc3_wave, synth.osc3_detune, synth.osc3_octave = "pulse+tri_saw", 500.0, 1
    synth.osc3_track = False
    synth.cutoff, synth.resonance = 1500.0, 0.3
    synth.note_on(110.0)
    synth.note_on(164.8, 0.7)
    head = render(0.3)
    synth.note_off()
    audio = np.concatenate([head, render(0.1)])[::GOLDEN_STRIDE, 0]
    del synth
    _reset(collect=True)
    assert np.array_equal(audio, expected)


def test_wave_names_mixes_and_their_errors():
    synth = kiln.Synth()
    synth.osc1_wave = "pulse+saw"
    assert synth.osc1_wave == "saw+pulse"  # read back in WAVES order
    synth.osc2_wave = "reverse_saw + tri_saw"  # spaces around '+' are fine
    assert synth.osc2_wave == "tri_saw+reverse_saw"
    synth.osc3_wave = "saw+saw"
    assert synth.osc3_wave == "saw"
    synth.control_change("osc1_wave", "sine+triangle+saw+pulse+tri_saw")
    assert synth.osc1_wave == "sine+triangle+saw+pulse+tri_saw"
    with pytest.raises(ValueError, match="cancel"):
        synth.osc1_wave = "saw+reverse_saw"
    with pytest.raises(ValueError, match="'square'"):
        synth.osc1_wave = "saw+square"
    with pytest.raises(ValueError, match="osc3_wave"):
        synth.osc3_wave = 2
    assert synth.osc1_wave == "sine+triangle+saw+pulse+tri_saw"  # unchanged by the errors


def test_octave_and_track_validation():
    synth = kiln.Synth()
    assert (synth.osc1_octave, synth.osc2_octave, synth.osc3_octave) == (0, 0, 0)
    assert synth.osc3_track is True and synth.osc3_level == 0.0
    synth.osc2_octave = 5
    assert synth.osc2_octave == 2  # clamped, as every control
    synth.osc1_octave = -1.0
    assert synth.osc1_octave == -1
    with pytest.raises(ValueError, match="whole number"):
        synth.osc1_octave = 0.5
    with pytest.raises(ValueError, match="whole number"):
        synth.osc1_octave = True
    with pytest.raises(ValueError, match="True or False"):
        synth.osc3_track = 0
    assert synth._bound_form("osc3_track") == "switch"
    assert synth._bound_form("osc3_wave") == "choice"
    assert synth._bound_form("osc3_octave") == "number"


@pytest.mark.parametrize("wave", [w for w in SHAPES if "+" in w])
def test_a_mix_is_about_as_loud_as_its_shapes(wave):
    # Equal power: the mix's RMS stays within 3 dB of its shapes' mean RMS.
    def rms(number):
        x = _osc_decimated(number, SPECTRUM_F0, 0.3, SR // 4 + 4800)[4800:]
        return float(np.sqrt(np.mean(x * x)))

    shapes = np.mean([rms(_number(name)) for name in wave.split("+")])
    level_db = 20 * np.log10(rms(_number(wave)) / shapes)
    print(f"\n  {wave}: {level_db:+.2f} dB against its shapes' mean")
    assert abs(level_db) < 3.0


# --- Sync and cross- and poly-modulation ------------------------------------------------


def _alias_total_db(x: np.ndarray, f0: float) -> float:
    """Energy off the harmonics of ``f0``, 20 Hz to 20 kHz, relative to the energy on them.

    A synced oscillator's fundamental can be weak (its harmonics cluster at the slave's
    pitch), so this measures against the whole tone rather than the fundamental.
    """
    n = len(x)
    i = np.arange(n)
    window = (
        0.35875
        - 0.48829 * np.cos(2 * np.pi * i / n)
        + 0.14128 * np.cos(4 * np.pi * i / n)
        - 0.01168 * np.cos(6 * np.pi * i / n)
    )
    power = np.abs(np.fft.rfft(x * window)) ** 2
    freqs = np.fft.rfftfreq(n, 1 / SR)
    bw = 6 * SR / n
    harmonic = np.zeros(len(freqs), bool)
    for h in range(1, int(SR / 2 / f0) + 1):
        harmonic |= np.abs(freqs - h * f0) < bw
    band = (freqs > 20) & (freqs < 20000)
    return float(10 * np.log10(power[~harmonic & band].sum() / power[harmonic & band].sum()))


@njit
def _synced_decimated(number, f1, f2, width, n, correct):
    """``n`` samples of osc1 (``number`` at ``f1``) hard-synced to a master at ``f2``.

    The voice's loop, alone: 8x, osc1 two 8x samples late, each reset corrected by
    ``osc.sync_reset`` (or not, ``correct`` False), then the voice's half-bands.
    """
    st = np.zeros(20)
    out = np.empty(n)
    d1 = f1 / (8 * SR)
    d2 = f2 / (8 * SR)
    p1 = 0.0
    p2 = 0.0
    ya = 0.0
    yb = 0.0
    c1 = 0.0
    c2 = 0.0
    for i in range(n):
        y2 = np.zeros(2)
        for h in range(2):
            y4 = np.zeros(2)
            for q in range(2):
                x = np.zeros(2)
                for r in range(2):
                    if number < osc.MIX:
                        v = osc.wave(number, p1, 2 * d1, width)
                    else:
                        v = osc.mixed(number - osc.MIX, p1, 2 * d1, width)
                    v += c1
                    c1 = c2
                    c2 = 0.0
                    reset = False
                    if p2 + d2 >= 1.0:
                        tau = (1.0 - p2) / d2
                        at = p1 + tau * d1
                        if at >= 1.0:
                            at -= 1.0
                        if correct:
                            cb, cv, e1, e2 = osc.sync_reset(number, at, tau, d1, width)
                            yb += cb
                            v += cv
                            c1 += e1
                            c2 += e2
                        p1 = (1.0 - tau) * d1
                        reset = True
                    x[r] = ya
                    ya = yb
                    yb = v
                    if not reset:
                        p1 += d1
                        p1 -= math.floor(p1)
                    p2 += d2
                    p2 -= math.floor(p2)
                y4[q] = flt.halfband_down(
                    st, 14, x[0], x[1], flt.HALFBAND_4X_EVEN, flt.HALFBAND_4X_ODD
                )
            y2[h] = flt.halfband_down(
                st, 8, y4[0], y4[1], flt.HALFBAND_4X_EVEN, flt.HALFBAND_4X_ODD
            )
        out[i] = flt.halfband_down(st, 0, y2[0], y2[1], flt.HALFBAND_EVEN, flt.HALFBAND_ODD)
    return out


SYNC_WAVES = ["saw", "triangle", "pulse", "sine", "tri_saw", "saw+pulse"]
# Masters that do not divide the 8x rate (384 kHz), so every reset falls at a new sub-sample
# offset (a divisor repeats one offset, and its error is periodic: it hides as harmonics).
# Ratios land resets on the pulse edge (2.31), the triangle peak (3.5) and just past
# osc1's own cycle start (2.003, 4.005); osc1 reaches 10.7 kHz.
SYNC_CASES = [
    (1999.3, 2.31),
    (1501.7, 3.5),
    (2003.1, 4.13),
    (3951.07, 2.71),
    (3951.07, 2.003),
    (997.0, 4.005),
]
SYNC_ALIAS_DB = -50.0


@pytest.mark.parametrize("wave", SYNC_WAVES)
def test_sync_reset_correction_takes_the_aliases_down(wave):
    # The oscillator alone (no hiss): the reset's PolyBLEP/BLAMP against no correction.
    number = _number(wave)
    worst = worst_raw = -200.0
    for f2, ratio in SYNC_CASES:
        good = _synced_decimated(number, f2 * ratio, f2, 0.3, 1 << 16, True)
        raw = _synced_decimated(number, f2 * ratio, f2, 0.3, 1 << 16, False)
        worst = max(worst, _alias_total_db(good, f2))
        worst_raw = max(worst_raw, _alias_total_db(raw, f2))
    print(f"\n  {wave}: sync alias floor {worst:.1f} dB corrected, {worst_raw:.1f} dB naive")
    assert worst < -65.0
    assert worst < worst_raw - 15.0


@pytest.mark.parametrize("width", [0.03, 0.97])
def test_sync_keeps_a_narrow_pulse_band_limited(width):
    # A pulse edge within one correction width of the cycle's start, at f1 of 8 to 11 kHz.
    number = _number("pulse")
    worst = max(
        _alias_total_db(_synced_decimated(number, f2 * r, f2, width, 1 << 16, True), f2)
        for f2, r in [(3951.07, 2.71), (2003.1, 4.13)]
    )
    print(f"\n  pulse width {width}: sync alias floor {worst:.1f} dB")
    assert worst < -65.0


def _sync_voice(f1: float, f2: float, wave: str = "saw", level: float = 1.0) -> np.ndarray:
    """One synced note: osc1 ``wave`` at ``f1`` heard alone, restarted by osc2 at ``f2``."""
    _reset(collect=True)
    s = kiln.Synth()
    s.osc1_wave, s.osc2_wave, s.osc1_level, s.osc2_level = wave, "sine", level, 0.0
    s.drift, s.attack, s.release = 0.0, 0.0, 0.0
    s.filter_type, s.cutoff, s.drive = "lp", 20000.0, 0.0
    octave = int(math.floor(math.log2(f1 / f2)))  # osc1's octave, then detune for the rest
    note = f1 / 2.0**octave
    s.osc1_octave, s.detune, s.sync = octave, 1200.0 * math.log2(f2 / note), True
    s.note_on(note)
    render(0.1)
    x = render(1.4)[: 1 << 16, 0].astype(np.float64)
    s.note_off()
    render(0.05)
    del s
    return x


@pytest.mark.parametrize("wave", SYNC_WAVES)
def test_sync_through_the_synth_keeps_its_alias_floor(wave):
    # The whole voice: the reset, the drive, the filter and the hiss (NOISE_FLOOR, about
    # -75 dB here, is most of what this measures).
    worst = max(_alias_total_db(_sync_voice(f2 * r, f2, wave), f2) for f2, r in SYNC_CASES)
    print(f"\n  {wave}: worst energy off osc2's harmonics {worst:.1f} dB")
    assert worst < SYNC_ALIAS_DB


def _synced_saw_series(ratio: float, k: np.ndarray) -> np.ndarray:
    """Harmonic amplitudes of a saw restarted every cycle of a master ``ratio`` times slower.

    One master period of the naive slave, ``2 frac(ratio u) - 1`` for ``u`` in [0, 1),
    sampled finely enough that its jumps cost nothing at these harmonics.
    """
    u = np.arange(1 << 18) / (1 << 18)
    x = 2.0 * ((ratio * u) % 1.0) - 1.0
    return 2.0 * np.abs(np.fft.rfft(x)[k]) / len(u)


@pytest.mark.parametrize("ratio", [1.5, 2.37, 3.7, 5.2])
def test_sync_sweep_period_is_osc2s_and_harmonics_follow_osc1(ratio):
    # The period is osc2's: nothing off its harmonics but the hiss (a master that does not
    # divide the 8x rate, so the resets move across the sub-samples).
    off = 373.3
    assert _alias_total_db(_sync_voice(off * ratio, off, "saw"), off) < SYNC_ALIAS_DB
    f2 = SPECTRUM_F0  # every harmonic of the master on a bin
    x = _sync_voice(f2 * ratio, f2, "saw", level=0.1)[:SR]  # the drive stays near linear
    # The harmonics have the synced saw's shape: a peak near osc1's pitch, moving with it.
    measured = _measured_amplitudes(x, f2, HARMONICS)
    expected = _synced_saw_series(ratio, HARMONICS)
    loud = expected > 0.03 * expected.max()
    shape_db = 20 * np.log10((measured / measured.max()) / (expected / expected.max()))
    print(f"\n  sync at {ratio}: harmonics vs series {np.round(shape_db[loud], 2)} dB")
    assert np.abs(shape_db[loud]).max() < 0.3
    assert np.argmax(measured) == np.argmax(expected)


def _bare_note(synth, freq: float, seconds: float) -> np.ndarray:
    synth.note_on(freq)
    render(0.2)
    x = render(seconds)[:, 0].astype(np.float64)
    synth.note_off()
    render(0.05)
    return x


def _log2_hz_swing(x: np.ndarray, rate: float) -> float:
    """How far ``x``'s pitch swings, in octaves (amplitude), at modulation ``rate`` Hz.

    Each cycle's frequency from its rising zero crossings (interpolated), then a sine and a
    cosine at ``rate`` fitted to its log2 by least squares.
    """
    i = np.nonzero((x[:-1] < 0.0) & (x[1:] >= 0.0))[0]
    t = (i + x[i] / (x[i] - x[i + 1])) / SR
    period = np.diff(t)
    mid = 0.5 * (t[1:] + t[:-1])
    basis = np.stack(
        [np.ones_like(mid), np.sin(2 * np.pi * rate * mid), np.cos(2 * np.pi * rate * mid)], 1
    )
    coef, *_ = np.linalg.lstsq(basis, -np.log2(period), rcond=None)
    return float(np.hypot(coef[1], coef[2]))


DEPTH_REL = 0.05  # every modulation measured within 5% of its parameter


@pytest.mark.parametrize("osc_n", [1, 2])
def test_osc3_to_pitch_at_level_0_is_vibrato_on_osc1_and_osc2(bare, osc_n):
    # Osc3 off the keyboard at 2 Hz, silent in the mixer (level 0), still modulates.
    bare.osc1_level = 0.1 if osc_n == 1 else 0.0
    bare.osc2_level = 0.1 if osc_n == 2 else 0.0
    bare.detune, bare.osc3_level, bare.osc3_track = 0.0, 0.0, False
    bare.osc3_to_pitch = 2.0
    swing = _log2_hz_swing(_bare_note(bare, 1000.0, 2.0), 2.0)
    print(f"\n  osc3_to_pitch 2 on osc{osc_n}: {swing * 12:.3f} semitones")
    assert swing * 12 == pytest.approx(2.0, rel=DEPTH_REL)


def test_filter_env_to_osc1_moves_osc1_only(bare):
    # A held filter envelope at 1 (no attack, full sustain) holds osc1 7 semitones up.
    bare.filter_attack, bare.filter_sustain, bare.filter_env_to_osc1 = 0.0, 1.0, 7.0
    bare.detune = 0.0
    up = _peak_hz(_bare_note(bare, 440.0, 1.0))
    bare.osc1_level, bare.osc2_level = 0.0, 1.0
    still = _peak_hz(_bare_note(bare, 440.0, 1.0))
    print(f"\n  filter_env_to_osc1 7: osc1 {12 * math.log2(up / 440):.4f} st, osc2 {still:.3f} Hz")
    assert 12 * math.log2(up / 440.0) == pytest.approx(7.0, rel=DEPTH_REL)
    assert still == pytest.approx(440.0, rel=1e-4)


def _exp_fm_sidebands(ratio: float, depth: float) -> np.ndarray:
    """Exponential FM's line amplitudes, carrier first: sidebands 0, +-1 and +-2.

    A carrier ``ratio`` times the modulator, its pitch moved ``depth`` octaves by a sine:
    one modulator period of the phase's periodic part, transformed.
    """
    n = 1 << 14
    u = np.arange(n) / n
    rise = ratio * 2.0 ** (depth * np.sin(2 * np.pi * u))  # cycles per modulator period
    phase = np.cumsum(rise) / n
    lines = np.fft.fft(np.exp(2j * np.pi * (phase - np.mean(rise) * u))) / n
    return np.abs(lines[[0, 1, -1, 2, -2]])


@pytest.mark.parametrize("semitones", [1.0, 3.0])
def test_osc2_to_osc1_fm_sidebands_match_its_depth(bare, semitones):
    # Osc1 a 2 kHz sine, osc2 (silent) a sine three octaves below: exponential FM.
    fc, ratio = 2000.0, 8.0
    bare.osc1_level, bare.detune, bare.osc2_octave = 0.1, -1200.0, -2
    bare.osc2_to_osc1 = semitones
    x = _bare_note(bare, fc, 1.0)
    fm = fc / ratio
    centre = fc * float(
        np.mean(2.0 ** ((semitones / 12) * np.sin(np.linspace(0, 2 * np.pi, 4096))))
    )
    t = np.arange(len(x)) / SR
    hann = np.hanning(len(x))

    def line(f):
        return abs(np.dot(x * hann, np.exp(-2j * np.pi * f * t)))

    measured = np.array([line(centre + d * fm) for d in (0, 1, -1, 2, -2)])
    first = (measured[1] + measured[2]) / (2 * measured[0])

    def model_first(octaves):
        m = _exp_fm_sidebands(ratio, octaves)
        return (m[1] + m[2]) / (2 * m[0])

    lo, hi = 0.0, 2.0 * semitones / 12  # the first sidebands grow with depth: bisect
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if model_first(mid) < first else (lo, mid)
    depth = 12 * 0.5 * (lo + hi)
    print(f"\n  osc2_to_osc1 {semitones}: sidebands say {depth:.4f} semitones")
    assert depth == pytest.approx(semitones, rel=DEPTH_REL)


def _duties(x: np.ndarray, per: int) -> tuple[np.ndarray, np.ndarray]:
    """Each pulse cycle's duty (high time over ``per`` samples) and its falling edge's time.

    The edges cross the midpoint of each cycle's own high and low levels (interpolated).
    """
    rises, falls = [], []
    for start in range(0, len(x) - per, per):
        c = x[start : start + per + 1]
        y = c - 0.5 * (c.max() + c.min())
        for i in np.nonzero(np.sign(y[:-1]) != np.sign(y[1:]))[0]:
            at = start + i + y[i] / (y[i] - y[i + 1])
            (rises if y[i] < y[i + 1] else falls).append(at)
    rises, falls = np.array(rises), np.array(falls)
    duty, when = [], []
    for r in rises:
        after = falls[falls > r]
        if len(after) and after[0] - r < per:
            duty.append((after[0] - r) / per)
            when.append(after[0] / SR)
    return np.array(duty), np.array(when)


@pytest.mark.parametrize("depth", [0.2, -0.2])
def test_filter_env_to_pwm_moves_osc1s_width_its_way(bare, depth):
    bare.osc1_wave, bare.osc1_level, bare.pulse_width = "pulse", 0.1, 0.5
    bare.filter_attack, bare.filter_sustain, bare.filter_env_to_pwm = 0.0, 1.0, depth
    duty, _ = _duties(_bare_note(bare, SPECTRUM_F0, 1.0), SR // int(SPECTRUM_F0))
    width = float(np.median(duty))
    print(f"\n  filter_env_to_pwm {depth}: width {width:.4f}")
    assert width - 0.5 == pytest.approx(depth, rel=DEPTH_REL)


def test_osc2_to_pwm_swings_osc1s_width_at_osc2s_rate(bare):
    # Osc1 a pulse at 375 Hz, osc2 (silent) a sine three octaves below swinging its width.
    bare.osc1_wave, bare.osc1_level, bare.pulse_width = "pulse", 0.1, 0.5
    bare.detune, bare.osc2_octave, bare.osc2_to_pwm = -1200.0, -2, 0.2
    x = _bare_note(bare, SPECTRUM_F0, 1.0)
    duty, when = _duties(x, SR // int(SPECTRUM_F0))
    rate = SPECTRUM_F0 / 8
    basis = np.stack(
        [np.ones_like(when), np.sin(2 * np.pi * rate * when), np.cos(2 * np.pi * rate * when)],
        1,
    )
    coef, *_ = np.linalg.lstsq(basis, duty, rcond=None)
    swing = float(np.hypot(coef[1], coef[2]))
    print(f"\n  osc2_to_pwm 0.2: width swings {swing:.4f} around {coef[0]:.4f}")
    assert swing == pytest.approx(0.2, rel=DEPTH_REL)


@pytest.mark.parametrize("source", ["osc2", "osc3"])
def test_cutoff_modulation_swings_a_singing_ladder(bare, source):
    # The ladder at resonance 1 sings at its cutoff; a 2 Hz sine moves it an octave each way.
    bare.osc1_level, bare.filter_type, bare.resonance, bare.cutoff = 0.0, "ladder", 1.0, 1000.0
    if source == "osc2":
        bare.detune = 0.0
        bare.osc2_to_cutoff = 1.0
        note = 2.0  # osc2 runs at the note: 2 Hz
    else:
        bare.osc3_track, bare.osc3_to_cutoff = False, 1.0
        note = 220.0
    render(0.05)
    bare.note_on(note)
    render(1.0)  # the oscillation builds up from the hiss
    x = render(2.0)[:, 0].astype(np.float64)
    bare.note_off()
    swing = _log2_hz_swing(x, 2.0)
    print(f"\n  {source}_to_cutoff 1: the ladder swings {swing:.4f} octaves")
    assert swing == pytest.approx(1.0, rel=DEPTH_REL)


MOD_RANGES = {
    "osc2_to_osc1": 48.0,
    "osc2_to_pwm": 0.45,
    "osc2_to_cutoff": 8.0,
    "filter_env_to_osc1": 48.0,
    "filter_env_to_pwm": 0.45,
    "osc3_to_pitch": 24.0,
    "osc3_to_cutoff": 8.0,
}


def test_sync_validation_and_defaults():
    synth = kiln.Synth()
    assert synth.sync is False and all(getattr(synth, name) == 0.0 for name in MOD_RANGES)
    with pytest.raises(ValueError, match="True or False"):
        synth.sync = 1
    synth.sync = True
    assert synth.sync is True and synth._bound_form("sync") == "switch"


@pytest.mark.parametrize("name", sorted(MOD_RANGES))
def test_modulation_depths_clamp_to_their_range(name):
    synth = kiln.Synth()
    limit = MOD_RANGES[name]
    setattr(synth, name, 1e3)
    assert getattr(synth, name) == limit
    setattr(synth, name, -1e3)
    assert getattr(synth, name) == -limit
    setattr(synth, name, 0.5 * limit)
    assert getattr(synth, name) == 0.5 * limit


def _split(x: np.ndarray, hz: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    """``x`` below and above ``hz`` (an FFT brick wall): a slow modulator and the tone."""
    spectrum = np.fft.rfft(x)
    low = np.fft.rfftfreq(len(x), 1 / SR) < hz
    return np.fft.irfft(spectrum * low, len(x)), np.fft.irfft(spectrum * ~low, len(x))


def _pitch_follows(x: np.ndarray) -> float:
    """How the tone's pitch correlates with the slow modulator heard beside it (-1 to 1)."""
    slow, tone = _split(x)
    i = np.nonzero((tone[:-1] < 0.0) & (tone[1:] >= 0.0))[0]
    t = i + tone[i] / (tone[i] - tone[i + 1])
    mid = (0.5 * (t[1:] + t[:-1])).astype(int)
    return float(np.corrcoef(-np.log2(np.diff(t)), slow[mid])[0, 1])


@pytest.mark.parametrize("route", ["osc3_to_pitch", "osc3_to_cutoff", "osc2_to_cutoff"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_modulation_moves_its_way(bare, route, sign):
    # The modulator, a 16 Hz sine, is heard at a low level beside the tone, so its phase is
    # known: a positive depth raises the pitch (or the singing ladder's) on its crests.
    if route == "osc3_to_pitch":
        bare.osc1_level, bare.osc2_level, note = 0.1, 0.0, 1000.0
    else:
        bare.osc1_level, bare.filter_type, bare.resonance = 0.0, "ladder", 1.0
        bare.cutoff, note = 1000.0, 1000.0
    if route.startswith("osc3"):
        bare.osc3_track, bare.osc3_octave, bare.osc3_detune = False, 2, 1200.0  # 16 Hz
        bare.osc3_level = 0.05
    else:
        bare.detune, bare.osc2_octave, bare.osc2_level = -1200.0, -2, 0.05
        note = 128.0  # osc2 at a sixteenth of it: 16 Hz; osc1 is silent
    setattr(bare, route, sign * (1.0 if route == "osc3_to_pitch" else 0.25))
    bare.note_on(note)
    render(1.0)  # the ladder's song builds up from the hiss
    x = render(2.0)[:, 0].astype(np.float64)
    bare.note_off()
    follows = _pitch_follows(x)
    print(f"\n  {route} {sign:+}: pitch follows the modulator {follows:+.2f}")
    assert follows * sign > 0.5


def test_sync_and_a_depth_switched_mid_note_stay_smooth_and_hand_back():
    from kiln.sound import _kernel, _shared

    _reset(collect=True)
    s = kiln.Synth()
    s.cutoff, s.osc1_octave, s.detune = 1500.0, 1, -500.0
    s.note_on(110.0)
    steady = render(0.2)
    parts = [steady]
    for sync, depth in [(True, 0.0), (True, 12.0), (False, 0.0), (True, 0.0), (False, 0.0)]:
        s.sync, s.osc2_to_osc1 = sync, depth  # between buffers, mid-note
        parts.append(render(0.15))
    x = np.concatenate(parts)[:, 0].astype(np.float64)
    assert np.isfinite(x).all()
    plain_step = np.abs(np.diff(steady[:, 0])).max()
    worst_step = np.abs(np.diff(x)).max()
    print(f"\n  largest step {worst_step:.4f}, against {plain_step:.4f} unmodulated")
    assert worst_step < 3.0 * plain_step
    # Back off: the voice's modulation state is empty, so it takes the plain loop again.
    rows = [
        _shared.VOICE_OFF + k * _shared.VOICE_W
        for k in range(_shared.MAX_VOICES)
        if _shared.block[_shared.VOICE_OFF + k * _shared.VOICE_W + _shared.V_ACTIVE]
    ]
    assert len(rows) == 1
    state = rows[0] + _shared.V_STATE
    mods = _shared.block[state + _kernel.S_MOD : state + _kernel.S_MOD + len(_kernel.MODS)]
    assert (mods == 0.0).all()
    assert _shared.block[state + _kernel.S_SYNC_ON] == 0.0
    assert (_shared.block[state + _kernel.S_SYNC + 2 : state + _kernel.S_SYNC + 4] == 0.0).all()
    s.note_off()
    render(0.3)
    del s
    _reset(collect=True)


def test_everything_at_once_stays_finite_and_audible():
    # A Prophet-style Poly-Mod sync sweep with every route on, at the extremes.
    _reset(collect=True)
    s = kiln.Synth()
    s.sync, s.osc1_wave, s.osc2_wave, s.osc3_wave = True, "saw+pulse", "triangle", "pulse"
    s.osc2_to_osc1, s.osc2_to_pwm, s.osc2_to_cutoff = 48.0, 0.45, 8.0
    s.filter_env_to_osc1, s.filter_env_to_pwm = 48.0, -0.45
    s.osc3_to_pitch, s.osc3_to_cutoff, s.osc3_level = 24.0, -8.0, 0.0
    s.resonance = 0.9
    for f in (55.0, 440.0, 3000.0):
        s.note_on(f)
    x = render(0.5)
    s.note_off()
    x = np.concatenate([x, render(0.5)])
    del s
    _reset(collect=True)
    assert np.isfinite(x).all() and np.abs(x).max() > 1e-3


# --- Unison and tolerances ----------------------------------------------------------------


def _voices(synth) -> np.ndarray:
    """The rows of ``synth``'s active voices in the shared block (a view per row)."""
    from kiln.sound import _shared

    rows = _shared.block[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(-1, _shared.VOICE_W)
    mine = (rows[:, _shared.V_ACTIVE] != 0.0) & (rows[:, _shared.V_GEN] == synth._gen)
    return rows[mine]


def _sounding_notes(synth) -> dict:
    """Note id -> how many of its copies sound (active, not fading)."""
    from kiln.sound import _kernel, _shared

    rows = _voices(synth)
    rows = rows[rows[:, _shared.V_STATE + _kernel.S_FADE] == 0.0]
    ids, counts = np.unique(rows[:, _shared.V_NOTE], return_counts=True)
    return dict(zip(ids.tolist(), counts.tolist(), strict=True))


def _peaks(x: np.ndarray, count: int) -> np.ndarray:
    """The ``count`` strongest spectral peaks of ``x``, Hz, ascending (parabolic, Hann)."""
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    is_peak = (power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:])
    idx = np.nonzero(is_peak)[0] + 1
    idx = idx[np.argsort(power[idx])[-count:]]
    hz = []
    for i in idx:
        a, b, c = np.log(power[i - 1 : i + 2] + 1e-300)
        hz.append((i + 0.5 * (a - c) / (a - 2 * b + c)) * SR / len(x))
    return np.sort(np.array(hz))


@pytest.fixture
def uni(bare):
    bare.detune, bare.unison_spread = 0.0, 0.0
    return bare


def test_unison_starts_n_copies_and_note_off_releases_them_all(uni):
    uni.unison = 4
    uni.note_on(220.0)
    render(0.05)
    rows = _voices(uni)
    from kiln.sound import _shared

    assert len(rows) == 4 and len(np.unique(rows[:, _shared.V_NOTE])) == 1
    assert (rows[:, _shared.V_GATE] > 0.0).all()
    uni.note_off(220.0)
    render(0.02)
    assert (_voices(uni)[:, _shared.V_GATE] == 0.0).all()
    render(0.2)
    assert len(_voices(uni)) == 0


@pytest.mark.parametrize("copies", [2, 3, 5])
def test_unison_copies_sit_at_their_detunes(uni, copies):
    uni.unison, uni.unison_detune = copies, 60.0
    uni.note_on(440.0)
    render(0.1)
    x = render(1.0)[:, 0].astype(np.float64)
    uni.note_off()
    render(0.05)
    cents = np.linspace(-30.0, 30.0, copies)
    expected = 440.0 * 2.0 ** (cents / 1200.0)
    measured = _peaks(x, copies)
    print(f"\n  {copies} copies: {np.round(measured, 3)} Hz, expected {np.round(expected, 3)}")
    assert measured == pytest.approx(expected, abs=0.05)


def test_unison_spread_pans_the_copies_apart(uni):
    uni.unison, uni.unison_detune, uni.unison_spread = 2, 100.0, 1.0
    uni.note_on(440.0)
    render(0.1)
    x = render(1.0).astype(np.float64)
    uni.note_off()
    render(0.05)
    low, high = 440.0 * 2.0 ** (-50 / 1200), 440.0 * 2.0 ** (50 / 1200)
    spectra = [np.abs(np.fft.rfft(x[:, ch] * np.hanning(len(x)))) for ch in (0, 1)]

    def level(ch, hz):
        i = int(round(hz * len(x) / SR))
        return float(np.sqrt((spectra[ch][i - 4 : i + 5] ** 2).sum()))  # no scalloping

    left_of_low = 20 * np.log10(level(1, low) / level(0, low))  # right against left
    right_of_high = 20 * np.log10(level(0, high) / level(1, high))
    print(
        f"\n  low copy in the right {left_of_low:.1f} dB, high in the left {right_of_high:.1f} dB"
    )
    assert left_of_low < -40.0 and right_of_high < -40.0
    # Equal power: each copy is as loud on its side as the pair is in the middle.
    assert level(0, low) == pytest.approx(level(1, high), rel=0.05)


def test_unison_spread_at_0_is_the_mono_mix():
    _reset(collect=True)
    s = kiln.Synth()
    s.unison, s.unison_spread = 3, 0.0
    s.note_on(220.0)
    x = render(0.3)
    s.note_off()
    del s
    _reset(collect=True)
    assert np.array_equal(x[:, 0], x[:, 1]) and np.abs(x).max() > 1e-3


def test_polyphony_steals_whole_unison_groups(uni):
    from kiln.sound import _shared

    uni.unison, uni.polyphony, uni.release = 4, 2, 0.5
    for f in (200.0, 300.0, 400.0):
        uni.note_on(f)
        render(0.02)
    rows = _voices(uni)
    held = rows[rows[:, _shared.V_GATE] > 0.0]
    assert sorted(set(held[:, _shared.V_FREQ].tolist())) == [300.0, 400.0]
    assert len(held) == 8
    released = rows[rows[:, _shared.V_GATE] == 0.0]
    assert set(released[:, _shared.V_FREQ].tolist()) == {200.0}
    assert len(released) == 4  # the stolen note rings out its release, whole


def test_a_unison_8_pads_third_chord_tone_releases_the_first_rather_than_cutting(uni):
    from kiln.sound import _shared

    uni.unison, uni.polyphony, uni.release = 8, 4, 0.5  # 16 // 8: two notes held at most
    assert uni.polyphony == 4  # reads back what was set
    for f in (200.0, 250.0, 300.0):
        uni.note_on(f)
        render(0.02)
    render(0.1)
    notes = _sounding_notes(uni)
    rows = _voices(uni)
    first = rows[rows[:, _shared.V_FREQ] == 200.0]
    print(f"\n  sounding copies per note: {sorted(notes.values())}")
    assert sorted(notes.values()) == [8, 8, 8]  # two held, and the first's tail, unfaded
    assert len(first) == 8 and (first[:, _shared.V_GATE] == 0.0).all()
    uni.note_off()
    render(0.6)


def test_the_global_budget_fades_whole_groups():
    from kiln.sound import _shared

    _reset(collect=True)
    pads = []
    for i in range(2):
        pad = kiln.Synth(polyphony=16)
        pad.volume = 0.0
        for k in range(10):
            pad.note_on(200.0 + 10 * (k + 20 * i))
        pads.append(pad)
    render(0.02)
    lead = kiln.Synth(polyphony=4)
    lead.volume, lead.unison = 0.0, 4
    for f in (300.0, 400.0):
        lead.note_on(f)
        render(0.02)
    render(0.02)
    notes = _sounding_notes(lead)
    from kiln.sound._kernel import _sounding_cost

    total = _sounding_cost(_shared.block)
    print(f"\n  lead copies per note {sorted(notes.values())}, budget {total:.2f}")
    assert sorted(notes.values()) == [4, 4]
    assert total < _shared.SOUNDING_MAX + 1.0
    for s in pads + [lead]:
        s.note_off()
    render(0.3)
    del pads, lead
    _reset(collect=True)


def test_a_heavy_patch_caps_unison_at_4_and_costs_more(uni):
    from kiln.sound import _kernel, _shared

    p = _shared.PARAM_OFF + uni._slot * _shared.PARAM_W
    assert _kernel._analog_weight(_shared.block, p) == 1.0
    uni.unison = 8
    uni.sync = True
    assert uni.unison == 8  # kept as asked
    uni.note_on(220.0)
    render(0.02)
    assert len(_voices(uni)) == 4
    assert _kernel._analog_weight(_shared.block, p) == pytest.approx(1.15)
    uni.osc2_to_osc1 = 7.0
    assert _kernel._analog_weight(_shared.block, p) == pytest.approx(1.35)
    uni.osc2_to_pwm, uni.filter_env_to_pwm = 0.2, 0.2
    assert _kernel._analog_weight(_shared.block, p) == pytest.approx(1.67)
    uni.osc3_level = 0.5
    assert _kernel._analog_weight(_shared.block, p) == pytest.approx(1.82)
    uni.note_off()
    render(0.05)


def test_mono_legato_moves_every_copy(uni):
    from kiln.sound import _shared

    uni.polyphony, uni.unison, uni.unison_detune = 1, 3, 40.0
    uni.note_on(220.0)
    render(0.05)
    first = _voices(uni)[:, _shared.V_NOTE]
    uni.note_on(330.0)  # legato
    render(0.3)
    rows = _voices(uni)
    assert len(rows) == 3
    assert (rows[:, _shared.V_FREQ] == 330.0).all()
    assert len(np.unique(rows[:, _shared.V_NOTE])) == 1 and rows[0, _shared.V_NOTE] != first[0]
    x = render(1.0)[:, 0].astype(np.float64)
    expected = 330.0 * 2.0 ** (np.array([-20.0, 0.0, 20.0]) / 1200.0)
    assert _peaks(x, 3) == pytest.approx(expected, abs=0.05)
    uni.note_off()
    render(0.02)
    assert (_voices(uni)[:, _shared.V_GATE] == 0.0).all()
    render(0.1)


def _tolerance_render(tolerance: float) -> np.ndarray:
    _reset(collect=True)
    s = kiln.Synth()
    s.tolerance = tolerance
    for f in (110.0, 165.0, 220.0):
        s.note_on(f)
    x = render(0.3)
    s.note_off()
    x = np.concatenate([x, render(0.1)])
    del s
    _reset(collect=True)
    return x


def test_tolerance_is_seeded_and_bounded():
    from kiln.sound import _kernel, _shared

    a = _tolerance_render(1.0)
    assert np.array_equal(a, _tolerance_render(1.0))  # the same on every run
    assert not np.array_equal(a, _tolerance_render(0.0))
    # Every row's offsets lie within the documented reach, and rows differ.
    offsets = np.array([[_kernel._card(k, i) for i in range(3)] for k in range(_shared.MAX_VOICES)])
    assert np.abs(offsets).max() <= 1.0 and offsets.std(axis=0).min() > 0.4
    _reset(collect=True)
    s = kiln.Synth()
    s.tolerance = 0.5
    s.note_on(220.0)
    s.note_on(330.0)
    render(0.02)
    tol = _voices(s)[:, _shared.V_STATE + _kernel.S_TOL : _shared.V_STATE + _kernel.S_TOL + 3]
    limits = 0.5 * np.array([_kernel.TOL_CENTS / 1200, _kernel.TOL_CUTOFF_OCT, _kernel.TOL_ENV_OCT])
    assert (np.abs(tol) <= limits).all() and not np.array_equal(tol[0], tol[1])
    s.note_off()
    render(0.3)
    del s
    _reset(collect=True)


def test_tolerance_moves_the_pitch_by_its_cents(bare):
    from kiln.sound import _kernel, _shared

    bare.tolerance = 1.0
    bare.note_on(440.0)
    render(0.02)
    row = _voices(bare)[0]
    cents = row[_shared.V_STATE + _kernel.S_TOL] * 1200.0
    x = render(1.0)[:, 0].astype(np.float64)
    hz = _peak_hz(x)
    print(f"\n  tolerance pitch {cents:+.2f} cents, measured {1200 * math.log2(hz / 440):+.2f}")
    assert hz == pytest.approx(440.0 * 2.0 ** (cents / 1200.0), abs=0.02)
    bare.note_off()
    render(0.05)


def test_unison_validation_and_defaults():
    s = kiln.Synth()
    assert (s.unison, s.unison_detune, s.unison_spread, s.tolerance) == (1, 20.0, 0.5, 0.0)
    s.unison = 12
    assert s.unison == 8
    s.unison = 0
    assert s.unison == 1
    for bad in (2.5, True, float("nan")):
        with pytest.raises(ValueError):
            s.unison = bad
    s.unison_detune, s.unison_spread, s.tolerance = 500.0, -1.0, 3.0
    assert (s.unison_detune, s.unison_spread, s.tolerance) == (100.0, 0.0, 1.0)


def test_a_burst_in_one_buffer_keeps_groups_whole_and_note_off_ends_them():
    from kiln.sound import _shared

    _reset(collect=True)
    s = kiln.Synth(polyphony=4)
    s.unison = 8
    for f in (200.0, 250.0, 300.0):
        s.note_on(f)
    s.note_off(200.0)  # all before one render
    render(0.05)
    assert set(_sounding_notes(s).values()) <= {8} and _sounding_notes(s)
    s.note_off()
    render(0.02)
    assert (_voices(s)[:, _shared.V_GATE] == 0.0).all()
    render(0.3)
    assert len(_voices(s)) == 0
    del s
    _reset(collect=True)


def test_tolerance_hands_repeated_notes_different_voice_cards():
    from kiln.sound import _kernel, _shared

    _reset(collect=True)
    s = kiln.Synth()
    s.tolerance, s.release = 1.0, 0.0
    cards = []
    for _ in range(4):  # staccato: each note ends before the next
        s.note_on(220.0)
        render(0.02)
        cards.append(_voices(s)[0, _shared.V_STATE + _kernel.S_TOL])
        s.note_off()
        render(0.05)
    print(f"\n  pitch offsets, cents: {np.round(np.array(cards) * 1200, 2)}")
    assert len(set(cards)) == 4
    del s
    _reset(collect=True)


# --- Filters: notch, lp24, the pre-filter high-pass; amp_source -------------------------

FILTER_SR = 4 * SR  # the voice runs its filters at 4x


@njit(cache=True)
def _filter_run(kind, x, g, p):
    """``x`` through one filter: 0 the SVF's notch (damping p), 1 lp24 (feedback p),
    2 the high-pass, 3 the ladder as the voice runs it (feedback p)."""
    st = np.zeros(8)
    y = np.empty_like(x)
    for i in range(len(x)):
        if kind == 0:
            y[i] = flt.svf(st, 0, x[i], g, p, flt.NOTCH)
        elif kind == 1:
            y[i] = flt.ota_lowpass(st, 0, x[i], g, p)
        elif kind == 2:
            y[i] = flt.highpass(st, 0, x[i], g)
        else:
            y[i] = 2.0 * flt.ladder(st, 0, x[i] / 2.0, g, p)
    return y


def _analytic(kind: int, s: np.ndarray, p: float) -> np.ndarray:
    if kind == 0:
        return (s * s + 1) / (s * s + 2 * p * s + 1)
    if kind == 1:
        return (1 + p / 2) / ((1 + s) ** 4 + p)
    return s / (s + 1)


@pytest.mark.parametrize(
    ("kind", "res"),
    [(0, 0.0), (0, 0.5), (0, 0.9), (1, 0.0), (1, 0.5), (1, 0.9), (2, 0.0)],
    ids=["notch-0", "notch-.5", "notch-.9", "lp24-0", "lp24-.5", "lp24-.9", "highpass"],
)
@pytest.mark.parametrize("cutoff", [100.0, 1000.0, 8000.0])
def test_filter_magnitude_matches_its_analytic_curve(kind, res, cutoff):
    # A small impulse (the limiters stay out of it), against the analog prototype through
    # the prewarped bilinear transform, to 0.4 of Nyquist; deep nulls (< -40 dB) excluded.
    p = flt.svf_damping(res) if kind == 0 else flt.LADDER_K_MAX * res
    g = flt.prewarp(cutoff, FILTER_SR)
    n = 1 << 17
    impulse = np.zeros(n)
    impulse[0] = 1e-4
    response = np.abs(np.fft.rfft(_filter_run(kind, impulse, g, p))) / 1e-4
    measured = 20 * np.log10(response + 1e-300)
    f = np.fft.rfftfreq(n, 1 / FILTER_SR)
    s = 1j * np.tan(np.pi * f / FILTER_SR) / g
    expected = 20 * np.log10(np.abs(_analytic(kind, s, p)) + 1e-300)
    band = (f > 10.0) & (f <= 0.4 * FILTER_SR / 2) & (expected > -40.0)
    error = np.abs(measured - expected)[band].max()
    print(f"\n  kind {kind}, resonance {res}, {cutoff:.0f} Hz: max error {error:.2e} dB")
    assert error < 1.0


def _cross_db(ref: np.ndarray, out: np.ndarray, f: np.ndarray, seg: int = 4096) -> np.ndarray:
    """|H| in dB of ``out`` against ``ref`` (Welch cross-spectrum), at bins ``f`` Hz."""
    win = np.hanning(seg)
    sxy = np.zeros(seg // 2 + 1, complex)
    sxx = np.zeros(seg // 2 + 1)
    for i in range(0, len(ref) - seg, seg // 2):
        a = np.fft.rfft(ref[i : i + seg] * win)
        b = np.fft.rfft(out[i : i + seg] * win)
        sxy += np.conj(a) * b
        sxx += np.abs(a) ** 2
    h = 20 * np.log10(np.abs(sxy) / sxx)
    return np.interp(f, np.fft.rfftfreq(seg, 1 / SR), h)


def _noise_voice(**controls) -> np.ndarray:
    """Quiet white noise through the voice from sample 0 (the same noise every time)."""
    _reset(collect=True)
    s = kiln.Synth()
    s.osc1_level = s.osc2_level = 0.0
    s.noise_level, s.drive, s.attack, s.drift = 0.1, 0.0, 0.0, 0.0
    for name, value in controls.items():
        setattr(s, name, value)
    s.note_on(220.0)
    x = render(2.0)[SR // 10 :, 0].astype(np.float64)
    s.note_off()
    del s
    _reset(collect=True)
    return x


@pytest.mark.parametrize("name", ["highpass", "notch", "lp24"])
def test_filter_through_the_voice_matches_its_analytic_curve(name):
    # The same noise through the voice twice, the filter under test against a reference;
    # their ratio cancels the rest of the voice (drive, VCA, decimators), to 0.4 Nyquist.
    f = np.linspace(50.0, 0.4 * SR / 2, 200)
    s = 1j * np.tan(np.pi * f / FILTER_SR)
    if name == "highpass":
        ref = _noise_voice(filter_type="lp", cutoff=20000.0)
        out = _noise_voice(filter_type="lp", cutoff=20000.0, highpass=500.0)
        expected = _analytic(2, s / flt.prewarp(500.0, FILTER_SR), 0.0)
    else:
        ref = _noise_voice(filter_type="hp", cutoff=20.0)  # flat but for a 20 Hz corner
        out = _noise_voice(filter_type=name, cutoff=2000.0, resonance=0.5)
        hp = s / flt.prewarp(20.0, FILTER_SR)
        ref_h = hp * hp / (hp * hp + 2 * flt.svf_damping(0.0) * hp + 1)
        sn = s / flt.prewarp(2000.0, FILTER_SR)
        if name == "notch":
            h = _analytic(0, sn, flt.svf_damping(0.5))
        else:
            h = _analytic(1, sn, flt.LADDER_K_MAX * 0.5)
        expected = h / ref_h
    expected_db = 20 * np.log10(np.abs(expected))
    measured = _cross_db(ref, out, f)
    band = expected_db > -30.0
    error = np.abs(measured - expected_db)[band].max()
    print(f"\n  {name} through the voice: max error {error:.3f} dB")
    assert error < 1.0


def _singing(filter_type: str, resonance: float) -> np.ndarray:
    _reset(collect=True)
    s = kiln.Synth()
    s.osc1_level = s.osc2_level = 0.0  # only the voice's hiss
    s.filter_type, s.cutoff, s.resonance, s.attack = filter_type, 1000.0, resonance, 0.0
    s.note_on(220.0)
    render(1.0)  # the oscillation builds up from the hiss
    x = render(1.0)[:, 0].astype(np.float64)
    s.note_off()
    del s
    _reset(collect=True)
    return x


def test_lp24_self_oscillates_above_095_as_a_bounded_sine():
    # lp24 sings at its cutoff above k = 4 (resonance 0.952), as the ladder does; below,
    # it rings and dies back to the hiss. Its limiter sets the level.
    quiet = _singing("lp24", 0.9)
    sings = _singing("lp24", 1.0)
    ladder = _singing("ladder", 1.0)
    peak_db = 20 * np.log10(np.abs(sings).max())
    ladder_db = 20 * np.log10(np.abs(ladder).max())
    print(
        f"\n  lp24 at resonance 1: {_peak_hz(sings):.1f} Hz, peak {peak_db:.1f} dBFS"
        f" (ladder {ladder_db:.1f}); at 0.9 peak {20 * np.log10(np.abs(quiet).max()):.1f}"
    )
    assert np.abs(quiet).max() < 1e-3
    assert _peak_hz(sings) == pytest.approx(1000.0, rel=0.03)
    assert abs(peak_db - ladder_db) < 3.0
    # A sine: little but the fundamental (no square-ish clipping).
    power = np.abs(np.fft.rfft(sings * np.hanning(len(sings)))) ** 2
    i = int(round(_peak_hz(sings) * len(sings) / SR))
    assert power[i - 3 : i + 4].sum() > 0.97 * power.sum()


def test_lp24_keeps_loud_input_unclipped_where_the_ladder_saturates():
    # A full-scale 200 Hz sine, well below the cutoff, resonance 0: lp24 passes it clean,
    # the ladder's input tanh bends it.
    x = np.sin(2 * np.pi * 200.0 * np.arange(FILTER_SR // 10) / FILTER_SR)
    g = flt.prewarp(4000.0, FILTER_SR)
    tail = slice(-FILTER_SR // 20, None)

    def thd(y):
        power = np.abs(np.fft.rfft(y[tail] * np.hanning(len(y[tail])))) ** 2
        i = int(round(200.0 * len(y[tail]) / FILTER_SR))
        return 1.0 - power[i - 3 : i + 4].sum() / power.sum()

    assert thd(_filter_run(1, x, g, 0.0)) < 1e-6
    assert thd(_filter_run(3, x, g, 0.0)) > 1e-4


def test_highpass_none_and_amp_source_amp_leave_the_sound_bit_exact():
    # The plain-saws golden's patch, with the new controls written at their defaults.
    expected = np.load(GOLDENS / "plain_saws_ladder.npy")
    _reset(collect=True)
    synth = kiln.Synth()
    synth.highpass, synth.amp_source = None, "amp"
    synth.cutoff, synth.resonance = 1500.0, 0.3
    synth.note_on(110.0)
    synth.note_on(164.8, 0.7)
    head = render(0.3)
    synth.note_off()
    audio = np.concatenate([head, render(0.1)])
    del synth
    _reset(collect=True)
    actual = np.ascontiguousarray(audio[::GOLDEN_STRIDE, 0], dtype=np.float32)
    assert np.abs(actual - expected).max() <= GOLDEN_TOLERANCE


def test_highpass_toggled_and_swept_on_a_held_note_never_clicks(bare):
    # On and off crossfade over GLIDE_S and the cutoff glides: no jump (it was
    # x - lp to x in one sample) and no zipper at the buffer edges.
    bare.note_on(55.0)
    render(0.2)
    steady = render(0.2)[:, 0].astype(np.float64)
    parts = [steady]
    for hp in (500.0, None, 500.0, 2000.0, 100.0, 1000.0, None, 300.0):
        bare.highpass = hp
        parts.append(render(0.05)[:, 0].astype(np.float64))
    x = np.concatenate(parts)
    step = float(np.abs(np.diff(steady)).max())
    worst = float(np.abs(np.diff(x)).max())
    print(f"\n  largest step {worst / step:.3f} x the steady one")
    assert np.isfinite(x).all()
    assert worst <= 2.0 * step


@pytest.mark.parametrize("release", [0.0, 0.001, 0.005])
def test_a_low_note_with_a_short_release_stops_without_a_jump(bare, release):
    from kiln.sound import _kernel

    # The amp is silent within a few ms, but the DC blocker still holds a tail of a low
    # note: the voice ramps its last output to 0 (TAIL_S) rather than cutting it.
    bare.release = release
    bare.note_on(55.0)
    head = render(0.3)[:, 0].astype(np.float64)
    bare.note_off()
    tail = render(0.1)[:, 0].astype(np.float64)
    peak = float(np.abs(head[len(head) // 2 :]).max())
    stop = int(np.nonzero(tail)[0][-1])
    jump = abs(tail[stop]) / peak
    ramp = tail[max(stop - int(_kernel.TAIL_S * SR) - 1, 0) : stop + 2]  # into it and out
    worst = float(np.abs(np.diff(ramp)).max()) / peak
    print(f"\n  release {release * 1000:g} ms: jump at the stop {jump:.2e}, step {worst:.4f}")
    assert len(_voices(bare)) == 0  # freed all the same
    assert stop < len(tail) - 1
    assert jump < 0.01 and worst < 0.01


def test_a_legato_note_on_a_voice_in_its_tail_out_still_sounds(bare):
    # Mono, sustain 0: the held note decays to silence and its row tails out with the key
    # still down. A note then must start, not retune a row that is about to be freed.
    from kiln.sound import _kernel, _shared

    bare.polyphony, bare.sustain, bare.decay = 1, 0.0, 0.005
    bare.note_on(55.0)
    for _ in range(2000):
        render(16 / SR)
        rows = _voices(bare)
        if len(rows) and rows[0, _shared.V_STATE + _kernel.S_TAIL] > 0.0:
            break
    else:
        pytest.fail("the voice never tailed out")
    bare.sustain = 1.0  # the new note holds (the tailing row is past its envelope)
    bare.note_on(110.0)
    x = render(0.2)[:, 0].astype(np.float64)
    assert np.abs(x[len(x) // 2 :]).max() > 0.05


def test_filter_controls_read_back_and_validate():
    s = kiln.Synth()
    assert s.highpass is None and s.amp_source == "amp"
    s.highpass = 300.0
    assert s.highpass == 300.0
    s.highpass = 5.0
    assert s.highpass == 20.0  # clamped up to 20 Hz
    s.highpass = 0
    assert s.highpass is None
    for bad in (-1.0, True, float("nan")):
        with pytest.raises(ValueError):
            s.highpass = bad
    for name in ("notch", "lp24"):
        s.filter_type = name
        assert s.filter_type == name
    with pytest.raises(ValueError, match="amp, filter, gate"):
        s.amp_source = "env"


ENV = {"attack": 0.05, "decay": 0.1, "sustain": 0.4, "release": 0.1}


def _amp_render(freq: float = 55.0, **controls) -> np.ndarray:
    _reset(collect=True)
    s = kiln.Synth()
    s.osc1_wave, s.osc2_level, s.drift = "sine", 0.0, 0.0
    s.filter_type, s.cutoff, s.drive = "lp", 20000.0, 0.0
    for name, value in controls.items():
        setattr(s, name, value)
    s.note_on(freq)
    head = render(0.4)
    s.note_off()
    x = np.concatenate([head, render(0.2)])[:, 0].astype(np.float64)
    del s
    _reset(collect=True)
    return x


def test_amp_source_filter_runs_the_amp_on_the_filter_envelope():
    # The amp follows the filter ADSR exactly: the same render as the amp ADSR set to it,
    # and nothing like the amp ADSR's own settings.
    filt = {f"filter_{k}": v for k, v in ENV.items()}
    shared = _amp_render(amp_source="filter", attack=1.0, sustain=1.0, **filt)
    copied = _amp_render(**ENV, **filt)
    own = _amp_render(attack=1.0, sustain=1.0, **filt)
    assert np.array_equal(shared, copied)
    assert np.abs(shared - own).max() > 0.01
    # Its shape: the peak at the attack's end, sustain at 0.4 of it, silent after release.
    period = int(SR / 55.0)
    level = np.array([np.abs(shared[i : i + period]).max() for i in range(0, len(shared), period)])
    peak = level.max()
    t_peak = np.argmax(level) * period / SR
    held = level[int(0.3 * SR / period)]
    print(f"\n  peak at {t_peak * 1000:.0f} ms, sustain {held / peak:.3f} of it")
    assert 0.03 < t_peak < 0.08
    assert held / peak == pytest.approx(0.4, abs=0.03)
    assert np.abs(shared[-SR // 20 :]).max() < 1e-3 * peak


def test_amp_source_gate_holds_flat_and_never_clicks():
    # Full level while held, whatever the amp ADSR says, reached within GATE_S; the
    # largest step from one sample to the next stays near the sine's own (2 pi f / sr of
    # its peak: 0.029 at 220 Hz), where instant amp edges jump.
    x = _amp_render(220.0, amp_source="gate", attack=1.0, decay=0.05, sustain=0.1, release=2.0)
    hard = _amp_render(220.0, attack=0.0, release=0.0)
    period = int(SR / 220.0) + 1
    held = x[int(0.02 * SR) : int(0.4 * SR)]
    level = np.array(
        [np.abs(held[i : i + period]).max() for i in range(0, len(held) - period, period)]
    )
    peak = level.max()
    step = np.abs(np.diff(x)).max() / peak
    hard_step = np.abs(np.diff(hard)).max() / np.abs(hard).max()
    print(
        f"\n  gate: held {level.min() / peak:.4f}..1; max step {step:.4f} (hard: {hard_step:.4f})"
    )
    assert level.min() > 0.995 * peak
    assert np.abs(x[: int(0.01 * SR)]).max() > 0.95 * peak  # open within 10 ms
    assert step < 0.05
    assert hard_step > 2 * step
    assert np.abs(x[int(0.43 * SR) :]).max() < 1e-3 * peak  # closed after GATE_S, not 2 s


def test_lp24_costs_its_budget_weight():
    from kiln.sound import _kernel, _shared

    s = kiln.Synth()
    p = _shared.PARAM_OFF + s._slot * _shared.PARAM_W
    assert _kernel._analog_weight(_shared.block, p) == 1.0
    s.filter_type = "lp24"
    assert _kernel._analog_weight(_shared.block, p) == pytest.approx(1.0 + _kernel.W_LP24)
    s.filter_type, s.highpass, s.amp_source = "notch", 300.0, "gate"
    assert _kernel._analog_weight(_shared.block, p) == 1.0


# --- Live: the heaviest patch on the device, under the 10,000-circle draw load -----------


def _heaviest_patch() -> "kiln.Synth":
    """Osc3 on, sync, osc2 to osc1, PWM and cutoff routes, lp24, unison 4, 8 notes."""
    s = kiln.Synth(polyphony=8)
    s.volume = 0.1
    s.osc1_wave, s.osc2_wave, s.osc3_wave = "saw+pulse", "saw", "triangle"
    s.osc2_octave, s.osc3_level = 1, 0.5
    s.sync, s.osc2_to_osc1, s.osc2_to_pwm, s.osc2_to_cutoff = True, 0.3, 0.2, 0.5
    s.osc3_to_cutoff, s.filter_type, s.cutoff, s.unison = 0.3, "lp24", 1800.0, 4
    return s


@pytest.mark.audio
@pytest.mark.slow
def test_heaviest_patch_on_the_device_under_the_10k_circle_load(monkeypatch):
    """No lost buffers with the heaviest patch (8 notes, unison 4) on the real device,
    silent (gain 0), while Kiln draws 10,000 circles a frame. Reports render µs per voice."""
    import os
    import time

    from _overload import inconclusive_if_overloaded
    from _sketch import Sketch

    from kiln.sound import _kernel, _shared
    from kiln.testing import render_frames

    notes = [55.0 * 2 ** (k / 12) for k in (0, 3, 7, 10, 12, 15, 19, 22)]
    block = _shared.block

    # Offline, quiet of the draw: render cost per buffer of the same patch.
    synth = _heaviest_patch()
    for f in notes:
        synth.note_on(f)
    render(0.3)  # warm up (compile, voice start)
    buffer = int(block[_shared.H_BUFFER])
    sr = block[_shared.H_SR]
    seconds = []
    for _ in range(8):
        t = time.perf_counter()
        render(0.5)
        seconds.append((time.perf_counter() - t) / (0.5 * sr / buffer))
    per_buffer = min(seconds)
    # The budget holds floor(16 / cost) notes of 4 copies each; the rest are faded out.
    p = _shared.PARAM_OFF + synth._slot * _shared.PARAM_W
    weight = _kernel._analog_weight(block, p)
    voices = min(len(notes), int(_kernel.SOUNDING_PER_INSTRUMENT // (4 * weight))) * 4
    period = buffer / sr
    print(
        f"\n  offline: {per_buffer * 1e6:.0f} us a buffer for {voices} voices"
        f" (weight {weight:.2f} each) = {per_buffer * 1e6 / voices:.1f} us a voice,"
        f" {100 * per_buffer / period:.1f} % of the {period * 1e3:.2f} ms period;"
        f" budget fades {block[_shared.H_BUDGET_FADES]:.0f}"
    )
    _reset()

    # Live: the device, silent, and the draw load on the main thread.
    monkeypatch.delenv("KILN_AUDIO", raising=False)
    kiln.master.volume = 0.0
    try:
        stream = kiln.SoundStream()
        stream.open(sample_rate=48000, buffer_size=256)
        live = _heaviest_patch()
        for f in notes:
            live.note_on(f)
        deadline = time.perf_counter() + 2.0
        while block[_shared.H_CALLS] < 5 and time.perf_counter() < deadline:
            time.sleep(0.001)
        rng = np.random.default_rng(1)
        pos = rng.uniform(0, 512, (10_000, 2)).astype(np.float32)

        def draw(app):
            kiln.circles(pos, 3.0, (255, 160, 60))

        start_calls, fades = block[_shared.H_CALLS], block[_shared.H_BUDGET_FADES]
        t0 = time.perf_counter()
        render_frames(Sketch(draw), frames=300, size=(512, 512), fps=60)
        wall = time.perf_counter() - t0
        time.sleep(0.1)
        span = block[_shared.H_TLAST] - block[_shared.H_T0]
        lost = span * block[_shared.H_SR] / buffer + 1 - block[_shared.H_CALLS]
        calls = block[_shared.H_CALLS] - start_calls
        underflows = block[_shared.H_UNDERFLOWS]
        average, cores = os.getloadavg()[0], os.cpu_count()
        print(
            f"  live: {calls:.0f} buffers in {wall:.1f} s, 10,000 circles x 300 frames at 60 fps;"
            f" lost {lost:.1f}, PortAudio underflows {underflows:.0f}, budget fades"
            f" {block[_shared.H_BUDGET_FADES] - fades:.0f}; load {average:.1f} on {cores} cores"
        )
        if abs(lost) >= 1.0 or underflows:
            inconclusive_if_overloaded(f"lost {lost:.1f}, underflows {underflows:.0f}")
        assert abs(lost) < 1.0
        assert underflows == 0
        # Loose bounds, for a loaded machine: well under the period; under 4x the plain voice.
        # A wall-clock timing, so an overloaded machine makes it inconclusive, not a failure.
        if per_buffer >= 0.8 * period or per_buffer * 1e6 / voices >= 400.0:
            inconclusive_if_overloaded(f"{per_buffer * 1e6 / voices:.0f} us a voice")
        assert per_buffer < 0.8 * period
        assert per_buffer * 1e6 / voices < 400.0
    finally:
        kiln.SoundStream().close()
        kiln.master.fx = []
        kiln.master.volume = 1.0


# --- Presets ----------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(kiln.sound.PRESETS))
def test_every_preset_constructs_and_renders_finite_sound(name):
    _reset(collect=True)
    synth = kiln.Synth(preset=name)
    for midi in (48, 55, 60):
        synth.note_on(kiln.note_to_freq(midi), 0.9)
    head = render(0.6)
    synth.note_off()
    audio = np.concatenate([head, render(0.2)])
    del synth
    _reset(collect=True)
    assert set(kiln.sound.PRESETS) == set(kiln.sound.presets.SETTINGS)
    assert np.isfinite(audio).all()
    assert np.abs(audio).max() > 1e-3  # sound, not silence


# --- The Juno's LFO: free-running and shared (lfo_mode), and its delay (lfo_delay) ------


def _lfo_states(synth) -> list[tuple[float, float]]:
    """Each of ``synth``'s sounding voices' LFO (phase, held value), in voice-row order."""
    from kiln.sound import _shared
    from kiln.sound._kernel import S_LFO

    rows = []
    for k in range(_shared.MAX_VOICES):
        v = _shared.VOICE_OFF + k * _shared.VOICE_W
        b = _shared.block
        if b[v + _shared.V_ACTIVE] != 0.0 and int(b[v + _shared.V_INSTR]) == synth._slot:
            s = v + _shared.V_STATE + S_LFO
            rows.append((float(b[s]), float(b[s + 1])))
    return rows


@pytest.mark.parametrize("shape", ["sine", "sample_hold"])
def test_free_lfo_is_one_lfo_every_voice_of_a_chord_reads(shape):
    _reset(collect=True)
    synth = kiln.Synth()
    synth.lfo_mode, synth.lfo_rate, synth.lfo_shape = "free", 3.0, shape
    synth.note_on(220.0)
    render(0.13)
    synth.note_on(330.0)  # struck later, yet in step with the first
    for _ in range(3):  # across chunks and several sample-and-hold steps
        render(0.37)
        (a, held_a), (b, held_b) = _lfo_states(synth)
        assert a == b and held_a == held_b  # bit-identical: the same LFO
    synth.note_off()
    render(0.3)
    del synth
    _reset(collect=True)


def test_key_lfo_restarts_at_each_note():
    _reset(collect=True)
    synth = kiln.Synth()
    assert synth.lfo_mode == "key" and synth.lfo_delay == 0.0  # the defaults: as before
    synth.lfo_rate = 3.0
    synth.note_on(220.0)
    render(0.125)
    synth.note_on(330.0)
    render(0.25)
    (a, _), (b, _) = _lfo_states(synth)
    assert a == pytest.approx(3.0 * 0.375 % 1.0, abs=1e-3)  # from its own note-on
    assert b == pytest.approx(3.0 * 0.25, abs=1e-3)
    synth.note_off()
    render(0.3)
    del synth
    _reset(collect=True)


def test_free_lfo_keeps_running_between_notes():
    _reset(collect=True)
    synth = kiln.Synth()
    synth.lfo_mode, synth.lfo_rate = "free", 2.5
    synth.attack = synth.release = 0.0
    synth.note_on(220.0)
    render(0.1)
    ((first, _),) = _lfo_states(synth)
    synth.note_off()
    render(0.77)  # silence: no voice renders, the LFO still moves on
    assert _lfo_states(synth) == []
    synth.note_on(220.0)
    render(0.1)
    ((second, _),) = _lfo_states(synth)
    assert (second - first) % 1.0 == pytest.approx(2.5 * 0.87 % 1.0, abs=1e-3)
    synth.note_off()
    render(0.1)
    del synth
    _reset(collect=True)


@pytest.mark.parametrize("mode", ["key", "free"])
def test_lfo_delay_fades_the_vibrato_in_over_its_time(bare, mode):
    bare.lfo_mode, bare.lfo_rate, bare.lfo_to_pitch = mode, 6.0, 1.0
    full = 1.0 / 12.0  # octaves
    bare.lfo_delay = 1.0
    bare.note_on(220.0)
    x = render(1.5)[:, 0].astype(np.float64)
    bare.note_off()
    render(0.05)
    # Over the first half second the ramp averages a quarter of the depth; after the
    # delay it is whole.
    assert _log2_hz_swing(x[: SR // 2], 6.0) == pytest.approx(0.25 * full, rel=0.15)
    assert _log2_hz_swing(x[int(1.05 * SR) :], 6.0) == pytest.approx(full, rel=DEPTH_REL)
    bare.lfo_delay = 0.0  # none: whole from the note-on
    bare.note_on(220.0)
    x = render(0.5)[:, 0].astype(np.float64)
    assert _log2_hz_swing(x, 6.0) == pytest.approx(full, rel=DEPTH_REL)


def test_lfo_mode_and_delay_validation():
    synth = kiln.Synth()
    with pytest.raises(ValueError, match="lfo_mode"):
        synth.lfo_mode = "sync"
    synth.lfo_delay = 9.0
    assert synth.lfo_delay == 5.0


def test_a_freq_release_ends_a_note_started_before_the_transpose_changed():
    from kiln.sound import _shared

    _reset(collect=True)
    s = kiln.Synth(polyphony=4)
    s.note_on(220.0)
    render(0.05)
    started = set(_voices(s)[:, _shared.V_NOTE].tolist())
    s.transpose = 12.0  # an octave switch with the key still down
    s.note_off(220.0)  # releases the note at 220 Hz, not only one at 440 Hz
    render(0.05)
    rows = _voices(s)
    assert started and (rows[:, _shared.V_GATE] == 0.0).all()
    s.transpose = 0.0
    del s
    _reset(collect=True)
