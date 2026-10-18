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
