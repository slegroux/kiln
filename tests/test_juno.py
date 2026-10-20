"""The Juno-60 components of kiln.Synth, measured against the circuit (plan kiln-juno-match).

The IR3109 VCF (``filter_type="ir3109"``, ``dsp.filter.ir3109``): its small-signal
response against the analog four-pole, its passband (the BA662 compensation keeps it at
unity), where and how loud it self-oscillates, and its stability at the extremes. The
goldens of ``test_sound_classic`` prove the existing filters unchanged.
"""

import numpy as np
import pytest
from numba import njit

import kiln
from kiln.sound.dsp import filter as flt
from kiln.sound.offline import _reset, render

SR = 48000
FILTER_SR = 4 * SR  # the voice runs its filters at 4x


@njit(cache=True)
def _ir3109_run(x, g, k):
    st = np.zeros(4)
    y = np.empty_like(x)
    for i in range(len(x)):
        y[i] = flt.ir3109(st, 0, x[i], g, k)
    return y


@pytest.mark.parametrize("res", [0.0, 0.5, 0.8])
@pytest.mark.parametrize("cutoff", [100.0, 1000.0, 8000.0])
def test_ir3109_small_signal_matches_the_four_pole(cutoff, res):
    # A small impulse (the tanh curves stay linear) against (1 + k) / ((1 + s)^4 + k)
    # through the prewarped bilinear transform, to 0.4 of Nyquist; below -40 dB excluded.
    k = flt.IR3109_K_MAX * res
    g = flt.prewarp(cutoff, FILTER_SR)
    n = 1 << 17
    impulse = np.zeros(n)
    impulse[0] = 1e-4
    measured = 20 * np.log10(np.abs(np.fft.rfft(_ir3109_run(impulse, g, k))) / 1e-4 + 1e-300)
    f = np.fft.rfftfreq(n, 1 / FILTER_SR)
    s = 1j * np.tan(np.pi * f / FILTER_SR) / g
    expected = 20 * np.log10(np.abs((1 + k) / ((1 + s) ** 4 + k)) + 1e-300)
    band = (f > 10.0) & (f <= 0.4 * FILTER_SR / 2) & (expected > -40.0)
    error = np.abs(measured - expected)[band].max()
    print(f"\n  ir3109 {cutoff:.0f} Hz, resonance {res}: max error {error:.2e} dB")
    assert error < 0.02  # measured: at most 1.2e-3 dB


def _gain_db(y: np.ndarray, x: np.ndarray, hz: float) -> float:
    """The gain at ``hz`` (one DFT bin, Hann window), ``y`` against ``x``."""
    t = np.arange(len(x)) / FILTER_SR
    w = np.hanning(len(x)) * np.exp(-2j * np.pi * hz * t)
    return float(20 * np.log10(abs(np.sum(y * w)) / abs(np.sum(x * w))))


@pytest.mark.parametrize("level", [0.01, 0.5, 50.0])
def test_ir3109_passband_stays_at_unity_at_every_resonance(level):
    # The BA662 adds k (x - y) to x: DC gain (1 + k) / (1 + k) = 1, no bass drop
    # (juno-60-numbers.md, section 2). 100 Hz under a 2 kHz cutoff; at 0.9 the filter
    # also sings at 2 kHz, which the single bin leaves out. At 50 the stages saturate
    # (distortion about 6e-4 of the power): the passband still holds within 0.06 dB.
    n = FILTER_SR // 2
    x = level * np.sin(2 * np.pi * 100.0 * np.arange(2 * n) / FILTER_SR)
    g = flt.prewarp(2000.0, FILTER_SR)
    gains = {}
    distortion = {}
    for res in (0.0, 0.5, 0.9):
        y = _ir3109_run(x, g, flt.IR3109_K_MAX * res)[n:]
        gains[res] = _gain_db(y, x[n:], 100.0)
        power = np.abs(np.fft.rfft(y * np.hanning(n))) ** 2
        i = int(round(100.0 * n / FILTER_SR))
        distortion[res] = 1.0 - power[i - 3 : i + 4].sum() / power.sum()
    print(
        f"\n  ir3109 passband at 100 Hz, input {level}: "
        + ", ".join(f"res {r} {db:+.3f} dB" for r, db in gains.items())
    )
    for db in gains.values():
        assert abs(db) < 0.1  # measured: at most 0.058 dB
    if level == 50.0:
        assert min(distortion[r] for r in (0.0, 0.5)) > 5e-5  # the stages do saturate


def _sings(res: float) -> float:
    """The peak of ir3109 at 1 kHz after 1.5 s, from a 1e-4 noise burst."""
    rng = np.random.default_rng(0)
    x = np.zeros(2 * FILTER_SR)
    x[:100] = 1e-4 * rng.standard_normal(100)
    y = _ir3109_run(x, flt.prewarp(1000.0, FILTER_SR), flt.IR3109_K_MAX * res)
    return float(np.abs(y[-FILTER_SR // 2 :]).max())


def test_ir3109_self_oscillation_starts_near_089():
    # Four equal poles sing at k = 4: resonance 4 / 4.5 = 0.889 (SoundForce: about 90%).
    steps = np.round(np.arange(0.85, 0.95, 0.005), 3)
    threshold = next((float(r) for r in steps if _sings(r) > 1e-3), None)
    assert threshold is not None, "no self-oscillation below resonance 0.95"
    print(f"\n  ir3109 self-oscillation threshold: resonance {threshold}")
    assert 0.875 <= threshold <= 0.905


def _singing(filter_type: str) -> np.ndarray:
    _reset(collect=True)
    s = kiln.Synth()
    s.osc1_level = s.osc2_level = 0.0  # only the voice's hiss
    s.filter_type, s.cutoff, s.resonance, s.attack = filter_type, 1000.0, 1.0, 0.0
    s.note_on(220.0)
    render(1.0)  # the oscillation builds up from the hiss
    x = render(1.0)[:, 0].astype(np.float64)
    s.note_off()
    del s
    _reset(collect=True)
    return x


def _peak_hz(x: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.fft.rfftfreq(len(x), 1 / SR)[np.argmax(spectrum)])


def test_ir3109_sings_a_bounded_sine_at_the_cutoff_in_the_voice():
    sings = _singing("ir3109")
    lp24 = _singing("lp24")
    peak_db = 20 * np.log10(np.abs(sings).max())
    lp24_db = 20 * np.log10(np.abs(lp24).max())
    power = np.abs(np.fft.rfft(sings * np.hanning(len(sings)))) ** 2
    i = int(round(_peak_hz(sings) * len(sings) / SR))
    purity = power[i - 3 : i + 4].sum() / power.sum()
    print(
        f"\n  ir3109 at resonance 1: {_peak_hz(sings):.1f} Hz, peak {peak_db:.1f} dBFS"
        f" (lp24 {lp24_db:.1f}), fundamental {100 * purity:.2f}% of the power"
    )
    # The stages' compression flattens the sine a little (-3% at IR3109_LEVEL 4).
    assert _peak_hz(sings) == pytest.approx(1000.0, rel=0.05)
    assert abs(peak_db - lp24_db) < 3.0
    assert purity > 0.95


@pytest.mark.parametrize("sr", [22050.0, 48000.0, 192000.0])
def test_ir3109_stays_finite_and_bounded_at_the_extremes(sr):
    # White noise from -120 dB to +60 dB, cutoff from 5 Hz to past Nyquist (clamped at
    # 0.49 of the filter's rate), resonance 0 and 1, at 4x each stream rate.
    rng = np.random.default_rng(1)
    fs = 4 * sr
    for cutoff in (5.0, 1000.0, 1e6):
        g = flt.prewarp(cutoff, fs)
        for res in (0.0, 1.0):
            for level in (1e-6, 1.0, 1000.0):
                x = level * rng.standard_normal(1 << 15)
                y = _ir3109_run(x, g, flt.IR3109_K_MAX * res)
                assert np.isfinite(y).all(), (cutoff, res, level)
                # measured: at most 1.35 times the input peak (white noise near Nyquist),
                # plus a self-oscillation under 0.84
                assert np.abs(y).max() <= 1.2 * np.abs(x).max() + 1.0, (cutoff, res, level)


def test_ir3109_costs_its_budget_weight():
    from kiln.sound import _kernel, _shared

    s = kiln.Synth()
    p = _shared.PARAM_OFF + s._slot * _shared.PARAM_W
    s.filter_type = "ir3109"
    assert _kernel._analog_weight(_shared.block, p) == pytest.approx(1.0 + _kernel.W_IR3109)


def test_juno_models_pin_the_ir3109():
    from kiln.gui import synth_layouts

    assert synth_layouts.JUNO["pins"]["filter_type"] == "ir3109"
