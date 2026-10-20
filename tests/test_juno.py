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
from kiln.sound.dsp import env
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


# --- The DCO (osc1_model="dco") ----------------------------------------------------------


def _dco_note(freq: float, seconds: float = 1.0, **controls) -> np.ndarray:
    """One note through an open filter, from sample 0 (the same start phase every time)."""
    _reset(collect=True)
    s = kiln.Synth()
    s.osc2_level, s.drive, s.attack, s.drift = 0.0, 0.0, 0.0, 0.0
    s.filter_type, s.cutoff = "lp", 20000.0
    for name, value in controls.items():
        setattr(s, name, value)
    s.note_on(freq)
    x = render(seconds)[SR // 10 :, 0].astype(np.float64)
    s.note_off()
    del s
    _reset(collect=True)
    return x


def _harmonics_db(x: np.ndarray, f0: float, k: np.ndarray) -> np.ndarray:
    """Each harmonic's level in dB relative to the fundamental (Blackman-Harris, peak bin)."""
    w = np.blackman(len(x))
    spectrum = np.abs(np.fft.rfft(x * w))
    bins = np.round(k * f0 * len(x) / SR).astype(int)
    peaks = np.array([spectrum[b - 2 : b + 3].max() for b in bins])
    return 20 * np.log10(peaks / peaks[0])


def test_dco_saw_and_pulse_match_their_fourier_series():
    # The falling ramp: harmonics 1/k; the pulse at width w: |sin(pi k w)| / k. 110 Hz,
    # harmonics up to 4 kHz (the open SVF and the decimators are flat there within 0.1 dB).
    f0 = 110.0
    k = np.arange(1, 37)
    saw = _harmonics_db(_dco_note(f0, osc1_wave="saw", osc1_model="dco"), f0, k)
    err_saw = np.abs(saw - 20 * np.log10(1.0 / k)).max()
    width = 0.7
    pulse = _dco_note(f0, osc1_wave="pulse", pulse_width=width, osc1_model="dco")
    kp = k[np.abs(np.sin(np.pi * k * width)) > 0.3]  # away from the nulls
    expected = np.abs(np.sin(np.pi * kp * width)) / kp
    err_pulse = np.abs(_harmonics_db(pulse, f0, kp) - 20 * np.log10(expected / expected[0])).max()
    print(f"\n  dco worst harmonic error: saw {err_saw:.3f} dB, pulse 0.7 {err_pulse:.3f} dB")
    assert err_saw < 0.5
    assert err_pulse < 0.5


def test_dco_ramp_falls_and_does_not_drift():
    # The same note as the VCO without drift, upside down (to the voice's -80 dB hiss).
    vco = _dco_note(220.0, 0.5, osc1_wave="saw+pulse")
    dco = _dco_note(220.0, 0.5, osc1_wave="saw+pulse", osc1_model="dco")
    corr = float(np.dot(vco, dco) / np.sqrt(np.dot(vco, vco) * np.dot(dco, dco)))
    print(f"\n  dco against the vco: correlation {corr:.6f}")
    assert corr < -0.999
    drifty = _dco_note(220.0, 0.5, osc1_wave="saw", osc1_model="dco", drift=50.0)
    plain = _dco_note(220.0, 0.5, osc1_wave="saw", osc1_model="dco")
    assert np.abs(drifty - plain).max() < 1e-3  # drift has no effect on the DCO


def test_dco_pulse_width_runs_from_square_to_095():
    # Estimates: the Juno-60's range is not published (juno-60-numbers.md section 1).
    narrow = _dco_note(110.0, 0.5, osc1_wave="pulse", osc1_model="dco", pulse_width=0.1)
    square = _dco_note(110.0, 0.5, osc1_wave="pulse", osc1_model="dco", pulse_width=0.5)
    assert np.abs(narrow - square).max() < 1e-3  # 0.1 clamps to the square
    k = np.array([1, 2])
    h2 = _harmonics_db(square, 110.0, k)[1]
    print(f"\n  dco pulse 0.1 -> square: 2nd harmonic {h2:.1f} dB")
    assert h2 < -40.0


def test_dco_aliases_below_minus_80_db_at_c7():
    f0 = 2093.0
    x = _dco_note(f0, osc1_wave="saw", osc1_model="dco")
    w = np.blackman(len(x))
    power = np.abs(np.fft.rfft(x * w)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    near = np.abs(freqs / f0 - np.round(freqs / f0)) * f0 < 15.0
    # The strongest alias against the fundamental, per bin: the voice's -80 dB hiss,
    # summed over the band, would sit above -80 dB on its own, but spreads thin.
    fundamental = power[np.abs(freqs - f0) < 15.0].max()
    alias = power[~near & (freqs > 50) & (freqs < 20000)].max()
    floor = 10 * np.log10(alias / fundamental)
    print(f"\n  dco saw at C7: alias floor {floor:.1f} dB")
    assert floor <= -80.0


def test_dco_sub_toggles_on_the_ramp_resets():
    # osc1 alone, then the sub alone, from the same start phase: every sub edge falls
    # within a sample of a reset (the falling ramp's upward jump).
    f0 = 196.0
    ramp = _dco_note(f0, 0.5, osc1_wave="saw", osc1_model="dco")
    sub = _dco_note(f0, 0.5, osc1_level=0.0, sub_level=1.0, osc1_model="dco")
    steep = np.flatnonzero(np.diff(ramp) > 0.2 * np.ptp(ramp))
    resets = steep[np.r_[True, np.diff(steep) > 2]]
    steep = np.flatnonzero(np.abs(np.diff(sub)) > 0.2 * np.ptp(sub))
    edges = steep[np.r_[True, np.diff(steep) > 2]]  # an edge's first steep sample
    distance = np.abs(edges[:, None] - resets[None, :]).min(axis=1)
    rate = len(edges) / (len(sub) / SR) / 2  # two edges a cycle
    print(f"\n  dco sub: {rate:.1f} Hz, {len(edges)} edges, worst {distance.max()} samples off")
    assert rate == pytest.approx(f0 / 2, rel=0.01)
    assert distance.max() <= 2


def test_dco_sub_level_is_25_db_over_the_saw():
    # Quiet (volume 0.2), so the VCA's soft knee stays out of it.
    saw = _dco_note(110.0, 0.5, osc1_wave="saw", osc1_model="dco", volume=0.2)
    sub = _dco_note(110.0, 0.5, osc1_level=0.0, sub_level=1.0, osc1_model="dco", volume=0.2)
    vco_sub = _dco_note(110.0, 0.5, osc1_level=0.0, sub_level=1.0, volume=0.2)
    ratio = 20 * np.log10(np.abs(sub).max() / np.abs(vco_sub).max())
    print(f"\n  dco sub: {ratio:+.2f} dB over the vco's; saw peak {np.abs(saw).max():.3f}")
    # +2.5 dB (DCO_SUB 1.33, an estimate) into the drive's tanh at gain 0.5: +2.0 dB out.
    expected = 20 * np.log10(np.tanh(0.5 * 1.33) / np.tanh(0.5))
    assert ratio == pytest.approx(expected, abs=0.05)


def test_juno_models_pin_the_dco():
    from kiln.gui import synth_layouts

    assert synth_layouts.JUNO["pins"]["osc1_model"] == "dco"


# --- The envelope (env_model="juno") -----------------------------------------------------

# The pack's times at fader 0, 5 and 10 (juno-60-numbers.md section 4): Roland's ranges,
# and the exponential law's midpoint between them.
JUNO_ATTACK_S = (0.001, 0.0548, 3.0)
JUNO_DR_S = (0.002, 0.155, 12.0)


@njit(cache=True)
def _env_run(n, a_c, d_c, sus, r_c, ar, dr, rr, gate_n):
    """The ADSR's levels, gate on for ``gate_n`` samples, then off."""
    st = np.zeros(3)
    y = np.empty(n)
    env.adsr_gate(st, 0, True)
    for i in range(n):
        if i == gate_n:
            env.adsr_gate(st, 0, False, rr)
        y[i] = env.adsr(st, 0, a_c, d_c, sus, r_c, ar, dr)
    return y


def _juno_env(attack, decay, sustain, release, gate_s):
    ar, dr = env.JUNO_ATTACK_RATIO, env.JUNO_DR_RATIO
    gate_n = int(gate_s * SR)
    n = gate_n + int(release * SR) + SR // 10
    coefs = (env.rc_coef(attack, SR, ar), env.rc_coef(decay, SR, dr))
    return _env_run(n, *coefs, sustain, env.rc_coef(release, SR, dr), ar, dr, dr, gate_n)


@pytest.mark.parametrize("i", [0, 1, 2])
def test_juno_envelope_times_match_the_pack(i):
    # Measured: the samples to the peak, from the peak to the sustain, and to silence.
    a, d = JUNO_ATTACK_S[i], JUNO_DR_S[i]
    y = _juno_env(a, d, 0.5, d, a + d + 0.05)
    peak = int(np.argmax(y >= 1.0))
    to_sus = int(np.argmax(y[peak:] <= 0.5))
    gate_n = int((a + d + 0.05) * SR)
    to_zero = int(np.argmax(y[gate_n:] <= 0.0))
    assert (peak + 1) / SR == pytest.approx(a, rel=0.1, abs=1.5 / SR)
    assert to_sus / SR == pytest.approx(d, rel=0.1, abs=1.5 / SR)
    assert (to_zero + 1) / SR == pytest.approx(d, rel=0.1, abs=1.5 / SR)


def test_juno_envelope_segments_are_rc_curves():
    # The attack: 4/3 (1 - e^(-t/tau)), 2/3 up at half its time; the decay and release:
    # e^(-t/tau) toward their ends, 3 tau long (within 1e-6 of the analytic curves).
    a, d, sus = 0.1, 0.3, 0.25
    y = _juno_env(a, d, sus, d, 1.0)
    t = np.arange(int(a * SR) - 1) / SR
    tau_a = a / np.log(4.0)
    np.testing.assert_allclose(y[: len(t)], 4 / 3 * (1 - np.exp(-(t + 1 / SR) / tau_a)), atol=1e-6)
    assert y[int(a * SR / 2) - 1] == pytest.approx(2 / 3, abs=1e-3)
    peak = int(np.argmax(y >= 1.0))
    tau_d = d / 3.0
    k = np.arange(1, int(d * SR) - 1)
    target = sus - env.JUNO_DR_RATIO * (1 - sus)
    np.testing.assert_allclose(
        y[peak + k], target + (1 - target) * np.exp(-k / SR / tau_d), atol=1e-6
    )
    gate_n = SR
    rel = y[gate_n : gate_n + int(d * SR) - 1]
    start = y[gate_n - 1]
    stop = -env.JUNO_DR_RATIO * start
    k = np.arange(1, len(rel) + 1)
    np.testing.assert_allclose(rel, stop + (start - stop) * np.exp(-k / SR / tau_d), atol=1e-6)


def test_juno_env_model_shapes_the_voice():
    # In the voice, half way through a 200 ms decay to 0: "juno" (3 tau) is still at
    # about 0.18 of the peak, the default "analog" curve (9.2 tau) about 0.01.
    def level_at_half(model):
        _reset(collect=True)
        s = kiln.Synth()
        s.osc1_wave, s.osc2_level, s.drift = "triangle", 0.0, 0.0
        s.filter_type, s.cutoff, s.env_model = "lp", 20000.0, model
        s.attack, s.decay, s.sustain = 0.0, 0.2, 0.0
        s.note_on(1000.0)
        x = np.abs(render(0.3)[:, 0].astype(np.float64))
        s.note_off()
        del s
        _reset(collect=True)
        i = int(np.argmax(x > 1e-4))  # the note's start
        return x[i + SR // 10 - 48 : i + SR // 10 + 48].max() / x[i : i + 96].max()

    assert 0.15 < level_at_half("juno") < 0.25
    assert level_at_half("analog") < 0.03


def test_juno_models_pin_the_juno_envelope():
    from kiln.gui import synth_layouts

    assert synth_layouts.JUNO["pins"]["env_model"] == "juno"


# --- The HPF positions --------------------------------------------------------------------


def test_juno_hpf_positions_are_the_juno_60s():
    # juno-60-numbers.md section 3: off, then 225, 339 and 720 Hz, the same on the juno
    # layout and the sfc60 faceplate; a one-pole high-pass at each, -3 dB at the corner.
    from kiln.gui import faceplate_layouts, synth_layouts

    hpf = tuple(hz for _label, hz in synth_layouts.JUNO_HPF)
    assert hpf == (0.0, 225.0, 339.0, 720.0) == faceplate_layouts.HPF
    sfc_hpf = next(c for c in faceplate_layouts.SFC60["controls"] if c["id"] == "highpass")
    assert sfc_hpf["values"] == hpf
    juno = next(c for c in synth_layouts.controls("juno") if c["name"] == "highpass")
    assert juno["values"] == hpf and juno["options"] == ("0", "1", "2", "3")
    for corner in hpf[1:]:
        g = flt.prewarp(corner, FILTER_SR)
        st = np.zeros(1)
        n = FILTER_SR // 10
        x = np.sin(2 * np.pi * corner * np.arange(n) / FILTER_SR)
        y = np.array([flt.highpass(st, 0, v, g) for v in x])
        assert 20 * np.log10(np.abs(y[n // 2 :]).max()) == pytest.approx(-3.01, abs=0.05)
