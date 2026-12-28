"""Effects, stereo buses and the master limiter, measured offline.

Two levels: the compiled effects and limiter (``kiln.sound.fxc``, called as the kernel calls them
on a small array, fed impulses, sines and noise), and the whole kernel through
``offline.render`` (instruments, ``fx`` lists, ``kiln.master``). Run with ``-s`` to
see the measured values.
"""

import ctypes
import gc
import inspect
import platform
import sys
from pathlib import Path

import numpy as np
import pytest
from numba import njit

import kiln
from kiln.sound import _fntable, _shared
from kiln.sound.dsp import fx
from kiln.sound.offline import render

SR = 48000
EFFECTS = (
    kiln.Delay,
    kiln.Reverb,
    kiln.Chorus,
    kiln.Flanger,
    kiln.Phaser,
    kiln.Drive,
    kiln.Bitcrush,
)
CEILING = 10.0 ** (-1.0 / 20.0)  # the default ceiling, -1 dBFS


# --- helpers --------------------------------------------------------------------------


def params_of(cls, **values) -> dict[int, float]:
    """The param record of ``cls`` with its constructor's defaults and ``values``, by index."""
    out = {}
    for name, parameter in inspect.signature(cls.__init__).parameters.items():
        if name == "self":
            continue
        descriptor = getattr(cls, name)
        value = values.get(name, parameter.default)
        if isinstance(value, str):  # a choice (Chorus.mode): its index
            value = descriptor.choices.index(value)
        value = float(value)
        out[descriptor.index] = min(max(value, descriptor.low), descriptor.high)
    return out


def c_pointer(st: np.ndarray):
    return st.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def run_effect(cls, left, right=None, sr=48000.0, chunk=256, **values) -> np.ndarray:
    """Runs effect ``cls`` on a stereo signal through the compiled function the kernel
    calls (``kiln.sound.fxc``, by its type); returns (n, 2)."""
    right = left if right is None else right
    memory = _shared.FX_MEMORY[cls._TYPE]
    p, s = 0, _shared.FXP_W
    mem = s + _shared.FXS_W
    bl = mem + memory
    br = bl + chunk
    st = np.zeros(br + chunk)
    st[p + _shared.FXP_TYPE] = cls._TYPE
    st[p + _shared.FXP_GEN] = 1.0
    st[p + _shared.FXP_MEM] = mem
    st[p + _shared.FXP_MEM_LEN] = memory
    st[p + _shared.FXP_PRESENCE] = 1.0
    function = _fntable.function(cls._TYPE).ctypes
    for index, value in params_of(cls, **values).items():
        st[p + _shared.FXP_PARAM + index] = value
    out = np.zeros((len(left), 2))
    for a in range(0, len(left), chunk):
        k = min(chunk, len(left) - a)
        st[bl : bl + k] = left[a : a + k]
        st[br : br + k] = right[a : a + k]
        function(c_pointer(st), len(st), p, s, bl, br, k, sr)
        out[a : a + k, 0] = st[bl : bl + k]
        out[a : a + k, 1] = st[br : br + k]
    return out


def run_limiter(left, right=None, chunk=256, ceiling=-1.0, release=0.1, lookahead=0.002, gain=0.0):
    """Runs the master limiter on a stereo signal; returns (output (n, 2), lowest gain)."""
    right = left if right is None else right
    s = 0
    mem = _shared.LIM_W
    bl = mem + 5 * _shared.LIM_LEN
    br = bl + chunk
    st = np.zeros(br + chunk)
    st[s + _shared.LIM_CEILING] = ceiling
    st[s + _shared.LIM_RELEASE] = release
    st[s + _shared.LIM_LOOKAHEAD] = lookahead
    st[s + _shared.LIM_PRE] = 0.0 if callable(gain) else gain
    out = np.zeros((len(left), 2))
    lowest = 1.0
    limit = _fntable.function(_shared.FN_LIMITER).ctypes
    for a in range(0, len(left), chunk):
        k = min(chunk, len(left) - a)
        if callable(gain):  # a function of the chunk's first sample
            st[s + _shared.LIM_PRE] = gain(a)
        st[bl : bl + k] = left[a : a + k]
        st[br : br + k] = right[a : a + k]
        limit(c_pointer(st), len(st), s, mem, bl, br, k, float(SR))
        lowest = min(lowest, st[s + _shared.LIM_REDUCTION])
        out[a : a + k, 0] = st[bl : bl + k]
        out[a : a + k, 1] = st[br : br + k]
    return out, lowest


def analytic(x: np.ndarray) -> np.ndarray:
    spectrum = np.fft.fft(x)
    n = len(x)
    h = np.zeros(n)
    h[0] = 1.0
    h[1 : n // 2] = 2.0
    h[n // 2] = 1.0
    return np.fft.ifft(spectrum * h)


def delay_track(x: np.ndarray, y: np.ndarray, f0: float) -> np.ndarray:
    """The delay of ``y`` behind the sine ``x`` at each sample, seconds (phase demodulation)."""
    phase = np.unwrap(np.angle(analytic(y))) - np.unwrap(np.angle(analytic(x)))
    return np.mod(-phase / (2.0 * np.pi * f0), 1.0 / f0)  # delays shorter than one period


def sweep_rate(d: np.ndarray) -> float:
    """The frequency of a periodic sweep, from its interpolated upward mid-crossings."""
    d = d[SR:-SR]  # away from the analytic signal's edges
    c = d - 0.5 * (d.max() + d.min())
    i = np.flatnonzero((c[:-1] < 0) & (c[1:] >= 0))
    crossings = i + (-c[i]) / (c[i + 1] - c[i])
    return (len(crossings) - 1) / ((crossings[-1] - crossings[0]) / SR)


def reset_limiter() -> None:
    """Restarts the master limiter (as a new lookahead does): no gain reduction left over."""
    _shared.block[_shared.LIM_OFF + _shared.LIM_N] = 0.0


@pytest.fixture
def master():
    """``kiln.master`` with no effects and a fresh default limiter, restored afterwards."""
    limiter = kiln.master.limiter
    reset_limiter()
    yield kiln.master
    kiln.master.fx = []
    limiter.ceiling, limiter.release, limiter.lookahead = -1.0, 0.1, 0.002
    kiln.master.gain = 0.0
    reset_limiter()


def latency() -> int:
    return round(kiln.master.limiter.lookahead * SR)


# --- Delay ----------------------------------------------------------------------------


def test_delay_echoes_at_time_and_decay_by_feedback():
    impulse = np.zeros(SR)
    impulse[0] = 1.0
    for time in (0.1, 0.123456):
        out = run_effect(kiln.Delay, impulse, time=time, feedback=0.5, tone=1.0, mix=1.0)[:, 0]
        expected = [k * time * SR for k in range(1, 6)]
        found = []
        for e in expected:
            lo = int(e) - 20
            window = np.abs(out[lo : lo + 40])
            found.append(lo + int(np.argmax(window)))
        # DelayL spreads a fractional echo over a few samples, keeping its sum: compare sums.
        peaks = np.array([out[lo - 8 : lo + 9].sum() for lo in found])
        ratios = peaks[1:] / peaks[:-1]
        print(f"\ndelay {time}s: echoes at {found} (expected {np.round(expected, 2).tolist()})")
        print(f"  echo-to-echo ratios {np.round(ratios, 5).tolist()} (feedback 0.5)")
        assert all(abs(f - e) <= 1.0 for f, e in zip(found, expected, strict=True))
        assert np.all(np.abs(ratios / 0.5 - 1.0) <= 0.01)


def test_ping_pong_alternates_channels():
    impulse = np.zeros(SR)
    impulse[0] = 1.0
    out = run_effect(kiln.Delay, impulse, time=0.1, feedback=0.5, tone=1.0, mix=1.0, ping_pong=True)
    levels = []
    for k in range(1, 6):
        window = np.abs(out[k * 4800 - 20 : k * 4800 + 20])
        levels.append(window.max(axis=0))
    print("\nping-pong echo peaks (left, right):", [np.round(v, 4).tolist() for v in levels])
    for k, (left, right) in enumerate(levels, start=1):
        loud, quiet = (left, right) if k % 2 else (right, left)
        assert loud >= 0.5 ** (k - 1) * 0.99 and quiet == 0.0


def test_the_tone_darkens_each_repeat():
    noise = np.random.default_rng(1).standard_normal(SR // 10) * 0.1
    signal = np.concatenate([noise, np.zeros(SR)])
    out = run_effect(kiln.Delay, signal, time=0.2, feedback=0.7, tone=0.2, mix=1.0)[:, 0]

    def brightness(segment):
        spectrum = np.abs(np.fft.rfft(segment)) ** 2
        return (spectrum * np.arange(len(spectrum))).sum() / spectrum.sum()

    echoes = [brightness(out[k * 9600 : k * 9600 + 4800]) for k in range(1, 4)]
    assert echoes[0] > echoes[1] > echoes[2]


# --- Reverb ---------------------------------------------------------------------------


def reverb_ir(seconds, **values) -> np.ndarray:
    impulse = np.zeros(int(seconds * SR))
    impulse[0] = 1.0
    return run_effect(kiln.Reverb, impulse, mix=1.0, **values)


def rt60(ir: np.ndarray) -> float:
    """RT60 from the Schroeder decay curve, fitted from -5 to -35 dB."""
    energy = (ir**2).sum(axis=1)
    edc = np.cumsum(energy[::-1])[::-1]
    edc = 10.0 * np.log10(edc / edc[0] + 1e-30)
    a, b = int(np.argmax(edc < -5.0)), int(np.argmax(edc < -35.0))
    slope = np.polyfit(np.arange(a, b) / SR, edc[a:b], 1)[0]
    return -60.0 / slope


@pytest.mark.slow
def test_the_reverb_tail_lasts_its_decay():
    print()
    for decay, size in ((1.0, 0.7), (2.0, 0.7), (4.0, 0.3), (2.0, 0.0), (2.0, 1.0)):
        measured = rt60(reverb_ir(max(3.0 * decay, 2.0), decay=decay, size=size, damping=0.0))
        print(f"reverb decay {decay} s, size {size}: RT60 {measured:.3f} s")
        assert abs(measured / decay - 1.0) <= 0.15


def test_the_reverb_is_not_metallic():
    ir = reverb_ir(1.5, decay=2.0, size=0.7, damping=0.0)
    n = 2048
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    window = np.hanning(n)
    for channel in (0, 1):
        tail = ir[int(0.05 * SR) :, channel]
        segments = [tail[i : i + n] * window for i in range(0, len(tail) - n, n // 2)]
        power = np.mean([np.abs(np.fft.rfft(s)) ** 2 for s in segments], axis=0)
        db = 10.0 * np.log10(power + 1e-30)
        worst = 0.0
        for i in np.flatnonzero((freqs >= 100.0) & (freqs <= 15000.0)):
            lo = np.searchsorted(freqs, freqs[i] / 2 ** (1 / 6))
            hi = np.searchsorted(freqs, freqs[i] * 2 ** (1 / 6))
            worst = max(worst, db[i] - np.median(db[lo : hi + 1]))
        print(f"\nreverb channel {channel}: highest peak {worst:.2f} dB over its 1/3-octave median")
        assert worst < 6.0


def test_reverb_damping_shortens_the_highs():
    bright = reverb_ir(1.0, decay=2.0, damping=0.0)[SR // 2 :, 0]
    dark = reverb_ir(1.0, decay=2.0, damping=0.8)[SR // 2 :, 0]

    def high_share(x):
        p = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1.0 / SR)
        return p[f > 4000].sum() / p.sum()

    assert high_share(dark) < 0.5 * high_share(bright)


# --- Chorus and Flanger ---------------------------------------------------------------


@pytest.mark.parametrize(
    "cls, rate, low_ms, high_ms",
    [
        (kiln.Chorus, 0.513, 1.66, 5.35),  # the Juno-60's mode I
        (kiln.Chorus, 0.863, 1.66, 5.35),  # mode II
        (kiln.Flanger, 0.2, 0.3, 3.1),
        (kiln.Flanger, 1.7, 0.3, 3.1),
    ],
)
def test_chorus_and_flanger_sweep_at_their_rate(cls, rate, low_ms, high_ms):
    seconds = int(12 / rate) + 2
    t = np.arange(seconds * SR) / SR
    f0 = 150.0  # one period (6.7 ms) is longer than the longest delay: no phase ambiguity
    x = np.sin(2.0 * np.pi * f0 * t)
    values = {"feedback": 0.0} if cls is kiln.Flanger else {}
    out = run_effect(cls, x, rate=rate, mix=1.0, **values)
    left = delay_track(x, out[:, 0], f0)
    right = delay_track(x, out[:, 1], f0)
    measured = sweep_rate(left)
    lo, hi = left[SR:-SR].min() * 1e3, left[SR:-SR].max() * 1e3
    print(
        f"\n{cls.__name__} rate {rate} Hz: sweeps at {measured:.5f} Hz (right "
        f"{sweep_rate(right):.5f}), delay {lo:.3f} to {hi:.3f} ms"
    )
    assert abs(measured / rate - 1.0) <= 0.01
    assert abs(sweep_rate(right) / rate - 1.0) <= 0.01
    # The filters around the line add a little delay (the chorus's BBD low-passes).
    assert abs(lo - low_ms) < 0.1 and abs(hi - high_ms) < 0.1
    if cls is kiln.Chorus:  # the Juno's taps swing in opposite directions
        assert np.corrcoef(left[SR:-SR], right[SR:-SR])[0, 1] < -0.99


# --- Phaser ---------------------------------------------------------------------------


def analytic_notches(f_break: float) -> list[float]:
    """Where dry plus four all-passes (feedback 0, mix 0.5) cancel, Hz."""
    a = fx.phaser_coefficient(f_break, float(SR))
    f = np.geomspace(20.0, 20000.0, 4000)
    z = np.exp(-2j * np.pi * f / SR)
    h = np.abs(0.5 * (1.0 + ((a + z) / (1.0 + a * z)) ** 4))
    minima = np.flatnonzero((h[1:-1] < h[:-2]) & (h[1:-1] < h[2:]) & (h[1:-1] < 0.05)) + 1
    return f[minima].tolist()


def test_phaser_notches_move_with_the_lfo():
    rate, depth = 0.25, 0.7
    x = np.random.default_rng(3).standard_normal(8 * SR) * 0.1
    out = run_effect(kiln.Phaser, x, rate=rate, depth=depth, feedback=0.0, mix=0.5)[:, 0]
    n = 4096
    window = np.hanning(n)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    band = (f > 50.0) & (f < 15000.0)
    measured, expected = [], []
    for start in range(SR, 7 * SR, n):
        xs = np.fft.rfft(x[start : start + n] * window)
        ys = np.fft.rfft(out[start : start + n] * window)
        h = np.abs(ys) / (np.abs(xs) + 1e-12)
        h = np.convolve(h, np.ones(5) / 5, mode="same")
        notch = f[band][np.argmin(h[band])]
        phase = rate * (start + n / 2) / SR
        notches = analytic_notches(fx.phaser_break(phase, depth, float(SR)))
        nearest = min(notches, key=lambda v: abs(np.log2(v / notch)))
        measured.append(notch)
        expected.append(nearest)
    error = np.abs(np.log2(np.array(measured) / np.array(expected)))
    span = np.log2(max(measured) / min(measured))
    print(
        f"\nphaser: notch from {min(measured):.0f} to {max(measured):.0f} Hz ({span:.2f} octaves)"
        f", worst distance from the analytic notch {error.max():.3f} octave"
    )
    assert error.max() < 1 / 6
    assert span > 2.0


# --- Drive ----------------------------------------------------------------------------


@pytest.mark.parametrize("f0, sr", [(1000.0, 44100), (997.0, 48000)])
def test_drive_adds_odd_harmonics_without_aliases(f0, sr):
    t = np.arange(2 * sr) / sr
    x = 0.5 * np.sin(2.0 * np.pi * f0 * t)
    out = run_effect(kiln.Drive, x, sr=float(sr), drive=1.0, mix=1.0)[sr:, 0]
    spectrum = np.abs(np.fft.rfft(out * np.blackman(sr)))
    fundamental = spectrum[int(round(f0))]
    harmonic = np.zeros(len(spectrum), dtype=bool)
    harmonic[:10] = True
    for h in range(1, int(sr / 2 / f0) + 1):
        b = int(round(h * f0))
        harmonic[max(0, b - 4) : b + 5] = True
    alias = 20.0 * np.log10(spectrum[~harmonic].max() / fundamental)

    def level(h):
        return 20.0 * np.log10(spectrum[int(round(h * f0))] / fundamental + 1e-30)

    print(
        f"\ndrive 1 on {f0} Hz at {sr} Hz: worst alias {alias:.1f} dB; 3rd {level(3):.1f}, "
        f"5th {level(5):.1f}, 2nd {level(2):.1f} dB"
    )
    assert alias < -60.0
    assert level(3) > -20.0 and level(5) > -30.0  # odd harmonics
    assert level(2) < -100.0 and level(4) < -100.0  # and no even ones


# --- Bitcrush -------------------------------------------------------------------------


def test_bitcrush_at_4_bits_has_16_levels():
    t = np.arange(SR) / SR
    out = run_effect(kiln.Bitcrush, np.sin(2.0 * np.pi * 3.0 * t), bits=4, rate=48000, mix=1.0)
    levels = np.unique(out[SR // 20 :, 0])  # after the 20 ms fade-in
    print(f"\nbitcrush 4 bits: {len(levels)} levels, {levels.min()} to {levels.max()}")
    assert len(levels) == 16


def test_bitcrush_holds_at_its_rate():
    noise = np.random.default_rng(2).uniform(-1, 1, SR)
    out = run_effect(kiln.Bitcrush, noise, bits=16, rate=12000, mix=1.0)[SR // 20 :, 0]
    changes = np.count_nonzero(np.diff(out))  # after the 20 ms fade-in: 0.95 s
    assert abs(changes - 0.95 * 12000) <= 2


# --- every effect ---------------------------------------------------------------------


@pytest.mark.parametrize("cls", EFFECTS, ids=lambda c: c.__name__)
def test_every_effect_at_mix_0_is_bit_identical_to_dry(cls):
    rng = np.random.default_rng(4)
    left, right = rng.standard_normal(SR // 4) * 0.3, rng.standard_normal(SR // 4) * 0.3
    out = run_effect(cls, left, right, mix=0.0)
    assert np.array_equal(out[:, 0], left) and np.array_equal(out[:, 1], right)


@pytest.mark.parametrize("cls", EFFECTS, ids=lambda c: c.__name__)
def test_every_effect_stays_finite_on_loud_noise_at_its_extremes(cls):
    rng = np.random.default_rng(5)
    noise = rng.standard_normal(SR) * 4.0
    extremes = {}
    for name in inspect.signature(cls.__init__).parameters:
        if name not in ("self", "mix", "ping_pong"):
            extremes[name] = getattr(cls, name).high
    out = run_effect(cls, noise, mix=1.0, **extremes)
    assert np.all(np.isfinite(out)) and np.abs(out).max() < 1e3


def test_mix_0_through_the_kernel_is_bit_identical_to_no_effects(master):
    synth = kiln.Synth()
    synth.pan = -0.3
    chain = [cls(mix=0.0) for cls in EFFECTS]
    on_master = [kiln.Reverb(mix=0.0), kiln.Delay(mix=0.0)]
    synth.note_on(220)
    synth.note_on(330)
    render(0.05)
    saved = _shared.block.copy()
    dry = render(0.5)
    _shared.block[:] = saved
    synth.fx = chain
    master.fx = on_master
    wet = render(0.5)
    synth.note_off()
    assert np.array_equal(dry, wet)


# --- the kernel: stereo, chains and the effect pool -----------------------------------


def test_pan_is_equal_power_with_unity_in_the_centre(master):
    synth = kiln.Synth()
    synth.note_on(220)
    render(0.05)
    saved = _shared.block.copy()
    centre = render(0.2)[4800:]
    assert np.array_equal(centre[:, 0], centre[:, 1])
    for pan in (-1.0, 0.5, 1.0):
        _shared.block[:] = saved
        synth.pan = pan
        out = render(0.2)[4800:]  # past the 5 ms pan glide
        angle = (pan + 1.0) * np.pi / 4.0
        gains = np.sqrt(2.0) * np.array([np.cos(angle), np.sin(angle)])
        assert np.allclose(out, centre[:, :1] * gains, atol=1e-5)
        power = (out.astype(np.float64) ** 2).sum(axis=1)
        assert np.allclose(power, 2.0 * centre[:, 0].astype(np.float64) ** 2, atol=1e-6)
    synth.note_off()


def test_an_instruments_fx_process_only_that_instrument():
    a, b = kiln.Synth(), kiln.Synth()
    a.volume = 0.0  # a is silent, so what comes out is b
    a.note_on(220)
    b.note_on(330)
    render(0.05)
    saved = _shared.block.copy()
    plain = render(0.3)
    _shared.block[:] = saved
    a.fx = [kiln.Bitcrush(bits=2, rate=4000)]
    assert np.array_equal(render(0.3), plain)  # b did not go through a's effects
    _shared.block[:] = saved
    b.fx = [kiln.Bitcrush(bits=2, rate=4000)]
    assert not np.array_equal(render(0.3), plain)  # b's own effects do process b
    a.note_off()
    b.note_off()


def test_effects_ring_on_after_the_notes_stop(master):
    synth = kiln.Synth()
    synth.release = 0.01
    synth.fx = [kiln.Delay(time=0.25, feedback=0.6, mix=0.5)]
    synth.note_on(440)
    render(0.05)
    synth.note_off()
    render(0.2)  # the note has ended
    voices = _shared.block[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(-1, _shared.VOICE_W)
    assert not voices[:, _shared.V_ACTIVE].any()
    echoes = render(0.5)
    assert np.abs(echoes).max() > 0.01


def test_a_new_effect_starts_silent_even_in_reused_memory(master):
    gc.collect()  # effects dropped by earlier tests give their memory back first
    synth = kiln.Synth()
    synth.note_on(440)
    old = kiln.Delay(time=0.3, feedback=0.95, mix=1.0)
    synth.fx = [old]
    render(0.3)
    synth.note_off()
    render(0.3)
    memory = old._memory
    synth.fx = []
    render(0.1)  # it fades out of the chain ...
    synth.fx = []  # ... and the next assignment lets it go
    del old
    gc.collect()
    new = kiln.Delay(time=0.3, feedback=0.95, mix=1.0)
    assert new._memory == memory  # first fit: the same lines
    synth.fx = [new]
    out = render(0.5)
    # The first samples are the old echo, cut off and still in the limiter's lookahead.
    assert np.abs(out[latency() :]).max() == 0.0  # no echo of the old delay's notes


def steps_around_a_swap(chain_before, chain_after) -> tuple[float, float]:
    """(largest sample step in the 40 ms after an fx change, the note's own 99th percentile
    step: the larger of the 100 ms before the change and the 50 ms after the fade).

    The click metric, on a sine note: a click is a step far above the
    signal's own steps.
    """
    synth = kiln.Synth()
    synth.osc1_wave, synth.osc2_level, synth.volume = "sine", 0.0, 0.5
    synth.note_on(220)
    synth.fx = chain_before
    before = render(0.5)[:, 0].astype(np.float64)
    synth.fx = chain_after
    after = render(0.1)[:, 0].astype(np.float64)
    synth.note_off()
    synth.fx = []
    steps = np.abs(np.diff(np.concatenate([before, after])))
    edge = len(before)
    typical = max(
        np.percentile(steps[edge - 4800 : edge - 10], 99), np.percentile(steps[-2400:], 99)
    )
    return float(steps[edge - 1 : edge + latency() + SR // 25].max()), float(typical)


def test_changing_effects_while_playing_never_clicks():
    print()
    cases = (
        ("remove Drive", [kiln.Drive(drive=1.0, mix=1.0)], []),
        ("remove Reverb", [kiln.Reverb(mix=0.5, decay=3.0)], []),
        ("remove Delay", [kiln.Delay(time=0.1, feedback=0.6, mix=0.5)], []),
        ("add Bitcrush", [], [kiln.Bitcrush(bits=3, rate=6000)]),
        ("swap Drive for Phaser", [kiln.Drive(drive=1.0)], [kiln.Phaser(mix=0.5)]),
    )
    for name, before, after in cases:
        largest, typical = steps_around_a_swap(before, after)
        print(f"{name}: largest step {largest:.4f}, the note's 99th percentile {typical:.4f}")
        assert largest <= 1.5 * typical


def test_an_effect_fades_out_of_its_chain_and_then_passes_the_sound_untouched(master):
    synth = kiln.Synth()
    synth.note_on(220)
    render(0.05)
    saved = _shared.block.copy()
    dry = render(0.3)
    _shared.block[:] = saved
    synth.fx = [kiln.Drive(drive=1.0)]
    render(0.0)  # (nothing rendered yet: the drive is in, fading in)
    _shared.block[:] = saved  # the chain is gone again with the restore, so set it again
    drive = kiln.Drive(drive=1.0)
    synth.fx = [drive]
    wet = render(0.3)
    assert not np.array_equal(wet, dry)
    synth.fx = []  # fades out over 20 ms, then the drive is skipped
    render(0.05)
    assert drive._owner == synth._slot and drive._fading_since is not None
    later = render(0.2)
    _shared.block[:] = saved
    reference = render(0.55)[-len(later) :]  # the same stretch, never processed
    assert np.array_equal(later, reference)
    synth.note_off()


def test_the_chain_seqlock_is_never_read_torn():
    """A reader thread copies a chain with the kernel's own ``_chain`` (no GIL) while
    Python swaps it between two lists as fast as it can: every copy is one of the two."""
    import threading
    import time

    from numba import njit

    from kiln.sound._kernel import _chain
    from kiln.sound.effects import _write

    @njit(nogil=True)
    def reader(block, row, a, b, counts, stop):
        while stop[0] == 0.0:
            n = _chain(block, row)
            copy = block[_shared.CHAIN_COPY_OFF : _shared.CHAIN_COPY_OFF + n]
            if n == 0:
                counts[2] += 1
            elif (n == len(a) and np.all(copy == a)) or (n == len(b) and np.all(copy == b)):
                counts[0] += 1
            else:
                counts[1] += 1  # torn

    row = _shared.MAX_INSTR - 1
    first = [kiln.Drive(), kiln.Chorus(), kiln.Phaser()]
    second = [kiln.Bitcrush()]
    a = np.array([e._slot for e in first], np.float64)
    b = np.array([e._slot for e in second], np.float64)
    counts = np.zeros(3, np.int64)
    stop = np.zeros(1)
    _write(row, first)
    stop[0] = 1.0
    reader(_shared.block, row, a, b, counts, stop)  # compiled here, not in the thread
    stop[0] = 0.0
    thread = threading.Thread(target=reader, args=(_shared.block, row, a, b, counts, stop))
    thread.start()
    swaps = 0
    end = time.perf_counter() + 1.5
    try:
        while time.perf_counter() < end:
            _write(row, second if swaps % 2 else first)
            swaps += 1
    finally:
        stop[0] = 1.0
        thread.join()
        _write(row, [])
    print(f"\nchain seqlock: {swaps} swaps; reads whole {counts[0]}, torn {counts[1]},"
          f" given up {counts[2]}")  # fmt: skip
    assert counts[1] == 0 and counts[0] > 1000


def test_clearing_a_chain_goes_through_the_fenced_publication(master, monkeypatch):
    from kiln.sound import _atomics, effects
    from kiln.sound.effects import _write

    row = _shared.MAX_INSTR - 2
    effect = kiln.Drive()
    _write(row, [effect])
    published = []
    real = _atomics.publish
    monkeypatch.setattr(
        _atomics, "publish", lambda *args: (published.append(args[1:]), real(*args))[1]
    )
    c = _shared.chain(row)
    version = float(_shared.block[c])
    effects._clear_chain(row)
    assert (c, version + 2.0) in published  # the version goes out through publish, fenced
    assert _shared.block[c + 1] == 0.0 and _shared.block[c + 2 + effects.CHAIN_SLOTS] == 0.0
    assert effect._owner is None and row not in effects._rows


def test_clearing_a_chain_falls_back_when_publish_is_gone(master, monkeypatch):
    from kiln.sound import _atomics, effects
    from kiln.sound.effects import _write

    row = _shared.MAX_INSTR - 2
    _write(row, [kiln.Drive()])
    c = _shared.chain(row)
    version = float(_shared.block[c])
    monkeypatch.setattr(_atomics, "publish", None)  # as at late interpreter finalization
    effects._clear_chain(row)
    assert _shared.block[c] == version + 2.0 and row not in effects._rows


def test_fx_lists_swap_whole_and_check_their_effects(master):
    synth = kiln.Synth()
    a, b, c = kiln.Chorus(), kiln.Phaser(), kiln.Drive()
    for chain in ([a], [a, b], [b, a, c], [], [c]):
        synth.fx = chain
        assert synth.fx == chain
        render(0.01)
    with pytest.raises(ValueError, match="already in another fx list"):
        master.fx = [c]
    with pytest.raises(ValueError, match="once"):
        synth.fx = [a, a]
    with pytest.raises(TypeError):
        synth.fx = ["reverb"]
    with pytest.raises(ValueError, match="at most"):
        synth.fx = [kiln.Bitcrush() for _ in range(_shared.MAX_CHAIN + 1)]
    synth.fx = []
    master.fx = [c]  # free again
    assert master.fx == [c]


def test_effect_parameters_clamp_and_read_back():
    delay = kiln.Delay(time=10.0, feedback=2.0, ping_pong=True)
    assert delay.time == 2.5 and delay.feedback == 0.98 and delay.ping_pong is True
    delay.ping_pong = False
    assert delay.ping_pong is False
    with pytest.raises(ValueError):
        delay.mix = float("nan")
    with pytest.raises(TypeError):
        kiln.Effect()


def test_too_many_effects_raise_a_clear_error():
    held = []
    with pytest.raises(RuntimeError, match="too many effects|effect memory"):
        for _ in range(_shared.FX_SLOTS + 1):
            held.append(kiln.Bitcrush())
    held.clear()
    gc.collect()
    kiln.Bitcrush()  # slots come back


def test_running_out_of_effect_memory_raises_and_memory_comes_back():
    gc.collect()
    held = []
    with pytest.raises(RuntimeError, match="out of effect memory"):
        for _ in range(_shared.FX_MEM_LEN // _shared.FX_MEMORY[_shared.FX_DELAY] + 1):
            held.append(kiln.Delay())
    assert len(held) >= 8  # at least 8 delays (2.7 s each) fit
    held.clear()
    gc.collect()
    kiln.Delay()  # no stream: dropped effects come back at once


def test_effects_fading_out_of_a_list_give_their_memory_up_when_it_runs_short(master):
    gc.collect()
    count = _shared.FX_MEM_LEN // _shared.FX_MEMORY[_shared.FX_DELAY] // 2
    first = [kiln.Delay() for _ in range(count)]
    master.fx = first[: _shared.MAX_CHAIN]
    render(0.01)
    master.fx = []  # they start fading out (and stay in the chain while they do) ...
    del first
    second = [kiln.Delay() for _ in range(count + 2)]  # ... until memory runs short
    assert len(second) == count + 2


@pytest.mark.parametrize("master_last", [True, False])
def test_with_a_stream_running_fading_effects_still_give_their_memory_up(
    master, monkeypatch, master_last
):
    """The probe: 8 master Delays fading out, then more Delays than the free
    memory holds, while a stream runs (faked: the engine says it runs, and each sleep
    lets the sample clock move on, as the audio thread would)."""
    import sys
    import time
    import types

    gc.collect()
    count = _shared.FX_MEM_LEN // _shared.FX_MEMORY[_shared.FX_DELAY] // 2
    first = [kiln.Delay() for _ in range(count)]
    master.fx = first[: _shared.MAX_CHAIN]
    render(0.01)
    master.fx = []  # fading out
    keep = None
    if not master_last:
        keep = kiln.Synth()
        keep.fx = [kiln.Drive()]  # a row after the master's
    del first
    gc.collect()
    engine = sys.modules.get("kiln.sound._engine")
    if engine is None:
        engine = types.ModuleType("kiln.sound._engine")
        monkeypatch.setitem(sys.modules, "kiln.sound._engine", engine)
    monkeypatch.setattr(engine, "is_running", lambda: True, raising=False)
    real_sleep = time.sleep

    def sleep(seconds):
        _shared.block[_shared.H_FRAMES] += seconds * _shared.block[_shared.H_SR]
        real_sleep(seconds)

    monkeypatch.setattr(time, "sleep", sleep)
    second = [kiln.Delay() for _ in range(count + 2)]
    monkeypatch.undo()
    assert len(second) == count + 2
    del keep


def test_an_effect_back_in_its_list_after_fading_out_starts_silent(master):
    synth = kiln.Synth()
    synth.release = 0.01
    echo = kiln.Delay(time=0.5, feedback=0.9, mix=1.0)
    synth.fx = [echo]
    synth.note_on(440)
    render(0.2)
    synth.note_off()
    render(0.05)  # the echo line is full of the note
    synth.fx = []
    render(0.1)  # faded out: frozen, its tail still in the line
    synth.fx = [echo]
    out = render(1.0)
    assert np.abs(out[latency() :]).max() == 0.0  # no replay of the frozen tail


def test_the_master_lets_its_effects_go_when_a_run_ends(master):
    from kiln import _state
    from kiln.sound import effects

    reverb = kiln.Reverb()
    master.fx = [reverb]
    _state.reset()  # what closing a sketch's window does
    assert master.fx == [] and _shared.MASTER not in effects._rows
    assert reverb._owner is None


# --- the master limiter ---------------------------------------------------------------


def test_the_limiter_keeps_8_stacked_chords_under_the_ceiling(master):
    """The stress gate. 32 notes is over the 24-voice budget (some are faded out)
    and about 10 dB over full scale: a brickwall check, not a musical mix (the chord
    distortion test and the Effects page use realistic ones)."""
    chords = [(220.0, 261.63, 329.63, 392.0), (174.61, 220.0, 261.63, 329.63)] * 4
    synths = []
    for chord in chords:
        synth = kiln.Synth()
        synth.volume = 1.0
        for f in chord:
            synth.note_on(f)
        synths.append(synth)
    out = []
    reduction = 0.0
    try:
        for _ in range(20):
            out.append(render(0.05))
            reduction = min(reduction, master.limiter.reduction)
    finally:
        for synth in synths:
            synth.note_off()
    out = np.concatenate(out)
    peak = float(np.abs(out).max())
    over = int(np.count_nonzero(np.abs(out) > CEILING))
    print(
        f"\n8 stacked default-Synth chords at volume 1: peak {20 * np.log10(peak):.3f} dBFS, "
        f"{over} samples over the -1 dBFS ceiling, gain reduction down to {reduction:.1f} dB"
    )
    # The chords really are over the ceiling: the limiter works. How far depends on the
    # voices' random start phases (-2.7 to -7.8 dB over 60 prior states of the engine).
    assert reduction < -2.0
    assert over == 0 and peak <= CEILING


def test_the_limiter_is_transparent_below_its_ceiling():
    t = np.arange(SR) / SR
    for level_db in (-1.5, -6.0, -20.0):
        x = 10.0 ** (level_db / 20.0) * np.sin(2.0 * np.pi * 440.0 * t)
        out, lowest = run_limiter(x)
        n = 96
        error = 20.0 * np.log10(np.abs(out[n:, 0]).max() / np.abs(x[:-n]).max())
        assert lowest == 1.0 and abs(error) <= 0.1
        assert np.array_equal(out[n:, 0], x[:-n])  # exactly, only later


def test_master_gain_zero_changes_nothing():
    t = np.arange(SR) / SR
    x = 0.8 * np.sin(2.0 * np.pi * 440.0 * t) * np.sin(2.0 * np.pi * 3.0 * t)
    out, lowest = run_limiter(x, gain=0.0)
    assert lowest == 1.0 and np.array_equal(out[96:, 0], x[:-96])  # exactly, only later
    hot = 1.5 * np.sin(2.0 * np.pi * 440.0 * t)  # over the ceiling: the limiter works
    assert np.array_equal(run_limiter(hot, gain=0.0)[0], run_limiter(hot)[0])
    # +12 dB is exactly the same as scaling the input by 12 dB first
    scale = 10.0 ** (12.0 / 20.0)
    assert np.array_equal(run_limiter(x, gain=12.0)[0], run_limiter(x * scale)[0])


def test_master_gain_pushes_a_quiet_mix_into_the_limiter():
    t = np.arange(2 * SR) / SR
    x = 10.0 ** (-12.0 / 20.0) * np.sin(2.0 * np.pi * 220.0 * t)  # a -12 dBFS peak
    out, lowest = run_limiter(x)
    assert lowest == 1.0  # on its own the limiter idles
    out, lowest = run_limiter(x, gain=12.0)
    peak = float(np.abs(out).max())
    assert lowest < 1.0  # the limiter engages
    assert int(np.count_nonzero(np.abs(out) > CEILING)) == 0
    assert 20.0 * np.log10(peak) > -1.05  # and the peak sits at the ceiling
    assert peak <= CEILING


def test_master_gain_glides_without_a_step():
    t = np.arange(SR) / SR
    x = 0.04 * np.sin(2.0 * np.pi * 100.0 * t)  # far under the ceiling at both gains
    switch = SR // 2
    out = run_limiter(x, gain=lambda a: 0.0 if a < switch else 24.0)[0][:, 0]
    y = out[96:]  # undo the limiter's delay
    xs = x[: len(y)]
    solid = np.abs(xs) > 0.02  # the gain applied, wherever the input is not near zero
    g = y[solid] / xs[solid]
    assert abs(g[0] - 1.0) < 1e-9 and abs(g[-1] - 10.0 ** (24.0 / 20.0)) < 1e-6
    # the step to +24 dB (a factor of 15.8) is a ramp: a jump would be 14.8 in one sample
    slope = np.diff(g) / np.diff(np.flatnonzero(solid))  # per sample, across the gaps
    assert np.abs(slope).max() < 0.02


def test_master_gain_clamps_and_rejects_nan(master):
    master.gain = 100.0
    assert master.gain == 24.0
    master.gain = -100.0
    assert master.gain == -24.0
    master.gain = 12
    assert master.gain == 12.0
    with pytest.raises(ValueError, match="gain cannot be NaN"):
        master.gain = float("nan")
    assert master.gain == 12.0
    out = run_limiter(np.full(512, np.nan), gain=float("nan"))[0]  # and the kernel survives it
    assert np.array_equal(out, np.zeros((512, 2)))


def windowed_distortion(x: np.ndarray, y: np.ndarray, window: int = 480) -> float:
    """What ``y`` adds to ``x`` beyond a gain, fitted per 10 ms window (slow gain riding
    is not counted): residual RMS over output RMS, from 0.5 s on."""
    residual = total = 0.0
    for a in range(SR // 2, len(x) - window, window):
        xs, ys = x[a : a + window], y[a : a + window]
        g = np.dot(ys, xs) / np.dot(xs, xs)
        residual += np.sum((ys - g * xs) ** 2)
        total += np.sum(ys**2)
    return float(np.sqrt(residual / total))


def test_the_limiter_holds_a_sine_over_the_ceiling_without_distortion():
    t = np.arange(3 * SR) / SR
    n = 96
    print()
    for over_db in (6.0, 12.0):
        x = CEILING * 10.0 ** (over_db / 20.0) * np.sin(2.0 * np.pi * 110.0 * t)
        out = run_limiter(x)[0][n:, 0]
        x = x[:-n]
        a = SR // 2  # past the first attack
        g = np.dot(out[a:], x[a:]) / np.dot(x[a:], x[a:])
        added = np.sqrt(np.mean((out[a:] - g * x[a:]) ** 2) / np.mean(out[a:] ** 2))
        loud = np.abs(x[a:]) > 0.05 * np.abs(x).max()
        gain = out[a:][loud] / x[a:][loud]
        ripple = (gain.max() - gain.min()) / gain.mean()
        print(
            f"110 Hz sine {over_db:+.0f} dB over the ceiling: gain {20 * np.log10(g):.2f} dB,"
            f" added THD+N {added:.5%}, gain ripple {ripple:.5%}"
        )
        assert added < 0.01  # under 1 %
        assert ripple < 1e-3  # the gain does not move at the signal's frequency
        assert np.abs(out).max() <= CEILING


def test_the_limiter_distorts_a_loud_chord_far_less_than_clipping(master):
    master.limiter.ceiling = 0.0  # render the chord untouched first
    synth = kiln.Synth()
    synth.drift = 0.0
    # Voices seed their random start phases from the sample clock: pin it, so the chord
    # (and the numbers below) are the same on every run.
    _shared.block[_shared.H_FRAMES] = 4_800_000.0
    for f in (220.0, 262.0, 330.0, 392.0):
        synth.note_on(f)
    chord = render(3.0)[:, 0].astype(np.float64)
    synth.note_off()
    render(0.3)
    chord /= np.abs(chord[SR // 2 :]).max()
    print()
    for over_db in (6.0, 12.0):
        x = CEILING * 10.0 ** (over_db / 20.0) * chord
        limited = windowed_distortion(x[:-96], run_limiter(x)[0][96:, 0])
        clipped = windowed_distortion(x, np.clip(x, -1.0, 1.0))
        print(
            f"4-note Synth chord {over_db:+.0f} dB over: the limiter adds {limited:.2%},"
            f" a hard clip {clipped:.2%} (per 10 ms window)"
        )
        assert limited < 0.25 * clipped


def bed_with_bursts(starts, burst_s: float) -> np.ndarray:
    """A 220 Hz bed at -20 dBFS with 110 Hz bursts 6 dB over the ceiling at ``starts`` (s)."""
    t = np.arange(4 * SR) / SR
    x = 0.1 * np.sin(2.0 * np.pi * 220.0 * t)
    for start in starts:
        a, b = int(start * SR), int((start + burst_s) * SR)
        x[a:b] += 2.0 * CEILING * np.sin(2.0 * np.pi * 110.0 * t[a:b])
    return x


def gain_db(x: np.ndarray, y: np.ndarray, start: float, seconds: float = 0.01) -> float:
    """The limiter's gain over a stretch of the output, dB (RMS out / RMS in, delayed)."""
    a, b = int(start * SR), int((start + seconds) * SR)
    return float(20.0 * np.log10(np.std(y[a:b]) / np.std(x[a - 96 : b - 96])))


def test_the_limiter_recovers_within_its_release_after_a_burst():
    x = bed_with_bursts([1.0], 0.05)
    y = run_limiter(x)[0][:, 0]
    end = 1.05
    timeline = {ms: gain_db(x, y, end + ms / 1000) for ms in (50, 100, 200, 300, 520)}
    print("\nafter a 50 ms burst 6 dB over:", {k: round(v, 2) for k, v in timeline.items()})
    assert timeline[50] < -1.0  # it did turn the burst down
    assert abs(timeline[520]) <= 0.5  # hold + 5 release later, the gain is back


def test_the_bed_between_periodic_peaks_stays_at_its_level():
    starts = [0.5 + 0.5 * k for k in range(6)]
    x = bed_with_bursts(starts, 0.02)
    y = run_limiter(x)[0][:, 0]
    beds = [gain_db(x, y, start + 0.25, 0.24) for start in starts[1:-1]]
    print("\nthe bed between bursts every 0.5 s (dB):", np.round(beds, 2).tolist())
    assert max(abs(b) for b in beds) <= 0.5


def test_the_limiter_adds_its_lookahead_as_latency(master):
    synth = kiln.Synth()  # one note peaks near -14 dBFS: under the ceiling
    synth.note_on(220)
    render(0.05)
    saved = _shared.block.copy()
    master.limiter.lookahead = 0.0
    immediate = render(0.3)
    _shared.block[:] = saved
    n = latency()
    delayed = render(0.3)
    print(f"\nlimiter latency: {n} samples = {n / SR * 1e3:.2f} ms")
    assert n / SR <= 0.005
    assert np.array_equal(delayed[n:], immediate[:-n])
    master.limiter.lookahead = 1.0
    assert master.limiter.lookahead == 0.005  # the most it looks ahead
    synth.note_off()


def test_the_limiter_brickwalls_any_peak_and_stays_finite():
    rng = np.random.default_rng(6)
    t = np.arange(2 * SR) / SR
    x = 3.0 * np.sin(2.0 * np.pi * 55.0 * t) * rng.uniform(0.0, 1.0, len(t)) ** 4
    x[1000] = 50.0
    x[5000] = np.nan
    x[9000] = np.inf
    x[9001] = -np.inf
    for lookahead in (0.0, 0.002, 0.005):
        for ceiling in (-1.0, -6.0):
            out, _ = run_limiter(x, -x, ceiling=ceiling, lookahead=lookahead)
            assert np.all(np.isfinite(out))
            assert np.abs(out).max() <= 10.0 ** (ceiling / 20.0)


def test_the_limiter_settings_clamp():
    limiter = kiln.master.limiter
    try:
        limiter.ceiling = 3.0
        assert limiter.ceiling == 0.0
        limiter.release = 0.0
        assert limiter.release == 0.05  # shorter releases pump and distort
        with pytest.raises(ValueError):
            limiter.ceiling = float("nan")
    finally:
        limiter.ceiling, limiter.release = -1.0, 0.1


# --- capacity ----------------------------------------------------------------------


def kernel_cpu(buffers: int) -> np.ndarray:
    """CPU time of this thread for each of ``buffers`` kernel buffers of 256, seconds."""
    import time

    from kiln.sound._kernel import mix

    block = _shared.block
    out = np.zeros(512, np.float32)
    silence = np.zeros(0, np.float32)
    times = []
    for _ in range(buffers):
        now = block[_shared.H_FRAMES] / SR
        t = time.thread_time()
        mix(block, out, silence, 256, now, now)
        times.append(time.thread_time() - t)
    return np.array(times)


@pytest.mark.skipif(sys.platform != "darwin", reason="real-time capacity targets macOS")
@pytest.mark.slow
@pytest.mark.perf
def test_a_demo_load_with_a_master_reverb_and_delay_leaves_half_the_buffer(master):
    """A demo's load of 12 voices (as in test_sound_events' capacity gate) plus a reverb and a
    delay on the master: the fastest buffer, in CPU time, is at most half a buffer (5.33 ms),
    measured in rounds on a fast core (``_overload.capacity_gate``)."""
    from _overload import capacity_gate, fastest, load

    synths = []
    for k in range(12):
        if k % 4 == 0:
            synths.append(kiln.Synth())
            synths[-1].volume = 0.05
        synths[-1].note_on(110.0 * 2 ** (k / 12))
    kernel_cpu(8)
    dry, _ = fastest(lambda: float(kernel_cpu(12).min()))
    master.fx = [kiln.Reverb(size=0.9, decay=4.0), kiln.Delay(ping_pong=True)]
    kernel_cpu(8)
    buffer = 256 / SR
    wet = capacity_gate(lambda: float(kernel_cpu(12).min()), 0.5 * buffer, "demo load + fx")
    average, cores = load()
    print(
        f"\n12 voices: {dry * 1e3:.2f} ms per buffer ({dry / buffer:.0%}); with a master"
        f" reverb and delay {wet * 1e3:.2f} ms ({wet / buffer:.0%}); load {average:.1f}"
        f" on {cores} cores"
    )
    for synth in synths:
        synth.note_off()


# --- The Juno-60 chorus modes (kiln-juno-match item 5) ----------------------------------


def _juno_analog_db(f: np.ndarray) -> np.ndarray:
    """|H| of Holters & Parker's Juno-60 input and output low-passes in cascade, dB."""
    s = 2j * np.pi * f
    h = np.ones_like(s)
    for pole, pairs in ((fx.JUNO_IN_POLE, fx.JUNO_IN_PAIRS), (fx.JUNO_OUT_POLE, fx.JUNO_OUT_PAIRS)):
        h *= pole / (s + pole)
        for sigma, w in pairs:
            w0 = sigma**2 + w**2
            h *= w0 / (s**2 + 2 * sigma * s + w0)
    return 20 * np.log10(np.abs(h))


def test_juno_chorus_wet_path_matches_the_bbd_filters():
    # Depth 0 holds the delay at its centre; the wet path's response against the
    # analytic cascade (-4.3 dB at 6.5 kHz, -12.7 dB at 10 kHz), within 0.6 dB to
    # 10 kHz (measured 0.4). Above, the stopband falls faster than the analog one.
    n = 1 << 15
    x = np.zeros(2 * n)
    x[n] = 1.0  # after the effect has faded in
    out = run_effect(kiln.Chorus, x, mode="I", rate=0.5, depth=0.0, mix=1.0)[n:]
    f = np.fft.rfftfreq(n, 1 / SR)
    measured = 20 * np.log10(np.abs(np.fft.rfft(out[:, 0])) + 1e-300)
    band = (f > 50) & (f < 10000)
    error = measured[band] - _juno_analog_db(f[band])
    at = {hz: measured[np.argmin(abs(f - hz))] for hz in (1000, 6500, 8800, 10000)}
    print(f"\nJuno chorus wet path: max error {abs(error).max():.2f} dB, {at}")
    assert abs(error).max() < 0.6
    assert at[1000] > -0.3 and at[10000] == pytest.approx(-12.7, abs=0.6)


@pytest.mark.parametrize("sr", [44100, 48000, 96000])
def test_juno_chorus_filters_have_the_papers_corners(sr):
    # Each filter alone, through dsp.fx.bbd_filter: -3 dB at 6.53 kHz (input) and
    # 8.77 kHz (output), the corners of Holters & Parker's poles, within 6% (at 48 kHz
    # the bilinear transform lifts them 2 to 4%: dsp.fx.bbd_filter says why).
    @njit
    def response(pole, pairs, f, sr):
        st = np.zeros(5)
        c = fx.bbd_coefficients(pole, pairs, sr)
        n = 1 << 14
        y = np.zeros(n)
        for i in range(n):
            x = np.sin(2 * np.pi * f * i / sr)
            y[i] = fx.bbd_filter(st, 0, x, c)
        return np.abs(y[n // 2 :]).max()

    for pole, pairs, corner in (
        (fx.JUNO_IN_POLE, fx.JUNO_IN_PAIRS, fx.JUNO_IN_HZ),
        (fx.JUNO_OUT_POLE, fx.JUNO_OUT_PAIRS, fx.JUNO_OUT_HZ),
    ):
        fs = np.arange(5000.0, 11000.0, 25.0)
        db = np.array([20 * np.log10(response(pole, pairs, f, float(sr))) for f in fs])
        measured = fs[np.argmax(db < -3.0)]
        print(f"\nBBD filter -3 dB at {sr} Hz: {measured:.0f} Hz (analog {corner:.0f})")
        assert measured == pytest.approx(corner, rel=0.06)


@pytest.mark.parametrize("mode, rate", [("I", 0.5), ("II", 0.8), ("I+II", 8.0)])
def test_juno_chorus_modes_sweep_their_range_at_their_rate(mode, rate):
    # I and II: triangles over 1.5 to 4.9 ms; I+II: an 8 Hz sine, 0.13 of the swing.
    rate_, depth = kiln.Chorus.JUNO[mode]
    assert rate_ == rate
    seconds = 14 if rate < 1 else 4
    t = np.arange(seconds * SR) / SR
    f0 = 150.0
    x = np.sin(2.0 * np.pi * f0 * t)
    out = run_effect(kiln.Chorus, x, mode=mode, rate=rate, depth=depth, mix=1.0)
    left = delay_track(x, out[:, 0], f0)
    right = delay_track(x, out[:, 1], f0)
    measured = sweep_rate(left)
    lo, hi = left[SR:-SR].min() * 1e3, left[SR:-SR].max() * 1e3
    centre = 0.5 * (fx.JUNO_BBD_MIN_S + fx.JUNO_BBD_MAX_S) * 1e3
    swing = 0.5 * (fx.JUNO_BBD_MAX_S - fx.JUNO_BBD_MIN_S) * 1e3 * depth
    print(f"\nJuno chorus {mode}: {measured:.4f} Hz, delay {lo:.3f} to {hi:.3f} ms")
    assert abs(measured / rate - 1.0) <= 0.01
    # The filters add a little group delay (about 0.1 ms at 150 Hz).
    assert lo - (centre - swing) == pytest.approx(0.1, abs=0.1)
    assert hi - (centre + swing) == pytest.approx(0.1, abs=0.1)
    assert hi < 5.1  # the BBD's longest delay, 4.9 ms, plus the filters'
    assert np.corrcoef(left[SR:-SR], right[SR:-SR])[0, 1] < -0.99
    if mode == "I+II":  # a sine: its mean square is half its peak's, a triangle's a third
        c = left[SR:-SR] - left[SR:-SR].mean()
        assert np.mean(c**2) / (0.5 * (hi - lo) * 1e-3) ** 2 == pytest.approx(0.5, abs=0.03)


def test_free_chorus_is_unchanged_by_the_modes():
    # The default mode runs the chorus as before the modes: bit for bit against
    # tests/data/free_chorus_before_modes.npy, rendered by this same call at 825ab85f~1 on
    # Apple Silicon. Another processor rounds the last bits of a double its own way.
    slack = 0.0 if platform.machine() == "arm64" else 1e-9
    rng = np.random.default_rng(11)
    left, right = rng.standard_normal(4096), rng.standard_normal(4096)
    before = np.load(Path(__file__).parent / "data" / "free_chorus_before_modes.npy")
    for values in ({}, {"mode": "free"}):
        after = run_effect(kiln.Chorus, left, right, **values)
        np.testing.assert_allclose(after, before, rtol=0.0, atol=slack)
    x = np.random.default_rng(1).standard_normal(SR // 2)
    a = run_effect(kiln.Chorus, x, mix=1.0)
    juno = run_effect(kiln.Chorus, x, mix=1.0, mode="II")
    assert not np.allclose(a, juno)


def test_binding_chorus_mode_is_refused_with_a_message():
    # mode is a choice of names; a number Parameter would raise in the setter later.
    chorus = kiln.Chorus()
    with pytest.raises(ValueError, match=r"Chorus\.mode is a choice \(free, I, II, I\+II\)"):
        chorus.bind("mode", kiln.gui.Parameter("mode", 0.0, 0.0, 3.0))
    chorus.bind("rate", kiln.gui.Parameter("rate", 0.5, 0.05, 10.0))  # numbers still bind


def test_a_juno_mode_sets_rate_and_depth():
    chorus = kiln.Chorus(mode="I+II")
    assert (chorus.mode, chorus.rate, chorus.depth) == ("I+II", 8.0, pytest.approx(0.13))
    chorus.mode = "II"
    assert chorus.rate == pytest.approx(0.8) and chorus.depth == 1.0
    assert kiln.Chorus().mode == "free"
    with pytest.raises(ValueError):
        chorus.mode = "III"
