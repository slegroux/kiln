"""Pluck and Sfx: item 5's gates, measured offline."""

import sys
import time

import numpy as np
import pytest

import kiln
from kiln.sound import _shared
from kiln.sound._shared import V_ACTIVE, V_GATE, V_GEN, VOICE_W
from kiln.sound.dsp import delay, sfxr
from kiln.sound.offline import render

SR = 48000
block = _shared.block
voices = block[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(-1, VOICE_W)
PRESETS = ("coin", "jump", "hit", "laser", "powerup", "blip", "explosion", "random")


def report(label, value):
    print(f"\n  {label}: {value}")


def mine(instrument) -> np.ndarray:
    return (voices[:, V_ACTIVE] != 0.0) & (voices[:, V_GEN] == instrument._gen)


def played(start, seconds: float) -> np.ndarray:
    """``start()`` at the start of a buffer, then ``seconds`` of it, as float64 (left)."""
    latency = round(kiln.master.limiter.lookahead * SR)
    start()
    return render(seconds + latency / SR)[latency:, 0].astype(np.float64)


def envelope_db(x: np.ndarray, window: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """(times, dB): RMS level over ``window``-second windows every quarter window."""
    n = int(window * SR)
    hop = n // 4
    power = np.convolve(x * x, np.ones(n) / n, mode="valid")[::hop]
    times = np.arange(len(power)) * hop / SR + n / (2 * SR)
    return times, 10 * np.log10(power + 1e-30)


def t60(x: np.ndarray) -> float:
    """Seconds from the start until the level is 60 dB below its peak (10 ms windows)."""
    times, db = envelope_db(x)
    peak = np.argmax(db)
    below = np.flatnonzero(db[peak:] < db[peak] - 60.0)
    return float(times[peak + below[0]]) if len(below) else float("inf")


def fundamental(x: np.ndarray, expected: float) -> float:
    """The spectral peak within -20% .. +25% of ``expected``, Hz (0.1 Hz grid, interpolated)."""
    n = 1 << 19
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), n))
    lo, hi = int(0.8 * expected * n / SR), int(1.25 * expected * n / SR)
    i = lo + int(np.argmax(spec[lo:hi]))
    a, b, c = np.log(spec[i - 1 : i + 2] + 1e-30)
    return (i + 0.5 * (a - c) / (a - 2 * b + c)) * SR / n


# --- Pluck --------------------------------------------------------------------------


@pytest.mark.parametrize("freq", [82.41, 110.0, 196.0, 440.0, 1000.0])
@pytest.mark.parametrize("decay", [0.5, 1.5])
def test_pluck_reaches_minus_60_db_within_its_decay(freq, decay):
    guitar = kiln.Pluck()
    guitar.decay = decay
    x = played(lambda: guitar.note_on(freq), decay * 1.3 + 0.1)
    got = t60(x)
    report(f"pluck {freq} Hz, decay {decay} s: -60 dB at (s)", round(got, 3))
    assert abs(got / decay - 1) <= 0.10
    guitar.note_off()


@pytest.mark.parametrize("brightness", [0.0, 1.0])
@pytest.mark.parametrize("pick", [0.0, 0.5])
def test_pluck_decay_holds_at_any_brightness_and_pick(brightness, pick):
    guitar = kiln.Pluck()
    guitar.decay = 1.0
    guitar.brightness = brightness
    guitar.pick = pick
    got = t60(played(lambda: guitar.note_on(220.0), 1.4))
    report(f"pluck brightness {brightness}, pick {pick}: -60 dB at (s)", round(got, 3))
    assert abs(got - 1.0) <= 0.10
    guitar.note_off()


def test_pluck_pitch_is_within_1_percent_from_82_hz_to_1_khz_and_above():
    guitar = kiln.Pluck()
    guitar.decay = 4.0
    errors = {}
    for freq in (82.41, 110.0, 146.83, 196.0, 246.94, 329.63, 440.0, 659.26, 1000.0):
        x = played(lambda f=freq: guitar.note_on(f), 1.0)
        errors[freq] = 100 * (fundamental(x[2400:], freq) / freq - 1)
        guitar.note_off()
        render(0.2)
    high = {}
    for freq in (2000.0, 3000.0, 4000.0):
        x = played(lambda f=freq: guitar.note_on(f), 1.0)
        high[freq] = 100 * (fundamental(x[2400:], freq) / freq - 1)
        guitar.note_off()
        render(0.2)
    report("pluck pitch error, %", {f: round(e, 3) for f, e in (errors | high).items()})
    assert max(abs(e) for e in errors.values()) < 1.0
    assert max(abs(e) for e in high.values()) < 1.0


def test_note_off_damps_a_pluck_within_0_15_s():
    guitar = kiln.Pluck()
    guitar.note_on(196.0)
    render(0.3)
    x = played(guitar.note_off, 0.5)
    times, db = envelope_db(x)
    level = db - db[0]
    got = times[np.argmax(level < -60.0)]
    report("pluck: -60 dB after note_off at (s)", round(float(got), 3))
    assert 0.03 < got < 0.15


def test_a_seventh_pluck_damps_the_oldest_of_six():
    guitar = kiln.Pluck()
    for freq in (82.41, 110.0, 146.83, 196.0, 246.94, 329.63, 392.0):
        guitar.note_on(freq)
    render(0.05)
    held = mine(guitar) & (voices[:, V_GATE] > 0.0)
    assert held.sum() == 6
    assert mine(guitar).sum() == 7  # the damped one still rings out
    guitar.note_off()


def test_a_mono_pluck_replucks_instead_of_gliding():
    guitar = kiln.Pluck(polyphony=1)
    guitar.note_on(220.0)
    render(0.1)
    notes = block[_shared.H_NOTES_ON]
    guitar.note_on(330.0)
    render(0.1)
    assert block[_shared.H_NOTES_ON] == notes + 1
    assert (mine(guitar) & (voices[:, V_GATE] > 0.0)).sum() == 1
    assert mine(guitar).sum() == 2  # the first string damps out
    guitar.note_off()


def test_pluck_velocity_scales_the_level():
    guitar = kiln.Pluck()
    loud = played(lambda: guitar.note_on(220.0, 1.0), 0.2)
    guitar.note_off()
    render(0.3)
    soft = played(lambda: guitar.note_on(220.0, 0.5), 0.2)
    guitar.note_off()
    ratio = 20 * np.log10(np.abs(soft).max() / np.abs(loud).max())
    assert -9.0 < ratio < -3.0


# --- Sfx ----------------------------------------------------------------------------


def test_sfx_controls_are_dsp_sfxrs_parameters():
    controls = kiln.Sfx._controls()
    for i, (name, default, low, high) in enumerate(sfxr.PARAMS):
        control = controls[name]
        assert control.index == _shared.P_CTRL + i
        if name != "wave":
            assert (control.default, control.low, control.high) == (default, low, high)
    assert kiln.Sfx.wave.choices == sfxr.WAVES


def test_sfx_play_coin_seed_1_renders_bit_identical_twice():
    sfx = kiln.Sfx()
    first = played(lambda: sfx.play("coin", seed=1), 1.0)
    render(0.5)
    second = played(lambda: sfx.play("coin", seed=1), 1.0)
    assert np.abs(first).max() > 0.01
    assert np.array_equal(first, second)
    other = kiln.Sfx()  # another instrument rolls the same sound
    render(0.5)
    third = played(lambda: other.play("coin", seed=1), 1.0)
    assert np.array_equal(first, third)


def test_seeds_roll_repeatable_and_different_sounds():
    for preset in PRESETS:
        assert sfxr.generate(preset, 7) == sfxr.generate(preset, 7)
        rolls = {tuple(sfxr.generate(preset, seed).values()) for seed in range(10)}
        assert len(rolls) >= 8, preset
    assert sfxr.generate("laser") != sfxr.generate("laser")  # no seed: new each time


@pytest.mark.parametrize("preset", PRESETS)
def test_every_preset_renders_non_silent_and_ends_within_2_s(preset):
    sfx = kiln.Sfx()
    peaks = []
    for seed in range(8):
        x = played(lambda s=seed: sfx.play(preset, seed=s), 2.0)
        peaks.append(20 * np.log10(np.abs(x).max() + 1e-12))
        assert not mine(sfx).any(), (preset, seed)  # its voice has stopped
        render(0.05)
    report(f"{preset}: peak dBFS per seed", np.round(peaks, 1))
    assert min(peaks) > -40.0


def test_sfx_controls_apply_in_order_with_its_hits():
    sfx = kiln.Sfx()
    sfx.wave = "sine"
    sfx.sustain = 0.5
    sfx.tune = 440.0
    sfx.hit()
    sfx.tune = 880.0  # in the same frame: the first hit keeps 440
    sfx.hit()
    assert sfx.tune == 880.0  # reads back as set, at once
    x = render(0.5)[:, 0].astype(np.float64)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / SR)
    level = {hz: spec[np.abs(f - hz) < 3].max() for hz in (440.0, 880.0)}
    assert level[440.0] > 0.3 * level[880.0] and level[880.0] > 0.3 * level[440.0]


def test_note_on_transposes_the_sound():
    sfx = kiln.Sfx()
    sfx.wave = "sine"
    sfx.sustain = 0.5
    x = played(lambda: sfx.note_on(2 * sfx.tune), 0.4)
    assert abs(fundamental(x, 2 * sfx.tune) / (2 * sfx.tune) - 1) < 0.002


def test_min_freq_stops_a_falling_sound():
    sfx = kiln.Sfx()
    sfx.sustain = 2.0
    sfx.tune = 1000.0
    sfx.slide = -10.0  # 10 octaves a second: 250 Hz after 0.2 s
    sfx.min_freq = 250.0
    x = played(sfx.hit, 0.4)
    times, db = envelope_db(x)
    assert db[times < 0.15].min() > -40.0
    assert db[times > 0.25].max() < -120.0


def test_a_sequencer_plays_an_sfx_at_its_tune_with_no_note_off():
    sfx = kiln.Sfx()
    sfx.wave = "sine"
    sfx.sustain = 0.05
    sfx.decay = 0.1
    seq = kiln.Sequencer(bpm=120)
    seq.pattern(sfx, "x...x...")
    seq.start()
    x = render(1.0)[:, 0]
    seq.stop()
    times, db = envelope_db(x.astype(np.float64))
    loud = np.concatenate([[False], db > -40.0])
    onsets = times[loud[1:] & ~loud[:-1]]
    assert len(onsets) == 2
    assert abs(onsets[1] - onsets[0] - 0.5) < 0.01
    spectrum = np.abs(np.fft.rfft(x[:12000] * np.hanning(12000)))
    assert abs(np.argmax(spectrum) * SR / 12000 - sfx.tune) < 8.0


def _alias_db(wave: int, freq: float, width: float = 0.5) -> float:
    """A held sfx tone through the voice's own code: alias energy, dB, up to 20 kHz.

    Energy away from the tone's harmonics, relative to all of it, through a 4-term
    Blackman-Harris window over one second (as the drums' metal bank is measured).
    """
    n = SR
    params = {name: default for name, default, *_ in sfxr.PARAMS}
    params |= {"wave": wave, "sustain": 2.0, "tune": freq, "pulse_width": width}
    c = 0
    o = len(params)
    m = o + sfxr.SLOTS
    bus = m + sfxr.PHASER_LEN + 2
    st = np.zeros(bus + n)
    st[: len(params)] = [params[name] for name in sfxr.NAMES]
    sfxr.start(st, o, m, c, float(SR), freq, 1.0, 1.0)
    sfxr.render(st, o, m, bus, 2048, float(SR), 1.0, 1.0)  # past the filters' start-up
    st[bus:] = 0.0
    sfxr.render(st, o, m, bus, n, float(SR), 1.0, 1.0)
    y = st[bus:]
    t = np.arange(n) / n
    w = 0.35875 - 0.48829 * np.cos(2 * np.pi * t) + 0.14128 * np.cos(4 * np.pi * t)
    w -= 0.01168 * np.cos(6 * np.pi * t)
    power = np.abs(np.fft.rfft(y * w)) ** 2
    f = np.fft.rfftfreq(n, 1 / SR)
    near = np.zeros(len(f), bool)
    for harmonic in np.arange(freq, SR / 2, freq):
        near |= np.abs(f - harmonic) <= 6.0
    near |= f <= 6.0  # DC
    audible = f <= 20000.0
    return float(10 * np.log10(power[~near & audible].sum() / power[audible].sum()))


def test_a_high_pitched_laser_aliases_below_minus_50_db():
    worst = {}
    for freq in (2000.0, 3530.0, 5000.0):  # a laser starts as high as 3.5 kHz
        worst[f"saw {freq:g}"] = _alias_db(sfxr.SAW, freq)
        worst[f"square {freq:g}"] = _alias_db(sfxr.SQUARE, freq)
        worst[f"pulse 0.1 {freq:g}"] = _alias_db(sfxr.SQUARE, freq, 0.1)
    report("sfx alias energy (dB)", {k: round(v, 1) for k, v in worst.items()})
    assert max(worst.values()) < -50.0


# The budget weights are measured on the macOS arm64 target; other CPUs cost voices differently.
@pytest.mark.skipif(sys.platform != "darwin", reason="budget weights are macOS arm64 measurements")
@pytest.mark.perf
@pytest.mark.slow
def test_a_pluck_and_an_sfx_cost_no_more_than_their_budget_weights():
    """Render time per voice over an analog Synth voice's: the lowest of seven
    interleaved rounds, within 15% of the budget weight for the noise that remains."""

    def per_voice(make, start) -> float:
        instruments = [make() for _ in range(8)]
        for i in instruments:
            i.volume = 0.1
            start(i)
        render(0.01)
        n = int((voices[:, V_ACTIVE] != 0.0).sum())
        t = time.perf_counter()
        render(0.2)
        elapsed = (time.perf_counter() - t) / n
        for i in instruments:
            i.note_off()
        del instruments
        voices[:, V_ACTIVE] = 0.0
        return elapsed

    def long_sfx(sfx):
        for name, value in sfxr.generate("laser", 3).items():
            sfx.control_change(name, sfxr.WAVES[int(value)] if name == "wave" else value)
        sfx.sustain = 5.0  # the laser's parameters, held for the measurement
        sfx.cutoff = 4000.0
        sfx.cutoff_sweep = 0.1  # a sweeping low-pass: the dearest path
        sfx.hp_sweep = 0.1
        sfx.phaser_delay = 1.0
        sfx.vibrato_depth = 1.0
        sfx.hit()

    rounds = []
    for _ in range(7):
        synth = per_voice(kiln.Synth, lambda s: s.note_on(110.0))
        pluck = per_voice(kiln.Pluck, lambda p: p.note_on(110.0))
        sound = per_voice(kiln.Sfx, long_sfx)
        rounds.append([pluck / synth, sound / synth])
    costs = np.min(np.array(rounds), axis=0)
    weights = (delay.PLUCK_COST, sfxr.COST)
    report("pluck, sfx voice cost in analog voices; budget weights", (np.round(costs, 3), weights))
    assert np.all(costs <= 1.15 * np.array(weights))


@pytest.mark.gpu
@pytest.mark.slow
def test_the_sfx_example_plucks_its_bouncing_balls_and_plays_its_sounds():
    import importlib.util
    from pathlib import Path

    from kiln.testing import KeyPress, MouseMove, MousePress, MouseRelease, render_frames

    examples = Path(__file__).resolve().parent.parent / "examples"
    sys.path.insert(0, str(examples))
    try:
        spec = importlib.util.spec_from_file_location("ex13", examples / "13_sfx.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(examples))
    app = module.SfxExample()
    audio = []

    def on_frame(_):
        audio.append(render(1 / 60)[:, 0])

    events = [
        (10, MousePress(x=300, y=200)),  # empty space: a new ball, "jump"
        (11, MouseRelease()),
        (40, MouseMove(700, 220)),
        (60, KeyPress(ord(" "))),  # the laser
    ]
    pixels = render_frames(app, frames=120, size=(1024, 768), events=events, on_frame=on_frame)
    assert pixels[..., :3].any()
    assert app.plucks >= 3  # two seconds of bounces
    assert len(app.balls) >= len(module.BALLS)  # one more, unless the laser popped some
    sound = np.concatenate(audio).astype(np.float64)
    assert np.abs(sound).max() > 0.05
    assert np.abs(sound).max() <= 10 ** (-1 / 20)  # the limiter's ceiling: no clipping
    del app
