"""Drum synths: the gates, measured offline."""

import sys
import time

import numpy as np
import pytest

import kiln
from kiln.sound import _shared
from kiln.sound._shared import H_ADMIT_WAITS, H_BUDGET_FADES, V_ACTIVE, V_GEN, VOICE_W
from kiln.sound.dsp import drums
from kiln.sound.offline import render

SR = 48000
BUFFER = 256
block = _shared.block
voices = block[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(-1, VOICE_W)
DRUMS = (
    kiln.Kick,
    kiln.Snare,
    kiln.Clap,
    kiln.HiHat,
    kiln.Tom,
    kiln.Rimshot,
    kiln.Cowbell,
    kiln.Cymbal,
)


def report(label, value):
    print(f"\n  {label}: {value}")


def active(instrument=None) -> int:
    mine = voices[:, V_ACTIVE] != 0.0
    if instrument is not None:
        mine &= voices[:, V_GEN] == instrument._gen
    return int(mine.sum())


def hit(drum, seconds: float, velocity: float = 1.0) -> np.ndarray:
    """One hit of ``drum`` from the start of a buffer, ``seconds`` long, as float64.

    The master limiter's lookahead delays the output; the hit is taken from its first sample.
    """
    latency = round(kiln.master.limiter.lookahead * SR)
    drum.hit(velocity)
    return render(seconds + latency / SR)[latency:, 0].astype(np.float64)


def analytic(x: np.ndarray) -> np.ndarray:
    """The analytic signal (Hilbert transform through the FFT)."""
    n = len(x)
    spectrum = np.fft.fft(x)
    h = np.zeros(n)
    h[0] = 1.0
    h[1 : (n + 1) // 2] = 2.0
    if n % 2 == 0:
        h[n // 2] = 1.0
    return np.fft.ifft(spectrum * h)


def smooth(x: np.ndarray, n: int) -> np.ndarray:
    return np.convolve(x, np.ones(n) / n, mode="same")


def centroid(x: np.ndarray) -> float:
    power = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return float(np.sum(f * power) / np.sum(power))


def rms_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(x * x) + 1e-30))


def zero_crossing_pitch(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(times, Hz): each half cycle's frequency, at its middle, from interpolated crossings."""
    i = np.flatnonzero(np.signbit(x[:-1]) != np.signbit(x[1:]))
    t = (i + x[i] / (x[i] - x[i + 1])) / SR
    t = np.concatenate([[0.0], t])  # the resonator starts at 0, rising
    return 0.5 * (t[:-1] + t[1:]), 0.5 / np.diff(t)


def test_the_kicks_pitch_falls_from_tune_times_drop_to_tune_within_drop_time():
    for tune, drop, drop_time in ((50.0, 4.0, 0.2), (60.0, 3.0, 0.3), (45.0, 6.0, 0.15)):
        kick = kiln.Kick()
        kick.tune, kick.drop, kick.drop_time = tune, drop, drop_time
        kick.click = 0.0
        x = hit(kick, drop_time + 0.3)
        t, f = zero_crossing_pitch(x)
        landed = t[np.argmax(f <= tune * 1.03)]
        after = f[t > 1.1 * drop_time]
        report(
            f"kick {tune:g} Hz x{drop:g} over {drop_time:g} s: first half cycle (Hz), "
            "lands within 3% at (s), pitch after (Hz)",
            (f[0], landed, (after.min(), after.max())),
        )
        # The first half cycle averages the first few ms of the fall: within 3%.
        assert f[0] == pytest.approx(tune * drop, rel=0.03)
        assert landed == pytest.approx(drop_time, rel=0.1)
        assert np.all(np.abs(after / tune - 1.0) < 0.03)
        del kick
        render(0.5)


def t60_fit(x: np.ndarray, decay: float) -> float:
    """The -60 dB time of a decaying hit, as reverberation time is measured (ISO 3382):
    the log envelope's slope, fitted from 30 ms (past the click and the analytic
    envelope's start-up) to 80% of ``decay``, extrapolated to -60 dB."""
    db = 20 * np.log10(np.abs(analytic(x)) + 1e-30)
    t = np.arange(len(x)) / SR
    fit = (t > 0.03) & (t < 0.8 * decay)
    return float(-60.0 / np.polyfit(t[fit], db[fit], 1)[0])


@pytest.mark.parametrize("cls", (kiln.Kick, kiln.Tom), ids=lambda c: c.__name__)
def test_the_kicks_minus_60_db_decay_is_its_decay(cls):
    """Every hit within +-10% of ``decay``, centred on it (within 2.5% over four hits).

    The hit's own decay varies by +-3% on purpose; the fit matches it within 1%, so
    the click and the pitch drop leave the decay as set.
    """
    for decay in (0.3, 0.5, 1.5):
        drum = cls()
        drum.decay = decay
        ratios = []
        for _ in range(4):
            drum.hit()
            first = render(BUFFER / SR)[:, 0]
            mine = (voices[:, V_ACTIVE] != 0) & (voices[:, V_GEN] == drum._gen)
            r = float(voices[mine, _shared.V_STATE + drums.X + drums.K_R][0])
            own = -3.0 / (np.log10(r) * SR)  # this hit's decay, after its variation
            rest = render(decay + 0.4)[:, 0]
            t60 = t60_fit(np.concatenate([first, rest]).astype(np.float64), decay)
            assert t60 == pytest.approx(own, rel=0.01)
            ratios.append(t60 / decay)
        report(f"{cls.__name__} decay {decay} s: -60 dB time / decay, four hits", ratios)
        assert np.all(np.abs(np.array(ratios) - 1.0) < 0.1)
        assert np.mean(ratios) == pytest.approx(1.0, abs=0.025)
        del drum
        render(0.5)


def test_the_snares_tonal_peaks_sit_at_its_two_resonators():
    snare = kiln.Snare()
    snare.snappy = 0.0
    x = hit(snare, 1.0)
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    peaks = []
    for low, high in ((100, 260), (260, 500)):
        band = (f > low) & (f < high)
        peaks.append(float(f[band][np.argmax(power[band])]))
    report("snare: tonal peaks (Hz), expected", (peaks, (180.0, 180.0 * drums.SNARE_RATIO)))
    assert peaks[0] == pytest.approx(180.0, rel=0.02)
    assert peaks[1] == pytest.approx(180.0 * drums.SNARE_RATIO, rel=0.02)


def test_the_clap_strikes_three_or_four_times_8_to_12_ms_apart():
    for _ in range(5):  # the spacing varies a little from hit to hit
        clap = kiln.Clap()
        x = hit(clap, 0.3)
        x = np.concatenate([np.zeros(200), x])  # silence before the hit
        energy = smooth(x * x, 48)  # 1 ms
        # An onset: the energy is 50 times what it was 1.5 ms before; one per 5 ms.
        onsets = []
        for i in range(72, int(0.08 * SR)):
            if energy[i] > 50 * energy[i - 72] + 1e-12 and energy[i] > 0.02 * energy.max():
                if not onsets or i - onsets[-1] > 0.005 * SR:
                    onsets.append(i)
        gaps = np.diff(onsets) / SR * 1e3
        report("clap: onsets (ms), gaps (ms)", (np.array(onsets) / SR * 1e3, gaps))
        assert 3 <= len(onsets) <= 4
        assert np.all((gaps >= 8.0) & (gaps <= 12.0))
        del clap
        render(0.3)


def test_the_hats_energy_is_above_5_khz():
    for open_hat in (False, True):
        hat = kiln.HiHat(open=open_hat)
        x = hit(hat, 1.0)
        power = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / SR)
        share = power[f > 5000].sum() / power.sum()
        report(f"hi-hat open={open_hat}: share of energy above 5 kHz", share)
        assert share >= 0.9


def _alias_db(cymbal: bool, tune: float) -> float:
    """The metallic source of a hat (or cymbal), held at full level: audible alias energy, dB.

    The voice's own code (``drums.start``, ``drums.render``) with the envelopes held at
    1, so every partial is a steady line: energy away from the odd harmonics of the six
    squares, relative to all of it, through a 4-term Blackman-Harris window (-92 dB
    sidelobes), over one second, up to 20 kHz. (Between 22 and 24 kHz the final
    half-band's transition lets some of the band above 24 kHz fold back: inaudible.)
    """
    model = drums.CYMBAL if cymbal else drums.HIHAT
    n = SR
    st = np.zeros(drums.SLOTS + n)
    drums.start(st, 0, model, float(SR), 12345, 0.0, tune, 1.0, 1.0, 0.5, 0, 0, 0, 0, 0, 1.0)
    x0 = drums.X
    st[x0 + drums.M_D] = 1.0
    st[x0 + drums.M_D2] = 1.0
    bus = drums.SLOTS
    drums.render(st, 0, bus, 2048, 1.0, 1.0)  # past the filters' start-up
    st[bus:] = 0.0
    drums.render(st, 0, bus, n, 1.0, 1.0)
    y = st[bus:]
    t = np.arange(n) / n
    w = 0.35875 - 0.48829 * np.cos(2 * np.pi * t) + 0.14128 * np.cos(4 * np.pi * t)
    w -= 0.01168 * np.cos(6 * np.pi * t)
    power = np.abs(np.fft.rfft(y * w)) ** 2
    f = np.fft.rfftfreq(n, 1 / SR)
    near = np.zeros(len(f), bool)
    for i in range(6):
        f0 = st[x0 + drums.M_DT + i] * 4 * SR
        for harmonic in np.arange(f0, SR / 2, 2 * f0):
            near |= np.abs(f - harmonic) <= 6.0
    audible = f <= 20000.0
    return float(10 * np.log10(power[~near & audible].sum() / power[audible].sum()))


def test_the_metallic_bank_aliases_below_minus_50_db():
    worst = []
    for cymbal in (False, True):
        for tune in (205.3, 410.6):
            worst.append(_alias_db(cymbal, tune))
    report("metallic bank alias energy (dB): hat, hat x2, cymbal, cymbal x2", worst)
    assert max(worst) < -50


def test_a_closed_hat_silences_a_ringing_open_hat_within_5_ms():
    opened = kiln.HiHat(open=True)
    closed = kiln.HiHat()
    closed.volume = 0.0  # what is left is the open hat
    ringing = hit(opened, 0.1)
    assert np.abs(ringing[-480:]).max() > 1e-3 and active(opened) == 1
    closed.hit()
    after = render(0.05)[:, 0]
    tail = np.abs(after[int(0.005 * SR) :]).max()
    report(
        "open hat after a closed hit: level before, after 5 ms",
        (
            np.abs(ringing[-480:]).max(),
            tail,
        ),
    )
    assert tail == 0.0 and active(opened) == 0
    # An open hat does not choke itself through the group, and other drums never choke.
    opened.hit()
    kick = kiln.Kick()
    kick.hit()
    render(0.05)
    assert active(opened) == 1 and active(kick) == 1


@pytest.mark.parametrize("cls", DRUMS, ids=lambda c: c.__name__)
def test_an_accent_is_louder_and_brighter(cls):
    """Velocity 1 against 0.5, over ten hits each: level and spectral centroid both rise."""
    drum = cls()
    soft = [hit(drum, 0.5, 0.5) for _ in range(10)]
    hard = [hit(drum, 0.5, 1.0) for _ in range(10)]
    level = np.mean([rms_db(x) for x in hard]) - np.mean([rms_db(x) for x in soft])
    bright = np.mean([centroid(x) for x in hard]) / np.mean([centroid(x) for x in soft])
    report(f"{cls.__name__}: accent level (dB), centroid ratio", (level, bright))
    assert level > 3.0 and bright > 1.03


@pytest.mark.parametrize(
    "make",
    (kiln.Kick, kiln.Snare, lambda: kiln.HiHat(open=True), kiln.Cymbal, kiln.HiHat),
    ids=("Kick", "Snare", "OpenHiHat", "Cymbal", "ClosedHiHat"),
)
def test_100_hits_vary_but_stay_within_1_db(make):
    """Not bit-identical, and within +-1 dB (RMS).

    The closed hat is the exception, by design: its six oscillators run free between
    hits, as on the 808, and over its 70 ms the phases they meet each other at swing
    its level by up to about 1.8 dB (standard deviation about 0.5 dB; over 2000 hits
    the spread was -1.74 to +1.78 dB). It is held to +-2 dB.

    The phases, like every other per-hit random draw, follow from the stream clock and
    the note counter at the hit. The test starts both from fixed values, so the 100 hits
    are the same 100 hits on every run, wherever the tests before it left the clock: a
    spread that passes passes always, and one that fails is a change in the sound.
    """
    block = _shared.block
    saved = block[_shared.H_FRAMES], block[_shared.H_NOTES_ON]
    block[_shared.H_FRAMES], block[_shared.H_NOTES_ON] = 0.0, 0.0
    try:
        drum = make()
        closed = isinstance(drum, kiln.HiHat) and not drum.open
        hits = [hit(drum, 0.25 if isinstance(drum, kiln.HiHat) else 0.6) for _ in range(100)]
    finally:
        block[_shared.H_FRAMES], block[_shared.H_NOTES_ON] = saved
    levels = np.array([rms_db(x) for x in hits])
    spread = levels - np.median(levels)
    identical = sum(np.array_equal(hits[0], x) for x in hits[1:])
    report(
        f"{type(drum).__name__} open={getattr(drum, 'open', None)}: 100 hits, level spread"
        " (dB), standard deviation, identical to the first",
        ((spread.min(), spread.max()), spread.std(), identical),
    )
    assert identical == 0
    assert np.all(np.abs(spread) <= (2.0 if closed else 1.0))


def test_drums_are_one_shots_that_note_off_cannot_stop():
    snare = kiln.Snare()
    snare.hit()
    render(BUFFER / SR)
    snare.note_off()
    x = render(0.1)[:, 0]
    assert active(snare) == 1 and np.abs(x[-480:]).max() > 1e-3
    render(1.0)
    assert active(snare) == 0  # it stopped on its own


def test_hit_is_note_on_at_the_tune():
    tom = kiln.Tom()
    tom.tune = 150.0
    tom.drop = 1.0
    tom.click = 0.0
    tom.tone = 0.0
    x = hit(tom, 0.5)
    tom.note_on(300.0)
    y = render(0.5)[:, 0]
    pitch = []
    for z in (x, y):
        power = np.abs(np.fft.rfft(z * np.hanning(len(z)))) ** 2
        pitch.append(float(np.fft.rfftfreq(len(z), 1 / SR)[np.argmax(power)]))
    report("tom: hit() and note_on(300) pitches (Hz)", pitch)
    assert pitch[0] == pytest.approx(150.0, rel=0.02)
    assert pitch[1] == pytest.approx(300.0, rel=0.02)


def test_a_new_hit_chokes_the_last_beyond_polyphony():
    cymbal = kiln.Cymbal()
    cymbal.decay = 0.5
    cymbal.hit()
    render(0.1)
    cymbal.hit()
    render(0.1)
    assert active(cymbal) == 1
    cymbal.polyphony = 3
    for _ in range(3):
        cymbal.hit()
        render(0.05)
    assert active(cymbal) == 3


def test_a_whole_kit_on_one_step_fits_beside_a_full_pad():
    """Eight drums at once on top of 16 pad voices: no note waits, nothing is faded."""
    kit = [cls() for cls in DRUMS]
    pad = kiln.Synth(polyphony=16)
    pad.volume = 0.0
    try:
        for k in range(16):
            pad.note_on(110 * 2 ** (k / 12))
        render(0.05)
        waits, fades = block[H_ADMIT_WAITS], block[H_BUDGET_FADES]
        for drum in kit:
            drum.hit()
        render(BUFFER / SR)
        sounding = [active(drum) for drum in kit]
        report(
            "kit on a step beside 16 pad voices: kit voices, pad voices, waits, fades",
            (
                sum(sounding),
                active(pad),
                block[H_ADMIT_WAITS] - waits,
                block[H_BUDGET_FADES] - fades,
            ),
        )
        assert sounding == [1] * 8 and active(pad) == 16
        assert block[H_ADMIT_WAITS] == waits and block[H_BUDGET_FADES] == fades
    finally:
        pad.note_off()
        render(0.3)


def test_a_beat_and_a_chord_together_do_not_clip():
    """Kick, clap and closed hat on one step over an Am7 chord, default volumes."""
    kit = [kiln.Kick(), kiln.Clap(), kiln.HiHat()]
    everything = [cls() for cls in DRUMS]
    chord = []
    for freq in (220.0, 261.63, 329.63, 392.0):
        s = kiln.Synth()
        s.note_on(freq)
        chord.append(s)
    try:
        render(0.05)
        peaks = []
        for drums_on_step in (kit, everything):
            for drum in drums_on_step:
                drum.hit()
            peaks.append(20 * np.log10(np.abs(render(0.5)[:, 0]).max()))
            render(1.5)
        report("peak (dBFS): kick + clap + hat over Am7; all eight drums over it", peaks)
        assert peaks[0] < -1.0  # headroom left; all eight at once is the master limiter's job
    finally:
        for s in chord:
            s.note_off()
        render(0.3)


# The budget weights are measured on the macOS arm64 target; other CPUs cost drums differently.
@pytest.mark.skipif(sys.platform != "darwin", reason="budget weights are macOS arm64 measurements")
@pytest.mark.perf
@pytest.mark.slow
def test_a_drum_voice_costs_no_more_than_its_budget_weight():
    """Each drum's render time per voice over an analog Synth voice's: the lowest of
    seven interleaved rounds (a busy machine only ever makes a round slower), within
    15 % of the budget weight for the noise that remains."""

    def per_voice(make) -> float:
        instruments = [make() for _ in range(8)]
        for i in instruments:
            i.volume = 0.1
            if isinstance(i, kiln.Synth):
                i.note_on(110.0)
            else:
                i.decay = type(i).decay.high  # keep every hit ringing
                i.hit()
        render(0.01)
        n = active()
        t = time.perf_counter()
        render(0.2)
        elapsed = (time.perf_counter() - t) / n
        for i in instruments:
            i.note_off()
        del instruments
        voices[:, V_ACTIVE] = 0.0  # stop the long tails at once
        return elapsed

    rounds = []
    for _ in range(7):
        synth = per_voice(kiln.Synth)
        rounds.append([per_voice(cls) / synth for cls in DRUMS])
    costs = np.min(np.array(rounds), axis=0)
    weights = dict(zip((cls.__name__ for cls in DRUMS), drums.COST, strict=True))
    measured = {cls.__name__: round(float(c), 3) for cls, c in zip(DRUMS, costs, strict=True)}
    report("drum voice cost, in analog voices; budget weight", (measured, weights))
    assert np.all(costs <= 1.15 * np.array(drums.COST))


def test_a_closed_hat_lands_on_its_sample_in_a_saturated_budget():
    """With new synth notes waiting for room, a closed hat still starts on its sample and
    chokes the open hat there, including an open hat struck on that same sample."""
    from kiln.sound._events import sample_time

    for _ in range(100):  # silence first: an earlier test's long tail would sound here
        if not active():
            break
        render(0.1)
    pad = kiln.Synth(polyphony=16), kiln.Synth(polyphony=16)
    burst = [kiln.Synth(polyphony=4) for _ in range(6)]
    opened, closed = kiln.HiHat(open=True), kiln.HiHat()
    opened.volume = 0.0  # what is heard is the closed hat alone
    closed.volume = 1.0
    try:
        for s in pad + tuple(burst):
            s.volume = 0.0
        for same_sample in (False, True):
            for i, s in enumerate(pad):  # 24 held notes (the last round's budget took some)
                s.note_off()
                for k in range(12):
                    s.note_on(100.0 + 10 * k + 200 * i)
            render(0.05)
            if not same_sample:
                opened.hit()
                render(0.05)
            waits = block[H_ADMIT_WAITS]
            for i, s in enumerate(burst):  # 24 new notes: some must wait
                for k in range(4):
                    s.note_on(500.0 + 10 * k + 50 * i)
            at = sample_time(block) + 100
            if same_sample:
                opened._note_on_at(at, opened.tune, 1.0)
            closed._note_on_at(at, closed.tune, 1.0)
            x = render(BUFFER / SR)[:, 0]
            # The hat's voice started on sample 100: it has rendered the buffer's last 156
            # samples (a sum of six squares can be exactly 0 for a few samples, so the
            # first non-zero output sample is not the onset).
            mine = (voices[:, V_ACTIVE] != 0) & (voices[:, V_GEN] == closed._gen)
            age = float(voices[mine, _shared.V_AGE][0]) if mine.any() else -1.0
            report(
                f"saturated, open hat on the same sample {same_sample}: hat age, waits",
                (age, block[H_ADMIT_WAITS] - waits),
            )
            assert block[H_ADMIT_WAITS] > waits  # the budget really was full
            assert age == pytest.approx(BUFFER - 100, abs=0.5)
            assert not np.any(x[:100]) and np.any(x[100:])
            render(0.01)
            assert active(opened) == 0  # choked at 100, gone 3 ms later
            for s in burst:
                s.note_off()
            render(0.3)
    finally:
        for s in pad + tuple(burst):
            s.note_off()
        render(0.3)


def test_a_waiting_note_releases_nothing_until_it_starts():
    """A Synth(polyphony=4) holding 4 notes: its 5th note waits for room, and its oldest
    note stays held until the 5th really starts."""
    pad = [kiln.Synth(polyphony=16), kiln.Synth(polyphony=16)]
    synth = kiln.Synth(polyphony=4)
    burst = [kiln.Synth(polyphony=4) for _ in range(2)]
    try:
        for s in pad + [synth] + burst:
            s.volume = 0.0
        for i, s in enumerate(pad):
            for k in range(10):
                s.note_on(100.0 + 10 * k + 200 * i)
        render(0.05)
        for k in range(4):  # the newest 4 of 24: the budget fades the pad first
            synth.note_on(600.0 + 20 * k)
        render(0.05)
        for i, s in enumerate(burst):  # 8 fresh: the budget is full
            for k in range(4):
                s.note_on(900.0 + 10 * k + 50 * i)
        waits = block[H_ADMIT_WAITS]
        synth.note_on(700.0)
        render(BUFFER / SR)
        mine = (voices[:, V_ACTIVE] != 0) & (voices[:, V_GEN] == synth._gen)
        held = sorted(voices[mine & (voices[:, _shared.V_GATE] > 0), _shared.V_FREQ].tolist())
        report("while the 5th note waits: held", held)
        assert block[H_ADMIT_WAITS] > waits
        assert held == [600.0, 620.0, 640.0, 660.0]  # nothing released early
        for _ in range(4):
            render(BUFFER / SR)
        mine = (voices[:, V_ACTIVE] != 0) & (voices[:, V_GEN] == synth._gen)
        held = sorted(voices[mine & (voices[:, _shared.V_GATE] > 0), _shared.V_FREQ].tolist())
        report("once it starts: held", held)
        assert held == [620.0, 640.0, 660.0, 700.0]
    finally:
        for s in pad + [synth] + burst:
            s.note_off()
        render(0.3)


def test_drums_on_24_held_notes_fade_none_of_them():
    pad = [kiln.Synth(polyphony=16), kiln.Synth(polyphony=16)]
    try:
        for i, s in enumerate(pad):
            s.volume = 0.0
            for k in range(12):
                s.note_on(100.0 + 10 * k + 200 * i)
        render(0.05)
        fades = block[H_BUDGET_FADES]
        kick, hat = kiln.Kick(), kiln.HiHat()
        kick.hit()
        hat.hit()
        render(0.1)
        held = int(((voices[:, V_ACTIVE] != 0) & (voices[:, _shared.V_GATE] > 0)).sum())
        report(
            "24 held notes plus a kick and a hat: fades, held",
            (
                block[H_BUDGET_FADES] - fades,
                held,
            ),
        )
        assert block[H_BUDGET_FADES] == fades and held == 24
    finally:
        for s in pad:
            s.note_off()
        render(0.3)


def test_a_sequencer_plays_a_drum_at_its_tune_on_the_step():
    """``Sequencer.pattern`` plays a drum at its ``tune`` (like ``hit``), sends it no
    ``note_off``, and starts it on the step's sample."""
    from kiln.sound._shared import H_EV_WRITE

    tom = kiln.Tom()
    tom.tune, tom.drop, tom.click, tom.tone = 150.0, 1.0, 0.0, 0.0
    seq = kiln.Sequencer(bpm=120)
    seq.pattern(tom, "x...")
    written = block[H_EV_WRITE]
    seq.start()
    x = render(0.4)[:, 0].astype(np.float64)  # the first beat; the next is at 0.5 s
    seq.stop()
    events = block[H_EV_WRITE] - written
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    pitch = float(np.fft.rfftfreq(len(x), 1 / SR)[np.argmax(power)])
    report("sequenced tom: pitch (Hz), events in its first beat", (pitch, events))
    assert pitch == pytest.approx(150.0, rel=0.02)
    assert events == 1  # one hit, no note_off
    render(1.0)
