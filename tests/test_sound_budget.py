"""The sounding-voice budget: caps, admission, the click-free fade, early stops (offline)."""

import time

import numpy as np
import pytest
from _overload import inconclusive_if_overloaded

import kiln
from kiln.sound import _shared
from kiln.sound._shared import (
    H_ADMIT_WAITS,
    H_BUDGET_FADES,
    H_FRAMES,
    H_NOTES_ON,
    SOUNDING_MAX,
    SOUNDING_PER_INSTRUMENT,
    V_ACTIVE,
    V_GEN,
    VOICE_W,
)
from kiln.sound.offline import render

SR = 48000
BUFFER = 256
block = _shared.block
voices = block[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(-1, VOICE_W)


def report(label, value):
    print(f"\n  {label}: {value}")


def active(synth=None) -> int:
    mine = voices[:, V_ACTIVE] != 0.0
    if synth is not None:
        mine &= voices[:, V_GEN] == synth._gen
    return int(mine.sum())


def sounding() -> int:
    """Active voices that the budget has not asked to fade out."""
    from kiln.sound._kernel import S_FADE

    fading = (voices[:, _shared.V_KIND] == _shared.KIND_ANALOG) & (
        voices[:, _shared.V_STATE + S_FADE] != 0.0
    )
    return int(((voices[:, V_ACTIVE] != 0.0) & ~fading).sum())


def silent_pad(notes: int, instruments: int = 2) -> list:
    """``instruments`` silent Synths holding ``notes`` notes in all (they count, unheard)."""
    synths = []
    for i in range(instruments):
        s = kiln.Synth(polyphony=SOUNDING_PER_INSTRUMENT)
        s.volume = 0.0
        for k in range(notes // instruments):
            s.note_on(200.0 + 10 * (k + 20 * i))
        synths.append(s)
    return synths


def let_go(synths) -> None:
    for s in synths:
        s.note_off()
    render(0.1)


def hf_db(x: np.ndarray, reference: np.ndarray) -> float:
    """Energy above 5 kHz in ``x`` (Hann window), dB relative to ``reference``'s total."""
    w = np.hanning(len(x))
    spectrum = np.abs(np.fft.rfft(x * w)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    total = np.sum((reference * w) ** 2)
    return float(10 * np.log10(spectrum[f > 5000].sum() / total + 1e-30))


def test_polyphony_is_clamped_to_the_per_instrument_cap():
    assert SOUNDING_PER_INSTRUMENT == 16 and SOUNDING_MAX == 24
    synth = kiln.Synth(polyphony=64)
    assert synth.polyphony == 16
    synth.polyphony = 3
    assert synth.polyphony == 3
    for k in range(20):
        synth.polyphony = 16
        synth.note_on(110 * 2 ** (k / 12))
    render(0.2)
    report("voices held after 20 notes on Synth(polyphony=64)", active(synth))
    assert active(synth) <= 16
    synth.note_off()
    render(0.3)


def test_a_held_note_stolen_by_the_budget_fades_without_a_click():
    """The budget's raised-cosine fade keeps energy above 5 kHz under -50 dB.

    A sine patch, so the steady note has no energy up there and anything above 5 kHz in
    the fade window is the fade's own click (a 2 ms exponential cut measured -27 dB).
    """
    for f0 in (55.0, 110.0, 440.0):
        loud = kiln.Synth()
        loud.volume = 1.0
        loud.osc1_wave = "sine"
        loud.osc2_level = 0.0
        loud.note_on(f0)
        steady = render(0.3)[:, 0].astype(np.float64)
        fades = block[H_BUDGET_FADES]
        pad = silent_pad(SOUNDING_MAX)  # 25 sounding: the oldest held note (loud) goes
        after = render(0.05)[:, 0].astype(np.float64)
        assert block[H_BUDGET_FADES] - fades == 1  # the counter counts the fade
        assert active(loud) == 0 and np.abs(after[400:]).max() == 0.0
        n = 1024
        both = np.concatenate([steady, after])
        fade_db = hf_db(both[len(steady) - n // 2 : len(steady) + n // 2], steady[-n:])
        steady_db = hf_db(steady[-n:], steady[-n:])
        report(f"{f0:g} Hz: energy above 5 kHz, fade vs steady (dB)", (fade_db, steady_db))
        assert fade_db < -50
        let_go(pad)
        del loud


def test_a_released_note_stops_when_it_falls_below_minus_90_dbfs():
    synth = kiln.Synth()
    synth.release = 1.0
    synth.note_on(220)
    render(0.2)
    synth.note_off()
    blocks = []
    stopped = None
    for b in range(int(1.2 * SR / BUFFER)):
        blocks.append(render(BUFFER / SR)[:, 0])
        if active(synth) == 0:
            stopped = (b + 1) * BUFFER / SR
            break
    tail = np.concatenate(blocks)
    last = np.flatnonzero(tail)[-1]
    report(
        "a 1 s release stops after (s), its last sample (dBFS)",
        (
            stopped,
            20 * np.log10(abs(tail[last])),
        ),
    )
    # Volume 0.5: -90 dBFS is about -68 dB on the envelope, 83% of the way through.
    assert stopped is not None and 0.75 < stopped < 0.9
    assert abs(tail[last]) < 10 ** (-80 / 20)


def test_a_burst_across_many_instruments_waits_for_room():
    """80 new notes on 20 instruments, with 24 voices sounding: never more than 32 at once."""
    from kiln.sound._kernel import ADMIT_SLACK

    pad = silent_pad(SOUNDING_MAX)
    render(0.05)
    assert sounding() == SOUNDING_MAX
    burst = [kiln.Synth(polyphony=4) for _ in range(20)]
    notes = block[H_NOTES_ON]
    waits = block[H_ADMIT_WAITS]
    for i, s in enumerate(burst):
        s.volume = 0.0
        for k in range(4):
            s.note_on(300.0 + 10 * i + k)
    most = 0
    buffers = 0
    while block[H_NOTES_ON] - notes < 80 and buffers < 40:
        render(BUFFER / SR)
        buffers += 1
        most = max(most, active())
    report(
        "burst: buffers to start 80 notes, most voices rendered, admission waits",
        (buffers, most, block[H_ADMIT_WAITS] - waits),
    )
    assert block[H_NOTES_ON] - notes == 80  # every note started: none dropped
    assert most <= SOUNDING_MAX + ADMIT_SLACK
    assert buffers <= 25 and block[H_ADMIT_WAITS] > waits
    render(0.05)
    assert sounding() <= SOUNDING_MAX
    let_go(burst + pad)


@pytest.mark.perf
def test_a_burst_buffer_costs_little_more_than_a_full_one():
    """Before admission, 80 fresh voices on top of 24 cost about 4x a full buffer."""
    burst = [kiln.Synth(polyphony=4) for _ in range(20)]
    for s in burst:
        s.volume = 0.0
    full = []
    burst_times = []
    for trial in range(5):
        pad = silent_pad(SOUNDING_MAX)
        render(0.05)
        t = time.perf_counter()
        render(BUFFER / SR)
        full.append(time.perf_counter() - t)
        for i, s in enumerate(burst):
            for k in range(4):
                s.note_on(300.0 + 10 * i + k + trial)
        t = time.perf_counter()
        render(BUFFER / SR)
        burst_times.append(time.perf_counter() - t)
        let_go(burst + pad)
        del pad
        render(0.1)
    report(
        "full buffer vs burst buffer, best of 5 (ms)",
        (
            min(full) * 1e3,
            min(burst_times) * 1e3,
        ),
    )
    assert min(burst_times) < 1.6 * min(full)


def _chunked_render(split: bool, clock: float, move_cutoff: bool) -> np.ndarray:
    """A mono note with glide, a retune, maybe a cutoff move, and a release, from ``clock``.

    With ``split``, 20 note_offs that match nothing land at distinct samples of every
    buffer, cutting it into 21 chunks.
    """
    block[H_FRAMES] = clock
    synth = kiln.Synth(polyphony=1)
    synth.glide = 0.05
    synth.release = 0.2
    out = []
    for step in range(4):
        if step == 0:
            synth.note_on(220)
        elif step == 1:
            synth.note_on(330)
        elif step == 2 and move_cutoff:
            synth.cutoff = 800
        elif step == 3:
            synth.note_off()
        if split:
            start = block[H_FRAMES]
            for b in range(10):
                for k in range(1, 21):
                    synth._note_off_at(start + b * BUFFER + 12 * k, 5000.0)
        out.append(render(10 * BUFFER / SR)[:, 0])
    render(0.3)
    assert active(synth) == 0
    return np.concatenate(out)


def test_a_buffer_split_by_events_renders_the_same():
    """Bit-identical; after a control move, within -160 dB.

    A glided control snaps to its target once within 1e-9 of it, at the end of a chunk,
    so with more chunks it snaps a few samples sooner.
    """
    for move_cutoff in (False, True):
        clock = block[H_FRAMES] + 10 * SR  # both renders start on one sample: same seeds
        plain = _chunked_render(False, clock, move_cutoff)
        split = _chunked_render(True, clock, move_cutoff)
        diff = float(np.abs(split - plain).max())
        report(f"chunked vs plain, cutoff move {move_cutoff}: max difference", diff)
        assert np.abs(plain).max() > 0.01
        assert diff == 0.0 if not move_cutoff else diff < 1e-8


@pytest.mark.perf
def test_the_mix_stays_cheap_with_200_events_in_a_buffer():
    """24 voices and 200 events at distinct samples: the budget runs per chunk, cheaply."""
    synths = [kiln.Synth(polyphony=12) for _ in range(2)]
    for i, s in enumerate(synths):
        s.volume = 0.05
        for k in range(12):
            s.note_on(110.0 * 2 ** ((12 * i + k) / 24))
    render(0.05)
    assert sounding() == SOUNDING_MAX

    def best(split: bool) -> float:
        times = []
        for _ in range(7):
            if split:
                start = block[H_FRAMES]
                for k in range(200):
                    synths[0]._note_off_at(start + k, 5000.0)
            t = time.perf_counter()
            render(BUFFER / SR)
            times.append(time.perf_counter() - t)
        return min(times)

    plain = best(False)
    split = best(True)
    report("one buffer, 24 voices: plain vs 200 chunks (ms)", (plain * 1e3, split * 1e3))
    let_go(synths)
    # A ratio, not a time: a loaded machine slows both alike. But a thread that moves to an
    # efficiency core between the two timings does not: over the limit under load proves nothing.
    if split >= 1.5 * plain + 0.0005:
        inconclusive_if_overloaded(
            f"200 chunks {split * 1e3:.2f} ms against plain {plain * 1e3:.2f} ms"
        )
        raise AssertionError(f"{split * 1e3:.2f} ms >= 1.5 x {plain * 1e3:.2f} ms + 0.5 ms")


def test_a_chord_over_a_full_budget_takes_the_oldest_notes():
    """Am7 at volume 1 on four Synths while 22 silent notes hold: the chord sounds whole."""
    pad = silent_pad(22)
    render(0.05)
    fades = block[H_BUDGET_FADES]
    chord = []
    for freq in (220.0, 261.63, 329.63, 392.0):
        s = kiln.Synth()
        s.volume = 1.0
        s.note_on(freq)
        chord.append(s)
    audio = render(1.0)[:, 0]
    report(
        "chord over a full budget: fades, peak (dBFS)",
        (
            block[H_BUDGET_FADES] - fades,
            20 * np.log10(np.abs(audio).max()),
        ),
    )
    assert block[H_BUDGET_FADES] - fades == 2  # 26 sounding: the two oldest pad notes go
    assert all(active(s) == 1 for s in chord) and sounding() == SOUNDING_MAX
    let_go(chord + pad)
