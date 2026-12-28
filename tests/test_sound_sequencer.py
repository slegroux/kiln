"""The Sequencer: steps on their exact samples, swing, ramps, the beat clock (offline).

Onsets are read from the kernel's voice ages (``H_FRAMES - V_AGE`` while a voice
sounds), so they hold whatever the voice's DSP sounds like. The ``audio`` test plays
256 hats on the device under a busy 60 fps loop and finds their onsets in the analysis
ring.
"""

import gc
import threading
import time
import warnings

import numpy as np
import pytest
from conftest import EXAMPLES, load_example

import kiln
from kiln import _state
from kiln.sound import _kernel, _shared, effects, sequencer
from kiln.sound._events import sample_time
from kiln.sound._shared import H_FRAMES, V_ACTIVE, V_AGE, V_GATE, V_GEN, VOICE_W
from kiln.sound.offline import render
from kiln.sound.sequencer import LOOKAHEAD_S, Sequencer, note_to_freq

SR = 48000
BUFFER = 256
block = _shared.block
voices = block[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(-1, VOICE_W)


def hat() -> kiln.Synth:
    """A short, quiet blip: the simple synth these tests play."""
    synth = kiln.Synth(polyphony=4)
    synth.attack = 0.0
    synth.decay = 0.01
    synth.sustain = 0.0
    synth.release = 0.01
    synth.volume = 0.2
    return synth


def play(seconds: float, *synths) -> list[set[int]]:
    """Renders ``seconds`` buffer by buffer; returns each synth's note onsets, in samples."""
    onsets = [set() for _ in synths]
    for _ in range(int(round(seconds * SR / BUFFER))):
        render(BUFFER / SR)
        for found, synth in zip(onsets, synths, strict=True):
            mine = (voices[:, V_ACTIVE] == 1.0) & (voices[:, V_GEN] == synth._gen)
            found.update(np.round(block[H_FRAMES] - voices[mine, V_AGE]).astype(int).tolist())
    return onsets


class Recorder:
    """An instrument that writes down what the sequencer asks of it, instead of playing."""

    def __init__(self, one_shot=False):
        self.events = []
        self._ONE_SHOT = one_shot
        self.cutoff = 0.0

    def _note_on_at(self, at, freq, velocity):
        self.events.append(("on", at, round(freq, 3), velocity))

    def _note_off_at(self, at, freq, note=0.0):
        self.events.append(("off", at, round(freq, 3)))

    def _controls(self):
        return {"cutoff": None}

    def control_change(self, name, value):
        self.cutoff = value


def test_at_122_bpm_64_steps_start_on_the_grid():
    seq = Sequencer(bpm=122)
    beat, every = hat(), hat()
    seq.pattern(beat, "x...")
    seq.pattern(every, "x", gate=0.25)
    origin = sample_time(block)
    seq.start()  # offline: step 0 on this very sample
    step = 60.0 / 122.0 / 4.0 * SR
    got_beat, got_every = play(64 * step / SR, beat, every)
    seq.stop()
    grid = [origin + n * step for n in range(64)]
    assert len(got_every) == 64 and len(got_beat) == 16
    assert max(abs(a - b) for a, b in zip(sorted(got_every), grid, strict=True)) <= 1.0
    assert max(abs(a - b) for a, b in zip(sorted(got_beat), grid[::4], strict=True)) <= 1.0
    render(0.1)


def test_swing_delays_the_off_beat_steps_by_its_share_of_a_step():
    seq = Sequencer(bpm=120, swing=0.2)
    synth = hat()
    seq.pattern(synth, "x", gate=0.25)
    origin = sample_time(block)
    seq.start()
    step = 60.0 / 120.0 / 4.0 * SR
    (got,) = play(16 * step / SR, synth)
    seq.stop()
    got = sorted(got)[:16]
    expected = [origin + n * step + (0.2 * step if n % 2 else 0.0) for n in range(16)]
    assert max(abs(a - b) for a, b in zip(got, expected, strict=True)) <= 1.0
    render(0.1)


def test_a_ramp_reaches_its_end_value_on_the_bar_line():
    seq = Sequencer(bpm=140)
    synth = kiln.Synth()
    seq.ramp(synth, "cutoff", 200.0, 2000.0, bars=4)
    origin = sample_time(block)
    seq.start()
    bar_line = origin + 4 * 4 * 60.0 / 140.0 * SR
    values = []
    for _ in range(int((bar_line - origin) / BUFFER) + 8):
        render(BUFFER / SR)  # the ramp is set before each buffer, for its first sample
        values.append((block[H_FRAMES] - BUFFER, synth.cutoff))
    seq.stop()
    reached = next(at for at, value in values if value == 2000.0)
    assert abs(reached - bar_line) <= BUFFER
    cutoffs = [value for _, value in values]
    assert cutoffs == sorted(cutoffs) and cutoffs[0] == 200.0
    halfway = min(values, key=lambda v: abs(v[0] - (origin + bar_line) / 2))[1]
    assert abs(halfway - 1100.0) < 20.0
    assert synth.cutoff == 2000.0  # and it stays there


def watch_cutoff(synth, seconds: float, stall: tuple[float, float] | None = None):
    """Renders ``seconds``; returns (first sample of each buffer, synth.cutoff after it).

    ``stall=(from, to)`` (in seconds from now) is a main thread that does not ask the
    sequencer for steps then: the audio thread renders on by itself.
    """
    origin = block[H_FRAMES]
    out = np.zeros(BUFFER * 2, np.float32)
    seen = []
    for _ in range(int(round(seconds * SR / BUFFER))):
        at = (block[H_FRAMES] - origin) / SR
        if stall is not None and stall[0] <= at < stall[1]:
            now = block[H_FRAMES] / SR
            _kernel.mix(block, out, np.zeros(0, np.float32), BUFFER, now, now)
        else:
            render(BUFFER / SR)
        seen.append((block[H_FRAMES] - BUFFER, synth.cutoff))
    return seen


# Bar 9 is at 9.0 s: one stall covers its start, the other starts after it (the ramp must catch up).
@pytest.mark.parametrize("stall", [None, (8.8, 9.3), (9.5, 10.0)])
def test_a_ramp_at_a_bar_starts_on_its_first_sample_even_when_issued_early(stall):
    seq = Sequencer(bpm=240)  # a bar is 1 s
    synth = kiln.Synth()
    synth.cutoff = 1000.0
    origin = sample_time(block)
    seq.start()
    render(6.0)  # bar 6: the ramp is issued three bars before the one it starts on
    seq.ramp(synth, "cutoff", 300.0, 3000.0, bars=2, at_bar=9)
    bar_9 = origin + 9 * SR
    seen = watch_cutoff(synth, 5.2, stall=(stall[0] - 6.0, stall[1] - 6.0) if stall else None)
    seq.stop()
    moved = next((at, v) for at, v in seen if v != 1000.0)
    assert abs(moved[0] - bar_9) <= BUFFER  # the first value lands on bar 9's first buffer
    assert abs(moved[1] - 300.0) < 1.0
    assert all(v == 1000.0 for at, v in seen if at < bar_9 - BUFFER)  # not a bar early either
    assert seen[-1][1] == 3000.0  # and it ends two bars later
    render(0.1)


def test_a_ramp_queued_before_a_live_start_lands_on_its_bar(monkeypatch):
    # Live, start() puts the first step LOOKAHEAD_S ahead, so its first tick schedules no
    # step yet: a ramp queued before start() must still find its bar (it read an empty
    # step map and raised IndexError, crashing every sketch with a ramp set in setup()).
    monkeypatch.setattr(sequencer, "_live", lambda: True)
    monkeypatch.setattr(sequencer, "_warned_no_loop", True)  # no sketch here: no warning
    seq = Sequencer(bpm=240)  # a bar is 1 s
    synth = kiln.Synth()
    synth.cutoff = 1000.0
    seq.ramp(synth, "cutoff", 300.0, 3000.0, bars=1, at_bar=2)
    origin = sample_time(block) + LOOKAHEAD_S * SR  # where the live start puts step 0
    seq.start()
    seen = watch_cutoff(synth, 3.5)
    seq.stop()
    bar_2 = origin + 2 * SR
    moved = next((at, v) for at, v in seen if v != 1000.0)
    assert abs(moved[0] - bar_2) <= BUFFER  # its first value lands on bar 2's buffer
    assert abs(moved[1] - 300.0) < 1.0
    assert seen[-1][1] == 3000.0
    render(0.1)


def test_a_takeover_ramp_asked_late_is_not_overwritten_by_the_old_ramps_queued_tail():
    seq = Sequencer(bpm=137)  # bars do not fall on the 256-sample ramp grid
    synth = kiln.Synth()
    queued = []  # every control value handed to the audio thread: (sample, value)
    push = synth._control_at
    synth._control_at = lambda at, name, value: (queued.append((at, value)), push(at, name, value))
    origin = sample_time(block)
    seq.ramp(synth, "cutoff", 100.0, 500.0, bars=4, at_bar=1)
    seq.start()
    bar_3 = origin + 3 * 4 * 60.0 / 137.0 * SR
    while block[H_FRAMES] < bar_3 - 0.03 * SR:  # B is asked for 30 ms before its bar
        render(BUFFER / SR)
    seq.ramp(synth, "cutoff", 20000.0, 21000.0, bars=1, at_bar=3)
    while block[H_FRAMES] < bar_3 + 0.3 * SR:
        render(BUFFER / SR)
    seq.stop()
    # The audio thread applies events in sample order. A's tail was queued before B was
    # asked for, past B's bar: once B's first value is applied, only B's may follow.
    applied = sorted(enumerate(queued), key=lambda e: (e[1][0], e[0]))
    values = [v for _, (_, v) in applied]
    first_b = next(k for k, v in enumerate(values) if v >= 20000.0)
    assert all(v >= 20000.0 for v in values[first_b:])
    render(0.1)


def test_a_ramp_moves_volume_and_pan_too():
    # volume and pan sit before the kind's own controls in the record; timed control
    # events must reach them as well (they were dropped, so a volume ramp did nothing).
    seq = Sequencer(bpm=240)  # a bar is 1 s
    synth = kiln.Synth()
    synth.volume, synth.pan = 0.0, 0.0
    seq.ramp(synth, "volume", 0.0, 0.8, bars=1, at_bar=1)
    seq.ramp(synth, "pan", -1.0, 1.0, bars=1, at_bar=1)
    seq.start()
    render(1.5)
    halfway = synth.volume, synth.pan
    render(1.0)
    seq.stop()
    assert abs(halfway[0] - 0.4) < 0.05 and abs(halfway[1]) < 0.1
    assert synth.volume == pytest.approx(0.8) and synth.pan == pytest.approx(1.0)
    render(0.1)


def test_ramps_on_one_control_queue_and_a_later_one_takes_over_from_its_own_start():
    seq = Sequencer(bpm=240)
    synth = kiln.Synth()
    origin = sample_time(block)
    seq.ramp(synth, "cutoff", 100.0, 500.0, bars=4, at_bar=1)
    seq.ramp(synth, "cutoff", 900.0, 1000.0, bars=1, at_bar=3)
    seq.start()
    seen = watch_cutoff(synth, 5.0)
    seq.stop()

    def at_bar(bar):
        return min(seen, key=lambda s: abs(s[0] - (origin + bar * SR)))[1]

    assert abs(at_bar(2.0) - 200.0) < 5.0  # the first runs on its own line
    assert abs(at_bar(2.99) - 300.0) < 5.0  # right up to where the second starts
    assert abs(at_bar(3.01) - 900.0) < 10.0  # which then takes over from its own bar
    assert seen[-1][1] == 1000.0  # and the first never comes back
    assert max(v for at, v in seen if at > origin + 3.1 * SR) <= 1000.0
    render(0.1)


def test_a_ramp_without_a_bar_still_starts_on_the_next_bar_line():
    seq = Sequencer(bpm=240)
    synth = kiln.Synth()
    synth.cutoff = 1000.0
    origin = sample_time(block)
    seq.start()
    render(1.3)
    seq.ramp(synth, "cutoff", 300.0, 3000.0, bars=1)
    seen = watch_cutoff(synth, 1.0)
    seq.stop()
    moved = next(at for at, v in seen if v != 1000.0)
    assert abs(moved - (origin + 2 * SR)) <= BUFFER
    with pytest.raises(ValueError, match="finite"):
        seq.ramp(synth, "cutoff", float("nan"), 1.0, bars=1)
    with pytest.raises(ValueError, match="at_bar"):
        seq.ramp(synth, "cutoff", 0.0, 1.0, bars=1, at_bar=-1)
    with pytest.raises(ValueError, match="Synth has no control 'wobble'; it has .*cutoff"):
        seq.ramp(synth, "wobble", 0.0, 1.0, bars=1)
    render(0.1)


def onsets_by_chord(synth, seconds: float) -> list[tuple[int, int]]:
    """Renders; returns (onset sample, voices that started on it), in time order."""
    found = {}
    for _ in range(int(round(seconds * SR / BUFFER))):
        render(BUFFER / SR)
        mine = (voices[:, V_ACTIVE] == 1.0) & (voices[:, V_GEN] == synth._gen)
        for index in np.flatnonzero(mine):
            found[index, int(round(block[H_FRAMES] - voices[index, V_AGE]))] = True
    counts = {}
    for _, onset in found:
        counts[onset] = counts.get(onset, 0) + 1
    return sorted(counts.items())


def pad(polyphony=8) -> kiln.Synth:
    synth = kiln.Synth(polyphony=polyphony)
    synth.attack = 0.0
    synth.sustain = 0.8
    synth.release = 0.4
    synth.volume = 0.1
    return synth


def test_chord_notes_start_on_the_same_sample_and_release_together():
    seq = Sequencer(bpm=120)
    synth = Recorder()
    seq.chords(synth, [["A3", "C4", "E4"], "-", None, [57, 60]], gate=0.5)
    origin = sample_time(block)
    seq.start()
    render(0.35)  # schedules steps 0 to 3 (0.1 s ahead), not the loop's second round
    seq.stop()
    step = 0.125 * SR
    ons = [e for e in synth.events if e[0] == "on"]
    offs = [e for e in synth.events if e[0] == "off"]
    assert [e[1] for e in ons] == [origin] * 3 + [origin + 3 * step] * 2
    assert len({e[1] for e in offs[:3]}) == 1  # released together
    assert offs[0][1] == origin + 1.5 * step  # the tie holds the chord one more step
    assert {e[2] for e in ons[:3]} == {round(note_to_freq(n), 3) for n in ("A3", "C4", "E4")}
    assert {e[2] for e in offs[:3]} == {e[2] for e in ons[:3]}
    render(0.1)


def test_a_chord_change_does_not_cut_the_release_of_the_chord_before():
    seq = Sequencer(bpm=120)
    synth = pad()
    seq.chords(synth, [["A3", "C4", "E4"], "-", ["F3", "A3", "C4"], "-"])
    origin = sample_time(block)
    seq.start()
    starts = onsets_by_chord(synth, 0.9)
    seq.stop()
    step = 0.125 * SR
    assert [(round((at - origin) / step), n) for at, n in starts[:2]] == [(0, 3), (2, 3)]
    assert all(abs(at - origin - n * step) <= 1 for (at, _), n in zip(starts, (0, 2), strict=False))
    # Just after the change, the first chord (released at 1.5 steps, release 0.4 s) still rings
    # beside the new one: six voices, three of them already released.
    mine = (voices[:, V_ACTIVE] == 1.0) & (voices[:, V_GEN] == synth._gen)
    assert mine.sum() == 6
    assert (voices[mine, V_GATE] == 0.0).sum() == 3
    render(0.1)


def test_a_chord_change_with_too_few_voices_warns():
    seq = Sequencer(bpm=120)
    with pytest.warns(RuntimeWarning, match="polyphony of 6"):
        seq.chords(kiln.Synth(polyphony=4), [["A3", "C4", "E4"]])
    with pytest.raises(ValueError, match="list of notes"):
        seq.chords(kiln.Synth(), ["A3"])
    with pytest.raises(ValueError, match="at least one note"):
        seq.chords(kiln.Synth(), [[]])
    with pytest.raises(ValueError, match="not a note name"):
        seq.chords(kiln.Synth(), [["H3"]])


def test_a_tempo_change_applies_from_the_next_step():
    seq = Sequencer(bpm=120)
    synth = hat()
    seq.pattern(synth, "x", gate=0.25)
    seq.start()
    (before,) = play(0.5, synth)
    seq.bpm = 240
    (after,) = play(0.5, synth)
    seq.stop()
    gaps = np.diff(sorted(before | after))
    slow, fast = 0.125 * SR, 0.0625 * SR
    assert set(np.round(gaps).tolist()) <= {slow, fast}
    changes = np.flatnonzero(np.diff(gaps))
    assert len(changes) == 1  # slow steps, then fast ones, switching once
    render(0.1)


def test_steps_missed_by_a_stalled_main_thread_are_skipped_not_played_late():
    seq = Sequencer(bpm=120)
    synth = hat()
    seq.pattern(synth, "x", gate=0.25)
    origin = sample_time(block)
    seq.start()
    step = 0.125 * SR
    (first,) = play(0.25, synth)
    # The main thread stalls for 0.5 s: the audio thread renders on, no step is scheduled.
    out = np.zeros(BUFFER * 2, np.float32)
    for _ in range(int(0.5 * SR / BUFFER)):
        now = block[H_FRAMES] / SR
        _kernel.mix(block, out, np.zeros(0, np.float32), BUFFER, now, now)
    stall_end = block[H_FRAMES]
    (later,) = play(0.5, synth)
    seq.stop()
    onsets = sorted(first | later)
    on_grid = [(at - origin) / step for at in onsets]
    assert all(abs(n - round(n)) * step <= 1.0 for n in on_grid)  # never off the grid
    assert seq._skipped >= 3
    # Within the lookahead before the stall, steps were already scheduled: they played.
    stalled = [at for at in onsets if origin + 0.25 * SR + LOOKAHEAD_S * SR < at < stall_end]
    assert stalled == []  # none of the missed steps played late, in a burst
    assert any(at >= stall_end for at in onsets)  # and it carries on in time
    render(0.1)


def test_patterns_notes_ties_and_gates():
    seq = Sequencer(bpm=120)
    drum, bass = Recorder(one_shot=True), Recorder()
    seq.pattern(drum, "x.X. | ..x.")  # spaces and bars are for reading
    seq.notes(bass, ["A1", "-", None, 45, "-", "-", "C2", "-"], gate=0.5)
    origin = sample_time(block)
    seq.start()
    render(0.85)  # schedules steps 0 to 7 (0.1 s ahead), not step 8
    seq.stop()
    step = 0.125 * SR
    a1, a2, c2 = (
        round(note_to_freq("A1"), 3),
        round(note_to_freq(45), 3),
        round(note_to_freq("C2"), 3),
    )
    assert (a1, a2) == (55.0, 110.0)
    assert drum.events == [  # one-shots: hits, no note_off
        ("on", origin, 261.626, 0.8),
        ("on", origin + 2 * step, 261.626, 1.0),
        ("on", origin + 6 * step, 261.626, 0.8),
    ]
    assert bass.events == [
        ("on", origin, a1, 0.8),
        ("off", origin + 1.5 * step, a1),  # held through the tie, half its last step
        ("on", origin + 3 * step, a2, 0.8),
        ("off", origin + 5.5 * step, a2),
        ("on", origin + 6 * step, c2, 0.8),
        ("off", origin + 7.5 * step, c2),
    ]


def test_stop_releases_a_tied_note_where_the_music_ends():
    seq = Sequencer(bpm=120)
    pad = Recorder()
    seq.notes(pad, ["A1", "-", "-", "-", "-", "-", "-", "-"])
    origin = sample_time(block)
    seq.start()
    render(0.2)
    seq.stop()
    end = seq._stopped_at
    assert pad.events == [("on", origin, 55.0, 0.8), ("off", end, 55.0)]
    assert origin < end <= origin + (0.2 + LOOKAHEAD_S) * SR + 6000
    render(0.5)
    assert len(pad.events) == 2  # nothing after stop()


def test_note_names_and_numbers():
    assert note_to_freq("A4") == 440.0 and note_to_freq(69) == 440.0
    assert abs(note_to_freq("C4") - 261.6256) < 1e-3 and note_to_freq("c#4") == note_to_freq("Db4")
    assert abs(note_to_freq("A-1") - 440.0 / 32) < 1e-9
    for bad in ("H2", "A", "", True, float("nan"), [60]):
        with pytest.raises(ValueError):
            note_to_freq(bad)


def test_settings_and_steps_are_validated():
    with pytest.raises(ValueError, match="bpm"):
        Sequencer(bpm=0)
    with pytest.raises(ValueError, match="bpm"):
        Sequencer(bpm=19.9)  # MIN_BPM: a step stays well within how far ahead events go
    with pytest.raises(ValueError, match="swing"):
        Sequencer(swing=1.0)
    with pytest.raises(ValueError, match="steps_per_beat"):
        Sequencer(steps_per_beat=0)
    seq = Sequencer()
    synth = Recorder()
    with pytest.raises(ValueError, match="pattern uses"):
        seq.pattern(synth, "x.o.")
    with pytest.raises(ValueError, match="gate"):
        seq.pattern(synth, "x...", gate=0.0)
    with pytest.raises(ValueError, match="note"):
        seq.notes(synth, ["A1", "nope"])
    with pytest.raises(ValueError, match="no control"):
        seq.ramp(kiln.Synth(), "cutof", 0.0, 1.0, bars=1)
    with pytest.raises(ValueError, match="instruments"):
        seq.pattern(object(), "x")


def test_the_beat_clock_follows_the_music():
    seq = Sequencer(bpm=150, steps_per_beat=4)
    assert (seq.beat, seq.bar, seq.phase) == (0.0, 0, 0.0)
    seq.pattern(Recorder(one_shot=True), "x")
    origin = sample_time(block)
    seq.start()
    render(2.0)
    heard = sample_time(block) - origin - _shared.limiter_latency()  # the limiter's lookahead
    beats = heard / SR * 150 / 60
    assert abs(seq.beat - beats) < 1e-9  # offline, the clock is the sample clock, as heard
    assert seq.bar == int(beats // 4) and abs(seq.phase - beats % 1) < 1e-9
    seq.bpm = 75  # a slower tempo from the next step: the clock keeps counting beats
    render(2.0)
    assert 5.0 + 2.0 * 75 / 60 - 0.5 < seq.beat < 5.0 + 2.0 * 150 / 60
    seq.stop()
    stopped = seq.beat
    render(1.0)  # the steps already scheduled (up to LOOKAHEAD_S) still play ...
    end = seq.beat
    assert 0 < end - stopped <= (LOOKAHEAD_S * 75 / 60) + 0.25
    render(0.5)
    assert seq.beat == end  # ... then the clock stays where the music stopped
    seq.start()
    assert seq.beat == 0.0  # from the top
    seq.stop()


def test_a_reset_forgets_the_hits_of_a_stopped_sequencer():
    from kiln.sound import offline

    seq = Sequencer(bpm=120)
    seq.pattern(Recorder(one_shot=True), "x")
    render(5.0)
    seq.start()
    render(0.5)
    seq.stop()
    assert seq._hits  # scheduled, some not yet heard
    offline._reset()  # the clock restarts at 0: those hits belong to the old one
    render(6.0)
    assert seq.heard() == []


def test_a_reset_forgets_the_hits_of_a_running_sequencer():
    from kiln.sound import offline

    seq = Sequencer(bpm=120)
    seq.pattern(Recorder(one_shot=True), "x")
    render(5.0)
    seq.start()
    render(0.5)
    offline._reset()  # no stop(): it is stopped by the reset
    render(6.0)
    assert seq.heard() == []


def test_an_empty_pattern_removes_the_instrument():
    seq = Sequencer(bpm=120)
    drum = Recorder(one_shot=True)
    seq.pattern(drum, "x")
    seq.start()
    render(0.3)
    seq.pattern(drum, "")
    count = len(drum.events)
    render(0.5)
    seq.stop()
    assert count > 0 and len(drum.events) == count


@pytest.fixture
def device(monkeypatch):
    """The audio device, silent (the ring still sees the mix, before the device gain)."""
    monkeypatch.delenv("KILN_AUDIO", raising=False)
    kiln.master.volume = 0.0
    stream = kiln.SoundStream()
    stream.open(sample_rate=SR, buffer_size=BUFFER)
    yield stream
    stream.close()
    kiln.master.volume = 1.0


def busy(seconds: float) -> None:
    """Pure Python that holds the GIL, like an immediate-mode draw()."""
    end = time.perf_counter() + seconds
    acc = 0.0
    while time.perf_counter() < end:
        for i in range(2000):
            acc += i * 0.5


@pytest.mark.audio
@pytest.mark.slow
def test_256_hats_on_the_device_under_a_busy_draw_loop_jitter_at_most_one_sample(
    device, monkeypatch
):
    from _overload import inconclusive_if_overloaded

    from kiln.sound.analysis import _read_ring

    monkeypatch.setattr(_state, "app", object())  # as in a sketch: start() has no warning

    synth = hat()
    seq = Sequencer(bpm=244)  # 16th notes of 2950.8 samples: the grid is fractional
    seq.pattern(synth, "x", gate=0.25)
    step = 60.0 / 244.0 / 4.0 * SR
    window = np.zeros(_shared.RING_LEN - _shared.MAX_FRAMES)
    _read_ring(block, 0, window)  # compiled (or loaded) before the clock starts
    heard: dict[int, float] = {}
    onsets: list[int] = []
    last = None
    gaps = 0
    seq.start()
    start = time.perf_counter()
    frame = 0
    while len(onsets) < 256 and time.perf_counter() - start < 60.0:
        for hook in tuple(_state.frame_hooks):  # what kiln's frame loop calls every frame
            hook()
        busy(0.012)  # a busy draw(): 12 ms of Python per frame, at 60 fps
        pos = _read_ring(block, 0, window)
        first = pos - len(window)
        if last is not None and last > first:
            first = last
        elif last is not None:
            gaps += 1  # this frame came too late to see every sample (a loaded machine)
        for t in range(first, pos):
            heard[t] = window[t - pos + len(window)]
            if heard[t] != 0.0 and heard.get(t - 1, 1.0) == 0.0:
                onsets.append(t)  # sound right after silence: a hat starts
        last = pos
        frame += 1
        time.sleep(max(0.0, frame / 60 - (time.perf_counter() - start)))
    seq.stop()
    time.sleep(0.2)
    fps = frame / (time.perf_counter() - start)
    # Ring sample t is sample t of the stream clock (both count every frame rendered), so
    # each onset is compared with the grid the sequencer scheduled, from its first step;
    # the ring holds the output, which the master limiter's lookahead delays.
    origin = seq._map[0][0] + _shared.limiter_latency()
    onsets = np.array([t for t in onsets if t >= origin - 1])
    n = np.round((onsets - origin) / step)
    error = onsets - origin - n * step
    print(
        f"\n{len(onsets)} hats at {fps:.1f} fps; onset error vs the grid:"
        f" {error.min():+.2f} .. {error.max():+.2f} samples; skipped steps {seq._skipped},"
        f" frames too late to read the ring {gaps}"
    )
    assert len(onsets) >= 256 and len(set(n.tolist())) == len(n)
    jitter, worst = error.max() - error.min(), np.abs(error).max()
    if jitter > 1.0 or worst > 0.5 or seq._skipped > gaps:
        # An overloaded machine descheduled the main thread past the lookahead: a step
        # pushed after its buffer started fires late, and stalls skip steps.
        inconclusive_if_overloaded(
            f"jitter {jitter:.2f} samples, {seq._skipped} skipped steps, {gaps} late frames"
        )
    assert jitter <= 1.0  # jitter: within one sample
    assert worst <= 0.5  # and on the grid: rounded to the nearest sample
    # A skipped step is a dropped hat: only a frame too late to read the ring (a stall
    # past the lookahead) may explain one.
    assert seq._skipped <= gaps, (seq._skipped, gaps)


@pytest.mark.gpu
@pytest.mark.slow
def test_the_sequencer_example_pulses_with_its_beat(pinned_clock):
    from kiln.testing import render_frames

    module = load_example("18_sequencer.py")
    app = module.SequencerExample()
    audio, beats = [], []

    def on_frame(_):
        beats.append(app.seq.beat)  # what draw() saw, before this frame's sound
        audio.append(render(1 / 60)[:, 0])

    pixels = render_frames(app, frames=120, size=(640, 480), on_frame=on_frame)
    app.seq.stop()
    assert pixels[..., :3].any()
    # Two seconds at 122 BPM: the clock draw() reads moves 122/60 beats a second.
    assert beats == sorted(beats) and abs(beats[-1] - 119 / 60 * 122 / 60) < 0.01
    # Every beat is a kick: the sound jumps right on it. Its level (RMS over 10 ms), not
    # its peak: the bass and arp under beat 3 start at random analog phases, set by the
    # sample clock, so their peaks there vary with what the tests before rendered.
    sound = np.concatenate(audio).astype(np.float64)
    beat_len = 60 / 122 * SR
    for k in range(1, 4):
        at = int(round(k * beat_len))
        before = np.sqrt(np.mean(sound[at - 480 : at] ** 2))
        after = np.sqrt(np.mean(sound[at : at + 480] ** 2))
        assert after > 2 * before, k
    render(0.5)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.gpu_heavy
def test_the_sequencer_example_runs_120_frames_and_exits():
    import subprocess
    import sys

    path = EXAMPLES / "18_sequencer.py"
    done = subprocess.run(
        [sys.executable, str(path), "--frames", "120"], capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr


def test_a_dropped_sequencer_plays_on_until_stopped_and_releases_its_notes():
    pad = Recorder()

    def setup():  # a sketch that keeps no reference to its sequencer
        seq = Sequencer(bpm=120)
        seq.notes(pad, ["A1", "-", "-", "-"])  # one note tied over 4 steps
        seq.start()

    setup()
    gc.collect()
    render(1.0)  # 8 steps: two notes
    ons = [e for e in pad.events if e[0] == "on"]
    assert len(ons) >= 2  # it kept playing
    (seq,) = [s for s in sequencer._running if any(t.instrument is pad for t in s._tracks.values())]
    seq.stop()
    render(0.3)
    offs = [e for e in pad.events if e[0] == "off"]
    assert len(offs) == len(ons)  # stopping released the note it held across the tie
    assert seq not in sequencer._running


@pytest.mark.gpu_timing
@pytest.mark.gpu
def test_a_minimised_window_keeps_the_sequencer_ticking(monkeypatch):
    import glfw

    from kiln.testing import render_frames

    real = glfw.get_window_attrib
    monkeypatch.setattr(
        glfw, "get_window_attrib", lambda h, a: 1 if a == glfw.ICONIFIED else real(h, a)
    )
    waits = []

    def wait(timeout):  # one minimised pass of the loop; the run ends after three
        waits.append(timeout)
        if len(waits) == 3:
            _state.window.set_should_close()

    monkeypatch.setattr(glfw, "wait_events_timeout", wait)
    passes = []
    monkeypatch.setattr(_state, "frame_hooks", [lambda: passes.append(time.perf_counter())])

    class Idle(kiln.App):
        draws = 0

        def draw(self):
            self.draws += 1

    app = Idle()
    render_frames(app, frames=2)
    assert len(waits) == 3 and app.draws == 0  # minimised for three passes: no frames ...
    assert len(passes) == 3  # ... but the hooks ran on every one


def test_starting_on_a_device_with_no_sketch_running_warns_once(monkeypatch):
    monkeypatch.setattr(sequencer, "_live", lambda: True)
    monkeypatch.setattr(sequencer, "_warned_no_loop", False)
    monkeypatch.setattr(_state, "app", None)
    seq = Sequencer()
    seq.pattern(Recorder(one_shot=True), "x")
    with pytest.warns(RuntimeWarning, match="plays while a sketch runs"):
        seq.start()
    seq.stop()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        seq.start()  # once is enough
        seq.stop()
        monkeypatch.setattr(sequencer, "_warned_no_loop", False)
        monkeypatch.setattr(_state, "app", object())  # inside a sketch: nothing to say
        seq.start()
        seq.stop()


def test_a_failed_push_never_replays_a_step():
    class Flaky(Recorder):
        failed = False

        def _note_on_at(self, at, freq, velocity):
            if not self.failed:
                self.failed = True
                raise ValueError("the push failed")
            super()._note_on_at(at, freq, velocity)

    flaky = Flaky()
    seq = Sequencer(bpm=120)
    seq.notes(flaky, ["A1", "A2"])
    origin = sample_time(block)
    with pytest.raises(ValueError, match="push failed"):
        seq.start()
    render(0.3)
    seq.stop()
    ons = [e[1] for e in flaky.events if e[0] == "on"]
    assert ons and origin not in ons  # step 0 is gone, not pushed again every tick
    assert ons == sorted(set(ons))


def test_swing_with_three_steps_a_beat_never_moves_the_beat():
    seq = Sequencer(bpm=120, swing=0.3, steps_per_beat=3)
    drum = Recorder(one_shot=True)
    seq.pattern(drum, "x")
    origin = sample_time(block)
    seq.start()
    render(1.0)
    seq.stop()
    step = 60 / 120 / 3 * SR
    ons = [e[1] - origin for e in drum.events][:6]
    expected = [round(n * step + (0.3 * step if n % 3 == 1 else 0.0)) for n in range(6)]
    assert ons == expected  # steps 0 and 3 (the beats) are straight; only the middle swings


def test_a_step_inside_the_buffer_being_rendered_counts_as_late(monkeypatch):
    monkeypatch.setattr(sequencer, "_live", lambda: True)
    monkeypatch.setattr(sequencer, "_warned_no_loop", True)
    drum = Recorder(one_shot=True)
    seq = Sequencer(bpm=120)
    seq.pattern(drum, "x")
    seq.start()  # live: step 0 is 0.1 s ahead, scheduled by the next tick
    origin = seq._grid
    seq._tick(origin - 4000)  # schedules step 0
    seq._tick(origin + 6000 - 100)  # a late tick: step 1 is inside the buffer in flight
    seq.stop()
    assert [e[1] for e in drum.events] == [origin]  # step 0 only
    assert seq._skipped == 1


def test_beat_reads_the_clock_once_a_frame_and_never_waits_for_a_reopen(monkeypatch):
    from kiln.sound import _engine

    _shared.publish()
    render(BUFFER / SR)  # the kernel logs a control entry: _heard has an anchor to read
    assert block[_shared.H_CTRL_LOGN] > 0
    monkeypatch.setattr(sequencer, "_live", lambda: True)
    monkeypatch.setattr(effects, "_live", lambda: True)
    monkeypatch.setattr(sequencer, "_warned_no_loop", True)
    seq = Sequencer(bpm=120)
    seq.pattern(Recorder(one_shot=True), "x")
    seq.start()
    origin = seq._grid
    seq._tick(origin - 4000)  # the first frame: step 0 scheduled
    monkeypatch.setitem(effects._clock, "heard", origin + 6000.0)  # the frame's reading
    assert seq.beat == pytest.approx(0.25, abs=1e-9) and seq.phase == pytest.approx(0.25, abs=1e-9)
    assert seq.bar == 0  # (the float rounding depends on where the sample clock stands)
    # A reopen holds the engine lock: the read neither waits nor drops the last reading.
    monkeypatch.setattr(_engine, "is_open", lambda: True)
    held, release = threading.Event(), threading.Event()

    def reopen():
        with _engine._lock:
            held.set()
            release.wait(5)

    thread = threading.Thread(target=reopen)
    thread.start()
    held.wait(5)
    try:
        t = time.perf_counter()
        assert _engine.stream_time(wait=False) is None
        assert effects._heard(sample_time(block)) is None
        effects._frame_clock()  # a frame's reading
        assert time.perf_counter() - t < 0.05
        assert effects._clock["heard"] == origin + 6000.0
    finally:
        release.set()
        thread.join()
        seq.stop()


def test_a_run_ending_stops_every_sequencer_and_releases_its_notes():
    pad, drum = Recorder(), Recorder(one_shot=True)
    seq = Sequencer(bpm=120)
    seq.notes(pad, ["A1", "-", "-", "-"])
    seq.pattern(drum, "x")
    seq.start()
    render(0.3)
    _state.reset()  # what closing a sketch's window does
    assert not seq.playing and not sequencer._running
    ons = [e for e in pad.events if e[0] == "on"]
    assert len([e for e in pad.events if e[0] == "off"]) == len(ons)  # the tied note let go
    count = len(drum.events)
    render(0.5)
    assert len(drum.events) == count  # nothing ticks it any more


@pytest.mark.gpu
def test_a_sketch_that_never_stops_its_sequencer_leaves_nothing_playing():
    from kiln.testing import render_frames

    pad = Recorder()

    class Sketch(kiln.App):
        def setup(self):
            self.seq = Sequencer(bpm=120)
            self.seq.notes(pad, ["A1", "-", "-", "-"])
            self.seq.start()

        def draw(self):
            render(1 / 60)

    app = Sketch()
    render_frames(app, frames=20)
    assert not app.seq.playing and not sequencer._running
    ons = [e for e in pad.events if e[0] == "on"]
    assert ons and len([e for e in pad.events if e[0] == "off"]) == len(ons)


FRAME = 1 / 60


def heard_frames(seq, seconds: float):
    """Renders ``seconds`` a frame at a time, asking ``heard()`` after each: (frame time, hit)."""
    got = []
    for _ in range(int(round(seconds / FRAME))):
        render(FRAME)
        got += [(effects.master.time, hit) for hit in seq.heard()]
    return got


def test_heard_gives_the_patterns_hits_in_order_with_step_and_accent():
    seq = Sequencer(bpm=120)
    kick, hats = Recorder(one_shot=True), Recorder(one_shot=True)
    seq.pattern(kick, "x...x...X...x.X.")
    seq.pattern(hats, "..x. ..X.")  # 8 steps against 16: it cycles twice
    seq.start()
    got = heard_frames(seq, 8 * 2.0 + 0.5)  # 8 bars at 120 bpm, then past the last
    seq.stop()
    for instrument, line in ((kick, "x...x...X...x.X."), (hats, "..x...X." * 2)):
        mine = [hit for _, hit in got if hit.instrument is instrument and hit.step < 8 * 16]
        expected = [(n, c == "X") for n in range(8 * 16) for c in [line[n % 16]] if c != "."]
        assert [(hit.step, hit.accent) for hit in mine] == expected
        assert all(hit.note == pytest.approx(60.0) for hit in mine)  # the default pitch, C4
    assert [hit.time for _, hit in got] == sorted(hit.time for _, hit in got)
    assert seq.heard() == []  # asked for once
    render(0.1)


def test_heard_reports_a_hit_in_the_frame_it_is_heard_not_when_scheduled():
    seq = Sequencer(bpm=120)
    kick = Recorder(one_shot=True)
    seq.pattern(kick, "x...")
    seq.start()
    got = heard_frames(seq, 4.0)
    seq.stop()
    assert len(got) >= 7
    for frame_time, hit in got:
        assert hit.time <= frame_time < hit.time + FRAME + 1e-9  # the first frame it is heard in
    render(0.1)


def test_heard_applies_swing_to_the_off_steps():
    seq = Sequencer(bpm=120, swing=0.12)
    synth = Recorder(one_shot=True)
    seq.pattern(synth, "x")
    origin = sample_time(block) / SR
    seq.start()
    got = heard_frames(seq, 16 * 0.125)
    seq.stop()
    step = 0.125
    assert len(got) >= 15
    for frame_time, hit in got:
        late = 0.12 * step if hit.step % 2 else 0.0
        assert abs(hit.time - (origin + hit.step * step + late)) <= 1 / SR
        assert hit.time <= frame_time < hit.time + FRAME + 1e-9  # heard in the frame it falls in
    render(0.1)


def test_heard_leaves_out_steps_skipped_after_a_stall():
    seq = Sequencer(bpm=120)
    synth = Recorder(one_shot=True)
    seq.pattern(synth, "x")
    seq.start()
    first = heard_frames(seq, 0.25)
    out = np.zeros(BUFFER * 2, np.float32)
    for _ in range(int(0.5 * SR / BUFFER)):  # the main thread stalls: nothing is scheduled
        now = block[H_FRAMES] / SR
        _kernel.mix(block, out, np.zeros(0, np.float32), BUFFER, now, now)
    later = heard_frames(seq, 0.5)
    seq.stop()
    steps = [hit.step for _, hit in first + later]
    assert seq._skipped >= 3
    assert steps == sorted(set(steps)) and len(steps) < 8  # a gap, no burst
    played = {e[1] for e in synth.events if e[0] == "on"}
    assert {round(hit.time * SR) for _, hit in first + later} <= played  # only what was played
    assert len(played) - len(steps) <= 1  # bar the one still ahead of the speakers
    render(0.1)


def test_heard_names_each_note_of_a_line_and_a_chord_and_skips_ties_and_rests():
    seq = Sequencer(bpm=120)
    bass, pad = Recorder(), Recorder()
    seq.notes(bass, ["A1", "-", None, 45, "C2"])
    seq.chords(pad, [["A3", "C4"], "-", None, "-"])
    seq.start()
    got = heard_frames(seq, 4 * 5 * 0.125 + 0.2)
    seq.stop()
    line = [(hit.step, hit.note) for _, hit in got if hit.instrument is bass][:5]
    assert line == [(0, 33.0), (3, 45.0), (4, 36.0), (5, 33.0), (8, 45.0)]
    chord = [(hit.step, hit.note) for _, hit in got if hit.instrument is pad][:4]
    assert chord == [(0, 57.0), (0, 60.0), (4, 57.0), (4, 60.0)]
    assert not any(hit.accent for _, hit in got)
    render(0.1)


def test_heard_still_gives_the_hits_scheduled_before_stop():
    seq = Sequencer(bpm=120)
    synth = Recorder(one_shot=True)
    seq.pattern(synth, "x")
    seq.start()
    got = heard_frames(seq, 1.0)
    seq.stop()
    got += heard_frames(seq, 0.5)  # the scheduled tail plays out
    played = [e for e in synth.events if e[0] == "on"]
    assert len(got) == len(played)
    render(0.1)


def test_start_forgets_the_hits_not_yet_asked_for():
    seq = Sequencer(bpm=120)
    seq.pattern(Recorder(one_shot=True), "x")
    seq.start()
    render(0.3)  # hits are waiting
    seq.stop()
    seq.start()  # from the top: the old run's hits are gone
    got = heard_frames(seq, 1.0)
    seq.stop()
    steps = [hit.step for _, hit in got]
    assert steps == list(range(len(steps))) and steps[0] == 0
    render(0.1)


def test_heard_follows_a_tempo_change():
    seq = Sequencer(bpm=120)
    seq.pattern(Recorder(one_shot=True), "x")
    seq.start()
    got = heard_frames(seq, 1.0)
    seq.bpm = 60
    got += heard_frames(seq, 2.0)
    seq.stop()
    gaps = np.diff([hit.time for _, hit in got])
    assert gaps[0] == pytest.approx(0.125, abs=1e-3) and gaps[-1] == pytest.approx(0.25, abs=1e-3)
    assert [hit.step for _, hit in got] == list(range(len(got)))
    render(0.1)


def test_a_tied_note_ends_after_the_transpose_changed():
    seq = Sequencer(bpm=120)
    synth = pad()
    synth.release = 0.01
    seq.notes(synth, ["A3", "-", "-", "-", None, None, None, None])  # held 3.5 steps
    seq.start()
    render(0.1)
    mine = (voices[:, V_ACTIVE] == 1.0) & (voices[:, V_GEN] == synth._gen)
    assert (voices[mine, V_GATE] > 0.0).sum() == 1  # A3 sounds
    synth.transpose = 12.0  # the sequencer releases it by its freq, 220 Hz
    render(0.6)  # past its release at 3.5 steps, before the next bar
    seq.stop()
    mine = (voices[:, V_ACTIVE] == 1.0) & (voices[:, V_GEN] == synth._gen)
    assert (voices[mine, V_GATE] > 0.0).sum() == 0
    render(0.1)


def test_next_step_is_the_first_step_a_change_reaches():
    seq, synth = Sequencer(bpm=120), Recorder(one_shot=True)
    assert seq.next_step == 0
    seq.pattern(synth, ".")
    seq.start()
    render(1.0)
    first = seq.next_step
    assert first * 6000 >= sample_time(block)  # ahead of the clock
    seq.pattern(synth, "x")
    render(0.5)
    assert seq.next_step > first
    assert len(synth.events) == seq.next_step - first
    seq.stop()
    assert seq.next_step == first + len(synth.events)
