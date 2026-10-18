"""Notes through the event queue: never dropped, polyphony, stealing, legato (offline)."""

import sys
import time

import numpy as np
import pytest
from conftest import raises_bad_type

import kiln
from kiln.sound import _shared
from kiln.sound._events import sample_time
from kiln.sound._shared import (
    H_EV_READ,
    H_EV_WRITE,
    H_NOTES_ON,
    V_ACTIVE,
    V_AGE,
    V_FREQ,
    V_GATE,
    V_GEN,
    VOICE_W,
)
from kiln.sound.offline import render

BUFFER = 256
SR = 48000
block = _shared.block
voices = block[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(-1, VOICE_W)
# The master limiter's lookahead delays the output by this many samples; the first ones of
# a render are the end of the one before.
LATENCY = round(kiln.master.limiter.lookahead * SR)


# Real-time capacity is a macOS arm64 target; CI runs on Linux.
MACOS_ONLY = pytest.mark.skipif(sys.platform != "darwin", reason="real-time capacity targets macOS")


def one_buffer() -> np.ndarray:
    return render(BUFFER / SR)[:, 0]


def held(synth) -> list[float]:
    """The pitches ``synth`` holds right now, from the voice table, sorted."""
    mine = (voices[:, V_ACTIVE] == 1.0) & (voices[:, V_GEN] == synth._gen)
    return sorted(voices[mine & (voices[:, V_GATE] == 1.0), V_FREQ].tolist())


def sounding(synth) -> int:
    """Voices of ``synth`` still active, held or fading out."""
    return int(((voices[:, V_ACTIVE] == 1.0) & (voices[:, V_GEN] == synth._gen)).sum())


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


@pytest.mark.slow
def test_10000_note_ons_in_bursts_of_10_per_buffer_all_sound():
    synth = kiln.Synth(polyphony=16)
    synth.volume = 0.05  # ten notes at once
    scale = [110.0 * 2 ** (k / 12) for k in range(24)]
    before = block[H_NOTES_ON]
    previous: list[float] = []
    silent_buffers = 0
    for burst in range(1000):
        for freq in previous:
            synth.note_off(freq)
        previous = [scale[(burst + k) % 24] for k in range(10)]
        for freq in previous:
            synth.note_on(freq)
        audio = one_buffer()
        # Every note of this burst is held in the voice table while this buffer renders.
        assert held(synth) == sorted(previous), burst
        silent_buffers += rms(audio) < 1e-3
    assert block[H_NOTES_ON] - before == 10_000  # counted by the kernel
    assert block[H_EV_READ] == block[H_EV_WRITE]
    assert silent_buffers == 0
    synth.note_off()
    render(0.5)


def test_voice_stealing_releases_the_oldest_note():
    synth = kiln.Synth(polyphony=3)
    for freq in (220.0, 247.0, 277.0):
        synth.note_on(freq)
        one_buffer()
    synth.note_on(330.0)
    one_buffer()
    assert held(synth) == [247.0, 277.0, 330.0]
    assert sounding(synth) == 4  # 220 is fading out, not cut
    synth.note_on(370.0)
    one_buffer()
    assert held(synth) == [277.0, 330.0, 370.0]


def test_a_burst_beyond_polyphony_waits_until_each_note_has_sounded():
    synth = kiln.Synth(polyphony=3)
    for freq in (220.0, 247.0, 277.0, 330.0):  # one update(), one buffer
        synth.note_on(freq)
    one_buffer()
    assert held(synth) == [220.0, 247.0, 277.0]  # 330 would steal a note not heard yet
    one_buffer()
    assert held(synth) == [247.0, 277.0, 330.0]  # 220 sounded for a buffer, then gave way


def test_note_off_releases_the_right_voice():
    synth = kiln.Synth()
    for freq in (220.0, 277.0, 330.0):
        synth.note_on(freq)
    one_buffer()
    synth.note_off(277.0)
    one_buffer()
    assert held(synth) == [220.0, 330.0]
    synth.note_off(440.0)  # not held: nothing happens
    one_buffer()
    assert held(synth) == [220.0, 330.0]
    synth.note_off()
    one_buffer()
    assert held(synth) == []
    render(0.5)
    assert sounding(synth) == 0


def test_note_on_and_note_off_in_the_same_update_still_sound():
    synth = kiln.Synth()
    synth.note_on(440.0)
    synth.note_off(440.0)
    audio = render(0.05)[:, 0]
    assert rms(audio[:BUFFER]) > 0.01
    assert held(synth) == []


def test_mono_legato_retunes_the_held_note():
    synth = kiln.Synth(polyphony=1)
    synth.note_on(110.0)
    one_buffer()
    for k in range(1, 25):  # a two-octave bend, one note_on per buffer
        synth.note_on(110.0 * 2 ** (k / 12))
        one_buffer()
        assert sounding(synth) == 1
    assert held(synth) == [440.0]
    synth.note_off(110.0)  # no longer the held pitch
    one_buffer()
    assert held(synth) == [440.0]
    synth.note_off(440.0)
    one_buffer()
    assert held(synth) == []
    synth.note_on(220.0)  # after a release, the next note starts fresh
    one_buffer()
    assert held(synth) == [220.0] and sounding(synth) == 2


def test_a_release_by_id_keeps_the_other_note_at_the_same_pitch():
    synth = kiln.Synth(polyphony=2)
    start = sample_time(block)
    first = synth._note_on_at(start + 10, 440.0, 1.0)
    synth._note_on_at(start + 100, 440.0, 1.0)
    synth._note_off_at(start + 300, 440.0, note=first)
    render(2 * BUFFER / SR)
    assert held(synth) == [440.0]


def test_mono_legato_release_by_id_follows_the_retuned_note():
    synth = kiln.Synth(polyphony=1)
    start = sample_time(block)
    a = synth._note_on_at(start + 10, 440.0, 1.0)
    b = synth._note_on_at(start + 300, 660.0, 1.0)  # retunes the voice A sounds on
    synth._note_off_at(start + 400, 660.0, note=a)  # A's id at B's pitch: no longer the voice's
    render(2 * BUFFER / SR)
    assert held(synth) == [660.0]
    synth._note_off_at(sample_time(block) + 10, 660.0, note=b)
    one_buffer()
    assert held(synth) == []


def test_an_old_id_releases_nothing_after_the_note_restarted():
    synth = kiln.Synth(polyphony=1)
    old = synth._note_on_at(0.0, 440.0, 1.0)
    one_buffer()
    synth.note_off()
    render(0.5)
    synth._note_on_at(0.0, 440.0, 1.0)
    one_buffer()
    synth._note_off_at(0.0, 440.0, note=old)
    one_buffer()
    assert held(synth) == [440.0]


@pytest.mark.kiln_messages
def test_polyphony_is_validated_and_settable():
    synth = kiln.Synth(polyphony=4)
    assert synth.polyphony == 4
    synth.polyphony = 1
    assert synth.polyphony == 1
    for bad in (0, -1, 2.5):
        with raises_bad_type(ValueError, match="polyphony", param="value"):
            synth.polyphony = bad
    synth.polyphony = 257  # past the per-instrument voice budget: clamped to it
    assert synth.polyphony == _shared.SOUNDING_PER_INSTRUMENT == 16
    with pytest.raises(ValueError, match="velocity"):
        synth.note_on(220, velocity=float("nan"))


def test_a_reused_slot_never_plays_the_old_instrument(monkeypatch):
    old = kiln.Synth()
    old.note_on(220.0)
    one_buffer()
    old_gen, slot = old._gen, old._slot
    old.note_on(330.0)  # queued, never rendered: stale once the slot changes hands
    del old
    monkeypatch.setattr(_shared, "_free_slots", [slot])  # the only free slot: it must be reused
    new = kiln.Synth()
    assert new._slot == slot
    started = block[H_NOTES_ON]
    one_buffer()
    assert block[H_NOTES_ON] == started  # the old instrument's queued note was dropped
    old_voices = (voices[:, V_ACTIVE] == 1.0) & (voices[:, V_GEN] == old_gen)
    assert not old_voices.any()  # stopped at once: its state means nothing to the new owner
    assert rms(one_buffer()) == 0.0


def test_a_full_queue_with_nothing_playing_it_raises():
    synth = kiln.Synth()
    room = _shared.EVENT_CAP - int(block[H_EV_WRITE] - block[H_EV_READ])
    for _ in range(room):
        synth.note_on(220.0)
    with pytest.raises(RuntimeError, match="no audio stream"):
        synth.note_on(220.0)
    del synth
    render(0.1)  # drains the dropped instrument's events, EVENT_BUDGET per buffer
    assert block[H_EV_READ] == block[H_EV_WRITE]


def test_setup_under_offline_records_settings_without_a_device():
    stream = kiln.SoundStream()
    try:
        stream.open(sample_rate=44100, buffer_size=128, output_channels=1)
        assert kiln.SoundStream().sample_rate == 44100  # one stream, whichever object asks
        assert stream.buffer_size == 128 and stream.output_channels == 1
        assert render(0.5).shape == (22050, 1)
        engine = sys.modules.get("kiln.sound._engine")
        assert engine is None or not engine.is_open()
        with pytest.raises(ValueError, match="buffer_size"):
            stream.open(buffer_size=0)
    finally:
        stream.open()
    assert render(0.01).shape == (480, 2)


def onset(synth) -> list[float]:
    """When ``synth``'s sounding voices started, on the sample clock, from the kernel's ages.

    A voice's age counts the samples it has rendered, so this holds whatever the voice's
    DSP sounds like (no comparison of rendered audio).
    """
    mine = (voices[:, V_ACTIVE] == 1.0) & (voices[:, V_GEN] == synth._gen)
    return sorted(np.round(block[_shared.H_FRAMES] - voices[mine, V_AGE]).tolist())


def test_timed_events_start_on_their_exact_sample():
    # One render of 1200 samples (five 256-frame buffers), notes on chosen samples:
    # buffer starts, buffer ends, and in between.
    offsets = [0, 1, 100, 255, 256, 357, 512, 1000]
    synths = [kiln.Synth() for _ in offsets]
    start = sample_time(block)
    for synth, offset in zip(synths, offsets, strict=True):
        synth._note_on_at(start + offset, 220.0, 1.0)
    audio = render(1200 / SR)[LATENCY:, 0]
    assert [onset(synth) for synth in synths] == [[start + offset] for offset in offsets]
    assert audio[0] != 0.0 and np.flatnonzero(audio)[0] == 0


def test_the_first_timed_note_is_heard_on_its_sample():
    synth = kiln.Synth()
    synth._note_on_at(sample_time(block) + 100, 220.0, 1.0)
    audio = render(600 / SR)[LATENCY:, 0]
    assert np.flatnonzero(audio)[0] == 100


def test_events_on_the_same_sample_keep_the_order_they_were_pushed_in():
    synth = kiln.Synth(polyphony=1)
    synth.note_on(220.0)
    one_buffer()
    at = sample_time(block) + 40
    synth._note_off_at(at, 220.0)  # release, then a fresh note on the same sample
    synth._note_on_at(at, 330.0, 1.0)
    one_buffer()
    assert held(synth) == [330.0]
    assert onset(synth)[-1] == at  # a new voice (not a legato retune of 220)


def test_a_waiting_instrument_does_not_delay_the_others():
    # A's note_on and note_off on one sample: its note_off waits for the next buffer,
    # because the note has not sounded yet. B's later note must still start on its sample.
    a, b = kiln.Synth(), kiln.Synth()
    start = sample_time(block)
    a._note_on_at(start + 10, 220.0, 1.0)
    a._note_off_at(start + 10, 220.0)
    b._note_on_at(start + 60, 330.0, 1.0)
    one_buffer()
    assert onset(b) == [start + 60]
    assert held(a) == [220.0]  # A's release waits for the next buffer ...
    one_buffer()
    assert held(a) == []  # ... and happens on its first sample
    assert held(b) == [330.0]


def test_a_waiting_instruments_later_events_follow_it_in_order():
    synth = kiln.Synth()
    start = sample_time(block)
    synth._note_on_at(start + 10, 220.0, 1.0)
    synth._note_off_at(start + 10, 220.0)  # waits: 220 has not sounded
    synth._note_on_at(start + 20, 330.0, 1.0)  # follows the release, not before it
    synth._note_off_at(start + 300, 330.0)  # next buffer, in its own time
    one_buffer()
    assert held(synth) == [220.0]
    one_buffer()
    assert held(synth) == []  # 220 released, then 330 started at 256 and released at 300
    assert sounding(synth) == 2


def drain_all() -> None:
    while block[H_EV_READ] < block[H_EV_WRITE] or block[_shared.H_SCHED_N] > 0:
        one_buffer()


@pytest.mark.parametrize("timed_first", [True, False])
def test_300_immediate_events_never_delay_a_timed_note(timed_first):
    # More events than one buffer's budget: before, the budget charged the timed note
    # twice and then stopped all draining, so B slipped a buffer (N1).
    a, b = kiln.Synth(), kiln.Synth()
    start = sample_time(block)
    if timed_first:
        b._note_on_at(start + 100, 330.0, 1.0)
    for _ in range(300):
        a.note_off(5000.0)  # matches nothing: pure event load
    if not timed_first:
        b._note_on_at(start + 100, 330.0, 1.0)
    one_buffer()
    assert onset(b) == [start + 100]
    drain_all()


def test_a_flood_from_one_instrument_never_delays_anothers_timed_note():
    # 4000 events from A queued ahead of B's note, 10 samples ahead: the queue is read
    # past A's backlog, so B's note reaches the schedule and starts on its sample.
    a, b = kiln.Synth(), kiln.Synth()
    for _ in range(4000):
        a.note_off(5000.0)
    start = sample_time(block)
    b._note_on_at(start + 10, 330.0, 1.0)
    one_buffer()
    assert onset(b) == [start + 10]
    drain_all()  # A's backlog still drains, EVENT_BUDGET per buffer


def test_the_event_budgets_spill_the_rest_into_the_next_buffers():
    from kiln.sound._kernel import EVENT_BUDGET, SCHED_BUDGET

    a = kiln.Synth()
    read = block[H_EV_READ]
    for _ in range(EVENT_BUDGET + 100):
        a.note_off(5000.0)
    one_buffer()
    assert block[H_EV_READ] - read == EVENT_BUDGET  # applied this buffer; 100 wait, in order
    one_buffer()
    assert block[H_EV_READ] == block[H_EV_WRITE]

    at = sample_time(block) + 10
    for _ in range(SCHED_BUDGET + 44):
        a._note_off_at(at, 5000.0)
    one_buffer()
    assert block[_shared.H_SCHED_N] == 44  # timed: SCHED_BUDGET fired, the rest wait
    one_buffer()
    assert block[_shared.H_SCHED_N] == 0


def test_a_spent_queue_budget_never_holds_back_another_instruments_timed_notes():
    # A's backlog spends the queue budget; B's timed notes in the same buffer still fire
    # and still split the buffer on their own samples.
    from kiln.sound._kernel import EVENT_BUDGET

    a, b = kiln.Synth(), kiln.Synth()
    start = sample_time(block)
    for _ in range(EVENT_BUDGET * 2):
        a.note_off(5000.0)
    b._note_on_at(start + 50, 220.0, 1.0)
    b._note_on_at(start + 150, 330.0, 1.0)
    one_buffer()
    assert onset(b) == [start + 50, start + 150]
    drain_all()


def test_a_chain_of_same_sample_note_pairs_takes_one_buffer_per_pair():
    # A note_on and its note_off on one sample: the release waits for the note to sound,
    # one buffer, and every later pair of the instrument queues behind it in order (N2).
    synth, other = kiln.Synth(), kiln.Synth()
    start = sample_time(block)
    pitches = [220.0, 247.0, 277.0, 294.0]
    for freq in pitches:
        synth._note_on_at(start + 10, freq, 1.0)
        synth._note_off_at(start + 10, freq)
    other._note_on_at(start + 300, 440.0, 1.0)  # another instrument keeps its own time
    for k, freq in enumerate(pitches):
        one_buffer()
        assert held(synth) == [freq], k
    one_buffer()
    assert held(synth) == []
    assert onset(synth) == [start + 10] + [start + BUFFER * k for k in (1, 2, 3)]
    assert onset(other) == [start + 300]


def test_waiting_events_of_a_dropped_instrument_never_reach_its_slots_next_owner(
    monkeypatch,
):
    old = kiln.Synth()
    start = sample_time(block)
    old._note_on_at(start + 10, 220.0, 1.0)
    old._note_off_at(start + 10, 220.0)  # waits for the next buffer ...
    old._note_on_at(start + 20, 330.0, 1.0)  # ... and so does this, behind it
    one_buffer()
    old_gen, slot = old._gen, old._slot
    del old  # dropped with events still waiting in the schedule
    monkeypatch.setattr(_shared, "_free_slots", [slot])
    new = kiln.Synth()
    assert new._slot == slot
    at = sample_time(block) + 30
    new._note_on_at(at, 440.0, 1.0)
    started = block[H_NOTES_ON]
    one_buffer()
    assert block[H_NOTES_ON] - started == 1  # only the new owner's note
    assert onset(new) == [at] and held(new) == [440.0]
    old_voices = (voices[:, V_ACTIVE] == 1.0) & (voices[:, V_GEN] == old_gen)
    assert not old_voices.any()
    assert block[_shared.H_SCHED_N] == 0


@pytest.mark.slow
@pytest.mark.perf
def test_the_drain_stays_cheap_in_the_worst_case():
    """4000 note_offs that match nothing, with all 256 voices sounding: under 10% of a buffer.

    Timed in CPU time of this thread (``time.thread_time``), the fastest of 15 runs, so
    the time the machine spends on other work does not count: it gates the algorithm.
    """
    from kiln.sound._kernel import EVENT_BUDGET, SCHED_BUDGET, _drain_events, _start

    synths = [kiln.Synth(polyphony=16) for _ in range(16)]
    # Fill all 256 rows by hand: the voice budget would never let notes get there, and
    # this measures the drain over a full table (every scan walks all of it).
    for k in range(256):
        synth = synths[k // 16]
        synth.volume = 0.0
        v = _shared.VOICE_OFF + k * VOICE_W
        p = _shared.param(synth._slot, 0)
        block[v : v + VOICE_W] = 0.0
        block[v + _shared.V_KIND] = block[p + _shared.P_KIND]
        block[v + V_ACTIVE] = 1.0
        block[v + _shared.V_INSTR] = synth._slot
        block[v + V_GEN] = synth._gen
        block[v + V_FREQ] = 100.0 + k
        block[v + _shared.V_VELOCITY] = 1.0
        block[v + V_GATE] = 1.0
        block[v + V_AGE] = 1.0
        _start(block, v, p)
    assert int(voices[:, V_ACTIVE].sum()) == 256
    times = []
    for _ in range(15):
        for _ in range(4000):
            synths[0].note_off(5000.0)
        clock = sample_time(block)
        t = time.thread_time()
        _drain_events(block, clock, 0, -1.0, EVENT_BUDGET, SCHED_BUDGET)
        times.append(time.thread_time() - t)
        while block[H_EV_READ] < block[H_EV_WRITE]:  # the rest, as the next buffers would
            _drain_events(block, clock, 0, -1.0, EVENT_BUDGET, SCHED_BUDGET)
    assert min(times) < 0.1 * BUFFER / SR, times


def kernel_cpu(buffers: int, state: np.ndarray | None = None) -> np.ndarray:
    """CPU time of this thread for each of ``buffers`` kernel buffers, seconds.

    ``time.thread_time`` leaves out the time the machine spends on other work.
    ``state`` is the block to render (default: the shared one; a copy leaves it alone).
    """
    from kiln.sound._kernel import mix

    state = block if state is None else state
    out = np.zeros(BUFFER * 2, np.float32)
    silence = np.zeros(0, np.float32)
    times = []
    for _ in range(buffers):
        now = state[_shared.H_FRAMES] / SR
        t = time.thread_time()
        mix(state, out, silence, BUFFER, now, now)
        times.append(time.thread_time() - t)
    return np.array(times)


def hold(count: int, per_synth: int = 4) -> list:
    """``count`` held notes, ``per_synth`` to an instrument (default Synths, quiet)."""
    synths = []
    for k in range(count):
        if k % per_synth == 0:
            synths.append(kiln.Synth(polyphony=per_synth))
            synths[-1].volume = 0.02
        synths[-1].note_on(110.0 * 2 ** (k / 12))
    return synths


@MACOS_ONLY
@pytest.mark.slow
@pytest.mark.perf
def test_a_demo_load_of_12_voices_leaves_the_audio_thread_half_its_time():
    """About a demo's worth of voices (kick, hats, bass, a 4-note chord): 12 sounding.

    The fastest buffer, in CPU time, is at most half a buffer: the lowest of 5 rounds of
    12 buffers made on a fast core (``_overload.capacity_gate``), re-measured up to 3
    times. On a quiet machine a failure is a real defect (the voice is too costly).
    """
    from _overload import capacity_gate, load

    synths = hold(12)
    kernel_cpu(8)  # every voice past its first buffer
    assert int(voices[:, V_ACTIVE].sum()) == 12
    buffer = BUFFER / SR
    fastest = capacity_gate(lambda: float(kernel_cpu(12).min()), 0.5 * buffer, "12 voices")
    average, cores = load()
    print(
        f"\n12 voices: kernel CPU per buffer fastest {fastest * 1e3:.2f} ms"
        f" ({fastest / buffer:.0%}); load {average:.1f} on {cores} cores"
    )
    for synth in synths:
        synth.note_off()


@MACOS_ONLY
@pytest.mark.slow
@pytest.mark.perf
def test_the_voice_budget_fits_half_the_audio_threads_time():
    """``SOUNDING_MAX`` voices at the measured cost of one take at most half a buffer.

    One voice's cost is the slope of the kernel's fastest buffer over 0, 8 and 16 held
    voices, so the gate ties the measurement to the constant that would have to change.
    The three counts are measured in the same round, interleaved, on copies of one block
    (16 voices sounding, with 8 or all of them switched off), and rounds made on a slow
    core are left out (``_overload.capacity_gate``).
    """
    from _overload import capacity_gate, load

    from kiln.sound._kernel import SOUNDING_MAX

    synths = hold(16, per_synth=8)
    kernel_cpu(8)
    assert int(voices[:, V_ACTIVE].sum()) == 16
    states = []
    for count in (0, 8, 16):
        state = block.copy()
        rows = state[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(-1, VOICE_W)
        active = np.flatnonzero(rows[:, V_ACTIVE] != 0.0)
        rows[active[count:], V_ACTIVE] = 0.0
        states.append(state)

    def per_voice() -> float:
        costs = [float(kernel_cpu(4, state).min()) for state in states]
        return float(np.polyfit((0, 8, 16), costs, 1)[0])

    limit = 0.5 * (BUFFER / SR) / SOUNDING_MAX
    cost = capacity_gate(per_voice, limit, "one voice's cost per buffer")
    average, cores = load()
    print(
        f"\none voice: {cost * 1e3:.3f} ms of CPU per buffer; SOUNDING_MAX = {SOUNDING_MAX}"
        f" voices take {SOUNDING_MAX * cost / (BUFFER / SR):.0%} of a buffer; load"
        f" {average:.1f} on {cores} cores"
    )
    for synth in synths:
        synth.note_off()


def test_a_waiting_instruments_later_events_never_split_the_buffer():
    # A's release waits for its note to sound; its later timed note can't fire this buffer
    # either, so it must not end a render chunk (one-sample chunks that do nothing).
    from kiln.sound._kernel import EVENT_BUDGET, SCHED_BUDGET, _drain_events

    a = kiln.Synth()
    start = sample_time(block)
    a._note_on_at(start + 10, 220.0, 1.0)
    a._note_off_at(start + 10, 220.0)
    a._note_on_at(start + 50, 330.0, 1.0)
    next_at, waiting, scan, budget, sched = _drain_events(
        block, start, 0, -1.0, EVENT_BUDGET, SCHED_BUDGET
    )
    assert next_at == start + 10
    next_at, waiting, scan, budget, sched = _drain_events(
        block, start + 10, waiting, scan, budget, sched
    )
    assert waiting != 0  # the release waits for the next buffer ...
    assert next_at == float("inf")  # ... and so does +50: no chunk ends there
    drain_all()
    a.note_off()


def test_timed_events_are_validated():
    synth = kiln.Synth()
    for at in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="at"):
            synth._note_on_at(at, 220.0, 1.0)
    with pytest.raises(ValueError, match="ahead"):
        synth._note_on_at(sample_time(block) + 11 * SR, 220.0, 1.0)


def test_note_off_matches_within_a_quarter_semitone():
    synth = kiln.Synth()
    synth.note_on(440.0)
    one_buffer()
    synth.note_off(440.0 * 2 ** (0.2 / 12))  # the same note, computed another way
    one_buffer()
    assert held(synth) == []


def test_a_timed_event_already_past_fires_at_the_next_buffer():
    synth = kiln.Synth()
    render(0.01)
    synth._note_on_at(1.0, 220.0, 1.0)  # long past
    audio = one_buffer()
    assert audio[LATENCY] != 0.0
    synth._note_off_at(sample_time(block) + 50, 220.0)
    one_buffer()
    assert held(synth) == []


def test_a_new_instrument_prefers_a_slot_whose_notes_have_faded(monkeypatch):
    fading = kiln.Synth()
    fading.note_on(220.0)
    one_buffer()
    slot = fading._slot
    del fading
    one_buffer()  # released, still fading out
    quiet = next(s for s in range(_shared.MAX_INSTR) if s != slot and s in _shared._free_slots)
    monkeypatch.setattr(_shared, "_free_slots", [slot, quiet])
    synth = kiln.Synth()
    assert synth._slot == quiet
    other = kiln.Synth()  # every free slot sounds: the longest-free one
    assert other._slot == slot


def test_stream_settings_are_checked_offline():
    with pytest.raises(ValueError, match="sample_rate"):
        kiln.SoundStream().open(sample_rate=0)


def test_a_bad_polyphony_is_refused_before_portaudio_starts(monkeypatch):
    from kiln.sound import instrument

    started = []
    monkeypatch.setattr(instrument, "_preload_output", lambda: started.append(True))
    with pytest.raises(ValueError, match="polyphony"):
        kiln.Synth(polyphony=0)
    assert not started
