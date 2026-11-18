"""``agents.Voices`` and the analog voice's rhythm: the agents heard, playing their rules."""

import gc
import math

import numpy as np
import pytest
from conftest import at

import kiln
from kiln import _state, agents
from kiln.sound import _shared, effects, offline
from kiln.sound._shared import (
    A_CUTOFF,
    A_RHYTHM_DEPTH_AMP,
    A_RHYTHM_DEPTH_CUTOFF,
    A_RHYTHM_PHASE,
    A_RHYTHM_RATE,
    A_RHYTHM_WAVE,
    EV_CONTROL,
    EV_RULE,
    H_FRAMES,
    H_SR,
    P_CTRL,
    P_PAN,
)
from kiln.sound._shared import H_SCHED_N as H_SCHED
from kiln.testing import pinned_clock


def sine():
    """A plain sine voice: the envelope of its note is its gain."""
    synth = kiln.Synth()
    synth.osc1_wave, synth.osc2_level, synth.drift, synth.drive = "sine", 0.0, 0.0, 0.0
    synth.filter_type, synth.cutoff, synth.attack, synth.release = "lp", 20000.0, 0.0, 0.01
    return synth


def control(instrument, index, value, at=0.0):
    instrument._push(EV_CONTROL, float(index), float(value), float(at))


def rule(instrument, rate, phase, at):
    """Anchors ``instrument``'s rhythm on sample ``at``: ``rate``, at ``phase`` there."""
    sr = float(_shared.block[H_SR])
    instrument._push(EV_RULE, float(rate), (phase - rate * at / sr) % 1.0, float(at))


def param(instrument, index):
    return float(_shared.block[_shared.param(instrument._slot, index)])


def average(x, freq=1000.0):
    """``x`` averaged over one period of ``freq`` twice, centred: no delay.

    Each average has its zeros on the carrier's harmonics; two in a row also keep out
    the sidebands a moving gain puts beside them.
    """
    period = np.ones(int(round(float(_shared.block[H_SR]) / freq)))
    twice = np.convolve(period, period)
    return np.convolve(x, twice / twice.sum(), "same")


def envelope(audio, freq=1000.0):
    """The gain of a steady ``freq`` sine, demodulated (as ``average`` smooths it)."""
    t = np.arange(len(audio)) / float(_shared.block[H_SR])
    i = average(audio * np.cos(2 * np.pi * freq * t), freq)
    q = average(audio * np.sin(2 * np.pi * freq * t), freq)
    return 2.0 * np.hypot(i, q)


# --- the kernel: the rule, per sample


@pytest.mark.parametrize("wave", [0, 1])
def test_the_analog_voice_plays_the_rule_on_every_sample_from_its_anchor(wave):
    """Two anchors in the middle of buffers: the gain follows the rule to the sample."""
    synth = sine()
    sr = float(_shared.block[H_SR])
    start = float(_shared.block[H_FRAMES])
    a = start + 300.0  # inside a buffer (256 frames each)
    b = a + 4800.0 + 77.0
    p2 = (3.0 * (b - a) / sr) % 1.0  # continuous at b
    control(synth, P_CTRL + A_RHYTHM_DEPTH_AMP, 0.5)
    control(synth, P_CTRL + A_RHYTHM_WAVE, wave)
    for when, rate, phase in ((a, 3.0, 0.0), (b, 7.0, p2)):
        rule(synth, rate, phase, when)
    synth.note_on(1000.0)
    out = offline.render(0.6)[:, 0].astype(np.float64)
    synth.note_off()
    made = start + np.arange(len(out)) - _shared.limiter_latency()  # the sample each was made
    phase = np.where(made < b, 3.0 * (made - a) / sr, p2 + 7.0 * (made - b) / sr) % 1.0
    w = np.sin(2 * np.pi * phase) if wave == 0 else 4 * np.abs((phase - 0.25) % 1 - 0.5) - 1
    gain = np.where(made < a, 1.0, 1.0 + 0.5 * w)
    ratio = envelope(out) / average(gain)  # the gain, smoothed as the demodulation smooths
    steady = slice(2400, len(out) - 2400)
    level = np.median(ratio[steady])
    assert np.abs(ratio[steady] / level - 1.0).max() < 1e-3
    del synth


def test_with_both_depths_at_zero_a_synth_sounds_as_before():
    """A new Synth has no rhythm: the controls start at 0 and cost nothing."""
    synth = sine()
    assert param(synth, P_CTRL + A_RHYTHM_DEPTH_AMP) == 0.0
    assert param(synth, P_CTRL + A_RHYTHM_DEPTH_CUTOFF) == 0.0
    synth.note_on(1000.0)
    out = offline.render(0.3)[:, 0].astype(np.float64)
    synth.note_off()
    level = envelope(out)[2400:-2400]
    assert level.std() / level.mean() < 1e-4


def test_saw_and_square_cross_their_edges_without_a_step():
    """The rhythm's saw and square jump twice a cycle; the gain crosses over 2 ms instead."""
    for wave in (2, 3):
        synth = sine()
        start = float(_shared.block[H_FRAMES])
        control(synth, P_CTRL + A_RHYTHM_DEPTH_AMP, 0.5)
        control(synth, P_CTRL + A_RHYTHM_WAVE, wave)
        rule(synth, 2.0, 0.0, start)
        synth.note_on(1000.0)
        level = envelope(offline.render(1.0)[:, 0].astype(np.float64))[2400:-2400]
        synth.note_off()
        # an edge from 0.5 to 1.5 over a 2 ms raised cosine (96 samples) moves the gain by
        # at most pi/2 / 96 of its swing a sample, and at its middle, not at its ends
        assert np.abs(np.diff(level)).max() < level.max() / 96 * np.pi / 2 * 1.05, wave
        del synth


@pytest.mark.parametrize("wave", [2, 3])
def test_the_edge_window_meets_the_wave_on_both_sides(wave):
    """The saw's window ended at +-1 where the ramp is at 1 - 2 edge."""
    from kiln.sound._kernel import _rhythm_wave

    edge, tiny = 0.0025, 1e-9
    for t in (0.5 - edge, 0.5 + edge) + ((edge, 1.0 - edge) if wave == 3 else ()):
        before, after = _rhythm_wave(wave, t - tiny, edge), _rhythm_wave(wave, t + tiny, edge)
        assert abs(before - after) < 1e-6, (wave, t, before, after)


# --- Voices: the slots


def test_a_slot_goes_to_the_most_salient_agent_and_keeps_it_on_a_tie(hooks):
    pop = agents.Population(5)
    voices = agents.Voices(pop, voice=sine, foreground=1, hold=0.0)  # swaps at once
    assert len(voices.instruments) == 1 and voices.instruments[0].polyphony == 1
    voices.update(salience=np.array([0.1, 0.9, 0.3, 0.2, 0.0]))
    assert voices.ids.tolist() == [1]
    voices.update(salience=np.array([0.1, 0.5, 0.5, 0.2, 0.0]))  # a tie: the holder keeps it
    assert voices.ids.tolist() == [1]
    voices.update(salience=np.array([0.1, 0.5, 0.6, 0.2, 0.0]))
    assert voices.ids.tolist() == [2]
    pop.kill(np.array([2]))  # the agent sounding dies: its slot goes to the next one
    voices.update(salience=np.array([0.1, 0.5, 0.2, 0.0]))
    assert voices.ids.tolist() == [1]
    offline.render(0.05)
    del voices
    gc.collect()


def test_more_slots_than_agents_leave_the_rest_free_and_zero_slots_make_no_instrument(hooks):
    pop = agents.Population(2)
    voices = agents.Voices(pop, voice=sine, foreground=3)
    voices.update()
    assert sorted(voices.ids.tolist()) == [-1, 0, 1]
    assert agents.Voices(pop, foreground=0).instruments == ()
    with pytest.raises(ValueError, match="foreground"):
        agents.Voices(pop, foreground=-1)
    offline.render(0.05)
    del voices
    gc.collect()


def test_a_voice_must_be_an_instrument_that_plays_a_rhythm():
    pop = agents.Population(2)
    with pytest.raises(ValueError, match="Synth or a kiln.Pluck"):
        agents.Voices(pop, voice=kiln.Kick, foreground=1)
    gc.collect()


def test_bind_refuses_what_a_voice_cannot_play():
    pop = agents.Population(2, pitch=220.0)
    other = agents.Population(2)
    a = agents.Rhythm(pop, rate=1.0, name="a")
    b = agents.Rhythm(pop, rate=2.0, name="b")
    voices = agents.Voices(pop, voice=sine, foreground=1)
    with pytest.raises(ValueError, match="same Rhythm"):
        voices.bind(amp=a, cutoff=(b, 400.0, 2400.0))
    with pytest.raises(ValueError, match="another population"):
        voices.bind(amp=agents.Rhythm(other, rate=1.0))
    with pytest.raises(ValueError, match="20 <= low <= high"):
        voices.bind(cutoff=(a, 2400.0, 400.0))
    with pytest.raises(ValueError, match="not a field"):
        voices.bind(amp=a, pitch="nope")
    voices.bind(amp=a, cutoff=(a, 400.0, 1600.0), pitch="pitch")
    assert voices in a._voices
    voices.bind(amp=b)
    assert voices not in a._voices and voices in b._voices
    del voices
    gc.collect()


# --- Voices: what the audio is given


def test_the_audio_gets_the_slot_agents_rule_at_the_render_horizon(hooks):
    pop = agents.Population(3, rate=np.array([0.5, 1.5, 0.25]), pitch=np.array([200.0, 300.0, 400]))
    breath = agents.Rhythm(pop, rate="rate", depth=0.3, wave=agents.Wave.TRIANGLE)
    with pinned_clock(60), offline.rendering():
        voices = agents.Voices(pop, voice=sine, foreground=1)
        voices.bind(amp=breath, cutoff=(breath, 400.0, 1600.0), pitch="pitch", pan=-0.5)
        salience = np.array([0.0, 1.0, 0.0])
        for frame in range(30):
            at(frame)
            if frame == 20:
                pop.rate[1] = 3.0  # a change: anchored at this frame's horizon
                _, horizon = effects._heard_horizon()
            voices.update(salience)
            _state.run_frame_hooks()
            offline.render(1 / 60)
        synth = voices.instruments[0]
        assert breath._clock == "sound" and voices.ids.tolist() == [pop.id[1]]
        assert pop.rhythm_time[1] == pytest.approx(horizon, abs=1e-12)
        assert param(synth, P_CTRL + A_RHYTHM_RATE) == 3.0
        at_zero = (pop.rhythm_phase[1] - 3.0 * horizon) % 1.0  # the rule's phase at sample 0
        assert param(synth, P_CTRL + A_RHYTHM_PHASE) == pytest.approx(at_zero, abs=1e-9)
        assert param(synth, P_CTRL + A_RHYTHM_DEPTH_AMP) == pytest.approx(0.3)
        assert param(synth, P_CTRL + A_RHYTHM_DEPTH_CUTOFF) == pytest.approx(1.0)  # 2 octaves
        assert param(synth, P_CTRL + A_CUTOFF) == pytest.approx(800.0)  # their middle
        assert param(synth, P_CTRL + A_RHYTHM_WAVE) == 1.0  # Wave.TRIANGLE
        assert param(synth, P_PAN) == -0.5
        voices.instruments[0].note_off()
    del voices
    gc.collect()


def test_an_update_refused_for_a_bad_pitch_leaves_the_rhythm_s_change_for_the_next(hooks):
    pop = agents.Population(3, rate=np.array([0.5, 1.5, 0.25]), pitch=np.array([200.0, 300.0, 400]))
    breath = agents.Rhythm(pop, rate="rate", depth=0.3)
    with pinned_clock(60), offline.rendering():
        voices = agents.Voices(pop, voice=sine, foreground=1)
        voices.bind(amp=breath, pitch="pitch")
        salience = np.array([0.0, 1.0, 0.0])
        for frame in range(30):
            at(frame)
            if frame == 20:
                pop.rate[1] = 3.0
                pop.pitch[1] = np.nan
                with pytest.raises(ValueError, match="pitch field .* finite"):
                    voices.update(salience)
                pop.pitch[1] = 300.0
            voices.update(salience)
            _state.run_frame_hooks()
            offline.render(1 / 60)
        assert param(voices.instruments[0], P_CTRL + A_RHYTHM_RATE) == 3.0
        voices.instruments[0].note_off()
    del voices
    gc.collect()


def test_without_sound_in_use_the_voices_play_with_the_rhythm_off(hooks):
    pop = agents.Population(1, rate=1.0)
    breath = agents.Rhythm(pop, rate="rate", depth=0.3)
    voices = agents.Voices(pop, voice=sine, foreground=1)
    voices.bind(amp=breath)
    with pinned_clock(60):
        for frame in range(5):
            at(frame)
            voices.update()
            _state.run_frame_hooks()
            offline.render(1 / 60)  # rendered, but no recording in progress: Kiln's clock
    assert breath._clock == "kiln"
    assert param(voices.instruments[0], P_CTRL + A_RHYTHM_DEPTH_AMP) == 0.0
    voices.instruments[0].note_off()
    offline.render(0.05)
    del voices
    gc.collect()


def test_a_change_written_after_the_voices_update_is_heard_at_the_next_horizon(hooks):
    """The M-c case: a rate written after ``voices.update`` never rewinds what was sent."""
    pop = agents.Population(1, rate=1.0)
    breath = agents.Rhythm(pop, rate="rate", depth=0.3)
    with pinned_clock(60), offline.rendering():
        voices = agents.Voices(pop, voice=sine, foreground=1)
        voices.bind(amp=breath)
        for frame in range(40):
            at(frame)
            voices.update()
            if frame == 30:
                sent = breath._sent
                pop.rate[:] = 2.0  # after the update, in the same App.update
                breath.anchor(time=sent - 0.05)  # even asked for earlier, it is not rewound
                assert pop.rhythm_time[0] == sent
            _state.run_frame_hooks()
            offline.render(1 / 60)
        assert param(voices.instruments[0], P_CTRL + A_RHYTHM_RATE) == 2.0
        assert pop.rhythm_time[0] >= sent  # never rewound; and the audio plays that anchor
        anchored = param(voices.instruments[0], P_CTRL + A_RHYTHM_PHASE) + 2.0 * pop.rhythm_time[0]
        assert (anchored - pop.rhythm_phase[0] + 0.5) % 1.0 - 0.5 == pytest.approx(0.0, abs=1e-9)
        voices.instruments[0].note_off()
    del voices
    gc.collect()


# --- explicit anchors while a Voices plays the rhythm

# The audio's rule is read back from the kernel every CHUNK samples. 32 divides a frame
# (800 samples at 60 fps) and the buffer (256), so the horizon, where a rule changes, is
# always a chunk's edge: a change never falls inside a chunk, where the read-back would
# credit the chunk's start with the new rate. The gates read the same at 8 (the error
# and the jumps to two digits); at 80, which doesn't divide 256, jumps reach 1e-3.
CHUNK = 32


def fine_run(
    fps,
    frames,
    *,
    rate=1.0,
    before=None,
    after=None,
    salience=None,
    settle=0.3,
    stats=None,
    foreground=1,
    hold=0.25,
    margin=0.0,
):
    """Breathing agents with a Voices; each slot's rule is read from the kernel every CHUNK
    samples.

    ``before(frame, pop, breath)`` runs in App.update before ``voices.update``, and
    ``after`` after it; ``salience(frame)`` (or ``salience(frame, pop)``, when it takes
    two) picks who sounds (one agent by default; give ``rate`` one per agent for more).
    The drawing is, per slot, the phase of the agent the slot plays at the drawn heard
    time (a new agent from the horizon of the update that gave it the slot), while it
    lives.
    Returns the largest drawing-versus-audio error in ms over the slots (the phase gap at
    each drawn heard time over the rate the audio plays there) and the largest jump of
    the audio's phase between chunks, in cycles, but at a frame whose slot changed
    hands. A ``stats`` dict gets slot 0's drawing, ``(heard time, phase)`` per frame, the
    most events ever waiting in the queue and rows in use in the schedule, and the swaps.
    """
    import inspect

    rates = np.atleast_1d(np.asarray(rate, dtype=np.float64))
    pop = agents.Population(len(rates), rate=rates, pitch=1000.0)
    breath = agents.Rhythm(pop, rate="rate", depth=0.5)
    sr = float(_shared.block[H_SR])
    two = salience is not None and len(inspect.signature(salience).parameters) == 2
    heard = [[] for _ in range(foreground)]
    drawn = [[] for _ in range(foreground)]
    swaps = [[] for _ in range(foreground)]
    holders = [[] for _ in range(foreground)]  # (heard time it plays an agent from, its id)
    with pinned_clock(fps), offline.rendering():
        voices = agents.Voices(pop, voice=sine, foreground=foreground, hold=hold, margin=margin)
        voices.bind(amp=breath, pitch="pitch")
        synths = voices.instruments
        for frame in range(frames):
            at(frame)
            if before:
                before(frame, pop, breath)
            held = voices.ids
            _, horizon = effects._heard_horizon()  # the one voices.update reads
            chosen = None if salience is None else salience(frame, pop) if two else salience(frame)
            voices.update(chosen)
            for k, new in enumerate(voices.ids):
                if new != held[k]:
                    swaps[k].append(len(heard[k]))  # the slot's rule changes hands there
                    holders[k].append((horizon, int(new)))
            if after:
                after(frame, pop, breath)
            _state.run_frame_hooks()
            now = breath._now()
            phase = breath.phase()
            for k in range(foreground):
                sounding = [i for t, i in holders[k] if t <= now][-1:] or [int(held[k])]
                row = int(np.searchsorted(pop.id, sounding[0]))
                alive = sounding[0] >= 0 and row < len(pop) and pop.id[row] == sounding[0]
                drawn[k].append((now, float(phase[row]) if alive else np.nan))
            total, done = int(round(sr / fps)), 0
            while done < total:
                n = min(CHUNK, total - done)
                offline.render(n / sr)
                done += n
                s = float(_shared.block[H_FRAMES]) - 1.0  # the last sample made
                for k, synth in enumerate(synths):
                    r = param(synth, P_CTRL + A_RHYTHM_RATE)
                    p = param(synth, P_CTRL + A_RHYTHM_PHASE) + r * s / sr
                    heard[k].append((s, p % 1.0, r))
            if stats is not None:
                waiting = _shared.block[_shared.H_EV_WRITE] - _shared.block[_shared.H_EV_READ]
                stats["queue"] = max(stats.get("queue", 0), int(waiting))
                stats["schedule"] = max(stats.get("schedule", 0), int(_shared.block[H_SCHED]))
        for synth in synths:
            synth.note_off()
        offline.render(0.05)
    if stats is not None:
        stats["drawn"] = np.array(drawn[0])
        stats["swaps"] = sum(len(k) for k in swaps)
    settled = slice(int(settle * fps), None)  # past the first frames, before the rule is on
    error_ms, jump = 0.0, 0.0
    for k in range(foreground):
        slot, seen = np.array(heard[k]), np.array(drawn[k])[settled]
        seen = seen[np.isfinite(seen[:, 1])]  # while the slot plays a living agent
        samples = seen[:, 0] * sr
        i = np.searchsorted(slot[:, 0], samples).clip(1, len(slot) - 1)
        audio = slot[i, 1] - slot[i, 2] * (slot[i, 0] - samples) / sr  # back to the sample
        gap = np.abs((audio - seen[:, 1] + 0.5) % 1.0 - 0.5)
        if len(gap):
            error_ms = max(error_ms, 1e3 * (gap / np.maximum(slot[i, 2], 1e-9)).max())
        expected = slot[1:, 2] * np.diff(slot[:, 0]) / sr
        steps = np.abs((np.diff(slot[:, 1]) - expected + 0.5) % 1.0 - 0.5)
        steps[: int(settle * sr / CHUNK)] = 0.0
        for i in swaps[k]:  # a new agent's rule starts where the old one's left off: not a jump
            steps[i : i + int(0.05 * sr / CHUNK)] = 0.0
        jump = max(jump, steps.max())
    return error_ms, jump


def test_a_change_before_the_update_is_heard_where_it_is_drawn(hooks):
    def change(frame, pop, breath):
        if frame == 30:
            pop.rate[:] = 2.0

    error_ms, jump = fine_run(60, 60, before=change)
    assert error_ms <= 2.0 and jump < 1e-3, (error_ms, jump)


def test_an_anchor_after_the_update_never_rewrites_what_the_audio_played(hooks):
    """Probe B: 0.2 -> 2.5 Hz before the update is sent; back to 0.2 after it, anchored."""

    def change(frame, pop, breath):
        if frame == 30:
            pop.rate[:] = 2.5

    def back(frame, pop, breath):
        if frame == 30:
            pop.rate[:] = 0.2
            breath.anchor()

    error_ms, jump = fine_run(60, 60, rate=0.2, before=change, after=back)
    assert error_ms <= 2.0 and jump < 1e-3, (error_ms, jump)


def test_every_future_anchor_is_sent_in_order(hooks):
    """Probe D: two anchors ahead of the horizon in one frame; the audio plays both."""

    def ahead(frame, pop, breath):
        if frame == 30:
            sent = breath._sent
            pop.rate[:] = 2.0
            breath.anchor(time=sent + 0.1)
            pop.rate[:] = 0.5
            breath.anchor(time=sent + 0.2)

    error_ms, jump = fine_run(60, 60, after=ahead)
    assert error_ms <= 2.0 and jump < 1e-3, (error_ms, jump)


def test_an_anchor_already_sent_is_never_replaced_by_an_earlier_change(hooks):
    """Probe E: a future anchor is sent, then a change comes before it."""

    def ahead(frame, pop, breath):
        if frame == 30:
            pop.rate[:] = 2.0
            breath.anchor(time=breath._sent + 0.3)

    def earlier(frame, pop, breath):
        if frame == 33:
            pop.rate[:] = 0.5

    error_ms, jump = fine_run(60, 80, before=earlier, after=ahead)
    assert error_ms <= 2.0 and jump < 1e-3, (error_ms, jump)


def test_a_rhythm_plays_through_one_voices_at_a_time():
    """Probe C: a second Voices on the same rhythm would never hear its changes."""
    pop = agents.Population(1, rate=1.0)
    breath = agents.Rhythm(pop, rate="rate")
    lead = agents.Voices(pop, voice=sine, foreground=1)
    lead.bind(amp=breath)
    pad = agents.Voices(pop, voice=sine, foreground=1)
    with pytest.raises(ValueError, match="already played by another Voices"):
        pad.bind(amp=breath)
    with pytest.raises(ValueError, match="already played by another Voices"):
        pad.bind(cutoff=(breath, 400.0, 1600.0))
    lead.bind(amp=breath)  # the same Voices again is fine
    lead.bind()  # it lets go
    pad.bind(amp=breath)
    del lead
    gc.collect()
    other = agents.Voices(pop, voice=sine, foreground=1)
    del pad
    gc.collect()
    other.bind(amp=breath)  # once the one that played it is gone
    del other
    gc.collect()


def test_an_unsent_anchor_never_goes_before_the_segment_it_follows(hooks):
    """A later change replaces an unsent anchor, earlier than a sent one."""
    state = {}

    def changes(frame, pop, breath):
        if frame == 30:
            state["T"] = breath._sent + 0.5
            pop.rate[:] = 2.0
            breath.anchor(time=state["T"])  # A, sent at this frame's update
        if frame == 34:
            pop.rate[:] = 0.5
            breath.anchor(time=state["T"])  # B, unsent: A goes into the ring
            pop.rate[:] = 1.6
            breath.anchor(time=breath._sent + 0.02)  # C, unsent, asked for before A

    error_ms, jump = fine_run(60, 140, before=changes)
    assert error_ms <= 2.0 and jump < 1e-3, (error_ms, jump)


def test_a_slot_that_changes_hands_plays_nothing_scheduled_for_its_last_agent(hooks):
    """Agent 0 has an anchor sent 0.4 s ahead when agent 1 takes the slot."""

    def ahead(frame, pop, breath):
        if frame == 30:
            pop.rate[0] = 2.0
            breath.anchor(time=breath._default() + 0.4)

    def salience(frame):
        return np.array([1.0, 0.0]) if frame < 33 else np.array([0.0, 1.0])

    error_ms, jump = fine_run(60, 120, rate=[1.0, 1.7], before=ahead, salience=salience)
    assert error_ms <= 2.0 and jump < 1e-3, (error_ms, jump)


def test_two_unsent_anchors_before_the_horizon_continue_from_what_was_sent(hooks):
    """Both land between the last horizon and the next; the audio played
    neither, so the next update continues from the segment it did play."""

    def two(frame, pop, breath):
        if frame == 30:
            sent = breath._sent
            pop.rate[:] = 2.5
            breath.anchor(time=sent + 0.001)
            pop.rate[:] = 0.4
            breath.anchor(time=sent + 0.002)

    error_ms, jump = fine_run(60, 80, before=two)
    assert error_ms <= 2.0 and jump < 1e-3, (error_ms, jump)


def test_a_resend_after_a_clock_switch_covers_the_anchors_queued_before_it(hooks):
    """A clock switch moves every anchor (a new time base) and sends
    them all again; whatever the slot had queued is covered by the rule sent again."""

    def ahead(frame, pop, breath):
        if frame == 30:
            pop.rate[:] = 2.0
            breath.anchor(time=breath._sent + 0.5)
        if frame == 41:
            effects._offline_renders += 1  # sound in use again: the heard clock is back

    def off(frame, pop, breath):
        if frame == 40:  # one frame with sound not in use, and 6 ms more heard meanwhile
            effects._offline_renders -= 1
            offline.render(0.006)

    # measured from frame 45 on: the switch frames' own drawing is on Kiln's clock
    error_ms, _ = fine_run(60, 90, before=ahead, after=off, settle=0.75)
    assert error_ms <= 2.0, error_ms


def test_many_anchors_ahead_neither_flood_the_queue_nor_drift(hooks):
    """A new anchor ahead every frame for 40 frames, each one sent."""

    def ahead(frame, pop, breath):
        if 30 <= frame < 70:
            pop.rate[:] = 1.0 + 0.01 * frame
            breath.anchor(time=breath._sent + 0.3 + 0.002 * frame)

    error_ms, jump = fine_run(60, 160, before=ahead)
    assert error_ms <= 2.0 and jump < 1e-3, (error_ms, jump)


def test_a_clock_reset_while_sound_plays_is_no_slip(hooks):
    """Kiln's clock jumping is no step of the heard clock to absorb."""

    def reset(frame, pop, breath):
        if frame == 30:
            pop.rate[:] = 2.0
        if frame == 50:
            kiln.clock.reset()
        if frame == 55:
            pop.rate[:] = 0.7

    error_ms, jump = fine_run(60, 120, before=reset)
    assert error_ms <= 2.0 and jump < 1e-3, (error_ms, jump)


def test_two_trios_on_one_sample_are_never_resent_out_of_order(hooks):
    """X then A on one sample (A holds); a later change must not send X
    again after A."""
    state = {}

    def changes(frame, pop, breath):
        if frame == 30:
            state["T"] = breath._sent + 0.3
            pop.rate[:] = 2.0
            breath.anchor(time=state["T"])  # X, sent
        if frame == 32:
            pop.rate[:] = 0.5
            breath.anchor(time=state["T"])  # A, on X's sample, sent after it
        if frame == 34:
            pop.rate[:] = 1.3
            breath.anchor(time=state["T"] + 0.2)  # B

    error_ms, jump = fine_run(60, 120, before=changes)
    assert error_ms <= 2.0 and jump < 1e-3, (error_ms, jump)


@pytest.mark.parametrize("before", [254, 255])
def test_an_anchor_is_one_event_so_a_full_budget_never_tears_it(hooks, before):
    """``before`` other events fall due on the sample of a
    rate change, just short of the ``SCHED_BUDGET`` (256) a buffer applies. The anchor is
    one event (rate and phase at sample 0), so it applies whole on its sample; sent as
    three (rate, phase, anchor sample), it straddled the budget's end and for one buffer
    played the new rate from the old anchor."""
    from kiln.sound._kernel import SCHED_BUDGET

    filler = sine()  # another instrument whose controls take up the budget

    def change(frame, pop, breath):
        if frame == 30:
            pop.rate[:] = 2.0
            _, horizon = effects._heard_horizon()
            for _ in range(before):  # queued first, so they apply first on that sample
                control(filler, P_PAN, 0.0, effects._sample_at(horizon))

    assert before < SCHED_BUDGET
    error_ms, jump = fine_run(60, 60, before=change)
    assert error_ms <= 2.0 and jump < 1e-3, (error_ms, jump)


def noisy(monkeypatch, error):
    """The heard clock read with ``error(frame)`` seconds less than it is (a jittery DAC
    time, a stale reading, an offline render in two-frame chunks); the horizon as it is."""
    real = effects._heard_horizon
    frame = {"n": 0}

    def reading():
        heard, horizon = real()
        return heard - error(frame["n"]), horizon

    monkeypatch.setattr(effects, "_heard_horizon", reading)
    return frame


@pytest.mark.parametrize(
    "noise",
    ["alternating 0/3 ms", "a stall every other frame", "one stale reading of 3 ms"],
)
def test_noise_on_the_heard_clock_never_drifts_the_rhythm_nor_floods_the_queue(
    hooks, monkeypatch, noise
):
    """A reading a little behind is transient; the rhythm keeps its
    time base (no drift), and the audio gets nothing it didn't need (a bounded queue)."""

    def error(frame):
        if not 30 <= frame < 100:
            return 0.0
        if noise.startswith("alternating"):
            return 0.003 * (frame % 2)
        if noise.startswith("a stall"):
            return (frame % 2) / 60  # the heard clock stands still on odd frames
        return 0.003 if frame == 40 else 0.0

    def changes(frame, pop, breath):
        clock["n"] = frame
        if frame in (35, 70, 100):
            pop.rate[:] = {35: 1.5, 70: 0.7, 100: 1.2}[frame]
        for t in range(1, 4):  # anchors ahead every frame, as D1' has them
            if 30 <= frame < 70 and frame % 10 == t:
                breath.anchor(time=breath._sent + 0.1 * t)

    clock = {"n": 0}
    clean = {}
    fine_run(60, 140, before=changes, stats=clean)
    clock = noisy(monkeypatch, error)
    stats = {}
    error_ms, _ = fine_run(60, 140, before=changes, stats=stats, settle=1.75)
    drift = (stats["drawn"][-1, 1] - clean["drawn"][-1, 1] + 0.5) % 1.0 - 0.5
    assert abs(drift) < 1e-9, drift  # in cycles, at the last frame, the noise long gone
    assert error_ms <= 2.0, error_ms
    assert stats["queue"] <= clean["queue"] and stats["schedule"] <= clean["schedule"] + 3


def test_a_recording_that_renders_nothing_for_a_while_freezes_the_rhythm(hooks):
    """With offline.rendering() on, frames run, nothing is rendered."""
    pop = agents.Population(1, rate=1.0, pitch=1000.0)
    breath = agents.Rhythm(pop, rate="rate", depth=0.5)
    phases, waiting = [], 0
    with pinned_clock(60), offline.rendering():
        voices = agents.Voices(pop, voice=sine, foreground=1)
        voices.bind(amp=breath, pitch="pitch")
        for frame in range(1500):
            at(frame)
            voices.update()
            _state.run_frame_hooks()
            phases.append(float(breath.phase()[0]))
            if frame < 30:
                offline.render(1 / 60)
            queued = _shared.block[_shared.H_EV_WRITE] - _shared.block[_shared.H_EV_READ]
            waiting = max(waiting, int(queued))
        voices.instruments[0].note_off()
        offline.render(0.05)
    assert waiting < 32  # the queue holds a frame's controls at most
    assert np.ptp(phases[31:]) == 0.0  # the heard clock stands still, and so does the rhythm


@pytest.mark.parametrize("latency", [-0.02, 0.02, -0.3])
def test_a_change_of_display_latency_moves_the_drawing_by_it_at_once(hooks, latency):
    """The knob is set live, both ways; it is no step of the clock, also when it goes
    down by more than a step back the clock holds (wireless speakers can need -0.3)."""
    pop = agents.Population(1, rate=1.0, pitch=1000.0)
    breath = agents.Rhythm(pop, rate="rate", depth=0.5)
    phases = []
    try:
        with pinned_clock(60), offline.rendering():
            voices = agents.Voices(pop, voice=sine, foreground=1)
            voices.bind(amp=breath, pitch="pitch")
            for frame in range(60):
                at(frame)
                if frame == 40:
                    kiln.master.display_latency = latency
                voices.update()
                _state.run_frame_hooks()
                phases.append(float(breath.phase()[0]))
                offline.render(1 / 60)
            voices.instruments[0].note_off()
            offline.render(0.05)
    finally:
        kiln.master.display_latency = 0.0
    step = (np.diff(phases) + 0.5) % 1.0 - 0.5
    assert step[39] == pytest.approx(1 / 60 + latency, abs=1e-9)  # moved by it, at once
    np.testing.assert_allclose(step[40:], 1 / 60, atol=1e-9)  # then on as before


@pytest.mark.parametrize("latency", [-0.02, 0.02])
def test_display_latency_moves_the_drawing_and_never_the_sound(hooks, latency):
    """With a Voices bound, a change of the knob moves the drawing by it,
    at once; the audio plays on with no jump; and from then on, through later changes of
    rate, the audio plays on sample ``t * sr`` what the drawing reads at ``t``. That
    sample is heard when ``master.time`` is ``t + display_latency``: the picture leads the
    sound by the knob's value, the time a frame takes to be seen."""

    def changes(frame, pop, breath):
        if frame in (35, 70, 100):
            pop.rate[:] = {35: 1.5, 70: 0.7, 100: 1.2}[frame]
        if frame == 40:
            kiln.master.display_latency = latency

    stats = {}
    try:
        error_ms, jump = fine_run(60, 140, before=changes, stats=stats)
    finally:
        kiln.master.display_latency = 0.0
    drawn = stats["drawn"]
    assert drawn[40, 0] - drawn[39, 0] == pytest.approx(1 / 60 + latency, abs=1e-9)
    moved = (drawn[40, 1] - drawn[39, 1] + 0.5) % 1.0 - 0.5
    assert moved == pytest.approx(1.5 * (1 / 60 + latency), abs=1e-9)
    assert error_ms <= 2.0 and jump < 1e-3, (error_ms, jump)


@pytest.mark.parametrize("how", ["kill", "hand-over"])
def test_a_rule_queued_ahead_for_a_new_holder_follows_its_later_changes(hooks, how):
    """A has an anchor 0.4 s ahead; the slot passes to B (A dies, or B is
    more salient), whose rule is queued on A's sample to cover it; then B's rate changes,
    before that sample. What is queued there must follow the change."""

    def changes(frame, pop, breath):
        if frame == 38:
            pop.rate[0] = 2.0
            breath.anchor(time=breath._default() + 0.4)
        if frame == 42 and how == "kill":
            pop.kill(pop.id == 0)
        if frame == 50:
            pop.rate[:] = pop.rate * 1.3

    def salience(frame):
        return np.array([1.0, 0.0]) if frame < 42 else np.array([0.0, 1.0])

    rates, chosen = ([1.0, 1.7, 0.6], None) if how == "kill" else ([1.0, 1.7], salience)
    error_ms, jump = fine_run(60, 140, rate=rates, before=changes, salience=chosen, settle=1.2)
    assert error_ms <= 2.0 and jump < 1e-3, (error_ms, jump)


# --- the foreground: hysteresis, births and deaths, click-free swaps


def held_notes(voices):
    """How many notes the kernel holds on the voices' instruments (release tails not)."""
    slots = {instrument._slot for instrument in voices.instruments}
    count = 0
    for k in range(_shared.MAX_VOICES):
        v = _shared.VOICE_OFF + k * _shared.VOICE_W
        row = _shared.block[v : v + _shared.V_STATE]
        if row[_shared.V_ACTIVE] and row[_shared.V_GATE] > 0 and int(row[_shared.V_INSTR]) in slots:
            count += 1
    return count


def test_foreground_never_sounds_more_than_its_slots(hooks):
    """64 agents, 8 slots, salience churning, births and deaths, the population falling
    to 3 and growing back: the slots play living agents, each in one slot, a free slot is
    always taken, and the kernel holds exactly one note per slot that plays an agent (a
    freed slot releases its note; a note is never doubled)."""
    rng = np.random.default_rng(5)
    pop = agents.Population(64, rate=rng.uniform(0.2, 0.6, 64), pitch=220.0)
    breath = agents.Rhythm(pop, rate="rate", depth=0.3, rng=rng)
    sizes = []
    with pinned_clock(60), offline.rendering():
        voices = agents.Voices(pop, voice=sine, foreground=8)
        voices.bind(amp=breath, pitch="pitch")
        for frame in range(300):
            at(frame)
            if frame < 120 and len(pop) > 3:  # down to 3, a few at a time
                pop.kill(rng.choice(len(pop), size=min(len(pop) - 3, 2), replace=False))
            elif frame >= 160 and frame % 3 == 0:  # and back up, with deaths along the way
                pop.spawn(2, rate=rng.uniform(0.2, 0.6), pitch=220.0)
                pop.kill(rng.choice(len(pop), size=int(rng.integers(0, 2)), replace=False))
            voices.update(rng.uniform(0.0, 1.0, len(pop)))
            ids = voices.ids
            sounding = ids[ids >= 0]
            assert len(set(sounding)) == len(sounding)
            assert np.isin(sounding, pop.id).all()
            assert len(sounding) == min(8, len(pop))  # a free slot is always taken
            _state.run_frame_hooks()
            offline.render(1 / 60)  # past the horizon: the frame's notes have started
            assert held_notes(voices) == len(sounding), frame
            sizes.append(len(pop))
        assert min(sizes) == 3 and max(sizes[200:]) > 8
        for synth in voices.instruments:
            synth.note_off()
        offline.render(0.3)
    del voices
    gc.collect()


def slots_over(steps, salience, *, fps=60, n=64, foreground=8, kill=None, **options):
    """The slots' ids after each of ``steps`` frames at ``fps`` on a pinned clock, the
    salience from ``salience(time, pop)``; ``options`` go to ``Voices``."""
    pop = agents.Population(n)
    seen = []
    with pinned_clock(fps):
        voices = agents.Voices(pop, voice=sine, foreground=foreground, **options)
        for step in range(steps):
            at(step)
            if kill is not None:
                kill(step / fps, pop, voices)
            voices.update(salience(step / fps, pop))
            seen.append(voices.ids)
            offline.render(1 / fps)  # the notes played, as a frame's worth of sound
    offline.render(0.05)
    del voices
    gc.collect()
    return np.array(seen)


def swaps_per_slot_second(seen, fps):
    return (np.diff(seen, axis=0) != 0).sum() / seen.shape[1] / (len(seen) / fps)


def noise(seed):
    rng = np.random.default_rng(seed)
    return lambda t, pop: 1.0 + rng.uniform(-0.5e-3, 0.5e-3, len(pop))


EQUAL, CHURN, NOISY = slice(0, 120), slice(120, 360), slice(360, 960)
_PHASED = {}


def phased_slots():
    """One run of 64 agents and 8 slots, the default ``hold`` (0.25 s: 15 frames at 60 fps)
    and no margin, shared by the three tests after it: every agent equally salient for
    ``EQUAL``; fresh random salience every frame for ``CHURN``; then, for ``NOISY`` (10 s),
    every agent within 1e-3 of the others, fresh noise every frame."""
    if "seen" not in _PHASED:
        churn, near = np.random.default_rng(25), noise(25)

        def salience(t, pop):
            frame = round(t * 60)
            if frame < EQUAL.stop:
                return np.full(len(pop), 0.5)
            if frame < CHURN.stop:
                return churn.uniform(0.0, 1.0, len(pop))
            return near(t, pop)

        _PHASED["seen"] = slots_over(NOISY.stop, salience)
    return _PHASED["seen"]


def test_foreground_never_flaps_at_equal_salience(hooks):
    """Every agent equally salient (120 frames, 8 holds): the first eight by id keep the slots."""
    seen = phased_slots()[EQUAL]
    assert (seen == seen[0]).all()
    assert sorted(seen[0].tolist()) == list(range(8))


def test_foreground_noisy_near_equal_salience_swaps_at_most_once_per_hold(hooks):
    """600 frames (10 s) of 64 agents within 1e-3 of each other, fresh noise each frame.
    By default (``hold`` 0.25 s, no margin) a slot changes hands at most once per
    ``hold``; with no hold it changes on nearly every frame; with a margin above the
    noise's peak-to-peak it never does."""
    rate = swaps_per_slot_second(phased_slots()[NOISY], 60)
    assert 0.5 / 0.25 < rate <= 1.0 / 0.25, rate  # bounded, and the hold works
    assert swaps_per_slot_second(slots_over(120, noise(0), hold=0.0), 60) > 40
    still = slots_over(300, noise(1), margin=1e-3)
    assert (still == still[0]).all()


def test_foreground_a_holder_younger_than_its_hold_is_never_displaced(hooks):
    """Each slot keeps every agent it takes for the hold at least (at 60 fps, 0.25 s is 15
    frames), unless the agent dies: through fresh random salience every frame, which
    churns the slots as fast as the hold lets them, and the noise after it."""
    seen = phased_slots()
    for k in range(seen.shape[1]):
        changes = np.flatnonzero(np.diff(seen[:, k])) + 1
        assert ((changes >= CHURN.start) & (changes < CHURN.stop)).sum() > 8  # of 16 at most
        assert np.diff(changes).min() >= 15, k


def test_foreground_a_death_inside_the_hold_frees_the_slot_at_once(hooks):
    """An agent that dies a frame after taking its slot gives it up on that frame."""

    def kill(t, pop, voices):
        if round(t * 60) == 31:  # agent 9 took slot 0 from agent 0 a frame ago
            pop.kill(pop.id == 9)

    def salience(t, pop):
        s = np.where(pop.id < 8, 1.0, 0.0)
        if t >= 29.5 / 60:
            s = np.where(pop.id == 9, 2.0, np.where(pop.id == 0, -1.0, s))
        return s

    seen = slots_over(40, salience, n=16, kill=kill)
    assert seen[29, 0] == 0 and seen[30, 0] == 9
    assert seen[31, 0] != 9 and seen[31, 0] >= 0  # freed at once, and taken by another
    assert 9 not in seen[31:]


def test_foreground_swaps_do_not_depend_on_the_frame_rate(hooks):
    """The same salience over time at 30, 60 and 144 fps gives the same swaps, at the
    same times to within a frame: B overtakes A at 1 s; C overtakes B 0.1 s later but
    waits out B's hold (0.25 s, on Kiln's clock, not in frames); A is back on top at 2 s.
    """

    def salience(t, pop):
        a, b, c = 1.0 if t < 2.0 else 4.0, 2.0 if t >= 1.0 else 0.0, 3.0 if t >= 1.1 else 0.0
        return np.array([a, b, c])

    for fps in (30, 60, 144):
        seen = slots_over(round(3 * fps), salience, fps=fps, n=3, foreground=1)[:, 0]
        change = np.flatnonzero(np.diff(seen)) + 1
        assert seen[np.r_[0, change]].tolist() == [0, 1, 2, 0], fps
        np.testing.assert_allclose(change / fps, [1.0, 1.25, 2.0], atol=1 / fps + 1e-9)


def test_foreground_ties_go_to_the_holder_then_to_the_lower_id(hooks):
    pop = agents.Population(4)
    voices = agents.Voices(pop, voice=sine, foreground=1, hold=0.0)
    pop.kill(np.array([0]))  # ids 1, 2, 3
    voices.update(np.array([0.5, 0.5, 0.5]))
    assert voices.ids.tolist() == [1]
    voices.update(np.array([0.4, 0.5, 0.5]))  # 2 and 3 tie above it: the lower id
    assert voices.ids.tolist() == [2]
    voices.update(np.array([0.4, 0.5, 0.5]))  # and 2, holding it, keeps it on the tie
    assert voices.ids.tolist() == [2]
    for option in ("margin", "hold"):
        for bad in (-1.0, math.inf):
            with pytest.raises(ValueError, match=option):
                agents.Voices(pop, voice=sine, foreground=1, **{option: bad})
    offline.render(0.05)
    del voices
    gc.collect()


@pytest.mark.parametrize("margin", [0.0, 0.1, 25.0])
def test_foreground_hysteresis_holds_below_the_margin_and_yields_above_it(hooks, margin):
    """A challenger takes a slot only by beating its holder by more than the margin; the
    old holder then needs as much again to take it back. (No hold here.)"""
    pop = agents.Population(3)
    voices = agents.Voices(pop, voice=sine, foreground=1, hold=0.0, margin=margin)
    voices.update(np.array([10.0, 0.0, 0.0]))
    assert voices.ids.tolist() == [0]
    for lead in (0.0, 0.5 * margin, margin):  # up to the margin: the holder keeps it
        voices.update(np.array([10.0, 10.0 + lead, 0.0]))
        assert voices.ids.tolist() == [0], lead
    voices.update(np.array([10.0, 10.0 + margin + 1e-6, 0.0]))  # beyond it: it yields
    assert voices.ids.tolist() == [1]
    voices.update(np.array([10.0 + margin, 10.0, 0.0]))  # back up to the margin: no swap back
    assert voices.ids.tolist() == [1]
    voices.update(np.array([10.0 + margin + 1e-6, 10.0, 0.0]))
    assert voices.ids.tolist() == [0]
    voices.update(np.array([np.nan, 10.0, 0.0]))  # NaN ranks last
    assert voices.ids.tolist() == [1]
    offline.render(0.05)
    del voices
    gc.collect()


def test_foreground_deaths_free_their_slots_and_births_take_them(hooks):
    pop = agents.Population(4)
    voices = agents.Voices(pop, voice=sine, foreground=3, hold=0.0, margin=1.0)
    voices.update(np.array([4.0, 3.0, 2.0, 1.0]))
    assert voices.ids.tolist() == [0, 1, 2]
    pop.kill(np.array([1]))  # a holder dies: its slot goes to the best without one
    voices.update(np.array([4.0, 2.0, 1.0]))
    assert voices.ids.tolist() == [0, 3, 2]
    pop.kill(np.array([1, 2]))  # two die, none waits: a slot is left free
    voices.update(np.array([4.0]))
    assert voices.ids.tolist() == [0, -1, -1]
    pop.spawn(2)  # newborns take the free slots, the more salient first
    voices.update(np.array([4.0, 1.0, 2.0]))
    assert voices.ids.tolist() == [0, 5, 4]
    pop.spawn(1)  # a newborn takes a held slot only by beating its holder by the margin
    voices.update(np.array([4.0, 1.0, 2.0, 1.9]))
    assert voices.ids.tolist() == [0, 5, 4]
    voices.update(np.array([4.0, 1.0, 2.0, 2.1]))
    assert voices.ids.tolist() == [0, 5, 6]
    offline.render(0.05)
    del voices
    gc.collect()


def second_difference_excess(audio, swaps, sr):
    """The swap step: the largest second difference within 60 ms after a swap, less the
    largest one away from them (the signal's own, normal steps), in dBFS."""
    d2 = np.abs(np.diff(audio, 2))
    t = (np.arange(len(d2)) + 1.0) / sr
    near = np.zeros(len(d2), bool)
    for when in swaps:
        near |= (t > when - 0.002) & (t < when + 0.06)
    normal = d2[~near & (t > 0.25)].max()
    excess = max(d2[(t > when) & (t < when + 0.06)].max() for when in swaps) - normal
    return 20 * np.log10(max(excess, 1e-12)), 20 * np.log10(normal)


def test_foreground_swaps_are_click_free(hooks):
    """Two breathing agents, each at its own pan, trade one slot every 12 frames (or as
    soon as the hold lets them), by salience or by a death and a birth, at every phase of
    their rules: on both channels the step a swap makes is below -60 dBFS.

    The measure is for a sine voice, whose own curvature is tiny: a voice with edges (a
    saw) or a busy cutoff raises the "normal" steps it is measured against, and would
    hide a small step. On this voice it catches a 0.5 dB step of gain put in after a swap
    (-40 dBFS). Without each released note keeping its own rule, the old note's tail
    jumped to the new agent's gain on the swap's sample: -29 dBFS here.

    The new note's attack is 20 ms, not Synth's 5 ms: the corner where a linear attack
    starts is a step of the measure's own, of the note's level over the attack, so -61
    to -63 dBFS at 5 ms by where the sine and the breath stand at the swap (where the
    sample clock stood when the test began), and -72 to -79 at 20 ms. Not the swap's."""

    def voice():
        synth = sine()
        synth.attack, synth.release = 0.02, 0.15  # Synth's release
        return synth

    rng = np.random.default_rng(12)
    pan = np.array([-0.8, 0.8])
    pop = agents.Population(2, rate=np.array([0.9, 1.3]), pitch=np.array([220.0, 330.0]), pan=pan)
    breath = agents.Rhythm(pop, rate="rate", depth=0.3, rng=rng)
    sr = float(_shared.block[H_SR])
    lookahead = _shared.limiter_latency() / sr
    out, swaps = [], []
    with pinned_clock(60), offline.rendering():
        voices = agents.Voices(pop, voice=voice, foreground=1)
        voices.bind(amp=breath, pitch="pitch", pan="pan")
        start = float(_shared.block[H_FRAMES]) / sr
        for frame in range(420):
            at(frame)
            if frame % 24 == 12:  # the one sounding dies, and one is born
                pop.kill(pop.id == voices.ids[0])
                pitch, side = rng.choice([220.0, 330.0]), rng.choice(pan)
                pop.spawn(1, rate=rng.uniform(0.5, 1.5), pitch=pitch, pan=side)
            salience = (pop.id == pop.id[(frame // 12) % len(pop)]).astype(float)
            held = voices.ids[0]
            _, horizon = effects._heard_horizon()
            voices.update(salience)
            if frame and voices.ids[0] != held:
                swaps.append(horizon - start + lookahead)  # where it is in the output
            _state.run_frame_hooks()
            out.append(offline.render(1 / 60).astype(np.float64))
        voices.instruments[0].note_off()
        offline.render(0.3)
    assert len(swaps) >= 30
    audio = np.concatenate(out)
    for channel in (audio[:, 0], audio[:, 1], audio.sum(axis=1)):  # left, right, both
        step, normal = second_difference_excess(channel, swaps, sr)
        assert step < -60.0, (step, normal)
    both = audio.sum(axis=1)  # the measure's own check: a small gain step at a swap,
    first = int(swaps[len(swaps) // 2] * sr)  # where the swap's sound peaks
    peak = first + int(np.argmax(np.abs(both[first : first + int(0.06 * sr)])))
    both[peak:] *= 10 ** (0.5 / 20)
    assert second_difference_excess(both, swaps, sr)[0] > -60.0
    del voices
    gc.collect()


def test_foreground_drawing_and_audio_stay_in_phase_through_swaps(hooks):
    """64 agents, 8 slots, the salience moving and agents dying and being born: every
    slot's audio plays its agent's rule where it is drawn (the 2 ms gate), through every
    swap."""
    rng = np.random.default_rng(64)
    rates = rng.uniform(0.3, 1.5, 64)

    def churn(frame, pop, breath):
        if frame % 9 == 4:
            pop.kill(rng.choice(len(pop), size=2, replace=False))
            pop.spawn(2, rate=rng.uniform(0.3, 1.5, 2), pitch=1000.0)
        if frame % 30 == 15:
            pop.rate[:] = pop.rate * rng.uniform(0.8, 1.25, len(pop))

    def salience(frame, pop):  # a listener sweeping along the agents' ids
        return -np.abs((pop.id % 64) - (frame * 0.4) % 64)

    stats = {}
    error_ms, jump = fine_run(
        60, 240, rate=rates, before=churn, salience=salience, foreground=8, margin=0.5, stats=stats
    )
    assert stats["swaps"] >= 40, stats["swaps"]
    assert error_ms <= 2.0 and jump < 1e-3, (error_ms, jump)


# --- the bank and the crowd


def bank_rule(voices, s):
    """The bank's rows as the kernel plays them at sample ``s``: ``(phase, rate, audible)``,
    from the copy of the table the kernel is using (the seqlock's whole read) and the
    rows' amplitudes in its bank voice's memory."""
    block, w = _shared.block, _shared.BANK_W
    c = _shared.BANK_COPY_OFF
    copy = c + 2 + int(block[c + 1]) * _shared.BANK_HALF + 1 + voices._first * w
    rows = block[copy : copy + voices.bank * w].reshape(voices.bank, w)
    later = s >= rows[:, _shared.BK_SWITCH]
    rate = np.where(later, rows[:, _shared.BK_NEXT_RATE], rows[:, _shared.BK_RATE])
    phase = np.where(later, rows[:, _shared.BK_NEXT_PHASE], rows[:, _shared.BK_PHASE])
    sr = float(block[H_SR])
    return (phase + rate * s / sr) % 1.0, rate, bank_amplitude(voices) > 1e-6


def bank_voice(voices):
    """The offset of the voice record of ``voices``' bank (its held note), or None."""
    left = voices._pair[0]
    for k in range(_shared.MAX_VOICES):
        v = _shared.VOICE_OFF + k * _shared.VOICE_W
        row = _shared.block[v : v + _shared.V_STATE]
        if row[_shared.V_ACTIVE] and row[_shared.V_INSTR] == left._slot and row[_shared.V_GATE]:
            return v
    return None


def bank_amplitude(voices, part=None):
    """Each bank row's amplitude in the kernel now, ``|left| + |right|`` (or the state slot
    ``part``: 0 phase, 1 left, 2 right, 3 pitch); zeros before the bank voice starts."""
    v = bank_voice(voices)
    if v is None:
        return np.zeros(voices.bank)
    k = (v - _shared.VOICE_OFF) // _shared.VOICE_W
    m = _shared.VOICE_MEM_OFF + k * _shared.VOICE_MEM_LEN
    state = _shared.block[m : m + voices.bank * _shared.BANK_STATE].reshape(voices.bank, -1)
    return state[:, part] if part is not None else np.abs(state[:, 1]) + np.abs(state[:, 2])


def tier_run(fps, frames, *, rates, foreground, bank, before=None, salience=None, settle=0.3):
    """``fine_run`` for every tier: breathing agents with a Voices of ``foreground`` slots
    and ``bank`` rows; every slot's and every audible row's rule is read back from the
    kernel every CHUNK samples, with the agent it plays (a row fading out, the one it
    played last).

    Returns ``(error_ms, jump, tiers, moves)``: the largest drawing-versus-audio error
    over the agents heard (the phase gap at each drawn heard time over the rate the audio
    plays there; a row fading out is in it, while its agent lives); the largest jump of a
    slot's or a row's audio phase between chunks while it plays one agent; the largest
    gap between two tiers playing one agent at once (the crossfade of a move between the
    bank and the foreground), in cycles; and how many such moves there were.
    """
    import inspect

    rates = np.asarray(rates, dtype=np.float64)
    pop = agents.Population(len(rates), rate=rates, pitch=1000.0)
    breath = agents.Rhythm(pop, rate="rate", depth=0.5)
    sr = float(_shared.block[H_SR])
    two = salience is not None and len(inspect.signature(salience).parameters) == 2
    drawn, heard = [], []  # per frame (time, {id: phase}); per chunk (sample, plays)
    with pinned_clock(fps), offline.rendering():
        voices = agents.Voices(pop, voice=sine, foreground=foreground, bank=bank, crowd=False)
        voices.bind(amp=breath, pitch="pitch")
        held = {}  # slot -> [(the heard time it plays an agent from, its id)]
        owner = np.full(bank, -1)  # the agent each row plays, or played last
        for frame in range(frames):
            at(frame)
            if before:
                before(frame, pop, breath)
            _, horizon = effects._heard_horizon()
            old = voices.ids
            chosen = None if salience is None else salience(frame, pop) if two else salience(frame)
            voices.update(chosen)
            for k, new in enumerate(voices.ids):
                if new != old[k]:
                    held.setdefault(k, []).append((horizon, int(new)))
            rows = voices.bank_ids
            owner = np.where(rows >= 0, rows, owner)
            _state.run_frame_hooks()
            now = breath._now()
            drawn.append((now, dict(zip(pop.id.tolist(), breath.phase().tolist(), strict=True))))
            total, done = int(round(sr / fps)), 0
            while done < total:
                n = min(CHUNK, total - done)
                offline.render(n / sr)
                done += n
                s = float(_shared.block[H_FRAMES]) - 1.0
                plays = []  # (stream, agent, phase, rate)
                for k, synth in enumerate(voices.instruments):
                    agent = [i for t, i in held.get(k, []) if t * sr <= s][-1:] or [-1]
                    if agent[0] >= 0:
                        r = param(synth, P_CTRL + A_RHYTHM_RATE)
                        p = (param(synth, P_CTRL + A_RHYTHM_PHASE) + r * s / sr) % 1.0
                        plays.append((("slot", k), agent[0], p, r))
                phase, rate, audible = bank_rule(voices, s)
                for r in np.flatnonzero(audible & (owner >= 0)):
                    plays.append((("row", r), int(owner[r]), phase[r], rate[r]))
                heard.append((s, plays))
        for synth in voices.instruments:
            synth.note_off()
        offline.render(0.05)
    samples = np.array([s for s, _ in heard])
    error_ms = jump = tiers = 0.0
    for t, phases in drawn[int(settle * fps) :]:
        i = min(int(np.searchsorted(samples, t * sr)), len(heard) - 1)
        s, plays = heard[i]
        for _, agent, p, r in plays:
            if agent in phases:
                gap = abs((p - r * (s - t * sr) / sr - phases[agent] + 0.5) % 1.0 - 0.5)
                error_ms = max(error_ms, 1e3 * gap / max(r, 1e-9))
    last, where, moves = {}, {}, 0
    for s, plays in heard:
        if s < settle * sr:
            continue
        by_agent = {}
        for stream, agent, p, r in plays:
            if stream in last and last[stream][1] == agent:
                s0, _, p0 = last[stream]
                jump = max(jump, abs((p - p0 - r * (s - s0) / sr + 0.5) % 1.0 - 0.5))
            last[stream] = (s, agent, p)
            by_agent.setdefault(agent, []).append((stream[0], p))
        for agent, places in by_agent.items():
            tiers = max(tiers, max(abs((p - places[0][1] + 0.5) % 1.0 - 0.5) for _, p in places))
            kinds = {kind for kind, _ in places}
            moves += agent in where and kinds != where[agent] and len(kinds) == 1
            where[agent] = kinds
        for stream in [k for k, (s0, _, _) in last.items() if s0 < s]:
            del last[stream]  # it stopped: its next chunk starts afresh
    return error_ms, jump, tiers, moves


def test_the_bank_table_is_never_read_torn():
    """A reader thread copies the bank with the kernel's own ``_bank`` (no GIL) while
    Python publishes it as fast as it can, every slot of every row of its run the same
    number each time: every copy the kernel takes is one whole publication.

    It catches a reader that skips the version's re-read (the protocol), not one missing
    its fences: no stress test on this hardware reliably would. The fences hold by
    construction (``_atomics.fence`` is LLVM's ``fence seq_cst``, ``dmb ish`` on arm64)."""
    import threading
    import time

    from numba import njit

    from kiln.sound._kernel import _bank

    rows = 256
    first = _shared.alloc_bank(rows)
    w, half, c = _shared.BANK_W, _shared.BANK_HALF, _shared.BANK_COPY_OFF

    @njit(nogil=True)
    def reader(block, first, rows, counts, stop):
        while stop[0] == 0.0:
            seen = block[c]
            _bank(block)
            if block[c] == seen:
                counts[2] += 1  # nothing new, or Python kept writing: the old copy plays on
                continue
            copy = c + 2 + int(block[c + 1]) * half + 1 + first * w
            run = block[copy : copy + rows * w]
            counts[0 if np.all(run == run[0]) else 1] += 1  # whole, or torn

    counts = np.zeros(3, np.int64)
    stop = np.ones(1)
    reader(_shared.block, first, rows, counts, stop)  # compiled here, not in the thread
    stop[0] = 0.0
    thread = threading.Thread(target=reader, args=(_shared.block, first, rows, counts, stop))
    thread.start()
    published = 0
    end = time.perf_counter() + 1.5
    try:
        while time.perf_counter() < end:
            published += 1
            _shared.bank_rows[first : first + rows] = float(published)
            _shared.publish_bank()
    finally:
        stop[0] = 1.0
        thread.join()
        _shared.free_bank(first, rows)
        _shared.publish_bank()
    print(f"\nbank seqlock: {published} publications; copies whole {counts[0]}, torn"
          f" {counts[1]}, none new {counts[2]}")  # fmt: skip
    assert counts[1] == 0 and counts[0] > 1000


def kernel_cost():
    """What the sounding voices cost, worked out here from the voice table, not from the
    kernel's own sums: an analog voice 1, a drum its share, a bank its rows that sound
    at BANK_ROW_COST each, a crowd CROWD_COST; voices the budget is fading out are free."""
    from kiln.sound.dsp import drums

    total = 0.0
    for k in range(_shared.MAX_VOICES):
        v = _shared.VOICE_OFF + k * _shared.VOICE_W
        row = _shared.block[v : v + _shared.VOICE_W]
        kind = int(row[_shared.V_KIND])
        if not row[_shared.V_ACTIVE]:
            continue
        if kind == _shared.KIND_BANK:
            if row[_shared.V_STATE + _shared.AG_FADING]:
                continue
            m = _shared.VOICE_MEM_OFF + k * _shared.VOICE_MEM_LEN
            state = _shared.block[m : m + _shared.BANK_MAX * _shared.BANK_STATE].reshape(-1, 4)
            total += np.count_nonzero(state[:, 1:3].any(axis=1)) * _shared.BANK_ROW_COST
        elif kind == _shared.KIND_CROWD:
            total += 0.0 if row[_shared.V_STATE + _shared.AG_FADING] else _shared.CROWD_COST
        elif kind == _shared.KIND_ANALOG:
            total += 0.0 if row[_shared.V_STATE + 85] else 1.0  # S_FADE: the budget's fade
        elif _shared.KIND_KICK <= kind <= _shared.KIND_CYMBAL:
            total += drums.COST[kind - _shared.KIND_KICK]
    return total


def test_the_budget_of_24_sounding_voices_is_never_exceeded(hooks):
    """2,000 agents heard as 8 voices with their release tails, a bank of 1,024 partials
    (the cap) and the crowd, the listener sweeping fast, and 12 music notes held on top:
    after every frame the voices sounding cost no more than the budget (24, and less than
    one voice over, as a drum hit makes it), the bank's partials counted at their
    measured cost; the bank and the crowd keep sounding (they go last); and a Voices whose
    tiers alone would cost more than 24 is refused."""
    rng = np.random.default_rng(6)
    n = 2000
    pop = agents.Population(n, rate=rng.uniform(0.2, 0.6, n), pitch=rng.uniform(110.0, 880.0, n))
    breath = agents.Rhythm(pop, rate="rate", depth=0.3, rng=rng)
    with pytest.raises(ValueError, match="sounding voices"):
        agents.Voices(pop, voice=sine, foreground=14, bank=1024)  # 24.28 voices
    worst, rows, music = 0.0, [], []
    with pinned_clock(60), offline.rendering():
        voices = agents.Voices(pop, voice=sine, foreground=8, bank=1024, hold=0.0)
        voices.bind(amp=breath, pitch="pitch")
        for frame in range(240):
            at(frame)
            if frame == 60:  # music on top: the budget makes room by fading others
                music = [sine() for _ in range(12)]
                for k, synth in enumerate(music):
                    synth.note_on(220.0 * 2 ** (k / 12))
            listener = (frame * 37) % n  # a listener sweeping along the agents
            voices.update(-np.abs(pop.id - listener).astype(float))
            _state.run_frame_hooks()
            offline.render(1 / 60)
            if frame >= 2:  # past the first frame's notes, which the budget admits a buffer late
                worst = max(worst, kernel_cost())
                rows.append(np.count_nonzero(bank_amplitude(voices) > 0.0))
        assert bank_voice(voices) is not None and voices._crowd is not None
        for synth in [*voices.instruments, *music]:
            synth.note_off()
        offline.render(0.3)
    print(f"\nworst cost {worst:.2f} voices; bank rows sounding {min(rows)} to {max(rows)}")
    assert worst < _shared.SOUNDING_MAX + 1.0
    assert min(rows[60:]) >= 1000  # the bank was never what made room
    del voices
    gc.collect()


def test_bank_partials_breathe_in_phase_with_the_drawing(hooks):
    """64 agents, 8 slots and 24 bank rows, the listener sweeping, agents dying and being
    born, rates changing every 30 frames: every slot and every partial plays its agent's
    rule where it is drawn (the 2 ms gate), with no jump within a row, and an agent in two
    tiers at once (its partial fading out as its voice comes in) plays one phase in both."""
    rng = np.random.default_rng(65)

    def churn(frame, pop, breath):
        if frame % 9 == 4:
            pop.kill(rng.choice(len(pop), size=2, replace=False))
            pop.spawn(2, rate=rng.uniform(0.3, 1.5, 2), pitch=1000.0)
        if frame % 30 == 15:
            pop.rate[:] = pop.rate * rng.uniform(0.8, 1.25, len(pop))

    def salience(frame, pop):
        return -np.abs((pop.id % 64) - (frame * 0.4) % 64)

    error_ms, jump, tiers, moves = tier_run(
        60, 240, rates=rng.uniform(0.3, 1.5, 64), foreground=8, bank=24, before=churn,
        salience=salience,
    )  # fmt: skip
    assert moves >= 20, moves
    assert error_ms <= 2.0 and jump < 1e-3 and tiers < 1e-9, (error_ms, jump, tiers)


def test_an_agent_moving_between_the_bank_and_the_foreground_keeps_its_phase(hooks):
    """Three agents, one slot and two rows: each in turn takes the slot for 20 frames and
    goes back to the bank. While it crossfades, its partial and its voice play the same
    phase, and each plays it where it is drawn."""

    def salience(frame):
        top = (frame // 20) % 3
        return np.where(np.arange(3) == top, 1.0, 0.0)

    rates = [0.7, 1.1, 1.6]
    error_ms, jump, tiers, moves = tier_run(60, 240, rates=rates, foreground=1, bank=2,
                                            salience=salience)  # fmt: skip
    assert moves >= 15, moves
    assert tiers < 1e-9, tiers  # at once in two tiers: one phase
    assert error_ms <= 2.0 and jump < 1e-3, (error_ms, jump)


def test_bank_rows_change_agents_without_a_click(hooks):
    """Click-free, for a partial: its amplitude never steps (it glides in and out over
    about 20 ms, so a swap's second difference stays 80 dB under the partial's own
    level, on both channels, even rendered in 8-sample chunks, as timed events split
    them), and a row passes to another agent only once its last one has faded out, so the
    new partial starts at its own pitch instead of sliding there. Six agents, two rows,
    no foreground: the two most salient trade places every 12 frames, and every 24 frames
    one of them dies and a newborn takes its row. (A partial with no glide, ramped only
    across each chunk, reads -62 dB here.)"""
    from kiln.agents.voices import _DRAIN_S, _PARTIAL

    rng = np.random.default_rng(13)
    pitch = np.array([220.0, 277.0, 330.0, 392.0, 440.0, 523.0])
    pan = np.array([-0.8, 0.8, -0.8, 0.8, -0.8, 0.8])
    pop = agents.Population(6, rate=rng.uniform(0.6, 1.4, 6), pitch=pitch, pan=pan)
    breath = agents.Rhythm(pop, rate="rate", depth=0.3, rng=rng)
    sr = float(_shared.block[H_SR])
    lookahead = _shared.limiter_latency() / sr
    out, swaps, left = [], [], {}  # left: row -> the sample its agent left it
    with pinned_clock(60), offline.rendering():
        voices = agents.Voices(pop, voice=sine, foreground=0, bank=2, crowd=False, hold=0.0)
        voices.bind(amp=breath, pitch="pitch", pan="pan")
        start = float(_shared.block[H_FRAMES])
        for frame in range(420):
            at(frame)
            if frame % 24 == 12:  # a partial's agent dies, and a newborn is the most salient
                pop.kill(pop.id == voices.bank_ids[0])
                pop.spawn(1, rate=rng.uniform(0.6, 1.4), pitch=rng.choice(pitch), pan=0.8)
            salience = np.zeros(len(pop))
            top = (frame // 12) % len(pop)
            salience[[top, (top + 1) % len(pop)]] = 1.0
            salience[pop.id == pop.id.max()] = 2.0 if frame % 24 >= 12 else 0.0  # newborn
            before = voices.bank_ids
            now = float(_shared.block[H_FRAMES])
            voices.update(salience)
            after = voices.bank_ids
            for r in range(2):
                if before[r] >= 0 and after[r] != before[r]:
                    left[r] = now
                    swaps.append((now - start) / sr + lookahead)
                if after[r] >= 0 and after[r] != before[r]:
                    assert now - left.get(r, -np.inf) >= _DRAIN_S * sr  # faded out first
            _state.run_frame_hooks()
            out += [offline.render(8 / sr).astype(np.float64) for _ in range(100)]
            for r in np.flatnonzero((after >= 0) & (after != before)):  # a new partial
                row = int(np.searchsorted(pop.id, after[r]))
                assert bank_amplitude(voices, 3)[r] == pop.pitch[row]  # at its own pitch
        offline.render(0.3)
    assert len(swaps) >= 25
    audio = np.concatenate(out)
    for channel in (audio[:, 0], audio[:, 1]):
        step, normal = second_difference_excess(channel, swaps, sr)
        assert step - 20 * np.log10(_PARTIAL) < -80.0, (step, normal)
    del voices
    gc.collect()


def test_the_crowd_hears_everyone_else_as_statistics(hooks):
    """40 agents, 2 slots and 8 bank rows: the crowd is the other 30. Its instrument holds
    their count, mean pitch (geometric) and its spread in octaves, one agent's loudness
    and the rhythm's mean gain over them, and its pan is theirs; and the kernel plays
    them: alone, the crowd sounds about as loud as its 40 agents together, then 20, and
    half its power is below and half above a frequency between its two bands."""
    from kiln.agents.voices import _FAR, _PARTIAL
    from kiln.sound._shared import (
        CROWD_COUNT,
        CROWD_LEVEL,
        CROWD_LOUDNESS,
        CROWD_PITCH,
        CROWD_SPREAD,
    )

    rng = np.random.default_rng(40)
    pitch, pan = rng.uniform(150.0, 600.0, 40), rng.uniform(-1.0, 1.0, 40)
    pop = agents.Population(40, pitch=pitch, pan=pan)
    salience = -np.arange(40.0)  # agents 0 and 1 in the slots, 2 to 9 in the bank
    voices = agents.Voices(pop, voice=sine, foreground=2, bank=8)
    voices.bind(pitch="pitch", pan="pan")
    voices.update(salience)
    crowd = voices._crowd
    rest = np.log2(pitch[10:])
    assert sorted(voices.bank_ids.tolist()) == list(range(2, 10))
    assert param(crowd, P_CTRL + CROWD_COUNT) == 30
    assert param(crowd, P_CTRL + CROWD_PITCH) == pytest.approx(2 ** rest.mean())
    assert param(crowd, P_CTRL + CROWD_SPREAD) == pytest.approx(rest.std())
    assert param(crowd, P_CTRL + CROWD_LEVEL) == pytest.approx(_PARTIAL / math.sqrt(2) * _FAR)
    assert param(crowd, P_CTRL + CROWD_LOUDNESS) == 1.0  # no rhythm: steady
    assert param(crowd, P_PAN) == pytest.approx(pan[10:].mean())
    del voices, crowd
    gc.collect()
    offline.render(0.1)
    alone = agents.Voices(pop, foreground=0, bank=0)  # only the crowd: all 40
    alone.bind(pitch="pitch", pan="pan")
    level = []
    for _ in range(2):
        alone.update()
        audio = offline.render(2.0)[24000:].astype(np.float64).mean(axis=1)
        level.append(audio.std())
        pop.kill(np.arange(0, len(pop), 2))  # half of them go
    one = _PARTIAL / math.sqrt(2) * _FAR
    assert level[0] == pytest.approx(one * math.sqrt(40), rel=0.25)
    assert level[0] / level[1] == pytest.approx(math.sqrt(2), rel=0.1)
    spectrum = np.abs(np.fft.rfft(audio)) ** 2
    freq = np.fft.rfftfreq(len(audio), 1 / float(_shared.block[H_SR]))
    centre = 2 ** np.log2(pop.pitch).mean()
    median = freq[np.searchsorted(np.cumsum(spectrum), spectrum.sum() / 2)]  # half the power
    assert centre < median < 2 * centre, (centre, median)
    del alone
    gc.collect()
    offline.render(0.1)


def test_the_crowd_breathes_when_its_agents_breathe_together(hooks):
    """Every agent at one rate and phase: the crowd's loudness is the rhythm's gain,
    1 + depth * wave, at each frame's horizon."""
    from kiln.sound._shared import CROWD_LOUDNESS

    pop = agents.Population(50, rate=0.8, pitch=300.0)
    breath = agents.Rhythm(pop, rate="rate", depth=0.4)  # no rng: all at phase 0
    seen, expected = [], []
    with pinned_clock(60), offline.rendering():
        voices = agents.Voices(pop, voice=sine, foreground=1, bank=4)
        voices.bind(amp=breath, pitch="pitch")
        for frame in range(90):
            at(frame)
            _, horizon = effects._heard_horizon()
            voices.update()
            _state.run_frame_hooks()
            seen.append(param(voices._crowd, P_CTRL + CROWD_LOUDNESS))
            expected.append(
                1.0 + 0.4 * math.sin(2 * math.pi * breath._phases(np.array([0]), horizon)[0])
            )
            offline.render(1 / 60)
        voices.instruments[0].note_off()
        offline.render(0.05)
    np.testing.assert_allclose(seen[5:], expected[5:], atol=1e-9)
    assert np.ptp(seen[5:]) > 0.6
    del voices
    gc.collect()


@pytest.mark.audio
@pytest.mark.gpu
@pytest.mark.timeout(300)
@pytest.mark.gpu_heavy
@pytest.mark.parametrize(
    "seconds", [10, pytest.param(60, marks=pytest.mark.long)], ids=["short", "long"]
)
def test_2000_agents_heard_in_three_tiers_lose_no_buffer_under_draw(seconds):
    """On the audio device (silent: master gain 0), 60 s of ``bench/agents_av.py``'s loop
    (10 s in the short form; the loop's cost shows within a second or two, a rare lost buffer
    takes the minute): 2,000 agents sensing, ticking a tree, steering and drawn every frame,
    heard as 8 voices, a bank of 256 partials and the crowd of everyone else, all breathing
    by one rhythm. Not one buffer is lost, the frames keep 60 fps, and every tier sounds.

    The 10 s short form checks pacing: it was shown to fail on frame time (a 30 ms sleep in
    ``Voices.update``), not on a lost buffer. Buffer loss over a long run is the long form's job,
    which the local CI runs under ``--all``."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    bench = Path(__file__).resolve().parent.parent / "bench" / "agents_av.py"
    env = {k: v for k, v in os.environ.items() if k != "KILN_AUDIO"}  # the device opens
    env.update(KILN_BACKGROUND="1", KILN_TYPECHECK="0")  # timed as a sketch runs, unchecked
    done = subprocess.run(
        [sys.executable, str(bench), "--part", "loop", "--seconds", str(seconds)],
        capture_output=True, text=True, env=env, timeout=240,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-3000:]
    r = json.loads(done.stdout.strip().splitlines()[-1])
    heard = r["sounding"]
    print(
        f"\n{r['frames']} frames, {r['fps']:.1f} fps, frame work p95 {r['work_ms']['p95']:.2f}"
        f" ms; lost {r['lost_buffers']:.0f} buffers (residual {r['end_to_end_residual']:+.2f});"
        f" CPU {100 * r['process_cpu_share']:.0f}% of a core; sounding: held"
        f" {heard['held']['median']:.0f}, tails {heard['tails']['max']:.0f} at most, partials"
        f" {heard['partials']['median']:.0f}, crowd {heard['crowd']['median']:.0f}"
    )
    assert r["lost_buffers"] == 0 and abs(r["end_to_end_residual"]) < 0.5
    assert r["work_ms"]["p95"] <= 1000 / 60 and r["fps"] > 55
    assert heard["held"]["min"] == 8 and heard["partials"]["median"] >= 250
    assert heard["crowd"]["median"] >= 2000 - 8 - 256


def test_a_full_bank_is_freed_by_a_voices_lost_in_a_reference_cycle():
    """A dropped Voices held in a cycle (an App re-run in a REPL) frees its bank rows only
    when collected: a new Voices collects before it says the bank is full."""
    pop = agents.Population(4)
    lost = agents.Voices(pop, foreground=0, bank=_shared.BANK_MAX, crowd=False)
    lost.cycle = lost
    del lost
    again = agents.Voices(pop, foreground=0, bank=256, crowd=False)
    assert again.bank == 256
    with pytest.raises(RuntimeError, match="free rows"):
        agents.Voices(pop, foreground=0, bank=_shared.BANK_MAX, crowd=False)
    del again
    gc.collect()


# --- one bad value, a dropped Voices, two Voices


def rms(audio):
    return float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))


def frames_of(voices, frames, salience=None):
    """``frames`` frames of ``voices.update(salience)``, 1/60 s of sound each; the sound."""
    out = []
    for _ in range(frames):
        voices.update(salience)
        _state.run_frame_hooks()
        out.append(offline.render(1 / 60).astype(np.float64))
    return np.concatenate(out)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("field", ["pitch", "pan"])
def test_a_non_finite_pitch_or_pan_is_refused_in_every_tier(hooks, field, bad):
    """One agent's NaN or infinite pitch or pan raises in ``update``, in a slot, in the
    bank or in the crowd alike (a NaN in the bank silenced it for good, and said nothing)."""
    pop = agents.Population(40, pitch=300.0, pan=0.0)
    voices = agents.Voices(pop, voice=sine, foreground=2, bank=8)
    voices.bind(pitch="pitch", pan="pan")
    salience = -np.arange(40.0)  # 0 and 1 in the slots, 2 to 9 in the bank, the rest the crowd
    voices.update(salience)
    values = getattr(pop, field)
    for agent in (0, 5, 30):
        good = values[agent]
        values[agent] = bad
        with pytest.raises(ValueError, match=f"{field} field .* finite"):
            voices.update(salience)
        values[agent] = good
    voices.update(salience)
    del voices
    gc.collect()
    offline.render(0.1)


def test_a_bad_bank_row_costs_that_row_and_never_the_bank(hooks):
    """A NaN pitch and a NaN pan written into two rows of the table (past ``update``'s
    checks) silence those rows while they are there, and only them: the other partials
    play on, and once the rows are finite again the bank sounds as before."""
    from kiln.sound._shared import BK_FREQ, BK_LEFT

    pop = agents.Population(40, pitch=np.linspace(200.0, 800.0, 40))
    voices = agents.Voices(pop, voice=sine, foreground=0, bank=16, crowd=False)
    voices.bind(pitch="pitch")
    salience = -np.arange(40.0)
    before = rms(frames_of(voices, 60, salience)[-24000:])  # 0.5 s: many beats long
    during = []
    for _ in range(40):
        voices.update(salience)
        _shared.bank_rows[voices._first + 3, BK_FREQ] = np.nan
        _shared.bank_rows[voices._first + 7, BK_LEFT] = np.nan
        _shared.publish_bank()
        _state.run_frame_hooks()
        during.append(offline.render(1 / 60).astype(np.float64))
    during = rms(np.concatenate(during)[-24000:])
    after = rms(frames_of(voices, 60, salience)[-24000:])
    print(f"\nbank rms {before:.3e}, two rows NaN {during:.3e}, finite again {after:.3e}")
    assert during == pytest.approx(before * math.sqrt(14 / 16), rel=0.1)  # 14 of 16 partials
    assert after == pytest.approx(before, rel=0.1)
    assert np.isfinite(bank_amplitude(voices, 0)).all()
    del voices
    gc.collect()
    offline.render(0.1)


def test_the_bank_wavetable_never_reads_outside_its_table():
    """Any phase reads inside the table (in Python, an index out of it raises)."""
    from kiln.sound.fxc import bank

    for phase in (-3.0, -1e-9, 0.0, 0.999999, 1.0, 7.5):
        assert math.isfinite(bank._sine.py_func(phase))


def dropped_bank(take_right=False):
    """A Voices with a bank of 64 partials, centred, dropped mid-run: the peaks ``|L|, |R|``
    of each of the next 60 chunks of 64 samples. ``take_right`` makes a new instrument in
    the slot of the bank's right instrument at once (with no note: it adds nothing)."""
    pop = agents.Population(64, pitch=np.linspace(200.0, 900.0, 64))
    voices = agents.Voices(pop, voice=sine, foreground=0, bank=64, crowd=False)
    voices.bind(pitch="pitch")
    frames_of(voices, 40)
    right = voices._pair[1]._slot
    del voices
    gc.collect()
    newcomer = None
    if take_right:
        _shared._free_slots.remove(right)
        _shared._free_slots.insert(0, right)
        newcomer = sine()
        assert newcomer._slot == right
    sr = float(_shared.block[H_SR])
    latency = _shared.limiter_latency()
    out = np.concatenate([offline.render(64 / sr) for _ in range(61 + latency // 64)])
    out = out[latency:][: 60 * 64]  # made after the drop
    peaks = np.abs(out).reshape(60, 64, 2).max(axis=1)
    del newcomer
    offline.render(0.1)
    return peaks


def test_dropping_a_voices_fades_both_channels_of_its_bank(hooks):
    """Its right channel fades out with its left, over the note's 50 ms, with no step to 0
    (it was cut at once: the pair instrument was already dropped)."""
    peaks = dropped_bank()
    loud = peaks[:, 0] > 1e-4
    print(f"\npeaks |L|, |R| per 64 samples after the drop: {peaks[:8].round(4).tolist()}")
    assert loud.sum() >= 20  # the fade lasts its 50 ms (37 chunks), not one chunk
    ratio = peaks[loud, 1] / peaks[loud, 0]
    assert (ratio > 0.5).all() and (ratio < 2.0).all(), ratio


def test_the_24_voices_are_shared_by_every_live_voices(hooks):
    """Two Voices of 8 slots, a bank of 512 and the crowd cost 14.44 each: the second is
    refused, saying how much is left (each alone fit, so together they faded each other's
    slots while ``ids`` said they sounded), and fits once the first is gone."""
    pop = agents.Population(600, pitch=300.0)
    first = agents.Voices(pop, voice=sine, foreground=8, bank=512)
    with pytest.raises(ValueError, match=r"9\.6 are left"):
        agents.Voices(pop, voice=sine, foreground=8, bank=512)
    small = agents.Voices(pop, voice=sine, foreground=2, bank=512)  # 8.44: it fits
    del first
    gc.collect()
    again = agents.Voices(pop, voice=sine, foreground=8, bank=256)
    del small, again
    gc.collect()
    offline.render(0.1)


def test_a_new_instrument_in_the_slot_of_a_dropped_bank_s_pair_gets_none_of_it(hooks):
    """The bank's right channel goes to its pair only while the slot is still the pair's
    (its generation): a new owner of the slot, within the fade, hears nothing of it."""
    peaks = dropped_bank(take_right=True)
    assert peaks[:, 0].max() > 1e-3  # the left channel is still fading out
    assert peaks[:, 1].max() == 0.0


def held_by(instrument):
    """Whether ``instrument`` (of this generation) holds a note in the kernel now."""
    voices = _shared.block[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(_shared.MAX_VOICES, -1)
    mine = (voices[:, _shared.V_INSTR] == instrument._slot) & (
        voices[:, _shared.V_GEN] == instrument._gen
    )
    return bool((mine & (voices[:, _shared.V_ACTIVE] != 0) & (voices[:, _shared.V_GATE] > 0)).any())


def test_the_bank_and_the_crowd_sound_again_after_a_run_s_end(hooks):
    """A run's end releases every note (``_release_all``), the bank's and the crowd's too;
    the next run's updates start them again, so a re-run hears them as the first did."""
    from kiln.sound.instrument import _release_all

    pop = agents.Population(40, pitch=np.linspace(200.0, 800.0, 40))
    voices = agents.Voices(pop, voice=sine, foreground=0, bank=16)
    voices.bind(pitch="pitch")
    salience = -np.arange(40.0)
    first = rms(frames_of(voices, 30, salience)[-8000:])
    _release_all()  # the run ends
    offline.render(0.3)
    assert not held_by(voices._pair[0]) and not held_by(voices._crowd)
    again = rms(frames_of(voices, 30, salience)[-8000:])
    assert held_by(voices._pair[0]) and held_by(voices._crowd)
    assert again == pytest.approx(first, rel=0.2)
    del voices
    gc.collect()
    offline.render(0.1)


def test_a_dropped_bank_fades_out_at_its_pitch_while_another_publishes(hooks):
    """Freeing a dropped Voices' rows silences them (their level) and keeps their pitch: a
    Voices publishing meanwhile never makes the fading bank glide down to 0 Hz."""
    first = agents.Population(8, pitch=1000.0)
    a = agents.Voices(first, voice=sine, foreground=0, bank=8, crowd=False)
    a.bind(pitch="pitch")
    b = agents.Voices(agents.Population(4, pitch=300.0), voice=sine, foreground=0, bank=4)
    b.bind(pitch="pitch")
    for _ in range(30):
        a.update()
        b.update()
        _state.run_frame_hooks()
        offline.render(1 / 60)
    v = bank_voice(a)
    k = (v - _shared.VOICE_OFF) // _shared.VOICE_W
    m = _shared.VOICE_MEM_OFF + k * _shared.VOICE_MEM_LEN
    del a
    gc.collect()
    pitches = []
    for _ in range(12):
        b.update()
        _state.run_frame_hooks()
        offline.render(256 / float(_shared.block[H_SR]))
        if abs(_shared.block[m + 1]) + abs(_shared.block[m + 2]) > 1e-6:  # row 0 still sounds
            pitches.append(float(_shared.block[m + 3]))
    print(f"\nthe dropped bank's row 0 while it fades: {np.round(pitches, 1).tolist()} Hz")
    assert len(pitches) >= 4
    np.testing.assert_allclose(pitches, 1000.0)
    del b
    gc.collect()
    offline.render(0.1)


def test_a_dropped_bank_at_the_table_s_end_fades_out_while_another_publishes(hooks):
    """A dropped Voices' rows still count as held until its fade is over: another Voices
    publishing meanwhile copies them, so the bank fades out on both channels over its
    50 ms (the table was copied only up to the last row held, so it stopped at once)."""
    kept_pop = agents.Population(8, pitch=500.0)
    kept = agents.Voices(kept_pop, voice=sine, foreground=0, bank=8, crowd=False)
    pop = agents.Population(64, pitch=np.linspace(200.0, 900.0, 64))
    gone = agents.Voices(pop, voice=sine, foreground=0, bank=64, crowd=False)
    assert gone._first > kept._first  # its rows are the table's last
    kept.bind(pitch="pitch")
    gone.bind(pitch="pitch")
    for frame in range(70):
        if frame == 40:  # the kept bank falls silent, and keeps publishing
            kept_pop.kill(np.ones(len(kept_pop), bool))
        kept.update()
        gone.update()
        _state.run_frame_hooks()
        offline.render(1 / 60)
    del gone
    gc.collect()
    sr = float(_shared.block[H_SR])
    latency = _shared.limiter_latency()
    out = []
    for _ in range(61 + latency // 64):
        kept_pop.pitch[:] = kept_pop.pitch + 1.0  # a change: it publishes every chunk
        kept.update()
        _state.run_frame_hooks()
        out.append(offline.render(64 / sr))
    peaks = np.abs(np.concatenate(out)[latency:][: 60 * 64]).reshape(60, 64, 2).max(axis=1)
    print(f"\npeaks |L|, |R| per 64 samples after the drop: {peaks[:8].round(4).tolist()}")
    assert ((peaks > 1e-4).sum(axis=0) >= 20).all()  # 50 ms is 37 chunks, not 0
    del kept
    gc.collect()
    offline.render(0.1)


def test_a_bank_pitch_below_20_hz_sounds_at_20_never_as_dc(hooks):
    """A pitch of 0 or below plays at 20 Hz, as the crowd's does: the partials put out no
    offset (at 0 Hz they were a constant, moved only by the breath)."""
    pop = agents.Population(64, pitch=np.where(np.arange(64) % 2, 0.0, -50.0))
    voices = agents.Voices(pop, voice=sine, foreground=0, bank=64, crowd=False)
    voices.bind(pitch="pitch")
    audio = frames_of(voices, 60)[-24000:]  # 0.5 s: ten cycles of 20 Hz
    table = _shared.bank_rows[voices._first : voices._first + 64]
    np.testing.assert_array_equal(table[:, _shared.BK_FREQ], 20.0)
    print(f"\nmean {audio.mean(axis=0)}, rms {rms(audio):.3e}")
    assert np.abs(audio.mean(axis=0)).max() < 0.05 * rms(audio)
    del voices
    gc.collect()
    offline.render(0.1)


def test_a_partial_s_overtones_fade_below_nyquist_without_a_step(monkeypatch):
    """The overtones' fade below Nyquist follows the pitch's glide across each chunk:
    gliding from 4.8 to 7.2 kHz (where they fade out), their level never steps at a
    chunk's edge. ``bank.render`` runs in Python on a copy of the block, its sine held at
    1, so each sample is ``1 + 0.2 * level``."""
    from kiln.sound import _kernel
    from kiln.sound import _shared as s
    from kiln.sound.fxc import bank

    monkeypatch.setattr(bank, "_sine", lambda phase: 1.0)
    st, sr, n = s.block.copy(), 48000.0, 256
    v, slot = s.VOICE_OFF, 0
    st[v + s.V_INSTR], st[v + s.V_GATE], st[v + s.V_STATE + s.AG_GAIN] = slot, 1.0, 1.0
    p = s.PARAM_OFF + slot * s.PARAM_W + s.P_CTRL
    st[p + s.BANK_FIRST], st[p + s.BANK_ROWS], st[p + s.BANK_WAVE] = 0, 1, 0
    copy = s.BANK_COPY_OFF + 2 + int(st[s.BANK_COPY_OFF + 1]) * s.BANK_HALF
    st[copy], row = 1, copy + 1
    steady = {s.BK_LEVEL: 1.0, s.BK_LEFT: 1.0, s.BK_RIGHT: 0.0, s.BK_FREQ: 7200.0}
    steady.update({s.BK_DEPTH: 0.0, s.BK_BRIGHT: 1.0, s.BK_RATE: 0.0, s.BK_PHASE: 0.25})
    steady[s.BK_SWITCH] = math.inf  # a steady rule at the wave's top: brightness 1
    for index, value in steady.items():
        st[row + index] = value
    m = _kernel._memory(v)
    st[m : m + 4] = (0.0, 1.0, 0.0, 4800.0)  # phase, amplitudes at their level, pitch
    level = []
    for chunk in range(4):
        left, right = s.SCRATCH_OFF, s.SCRATCH_R_OFF
        st[left : left + n] = st[right : right + n] = 0.0
        bank.render.py_func(st, v, chunk * n, left, right, n, sr)
        level.append((st[left : left + n] - 1.0) / 0.2)
    level = np.concatenate(level)
    step = np.abs(np.diff(level)).max()
    print(f"\novertones from {level[0]:.3f} to {level[-1]:.3f}, largest step {step:.4f}")
    assert level[0] == pytest.approx(1.0) and level[-1] < 0.5
    assert step < 0.01


def test_a_starting_bank_counts_its_rows_for_the_notes_that_start_beside_it(hooks):
    """In its first chunk a bank of 1,024 rows has sounded nothing yet, and costs 12.8
    voices from its first render on: 30 notes starting beside it count it, so what the
    first chunk sounds stays within the admission's 24 + 8 (it was 42.8)."""
    from kiln.sound._kernel import ADMIT_SLACK

    pop = agents.Population(1024, pitch=300.0)
    voices = agents.Voices(pop, voice=sine, foreground=0, bank=1024, crowd=False)
    voices.bind(pitch="pitch")
    voices.update()  # the bank's note, at once
    music = [sine() for _ in range(30)]
    for k, synth in enumerate(music):
        synth.note_on(220.0 * 2 ** (k / 12))
    offline.render(256 / float(_shared.block[H_SR]))
    first = kernel_cost()
    print(f"\nthe first chunk sounds {first:.2f} voices")
    assert first <= _shared.SOUNDING_MAX + ADMIT_SLACK
    for synth in music:
        synth.note_off()
    del voices, music
    gc.collect()
    offline.render(0.3)


# --- calls: messages heard, one note each


def notes_of(voices):
    """Records every note the calls' instruments start: a list of ``(caller, sample, Hz)``."""
    notes = []
    for c, caller in enumerate(voices._callers):

        def note_on(at, freq, velocity, c=c, play=caller._note_on_at):
            notes.append((c, at, freq))
            return play(at, freq, velocity)

        caller._note_on_at = note_on
    return notes


def pans_of(voices):
    """Records the pan each call's instrument is given: a list of ``(caller, pan)``."""
    pans = []
    for c, caller in enumerate(voices._callers):

        def push(kind, a, b, at, c=c, send=caller._push):
            if kind == EV_CONTROL and a == P_PAN:
                pans.append((c, b))
            return send(kind, a, b, at)

        caller._push = push
    return pans


def test_one_call_is_one_note_and_one_inbox_row_per_recipient_calls(hooks):
    """Agents on a line call over 200 frames, a few each frame: every sender of a frame's
    sends plays one note on that frame's update, at its payload's pitch, in send order;
    and the next step's inbox has one row per sender and recipient, as a brute-force
    search of the radius finds them."""
    rng = np.random.default_rng(8)
    n, radius = 30, 25.0
    pop = agents.Population(n, pos=np.column_stack([np.arange(n) * 10.0, np.zeros(n)]))
    msgs = agents.Messages(pop, topics=("call", "alarm"), payload={"pitch": float})
    with pinned_clock(60), offline.rendering():
        voices = agents.Voices(pop, voice=sine, foreground=0, bank=0, crowd=False)
        voices.play_calls(msgs, "call", instrument=sine, polyphony=4, duration=0.05)
        notes = notes_of(voices)
        total, senders = 0, np.zeros(0, np.int64)
        for frame in range(200):
            at(frame)
            msgs.deliver()  # last frame's calls
            if frame:
                inbox = msgs.inbox("call")
                rows = sorted(zip(inbox.recipient.tolist(), inbox.sender_id.tolist(), strict=True))
                expected = sorted(
                    (r, int(pop.id[s]))
                    for s in senders
                    for r in range(n)
                    if r != s and abs(pop.pos[r, 0] - pop.pos[s, 0]) < radius
                )
                assert rows == expected, frame
                assert msgs.count("call").sum() == len(expected)
            senders = np.sort(rng.choice(n, size=int(rng.integers(0, 5)), replace=False))
            pitch = rng.uniform(200.0, 800.0, len(senders))
            msgs.send(senders, "call", radius=radius, pitch=pitch)
            msgs.send(np.array([0]), "alarm", radius=radius, pitch=100.0)  # not played
            before = len(notes)
            _, horizon = effects._heard_horizon()
            voices.update()
            new = notes[before:]
            assert [f for _, _, f in new] == pytest.approx(pitch.tolist())  # one each, in order
            assert {s for _, s, _ in new} <= {effects._sample_at(horizon)}
            assert voices.call_ids.tolist() == pop.id[senders].tolist()
            total += len(senders)
            _state.run_frame_hooks()
            offline.render(1 / 60)
        assert len(notes) == total > 300 and voices.calls_dropped == 0
    del voices
    gc.collect()
    offline.render(0.1)


def test_a_caller_killed_before_delivery_still_sounds_and_is_delivered_calls(hooks):
    """A call takes its sender's bound pitch and pan at ``send``: an agent that dies
    before the next step's ``deliver`` and the frame's ``update`` is still heard, at its
    own pitch and pan, and its call still reaches the agents around it."""
    pop = agents.Population(
        4,
        pos=np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [100.0, 0.0]]),
        pitch=np.array([200.0, 300.0, 400.0, 500.0]),
        pan=np.array([0.1, -0.7, 0.3, 0.9]),
    )
    msgs = agents.Messages(pop, topics=("call",))  # no pitch column: the bound pitch
    with pinned_clock(60), offline.rendering():
        voices = agents.Voices(pop, voice=sine, foreground=0, bank=0, crowd=False)
        voices.bind(pitch="pitch", pan="pan")
        voices.play_calls(msgs, "call", instrument=sine)
        notes, pans = notes_of(voices), pans_of(voices)
        at(0)
        msgs.send(np.array([1]), "call", radius=8.0)
        caller = int(pop.id[1])
        pop.kill(np.array([1]))  # dies in the same step
        msgs.deliver()
        voices.update()
        assert [f for _, _, f in notes] == [300.0]
        assert [p for _, p in pans] == [-0.7]
        assert voices.call_ids.tolist() == [caller]
        inbox = msgs.inbox("call")
        assert inbox.sender_id.tolist() == [caller, caller]
        assert pop.id[inbox.recipient].tolist() == [0, 2]
        offline.render(0.3)
    del voices
    gc.collect()


def test_calls_past_the_polyphony_are_dropped_and_the_oldest_note_is_stolen_calls(hooks):
    """Two instruments: three calls in one frame play the first two sent and drop the
    third (counted); a call while both still hold their notes steals the one that started
    first, releasing it on the new note's sample, and one after a note is over takes
    that one's instrument; a frame never starts more notes than the instruments."""
    pop = agents.Population(6, pitch=300.0)
    msgs = agents.Messages(pop, topics=("call",), payload={"pitch": float})
    with pinned_clock(60), offline.rendering():
        voices = agents.Voices(pop, voice=sine, foreground=0, bank=0, crowd=False)
        voices.play_calls(msgs, "call", instrument=sine, polyphony=2, duration=0.2)
        notes = notes_of(voices)
        offs = []
        for c, caller in enumerate(voices._callers):

            def note_off(at, freq, note=0.0, c=c, off=caller._note_off_at):
                offs.append((c, at, freq))
                off(at, freq, note)

            caller._note_off_at = note_off

        def frame(k, senders, pitch, voices=voices):
            at(k)
            if senders:
                msgs.send(np.array(senders), "call", radius=1.0, pitch=pitch)
            before = len(notes)
            voices.update()
            _state.run_frame_hooks()
            offline.render(1 / 60)
            return notes[before:]

        new = frame(0, [0, 1, 2], [400.0, 500.0, 600.0])
        assert [(c, f) for c, _, f in new] == [(0, 400.0), (1, 500.0)]
        assert voices.calls_dropped == 1 and voices.call_ids.tolist() == [0, 1]
        frame(1, [], [])
        assert voices.call_ids.tolist() == []
        new = frame(2, [3], [700.0])  # both notes held: the first started is stolen
        assert [(c, f) for c, _, f in new] == [(0, 700.0)]
        stolen = new[0][1]
        assert (0, stolen, None) in offs  # released on the new note's sample
        new = frame(3, [4], [800.0])  # caller 1's note is now the oldest
        assert [(c, f) for c, _, f in new] == [(1, 800.0)]
        for k in range(4, 30):
            frame(k, [], [])  # every note is over
        new = frame(30, [5, 0], [900.0, 1000.0])
        assert sorted(c for c, _, _ in new) == [0, 1] and voices.calls_dropped == 1
        assert len(offs) == 6 + 2  # each of the 6 notes's own release, and two steals
        offline.render(0.5)
    del voices, frame
    gc.collect()


def test_the_budget_is_never_exceeded_with_calls_on_top_of_every_tier_calls(hooks):
    """8 voices, a bank of 768 and the crowd (17.6 voices), 4 call instruments called
    past their polyphony every frame with long release tails, and 12 music notes on top:
    the voices sounding never cost more than the budget; and calls that would not fit
    beside the tiers, in this Voices or beside another, are refused."""
    rng = np.random.default_rng(9)
    n = 2000
    pop = agents.Population(n, rate=rng.uniform(0.2, 0.6, n), pitch=rng.uniform(110.0, 880.0, n))
    # spread out, so a call reaches a few agents, not all 2,000 (4M pairs a frame, 5 s);
    # the budget counts the notes, one per caller, never the recipients
    pop.pos[:] = np.random.default_rng(10).uniform(0.0, 1000.0, (n, 2))
    breath = agents.Rhythm(pop, rate="rate", depth=0.3, rng=rng)
    msgs = agents.Messages(pop, topics=("call",))

    def chirp():
        synth = sine()
        synth.release = 0.6
        return synth

    full = agents.Voices(pop, voice=sine, foreground=8, bank=1024)  # 20.84 voices
    with pytest.raises(ValueError, match="sounding voices"):
        full.play_calls(msgs, "call", polyphony=4)
    full.play_calls(msgs, "call", polyphony=3)  # 23.84: fits
    with pytest.raises(ValueError, match="already played"):
        agents.Voices(pop, foreground=0, bank=0, crowd=False).play_calls(msgs, "call")
    del full
    gc.collect()
    worst, music = 0.0, []
    with pinned_clock(60), offline.rendering():
        voices = agents.Voices(pop, voice=sine, foreground=8, bank=768, hold=0.0)
        voices.bind(amp=breath, pitch="pitch")
        voices.play_calls(msgs, "call", instrument=chirp, polyphony=4, duration=0.1)
        with pytest.raises(ValueError, match=r"2\.4 are left"):
            agents.Voices(pop, voice=sine, foreground=3, bank=0, crowd=False)
        for frame in range(240):
            at(frame)
            if frame == 60:
                music = [sine() for _ in range(12)]
                for k, synth in enumerate(music):
                    synth.note_on(220.0 * 2 ** (k / 12))
            msgs.send(rng.choice(n, size=6, replace=False), "call", radius=10.0)
            msgs.deliver()
            listener = (frame * 37) % n
            voices.update(-np.abs(pop.id - listener).astype(float))
            _state.run_frame_hooks()
            offline.render(1 / 60)
            if frame >= 2:
                worst = max(worst, kernel_cost())
        assert voices.calls_dropped == 2 * 240
        for synth in [*voices.instruments, *music]:
            synth.note_off()
        offline.render(0.8)
    print(f"\nworst cost with calls {worst:.2f} voices")
    assert worst < _shared.SOUNDING_MAX + 1.0
    del voices
    gc.collect()


@pytest.mark.parametrize(
    "polyphony, calls",
    [
        (1, [(0, 440.0), (6, 440.0)]),  # the same pitch again on the one instrument
        (2, [(0, 440.0), (1, 660.0), (3, 440.0)]),  # A's instrument taken back at A's pitch
    ],
)
def test_a_call_stealing_a_note_at_its_own_pitch_lasts_its_duration_calls(hooks, polyphony, calls):
    """A call that steals an instrument whose release is still queued at the new note's
    pitch is not cut short by that release: the last call sounds its whole ``duration``,
    and then ends."""
    sr = float(_shared.block[H_SR])
    lookahead = _shared.limiter_latency()
    pop = agents.Population(len(calls))
    msgs = agents.Messages(pop, topics=("call",), payload={"pitch": float})
    out = []
    with pinned_clock(60), offline.rendering():
        voices = agents.Voices(pop, voice=sine, foreground=0, bank=0, crowd=False)
        voices.play_calls(msgs, "call", instrument=sine, polyphony=polyphony, duration=0.2)
        notes = notes_of(voices)
        start = float(_shared.block[H_FRAMES])
        for frame in range(30):
            at(frame)
            for sender, (k, pitch) in enumerate(calls):
                if k == frame:
                    msgs.send(np.array([sender]), "call", radius=1.0, pitch=pitch)
            voices.update()
            _state.run_frame_hooks()
            out.append(offline.render(1 / 60).astype(np.float64)[:, 0])
    assert len(notes) == len(calls) and voices.calls_dropped == 0
    audio = np.concatenate(out)
    end = int(notes[-1][1] - start + lookahead + 0.2 * sr)  # the last note's release
    others = int(max(s for _, s, _ in notes[:-1]) - start + lookahead + 0.2 * sr)
    held = np.abs(audio[others + int(0.015 * sr) : end - int(0.003 * sr)])  # only the last
    assert held.max() > 0.05, "the last call was cut short"
    assert np.abs(audio[end + int(0.03 * sr) :]).max() < 1e-3  # and it does end
    del voices
    gc.collect()


def test_a_call_is_heard_at_the_horizon_of_the_frame_it_was_sent_calls(hooks):
    """A call sent in a frame's step starts its note on that frame's horizon, the sample
    a rhythm's anchor of the frame goes on: in the output (the limiter's lookahead
    compensated) within the 2 ms gate of the heard clock, at 30, 60 and 144 fps; and
    ``call_time`` is when the drawing reaches it, on Kiln's clock."""
    sr = float(_shared.block[H_SR])
    lookahead = _shared.limiter_latency() / sr
    for fps in (30, 60, 144):
        pop = agents.Population(3, pitch=1000.0, rate=0.5)
        breath = agents.Rhythm(pop, rate="rate", depth=0.2)
        msgs = agents.Messages(pop, topics=("call",))
        out, sent = [], []
        with pinned_clock(fps), offline.rendering():
            voices = agents.Voices(pop, voice=sine, foreground=0, bank=0, crowd=False)
            voices.bind(amp=breath, pitch="pitch")  # the horizon as the rhythm's anchors'
            voices.play_calls(msgs, "call", instrument=sine, duration=0.05)
            start = float(_shared.block[H_FRAMES]) / sr
            for frame in range(int(1.2 * fps)):
                at(frame)
                if frame in (int(0.3 * fps), int(0.8 * fps)):
                    msgs.send(np.array([1]), "call", radius=1.0)
                    _, horizon = effects._heard_horizon()
                    voices.update()
                    sent.append(horizon - start + lookahead)  # where it is in the output
                    drawn = breath._now()
                    assert voices.call_time == pytest.approx(
                        frame / fps + horizon - drawn, abs=1e-6
                    )
                else:
                    voices.update()
                _state.run_frame_hooks()
                out.append(offline.render(1 / fps).astype(np.float64)[:, 0])
            offline.render(0.3)
        audio = np.concatenate(out)
        for onset in sent:
            first = int((onset - 0.02) * sr)
            window = np.abs(audio[first : first + int(0.04 * sr)])
            assert window.max() > 0.05 and window[: int(0.01 * sr)].max() == 0.0, fps
            heard = (first + int(np.argmax(window > 1e-5)) - 1) / sr  # the sine's first sample
            assert abs(heard - onset) * 1e3 <= 2.0, (fps, (heard - onset) * 1e3)
        del voices
        gc.collect()


def test_calls_sent_before_play_calls_changes_are_never_played_calls(hooks):
    """``play_calls(None)``, or a new ``play_calls``, drops the calls sent before it:
    the next ``update`` plays none of them, on the old instruments or the new."""
    pop = agents.Population(3, pitch=300.0)
    msgs = agents.Messages(pop, topics=("call",))
    with pinned_clock(60), offline.rendering():
        voices = agents.Voices(pop, voice=sine, foreground=0, bank=0, crowd=False)
        for replace in (False, True):
            voices.play_calls(msgs, "call", instrument=sine)
            msgs.send(np.array([1]), "call", radius=1.0)
            if replace:
                voices.play_calls(msgs, "call", instrument=sine, polyphony=2)
            else:
                voices.play_calls(None)
            notes = notes_of(voices)
            at(int(replace))
            voices.update()
            assert notes == [] and voices.call_ids.tolist() == [], replace
            offline.render(1 / 60)
    del voices
    gc.collect()


@pytest.mark.parametrize("where", ["payload", "pitch", "pan"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_non_finite_call_raises_and_sends_nothing_calls(hooks, where, bad):
    """A call whose pitch (its payload's, or the bound field's) or pan is not finite
    raises ``ValueError`` at ``send``, which then queues nothing: neither a message nor
    a note."""
    pop = agents.Population(4, pitch=300.0, pan=0.0)
    payload = {"pitch": float} if where == "payload" else None
    msgs = agents.Messages(pop, topics=("call",), payload=payload)
    voices = agents.Voices(pop, voice=sine, foreground=0, bank=0, crowd=False)
    voices.bind(pitch="pitch", pan="pan")
    voices.play_calls(msgs, "call", instrument=sine)
    extra = {"pitch": [300.0, bad]} if where == "payload" else {}
    if where != "payload":
        getattr(pop, where)[1] = bad
    with pytest.raises(ValueError, match="finite"):
        msgs.send(np.array([0, 1]), "call", radius=5.0, **extra)
    assert msgs._pending == [] and voices._sent == []
    pop.pitch[:], pop.pan[:] = 300.0, 0.0
    pop.pitch[0] = -1.0  # and a pitch of 0 Hz or below
    with pytest.raises(ValueError, match="positive"):
        msgs.send(np.array([0]), "call", radius=5.0, **({"pitch": -1.0} if payload else {}))
    assert msgs._pending == [] and voices._sent == []
    with pytest.raises(ValueError, match="another population"):
        voices.play_calls(agents.Messages(agents.Population(2), topics=("call",)), "call")
    with pytest.raises(ValueError, match="not a topic"):
        voices.play_calls(msgs, "song")
    del voices
    gc.collect()


def test_calls_without_sound_in_use_play_no_note_calls(hooks):
    """While nothing renders the sound (no device, no offline render in progress) a call
    plays no note, so none waits in the queue, but ``call_ids`` and ``call_time`` still
    say what would be heard, on Kiln's clock (None on a frame with no call);
    ``play_calls(None)`` stops the calls."""
    pop = agents.Population(3, pitch=300.0)
    msgs = agents.Messages(pop, topics=("call",))
    voices = agents.Voices(pop, voice=sine, foreground=0, bank=0, crowd=False)
    voices.play_calls(msgs, "call", instrument=sine)
    notes = notes_of(voices)
    with pinned_clock(60):
        at(12)
        msgs.send(np.array([2]), "call", radius=1.0)
        voices.update()
    assert notes == [] and voices.call_ids.tolist() == [2]
    assert voices.call_time == pytest.approx(12 / 60)
    with pinned_clock(60):
        at(13)
        voices.update()  # a frame with no call: no call time
    assert voices.call_ids.tolist() == [] and voices.call_time is None
    voices.play_calls(None)
    assert voices._cost == 0.0 and voices._callers == ()
    msgs.send(np.array([2]), "call", radius=1.0)
    voices.update()
    assert voices.call_ids.tolist() == []
    del voices
    gc.collect()
