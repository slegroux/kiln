"""``agents.Voices`` and the analog voice's rhythm: the agents heard, playing their rules."""

import gc
import math

import numpy as np
import pytest

import kiln
from kiln import _state, agents
from kiln.sound import _shared, effects, offline
from kiln.sound._shared import (
    A_CUTOFF,
    A_RHYTHM_DEPTH_AMP,
    A_RHYTHM_DEPTH_CUTOFF,
    A_RHYTHM_PHASE,
    A_RHYTHM_RATE,
    A_RHYTHM_SAMPLE,
    A_RHYTHM_WAVE,
    EV_CONTROL,
    H_FRAMES,
    H_SR,
    P_CTRL,
    P_PAN,
)
from kiln.sound._shared import H_SCHED_N as H_SCHED
from kiln.testing import pinned_clock


@pytest.fixture
def hooks(monkeypatch):
    """A frame loop of the test's own, with Kiln's clocks read afresh."""
    from kiln.agents import rhythm

    monkeypatch.setattr(_state, "frame_hooks", [])
    monkeypatch.setattr(_state, "step_hooks", [])
    monkeypatch.setattr(_state, "fixed_clocks", {})
    monkeypatch.setattr(rhythm, "_latch", dict(rhythm._latch, kiln=None, sound=False, pair=None))


def at(frame):
    _state.start_time = 0.0
    _state.frame_num = frame


def sine():
    """A plain sine voice: the envelope of its note is its gain."""
    synth = kiln.Synth()
    synth.osc1_wave, synth.osc2_level, synth.drift, synth.drive = "sine", 0.0, 0.0, 0.0
    synth.filter_type, synth.cutoff, synth.attack, synth.release = "lp", 20000.0, 0.0, 0.01
    return synth


def control(instrument, index, value, at=0.0):
    instrument._push(EV_CONTROL, float(index), float(value), float(at))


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
        control(synth, P_CTRL + A_RHYTHM_RATE, rate, when)
        control(synth, P_CTRL + A_RHYTHM_PHASE, phase, when)
        control(synth, P_CTRL + A_RHYTHM_SAMPLE, when, when)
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
        control(synth, P_CTRL + A_RHYTHM_RATE, 2.0, start)
        control(synth, P_CTRL + A_RHYTHM_SAMPLE, start, start)
        synth.note_on(1000.0)
        level = envelope(offline.render(1.0)[:, 0].astype(np.float64))[2400:-2400]
        synth.note_off()
        # an edge from 0.5 to 1.5 over a 2 ms raised cosine (96 samples) moves the gain by
        # at most pi/2 / 96 of its swing a sample, and at its middle, not at its ends
        assert np.abs(np.diff(level)).max() < level.max() / 96 * np.pi / 2 * 1.05, wave
        del synth


@pytest.mark.parametrize("wave", [2, 3])
def test_the_edge_window_meets_the_wave_on_both_sides(wave):
    """Review 2's LOW-3: the saw's window ended at +-1 where the ramp is at 1 - 2 edge."""
    from kiln.sound._kernel import _rhythm_wave

    edge, tiny = 0.0025, 1e-9
    for at in (0.5 - edge, 0.5 + edge) + ((edge, 1.0 - edge) if wave == 3 else ()):
        before, after = _rhythm_wave(wave, at - tiny, edge), _rhythm_wave(wave, at + tiny, edge)
        assert abs(before - after) < 1e-6, (wave, at, before, after)


# --- Voices: the slots


def test_a_slot_goes_to_the_most_salient_agent_and_keeps_it_on_a_tie(hooks):
    pop = agents.Population(5)
    voices = agents.Voices(pop, voice=sine, foreground=1)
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
    sr = float(_shared.block[H_SR])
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
        assert param(synth, P_CTRL + A_RHYTHM_PHASE) == pytest.approx(pop.rhythm_phase[1])
        assert param(synth, P_CTRL + A_RHYTHM_SAMPLE) == pytest.approx(horizon * sr)
        assert param(synth, P_CTRL + A_RHYTHM_DEPTH_AMP) == pytest.approx(0.3)
        assert param(synth, P_CTRL + A_RHYTHM_DEPTH_CUTOFF) == pytest.approx(1.0)  # 2 octaves
        assert param(synth, P_CTRL + A_CUTOFF) == pytest.approx(800.0)  # their middle
        assert param(synth, P_CTRL + A_RHYTHM_WAVE) == 1.0  # Wave.TRIANGLE
        assert param(synth, P_PAN) == -0.5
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
        assert param(voices.instruments[0], P_CTRL + A_RHYTHM_SAMPLE) >= sent * 48000 - 1e-6
        voices.instruments[0].note_off()
    del voices
    gc.collect()


def test_voices_import_sound_only_when_made():
    import subprocess
    import sys

    code = (
        "import kiln, sys; from kiln import agents; agents.Voices;"
        "assert 'numba' not in sys.modules and 'kiln.sound.instrument' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    assert math.isfinite(1.0)


# --- explicit anchors while a Voices plays the rhythm (review of item 4: probes B to E)

CHUNK = 8  # the audio's rule is read back from the kernel every CHUNK samples


def fine_run(
    fps, frames, *, rate=1.0, before=None, after=None, salience=None, settle=0.3, stats=None
):
    """Breathing agents with a one-slot Voices; the kernel's rule is read every CHUNK samples.

    ``before(frame, pop, breath)`` runs in App.update before ``voices.update``, and
    ``after`` after it; ``salience(frame)`` picks who sounds (one agent by default; give
    ``rate`` one per agent for more). The drawing is the phase of the agent the slot
    plays at the drawn heard time (a new agent from the horizon of the update that gave
    it the slot).
    Returns the largest drawing-versus-audio error in ms (the phase gap at each drawn
    heard time over the rate the audio plays there) and the largest jump of the audio's
    phase between chunks, in cycles, but at a frame whose slot changed hands. A ``stats``
    dict gets the drawing, ``(heard time, phase)`` per frame, and the most events ever
    waiting in the queue and rows in use in the schedule.
    """
    rates = np.atleast_1d(np.asarray(rate, dtype=np.float64))
    pop = agents.Population(len(rates), rate=rates, pitch=1000.0)
    breath = agents.Rhythm(pop, rate="rate", depth=0.5)
    sr = float(_shared.block[H_SR])
    heard, drawn, swaps = [], [], []
    holders = []  # (heard time from which the slot plays an agent, its id)
    with pinned_clock(fps), offline.rendering():
        voices = agents.Voices(pop, voice=sine, foreground=1)
        voices.bind(amp=breath, pitch="pitch")
        synth = voices.instruments[0]
        for frame in range(frames):
            at(frame)
            if before:
                before(frame, pop, breath)
            held = int(voices.ids[0])
            _, horizon = effects._heard_horizon()  # the one voices.update reads
            voices.update(None if salience is None else salience(frame))
            if int(voices.ids[0]) != held:
                swaps.append(len(heard))  # the slot's rule changes hands at the horizon
                holders.append((horizon, int(voices.ids[0])))
            if after:
                after(frame, pop, breath)
            _state.run_frame_hooks()
            now = breath._now()
            sounding = [i for t, i in holders if t <= now][-1:] or [held]  # heard there
            row = int(np.searchsorted(pop.id, sounding[0]))
            drawn.append((now, float(breath.phase()[row])))
            total, done = int(round(sr / fps)), 0
            while done < total:
                n = min(CHUNK, total - done)
                offline.render(n / sr)
                done += n
                s = float(_shared.block[H_FRAMES]) - 1.0  # the last sample made
                r = param(synth, P_CTRL + A_RHYTHM_RATE)
                p = param(synth, P_CTRL + A_RHYTHM_PHASE)
                p += r * (s - param(synth, P_CTRL + A_RHYTHM_SAMPLE)) / sr
                heard.append((s, p % 1.0, r))
            if stats is not None:
                waiting = _shared.block[_shared.H_EV_WRITE] - _shared.block[_shared.H_EV_READ]
                stats["queue"] = max(stats.get("queue", 0), int(waiting))
                stats["schedule"] = max(stats.get("schedule", 0), int(_shared.block[H_SCHED]))
        synth.note_off()
        offline.render(0.05)
    heard, drawn = np.array(heard), np.array(drawn)
    if stats is not None:
        stats["drawn"] = drawn
    settled = slice(int(settle * fps), None)  # past the first frames, before the rule is on
    samples = drawn[settled, 0] * sr
    i = np.searchsorted(heard[:, 0], samples).clip(1, len(heard) - 1)
    audio = heard[i, 1] - heard[i, 2] * (heard[i, 0] - samples) / sr  # back to the sample
    gap = np.abs((audio - drawn[settled, 1] + 0.5) % 1.0 - 0.5)
    error_ms = 1e3 * (gap / np.maximum(heard[i, 2], 1e-9)).max()
    expected = heard[1:, 2] * np.diff(heard[:, 0]) / sr
    jump = np.abs((np.diff(heard[:, 1]) - expected + 0.5) % 1.0 - 0.5)
    jump[: int(settle * sr / CHUNK)] = 0.0
    for i in swaps:  # a new agent's rule starts where the old one's left off: not a jump
        jump[i : i + int(0.05 * sr / CHUNK)] = 0.0
    return error_ms, jump.max()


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
    """Review 2's G1: a later change replaces an unsent anchor, earlier than a sent one."""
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
    """Review 2's B: agent 0 has an anchor sent 0.4 s ahead when agent 1 takes the slot."""

    def ahead(frame, pop, breath):
        if frame == 30:
            pop.rate[0] = 2.0
            breath.anchor(time=breath._default() + 0.4)

    def salience(frame):
        return np.array([1.0, 0.0]) if frame < 33 else np.array([0.0, 1.0])

    error_ms, jump = fine_run(60, 120, rate=[1.0, 1.7], before=ahead, salience=salience)
    assert error_ms <= 2.0 and jump < 1e-3, (error_ms, jump)


def test_two_unsent_anchors_before_the_horizon_continue_from_what_was_sent(hooks):
    """Review 2's C1: both land between the last horizon and the next; the audio played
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
    """Review 2's LOW-2: a clock switch moves every anchor (a new time base) and sends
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
    """Review 2's D1': a new anchor ahead every frame for 40 frames, each one sent."""

    def ahead(frame, pop, breath):
        if 30 <= frame < 70:
            pop.rate[:] = 1.0 + 0.01 * frame
            breath.anchor(time=breath._sent + 0.3 + 0.002 * frame)

    error_ms, jump = fine_run(60, 160, before=ahead)
    assert error_ms <= 2.0 and jump < 1e-3, (error_ms, jump)


def test_a_clock_reset_while_sound_plays_is_no_slip(hooks):
    """Review 2's E2: Kiln's clock jumping is no step of the heard clock to absorb."""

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
    """Review 3's H1: X then A on one sample (A holds); a later change must not send X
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
    """Review 3's MEDIUM-2: a reading a little behind is transient; the rhythm keeps its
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
    """Review 3's r3_frozen: offline.rendering() is on, frames run, nothing is rendered."""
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
    """Review 3's MEDIUM-3: the knob is set live, both ways; it is no step of the clock,
    also when it goes down by more than a step back the clock holds (review 4's LOW-1:
    wireless speakers can need -0.3)."""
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
    """Review 4's LOW-2: with a Voices bound, a change of the knob moves the drawing by it,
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
    """Review 4's M-B: A has an anchor 0.4 s ahead; the slot passes to B (A dies, or B is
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


# --- the foreground: click-free swaps (item 5)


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
    """Two breathing agents trade one slot every 12 frames, by salience or by a death and
    a birth, at every phase of their rules: the step a swap makes is below -60 dBFS.

    Without each released note keeping its own rule, the old note's tail jumped to the new
    agent's gain on the swap's sample: -29 dBFS here."""

    def voice():
        synth = sine()
        synth.attack, synth.release = 0.005, 0.15  # Synth's defaults
        return synth

    rng = np.random.default_rng(12)
    pop = agents.Population(2, rate=np.array([0.9, 1.3]), pitch=np.array([220.0, 330.0]))
    breath = agents.Rhythm(pop, rate="rate", depth=0.3, rng=rng)
    sr = float(_shared.block[H_SR])
    lookahead = _shared.limiter_latency() / sr
    out, swaps = [], []
    with pinned_clock(60), offline.rendering():
        voices = agents.Voices(pop, voice=voice, foreground=1)
        voices.bind(amp=breath, pitch="pitch")
        start = float(_shared.block[H_FRAMES]) / sr
        for frame in range(420):
            at(frame)
            if frame % 24 == 12:  # the one sounding dies, and one is born
                pop.kill(pop.id == voices.ids[0])
                pop.spawn(1, rate=rng.uniform(0.5, 1.5), pitch=rng.choice([220.0, 330.0]))
            salience = (pop.id == pop.id[(frame // 12) % len(pop)]).astype(float)
            held = voices.ids[0]
            _, horizon = effects._heard_horizon()
            voices.update(salience)
            if frame and voices.ids[0] != held:
                swaps.append(horizon - start + lookahead)  # where it is in the output
            _state.run_frame_hooks()
            out.append(offline.render(1 / 60)[:, 0].astype(np.float64))
        voices.instruments[0].note_off()
        offline.render(0.3)
    assert len(swaps) >= 30
    step, normal = second_difference_excess(np.concatenate(out), swaps, sr)
    assert step < -60.0, (step, normal)
    del voices
    gc.collect()
