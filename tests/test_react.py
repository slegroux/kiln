"""``kiln.react``: each reactor on a stream written by hand and on a replayed fixture."""

import json
import math
from pathlib import Path

import pytest

import kiln
from kiln import react
from kiln.live import Set

DT = 1 / 60
NOTES_FILE = Path(__file__).parent / "data" / "notes.jsonl"


def stream(tmp_path, notes, seconds=3.0, track=0, level=lambda t: 0.2):
    """A file for ``Set.replay``: one track with a meter each 16 ms, of ``level(t)``, and
    ``notes`` as (seconds, pitch, velocity 1-127)."""
    lines = [(0.0, "/kiln/track", [track, "KICK", 1.0, 0.5, 0.2])]
    lines += [
        (i * 0.016, "/kiln/meter", [track, level(i * 0.016)] + [0.0] * 24)
        for i in range(int(seconds / 0.016))
    ]
    lines += [(t, "/kiln/note", [track, pitch, velocity]) for t, pitch, velocity in notes]
    path = tmp_path / "take.jsonl"
    path.write_text(
        "".join(json.dumps([round(t, 4), a, args]) + "\n" for t, a, args in sorted(lines))
    )
    return path


def test_a_hit_lights_a_pulse_and_it_falls(tmp_path):
    pulse = react.Pulse(fall=0.25)
    levels, struck = [], []
    with Set.replay(stream(tmp_path, [(0.5, 36, 127), (2.5, 36, 32)])) as live:
        for _ in range(180):
            live.update(DT)
            levels.append(pulse.update(live.tracks[0], DT))
            struck.append(pulse.struck)
    first, second = (i for i, n in enumerate(struck) if n)
    assert sum(struck) == 2
    assert all(level == 0.0 for level in levels[:first])  # dark until the first note
    assert levels[first] == 1.0  # a full-velocity note is full brightness, in the note's own frame
    after = levels[first + 15]  # 0.25 s later: one time constant
    assert after == pytest.approx(math.exp(-1), abs=1e-6)
    assert levels[second - 1] == 0.0  # 2 s on (eight time constants) it is out, exactly
    assert levels[second] == pytest.approx(0.35 + 0.65 * (32 / 127) ** 0.7)  # a soft note is dimmer
    assert pulse.level == levels[-1]


def test_a_pulse_with_no_track_stays_dark():
    pulse = react.Pulse()
    assert pulse.update(None, DT) == 0.0
    assert pulse.struck == 0


def audio_stream(tmp_path, bursts, seconds=3.0, bands=lambda t: range(8)):
    """A file for ``Set.replay``: one track without notes, silent but for a 64 ms burst in
    ``bands(t)`` (the low ones) at each of ``bursts`` (seconds, amplitude)."""
    lines = [(0.0, "/kiln/track", [0, "HATS", 1.0, 0.5, 0.2])]
    for i in range(int(seconds / 0.016)):
        t = i * 0.016
        loud = max((amp for at, amp in bursts if at <= t < at + 0.064), default=0.0)
        on = set(bands(t))
        lines.append((t, "/kiln/meter", [0, loud] + [loud * (b in on) for b in range(24)]))
    path = tmp_path / "audio.jsonl"
    path.write_text("".join(json.dumps([round(t, 4), a, args]) + "\n" for t, a, args in lines))
    return path


def test_a_track_without_notes_lights_a_pulse_from_the_hits_found_in_its_audio(tmp_path):
    pulse = react.Pulse(fall=1.0)
    lit = []
    with Set.replay(audio_stream(tmp_path, [(0.5, 0.9), (1.0, 0.05)])) as live:
        for _ in range(120):
            live.update(DT)
            track = live.tracks[0]
            level = pulse.update(track, DT)
            if pulse.struck:
                assert track.pitch is None
                assert level == 0.7 + 0.3 * max(track.hits)  # the strongest of the frame's hits
                lit.append(level)
    # The weaker burst shows as weaker, though the first is still falling (fall is 1 s).
    assert len(lit) == 2 and 0.7 <= lit[1] < lit[0] <= 1.0


def test_brightness_reads_a_velocity_on_a_noted_track_and_a_strength_on_any_other(tmp_path):
    with Set.replay(stream(tmp_path, [(0.1, 60, 100)])) as live:
        for _ in range(12):
            live.update(DT)
        noted = live.tracks[0]
        assert noted.pitch == 60
        assert react.brightness(noted, 1 / 127) == pytest.approx(0.35 + 0.65 * (1 / 127) ** 0.7)
        assert react.brightness(noted, 0.5) == pytest.approx(0.750, abs=0.001)
        assert react.brightness(noted, 1.0) == 1.0
        assert react.brightness(noted, 7.0) == 1.0  # clamped
    with Set.replay(audio_stream(tmp_path, [])) as live:
        live.update(DT)
        audio = live.tracks[0]
        assert react.brightness(audio, 0.0) == 0.7
        assert react.brightness(audio, 1.0) == 1.0
    assert react.brightness(None, 0.5) == pytest.approx(0.85)


@pytest.mark.parametrize("fall", [0, -1, math.nan, math.inf])
def test_a_fall_that_is_not_a_time_is_refused(fall):
    with pytest.raises(ValueError, match="fall"):
        react.Pulse(fall=fall)


def test_a_negative_dt_is_refused():
    with pytest.raises(ValueError, match="dt"):
        react.Pulse().update(None, -DT)


def test_the_module_is_reached_as_kiln_react_and_the_fixtures_kick_strikes_at_each_note():
    assert kiln.react is react
    pulse, struck, notes = kiln.react.Pulse(), 0, 0
    with Set.replay(NOTES_FILE) as live:
        for _ in range(360):
            live.update(DT)
            kick = next((t for t in live.tracks if t.name == "KICK"), None)
            pulse.update(kick, DT)
            struck += pulse.struck
            notes += len(kick.notes) if kick else 0
    assert notes == 32
    assert struck == 33  # and one hit found in its audio, before its first note


def played(tmp_path, reactor, notes, seconds=3.0, **kwargs):
    """What ``reactor`` returned at each 1/60 s update of a replay of ``notes``, and the
    frames in which the track had hits."""
    out, hit_frames = [], []
    with Set.replay(stream(tmp_path, notes, seconds, **kwargs)) as live:
        for frame in range(round(seconds * 60)):
            live.update(DT)
            track = live.tracks[0] if live.tracks else None
            out.append(reactor.update(track, DT))
            if track is not None and track.hits:
                hit_frames.append(frame)
    return out, hit_frames


def test_each_hit_steps_to_the_next_and_a_rest_starts_again(tmp_path):
    step = react.Step(3, fall=0.33, rest=1.5)
    assert step.update(None, DT) == (0.0, 0.0, 0.0) and step.index is None
    notes = [
        (t, 42, 127) for t in (0.2, 0.4, 0.6, 0.8, 2.6, 2.8)
    ]  # a rest of 1.8 s after the fourth
    levels, hits = played(tmp_path, step, notes)
    lit = [levels[frame].index(1.0) for frame in hits]
    assert lit == [0, 1, 2, 0, 0, 1]  # round the row, and from the first again after the rest
    for frame in hits:
        assert sorted(levels[frame]) == [0.0, 0.0, 1.0]  # the one before is put out at once
    falling = levels[hits[3] + 20]  # a third of a second after the fourth hit: one time constant
    assert falling == pytest.approx((math.exp(-20 / 60 / 0.33), 0.0, 0.0))
    assert max(levels[hits[4] - 1]) < 0.01  # all but out by the next hit


def test_two_hits_in_one_frame_step_twice(tmp_path):
    step = react.Step(4)
    levels, hits = played(tmp_path, step, [(0.2, 42, 127), (0.505, 42, 127), (0.506, 42, 60)], 1.0)
    assert len(hits) == 2 and step.index == 2
    assert levels[hits[1]][2] == pytest.approx(0.35 + 0.65 * (60 / 127) ** 0.7)  # the last one's


def test_a_lower_pitch_lights_a_lower_slot(tmp_path):
    slot = react.Slot(8, fall=0.3)
    notes = [(0.2, 60, 127), (0.6, 64, 127), (1.0, 62, 127), (1.4, 60, 64), (1.4, 67, 127)]
    levels, hits = played(tmp_path, slot, notes, 2.0)
    at = [levels[frame] for frame in hits]
    assert [row.index(1.0) for row in at] == [
        0,
        4,
        2,
        7,
    ]  # the lowest heard is 0, a semitone a slot
    assert at[3][0] == pytest.approx(
        0.35 + 0.65 * (64 / 127) ** 0.7
    )  # a chord lights both, each its own
    assert at[1][0] == pytest.approx(math.exp(-0.4 / 0.3), rel=0.05)  # the first is still falling
    assert slot.struck == 0 and slot.levels == levels[-1]


def test_a_range_wider_than_the_slots_is_shared_out_over_them(tmp_path):
    slot = react.Slot(4)
    notes = [(0.2, 60, 127), (0.6, 84, 127), (1.0, 72, 127), (1.4, 60, 127)]
    levels, hits = played(tmp_path, slot, notes, 2.0)
    assert [levels[frame].index(1.0) for frame in hits] == [0, 3, 1, 0]


def test_a_track_without_notes_picks_its_slot_by_how_bright_the_hit_sounds(tmp_path):
    slot = react.Slot(6, fall=0.05)
    path = audio_stream(
        tmp_path,
        [(0.5, 0.9), (1.5, 0.9), (2.5, 0.9)],
        bands=lambda t: range(18, 24) if 1 < t < 2 else range(4),
    )
    lit = []
    with Set.replay(path) as live:
        for _ in range(180):
            live.update(DT)
            levels = slot.update(live.tracks[0], DT)
            if slot.struck:
                lit.append(max(range(6), key=levels.__getitem__))
    assert len(lit) == 3 and lit[0] == lit[2] == 0 and lit[1] > 0  # dull low, bright high


def test_a_chord_is_placed_the_same_whatever_order_its_notes_arrive_in(tmp_path):
    for order in ((60, 64, 67, 72), (72, 67, 64, 60)):
        notes = [(0.2, pitch, 127) for pitch in order]
        slot, hold = react.Slot(4), react.Hold(4)
        levels, hits = played(tmp_path, slot, notes, 0.5)
        assert levels[hits[0]] == (1.0, 1.0, 1.0, 1.0)  # 13 semitones over 4 levels
        held, _ = played(tmp_path, hold, notes, 0.5, level=lambda t: 0.3)
        assert held[-1] == (1.0, 1.0, 1.0, 1.0) and hold.held == (60, 64, 67, 72)


def test_a_soft_note_after_a_hard_one_on_the_same_slot_shows_as_softer(tmp_path):
    levels, hits = played(tmp_path, react.Slot(4, fall=1.0), [(0.2, 60, 127), (0.25, 60, 32)], 0.5)
    assert levels[hits[1]][0] == pytest.approx(0.35 + 0.65 * (32 / 127) ** 0.7)


def test_a_renamed_track_gets_a_range_of_its_own(tmp_path):
    lines = [
        json.loads(line)
        for line in stream(tmp_path, [(0.2, 24, 127), (0.3, 96, 127)]).read_text().splitlines()
    ]
    lines += [[1.0, "/kiln/track", [0, "LEAD", 0.2, 0.5, 1.0]]]
    lines += [[1.2 + 0.2 * k, "/kiln/note", [0, 60 + k, 127]] for k in range(3)]
    path = tmp_path / "renamed.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in sorted(lines, key=lambda x: x[0])))
    slot, hold, lit = react.Slot(8, fall=0.02), react.Hold(8), []
    with Set.replay(path) as live:
        for _ in range(120):
            live.update(DT)
            levels = slot.update(live.tracks[0], DT)
            hold.update(live.tracks[0], DT)
            if slot.struck and live.tracks[0].name == "LEAD":
                lit.append(levels.index(1.0))
                assert hold.levels.index(1.0) == lit[-1]
    assert lit == [0, 1, 2]  # not squeezed into the bass's six octaves


def test_a_chord_waits_for_a_sound_that_comes_late_and_lets_go_of_one_that_never_comes(tmp_path):
    hold = react.Hold(4)
    late, _ = played(tmp_path, hold, [(0.5, 60, 127)], 2.5, level=lambda t: 0.3 * (0.8 <= t < 1.5))
    assert late[60][0] == 1.0  # 0.5 s after the note, 0.2 s into its sound: still held
    assert late[88][0] == 1.0 and late[140][0] < 1.0  # until the sound has gone
    never, _ = played(tmp_path, react.Hold(4), [(0.5, 60, 127)], 2.5, level=lambda t: 0.0)
    assert never[80][0] == 1.0 and never[95][0] < 1.0  # let go a second after the note


def test_a_quiet_track_and_a_loud_one_both_reach_one(tmp_path):
    for loudness in (0.1, 0.8):
        follow = react.Follow(ease=0.1)
        levels, _ = played(tmp_path, follow, [], 3.0, level=lambda t, v=loudness: v * (t < 1.5))
        assert levels[10] < levels[20] < levels[60]  # eased up, not a jump
        assert levels[85] > 0.99  # as loud as this track gets is 1, at either level
        assert levels[-1] == 0.0  # and silence is 0, exactly
        assert follow.level == levels[-1]
    assert react.Follow().update(None, DT) == 0.0


def test_a_track_under_the_floor_does_not_read_as_full(tmp_path):
    levels, _ = played(tmp_path, react.Follow(), [], 2.0, level=lambda t: 0.01)
    assert levels[-1] == pytest.approx(0.2, abs=0.01)  # 0.01 against the floor of 0.05


def test_a_chord_holds_while_it_sounds_and_lets_go(tmp_path):
    hold = react.Hold(8, release=1.4)
    chord = [(0.5, 60, 127), (0.5, 64, 100), (0.52, 67, 127)]  # the third a frame late: one chord
    b = 0.35 + 0.65 * (100 / 127) ** 0.7
    levels, _ = played(tmp_path, hold, chord, 5.0, level=lambda t: 0.3 * (0.5 <= t < 2.0))
    lit = pytest.approx((1.0, 0.0, 0.0, 0.0, b, 0.0, 0.0, 1.0))
    assert levels[28] == (0.0,) * 8
    assert levels[40] == lit and levels[119] == lit  # held as struck, for as long as it sounds
    gone = next(i for i in range(120, 300) if levels[i][0] < 1.0)
    assert 120 <= gone <= 160  # let go once the level has fallen away, well under a second
    later = levels[gone + 84]  # 1.4 s after: one time constant
    assert later[0] == pytest.approx(math.exp(-1), rel=0.03) and later[1] == 0.0
    assert hold.held == ()


def test_the_next_chord_takes_over_and_the_old_notes_fall(tmp_path):
    hold = react.Hold(8, release=0.5)
    notes = [(0.5, 60, 127), (0.5, 64, 127), (1.5, 62, 127), (1.5, 64, 127)]
    levels, _ = played(tmp_path, hold, notes, 2.5, level=lambda t: 0.3 * (t >= 0.5))
    assert hold.held == (62, 64)
    end = levels[-1]
    assert end[2] == 1.0 and end[4] == 1.0  # the new chord, held
    assert 0.0 < end[0] < 0.2  # the note it dropped, falling
    with Set.replay(audio_stream(tmp_path, [(0.5, 0.9)])) as live:  # no notes: nothing held
        for _ in range(60):
            live.update(DT)
            assert react.Hold(4).update(live.tracks[0], DT) == (0.0,) * 4


@pytest.mark.parametrize("make", [react.Step, react.Slot, react.Hold])
def test_a_row_needs_a_whole_number_of_levels_above_zero(make):
    with pytest.raises(ValueError, match="n is how many"):
        make(0)
    assert make(1).update(None, DT) == (0.0,)


def test_hits_found_before_a_tracks_first_note_do_not_shift_its_pitches():
    """The fixture's CHORDS has a hit found in its audio before its first note (48)."""
    slot, first = react.Slot(12, fall=0.05), None
    with Set.replay(NOTES_FILE) as live:
        for _ in range(60):
            live.update(DT)
            chords = next((t for t in live.tracks if t.name == "CHORDS"), None)
            levels = slot.update(chords, DT)
            if chords is not None and chords.notes and first is None:
                first = [i for i, level in enumerate(levels) if level > 0.3]
    assert first == [0, 7]  # 48 and 55: the lowest on slot 0, a fifth seven slots up
