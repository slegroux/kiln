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


def stream(tmp_path, notes, seconds=3.0, track=0):
    """A file for ``Set.replay``: one track with a meter each 16 ms and ``notes`` as
    (seconds, pitch, velocity 1-127)."""
    lines = [(0.0, "/kiln/track", [track, "KICK", 1.0, 0.5, 0.2])]
    lines += [
        (i * 0.016, "/kiln/meter", [track, 0.2] + [0.0] * 24) for i in range(int(seconds / 0.016))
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


def audio_stream(tmp_path, bursts, seconds=3.0):
    """A file for ``Set.replay``: one track without notes, silent but for a 64 ms burst in
    its low bands at each of ``bursts`` (seconds, amplitude)."""
    lines = [(0.0, "/kiln/track", [0, "HATS", 1.0, 0.5, 0.2])]
    for i in range(int(seconds / 0.016)):
        t = i * 0.016
        loud = max((amp for at, amp in bursts if at <= t < at + 0.064), default=0.0)
        lines.append((t, "/kiln/meter", [0, loud] + [loud] * 8 + [0.0] * 16))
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


def test_a_negative_dt_and_a_fall_that_is_not_a_number_are_refused():
    with pytest.raises(ValueError, match="dt"):
        react.Pulse().update(None, -DT)
    with pytest.raises(Exception, match="fall|float"):
        react.Pulse(fall="fast")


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
