"""kiln.live: a Live Set's OSC stream as tracks, smoothing, onsets, present, and replay.

No window and no Ableton: the streams are synthetic (kicks, hi-hats, a tone, silence, with a
faint noise floor) and go in through ``Set._apply``, the path a recording will use, except for
one end-to-end test over a real ``OscSender`` on loopback.
"""

import math
import random
import time

import numpy as np
import pytest

import kiln
import kiln.testing
from kiln import _state, live, osc
from kiln.live import Set
from kiln.osc import OscMessage, OscSender

DT = 1 / 60
PACKET = 1 / live.PACKET_RATE


@pytest.fixture(autouse=True)
def _clean():
    yield
    osc._close_all()
    _state.inbox.clear()


@pytest.fixture
def lset():
    with Set(0) as s:
        yield s


def meter(track, bands, level=None):
    """The /kiln/meter message for 8 band values."""
    bands = [float(b) for b in bands]
    return OscMessage("/kiln/meter", track, max(bands) if level is None else level, *bands)


def run(lset, messages, per_frame=1):
    """Applies messages, ``per_frame`` between two updates of one frame's ``DT``."""
    for i in range(0, len(messages), per_frame):
        for m in messages[i : i + per_frame]:
            lset._apply(m)
        lset.update(DT)


def synth(shape, seconds, track=0, floor=0.02, seed=0, lead=1.0):
    """Meter messages: ``lead`` seconds of silence, then ``shape(t)`` (8 bands) over a floor.

    The floor is uniform noise in 0..floor on every band. Returns the messages, and the packet
    index where the shape starts.
    """
    rng = np.random.default_rng(seed)
    start = round(lead * live.PACKET_RATE)
    out = []
    for n in range(start + round(seconds * live.PACKET_RATE)):
        bands = np.zeros(8) if n < start else np.asarray(shape((n - start) * PACKET))
        out.append(meter(track, np.clip(bands + rng.uniform(0, floor, 8), 0, 1)))
    return out, start


def kick(t):
    # A low burst every half second, 100 ms decay.
    bands = np.zeros(8)
    bands[0] = 0.95 * math.exp(-(t % 0.5) / 0.1)
    bands[1] = 0.3 * bands[0]
    return bands


def hats(t):
    # 16ths at 120 BPM (every 125 ms) on the high bands, alternately loud and soft.
    bands = np.zeros(8)
    velocity = 0.8 if int(t / 0.125 + 1e-9) % 2 == 0 else 0.5
    bands[6] = velocity * math.exp(-(t % 0.125) / 0.03)
    bands[7] = 0.8 * bands[6]
    return bands


def tone(t):
    return np.array([0.3, 0.5, 0.4, 0.2, 0.1, 0.05, 0.02, 0.01])


def silence(t):
    return np.zeros(8)


def ringing(t):
    # A hit a second, with a tail that decays over 400 ms and swells 6 times a second by 30 %.
    ph = t % 1.0
    bands = np.zeros(8)
    bands[2] = 0.9 * math.exp(-ph / 0.4) * (0.7 + 0.3 * math.cos(2 * math.pi * 6 * ph))
    bands[3] = 0.5 * bands[2]
    return bands


def hits(messages, track=0):
    """Feeds one packet per frame; returns the packet indices where a hit was found."""
    with Set(0) as s:
        found = []
        for n, m in enumerate(messages):
            before = s._tracks[track]._hits if track in s._tracks else 0
            run(s, [m])
            if s._tracks[track]._hits > before:
                found.append(n)
        return found


# --- tracks, names and colours


def test_six_tracks_appear_in_index_order_with_names_and_colours(lset):
    order = [3, 0, 5, 1, 4, 2]
    names = ["kick", "bass", "pad", "lead", "hats", "fx"]
    colors = [(0.25, 0.5, 0.75), (1.0, 0.0, 0.0), (0.0, 1.0, 0.5), (0.5, 0.5, 0.5)] * 2
    assert lset.tracks == []
    for i in order:
        lset._apply(OscMessage("/kiln/track", i, names[i], *colors[i]))
        lset._apply(meter(i, [0.1 * (i + 1)] * 8))
    lset.update(DT)
    tracks = lset.tracks
    assert [t.index for t in tracks] == [0, 1, 2, 3, 4, 5]
    assert [t.name for t in tracks] == names
    assert [t.color for t in tracks] == colors[:6]
    assert all(t.present for t in tracks)
    assert tracks[2].level == pytest.approx(0.3)
    assert lset.ignored == 0


def test_a_track_known_only_by_its_meter_has_a_default_name_and_a_neutral_colour(lset):
    lset._apply(meter(7, [0.2] * 8))
    (track,) = lset.tracks
    assert track.name == "track 7"
    assert track.color == live._NEUTRAL and all(0 <= c <= 1 for c in track.color)
    lset._apply(OscMessage("/kiln/track", 7, "bass", 1, 0, 0))  # ints stand for floats
    assert (track.name, track.color) == ("bass", (1.0, 0.0, 0.0))
    assert lset.tracks == [track]  # the same object


def test_beat_sets_tempo_beat_and_playing(lset):
    assert (lset.tempo, lset.beat, lset.playing) == (120.0, 0.0, False)
    lset._apply(OscMessage("/kiln/beat", 12.5, 128.0, 1))
    assert (lset.tempo, lset.beat, lset.playing) == (128.0, 12.5, True)
    lset._apply(OscMessage("/kiln/beat", 13.0, 128, 0))
    assert (lset.beat, lset.playing) == (13.0, False)


def test_a_track_reads_back_read_only(lset):
    lset._apply(meter(0, [0.5] * 8))
    track = lset.tracks[0]
    with pytest.raises(AttributeError):
        track.level = 1.0  # type: ignore[misc]
    with pytest.raises(ValueError):
        track.bands[0] = 1.0
    lset.tracks.clear()  # a copy: the set's own list is untouched
    assert len(lset.tracks) == 1


def test_kiln_live_resolves_lazily():
    assert kiln.live is live and "live" in dir(kiln)


# --- present and absent


def test_a_track_silent_for_two_seconds_leaves_and_returns_as_the_same_object(lset):
    stream = [m for n in range(60) for m in (meter(0, [0.6] * 8), meter(1, [0.4] * 8))]
    run(lset, stream, per_frame=2)
    a, b = lset.tracks
    assert a.present and b.present and a.level > 0.5
    for _ in range(int(live.PRESENT_TIMEOUT / DT) - 3):  # track 1 goes on, track 0 stops
        lset._apply(meter(1, [0.4] * 8))
        lset.update(DT)
    assert a.present  # not yet two seconds
    for _ in range(6):
        lset._apply(meter(1, [0.4] * 8))
        lset.update(DT)
    assert not a.present and b.present
    assert (a.level, a.onset, a.centroid) == (0.0, 0.0, 0.0) and not a.bands.any()
    lset._apply(meter(0, [0.7] * 8))
    lset.update(DT)
    assert a.present and lset.tracks[0] is a
    assert a.level == pytest.approx(0.7)  # starts from what it is now, not a rise from zero
    assert a._hits == 0  # and the return is not a hit


def test_a_stalled_track_fades_before_it_leaves(lset):
    run(lset, [meter(0, [0.8] * 8)] * 30)
    track = lset.tracks[0]
    steady = track.level
    for _ in range(round(1.0 / DT)):  # one second of nothing
        lset.update(DT)
    assert track.present and 0 < track.level < 0.05 * steady
    assert track.bands.max() < 0.05 * steady


def test_a_track_message_alone_does_not_keep_a_silent_track_present(lset):
    lset._apply(meter(0, [0.5] * 8))
    for _ in range(round(2.5 / DT)):
        lset._apply(OscMessage("/kiln/track", 0, "a", 0.1, 0.2, 0.3))
        lset.update(DT)
    assert not lset.tracks[0].present


# --- smoothing


def test_level_and_bands_rise_in_the_documented_time_and_fall_slower(lset):
    run(lset, [meter(0, [0.0] * 8)] * 60)
    track = lset.tracks[0]
    up = 0
    while track.level < 0.9 * 0.8:
        run(lset, [meter(0, [0.8] * 8)])
        up += 1
        assert up < 30
    assert up * PACKET <= 2.303 * live.LEVEL_ATTACK + PACKET  # 90 % in 2.3 time constants
    assert up * PACKET >= 2.303 * live.LEVEL_ATTACK - PACKET
    assert track.bands == pytest.approx(track.level)  # a flat spectrum smooths like the level
    run(lset, [meter(0, [0.8] * 8)] * 120)
    assert track.level == pytest.approx(0.8, abs=1e-3)
    down = 0
    while track.level > 0.1 * 0.8:
        run(lset, [meter(0, [0.0] * 8)])
        down += 1
        assert down < 120
    assert down * PACKET <= 2.303 * live.LEVEL_RELEASE + PACKET
    assert down * PACKET >= 2.303 * live.LEVEL_RELEASE - PACKET
    assert down > 3 * up  # slower than the attack


def test_the_centroid_is_where_the_energy_sits(lset):
    low = np.zeros(8)
    low[0] = 0.8
    high = np.zeros(8)
    high[7] = 0.8
    mid = np.zeros(8)
    mid[3], mid[4] = 0.5, 0.5
    run(lset, [meter(i, b) for _ in range(120) for i, b in enumerate((low, mid, high))], 3)
    a, b, c = lset.tracks
    assert a.centroid == pytest.approx(0.0, abs=1e-6)
    assert b.centroid == pytest.approx(0.5)
    assert c.centroid == pytest.approx(1.0)
    run(lset, [meter(0, [0.0] * 8)] * 120)
    assert a.centroid == 0.0 and a.present  # silent


# --- onsets


@pytest.mark.parametrize("seed", range(3))
def test_one_onset_per_kick_and_none_between(seed):
    messages, start = synth(kick, 10, seed=seed)
    found = hits(messages)
    assert found == [start + 30 * k for k in range(20)]  # at the packet of each hit, 20 in all


def test_an_onset_jumps_to_the_strength_and_falls_between_hits():
    messages, start = synth(kick, 3)
    with Set(0) as s:
        series = []
        for m in messages:
            run(s, [m])
            series.append(s.tracks[0].onset)
    assert max(series[:start]) == 0.0
    assert series[start + 29] < 0.1  # between hits, nearly gone: a pulse, not a level
    assert series[start + 30] > 0.8  # and then the jump, in one packet
    assert series[start + 32] < series[start + 31] < series[start + 30] + 1e-12
    assert series[start + 30 + 24] < 0.1  # 400 ms later


@pytest.mark.parametrize("seed", range(3))
def test_one_onset_per_hat_hit_on_a_busy_pattern(seed):
    messages, start = synth(hats, 10, seed=seed)
    found = hits(messages)
    expected = [start + round(k * 7.5) for k in range(80)]
    assert len(found) == 80
    assert all(abs(f - e) <= 1 for f, e in zip(found, expected, strict=True))
    assert min(b - a for a, b in zip(found, found[1:], strict=False)) > live._HOLD  # refractory


@pytest.mark.parametrize("shape", [tone, silence])
@pytest.mark.parametrize("floor", [0.02, 0.04])
def test_no_onsets_on_a_steady_tone_or_on_silence(shape, floor):
    for seed in range(3):
        assert hits(synth(shape, 10, floor=floor, seed=seed, lead=0)[0]) == []


@pytest.mark.parametrize("seed", range(3))
def test_a_ringing_tail_does_not_trigger_twice(seed):
    messages, start = synth(ringing, 10, seed=seed)
    assert hits(messages) == [start + 60 * k for k in range(10)]


def test_a_soft_attack_is_found_once_and_its_strength_follows_the_rise():
    ramp = [[0.0] * 8] * 90
    ramp += [[step, 0, 0, 0, 0, 0, 0, 0] for step in (0.2, 0.4, 0.6, 0.8)]
    ramp += [[0.8, 0, 0, 0, 0, 0, 0, 0]] * 30
    with Set(0) as s:
        series = []
        for b in ramp:
            run(s, [meter(0, b)])
            series.append(s.tracks[0].onset)
        assert s.tracks[0]._hits == 1  # one hit, though four packets rise
        assert series[90] == 0.0 and series[91] > 0  # found at the second step
        # The strength follows the rise but reads weak: the true step is 0.8.
        assert 0.35 < max(series) < 0.8


def test_a_hit_does_not_need_one_packet_per_frame():
    messages, start = synth(kick, 4)
    with Set(0) as s:
        run(s, messages, per_frame=5)  # 12 ms frames' worth: several packets in a frame
        assert s.tracks[0]._hits == 8


# --- malformed and unknown messages


def test_unknown_and_malformed_messages_are_ignored_and_counted(lset):
    good = [0.2] * 8
    bad = [
        OscMessage("/other/thing", 1, 2.0),
        OscMessage("/kiln"),
        OscMessage("/kiln/meter"),
        OscMessage("/kiln/meter", 0, *good),  # a band missing
        OscMessage("/kiln/meter", 0, 0.5, *good, 0.1),  # a band too many
        OscMessage("/kiln/meter", "0", 0.5, *good),
        OscMessage("/kiln/meter", 0.0, 0.5, *good),  # a float track
        OscMessage("/kiln/meter", True, 0.5, *good),
        OscMessage("/kiln/meter", -1, 0.5, *good),
        OscMessage("/kiln/meter", live.MAX_TRACK + 1, 0.5, *good),
        OscMessage("/kiln/meter", 10**9, 0.5, *good),
        OscMessage("/kiln/meter", 0, "loud", *good),
        OscMessage("/kiln/meter", 0, 0.5, *good[:7], "x"),
        OscMessage("/kiln/meter", 0, 0.5, *good[:7], b"x"),
        OscMessage("/kiln/meter", 0, float("nan"), *good),
        OscMessage("/kiln/meter", 0, 0.5, *good[:7], float("inf")),
        OscMessage("/kiln/meter", 0, 0.5, *good[:7], float("-inf")),
        OscMessage("/kiln/track", 0, "a", 0.1, 0.2),
        OscMessage("/kiln/track", 0, 5, 0.1, 0.2, 0.3),  # a name that is not a string
        OscMessage("/kiln/track", -2, "a", 0.1, 0.2, 0.3),
        OscMessage("/kiln/track", 0, "a", 0.1, float("nan"), 0.3),
        OscMessage("/kiln/track", 0, "a", "red", 0.2, 0.3),
        OscMessage("/kiln/beat", 1.0, 120.0),
        OscMessage("/kiln/beat", 1.0, 0.0, 1),  # no tempo
        OscMessage("/kiln/beat", 1.0, 5000.0, 1),
        OscMessage("/kiln/beat", float("nan"), 120.0, 1),
        OscMessage("/kiln/beat", 1.0, float("inf"), 1),
        OscMessage("/kiln/beat", 1.0, 120.0, 2),
        OscMessage("/kiln/beat", 1.0, 120.0, 1.0),
        OscMessage("/kiln/beat", 1.0, 120.0, "1"),
    ]
    for message in bad:
        lset._apply(message)
    lset.update(DT)
    assert lset.ignored == len(bad)
    assert lset.tracks == []  # nothing a bad message said made a track
    assert (lset.tempo, lset.beat, lset.playing) == (120.0, 0.0, False)
    lset._apply(meter(0, good))
    assert lset.ignored == len(bad) and len(lset.tracks) == 1
    with pytest.raises(AttributeError):
        lset.ignored = 0  # type: ignore[misc]


def test_values_outside_zero_to_one_are_clamped_not_ignored(lset):
    lset._apply(OscMessage("/kiln/meter", 0, 2.5, -1.0, 7.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5))
    lset._apply(OscMessage("/kiln/track", 0, "x", 3.0, -3.0, 0.5))
    track = lset.tracks[0]
    assert track.level == 1.0 and list(track.bands) == [0.0, 1.0] + [0.5] * 6
    assert track.color == (1.0, 0.0, 0.5)
    assert lset.ignored == 0


def test_a_flood_of_garbage_never_raises_and_a_long_name_is_cut(lset):
    rng = random.Random(1)
    junk = [1, -1, 0.5, "x", b"y", float("nan"), 10**12, 2**31 - 1]
    for _ in range(2000):
        address = rng.choice(["/kiln/meter", "/kiln/track", "/kiln/beat", "/x"])
        lset._apply(OscMessage(address, *(rng.choice(junk) for _ in range(rng.randint(0, 11)))))
    lset.update(DT)
    lset._apply(OscMessage("/kiln/track", 4, "n" * 5000, 0, 0, 0))
    (track,) = (t for t in lset.tracks if t.index == 4)
    assert track.name == "n" * 64


def test_update_rejects_a_bad_dt(lset):
    for dt in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            lset.update(dt)
    lset.update(0)


# --- determinism


def state(lset):
    return [
        (t.index, t.name, t.color, t.level, t.bands.tobytes(), t.onset, t.centroid, t.present)
        + (t._hits,)
        for t in lset.tracks
    ] + [(lset.tempo, lset.beat, lset.playing, lset.ignored)]


def mixed_stream():
    kicks, _ = synth(kick, 4, track=0, seed=1)
    hat, _ = synth(hats, 4, track=1, seed=2)
    pad, _ = synth(tone, 4, track=2, seed=3)
    stream = [OscMessage("/kiln/track", i, f"t{i}", 0.1 * i, 0.5, 0.25) for i in range(3)]
    for k, h, p in zip(kicks, hat, pad, strict=True):
        stream += [k, h, p, OscMessage("/kiln/beat", 1.0, 124.0, 1)]
    return stream


def frames_of(stream, cuts):
    """The stream cut in the given places: one frame's messages each."""
    edges = [0, *cuts, len(stream)]
    return [stream[a:b] for a, b in zip(edges, edges[1:], strict=False)]


def play(frames):
    with Set(0) as s:
        for frame in frames:
            for m in frame:
                s._apply(m)
            s.update(DT)
        return state(s)


def test_the_same_stream_twice_is_bit_identical():
    stream = mixed_stream()
    n = len(stream)
    cuts = sorted(random.Random(5).sample(range(1, n), 299))
    assert play(frames_of(stream, cuts)) == play(frames_of(stream, cuts))


def test_how_packets_fall_into_frames_does_not_change_the_result():
    stream = mixed_stream()
    n = len(stream)
    count = 300  # frames, each of DT, whatever it holds
    even = [round(n * i / count) for i in range(1, count)]
    reference = play(frames_of(stream, even))
    assert reference[0][-1] > 0  # and the stream has hits in it
    for seed in (1, 2, 3):
        cuts = sorted(random.Random(seed).sample(range(1, n - 1), count - 1))
        assert play(frames_of(stream, cuts)) == reference
    assert play(frames_of(stream, [])) == reference  # all of it in one frame


# --- over a socket


def wait_until(condition, timeout=10.0):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.001)


def test_a_stream_through_osc_sender_reaches_the_tracks():
    with Set(0) as s, OscSender("127.0.0.1", s.port) as out:
        assert s.port > 0 and not s.closed
        for i in range(3):
            out.send_message("/kiln/track", i, f"track-{i}", 0.25, 0.5, 0.75)
        for _ in range(30):
            for i in range(3):
                out.send_message("/kiln/meter", i, 0.5, *([0.5] * 8))
        out.send_message("/kiln/other", 1)
        out.send_message("/kiln/beat", 8.0, 140.0, 1)

        def arrived():
            kiln.testing.drain_calls()
            s.update(0)
            return s.beat == 8.0

        wait_until(arrived)
        assert [t.name for t in s.tracks] == ["track-0", "track-1", "track-2"]
        assert s.tracks[1].color == (0.25, 0.5, 0.75)
        assert all(t.level == pytest.approx(0.5) for t in s.tracks)
        assert (s.tempo, s.playing, s.ignored) == (140.0, True, 1)
    assert s.closed


# --- cost


def test_sixteen_tracks_cost_a_frame_little():
    rng = np.random.default_rng(0)
    frames = [
        [
            meter(i, np.clip(0.3 * abs(math.sin(f / 7 + i)) + rng.uniform(0, 0.1, 8), 0, 1))
            for i in range(16)
        ]
        for f in range(60)
    ]
    with Set(0) as s:
        for m in frames[0]:
            s._apply(m)
        start = time.perf_counter()
        for frame in frames:
            for m in frame:
                s._apply(m)
            s.update(DT)
        per_frame = (time.perf_counter() - start) / len(frames)
    assert len(s.tracks) == 16
    assert per_frame < 0.005, f"{per_frame * 1000:.2f} ms a frame for 16 tracks"
