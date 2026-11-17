"""kiln.live: a Live Set's OSC stream as tracks, smoothing, onsets, present, and replay.

No window and no Ableton: the streams are synthetic (kicks, hi-hats, a tone, silence, with a
faint noise floor) and go in through ``Set._apply``, the path a recording will use, except for
one end-to-end test over a real ``OscSender`` on loopback.
"""

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pytest

import kiln
import kiln.testing
from kiln import _state, live, osc
from kiln.live import Set
from kiln.osc import OscMessage, OscSender

DT = 1 / 60
PACKET = 1 / live.PACKET_RATE
N = live.NBANDS
CENTRE = np.arange(N)


@pytest.fixture(autouse=True)
def _clean():
    yield
    osc._close_all()
    live._close_all()
    _state.inbox.clear()


@pytest.fixture
def lset():
    with Set(0) as s:
        yield s


def meter(track, bands, level=None):
    """The /kiln/meter message for a track: one value, or all ``live.NBANDS`` bands."""
    bands = [float(b) for b in np.broadcast_to(bands, N)]
    return OscMessage("/kiln/meter", track, max(bands) if level is None else level, *bands)


def run(lset, messages, per_frame=1):
    """Applies messages, ``per_frame`` between two updates of one frame's ``DT``."""
    for i in range(0, len(messages), per_frame):
        for m in messages[i : i + per_frame]:
            lset._apply(m)
        lset.update(DT)


def peak_held(shape, n, sub=12):
    """What the device sends for packet ``n``: the largest value in the interval since the last."""
    times = (n - 1) * PACKET + np.arange(1, sub + 1) / sub * PACKET
    return np.max([shape(t) for t in times], axis=0)


def synth(shape, seconds, track=0, floor=0.005, seed=0, lead=1.0, gain=1.0, hold=True):
    """Meter messages: ``lead`` seconds of silence, then ``shape(t)`` (24 bands) over a floor.

    ``shape`` is the band amplitudes at time ``t`` and the packets hold the peak over their
    interval, as the device's do (``hold=False`` samples at the packet instead). The floor is
    uniform noise in 0..floor on every band (0.005 is -46 dB, under ``live.NOISE_FLOOR``) and
    ``gain`` scales all of it, noise too, as attenuating the audio would. Returns the messages
    and the packet index where the shape starts.
    """
    rng = np.random.default_rng(seed)
    start = round(lead * live.PACKET_RATE)
    out = []
    for n in range(start + round(seconds * live.PACKET_RATE)):
        if n < start:
            bands = np.zeros(N)
        else:
            bands = peak_held(shape, n - start) if hold else shape((n - start) * PACKET)
        out.append(meter(track, np.clip((bands + rng.uniform(0, floor, N)) * gain, 0, 1)))
    return out, start


def bands_at(indices, values):
    bands = np.zeros(N)
    bands[list(indices)] = values
    return bands


def kick(t):
    # A low burst every half second, 100 ms decay.
    e = math.exp(-(t % 0.5) / 0.1)
    return bands_at([1, 2, 3, 4], [0.95 * e, 0.8 * e, 0.4 * e, 0.2 * e])


def hats(t):
    # 16ths at 120 BPM (every 125 ms) on the high bands, alternately loud and soft.
    velocity = 0.8 if int(t / 0.125 + 1e-9) % 2 == 0 else 0.5
    e = velocity * math.exp(-(t % 0.125) / 0.03)
    return bands_at(range(17, 23), [e * w for w in (0.6, 0.8, 1.0, 0.9, 0.7, 0.4)])


def tone(t):
    return 0.4 * np.exp(-CENTRE / 8.0)


def silence(t):
    return np.zeros(N)


def ringing(t):
    # A hit a second, with a tail that decays over 400 ms and swells 6 times a second by 30 %.
    ph = t % 1.0
    e = math.exp(-ph / 0.4) * (0.7 + 0.3 * math.cos(2 * math.pi * 6 * ph))
    return bands_at([6, 7, 8], [0.9 * e, 0.6 * e, 0.3 * e])


def tremolo(t):
    # A pad whose level swings 6 times a second, down by 30 %.
    swing = 1 - 0.3 * (0.5 - 0.5 * math.cos(2 * math.pi * 6 * t))
    return 0.35 * swing * np.exp(-(((CENTRE - 10) / 5.0) ** 2))


def vibrato(t):
    # A pad whose pitch swings 6 times a second, over one band either way.
    centre = 10 + 1.5 * math.sin(2 * math.pi * 6 * t)
    return 0.35 * np.exp(-(((CENTRE - centre) / 1.5) ** 2))


def click(t):
    # One 3 ms click, between two packets (0.4 s is a packet instant, 0.416 the next).
    return bands_at([3, 4, 5], [0.9, 0.7, 0.5]) if 0.405 <= t < 0.408 else np.zeros(N)


def soft_attack(t):
    # A rise over four packets.
    step = min(max((t - 0.3) / (4 * PACKET), 0.0), 1.0)
    return bands_at([2, 3], [0.8 * step, 0.6 * step])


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
        lset._apply(meter(i, 0.1 * (i + 1)))
    lset.update(DT)
    tracks = lset.tracks
    assert [t.index for t in tracks] == [0, 1, 2, 3, 4, 5]
    assert [t.name for t in tracks] == names
    assert [t.color for t in tracks] == colors[:6]
    assert all(t.present for t in tracks)
    assert tracks[2].level == pytest.approx(0.3)
    assert lset.ignored == 0


def test_a_track_known_only_by_its_meter_has_a_default_name_and_a_neutral_colour(lset):
    lset._apply(meter(7, 0.2))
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
    lset._apply(meter(0, 0.5))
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
    stream = [m for n in range(60) for m in (meter(0, 0.6), meter(1, 0.4))]
    run(lset, stream, per_frame=2)
    a, b = lset.tracks
    assert a.present and b.present and a.level > 0.5
    for _ in range(int(live.PRESENT_TIMEOUT / DT) - 3):  # track 1 goes on, track 0 stops
        lset._apply(meter(1, 0.4))
        lset.update(DT)
    assert a.present  # not yet two seconds
    for _ in range(6):
        lset._apply(meter(1, 0.4))
        lset.update(DT)
    assert not a.present and b.present
    assert (a.level, a.onset, a.centroid) == (0.0, 0.0, 0.0) and not a.bands.any()
    lset._apply(meter(0, 0.7))
    lset.update(DT)
    assert a.present and lset.tracks[0] is a
    assert a.level == pytest.approx(0.7)  # starts from what it is now, not a rise from zero
    assert a._hits == 0  # and the return is not a hit


def test_a_stalled_track_fades_before_it_leaves(lset):
    run(lset, [meter(0, 0.8)] * 30)
    track = lset.tracks[0]
    steady = track.level
    for _ in range(round(1.0 / DT)):  # one second of nothing
        lset.update(DT)
    assert track.present and 0 < track.level < 0.05 * steady
    assert track.bands.max() < 0.05 * steady


def test_a_track_known_only_from_its_track_message_is_listed_but_not_present(lset):
    for _ in range(round(2.5 / DT)):
        lset._apply(OscMessage("/kiln/track", 0, "a", 0.1, 0.2, 0.3))
        lset.update(DT)
    (track,) = lset.tracks
    assert track.name == "a" and not track.present
    lset._apply(meter(0, 0.5))
    assert track.present and lset.tracks == [track]  # its first meter makes it present
    for _ in range(round(2.5 / DT)):  # and track messages alone do not keep it so
        lset._apply(OscMessage("/kiln/track", 0, "a", 0.1, 0.2, 0.3))
        lset.update(DT)
    assert not track.present


# --- smoothing


def test_level_and_bands_rise_in_the_documented_time_and_fall_slower(lset):
    run(lset, [meter(0, 0.0)] * 60)
    track = lset.tracks[0]
    up = 0
    while track.level < 0.9 * 0.8:
        run(lset, [meter(0, 0.8)])
        up += 1
        assert up < 30
    assert up * PACKET <= 2.303 * live.LEVEL_ATTACK + PACKET  # 90 % in 2.3 time constants
    assert up * PACKET >= 2.303 * live.LEVEL_ATTACK - PACKET
    assert track.bands == pytest.approx(track.level)  # a flat spectrum smooths like the level
    run(lset, [meter(0, 0.8)] * 120)
    assert track.level == pytest.approx(0.8, abs=1e-3)
    down = 0
    while track.level > 0.1 * 0.8:
        run(lset, [meter(0, 0.0)])
        down += 1
        assert down < 120
    assert down * PACKET <= 2.303 * live.LEVEL_RELEASE + PACKET
    assert down * PACKET >= 2.303 * live.LEVEL_RELEASE - PACKET
    assert down > 3 * up  # slower than the attack


def test_the_centroid_is_where_the_energy_sits(lset):
    low = bands_at([0], [0.8])
    high = bands_at([N - 1], [0.8])
    mid = bands_at([11, 12], [0.5, 0.5])
    run(lset, [meter(i, b) for _ in range(120) for i, b in enumerate((low, mid, high))], 3)
    a, b, c = lset.tracks
    assert a.centroid == pytest.approx(0.0, abs=1e-6)
    assert b.centroid == pytest.approx(0.5)  # between bands 11 and 12 of 0..23
    assert c.centroid == pytest.approx(1.0)
    run(lset, [meter(0, 0.0)] * 120)
    assert a.centroid == 0.0 and a.present  # silent


def test_bands_are_24_long_and_in_amplitude(lset):
    lset._apply(meter(0, np.linspace(0.0, 1.0, N)))
    assert lset.tracks[0].bands.shape == (N,) == (24,) and live.NBANDS == 24
    assert list(lset.tracks[0].bands) == pytest.approx(list(np.linspace(0.0, 1.0, N)))


# --- onsets


def packet_of(period, k):
    """The packet that holds the k-th event of a pattern repeating every ``period`` seconds."""
    return math.ceil(k * period / PACKET - 1e-6)


def near(found, expected, slack=1):
    return len(found) == len(expected) and all(
        abs(f - e) <= slack for f, e in zip(found, expected, strict=True)
    )


@pytest.mark.parametrize("seed", range(3))
def test_one_onset_per_kick_and_none_between(seed):
    messages, start = synth(kick, 10, seed=seed)
    found = hits(messages)
    assert near(found, [start + packet_of(0.5, k) for k in range(20)])  # the packet of each hit


def test_an_onset_jumps_to_the_strength_and_falls_between_hits():
    messages, start = synth(kick, 3)
    with Set(0) as s:
        series = []
        for m in messages:
            run(s, [m])
            series.append(s.tracks[0].onset)
    assert max(series[:start]) == 0.0
    hit = start + packet_of(0.5, 1)
    assert series[hit - 1] < 0.1  # between hits, nearly gone: a pulse, not a level
    assert series[hit] > 0.8  # and then the jump, in one packet
    assert series[hit + 2] < series[hit + 1] < series[hit] + 1e-12
    assert series[hit + 25] < 0.1  # 400 ms later


@pytest.mark.parametrize("seed", range(3))
def test_one_onset_per_hat_hit_on_a_busy_pattern(seed):
    messages, start = synth(hats, 10, seed=seed)
    found = hits(messages)
    assert near(found, [start + packet_of(0.125, k) for k in range(80)])
    assert min(b - a for a, b in zip(found, found[1:], strict=False)) > live._HOLD  # refractory


@pytest.mark.parametrize(
    ("shape", "floor"),
    [(tone, 0.005), (tone, 0.01), (tone, 0.04), (silence, 0.005), (silence, 0.01)],
)
def test_no_onsets_on_a_steady_tone_or_on_silence(shape, floor):
    # A noise floor is silence up to live.NOISE_FLOOR; under a tone, noise well above it is too.
    for seed in range(3):
        assert hits(synth(shape, 10, floor=floor, seed=seed, lead=0)[0]) == []


@pytest.mark.parametrize("seed", range(3))
def test_a_ringing_tail_does_not_trigger_twice(seed):
    messages, start = synth(ringing, 10, seed=seed)
    assert near(hits(messages), [start + packet_of(1.0, k) for k in range(10)])


@pytest.mark.parametrize("gain", [0.316, 0.1])  # -10 dB and -20 dB
@pytest.mark.parametrize("shape", [kick, hats])
def test_the_same_pattern_quieter_gives_the_same_hits(shape, gain):
    for seed in range(3):
        loud = hits(synth(shape, 10, seed=seed)[0])
        quiet = hits(synth(shape, 10, seed=seed, gain=gain)[0])
        assert len(loud) == (20 if shape is kick else 80)
        assert quiet == loud  # the very packets, not just as many


def test_a_quieter_hit_is_weaker_but_still_a_hit():
    strengths = []
    for gain in (1.0, 0.316, 0.1):
        messages, start = synth(kick, 2, gain=gain)
        with Set(0) as s:
            peak = 0.0
            for m in messages:
                run(s, [m])
                peak = max(peak, s.tracks[0].onset)
        strengths.append(peak)
    assert strengths[0] > strengths[1] > strengths[2] > 0.3


def test_a_pad_with_a_tremolo_gives_no_hits():
    for seed in range(3):
        assert hits(synth(tremolo, 10, seed=seed, lead=0)[0]) == []
        assert hits(synth(tremolo, 10, seed=seed, lead=0, gain=0.1)[0]) == []


def test_a_pad_with_a_vibrato_gives_no_hits_because_of_the_max_filter():
    assert hits(synth(vibrato, 10, lead=0)[0]) == []


def test_a_3_ms_click_between_two_packets_is_found_when_the_stream_is_peak_held():
    held, start = synth(click, 1.5, lead=1.0)
    assert hits(held) == [start + 26]  # the packet at 0.416 s holds the click's peak
    sampled, _ = synth(click, 1.5, lead=1.0, hold=False)
    assert hits(sampled) == []  # sampled at the instant, it falls between the packets


def test_a_soft_attack_is_found_once_and_reads_weaker_than_a_hit():
    messages, start = synth(soft_attack, 2)
    with Set(0) as s:
        series = []
        for m in messages:
            run(s, [m])
            series.append(s.tracks[0].onset)
        assert s.tracks[0]._hits == 1  # one hit, though four packets rise
    assert 0.15 < max(series) < 0.5  # weak: the log makes one packet carry most of the rise


def test_a_hit_does_not_need_one_packet_per_frame():
    messages, start = synth(kick, 4)
    with Set(0) as s:
        run(s, messages, per_frame=5)  # several packets in a frame
        assert s.tracks[0]._hits == 8


def test_packets_come_at_the_rate_the_device_sends():
    assert live.PACKET_RATE == 62.5 and PACKET == 0.016  # peakamp~ every 16 ms
    assert live._HOLD == 5 and live._MEAN_PACKETS == 47  # 80 ms and 0.75 s, in packets


def crescendo(seconds):
    # Every band rises together from 0 to 0.8 over the given time, then stays.
    def shape(t):
        return np.full(N, 0.8 * min(t / seconds, 1.0))

    return shape


@pytest.mark.parametrize("seconds", [0.25, 3.0])
def test_a_crescendo_is_one_hit_not_several(seconds):
    for seed in range(3):
        messages, start = synth(crescendo(seconds), seconds + 2, seed=seed)
        assert len(hits(messages)) == 1


def swell(seconds, db):
    # Every band rises together from ``db`` dB below 0.8 to 0.8: linear in dB, not in amplitude.
    def shape(t):
        return np.full(N, 0.8 * 10 ** (-db * (1 - min(t / seconds, 1.0)) / 20))

    return shape


def test_a_fast_swell_linear_in_db_still_gives_a_few_hits():
    # A KNOWN LIMIT, not a goal: its flux is constant per packet, so the local-maximum test
    # always passes and a hit comes every 6 packets until the mean catches up. This pins the
    # count so that a change to the detector is noticed (the docstring says 3 over 0.25 s).
    for seed in range(3):
        assert len(hits(synth(swell(0.25, 30), 2.25, seed=seed)[0])) == 3
        assert len(hits(synth(swell(1.0, 30), 3.0, seed=seed)[0])) == 1  # slower: one


def two_stage(t):
    # A hit that arrives in two packets: a small first stage, then the full one, 16 ms later.
    return (
        bands_at(range(N), 0.05)
        if 0.5 <= t < 0.516
        else (bands_at(range(N), 0.9) if 0.516 <= t < 0.6 else np.zeros(N))
    )


def test_a_flux_that_stays_high_for_two_packets_is_one_hit_by_the_refractory(monkeypatch):
    messages, start = synth(two_stage, 1.5)
    with Set(0) as s:
        run(s, messages)
        track = s.tracks[0]
        assert track._hits == 1
    # Without the refractory the second, larger stage (a local maximum) is a hit of its own:
    # this test has teeth.
    monkeypatch.setattr(live, "_HOLD", 0)
    with Set(0) as s:
        run(s, messages)
        assert s.tracks[0]._hits == 2


# --- a real recording


def real_clip():
    """A recording from the device: track 2, a kick every 0.5 s and a hat 0.25 s after each.

    It is 3.7 s of the music part of a Live recording and the silence before it, as the Kiln
    Tap device sent them over OSC BEFORE its per-band gain calibration (so the bands read low
    next to what the calibrated device sends). Returns the messages, the number of recorded
    silent packets at the start, the packets where the level jumps by more than 0.04 (the
    hits as the data itself shows them, found without the detector) and the packets where
    the detector finds a hit, as pinned in the file.
    """
    data = json.loads((Path(__file__).parent / "data" / "phase2_kick_hat.json").read_text())
    packets = data["packets"]
    messages = [OscMessage("/kiln/meter", 2, *p) for p in packets]
    levels = [p[0] for p in packets]
    truth = [i for i in range(1, len(levels)) if levels[i] - levels[i - 1] > 0.04]
    return messages, data["silence"], truth, data["hits"]


def test_a_real_kick_and_hat_recording_gives_a_hit_for_each_and_none_in_silence():
    messages, silence_packets, truth, pinned = real_clip()
    assert len(truth) == 12 and len(messages) == 231 and silence_packets == 44
    found = hits(messages, track=2)
    assert found == pinned  # the very packets
    assert near(found, truth, slack=2)  # and they are where the data's own level jumps
    assert (
        min(found) >= silence_packets
    )  # none in the recorded silence (the first music packet is one)
    assert hits(messages[:silence_packets], track=2) == []


def test_the_real_recording_gives_the_same_hits_in_any_frames():
    messages, _, _, _ = real_clip()
    reference = hits(messages, track=2)
    for per_frame in (2, 5, 231):
        with Set(0) as s:
            run(s, messages, per_frame=per_frame)
            assert s.tracks[0]._hits == len(reference)


def slices():
    """Two slices of a recording of a 12-track set (tracks 2 and 1), with their pinned hits."""
    data = json.loads((Path(__file__).parent / "data" / "live_phase13_slices.json").read_text())
    return [
        (seg["track"], [OscMessage("/kiln/meter", seg["track"], *p) for p in seg["packets"]], seg)
        for seg in data["segments"]
    ]


def test_slices_of_a_real_recording_give_their_pinned_hits():
    # These guard the detector: each of the refractory, the local-maximum test, the threshold
    # delta and the max filter changes the hits of one of them (see the next test).
    for track, messages, seg in slices():
        assert hits(messages, track=track) == seg["hits"]


def test_the_slices_notice_a_change_to_the_detector(monkeypatch):
    (_, track2, seg2), (_, track1, seg1) = slices()  # (track, messages, the segment)
    monkeypatch.setattr(live, "_HOLD", 0)
    assert hits(track2, track=2) != seg2["hits"] and hits(track1, track=1) != seg1["hits"]
    monkeypatch.undo()
    monkeypatch.setattr(live, "FLUX_DELTA", 0.3)
    assert hits(track2, track=2) != seg2["hits"]
    monkeypatch.undo()

    def plain(self, log):
        self._prev[:] = log  # no max filter

    monkeypatch.setattr(live.Track, "_remember", plain)
    assert hits(track2, track=2) != seg2["hits"]
    monkeypatch.undo()
    meter_packet = live.Track._meter

    def without_local_maximum(self, v):
        meter_packet(self, v)
        self._f1 = self._f2 = self._f3 = 0.0  # as if no packet had had a flux before

    monkeypatch.setattr(live.Track, "_meter", without_local_maximum)
    assert hits(track1, track=1) != seg1["hits"]


# --- malformed and unknown messages


def test_unknown_and_malformed_messages_are_ignored_and_counted(lset):
    good = [0.2] * N
    bad = [
        OscMessage("/other/thing", 1, 2.0),
        OscMessage("/kiln"),
        OscMessage("/kiln/meter"),
        OscMessage("/kiln/meter", 0, 0.5, *good[1:]),  # a band missing
        OscMessage("/kiln/meter", 0, 0.5, *good, 0.1),  # a band too many
        OscMessage("/kiln/meter", 0, 0.5, *[0.2] * 8),  # the 8 bands of an older device
        OscMessage("/kiln/meter", "0", 0.5, *good),
        OscMessage("/kiln/meter", 0.0, 0.5, *good),  # a float track
        OscMessage("/kiln/meter", True, 0.5, *good),
        OscMessage("/kiln/meter", -1, 0.5, *good),
        OscMessage("/kiln/meter", live.MAX_TRACK + 1, 0.5, *good),
        OscMessage("/kiln/meter", 10**9, 0.5, *good),
        OscMessage("/kiln/meter", 0, "loud", *good),
        OscMessage("/kiln/meter", 0, 0.5, *good[:-1], "x"),
        OscMessage("/kiln/meter", 0, 0.5, *good[:-1], b"x"),
        OscMessage("/kiln/meter", 0, float("nan"), *good),
        OscMessage("/kiln/meter", 0, 0.5, *good[:-1], float("inf")),
        OscMessage("/kiln/meter", 0, 0.5, *good[:-1], float("-inf")),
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
    lset._apply(meter(0, 0.2))
    assert lset.ignored == len(bad) and len(lset.tracks) == 1
    with pytest.raises(AttributeError):
        lset.ignored = 0  # type: ignore[misc]


def test_values_outside_zero_to_one_are_clamped_not_ignored(lset):
    lset._apply(OscMessage("/kiln/meter", 0, 2.5, -1.0, 7.0, *[0.5] * (N - 2)))
    lset._apply(OscMessage("/kiln/track", 0, "x", 3.0, -3.0, 0.5))
    track = lset.tracks[0]
    assert track.level == 1.0 and list(track.bands) == [0.0, 1.0] + [0.5] * (N - 2)
    assert track.color == (1.0, 0.0, 0.5)
    assert lset.ignored == 0


def test_ints_too_large_for_a_float_are_ignored_and_counted(lset):
    huge = 10**400  # a JSON recording can hold one; an OSC int is 32 bits
    lset._apply(OscMessage("/kiln/meter", 0, huge, *[0.2] * N))
    lset._apply(OscMessage("/kiln/meter", 0, 0.5, huge, *[0.2] * (N - 1)))
    lset._apply(OscMessage("/kiln/track", 0, "a", huge, 0.2, 0.3))
    lset._apply(OscMessage("/kiln/beat", huge, 120.0, 1))
    lset._apply(OscMessage("/kiln/beat", 1.0, huge, 1))
    lset._apply(OscMessage("/kiln/meter", 0, 0.5, 1e308, 1e308, *[0.2] * (N - 2)))  # sum to inf
    assert lset.ignored == 6 and lset.tracks == []


def test_a_flood_of_garbage_never_raises_and_a_long_name_is_cut(lset):
    rng = random.Random(1)
    junk = [1, -1, 0.5, "x", b"y", float("nan"), 10**12, 2**31 - 1]
    for _ in range(2000):
        address = rng.choice(["/kiln/meter", "/kiln/track", "/kiln/beat", "/x"])
        lset._apply(OscMessage(address, *(rng.choice(junk) for _ in range(rng.randint(0, 30)))))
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
        + (t.pitch, t.velocity, t.notes, t._hits)
        for t in lset.tracks
    ] + [
        (lset.tempo, lset.beat, lset.playing, lset.ignored)
        + (lset.scene, lset.scene_name, lset.scene_changed)
    ]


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
                out.send_message("/kiln/meter", i, 0.5, *([0.5] * N))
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


# --- record and replay


def write_file(path, lines):
    """A recording written the way the format says: one ``[seconds, address, args]`` per line."""
    path.write_text("".join(json.dumps(list(line)) + "\n" for line in lines))
    return path


def stepped(lset, steps, dt=DT):
    """The state after each of ``steps`` updates of ``dt``."""
    out = []
    for _ in range(steps):
        lset.update(dt)
        out.append(state(lset))
    return out


def test_a_recorded_stream_replays_to_the_same_tracks_bit_for_bit(tmp_path):
    path = tmp_path / "rehearsal.jsonl"
    kicks, _ = synth(kick, 2, track=0, seed=1)
    hat, _ = synth(hats, 2, track=1, seed=2)
    rng = np.random.default_rng(3)  # full-precision floats: the network keeps 32 bits of them
    pad = [meter(2, rng.uniform(0, 0.4, N)) for _ in kicks]
    frames = [
        [
            m
            for trio in zip(kicks[i : i + 2], hat[i : i + 2], pad[i : i + 2], strict=True)
            for m in trio
        ]
        for i in range(0, len(kicks), 2)
    ]
    frames[0] = [
        *(OscMessage("/kiln/track", i, f"t{i}", 0.1 * i, 0.3, 0.7) for i in range(3)),
        OscMessage("/kiln/note", 1, 60, 100),
        OscMessage("/kiln/note", 1, 64, 90),  # a chord: two notes in one frame
        OscMessage("/kiln/scene", 3, "drop"),
        OscMessage("/kiln/track", 4, b"blob", 0.1, 0.2, 0.3),
        OscMessage("/kiln/meter", 3, *([2.0] * (N + 1))),  # clamped, not ignored
        *frames[0],
    ]
    frames[3].append(OscMessage("/kiln/beat", 8.5, 124.0, 1))
    sent = 0
    live_states = []
    with Set(0) as s, OscSender("127.0.0.1", s.port) as out:
        s.record(path)
        for frame in frames:
            for m in frame:
                out.send_message(m.address, *m.args)
            sent += len(frame)
            wait_until(lambda total=sent: s._osc.received == total)
            kiln.testing.drain_calls()
            live_states += stepped(s, 1)
        live_states += stepped(s, 240)  # Live stops: the tracks fade and leave
    assert live_states[-1][0][-1] > 0 and not any(t[7] for t in live_states[-1][:-1])
    assert any(t[7] for t in live_states[len(frames) - 1][:-1])
    assert live_states[len(frames) - 1][-1][3] == 1  # the blob: ignored, counted
    assert live_states[0][1][-2] == (live.Note(60, 100 / 127), live.Note(64, 90 / 127))
    assert [live_states[i][-1][4:] for i in (0, 1)] == [(3, "drop", True), (3, "drop", False)]
    with Set.replay(path) as r:
        assert r.port is None and not r.closed
        assert stepped(r, len(live_states)) == live_states
    assert r.closed


def test_the_file_is_one_array_per_line_with_the_frames_end_as_the_time(tmp_path):
    path = tmp_path / "rec.jsonl"
    with Set(0) as s, OscSender("127.0.0.1", s.port) as out:
        s.record(path)
        out.send_message("/kiln/beat", 8.0, 140.5, 1)
        out.send_message("/kiln/track", 3, "b\u00e9ss", 0.1, 0.25, 1)
        out.send_message("/kiln/other", b"xy", 7)
        wait_until(lambda: s._osc.received == 3)
        kiln.testing.drain_calls()
        s.update(0.25)
        assert path.read_text().count("\n") == 3  # already on disk, before close
        out.send_message("/kiln/beat", 9.0, 140.5, 1)
        wait_until(lambda: s._osc.received == 4)
        kiln.testing.drain_calls()
        s.update(0.25)
    lines = path.read_text().splitlines()
    assert lines[0] == '[0.25,"/kiln/beat",[8.0,140.5,1]]'
    assert lines[1] == '[0.25,"/kiln/track",[3,"b\\u00e9ss",0.1,0.25,1]]'
    assert lines[2] == '[0.25,"/kiln/other",[null,7]]'
    assert json.loads(lines[3]) == [0.5, "/kiln/beat", [9.0, 140.5, 1]]


def test_a_recording_is_replaced_and_a_second_one_or_one_on_a_closed_set_is_refused(tmp_path):
    path = tmp_path / "rec.jsonl"
    path.write_text("old\n")
    s = Set(0)
    s.record(path)
    with pytest.raises(RuntimeError, match="already recording"):
        s.record(tmp_path / "other.jsonl")
    s.close()
    s.close()
    assert path.read_text() == ""
    with pytest.raises(RuntimeError, match="closed"):
        s.record(path)
    with Set.replay(path) as r, pytest.raises(RuntimeError, match="closed"):
        r.close()
        r.record(path)


def test_a_replay_refuses_to_record_and_leaves_its_file_alone(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text('[0.0,"/kiln/beat",[1.0,120.0,1]]\n[0.5,"/kiln/beat",[2.0,120.0,1]]\n')
    before = path.read_bytes()
    with Set.replay(path) as r:
        with pytest.raises(RuntimeError, match="replayed set does not record"):
            r.record(path)
        with pytest.raises(RuntimeError, match="replayed set does not record"):
            r.record(tmp_path / "elsewhere.jsonl")
        assert not (tmp_path / "elsewhere.jsonl").exists()
        r.update(1.0)
        assert r.beat == 2.0  # the replay still delivers
    assert path.read_bytes() == before


def real_format_file(tmp_path):
    """A recording as the other tool writes it: 4 decimals, ints for zeros, a meta line."""
    rng = np.random.default_rng(7)
    lines = [
        (0.0, "/kiln/meta", [1, "Kiln Tap", 62.5]),
        (0.0013, "/kiln/track", [0, "BD", 0.9, 0.2, 0.1]),
        (0.0013, "/kiln/track", [1, "HH", 0.1, 0.8, 0.9]),
        (0.0021, "/kiln/scene", [0, "intro"]),
    ]
    for n in range(300):
        t = 0.0027 + n * 0.016
        if n % 20 == 0:
            lines.append((round(t, 4), "/kiln/beat", [n / 8, 124, 1]))
            lines.append((round(t, 4), "/kiln/note", [0, 36, 100]))
        for i in (0, 1):
            on = 1.0 if (n % 31 == 0 and i == 0) or (n % 8 == 3 and i == 1) else 0.02
            bands = [round(float(b), 4) for b in np.clip(on * rng.uniform(0.2, 1, N), 0, 1)]
            lines.append((round(t + 0.0003 * i, 4), "/kiln/meter", [i, max(bands), *bands]))
    return write_file(tmp_path / "demo.jsonl", lines)


def test_a_recording_in_the_other_tools_format_replays_the_same_every_time(tmp_path):
    path = real_format_file(tmp_path)
    runs = []
    for _ in range(2):
        with Set.replay(path) as r:
            runs.append(stepped(r, 400))
    assert runs[0] == runs[1]
    final = runs[0][-1]
    assert [t[1] for t in final[:-1]] == ["BD", "HH"]
    assert final[-1] == (124.0, 35.0, True, 1, 0, "intro", False)  # meta ignored; scene, 15 notes
    assert any(step[0][5] > 0.5 for step in runs[0])  # the kicks are found
    assert any(t[-1] for t in final[:-1])  # hits counted


def test_a_replay_does_not_depend_on_dt_beyond_when_messages_arrive(tmp_path):
    path = real_format_file(tmp_path)
    with Set.replay(path) as a, Set.replay(path) as b:
        a.update(10.0)  # everything in one frame
        stepped(b, 1000, dt=0.01)
        assert [t.name for t in a.tracks] == [t.name for t in b.tracks]
        assert a.ignored == b.ignored == 1  # the meta line
        assert a.beat == b.beat


def test_a_message_takes_effect_in_the_update_whose_time_first_reaches_it(tmp_path):
    path = write_file(
        tmp_path / "t.jsonl",
        [
            (0.05, "/kiln/beat", [1.0, 150.0, 1]),
            (0.06, "/kiln/beat", [2.0, 160.0, 1]),
            (0.06, "/kiln/beat", [3.0, 170.0, 0]),  # same time: in file order
            (0.0601, "/kiln/beat", [4.0, 180.0, 1]),
        ],
    )
    with Set.replay(path) as r:
        seen = []
        for _ in range(5):
            r.update(0.02)
            seen.append((r.beat, r.tempo, r.playing))
    assert seen == [
        (0.0, 120.0, False),  # 0.02
        (0.0, 120.0, False),  # 0.04
        (3.0, 170.0, False),  # 0.06: the 0.05 and both 0.06 messages, in order
        (4.0, 180.0, True),  # 0.08
        (4.0, 180.0, True),
    ]


def test_a_replay_that_reaches_its_end_goes_quiet_as_when_live_stops(tmp_path):
    path = write_file(
        tmp_path / "t.jsonl",
        [(0.0, "/kiln/track", [0, "x", 0.5, 0.5, 0.5])]
        + [(n * PACKET, "/kiln/meter", [0, 0.5, *([0.5] * N)]) for n in range(20)],
    )
    with Set.replay(path) as r:
        stepped(r, 30)
        (t,) = r.tracks
        assert t.present and t.level == pytest.approx(0.5)
        stepped(r, 20)  # 0.5 s of silence after the file: fading
        assert t.present and t.level < 0.1
        stepped(r, 120)  # 2 s
        assert not t.present and t.level == 0.0 and t.name == "x"
        r.update(DT)  # and it stays quiet


def test_replay_errors_name_the_line(tmp_path):
    with pytest.raises(OSError):
        Set.replay(tmp_path / "missing.jsonl")
    ok = (0.0, "/kiln/beat", [1.0, 120.0, 1])
    bad = {
        "not json": "this is not json\n",
        "an object": '{"t": 1, "bytes": [1, 2, 3]}\n',
        "two items": '[0.1, "/kiln/beat"]\n',
        "a string time": '["0.1", "/kiln/beat", []]\n',
        "a bool time": '[true, "/kiln/beat", []]\n',
        "an address that is a number": "[0.1, 5, []]\n",
        "args that are not a list": '[0.1, "/kiln/beat", 5]\n',
        "time going back": '[-0.5, "/kiln/beat", []]\n',
    }
    for name, text in bad.items():
        path = write_file(tmp_path / "bad.jsonl", [ok])
        path.write_text(path.read_text() + "\n" + text)  # a blank line is skipped, then the bad one
        with Set.replay(path) as r:
            with pytest.raises(ValueError, match=r"bad\.jsonl, line 3"):
                r.update(0.0)  # reads the line after the one that is due
            assert r.beat == 1.0, name  # and the due message was delivered before it


def test_a_closed_replay_takes_nothing_and_says_what_it_is(tmp_path):
    path = write_file(tmp_path / "t.jsonl", [(0.0, "/kiln/beat", [1.0, 120.0, 1])])
    r = Set.replay(path)
    assert repr(r) == f"Set.replay({str(path)!r})"
    r.close()
    r.close()
    assert r.closed and repr(r).endswith(", closed)")
    r.update(1.0)
    assert r.beat == 0.0
    with Set.replay(path) as again:
        again.update(0.0)
        assert again.beat == 1.0


def test_a_replay_reads_floats_as_the_network_gives_them(tmp_path):
    values = [0.1, 0.123456789, 1 / 3, 0.30000000000000004, 1e-9]
    path = write_file(
        tmp_path / "t.jsonl",
        [(0.0, "/kiln/meter", [0, 0.5, *values, *([0.1] * (N - len(values)))])],
    )
    with Set.replay(path) as r:
        r.update(0.0)
        (t,) = r.tracks
        assert t.bands[:5].tolist() == [float(np.float32(v)) for v in values]


def test_the_end_of_a_run_closes_a_recording_and_a_replay(tmp_path):
    path = tmp_path / "rec.jsonl"
    s = Set(0)
    s.record(path)
    r = Set.replay(write_file(tmp_path / "t.jsonl", [(0.0, "/kiln/beat", [1.0, 120.0, 1])]))
    _state.run_reset_hooks()
    assert s.closed and r.closed
    assert s._recording is None and r._file is None


# --- notes and scenes

NOTES_FILE = Path(__file__).parent / "data" / "notes.jsonl"
SONG_FILE = Path(__file__).parent / "data" / "song_excerpt.jsonl"


def file_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def replay_frames(path, seconds):
    """The Set after each 1/60 s update of a replay: a list of (Set, per-track notes) per frame."""
    with Set.replay(path) as r:
        for _ in range(round(seconds * 60)):
            r.update(DT)
            yield r


def test_a_fixture_of_notes_gives_an_onset_in_the_frame_each_note_arrived():
    lines = file_lines(NOTES_FILE)
    sent = [(t, a[0], a[1], a[2]) for t, address, a in lines if address == "/kiln/note"]
    assert len(sent) == 64
    expected = {}  # frame -> notes, from the file alone: the update whose time first reaches it
    for t, track, pitch, velocity in sent:
        frame = next(i for i in range(1, 1000) if round(i * DT, 4) >= t)
        expected.setdefault((frame, track), []).append(live.Note(pitch, velocity / 127))
    seen = {}
    previous = {0: 0.0, 1: 0.0}
    for frame, r in enumerate(replay_frames(NOTES_FILE, 6), start=1):
        for track in r.tracks[:2]:
            if track.notes:
                seen[frame, track.index] = list(track.notes)
                assert track.onset > 0.5  # a hit, in the frame the note arrived
                assert track.pitch == track.notes[-1].pitch
            elif track.pitch is not None:  # between notes only a fall, whatever the bands do
                assert track.onset <= previous[track.index]  # (track 0 has kicks in its bands)
            previous[track.index] = track.onset
    assert seen == expected
    assert sum(map(len, seen.values())) == 64
    assert any(len(v) == 2 for v in seen.values())  # chords: both notes in one update


def test_a_track_with_notes_ignores_its_bands_and_a_track_without_keeps_them(tmp_path):
    lines = file_lines(NOTES_FILE)
    no_notes = write_file(tmp_path / "audio.jsonl", [x for x in lines if x[1] != "/kiln/note"])
    with Set.replay(no_notes) as r:
        r.update(6.0)
        before = [(t.index, t._hits) for t in r.tracks]
    # 9 kicks, the tone's start and 36 hats (4.5 s of each) are found in the bands
    assert [h for _, h in before] == [9, 1, 36]
    series = {}
    for name, path in (("audio", no_notes), ("notes", NOTES_FILE)):
        series[name] = [
            (r.tracks[2].onset, r.tracks[2]._hits, r.tracks[2].bands.tobytes())
            for r in replay_frames(path, 6)
        ]
        with Set.replay(path) as r:
            r.update(6.0)
            series[name, "hits"] = [t._hits for t in r.tracks]
    assert series["audio"] == series["notes"]  # the audio-only track: no change at all
    # the MIDI tracks find only what came before their first note (at 0.6 s): a kick, the tone
    assert series["notes", "hits"] == [1, 1, 36]
    assert series["audio", "hits"] == [9, 1, 36]


def test_a_track_that_never_sends_a_note_has_no_pitch_and_a_silent_notes_tuple(lset):
    run(lset, [meter(0, 0.3)])
    track = lset.tracks[0]
    assert (track.pitch, track.velocity, track.notes) == (None, 0.0, ())


def test_two_notes_in_one_update_are_both_seen_and_the_pitch_is_the_last(lset):
    run(lset, [meter(0, 0.0)])
    run(lset, [OscMessage("/kiln/note", 0, 60, 127), OscMessage("/kiln/note", 0, 67, 64)], 2)
    track = lset.tracks[0]
    assert track.notes == (live.Note(60, 1.0), live.Note(67, 64 / 127))
    assert (track.pitch, track.velocity, track.onset) == (67, 64 / 127, 1.0)
    run(lset, [meter(0, 0.0)])
    assert track.notes == () and track.pitch == 67  # the frame's notes go, the pitch stays
    assert 0.0 < track.onset < 1.0


def test_a_note_makes_a_full_pulse_that_falls_like_a_band_onset(lset):
    run(lset, [meter(0, 0.0), OscMessage("/kiln/note", 0, 40, 30)])
    track = lset.tracks[0]
    assert track.onset == 1.0 and track.velocity == 30 / 127
    run(lset, [meter(0, 0.0)] * 25)
    assert track.onset == pytest.approx(math.exp(-25 * PACKET / live.ONSET_DECAY))


def test_a_note_is_not_lost_when_frames_come_slower_than_notes(lset):
    # Sixteenths at 240 bpm (62 ms) seen at 10 frames a second: 1 or 2 notes an update.
    notes = [OscMessage("/kiln/note", 5, 60 + k, 100) for k in range(16)]
    seen = []
    for frame in range(8):
        for m in notes[frame * 2 : frame * 2 + 2]:
            lset._apply(m)
        lset.update(0.1)
        seen += lset.tracks[0].notes
    assert [n.pitch for n in seen] == list(range(60, 76))


def test_a_note_on_a_track_without_meters_fades_instead_of_holding_its_onset(lset):
    lset._apply(OscMessage("/kiln/note", 7, 60, 100))  # a track no meter ever reaches
    for _ in range(180):  # 3 s
        lset.update(DT)
    never = lset.tracks[0]
    assert not never.present and never.onset < 0.01

    run(lset, [meter(0, 0.0)])  # a track that leaves, then gets a note while absent
    gone = next(t for t in lset.tracks if t.index == 0)
    for _ in range(130):
        lset.update(DT)
    assert not gone.present
    lset._apply(OscMessage("/kiln/note", 0, 60, 100))
    for _ in range(300):  # 5 s
        lset.update(DT)
    lset._apply(meter(0, 0.0))
    lset.update(DT)
    assert gone.present and gone.notes == () and gone.onset < 0.01


def band_hits_of(lset, messages):
    """Every hit the first track had over ``messages``, one update each."""
    seen = []
    for m in messages:
        run(lset, [m])
        seen += lset.tracks[0].hits
    return seen


def test_a_noted_track_that_leaves_and_returns_finds_hits_in_its_bands_again(lset):
    run(lset, [meter(0, 0.0), OscMessage("/kiln/note", 0, 60, 100)])
    track = lset.tracks[0]
    for _ in range(130):
        lset.update(DT)  # silent for over 2 s
    assert not track.present and track.onset == 0.0 and track.notes == ()
    assert track.pitch is None and track.velocity == 0.0  # one note, then it left: nothing kept
    kicks, _ = synth(kick, 3, lead=0.2)
    seen = band_hits_of(lset, kicks[:200])  # 20 bursts in the bands
    assert track.present and len(seen) >= 5 and track._hits == len(seen)
    assert track.pitch is None


def test_a_rename_at_the_same_index_ends_note_mode(lset):
    run(lset, [OscMessage("/kiln/track", 0, "keys", 1, 0, 0), meter(0, 0.0)])
    run(lset, [OscMessage("/kiln/note", 0, 64, 90)])
    run(lset, [OscMessage("/kiln/track", 0, "keys", 1, 0, 0)])  # each second: the same name
    track = lset.tracks[0]
    assert track.pitch == 64
    run(lset, [OscMessage("/kiln/track", 0, "pad", 0, 1, 0)])  # a track was inserted above
    assert track.name == "pad" and track.pitch is None and track.velocity == 0.0
    kicks, _ = synth(kick, 3, lead=0.2)
    assert len(band_hits_of(lset, kicks[:200])) >= 5


def test_a_note_before_the_first_name_does_not_end_note_mode(lset):
    run(lset, [meter(0, 0.0), OscMessage("/kiln/note", 0, 60, 100)])
    run(lset, [OscMessage("/kiln/track", 0, "keys", 1, 0, 0)])  # the name arrives late
    assert lset.tracks[0].pitch == 60


def test_a_present_noted_track_in_a_long_rest_stays_in_note_mode(lset):
    run(lset, [OscMessage("/kiln/track", 0, "keys", 1, 0, 0), meter(0, 0.0)])
    run(lset, [OscMessage("/kiln/note", 0, 60, 100)])
    track = lset.tracks[0]
    rest, _ = synth(kick, 3, lead=10.0)  # 10 s of silent meters, then kicks
    seen = []
    for n, m in enumerate(rest):
        if n % 62 == 0:
            lset._apply(OscMessage("/kiln/track", 0, "keys", 1, 0, 0))
        run(lset, [m])
        seen += track.hits
    assert track.present and track.pitch == 60
    assert seen == [] and track._hits == 0  # no hit from the bands in the rest or the kicks


def test_a_note_after_the_reset_switches_the_track_back_to_note_mode(lset):
    run(lset, [meter(0, 0.0), OscMessage("/kiln/note", 0, 60, 100)])
    for _ in range(130):
        lset.update(DT)
    kicks, _ = synth(kick, 3, lead=0.2)
    assert len(band_hits_of(lset, kicks[:100])) >= 2  # bands again
    run(lset, [OscMessage("/kiln/note", 0, 67, 127)])
    track = lset.tracks[0]
    assert track.pitch == 67 and track.hits == (1.0,)
    before = track._hits
    assert band_hits_of(lset, kicks[100:300]) == [] and track._hits == before


# --- hits: what a sketch reacts to


def meter_file(path, messages):
    """A recording of packets, one every ``PACKET`` from the first."""
    lines = [[round((n + 1) * PACKET, 4), m.address, list(m.args)] for n, m in enumerate(messages)]
    return write_file(path, lines)


def hits_of(path, dt, seconds):
    """Every update's ``hits`` of track 0 and the detector's count, replaying at ``dt``."""
    seen = []
    with Set.replay(path) as r:
        for _ in range(round(seconds / dt)):
            r.update(dt)
            seen.append(r.tracks[0].hits if r.tracks else ())
        return seen, r.tracks[0]._hits


def test_hits_total_the_detectors_count_at_any_update_rate(tmp_path):
    messages, _ = synth(kick, 10)
    path = meter_file(tmp_path / "kicks.jsonl", messages)
    totals = []
    for rate in (30, 60, 120):
        seen, found = hits_of(path, 1 / rate, 12)
        total = sum(len(h) for h in seen)
        assert total == found == 20, rate  # one kick every half second for 10 s
        assert all(0.0 < x <= 1.0 for h in seen for x in h)
        totals.append(total)
    assert totals == [20, 20, 20]


def test_two_hits_in_one_update_are_both_in_hits_in_order(tmp_path):
    messages, _ = synth(kick, 10)
    path = meter_file(tmp_path / "kicks.jsonl", messages)
    seen, found = hits_of(path, 1.0, 12)  # two kicks in each update
    assert sum(len(h) for h in seen) == found == 20
    assert max(map(len, seen)) == 2  # a frame that saw two kicks has both
    assert all(len(h) <= 2 for h in seen)


def test_a_hit_is_the_strength_onset_jumps_to_and_the_next_update_has_none():
    messages, start = synth(kick, 3)
    with Set(0) as s:
        for n, m in enumerate(messages):
            before = s._tracks[0]._hits if 0 in s._tracks else 0
            run(s, [m])
            track = s.tracks[0]
            if track._hits > before:
                assert track.hits == (track.onset,) and 0.8 < track.hits[0] <= 1.0, n
            else:
                assert track.hits == (), n
        run(s, [meter(0, 0.0)])
        assert s.tracks[0].hits == ()


def test_a_softer_hit_has_a_smaller_strength():
    def strengths(gain):
        messages, _ = synth(kick, 2, gain=gain)
        with Set(0) as s:
            return [x for m in messages for x in (run(s, [m]), s.tracks[0].hits)[1]]

    loud, soft = strengths(1.0), strengths(0.1)
    assert len(loud) == len(soft) == 4
    assert all(a > b for a, b in zip(loud, soft, strict=True))


def test_a_steady_tone_and_silence_give_no_hits():
    for shape in (tone, silence):
        messages, _ = synth(shape, 5, lead=0)
        with Set(0) as s:
            for m in messages:
                run(s, [m])
                assert s.tracks[0].hits == ()
            assert s.tracks[0]._hits == 0


def test_hits_is_a_new_tuple_each_update_and_a_stream_that_stops_gives_none():
    messages, start = synth(kick, 2)
    found = hits(messages)[0]
    with Set(0) as s:
        run(s, messages[:found])
        run(s, [messages[found]])
        track = s.tracks[0]
        first = track.hits
        assert len(first) == 1 and isinstance(first, tuple)
        for _ in range(130):  # Live stops: the track leaves
            s.update(DT)
            assert track.hits == ()
        assert not track.present
        run(s, [meter(0, 0.0)])
        assert track.present and track.hits == ()  # and comes back with none carried over


def test_a_note_track_has_a_hit_for_each_note_with_its_velocity(lset):
    run(lset, [meter(0, 0.0)])
    track = lset.tracks[0]
    assert track.hits == ()
    run(lset, [OscMessage("/kiln/note", 0, 60, 127), OscMessage("/kiln/note", 0, 67, 64)], 2)
    assert track.hits == (1.0, 64 / 127) == tuple(n.velocity for n in track.notes)
    run(lset, [OscMessage("/kiln/note", 0, 62, 30), meter(0, 0.0)], 2)
    assert track.hits == (30 / 127,) and len(track.hits) == len(track.notes)
    run(lset, [meter(0, 0.0)])
    assert track.hits == () and track.notes == ()


def test_the_band_hit_before_a_tracks_first_note_in_the_same_update_is_not_a_hit():
    messages, _ = synth(kick, 2)
    found = hits(messages)[0]
    with Set(0) as s:
        run(s, messages[:found])
        s._apply(messages[found])
        s._apply(OscMessage("/kiln/note", 0, 36, 100))
        s.update(DT)
        track = s.tracks[0]
        assert track._hits == 1  # the bands found it, as the counter shows
        assert track.hits == (100 / 127,) and len(track.hits) == len(track.notes)


def test_cutting_a_stream_into_other_frames_gives_the_same_hits_in_total():
    stream = mixed_stream()
    n = len(stream)

    def total(cuts):
        with Set(0) as s:
            counted = 0
            for frame in frames_of(stream, cuts):
                for m in frame:
                    s._apply(m)
                s.update(DT)
                counted += sum(len(t.hits) for t in s.tracks)
            return counted, sum(t._hits for t in s.tracks)

    reference = total([round(n * i / 300) for i in range(1, 300)])
    assert reference[0] == reference[1] > 0
    for seed in (1, 2, 3):
        assert total(sorted(random.Random(seed).sample(range(1, n - 1), 299))) == reference
    assert total([n // 2]) == reference  # two frames, not 300


def test_a_replay_gives_the_hits_of_the_live_run_update_for_update(tmp_path):
    kicks, _ = synth(kick, 4, track=0, seed=1)
    hat, _ = synth(hats, 4, track=1, seed=2)
    stream = []
    for n, (k, h) in enumerate(zip(kicks, hat, strict=True)):
        stream += [k, h]
        if n % 31 == 5:
            stream.append(OscMessage("/kiln/note", 2, 40 + n % 7, 20 + n % 100))
    # What the network delivers: 32-bit floats. A frame's messages are stamped with its end.
    stream = [
        OscMessage(
            m.address, *(float(np.float32(a)) if isinstance(a, float) else a for a in m.args)
        )
        for m in stream
    ]
    live_hits, lines = [], []
    with Set(0) as s:
        for i in range(0, len(stream), 7):  # 7 messages an update
            for m in stream[i : i + 7]:
                s._apply(m)
            s.update(DT)
            live_hits.append([t.hits for t in s.tracks])
            lines += [[round(s._time, 4), m.address, list(m.args)] for m in stream[i : i + 7]]
    assert any(h for frame in live_hits for h in frame[:2]) and any(
        len(f) > 2 and f[2] for f in live_hits
    )
    with Set.replay(write_file(tmp_path / "run.jsonl", lines)) as r:
        replayed = []
        for _ in live_hits:
            r.update(DT)
            replayed.append([t.hits for t in r.tracks])
    assert replayed == live_hits


def test_bad_notes_and_scenes_are_ignored_and_counted(lset):
    bad = [
        OscMessage("/kiln/note", 0, 60),
        OscMessage("/kiln/note", 0, 60, 100, 1),
        OscMessage("/kiln/note", 0, 60.0, 100),
        OscMessage("/kiln/note", 0, 60, 100.0),
        OscMessage("/kiln/note", 0, "60", 100),
        OscMessage("/kiln/note", 0, True, 100),
        OscMessage("/kiln/note", 0, -1, 100),
        OscMessage("/kiln/note", 0, 128, 100),
        OscMessage("/kiln/note", 0, 60, 128),
        OscMessage("/kiln/note", 0, 60, 0),  # a note-off
        OscMessage("/kiln/note", 0, 60, -5),
        OscMessage("/kiln/note", -1, 60, 100),
        OscMessage("/kiln/note", live.MAX_TRACK + 1, 60, 100),
        OscMessage("/kiln/note", 0.0, 60, 100),
        OscMessage("/kiln/note", 0, 60, float("nan")),
        OscMessage("/kiln/scene", 1),
        OscMessage("/kiln/scene", 1, "a", "b"),
        OscMessage("/kiln/scene", "1", "a"),
        OscMessage("/kiln/scene", 1.0, "a"),
        OscMessage("/kiln/scene", True, "a"),
        OscMessage("/kiln/scene", -1, "a"),
        OscMessage("/kiln/scene", 2**31, "a"),
        OscMessage("/kiln/scene", 1, 7),
        OscMessage("/kiln/scene", 1, b"x"),
    ]
    for m in bad:
        lset._apply(m)
    lset.update(DT)
    assert lset.ignored == len(bad) and lset.tracks == []
    assert (lset.scene, lset.scene_name, lset.scene_changed) == (None, "", False)


def test_a_scene_message_changes_the_scene_in_its_update_and_the_signal_lasts_one_update(lset):
    assert (lset.scene, lset.scene_name, lset.scene_changed) == (None, "", False)
    lset._apply(OscMessage("/kiln/scene", 3, "Breakdown"))
    assert not lset.scene_changed  # nothing happens until the frame takes it
    lset.update(DT)
    assert (lset.scene, lset.scene_name, lset.scene_changed) == (3, "Breakdown", True)
    lset.update(DT)
    assert (lset.scene, lset.scene_name, lset.scene_changed) == (3, "Breakdown", False)
    lset._apply(OscMessage("/kiln/scene", 3, "Breakdown"))  # a relaunch is a change
    lset._apply(OscMessage("/kiln/scene", 4, "x" * 200))  # two in a frame: the last stands
    lset.update(DT)
    assert (lset.scene, len(lset.scene_name), lset.scene_changed) == (4, 64, True)


def test_meta_stays_ignored_and_counted(lset):
    lset._apply(OscMessage("/kiln/meta", "text", "sha256:0", "a.als"))
    lset.update(DT)
    assert lset.ignored == 1 and lset.tracks == []


def test_a_real_song_excerpt_replays_with_all_its_notes_and_scenes_in_order():
    """``data/song_excerpt.jsonl`` is the first 31 s of a recording of a real song's stream.

    It is the ``/kiln/meta`` line, the 18 ``/kiln/track`` lines and every line from time 0 up to
    the third ``/kiln/scene``: 388 notes and two scenes, the first named with non-ASCII ``·``.
    """
    lines = file_lines(SONG_FILE)
    scenes = [(a[0], a[1]) for _, address, a in lines if address == "/kiln/scene"]
    total = sum(address == "/kiln/note" for _, address, _ in lines)
    assert (total, len(scenes)) == (388, 2)
    assert scenes[0] == (1, "Intro · dusk, pumpjacks · 8 bars")
    notes = 0
    changes = []
    with Set.replay(SONG_FILE) as r:
        for _ in range(round(32 * 60)):  # the excerpt is 31 s
            r.update(DT)
            notes += sum(len(t.notes) for t in r.tracks)
            if r.scene_changed:
                changes.append((r.scene, r.scene_name))
        assert r.ignored == 1  # /kiln/meta
        assert any(t.pitch is not None for t in r.tracks)
    assert notes == total
    assert changes == [(i, name[:64]) for i, name in scenes]


# --- a scene on its way


def queued_state(lset):
    return (lset.queued, lset.queued_in, lset.queued_changed)


def queue(lset, index, beats, dt=0.25):
    """One ``/kiln/queued`` taken by an update of ``dt``."""
    lset._apply(OscMessage("/kiln/queued", index, beats))
    lset.update(dt)


def test_before_any_queued_message_nothing_is_queued(lset):
    assert queued_state(lset) == (None, 0.0, False)
    lset.update(DT)
    assert queued_state(lset) == (None, 0.0, False)


def test_a_queued_message_sets_the_scene_and_its_time_and_the_signal_lasts_one_update(lset):
    lset._apply(OscMessage("/kiln/beat", 0.0, 90.0, 1))
    lset._apply(OscMessage("/kiln/queued", 5, 3.0))
    assert not lset.queued_changed  # nothing happens until the frame takes it
    lset.update(0.25)
    assert queued_state(lset) == (5, 3.0 * 60 / 90.0, True)  # the full time, not less one frame
    lset.update(0.25)
    assert queued_state(lset) == (5, 1.75, False)
    lset._apply(OscMessage("/kiln/beat", 0.0, 240.0, 1))  # a tempo change after is ignored
    lset.update(0.25)
    assert queued_state(lset) == (5, 1.5, False)


def test_an_int_beats_is_accepted_and_zero_beats_is_due_at_once(lset):
    queue(lset, 2, 4)  # 4 quarter notes at 120
    assert queued_state(lset) == (2, 2.0, True)
    queue(lset, 3, 0)
    assert queued_state(lset) == (3, 0.0, True)


def test_queued_in_counts_down_with_dt_and_stops_at_zero(lset):
    queue(lset, 1, 2.0)  # 1 s at 120
    seen = []
    for _ in range(6):
        lset.update(0.25)
        seen.append(lset.queued_in)
    assert seen == [0.75, 0.5, 0.25, 0.0, 0.0, 0.0]
    assert lset.queued == 1  # still on its way for QUEUED_LOST


def test_repeats_from_other_devices_do_not_restart_the_countdown(lset):
    lset._apply(OscMessage("/kiln/queued", 4, 2.0))
    lset.update(0.0)
    assert queued_state(lset) == (4, 1.0, True)
    lset.update(0.5)
    for i in range(5):  # five devices, 20 ms, the beats a little different
        lset._apply(OscMessage("/kiln/queued", 4, 1.0 - 0.004 * i))
        lset.update(0.004)
    assert lset.queued_changed is False
    assert lset.queued_in == pytest.approx(0.5 - 5 * 0.004)  # only dt took from the first time


def test_a_repeat_does_not_signal_a_change_even_in_the_update_of_the_first(lset):
    lset._apply(OscMessage("/kiln/queued", 4, 2.0))
    lset._apply(OscMessage("/kiln/queued", 4, 1.99))
    lset.update(DT)
    assert queued_state(lset) == (4, 1.0, True)


def test_a_different_index_replaces_it_with_its_own_countdown(lset):
    queue(lset, 4, 4.0)
    lset.update(0.5)
    assert queued_state(lset) == (4, 1.5, False)
    queue(lset, 6, 1.0)
    assert queued_state(lset) == (6, 0.5, True)
    lset.update(0.25)
    assert queued_state(lset) == (6, 0.25, False)


def test_a_scene_message_clears_it_in_its_update(lset):
    queue(lset, 4, 4.0)
    lset._apply(OscMessage("/kiln/scene", 4, "Drop"))
    lset.update(0.25)
    assert queued_state(lset) == (None, 0.0, False)
    assert (lset.scene, lset.scene_changed) == (4, True)
    queue(lset, 5, 4.0)
    lset._apply(OscMessage("/kiln/scene", 9, "Other"))  # another scene was launched: also clears
    lset.update(0.25)
    assert queued_state(lset) == (None, 0.0, False)


def test_a_queued_after_a_scene_in_one_update_stays_and_before_it_goes(lset):
    lset._apply(OscMessage("/kiln/scene", 1, "a"))
    lset._apply(OscMessage("/kiln/queued", 2, 1.0))
    lset.update(DT)
    assert queued_state(lset) == (2, 0.5, True)
    lset._apply(OscMessage("/kiln/queued", 3, 1.0))
    lset._apply(OscMessage("/kiln/scene", 3, "b"))
    lset.update(DT)
    assert queued_state(lset) == (None, 0.0, False)  # a signal never comes with queued None


def test_with_no_scene_message_it_clears_two_seconds_after_the_countdown_reached_zero(lset):
    queue(lset, 4, 2.0)  # due in 1 s
    for _ in range(4):
        lset.update(0.25)
    assert lset.queued_in == 0.0 and lset.queued == 4
    for _ in range(7):  # 1.75 s past its time
        lset.update(0.25)
        assert lset.queued == 4
    lset.update(0.25)  # 2 s
    assert queued_state(lset) == (None, 0.0, False)
    queue(lset, 4, 2.0)  # the same index can be queued again, and it is new
    assert queued_state(lset) == (4, 1.0, True)


def test_a_queued_message_for_the_same_index_in_the_lost_window_does_not_extend_it(lset):
    queue(lset, 4, 0)
    lset.update(1.5)
    lset._apply(OscMessage("/kiln/queued", 4, 0.0))
    lset.update(0.5)
    assert lset.queued is None


def test_bad_queued_messages_are_ignored_and_counted(lset):
    bad = [
        OscMessage("/kiln/queued", 1),
        OscMessage("/kiln/queued", 1, 1.0, 2.0),
        OscMessage("/kiln/queued", "1", 1.0),
        OscMessage("/kiln/queued", 1.0, 1.0),
        OscMessage("/kiln/queued", True, 1.0),
        OscMessage("/kiln/queued", -1, 1.0),
        OscMessage("/kiln/queued", 2**31, 1.0),
        OscMessage("/kiln/queued", 1, "1"),
        OscMessage("/kiln/queued", 1, b"x"),
        OscMessage("/kiln/queued", 1, True),
        OscMessage("/kiln/queued", 1, -0.5),
        OscMessage("/kiln/queued", 1, float("nan")),
        OscMessage("/kiln/queued", 1, float("inf")),
        OscMessage("/kiln/queued", 1, 1e308),  # too many seconds to hold
        OscMessage("/kiln/queued", 1, 10**400),  # too large for a float
    ]
    for m in bad:
        lset._apply(m)
    lset.update(DT)
    assert lset.ignored == len(bad) and lset.tracks == []
    assert queued_state(lset) == (None, 0.0, False)


def test_a_bad_queued_message_leaves_a_queued_scene_as_it_was(lset):
    queue(lset, 4, 4.0)
    lset._apply(OscMessage("/kiln/queued", 5, -1.0))
    lset.update(0.25)
    assert queued_state(lset) == (4, 1.75, False) and lset.ignored == 1


def test_a_recorded_queued_scene_replays_the_same_update_for_update(tmp_path):
    path = tmp_path / "queued.jsonl"
    script = {
        0: [OscMessage("/kiln/beat", 0.0, 100.0, 1), OscMessage("/kiln/queued", 3, 2.0)],
        1: [OscMessage("/kiln/queued", 3, 1.97), OscMessage("/kiln/queued", 3, 1.9)],
        20: [OscMessage("/kiln/queued", 7, 1.5)],
        30: [OscMessage("/kiln/queued", 7, 1.4), OscMessage("/kiln/queued", "x", 1)],
        45: [OscMessage("/kiln/scene", 7, "Drop")],
        50: [OscMessage("/kiln/queued", 2, 0.5)],  # lost: nothing follows
    }
    live_run = []
    sent = 0
    with Set(0) as s, OscSender("127.0.0.1", s.port) as out:
        s.record(path)
        for frame in range(50 + 200):
            for m in script.get(frame, ()):
                out.send_message(m.address, *m.args)
                sent += 1
            wait_until(lambda total=sent: s._osc.received == total)
            kiln.testing.drain_calls()
            s.update(DT)
            live_run.append(queued_state(s))
    assert (3, pytest.approx(2.0 * 60 / 100.0), True) == live_run[0]
    assert any(r[2] for r in live_run[20:21]) and live_run[45][0] is None
    assert live_run[-1] == (None, 0.0, False) and any(r[0] == 2 for r in live_run)
    with Set.replay(path) as r:
        replayed = []
        for _ in range(len(live_run)):
            r.update(DT)
            replayed.append(queued_state(r))
    assert replayed == live_run
    assert r.ignored == 1


# --- cost


def test_sixteen_tracks_cost_a_frame_little():
    rng = np.random.default_rng(0)
    frames = [
        [
            meter(i, np.clip(0.3 * abs(math.sin(f / 7 + i)) + rng.uniform(0, 0.1, N), 0, 1))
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
    assert per_frame < 0.005, f"{per_frame * 1000:.2f} ms a frame for 16 tracks of {N} bands"
