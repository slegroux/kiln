"""Notes through the event queue: never dropped, polyphony, stealing, legato (offline)."""

import sys

import numpy as np
import pytest

import kiln
from kiln.sound import _shared
from kiln.sound._events import sample_time
from kiln.sound._shared import (
    H_EV_READ,
    H_EV_WRITE,
    H_NOTES_ON,
    V_ACTIVE,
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


def test_polyphony_is_validated_and_settable():
    synth = kiln.Synth(polyphony=4)
    assert synth.polyphony == 4
    synth.polyphony = 1
    assert synth.polyphony == 1
    for bad in (0, 257, 2.5):
        with pytest.raises(ValueError, match="polyphony"):
            synth.polyphony = bad
    with pytest.raises(ValueError, match="velocity"):
        synth.note_on(220, velocity=float("nan"))


def test_a_reused_slot_never_plays_the_old_instrument():
    old = kiln.Synth()
    old.note_on(220.0)
    one_buffer()
    old_gen, slot = old._gen, old._slot
    old.note_on(330.0)  # queued, never rendered: stale once the slot changes hands
    del old
    new = kiln.Synth()
    while new._slot != slot:  # the free list is first in, first out: cycle to the same slot
        new = kiln.Synth()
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
    render(0.01)  # drains the dropped instrument's events
    assert block[H_EV_READ] == block[H_EV_WRITE]


def test_setup_under_offline_records_settings_without_a_device():
    stream = kiln.SoundStream()
    try:
        stream.setup(sample_rate=44100, buffer_size=128, output_channels=1)
        assert kiln.SoundStream().sample_rate == 44100  # one stream, whichever object asks
        assert stream.buffer_size == 128 and stream.output_channels == 1
        assert render(0.5).shape == (22050, 1)
        engine = sys.modules.get("kiln.sound._engine")
        assert engine is None or not engine.is_open()
        with pytest.raises(ValueError, match="buffer_size"):
            stream.setup(buffer_size=0)
    finally:
        stream.setup()
    assert render(0.01).shape == (480, 2)


def onsets_at(offsets: list[int], length: int = 1200) -> np.ndarray:
    """Renders ``length`` samples from silence with a note stamped at each offset."""
    synths = [kiln.Synth() for _ in offsets]
    start = sample_time(block)
    for synth, offset in zip(synths, offsets, strict=True):
        synth._note_on_at(start + offset, 220.0, 1.0)
    audio = render(length / SR)[:, 0]
    for synth in synths:
        synth.note_off()
    render(1.0)  # back to silence, and the synths' notes are released
    return audio


def test_timed_events_start_on_their_exact_sample():
    # One render of 1200 samples (five buffers): notes at samples 100, 357 and 1000.
    one = onsets_at([100])
    two = onsets_at([100, 357])
    three = onsets_at([100, 357, 1000])
    assert np.flatnonzero(one)[0] == 100
    assert np.flatnonzero(two != one)[0] == 357
    assert np.flatnonzero(three != two)[0] == 1000
    assert np.array_equal(three[:1000], two[:1000])


def test_a_timed_event_already_past_fires_at_the_next_buffer():
    synth = kiln.Synth()
    render(0.01)
    synth._note_on_at(1.0, 220.0, 1.0)  # long past
    audio = one_buffer()
    assert audio[0] != 0.0
    synth._note_off_at(sample_time(block) + 50, 220.0)
    one_buffer()
    assert held(synth) == []
