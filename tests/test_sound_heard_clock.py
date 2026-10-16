"""``kiln.master.time``: the heard clock the visuals follow, and ``display_latency``."""

import math

import pytest

import kiln
from kiln import _state
from kiln.sound import _shared, effects
from kiln.sound._events import sample_time
from kiln.sound.offline import render
from kiln.sound.sequencer import Sequencer

block = _shared.block
SR = 48000


@pytest.fixture(autouse=True)
def _fresh_master():
    kiln.master.display_latency = 0.0
    yield
    kiln.master.display_latency = 0.0
    kiln.master.limiter.lookahead = _shared.LIMITER_LOOKAHEAD_S


def test_offline_it_is_the_sample_clock_less_the_limiter_lookahead():
    render(0.5)
    expected = (sample_time(block) - _shared.limiter_latency()) / block[_shared.H_SR]
    assert kiln.master.time == pytest.approx(expected, abs=1e-12)
    assert _shared.limiter_latency() == round(_shared.LIMITER_LOOKAHEAD_S * SR)
    before = kiln.master.time
    render(0.25)
    assert kiln.master.time - before == pytest.approx(0.25, abs=1e-9)


def test_a_longer_lookahead_makes_the_sound_heard_later():
    render(0.5)
    before = kiln.master.time
    kiln.master.limiter.lookahead = 0.005
    assert before - kiln.master.time == pytest.approx(0.003, abs=1e-9)


def test_it_never_reads_below_zero():
    kiln.master.display_latency = -1.0
    render(0.01)
    assert kiln.master.time >= 0.0


def test_display_latency_moves_the_clock_and_is_clamped():
    render(0.5)
    base = kiln.master.time
    assert kiln.master.display_latency == 0.0
    kiln.master.display_latency = 0.03
    assert kiln.master.time == pytest.approx(base + 0.03, abs=1e-12)
    kiln.master.display_latency = 5
    assert kiln.master.display_latency == 1.0
    kiln.master.display_latency = -5
    assert kiln.master.display_latency == -1.0
    with pytest.raises(ValueError, match="NaN"):
        kiln.master.display_latency = math.nan


def test_the_end_of_a_run_puts_display_latency_back():
    kiln.master.display_latency = 0.2
    _state.reset()  # what closing a sketch's window does
    assert kiln.master.display_latency == 0.0


def test_the_beat_counts_on_master_time():
    seq = Sequencer(bpm=120, steps_per_beat=4)
    seq.pattern(kiln.HiHat(), "x")
    started = sample_time(block) / SR  # offline, step 0 starts on this very sample
    seq.start()
    render(1.0)
    beat = seq.beat
    assert beat == pytest.approx((kiln.master.time - started) * 120 / 60, abs=1e-6)
    kiln.master.display_latency = 0.25  # a quarter second is half a beat at 120 bpm
    assert seq.beat == pytest.approx(beat + 0.5, abs=1e-6)
    seq.stop()


def test_reading_it_has_the_frame_loop_read_the_heard_clock_once_a_frame(monkeypatch):
    monkeypatch.setattr(_state, "frame_hooks", [])
    monkeypatch.setattr(effects, "_live", lambda: True)
    _ = kiln.master.time
    assert effects._frame_clock in _state.frame_hooks
    _ = kiln.master.time
    assert _state.frame_hooks.count(effects._frame_clock) == 1


def test_a_run_that_never_reads_the_time_hooks_nothing_and_the_next_run_starts_fresh(monkeypatch):
    monkeypatch.setattr(_state, "frame_hooks", [])
    monkeypatch.setattr(effects, "_live", lambda: True)
    monkeypatch.setitem(effects._clock, "heard", None)
    _state.reset()  # a run that never reads master.time
    assert effects._frame_clock not in _state.frame_hooks
    _ = kiln.master.time  # the next run reads it
    effects._clock["heard"] = 12345.0  # and the frame hook has read the heard clock
    assert effects._frame_clock in _state.frame_hooks
    _state.reset()
    assert effects._frame_clock not in _state.frame_hooks
    assert effects._clock["heard"] is None
    _state.reset()  # and a reset with nothing hooked is fine
    assert _state.frame_hooks == []


def test_stopping_the_last_sequencer_mid_frame_leaves_the_frames_reading(monkeypatch):
    monkeypatch.setattr(_state, "frame_hooks", [])
    monkeypatch.setattr(effects, "_live", lambda: True)
    monkeypatch.setitem(effects._clock, "heard", None)
    render(0.5)
    seq = Sequencer(bpm=120)
    seq.pattern(kiln.HiHat(), "x")
    seq.start()
    try:
        effects._clock["heard"] = 3000.0  # the frame hook's reading for this frame
        first = kiln.master.time
        assert first == pytest.approx(3000.0 / SR, abs=1e-12)
        seq.stop()
        assert kiln.master.time == first  # the frame's later reads agree
    finally:
        _state.reset()
