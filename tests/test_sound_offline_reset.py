"""``offline._reset``: a render after it is byte-identical to the same render in a fresh process.

Each pair plays a cell A that leaves the engine busy (an effect's tail, a held chord, a
running sequencer), then a cell B. B's raw float32 audio after A and ``_reset()`` must
equal B after ``_reset()`` alone, which in turn equals B in a new interpreter. Run with
``-s`` to see the md5s.
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import kiln
from kiln.sound import _shared, offline
from kiln.sound.offline import _reset, render


def md5(audio: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(audio, dtype=np.float32).tobytes()).hexdigest()


# --- cells: A leaves something behind, B is measured ---------------------------------------


def synth_with_delay():
    """A: a note through a long delay, cut off while the echoes still ring."""
    synth = kiln.Synth()
    synth.fx = [kiln.Delay(time=0.3, feedback=0.6, mix=0.4)]
    synth.note_on(330)
    render(0.4)
    synth.note_off()
    render(0.1)
    return synth


def held_chord():
    """A: a chord still held through a reverb, with the master pushed and put back."""
    synth = kiln.Synth()
    synth.fx = [kiln.Reverb(size=0.8, decay=3.0, mix=0.4)]
    kiln.master.gain = 12
    try:
        for freq in (220, 277.2, 329.6):
            synth.note_on(freq)
        render(0.5)
    finally:
        kiln.master.gain = 0  # the glided pre-gain is still on its way back down
    return synth


def running_sequencer():
    """A: a sequencer left playing, with notes in its look-ahead."""
    synth = kiln.Synth()
    seq = kiln.Sequencer(bpm=130)
    seq.pattern(synth, "x.x.x..x", note="E4")
    seq.start()
    render(0.6)
    return synth, seq


def synth_note() -> np.ndarray:
    """B: one synth note."""
    synth = kiln.Synth()
    synth.note_on(220)
    audio = render(0.3)
    synth.note_off()
    return np.concatenate([audio, render(0.2)])


def drums_with_reverb() -> np.ndarray:
    """B: drum hits, the kick through a reverb."""
    kick, hat = kiln.Kick(), kiln.HiHat()
    kick.fx = [kiln.Reverb(size=0.5, decay=1.4, mix=0.3)]
    parts = []
    for _ in range(2):
        kick.hit()
        hat.hit(0.7)
        parts.append(render(0.2))
    return np.concatenate(parts)


def sequencer_pattern() -> np.ndarray:
    """B: a drum and synth pattern from a new sequencer, stopped and let ring."""
    kick, synth = kiln.Kick(), kiln.Synth()
    seq = kiln.Sequencer(bpm=122)
    seq.pattern(kick, "x...x...")
    seq.pattern(synth, "..x...x.", note="A2")
    seq.start()
    audio = render(0.8)
    seq.stop()
    return np.concatenate([audio, render(0.2)])


PAIRS = [
    pytest.param(synth_with_delay, synth_note, id="synth-after-delay"),
    pytest.param(held_chord, drums_with_reverb, id="drums-after-held-chord"),
    pytest.param(running_sequencer, sequencer_pattern, id="sequencer-after-sequencer"),
]


@pytest.mark.parametrize(("cell_a", "cell_b"), PAIRS)
def test_render_after_reset_is_byte_identical(cell_a, cell_b):
    _reset()
    alone = md5(cell_b())
    _reset()
    _kept = cell_a()  # A's objects stay alive through B, as a notebook's globals do
    after = md5(cell_b())  # no reset: what A leaves behind is heard
    _reset()
    reset = md5(cell_b())
    print(f"\n{cell_b.__name__}: alone {alone}, after A {after}, after A + reset {reset}")
    assert after != alone, "A left nothing behind: the pair tests nothing"
    assert reset == alone


def test_reset_matches_a_fresh_process():
    """``_reset()`` as a baseline is the same as a new interpreter's first render."""
    tests = Path(__file__).resolve().parent
    code = (
        f"import sys; sys.path.insert(0, {str(tests)!r}); "
        "import test_sound_offline_reset as t; print(t.md5(t.synth_note()))"
    )
    env = dict(os.environ, KILN_AUDIO="offline")
    fresh = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True, env=env
    ).stdout.split()[-1]
    _kept = synth_with_delay()
    _reset()
    reset = md5(synth_note())
    print(f"\nsynth_note: fresh process {fresh}, after A + reset {reset}")
    assert reset == fresh


def test_the_public_reset_makes_a_render_repeat_whatever_played_before():
    synth = kiln.Synth()
    synth.fx = [kiln.Delay()]
    synth.volume = 0.3
    seq = kiln.Sequencer(bpm=120)
    seq.pattern(synth, "x")

    def take():
        kiln.sound.offline.reset()
        assert not seq.playing and kiln.master.time <= 0.0
        synth.note_on(220)
        return render(0.2)

    first = take()
    seq.start()
    render(0.3)  # notes and echoes that must not reach the next take
    assert np.abs(first).max() > 0.01
    assert np.array_equal(take(), first)
    assert synth.volume == pytest.approx(0.3)  # settings stay


def test_reset_refuses_while_the_engine_runs(monkeypatch):
    monkeypatch.setattr(_shared, "engine_running", lambda: True)
    before = _shared.block[_shared.H_FRAMES]
    with pytest.raises(RuntimeError, match="audio device is running"):
        offline.reset()
    assert _shared.block[_shared.H_FRAMES] == before


def test_reset_keeps_the_function_table_and_settings():
    block = _shared.block
    synth = kiln.Synth()
    synth.fx = [kiln.Delay(), kiln.Reverb()]  # installs their addresses in the function table
    ceiling, gain = kiln.master.limiter.ceiling, kiln.master.gain
    kiln.master.limiter.ceiling = -3.0
    kiln.master.gain = 6
    try:
        synth.note_on(220)
        render(0.2)
        kept = {
            "header settings": [
                _shared.H_SR,
                _shared.H_BUFFER,
                _shared.H_OUT_CH,
                _shared.H_IN_CH,
                _shared.H_OUT_GAIN,
                _shared.H_LAYOUT,
            ],
            "limiter settings": range(_shared.LIM_OFF, _shared.LIM_OFF + _shared.LIM_C),
            "function table": range(_shared.FN_OFF, _shared.FX_MEM_OFF),
            "instrument params": range(_shared.PARAM_OFF, _shared.EVENT_OFF),
            "effect params": range(_shared.FXP_OFF, _shared.FXS_OFF),
            "effect chains": range(_shared.CHAIN_OFF, _shared.CHAIN_COPY_OFF),
        }
        before = {name: block[list(slots)].copy() for name, slots in kept.items()}
        assert before["function table"].any()
        assert before["instrument params"].any()
        assert before["effect chains"].any()
        free = list(_shared._free_slots), list(_shared._free_effects)
        _reset()
        assert (list(_shared._free_slots), list(_shared._free_effects)) == free
        for name, slots in kept.items():
            np.testing.assert_array_equal(block[list(slots)], before[name], err_msg=name)
        assert block[_shared.H_FRAMES] == 0.0
        assert not block[_shared.VOICE_OFF : _shared.PARAM_OFF].any()
        assert block[_shared.H_CTRL_LOGN] == 0.0
        assert not block[_shared.CTRL_LOG_OFF : _shared.SCHED_OFF].any()
        synth.note_on(330)  # the instrument plays on after the reset
        assert np.abs(render(0.2)).max() > 0.01
    finally:
        kiln.master.limiter.ceiling, kiln.master.gain = ceiling, gain
        synth.note_off()


_ZEROED = [  # the block ranges _reset puts back to silence
    (_shared.VOICE_OFF, _shared.PARAM_OFF),
    (_shared.EVENT_OFF, _shared.SCRATCH_OFF),
    (_shared.FXS_OFF, _shared.CHAIN_OFF),
    (_shared.FX_MEM_OFF, _shared.BLOCK_LEN),
    (_shared.LIM_MEM_OFF, _shared.FN_OFF),
]


def test_reset_ends_the_fade_of_an_effect_leaving_its_list():
    synth = kiln.Synth()
    delay = kiln.Delay()
    synth.fx = [delay]
    synth.fx = []  # the delay fades out of the list
    assert delay._fading_since is not None
    _reset()
    # Its tail is silenced: it is out of the list, not fading on the clock before the reset.
    assert delay._fading_since is None and delay._owner is None
    del synth


def test_reset_without_collect_zeroes_the_same_things():
    """``collect=False`` skips only ``gc.collect()``; the block ends up the same."""
    kept = synth_with_delay()
    render(0.2)
    _reset(collect=True)
    with_gc = [_shared.block[a:b].copy() for a, b in _ZEROED]
    kept.note_on(220)
    render(0.2)
    _reset(collect=False)
    for (a, b), expected in zip(_ZEROED, with_gc, strict=True):
        assert np.array_equal(_shared.block[a:b], expected), (a, b)
    assert _shared.block[_shared.H_FRAMES] == _shared.block[_shared.H_NOTES_ON] == 0.0


def test_the_fixture_gate_sees_a_live_instrument():
    _reset()
    _synth = kiln.Synth()
    assert _shared.slot_in_use()
