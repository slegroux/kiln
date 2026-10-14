"""The end of a run: hooks are isolated, held notes are released, sound settings reset."""

import warnings

import pytest

import kiln
from kiln import _state
from kiln.sound import _shared
from kiln.sound.offline import render
from kiln.testing import render_frames

block = _shared.block
voices = block[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(-1, _shared.VOICE_W)


@pytest.fixture(autouse=True)
def _clean_hooks():
    frame, reset = list(_state.frame_hooks), list(_state.reset_hooks)
    yield
    _state.frame_hooks[:] = frame
    _state.reset_hooks[:] = reset
    kiln.master.fx = []
    _state.reset()


def _held() -> int:
    return int(((voices[:, _shared.V_ACTIVE] != 0.0) & (voices[:, _shared.V_GATE] > 0.0)).sum())


def test_raising_reset_hook_does_not_stop_reset():
    def boom():
        raise ValueError("bad hook")

    _state.reset_hooks.insert(0, boom)
    _state.frame_num = 7
    _state.escape_quits = False
    with pytest.warns(RuntimeWarning, match="boom.*bad hook"):
        _state.reset()
    assert _state.frame_num == 0
    assert _state.escape_quits is True
    assert _state.window is None


def test_reset_hook_keyboard_interrupt_propagates():
    def stop():
        raise KeyboardInterrupt

    _state.reset_hooks.insert(0, stop)
    with pytest.raises(KeyboardInterrupt):
        _state.reset()


@pytest.mark.gpu  # opens a (hidden) window through render_frames
def test_raising_frame_hook_warns_once_and_the_loop_continues():
    calls = []

    def boom():
        calls.append(1)
        raise ValueError("bad frame")

    class Sketch(kiln.App):
        drawn = 0

        def setup(self):
            _state.frame_hooks.append(boom)

        def draw(self):
            Sketch.drawn += 1

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        render_frames(Sketch(), frames=5, size=(64, 64))
    mine = [w for w in caught if "frame hook" in str(w.message)]
    assert len(mine) == 1 and "bad frame" in str(mine[0].message)
    assert Sketch.drawn == 5
    assert len(calls) == 1
    assert boom not in _state.frame_hooks


@pytest.mark.gpu  # opens a (hidden) window through render_frames
def test_note_held_in_setup_is_silent_after_the_run():
    class Sketch(kiln.App):
        def setup(self):
            self.synth = kiln.Synth()
            self.synth.note_on(440.0)
            self.drum = kiln.Synth(polyphony=1)
            self.drum.note_on(220.0)

    app = Sketch()  # outlives the run, as in a REPL or notebook
    render_frames(app, frames=2, size=(64, 64))
    render(0.05)
    assert _held() == 0
    assert app.synth is not None


def test_release_all_is_safe_with_a_full_queue_and_no_stream():
    synth = kiln.Synth()
    synth._push_event = lambda *args: False  # the queue stays full; no stream drains it
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _state.reset()  # no warning: the instrument is skipped quietly


def test_master_settings_reset_with_the_run():
    kiln.master.gain = 6.0
    kiln.master.volume = 0.25
    kiln.master.limiter.ceiling = -6.0
    kiln.master.limiter.release = 0.5
    kiln.master.limiter.lookahead = 0.004
    kiln.master.fx = [kiln.Reverb(mix=0.2)]
    _state.reset()
    assert kiln.master.gain == 0.0
    assert kiln.master.volume == 1.0
    assert kiln.master.limiter.ceiling == _shared.LIMITER_CEILING_DB
    assert kiln.master.limiter.release == _shared.LIMITER_RELEASE_S
    assert kiln.master.limiter.lookahead == _shared.LIMITER_LOOKAHEAD_S
    assert kiln.master.fx == []


@pytest.mark.gpu  # opens a (hidden) window through render_frames
def test_settings_made_before_the_run_apply_to_it_and_end_with_it():
    kiln.master.gain = 3.0
    seen = {}

    class Sketch(kiln.App):
        def update(self):
            seen["gain"] = kiln.master.gain

    render_frames(Sketch(), frames=2, size=(64, 64))
    assert seen["gain"] == 3.0
    assert kiln.master.gain == 0.0


def test_a_raising_sequencer_is_stopped_and_the_others_keep_running():
    from kiln.sound import sequencer as seq_mod

    good, bad = kiln.Sequencer(bpm=120), kiln.Sequencer(bpm=120)
    for seq in (good, bad):
        seq.pattern(kiln.Synth(), "x...")
        seq.start()
    ticks = []
    real_tick = good._tick
    good._tick = lambda now: (ticks.append(now), real_tick(now))[1]

    def explode(now):
        raise ValueError("bad step")

    bad._tick = explode
    with pytest.warns(RuntimeWarning, match="bad step"):
        seq_mod._tick_all()
    assert not bad._running and good._running
    n = len(ticks)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        seq_mod._tick_all()  # no second warning
    assert len(ticks) == n + 1
    good.stop()


def test_release_all_never_blocks_on_a_full_queue(monkeypatch):
    import time

    from kiln.sound import _engine

    monkeypatch.setattr(_engine, "is_running", lambda: True)
    synths = [kiln.Synth() for _ in range(5)]
    for synth in synths:
        synth._push_event = lambda *args: False
    start = time.monotonic()
    _state.reset()
    assert time.monotonic() - start < 0.5


def test_reset_hooks_run_release_then_sequencers_then_master():
    from kiln.sound import effects, instrument, sequencer

    order = []

    def spy(hook, name):
        def run():
            order.append(name)
            hook()

        run._reset_order = getattr(hook, "_reset_order", 1)
        return run

    # Registered in the "wrong" order on purpose.
    _state.reset_hooks[:] = [
        spy(effects._clear_master, "master"),
        spy(sequencer._stop_all, "stop"),
        spy(instrument._release_all, "release"),
    ]
    _state.reset()
    assert order == ["release", "stop", "master"]
