"""Shared test setup."""

import gc
import os
import sys
import warnings
from types import SimpleNamespace

import pytest

# Test windows (hidden or visible) never take focus from the terminal or editor.
os.environ.setdefault("KILN_BACKGROUND", "1")

# Instruments never open the audio device in tests: they render offline
# (kiln.sound.offline.render). Device tests open it explicitly with SoundStream.setup.
os.environ.setdefault("KILN_AUDIO", "offline")


@pytest.fixture(autouse=True)
def _sound_falls_silent():
    """Each test starts from silence, whatever the one before it left playing.

    A dropped instrument's notes fade out over their release instead of stopping, and an
    App held in a reference cycle frees its instruments only when the garbage collector
    runs. So after a test that leaves voices sounding, collect, then render offline until
    every voice has finished (unless a device stream is the one rendering). A note still
    *held* then is a leaked instrument, and fails the test; tails longer than 2 s warn.
    """
    yield
    sequencer = sys.modules.get("kiln.sound.sequencer")
    if sequencer is not None:  # a test that failed mid-sequence leaves nothing ticking
        from kiln import _state

        sequencer._stop_all()
        if sequencer._tick_all in _state.frame_hooks:
            _state.frame_hooks.remove(sequencer._tick_all)
    shared = sys.modules.get("kiln.sound._shared")
    if shared is None:
        return
    engine = sys.modules.get("kiln.sound._engine")
    running = engine is not None and engine.is_running()
    if not running:
        # The analysis ring's counter and the sample clock count the same frames, and a
        # device test reads ring samples as clock samples. Some tests move the clock (or
        # the counter) alone; put them back together so the next test starts level.
        shared.block[shared.H_RING_POS] = shared.block[shared.H_FRAMES]
    voices = shared.block[shared.VOICE_OFF : shared.PARAM_OFF].reshape(-1, shared.VOICE_W)
    if not voices[:, shared.V_ACTIVE].any():
        return
    if running:
        return
    gc.collect()
    from kiln.sound.offline import render

    render(0.01)  # the kernel releases the dropped instruments' notes
    held = (voices[:, shared.V_ACTIVE] != 0.0) & (voices[:, shared.V_GATE] > 0.0)
    if held.any():
        pytest.fail(
            f"{int(held.sum())} note(s) still held after the test: an instrument outlived it"
        )
    for _ in range(20):  # 2 s of release tails at most
        if not voices[:, shared.V_ACTIVE].any():
            return
        render(0.1)
    if voices[:, shared.V_ACTIVE].any():
        warnings.warn("release tails still sounding 2 s after the test", stacklevel=1)


PINNED_FPS = 60.0


@pytest.fixture
def pinned_clock(monkeypatch):
    """Runs Kiln's frame clock off the frame number, as ``docs/_render.py::pinned_clock`` does.

    Frame n starts at ``n / 60`` s and every frame lasts exactly 1/60 s, whatever
    the machine's load: ``last_frame_time``, ``frame_start``, ``get_elapsed_time``
    and ``kiln_time`` are all frame-exact, and frames are not paced. Use it for any
    test that depends on time (fades, double-clicks). Yields the frame rate.
    """
    from kiln import _state, utils

    fps = PINNED_FPS

    def start_run():
        _state.start_time = _state.frame_start = 0.0
        _state.frame_num = 0
        _state.frame_rate = fps
        _state.last_frame_time = 0.0

    def restart_frame_clock():
        _state.frame_start = _state.frame_num / fps

    def finish_frame():
        _state.frame_num += 1
        _state.frame_start = _state.frame_num / fps
        _state.last_frame_time = 1.0 / fps
        _state.frame_rate = fps

    for name in ("start_time", "frame_start", "frame_num", "frame_rate", "last_frame_time"):
        monkeypatch.setattr(_state, name, getattr(_state, name))  # restored afterwards
    monkeypatch.setattr(_state, "start_run", start_run)
    monkeypatch.setattr(_state, "restart_frame_clock", restart_frame_clock)
    monkeypatch.setattr(_state, "finish_frame", finish_frame)
    monkeypatch.setattr(utils, "time", SimpleNamespace(perf_counter=lambda: _state.frame_num / fps))
    yield fps
