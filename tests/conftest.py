"""Shared test setup."""

import gc
import os
import sys
import warnings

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
    voices = shared.block[shared.VOICE_OFF : shared.PARAM_OFF].reshape(-1, shared.VOICE_W)
    if not voices[:, shared.V_ACTIVE].any():
        return
    engine = sys.modules.get("kiln.sound._engine")
    if engine is not None and engine.is_running():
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
