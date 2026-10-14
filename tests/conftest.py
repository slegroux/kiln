"""Shared test setup."""

import gc
import importlib.util
import os
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path

import pytest

# Every call into Kiln is checked against its annotations (beartype.claw, which
# kiln/__init__.py turns on), so an annotation that lies fails a test. Set before
# anything imports kiln. KILN_TYPECHECK=0 runs the tests unchecked.
os.environ.setdefault("KILN_TYPECHECK", "1")
TYPECHECKED = os.environ["KILN_TYPECHECK"].strip().lower() in ("1", "true", "yes", "on")

# Test windows (hidden or visible) never take focus from the terminal or editor.
os.environ.setdefault("KILN_BACKGROUND", "1")

# Instruments never open the audio device in tests: they render offline
# (kiln.sound.offline.render). Device tests open it explicitly with SoundStream.open.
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


@pytest.fixture
def keeps_the_sample_clock():
    """For a test that renders sound: leaves the sample clock and the note count as it found them.

    The kernel seeds each note's noise from them, and some tests (a pluck's decay time, a
    noisy filter's peak) pass or fail by a hair on the seed. A new test that renders would
    shift every seed after it; this puts them back, once its own voices have died away.
    """
    from kiln.sound import _shared
    from kiln.sound.offline import render

    block = _shared.block
    saved = {i: block[i] for i in (_shared.H_FRAMES, _shared.H_NOTES_ON, _shared.H_RING_POS)}
    yield
    voices = block[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(-1, _shared.VOICE_W)
    gc.collect()
    for _ in range(20):  # 2 s of release tails at most
        render(0.1)
        if not voices[:, _shared.V_ACTIVE].any():
            break
    for i, value in saved.items():
        block[i] = value


PINNED_FPS = 60.0
EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


try:
    from beartype.roar import BeartypeCallHintParamViolation

    _TYPE_VIOLATION: tuple = (BeartypeCallHintParamViolation,)
except ImportError:  # KILN_TYPECHECK=0 runs without beartype installed
    _TYPE_VIOLATION = ()


@contextmanager
def raises_bad_type(error, match=None, param=None):
    """``pytest.raises`` for a call whose argument may be of the wrong type.

    Kiln's own check raises ``error`` (matching ``match``); with KILN_TYPECHECK=1, beartype
    rejects an argument of the wrong type first, with its own violation, which passes too,
    but only for the parameter ``param`` when it is given (so a violation from another
    argument, or from a call inside the block, still fails). The unchecked run
    (KILN_TYPECHECK=0, in CI) keeps Kiln's own messages tested.
    """
    errors = error if isinstance(error, tuple) else (error,)
    with pytest.raises((*errors, *_TYPE_VIOLATION)) as info:
        yield info
    if isinstance(info.value, _TYPE_VIOLATION):
        if param is not None:
            assert f"parameter {param}=" in str(info.value), str(info.value)
    elif match is not None:
        info.match(match)


def load_example(filename: str):
    """Imports an example file without running it; its helpers (``_common``) sit next to it."""
    if str(EXAMPLES) not in sys.path:
        sys.path.insert(0, str(EXAMPLES))
    spec = importlib.util.spec_from_file_location("example_" + filename[:2], EXAMPLES / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pytest_collection_modifyitems(config, items):
    """Leaves out the ``sim`` tests unless the ``-m`` expression names them (``-m sim``).

    A hook rather than ``-m "not sim"`` in addopts, because a ``-m`` on the command line
    (CI's ``-m "not gpu"``) replaces the one in addopts instead of adding to it.
    """
    if "sim" in config.getoption("markexpr", ""):
        return
    sims = [item for item in items if item.get_closest_marker("sim")]
    if sims:
        config.hook.pytest_deselected(items=sims)
        items[:] = [item for item in items if not item.get_closest_marker("sim")]


@pytest.fixture
def pinned_clock():
    """Runs Kiln's frame clock off the frame number, through ``kiln.testing.pinned_clock``.

    Frame n starts at ``n / 60`` s and every frame lasts exactly 1/60 s, whatever
    the machine's load: ``last_frame_time``, ``frame_start``, ``clock.time``
    and ``kiln_time`` are all frame-exact, and frames are not paced. Use it for any
    test that depends on time (fades, double-clicks). Yields the frame rate.
    """
    from kiln.testing import pinned_clock as pin

    with pin(PINNED_FPS):
        yield PINNED_FPS
