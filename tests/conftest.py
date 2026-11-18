"""Shared test setup."""

import gc
import importlib.util
import os
import re
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

# The creep guard: fails the run for a non-slow test over 1.5 s that is not allowed
# (KILN_SLOW_REPORT=1).
pytest_plugins = ["_slow_report"]
pytest.register_assert_rewrite("_class_helpers")  # imported by the test files before pytest sees it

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

# No test lists or opens a real camera: kiln.Webcam sees none (kiln.video._camera_names).
# Always set, whatever the shell exports; tests marked ``camera`` unset it. The live tests'
# device is named by their own variable, KILN_CAMERA_DEVICE.
os.environ["KILN_CAMERA"] = "none"
LIVE_CAMERA = os.environ.get("KILN_CAMERA_DEVICE", "EMEET PIXY")


@pytest.fixture(autouse=True)
def _sound_starts_from_silence(request):
    """Each test that can render offline sound starts from the engine as just imported.

    The kernel seeds per-note randomness (start phases, noise) from the sample clock
    (``H_FRAMES``) and the note counter (``H_NOTES_ON``), which earlier tests leave at
    arbitrary values; effect tails and held voices carry over too. A test that measures a
    seeded quantity then passes or fails with the order it runs in. ``offline._reset()``
    puts voices, queues, effect memory, the clock, the counters and the analysis ring back
    to 0, so every run of a test is the same run. A live engine stream owns the block, so
    tests marked ``audio`` (or a stream already running) are left alone. A test that needs
    a non-zero clock sets it itself. It collects garbage only when an instrument or effect
    still holds a slot (a full collection costs ~30 ms and there is then nothing to free).
    """
    shared = sys.modules.get("kiln.sound._shared")  # not loaded: the block starts at 0
    engine = sys.modules.get("kiln.sound._engine")
    if (
        shared is None
        or request.node.get_closest_marker("audio")
        or (engine is not None and engine.is_running())
    ):
        return
    from kiln.sound.offline import _reset

    _reset(collect=shared.slot_in_use())


@pytest.fixture(autouse=True)
def _sound_falls_silent(_sound_starts_from_silence):  # set up after it, torn down before
    """Each test starts from silence, whatever the one before it left playing.

    A dropped instrument's notes fade out over their release instead of stopping, and an
    App held in a reference cycle frees its instruments only when the garbage collector
    runs. So after a test that leaves voices sounding, collect, then render a moment offline
    (unless a device stream is the one rendering) so dropped instruments release. A note still
    *held* then is a leaked instrument, and fails the test. The release tails are cut with
    ``offline._reset()`` instead of rendered out (up to 2 s of audio after a test). To check
    that a test leaves no tail sounding longer than 2 s, run with ``KILN_TEST_TAILS=1``: the
    tails are then rendered out and a longer one warns.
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
    if os.environ.get("KILN_TEST_TAILS", "").strip().lower() in (
        "1",
        "true",
    ):  # opt-in: render the tails out, warn if > 2 s
        for _ in range(20):
            if not voices[:, shared.V_ACTIVE].any():
                return
            render(0.1)
        if voices[:, shared.V_ACTIVE].any():
            warnings.warn("release tails still sounding 2 s after the test", stacklevel=1)
        return
    from kiln.sound.offline import _reset

    _reset(collect=False)  # the tails are cut, not rendered out (72 s of a CI run)


PINNED_FPS = 60.0
ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
DOCS = ROOT / "docs"
BENCH = ROOT / "bench"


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


def load_module(name: str, path: Path):
    """Imports the file at ``path`` as module ``name``, without registering it in sys.modules."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_example(filename: str):
    """Imports an example file without running it; its helpers (``_common``) sit next to it."""
    if str(EXAMPLES) not in sys.path:
        sys.path.insert(0, str(EXAMPLES))
    return load_module("example_" + filename[:2], EXAMPLES / filename)


def clip_colour(n: int) -> tuple[int, int, int]:
    """The colour of frame ``n`` of a ``write_clip`` clip, for n below 256."""
    return ((n % 16) * 16 + 8, (n // 16) * 16 + 8, 128)


def clip_frame(pixel) -> int:
    """The frame number a ``write_clip`` colour stands for (H.264 moves it by 2 or so)."""
    r, g = int(pixel[0]), int(pixel[1])
    return round((r - 8) / 16) + 16 * round((g - 8) / 16)


def write_clip(
    path: Path,
    frames: int = 30,
    fps: int = 30,
    size=(64, 48),
    keyframes=12,
    *,
    format: str | None = None,
    container_options: dict | None = None,
    rotation: int | None = None,
) -> Path:
    """Writes a synthetic H.264 clip with PyAV: frame n is filled with ``clip_colour(n)``.

    Frame n's timestamp is n / fps. ``keyframes`` is the keyframe interval in frames:
    with ``keyframes >= frames`` only the first frame is a keyframe (a long GOP, so a
    seek has to decode on from frame 0). ``format`` and ``container_options`` go to the
    muxer (``"h264"`` writes a raw stream, ``{"live": "1"}`` a Matroska file with no
    duration); ``rotation`` sets the display rotation, in degrees counterclockwise.
    """
    av = pytest.importorskip("av")
    options = {"g": str(keyframes), "sc_threshold": "0", "x264-params": "scenecut=0"}
    with av.open(str(path), "w", format=format, options=container_options or {}) as out:
        stream = out.add_stream("libx264", rate=fps, options={**options, "crf": "10"})
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        if rotation is not None:
            stream.set_display_rotation(rotation)
        for n in range(frames):
            rgb = np.empty((size[1], size[0], 3), np.uint8)
            rgb[:] = clip_colour(n)
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


@pytest.fixture(scope="module")
def render_module():
    """docs/_render.py, loaded once per test module."""
    return load_module("docs_render", DOCS / "_render.py")


@pytest.hookimpl(tryfirst=True)  # before the -m expression selects
def pytest_collection_modifyitems(config, items):
    """Marks every test that calls ``raises_bad_type`` as ``kiln_messages`` (the unchecked 3.11
    run selects them), so the mark can't drift from the use.

    Marks the slow agent-class tests (``slow``, neither ``gpu`` nor ``audio``, in
    ``tests/test_agents_class*.py``) as ``agents_slow``: the one definition the local CI's
    ``agents-slow`` step selects and its ``--full`` gpu/slow step leaves out.

    Marks every ``perf`` test as ``gpu_timing`` too: a test that measures time never shares
    the machine, so the local CI's ``--full`` gpu/slow selection runs it in the serial
    ``full-gpu-timing`` step, after the pixel tests that run side by side. Other tests whose
    result depends on wall-clock time carry ``gpu_timing`` by decorator.

    Leaves out the ``sim``, ``network``, ``camera``, ``midi`` and ``long`` tests unless the
    ``-m`` expression names them (``-m sim``, ``-m network``, ``-m camera``, ``-m midi``,
    ``-m long``). A ``long`` test is the long form of a test that also has a short one.

    A hook rather than ``-m "not sim"`` in addopts, because a ``-m`` on the command line
    (CI's ``-m "not gpu"``) replaces the one in addopts instead of adding to it.
    """
    for item in items:
        code = getattr(getattr(item, "function", None), "__code__", None)
        if code is not None and "raises_bad_type" in code.co_names:
            item.add_marker(pytest.mark.kiln_messages)
        if (
            item.path.name.startswith("test_agents_class")
            and item.get_closest_marker("slow")
            and not item.get_closest_marker("gpu")
            and not item.get_closest_marker("audio")
        ):
            item.add_marker(pytest.mark.agents_slow)
        if item.get_closest_marker("perf"):
            item.add_marker(pytest.mark.gpu_timing)
    for marker in ("sim", "network", "camera", "midi", "long"):
        if re.search(rf"\b{marker}\b", config.getoption("markexpr", "")):  # a whole word
            continue
        left_out = [item for item in items if item.get_closest_marker(marker)]
        if left_out:
            config.hook.pytest_deselected(items=left_out)
            items[:] = [item for item in items if not item.get_closest_marker(marker)]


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


def _forget_beartype_memo() -> None:
    """Empties beartype's memo of the objects it checked against its blacklist.

    ``is_object_blacklisted`` is memoized on the object itself, so every callable passed
    through a checked parameter (a listener, a bind) stays alive for the run with all it
    closes over: each panel's Synth, and its instrument slot, of which there are 64.
    """
    try:
        from beartype._util.bear.utilbearblack import is_object_blacklisted
    except ImportError:  # KILN_TYPECHECK=0 without beartype, or another beartype
        return
    for cell in is_object_blacklisted.__closure__ or ():
        if isinstance(cell.cell_contents, dict):
            cell.cell_contents.clear()


@pytest.fixture(autouse=True)
def _controllers_dir(tmp_path_factory, request):
    """A panel's controller memory goes to a folder of the test's own, never the user's.

    It sets the variable by hand rather than through ``monkeypatch``: an autouse fixture
    asking for ``monkeypatch`` would set it up first for every test, and so undo it last,
    after fixtures that check the process was restored (test_docs_render_order).
    """
    name = "".join(c if c.isalnum() else "_" for c in request.node.nodeid)[-120:]
    base = tmp_path_factory.getbasetemp() / "controllers"
    before = os.environ.get("KILN_CONTROLLERS_DIR")
    os.environ["KILN_CONTROLLERS_DIR"] = str(base / name)
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("KILN_CONTROLLERS_DIR", None)
        else:
            os.environ["KILN_CONTROLLERS_DIR"] = before
        _forget_beartype_memo()


@pytest.fixture(autouse=True)
def empty_inbox():
    """Writes that a test leaves queued must not land in a later test's first frame."""
    from kiln import _state

    _state.inbox.clear()
    yield
    _state.inbox.clear()


@pytest.fixture
def hooks(monkeypatch):
    """A frame loop of the test's own: no frame or step hooks but the ones the test adds.

    The rhythm's frame-loop latch is reset too, so each test installs it afresh.
    """
    from kiln import _state
    from kiln.agents import rhythm

    monkeypatch.setattr(_state, "frame_hooks", [])
    monkeypatch.setattr(_state, "step_hooks", [])
    monkeypatch.setattr(_state, "fixed_clocks", {})
    monkeypatch.setattr(rhythm, "_latch", dict(rhythm._latch, kiln=None, sound=False, pair=None))


def at(frame):
    """Moves a pinned clock to ``frame`` (with the clock started at 0, as a run starts it)."""
    from kiln import _state

    _state.start_time = 0.0
    _state.frame_num = frame


@pytest.fixture
def cursor_calls(monkeypatch):
    """Records glfw.set_cursor as a list of cursor kinds (None is the arrow)."""
    import glfw

    calls = []
    kinds = {
        glfw.HAND_CURSOR: "hand",
        glfw.HRESIZE_CURSOR: "resize",
        glfw.VRESIZE_CURSOR: "vresize",
        glfw.IBEAM_CURSOR: "ibeam",
        glfw.CROSSHAIR_CURSOR: "crosshair",
    }
    monkeypatch.setattr(glfw, "create_standard_cursor", lambda shape: kinds[shape])
    monkeypatch.setattr(glfw, "destroy_cursor", lambda cursor: None)
    monkeypatch.setattr(glfw, "set_cursor", lambda handle, cursor: calls.append(cursor))
    return calls
