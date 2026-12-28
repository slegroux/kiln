"""kiln.show, sweep and listen: frames and sound rendered by the warm worker process, called
as a dialog's cell calls them (from a non-main thread)."""

import base64
import ctypes
import hashlib
import io
import json
import multiprocessing
import os
import py_compile
import subprocess
import sys
import threading
import time
import types
import wave
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import kiln
from kiln import notebook

TESTS = Path(__file__).parent
SKETCH = TESTS / "_notebook_sketch.py"
gpu = pytest.mark.gpu  # the tests that render; the argument checks need no window


@pytest.fixture(scope="module", autouse=True)
def worker():
    """One worker for the whole file, ended when it is done."""
    yield
    notebook.shutdown()


def in_cell(function):
    """Runs ``function`` on a non-main thread, as a dialog runs a cell. Returns (result, error)."""
    out = {}

    def run():
        try:
            out["result"] = function()
        except BaseException as error:
            out["error"] = error

    thread = threading.Thread(target=run, name="cell")
    thread.start()
    thread.join(60)
    assert not thread.is_alive()
    return out.get("result"), out.get("error")


def warm():
    """Starts the worker (and loads Kiln in it) so a test's timing is not its cold start."""
    _, error = in_cell(lambda: kiln.show(f"{SKETCH}:Fade", size=(16, 16)))
    assert error is None


# --- arguments, checked in the caller: no worker, no window -----------------------------


def test_arguments_are_checked_before_the_worker_is_asked():
    with pytest.raises(ValueError, match="not both"):
        kiln.show(f"{SKETCH}:Fade", at=[0], frames=1)
    with pytest.raises(ValueError, match="times"):
        kiln.show(f"{SKETCH}:Fade", at=[-1])
    with pytest.raises(ValueError, match="one parameter"):
        kiln.sweep(f"{SKETCH}:Tuned", at=[0])
    with pytest.raises(ValueError, match="seconds"):
        kiln.listen(f"{SKETCH}:Beep", seconds=0)
    with pytest.raises(FileNotFoundError, match="no_such_sketch"):
        kiln.show("no_such_sketch.py:Fade")
    with pytest.raises(ValueError, match=r"\.py"):
        kiln.show(f"{TESTS / 'conftest.pyc'}:Fade")
    with pytest.raises(ValueError, match="factory"):
        kiln.show("sketch.py")


# --- show -------------------------------------------------------------------------------


@gpu
def test_show_from_a_thread_returns_frames_and_a_png_strip():
    frames, error = in_cell(lambda: kiln.show(f"{SKETCH}:Fade", at=[0, 0.5], size=(64, 48)))
    assert error is None
    assert len(frames.arrays) == 2 and frames.t == [0.0, 0.5]
    assert all(a.shape == (48, 64, 4) and a.dtype == np.uint8 for a in frames.arrays)
    # The sketch fades with the pinned clock: frame at 0.5 s is brighter than at 0 s.
    assert frames.arrays[1][..., 0].mean() > frames.arrays[0][..., 0].mean() + 50
    png = frames._repr_png_()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert Image.open(io.BytesIO(png)).size == (128, 48 + 16)  # and a caption line under it


@gpu
def test_show_a_sketch_file_is_a_module_while_it_runs():
    # A dataclass under `from __future__ import annotations` finds its module in sys.modules.
    sketch = TESTS / "_notebook_sketch_dataclass.py"
    frames, error = in_cell(lambda: kiln.show(f"{sketch}:Tinted", size=(16, 16)))
    assert error is None and frames.arrays[0][0, 0, 0] == 200


@gpu
def test_show_a_class_from_a_dialog_module_goes_by_value():
    pytest.importorskip("cloudpickle")
    # Dandelion runs a cell in the dict of a module in sys.modules with no file behind it.
    module = types.ModuleType("__solveit_test__")
    sys.modules[module.__name__] = module
    try:
        exec(
            "import kiln\nLEVEL = 255\nclass Cell(kiln.App):\n"
            "    def draw(self):\n        kiln.background(LEVEL, 0, 0)\n",
            module.__dict__,
        )
        frames, error = in_cell(lambda: kiln.show(module.Cell, frames=2, size=(16, 16)))
    finally:
        del sys.modules[module.__name__]
    assert error is None
    assert len(frames.arrays) == 2 and tuple(frames.arrays[0][0, 0]) == (255, 0, 0, 255)


@gpu
def test_show_error_raises_the_workers_message_and_the_sketchs_frames():
    _, error = in_cell(lambda: kiln.show(f"{SKETCH}:Missing", size=(16, 16)))
    assert isinstance(error, notebook.NotebookError) and "Missing" in str(error)
    _, error = in_cell(lambda: kiln.show(f"{SKETCH}:Broken", size=(16, 16)))
    assert isinstance(error, notebook.NotebookError)
    text = str(error)
    assert text.startswith("RuntimeError: the sketch blew up")
    assert "in explode" in text and "in setup" in text  # the sketch's frames
    assert "notebook.py" not in text  # not the plumbing's


@pytest.mark.gpu_timing
@gpu
def test_show_keyboard_interrupt_stops_the_wait_and_keeps_the_worker():
    warm()
    pid = notebook._worker.process.pid
    result = {}

    def cell():
        try:
            kiln.show(f"{SKETCH}:Fade", at=[600], size=(64, 48))  # 36,000 frames
        except KeyboardInterrupt:
            result["stopped"] = time.perf_counter()

    thread = threading.Thread(target=cell)
    thread.start()
    time.sleep(0.3)  # the render is under way
    asked = time.perf_counter()
    ctypes.pythonapi.PyThreadState_SetAsyncExc(
        ctypes.c_ulong(thread.ident), ctypes.py_object(KeyboardInterrupt)
    )
    thread.join(5)
    assert not thread.is_alive()
    assert result["stopped"] - asked < 1.0
    started = time.perf_counter()
    frames, error = in_cell(lambda: kiln.show(f"{SKETCH}:Fade", at=[0], size=(16, 16)))
    assert error is None and len(frames.arrays) == 1
    # The render was cancelled, not waited out, and the same worker answered.
    assert time.perf_counter() - started < 3.0
    assert notebook._worker.process.pid == pid


# --- sweep ------------------------------------------------------------------------------


@gpu
def test_sweep_sets_the_parameter_per_row_and_labels_the_sheet():
    sheet, error = in_cell(
        lambda: kiln.sweep(f"{SKETCH}:Tuned", level=[0, 0.5, 1], at=[0, 0.1], size=(48, 32))
    )
    assert error is None
    assert (len(sheet.arrays), len(sheet.arrays[0])) == (3, 2) and sheet.values == [0, 0.5, 1]
    reds = [row[0][0, 0, 0] for row in sheet.arrays]
    assert reds[0] == 0 and 120 < reds[1] < 135 and reds[2] == 255
    image = Image.open(io.BytesIO(sheet._repr_png_()))
    assert image.size[0] >= 2 * 48 and image.size[1] > 3 * 32 + 16  # cells, labels, a caption


@gpu
def test_sweep_unknown_ambiguous_and_out_of_range_parameters_raise_clearly():
    _, error = in_cell(lambda: kiln.sweep(f"{SKETCH}:Tuned", levl=[0, 1], at=[0], size=(16, 16)))
    assert isinstance(error, notebook.NotebookError)
    assert "levl" in str(error) and "Tuned/level" in str(error)
    _, error = in_cell(lambda: kiln.sweep(f"{SKETCH}:Tuned", level=[2], at=[0], size=(16, 16)))
    assert isinstance(error, notebook.NotebookError) and "outside its range" in str(error)
    two = f"{SKETCH}:TwoPanels"
    _, error = in_cell(lambda: kiln.sweep(two, level=[1], at=[0], size=(16, 16)))
    assert isinstance(error, notebook.NotebookError) and "several" in str(error)
    sheet, error = in_cell(lambda: kiln.sweep(two, at=[0], size=(16, 16), **{"B/level": [1.0]}))
    assert error is None and tuple(sheet.arrays[0][0][0, 0][:3]) == (0, 255, 0)


# --- listen -----------------------------------------------------------------------------


@gpu
def test_listen_returns_a_wav_of_the_length_and_a_nonzero_level():
    sound, error = in_cell(lambda: kiln.listen(f"{SKETCH}:Beep", seconds=0.5))
    assert error is None
    assert sound.samples.shape == (sound.rate // 2, 2) and np.abs(sound.samples).max() > 0.01
    wav = base64.b64decode(sound._repr_audio_wav_())
    with wave.open(io.BytesIO(wav)) as file:
        assert file.getnframes() == sound.rate // 2 and file.getframerate() == sound.rate


@gpu
def test_listen_is_as_long_as_asked_when_fps_does_not_divide_the_rate():
    sound, error = in_cell(lambda: kiln.listen(f"{SKETCH}:Beep", seconds=0.5, fps=7))
    assert error is None and len(sound.samples) == sound.rate // 2


# --- the worker dying (last: it restarts the shared worker) ------------------------------


@gpu
def test_a_worker_that_dies_mid_request_raises_and_the_next_call_restarts_it():
    warm()
    pid = notebook._worker.process.pid
    _, error = in_cell(lambda: kiln.show(f"{SKETCH}:Crash", size=(16, 16)))
    assert isinstance(error, notebook.NotebookError) and "exit code 3" in str(error)
    frames, error = in_cell(lambda: kiln.show(f"{SKETCH}:Fade", size=(16, 16)))
    assert error is None and len(frames.arrays) == 1
    assert notebook._worker.process.pid != pid


# --- the trace: params, seed, t and code on everything rendered ---------------------------


def test_the_caption_sits_under_the_image_and_is_cut_to_its_width():
    arrays = [np.zeros((20, 30, 4), np.uint8)]
    frames = notebook.Frames(arrays, [0.5], {"Gui/level": 0.5, "Gui/speed": 2}, 7, "a1b2c3d4e5f6")
    assert Image.open(io.BytesIO(frames._repr_png_())).size == (30, 20 + 16)
    assert "seed 7" in notebook._caption("t = 0.5 s", frames)
    assert "no seed" in notebook._caption("t = 0.5 s", notebook.Frames(arrays, [0.5]))


@gpu
def test_trace_records_params_seed_t_and_code_and_they_render_the_same_frame():
    target = f"{SKETCH}:Tuned"
    first, error = in_cell(
        lambda: kiln.show(target, at=[0.25], size=(32, 24), params={"level": 0.5}, seed=3)
    )
    assert error is None
    assert first.params == {"Tuned/level": 0.5} and first.seed == 3 and first.t == [0.25]
    assert first.code == hashlib.sha1(SKETCH.read_bytes()).hexdigest()[:12]
    again, error = in_cell(
        lambda: kiln.show(target, at=first.t, size=(32, 24), params=first.params, seed=first.seed)
    )
    assert error is None and np.array_equal(again.arrays[0], first.arrays[0])
    sheet, _ = in_cell(lambda: kiln.sweep(target, level=[0, 1], at=[0], size=(32, 24)))
    assert sheet.params == {} and sheet.code == first.code  # the swept one is not "other"


@gpu
def test_trace_seed_is_the_one_given_or_the_sketchs_own_or_none():
    noisy = f"{SKETCH}:Noisy"
    one, _ = in_cell(lambda: kiln.show(noisy, size=(8, 8), seed=3))
    two, _ = in_cell(lambda: kiln.show(noisy, size=(8, 8), seed=3))
    assert one.seed == 3 and np.array_equal(one.arrays[0], two.arrays[0])
    seeded, _ = in_cell(lambda: kiln.show(f"{SKETCH}:SeededNoisy", size=(8, 8)))
    assert seeded.seed == 7
    unseeded, _ = in_cell(lambda: kiln.show(noisy, size=(8, 8)))
    assert unseeded.seed is None


# --- launch: the live window in its own process ----------------------------------------


@pytest.fixture
def live(monkeypatch):
    """The windows a test launches, stopped afterwards; they open without taking focus."""
    monkeypatch.setenv("KILN_BACKGROUND", "1")
    windows = []

    def launch(name, **options):
        target = f"{SKETCH}:{name}" if isinstance(name, str) else name  # or a cell's class
        window, error = in_cell(lambda: kiln.launch(target, size=(64, 48), **options))
        if window is not None:
            windows.append(window)
        return window, error

    yield launch
    for window in windows:
        window.stop()


@gpu
def test_launch_params_go_both_ways_and_stop_leaves_no_process(live):
    window, error = live("Tuned")
    assert error is None and window.alive
    assert window.params.level == 0.0 and window.params["Tuned/level"] == 0.0
    _, error = in_cell(lambda: setattr(window.params, "level", 0.5))  # from a cell's thread
    assert error is None and window.params.level == 0.5
    with pytest.raises(AttributeError, match="no parameter 'nope'"):
        window.params.nope = 1
    with pytest.raises(notebook.NotebookError, match="outside its range"):
        window.params.level = 5
    assert not hasattr(window.params, "_repr_png_")  # a kernel probes for these
    window.stop()
    assert not window.alive and window._process.exitcode is not None
    window.stop()  # twice is fine


@pytest.mark.gpu_timing
@gpu
def test_launch_gui_changes_come_back_to_params(live):
    window, error = live("Drifts")
    assert error is None
    deadline = time.monotonic() + 5
    while window.params.level != 0.75 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert window.params.level == 0.75


@pytest.mark.gpu_timing
@gpu
def test_launch_a_window_that_closes_itself_is_not_alive(live):
    window, error = live("Quits")
    assert error is None
    deadline = time.monotonic() + 5
    while window.alive and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not window.alive and window._process.exitcode == 0
    assert window not in notebook._windows  # a closed window is forgotten


@gpu
def test_launch_a_failing_sketch_raises_with_its_error(live):
    _, error = live("Broken")
    assert isinstance(error, notebook.NotebookError) and "the sketch blew up" in str(error)


@gpu
def test_snapshot_is_the_live_frame_and_the_trace_renders_it_again(live):
    window, error = live("Tuned", seed=5)
    assert error is None
    window.params.level = 0.5
    snap = window.snapshot()
    assert snap.params == {"Tuned/level": 0.5} and snap.seed == 5 and snap.t[0] > 0
    # The frame is in pixels of the display the window opened on (2 per point on a Retina one).
    high, wide = round(48 * snap.pixel_ratio), round(64 * snap.pixel_ratio)
    assert snap.arrays[0].shape[:2] == (high, wide) and snap.arrays[0][0, 0, 0] == 127
    assert snap.size == (64, 48) and snap.fps is None
    assert Image.open(io.BytesIO(snap._repr_png_())).size[1] == high + 16
    again, error = in_cell(
        lambda: kiln.show(
            f"{SKETCH}:Tuned",
            at=snap.t,
            size=snap.size,
            params=snap.params,
            seed=snap.seed,
            pixel_ratio=snap.pixel_ratio,
        )
    )
    assert error is None and np.array_equal(again.arrays[0], snap.arrays[0])


# --- reload: running the cell that defines the sketch again ------------------------------


@pytest.fixture
def dialog():
    """Defines a class ``Cell`` in a module with no file, as a Dandelion dialog's namespace is."""
    module = types.ModuleType("__solveit_reload__")
    sys.modules[module.__name__] = module

    def define(green, gone=False, mode=None):
        extra = 'self.gone = self.gui.slider("gone", 0.0, 0.0, 1.0)' if gone else "pass"
        extra += {
            None: "",
            "slider": '\n        self.mode = self.gui.slider("mode", 0.0, 0.0, 1.0)',
            "choice": '\n        self.mode = self.gui.choice("mode", ["a", "b"])',
            "color": '\n        self.mode = self.gui.color("mode", (1, 0, 0))',
        }[mode]
        exec(
            "import kiln\nclass Cell(kiln.App):\n"
            "    def setup(self):\n"
            '        self.gui = kiln.Gui("Cell")\n'
            '        self.level = self.gui.slider("level", 0.0, 0.0, 1.0)\n'
            f"        {extra}\n"
            "    def draw(self):\n"
            f"        kiln.background(int(255 * self.level), {green}, 0)\n",
            module.__dict__,
        )
        return module.Cell

    yield define
    del sys.modules[module.__name__]


@gpu
def test_reload_launch_again_keeps_the_params_and_runs_the_new_code(dialog, live):
    pytest.importorskip("cloudpickle")
    old, error = live(dialog(0, gone=True))
    assert error is None
    old.params.level = 0.5
    old.params["gone"] = 0.3
    assert tuple(old.snapshot().arrays[0][0, 0][:3]) == (127, 0, 0)
    with pytest.warns(UserWarning, match="dropped"):
        new, error = live(dialog(200))  # the cell runs again with a changed class
    assert error is None and new is not old
    assert new.dropped == ["Cell/gone"] and new.params.level == 0.5
    assert old.restarted_as is new and old.alive and old.params.level == 0.5  # it forwards
    assert old._process.exitcode is not None  # the first window's process is gone
    assert tuple(old.snapshot().arrays[0][0, 0][:3]) == (127, 200, 0)  # new code, kept params
    old.stop()  # a replaced handle stops the window that replaced it
    assert not new.alive


@gpu
@pytest.mark.parametrize("kind", ["choice", "color"])
def test_reload_a_parameter_that_changes_kind_is_dropped_not_fatal(dialog, live, kind):
    pytest.importorskip("cloudpickle")
    old, error = live(dialog(0, mode="slider"))
    assert error is None
    old.params.mode = 0.5
    old.params.level = 0.25
    with pytest.warns(UserWarning, match="dropped"):
        new, error = live(dialog(0, mode=kind))  # "mode" was a slider, now a choice or a colour
    assert error is None and new.dropped == ["Cell/mode"] and new.params.level == 0.25


@gpu
def test_reload_a_different_sketch_gets_its_own_window(live):
    one, error = live("Tuned")
    assert error is None
    two, error = live("Drifts")
    assert error is None and one.alive and two.alive and one.restarted_as is None


@gpu
def test_reload_show_runs_the_changed_cell_class_and_the_edited_files(dialog, tmp_path):
    pytest.importorskip("cloudpickle")
    for green in (10, 99):  # no stale class: each call sends the class as it is now
        frames, error = in_cell(partial(kiln.show, dialog(green), size=(8, 8)))
        assert error is None and frames.arrays[0][0, 0, 1] == green
    (tmp_path / "colour_mod.py").write_text("VALUE = 5\n")
    sketch = tmp_path / "sketch.py"
    body = "import kiln\nimport colour_mod\nclass S(kiln.App):\n    def draw(self):\n        {}\n"
    sketch.write_text(body.format("kiln.background(colour_mod.VALUE, 0, 0)"))

    def read():
        frames, _ = in_cell(lambda: kiln.show(f"{sketch}:S", size=(8, 8)))
        return frames.arrays[0][0, 0]

    assert tuple(read()[:3]) == (5, 0, 0)
    (tmp_path / "colour_mod.py").write_text("VALUE = 200\n")  # a neighbour changes
    assert tuple(read()[:3]) == (200, 0, 0)
    sketch.write_text(body.format("kiln.background(colour_mod.VALUE, 9, 0)"))  # same length
    assert tuple(read()[:3]) == (200, 9, 0)


@gpu
def test_launch_seed_comes_before_the_app_is_made_so_the_trace_renders_it_again(live):
    window, error = live("InitRandom", seed=5)
    assert error is None
    snap = window.snapshot()
    again, error = in_cell(
        partial(
            kiln.show,
            f"{SKETCH}:InitRandom",
            at=snap.t,
            size=snap.size,
            seed=snap.seed,
            pixel_ratio=snap.pixel_ratio,
        )
    )
    assert error is None and np.array_equal(again.arrays[0], snap.arrays[0])
    assert again.arrays[0][0, 0, 0] > 0  # a random red, not a blank


@gpu
def test_launch_ready_timeout_is_an_argument_and_a_late_window_is_closed(live):
    with pytest.raises(ValueError, match="ready_timeout"):
        kiln.launch(f"{SKETCH}:Tuned", ready_timeout=0)
    window, error = live("Tuned", ready_timeout=0.2)  # a window takes longer than that to open
    assert window is None and isinstance(error, notebook.NotebookError)
    assert "ready_timeout" in str(error) and not notebook._windows


def test_code_hash_of_a_class_is_the_same_for_the_same_code(dialog):
    pytest.importorskip("cloudpickle")
    first, second = notebook._target(dialog(10))["code"], notebook._target(dialog(10))["code"]
    assert first == second  # a cell run twice (a pickle would differ: it holds a fresh id)
    assert notebook._target(dialog(11))["code"] != first  # a changed body
    from _notebook_sketch import Fade  # a class whose source Python can find

    assert notebook._target(Fade)["code"] == notebook._target(Fade)["code"]


@gpu
def test_reload_neighbours_of_two_sketch_folders_do_not_mix_and_load_again_when_edited(tmp_path):
    sketch = "import kiln\nimport helpers\nclass S(kiln.App):\n    def draw(self):\n"
    sketch += "        kiln.background(helpers.VALUE, helpers.IMPORTS, 0)\n"
    counted = "import builtins\n"
    counted += "builtins._kiln_imports = getattr(builtins, '_kiln_imports', 0) + 1\n"
    folders = {}
    for name, value in (("a", 10), ("b", 20)):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "helpers.py").write_text(f"{counted}VALUE = {value}\nIMPORTS = _kiln_imports\n")
        (folder / "s.py").write_text(sketch)
        folders[name] = f"{folder / 's.py'}:S"

    def pixel(name):
        frames, error = in_cell(partial(kiln.show, folders[name], size=(8, 8)))
        assert error is None
        return tuple(frames.arrays[0][0, 0][:2])

    a1, b1, a2, b2 = pixel("a"), pixel("b"), pixel("a"), pixel("b")
    assert (a1[0], b1[0], a2[0], b2[0]) == (10, 20, 10, 20)  # each its own helpers.py
    first = pixel("a")
    again = pixel("a")
    assert again == first  # nothing changed: not imported again
    (tmp_path / "a" / "helpers.py").write_text(f"{counted}VALUE = 30\nIMPORTS = _kiln_imports\n")
    changed = pixel("a")
    assert changed[0] == 30 and changed[1] > first[1]  # edited: imported again


# --- sound drawn by a sketch: show and sweep render it alongside the frames ---------------


@gpu
def test_show_renders_the_sound_a_sketch_draws():
    bars = f"{SKETCH}:SoundBars"
    shown = {}
    for cutoff in (200.0, 8000.0):
        frames, error = in_cell(
            partial(kiln.show, bars, at=[0.5], size=(64, 32), params={"cutoff": cutoff})
        )
        assert error is None
        shown[cutoff] = frames.arrays[0]
    assert shown[200.0][..., 0].sum() > 0  # the bars are there
    assert not np.array_equal(shown[200.0], shown[8000.0])  # and follow the filter
    again, _ = in_cell(partial(kiln.show, bars, at=[0.5], size=(64, 32), params={"cutoff": 200.0}))
    assert np.array_equal(again.arrays[0], shown[200.0])  # the same call, the same sound


@gpu
def test_sweep_renders_the_sound_of_every_row():
    sheet, error = in_cell(
        partial(kiln.sweep, f"{SKETCH}:SoundBars", cutoff=[200.0, 8000.0], at=[0.5], size=(64, 32))
    )
    assert error is None
    low, high = sheet.arrays[0][0], sheet.arrays[1][0]
    assert low[..., 0].sum() > 0 and not np.array_equal(low, high)


def _request(sketch, *indices):
    """What the worker's handlers are given for a ``show`` of ``sketch``."""
    return {
        "target": notebook._target(f"{SKETCH}:{sketch}"),
        "indices": list(indices),
        "size": (32, 16),
        "fps": 60,
    }


@gpu
def test_a_sketch_that_only_draws_renders_no_sound_and_leaves_the_clock_alone():
    # In this process, as the worker's handler runs it: the behaviour, not a time.
    from kiln.sound import _shared

    clock = _shared.block[_shared.H_FRAMES]
    shown = notebook._show(_request("Fade", 0, 9))
    assert len(shown["arrays"]) == 2
    assert _shared.block[_shared.H_FRAMES] == clock  # no sample was rendered for 10 frames
    notebook._show(_request("SoundBars", 9))
    assert _shared.block[_shared.H_FRAMES] > clock  # a sketch with an instrument is heard


@gpu
def test_every_render_starts_at_sample_0_even_when_the_last_apps_instruments_are_gone():
    import gc

    from kiln.sound import _shared
    from kiln.sound import instrument as sound_instrument

    request = _request("ClockSound", 29)
    first = notebook._show(request)["arrays"][0]
    assert _shared.block[_shared.H_FRAMES] > 0  # the first render moved the clock
    gc.collect()  # the first app and its instruments are garbage now
    for instrument in list(sound_instrument._live):  # (type checking keeps the app alive: do
        instrument.__del__()  # what the collection does, so no slot is held, the clock moved)
        sound_instrument._live.discard(instrument)
    assert not _shared.slot_in_use()
    second = notebook._show(request)["arrays"][0]
    assert first[0, 0, 0] > 0 and np.array_equal(first, second)  # the same clock, the same pixels
    notebook._forget_sound()
    assert _shared.block[_shared.H_FRAMES] == 0


@gpu
def test_a_draw_only_show_after_a_sound_show_works():
    in_cell(partial(kiln.show, f"{SKETCH}:SoundBars", at=[0.2], size=(16, 16)))
    frames, error = in_cell(partial(kiln.show, f"{SKETCH}:Fade", at=[0.5], size=(16, 16)))
    assert error is None and len(frames.arrays) == 1


# --- the worker's environment and sweep's rows --------------------------------------------


@gpu
def test_worker_env_fakes_midi_and_keeps_controller_memory_in_a_throwaway_folder(tmp_path):
    # The sketch shows what the worker's environment says: red when MIDI is the fake backend,
    # green when the controllers folder is a real, empty one that is not the caller's.
    sketch = tmp_path / "env_sketch.py"
    sketch.write_text(
        "import os\nimport kiln\n"
        f"CALLERS = {os.environ.get('KILN_CONTROLLERS_DIR', '<unset>')!r}\n"
        "class Env(kiln.App):\n"
        "    def draw(self):\n"
        "        folder = os.environ.get('KILN_CONTROLLERS_DIR', '')\n"
        "        fake = os.environ.get('KILN_MIDI_BACKEND') == 'fake'\n"
        "        own = os.path.isdir(folder) and not os.listdir(folder) and folder != CALLERS\n"
        "        kiln.background(255 if fake else 0, 255 if own else 0, 0)\n"
    )
    frames, error = in_cell(lambda: kiln.show(f"{sketch}:Env", size=(8, 8)))
    assert error is None and tuple(frames.arrays[0][0, 0][:3]) == (255, 255, 0)


SWEEP_MODULE_SKETCH = """\
import kiln
from kiln import agents

K = 0.0  # the step reads this module global; update copies the slider into it


class Mover(agents.Agent):
    y: float = 0.0

    def step(self):
        self.y = K


class Sweepy(kiln.App):
    def setup(self):
        self.gui = kiln.Gui("G")
        self.k = self.gui.slider("k", 10.0, 0.0, 250.0)
        self.pop = Mover.population(4)

    def update(self):
        global K
        K = self.k.value
        Mover.run(self.pop)

    def draw(self):
        kiln.background(int(self.pop.y[0]), 0, 0)
"""


@gpu
def test_sweep_module_globals_are_read_afresh_for_every_row(tmp_path):
    sketch = tmp_path / "sweepglobal.py"
    sketch.write_text(SWEEP_MODULE_SKETCH)
    sheet, error = in_cell(
        lambda: kiln.sweep(f"{sketch}:Sweepy", at=[0.1], size=(16, 16), k=[50.0, 200.0])
    )
    assert error is None
    assert [int(row[0][8, 8, 0]) for row in sheet.arrays] == [50, 200]


# --- a trace is replayable ----------------------------------------------------------------

MOVING_SKETCH = """\
import kiln


class Moving(kiln.App):
    \"\"\"Steps its own slider by 10 every frame, as an animated control would.\"\"\"

    def setup(self):
        self.gui = kiln.Gui("G")
        self.x = self.gui.slider("x", 0.0, 0.0, 100.0)

    def update(self):
        self.x.value = min(self.x.value + 10.0, 100.0)

    def draw(self):
        kiln.background(int(self.x.value * 2.55), 0, 0)


class Panelled(kiln.App):
    def setup(self):
        self.synth = kiln.Synth()
        self.panel = kiln.SynthPanel(self.synth)

    def draw(self):
        kiln.background(int(self.panel["cutoff"].value) // 40, 0, 0)


class TwoGuis(kiln.App):
    \"\"\"Two untitled Guis, each with a ``size`` slider.\"\"\"

    def setup(self):
        self.a = kiln.Gui()
        self.b = kiln.Gui()
        self.sa = self.a.slider("size", 10.0, 0.0, 100.0)
        self.sb = self.b.slider("size", 90.0, 0.0, 100.0)

    def draw(self):
        kiln.background(int(self.sa.value * 2.55), int(self.sb.value * 2.55), 0)
"""


def centre(pixels):
    """The RGB of the middle pixel of an (h, w, 4) frame."""
    return tuple(int(v) for v in pixels[pixels.shape[0] // 2, pixels.shape[1] // 2, :3])


@gpu
def test_trace_params_are_the_values_frame_0_started_from(tmp_path):
    sketch = tmp_path / "moving.py"
    sketch.write_text(MOVING_SKETCH)
    target = f"{sketch}:Moving"
    shown, error = in_cell(lambda: kiln.show(target, frames=3, size=(16, 16)))
    assert error is None and shown.params == {"G/x": 0.0}
    again, error = in_cell(
        lambda: kiln.show(target, at=shown.t, params=shown.params, size=(16, 16))
    )
    assert error is None
    assert all(np.array_equal(a, b) for a, b in zip(shown.arrays, again.arrays, strict=True))


@gpu
def test_synth_panel_knobs_are_in_params_and_can_be_swept(tmp_path):
    sketch = tmp_path / "panelled.py"
    sketch.write_text(MOVING_SKETCH)
    target = f"{sketch}:Panelled"
    shown, error = in_cell(lambda: kiln.show(target, size=(16, 16)))
    assert error is None
    assert any(label.endswith("/cutoff") for label in shown.params), shown.params
    sheet, error = in_cell(
        lambda: kiln.sweep(target, at=[0], size=(16, 16), cutoff=[200.0, 2000.0])
    )
    assert error is None and len(sheet.arrays) == 2
    assert centre(sheet.arrays[0][0])[0] < centre(sheet.arrays[1][0])[0]


@gpu
def test_duplicate_titles_get_distinct_labels_that_replay(tmp_path):
    sketch = tmp_path / "twoguis.py"
    sketch.write_text(MOVING_SKETCH)
    target = f"{sketch}:TwoGuis"
    shown, error = in_cell(lambda: kiln.show(target, size=(16, 16)))
    assert error is None and len(shown.params) == 2, shown.params
    assert sorted(shown.params.values()) == [10.0, 90.0]
    again, error = in_cell(lambda: kiln.show(target, params=shown.params, size=(16, 16)))
    assert error is None and np.array_equal(again.arrays[0], shown.arrays[0])
    assert centre(shown.arrays[0]) == (25, 229, 0)


# --- the code hash and reloading cover the helper modules too ---------------------------


@gpu
def test_helper_module_outside_the_sketch_folder_reloads_and_changes_the_hash(tmp_path):
    helpers = tmp_path / "libs"
    folder = tmp_path / "sketch"
    helpers.mkdir()
    folder.mkdir()
    helper = helpers / "outside_helper.py"
    helper.write_text("RGB = (255, 0, 0)\n")
    sketch = folder / "sketch.py"
    sketch.write_text(
        "import sys\nimport kiln\n"
        # a project package: importable, though not in the sketch's folder
        f"sys.path.insert(0, {str(helpers)!r})\n"
        "import outside_helper\n"
        "class S(kiln.App):\n"
        "    def draw(self):\n"
        "        kiln.background(*outside_helper.RGB)\n"
    )
    target = f"{sketch}:S"

    def render():
        frames, error = in_cell(lambda: kiln.show(target, size=(8, 8)))
        assert error is None
        return centre(frames.arrays[0]), frames.code

    red, red_code = render()
    assert red == (255, 0, 0) and red_code != hashlib.sha1(sketch.read_bytes()).hexdigest()[:12]
    assert render() == (red, red_code)  # unchanged: the same pixels and the same hash
    helper.write_text("RGB = (0, 0, 255)\n")  # same length
    blue, blue_code = render()
    assert blue == (0, 0, 255) and blue_code != red_code
    # Another sketch is not named by this one's helpers.
    other, error = in_cell(lambda: kiln.show(f"{SKETCH}:Fade", size=(8, 8)))
    assert error is None and other.code == hashlib.sha1(SKETCH.read_bytes()).hexdigest()[:12]


HOST_CALLER = """\
import json
import sys

import hostlib  # imported by the host script, so also by the worker at its start
import kiln

if __name__ == "__main__":
    codes = [kiln.show(target, size=(8, 8)).code for target in sys.argv[1:]]
    kiln.notebook.shutdown()
    print(json.dumps(codes), hostlib.VALUE)
"""


def _code_trace(tmp_path, *names):
    """The code hashes a fresh host script gets from showing sketches ``names``, in order."""
    (tmp_path / "hostlib.py").write_text("VALUE = 1\n")
    (tmp_path / "libs").mkdir(exist_ok=True)
    (tmp_path / "libs" / "outside_lib.py").write_text("OUTSIDE = 1\n")
    targets = []
    for name in ("a", "b"):
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        (folder / f"helper_{name}.py").write_text(f"NAME = {name!r}\n")
        (folder / "sketch.py").write_text(
            "import sys\nimport kiln\n"
            f"sys.path.insert(0, {str(tmp_path / 'libs')!r})\n"
            f"import hostlib\nimport outside_lib\nimport helper_{name}\n"
            "class S(kiln.App):\n    def draw(self):\n        kiln.background(1, 2, 3)\n"
        )
        targets.append(f"{folder / 'sketch.py'}:S")
    script = tmp_path / "caller.py"
    script.write_text(HOST_CALLER)
    done = subprocess.run(
        [sys.executable, str(script), *(targets["ab".index(n)] for n in names)],
        capture_output=True,
        text=True,
        timeout=120,
        env=dict(os.environ, KILN_BACKGROUND="1", KILN_CAMERA="none"),
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.splitlines()[-1].rsplit(" ", 1)[0]), targets


@gpu
def test_code_hash_does_not_depend_on_what_the_worker_rendered_before(tmp_path):
    warm_codes, targets = _code_trace(tmp_path, "a", "b", "a")
    fresh_codes, _ = _code_trace(tmp_path, "a")
    text = Path(targets[0].rpartition(":")[0]).read_bytes()
    assert warm_codes[0] != hashlib.sha1(text).hexdigest()[:12]  # helpers count
    assert warm_codes[0] != warm_codes[1]  # another sketch, another helpers
    assert warm_codes[2] == warm_codes[0]  # A again after B: the same unchanged sketch
    assert fresh_codes[0] == warm_codes[0]  # a fresh worker's A is the warm worker's A


HOST_FOLDER_SKETCH = """\
import kiln
import colour
import creatures


class Sweepy(kiln.App):
    def setup(self):
        self.gui = kiln.Gui("G")
        self.k = self.gui.slider("k", 10.0, 0.0, 250.0)
        self.pop = creatures.Mover.population(4)

    def update(self):
        creatures.K = self.k.value
        creatures.Mover.run(self.pop)

    def draw(self):
        kiln.background(int(self.pop.y[0]), colour.RED, 0)
"""

HOST_FOLDER_CALLER = """\
import json
from pathlib import Path

import colour  # the host script imports the sketch's helpers too
import creatures  # noqa: F401
import kiln

HERE = Path(__file__).parent


def pixel(frames):
    return [int(frames.arrays[0][8, 8, 0]), int(frames.arrays[0][8, 8, 1])]


if __name__ == "__main__":
    target = f"{HERE / 'sketch.py'}:Sweepy"
    first = kiln.show(target, size=(16, 16))
    (HERE / "colour.py").write_text("RED = 99\\n")
    edited = kiln.show(target, size=(16, 16))
    sheet = kiln.sweep(target, at=[0.1], size=(16, 16), k=[50.0, 200.0])
    kiln.notebook.shutdown()
    rows = [int(row[0][8, 8, 0]) for row in sheet.arrays]
    print(json.dumps([pixel(first), first.code, pixel(edited), edited.code, rows]))
"""


@gpu
def test_a_helper_the_host_script_imported_in_the_sketch_folder_reloads_and_is_hashed(tmp_path):
    (tmp_path / "sketch.py").write_text(HOST_FOLDER_SKETCH)
    (tmp_path / "creatures.py").write_text(SWEEP_HELPER_MODULE)
    (tmp_path / "colour.py").write_text("RED = 10\n")
    (tmp_path / "run.py").write_text(HOST_FOLDER_CALLER)
    done = subprocess.run(
        [sys.executable, str(tmp_path / "run.py")],
        capture_output=True,
        text=True,
        timeout=120,
        env=dict(os.environ, KILN_BACKGROUND="1", KILN_CAMERA="none"),
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    first, first_code, edited, edited_code, rows = json.loads(done.stdout.splitlines()[-1])
    assert first == [10, 10] and edited == [10, 99]  # the edited helper shows
    assert first_code != edited_code
    assert first_code != hashlib.sha1((tmp_path / "sketch.py").read_bytes()).hexdigest()[:12]
    assert rows == [50, 200]  # every sweep row has the helper class afresh


@gpu
def test_a_show_after_a_sweep_or_a_show_reads_its_helper_modules_afresh(tmp_path):
    (tmp_path / "creatures.py").write_text(SWEEP_HELPER_MODULE)
    sketch = tmp_path / "showhelper.py"
    sketch.write_text(SWEEP_HELPER_SKETCH)
    target = f"{sketch}:Sweepy"

    def red(frames):
        return int(frames.arrays[0][8, 8, 0])

    def run():
        first, error = in_cell(lambda: kiln.show(target, size=(16, 16)))
        assert error is None
        second, error = in_cell(lambda: kiln.show(target, size=(16, 16), params={"k": 200.0}))
        assert error is None
        swept, error = in_cell(lambda: kiln.sweep(target, at=[0.1], size=(16, 16), k=[120.0]))
        assert error is None
        last, error = in_cell(lambda: kiln.show(target, size=(16, 16), params={"k": 200.0}))
        assert error is None
        return [red(first), red(second), int(swept.arrays[0][0][8, 8, 0]), red(last)]

    assert run() == [10, 200, 120, 200]


@gpu
def test_an_unchanged_helper_imported_once_and_its_agent_step_reads_each_requests_value(
    tmp_path,
):
    # Each import of the helper adds a line to imports.log, so the log counts its imports.
    (tmp_path / "creatures.py").write_text(
        "from pathlib import Path\n"
        "with open(Path(__file__).with_name('imports.log'), 'a') as log:\n"
        "    log.write('imported\\n')\n" + SWEEP_HELPER_MODULE
    )
    sketch = tmp_path / "importedonce.py"
    sketch.write_text(SWEEP_HELPER_SKETCH)
    target = f"{sketch}:Sweepy"

    def red(params):
        frames, error = in_cell(lambda: kiln.show(target, size=(16, 16), params=params))
        assert error is None
        return int(frames.arrays[0][8, 8, 0])

    reds = [red({}), red({"k": 200.0}), red({"k": 120.0})]
    assert reds == [10, 200, 120]  # the step reads the value of each show
    assert (tmp_path / "imports.log").read_text().count("imported") == 1  # one import, not 3
    sheet, error = in_cell(lambda: kiln.sweep(target, at=[0.1], size=(16, 16), k=[50.0, 200.0]))
    assert error is None
    assert [int(row[0][8, 8, 0]) for row in sheet.arrays] == [50, 200]
    assert (tmp_path / "imports.log").read_text().count("imported") == 1
    (tmp_path / "creatures.py").write_text(  # an edit is imported again, and shows
        (tmp_path / "creatures.py").read_text().replace("self.y = K", "self.y = K + 1")
    )
    assert red({"k": 200.0}) == 201
    assert (tmp_path / "imports.log").read_text().count("imported") == 2


NJIT_GLOBAL_HELPER = """\
from numba import njit
from kiln import agents

F = 1.0


@njit
def scale(x):  # numba bakes the module global F when it compiles scale
    return x * F


class M(agents.Agent):
    y: float = 0.0

    def step(self):
        self.y = scale(1.0)
"""

NJIT_GLOBAL_SKETCH = """\
import kiln
import phys


class S(kiln.App):
    def setup(self):
        self.gui = kiln.Gui("G")
        self.k = self.gui.slider("k", 10.0, 0.0, 250.0)
        self.pop = phys.M.population(4)

    def update(self):
        phys.F = self.k.value
        phys.M.run(self.pop)

    def draw(self):
        kiln.background(int(self.pop.y[0]), 0, 0)
"""


@gpu
def test_an_njit_helper_of_a_kept_module_reads_each_requests_global_and_caches_it(tmp_path):
    (tmp_path / "phys.py").write_text(NJIT_GLOBAL_HELPER)
    sketch = tmp_path / "njitglobal.py"
    sketch.write_text(NJIT_GLOBAL_SKETCH)
    target = f"{sketch}:S"

    def red(k):
        frames, error = in_cell(lambda: kiln.show(target, size=(16, 16), params={"k": k}))
        assert error is None
        return int(frames.arrays[0][8, 8, 0])

    assert [red(10.0), red(200.0), red(120.0)] == [10, 200, 120]
    sheet, error = in_cell(lambda: kiln.sweep(target, at=[0.1], size=(16, 16), k=[50.0, 200.0]))
    assert error is None
    assert [int(row[0][8, 8, 0]) for row in sheet.arrays] == [50, 200]
    # A fresh worker loads the step's kernel for k=200 from numba's disk cache: the helper
    # inside it baked 200 too.
    notebook.shutdown()
    assert red(200.0) == 200


@gpu
def test_importlib_reload_of_a_kept_helper_runs_it_again(tmp_path):
    (tmp_path / "reset_h.py").write_text("SEEN = []\n")
    sketch = tmp_path / "resets.py"
    sketch.write_text(
        "import importlib\nimport kiln\nimport reset_h\n"
        "importlib.reload(reset_h)  # the sketch resets its helper's state on purpose\n"
        "assert type(reset_h.__loader__).__module__ != 'kiln.notebook', reset_h.__loader__\n"
        "reset_h.SEEN.append(1)\n"
        "class S(kiln.App):\n"
        "    def draw(self):\n"
        "        kiln.background(len(reset_h.SEEN) * 10, 0, 0)\n"
    )

    def red():
        frames, error = in_cell(lambda: kiln.show(f"{sketch}:S", size=(8, 8)))
        assert error is None, error
        return int(frames.arrays[0][4, 4, 0])

    assert [red(), red(), red()] == [10, 10, 10]


@gpu
def test_a_data_file_a_kept_helper_read_at_import_is_read_again_when_it_changes(tmp_path):
    (tmp_path / "value.txt").write_text("10")
    (tmp_path / "table.txt").write_text("30\n")
    (tmp_path / "data_h.py").write_text(
        "from pathlib import Path\nimport numpy as np\n"
        "HERE = Path(__file__).parent\n"
        "VALUE = int((HERE / 'value.txt').read_text())\n"
        "TABLE = int(np.loadtxt(HERE / 'table.txt'))  # numpy opens it its own way\n"
    )
    sketch = tmp_path / "reads.py"
    sketch.write_text(
        "import kiln\nimport data_h\nclass S(kiln.App):\n    def draw(self):\n"
        "        kiln.background(data_h.VALUE, data_h.TABLE, 0)\n"
    )

    def pixel():
        frames, error = in_cell(lambda: kiln.show(f"{sketch}:S", size=(8, 8)))
        assert error is None, error
        return [int(v) for v in frames.arrays[0][4, 4, :2]]

    assert pixel() == [10, 30]
    (tmp_path / "value.txt").write_text("20")
    assert pixel() == [20, 30]
    (tmp_path / "table.txt").write_text("40\n")
    assert pixel() == [20, 40]


@gpu
def test_a_module_a_kept_helper_got_from_import_module_counts_as_imported(tmp_path):
    (tmp_path / "dep.py").write_text("V = 10\n")
    (tmp_path / "imp_h.py").write_text("import importlib\ndep = importlib.import_module('dep')\n")
    sketch = tmp_path / "imports_dep.py"
    sketch.write_text(  # dep is loaded before imp_h's import_module gets it
        "import kiln\nimport dep\nimport imp_h\nclass S(kiln.App):\n    def draw(self):\n"
        "        kiln.background(imp_h.dep.V, 0, 0)\n"
    )

    def red():
        frames, error = in_cell(lambda: kiln.show(f"{sketch}:S", size=(8, 8)))
        assert error is None, error
        return int(frames.arrays[0][4, 4, 0])

    assert red() == 10
    (tmp_path / "dep.py").write_text("V = 20\n")
    assert red() == 20


@gpu
def test_a_helper_is_run_from_its_text_not_a_stale_pyc(tmp_path):
    helper = tmp_path / "pyc_h.py"
    helper.write_text("V = 10\n")
    py_compile.compile(str(helper))  # a .pyc for V = 10, stamped with the file's second and size
    stamp = helper.stat()
    helper.write_text("V = 20\n")  # the same size, then the same time: the .pyc still matches
    os.utime(helper, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    sketch = tmp_path / "uses_pyc.py"
    sketch.write_text(
        "import kiln\nimport pyc_h\nclass S(kiln.App):\n    def draw(self):\n"
        "        kiln.background(pyc_h.V, 0, 0)\n"
    )
    frames, error = in_cell(lambda: kiln.show(f"{sketch}:S", size=(8, 8)))
    assert error is None, error
    assert int(frames.arrays[0][4, 4, 0]) == 20


def _pickled_importer(folder, module):
    """A class made in this test (so pickled by value) whose setup imports ``module`` from
    ``folder``, a sketch folder of the worker's."""

    class Pickled(kiln.App):
        def setup(self):
            import importlib
            import sys

            sys.path.insert(0, folder)
            importlib.import_module(module)

        def draw(self):
            kiln.background(1, 2, 3)

    return Pickled


@gpu
def test_a_pickled_targets_hash_does_not_depend_on_the_path_sketch_rendered_between(tmp_path):
    pytest.importorskip("cloudpickle")
    folder = tmp_path / "x"
    folder.mkdir()
    (folder / "pickled_neighbour_x.py").write_text("VALUE = 1\n")
    sketch = folder / "sketch.py"
    sketch.write_text(
        "import kiln\nclass S(kiln.App):\n    def draw(self):\n        kiln.background(1, 2, 3)\n"
    )
    pickled = _pickled_importer(str(folder), "pickled_neighbour_x")

    def code(target):
        frames, error = in_cell(lambda: kiln.show(target, size=(8, 8)))
        assert error is None
        return frames.code

    p1 = code(pickled)
    code(f"{sketch}:S")  # a path sketch in the folder the pickle imports from
    p2 = code(pickled)
    assert p1 == p2 != notebook._target(pickled)["code"]  # equal, and the helper counts


SWEEP_HELPER_SKETCH = """\
import kiln
import creatures


class Sweepy(kiln.App):
    def setup(self):
        self.gui = kiln.Gui("G")
        self.k = self.gui.slider("k", 10.0, 0.0, 250.0)
        self.pop = creatures.Mover.population(4)

    def update(self):
        creatures.K = self.k.value
        creatures.Mover.run(self.pop)

    def draw(self):
        kiln.background(int(self.pop.y[0]), 0, 0)
"""

SWEEP_HELPER_MODULE = """\
from kiln import agents

K = 0.0  # the step reads this module global; the sketch's update copies the slider into it


class Mover(agents.Agent):
    y: float = 0.0

    def step(self):
        self.y = K
"""


@gpu
@pytest.mark.parametrize("worker_is_warm", [False, True])
def test_sweep_reloads_a_helper_module_for_every_row_on_a_cold_and_a_warm_worker(
    tmp_path, worker_is_warm
):
    (tmp_path / "creatures.py").write_text(SWEEP_HELPER_MODULE)
    sketch = tmp_path / "sweephelper.py"
    sketch.write_text(SWEEP_HELPER_SKETCH)
    target = f"{sketch}:Sweepy"
    notebook.shutdown()  # a new worker, whose first request is the one under test
    if worker_is_warm:
        _, error = in_cell(lambda: kiln.show(target, size=(16, 16)))
        assert error is None
    sheet, error = in_cell(lambda: kiln.sweep(target, at=[0.1], size=(16, 16), k=[50.0, 200.0]))
    assert error is None
    assert [int(row[0][8, 8, 0]) for row in sheet.arrays] == [50, 200]


def _host_script(tmp_path, script, *args, **env):
    """Runs the host script ``script`` in ``tmp_path``; returns the JSON on its last line."""
    path = tmp_path / "host.py"
    path.write_text(script)
    done = subprocess.run(
        [sys.executable, str(path), *args],
        capture_output=True,
        text=True,
        timeout=120,
        env=dict(os.environ, KILN_BACKGROUND="1", KILN_CAMERA="none", **env),
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.splitlines()[-1])


OUTSIDE_PACKAGE_SKETCH = SWEEP_HELPER_SKETCH.replace("creatures", "faunaext")

OUTSIDE_PACKAGE_HOST = """\
import json
import sys
from pathlib import Path

import kiln

if sys.argv[1] == "host":
    import faunaext  # noqa: F401  # the host script imports the project package too

if __name__ == "__main__":
    target = f"{Path(__file__).parent / 'scene' / 'sketch.py'}:Sweepy"
    out = []
    for warm in (False, True):
        if warm:
            kiln.show(target, size=(16, 16))
        sheet = kiln.sweep(target, at=[0.1], size=(16, 16), k=[50.0, 200.0])
        out.append([[int(row[0][8, 8, 0]) for row in sheet.arrays], sheet.code])
    kiln.notebook.shutdown()
    print(json.dumps(out))
"""


@gpu
def test_host_outside_package(tmp_path):
    """A project package on PYTHONPATH that the host script also imports reloads per sweep row
    and is hashed as if the host had not imported it."""
    (tmp_path / "lib" / "faunaext").mkdir(parents=True)
    (tmp_path / "lib" / "faunaext" / "__init__.py").write_text(SWEEP_HELPER_MODULE)
    (tmp_path / "scene").mkdir()
    (tmp_path / "scene" / "sketch.py").write_text(OUTSIDE_PACKAGE_SKETCH)
    lib = str(tmp_path / "lib")
    plain = _host_script(tmp_path, OUTSIDE_PACKAGE_HOST, "plain", PYTHONPATH=lib)
    host = _host_script(tmp_path, OUTSIDE_PACKAGE_HOST, "host", PYTHONPATH=lib)
    assert [rows for rows, _ in plain] == [[50, 200], [50, 200]]
    assert [rows for rows, _ in host] == [[50, 200], [50, 200]]  # cold and warm
    assert host == plain  # the same code hash, with or without the host's import


BY_REFERENCE_HOST = """\
import json
from pathlib import Path

import kiln
from sketch import Sweepy  # the host script imports the sketch's class; it is pickled by reference


def rows(sheet):
    return [int(row[0][8, 8, 0]) for row in sheet.arrays]


if __name__ == "__main__":
    cold = rows(kiln.sweep(Sweepy, at=[0.1], size=(16, 16), k=[50.0, 200.0]))
    kiln.show(Sweepy, size=(16, 16))
    warm = rows(kiln.sweep(Sweepy, at=[0.1], size=(16, 16), k=[50.0, 200.0]))
    helper = Path(__file__).with_name("creatures.py")  # an edit of its helper reaches the render
    helper.write_text(helper.read_text().replace("self.y = K", "self.y = K + 1"))
    edited = int(kiln.show(Sweepy, size=(16, 16), params={"k": 200.0}).arrays[0][8, 8, 0])
    kiln.notebook.shutdown()
    print(json.dumps([cold, warm, edited]))
"""


@gpu
def test_pickled_by_reference(tmp_path):
    """A class the host script imported (so pickled by reference) sweeps per row, cold and
    after a warm show, and a helper edit reaches it."""
    pytest.importorskip("cloudpickle")
    (tmp_path / "sketch.py").write_text(SWEEP_HELPER_SKETCH)
    (tmp_path / "creatures.py").write_text(SWEEP_HELPER_MODULE)
    assert _host_script(tmp_path, BY_REFERENCE_HOST) == [[50, 200], [50, 200], 201]


NAME_CLASH_HOST = """\
import json
import sys
from pathlib import Path

import kiln

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "proj"))
import creatures  # noqa: E402,F401  # the host imports one of the two creatures.py

if __name__ == "__main__":
    pixels = [
        int(kiln.show(f"{HERE / folder / 'sketch.py'}:S", size=(16, 16)).arrays[0][8, 8, 0])
        for folder in ("proj", "other", "proj")
    ]
    kiln.notebook.shutdown()
    print(json.dumps(pixels))
"""


@gpu
def test_name_clash(tmp_path):
    """Two sketches that each have a creatures.py do not share one through the host."""
    for folder, who in (("proj", 1), ("other", 77)):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "creatures.py").write_text(f"WHO = {who}\n")
        (tmp_path / folder / "sketch.py").write_text(
            "import kiln\nimport creatures\n"
            "class S(kiln.App):\n"
            "    def draw(self):\n        kiln.background(creatures.WHO, 0, 0)\n"
        )
    assert _host_script(tmp_path, NAME_CLASH_HOST) == [1, 77, 1]


# --- a window closes in order when the caller goes away -------------------------------------


def marker_sketch(tmp_path):
    """A sketch whose ``exit`` writes a marker file; returns (target, marker)."""
    marker = tmp_path / "exit_marker.txt"
    sketch = tmp_path / "marker_sketch.py"
    sketch.write_text(
        "import pathlib\nimport kiln\n"
        "class Sketch(kiln.App):\n"
        "    def draw(self):\n        kiln.circle(20, 20, 5)\n"
        "    def exit(self):\n"
        f"        pathlib.Path({str(marker)!r}).write_text('App.exit ran')\n"
    )
    return f"{sketch}:Sketch", marker


@gpu
def test_sigterm_closes_a_launched_window_through_app_exit(tmp_path):
    target, marker = marker_sketch(tmp_path)
    window, error = in_cell(lambda: kiln.launch(target, size=(64, 48)))
    assert error is None and window.alive
    try:
        window._process.terminate()  # what multiprocessing does to a daemon child at exit
        window._process.join(15)
        assert window._process.exitcode == 0 and marker.read_text() == "App.exit ran"
    finally:
        window.stop()


LAUNCH_AND_RETURN = """\
import sys
import kiln


def main():
    window = kiln.launch(sys.argv[1], size=(64, 48))
    print("alive", window.alive, flush=True)  # then returns, without kiln.notebook.shutdown()


if __name__ == "__main__":
    main()
"""


@gpu
def test_sigterm_at_exit_a_caller_that_returns_without_shutdown_still_closes_the_window(tmp_path):
    target, marker = marker_sketch(tmp_path)
    script = tmp_path / "caller.py"
    script.write_text(LAUNCH_AND_RETURN)
    env = dict(os.environ, KILN_BACKGROUND="1")
    done = subprocess.run(
        [sys.executable, str(script), target],
        capture_output=True,
        text=True,
        timeout=90,
        env=env,
    )
    assert done.returncode == 0 and "alive True" in done.stdout, done.stderr[-2000:]
    assert marker.read_text() == "App.exit ran"


def test_link_send_to_a_caller_that_is_gone_never_raises():
    from kiln import _notebook_ipc

    here, there = multiprocessing.Pipe()
    there.close()  # the caller is gone: a send raises OSError
    link = _notebook_ipc._Link(here, {}, {"seed": None}, [])
    link.send({"kind": "changed"})  # no window is open: kiln.exit() would raise RuntimeError
    errors = []
    thread = threading.Thread(target=lambda: _call(link, errors))
    thread.start()
    thread.join(10)
    assert errors == []


def _call(link, errors):
    try:
        link.send({"kind": "changed"})
    except BaseException as error:
        errors.append(error)
