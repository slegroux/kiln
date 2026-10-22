"""kiln.show, sweep and listen: frames and sound rendered by the warm worker process, called
as a dialog's cell calls them (from a non-main thread)."""

import base64
import ctypes
import io
import sys
import threading
import time
import types
import wave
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
    assert Image.open(io.BytesIO(png)).size == (128, 48)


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
    assert image.size[0] >= 2 * 48 and image.size[1] > 3 * 32  # cells plus their label bands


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
