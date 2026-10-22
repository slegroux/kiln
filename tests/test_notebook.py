"""kiln.show: frames rendered by the warm worker process, called as a dialog's cell calls it."""

import ctypes
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import kiln
from kiln import notebook

pytestmark = pytest.mark.gpu

SKETCH = Path(__file__).parent / "_notebook_sketch.py"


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


def test_show_from_a_thread_returns_frames_and_a_png_strip():
    frames, error = in_cell(lambda: kiln.show(f"{SKETCH}:Fade", at=[0, 0.5], size=(64, 48)))
    assert error is None
    assert len(frames.arrays) == 2 and frames.t == [0.0, 0.5]
    assert all(a.shape == (48, 64, 4) and a.dtype == np.uint8 for a in frames.arrays)
    # The sketch fades with the pinned clock: frame at 0.5 s is brighter than at 0 s.
    assert frames.arrays[1][..., 0].mean() > frames.arrays[0][..., 0].mean() + 50
    png = frames._repr_png_()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    import io

    from PIL import Image

    assert Image.open(io.BytesIO(png)).size == (128, 48)


def test_show_a_callable_through_cloudpickle():
    pytest.importorskip("cloudpickle")
    ns = {"__name__": "__cell__"}
    source = (
        "import kiln\nclass Cell(kiln.App):\n"
        "    def draw(self):\n        kiln.background(255, 0, 0)\n"
    )
    exec(source, ns)
    frames, error = in_cell(lambda: kiln.show(ns["Cell"], frames=2, size=(16, 16)))
    assert error is None
    assert len(frames.arrays) == 2 and tuple(frames.arrays[0][0, 0]) == (255, 0, 0, 255)


def test_show_error_raises_the_workers_message():
    _, error = in_cell(lambda: kiln.show(f"{SKETCH}:Missing", size=(16, 16)))
    assert isinstance(error, notebook.NotebookError)
    assert "Missing" in str(error)


def test_show_keyboard_interrupt_stops_the_wait_and_keeps_the_worker():
    result = {}

    def cell():
        try:
            kiln.show(f"{SKETCH}:Fade", at=[600], size=(64, 48))  # 36,000 frames
        except KeyboardInterrupt:
            result["stopped"] = time.perf_counter()

    thread = threading.Thread(target=cell)
    thread.start()
    time.sleep(0.5)  # the render is under way
    asked = time.perf_counter()
    ctypes.pythonapi.PyThreadState_SetAsyncExc(
        ctypes.c_ulong(thread.ident), ctypes.py_object(KeyboardInterrupt)
    )
    thread.join(5)
    assert not thread.is_alive()
    assert result["stopped"] - asked < 1.0
    frames, error = in_cell(lambda: kiln.show(f"{SKETCH}:Fade", at=[0], size=(16, 16)))
    assert error is None and len(frames.arrays) == 1


def test_show_checks_its_arguments():
    with pytest.raises(ValueError, match="not both"):
        kiln.show(f"{SKETCH}:Fade", at=[0], frames=1)
    with pytest.raises(ValueError, match="times"):
        kiln.show(f"{SKETCH}:Fade", at=[-1])


def test_sweep_sets_the_parameter_per_row_and_labels_the_sheet():
    sheet, error = in_cell(
        lambda: kiln.sweep(f"{SKETCH}:Tuned", level=[0, 0.5, 1], at=[0, 0.1], size=(48, 32))
    )
    assert error is None
    assert (len(sheet.arrays), len(sheet.arrays[0])) == (3, 2) and sheet.values == [0, 0.5, 1]
    reds = [row[0][0, 0, 0] for row in sheet.arrays]
    assert reds[0] == 0 and 120 < reds[1] < 135 and reds[2] == 255
    import io

    from PIL import Image

    image = Image.open(io.BytesIO(sheet._repr_png_()))
    assert image.size[0] >= 2 * 48 and image.size[1] > 3 * 32  # cells plus their label bands


def test_sweep_unknown_parameter_and_range_raise_clearly():
    _, error = in_cell(lambda: kiln.sweep(f"{SKETCH}:Tuned", levl=[0, 1], at=[0], size=(16, 16)))
    assert isinstance(error, notebook.NotebookError)
    assert "levl" in str(error) and "level" in str(error)
    _, error = in_cell(lambda: kiln.sweep(f"{SKETCH}:Tuned", level=[2], at=[0], size=(16, 16)))
    assert isinstance(error, notebook.NotebookError) and "outside its range" in str(error)
    with pytest.raises(ValueError, match="one parameter"):
        kiln.sweep(f"{SKETCH}:Tuned", at=[0])


def test_listen_returns_a_wav_of_the_length_and_a_nonzero_level():
    sound, error = in_cell(lambda: kiln.listen(f"{SKETCH}:Beep", seconds=0.5))
    assert error is None
    assert sound.samples.shape == (sound.rate // 2, 2) and np.abs(sound.samples).max() > 0.01
    import base64
    import io
    import wave

    with wave.open(io.BytesIO(base64.b64decode(sound._repr_audio_wav_()))) as file:
        assert file.getnframes() == sound.rate // 2 and file.getframerate() == sound.rate
