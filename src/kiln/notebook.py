"""Design a sketch from a notebook-style dialog: render frames inline with ``kiln.show``.

A Kiln window must be created on a process's main thread on macOS, and a dialog runs its
cells on worker threads. So the rendering happens in a separate worker process, started on
first use and kept warm (Kiln, Numba and the GL context are loaded once), and the calling
thread waits on a pipe. ``kiln.notebook`` is not imported by ``import kiln``; ``kiln.show``
loads it on first use.

A request is a dict with a ``kind``; the worker answers each one with a matching ``id``.
"""

import base64
import importlib.util
import io
import math
import multiprocessing
import os
import signal
import sys
import threading
import wave
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

# The worker's environment: no camera, no focus-stealing windows, no audio device.
_WORKER_ENV = {"KILN_CAMERA": "none", "KILN_BACKGROUND": "1", "KILN_AUDIO": "offline"}
# Waits poll the pipe in steps this long, so a KeyboardInterrupt raised into the calling
# thread (a dialog's Stop) lands within a step.
_POLL = 0.1

Target = str | Callable[[], object]


class NotebookError(RuntimeError):
    """The render worker failed; the message is the worker's."""


@dataclass
class Frames:
    """Rendered frames, shown inline as one horizontal strip.

    Attributes:
        arrays: One (h, w, 4) uint8 RGBA array per frame, top row first.
        t: The time of each frame, in seconds.
        params: The sketch's parameter values (not recorded yet).
        seed: The random seed (not recorded yet).
    """

    arrays: list[np.ndarray]
    t: list[float]
    params: dict | None = None
    seed: int | None = None

    def _repr_png_(self) -> bytes:
        return _png(np.concatenate(self.arrays, axis=1))


@dataclass
class Sweep:
    """Frames of one parameter swept over values, shown inline as a labelled contact sheet.

    One row per value and one column per time, each cell labelled with the value (and the
    time, when there are several).

    Attributes:
        param: The swept parameter's name.
        values: The values it was set to, one row each.
        t: The time of each column, in seconds.
        arrays: ``arrays[row][column]``, an (h, w, 4) uint8 RGBA array.
        params: The sketch's parameter values (not recorded yet).
        seed: The random seed (not recorded yet).
    """

    param: str
    values: list
    t: list[float]
    arrays: list[list[np.ndarray]]
    params: dict | None = None
    seed: int | None = None

    def _repr_png_(self) -> bytes:
        from PIL import Image, ImageDraw, ImageFont

        font = ImageFont.load_default(size=12)
        band, gap = 18, 4
        height, width = self.arrays[0][0].shape[:2]
        cell = (width + gap, height + band + gap)
        sheet = Image.new("RGBA", (cell[0] * len(self.t), cell[1] * len(self.values)), "#202020")
        draw = ImageDraw.Draw(sheet)
        for row, (value, images) in enumerate(zip(self.values, self.arrays, strict=True)):
            for column, (t, pixels) in enumerate(zip(self.t, images, strict=True)):
                label = f"{self.param} = {_format(value)}"
                if len(self.t) > 1:
                    label += f"   t = {t:g} s"
                x, y = column * cell[0], row * cell[1]
                draw.text((x + 3, y + 2), label, fill="white", font=font)
                sheet.paste(Image.fromarray(pixels), (x, y + band))
        out = io.BytesIO()
        sheet.save(out, "PNG")
        return out.getvalue()


@dataclass
class Sound:
    """Rendered sound, played inline.

    Attributes:
        samples: A (frames, channels) float32 array.
        rate: The sample rate, in Hz.
        params: The sketch's parameter values (not recorded yet).
        seed: The random seed (not recorded yet).
    """

    samples: np.ndarray
    rate: int
    params: dict | None = None
    seed: int | None = None

    def _repr_audio_wav_(self) -> str:
        """A base64 16-bit WAV file, which Dandelion's kernel plays."""
        pcm = (np.clip(self.samples, -1.0, 1.0) * 32767).astype("<i2")
        out = io.BytesIO()
        with wave.open(out, "wb") as file:
            file.setnchannels(pcm.shape[1])
            file.setsampwidth(2)
            file.setframerate(self.rate)
            file.writeframes(pcm.tobytes())
        return base64.b64encode(out.getvalue()).decode("ascii")


def _png(pixels: np.ndarray) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(pixels).save(out, "PNG")
    return out.getvalue()


def _format(value: object) -> str:
    return (
        f"{value:g}"
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else str(value)
    )


# --- the worker process -----------------------------------------------------------------


def _load_target(target: tuple[str, object]) -> Callable[[], object]:
    """The factory a request names: ``("path", "file.py:name")`` or ``("pickle", bytes)``."""
    route, value = target
    if route == "pickle":
        import cloudpickle

        return cloudpickle.loads(value)
    path, _, name = value.rpartition(":")
    folder = str(Path(path).parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)  # a sketch imports its neighbours
    spec = importlib.util.spec_from_file_location(f"_kiln_sketch_{abs(hash(path))}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


def _render(request: dict, indices: list[int], app: object) -> list[np.ndarray]:
    """Runs ``app`` under the pinned clock and returns the frames at ``indices``, in order."""
    from kiln.testing import pinned_clock, render_frames

    wanted = set(indices)
    got: dict[int, np.ndarray] = {}
    count = 0

    def keep(pixels: np.ndarray) -> None:
        nonlocal count
        if count in wanted:
            got[count] = pixels.copy()
        count += 1

    with pinned_clock(request["fps"]):
        render_frames(app, frames=max(wanted) + 1, size=request["size"], on_frame=keep)
    return [got[index] for index in indices]


def _show(request: dict) -> dict:
    factory = _load_target(request["target"])
    return {"arrays": _render(request, request["indices"], factory())}


def _parameters(app: object) -> dict:
    """The Parameters an app holds, by path: those of its Guis and any it holds directly."""
    from kiln.gui import Gui, Parameter

    found = {}
    for value in vars(app).values():
        if isinstance(value, Gui):
            for path, parameter in value._saved():
                found.setdefault(path, parameter)
        elif isinstance(value, Parameter):
            found.setdefault(value.path, value)
    return found


def _set_parameter(app: object, name: str, value: object, required: bool) -> None:
    """Sets the Parameter ``name`` (its path, or its name when that is unique) to ``value``."""
    found = _parameters(app)
    matches = [found[name]] if name in found else [p for p in found.values() if p.name == name]
    if len(matches) != 1:
        if not required:
            return  # the sketch makes its Parameters in setup
        kind = "has no" if not matches else "has several"
        raise ValueError(
            f"the sketch {kind} parameter {name!r}; it has {sorted(found) or 'none'} "
            "(keep a kiln.Gui or Parameter on the app, as self.gui = kiln.Gui(...))"
        )
    parameter = matches[0]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        low, high = parameter.min, parameter.max
        if (low is not None and value < low) or (high is not None and value > high):
            raise ValueError(f"{name} = {value} is outside its range [{low}, {high}]")
    parameter.value = value


def _sweep(request: dict) -> dict:
    factory = _load_target(request["target"])
    name = request["param"]
    rows = []
    for value in request["values"]:
        app = factory()  # a new app per value: each row starts from the sketch's own setup
        setup = app.setup

        def set_up(app=app, setup=setup, value=value) -> None:
            _set_parameter(app, name, value, required=False)  # before setup, if already made
            setup()
            _set_parameter(app, name, value, required=True)

        app.setup = set_up
        rows.append(_render(request, request["indices"], app))
    return {"arrays": rows}


def _listen(request: dict) -> dict:
    from kiln.sound import offline
    from kiln.sound._shared import H_SR, block
    from kiln.testing import pinned_clock, render_frames

    factory = _load_target(request["target"])
    fps, seconds = request["fps"], request["seconds"]
    offline._reset()  # every listen starts from silence at sample 0
    chunks = []
    with pinned_clock(fps), offline.rendering():
        render_frames(
            factory(),
            frames=math.ceil(seconds * fps),
            size=(64, 64),
            on_frame=lambda _: chunks.append(offline.render(1 / fps)),
        )
    rate = int(block[H_SR])
    return {"samples": np.concatenate(chunks)[: round(seconds * rate)], "rate": rate}


_HANDLERS = {"show": _show, "sweep": _sweep, "listen": _listen}


def _worker_main(conn: Connection) -> None:
    """The worker's main thread: answers requests until told to stop or the pipe closes."""
    os.environ.update(_WORKER_ENV)
    import kiln.testing  # noqa: F401  # load Kiln before the first request

    conn.send({"id": None, "ok": True})
    while True:
        request = None
        try:
            request = conn.recv()
            if request is None:
                return
            reply = {"id": request["id"], "ok": True, **_HANDLERS[request["kind"]](request)}
        except EOFError:
            return
        except KeyboardInterrupt:
            # The caller was interrupted: it sends SIGINT to cancel a render in progress.
            # An idle worker has nothing to cancel; both carry on.
            if request is None:
                continue
            reply = {"id": request["id"], "ok": False, "error": "interrupted"}
        except Exception as error:
            reply = {"id": request["id"] if request else None, "ok": False}
            reply["error"] = f"{type(error).__name__}: {error}"
        try:
            conn.send(reply)
        except KeyboardInterrupt:
            continue


# --- the caller's side ------------------------------------------------------------------


class _Worker:
    """The warm worker process and the pipe to it. One request at a time."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.process: multiprocessing.process.BaseProcess | None = None
        self.conn: Connection | None = None
        self.next_id = 0
        self.abandoned: set[int] = set()  # interrupted requests whose replies are still due

    def _start(self) -> None:
        context = multiprocessing.get_context("spawn")
        self.conn, child = context.Pipe()
        self.process = context.Process(target=_worker_main, args=(child,), daemon=True)
        self.process.start()
        child.close()
        self.abandoned.clear()
        self._wait(None)  # its ready message

    def _wait(self, request_id: int | None) -> dict:
        """Waits for the reply to ``request_id``, dropping the replies of abandoned requests."""
        while True:
            while not self.conn.poll(_POLL):
                if not self.process.is_alive():
                    self.stop()
                    raise NotebookError("the render worker died; the next call restarts it")
            try:
                reply = self.conn.recv()
            except EOFError:
                self.stop()
                raise NotebookError("the render worker died; the next call restarts it") from None
            if reply["id"] in self.abandoned:
                self.abandoned.discard(reply["id"])
            elif reply["id"] == request_id:
                return reply

    def ask(self, kind: str, **fields) -> dict:
        while not self.lock.acquire(timeout=_POLL):  # another cell holds the worker
            pass
        try:
            if self.process is None or not self.process.is_alive():
                self.stop()
                self._start()
            self.next_id += 1
            request_id = self.next_id
            try:
                self.conn.send({"id": request_id, "kind": kind, **fields})
                reply = self._wait(request_id)
            except KeyboardInterrupt:
                # Cancel the render in progress; the worker stays warm and its late reply
                # is dropped by the next call.
                self.abandoned.add(request_id)
                if self.process is not None and self.process.pid is not None:
                    os.kill(self.process.pid, signal.SIGINT)
                raise
            if not reply["ok"]:
                raise NotebookError(reply["error"])
            return reply
        finally:
            self.lock.release()

    def stop(self) -> None:
        """Ends the worker (the next call starts a new one)."""
        process, conn, self.process, self.conn = self.process, self.conn, None, None
        if conn is not None:
            try:
                conn.send(None)
            except (OSError, ValueError):
                pass
            conn.close()
        if process is not None:
            process.join(1.0)
            if process.is_alive():
                process.terminate()
                process.join(1.0)
            if process.is_alive():
                process.kill()
                process.join()


_worker = _Worker()


def shutdown() -> None:
    """Ends the render worker. The next ``kiln.show`` starts a new one."""
    with _worker.lock:
        _worker.stop()


def _target(target: Target) -> tuple[str, object]:
    """What a request carries for ``target``: an absolute ``file.py:name`` or a pickle."""
    if isinstance(target, str):
        path, colon, name = target.rpartition(":")
        if not colon or not path or not name:
            raise ValueError(f"a target string is 'path/to/sketch.py:factory', got {target!r}")
        return "path", f"{Path(path).resolve()}:{name}"
    if not callable(target):
        raise TypeError(f"target is a 'file.py:factory' string or a callable, got {target!r}")
    try:
        import cloudpickle
    except ImportError as error:
        raise ImportError(
            "kiln.show sends a class or function to its render worker with cloudpickle: "
            "pip install 'kiln-gl[notebook]'"
        ) from error
    return "pickle", cloudpickle.dumps(target)


def _check_times(
    at: list[float] | None, frames: int | None, size: tuple[int, int], fps: float
) -> tuple[list[float], list[int], tuple[int, int]]:
    """Checks show's and sweep's arguments. Returns the times, their frame indices and the size."""
    if at is not None and frames is not None:
        raise ValueError("give at or frames, not both")
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError(f"fps is a finite number above 0, got {fps!r}")
    if at is None:
        count = 1 if frames is None else frames
        if count < 1:
            raise ValueError(f"frames is at least 1, got {frames!r}")
        times = [index / fps for index in range(count)]
    else:
        times = [float(t) for t in at]
        if not times or not all(math.isfinite(t) and t >= 0 for t in times):
            raise ValueError(f"at is a list of times in seconds, 0 or more, got {at!r}")
    if len(size) != 2 or min(size) < 1:
        raise ValueError(f"size is (width, height) above 0, got {size!r}")
    return times, [round(t * fps) for t in times], (int(size[0]), int(size[1]))


def show(
    target: Target,
    *,
    at: list[float] | None = None,
    frames: int | None = None,
    size: tuple[int, int] = (320, 240),
    fps: float = 60,
) -> Frames:
    """Renders frames of a sketch in the warm worker process and returns them as ``Frames``.

    The last expression of a cell shows the frames inline. The clock is pinned (see
    ``kiln.testing.pinned_clock``), so the same call gives the same pixels. The first call
    starts the worker, about 2 s; later ones take well under a second.

    Args:
        target: A ``"path/to/sketch.py:factory"`` string, where ``factory`` is an App
            class or a function returning an App, or such a class or function itself
            (sent to the worker with cloudpickle, from the ``notebook`` extra).
        at: The times, in seconds, to render a frame at.
        frames: Instead of ``at``, the number of frames to render, from the first one
            on (the frames at ``0``, ``1 / fps``, ...). One frame when neither is given.
        size: The window size in points, (width, height).
        fps: The pinned frames per second; a time in ``at`` rounds to the nearest frame.

    Returns:
        The frames, one per time in ``at`` (or per frame).

    Raises:
        ValueError: Both ``at`` and ``frames`` are given, a time is negative or not finite,
            or ``frames``, ``size`` or ``fps`` is not above 0.
        NotebookError: The worker failed to load the sketch or render it; the message is
            the worker's.
        KeyboardInterrupt: Raised into the calling thread while it waits (a dialog's Stop);
            the render is cancelled and the worker stays usable.
    """
    times, indices, size = _check_times(at, frames, size, fps)
    reply = _worker.ask("show", target=_target(target), indices=indices, size=size, fps=fps)
    return Frames(reply["arrays"], times)


def sweep(
    target: Target,
    *,
    at: list[float],
    size: tuple[int, int] = (320, 240),
    fps: float = 60,
    **param: list,
) -> Sweep:
    """Renders a sketch once per value of one of its parameters, as a labelled contact sheet.

    ``kiln.sweep("sketch.py:Fauna", at=[0.15, 0.35, 0.6], bend=[0, 0.5, 1])`` renders a
    row per value of ``bend`` and a column per time. Each value is set on the sketch's
    ``kiln.gui.Parameter`` of that name (or path, ``"Flow/speed"``, passed as
    ``**{"Flow/speed": [...]}``) with a new app per row, so every row starts from the
    sketch's own setup. The Parameters are found on the app: keep a ``kiln.Gui`` (or a
    ``Parameter``) as an attribute, as ``self.gui = kiln.Gui(...)``. The sketch has to read
    its Parameters live (as the Gui does), since the value is set right after ``setup``.
    A sketch parameter named ``at``, ``size``, ``fps`` or ``target`` can't be swept.

    Args:
        target: As for ``kiln.show``.
        at: The times, in seconds, to render a frame at: one column each.
        size: The window size in points, (width, height).
        fps: The pinned frames per second.
        **param: The parameter and its values, as ``bend=[0, 0.5, 1]``.

    Returns:
        The contact sheet, with ``.arrays[row][column]``.

    Raises:
        ValueError: Not exactly one parameter with at least one value, a bad ``at``,
            ``size`` or ``fps``, the sketch has no such parameter (the message lists the
            ones it has), or a number is outside the parameter's range.
        NotebookError: The worker failed; the message is the worker's.
        KeyboardInterrupt: As for ``kiln.show``.
    """
    if len(param) != 1:
        raise ValueError(f"sweep one parameter, as bend=[0, 0.5, 1]; got {sorted(param) or 'none'}")
    ((name, values),) = param.items()
    values = list(values)
    if not values:
        raise ValueError(f"no values to sweep {name!r} over")
    times, indices, size = _check_times(at, None, size, fps)
    reply = _worker.ask(
        "sweep",
        target=_target(target),
        param=name,
        values=values,
        indices=indices,
        size=size,
        fps=fps,
    )
    return Sweep(name, values, times, reply["arrays"])


def listen(target: Target, *, seconds: float = 2.0, fps: float = 60) -> Sound:
    """Renders a sketch's sound offline, in the warm worker, and returns it to play inline.

    The sketch runs under the pinned clock for ``seconds``, and the sound it makes (notes
    it plays in ``setup`` or ``update``, a running ``Sequencer``) is rendered frame by
    frame with ``kiln.sound.offline.render``, no audio device opened. Every listen starts
    from silence.

    Args:
        target: As for ``kiln.show``.
        seconds: How much sound to render.
        fps: The pinned frames per second the sketch runs at.

    Returns:
        The sound, with ``.samples`` and ``.rate``.

    Raises:
        ValueError: ``seconds`` or ``fps`` is not above 0.
        NotebookError: The worker failed; the message is the worker's.
        KeyboardInterrupt: As for ``kiln.show``.
    """
    if not (math.isfinite(seconds) and seconds > 0):
        raise ValueError(f"seconds is a finite number above 0, got {seconds!r}")
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError(f"fps is a finite number above 0, got {fps!r}")
    reply = _worker.ask("listen", target=_target(target), seconds=float(seconds), fps=fps)
    return Sound(reply["samples"], reply["rate"])


__all__ = ["Frames", "NotebookError", "Sound", "Sweep", "listen", "show", "shutdown", "sweep"]
