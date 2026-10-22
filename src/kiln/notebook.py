"""Design a sketch from a notebook-style dialog: render frames inline with ``kiln.show``.

A Kiln window must be created on a process's main thread on macOS, and a dialog runs its
cells on worker threads. So the rendering happens in a separate worker process, started on
first use and kept warm (Kiln, Numba and the GL context are loaded once). ``kiln.notebook``
is not imported by ``import kiln``; ``kiln.show``, ``kiln.sweep`` and ``kiln.listen`` load
it on first use.

How the two sides talk:

- A request is a dict with a ``kind`` (a handler in ``_HANDLERS``) and an ``id``; the worker
  answers each with a reply carrying the same ``id``. One request runs at a time.
- The worker's main thread renders; a second thread reads the pipe. The caller's thread
  waits on a queue a reader thread fills, in steps of 0.1 s, so a KeyboardInterrupt raised
  into it (a dialog's Stop) lands within a step, and never between the halves of a message.
- Stop cancels cooperatively: the caller sends ``{"kind": "cancel", "id": ...}`` and the
  worker's render stops at its next frame. The worker stays warm. A worker that does not
  answer within a few seconds of a cancel, or dies, is replaced by the next call.

Known limits: a sketch's own folder goes on the worker's ``sys.path`` and the sketch file is
re-run on every call, but the modules it imports from there are not reloaded until the
worker restarts (item 7 of the kiln-dandelion plan revisits this). The host script that
starts the worker is imported again in it, so it needs an ``if __name__ == "__main__"``
guard.
"""

import base64
import hashlib
import importlib.util
import io
import math
import multiprocessing
import numbers
import os
import queue
import signal
import sys
import threading
import time
import traceback
import wave
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any

import numpy as np

from kiln.app import App

# The worker's environment: no camera, no focus-stealing windows, no audio device.
_WORKER_ENV = {"KILN_CAMERA": "none", "KILN_BACKGROUND": "1", "KILN_AUDIO": "offline"}
# Waits poll the pipe in steps this long, so a KeyboardInterrupt raised into the calling
# thread (a dialog's Stop) lands within a step.
_POLL = 0.1
# How long a cancelled render may take to answer before the next call replaces the worker.
_SETTLE = 3.0

Target = str | Callable[[], object]


class NotebookError(RuntimeError):
    """The render worker failed, died or could not start; the message says why."""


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
    number = isinstance(value, numbers.Real) and not isinstance(value, bool)
    return f"{value:g}" if number else str(value)


# --- the worker process -----------------------------------------------------------------


class _Cancelled(BaseException):
    """Raised in a render the caller cancelled (a BaseException, so a sketch can't swallow it)."""


class _Cancel:
    """The cancel requests the worker's reader thread has seen, checked by the render."""

    def __init__(self) -> None:
        self.ids: set[int] = set()
        self.current: int | None = None
        self.closed = threading.Event()  # the caller is gone

    def check(self) -> None:
        if self.current in self.ids or self.closed.is_set():
            raise _Cancelled


_cancel = _Cancel()


def _load_target(target: dict[str, Any]) -> Callable[[], App]:
    """The factory a request names: ``{"path", "name"}`` or ``{"pickle"}``."""
    if "pickle" in target:
        import cloudpickle  # pyright: ignore[reportMissingImports]

        return cloudpickle.loads(target["pickle"])
    path, name = target["path"], target["name"]
    folder = str(Path(path).parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)  # a sketch imports its neighbours
    # Registered in sys.modules while it runs, as an imported module is: dataclasses,
    # typing.get_type_hints, inspect.getsource and pickle look the module up by name.
    module_name = "_kiln_sketch_" + hashlib.sha1(path.encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"{path} is not a Python file")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    try:
        return getattr(module, name)
    except AttributeError:
        raise AttributeError(f"{path} has no {name!r}") from None


def _render(request: dict[str, Any], indices: list[int], app: App) -> list[np.ndarray]:
    """Runs ``app`` under the pinned clock and returns the frames at ``indices``, in order."""
    from kiln.testing import pinned_clock, render_frames

    wanted = set(indices)
    got: dict[int, np.ndarray] = {}
    count = 0

    def keep(pixels: np.ndarray) -> None:
        nonlocal count
        _cancel.check()
        if count in wanted:
            got[count] = pixels.copy()
        count += 1

    with pinned_clock(request["fps"]):
        render_frames(app, frames=max(wanted) + 1, size=request["size"], on_frame=keep)
    return [got[index] for index in indices]


def _show(request: dict[str, Any]) -> dict[str, Any]:
    factory = _load_target(request["target"])
    return {"arrays": _render(request, request["indices"], factory())}


def _parameters(app: App) -> list[tuple[str, Any]]:
    """The Parameters an app holds, as (label, Parameter): those of its Guis, labelled
    ``"<Gui title>/<path>"``, and any it holds directly, labelled by path."""
    from kiln.gui import Gui, Parameter

    found: list[tuple[str, Any]] = []
    seen: set[int] = set()
    for value in vars(app).values():
        if isinstance(value, Gui):
            held = [(f"{value.title}/{path}", parameter) for path, parameter in value._saved()]
        elif isinstance(value, Parameter):
            held = [(value.path, value)]
        else:
            continue
        for label, parameter in held:
            if id(parameter) not in seen:  # the same Gui held under two names
                seen.add(id(parameter))
                found.append((label, parameter))
    return found


def _set_parameter(app: App, name: str, value: Any, *, required: bool) -> Any:
    """Sets the Parameter ``name`` to ``value`` and returns it; None if it is not there yet.

    ``name`` is a label (``"Gui title/path"``), a path or a name, tried in that order; the
    first that matches exactly one Parameter wins. With ``required`` False a missing or
    ambiguous name returns None (the sketch makes its Parameters in ``setup``).
    """
    found = _parameters(app)
    matches = [p for label, p in found if name in (label, p.path)]
    if not matches:
        matches = [p for _, p in found if p.name == name]
    if len(matches) != 1:
        if not required:
            return None
        labels = [label for label, _ in found]
        if matches:
            raise ValueError(
                f"the sketch has several parameters {name!r}: name one as "
                f"'<Gui title>/<path>', from {labels}"
            )
        raise ValueError(
            f"the sketch has no parameter {name!r}; it has {labels or 'none'} "
            "(keep a kiln.Gui or Parameter on the app, as self.gui = kiln.Gui(...))"
        )
    parameter = matches[0]
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        low, high = parameter.min, parameter.max
        if (low is not None and value < low) or (high is not None and value > high):
            raise ValueError(f"{name} = {value} is outside its range [{low}, {high}]")
    parameter.value = value
    return parameter


def _sweep(request: dict[str, Any]) -> dict[str, Any]:
    factory = _load_target(request["target"])
    name = request["param"]
    rows = []
    applied = []  # each value as its Parameter holds it (an int one rounds, for instance)
    for value in request["values"]:
        _cancel.check()
        app = factory()  # a new app per value: each row starts from the sketch's own setup
        setup = app.setup

        def set_up(app: App = app, setup: Callable[[], None] = setup, value: Any = value) -> None:
            _set_parameter(app, name, value, required=False)  # before setup, if already made
            setup()
            parameter = _set_parameter(app, name, value, required=True)
            if parameter is not None:
                applied.append(parameter.value)

        app.__dict__["setup"] = set_up
        rows.append(_render(request, request["indices"], app))
    return {"arrays": rows, "values": applied}


def _listen(request: dict[str, Any]) -> dict[str, Any]:
    from kiln.sound import offline
    from kiln.sound._shared import H_SR, block
    from kiln.testing import pinned_clock, render_frames

    factory = _load_target(request["target"])
    fps, seconds = request["fps"], request["seconds"]
    rate = int(block[H_SR])
    offline._reset()  # every listen starts from silence at sample 0
    chunks = []
    frame = 0

    def sound(_: np.ndarray) -> None:
        # The samples up to the end of this frame, by cumulative rounding: when fps does not
        # divide the rate, the frames' lengths differ by one but the total is exact.
        nonlocal frame
        _cancel.check()
        start, frame = round(frame / fps * rate), frame + 1
        chunks.append(offline.render((round(frame / fps * rate) - start) / rate))

    with pinned_clock(fps), offline.rendering():
        render_frames(factory(), frames=math.ceil(seconds * fps), size=(64, 64), on_frame=sound)
    return {"samples": np.concatenate(chunks)[: round(seconds * rate)], "rate": rate}


_HANDLERS = {"show": _show, "sweep": _sweep, "listen": _listen}


def _describe(error: BaseException) -> str:
    """``Type: message`` and the frames of the traceback that are the sketch's or Kiln's,
    not this module's plumbing, last six."""
    frames = [f for f in traceback.extract_tb(error.__traceback__) if f.filename != __file__]
    text = f"{type(error).__name__}: {error}"
    if frames:
        text += "\nin the worker (most recent call last):\n" + "".join(
            traceback.format_list(frames[-6:])
        )
    return text.rstrip()


def _answer(request: dict[str, Any]) -> dict[str, Any]:
    reply: dict[str, Any] = {"id": request["id"], "ok": True}
    _cancel.current = request["id"]
    try:
        _cancel.check()
        reply.update(_HANDLERS[request["kind"]](request))
    except _Cancelled:
        reply.update(ok=False, error="cancelled")
    except Exception as error:
        reply.update(ok=False, error=_describe(error))
    finally:
        _cancel.ids.discard(request["id"])
        _cancel.current = None
    return reply


def _worker_main(conn: Connection) -> None:
    """The worker's main thread: answers requests until told to stop or the pipe closes."""
    # Stop is the caller's cancel message, not a signal: a Ctrl-C at the terminal reaches the
    # whole process group, and must not kill the warm worker.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ.update(_WORKER_ENV)
    try:
        import kiln.testing  # noqa: F401  # load Kiln before the first request
    except BaseException as error:
        conn.send({"id": None, "ok": False, "error": _describe(error)})
        return
    requests: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def read() -> None:
        try:
            while (message := conn.recv()) is not None:
                if message["kind"] == "cancel":
                    _cancel.ids.add(message["id"])
                else:
                    requests.put(message)
        except (EOFError, OSError):
            pass
        _cancel.closed.set()
        requests.put(None)

    threading.Thread(target=read, daemon=True).start()
    conn.send({"id": None, "ok": True})
    while (request := requests.get()) is not None:
        try:
            conn.send(_answer(request))
        except OSError:  # the caller is gone
            return


# --- the caller's side ------------------------------------------------------------------


def _read_replies(conn: Connection, replies: queue.Queue[dict[str, Any] | None]) -> None:
    """Feeds the worker's messages to a queue; None when the pipe is gone."""
    try:
        while True:
            replies.put(conn.recv())
    except Exception:  # EOFError, OSError: the worker is gone
        replies.put(None)


class _Worker:
    """The warm worker process and the pipe to it. One request at a time."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.process: BaseProcess | None = None
        self.conn: Connection | None = None
        self.replies: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self.next_id = 0
        self.abandoned: set[int] = set()  # cancelled requests whose replies are still due

    @contextmanager
    def held(self) -> Iterator[None]:
        """Holds the worker. Waits in short steps, and an interrupt during the wait or just
        after it releases the lock."""
        acquired = False
        try:
            while not acquired:
                acquired = self.lock.acquire(timeout=_POLL)
            yield
        finally:
            if acquired:
                self.lock.release()

    def alive(self) -> bool:
        process = self.process
        return process is not None and process.is_alive()

    def _start(self) -> None:
        context = multiprocessing.get_context("spawn")
        conn, child = context.Pipe()
        process = context.Process(target=_worker_main, args=(child,), daemon=True)
        self.replies = queue.Queue()
        try:
            process.start()
        finally:
            child.close()
        self.process, self.conn = process, conn
        threading.Thread(target=_read_replies, args=(conn, self.replies), daemon=True).start()
        try:
            ready = self._wait(None, starting=True)
        except BaseException:
            self.stop()
            raise
        if not ready["ok"]:
            self.stop()
            raise NotebookError(f"the render worker failed to start: {ready['error']}")

    def _died(self, starting: bool) -> NotebookError:
        process = self.process
        if process is not None:
            process.join(1.0)
        code = None if process is None else process.exitcode
        self.stop()
        hint = (
            " (the script that runs your cells is imported again in the worker: "
            "guard its top level with if __name__ == '__main__')"
            if starting
            else "; the next call starts a new one"
        )
        return NotebookError(f"the render worker died, exit code {code}{hint}")

    def _wait(self, request_id: int | None, *, starting: bool = False) -> dict[str, Any]:
        """Waits for the reply to ``request_id``, in short steps so an interrupt lands."""
        while True:
            try:
                reply = self.replies.get(timeout=_POLL)
            except queue.Empty:
                if not self.alive():
                    raise self._died(starting) from None
                continue
            if reply is None:
                raise self._died(starting)
            if reply["id"] == request_id:
                return reply

    def _settle(self) -> None:
        """Waits for the replies of cancelled requests; restarts a worker that stays busy."""
        deadline = time.monotonic() + _SETTLE
        while self.abandoned and time.monotonic() < deadline:
            try:
                reply = self.replies.get(timeout=_POLL)
            except queue.Empty:
                continue
            if reply is None:
                break
            self.abandoned.discard(reply["id"])
        if self.abandoned:  # still busy (or gone): a fresh worker
            self.stop()
            self._start()

    def ask(self, kind: str, **fields: Any) -> dict[str, Any]:
        with self.held():
            if not self.alive():
                self.stop()
                self._start()
            if self.abandoned:
                self._settle()
            conn = self.conn
            if conn is None:
                raise NotebookError("the render worker is not running")
            self.next_id += 1
            request_id = self.next_id
            try:
                conn.send({"id": request_id, "kind": kind, **fields})
            except OSError:
                raise self._died(False) from None
            except BaseException:  # an interrupt may have left half a message in the pipe
                self.stop()
                raise
            try:
                reply = self._wait(request_id)
            except KeyboardInterrupt:
                # Cancel the render in progress; the worker stays warm and answers soon.
                self.abandoned.add(request_id)
                try:
                    conn.send({"kind": "cancel", "id": request_id})
                except (OSError, ValueError):
                    pass
                raise
            if not reply["ok"]:
                raise NotebookError(reply["error"])
            return reply

    def stop(self) -> None:
        """Ends the worker (the next call starts a new one)."""
        process, conn, self.process, self.conn = self.process, self.conn, None, None
        self.abandoned.clear()
        if conn is not None:
            try:
                conn.send(None)
            except (OSError, ValueError):
                pass
        if process is not None and process.pid is not None:  # not started, if interrupted early
            process.join(1.0)
            if process.is_alive():
                process.terminate()
                process.join(1.0)
            if process.is_alive():
                process.kill()
                process.join()
        if conn is not None:
            conn.close()


_worker = _Worker()


def shutdown() -> None:
    """Ends the render worker. The next ``kiln.show`` starts a new one."""
    with _worker.held():
        _worker.stop()


def _target(target: Target) -> dict[str, Any]:
    """What a request carries for ``target``: an absolute ``file.py`` and a name, or a pickle."""
    if isinstance(target, str):
        path, colon, name = target.rpartition(":")
        if not colon or not path or not name:
            raise ValueError(f"a target string is 'path/to/sketch.py:factory', got {target!r}")
        file = Path(path).expanduser().resolve()
        if file.suffix != ".py":
            raise ValueError(f"a sketch file ends in .py, got {path!r}")
        if not file.is_file():
            raise FileNotFoundError(f"no sketch file {str(file)!r}")
        return {"path": str(file), "name": name}
    if not callable(target):
        raise TypeError(f"target is a 'file.py:factory' string or a callable, got {target!r}")
    try:
        import cloudpickle  # pyright: ignore[reportMissingImports]
    except ImportError as error:
        raise ImportError(
            "kiln.show sends a class or function to its render worker with cloudpickle: "
            "pip install 'kiln-gl[notebook]'"
        ) from error
    # A module with no file behind it (a dialog's namespace, an exec'd module) can't be
    # imported in the worker, so pickle its classes and functions by value, not by name.
    module = sys.modules.get(getattr(target, "__module__", None) or "")
    by_value = (
        module is not None
        and module.__name__ != "__main__"  # cloudpickle already does this one by value
        and getattr(module, "__file__", None) is None
    )
    if by_value:
        cloudpickle.register_pickle_by_value(module)
    try:
        return {"pickle": cloudpickle.dumps(target)}
    finally:
        if by_value:
            cloudpickle.unregister_pickle_by_value(module)


def _check_times(
    at: Sequence[float] | None, frames: int | None, size: Sequence[int], fps: float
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
    at: Sequence[float] | None = None,
    frames: int | None = None,
    size: Sequence[int] = (320, 240),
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
            or ``frames``, ``size`` or ``fps`` is not above 0; a path target that does
            not end in ``.py``.
        FileNotFoundError: A path target is not a file.
        NotebookError: The worker failed to load the sketch or render it; the message is
            the worker's, with the frames of its traceback.
        KeyboardInterrupt: Raised into the calling thread while it waits (a dialog's Stop);
            the render is cancelled at its next frame and the worker stays usable.
    """
    times, indices, size = _check_times(at, frames, size, fps)
    reply = _worker.ask("show", target=_target(target), indices=indices, size=size, fps=fps)
    return Frames(reply["arrays"], times)


def sweep(
    target: Target,
    *,
    at: Sequence[float],
    size: Sequence[int] = (320, 240),
    fps: float = 60,
    **param: Iterable[Any],
) -> Sweep:
    """Renders a sketch once per value of one of its parameters, as a labelled contact sheet.

    ``kiln.sweep("sketch.py:Fauna", at=[0.15, 0.35, 0.6], bend=[0, 0.5, 1])`` renders a
    row per value of ``bend`` and a column per time. Each value is set on the sketch's
    ``kiln.gui.Parameter`` of that name (or path, ``"Flow/speed"``, or ``"<Gui title>/<path>"``
    when two panels have the same one; pass those as ``**{"Flow/speed": [...]}``) with a new
    app per row, so every row starts from the sketch's own setup. Each row is labelled with
    the value its Parameter holds (an int Parameter rounds, for instance). The Parameters
    are found on the app: keep a ``kiln.Gui`` (or a ``Parameter``) as an attribute, as
    ``self.gui = kiln.Gui(...)``. The sketch has to read its Parameters live (as the Gui does),
    since the value is set right after ``setup``. A sketch parameter named ``at``, ``size``,
    ``fps`` or ``target`` can't be swept.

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
            ``size`` or ``fps``.
        FileNotFoundError: A path target is not a file.
        NotebookError: The sketch has no such parameter (the message lists the ones it
            has) or two panels have it, or a number is outside the parameter's range;
            or the worker failed, with its message and the frames of its traceback.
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
    return Sweep(name, reply["values"], times, reply["arrays"])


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
