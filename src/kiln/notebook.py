"""Design a sketch from a notebook-style dialog: render frames inline with ``kiln.show``.

A Kiln window must be created on a process's main thread on macOS, and a dialog runs its
cells on worker threads. So the rendering happens in a separate worker process, started on
first use and kept warm (Kiln, Numba and the GL context are loaded once), and the calling
thread waits on a pipe. ``kiln.notebook`` is not imported by ``import kiln``; ``kiln.show``
loads it on first use.

A request is a dict with a ``kind``; the worker answers each one with a matching ``id``.
"""

import importlib.util
import io
import math
import multiprocessing
import os
import signal
import sys
import threading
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
        from PIL import Image

        strip = Image.fromarray(np.concatenate(self.arrays, axis=1))
        out = io.BytesIO()
        strip.save(out, "PNG")
        return out.getvalue()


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


def _show(request: dict) -> dict:
    from kiln.testing import pinned_clock, render_frames

    fps = request["fps"]
    wanted = {index for index in request["indices"]}
    got: dict[int, np.ndarray] = {}
    count = 0

    def on_frame(pixels: np.ndarray) -> None:
        nonlocal count
        if count in wanted:
            got[count] = pixels.copy()
        count += 1

    factory = _load_target(request["target"])
    with pinned_clock(fps):
        render_frames(factory(), frames=max(wanted) + 1, size=request["size"], on_frame=on_frame)
    return {"arrays": [got[index] for index in request["indices"]]}


_HANDLERS = {"show": _show}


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
    reply = _worker.ask(
        "show",
        target=_target(target),
        indices=[round(t * fps) for t in times],
        size=(int(size[0]), int(size[1])),
        fps=fps,
    )
    return Frames(reply["arrays"], times)


__all__ = ["Frames", "NotebookError", "show", "shutdown"]
