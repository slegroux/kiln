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

Sound: ``show`` and ``sweep`` render a sketch's sound alongside its frames, with no audio
device (``kiln.sound.offline``), once the sketch has any instrument or effect, so a sketch
that draws ``kiln.master.spectrum``, ``level`` or ``waveform`` shows what its instruments
make at that time, for the Parameters it was given. A sketch that only draws pays nothing.
Each render starts from silence at sample 0.

Reloading: a sketch is run from its current text on every call, so an edit shows on the
next ``show``, ``sweep``, ``listen`` or ``launch`` and the worker is never restarted for
one. A path target is compiled from the file's text (not a cached ``.pyc``). Its folder goes
first on ``sys.path``; the modules in other sketch folders, or sharing a top-level name with
one in this folder, are dropped, so two sketches can each have a ``helpers.py``; and this
folder's modules are dropped too. Each comes back as the sketch imports it: the module the
worker already loaded if its text, the files its top level read (``open``,
``Path.read_text``, numpy's and PIL's loaders) and the modules it imports are unchanged, or
else imported again, so an edited helper or data file shows on the next ``show``, ``sweep``
row, ``listen`` or ``launch`` and an unchanged helper is not imported (nor its ``@njit``
kernels compiled) again; ``importlib.reload`` of one runs it again. An Agent step frozen on a
class from a kept helper freezes again for each render, and an ``@njit`` helper it calls
compiles again when a global the helper reads changed, so the step reads that render's
values. Helpers are compiled from their text, never a ``.pyc``, and write none. A class or
function from a cell goes by value each time, so a changed cell is the new code.
``launch`` of a sketch with the same name as a window that is still open replaces that window
and keeps its Parameter values (see ``launch``). The worker restarts only when it dies or stays
busy after a cancel.

Modules that the sketch imports from outside its folder (a project package on ``sys.path``)
reload when they change too, as for folders. The same holds for a class or function from a
cell: the modules it imports are reloaded when they change. The trace's code hash covers the
sketch's text, its folder's modules and the outside modules the render loaded, and is the
same on a warm worker as on a fresh one.
Known limits: only pure-Python modules reload. The host script that starts the worker is
imported again in it, so it needs an ``if __name__ == "__main__"`` guard. A module the host
script imports is reloaded like any other in the worker, which keeps its own copy of it: a
class the host passes by reference is the worker's reloaded one. A kept helper's module-level
values are the ones the last render left (a list it appends to, a generator it draws from),
so the same sketch, seed and params can render differently after another render: keep state
that a render changes on the app, and side effects out of a module's top level, which runs
again when the file changes. A file a helper reads later than its import (in a function), or
through a module that is never loaded again (one in site-packages), is not watched; nor is a
dependency a helper's top level reaches without importing it or holding it as a value. The
code hash covers the modules' text, not the data files they read.
``kiln.launch`` returns once the sketch's ``setup`` has run, not at once.
"""

import atexit
import base64
import builtins
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import io
import math
import multiprocessing
import numbers
import os
import queue
import shutil
import signal
import sys
import sysconfig
import tempfile
import threading
import time
import traceback
import types
import warnings
import wave
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any

import numpy as np

from kiln import _state
from kiln.app import App

# The worker's environment: no camera, no focus-stealing windows, no audio device, no real
# MIDI port. Its controller memory goes to a throwaway folder (see _worker_main), so a
# SynthPanel in a render neither reads nor writes the user's saved knob positions.
_WORKER_ENV = {
    "KILN_CAMERA": "none",
    "KILN_BACKGROUND": "1",
    "KILN_AUDIO": "offline",
    "KILN_MIDI_BACKEND": "fake",
}
# Waits poll the pipe in steps this long, so a KeyboardInterrupt raised into the calling
# thread (a dialog's Stop) lands within a step.
_POLL = 0.1
# How long a cancelled render may take to answer before the next call replaces the worker.
_SETTLE = 3.0
# How long a launched window may take to answer a set or a snapshot.
_REPLY_TIMEOUT = 10.0

Target = str | Callable[[], object]


class NotebookError(RuntimeError):
    """The render worker failed, died or could not start; the message says why.

    See also: ``show``, ``launch``, ``shutdown``.
    """


@dataclass
class Frames:
    """Rendered frames, shown inline as one horizontal strip with a caption under it.

    The caption and the fields below are the trace of how the frames were made: render
    again with ``kiln.show(target, at=t, params=params, seed=seed)`` for the same pixels.

    Attributes:
        arrays: One (h, w, 4) uint8 RGBA array per frame, top row first.
        t: The time of each frame, in seconds.
        params: The sketch's Parameter values right after its ``setup``, which is what frame 0
            starts from (a sketch that moves its own Parameters has moved them by the later
            frames), by ``"<Gui title>/<path>"``; ``{}`` when it has none. The knobs of a
            ``kiln.SynthPanel`` are listed too, and a Gui title that repeats is numbered from
            its second Gui on (``"Controls (2)/size"``).
        seed: The seed the render started from (``seed=``), or the last one the sketch set
            with ``kiln.random_seed``; None when neither, and then the random numbers differ
            from render to render.
        code: The first 12 hex digits of a SHA-1 of the sketch file's text, or, for a class
            or function, of its source (when Python can find it) or else of its code objects,
            with the text of every module the worker had loaded for it that is not Kiln's, the
            standard library's or site-packages' (the sketch folder's neighbours and the
            project packages on ``sys.path``), so an edit to any of them gives a new hash. It
            leaves out the globals a class from a cell reads. A sketch that imports no such
            module has the hash of its own text.
        pixel_ratio: Pixels per point of the arrays.

    See also: ``show``, ``Sweep``, ``Snapshot``.
    """

    arrays: list[np.ndarray]
    t: list[float]
    params: dict | None = None
    seed: int | None = None
    code: str | None = None
    pixel_ratio: float = 1.0

    def _repr_png_(self) -> bytes:
        times = ", ".join(f"{t:g}" for t in self.t)
        return _png(np.concatenate(self.arrays, axis=1), _caption(f"t = {times} s", self))


@dataclass
class Snapshot(Frames):
    """The window's current frame and every Parameter value, from ``LiveWindow.snapshot``.

    One frame; ``t`` holds the window's clock time, in seconds, when the frame began.

    Attributes:
        size: The window's size in points, (width, height); pass it to ``kiln.show``.
        fps: The window's target frame rate, or None when it has none (a render at a
            higher ``fps`` lands closer to ``t``).

    See also: ``LiveWindow``, ``Frames``, ``launch``.
    """

    size: tuple[int, int] | None = None
    fps: float | None = None


@dataclass
class Sweep:
    """Frames of one parameter swept over values, shown inline as a labelled contact sheet.

    One row per value and one column per time, each cell labelled with the value (and the
    time, when there are several), with a caption under the sheet as for ``Frames``.

    Attributes:
        param: The swept parameter's name.
        values: The values it was set to, one row each.
        t: The time of each column, in seconds.
        arrays: ``arrays[row][column]``, an (h, w, 4) uint8 RGBA array.
        params: The sketch's other Parameter values, as for ``Frames``.
        seed: The seed, as for ``Frames``.
        code: The code hash, as for ``Frames``.
        pixel_ratio: Pixels per point of the arrays.

    See also: ``sweep``, ``Frames``, ``Sound``.
    """

    param: str
    values: list
    t: list[float]
    arrays: list[list[np.ndarray]]
    params: dict | None = None
    seed: int | None = None
    code: str | None = None
    pixel_ratio: float = 1.0

    def _repr_png_(self) -> bytes:
        from PIL import Image, ImageDraw

        font = _font()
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
        return _png(np.asarray(sheet), _caption(f"sweep {self.param}", self))


@dataclass
class Sound:
    """Rendered sound, played inline.

    Attributes:
        samples: A (frames, channels) float32 array.
        rate: The sample rate, in Hz.
        params: The sketch's Parameter values, as for ``Frames``.
        seed: The seed, as for ``Frames``.
        code: The code hash, as for ``Frames``.

    See also: ``listen``, ``Frames``, ``Sweep``.
    """

    samples: np.ndarray
    rate: int
    params: dict | None = None
    seed: int | None = None
    code: str | None = None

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


def _font():
    from PIL import ImageFont

    return ImageFont.load_default(size=11)


def _caption(what: str, trace: Frames | Sweep) -> str:
    """The one line under an image: what it shows, the seed, the code hash and the params."""
    parts = [what, f"seed {trace.seed}" if trace.seed is not None else "no seed"]
    parts.append(f"code {trace.code[:8]}" if trace.code else "no code hash")
    if trace.params:
        parts.append(
            ", ".join(f"{name} = {_format(value)}" for name, value in trace.params.items())
        )
    return "  |  ".join(parts)


def _png(pixels: np.ndarray, caption: str | None = None) -> bytes:
    """A PNG of an (h, w, 4) array, with a band under it holding ``caption`` (cut to fit)."""
    from PIL import Image, ImageDraw

    image = Image.fromarray(pixels)
    if caption is not None:
        font = _font()
        room = image.width - 6
        if font.getlength(caption) > room:  # the longest start that fits with its ellipsis
            low, high = 0, len(caption)
            while low < high:
                middle = (low + high + 1) // 2
                if font.getlength(caption[:middle] + "...") <= room:
                    low = middle
                else:
                    high = middle - 1
            caption = caption[:low] + "..."
        captioned = Image.new("RGBA", (image.width, image.height + 16), "#202020")
        captioned.paste(image, (0, 0))
        ImageDraw.Draw(captioned).text((3, image.height + 2), caption, fill="#dddddd", font=font)
        image = captioned
    out = io.BytesIO()
    image.save(out, "PNG")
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


_folders: list[str] = []  # the sketch folders put on sys.path, so their modules can be told apart
_compiled: dict[str, str] = {}  # sketch path -> hash of the text this worker last compiled
_STDLIB = os.path.realpath(sysconfig.get_path("stdlib"))


def _keep_unchanged_modules() -> None:
    """From now on keeps the modules a sketch imports (``_Unchanged``). Called once a worker or
    window has started. Those the host script imported before count as any other: dropped
    and imported again with the sketch (the host's own copy in ``__main__`` is left alone)."""
    if not any(isinstance(finder, _Unchanged) for finder in sys.meta_path):
        at = sys.meta_path.index(importlib.machinery.PathFinder)
        sys.meta_path.insert(at, _Unchanged())
        sys.addaudithook(_opened)  # for good: an audit hook can't be removed
        # Installed once, for good, like the hook: swapped in and out per load, a restore
        # could race another thread's import.
        global _import, _import_module
        _import, _import_module = builtins.__import__, importlib.import_module
        builtins.__import__, importlib.import_module = _importing, _importing_module


def _reloadable(name: str, file: str) -> bool:
    """Whether the module ``name`` at ``file`` is one a sketch could have brought in: not
    Kiln's, the standard library's or site-packages', and not a sketch file itself, which is
    loaded afresh each call."""
    if name.startswith(("__", "_kiln_sketch_")) or name.split(".")[0] == "kiln":
        return False
    parts = Path(file).parts
    return not ("site-packages" in parts or "dist-packages" in parts or file.startswith(_STDLIB))


def _loaded_modules() -> list[tuple[str, str]]:
    """The (name, file) of the loaded modules a sketch could have brought in (``_reloadable``)."""
    found = []
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if not file or not _reloadable(name, file):
            continue
        found.append((name, file))
    return found


# A module is imported once and kept while its file is unchanged. Loading a target drops the
# modules it must not reuse from sys.modules (_prepare_folder), as if they had never been
# imported, and each import of one then either takes the kept module back or loads the file
# again, so sys.modules ends up with the modules this target imports, as on a fresh worker.
# A kept module is taken back only when the import would find the same file, its text is the
# same, and every module its top level imported is the very one that would be there now (one
# kept and unchanged, or one never dropped): a helper that imports an edited helper is loaded
# again too. Its top level does not run again, so the module-level values it holds are the ones
# the last render left; an Agent step frozen on them is armed again per render (agent.rearm).


@dataclass
class _Kept:
    """A module as its file loaded it: the file's digest then, what its top level imported
    (name -> the module it got), and the files it read (path -> size and time, or None)."""

    module: types.ModuleType
    file: str
    digest: bytes
    imported: dict[str, types.ModuleType]
    read: dict[str, tuple[int, int] | None] = field(default_factory=dict)


_kept: dict[str, _Kept] = {}
_loading = threading.local()  # .stack: the _Kept of the modules whose top level is running


def _stack() -> list[_Kept]:
    if not hasattr(_loading, "stack"):
        _loading.stack = []
    return _loading.stack


def _note(name: str, module: types.ModuleType | None) -> None:
    """Records that the top level running now imported ``module`` as ``name``."""
    stack = _stack()
    if stack and module is not None:
        stack[-1].imported[name] = module


_import = builtins.__import__
_import_module = importlib.import_module


def _importing_module(name: str, package: str | None = None) -> types.ModuleType:
    """``importlib.import_module``, noting the module it gets as ``_importing`` does."""
    module = _import_module(name, package)
    _note(module.__name__, module)
    return module


def _importing(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
    """``__import__``, which notes the modules a kept module's top level gets, also those
    already in sys.modules, which reach no finder."""
    module = _import(name, globals, locals, fromlist, level)
    stack = _stack()
    if not stack:  # another thread's import
        return module
    if level:
        try:
            name = importlib.util.resolve_name("." * level + name, (globals or {})["__package__"])
        except (ImportError, KeyError, TypeError, ValueError):
            stack[-1].imported[f"?{name}"] = types.ModuleType("?")  # never the same: load again
            return module
    parts = name.split(".")
    for end in range(1, len(parts) + 1):
        _note(".".join(parts[:end]), sys.modules.get(".".join(parts[:end])))
    for item in fromlist or ():
        _note(f"{name}.{item}", sys.modules.get(f"{name}.{item}"))
    return module


def _stamp(path: str) -> tuple[int, int] | None:
    try:
        stat = os.stat(path)
    except OSError:
        return None  # not there: a file the module may read once it is
    return stat.st_size, stat.st_mtime_ns


def _opened(event: str, args: tuple) -> None:
    """Notes a file opened for reading while a kept module's top level runs: a palette, a CSV
    or an image it loads at import (``open``, ``Path.read_text``, numpy's and PIL's loaders
    all raise the ``open`` audit event)."""
    if event != "open" or not _stack():
        return
    path, mode, flags = args
    if not isinstance(path, (str, bytes)):  # a file descriptor
        return
    if mode is not None and any(c in mode for c in "wax+"):
        return
    if mode is None and flags & (os.O_WRONLY | os.O_RDWR):
        return
    path, kept = os.path.abspath(os.fsdecode(path)), _stack()[-1]
    if path == kept.file or path.endswith(".pyc") or path.startswith(_STDLIB):
        return  # its own text, which the digest covers, or Python's
    if "site-packages" not in path:
        kept.read.setdefault(path, _stamp(path))


def _found(name: str) -> str | None:
    """The file an import of ``name`` would load now, or None."""
    parent = name.rpartition(".")[0]
    path = None
    if parent:
        holder = sys.modules.get(parent) or getattr(_kept.get(parent), "module", None)
        path = getattr(holder, "__path__", None)
        if path is None:
            return None
    spec = importlib.machinery.PathFinder.find_spec(name, path)
    return spec.origin if spec is not None and spec.has_location else None


def _unchanged(name: str, file: str, seen: dict[str, types.ModuleType]) -> list[_Kept] | None:
    """The kept modules to take back for an import of ``name`` from ``file`` (its own last),
    or None if it must load again."""
    kept = _kept.get(name)
    if kept is None or kept.file != file:
        return None
    try:
        if hashlib.sha1(Path(file).read_bytes()).digest() != kept.digest:
            return None
    except OSError:
        return None
    if any(_stamp(path) != stamp for path, stamp in kept.read.items()):
        return None  # a file it read at import changed
    seen[name] = kept.module
    back: list[_Kept] = []
    for other, module in kept.imported.items():
        if sys.modules.get(other) is module or seen.get(other) is module:
            continue
        if other in sys.modules or getattr(_kept.get(other), "module", None) is not module:
            return None  # loaded again since, or never kept
        where = _found(other)
        more = None if where is None else _unchanged(other, where, seen)
        if more is None:
            return None
        back += more
    return [*back, kept]


class _Unchanged(importlib.abc.MetaPathFinder):
    """Finds a sketch's module (``_reloadable``) as the path finder does: the kept one if it is
    unchanged, or else the file, loaded by ``_Fresh`` so that it is kept."""

    def find_spec(self, name, path, target=None):
        spec = importlib.machinery.PathFinder.find_spec(name, path, target)
        if spec is None or spec.loader is None or not spec.has_location or not spec.origin:
            return None
        if not _reloadable(name, spec.origin):
            return None
        # importlib.reload (a target) runs the module again, whether it changed or not.
        back = None if target is not None else _unchanged(name, spec.origin, {})
        if back is None:
            spec.loader = _Fresh(spec.loader, name, spec.origin)
            return spec
        for kept in back[:-1]:  # what it imported, which the import system won't bring back
            sys.modules.setdefault(kept.module.__name__, kept.module)
        return importlib.machinery.ModuleSpec(name, _Restore(back[-1].module, name))


class _Fresh(importlib.abc.Loader):
    """Loads a module from its file, as ``loader`` does, and keeps it with what it imports."""

    def __init__(self, loader: Any, name: str, file: str) -> None:
        self.loader, self.name, self.file = loader, name, file

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        module.__loader__ = self.loader  # the module sees its own loader
        if module.__spec__ is not None:
            module.__spec__.loader = self.loader
        try:
            digest = hashlib.sha1(Path(self.file).read_bytes()).digest()
        except OSError:
            digest = None
        kept = _Kept(module, self.file, digest or b"", {})
        stack = _stack()
        stack.append(kept)
        try:
            if digest is not None and self.file.endswith(".py"):
                # Compiled from the text the digest is of, not a .pyc: one is trusted when the
                # file's size and time to the second match, which a quick edit can keep.
                to_code = getattr(self.loader, "source_to_code", None)
                if to_code is None:
                    self.loader.exec_module(module)
                else:
                    exec(to_code(Path(self.file).read_bytes(), self.file), module.__dict__)
            else:
                self.loader.exec_module(module)
        finally:
            stack.pop()
        for value in list(vars(module).values()):  # however it got them (importlib, a helper)
            if isinstance(value, types.ModuleType) and value is not module:
                if sys.modules.get(value.__name__) is value:
                    kept.imported.setdefault(value.__name__, value)
        if digest is not None:
            _kept[self.name] = kept
        _note(self.name, module)


class _Restore(importlib.abc.Loader):
    """Takes a kept module back, as it was: it does not run again."""

    def __init__(self, module: types.ModuleType, name: str) -> None:
        self.module, self.name, self.spec = module, name, module.__spec__

    def create_module(self, spec):
        return self.module

    def exec_module(self, module):
        module.__spec__ = self.spec  # the import system set it to the one that found it
        if self.spec is not None:
            module.__loader__ = self.spec.loader
        _note(self.name, module)


def _sketch_modules(roots: list[str]) -> list[tuple[str, str]]:
    """The loaded modules whose file is under one of the folders ``roots``."""
    found = _loaded_modules()
    return [m for m in found if any(m[1].startswith(root + os.sep) for root in roots)]


def _outside_modules() -> list[tuple[str, str]]:
    """The loaded pure-Python modules that are in no sketch folder: a project package that is
    on ``sys.path`` without being next to the sketch."""
    return [
        (name, file)
        for name, file in _loaded_modules()
        if file.endswith(".py") and not any(file.startswith(root + os.sep) for root in _folders)
    ]


def _prepare_folder(folder: str) -> None:
    """Puts ``folder`` first on ``sys.path`` and drops every module a sketch there must not reuse.

    Dropped are the modules of this folder (the host script's too), of other sketch folders,
    sharing a top-level name with one of this folder (two sketches may each have a
    ``helpers.py``), and of project packages outside the folders. Each comes back as the
    sketch imports it: the kept module if its file and what it imports are unchanged, or else
    loaded again (``_Unchanged``). An Agent step frozen on a kept class is armed again for
    each render (``agent.rearm``), so it reads this render's values, not an earlier one's.
    """
    while folder in sys.path:
        sys.path.remove(folder)
    sys.path.insert(0, folder)
    if folder not in _folders:
        _folders.append(folder)
    top = {p.stem for p in Path(folder).glob("*.py")}
    top |= {p.parent.name for p in Path(folder).glob("*/__init__.py")}
    drop = {name for name, _ in _sketch_modules(_folders)}
    drop |= {name for name, _ in _loaded_modules() if name.split(".")[0] in top}
    drop |= {name for name, _ in _outside_modules()}
    for name in drop:
        sys.modules.pop(name, None)
    importlib.invalidate_caches()


def _load_target(target: dict[str, Any]) -> Callable[[], App]:
    """The factory a request names: ``{"path", "name"}`` or ``{"pickle"}``. The modules it
    imports are loaded again when they changed (see ``_prepare_folder``)."""
    agent = sys.modules.get("kiln.agents.agent")
    if agent is not None:  # a class kept from an earlier render reads this render's values
        agent.rearm()
    if "pickle" in target:
        import cloudpickle  # pyright: ignore[reportMissingImports]

        # Every module the class brings in is loaded now, whichever sketch ran before.
        for name in {n for n, _ in _sketch_modules(_folders)} | {n for n, _ in _outside_modules()}:
            sys.modules.pop(name, None)
        return cloudpickle.loads(target["pickle"])
    path, name = target["path"], target["name"]
    _prepare_folder(str(Path(path).parent))
    # Registered in sys.modules while it runs, as an imported module is: dataclasses,
    # typing.get_type_hints, inspect.getsource and pickle look the module up by name.
    module_name = "_kiln_sketch_" + hashlib.sha1(path.encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"{path} is not a Python file")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    writing = sys.dont_write_bytecode
    try:
        # Compiled from the text, not loaded through a .pyc, which is checked by the file's
        # time to the second and size: a quick edit of the same length would run the old code.
        # The modules it imports are loaded as usual (after _prepare_folder dropped the stale
        # ones), but write no .pyc of their own for the same reason.
        sys.dont_write_bytecode = True
        source = Path(path).read_bytes()
        _compiled[path] = _hash(source)
        exec(compile(source, path, "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    finally:
        sys.dont_write_bytecode = writing
    try:
        return getattr(module, name)
    except AttributeError:
        raise AttributeError(f"{path} has no {name!r}") from None


def _code(target: dict[str, Any]) -> str:
    """The trace's code hash for a render of ``target``, from what this worker compiled and
    loaded: the sketch's text (for a class or function, the hash the caller made) and the text
    of every pure-Python module the render has loaded that is not Kiln's, the standard
    library's or site-packages': the sketch folder's neighbours and the project packages on
    ``sys.path``. A sketch that imports none keeps the hash of its own text. Loading the target
    dropped what another one left, so these are the target's own, and the hash is the same on a
    warm worker as on a fresh one, whether or not the host script imported them too."""
    base: str = target["code"]
    used = dict(_loaded_modules())
    if "path" in target:
        base = _compiled.get(target["path"], base)
    digest = hashlib.sha1(base.encode())
    helpers = 0
    for name, file in sorted(used.items()):
        if file.endswith(".py"):
            try:
                data = Path(file).read_bytes()
            except OSError:
                continue
            digest.update(name.encode() + hashlib.sha1(data).digest())
            helpers += 1
    return digest.hexdigest()[:12] if helpers else base


def _sound_slots_in_use() -> bool:
    """Whether any instrument or effect exists (and so the sketch makes sound).

    False while ``kiln.sound`` is not even imported, so a sketch that only draws never loads
    it.
    """
    shared = sys.modules.get("kiln.sound._shared")
    return shared is not None and shared.slot_in_use()


def _forget_sound() -> None:
    """Starts the sound from silence at sample 0, if an earlier render left any trace.

    That is instruments (a collection frees those of a dropped app) or a sample clock that
    moved: the instruments may be gone by now, collected on their own, with the clock still
    where the last render left it. Every render then starts at sample 0, so a sketch that
    reads ``kiln.master.time`` gets the same frames on every call.
    """
    shared = sys.modules.get("kiln.sound._shared")
    if shared is not None and (shared.slot_in_use() or shared.block[shared.H_FRAMES] != 0):
        from kiln.sound import offline

        offline._reset(collect=shared.slot_in_use())


class _SoundRenderer:
    """A frame hook that renders the sound of each frame, so what a sketch draws from it
    (``kiln.master.spectrum``, ``level``, ``waveform``) is what its instruments make.

    It runs after ``update`` and before ``draw``, and renders the samples up to the end of
    the frame, by cumulative rounding: when ``fps`` does not divide the sample rate the
    frames' lengths differ by one but the total is exact. It does nothing until an
    instrument or effect exists (a sketch that only draws pays nothing), then renders from
    the start, silence included, so the clock of the sound is the clock of the frames.
    """

    def __init__(self, fps: float, *, always: bool = False, keep: bool = False) -> None:
        self.fps = fps
        self.always = always  # render even with no instrument: the caller wants the samples
        self.keep = keep
        self.chunks: list[np.ndarray] = []
        self.frames = 0
        self.done = 0  # samples rendered so far
        self.on = False
        self.stack = ExitStack()
        self.error: Exception | None = None

    def check(self) -> None:
        """Starts rendering sound once the sketch has any (after ``setup``, or later)."""
        if not self.on and (self.always or _sound_slots_in_use()):
            from kiln.sound import offline

            self.stack.enter_context(offline.rendering())  # sound counts as in use: Rhythm
            self.on = True

    def __call__(self) -> None:
        _cancel.check()
        try:
            self.check()
            self.frames += 1
            if not self.on:
                return
            from kiln.sound import offline
            from kiln.sound._shared import H_SR, block

            rate = int(block[H_SR])
            end = round(self.frames / self.fps * rate)
            chunk = offline.render((end - self.done) / rate)
            self.done = end
            if self.keep:
                self.chunks.append(chunk)
        except Exception as error:
            # A frame hook that raises is dropped with a warning, so keep the error to raise
            # from the render. The render is not stopped early: it runs on, without sound,
            # and the error comes after its last frame.
            self.error = error
            raise


@contextmanager
def _sound_alongside(
    app: App, fps: float, *, always: bool = False, keep: bool = False
) -> Iterator[_SoundRenderer]:
    """Renders ``app``'s sound frame by frame while it runs (see ``_SoundRenderer``)."""
    renderer = _SoundRenderer(fps, always=always, keep=keep)
    setup = app.setup

    def set_up() -> None:
        setup()
        renderer.check()  # so a Rhythm made in the first update already follows the sound

    app.__dict__["setup"] = set_up
    _state.frame_hooks.append(renderer)
    try:
        yield renderer
    finally:
        if renderer in _state.frame_hooks:
            _state.frame_hooks.remove(renderer)
        renderer.stack.close()
    if renderer.error is not None:
        raise renderer.error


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

    with _sound_alongside(app, request["fps"]), pinned_clock(request["fps"]):
        render_frames(
            app,
            frames=max(wanted) + 1,
            size=request["size"],
            pixel_ratio=request.get("pixel_ratio", 1.0),
            on_frame=keep,
        )
    return [got[index] for index in indices]


@contextmanager
def _seeding(seed: int | None) -> Iterator[dict[str, Any]]:
    """Seeds ``kiln.random`` with ``seed`` (if given) and records the last seed set.

    The record is ``{"seed": ...}``: ``seed`` itself, or the last ``kiln.random_seed`` the
    sketch called, or None. Kiln's generator has no way to read its seed back, so the seed
    is caught on its way in.
    """
    from kiln import math as kiln_math

    record: dict[str, Any] = {"seed": None}
    generator = kiln_math._rng
    original = generator.seed

    def seed_(value: Any = None, *args: Any, **kwargs: Any) -> None:
        record["seed"] = value
        original(value, *args, **kwargs)

    generator.__dict__["seed"] = seed_
    try:
        if seed is not None:
            kiln_math.random_seed(seed)
        yield record
    finally:
        generator.__dict__.pop("seed", None)


def _parameters(app: App) -> list[tuple[str, Any]]:
    """The Parameters an app holds, as (label, Parameter): those of its Guis (and of its
    ``SynthPanel``'s), labelled ``"<Gui title>/<path>"``, and any it holds directly, labelled
    by path. A title that repeats gets a number from its second Gui on (``"Controls (2)"``),
    so every label names one Parameter and a trace's params can be set again."""
    from kiln.gui import Gui, Parameter
    from kiln.gui.synth_panel import SynthPanel

    found: list[tuple[str, Any]] = []
    seen: set[int] = set()
    titles: dict[str, int] = {}

    def add(label: str, parameter: Any) -> None:
        if id(parameter) not in seen:  # the same Gui held under two names
            seen.add(id(parameter))
            found.append((label, parameter))

    def add_gui(gui: Gui) -> None:
        if id(gui) in seen:
            return
        seen.add(id(gui))
        titles[gui.title] = number = titles.get(gui.title, 0) + 1
        title = gui.title if number == 1 else f"{gui.title} ({number})"
        for path, parameter in gui._saved():
            add(f"{title}/{path}", parameter)

    for value in vars(app).values():
        if isinstance(value, Gui):
            add_gui(value)
        elif isinstance(value, SynthPanel):
            for gui in value.panels:
                add_gui(gui)
        elif isinstance(value, Parameter):
            add(value.path, value)
    return found


def _find(entries: list[tuple[str, str, str]], name: str) -> int:
    """The index of the (label, path, name) entry ``name`` means.

    ``name`` is a label (``"Gui title/path"``), a path or a name, tried in that order; the
    first that matches exactly one entry wins.

    Raises:
        ValueError: No entry matches, or several do.
    """
    matches = [i for i, (label, path, _) in enumerate(entries) if name in (label, path)]
    if not matches:
        matches = [i for i, (_, _, own) in enumerate(entries) if own == name]
    if len(matches) == 1:
        return matches[0]
    labels = [label for label, _, _ in entries]
    if matches:
        raise ValueError(
            f"the sketch has several parameters {name!r}: name one as "
            f"'<Gui title>/<path>', from {labels}"
        )
    raise ValueError(
        f"the sketch has no parameter {name!r}; it has {labels or 'none'} "
        "(keep a kiln.Gui or Parameter on the app, as self.gui = kiln.Gui(...))"
    )


def _entries(app: App) -> list[tuple[str, str, str]]:
    """The (label, path, name) of every Parameter the app holds."""
    return [(label, p.path, p.name) for label, p in _parameters(app)]


def _set_parameter(app: App, name: str, value: Any, *, required: bool) -> Any:
    """Sets the Parameter ``name`` to ``value`` and returns it; None if it is not there yet.

    With ``required`` False a missing or ambiguous name returns None (the sketch makes its
    Parameters in ``setup``).
    """
    found = _parameters(app)
    try:
        parameter = found[_find([(label, p.path, p.name) for label, p in found], name)][1]
    except ValueError:
        if required:
            raise
        return None
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        low, high = parameter.min, parameter.max
        if (low is not None and value < low) or (high is not None and value > high):
            raise ValueError(f"{name} = {value} is outside its range [{low}, {high}]")
    parameter.value = value
    return parameter


def _configured(
    app: App, values: dict[str, Any], skip: str | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Makes ``app`` set each Parameter in ``values`` right after its ``setup``.

    They are set before ``setup`` too if they already exist (a Gui made in ``__init__``).
    Returns two dicts that ``setup`` fills: each value as its Parameter holds it (an int
    Parameter rounds, for instance), and every Parameter's value once that is done (leaving
    out the one ``skip`` names), which is what frame 0 starts from: the values a replay sets.
    """
    applied: dict[str, Any] = {}
    started: dict[str, Any] = {}
    setup = app.setup

    def set_up() -> None:
        for name, value in values.items():
            _set_parameter(app, name, value, required=False)
        setup()
        for name, value in values.items():
            applied[name] = _set_parameter(app, name, value, required=True).value
        started.update(_values(app, skip))

    app.__dict__["setup"] = set_up
    return applied, started


def _values(app: App, skip: str | None = None) -> dict[str, Any]:
    """Each Parameter's value now, by label, leaving out the one ``skip`` names."""
    found = _parameters(app)
    left_out = found[_find(_entries(app), skip)][0] if skip is not None else None
    return {label: p.value for label, p in found if label != left_out}


def _show(request: dict[str, Any]) -> dict[str, Any]:
    with _seeding(request.get("seed")) as record:  # before the app is made: __init__ draws too
        _forget_sound()
        app = _load_target(request["target"])()
        _, started = _configured(app, request.get("params") or {})
        arrays = _render(request, request["indices"], app)
    return {
        "arrays": arrays,
        "params": started,
        "seed": record["seed"],
        "code": _code(request["target"]),
    }


def _sweep(request: dict[str, Any]) -> dict[str, Any]:
    name = request["param"]
    rows = []
    applied = []
    others: dict[str, Any] = {}
    app: App | None = None
    with _seeding(None) as record:
        for value in request["values"]:
            _cancel.check()
            app = None  # the last row's instruments free their slots before this row's begin
            _forget_sound()
            # The sketch is loaded again per row, so each row starts from the sketch's own
            # module as well as its own setup, and the load arms every Agent step again
            # (agent.rearm): a step frozen on a kept helper's class reads this row's value of
            # a module global, not the first row's.
            app = _load_target(request["target"])()
            row, others = _configured(app, {name: value}, skip=name)
            rows.append(_render(request, request["indices"], app))
            applied.append(row[name])
    return {
        "arrays": rows,
        "values": applied,
        "params": others,
        "seed": record["seed"],
        "code": _code(request["target"]),
    }


def _listen(request: dict[str, Any]) -> dict[str, Any]:
    from kiln.sound import offline
    from kiln.sound._shared import H_SR, block
    from kiln.testing import pinned_clock, render_frames

    factory = _load_target(request["target"])
    fps, seconds = request["fps"], request["seconds"]
    rate = int(block[H_SR])
    offline._reset()  # every listen starts from silence at sample 0
    with _seeding(request.get("seed")) as record, pinned_clock(fps), offline.rendering():
        app = factory()
        _, started = _configured(app, {})
        with _sound_alongside(app, fps, always=True, keep=True) as sound:
            render_frames(app, frames=math.ceil(seconds * fps), size=(64, 64))
    return {
        "samples": np.concatenate(sound.chunks)[: round(seconds * rate)],
        "rate": rate,
        "params": started,
        "seed": record["seed"],
        "code": _code(request["target"]),
    }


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
    controllers = tempfile.mkdtemp(prefix="kiln-notebook-controllers-")
    atexit.register(shutil.rmtree, controllers, ignore_errors=True)
    os.environ["KILN_CONTROLLERS_DIR"] = controllers
    try:
        import kiln.testing  # noqa: F401  # load Kiln before the first request
    except BaseException as error:
        conn.send({"id": None, "ok": False, "error": _describe(error)})
        return
    _keep_unchanged_modules()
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


@contextmanager
def _held(lock: threading.Lock) -> Iterator[None]:
    """Holds ``lock``, waiting in short steps, so an interrupt during the wait or just after
    it releases the lock."""
    acquired = False
    try:
        while not acquired:
            acquired = lock.acquire(timeout=_POLL)
        yield
    finally:
        if acquired:
            lock.release()


class _Worker:
    """The warm worker process and the pipe to it. One request at a time."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.process: BaseProcess | None = None
        self.conn: Connection | None = None
        self.replies: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self.next_id = 0
        self.abandoned: set[int] = set()  # cancelled requests whose replies are still due

    def held(self) -> AbstractContextManager[None]:
        """Holds the worker; see ``_held``."""
        return _held(self.lock)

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
        _close_at_exit_once()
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
_exit_hook = False


def _close_at_exit() -> None:
    """Ends the worker and closes the windows when the caller exits. The caller's
    ``multiprocessing`` exit handler would SIGTERM them first (and wait for them with no
    limit); this runs ahead of it, since handlers run last registered first. It does not wait
    for a request in progress: the process is ending."""
    _worker.stop()
    for window in list(_windows):
        window._stop_own()


def _close_at_exit_once() -> None:
    """Registers ``_close_at_exit`` with ``atexit``, when the first process has started."""
    global _exit_hook
    if not _exit_hook:
        _exit_hook = True
        atexit.register(_close_at_exit)


def shutdown() -> None:
    """Ends the render worker (the next ``kiln.show`` starts a new one) and closes every window
    ``kiln.launch`` opened."""
    with _worker.held():
        _worker.stop()
    for window in list(_windows):
        window._stop_own()


def _hash(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:12]


def _digest_code(code: types.CodeType, into: Any) -> None:
    """Feeds a code object's instructions, names and constants (nested code too) to a hash."""
    into.update(code.co_code)
    into.update(repr((code.co_names, code.co_varnames, code.co_freevars)).encode())
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            _digest_code(constant, into)
        else:
            into.update(repr(constant).encode())


def _digest(obj: Any, into: Any, depth: int = 0) -> None:
    """Feeds what a class or function is made of to a hash, in a way that is the same on every
    run (a pickle of it is not: it holds a fresh id each time)."""
    if isinstance(obj, (staticmethod, classmethod)):
        obj = obj.__func__
    if isinstance(obj, property):
        for accessor in (obj.fget, obj.fset, obj.fdel):
            _digest(accessor, into, depth)
    elif isinstance(obj, types.FunctionType):
        _digest_code(obj.__code__, into)
        into.update(repr(obj.__defaults__ if _simple(obj.__defaults__) else None).encode())
    elif isinstance(obj, type) and depth < 3:
        for name, member in sorted(vars(obj).items()):
            if name not in ("__module__", "__dict__", "__weakref__", "__doc__"):
                into.update(name.encode())
                _digest(member, into, depth + 1)
        for base in obj.__bases__:
            into.update(base.__qualname__.encode())
    elif _simple(obj):
        into.update(repr(obj).encode())
    else:
        into.update(type(obj).__qualname__.encode())


def _simple(value: Any) -> bool:
    """Whether ``repr(value)`` is the same on every run (no object addresses)."""
    if isinstance(value, (tuple, list)):
        return all(_simple(item) for item in value)
    return value is None or isinstance(value, (bool, int, float, str, bytes))


def _code_hash(target: Callable[..., Any], pickled: bytes) -> str:
    """A hash of a class or function that is the same for the same code: of its source when
    Python can find it, else of its code objects, else (a partial, a callable object) of the
    pickle, which differs from run to run."""
    try:
        return _hash(inspect.getsource(target).encode())
    except (OSError, TypeError):
        pass
    if isinstance(target, (type, types.FunctionType)):
        digest = hashlib.sha1()
        _digest(target, digest)
        return digest.hexdigest()[:12]
    return _hash(pickled)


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
        return {"path": str(file), "name": name, "code": _hash(file.read_bytes())}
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
        data = cloudpickle.dumps(target)
        return {"pickle": data, "code": _code_hash(target, data)}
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
    params: Mapping[str, Any] | None = None,
    seed: int | None = None,
    pixel_ratio: float = 1.0,
) -> Frames:
    """Renders frames of a sketch in the warm worker process and returns them as ``Frames``.

    The last expression of a cell shows the frames inline. The clock is pinned (see
    ``kiln.testing.pinned_clock``), so the same call gives the same pixels. A sketch with
    instruments has its sound rendered offline as the frames go, so what it draws from the
    sound (``kiln.master.spectrum`` and the like) is what the sound makes. The first call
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
        params: Parameter values to set right after the sketch's ``setup``, by name, path
            or ``"<Gui title>/<path>"`` as for ``kiln.sweep``: pass a ``Frames.params`` to
            render those frames again.
        seed: Seeds ``kiln.random`` before the sketch runs (the sketch may seed it again).
        pixel_ratio: Pixels per point of the frames; 2 renders as a Retina window does.

    Returns:
        The frames, one per time in ``at`` (or per frame), with their ``params``, ``seed``
        and ``code`` hash.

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
    if not (math.isfinite(pixel_ratio) and pixel_ratio > 0):
        raise ValueError(f"pixel_ratio is a finite number above 0, got {pixel_ratio!r}")
    request = _target(target)
    reply = _worker.ask(
        "show",
        target=request,
        indices=indices,
        size=size,
        fps=fps,
        params=dict(params or {}),
        seed=seed,
        pixel_ratio=pixel_ratio,
    )
    return Frames(
        reply["arrays"], times, reply["params"], reply["seed"], reply["code"], pixel_ratio
    )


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
    request = _target(target)
    reply = _worker.ask(
        "sweep",
        target=request,
        param=name,
        values=values,
        indices=indices,
        size=size,
        fps=fps,
    )
    return Sweep(
        name,
        reply["values"],
        times,
        reply["arrays"],
        reply["params"],
        reply["seed"],
        reply["code"],
    )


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
    request = _target(target)
    reply = _worker.ask("listen", target=request, seconds=float(seconds), fps=fps)
    return Sound(reply["samples"], reply["rate"], reply["params"], reply["seed"], reply["code"])


# --- the live window --------------------------------------------------------------------

_windows: list[Any] = []  # the windows launched and not yet stopped, oldest first
_launching = threading.Lock()  # one launch at a time: it may replace windows


class _Params:
    """A live window's Parameters: ``window.params.speed = 2`` sets one in the window.

    Names are those of ``kiln.sweep``: ``"<Gui title>/<path>"``, a path or an unambiguous
    name; ``params["Flow/speed"]`` takes names that are not identifiers. A read gives the last
    value the window reported (a set returns after the window has applied it, so it reads back
    at once; a change made in the Gui panel arrives within a frame).
    """

    def __init__(self, window: "LiveWindow") -> None:
        object.__setattr__(self, "_window", window)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):  # IPython and the kernels probe for _repr_* and the like
            raise AttributeError(name)
        return self._window._current()._get(name)

    def __setattr__(self, name: str, value: Any) -> None:
        self._window._current()._set(name, value)

    def __getitem__(self, name: str) -> Any:
        return self._window._current()._get(name)

    def __setitem__(self, name: str, value: Any) -> None:
        self._window._current()._set(name, value)

    def keys(self) -> list[str]:
        return [label for label, _, _ in self._window._current()._entries]

    def __dir__(self) -> list[str]:
        entries = self._window._current()._entries
        return sorted({*self.keys(), *(name for _, _, name in entries)})

    def __repr__(self) -> str:
        return repr(dict(self._window._current()._values))


class LiveWindow:
    """A sketch running in its own window, from ``kiln.launch``.

    Attributes:
        params: The sketch's Parameters, by the names ``kiln.sweep`` uses (``window.params.speed``,
            or ``window.params["Flow/speed"]``): set one to change the running sketch, read
            one to see what the window holds.
        error: The error that ended the window, or None.
        dropped: The Parameters of the window this one replaced that it could not take over
            (they no longer exist, or their range changed), by label; ``[]`` otherwise.
        restarted_as: The ``LiveWindow`` that replaced this one when its sketch was launched
            again (see ``launch``), or None. This handle then forwards to it: ``params``,
            ``snapshot``, ``alive`` and ``stop`` act on the newest window.

    See also: ``launch``, ``Snapshot``, ``shutdown``.
    """

    def __init__(
        self, process: BaseProcess, conn: Connection, code: str, title: str, key: Any = None
    ) -> None:
        self._process = process
        self._conn = conn
        self._code = code
        self._title = title
        self._key = key  # what launching the same sketch again is matched on
        self._send = threading.Lock()
        self._pending: dict[int, queue.Queue[dict[str, Any] | None]] = {}
        self._next_id = 0
        self._ready: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._gone = threading.Event()
        self._entries: list[tuple[str, str, str]] = []
        self._values: dict[str, Any] = {}
        self.error: str | None = None
        self.dropped: list[str] = []
        self.restarted_as: LiveWindow | None = None
        self.params = _Params(self)
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        _windows.append(self)

    # what the window tells us, on a thread of ours

    def _read(self) -> None:
        try:
            while True:
                self._dispatch(self._conn.recv())
        except (EOFError, OSError):  # the window process is gone
            pass
        except Exception as error:  # an unreadable message: say so, then stop listening
            self.error = self.error or f"the window's messages could not be read: {error!r}"
        self._process.join(2.0)  # it is exiting: reap it, so a closed window leaves no zombie
        self._gone.set()
        self._ready.put(None)
        for waiting in list(self._pending.values()):
            waiting.put(None)
        try:
            self._conn.close()
        except OSError:
            pass
        if self in _windows:  # a window that closed itself (ESC) is not ours to stop any more
            _windows.remove(self)

    def _dispatch(self, message: dict[str, Any]) -> None:
        kind = message["kind"]
        if kind == "ready":
            self._entries = [(label, path, name) for label, path, name in message["entries"]]
            self._values.update(message["values"])
            self._code = message["code"]  # the window's own hash, with the modules it loaded
            self.dropped = message["dropped"]
            self._ready.put(message)
        elif kind == "changed":
            self._values[message["label"]] = message["value"]
        elif kind == "died":
            self.error = message["error"]
            self._ready.put(None)
        elif (waiting := self._pending.get(message["id"])) is not None:
            waiting.put(message)

    def _wait(
        self, replies: queue.Queue[dict[str, Any] | None], timeout: float, late: str
    ) -> dict[str, Any]:
        """The next message on ``replies``, waiting in short steps so an interrupt lands.

        Raises ``NotebookError(late)`` after ``timeout`` seconds.
        """
        deadline = time.monotonic() + timeout
        while True:
            try:
                reply = replies.get(timeout=_POLL)
            except queue.Empty:
                if self._process.is_alive() and time.monotonic() > deadline:
                    raise NotebookError(late) from None
                if self._process.is_alive():
                    continue
                reply = None
            if reply is None:
                raise NotebookError(self.error or "the window has closed")
            return reply

    def _await_ready(self, timeout: float) -> None:
        late = f"the window was not ready in {timeout:g} s (raise launch's ready_timeout)"
        try:
            self._wait(self._ready, timeout, late)
        except BaseException as error:
            self.stop()
            if self.error:
                raise NotebookError(f"the sketch failed in its window: {self.error}") from None
            raise error from None

    def _request(self, kind: str, late: str, **fields: Any) -> dict[str, Any]:
        if not self.alive:
            raise NotebookError(self.error or "the window has closed")
        with self._send:
            self._next_id += 1
            request_id = self._next_id
            replies: queue.Queue[dict[str, Any] | None] = queue.Queue()
            self._pending[request_id] = replies
            try:
                self._conn.send({"id": request_id, "kind": kind, **fields})
            except OSError:
                self._pending.pop(request_id, None)
                raise NotebookError("the window has closed") from None
        try:
            reply = self._wait(replies, _REPLY_TIMEOUT, late)
        finally:
            self._pending.pop(request_id, None)
        if not reply["ok"]:
            raise NotebookError(reply["error"])
        return reply

    # the Parameters

    def _label(self, name: str) -> str:
        try:
            return self._entries[_find(self._entries, name)][0]
        except ValueError as error:
            raise AttributeError(str(error)) from None

    def _get(self, name: str) -> Any:
        return self._values[self._label(name)]

    def _set(self, name: str, value: Any) -> None:
        label = self._label(name)
        busy = (
            f"the window did not answer in {_REPLY_TIMEOUT:g} s; it is busy, and will still "
            f"set {name!r} when it gets to it"
        )
        self._request("set", busy, name=label, value=value)

    # the handle

    def _current(self) -> "LiveWindow":
        """The newest window this handle was replaced by, or the handle itself."""
        window = self
        while window.restarted_as is not None:
            window = window.restarted_as
        return window

    @property
    def alive(self) -> bool:
        """Whether the window is open: False once it is closed (ESC, its button, ``stop``)."""
        current = self._current()
        if current is not self:
            return current.alive
        return not self._gone.is_set() and self._process.is_alive()

    def snapshot(self) -> Snapshot:
        """Reads back the frame the window draws next, with every Parameter value.

        The frame is the sketch's art, as ``kiln.show`` renders it (the Gui panels are left
        out). It carries ``t``, the window's clock in seconds when the frame began, the
        ``params``, ``seed``, ``size`` and ``fps``; for a sketch that draws from its
        Parameters and the time, ``kiln.show`` with them gives the same pixels (pass
        ``size``, ``pixel_ratio`` and ``fps`` of the snapshot too).

        Raises:
            NotebookError: The window has closed, or drew no frame in 10 s (a minimised
                window keeps taking Parameter sets, but draws nothing).
            KeyboardInterrupt: As for ``kiln.show``.
        """
        current = self._current()
        if current is not self:
            return current.snapshot()
        late = f"the window drew no frame in {_REPLY_TIMEOUT:g} s (minimised, or busy?)"
        reply = self._request("snapshot", late)
        return Snapshot(
            [reply["pixels"]],
            [reply["t"]],
            reply["values"],
            reply["seed"],
            self._code,
            reply["pixel_ratio"],
            reply["size"],
            reply["fps"],
        )

    def stop(self) -> None:
        """Closes the window and ends its process. Safe to call twice, or on a closed window.

        A handle that was replaced stops the window that replaced it.
        """
        self._current()._stop_own()

    def _stop_own(self) -> None:
        process = self._process
        if process.pid is not None:  # not started, if an interrupt came early
            if process.is_alive():
                try:
                    with self._send:
                        self._conn.send({"kind": "stop"})
                except (OSError, ValueError):
                    pass
                process.join(3.0)
            if process.is_alive():
                process.terminate()
                process.join(2.0)
            if process.is_alive():
                process.kill()
            process.join()  # reaps it
        self._reader.join(1.0)
        self._gone.set()
        try:
            self._conn.close()
        except OSError:
            pass
        if self in _windows:
            _windows.remove(self)

    def __repr__(self) -> str:
        if self.restarted_as is not None:
            return f"<kiln live window {self._title!r}, replaced by {self._current()!r}>"
        return f"<kiln live window {self._title!r}, {'open' if self.alive else 'closed'}>"


def _identity(target: Target, request: dict[str, Any]) -> tuple[str, ...] | None:
    """What makes two launches the same sketch: its file and name, or its module and qualname."""
    if "path" in request:
        return ("path", request["path"], request["name"])
    module, qualname = getattr(target, "__module__", None), getattr(target, "__qualname__", None)
    return None if module is None or qualname is None else ("object", module, qualname)


def launch(
    target: Target,
    *,
    size: Sequence[int] = (1024, 768),
    title: str | None = None,
    fps: float | None = None,
    seed: int | None = None,
    ready_timeout: float = 60.0,
) -> LiveWindow:
    """Opens a sketch in its own window and returns a handle to it.

    The window runs in a separate process, on that process's main thread, and takes focus as
    any Kiln window does (it is the one you asked for). The call returns once the window is
    up and the sketch's ``setup`` has run, and does not wait for it to close. Set the
    handle's ``params`` to change the running sketch, which reads its Parameters live (as the
    Gui does); a change made in the Gui panel shows in ``params``. Parameters made after
    ``setup`` are not seen.

    Launching a sketch again replaces its window: when a window of the same sketch is still
    open (the same file and name, or a class or function with the same module and qualified
    name, as when a cell that defines it runs again), the new window opens with the old
    one's current Parameter values, then the old window closes. A Parameter the new code no
    longer has, or whose range no longer holds the value, is dropped and listed in the new
    handle's ``dropped`` (with a warning). The old handle forwards to the new one
    (``restarted_as``). Other sketches get their own windows. The new window opens while the
    old one is still up, so a sketch that holds a camera or an audio or MIDI port briefly
    has two owners of it.

    The window process is a daemon of the calling process, so a sketch that starts processes
    of its own (``multiprocessing``) fails in it.

    Args:
        target: As for ``kiln.show``.
        size: The window size in points, (width, height).
        title: The window title; the sketch's name by default.
        fps: The target frame rate, ``kiln.clock.target_fps``; None keeps Kiln's default.
        seed: Seeds ``kiln.random`` before the sketch runs.
        ready_timeout: How long to wait for the window and the sketch's ``setup``, in
            seconds; a sketch with a long first compile may need more.

    Returns:
        The ``LiveWindow``: ``params``, ``snapshot()``, ``alive``, ``stop()``.

    Raises:
        ValueError: ``size`` or ``fps`` is wrong.
        NotebookError: The window could not open or the sketch's ``setup`` failed; the
            message is the sketch's, with its traceback frames.
        KeyboardInterrupt: Raised while it waits for the window; the window is closed.
    """
    if len(size) != 2 or min(size) < 1:
        raise ValueError(f"size is (width, height) above 0, got {size!r}")
    if fps is not None and not (math.isfinite(fps) and fps > 0):
        raise ValueError(f"fps is None or a finite number above 0, got {fps!r}")
    if not (math.isfinite(ready_timeout) and ready_timeout > 0):
        raise ValueError(
            f"ready_timeout is a finite number of seconds above 0, got {ready_timeout!r}"
        )
    from kiln import _notebook_ipc

    request = _target(target)
    if title is None:
        title = f"kiln: {request.get('name') or getattr(target, '__name__', 'sketch')}"
    key = _identity(target, request)
    with _held(_launching):  # the choice of what to replace and the swap are one step
        replaced = [w for w in list(_windows) if key is not None and w._key == key and w.alive]
        carried = []  # the newest of them hands over its Parameter values
        if replaced:
            newest = replaced[-1]
            carried = [(*entry, newest._values[entry[0]]) for entry in newest._entries]
        context = multiprocessing.get_context("spawn")
        conn, child = context.Pipe()
        process = context.Process(
            target=_notebook_ipc.window_main,
            args=(child, request, (int(size[0]), int(size[1])), title, fps, seed, carried),
            daemon=True,
        )
        try:
            process.start()
        finally:
            child.close()
        _close_at_exit_once()
        window = LiveWindow(process, conn, request["code"], title, key)
        window._await_ready(ready_timeout)
        for old in replaced:
            old.restarted_as = window
            old._stop_own()
    if window.dropped:
        warnings.warn(
            f"kiln.launch: the new code has no room for these Parameters of the window it "
            f"replaced, dropped: {window.dropped}",
            stacklevel=2,
        )
    return window


__all__ = [
    "Frames",
    "LiveWindow",
    "NotebookError",
    "Snapshot",
    "Sound",
    "Sweep",
    "launch",
    "listen",
    "show",
    "shutdown",
    "sweep",
]
