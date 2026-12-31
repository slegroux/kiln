"""What ``kiln.run(reload=True)`` adds: a running sketch takes up edits to its files.

The files watched are the script and the modules it imports that are the sketch's own (not
Kiln's, the standard library's or site-packages'), and the shader files it loaded. When one is
saved, its module and the modules that import from it run again, each in its own namespace, and
every object made from one of their classes gets the new class of the same name, so the sketch
and whatever it holds keep their values and have the new methods. A function kept elsewhere (a
panel's callback, say) gets the new code too.

An edit is on trial until the sketch has drawn a frame with it: if anything raises before then,
all of the above is put back.
"""

import ast
import dis
import enum
import gc
import importlib.util
import os
import sys
import sysconfig
import time
import traceback
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from kiln._unattended import Errors

LOOK_EVERY = 0.1  # seconds; an edit is taken up once two looks in a row find the same files
# The name the script runs under again, so that its ``if __name__ == "__main__":`` part does not.
# multiprocessing gives its workers' copy of the script the same one.
_AGAIN = "__mp_main__"
STDLIB = os.path.realpath(sysconfig.get_path("stdlib"))

shader_files: set[str] = set()  # the shader files loaded so far
loading = False  # whether the sketch's files are running again


class ReachedRun(BaseException):
    """Raised by ``kiln.run`` in a script that runs again: what follows it is not for now."""


def reloadable(name: str, file: str) -> bool:
    """Whether the module ``name`` at ``file`` is one a sketch could have brought in: not
    Kiln's, the standard library's or site-packages', and not a sketch file run by path."""
    if name.startswith(("__", "_kiln_sketch_")) or name.split(".")[0] == "kiln":
        return False
    parts = Path(file).parts
    return not ("site-packages" in parts or "dist-packages" in parts or file.startswith(STDLIB))


def _stamp(path: str) -> tuple[int, int] | None:
    try:
        stat = os.stat(path)
    except OSError:
        return None  # not there: an editor may be about to put it back
    return stat.st_size, stat.st_mtime_ns


def _own_modules() -> dict[str, str]:
    """The sketch's modules now loaded: name -> file."""
    found = {}
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if not isinstance(file, str) or not file.endswith(".py"):
            continue
        if name == "__main__" or reloadable(name, file):
            found[name] = os.path.abspath(file)
    return found


def _imports(tree: ast.Module, package: str) -> set[str]:
    """The modules the code of ``tree`` takes something from, by full name."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = importlib.util.resolve_name("." * node.level + base, package)
            for alias in node.names:
                inner = f"{base}.{alias.name}"
                names.add(inner if inner in sys.modules else base)
    return names


def _to_run(changed: set[str], imports: dict[str, set[str]]) -> list[str]:
    """The modules ``changed`` and those that import from them, each after what it imports."""
    again = set(changed)
    while more := {name for name in imports if name not in again and imports[name] & again}:
        again |= more
    order: list[str] = []
    seen: set[str] = set()

    def visit(name: str) -> None:
        if name in seen or name not in imports:
            return
        seen.add(name)
        for other in sorted(imports[name]):
            visit(other)
        if name in again:
            order.append(name)

    for name in imports:
        visit(name)
    return order


def _function(value: Any) -> types.FunctionType | None:
    if isinstance(value, (staticmethod, classmethod)):
        value = value.__func__
    return value if isinstance(value, types.FunctionType) else None


def _same_code(a: types.CodeType, b: types.CodeType) -> bool:
    """Whether two functions do the same, wherever their lines are in the file."""
    ours, theirs = list(dis.get_instructions(a)), list(dis.get_instructions(b))
    if len(ours) != len(theirs):
        return False
    for x, y in zip(ours, theirs, strict=True):
        if isinstance(x.argval, types.CodeType) and isinstance(y.argval, types.CodeType):
            if not _same_code(x.argval, y.argval):
                return False
        elif x.opcode != y.opcode or repr(x.argval) != repr(y.argval):
            return False
    return True


def _pairs(before: dict, after: dict, homes: set[str]) -> Iterator[tuple[Any, Any]]:
    """The functions and classes two runs of a module both define, as (old, new)."""
    for name, old in list(before.items()):
        new = after.get(name)
        if old is new:
            continue
        old_function, new_function = _function(old), _function(new)
        if old_function is not None and new_function is not None:
            if old_function.__module__ in homes:
                yield old_function, new_function
        elif isinstance(old, type) and isinstance(new, type):
            if old.__module__ in homes and old.__qualname__ == new.__qualname__:
                yield old, new
                yield from _pairs(dict(vars(old)), dict(vars(new)), homes)


def _same_members(old: Any, new: Any) -> bool:
    if not (isinstance(old, enum.EnumType) and isinstance(new, enum.EnumType)):
        return False
    return _members(old) == _members(new)


def _members(kind: Any) -> list[tuple[str, str]]:
    return [(name, repr(member.value)) for name, member in kind.__members__.items()]


def _from_the_sketch(error: BaseException) -> types.TracebackType | None:
    """The error's traceback without the lines of this module that ran the file."""
    trace = error.__traceback__
    while trace is not None and trace.tb_frame.f_code.co_filename in (__file__, ast.__file__):
        trace = trace.tb_next
    return trace


class _Swap:
    """One edit's changes to the running program, which ``undo`` takes back."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.values = dict(vars(app))
        self.modules: list[tuple[types.ModuleType, dict]] = []
        self.functions: list[tuple[types.FunctionType, tuple]] = []
        self.objects: list[tuple[Any, type]] = []

    def run(self, names: list[str], codes: dict[str, types.CodeType]) -> None:
        """Runs the modules again and moves what the program holds over to the new code."""
        global loading
        classes: dict[int, tuple[type, type]] = {}
        functions = []
        loading = True
        try:
            for name in names:
                module = sys.modules[name]
                space = vars(module)
                before = dict(space)
                self.modules.append((module, before))
                self._clear(name, space)
                if name == "__main__":
                    sys.modules[_AGAIN] = module
                    space["__name__"] = _AGAIN
                try:
                    exec(codes[name], space)
                except ReachedRun:
                    pass
                finally:
                    space["__name__"] = name
                for old, new in _pairs(before, space, {name, _AGAIN}):
                    if not isinstance(old, type):
                        functions.append((old, new))
                    elif _same_members(old, new) and space.get(old.__name__) is new:
                        space[old.__name__] = old  # so a member kept on the sketch still compares
                    else:
                        classes[id(old)] = old, new
        finally:
            loading = False
        kind = type(self.app)
        if kind.__module__ in {*names, _AGAIN} and id(kind) not in classes:
            if any(kind is value for _, had in self.modules for value in had.values()):
                raise NameError(f"the sketch's class, {kind.__name__}, is gone")
        for old, new in functions:
            self._patch(old, new)
        for thing in gc.get_objects():
            pair = classes.get(id(type(thing)))
            if pair is not None:
                object.__setattr__(thing, "__class__", pair[1])
                self.objects.append((thing, pair[0]))

    @staticmethod
    def _clear(name: str, space: dict) -> None:
        # Names the edit took out must not linger; what the import system set stays.
        for key, value in list(space.items()):
            submodule = isinstance(value, types.ModuleType) and value.__name__ == f"{name}.{key}"
            if not submodule and not (key.startswith("__") and key.endswith("__")):
                del space[key]

    def _patch(self, old: types.FunctionType, new: types.FunctionType) -> None:
        if old.__code__.co_freevars != new.__code__.co_freevars:
            return
        cells = old.__closure__ or ()
        try:
            held = [cell.cell_contents for cell in cells]
            wanted = [cell.cell_contents for cell in new.__closure__ or ()]
        except ValueError:  # an empty cell
            return
        self.functions.append((old, (old.__code__, old.__defaults__, old.__kwdefaults__, held)))
        self._set(old, (new.__code__, new.__defaults__, new.__kwdefaults__, wanted))

    @staticmethod
    def _set(function: types.FunctionType, parts: tuple) -> None:
        function.__code__, function.__defaults__, function.__kwdefaults__, held = parts
        for cell, value in zip(function.__closure__ or (), held, strict=True):
            cell.cell_contents = value

    def undo(self) -> None:
        for thing, kind in self.objects:
            object.__setattr__(thing, "__class__", kind)
        for function, parts in self.functions:
            self._set(function, parts)
        for module, before in self.modules:
            vars(module).clear()
            vars(module).update(before)
        values = vars(self.app)
        values.clear()
        values.update(self.values)


class Edits:
    """Follows the files of a running sketch. The frame loop calls ``look`` before ``update``,
    then ``accept`` once the frame is drawn, or ``refuse`` if it raised."""

    def __init__(self, app: Any, errors: Errors | None = None) -> None:
        self._app = app
        self._errors = errors
        self._count = 0
        self._modules: dict[str, str] = {}
        self._stamps: dict[str, Any] = {}  # the files as the running code has them
        self._last: dict[str, Any] = {}  # as the last look found them
        self._looked = 0.0
        self._owed: set[str] = set()  # the files of a refused edit: they go in with the next
        self._extra: set[str] = set()  # files a refused edit failed in, not loaded yet
        self._trial: _Swap | None = None
        self._told = ""
        self._stamps = self._last = self._now()

    def _now(self) -> dict[str, Any]:
        if len(sys.modules) != self._count:
            self._count = len(sys.modules)
            self._modules = _own_modules()
        return {p: _stamp(p) for p in {*self._modules.values(), *shader_files, *self._extra}}

    def look(self) -> bool:
        """Takes up the files saved since the last look. Returns whether there were any."""
        now = time.monotonic()
        if now - self._looked < LOOK_EVERY:
            return False
        self._looked = now
        stamps = self._now()
        settled, self._last = stamps == self._last, stamps
        changed = {p for p, stamp in stamps.items() if stamp != self._stamps.setdefault(p, stamp)}
        if not changed or not settled or any(stamps[p] is None for p in changed):
            return False
        self._stamps = stamps
        self._owed |= changed
        self._take_up()
        return True

    def _take_up(self) -> None:
        self._told = ", ".join(sorted(os.path.basename(p) for p in self._owed))
        self._trial = swap = _Swap(self._app)
        try:
            codes, imports = {}, {}
            for name, file in self._modules.items():
                tree = ast.parse(Path(file).read_bytes(), file)
                codes[name] = compile(tree, file, "exec", dont_inherit=True)
                package = getattr(sys.modules[name], "__package__", None) or ""
                imports[name] = _imports(tree, package)
            changed = {name for name, file in self._modules.items() if file in self._owed}
            starts = self._starts()
            swap.run(_to_run(changed, imports), codes)
            for name, code in self._starts().items():
                if name in starts and not _same_code(starts[name], code):
                    self._told += f"; {name} changed too, and runs at the next start"
            agent = sys.modules.get("kiln.agents.agent")
            if agent is not None:  # a step reads the new values of its module
                agent.rearm()
            self._app.reloaded()
        except (Exception, SystemExit) as error:
            self.refuse(error)

    def _starts(self) -> dict[str, types.CodeType]:
        kind = type(self._app)
        found = {name: _function(getattr(kind, name, None)) for name in ("__init__", "setup")}
        return {name: function.__code__ for name, function in found.items() if function}

    def accept(self) -> None:
        """Keeps the edit on trial, if there is one."""
        if self._trial is None:
            return
        self._trial = None
        self._owed.clear()
        self._extra.clear()
        if self._errors is not None:
            self._errors.forget()
        self._tell(f"edit in at {time.strftime('%H:%M:%S')}: {self._told}")

    def refuse(self, error: BaseException) -> bool:
        """Undoes the edit on trial, if there is one, and prints ``error``. Returns whether
        there was."""
        swap, self._trial = self._trial, None
        if swap is None:
            return False
        swap.undo()
        files = [frame.filename for frame in traceback.extract_tb(error.__traceback__)]
        if isinstance(error, SyntaxError) and error.filename:
            files.append(error.filename)
        for file in map(os.path.abspath, files):
            if file.endswith(".py") and reloadable("", file) and file not in self._stamps:
                if not file.startswith(os.path.dirname(__file__) + os.sep):
                    self._extra.add(file)
        traceback.print_exception(type(error), error, _from_the_sketch(error))
        self._tell(f"edit refused, the last good version goes on: {self._told}")
        return True

    @staticmethod
    def _tell(line: str) -> None:
        print(f"kiln: {line}", file=sys.stderr, flush=True)
