"""LAYOUT_ID follows the sources compiled code depends on, and only those."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import kiln
from kiln.sound import _shared

STAMP = "from kiln.sound._shared import LAYOUT_ID; print(repr(LAYOUT_ID))"


def _stamp(root: Path) -> str:
    out = subprocess.run(
        [sys.executable, "-c", STAMP],
        cwd=root,
        env={"PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


@pytest.mark.slow
def test_layout_id_changes_with_a_kernel_only_edit(tmp_path):
    src = Path(kiln.__file__).parent
    a, b = tmp_path / "a", tmp_path / "b"
    for root in (a, b):
        shutil.copytree(src, root / "kiln", ignore=shutil.ignore_patterns("__pycache__"))
    assert _stamp(a) == _stamp(b)  # same sources, different paths: same stamp
    kernel = b / "kiln" / "sound" / "_kernel.py"
    kernel.write_text(kernel.read_text() + "\n# an edit\n")
    assert _stamp(a) != _stamp(b)


def _copy(tmp_path: Path) -> Path:
    """A copy of the sound folder; the stamp reads only the copy, never the real sources."""
    shutil.copytree(
        Path(kiln.__file__).parent,
        tmp_path / "kiln",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    return tmp_path / "kiln" / "sound"


def _append(path: Path) -> None:
    path.write_text(path.read_text() + "\n# an edit\n")


def test_an_edit_to_a_module_no_compiled_code_imports_keeps_the_stamp(tmp_path):
    # Editing a preset, a docstring or a comment must not throw the Numba cache away.
    folder = _copy(tmp_path)
    before = _shared._layout_id(folder)
    for name in ("presets.py", "effects.py", "sequencer.py", "instrument.py", "__init__.py"):
        _append(folder / name)
    assert _shared._layout_id(folder) == before


@pytest.mark.parametrize(
    "name",
    ["_kernel.py", "_shared.py", "_fntable.py", "_events.py", "dsp/osc.py", "dsp/fx.py"]
    + ["fxc/__init__.py", "fxc/reverb.py", "fxc/bank.py"],
)
def test_an_edit_to_compiled_code_or_what_it_imports_changes_the_stamp(tmp_path, name):
    folder = _copy(tmp_path)
    before = _shared._layout_id(folder)
    _append(folder / name)
    assert _shared._layout_id(folder) != before


def test_every_module_with_compiled_code_and_every_kiln_import_of_one_is_hashed(tmp_path):
    # Cross-checks the hashed set against a plain-text read of the sources, so a
    # change to how the set is derived cannot drop a file unnoticed.
    folder = _copy(tmp_path)
    hashed = {path.relative_to(folder).as_posix() for path in _shared._compiled_sources(folder)}
    numba = re.compile(r"^\s*(?:from numba\b|import numba\b)", re.MULTILINE)
    imports = re.compile(
        r"^\s*from kiln\.sound((?:\.\w+)*) import (\([^)]*\)|[^\n]+)", re.MULTILINE
    )
    compiled = {
        path.relative_to(folder).as_posix()
        for path in folder.rglob("*.py")
        if numba.search(path.read_text())
    }
    assert compiled <= hashed
    assert {"_kernel.py", "fxc/reverb.py", "dsp/osc.py"} <= compiled  # the text read finds them
    # What compiled code does not depend on, and so may change without a recompile.
    assert {path.relative_to(folder).as_posix() for path in folder.rglob("*.py")} - hashed == {
        "__init__.py",
        "_bind.py",
        "arpeggiator.py",
        "drums.py",
        "effects.py",
        "instrument.py",
        "offline.py",
        "player.py",
        "presets.py",
        "sequencer.py",
        "stream.py",
    }
    wanted = set()
    for rel in hashed:
        for module, names in imports.findall((folder / rel).read_text()):
            package = Path(*module.split(".")[1:])  # "" for kiln.sound itself
            if not module:  # kiln/sound/__init__.py is not hashed: only submodules may come from it
                for item in re.sub(r"#[^\n]*|[()]", "", names).split(","):
                    item = item.split()[0] if item.split() else ""
                    assert item == "" or (folder / f"{item}.py").is_file(), (rel, item)
            for name in re.findall(r"\w+", re.sub(r"#[^\n]*", "", names)):
                for candidate in (package / f"{name}.py", package / name / "__init__.py"):
                    if (folder / candidate).is_file():
                        wanted.add(candidate.as_posix())
            if module and (folder / package / "__init__.py").is_file():  # runs on import
                wanted.add((package / "__init__.py").as_posix())
    assert wanted <= hashed, wanted - hashed


def test_a_module_that_imports_numba_starts_the_search_however_it_spells_the_decorator(tmp_path):
    folder = _copy(tmp_path)
    before = _shared._layout_id(folder)
    (folder / "extra.py").write_text(
        "import numba\n"
        "from numba import njit as nj\n"
        "from kiln.sound.presets import PRESETS\n"
        "from kiln.sound import sequencer\n"
        "@nj\n"
        "def f():\n    return len(PRESETS)\n"
        "def g():\n    return 1\n"
        "h = numba.njit(cache=True)(g)\n"
    )
    hashed = {
        path.relative_to(folder).as_posix()
        for path in _shared._compiled_sources(folder)
        if path.is_relative_to(folder)
    }
    assert {"extra.py", "presets.py", "sequencer.py"} <= hashed  # and kiln modules outside sound
    assert _shared._layout_id(folder) != before
    after = _shared._layout_id(folder)
    _append(folder / "presets.py")  # what the aliased decorator's module imports: now hashed
    assert _shared._layout_id(folder) != after


LFO_STEPS = """
from kiln.sound import _kernel  # clears stale caches, as before every compile
import numpy as np
from kiln.sound.dsp import lfo, osc
st = np.zeros(3)
osc.seed(st, 2, 1)
print([lfo.lfo(st, 0, 0.5, lfo.SAMPLE_HOLD, 2) for _ in range(4)])
"""


def _lfo_steps(root: Path) -> str:
    out = subprocess.run(
        [sys.executable, "-c", LFO_STEPS],
        cwd=root,
        env={"PYTHONPATH": str(root)},  # no NUMBA_CACHE_DIR: the caches sit beside the sources
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


@pytest.mark.slow
def test_an_osc_only_edit_reaches_the_lfo_that_inlines_it(tmp_path):
    # lfo.lfo inlines osc.white, and Numba keys lfo's cache on lfo.py alone: the
    # sound package's cache hygiene must clear dsp/'s cache folder too.
    src = Path(kiln.__file__).parent
    shutil.copytree(src, tmp_path / "kiln", ignore=shutil.ignore_patterns("__pycache__"))
    before = _lfo_steps(tmp_path)  # compiles and caches lfo with the real white noise
    assert (tmp_path / "kiln" / "sound" / "dsp" / "__pycache__").is_dir()
    osc_py = tmp_path / "kiln" / "sound" / "dsp" / "osc.py"
    edited = osc_py.read_text().replace(
        "    return s * (1.0 / 2147483648.0) - 1.0", "    return 0.25  # an edit"
    )
    assert edited != osc_py.read_text()
    osc_py.write_text(edited)
    after = _lfo_steps(tmp_path)
    assert before != after and after == "[0.0, 0.25, 0.25, 0.25]", (before, after)
