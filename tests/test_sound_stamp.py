"""LAYOUT_ID follows the sources: an edit to the kernel alone changes the stamp."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import kiln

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
