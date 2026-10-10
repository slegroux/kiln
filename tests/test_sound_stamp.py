"""LAYOUT_ID follows the sources: an edit to the kernel alone changes the stamp."""

import shutil
import subprocess
import sys
from pathlib import Path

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


def test_layout_id_changes_with_a_kernel_only_edit(tmp_path):
    src = Path(kiln.__file__).parent
    a, b = tmp_path / "a", tmp_path / "b"
    for root in (a, b):
        shutil.copytree(src, root / "kiln", ignore=shutil.ignore_patterns("__pycache__"))
    assert _stamp(a) == _stamp(b)  # same sources, different paths: same stamp
    kernel = b / "kiln" / "sound" / "_kernel.py"
    kernel.write_text(kernel.read_text() + "\n# an edit\n")
    assert _stamp(a) != _stamp(b)
