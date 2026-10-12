"""scripts/docs_publish.sh leaves docs/reference as it found it when quartodoc fails."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "docs_publish.sh"

pytestmark = pytest.mark.skipif(shutil.which("zsh") is None, reason="needs zsh")


def test_failed_quartodoc_build_restores_reference_pages(tmp_path):
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPT, root / "scripts" / "docs_publish.sh")
    docs = root / "docs"
    (docs / "reference").mkdir(parents=True)
    old = {
        "reference/gui.qmd": "gui",
        "reference/drawing.qmd": "drawing",
        "_sidebar.yml": "sidebar",
        "objects.json": "{}",
    }
    for rel, text in old.items():
        (docs / rel).write_text(text)
        os.utime(docs / rel, (1_000_000_000, 1_000_000_000))

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_uv = bin_dir / "uv"
    fake_uv.write_text("#!/bin/sh\nexit 1\n")
    fake_uv.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "KILN_BACKGROUND": "1"}

    result = subprocess.run(
        ["zsh", str(root / "scripts" / "docs_publish.sh"), "--full"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode != 0, "the failed build should fail the script"
    for rel, text in old.items():
        path = docs / rel
        assert path.read_text() == text, f"{rel} was not restored"
        assert path.stat().st_mtime == 1_000_000_000, f"{rel} lost its timestamp"
    assert sorted(p.name for p in (docs / "reference").iterdir()) == ["drawing.qmd", "gui.qmd"]
