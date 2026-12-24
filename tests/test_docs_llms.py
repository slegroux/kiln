"""The page for coding agents (docs/llms.txt): every example runs and draws, and it stays short."""

import re
import runpy
from pathlib import Path

import numpy as np
import pytest

import kiln
from kiln.testing import pinned_clock, render_frames

ROOT = Path(__file__).parent.parent
PAGE = (ROOT / "docs" / "llms.txt").read_text()
EXAMPLES = re.findall(r"^```python\n(.*?)^```", PAGE, re.S | re.M)


def _sketch(code: str) -> str:
    return re.search(r"^class (\w+)\(kiln\.App\)", code, re.M).group(1)


def test_the_page_is_short_and_is_published():
    assert len(PAGE.split()) < 1500
    assert len(EXAMPLES) >= 7
    assert "- llms.txt" in (ROOT / "docs" / "_quarto.yml").read_text()  # copied to the site's root
    assert "llms.txt" in (ROOT / "README.md").read_text()


@pytest.mark.gpu
@pytest.mark.parametrize("code", EXAMPLES, ids=_sketch)
def test_every_example_runs_and_draws(code, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # one saves a picture
    sketch = tmp_path / "sketch.py"  # a file, as the page says: an agent's step needs its source
    sketch.write_text(code)
    app = runpy.run_path(str(sketch))[_sketch(code)]()
    frames = []

    def on_frame(pixels):
        frames.append(pixels.copy())
        if "Sequencer" in code:
            kiln.sound.offline.render(1 / 60)

    with pinned_clock(60):
        render_frames(app, frames=20, size=(640, 360), on_frame=on_frame)
    assert len(np.unique(frames[-1].reshape(-1, 4), axis=0)) > 1, "an empty frame"
    assert (frames[2] != frames[-1]).any(), "nothing moves"
    if "save(" in code:
        assert (tmp_path / "frame.png").is_file()
