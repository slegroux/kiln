"""The remix_*.py sketches run, draw something, and keep the shared Kiln touch."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from kiln import MouseButton
from kiln.testing import MouseMove, MousePress, MouseRelease, render_frames

pytestmark = pytest.mark.gpu

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
REMIXES = sorted(p.stem for p in EXAMPLES.glob("remix_*.py"))


def load(stem: str):
    if str(EXAMPLES) not in sys.path:
        sys.path.insert(0, str(EXAMPLES))
    spec = importlib.util.spec_from_file_location(stem, EXAMPLES / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_heat_ramp_runs_cold_to_white():
    sys.path.insert(0, str(EXAMPLES))
    import _kiln_touch as touch

    c = touch.heat([0.0, 0.5, 1.0])
    assert c.shape == (3, 3)
    assert c[0].sum() < c[1].sum() < c[2].sum()  # brighter as it heats
    assert c[2].min() > 220  # white heat


@pytest.mark.slow
@pytest.mark.parametrize("stem", REMIXES)
def test_remix_renders(stem):
    module = load(stem)
    w, h = module.W // 2, module.H // 2
    events = [
        (5, MouseMove(w * 0.4, h * 0.5)),
        (10, MousePress(MouseButton.LEFT)),
        (14, MouseMove(w * 0.6, h * 0.4)),
        (18, MouseRelease(MouseButton.LEFT)),
    ]
    pixels = render_frames(module.Remix(), frames=40, size=(w, h), events=events)
    colours = len(np.unique(pixels[..., :3].reshape(-1, 3), axis=0))
    assert colours > 50, f"{stem} drew almost nothing ({colours} colours)"
