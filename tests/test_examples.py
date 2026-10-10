"""The ported examples render a few frames, with scripted input where they use it."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from kiln.testing import KeyPress, MouseMove, MousePress, MouseRelease, render_frames

pytestmark = pytest.mark.gpu

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def load(filename: str):
    """Imports an example file; its ``_common`` helper sits next to it."""
    if str(EXAMPLES) not in sys.path:
        sys.path.insert(0, str(EXAMPLES))
    spec = importlib.util.spec_from_file_location("example_" + filename[:2], EXAMPLES / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SIZE = (1024, 768)


def not_blank(pixels: np.ndarray) -> bool:
    return len(np.unique(pixels.reshape(-1, 4), axis=0)) > 3


@pytest.mark.slow
def test_graphics():
    module = load("01_graphics.py")
    pixels = render_frames(
        module.GraphicsExample(), frames=3, size=SIZE, events=[(1, KeyPress(ord("s")))]
    )
    assert not_blank(pixels)
    # The orange circle's fill, at (100, 400).
    assert pixels[400, 100, :3].tolist() == [255, 130, 0]


@pytest.mark.slow
def test_polygon_drag_handle():
    module = load("02_polygon.py")
    app = module.PolygonExample()
    events = [
        (0, MouseMove(326, 209)),
        (1, MousePress(x=326, y=209)),
        (1, MouseMove(500, 450)),
        (2, MouseRelease()),
    ]
    pixels = render_frames(app, frames=3, size=SIZE, events=events)
    assert not_blank(pixels)
    assert (app.handles[0].x, app.handles[0].y) == (500, 450)
    assert not app.handles[0].dragging


@pytest.mark.slow
def test_blending_keys_switch_mode():
    module = load("03_blending.py")
    app = module.BlendingExample()
    events = [(0, MouseMove(300, 200)), (1, KeyPress(ord("2")))]
    pixels = render_frames(app, frames=3, size=SIZE, events=events)
    assert not_blank(pixels)
    assert app.event_string == "Add"


@pytest.mark.slow
def test_noise_field_click_and_debug():
    module = load("04_noise_field.py")
    app = module.NoiseFieldExample()
    events = [(1, KeyPress(ord("d"))), (2, MousePress(x=10, y=10))]
    pixels = render_frames(app, frames=3, size=SIZE, events=events)
    assert not_blank(pixels)
    assert app.debug_mode
    assert app.points.shape == (module.N_POINTS, 2)


def test_logo_draws_the_ember():
    module = load("logo.py")
    pixels = render_frames(module.LogoExample(), frames=3, size=(module.SIZE, module.SIZE))
    assert not_blank(pixels)
    # The vault's roof, left of the mouth, and the ember at the mouth's centre.
    assert pixels[100, 200, :3].tolist() == list(module.EMBER)
    r, g, b = pixels[288, 200, :3].tolist()
    assert r > 240 and g > 150 and b < 140
