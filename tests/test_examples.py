"""The examples render a few frames, with scripted input where they use it."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from kiln.testing import (
    Drop,
    KeyPress,
    MouseEnter,
    MouseMove,
    MousePress,
    MouseRelease,
    Scroll,
    render_frames,
)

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


def test_graphics():
    module = load("01_graphics.py")
    pixels = render_frames(
        module.GraphicsExample(), frames=3, size=SIZE, events=[(1, KeyPress(ord("s")))]
    )
    assert not_blank(pixels)
    # The orange circle's fill, at (100, 400).
    assert pixels[400, 100, :3].tolist() == [255, 130, 0]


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


def test_blending_keys_switch_mode():
    module = load("03_blending.py")
    app = module.BlendingExample()
    events = [(0, MouseMove(300, 200)), (1, KeyPress(ord("2")))]
    pixels = render_frames(app, frames=3, size=SIZE, events=events)
    assert not_blank(pixels)
    assert app.event_string == "Add"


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


def test_showcase_reacts_to_input():
    module = load("showcase.py")
    app = module.Showcase()
    events = [
        (0, MouseEnter()),
        (1, Scroll(0, 6)),
        (2, KeyPress(ord("b"))),
        (3, MousePress(x=500, y=330)),  # the style panel: next style
        (4, MouseMove(560, 360)),
        (5, MouseRelease()),
        (6, Drop(["/tmp/photo.png"])),
        (7, KeyPress(ord("t"))),  # trails on: background auto off
    ]
    size = (module.W, module.H)
    pixels = render_frames(app, frames=10, size=size, events=events)
    assert not_blank(pixels)
    assert app.depth == 10
    assert app.bg_index == 1
    assert app.style_index == 1
    assert app.dropped == "photo.png"
    assert app.in_window
    # The frame stays opaque even after the DISABLED blend cell.
    assert (pixels[..., 3] == 255).all()


def test_stress_layers_and_keys():
    module = load("stress.py")
    app = module.Supernova()
    events = [
        (1, KeyPress(ord("-"))),  # halve the galaxy
        (2, KeyPress(ord("2"))),  # plexus off
        (3, KeyPress(ord("]"))),  # more rose vertices
        (4, MousePress(x=700, y=400)),
    ]
    pixels = render_frames(app, frames=6, size=(module.W, module.H), events=events)
    assert not_blank(pixels)
    assert app.n == 50_000 == len(app.pos)
    assert not app.enabled["plexus"] and app.counts["plexus"] == 0
    assert app.rose_points == 450
    assert app.counts["galaxy"] == 50_000


def test_stress_grows_from_the_floor():
    module = load("stress.py")
    app = module.Supernova()
    # Seven halvings reach the 1,000 floor; growing from there must add exactly.
    events = [(i, KeyPress(ord("-"))) for i in range(1, 8)] + [(8, KeyPress(ord("+")))]
    render_frames(app, frames=10, size=(module.W, module.H), events=events)
    assert app.n == 2_000 == len(app.pos) == len(app.vel)


def test_showcase_hover_every_panel():
    module = load("showcase.py")
    app = module.Showcase()
    events = [(0, MouseEnter())]
    for i in range(12):
        x, y = module.origin(i)
        events.append((i + 1, MouseMove(x + module.PW * 0.7, y + module.PH * 0.4)))
    pixels = render_frames(app, frames=14, size=(module.W, module.H), events=events)
    assert not_blank(pixels)
    assert app.hover == 11


def test_showcase_names_every_public_api():
    """Every name in kiln.__all__ appears in the showcase (run: through run_example)."""
    import re

    import kiln

    source = (EXAMPLES / "showcase.py").read_text()
    missing = [
        name
        for name in kiln.__all__
        if name != "run" and not re.search(rf"\b{re.escape(name)}\b", source)
    ]
    assert missing == []
