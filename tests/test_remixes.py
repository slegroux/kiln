"""The remix_*.py sketches run, draw something that moves, and keep the shared Kiln touch."""

import collections
import functools
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from kiln import MouseButton
from kiln.testing import KeyPress, MouseMove, MousePress, MouseRelease, render_frames

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
DOCS = ROOT / "docs"
REMIXES = sorted(p.stem for p in EXAMPLES.glob("remix_*.py"))
FRAMES = 40
# Mean absolute change, in 0-255 levels, between the last frame and the one LAG frames
# before it. The stillest remix (the harmonograph) changes by about 0.4; a remix whose
# update does nothing changes by under 0.01.
LAG = 8
LIVELY = 0.1
# Hiding the caption must leave the backdrop alone. The top-right 64 x 64 corner is
# backdrop in every remix, far from the caption at the left.
CORNER = (slice(0, 64), slice(-64, None))
CORNER_LEVELS = 3.0


def add_examples_to_path() -> None:
    if str(EXAMPLES) not in sys.path:
        sys.path.insert(0, str(EXAMPLES))


def load(stem: str):
    add_examples_to_path()
    spec = importlib.util.spec_from_file_location(stem, EXAMPLES / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.cache
def render(stem: str, hide_caption: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Runs a remix at its own size with a scripted drag across the middle.

    Returns:
        The frame LAG frames before the last, and the last, as RGB.
    """
    module = load(stem)
    w, h = module.W, module.H
    events = [
        (0, MouseMove(-1.0, -1.0)),  # start outside, so the real cursor steers nothing
        (5, MouseMove(w * 0.4, h * 0.5)),
        (10, MousePress(MouseButton.LEFT)),
        (14, MouseMove(w * 0.6, h * 0.4)),
        (18, MouseRelease(MouseButton.LEFT)),
    ]
    if hide_caption:
        events.insert(1, (2, KeyPress(ord("h"))))
    kept = collections.deque(maxlen=LAG + 1)
    render_frames(module.Remix(), frames=FRAMES, size=(w, h), events=events, on_frame=kept.append)
    return kept[0][..., :3], kept[-1][..., :3]


def test_heat_ramp_runs_cold_to_white():
    add_examples_to_path()
    import _kiln_touch as touch

    c = touch.heat([0.0, 0.5, 1.0])
    assert c.shape == (3, 3)
    assert c[0].sum() < c[1].sum() < c[2].sum()  # brighter as it heats
    assert c[2].min() > 220  # white heat


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("stem", REMIXES)
def test_remix_renders_and_moves(stem):
    before, last = render(stem)
    colours = len(np.unique(last.reshape(-1, 3), axis=0))
    assert colours > 50, f"{stem} drew almost nothing ({colours} colours)"
    change = np.abs(last.astype(np.int16) - before).mean()
    assert change > LIVELY, f"{stem} looks frozen (mean change {change:.3f} over {LAG} frames)"


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("stem", REMIXES)
def test_hiding_the_caption_leaves_the_backdrop(stem):
    shown = render(stem)[1][CORNER].mean(axis=(0, 1))
    hidden = render(stem, hide_caption=True)[1][CORNER].mean(axis=(0, 1))
    shift = np.abs(shown - hidden)
    assert shift.max() < CORNER_LEVELS, f"{stem}: hiding the caption moves the backdrop by {shift}"


def test_every_remix_is_a_badged_credited_video_card_in_the_gallery():
    gallery = (DOCS / "gallery.qmd").read_text()
    cards = [c for c in gallery.split("::: {.gallery-card") if c.startswith(" .remix}")]
    assert len(cards) == len(REMIXES)
    for stem in REMIXES:
        name = stem.removeprefix("remix_")
        (card,) = [c for c in cards if f'remix("{name}"' in c]
        assert "[Remix]{.remix-badge}" in card, f"{stem}: no Remix badge"
        credit = card.split("::: {.remix-credit}\n")[1].split("\n")[0]
        assert credit.startswith("Remix of "), f"{stem}: no credit line"
        assert f"examples/{stem}.py" in card, f"{stem}: no link to its source"


def test_the_old_remixes_page_only_redirects_to_the_gallery():
    old = (DOCS / "remixes.qmd").read_text()
    assert 'http-equiv="refresh" content="0; url=gallery.html"' in old
    assert "```" not in old  # no code cells: nothing to freeze, no media
    assert "remixes.qmd" not in (DOCS / "_quarto.yml").read_text()
