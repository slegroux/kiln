"""Runs the physics listings of docs/tutorials/realistic.qmd and keeps what they work out.

    KILN_BACKGROUND=1 uv run --with mujoco --with pymunk python scripts/record_realistic.py

MuJoCo and Pymunk are not installed where the docs are built, so the page draws its two clips
from the positions kept here. Run this after changing either listing, then render the page.
"""

import re
from pathlib import Path

import numpy as np

from kiln.testing import pinned_clock, render_frames

DOCS = Path(__file__).parent.parent / "docs" / "tutorials"
FRAMES, FPS = 120, 30


def listing(source, name):
    """The App called ``name``, from the listing's own code."""
    names = {}
    exec(re.sub(r"(?m)^kiln\.run.*$", "", source), names)
    return names[name]()


def record(app, grab):
    """What ``grab(app)`` gives in every frame, just before it is drawn."""
    rows, draw = [], app.draw

    def kept():
        rows.append(grab(app))
        draw()

    app.draw = kept
    with pinned_clock(FPS):
        render_frames(app, frames=FRAMES, size=(400, 300), on_frame=lambda pixels: None)
    return rows


if __name__ == "__main__":
    page = (DOCS / "realistic.qmd").read_text()
    boxes, marbles = re.findall(r"\n```python\n(.*?)\n```", page, re.S)
    fall = record(
        listing(boxes, "Falling"), lambda a: (a.data.xpos[1:].copy(), a.data.xquat[1:].copy())
    )
    app = listing(marbles, "Marbles")
    roll = record(app, lambda a: np.array([m.position for m in a.marbles]))
    np.savez_compressed(
        DOCS / "media" / "realistic-physics.npz",
        xpos=np.array([xpos for xpos, _ in fall], "f4"),
        xquat=np.array([xquat for _, xquat in fall], "f2"),
        marbles=np.array(roll, "f4"),
        radius=app.radius,
    )
