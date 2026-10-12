"""Renders the docs' showcase picture: ``docs/media/showcase.jpg``.

The whole of examples/showcase.py at pixel ratio 2, on a pinned clock, after a
scripted visit: a click on the style panel, a key press, a scroll, a drag that
paints the pointer trail, the mouse circling the Fbo panel, then a click on the
sound panel (rendered offline, so the spectrum and the level show). Run it from the
repository root after the showcase changes, and commit the JPEG:

    uv run python scripts/render_showcase.py
"""

import math
import os
import sys
from pathlib import Path

from PIL import Image

# The render window never takes focus from the terminal or editor.
os.environ.setdefault("KILN_BACKGROUND", "1")
os.environ["KILN_AUDIO"] = "offline"  # the sound panel's note is rendered here, not played

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "docs"), str(ROOT / "examples")]

import showcase  # noqa: E402
from _render import STILL_FPS, pinned_clock  # noqa: E402

import kiln  # noqa: E402
from kiln.sound.offline import render as render_audio  # noqa: E402
from kiln.testing import (  # noqa: E402
    KeyPress,
    KeyRelease,
    MouseEnter,
    MouseMove,
    MousePress,
    MouseRelease,
    Scroll,
    render_frames,
)

OUT = ROOT / "docs/media/showcase.jpg"
QUALITY = 80


def script() -> tuple[list, int]:
    """The scripted input as (frame, event) pairs, and how many frames to render."""
    style_x, style_y = (c + 60 for c in showcase.origin(5))
    events = [
        (0, MouseEnter()),
        (1, MouseMove(style_x, style_y)),
        (4, MousePress(x=style_x, y=style_y)),
        (6, MouseRelease()),
        (8, KeyPress(ord("x"))),
        (9, KeyRelease(ord("x"))),
        (10, Scroll(0, -6)),
        (14, MouseMove(100, 700)),
        (15, MousePress(x=100, y=700)),
    ]
    for i in range(60):  # a drag that paints the pointer trail
        t = i / 59
        events.append((16 + i, MouseMove(100 + 800 * t, 700 + 120 * math.sin(6 * t))))
    events.append((76, MouseRelease()))
    fbo_x, fbo_y = showcase.origin(13)
    for i in range(70):  # circling over the Fbo panel steers its trail
        angle = 0.9 * math.tau * i / 70
        events.append(
            (
                77 + i,
                MouseMove(fbo_x + 150 + 90 * math.cos(angle), fbo_y + 110 + 50 * math.sin(angle)),
            )
        )
    sound_x, sound_y = showcase.origin(showcase.SOUND)  # a click a third of the way across
    events += [
        (147, MouseMove(sound_x + 420, sound_y + 60)),
        (149, MousePress(x=sound_x + 420, y=sound_y + 60)),
        (151, MouseRelease()),
    ]
    return events, 172


def main() -> None:
    kiln.seed_random(0)
    events, frames = script()
    with pinned_clock(STILL_FPS):
        pixels = render_frames(
            showcase.Showcase(),
            frames=frames,
            size=(showcase.W, showcase.H),
            events=events,
            pixel_ratio=2,
            on_frame=lambda _: render_audio(1 / STILL_FPS),  # the sound of each frame
        )
    OUT.parent.mkdir(exist_ok=True)
    image = Image.fromarray(pixels, "RGBA").convert("RGB")
    image.save(OUT, quality=QUALITY, optimize=True)
    print(
        f"{OUT.relative_to(ROOT)}: {image.width}x{image.height}, {OUT.stat().st_size / 1024:.0f} KB"
    )


if __name__ == "__main__":
    main()
