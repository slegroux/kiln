"""Renders the docs' showcase picture, ``docs/media/showcase.jpg``, and its panel crops.

The whole of examples/showcase.py at pixel ratio 2, on a pinned clock, with its
Gui panels, after a scripted visit: a click on the style panel, a key press, a
scroll, a drag that paints the pointer trail, a sweep that narrows the text
panel's column, drags on the GUI panel's petals and spin sliders, the mouse
circling the Fbo panel, then a click on the sound panel (rendered offline, so the
spectrum and the level show). Run it from the repository root after the showcase
changes, and commit the JPEGs:

    uv run python scripts/render_showcase.py

From the same render it crops every panel a tutorial shows (``docs/_showcase.py``)
into ``docs/media/showcase-NN.jpg``, the picture at the top of that tutorial.
"""

import math
import os
import sys
from pathlib import Path

from PIL import Image

# The render window never takes focus from the terminal or editor.
os.environ.setdefault("KILN_BACKGROUND", "1")
os.environ["KILN_AUDIO"] = "offline"  # the sound panel's note is rendered here, not played
os.environ["KILN_CAMERA"] = "none"  # and no real camera is opened

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "docs"), str(ROOT / "examples")]

import showcase  # noqa: E402
from _render import STILL_FPS, pinned_clock  # noqa: E402
from _showcase import crop_name, number, used_panels  # noqa: E402

import kiln  # noqa: E402
from kiln.gui import theme  # noqa: E402
from kiln.sound.offline import render as render_audio  # noqa: E402
from kiln.testing import (  # noqa: E402
    KeyPress,
    KeyRelease,
    MouseEnter,
    MouseMove,
    MousePress,
    MouseRelease,
    MouseScroll,
    render_frames,
)

OUT = ROOT / "docs/media/showcase.jpg"
QUALITY = 66
SHOW_WIDTH = 2000  # shown at most about 1000 wide: 2x for sharp screens
CROP_WIDTH = 400  # a panel crop's width in pixels: shown about 310 to 400 wide
CROP_QUALITY = 75


def script() -> tuple[list, int]:
    """The scripted input as (frame, event) pairs, and how many frames to render."""
    style_x, style_y = (c + 60 for c in showcase.origin(showcase.slot("p_style")))
    events = [
        (0, MouseEnter()),
        (1, MouseMove(style_x, style_y)),
        (4, MousePress(x=style_x, y=style_y)),
        (6, MouseRelease()),
        (8, KeyPress(ord("x"))),
        (9, KeyRelease(ord("x"))),
        (10, MouseScroll(0, -6)),
    ]
    text_x, text_y = showcase.origin(showcase.slot("p_text"))
    for i in range(8):  # across the text panel, right to left: its column narrows to 229
        events.append((11 + i, MouseMove(text_x + 290 - 7 * i, text_y + 120)))
    # The GUI panel's Gui sits at TUNER in it; its first two rows are petals and spin.
    gui_x, gui_y = showcase.origin(showcase.slot("p_gui"))
    left = gui_x + showcase.TUNER[0] + theme.PAD
    rows = gui_y + showcase.TUNER[1] + theme.HEADER + theme.PAD + theme.ROW / 2
    for k, (start, end) in enumerate(((20, 90), (60, 130))):  # petals to 8, spin to +1.33
        y, f = rows + k * (theme.ROW + theme.GAP), 20 + 8 * k
        events += [
            (f, MousePress(x=left + start, y=y)),
            (f + 2, MouseMove(left + (start + end) / 2, y)),
            (f + 4, MouseMove(left + end, y)),
            (f + 5, MouseRelease()),
        ]
    events += [(36, MouseMove(100, 700)), (37, MousePress(x=100, y=700))]
    for i in range(60):  # a drag that paints the pointer trail
        t = i / 59
        events.append((38 + i, MouseMove(100 + 800 * t, 700 + 120 * math.sin(6 * t))))
    events.append((98, MouseRelease()))
    fbo_x, fbo_y = showcase.origin(showcase.slot("p_fbo"))
    for i in range(70):  # circling over the Fbo panel steers its trail
        angle = 0.9 * math.tau * i / 70
        events.append(
            (
                99 + i,
                MouseMove(fbo_x + 150 + 90 * math.cos(angle), fbo_y + 110 + 50 * math.sin(angle)),
            )
        )
    sound_x, sound_y = showcase.origin(showcase.SOUND)  # a click a third of the way across
    events += [
        (169, MouseMove(sound_x + 420, sound_y + 60)),
        (171, MousePress(x=sound_x + 420, y=sound_y + 60)),
        (193, MouseRelease()),
    ]
    return events, 194


def main() -> None:
    kiln.random_seed(0)
    events, frames = script()
    with pinned_clock(STILL_FPS):
        pixels = render_frames(
            showcase.Showcase(),
            frames=frames,
            size=(showcase.W, showcase.H),
            events=events,
            pixel_ratio=2,
            on_frame=lambda _: render_audio(1 / STILL_FPS),  # the sound of each frame
            with_gui=True,
        )
    OUT.parent.mkdir(exist_ok=True)
    image = Image.fromarray(pixels, "RGBA").convert("RGB")
    shown = image.resize(
        (SHOW_WIDTH, round(image.height * SHOW_WIDTH / image.width)), Image.Resampling.LANCZOS
    )
    shown.save(OUT, quality=QUALITY, optimize=True)
    print(
        f"{OUT.relative_to(ROOT)}: {shown.width}x{shown.height}, {OUT.stat().st_size / 1024:.0f} KB"
    )
    for old in OUT.parent.glob("showcase-*.jpg"):  # a panel no tutorial shows any more
        old.unlink()
    scale = image.width / showcase.W  # the render's pixel ratio
    for name in used_panels():
        i = showcase.slot(name)
        x, y = showcase.origin(i)
        h = showcase.panel_size(i)[1]  # the wide sound panel is cropped to its left end
        size = (CROP_WIDTH, round(CROP_WIDTH * h / showcase.PW))
        box = [round(v * scale) for v in (x, y, x + showcase.PW, y + h)]
        crop = image.crop(box).resize(size, Image.Resampling.LANCZOS)
        path = OUT.parent / crop_name(number(name))
        crop.save(path, quality=CROP_QUALITY, optimize=True)
        kb = path.stat().st_size / 1024
        print(f"{path.relative_to(ROOT)}: {crop.width}x{crop.height}, {kb:.0f} KB")


if __name__ == "__main__":
    main()
