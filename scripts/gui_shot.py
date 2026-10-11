"""Renders the Gui panel at 2x in its key states to docs/media/gui-*.png: a reusable look check.

Run: KILN_BACKGROUND=1 uv run --no-sync python scripts/gui_shot.py [out_dir]

Writes gui-idle, gui-hover, gui-drag, gui-collapsed and gui-trails, each cropped to the
panel and a margin. Look at them after any change to ``kiln/gui/theme.py`` or ``widgets.py``.
"""

import math
import sys
from pathlib import Path

import kiln
from kiln.testing import MouseMove, MousePress, render_frames

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "docs"))
from _render import _png, pinned_clock  # noqa: E402

SIZE = (300, 180)  # points; the files are 600 x 360 px
ROW_Y = 64 + 12  # the first row's centre, for a panel at (16, 16)


class Sketch(kiln.App):
    """A panel with an int and two float sliders, over a flat or a trailing background."""

    trails = False

    def setup(self):
        if self.trails:
            kiln.set_background_auto(False)
            kiln.background(20)
        self.gui = kiln.Gui("Controls", x=20, y=20, width=260)
        self.radius = self.gui.slider("radius", 0.7, 0.0, 1.0)
        self.count = self.gui.slider("count", 6, 1, 12)
        self.speed = self.gui.slider("speed", 140.0, 10.0, 300.0)

    def draw(self):
        if not self.trails:
            kiln.background(20)
            return
        t = kiln.get_frame_num() * 0.07
        kiln.set_color(255, 122, 69, 150)
        for k in range(3):
            a = t + k * 2.1
            kiln.draw_circle(150 + 110 * math.cos(a), 110 + 60 * math.sin(a * 1.3), 7)
        kiln.set_color(120, 200, 255, 120)
        kiln.draw_circle(150 + 100 * math.cos(-t), 140 + 20 * math.sin(t), 5)


class Collapsed(Sketch):
    def setup(self):
        super().setup()
        self.gui.collapsed = True


class Trails(Sketch):
    trails = True


def shot(app, name, out, events=(), frames=20):
    with pinned_clock(60):
        pixels = render_frames(
            app, frames=frames, size=SIZE, pixel_ratio=2, events=events, with_gui=True
        )
    (out / f"{name}.png").write_bytes(_png(pixels))


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    over_row = [(1, MouseMove(100, ROW_Y + 28))]  # the second row
    drag = [(1, MousePress(x=100, y=ROW_Y))]
    drag += [(2 + f, MouseMove(100 + f * 6, ROW_Y)) for f in range(12)]  # held down, no release
    shot(Sketch(), "gui-idle", out)
    shot(Sketch(), "gui-hover", out, over_row)
    shot(Sketch(), "gui-drag", out, drag)
    shot(Collapsed(), "gui-collapsed", out)
    shot(Trails(), "gui-trails", out, frames=120)
    for png in sorted(out.glob("gui-*.png")):
        print(f"{png} {png.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "media")
