"""The GUI's draw cost: a 40-widget panel's segments, and no GPU object growth (kiln-gui item 7)."""

import importlib.util
from pathlib import Path

import pytest

import kiln
from kiln import _state
from kiln.gui import theme
from kiln.testing import MouseMove, MousePress, MouseRelease, render_frames

pytestmark = pytest.mark.gpu

# The bench builds the panel (it is the gated scenario); load it by path, bench/ is no package.
_spec = importlib.util.spec_from_file_location(
    "bench_2d", Path(__file__).parent.parent / "bench" / "bench_2d.py"
)
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

SIZE = (320, 1500)  # tall enough for every row of the panel, so each is on screen
AWAY = (310, 10)  # clear of the panel (x 16..276)


class Panel(kiln.App):
    def setup(self):
        self.gui = kiln.Gui("Controls", 16, 16, 260)
        bench.build_panel(self.gui)
        self.counts = []

    def draw(self):
        kiln.background(10, 10, 20)
        kiln.set_color(255, 160, 60)
        for i in range(30):
            kiln.draw_circle(40 + i * 8, 600, 6)
        if self.gui is not None:
            self.counts.append(len(_state.renderer.ctx.gc()))


def click(frame, x, y):
    return [(frame, MousePress(x=x, y=y)), (frame + 1, MouseRelease())]


def row_centre(gui, name):
    row = next(
        r for r in gui._rows if getattr(r, "param", None) is not None and r.param.name == name
    )
    x, y, w, h = row.rect
    return x + w / 2, y + h / 2


def folder_centre(gui, name):
    row = next(r for r in gui._rows if type(r).__name__ == "Folder" and r.name == name)
    x, y, w, h = row.rect
    return x + w / 2, y + h / 2


def segment_counts(monkeypatch, app, events, frames):
    """The overlay's segment count on each frame the panel drew."""
    from kiln.graphics.renderer import Renderer2D

    counts = []
    original = Renderer2D.end_overlay

    def end_overlay(r):
        counts.append(len(r.segments))
        original(r)

    monkeypatch.setattr(Renderer2D, "end_overlay", end_overlay)
    render_frames(app, frames=frames, size=SIZE, events=events)
    return counts


def test_the_panel_has_forty_widgets_of_every_kind():
    app = Panel()
    render_frames(app, frames=2, size=SIZE)
    kinds = {type(row).__name__ for row in app.gui._rows}
    assert {"Slider", "Toggle", "Button", "Label", "Folder", "ColorPicker", "XYPad"} <= kinds
    assert {"RangeSlider", "Knobs", "Segmented", "Dropdown", "TextField", "Graph", "Meter"} <= kinds
    assert len(app.gui._rows) + 3 == 40  # a knobs row holds four controls


def test_the_panel_adds_at_most_four_segments_closed_and_six_with_popups_open(monkeypatch):
    app = Panel()
    render_frames(app, frames=2, size=SIZE)
    picker = row_centre(app.gui, "fill")
    # Open the picker; the dropdown below it moves down with the grown panel, so read it after.
    probe = Panel()
    render_frames(probe, frames=5, size=SIZE, events=click(1, *picker))
    dropdown = row_centre(probe.gui, "palette")
    events = click(1, *picker) + click(4, *dropdown) + [(7, MouseMove(*AWAY))]
    counts = segment_counts(monkeypatch, Panel(), events, frames=9)
    assert max(counts[:2]) <= theme.SEGMENT_BUDGET  # closed
    assert counts[0] == 2  # the shapes and the text
    assert counts[-1] <= theme.SEGMENT_BUDGET + theme.POPUP_SEGMENTS == 6
    assert counts[-1] > theme.SEGMENT_BUDGET  # the open popups are really there


@pytest.mark.slow
def test_gpu_objects_stay_flat_over_500_frames_of_showing_hiding_folding_and_popups():
    app = Panel()
    render_frames(app, frames=2, size=SIZE)
    picker = row_centre(app.gui, "fill")
    folder = folder_centre(app.gui, "Flow")
    dropdown = row_centre(app.gui, "palette")  # with the picker closed, as it is when clicked
    events = []
    cycle = 20
    for n in range(500 // cycle):
        f = n * cycle
        events += click(f + 4, *folder) + click(f + 6, *folder)  # fold, unfold
        events += click(f + 8, *picker) + click(f + 11, *picker)  # open the picker, close it
        events += click(f + 13, *dropdown) + click(f + 16, *AWAY)  # open the list, click away

    class Cycling(Panel):
        def update(self):
            self.gui.visible = kiln.get_frame_num() % cycle not in (1, 2)  # hidden two frames

    app = Cycling()
    render_frames(app, frames=500, size=SIZE, events=events)
    steady = app.counts[60:]  # the first cycle makes the picker's gradient, the list, the atlas
    assert len(steady) == 440 and len(set(steady)) == 1, sorted(set(steady))
