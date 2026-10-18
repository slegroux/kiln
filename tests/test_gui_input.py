"""kiln.Gui: the panel, the slider, the gui layer's input rules and the overlay.

The no-Gui path is checked two ways. ``test_gui_hooks_are_inert_without_a_gui`` runs a
sketch with scripted input twice in one process, with the gui layer's hooks present and
with them stubbed out, and requires the same event log, draw records and pixels: it
holds whatever main does to the renderer. ``test_a_sketch_with_no_gui_matches_main``
compares the same capture with a stored one (``data/gui_no_gui_baseline.npz``): the
draw records and the event log exactly, the pixels within 2 levels (they come from one
machine's GPU, as in ``test_fill_and_stroke.py``). It checks that the renderer changes
both arms of the A/B share left a sketch with no Gui untouched. Regenerate it only for
a renderer change that is meant to alter such a sketch: see ``write_baseline``.

Tests that depend on time take the ``pinned_clock`` fixture (``conftest.py``): every
frame lasts exactly 1/60 s, so fades and double-clicks don't depend on the machine's load.
"""

import contextlib
import functools
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from _sketch import run_events
from conftest import raises_bad_type
from PIL import Image as PILImage

import kiln
from kiln import _state
from kiln.graphics.renderer import IDENTITY, SDF, TEX, Renderer2D
from kiln.gui import theme
from kiln.gui.layer import GuiLayer
from kiln.testing import (
    KeyPress,
    KeyRelease,
    MouseMove,
    MousePress,
    MouseRelease,
    MouseScroll,
    render_frames,
)

BASELINE = Path(__file__).parent / "data" / "gui_no_gui_baseline.npz"
SIZE = (400, 300)
run = functools.partial(run_events, size=SIZE)
BG = (20, 24, 32)

# The default panel: Gui() at (16, 16), 260 wide. Header 38, then 10 of padding: the
# first row is at x 26..266, y 64..88.
ROW_X0, ROW_X1, ROW_Y = 26, 266, 76
HEADER_Y = 35
AWAY = MouseMove(390, 290)  # a pointer far from every panel


# --- the no-Gui scene: input-driven drawing with the API of main ------------------------


class NoGuiSketch(kiln.App):
    """Draws from its input, into an Fbo and onto the window, and logs every event."""

    def setup(self):
        self.log = []
        self.marks = []
        self.fbo = kiln.Fbo(120, 80)
        with self.fbo:
            kiln.clear(40, 60, 90, 255)

    def draw(self):
        kiln.background(*BG)
        with self.fbo:
            kiln.fill(255, 200, 80)
            for x, y in self.marks:
                kiln.circle(x % 120, y % 80, 6)
        kiln.tint(255)
        self.fbo.draw(260, 200)
        with kiln.transform():
            kiln.translate(200, 150)
            kiln.rotate(math.radians(12))
            kiln.fill(255, 122, 69, 200)
            kiln.rect(-60, -30, 120, 60, radius=10)
        kiln.fill(None)
        kiln.stroke(width=2)
        kiln.stroke(120, 200, 255)
        for x, y in self.marks:
            kiln.circle(x, y, 14)
        kiln.stroke(None)
        kiln.fill(230)
        kiln.text(f"{len(self.log)} events", 10, 290)

    def mouse_moved(self, x, y):
        self.log.append(f"moved {x:g} {y:g}")

    def mouse_pressed(self, x, y, button):
        self.log.append(f"pressed {x:g} {y:g} {button}")
        self.marks.append((x, y))

    def mouse_dragged(self, x, y, button):
        self.log.append(f"dragged {x:g} {y:g} {button}")
        self.marks.append((x, y))

    def mouse_released(self, x, y, button):
        self.log.append(f"released {x:g} {y:g} {button}")

    def key_pressed(self, key):
        self.log.append(f"key {key}")

    def key_released(self, key):
        self.log.append(f"key up {key}")


# Presses, drags and keys, including where the panel would be and a Tab.
SCRIPT = [
    (0, MouseMove(40, 30)),
    (1, MousePress(x=100, y=76)),
    (2, MouseMove(180, 80)),
    (3, MouseRelease()),
    (4, KeyPress(kiln.Key.TAB)),
    (5, KeyRelease(kiln.Key.TAB)),
    (6, MousePress(x=300, y=220)),
    (7, MouseMove(330, 240)),
    (8, MouseRelease(x=340, y=250)),
    (9, KeyPress(kiln.Key.LEFT_SHIFT)),
    (9, MouseMove(60, 60)),
    (10, KeyRelease(kiln.Key.LEFT_SHIFT)),
]
SCRIPT_FRAMES = 12


def capture_no_gui(ratio):
    """Runs the scripted sketch; returns (pixels, last frame's records, event log)."""
    out = {}

    class Capture(NoGuiSketch):
        def draw(self):
            super().draw()
            out["records"] = np.frombuffer(_state.renderer.instances, np.float32).copy()

    app = Capture()
    pixels = render_frames(app, frames=SCRIPT_FRAMES, size=SIZE, pixel_ratio=ratio, events=SCRIPT)
    return pixels, out["records"], np.array(app.log)


def write_baseline():
    """Writes the no-Gui baseline: the scripted sketch's records, event log and pixels.

    Run it only when a renderer change is meant to alter a sketch that uses no Gui, and
    from the checkout just before that change, so the file keeps recording the old
    behaviour: ``git worktree add ../base <the parent of that change>``, then
    ``KILN_BACKGROUND=1 uv run python tests/test_gui_input.py --write-baseline`` there,
    and copy ``tests/data/gui_no_gui_baseline.npz`` back. Never from a tree that has
    the change you want it to guard against.
    """
    data = {}
    for ratio in (1, 2):
        pixels, records, log = capture_no_gui(ratio)
        data |= {f"pixels_{ratio}": pixels, f"records_{ratio}": records, f"log_{ratio}": log}
    BASELINE.parent.mkdir(exist_ok=True)
    np.savez_compressed(BASELINE, **data)


@pytest.mark.gpu
@pytest.mark.parametrize("ratio", [1, 2])
def test_a_sketch_with_no_gui_matches_main(ratio):
    base = np.load(BASELINE)
    pixels, records, log = capture_no_gui(ratio)
    assert log.tolist() == base[f"log_{ratio}"].tolist()
    assert np.array_equal(records, base[f"records_{ratio}"])
    # The records and the log, exact, are the portable guarantee; pixels depend on the GPU.
    assert pixels.shape == base[f"pixels_{ratio}"].shape
    diff = np.abs(pixels.astype(np.int16) - base[f"pixels_{ratio}"].astype(np.int16))
    assert diff.max() <= 2


@pytest.mark.gpu
@pytest.mark.parametrize("ratio", [1, 2])
def test_gui_hooks_are_inert_without_a_gui(ratio, monkeypatch):
    overlays = []
    original = Renderer2D.begin_overlay
    with monkeypatch.context() as m:
        m.setattr(Renderer2D, "begin_overlay", lambda r: (overlays.append(r), original(r))[1])
        present = capture_no_gui(ratio)
    with monkeypatch.context() as m:
        for hook in ("press", "move", "release", "scroll", "key"):
            m.setattr(GuiLayer, hook, lambda self, *args: False)
        m.setattr(GuiLayer, "draw", lambda self: None)
        absent = capture_no_gui(ratio)
    assert overlays == []  # no overlay, so no presentation image and no copy
    assert present[2].tolist() == absent[2].tolist()
    assert np.array_equal(present[1], absent[1])
    assert np.array_equal(present[0], absent[0])


# --- sketches with a panel --------------------------------------------------------------


class Sketch(NoGuiSketch):
    """The no-Gui sketch plus a panel with one slider, 0..1 from 0.5."""

    def setup(self):
        super().setup()
        self.gui = kiln.Gui()
        self.amount = self.gui.slider("amount", 0.5, 0.0, 1.0)
        self.values = []
        self.amount.on_change(self.values.append)

    def mouse_scrolled(self, x, y, scroll_x, scroll_y):
        self.log.append(f"scrolled {x:g} {y:g} {scroll_y:g}")


def presses(app):
    return [e for e in app.log if not e.startswith(("moved", "key"))]


@pytest.mark.gpu
def test_a_drag_across_the_slider_moves_value_from_min_to_max():
    app = Sketch()
    events = [
        (0, MousePress(x=ROW_X0 + 120, y=ROW_Y)),  # the middle of the row: 0.5
        (1, MouseMove(ROW_X0 - 30, ROW_Y + 20)),  # past the left end, off the row
    ]
    events += [(2 + i, MouseMove(ROW_X0 + i * 30, ROW_Y)) for i in range(9)]
    events += [(11, MouseMove(ROW_X1 + 40, 200)), (12, MouseRelease())]
    run(app, events)
    assert app.values[0] == 0.0
    assert app.values[-1] == 1.0
    assert app.values == sorted(app.values)
    assert len(app.values) == 9  # 0, then 1/8 ... 1 in eight steps
    assert app.amount.value == 1.0
    assert presses(app) == []


@pytest.mark.gpu
def test_a_press_on_the_panel_never_reaches_the_app_and_one_outside_does():
    app = Sketch()
    events = [
        (0, MousePress(x=ROW_X0 + 60, y=ROW_Y)),  # on the slider
        (1, MouseMove(300, 250)),  # dragged far off the panel: still the panel's
        (2, MouseRelease()),
        (3, MousePress(x=100, y=HEADER_Y)),  # the header
        (4, MouseRelease()),
        (5, MousePress(kiln.MouseButton.RIGHT, x=20, y=58)),  # padding, right button
        (6, MousePress(x=20, y=58)),  # a second button while the first is held
        (7, MouseRelease(kiln.MouseButton.RIGHT)),
        (8, MouseRelease()),
        (9, MousePress(x=300, y=200)),  # outside: the App's
        (10, MouseMove(320, 210)),
        (11, MouseRelease()),
    ]
    run(app, events)
    assert presses(app) == ["pressed 300 200 0", "dragged 320 210 0", "released 320 210 0"]


@pytest.mark.gpu
def test_moves_always_reach_the_app():
    app = Sketch()
    run(app, [(0, MouseMove(ROW_X0 + 10, ROW_Y)), (1, MouseMove(100, HEADER_Y))])
    assert app.log == [f"moved {ROW_X0 + 10} {ROW_Y}", f"moved 100 {HEADER_Y}"]


@pytest.mark.gpu
def test_a_drag_the_app_began_stays_the_apps_over_the_panel():
    app = Sketch()
    events = [
        (0, MousePress(x=300, y=200)),
        (1, MouseMove(ROW_X0 + 10, ROW_Y)),  # over the slider, button held
        (2, MousePress(kiln.MouseButton.RIGHT)),  # a second button, over the panel
        (3, MouseRelease(kiln.MouseButton.RIGHT)),
        (4, MouseRelease()),
    ]
    run(app, events)
    assert app.amount.value == 0.5
    assert presses(app) == [
        "pressed 300 200 0",
        f"dragged {ROW_X0 + 10} {ROW_Y} 0",
        f"pressed {ROW_X0 + 10} {ROW_Y} 2",
        f"released {ROW_X0 + 10} {ROW_Y} 2",
        f"released {ROW_X0 + 10} {ROW_Y} 0",
    ]


@pytest.mark.gpu
def test_a_scroll_over_a_panel_is_the_panels():
    app = Sketch()
    events = [
        (0, MouseMove(ROW_X0 + 10, ROW_Y)),
        (1, MouseScroll(0, 1)),  # over the slider
        (2, MouseMove(100, HEADER_Y)),
        (3, MouseScroll(0, 2)),  # over the header
        (4, MouseMove(300, 250)),
        (5, MouseScroll(0, 3)),  # outside: the App's
        (6, MousePress(x=ROW_X0 + 10, y=ROW_Y)),
        (7, MouseMove(300, 250)),
        (8, MouseScroll(0, 4)),  # outside, but the panel holds the pointer
        (9, MouseRelease()),
        (10, KeyPress(kiln.Key.TAB)),
        (11, MouseMove(ROW_X0 + 10, ROW_Y)),
        (12, MouseScroll(0, 5)),  # where the hidden panel was
    ]
    run(app, events)
    assert [e for e in app.log if e.startswith("scrolled")] == [
        "scrolled 300 250 3",
        f"scrolled {ROW_X0 + 10} {ROW_Y} 5",
    ]


def panel_pixels(pixels):
    """The panel's body, left of the row (no Fbo or rectangle of the sketch there)."""
    return pixels[60:90, 18:24, :3].astype(int)


@pytest.mark.gpu
def test_tab_hides_and_shows_every_panel_and_still_reaches_key_pressed():
    seen = {}

    class TwoPanels(Sketch):
        def setup(self):
            # Made first and hidden: with one panel shown, Tab hides all, then shows all.
            self.other = kiln.Gui("Other", x=200, y=200, width=150)
            self.other.visible = False
            super().setup()

        def update(self):
            seen[kiln.clock.frame] = (self.gui.visible, self.other.visible)

    app = TwoPanels()
    frames = []
    events = [
        (0, AWAY),
        (2, KeyPress(kiln.Key.TAB)),
        (3, KeyRelease(kiln.Key.TAB)),
        (4, MousePress(x=ROW_X0 + 10, y=ROW_Y)),  # hidden panel: the press is the App's
        (5, MouseRelease()),
        (6, KeyPress(kiln.Key.TAB)),
    ]
    run(app, events, frames=8, on_frame=frames.append, with_gui=True)
    assert seen[1] == (True, False)
    assert seen[2] == (False, False)
    assert seen[6] == (True, True)
    assert [e for e in app.log if e.startswith("key")] == ["key 9", "key up 9", "key 9"]
    assert presses(app)[0] == f"pressed {ROW_X0 + 10} {ROW_Y} 0"
    assert app.amount.value == 0.5
    background = np.array(BG)
    assert np.abs(panel_pixels(frames[1]) - background).max() > 3  # drawn
    assert np.abs(panel_pixels(frames[2]) - background).max() == 0  # hidden
    assert np.abs(panel_pixels(frames[6]) - background).max() > 3  # back


@pytest.mark.gpu
@pytest.mark.parametrize(
    "modifier",
    [kiln.Key.LEFT_SHIFT, kiln.Key.LEFT_CONTROL, kiln.Key.LEFT_ALT, kiln.Key.LEFT_SUPER],
)
def test_tab_with_a_modifier_is_an_ordinary_key(modifier):
    app = Sketch()
    events = [
        (0, KeyPress(modifier)),
        (1, KeyPress(kiln.Key.TAB)),
        (2, KeyRelease(kiln.Key.TAB)),
        (3, KeyRelease(modifier)),
    ]
    run(app, events)
    assert app.gui.visible
    assert f"key {int(kiln.Key.TAB)}" in app.log  # the App still gets it


@pytest.mark.gpu
def test_esc_still_quits_with_a_panel_and_a_consuming_layer_keeps_it(monkeypatch):
    def frames_run(app):
        count = []
        app.update = lambda: count.append(kiln.clock.frame)
        run(app, [(2, KeyPress(kiln.Key.ESCAPE))], frames=6)
        return len(count), [e for e in app.log if e.startswith("key")]

    assert frames_run(Sketch()) == (3, ["key 27"])  # quits after frame 2, App saw the key
    # The layer sees keys before the Esc check: one it consumes neither quits nor reaches the App.
    monkeypatch.setattr(GuiLayer, "key", lambda self, event, pressed: event.key == kiln.Key.ESCAPE)
    assert frames_run(Sketch()) == (6, [])


@pytest.mark.gpu
def test_a_double_click_resets_to_the_default(pinned_clock):
    app = Sketch()
    x = ROW_X0 + 200
    events = [
        (0, MousePress(x=x, y=ROW_Y)),
        (1, MouseRelease()),
        (17, MousePress(x=x + 1, y=ROW_Y)),  # 17/60 s later, within the slop: a double-click
        (18, MouseMove(x + 30, ROW_Y)),  # no drag after a reset
        (19, MouseRelease()),
    ]
    run(app, events)
    assert app.values == [pytest.approx(200 / 240), 0.5]
    assert app.amount.value == 0.5


@pytest.mark.gpu
def test_two_clicks_apart_are_two_jumps_not_a_double_click(pinned_clock):
    app = Sketch()
    x = ROW_X0 + 200
    events = [
        (0, MousePress(x=x, y=ROW_Y)),
        (1, MouseRelease()),
        (2, MousePress(x=ROW_X0 + 60, y=ROW_Y)),  # soon, but too far: a jump
        (3, MouseRelease()),
        (4, MousePress(x=x, y=ROW_Y)),
        (5, MouseRelease()),
        (24, MousePress(x=x + 1, y=ROW_Y)),  # 20/60 s after the last click: too late, a jump
        (25, MouseRelease()),
    ]
    run(app, events)
    assert app.values == pytest.approx([200 / 240, 60 / 240, 200 / 240, 201 / 240])


def drag_by(dx, shift):
    app = Sketch()
    x0 = ROW_X0 + 60
    events = [(0, MousePress(x=x0, y=ROW_Y))]
    if shift:
        events.append((1, KeyPress(kiln.Key.LEFT_SHIFT)))
    events += [(2, MouseMove(x0 + dx / 2, ROW_Y)), (3, MouseMove(x0 + dx, ROW_Y))]
    events.append((4, MouseRelease()))
    run(app, events)
    return app.amount.value - 60 / 240


@pytest.mark.gpu
def test_a_shift_drag_moves_one_tenth_as_far():
    plain = drag_by(80, shift=False)
    fine = drag_by(80, shift=True)
    assert plain == pytest.approx(80 / 240)
    assert fine == pytest.approx(plain / 10)


@pytest.mark.gpu
def test_letting_go_of_shift_mid_drag_does_not_jump():
    app = Sketch()
    x0 = ROW_X0 + 120
    events = [
        (0, MousePress(x=x0, y=ROW_Y)),
        (1, KeyPress(kiln.Key.LEFT_SHIFT)),
        (2, MouseMove(x0 + 100, ROW_Y)),  # +100 fine: +100/240/10
        (3, KeyRelease(kiln.Key.LEFT_SHIFT)),
        (4, MouseMove(x0 + 124, ROW_Y)),  # +24 plain from here
        (5, MouseRelease()),
    ]
    run(app, events)
    assert app.amount.value == pytest.approx(0.5 + 10 / 240 + 24 / 240)


@pytest.mark.gpu
@pytest.mark.parametrize("how", ["tab", "code"])
def test_hiding_a_panel_mid_drag_ends_the_drag(how):
    class Hide(Sketch):
        def update(self):
            if how == "code" and kiln.clock.frame == 1:
                self.gui.visible = False

    app = Hide()
    events = [(0, MousePress(x=ROW_X0 + 60, y=ROW_Y))]
    if how == "tab":
        events.append((1, KeyPress(kiln.Key.TAB)))
    events += [
        (2, MouseMove(ROW_X1, ROW_Y)),  # would drag to 1.0
        (3, MouseMove(300, 250)),
        (4, MouseRelease()),  # still the panel's: its press was
        (5, MousePress(x=300, y=250)),
        (6, MouseRelease()),
    ]
    run(app, events)
    assert app.amount.value == pytest.approx(60 / 240)
    assert not app.gui._rows[0].dragging
    assert presses(app) == ["pressed 300 250 0", "released 300 250 0"]


@pytest.mark.gpu
def test_a_gesture_follows_its_own_button():
    app = Sketch()
    events = [
        (0, MousePress(x=ROW_X0 + 60, y=ROW_Y)),
        (1, MousePress(kiln.MouseButton.RIGHT)),  # ignored: the panel holds the pointer
        (2, MouseRelease()),  # LEFT up: the drag ends here
        (3, MouseMove(ROW_X1, ROW_Y)),  # RIGHT still held: no drag, nothing for the App
        (4, MouseRelease(kiln.MouseButton.RIGHT)),
        # A right press takes the panel without a gesture: a left press under it does nothing.
        (5, MousePress(kiln.MouseButton.RIGHT, x=ROW_X0 + 200, y=ROW_Y)),
        (6, MousePress()),
        (7, MouseMove(ROW_X1, ROW_Y)),
        (8, MouseRelease()),
        (9, MouseRelease(kiln.MouseButton.RIGHT)),
        (10, MousePress(x=300, y=250)),  # every button was up: the App's again
        (11, MouseRelease()),
    ]
    run(app, events)
    assert app.values == [pytest.approx(60 / 240)]
    assert presses(app) == ["pressed 300 250 0", "released 300 250 0"]


@pytest.mark.gpu
def test_the_header_moves_the_panel_and_keeps_it_in_the_window():
    app = Sketch()
    events = [
        (0, MousePress(x=100, y=HEADER_Y)),
        (1, MouseMove(150, HEADER_Y + 40)),
    ]
    run(app, events + [(2, MouseRelease())])
    assert (app.gui.x, app.gui.y) == (66, 56)
    app = Sketch()
    run(app, events + [(2, MouseMove(-500, 900)), (3, MouseRelease())])
    assert (app.gui.x, app.gui.y) == (0, SIZE[1] - 38)
    app = Sketch()
    run(app, events + [(2, MouseMove(900, -500)), (3, MouseRelease())])
    assert (app.gui.x, app.gui.y) == (SIZE[0] - 260, 0)


@pytest.mark.gpu
def test_a_panel_comes_back_on_screen_after_the_window_shrinks():
    class Shrink(Sketch):
        def setup(self):
            super().setup()
            self.gui.x, self.gui.y = 130, 200

        def update(self):
            if kiln.clock.frame == 2:
                _state.renderer.resize((300, 220), (300, 220))

    app = Shrink()
    render_frames(app, frames=2, size=SIZE)
    assert (app.gui.x, app.gui.y) == (130, 200)
    app = Shrink()
    render_frames(app, frames=4, size=SIZE)
    assert (app.gui.x, app.gui.y) == (300 - 260, 220 - 38)


@pytest.mark.gpu
def test_the_chevron_collapses_the_panel():
    app = Sketch()
    chevron = (16 + 260 - 20, HEADER_Y)
    events = [(0, MousePress(x=chevron[0], y=chevron[1])), (1, MouseRelease())]
    events += [(2, MousePress(x=ROW_X0 + 10, y=ROW_Y)), (3, MouseRelease())]
    frames = []
    run(app, events, frames=5, on_frame=frames.append, with_gui=True)
    assert app.gui.collapsed
    assert app.gui.height == 38
    # The row is gone: a press there is the App's, and the value is untouched.
    assert presses(app)[0] == f"pressed {ROW_X0 + 10} {ROW_Y} 0"
    assert app.amount.value == 0.5
    # Nothing of the panel is drawn below its header.
    assert np.abs(frames[-1][76:90, 200:210, :3].astype(int) - np.array(BG)).max() == 0


@pytest.mark.gpu
def test_hover_feedback_eases_in_by_the_frame_clock(pinned_clock):
    seen = []

    class Watch(Sketch):
        def update(self):
            seen.append(self.gui._rows[0].hover)

    run(Watch(), [(0, MouseMove(ROW_X0 + 100, ROW_Y))], frames=9)
    # Frame 0 lasts 0 s on the clock, then every frame 1/60 s: 80 ms take 4.8 frames.
    step = (1 / pinned_clock) / theme.FADE
    assert seen == pytest.approx([0, 0, step, 2 * step, 3 * step, 4 * step, 1, 1, 1])


# --- several panels ---------------------------------------------------------------------


class TwoPanels(Sketch):
    """Panel A (the default) and panel B on top of it, overlapping A's row."""

    def setup(self):
        super().setup()
        self.b = kiln.Gui("B", x=100, y=40)
        self.b_amount = self.b.slider("b", 0.5, 0.0, 1.0)


@pytest.mark.gpu
def test_a_click_raises_a_panel_and_the_top_one_takes_the_press():
    app = TwoPanels()
    overlap = (150, ROW_Y)  # A's row, under B's header
    events = [
        (0, MousePress(x=overlap[0], y=overlap[1])),  # B is on top: its header
        (1, MouseRelease()),
        (2, MousePress(x=30, y=HEADER_Y)),  # A's header, clear of B: raises A
        (3, MouseRelease()),
        (4, MousePress(x=overlap[0], y=overlap[1])),  # now A's slider
        (5, MouseRelease()),
    ]
    run(app, events)
    assert app.values == [pytest.approx((150 - ROW_X0) / 240)]
    assert app.b_amount.value == 0.5
    assert _state.window is None  # the layer went with its window
    assert presses(app) == []


@pytest.mark.gpu
def test_hover_shows_on_the_topmost_panel_only(pinned_clock):
    app = TwoPanels()
    run(app, [(0, MouseMove(150, ROW_Y))], frames=10)  # A's row under B's header
    assert app.gui._rows[0].hover == 0.0
    app = TwoPanels()
    run(app, [(0, MouseMove(60, ROW_Y))], frames=10)  # A's row, clear of B
    assert app.gui._rows[0].hover == 1.0


@pytest.mark.gpu
def test_remove_takes_a_panel_off_the_window():
    out = {}

    class Remove(Sketch):
        def update(self):
            if kiln.clock.frame == 2:
                self.gui.remove()
                self.gui.remove()  # again: nothing

        def draw(self):
            super().draw()
            panels = _state.window.gui_layer.panels
            out[kiln.clock.frame] = (len(panels), _state.renderer._screen)

    app = Remove()
    frames = []
    events = [(0, AWAY), (3, MousePress(x=ROW_X0 + 10, y=ROW_Y)), (4, MouseRelease())]
    run(app, events, on_frame=frames.append, with_gui=True)
    assert out[1][0] == 1 and out[1][1] is not None
    assert out[3] == (0, None)  # the last panel took the presentation image with it
    assert np.abs(panel_pixels(frames[2]) - np.array(BG)).max() == 0
    assert presses(app)[0] == f"pressed {ROW_X0 + 10} {ROW_Y} 0"
    app.amount.value = 0.25  # its Parameters keep working
    assert app.values[-1] == 0.25


@pytest.mark.gpu
def test_panels_belong_to_their_window():
    seen = []

    class Look(kiln.App):
        def setup(self):
            seen.append(list(_state.window.gui_layer.panels))

    render_frames(Sketch(), size=SIZE)
    render_frames(Look(), size=SIZE)
    assert seen == [[]]
    assert _state.window is None


# --- the overlay: never in the sketch's canvas -------------------------------------------


class Painting(kiln.App):
    """Paints stripes once, in frame 0, and keeps them: the automatic background is off."""

    gui = None

    def __init__(self, panel=True):
        self.panel = panel

    def setup(self):
        kiln.window.auto_clear = False
        if self.panel:
            self.gui = kiln.Gui()
            self.amount = self.gui.slider("amount", 0.5, 0.0, 1.0)

    def draw(self):
        if kiln.clock.frame == 0:
            kiln.background(*BG)
            for i in range(0, SIZE[0], 10):
                kiln.fill(60 + i % 160, 200 - i % 120, 90)
                kiln.rect(i, 0, 5, SIZE[1])


def paint(app, events, frames=12, **kwargs):
    shown = []
    art = render_frames(
        app, frames=frames, size=SIZE, events=[(0, AWAY), *events], on_frame=shown.append, **kwargs
    )
    return art, shown


@pytest.mark.gpu
@pytest.mark.parametrize("ratio", [1, 2])
def test_hiding_the_panel_leaves_persistent_art_intact(ratio):
    art, _ = paint(Painting(panel=False), [], pixel_ratio=ratio)
    kept, shown = paint(Painting(), [(4, KeyPress(kiln.Key.TAB))], pixel_ratio=ratio, with_gui=True)
    assert np.abs(shown[3].astype(int) - art).max() > 30  # the panel was shown...
    for frame in shown[4:]:
        assert np.array_equal(frame, art)  # ...and once hidden, the art is all there
    assert np.array_equal(kept, art)


@pytest.mark.gpu
def test_moving_the_panel_leaves_no_trail():
    art, _ = paint(Painting(panel=False), [])
    events = [
        (2, MousePress(x=100, y=HEADER_Y)),
        (3, MouseMove(200, HEADER_Y + 150)),
        (4, MouseRelease()),
        (5, AWAY),
    ]
    _, shown = paint(Painting(), events, with_gui=True)
    old = (slice(10, 110), slice(10, 190))  # the panel's first place, clear of its second
    assert np.abs(shown[1][old].astype(int) - art[old]).max() > 30
    assert np.array_equal(shown[-1][old], art[old])


@pytest.mark.gpu
def test_the_panel_stays_translucent_over_persistent_art():
    _, shown = paint(Painting(), [], frames=40, with_gui=True)
    body = (slice(20, 96), slice(16, 276))
    # Frame after frame over the same art, the same panel: it never compounds to opaque...
    assert np.array_equal(shown[2][body], shown[39][body])
    # ...and the stripes still show through it.
    stripes = shown[39][60, 18:24, :3].astype(int)  # 5 pt of colour, 5 of background
    assert np.ptp(stripes.sum(axis=1)) > 20


@pytest.mark.gpu
def test_a_sketch_with_no_visible_panel_makes_no_presentation_image():
    out = {}

    class Hidden(Sketch):
        def setup(self):
            super().setup()
            self.gui.visible = False

        def draw(self):
            super().draw()
            out[kiln.clock.frame] = _state.renderer._screen

    render_frames(Hidden(), frames=3, size=SIZE)
    assert set(out.values()) == {None}

    class Shown(Sketch):
        def draw(self):
            super().draw()
            out[kiln.clock.frame] = _state.renderer._screen

    out.clear()
    render_frames(Shown(), frames=4, size=SIZE)
    assert out[0] is None and out[1] is not None
    assert out[1] is out[2] is out[3]  # made once, then reused


# --- screenshots: the art, without panels ------------------------------------------------


@pytest.mark.gpu
def test_screenshots_are_the_art_without_panels(tmp_path):
    grabs = {}

    class Shoot(Sketch):
        def draw(self):
            super().draw()
            if kiln.clock.frame == 3:
                kiln.save_screen(tmp_path / "draw.png")
                image = kiln.Image()
                image.grab_screen(0, 0, *SIZE)
                grabs["draw"] = image.pixels

        def key_pressed(self, key):
            super().key_pressed(key)
            # Before update: reads the last frame, drawn and shown with the panel.
            kiln.save_screen(tmp_path / "key.png")
            image = kiln.Image()
            image.grab_screen(0, 0, *SIZE)
            grabs["key"] = image.pixels

    events = [(0, AWAY), (5, KeyPress(ord("s")))]
    app = Shoot()
    shown = []
    art = render_frames(app, frames=6, size=SIZE, events=events, on_frame=shown.append)
    with_panel = render_frames(Shoot(), frames=6, size=SIZE, events=events, with_gui=True)
    assert np.abs(with_panel.astype(int) - art).max() > 30  # with_gui keeps the panel
    for name in ("draw", "key"):
        saved = np.asarray(PILImage.open(tmp_path / f"{name}.png").convert("RGBA"))
        assert np.array_equal(panel_pixels(saved), panel_pixels(art)), name
        assert np.array_equal(panel_pixels(grabs[name]), panel_pixels(art)), name
    assert np.array_equal(panel_pixels(shown[-1]), panel_pixels(art))


# --- drawing: segments, the user's state ------------------------------------------------


@pytest.mark.gpu
def test_the_panel_draws_in_window_points_whatever_state_the_sketch_left(monkeypatch):
    seen = {}
    original = GuiLayer.draw

    def spy(layer):
        r = layer.window.renderer
        seen["before"] = (r.current_target, r.matrix, r.style)
        real_draw = Renderer2D.end_overlay

        def end_overlay(r):
            style = r.style
            seen["overlay"] = (r.current_target, r.matrix, style.stroke, style.blend)
            seen["into"] = {seg[4] for seg in r.segments}
            seen["screen"] = r._screen
            real_draw(r)

        monkeypatch.setattr(Renderer2D, "end_overlay", end_overlay)
        original(layer)
        monkeypatch.setattr(Renderer2D, "end_overlay", real_draw)
        seen["after"] = (r.current_target, r.matrix, r.style)

    monkeypatch.setattr(GuiLayer, "draw", spy)

    class Messy(kiln.App):
        def setup(self):
            self.gui = kiln.Gui()
            self.gui.slider("amount", 0.5, 0.0, 1.0)
            self.fbo = kiln.Fbo(64, 64)

        def draw(self):
            kiln.background(*BG)
            kiln.translate(500, 500)  # would push the panel off screen
            kiln.scale(3)
            kiln.stroke(255, 0, 0)  # would outline every panel shape in red
            kiln.fill(0, 255, 0)
            kiln.blend(kiln.Blend.ADD)
            kiln.stroke(width=7)
            # left open: the frame's end ends it; the panel draws on screen
            contextlib.ExitStack().enter_context(self.fbo)

    class Clean(kiln.App):
        def setup(self):
            self.gui = kiln.Gui()
            self.gui.slider("amount", 0.5, 0.0, 1.0)

        def draw(self):
            kiln.background(*BG)

    events = [(0, AWAY)]
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")  # the Fbo left open warns once
        pixels = render_frames(Messy(), frames=2, size=SIZE, events=events, with_gui=True)
    assert seen["overlay"] == (None, IDENTITY, None, kiln.Blend.ALPHA)
    assert seen["into"] == {seen["screen"]}  # every overlay draw goes to the presentation image
    assert seen["after"][0] is seen["before"][0] and seen["after"][1] == seen["before"][1]
    assert seen["after"][2] is seen["before"][2]
    clean = render_frames(Clean(), frames=2, size=SIZE, events=events, with_gui=True)
    assert np.array_equal(pixels, clean)


@pytest.mark.gpu
@pytest.mark.parametrize("last", ["circle", "custom shape"])
def test_a_six_slider_panel_is_two_draws_within_the_budget(last, monkeypatch):
    kinds = []
    original = Renderer2D.end_overlay

    def end_overlay(r):
        kinds.append([seg[0] for seg in r.segments])
        original(r)

    monkeypatch.setattr(Renderer2D, "end_overlay", end_overlay)

    class Count(kiln.App):
        def __init__(self, with_gui):
            self.with_gui = with_gui

        def setup(self):
            if self.with_gui:
                self.gui = kiln.Gui("Segments")
                for i in range(6):
                    self.gui.slider(f"slider {i}", 0.1 * i, 0.0, 1.0)

        def draw(self):
            kiln.background(*BG)
            kiln.fill(255, 122, 69)
            if last == "circle":
                kiln.circle(300, 200, 50)
            else:
                with kiln.shape(close=True):
                    kiln.vertices([(250, 150), (350, 150), (300, 250)])

    calls = {}
    for with_gui in (False, True):
        draws = []
        render_frames(
            Count(with_gui),
            frames=4,
            size=SIZE,
            pixel_ratio=2,
            on_frame=lambda _, draws=draws: draws.append(_state.renderer.draw_calls),
        )
        calls[with_gui] = draws[-1]
    # The panel draws into its own image: one SDF segment of shapes, then one TEX segment of
    # text, whatever the sketch drew last. The budget counts popups closed (theme.py).
    assert kinds[-1] == [SDF, TEX]
    assert calls[True] - calls[False] == 2 <= theme.SEGMENT_BUDGET


def value_right_edge(frame):
    """The rightmost column of the row's white text (the value), in points at 1x."""
    row = frame[ROW_Y - 6 : ROW_Y + 6, ROW_X0 : ROW_X1 + 1, :3]
    ink = np.where((row.min(axis=2) > 110).any(axis=0))[0]
    return ROW_X0 + ink.max() + 1


@pytest.mark.gpu
def test_the_value_text_stays_right_aligned_when_its_width_changes():
    class Grow(kiln.App):
        def setup(self):
            self.gui = kiln.Gui()
            self.n = self.gui.slider("n", 1.0, 0.0, 1000.0)  # shows "1.0"

        def update(self):
            if kiln.clock.frame == 3:
                self.n.value = 500.0  # "500.0": wider

    shown = []
    render_frames(
        Grow(), frames=5, size=SIZE, events=[(0, AWAY)], on_frame=shown.append, with_gui=True
    )
    right = ROW_X1 - theme.TEXT_INSET
    assert abs(value_right_edge(shown[2]) - right) <= 1
    assert abs(value_right_edge(shown[4]) - right) <= 1


# --- the API ------------------------------------------------------------------------------


def test_a_gui_needs_a_running_app():
    with pytest.raises(RuntimeError, match="setup"):
        kiln.Gui()


@pytest.mark.gpu
@pytest.mark.kiln_messages
def test_slider_kinds_and_bad_ranges():
    out = {}

    class Make(kiln.App):
        def setup(self):
            gui = kiln.Gui()
            out["int"] = gui.slider("count", 3, 0, 10)
            out["float"] = gui.slider("amount", 3, 0, 10.0)
            for bad in ((5, 5, 5), (0, 1, 0), (2.0, 0.0, 1.0)):
                with pytest.raises(ValueError):
                    gui.slider("bad", *bad)
            with raises_bad_type(TypeError, param="value"):
                gui.slider("bad", "3", 0, 10)

    render_frames(Make(), size=SIZE)
    assert isinstance(out["int"].value, int) and isinstance(out["int"].max, int)
    assert isinstance(out["float"].value, float)


@pytest.mark.gpu
def test_an_int_slider_only_yields_ints():
    values = []

    class Ints(kiln.App):
        def setup(self):
            self.count = kiln.Gui().slider("count", 5, 0, 10)
            self.count.on_change(values.append)

    events = [(0, MousePress(x=ROW_X0 + 13, y=ROW_Y))]
    events += [(1 + i, MouseMove(ROW_X0 + 13 + i * 17, ROW_Y)) for i in range(15)]
    run(Ints(), events + [(16, MouseRelease())])
    assert all(type(v) is int for v in values)
    assert values == list(range(1, 11))


def test_parameter_value_reset_and_listeners():
    p = kiln.Parameter("speed", 2.0, 0.0, 5.0)
    assert (p.name, p.value, p.default, p.min, p.max) == ("speed", 2.0, 2.0, 0.0, 5.0)
    heard = []
    p.on_change(heard.append)
    p.value = 3.5
    p.value = 3.5  # unchanged: nobody is called
    p.value = 9  # clamped
    p.value = -1
    p.reset()
    assert heard == [3.5, 5.0, 0.0, 2.0]
    assert isinstance(p.value, float)
    n = kiln.Parameter("n", 4, 0, 10)
    n.value = 6.6
    assert n.value == 7 and type(n.value) is int
    free = kiln.Parameter("free", 1.5)
    free.value = 1e9
    assert free.value == 1e9 and free.min is None
    with pytest.raises(ValueError):
        kiln.Parameter("x", 11, 0, 10)
    with pytest.raises(ValueError):
        kiln.Parameter("x", 1, 2, 0)
    with pytest.raises(TypeError):
        kiln.Parameter("x", True, 0, 1)  # a bool or str Parameter has no bounds
    with pytest.raises(TypeError):
        p.value = "3"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_parameter_rejects_nan_and_infinities(bad):
    for args in ((bad,), (0.5, bad, 1.0), (0.5, 0.0, bad)):
        with pytest.raises(ValueError, match="finite"):
            kiln.Parameter("x", *args)
    p, n = kiln.Parameter("p", 0.5, 0.0, 1.0), kiln.Parameter("n", 5, 0, 10)
    heard = []
    p.on_change(heard.append)
    for param in (p, n):
        with pytest.raises(ValueError, match="finite"):
            param.value = bad
    assert (p.value, n.value, heard) == (0.5, 5, [])


@pytest.mark.gpu
def test_accent_takes_a_color_or_channels():
    out = {}

    class Accent(kiln.App):
        def setup(self):
            self.gui = kiln.Gui()
            self.gui.accent = kiln.Color(10, 200, 30)
            out["color"] = self.gui.accent
            self.gui.accent = (1, 2, 3, 4)
            out["tuple"] = self.gui.accent

    render_frames(Accent(), size=SIZE)
    assert out == {"color": (10.0, 200.0, 30.0), "tuple": (1.0, 2.0, 3.0)}


if __name__ == "__main__":
    if sys.argv[1:] != ["--write-baseline"]:
        sys.exit("usage: python tests/test_gui_input.py --write-baseline")
    write_baseline()
