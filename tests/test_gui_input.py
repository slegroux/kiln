"""kiln.Gui: the panel, the slider, input capture and the overlay pass (kiln-gui item 2).

``test_a_sketch_with_no_gui_is_identical_to_main`` compares the pixels, the draw
records and the event log of a sketch with scripted input against the ones saved
at ``main`` 83db8cf, the commit before kiln.Gui (``data/gui_no_gui_baseline.npz``,
written by running this file as a script on that commit).
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import kiln
from kiln import _state
from kiln.graphics.renderer import IDENTITY, SDF, TEX
from kiln.testing import (
    KeyPress,
    KeyRelease,
    MouseMove,
    MousePress,
    MouseRelease,
    render_frames,
)

pytestmark = pytest.mark.gpu

BASELINE = Path(__file__).parent / "data" / "gui_no_gui_baseline.npz"
SIZE = (400, 300)
BG = (20, 24, 32)

# The default panel: Gui() at (16, 16), 260 wide. Header 38, then 10 of padding: the
# first row is at x 26..266, y 64..88.
ROW_X0, ROW_X1, ROW_Y = 26, 266, 76
HEADER_Y = 35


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
            kiln.set_color(255, 200, 80)
            for x, y in self.marks:
                kiln.draw_circle(x % 120, y % 80, 6)
        kiln.set_color(255)
        self.fbo.draw(260, 200)
        kiln.push_matrix()
        kiln.translate(200, 150)
        kiln.rotate_deg(12)
        kiln.set_color(255, 122, 69, 200)
        kiln.draw_rect_rounded(-60, -30, 120, 60, 10)
        kiln.pop_matrix()
        kiln.no_fill()
        kiln.set_line_width(2)
        kiln.set_color(120, 200, 255)
        for x, y in self.marks:
            kiln.draw_circle(x, y, 14)
        kiln.fill()
        kiln.set_color(230)
        kiln.draw_bitmap_string(f"{len(self.log)} events", 10, 290)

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
    """Writes the baseline file. Run only on main before kiln.Gui (83db8cf)."""
    data = {}
    for ratio in (1, 2):
        pixels, records, log = capture_no_gui(ratio)
        data |= {f"pixels_{ratio}": pixels, f"records_{ratio}": records, f"log_{ratio}": log}
    BASELINE.parent.mkdir(exist_ok=True)
    np.savez_compressed(BASELINE, **data)


@pytest.mark.parametrize("ratio", [1, 2])
def test_a_sketch_with_no_gui_is_identical_to_main(ratio):
    base = np.load(BASELINE)
    pixels, records, log = capture_no_gui(ratio)
    assert log.tolist() == base[f"log_{ratio}"].tolist()
    assert np.array_equal(records, base[f"records_{ratio}"])
    # Same machine, same GPU, same draws: the pixels match exactly.
    assert np.array_equal(pixels, base[f"pixels_{ratio}"])


# --- sketches with a panel --------------------------------------------------------------


class Sketch(NoGuiSketch):
    """The no-Gui sketch plus a panel with one slider, 0..1 from 0.5."""

    def setup(self):
        super().setup()
        self.gui = kiln.Gui()
        self.amount = self.gui.slider("amount", 0.5, 0.0, 1.0)
        self.values = []
        self.amount.on_change(self.values.append)


def run(app, events, frames=None, **kwargs):
    frames = frames or max(f for f, *_ in events) + 2
    return render_frames(app, frames=frames, size=SIZE, events=events, **kwargs)


def presses(app):
    return [e for e in app.log if not e.startswith(("moved", "key"))]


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


def test_moves_always_reach_the_app():
    app = Sketch()
    run(app, [(0, MouseMove(ROW_X0 + 10, ROW_Y)), (1, MouseMove(100, HEADER_Y))])
    assert app.log == [f"moved {ROW_X0 + 10} {ROW_Y}", f"moved 100 {HEADER_Y}"]
    assert (app.mouse_x, app.mouse_y) == (100, HEADER_Y)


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


def panel_pixels(pixels):
    """The panel's body, left of the row (no Fbo or rectangle of the sketch there)."""
    return pixels[60:90, 18:24, :3].astype(int)


def test_tab_hides_and_shows_every_panel_and_still_reaches_key_pressed():
    seen = {}

    class TwoPanels(Sketch):
        def setup(self):
            # Made first and hidden: with one panel shown, Tab hides all, then shows all.
            self.other = kiln.Gui("Other", x=200, y=200, width=150)
            self.other.visible = False
            super().setup()

        def update(self):
            seen[kiln.get_frame_num()] = (self.gui.visible, self.other.visible)

    app = TwoPanels()
    frames = []
    events = [
        (2, KeyPress(kiln.Key.TAB)),
        (3, KeyRelease(kiln.Key.TAB)),
        (4, MousePress(x=ROW_X0 + 10, y=ROW_Y)),  # hidden panel: the press is the App's
        (5, MouseRelease()),
        (6, KeyPress(kiln.Key.TAB)),
    ]
    run(app, events, frames=8, on_frame=frames.append)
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


def test_a_double_click_resets_to_the_default():
    app = Sketch()
    x = ROW_X0 + 200
    events = [
        (0, MousePress(x=x, y=ROW_Y)),
        (1, MouseRelease()),
        (2, MousePress(x=x + 1, y=ROW_Y)),  # within the slop and the time: a double-click
        (3, MouseMove(x + 30, ROW_Y)),  # no drag after a reset
        (4, MouseRelease()),
    ]
    run(app, events)
    assert app.values == [pytest.approx(200 / 240), 0.5]
    assert app.amount.value == 0.5


def test_two_clicks_apart_are_two_jumps_not_a_double_click():
    app = Sketch()
    events = [
        (0, MousePress(x=ROW_X0 + 200, y=ROW_Y)),
        (1, MouseRelease()),
        (2, MousePress(x=ROW_X0 + 60, y=ROW_Y)),
        (3, MouseRelease()),
    ]
    run(app, events)
    assert app.amount.value == pytest.approx(60 / 240)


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


def test_a_shift_drag_moves_one_tenth_as_far():
    plain = drag_by(80, shift=False)
    fine = drag_by(80, shift=True)
    assert plain == pytest.approx(80 / 240)
    assert fine == pytest.approx(plain / 10)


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


def test_the_chevron_collapses_the_panel():
    app = Sketch()
    chevron = (16 + 260 - 20, HEADER_Y)
    events = [(0, MousePress(x=chevron[0], y=chevron[1])), (1, MouseRelease())]
    events += [(2, MousePress(x=ROW_X0 + 10, y=ROW_Y)), (3, MouseRelease())]
    frames = []
    run(app, events, frames=5, on_frame=frames.append)
    assert app.gui.collapsed
    assert app.gui.height == 38
    # The row is gone: a press there is the App's, and the value is untouched.
    assert presses(app)[0] == f"pressed {ROW_X0 + 10} {ROW_Y} 0"
    assert app.amount.value == 0.5
    # Nothing of the panel is drawn below its header.
    assert np.abs(frames[-1][76:90, 200:210, :3].astype(int) - np.array(BG)).max() == 0


def test_hover_feedback_eases_in_by_the_frame_clock():
    seen = []

    class Watch(Sketch):
        def setup(self):
            super().setup()
            kiln.set_frame_rate(100)  # 10 ms frames: the 80 ms fade takes about 8

        def update(self):
            seen.append(self.gui._rows[0].hover)

    run(Watch(), [(0, MouseMove(ROW_X0 + 100, ROW_Y))], frames=20)
    fading = [v for v in seen if 0.0 < v < 1.0]
    assert seen[0] == 0.0
    assert seen == sorted(seen)
    assert len(fading) >= 4  # it fades over several frames, it doesn't jump
    assert seen[-1] == 1.0


# --- drawing: overlay, segments, the user's state ----------------------------------------


def test_the_panel_is_drawn_on_top_and_restores_the_sketchs_state():
    after = {}

    class Messy(kiln.App):
        def setup(self):
            self.gui = kiln.Gui()
            self.gui.slider("amount", 0.5, 0.0, 1.0)
            self.fbo = kiln.Fbo(64, 64)

        def draw(self):
            kiln.background(*BG)
            kiln.translate(500, 500)  # would push the panel off screen
            kiln.scale(3)
            kiln.set_stroke_color(255, 0, 0)  # would outline every panel shape in red
            kiln.set_color(0, 255, 0)
            kiln.enable_blend_mode(kiln.BlendMode.ADD)
            kiln.set_line_width(7)
            self.fbo.begin()  # left begun: the panel still draws on the window
            r = _state.renderer
            self.style = r.style
            self.matrix = r.matrix
            r.begin_overlay()
            style = r.style
            after["overlay"] = (r.current_target, r.matrix, style.stroke_color, style.blend_mode)
            r.end_overlay()
            after["restored"] = (r.current_target, r.matrix, r.style)

    class Clean(kiln.App):
        def setup(self):
            self.gui = kiln.Gui()
            self.gui.slider("amount", 0.5, 0.0, 1.0)

        def draw(self):
            kiln.background(*BG)

    app = Messy()
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")  # the Fbo left begun warns once
        pixels = render_frames(app, frames=2, size=SIZE)
    assert after["overlay"] == (None, IDENTITY, None, kiln.BlendMode.ALPHA)
    assert after["restored"] == (app.fbo, app.matrix, app.style)
    assert after["restored"][2] is app.style
    # On the window, unmoved, unscaled, unstroked, alpha blended: as in a clean sketch.
    assert np.array_equal(pixels, render_frames(Clean(), frames=2, size=SIZE))


@pytest.mark.parametrize("last", ["circle", "custom shape"])
def test_a_six_slider_panel_adds_at_most_two_draws(last):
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
            kiln.set_color(255, 122, 69)
            if last == "circle":
                kiln.draw_circle(300, 200, 50)
            else:
                kiln.begin_shape()
                kiln.vertices([(250, 150), (350, 150), (300, 250)])
                kiln.end_shape(True)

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
    # After a circle the panel's shapes continue the sketch's SDF segment, so only its
    # text is a new draw; after a custom shape (a mesh) its shapes are one more.
    assert calls[True] - calls[False] == (1 if last == "circle" else 2)


def test_the_text_pass_is_one_tex_segment_after_the_shapes():
    kinds = []

    class Peek(kiln.App):
        def setup(self):
            self.gui = kiln.Gui()
            self.gui.slider("a", 0.2, 0.0, 1.0)
            self.gui.slider("b", 3, 0, 10)

        def draw(self):
            kiln.background(*BG)

    class Spy(Peek):
        def draw(self):
            super().draw()
            r = _state.renderer
            before = len(r.segments)
            r.begin_overlay()
            for gui in _state.guis:
                gui._draw()
            kinds.append([seg[0] for seg in r.segments[before:]])
            r.end_overlay()

    render_frames(Spy(), frames=2, size=SIZE, pixel_ratio=2)
    # The panel drawn by hand: one SDF segment of shapes, then one TEX segment of text.
    assert kinds[-1] == [SDF, TEX]


# --- the API ------------------------------------------------------------------------------


def test_a_gui_needs_a_running_app():
    with pytest.raises(RuntimeError, match="setup"):
        kiln.Gui()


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
            with pytest.raises(TypeError):
                gui.slider("bad", "3", 0, 10)

    render_frames(Make(), size=SIZE)
    assert isinstance(out["int"].value, int) and isinstance(out["int"].max, int)
    assert isinstance(out["float"].value, float)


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
        kiln.Parameter("x", True)
    with pytest.raises(TypeError):
        p.value = "3"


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


def test_panels_are_forgotten_when_the_window_closes():
    render_frames(Sketch(), size=SIZE)
    assert _state.guis == []


if __name__ == "__main__":
    if sys.argv[1:] != ["--write-baseline"]:
        sys.exit("usage: python tests/test_gui_input.py --write-baseline")
    write_baseline()
