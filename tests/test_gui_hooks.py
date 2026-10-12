"""The widget and layer hooks later widgets build on: cursor_at, scroll, key/focus, popups.

Each test uses a test-only widget or popup, so the plumbing is proven before any real
widget (dropdown, text field, knobs, xy pad) uses it. A widget joins a panel with
``gui._add(widget)``, exactly as the built-in controls do.
"""

import glfw
import pytest

import kiln
from kiln import _state
from kiln.events import Key
from kiln.gui import widgets
from kiln.testing import (
    KeyPress,
    KeyRelease,
    MouseMove,
    MousePress,
    MouseRelease,
    MouseScroll,
    render_frames,
)

pytestmark = pytest.mark.gpu

SIZE = (400, 300)
AWAY = MouseMove(390, 290)
# The default panel at (16, 16), 260 wide: rows x 26..266, from y 64, 4 apart.
SLIDER_Y, PROBE_Y, OPENER_Y = 76, 104, 132
GREEN = (0, 255, 0, 255)


class Probe(widgets.Widget):
    """Records every hook; its left half shows a hand, its right half a resize arrow."""

    takes = (Key.ESCAPE, Key.TAB, ord("a"))

    def __init__(self):
        super().__init__()
        self.events = []

    def cursor_at(self, x, y):
        rx, _, rw, _ = self.rect
        return "hand" if x < rx + rw / 2 else "resize"

    def press(self, x, y, shift):
        self.events.append("press")
        self.gui._layer.focus = self

    def scroll(self, x, y, dx, dy):
        self.events.append(("scroll", dy))
        return True

    def key(self, event):
        self.events.append(("key", event.key))
        return event.key in self.takes

    def blur(self):
        self.events.append("blur")


class Box(widgets.Popup):
    """A green square popup at (150, 150)-(250, 250), recording what reaches it."""

    cursor = "hand"

    def __init__(self, widget):
        super().__init__(widget)
        self.events = []

    def contains(self, x, y):
        return 150 <= x <= 250 and 150 <= y <= 250

    def press(self, x, y, shift):
        self.events.append(("press", x, y))

    def drag(self, x, y, shift):
        self.events.append(("drag", x, y))

    def release(self, x, y):
        self.events.append(("release", x, y))

    def scroll(self, x, y, dx, dy):
        self.events.append(("scroll", dy))
        return True

    def close(self):
        self.events.append("close")

    def draw_shapes(self, fonts):
        kiln.set_color(*GREEN)
        kiln.rect(150, 150, 100, 100)


class Opener(widgets.Widget):
    """A row that opens a Box on press, the way a dropdown opens its list."""

    cursor = "hand"

    def __init__(self):
        super().__init__()
        self.box = None

    def press(self, x, y, shift):
        self.box = Box(self)
        self.gui._layer.open_popup(self.box)


class Hooks(kiln.App):
    def setup(self):
        self.log = []
        self.gui = kiln.Gui()
        self.amount = self.gui.slider("amount", 0.5, 0.0, 1.0)
        self.probe = Probe()
        self.gui._add(self.probe)
        self.opener = Opener()
        self.gui._add(self.opener)
        self.layer = _state.window.gui_layer

    def key_pressed(self, key):
        self.log.append(("key", key))

    def key_released(self, key):
        self.log.append(("key up", key))

    def mouse_pressed(self, x, y, button):
        self.log.append(("pressed", x, y))

    def mouse_released(self, x, y, button):
        self.log.append(("released", x, y))

    def mouse_scrolled(self, x, y, scroll_x, scroll_y):
        self.log.append(("scrolled", scroll_y))


def run(app, events, frames=None, **kwargs):
    frames = frames or max(f for f, *_ in events) + 2
    return render_frames(app, frames=frames, size=SIZE, events=events, **kwargs)


def click(frame, y, x=100):
    return [(frame, MousePress(x=x, y=y)), (frame + 1, MouseRelease())]


def key(frame, code):
    return [(frame, KeyPress(code)), (frame + 1, KeyRelease(code))]


@pytest.fixture
def cursor_calls(monkeypatch):
    """Records glfw.set_cursor as a list of cursor kinds (None is the arrow)."""
    calls = []
    kinds = {glfw.HAND_CURSOR: "hand", glfw.HRESIZE_CURSOR: "resize"}
    monkeypatch.setattr(glfw, "create_standard_cursor", lambda shape: kinds[shape])
    monkeypatch.setattr(glfw, "destroy_cursor", lambda cursor: None)
    monkeypatch.setattr(glfw, "set_cursor", lambda handle, cursor: calls.append(cursor))
    return calls


# --- cursor_at -------------------------------------------------------------------------------


def test_a_widget_chooses_its_cursor_by_position(cursor_calls):
    events = [(0, AWAY), (1, MouseMove(60, PROBE_Y)), (2, MouseMove(240, PROBE_Y))]
    events += [(3, MousePress(x=60, y=PROBE_Y)), (4, MouseMove(240, PROBE_Y))]  # captured
    events += [(5, MouseRelease()), (6, AWAY)]
    run(Hooks(), events)
    assert cursor_calls == ["hand", "resize", "hand", "resize", None]


# --- scroll ----------------------------------------------------------------------------------


def test_a_scroll_reaches_the_row_under_the_pointer_and_never_the_app():
    app = Hooks()
    events = [(0, MouseMove(100, PROBE_Y)), (1, MouseScroll(0, 2))]
    events += [(2, MouseMove(100, SLIDER_Y)), (3, MouseScroll(0, 3))]  # a row without scroll
    events += [(4, MouseMove(100, 30)), (5, MouseScroll(0, 4))]  # the header
    events += [(6, AWAY), (7, MouseScroll(0, 5))]  # off the panel: the App's
    run(app, events)
    assert app.probe.events == [("scroll", 2)]
    assert app.log == [("scrolled", 5)]


# --- key and focus ---------------------------------------------------------------------------


def test_a_focused_widget_takes_keys_first_and_their_releases_too():
    app = Hooks()
    events = click(0, PROBE_Y)  # focus the probe
    events += key(2, ord("a")) + key(4, Key.ESCAPE) + key(6, Key.TAB)  # taken
    events += key(8, ord("b"))  # declined: the App gets it, press and release
    run(app, events, frames=12)
    assert app.layer.focus is app.probe
    assert app.probe.events == [
        "press",
        ("key", ord("a")),
        ("key", Key.ESCAPE),
        ("key", Key.TAB),
    ] + [("key", ord("b"))]
    assert app.log == [("key", ord("b")), ("key up", ord("b"))]
    assert app.gui.visible  # Tab was the widget's, not the panels' toggle


def test_esc_taken_by_the_focus_does_not_quit():
    frames = []

    class Count(Hooks):
        def update(self):
            frames.append(kiln.get_frame_num())

    run(Count(), click(0, PROBE_Y) + key(3, Key.ESCAPE), frames=8)
    assert len(frames) == 8


def test_a_press_elsewhere_or_hiding_the_panel_ends_the_focus():
    app = Hooks()
    events = click(0, PROBE_Y) + click(2, SLIDER_Y)  # another row
    events += key(4, ord("a"))  # nobody is focused: the App's
    run(app, events)
    assert app.layer.focus is None and app.probe.events == ["press", "blur"]
    assert app.log == [("key", ord("a")), ("key up", ord("a"))]

    app = Hooks()
    run(app, click(0, PROBE_Y) + click(2, 280, x=380))  # off every panel
    assert app.layer.focus is None and app.log[0] == ("pressed", 380, 280)

    class Hide(Hooks):
        def update(self):
            if kiln.get_frame_num() == 3:
                self.gui.visible = False

    app = Hide()
    run(app, click(0, PROBE_Y) + key(4, Key.TAB))  # Tab is the panels' again: it shows them
    assert app.layer.focus is None and app.probe.events == ["press", "blur"]
    assert app.gui.visible


def test_with_no_focus_tab_and_esc_behave_as_before():
    frames = []

    class Count(Hooks):
        def update(self):
            frames.append(kiln.get_frame_num())

    app = Count()
    run(app, key(0, Key.TAB) + key(2, Key.ESCAPE), frames=8)
    assert not app.gui.visible and len(frames) == 3  # Tab hid the panels; Esc quit


# --- popups ----------------------------------------------------------------------------------


class WithB(Hooks):
    """A second panel, B, on top, under where the popup opens."""

    def setup(self):
        super().setup()
        self.b = kiln.Gui("B", x=140, y=140)
        self.b_amount = self.b.slider("b", 0.5, 0.0, 1.0)


def test_a_popup_draws_above_every_panel():
    app = WithB()
    frame = run(app, click(0, OPENER_Y) + [(2, AWAY)], frames=4, with_gui=True)
    assert app.layer.popup is app.opener.box
    assert tuple(frame[200, 200]) == GREEN  # over panel B, which is on top of A
    assert tuple(frame[200, 300]) != GREEN


def test_a_popup_takes_presses_drags_and_scrolls_first():
    app = WithB()
    events = click(0, OPENER_Y)
    # Panel B's slider row is y 188..212 under the popup: B must not see any of this.
    events += [(2, MouseMove(200, 200)), (3, MousePress(x=200, y=200))]
    events += [(4, MouseMove(210, 205)), (5, MouseRelease()), (6, MouseScroll(0, 1))]
    run(app, events)
    box = app.opener.box
    assert box.events == [("press", 200, 200), ("drag", 210, 205), ("release", 210, 205)] + [
        ("scroll", 1)
    ]
    assert app.b_amount.value == 0.5 and app.log == []
    assert app.layer.popup is box


def test_a_press_off_the_popup_closes_it_and_goes_nowhere():
    app = WithB()
    # The close press lands on A's slider: neither A nor the App gets it, nor its release.
    run(app, click(0, OPENER_Y) + click(3, SLIDER_Y, x=200))
    assert app.layer.popup is None and app.opener.box.events == ["close"]
    assert app.amount.value == 0.5 and app.log == []
    app = WithB()
    run(app, click(0, OPENER_Y) + click(3, 280, x=380) + click(6, 280, x=380))
    assert app.log == [("pressed", 380, 280), ("released", 380, 280)]  # only the second


def test_esc_closes_a_popup_without_quitting_or_reaching_the_app():
    frames = []

    class Count(WithB):
        def update(self):
            frames.append(kiln.get_frame_num())

    app = Count()
    run(app, click(0, OPENER_Y) + key(3, Key.ESCAPE), frames=8)
    assert app.layer.popup is None and app.opener.box.events == ["close"]
    assert len(frames) == 8 and app.log == []


def test_hiding_the_panel_of_its_widget_closes_the_popup():
    class Hide(WithB):
        def update(self):
            if kiln.get_frame_num() == 3:
                self.gui.visible = False

    app = Hide()
    run(app, click(0, OPENER_Y), frames=5)
    assert app.layer.popup is None and app.opener.box.events == ["close"]


def test_a_popup_shows_its_cursor_and_no_hover_beneath(cursor_calls):
    app = WithB()
    run(app, click(0, OPENER_Y) + [(2, MouseMove(200, 200))], frames=5)
    assert cursor_calls[-1] == "hand"  # the popup's, over B's slider (which would be "resize")
    assert app.b._rows[0].hover == 0.0
