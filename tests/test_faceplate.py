"""kiln.gui.faceplate: hardware-replica faders and buttons on a plate (no window, no GL).

A real ``GuiLayer`` runs on a stand-in window, so presses, drags and releases go through
the same capture rules as on screen; nothing is drawn.
"""

from types import SimpleNamespace

import pytest

from kiln import _state
from kiln.events import Key, MouseButton
from kiln.gui import theme
from kiln.gui.faceplate import TRAVEL, Button, Faceplate, Fader, Section
from kiln.gui.layer import GuiLayer
from kiln.gui.parameter import Parameter, choice_kind

LEFT = MouseButton.LEFT
SCALE = 2.0
FADER = (50, 100)  # panel units: the fader's centre on the plate
BUTTON = (150, 100)


class _Window:
    """The window as a GuiLayer reads it: the pointer, the buttons held, no cursor handle."""

    def __init__(self):
        self.mouse_x = self.mouse_y = 0.0
        self.buttons_down = set()
        self._handle = None
        self.renderer = SimpleNamespace(size=(800, 600), release_overlay=lambda: None)
        self.gui_layer = GuiLayer(self)
        self.gui_layer.fonts = object()  # never drawn: no fonts to load


@pytest.fixture
def window(monkeypatch):
    win = _Window()
    monkeypatch.setattr(_state, "window", win)
    monkeypatch.setattr(_state, "frame_start", 10.0)
    return win


def screen(x, y):
    """A plate at (0, 0), scale SCALE: panel units to window points."""
    return x * SCALE, y * SCALE


def press(win, x, y, shift=False):
    win.buttons_down.add(LEFT)
    win.mouse_x, win.mouse_y = x, y
    return win.gui_layer.press(x, y, LEFT, Key.SHIFT if shift else 0)


def move(win, x, y, shift=False):
    win.mouse_x, win.mouse_y = x, y
    return win.gui_layer.move(x, y, Key.SHIFT if shift else 0)


def release(win, x, y):
    win.buttons_down.discard(LEFT)
    return win.gui_layer.release(x, y, LEFT)


def drag(win, start, dy, shift=False):
    x, y = start
    press(win, x, y, shift)
    move(win, x, y + dy / 2, shift)
    move(win, x, y + dy, shift)
    release(win, x, y + dy)


@pytest.fixture
def plate(window):
    plate = Faceplate(0, 0, scale=SCALE, width=300, height=200)
    plate.add(Section("VCF", 280, frame=150), 10, 10)
    return plate


def test_a_drag_sets_the_fader_and_shift_drags_a_tenth(window, plate):
    level = Parameter("level", 0.5, 0.0, 1.0)
    plate.add(Fader(level, "LEVEL"), *FADER)
    start = screen(*FADER)
    span = TRAVEL * SCALE
    drag(window, start, -span / 4)  # up a quarter of the travel
    assert level.value == pytest.approx(0.75)
    _state.frame_start = 20.0  # not a double-click
    drag(window, start, span / 2, shift=True)  # down half the travel, fine
    assert level.value == pytest.approx(0.75 - 0.5 * theme.FINE)
    _state.frame_start = 30.0
    drag(window, start, 4 * span)  # far past the bottom: clamped
    assert level.value == 0.0
    assert not window.gui_layer.holds_pointer


def test_a_double_click_resets_and_the_wheel_nudges(window, plate):
    cut = Parameter("cut", 0.3, 0.0, 1.0)
    plate.add(Fader(cut), *FADER)
    cut.value = 0.9
    x, y = screen(*FADER)
    press(window, x, y)
    release(window, x, y)
    _state.frame_start += theme.DOUBLE_CLICK / 2
    press(window, x, y)
    release(window, x, y)
    assert cut.value == pytest.approx(0.3)
    assert window.gui_layer.scroll(x, y, 0, 1)
    assert cut.value == pytest.approx(0.32)


def test_setting_the_parameter_moves_the_handle(window, plate):
    level = Parameter("level", 0, 0, 127)
    fader = plate.add(Fader(level), *FADER)
    assert isinstance(fader, Fader)
    bottom = fader.handle_y()
    assert bottom == pytest.approx((FADER[1] + TRAVEL / 2) * SCALE)
    level.value = 127  # as a MIDI CC would
    assert fader.handle_y() == pytest.approx((FADER[1] - TRAVEL / 2) * SCALE)
    level.value = 64
    assert bottom > fader.handle_y() > (FADER[1] - TRAVEL / 2) * SCALE


def test_a_cycle_button_steps_and_wraps_its_leds(window, plate):
    mode = Parameter("mode", "KEY", kind=choice_kind(("KEY", "FREE", "SYNC")))
    button = plate.add(Button(mode, "cycle"), *BUTTON)
    assert isinstance(button, Button)
    assert button.labels == ("KEY", "FREE", "SYNC") and button.lit() == [True, False, False]
    x, y = screen(*BUTTON)
    seen = []
    for _ in range(3):
        press(window, x, y)
        release(window, x, y)
        seen.append((mode.value, button.lit()))
    assert seen == [
        ("FREE", [False, True, False]),
        ("SYNC", [False, False, True]),
        ("KEY", [True, False, False]),
    ]


def test_an_int_cycle_and_a_toggle_and_a_momentary(window, plate):
    octave = Parameter("oct", 0, -1, 1)
    cycle = plate.add(Button(octave, "cycle", labels=("-1", "0", "+1")), *BUTTON)
    inv = Parameter("inv", False)
    toggle = plate.add(Button(inv, "toggle"), 220, 100)
    held = Parameter("hold", False)
    plate.add(Button(held, "momentary", leds=0), 260, 100)
    x, y = screen(*BUTTON)
    press(window, x, y)
    release(window, x, y)
    assert octave.value == 1
    press(window, x, y)
    release(window, x, y)
    assert octave.value == -1 and cycle.lit() == [True, False, False]
    tx, ty = screen(220, 100)
    press(window, tx, ty)
    release(window, tx, ty)
    assert inv.value is True and toggle.lit() == [True]
    press(window, tx, ty)
    release(window, tx, ty)
    assert inv.value is False and toggle.lit() == [False]
    mx, my = screen(260, 100)
    press(window, mx, my)
    assert held.value is True
    release(window, mx, my)
    assert held.value is False


def test_a_parameter_change_lights_the_right_led(window, plate):
    shape = Parameter("shape", "SINE", kind=choice_kind(("SINE", "TRI", "SAW", "REC", "RND")))
    button = plate.add(Button(shape, "cycle"), *BUTTON)
    assert isinstance(button, Button)
    shape.value = "REC"  # from MIDI, not a click
    assert button.lit() == [False, False, False, True, False]
    flag = Parameter("flag", False)
    toggle = plate.add(Button(flag), 220, 100)
    assert isinstance(toggle, Button)
    flag.value = True
    assert toggle.lit() == [True]


def test_buttons_check_their_parameter():
    with pytest.raises(ValueError):
        Button(Parameter("x", 0.5, 0.0, 1.0), "toggle")
    with pytest.raises(ValueError):
        Button(Parameter("x", True), "cycle")
    with pytest.raises(ValueError):
        Button(Parameter("x", True), "latch")
    with pytest.raises(ValueError):
        Fader(Parameter("x", True))


def test_remove_takes_the_plate_off_the_layer(window, plate):
    level = Parameter("level", 0.5, 0.0, 1.0)
    plate.add(Fader(level), *FADER)
    layer = window.gui_layer
    assert plate in layer.panels
    x, y = screen(*FADER)
    press(window, x, y)
    move(window, x, y - 20)
    plate.remove()  # mid-drag: the drag ends, its buttons stay swallowed until up
    assert plate not in layer.panels
    value = level.value
    move(window, x, y - 60)
    assert level.value == value
    release(window, x, y - 60)
    assert not layer.holds_pointer
    assert not press(window, x, y)  # nothing there now: the App's
    release(window, x, y)
    plate.remove()  # again: nothing
    assert level.value == value
