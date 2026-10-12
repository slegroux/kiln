"""Input events: GLFW callback handlers dispatch to the App with oF's arguments."""

import glfw
import pytest

import kiln
from kiln import Key, MouseButton
from kiln._window import GlfwWindow
from kiln.testing import (
    KeyPress,
    KeyRelease,
    MouseEnter,
    MouseExit,
    MouseMove,
    MousePress,
    MouseRelease,
    MouseScroll,
    render_frames,
)

pytestmark = pytest.mark.gpu


class Recorder(kiln.App):
    def __init__(self):
        self.calls = []

    def key_pressed(self, key):
        self.calls.append(("key_pressed", key))

    def key_released(self, key):
        self.calls.append(("key_released", key))

    def mouse_moved(self, x, y):
        self.calls.append(("mouse_moved", x, y, self.mouse_x, self.mouse_y))

    def mouse_dragged(self, x, y, button):
        self.calls.append(("mouse_dragged", x, y, button))

    def mouse_pressed(self, x, y, button):
        self.calls.append(("mouse_pressed", x, y, button))

    def mouse_released(self, x, y, button):
        self.calls.append(("mouse_released", x, y, button))

    def mouse_scrolled(self, x, y, scroll_x, scroll_y):
        self.calls.append(("mouse_scrolled", x, y, scroll_x, scroll_y))

    def mouse_entered(self, x, y):
        self.calls.append(("mouse_entered", x, y))

    def mouse_exited(self, x, y):
        self.calls.append(("mouse_exited", x, y))

    def window_resized(self, w, h):
        self.calls.append(("window_resized", w, h))

    def files_dropped(self, info):
        self.calls.append(("files_dropped", info))


@pytest.fixture
def win():
    window = GlfwWindow(100, 80, visible=False, vsync=False, pixel_ratio=2.0)
    window.app = Recorder()
    yield window
    window.close()


def press(win, key, mods=0, action=glfw.PRESS):
    win._on_key(win._handle, key, glfw.get_key_scancode(key), action, mods)


def test_mouse_x_updated_before_callback(win):
    win._on_cursor_pos(win._handle, 12.5, 30.0)
    assert win.app.calls == [("mouse_moved", 12.5, 30.0, 12.5, 30.0)]
    assert (kiln.get_mouse_x(), kiln.get_mouse_y()) == (12.5, 30.0)
    win._on_cursor_pos(win._handle, 20.0, 31.0)
    assert (kiln.get_previous_mouse_x(), kiln.get_previous_mouse_y()) == (12.5, 30.0)
    assert (win.app.mouse_x, win.app.mouse_y) == (20.0, 31.0)


def test_drag_vs_move_and_button_mapping(win):
    h = win._handle
    win._on_cursor_pos(h, 1, 2)
    # GLFW right is 1 and middle 2; oF is the other way round.
    win._on_mouse_button(h, glfw.MOUSE_BUTTON_RIGHT, glfw.PRESS, 0)
    win._on_cursor_pos(h, 3, 4)
    win._on_mouse_button(h, glfw.MOUSE_BUTTON_RIGHT, glfw.RELEASE, 0)
    win._on_mouse_button(h, glfw.MOUSE_BUTTON_MIDDLE, glfw.PRESS, 0)
    win._on_mouse_button(h, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
    win._on_cursor_pos(h, 5, 6)
    names = [c[0] for c in win.app.calls]
    assert names == [
        "mouse_moved", "mouse_pressed", "mouse_dragged", "mouse_released",
        "mouse_pressed", "mouse_pressed", "mouse_dragged",
    ]  # fmt: skip
    calls = win.app.calls
    assert calls[1] == ("mouse_pressed", 1, 2, MouseButton.RIGHT)
    assert calls[2] == ("mouse_dragged", 3, 4, MouseButton.RIGHT)
    assert calls[3] == ("mouse_released", 3, 4, MouseButton.RIGHT)
    assert calls[4][3] == MouseButton.MIDDLE
    assert calls[6] == ("mouse_dragged", 5, 6, MouseButton.LEFT)


def test_mouse_pressed_state(win):
    h = win._handle
    assert not kiln.get_mouse_pressed()
    win._on_mouse_button(h, glfw.MOUSE_BUTTON_RIGHT, glfw.PRESS, 0)
    assert kiln.get_mouse_pressed()
    assert kiln.get_mouse_pressed(MouseButton.RIGHT)
    assert not kiln.get_mouse_pressed(MouseButton.LEFT)
    win._on_mouse_button(h, glfw.MOUSE_BUTTON_RIGHT, glfw.RELEASE, 0)
    assert not kiln.get_mouse_pressed()


def test_scroll_enter_exit(win):
    h = win._handle
    win._on_cursor_pos(h, 7, 8)
    win.app.calls.clear()
    win._on_scroll(h, 0.5, -2.0)
    win._on_cursor_enter(h, 1)
    win._on_cursor_enter(h, 0)
    assert win.app.calls == [
        ("mouse_scrolled", 7, 8, 0.5, -2.0),
        ("mouse_entered", 7, 8),
        ("mouse_exited", 7, 8),
    ]


def test_file_drop(win):
    win._on_cursor_pos(win._handle, 9, 10)
    win.app.calls.clear()
    win._on_drop(win._handle, ["/a.png", "/b.txt"])
    ((name, info),) = win.app.calls
    assert name == "files_dropped"
    assert info.files == ["/a.png", "/b.txt"]
    assert info.position == (9, 10)


def test_resize_in_points_under_pixel_ratio_2(win):
    glfw.set_window_size(win._handle, 120, 90)
    glfw.poll_events()
    win.loop(win.app, frames=1)
    assert ("window_resized", 120, 90) in win.app.calls
    assert win.renderer.pixel_size == (240, 180)


def test_printable_keys_follow_shift_and_caps(win):
    press(win, glfw.KEY_A)
    press(win, glfw.KEY_A, action=glfw.RELEASE)
    press(win, glfw.KEY_A, glfw.MOD_SHIFT)
    press(win, glfw.KEY_A, action=glfw.RELEASE)
    press(win, glfw.KEY_A, glfw.MOD_CAPS_LOCK)
    press(win, glfw.KEY_A, action=glfw.RELEASE)
    press(win, glfw.KEY_A, glfw.MOD_CAPS_LOCK | glfw.MOD_SHIFT)
    press(win, glfw.KEY_1, glfw.MOD_SHIFT)
    press(win, glfw.KEY_SPACE)
    pressed = [c[1] for c in win.app.calls if c[0] == "key_pressed"]
    assert pressed == [ord("a"), ord("A"), ord("A"), ord("a"), ord("!"), Key.SPACE]
    assert pressed[0] == 97


def test_release_matches_press_when_shift_changes(win):
    press(win, glfw.KEY_A, glfw.MOD_SHIFT)
    assert kiln.get_key_pressed(ord("A"))
    press(win, glfw.KEY_A, action=glfw.RELEASE)  # shift already let go
    assert win.app.calls[-1] == ("key_released", ord("A"))
    assert not kiln.get_key_pressed()


def test_special_keys_and_state(win):
    press(win, glfw.KEY_LEFT)
    press(win, glfw.KEY_F5)
    press(win, glfw.KEY_ENTER)
    press(win, glfw.KEY_LEFT, action=glfw.REPEAT)
    assert win.app.calls == [
        ("key_pressed", Key.LEFT),
        ("key_pressed", Key.F5),
        ("key_pressed", Key.RETURN),
    ]
    assert Key.LEFT == 0xE00C and Key.F5 == 0xE004 and Key.RETURN == 13
    assert kiln.get_key_pressed(Key.LEFT) and kiln.get_key_pressed()
    press(win, glfw.KEY_LEFT, action=glfw.RELEASE)
    assert not kiln.get_key_pressed(Key.LEFT)
    assert win.app.calls[-1] == ("key_released", Key.LEFT)


def test_escape_exits_unless_disabled(win):
    press(win, glfw.KEY_ESCAPE)
    assert win.should_close()
    assert win.app.calls == [("key_pressed", Key.ESCAPE)]
    glfw.set_window_should_close(win._handle, False)
    kiln.set_escape_quits_app(False)
    press(win, glfw.KEY_ESCAPE)
    assert not win.should_close()
    assert win.app.calls[-1] == ("key_pressed", Key.ESCAPE)


def test_event_overloads_default_to_scalar_callbacks(win):
    events = []

    class Full(Recorder):
        def key_pressed_event(self, event):
            events.append(event)
            super().key_pressed_event(event)

    win.app = Full()
    press(win, glfw.KEY_A, glfw.MOD_SHIFT)
    assert events[0].key == ord("A") and events[0].keycode == glfw.KEY_A
    assert events[0].modifiers == Key.SHIFT
    assert win.app.calls == [("key_pressed", ord("A"))]


class ModifierSpy(Recorder):
    def __init__(self):
        super().__init__()
        self.events = []

    def key_pressed_event(self, event):
        self.events.append(("key", event.key, event.modifiers))

    def mouse_pressed_event(self, event):
        self.events.append(("press", event.button, event.modifiers))

    def mouse_moved_event(self, event):
        self.events.append(("move", event.modifiers))


def test_modifiers_use_of_bits_and_ignore_caps_lock(win):
    win.app = ModifierSpy()
    press(win, glfw.KEY_A, glfw.MOD_CAPS_LOCK)
    assert win.app.events[-1] == ("key", ord("A"), 0)
    assert not win.app.events[-1][2] & Key.COMMAND
    press(win, glfw.KEY_A, glfw.MOD_SUPER)
    assert win.app.events[-1][2] & Key.COMMAND
    assert win.app.events[-1][2] == Key.SUPER
    press(win, glfw.KEY_B, glfw.MOD_SHIFT | glfw.MOD_CONTROL | glfw.MOD_ALT | glfw.MOD_NUM_LOCK)
    assert win.app.events[-1][2] == Key.SHIFT | Key.CONTROL | Key.ALT


def test_mouse_events_carry_modifiers(win):
    win.app = ModifierSpy()
    win._on_mouse_button(win._handle, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, glfw.MOD_SHIFT)
    assert win.app.events[-1] == ("press", MouseButton.LEFT, Key.SHIFT)
    win._on_mouse_button(win._handle, glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 0)
    press(win, glfw.KEY_LEFT_ALT, glfw.MOD_ALT)
    win._on_cursor_pos(win._handle, 3.0, 4.0)
    assert win.app.events[-1] == ("move", Key.ALT)


def test_generic_modifier_held_while_either_side_is_down(win):
    press(win, glfw.KEY_LEFT_SHIFT, glfw.MOD_SHIFT)
    assert kiln.get_key_pressed(Key.SHIFT) and kiln.get_key_pressed(Key.LEFT_SHIFT)
    press(win, glfw.KEY_RIGHT_SHIFT, glfw.MOD_SHIFT)
    press(win, glfw.KEY_LEFT_SHIFT, glfw.MOD_SHIFT, action=glfw.RELEASE)
    assert kiln.get_key_pressed(Key.SHIFT)
    press(win, glfw.KEY_RIGHT_SHIFT, 0, action=glfw.RELEASE)
    assert not kiln.get_key_pressed(Key.SHIFT)
    press(win, glfw.KEY_LEFT_SUPER, glfw.MOD_SUPER)
    assert kiln.get_key_pressed(Key.COMMAND) and not kiln.get_key_pressed(Key.SHIFT)
    # One callback per key, with the side-specific code.
    assert win.app.calls[-1] == ("key_pressed", Key.LEFT_SUPER)


def test_simulated_modifiers_follow_held_keys():
    app = ModifierSpy()
    render_frames(
        app,
        frames=2,
        size=(20, 20),
        events=[
            (0, KeyPress(Key.LEFT_COMMAND)),
            (0, KeyPress(ord("s"))),
            (0, MousePress(x=2, y=3)),
            (1, KeyRelease(Key.LEFT_COMMAND)),
            (1, KeyPress(ord("t"))),
        ],
    )
    assert app.events == [
        ("key", Key.LEFT_COMMAND, Key.COMMAND),
        ("key", ord("s"), Key.COMMAND),
        ("move", Key.COMMAND),
        ("press", MouseButton.LEFT, Key.COMMAND),
        ("key", ord("t"), 0),
    ]


def test_simulated_events_through_render_frames():
    class Spy(Recorder):
        def update(self):
            self.calls.append("update")

    app = Spy()
    render_frames(
        app,
        frames=3,
        size=(50, 50),
        events=[
            (1, "mouse_move", 5, 6),
            (1, "mouse_press"),
            (2, "mouse_move", 7, 8),
            (2, "key_press", ord("x")),
        ],
    )
    assert app.calls == [
        "update",
        ("mouse_moved", 5, 6, 5, 6),
        ("mouse_pressed", 5, 6, MouseButton.LEFT),
        "update",
        ("mouse_dragged", 7, 8, MouseButton.LEFT),
        ("key_pressed", ord("x")),
        "update",
    ]


def test_bad_simulated_event_raises():
    with pytest.raises(ValueError):
        render_frames(kiln.App(), frames=2, size=(8, 8), events=[(5, "mouse_press")])
    with pytest.raises(ValueError):
        render_frames(kiln.App(), frames=2, size=(8, 8), events=[(0, "nope")])
    with pytest.raises(ValueError, match="bad arguments"):
        render_frames(kiln.App(), frames=2, size=(8, 8), events=[(0, "mouse_move", 1)])
    with pytest.raises(ValueError, match="outside 2 frames"):
        render_frames(kiln.App(), frames=2, size=(8, 8), events=[(2, MouseMove(1, 1))])
    with pytest.raises(ValueError, match="both x and y"):
        render_frames(kiln.App(), frames=2, size=(8, 8), events=[(0, MousePress(x=3))])
    with pytest.raises(TypeError):
        MouseMove(1)  # typed events validate arity when constructed


def test_typed_events_match_the_tuple_form():
    def run(events):
        app = Recorder()
        render_frames(app, frames=3, size=(64, 64), events=events)
        return app.calls

    typed = [
        (0, MouseMove(5, 6)),
        (0, MousePress(MouseButton.RIGHT, 7, 8)),
        (1, MouseScroll(0, 2)),
        (1, KeyPress(ord("x"))),
        (1, KeyRelease(ord("x"))),
        (2, MouseRelease(MouseButton.RIGHT)),
        (2, MouseEnter()),
        (2, MouseExit()),
    ]
    tuples = [
        (0, "mouse_move", 5, 6),
        (0, "mouse_move", 7, 8),
        (0, "mouse_press", MouseButton.RIGHT),
        (1, "scroll", 0, 2),
        (1, "key_press", ord("x")),
        (1, "key_release", ord("x")),
        (2, "mouse_release", MouseButton.RIGHT),
        (2, "mouse_enter"),
        (2, "mouse_exit"),
    ]
    assert run(typed) == run(tuples)
    assert ("mouse_pressed", 7, 8, MouseButton.RIGHT) in run(typed)


def test_glfw_to_key_survives_letters_with_multi_character_upper_case(monkeypatch):
    from kiln.events import glfw_to_key

    monkeypatch.setattr(glfw, "get_key_name", lambda key, scancode: "ß")
    assert glfw_to_key(glfw.KEY_MINUS, 0, glfw.MOD_SHIFT) == ord("ß")
    assert glfw_to_key(glfw.KEY_MINUS, 0, glfw.MOD_CAPS_LOCK) == ord("ß")
    assert glfw_to_key(glfw.KEY_MINUS, 0, 0) == ord("ß")
