"""Gui.text: a single-line text field with keyboard focus (item 14)."""

import glfw
import pytest

import kiln
from kiln import _state
from kiln.events import Key
from kiln.gui import theme
from kiln.gui.widgets import TextField
from kiln.testing import KeyPress, KeyRelease, MouseMove, MousePress, MouseRelease, render_frames

pytestmark = pytest.mark.gpu

SIZE = (400, 300)
AWAY = MouseMove(390, 290)
# The default panel at (16, 16), 260 wide: rows x 26..266, 24 high from y 64, 4 apart.
CAPTION_Y, AMOUNT_Y = 76, 104
FIELD_X = 26 + theme.FIELD_X  # "caption" is short: the box starts at the label column
TEXT_X = FIELD_X + theme.FIELD_TEXT_X


class Text(kiln.App):
    def __init__(self, value=""):
        self.start = value

    def setup(self):
        self.log = []
        self.changes = []
        self.gui = kiln.Gui()
        self.caption = self.gui.text("caption", self.start, tip="what to write")
        self.caption.on_change(self.changes.append)
        self.amount = self.gui.slider("amount", 0.5, 0.0, 1.0)
        self.layer = _state.window.gui_layer
        self.field = self.gui._rows[0]

    def key_pressed(self, key):
        self.log.append(("key", key))

    def key_released(self, key):
        self.log.append(("key up", key))

    def mouse_pressed(self, x, y, button):
        self.log.append(("pressed", x, y))


class Count(Text):
    """Counts the frames it runs: Esc quitting cuts them short."""

    def setup(self):
        super().setup()
        self.frames = 0

    def update(self):
        self.frames += 1


def run(app, events, frames=None, **kwargs):
    frames = frames or max(f for f, *_ in events) + 2
    return render_frames(app, frames=frames, size=SIZE, events=events, **kwargs)


def click(frame, x=200, y=CAPTION_Y):
    return [(frame, MousePress(x=x, y=y)), (frame + 1, MouseRelease())]


def keys(frame, *codes):
    """Each key pressed and released on its own frame, from ``frame`` on."""
    events = []
    for i, code in enumerate(codes):
        code = ord(code) if isinstance(code, str) else code
        events += [(frame + 2 * i, KeyPress(code)), (frame + 2 * i + 1, KeyRelease(code))]
    return events


# --- the API --------------------------------------------------------------------------------


def test_the_parameter_is_a_str():
    app = Text("hello")
    run(app, [(0, AWAY)])
    caption = app.caption
    assert caption.value == "hello" and caption.kind == "str" and str(caption) == "hello"
    assert f"{caption:>7}" == "  hello" and caption == "hello"
    assert isinstance(app.field, TextField)
    caption.value = 42  # anything set is kept as text, as a label's
    assert caption.value == "42"


# --- typing ---------------------------------------------------------------------------------


def test_scripted_keys_type_kiln_2_and_never_reach_the_app():
    app = Text()
    run(app, click(0) + keys(2, *"kiln 2"))
    assert app.caption.value == "kiln 2"
    assert app.changes == ["k", "ki", "kil", "kiln", "kiln ", "kiln 2"]  # live, key by key
    assert app.layer.focus is app.field
    assert app.log == []  # no press, and no release either


def test_backspace_delete_and_the_caret_keys_edit_where_the_caret_is():
    app = Text()
    events = click(0) + keys(2, *"kiln 2", Key.BACKSPACE)  # "kiln "
    events += keys(20, Key.LEFT, Key.LEFT, "X")  # "kilXn "
    events += keys(30, Key.RIGHT, "Y")  # "kilXnY "
    events += keys(40, Key.HOME, Key.DELETE, Key.END, "!")  # "ilXnY !"
    run(app, events)
    assert app.changes[6] == "kiln "
    assert app.caption.value == "ilXnY !"


def test_backspace_at_the_start_and_modified_keys_change_nothing():
    app = Text("ab")
    events = click(0, x=FIELD_X + 2) + keys(2, Key.BACKSPACE)  # the caret is at 0
    events += [(6, KeyPress(Key.LEFT_SUPER)), (7, KeyPress(ord("a"))), (8, KeyRelease(ord("a")))]
    events += [(9, KeyRelease(Key.LEFT_SUPER))]  # Command-A: not typed, and not the App's
    run(app, events)
    assert app.caption.value == "ab" and app.field.caret == 0
    assert app.log == []  # while editing, even a modifier is the field's


def test_a_click_puts_the_caret_at_the_nearest_character():
    font = None

    class Measure(Text):
        def setup(self):
            nonlocal font
            super().setup()
            font = self.layer.fonts.value

    app = Measure("kiln")
    run(app, [(0, AWAY)])
    ki = TEXT_X + font.text_width("ki")
    app = Text("kiln")
    run(app, click(0, x=ki + 1) + keys(2, "_"))
    assert app.caption.value == "ki_ln"
    app = Text("kiln")
    run(app, click(0, x=250) + keys(2, "_"))  # past the end
    assert app.caption.value == "kiln_"


def test_long_text_scrolls_to_keep_the_caret_in_view():
    app = Text("the quick brown fox jumps over the lazy dog, twice over")
    # A click at the box's end lands at the last character shown; End goes to the text's end.
    run(app, click(0, x=250) + keys(2, Key.END, "!"), frames=8)
    field, font = app.field, app.layer.fonts.value
    shown, caret_x = field._shown
    room = field._field()[2] - 2 * theme.FIELD_TEXT_X
    assert app.caption.value.endswith(shown) and shown.endswith("over!")
    assert font.text_width(shown) <= room and caret_x <= room
    app = Text(app.caption.value)
    run(app, click(0, x=250) + keys(2, Key.END, Key.ESCAPE), frames=8)
    assert app.caption.value.startswith(app.field._shown[0])  # unfocused: the start again


# --- ending the editing ---------------------------------------------------------------------


@pytest.mark.parametrize("end", [Key.ESCAPE, Key.RETURN])
def test_esc_or_return_end_editing_and_the_window_stays_open(end):
    app = Count()
    run(app, click(0) + keys(2, "a", end, "b"), frames=12)
    assert app.frames == 12  # Esc did not quit
    assert app.layer.focus is None and app.caption.value == "a"
    assert app.log == [("key", ord("b")), ("key up", ord("b"))]  # after: the App's again


def test_tab_leaves_the_field_and_does_not_hide_the_panels():
    app = Text()
    run(app, click(0) + keys(2, "a", Key.TAB))
    assert app.layer.focus is None and app.gui.visible and app.log == []
    run(app := Text(), click(0) + keys(2, Key.TAB, Key.TAB))  # the second Tab is the panels'
    assert not app.gui.visible and app.log == [("key", Key.TAB), ("key up", Key.TAB)]


def test_a_click_elsewhere_ends_editing():
    app = Text()
    run(app, click(0) + click(3, x=60, y=AMOUNT_Y) + keys(5, "a"))  # on the slider
    assert app.layer.focus is None and app.caption.value == "" and app.amount.value != 0.5
    assert app.log == [("key", ord("a")), ("key up", ord("a"))]
    app = Text()
    run(app, click(0) + click(3, x=380, y=280))  # off the panel: the App gets that click
    assert app.layer.focus is None and app.log == [("pressed", 380, 280)]


def test_with_no_field_focused_esc_quits_and_tab_hides_the_panels():
    app = Count()
    run(app, keys(0, Key.TAB, Key.ESCAPE), frames=10)
    assert not app.gui.visible and app.frames == 3


def test_a_key_held_before_the_click_is_released_to_the_app():
    app = Text()
    events = [(0, KeyPress(ord("q")))] + click(1) + [(3, KeyRelease(ord("q")))]
    run(app, events)
    assert app.log == [("key", ord("q")), ("key up", ord("q"))]
    assert app.caption.value == ""


# --- look and feel --------------------------------------------------------------------------


@pytest.fixture
def cursor_calls(monkeypatch):
    """Records glfw.set_cursor as a list of cursor kinds (None is the arrow)."""
    calls = []
    kinds = {glfw.HAND_CURSOR: "hand", glfw.HRESIZE_CURSOR: "resize", glfw.IBEAM_CURSOR: "ibeam"}
    monkeypatch.setattr(glfw, "create_standard_cursor", lambda shape: kinds[shape])
    monkeypatch.setattr(glfw, "destroy_cursor", lambda cursor: None)
    monkeypatch.setattr(glfw, "set_cursor", lambda handle, cursor: calls.append(cursor))
    return calls


def test_an_ibeam_shows_over_the_field(cursor_calls):
    run(Text(), [(0, AWAY), (1, MouseMove(200, CAPTION_Y)), (2, MouseMove(200, AMOUNT_Y))])
    assert cursor_calls == ["ibeam", "resize"]


def caret_lit(frame):
    """Whether the caret of an empty field is drawn: a bright column at the text's start."""
    return frame[CAPTION_Y, round(TEXT_X), :3].min() > 150


def test_the_caret_blinks_on_the_frame_clock_and_shows_after_a_key(pinned_clock):
    # Focused at frame 0: shown for CARET_BLINK (30 frames at 60 fps), then hidden for 30.
    shown = run(Text(), click(0), frames=20, with_gui=True)
    hidden = run(Text(), click(0), frames=45, with_gui=True)
    typed = run(Text(), click(0) + keys(40, Key.BACKSPACE), frames=45, with_gui=True)
    unfocused = run(Text(), click(0) + keys(2, Key.ESCAPE), frames=20, with_gui=True)
    assert caret_lit(shown) and not caret_lit(hidden)
    assert caret_lit(typed)  # a key restarts the blink
    assert not caret_lit(unfocused)


# --- key repeat -----------------------------------------------------------------------------


def held(app_class, key, repeats, at=2, value=""):
    """Runs ``app_class`` with ``key`` pressed at frame ``at``, repeated, then released.

    GLFW's own callback is driven, as a real held key would drive it.
    """

    class Held(app_class):
        def update(self):
            if kiln.get_frame_num() == at:
                window = _state.window
                window._on_key(None, key, 0, glfw.PRESS, 0)
                for _ in range(repeats):
                    window._on_key(None, key, 0, glfw.REPEAT, 0)
                window._on_key(None, key, 0, glfw.RELEASE, 0)

    return Held(value) if app_class is not Plain else Held()


class Plain(kiln.App):
    """A sketch with no Gui."""

    def setup(self):
        self.log = []

    def key_pressed(self, key):
        self.log.append(("key", key))

    def key_released(self, key):
        self.log.append(("key up", key))


def test_a_held_key_repeats_only_into_a_focused_field():
    app = held(Text, glfw.KEY_BACKSPACE, 3, value="kiln 2")
    run(app, click(0, x=250), frames=5)
    assert app.caption.value == "ki"  # the press and three repeats
    assert app.log == []


def test_sketches_never_see_repeats():
    app = held(Plain, glfw.KEY_BACKSPACE, 5)
    render_frames(app, frames=4, size=SIZE)
    assert app.log == [("key", Key.BACKSPACE), ("key up", Key.BACKSPACE)]
    app = held(Text, glfw.KEY_LEFT, 5)  # a Gui, but no field focused
    run(app, [(0, AWAY)], frames=4)
    assert app.log == [("key", Key.LEFT), ("key up", Key.LEFT)]


def test_a_field_being_edited_is_still_two_draws(pinned_clock, monkeypatch):
    from kiln.graphics.renderer import SDF, TEX, Renderer2D

    kinds = []
    original = Renderer2D.end_overlay

    def end_overlay(r):
        kinds.append([seg[0] for seg in r.segments])
        original(r)

    monkeypatch.setattr(Renderer2D, "end_overlay", end_overlay)
    run(Text("kiln"), click(0) + keys(2, "!"), frames=8)  # focused, caret showing
    assert kinds[-1] == [SDF, TEX]
