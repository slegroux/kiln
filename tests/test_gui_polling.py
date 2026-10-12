"""Polling agrees with the panel (kiln-gui final review): input the panel took is not polled.

Also from the same review: collapsing a panel from code ends its focus and popup, Esc with a
picker open never quits, and a preset flag must be a real bool.
"""

import json

import pytest

import kiln
from kiln import _state
from kiln.events import Key
from kiln.testing import KeyPress, KeyRelease, MouseMove, MousePress, MouseRelease, render_frames

pytestmark = pytest.mark.gpu

SIZE = (400, 300)
ROW_Y = 76  # the first row of the default panel at (16, 16)


class Poll(kiln.App):
    """A slider row, then a text row; records what polling says each frame."""

    def setup(self):
        self.gui = kiln.Gui()
        self.amount = self.gui.slider("amount", 0.5, 0.0, 1.0)
        self.caption = self.gui.text("caption", "")
        self.layer = _state.window.gui_layer
        self.mouse, self.key_c, self.any_key = {}, {}, {}

    def update(self):
        frame = kiln.get_frame_num()
        self.mouse[frame] = kiln.get_mouse_pressed()
        self.key_c[frame] = kiln.get_key_pressed(ord("c"))
        self.any_key[frame] = kiln.get_key_pressed()


class NoGui(kiln.App):
    def setup(self):
        self.mouse, self.key_c, self.any_key = {}, {}, {}

    update = Poll.update


def run(app, events, frames):
    return render_frames(app, frames=frames, size=SIZE, events=events)


def test_dragging_a_slider_is_not_a_polled_mouse_press():
    app = Poll()
    events = [(1, MousePress(x=100, y=ROW_Y)), (2, MouseMove(150, ROW_Y)), (4, MouseRelease())]
    run(app, events, 7)
    assert app.amount.value != 0.5  # the slider took the drag
    assert [app.mouse[f] for f in range(1, 7)] == [False] * 6


def test_a_click_outside_the_panels_is_a_polled_mouse_press():
    app = Poll()
    run(app, [(1, MousePress(x=380, y=280)), (3, MouseRelease())], 6)
    assert app.mouse[1] and app.mouse[2] and not app.mouse[4]


def test_typing_in_a_field_is_not_a_polled_key():
    app = Poll()
    events = [(1, MousePress(x=200, y=104)), (2, MouseRelease())]  # the text row
    events += [(4, KeyPress(ord("c")))]  # held, not released
    run(app, events, 8)
    assert app.caption.value == "c"
    assert not any(app.key_c[f] for f in range(4, 8))
    assert not any(app.any_key[f] for f in range(4, 8))


def test_a_key_the_panel_did_not_take_is_still_polled():
    app = Poll()
    run(app, [(2, KeyPress(ord("c"))), (5, KeyRelease(ord("c")))], 8)
    assert app.key_c[3] and app.any_key[3] and not app.key_c[6]


def test_the_key_polls_again_after_the_field_took_its_release():
    app = Poll()
    events = [(1, MousePress(x=200, y=104)), (2, MouseRelease())]
    events += [(4, KeyPress(ord("c"))), (5, KeyRelease(ord("c")))]
    events += [(7, KeyPress(ord("c")))]  # the field still has the focus: taken again
    run(app, events, 9)
    assert not app.key_c[8] and app.caption.value == "cc"


def test_a_sketch_with_no_gui_polls_as_before():
    app = NoGui()
    events = [(1, MousePress(x=100, y=ROW_Y)), (2, KeyPress(ord("c"))), (4, MouseRelease())]
    run(app, events, 6)
    assert app.mouse[1] and app.mouse[3] and not app.mouse[5]
    assert app.key_c[3] and app.any_key[3]


# --- collapsing from code ---------------------------------------------------------------------


class Collapse(Poll):
    def setup(self):
        super().setup()
        self.log = []
        self.choice = self.gui.choice("palette", ("a", "b", "c", "d", "e"))

    def update(self):
        super().update()
        if kiln.get_frame_num() == 5:
            self.gui.collapsed = True

    def key_pressed(self, key):
        self.log.append(key)


def test_collapsing_from_code_blurs_the_field_and_typing_goes_to_the_app():
    app = Collapse()
    events = [(1, MousePress(x=200, y=104)), (2, MouseRelease())]
    events += [(7, KeyPress(ord("x"))), (8, KeyRelease(ord("x")))]
    run(app, events, 10)
    assert app.layer.focus is None and app.caption.value == ""
    assert app.log == [ord("x")] and app.gui.collapsed


def test_collapsing_from_code_closes_the_panels_popup():
    app = Collapse()
    run(app, [(1, MousePress(x=200, y=132)), (2, MouseRelease())], 4)  # the dropdown row
    assert app.layer.popup is not None
    app.gui.collapsed = True
    assert app.layer.popup is None
    app.gui.collapsed = False
    assert not app.gui.collapsed


# --- Esc with a picker open -----------------------------------------------------------------


class Picker(kiln.App):
    def __init__(self, quits):
        self.quits = quits

    def setup(self):
        kiln.set_escape_quits_app(self.quits)
        self.gui = kiln.Gui()
        self.color = self.gui.color("fill", kiln.Color(255, 122, 69))
        self.frames, self.keys = 0, []

    def update(self):
        self.frames += 1

    def key_pressed(self, key):
        self.keys.append(key)


@pytest.mark.parametrize("quits", [False, True])
def test_esc_closes_a_picker_and_never_quits(quits):
    app = Picker(quits)
    events = [(0, MousePress(x=100, y=ROW_Y)), (1, MouseRelease())]
    events += [(3, KeyPress(Key.ESCAPE)), (4, KeyRelease(Key.ESCAPE))]
    run(app, events, 10)
    assert not app.gui._rows[0].open
    assert app.frames == 10 and app.keys == []  # consumed: not a quit, not the sketch's


def test_esc_with_escape_quits_off_and_no_picker_reaches_the_sketch():
    app = Picker(False)
    run(app, [(2, KeyPress(Key.ESCAPE)), (3, KeyRelease(Key.ESCAPE))], 8)
    assert app.frames == 8 and app.keys == [Key.ESCAPE]


# --- a preset flag ----------------------------------------------------------------------------


class Flag(kiln.App):
    def setup(self):
        self.gui = kiln.Gui()
        self.halo = self.gui.toggle("halo", True)
        self.glow = self.gui.toggle("glow", False)


@pytest.mark.parametrize("bad", ["false", "no", 2, None, [True]])
def test_a_preset_flag_that_is_not_a_bool_warns_and_is_skipped(tmp_path, bad):
    app = Flag()
    run(app, [(0, MouseMove(390, 290))], 2)
    path = tmp_path / "preset.json"
    path.write_text(json.dumps({"halo": bad, "glow": True}))
    with pytest.warns(UserWarning, match="halo"):
        app.gui.load(path)
    assert app.halo.value is True and app.glow.value is True


@pytest.mark.parametrize("good", [False, 0, 1])
def test_a_preset_flag_may_be_a_bool_or_0_or_1(tmp_path, good):
    app = Flag()
    run(app, [(0, MouseMove(390, 290))], 2)
    path = tmp_path / "preset.json"
    path.write_text(json.dumps({"halo": good}))
    app.gui.load(path)
    assert app.halo.value is bool(good)
