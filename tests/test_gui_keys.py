"""kiln.Gui keyboard and pads: notes with velocity, gliding, nothing left hanging, typed play."""

import functools

import pytest
from _sketch import run_events
from conftest import raises_bad_type

import kiln
from kiln import _state
from kiln.events import Key, KeyEvent
from kiln.graphics.renderer import SDF, TEX, Renderer2D
from kiln.gui import theme
from kiln.gui.widgets import note_number
from kiln.testing import (
    KeyPress,
    KeyRelease,
    MouseMove,
    MousePress,
    MouseRelease,
)

SIZE = (400, 300)
run = functools.partial(run_events, size=SIZE)
AWAY = MouseMove(390, 290)
# The default panel at (16, 16), 240 wide inside: the first row is at x 26..266, y 64.
# A one-octave C3 strip: 7 white keys of 34.3 pt (C3 at x 26, D3 at 60.3, E3 at 94.6), 64 high;
# black keys hang from its top 62 %: C#3 is centred on x 60.3.
WHITE_Y, BLACK_Y = 120, 70
C3_X, D3_X, E3_X, CSHARP_X = 40, 75, 110, 60
ACCENT = (255, 122, 69)


class Keys(kiln.App):
    octaves = 1

    def setup(self):
        self.log = []
        self.app_log = []
        self.gui = kiln.Gui()
        self.gui.keyboard(
            "keys",
            "C3",
            self.octaves,
            on_note=lambda n, v: self.log.append(("on", n, v)),
            on_release=lambda n: self.log.append(("off", n)),
        )
        self.layer = _state.window.gui_layer

    def mouse_pressed(self, x, y, button):
        self.app_log.append("pressed")

    def key_pressed(self, key):
        self.app_log.append(("key", key))


class Pad(kiln.App):
    def setup(self):
        self.log = []
        self.app_log = []
        self.gui = kiln.Gui()
        self.gui.pads(
            "pads",
            base=36,
            on_note=lambda n, v: self.log.append(("on", n, v)),
            on_release=lambda n: self.log.append(("off", n)),
        )

    def mouse_pressed(self, x, y, button):
        self.app_log.append("pressed")


def press(frame, x, y):
    return [(frame, MouseMove(x, y)), (frame, MousePress(x=x, y=y))]


def notes(log, kind):
    return [entry[1] for entry in log if entry[0] == kind]


def test_note_names_follow_c4_is_60():
    assert note_number("C4") == 60
    assert note_number("A4") == 69
    assert note_number("c-1") == 0
    assert note_number("F#2") == 42
    assert note_number("Bb3") == 58
    assert note_number("Cb4") == 59
    assert note_number(36) == 36
    for bad in ("H3", "C", "C#", "", "C99"):
        with pytest.raises(ValueError):
            note_number(bad)
    with pytest.raises(ValueError):
        note_number(128)
    with pytest.raises(TypeError):
        note_number(60.0)


@pytest.mark.gpu
def test_a_click_on_a_black_key_plays_its_number_with_a_velocity_in_range():
    app = Keys()
    run(app, press(0, CSHARP_X, BLACK_Y) + [(2, MouseRelease())])
    assert [e[:2] for e in app.log] == [("on", 49), ("off", 49)]
    assert 0 < app.log[0][2] <= 1
    assert app.app_log == []  # a press on the strip never reaches the App


@pytest.mark.gpu
def test_a_press_lower_on_the_key_is_louder_and_the_white_key_is_below_the_black_one():
    top, bottom = Keys(), Keys()
    run(top, press(0, C3_X, 66) + [(2, MouseRelease())])
    run(bottom, press(0, C3_X, 126) + [(2, MouseRelease())])
    assert top.log[0][1] == bottom.log[0][1] == 48
    assert 0 < top.log[0][2] < bottom.log[0][2] <= 1
    low = Keys()
    run(low, press(0, CSHARP_X, WHITE_Y) + [(2, MouseRelease())])  # under the black key: D, not C#
    assert low.log[0][1] in (48, 50)


@pytest.mark.gpu
def test_dragging_across_three_keys_plays_and_releases_each_in_order():
    app = Keys()
    events = press(0, C3_X, WHITE_Y) + [
        (1, MouseMove(D3_X, WHITE_Y)),
        (2, MouseMove(E3_X, WHITE_Y)),
        (3, MouseRelease()),
    ]
    run(app, events)
    assert [e[:2] for e in app.log] == [
        ("on", 48),
        ("off", 48),
        ("on", 50),
        ("off", 50),
        ("on", 52),
        ("off", 52),
    ]


@pytest.mark.gpu
def test_moving_within_a_key_does_not_retrigger_it():
    app = Keys()
    events = press(0, C3_X, WHITE_Y) + [(1, MouseMove(C3_X + 5, WHITE_Y)), (2, MouseRelease())]
    run(app, events)
    assert [e[:2] for e in app.log] == [("on", 48), ("off", 48)]


@pytest.mark.gpu
def test_leaving_the_strip_releases_and_a_release_outside_releases_nothing_twice():
    app = Keys()
    events = press(0, C3_X, WHITE_Y) + [
        (1, MouseMove(C3_X, 250)),  # below the strip, still on the button
        (3, MouseRelease()),
    ]
    run(app, events)
    assert [e[:2] for e in app.log] == [("on", 48), ("off", 48)]
    app = Keys()
    run(app, press(0, C3_X, WHITE_Y) + [(1, MouseMove(380, 290)), (2, MouseRelease())])
    assert notes(app.log, "off") == [48]


@pytest.mark.gpu
def test_hiding_the_panel_or_removing_it_mid_press_releases_the_note():
    class Hide(Keys):
        def update(self):
            if kiln.clock.frame == 3:
                self.gui.visible = False

    app = Hide()
    run(app, press(0, C3_X, WHITE_Y) + [(6, MouseRelease())])
    assert [e[:2] for e in app.log] == [("on", 48), ("off", 48)]

    class Remove(Keys):
        def update(self):
            if kiln.clock.frame == 3:
                self.gui.remove()

    app = Remove()
    run(app, press(0, C3_X, WHITE_Y) + [(6, MouseRelease())])
    assert [e[:2] for e in app.log] == [("on", 48), ("off", 48)]


@pytest.mark.gpu
def test_losing_the_window_releases_every_held_note():
    class Lose(Keys):
        def update(self):
            if kiln.clock.frame == 4:
                _state.window._on_focus(None, 0)

    app = Lose()
    events = press(0, C3_X, WHITE_Y) + [(2, KeyPress(ord("d"))), (7, MouseRelease())]
    run(app, events)
    assert sorted(notes(app.log, "off")) == [48, 52]
    assert notes(app.log, "off").count(48) == 1


@pytest.mark.gpu
def test_pads_fire_base_plus_index_row_major_from_the_top_left():
    # 4 x 4 pads of 57 pt with 4 between, from (26, 64).
    def centre(i):
        row, col = divmod(i, 4)
        return 26 + col * 61 + 28, 64 + row * 61 + 28

    app = Pad()
    events = []
    for n, i in enumerate((0, 3, 5, 12, 15)):
        x, y = centre(i)
        events += press(2 * n, x, y) + [(2 * n + 1, MouseRelease())]
    run(app, events)
    assert notes(app.log, "on") == [36, 39, 41, 48, 51]
    assert notes(app.log, "off") == [36, 39, 41, 48, 51]
    assert all(0 < e[2] <= 1 for e in app.log if e[0] == "on")
    assert app.app_log == []


@pytest.mark.gpu
def test_a_pad_stays_held_until_the_button_goes_up_wherever_it_is_and_the_gap_is_dead():
    app = Pad()
    events = press(0, 40, 80) + [(1, MouseMove(380, 290)), (2, MouseRelease())]
    events += press(4, 26 + 58, 80) + [(5, MouseRelease())]  # in the 4 pt gap between pads
    run(app, events)
    assert [e[:2] for e in app.log] == [("on", 36), ("off", 36)]


@pytest.mark.gpu
def test_hiding_the_panel_releases_a_held_pad():
    class Hide(Pad):
        def update(self):
            if kiln.clock.frame == 3:
                self.gui.visible = False

    app = Hide()
    run(app, press(0, 40, 80) + [(6, MouseRelease())])
    assert [e[:2] for e in app.log] == [("on", 36), ("off", 36)]


def key(frame, code, hold=2):
    return [(frame, KeyPress(code)), (frame + hold, KeyRelease(code))]


@pytest.mark.gpu
def test_a_focused_strip_plays_from_the_computer_keyboard_and_esc_ends_it_without_quitting():
    frames = []

    class Typed(Keys):
        def update(self):
            frames.append(kiln.clock.frame)

    app = Typed()
    events = press(0, C3_X, WHITE_Y) + [(1, MouseRelease())]
    events += key(3, ord("a")) + key(7, ord("w")) + key(11, ord("k"))
    events += key(15, Key.ESCAPE)
    events += key(19, ord("a"))  # no longer focused: the App's
    run(app, events, frames=24)
    assert app.layer.focus is None
    assert notes(app.log, "on") == [48, 48, 49, 60]  # the click, then A, W, K
    assert notes(app.log, "off") == [48, 48, 49, 60]
    assert len(frames) == 24  # Esc did not quit
    assert ("key", ord("a")) in app.app_log and app.app_log.count(("key", ord("a"))) == 1


@pytest.mark.gpu
def test_z_and_x_shift_the_octave_and_a_held_key_repeating_plays_once():
    class Repeat(Keys):
        def update(self):
            if kiln.clock.frame in (6, 7):
                self.layer.repeat(KeyEvent(ord("a")))

    app = Repeat()
    events = press(0, C3_X, WHITE_Y) + [(1, MouseRelease())]
    events += key(2, ord("x")) + key(5, ord("a"), hold=5) + key(12, ord("z")) + key(14, ord("z"))
    events += key(17, ord("a"))
    run(app, events, frames=22)
    typed = [n for n in notes(app.log, "on")[1:]]
    assert typed == [60, 36]  # an octave up, then two down: C4 once (no retrigger), then C2
    assert notes(app.log, "off")[1:] == [60, 36]


@pytest.mark.gpu
def test_losing_the_focus_releases_the_typed_notes_and_a_click_elsewhere_ends_it():
    app = Keys()
    events = press(0, C3_X, WHITE_Y) + [(1, MouseRelease())]
    events += [(3, KeyPress(ord("a"))), (5, MouseMove(380, 290)), (5, MousePress(x=380, y=290))]
    events += [(6, MouseRelease()), (8, KeyRelease(ord("a")))]
    run(app, events, frames=10)
    assert app.layer.focus is None
    assert notes(app.log, "on") == [48, 48]
    assert notes(app.log, "off") == [48, 48]


@pytest.mark.gpu
@pytest.mark.parametrize("how", ["hide", "collapse", "remove"])
def test_hiding_collapsing_or_removing_the_panel_releases_a_held_typed_note(how):
    class Away(Keys):
        def update(self):
            if kiln.clock.frame == 6:
                self.at_6 = (list(self.log), self.layer.focus)
                if how == "hide":
                    self.gui.visible = False
                elif how == "collapse":
                    self.gui.collapsed = True
                else:
                    self.gui.remove()

        def draw(self):
            if kiln.clock.frame == 7:
                self.at_7 = (list(self.log), self.layer.focus)

    app = Away()
    events = press(0, C3_X, WHITE_Y) + [(1, MouseRelease()), (3, KeyPress(ord("s")))]
    events += [(10, KeyRelease(ord("s")))]
    run(app, events, frames=12)
    assert [e[:2] for e in app.at_6[0]] == [("on", 48), ("off", 48), ("on", 50)]
    log, focus = app.at_7
    assert [e[:2] for e in log] == [("on", 48), ("off", 48), ("on", 50), ("off", 50)]
    assert focus is None
    assert notes(app.log, "off") == [48, 50]  # the late key-up releases nothing twice


@pytest.mark.gpu
def test_blur_releases_the_typed_notes_even_if_the_release_callback_raises():
    released = []

    def release(note):
        released.append(note)
        if note == 48:
            raise RuntimeError("boom")

    class Raises(Keys):
        def setup(self):
            self.gui = kiln.Gui()
            self.gui.keyboard("keys", "C3", 1, on_release=release)

    app = Raises()
    run(app, [(0, AWAY)], frames=2)
    keyboard = app.gui._rows[0]
    keyboard.mouse = 48
    keyboard.typed = {ord("d"): 50, ord("f"): 52, ord("z"): None}
    with pytest.raises(RuntimeError):
        keyboard.blur()
    assert sorted(released) == [48, 50, 52]  # the pointer's note raised; the typed ones went
    assert keyboard.typed == {} and keyboard.mouse is None


@pytest.mark.gpu
def test_the_keys_hold_no_parameter_and_are_not_saved(tmp_path):
    app = Keys()
    run(app, [(0, AWAY)], frames=2)
    app.gui.save(tmp_path / "p.json")
    assert app.gui._params == {}
    assert tmp_path.joinpath("p.json").read_text().strip() in ("{}", "{\n}")


@pytest.mark.gpu
@pytest.mark.kiln_messages
def test_arguments_are_checked():
    gui = {}

    class Bad(kiln.App):
        def setup(self):
            gui["g"] = kiln.Gui()

    run(Bad(), [(0, AWAY)], frames=2)
    g = gui["g"]
    with pytest.raises(ValueError):
        g.keyboard("k", "C3", 0)
    with pytest.raises(ValueError):
        g.keyboard("k", "G9", 2)
    with pytest.raises(ValueError):
        g.keyboard("k", "nope")
    with raises_bad_type(TypeError, param="on_note"):
        g.keyboard("k", on_note=5)
    with pytest.raises(ValueError):
        g.pads("p", rows=0)
    with pytest.raises(ValueError):
        g.pads("p", base=120)
    with raises_bad_type(TypeError, param="on_release"):
        g.pads("p", on_release="x")


@pytest.mark.gpu
def test_cursor_is_a_hand_and_a_tip_shows():
    class Tipped(Keys):
        def setup(self):
            super().setup()
            self.gui.pads("p", 1, 2, tip="hit me")

    app = Tipped()
    run(app, [(0, AWAY)], frames=2)
    rows = app.gui._rows
    assert [row.cursor for row in rows] == ["hand", "hand"]
    assert rows[1].tip == "hit me"
    assert all(row.saved is False for row in rows)


@pytest.mark.gpu
def test_a_folded_folder_hides_the_strip_and_takes_no_input():
    class Folded(kiln.App):
        def setup(self):
            self.log = []
            self.gui = kiln.Gui()
            with self.gui.folder("Keys", collapsed=True):
                self.gui.keyboard("k", on_note=lambda n, v: self.log.append(n))

    app = Folded()
    run(app, press(0, C3_X, 90) + [(2, MouseRelease())], frames=4)
    assert app.log == []


@pytest.mark.gpu
def test_held_keys_and_pads_are_lit_in_the_accent_colour():
    def pixel(app, events, x, y):
        frame = run(app, events, frames=4, with_gui=True)
        return tuple(int(c) for c in frame[y, x, :3])

    held = [(0, MouseMove(C3_X, WHITE_Y)), (1, MousePress(x=C3_X, y=WHITE_Y))]
    lit = pixel(Keys(), held, C3_X, WHITE_Y)
    assert all(abs(a - b) <= 6 for a, b in zip(lit, ACCENT, strict=True))
    rest = pixel(Keys(), [(0, AWAY)], C3_X, WHITE_Y)
    assert rest[0] > 200 and abs(rest[0] - rest[2]) < 30  # an unlit white key
    black = pixel(Keys(), [(0, AWAY)], CSHARP_X, BLACK_Y)
    assert max(black) < 40
    pad = pixel(Pad(), [(0, MouseMove(40, 80)), (1, MousePress(x=40, y=80))], 40, 80)
    assert pad[0] > 200 and pad[2] < 160  # the accent over the dark panel


@pytest.mark.gpu
def test_a_strip_and_a_pad_grid_stay_within_the_segment_budget(monkeypatch):
    kinds = []
    original = Renderer2D.end_overlay

    def end_overlay(r):
        kinds.append([seg[0] for seg in r.segments])
        original(r)

    class Both(Keys):
        def setup(self):
            super().setup()
            self.gui.pads("pads", 2, 4)

    monkeypatch.setattr(Renderer2D, "end_overlay", end_overlay)
    run(Both(), press(0, C3_X, WHITE_Y) + [(2, MouseRelease())], frames=4)
    assert kinds[-1] == [SDF, TEX]
    assert len(kinds[-1]) <= theme.SEGMENT_BUDGET
