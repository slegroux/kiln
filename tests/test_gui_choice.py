"""Gui.choice: a segmented control for a few short options, a dropdown otherwise (item 10)."""

import numpy as np
import pytest
from conftest import raises_bad_type

import kiln
from kiln import _state
from kiln.events import Key
from kiln.graphics.renderer import SDF, TEX, Renderer2D
from kiln.gui import theme
from kiln.gui.parameter import Parameter
from kiln.gui.widgets import Dropdown, OptionList, Segmented
from kiln.testing import KeyPress, KeyRelease, MouseMove, MousePress, MouseRelease, render_frames

pytestmark = pytest.mark.gpu

SIZE = (400, 300)
AWAY = MouseMove(390, 290)
# The default panel at (16, 16), 260 wide: rows x 26..266, 24 high from y 64, 4 apart.
SHAPE_Y, PALETTE_Y, AMOUNT_Y = 76, 104, 132
FIELD_X = 26 + theme.FIELD_X  # both names are short: the boxes start at the label column
SEGMENT_W = (266 - FIELD_X) / 3
# The palette's list opens under its box: options from y 124, 24 apart.
LIST_Y = PALETTE_Y + 12 + theme.LIST_GAP + theme.LIST_PAD
SHAPES = ("dots", "dashes", "rings")
PALETTES = ("Ember", "Ocean", "Moss", "Mono", "Sunset")


def segment_x(i):
    return FIELD_X + (i + 0.5) * SEGMENT_W


def option_y(i):
    return LIST_Y + (i + 0.5) * theme.LIST_ITEM


class Choices(kiln.App):
    def setup(self):
        self.log = []
        self.gui = kiln.Gui()
        self.shape = self.gui.choice("shape", SHAPES, "dashes")
        self.palette = self.gui.choice("palette", PALETTES, tip="the colours")
        self.amount = self.gui.slider("amount", 0.5, 0.0, 1.0)
        self.layer = _state.window.gui_layer

    def mouse_pressed(self, x, y, button):
        self.log.append(("pressed", x, y))

    def mouse_released(self, x, y, button):
        self.log.append(("released", x, y))

    def key_pressed(self, key):
        self.log.append(("key", key))


class WithB(Choices):
    """A second panel, B, on top, where the palette's list opens."""

    def setup(self):
        super().setup()
        self.b = kiln.Gui("B", x=140, y=140)
        self.b_amount = self.b.slider("b", 0.5, 0.0, 1.0)


def run(app, events, frames=None, **kwargs):
    frames = frames or max(f for f, *_ in events) + 2
    return render_frames(app, frames=frames, size=SIZE, events=events, **kwargs)


def click(frame, x, y):
    return [(frame, MousePress(x=x, y=y)), (frame + 1, MouseRelease())]


# --- the API --------------------------------------------------------------------------------


def test_the_value_is_the_chosen_option():
    app = Choices()
    run(app, [(0, AWAY)])
    shape, palette = app.shape, app.palette
    assert shape.value == "dashes" and shape == "dashes" and str(shape) == "dashes"
    assert f"{shape:>7}" == " dashes" and shape.kind == "choice" and shape.path == "shape"
    assert palette.value == "Ember" and palette.default == "Ember"  # None: the first
    shape.value = "rings"
    assert shape.value == "rings"
    with pytest.raises(ValueError, match="must be one of 'dots', 'dashes', 'rings', got 'cubes'"):
        shape.value = "cubes"
    with pytest.raises(TypeError, match="not a number"):
        shape + 1
    shape.reset()
    assert shape.value == "dashes"


def test_bad_options_or_value_raise():
    seen = []

    class Bad(kiln.App):
        def setup(self):
            gui = kiln.Gui()
            for options, value, error in [
                ((), None, ValueError),
                (("a", "a"), None, ValueError),
                (("a", "b"), "c", ValueError),
            ]:
                with pytest.raises(error) as info:
                    gui.choice("c", options, value)
                seen.append(str(info.value))
            with raises_bad_type(TypeError, match="must be str", param="options"):
                gui.choice("c", ("a", 2))
            gui.choice("c", ["a", "b"])
            with pytest.raises(ValueError, match="already has a control"):
                gui.choice("c", ["x"])

    render_frames(Bad(), frames=1, size=SIZE)
    assert "at least one" in seen[0] and "distinct" in seen[1]
    assert "must be one of 'a', 'b', got 'c'" in seen[2]


def test_presets_go_through_the_choice_kind():
    app = Choices()
    run(app, [(0, AWAY)])
    assert app.shape._to_json() == "dashes"
    app.shape._from_json("dots")
    assert app.shape.value == "dots"
    with pytest.raises(ValueError):
        app.shape._from_json("cubes")
    other = Parameter("other", "rings", kind=app.shape._kind)  # a kind is a value's checker
    assert other.value == "rings" and app.shape.value == "dots"


def test_the_widget_picks_its_form():
    """Up to four options that fit their segment: segmented. More, or longer: a dropdown."""
    forms = {}

    class Forms(kiln.App):
        def setup(self):
            gui = kiln.Gui(width=260)
            cases = {
                "three": ("dots", "dashes", "rings"),
                "four": ("low", "mid", "high", "max"),
                "five": ("a", "b", "c", "d", "e"),
                "long": ("a long option", "another long one"),
                "one": ("only",),
            }
            for name, options in cases.items():
                gui.choice(name, options)
            forms.update({row.param.name: type(row) for row in gui._rows})
            wide = kiln.Gui("wide", width=600)
            wide.choice("long", cases["long"])
            forms["long, wide panel"] = type(wide._rows[0])

    render_frames(Forms(), frames=1, size=(800, 400))
    assert forms == {
        "three": Segmented,
        "four": Segmented,
        "five": Dropdown,
        "long": Dropdown,
        "one": Segmented,
        "long, wide panel": Segmented,
    }


# --- segmented ------------------------------------------------------------------------------


def test_clicking_a_segment_selects_it_and_never_reaches_the_app():
    events = click(0, segment_x(2), SHAPE_Y) + click(3, segment_x(0), SHAPE_Y)
    events += click(6, 40, SHAPE_Y)  # on the name: nothing
    values = []

    class Watch(Choices):
        def update(self):
            values.append(self.shape.value)

    app = Watch()
    run(app, events, frames=10)
    assert values[2] == "rings" and values[5] == "dots" and values[-1] == "dots"
    assert app.log == []


def test_the_highlight_slides_on_the_frame_clock(pinned_clock):
    places = []

    class Watch(Choices):
        def update(self):
            places.append(self.gui._rows[0]._place())

    app = Watch()
    run(app, click(2, segment_x(2), SHAPE_Y), frames=20)
    # Frames 0-2 sit at "dashes" (1); the click lands at the start of frame 2 and it is drawn
    # moving from frame 2 on: 0.15 s at 60 fps is 9 frames.
    assert places[:3] == [1.0, 1.0, 1.0]
    moving = places[3:12]
    assert all(1.0 < p < 2.0 for p in moving[:-1])
    assert moving == sorted(moving)
    assert places[-1] == 2.0


def test_the_highlight_is_drawn_under_the_chosen_segment(pinned_clock):
    frame = run(Choices(), click(0, segment_x(2), SHAPE_Y) + [(2, AWAY)], frames=20, with_gui=True)
    accent = np.array(theme.ACCENT) * theme.SEGMENT_FILL / 255  # over the dark panel
    # Sample a column clear of the text, near the segment's left edge.
    x = round(FIELD_X + 2 * SEGMENT_W + 6)
    assert np.abs(frame[SHAPE_Y, x, :3].astype(int) - accent).max() <= 8
    x = round(FIELD_X + SEGMENT_W + 6)  # "dashes", chosen before: no longer lit
    assert np.abs(frame[SHAPE_Y, x, :3].astype(int) - accent).max() > 60


def test_a_choice_changed_while_folded_shows_at_once(pinned_clock):
    places = []

    class Folded(kiln.App):
        def setup(self):
            self.gui = kiln.Gui()
            with self.gui.folder("f", collapsed=True):
                self.shape = self.gui.choice("shape", SHAPES)
            self.row = self.gui._rows[1]

        def update(self):
            n = kiln.clock.frame
            if n == 2:
                self.row.folder.collapsed = False
            if n == 6:
                self.row.folder.collapsed = True
            if n == 8:
                self.shape.value = "rings"
            if n == 10:
                self.row.folder.collapsed = False
            places.append(self.row._place())

    render_frames(Folded(), frames=13, size=SIZE)
    assert places[11] == 2.0  # drawn on frame 10 for the first time since 5: no slide


# --- dropdown -------------------------------------------------------------------------------


def test_the_dropdown_opens_and_a_click_on_an_option_selects_it_and_closes():
    seen = []

    class Watch(Choices):
        def update(self):
            seen.append((type(self.layer.popup).__name__, self.palette.value))

    app = Watch()
    events = click(0, 200, PALETTE_Y) + click(3, 200, option_y(3))
    run(app, events, frames=7)
    assert seen[1] == ("OptionList", "Ember")  # open
    assert seen[4] == ("NoneType", "Mono")  # chosen and closed on the release
    assert app.layer.popup is None and app.log == []


def test_a_click_on_the_name_does_not_open_it():
    app = Choices()
    run(app, click(0, 40, PALETTE_Y))
    assert app.layer.popup is None


def test_an_outside_click_closes_it_without_reaching_the_app_or_a_panel():
    app = Choices()
    events = click(0, 200, PALETTE_Y) + click(3, 380, 280)  # off every panel
    events += click(6, 200, PALETTE_Y) + click(9, 60, AMOUNT_Y)  # on the slider beneath
    run(app, events)
    assert app.layer.popup is None and app.palette.value == "Ember"
    assert app.amount.value == 0.5 and app.log == []


def test_esc_closes_it_and_the_window_stays_open():
    frames = []

    class Count(Choices):
        def update(self):
            frames.append(kiln.clock.frame)

    app = Count()
    run(
        app,
        click(0, 200, PALETTE_Y) + [(3, KeyPress(Key.ESCAPE)), (4, KeyRelease(Key.ESCAPE))],
        frames=8,
    )
    assert app.layer.popup is None and app.palette.value == "Ember"
    assert len(frames) == 8 and app.log == []


def test_the_list_draws_above_another_panel():
    app = WithB()
    frame = run(app, click(0, 200, PALETTE_Y) + [(2, AWAY)], frames=4, with_gui=True)
    assert isinstance(app.layer.popup, OptionList)
    # B's slider row is at y 188..212; the list covers x 100..266 there ("Mono" is at 112..150).
    assert tuple(frame[200, 200, :3]) == theme.LIST_FILL[:3]
    assert tuple(frame[200, 320, :3]) != theme.LIST_FILL[:3]  # B, right of the list


def test_the_option_under_the_pointer_is_highlighted():
    frame = run(
        Choices(),
        click(0, 200, PALETTE_Y) + [(2, MouseMove(200, option_y(2)))],
        frames=6,
        with_gui=True,
    )
    accent = np.array(theme.ACCENT)
    lit = frame[round(option_y(2)), 240, :3].astype(int)
    # The accent at LIST_HOVER alpha over the list's fill.
    a = theme.LIST_HOVER / 255
    expected = accent * a + np.array(theme.LIST_FILL[:3]) * (1 - a)
    assert np.abs(lit - expected).max() <= 3
    assert tuple(frame[round(option_y(3)), 240, :3]) == theme.LIST_FILL[:3]


def test_the_tooltip_is_hidden_while_the_list_is_open(pinned_clock):
    tips = []

    class Watch(Choices):
        def update(self):
            tips.append(self.layer.tip_shown)

    app = Watch()
    # Rest on the palette's box for 1 s: its tip shows. Click: the list opens; rest 1 s more.
    events = [(0, MouseMove(200, PALETTE_Y))] + click(62, 200, PALETTE_Y)
    events += [(64, MouseMove(200, PALETTE_Y))]
    run(app, events, frames=130)
    assert tips[61] == "the colours"
    assert app.layer.popup is not None
    assert set(tips[64:]) == {None}


def test_the_list_flips_above_its_box_without_room_below():
    class Low(kiln.App):
        def setup(self):
            self.gui = kiln.Gui(y=140)
            self.palette = self.gui.choice("palette", PALETTES)
            self.layer = _state.window.gui_layer

    app = Low()
    # The box is at y 188..212; five options need 128 pt, more than the 88 below it.
    run(app, click(0, 200, 200), frames=4)
    lx, ly, lw, lh = app.layer.popup.rect()
    assert ly + lh == 188 - theme.LIST_GAP


def test_an_open_list_adds_at_most_two_segments(monkeypatch):
    kinds = []
    original = Renderer2D.end_overlay

    def end_overlay(r):
        kinds.append([seg[0] for seg in r.segments])
        original(r)

    monkeypatch.setattr(Renderer2D, "end_overlay", end_overlay)
    run(Choices(), click(3, 200, PALETTE_Y) + [(5, MouseMove(200, option_y(1)))], frames=8)
    assert kinds[1] == [SDF, TEX]  # closed
    assert kinds[-1] == [SDF, TEX, SDF, TEX]  # open: the list's shapes, then its text
    assert len(kinds[-1]) - len(kinds[1]) <= theme.POPUP_SEGMENTS


def test_keys_go_to_the_open_list_not_the_sketch_and_releases_match():
    app = Choices()
    events = click(0, 200, PALETTE_Y)  # opens the list
    events += [(3, KeyPress(ord("z"))), (4, KeyRelease(ord("z")))]  # taken
    events += [(5, KeyPress(ord("q")))]  # held across the close...
    events += click(6, 390, 290) + [(8, KeyRelease(ord("q")))]  # ...its release is taken too
    events += [(9, KeyPress(ord("w"))), (10, KeyRelease(ord("w")))]  # the list is closed: App's
    run(app, events, frames=12)
    assert app.layer.popup is None
    keys = [entry for entry in app.log if entry[0] == "key"]
    assert keys == [("key", ord("w"))]  # only the key pressed after the list closed


def test_a_bare_string_of_options_is_a_type_error():
    class Bare(kiln.App):
        def setup(self):
            self.gui = kiln.Gui()
            self.gui.choice("shape", "abc")

    with pytest.raises(TypeError, match="sequence of str"):
        run(Bare(), [(0, AWAY)], frames=2)
