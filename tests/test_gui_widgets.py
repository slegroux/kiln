"""kiln.Gui widgets: int slider, toggle, button, label, folders, panels, cursors, tooltips.

Time-dependent tests take the ``pinned_clock`` fixture (every frame lasts 1/60 s), so the
toggle's knob, the pressed fade and the tooltip delay don't depend on the machine's load.
Cursor tests replace GLFW's cursor calls with a recorder: a real cursor can't be read back.
"""

import re
from types import SimpleNamespace

import glfw
import numpy as np
import pytest

import kiln
from kiln import _state
from kiln.gui import theme, widgets
from kiln.testing import MouseExit, MouseMove, MousePress, MouseRelease, render_frames

pytestmark = pytest.mark.gpu

SIZE = (400, 300)
BG = (20, 24, 32)
AWAY = MouseMove(390, 290)
X = 100  # a pointer x inside every row (rows span x 26..266)

# The default panel at (16, 16), 260 wide: rows start at y 64, 4 apart.
SLIDER_Y, TOGGLE_Y, BUTTON_Y, LABEL_Y, FOLDER_Y, INNER_Y = 76, 104, 133, 161, 188, 216


class Widgets(kiln.App):
    """An int slider, a toggle, a button, a label and a folder holding a slider."""

    folder_collapsed = False

    def setup(self):
        self.clicks = 0
        self.log = []
        self.gui = kiln.Gui()
        self.count = self.gui.slider("count", 5, 0, 10, tip="whole numbers")
        self.on = self.gui.toggle("on", tip="a switch")
        self.gui.button("go", self.click, tip="a button")
        self.fps = self.gui.label("fps", "60", tip="a readout")
        with self.gui.folder("Flow", collapsed=self.folder_collapsed, tip="a group"):
            self.inner = self.gui.slider("inner", 0.5, 0.0, 1.0)
        self.layer = _state.window.gui_layer

    def click(self):
        self.clicks += 1

    def draw(self):
        kiln.background(*BG)

    def mouse_pressed(self, x, y, button):
        self.log.append(("pressed", x, y))


def run(app, events, frames=None, **kwargs):
    frames = frames or max(f for f, *_ in events) + 2
    return render_frames(app, frames=frames, size=SIZE, events=events, **kwargs)


def click(frame, y, x=X):
    return [(frame, MousePress(x=x, y=y)), (frame + 1, MouseRelease())]


# --- int slider ------------------------------------------------------------------------------


def test_an_int_slider_only_yields_ints():
    seen = []

    class Ints(Widgets):
        def setup(self):
            super().setup()
            self.count.on_change(seen.append)

    events = [(0, MousePress(x=30, y=SLIDER_Y))]
    events += [(1 + i, MouseMove(30 + i * 14, SLIDER_Y)) for i in range(20)]
    events += [(21, MouseRelease())]
    app = Ints()
    run(app, events)
    assert seen and all(type(v) is int for v in seen)
    assert type(app.count.value) is int and app.count.value == 10
    assert app.count.min == 0 and app.count.max == 10


def test_an_int_slider_rounds_what_the_sketch_sets_and_resets():
    app = Widgets()
    run(app, [(0, AWAY)], frames=2)
    app.count.value = 7.6
    assert app.count.value == 8 and type(app.count.value) is int
    app.count.reset()
    assert app.count.value == 5 and list(range(app.count)) == [0, 1, 2, 3, 4]


# --- toggle ----------------------------------------------------------------------------------


def test_a_toggle_flips_once_per_click_and_is_a_bool(pinned_clock):
    app = Widgets()
    heard = []
    setup = app.setup

    def setup_and_listen():
        setup()
        app.on.on_change(heard.append)

    app.setup = setup_and_listen
    events = click(0, TOGGLE_Y) + click(3, TOGGLE_Y) + click(6, TOGGLE_Y)
    run(app, events)
    assert heard == [True, False, True]
    assert app.on.value is True and bool(app.on)
    assert app.log == []  # the clicks were the panel's


def test_a_toggles_knob_eases_over_several_frames(pinned_clock):
    knobs = []

    class Watch(Widgets):
        def update(self):
            knobs.append(self.gui._rows[1].knob)

    run(Watch(), [(2, MousePress(x=X, y=TOGGLE_Y)), (3, MouseRelease())], frames=24)
    assert knobs[:3] == [0.0, 0.0, 0.0]  # frame 2's click shows from frame 3
    rise = [k for k in knobs if 0.0 < k < 1.0]
    assert len(rise) >= 5  # about 0.12 s of 1/60 s frames
    assert knobs == sorted(knobs) and knobs[-1] == 1.0


def test_the_toggle_pill_fills_with_the_accent_when_on(pinned_clock):
    # The pill is 30 x 16, 6 pt from the row's right edge (266), centred on the row;
    # sample the end the knob has left: the left when on, the right when off.
    spots = {
        True: (TOGGLE_Y, 266 - theme.PILL_INSET - 28),
        False: (TOGGLE_Y, 266 - theme.PILL_INSET - 3),
    }
    shots = {}
    for state in (False, True):

        class Start(Widgets):
            start = state

            def setup(self):
                super().setup()
                self.on.value = self.start

        frames = []
        run(Start(), [(0, AWAY)], frames=30, on_frame=frames.append, with_gui=True)
        shots[state] = frames[-1][spots[state]][:3].astype(int)
    assert shots[True][0] > 200 and shots[True][2] < 120  # ember orange
    assert shots[False][0] < 120  # grey


# --- button ----------------------------------------------------------------------------------


def test_a_button_fires_once_on_release_inside():
    app = Widgets()
    events = [(0, MousePress(x=X, y=BUTTON_Y)), (1, MouseMove(X + 5, BUTTON_Y))]
    events += [(2, MouseRelease())]
    run(app, events)
    assert app.clicks == 1


def test_each_click_fires_the_callback_exactly_once():
    app = Widgets()
    run(app, click(0, BUTTON_Y) + click(3, BUTTON_Y) + click(6, BUTTON_Y))
    assert app.clicks == 3
    assert app.log == []


def test_a_button_does_not_fire_on_release_outside_or_on_press():
    app = Widgets()
    events = [(0, MousePress(x=X, y=BUTTON_Y)), (1, MouseMove(X, 250))]
    events += [(2, MouseRelease(x=X, y=250))]
    run(app, events)
    assert app.clicks == 0
    app = Widgets()
    run(app, [(0, MousePress(x=X, y=BUTTON_Y))], frames=4)
    assert app.clicks == 0  # a press alone is not a click


def test_a_button_is_the_accent_colour_while_pressed(pinned_clock):
    frames = []
    app = Widgets()
    spot = (BUTTON_Y, 36)  # left of the centred name
    run(
        app,
        [(0, AWAY), (4, MousePress(x=X, y=BUTTON_Y))],
        frames=14,
        on_frame=frames.append,
        with_gui=True,
    )
    rest, held = frames[2][spot][:3], frames[-1][spot][:3]
    assert held[0] > 200 and held[2] < 120
    assert rest[0] < 120  # grey at rest


# --- label -----------------------------------------------------------------------------------


def label_right_edge(frame):
    row = frame[LABEL_Y - 6 : LABEL_Y + 6, 26:267, :3]
    ink = np.where((row.min(axis=2) > 90).any(axis=0))[0]
    return 26 + ink.max() + 1


def test_a_label_is_a_text_parameter_and_keeps_right_aligned_as_it_changes():
    class Counting(Widgets):
        def update(self):
            n = kiln.clock.frame
            self.fps.value = {2: 123456.5, 4: "7"}.get(n, self.fps.value)

    app = Counting()
    shown = []
    run(app, [(0, AWAY)], frames=7, on_frame=shown.append, with_gui=True)
    right = 266 - theme.TEXT_INSET
    for i in (1, 3, 6):  # "60", "123456.5", "7"
        assert abs(label_right_edge(shown[i]) - right) <= 1
    assert app.fps.value == "7"
    assert app.fps == "7" and str(app.fps.value) == "7"


def test_a_label_takes_no_input_and_a_click_on_it_is_the_panels():
    app = Widgets()
    run(app, click(0, LABEL_Y))
    assert app.log == [] and app.fps.value == "60"


# --- folders ---------------------------------------------------------------------------------


def test_collapsing_a_folder_shrinks_the_panel_by_its_rows():
    heights = []

    class Watch(Widgets):
        def update(self):
            heights.append(self.gui.height)

    run(Watch(), click(1, FOLDER_Y), frames=5)
    inner = theme.ROW + theme.GAP  # the slider row and the gap before it
    assert heights[-1] == heights[0] - inner


def test_a_collapsed_folder_starts_folded_and_unfolds_on_a_click():
    class Folded(Widgets):
        folder_collapsed = True

    heights = []

    class Watch(Folded):
        def update(self):
            heights.append(self.gui.height)

    app = Watch()
    run(app, click(1, FOLDER_Y), frames=4)
    assert heights[-1] == heights[0] + theme.ROW + theme.GAP
    assert not app.gui._rows[-2].collapsed


def test_widgets_in_a_collapsed_folder_take_no_input():
    class Folded(Widgets):
        folder_collapsed = True

    app = Folded()
    # The slider that would sit under the pointer is hidden: the click is the panel's
    # empty space or the folder, never the hidden slider.
    run(app, [(0, MousePress(x=200, y=INNER_Y)), (1, MouseRelease())])
    assert app.inner.value == 0.5
    assert app.gui._rows[-1].hidden
    assert app.gui._row_at(200, INNER_Y) is None
    # Unfold it, and the slider takes the click.
    app = Folded()
    run(app, click(0, FOLDER_Y) + [(2, MousePress(x=200, y=INNER_Y)), (3, MouseRelease())])
    assert app.inner.value == pytest.approx((200 - 26) / 240)


def test_nested_folders_hide_with_their_outer_folder():
    class Nested(kiln.App):
        def setup(self):
            self.gui = kiln.Gui()
            with self.gui.folder("outer"):
                with self.gui.folder("inner"):
                    self.deep = self.gui.slider("deep", 0.5, 0.0, 1.0)
                self.shallow = self.gui.slider("shallow", 0.5, 0.0, 1.0)
            self.loose = self.gui.slider("loose", 0.5, 0.0, 1.0)

    app = Nested()
    run(app, [(0, AWAY)], frames=2)
    gui = app.gui
    outer, inner, deep, shallow, loose = gui._rows
    full = gui.height
    inner.collapsed = True
    assert deep.hidden and not shallow.hidden and gui.height == full - (theme.ROW + theme.GAP)
    inner.collapsed, outer.collapsed = False, True
    assert deep.hidden and shallow.hidden and inner.hidden and not outer.hidden
    assert not loose.hidden
    assert gui.height == theme.HEADER + 2 * theme.PAD + 2 * theme.ROW + theme.GAP


def test_a_folder_pops_even_if_the_block_raises():
    class Raises(kiln.App):
        def setup(self):
            self.gui = kiln.Gui()
            with pytest.raises(RuntimeError):
                with self.gui.folder("f"):
                    raise RuntimeError
            self.loose = self.gui.slider("loose", 0.5, 0.0, 1.0)

    app = Raises()
    run(app, [(0, AWAY)], frames=2)
    assert app.loose is not None and app.gui._rows[-1].folder is None


# --- panels ----------------------------------------------------------------------------------


class TwoWidgetPanels(Widgets):
    """Panel B sits on top of panel A, over A's toggle."""

    def setup(self):
        super().setup()
        self.b = kiln.Gui("B", x=60, y=90)
        self.b_on = self.b.toggle("b on")
        self.b_folder_slider = None


def test_two_panels_route_input_to_the_top_one():
    app = TwoWidgetPanels()
    # B's header is y 90..128 and its first row is y 138..162, over A's toggle (92..116)
    # and button (120..146): the press goes to B's toggle, never to A's button.
    events = click(0, 150, x=100)
    run(app, events)
    assert app.b_on.value is True
    assert app.clicks == 0 and app.on.value is False
    # A press on A where B isn't: it works and raises A.
    app = TwoWidgetPanels()
    run(app, click(0, TOGGLE_Y, x=30))
    assert app.on.value is True
    assert app.layer.panels[-1] is app.gui


def test_folders_and_hover_work_in_every_panel(pinned_clock):
    class Both(TwoWidgetPanels):
        def setup(self):
            super().setup()
            self.b.slider("one", 0.5, 0.0, 1.0)
            with self.b.folder("grp"):
                self.b.slider("in", 0.5, 0.0, 1.0)

    # B at (60, 90): rows from y 138: toggle, slider, folder caption (194..218), slider.
    app = Both()
    run(app, [(0, MouseMove(100, 150))], frames=6)  # B's toggle row, over A
    assert app.b._rows[0].hover == 1.0 and app.gui._rows[1].hover == 0.0
    app = Both()
    before = []
    heights = []

    class Watch(Both):
        def update(self):
            heights.append(self.b.height)

    app = Watch()
    run(app, click(1, 206), frames=4)  # B's folder caption
    assert app.b._rows[2].collapsed and not app.gui._rows[-2].collapsed
    assert heights[-1] == heights[0] - (theme.ROW + theme.GAP) and not before


# --- layer fixes -------------------------------------------------------


def test_a_panel_clamps_with_its_own_windows_renderer_size(monkeypatch):
    seen = {}

    class Clamp(Widgets):
        def update(self):
            if kiln.clock.frame == 1:
                with monkeypatch.context() as m:
                    m.setattr(_state, "renderer", SimpleNamespace(size=(9999, 9999)))
                    self.gui.x = 5000
                    self.gui._layout()
                seen["x"] = self.gui.x

    run(Clamp(), [(0, AWAY)], frames=3)
    assert seen["x"] == SIZE[0] - 260  # clamped by the window's 400, not the stand-in's 9999


@pytest.mark.parametrize("how", ["remove", "hide"])
def test_removing_or_hiding_a_panel_clears_its_capture(how):
    seen = {}

    class Gone(Widgets):
        def update(self):
            if kiln.clock.frame == 2:
                if how == "remove":
                    self.gui.remove()
                else:
                    self.gui.visible = False
                seen["captured"] = self.layer._captured

    app = Gone()
    events = [(0, MousePress(x=X, y=SLIDER_Y)), (3, MouseMove(300, 250))]
    events += [(4, MouseRelease()), (5, MousePress(x=300, y=250)), (6, MouseRelease())]
    run(app, events)
    assert seen["captured"] is None
    assert app.layer._captured is None
    # The held button stayed swallowed until released; the next press is the App's.
    assert app.log == [("pressed", 300, 250)]


# --- cursors ---------------------------------------------------------------------------------


@pytest.fixture
def cursor_calls(monkeypatch):
    """Records glfw.set_cursor as a list of cursor kinds (None is the arrow)."""
    calls = []
    kinds = {glfw.HAND_CURSOR: "hand", glfw.HRESIZE_CURSOR: "resize"}
    monkeypatch.setattr(glfw, "create_standard_cursor", lambda shape: kinds[shape])
    monkeypatch.setattr(glfw, "destroy_cursor", lambda cursor: None)
    monkeypatch.setattr(glfw, "set_cursor", lambda handle, cursor: calls.append(cursor))
    return calls


def test_the_cursor_follows_the_control_under_the_pointer(cursor_calls):
    app = Widgets()
    events = [
        (0, AWAY),
        (1, MouseMove(X, SLIDER_Y)),
        (2, MouseMove(X + 20, SLIDER_Y)),  # still the slider: no new call
        (3, MouseMove(X, BUTTON_Y)),
        (4, MouseMove(X, LABEL_Y)),  # a label is the arrow
        (5, MouseMove(X, TOGGLE_Y)),
        (6, MouseMove(X, FOLDER_Y)),
        (7, MouseMove(24, 30)),  # the header, off the chevron: the arrow
        (8, MouseMove(16 + 260 - 20, 30)),  # the chevron
        (9, AWAY),
    ]
    run(app, events)
    assert cursor_calls == ["resize", "hand", None, "hand", None, "hand", None]


def test_a_sketch_that_never_enters_a_control_never_has_its_cursor_touched(cursor_calls):
    app = Widgets()
    events = [(i, MouseMove(300 + i, 50 + 10 * i)) for i in range(8)]
    run(app, events)
    assert cursor_calls == []


def test_the_cursor_resets_when_the_panel_goes(cursor_calls):
    class Gone(Widgets):
        def update(self):
            if kiln.clock.frame == 3:
                self.gui.remove()

    run(Gone(), [(1, MouseMove(X, BUTTON_Y))], frames=5)
    assert cursor_calls == ["hand", None]


def test_a_slider_keeps_the_resize_cursor_while_dragged_off_the_panel(cursor_calls):
    events = [(0, MousePress(x=X, y=SLIDER_Y)), (1, MouseMove(390, 280)), (2, MouseRelease())]
    events += [(3, AWAY)]
    run(Widgets(), events)
    assert cursor_calls == ["resize", None]


# --- tooltips --------------------------------------------------------------------------------


def watch_tips(app_class):
    tips = []

    class Watch(app_class):
        def update(self):
            super().update()
            tips.append(self.layer.tip_shown)

    return Watch(), tips


def test_a_tooltip_shows_after_its_delay_and_not_before(pinned_clock):
    app, tips = watch_tips(Widgets)
    run(app, [(0, MouseMove(X, SLIDER_Y))], frames=60)
    delay = round(theme.TIP_DELAY * 60)
    assert all(t is None for t in tips[: delay - 1])
    assert tips[delay + 3] == "whole numbers" and tips[-1] == "whole numbers"


def test_the_tooltip_follows_the_control_and_restarts_its_delay(pinned_clock):
    app, tips = watch_tips(Widgets)
    events = [(0, MouseMove(X, SLIDER_Y)), (45, MouseMove(X, BUTTON_Y))]
    run(app, events, frames=60)
    assert tips[44] == "whole numbers"
    assert tips[46] is None  # a new control: the delay starts over
    assert tips[59] is None  # 14 frames after the move, under the 0.6 s


def test_a_label_a_toggle_and_a_folder_have_tips_and_a_row_without_one_has_none(pinned_clock):
    for y, expected in ((TOGGLE_Y, "a switch"), (LABEL_Y, "a readout"), (FOLDER_Y, "a group")):
        app, tips = watch_tips(Widgets)
        run(app, [(0, MouseMove(X, y))], frames=50)
        assert tips[-1] == expected
    app, tips = watch_tips(Widgets)
    run(app, [(0, MouseMove(X, INNER_Y))], frames=50)  # no tip on this slider
    assert set(tips) == {None}


def test_a_tooltip_hides_while_dragging(pinned_clock):
    app, tips = watch_tips(Widgets)
    events = [(0, MouseMove(X, SLIDER_Y)), (45, MousePress(x=X, y=SLIDER_Y))]
    events += [(46 + i, MouseMove(X + i, SLIDER_Y)) for i in range(8)]
    events += [(56, MouseRelease())]
    run(app, events, frames=62)
    assert tips[44] == "whole numbers"
    assert all(t is None for t in tips[47:56])
    assert tips[58] is None  # after the release the delay starts over


def test_a_tooltip_hides_while_a_popup_is_open(pinned_clock):
    class Popup(Widgets):
        def update(self):
            if kiln.clock.frame == 45:
                self.layer.open_popup(widgets.Popup())

    app, tips = watch_tips(Popup)
    run(app, [(0, MouseMove(X, SLIDER_Y))], frames=60)
    assert tips[44] == "whole numbers" and tips[50] is None and tips[-1] is None


@pytest.mark.parametrize("pointer", [(390, 244), (390, 250)])
def test_a_tooltip_stays_on_screen(pointer, pinned_clock):
    rects = []

    class Edge(Widgets):
        def setup(self):
            super().setup()
            self.gui.x = 140  # the panel's right edge is the window's
            self.gui.slider("wide", 0.5, 0.0, 1.0, tip="a tip long enough to need clamping")

        def update(self):
            rects.append(self.layer.tip_rect)

    run(Edge(), [(0, MouseMove(*pointer))], frames=50)
    x, y, w, h = rects[-1]  # the last row is y 232..256: the second pointer has no room below
    margin = theme.TIP_MARGIN
    assert x >= margin and x + w <= SIZE[0] - margin
    assert y >= margin and y + h <= SIZE[1] - margin
    assert (y + h <= pointer[1]) == (pointer[1] == 250)  # flipped above it only when needed
    if pointer[1] == 250:  # flipped: as far above the pointer as it would sit below
        assert pointer[1] - (y + h) == theme.TIP_OFFSET[1]
    else:
        assert y - pointer[1] == theme.TIP_OFFSET[1]


def test_a_tooltip_taller_than_the_room_on_either_side_stays_below_the_top(
    pinned_clock, monkeypatch
):
    monkeypatch.setattr(theme, "TIP_HEIGHT", 80)
    rects = []

    class Short(Widgets):
        def update(self):
            rects.append(self.layer.tip_rect)

    # No room below the pointer (76 + 20 + 80 > 120) nor above it (76 - 20 - 80 < 0).
    render_frames(Short(), frames=50, size=(400, 120), events=[(0, MouseMove(X, SLIDER_Y))])
    assert rects[-1][1] == theme.TIP_MARGIN


def test_every_widget_is_two_draws_and_a_tooltip_adds_two(pinned_clock, monkeypatch):
    from kiln.graphics.renderer import SDF, TEX, Renderer2D

    kinds = []
    original = Renderer2D.end_overlay

    def end_overlay(r):
        kinds.append([seg[0] for seg in r.segments])
        original(r)

    monkeypatch.setattr(Renderer2D, "end_overlay", end_overlay)
    run(Widgets(), [(0, MouseMove(X, SLIDER_Y))], frames=50)
    assert kinds[10] == [SDF, TEX]  # before the tooltip's delay
    assert kinds[-1] == [SDF, TEX, SDF, TEX]  # the tip: popup-sized, transient
    assert len(kinds[-1]) - len(kinds[10]) <= theme.POPUP_SEGMENTS


# --- fixes -------------------------------------------------------------


def test_a_folded_rows_stale_rect_never_takes_input_from_the_row_now_there(pinned_clock):
    """Lay out unfolded, fold, press where the hidden slider was: the toggle now there takes it."""

    class After(Widgets):
        def setup(self):
            super().setup()
            self.after = self.gui.toggle("after", tip="the row after the folder")

    app, tips = watch_tips(After)
    # Frame 0 lays the folder out open (the inner slider at y 204..228, "after" below it);
    # the click at frame 1 folds it, and "after" moves up to y 204..228.
    events = [(0, AWAY)] + click(1, FOLDER_Y) + click(4, INNER_Y)
    run(app, events, frames=50)
    inner_row, after_row = app.gui._rows[-2], app.gui._rows[-1]
    assert inner_row.hidden and inner_row.contains(X, INNER_Y)  # its rect is stale
    assert app.inner.value == 0.5 and app.after.value is True
    assert app.gui._row_at(X, INNER_Y) is after_row  # so hover and the cursor are its too
    assert tips[-1] == "the row after the folder"
    assert app.log == []


def test_a_click_whose_callback_raises_does_not_swallow_the_next_click():
    class Raises(Widgets):
        def click(self):
            self.clicks += 1
            if self.clicks == 1:
                raise RuntimeError("boom")

        def update(self):
            if kiln.clock.frame != 1:
                return
            window = _state.window
            window.simulate_mouse_move(X, BUTTON_Y)
            window.simulate_mouse_press()
            with pytest.raises(RuntimeError, match="boom"):
                window.simulate_mouse_release()
            assert self.layer._captured is None and self.layer._button is None
            assert self.gui._active is None
            window.simulate_mouse_press()  # the very next click is the button's
            window.simulate_mouse_release()

    app = Raises()
    run(app, [(0, AWAY)], frames=3)
    assert app.clicks == 2 and app.log == []


def test_controls_are_keyed_by_path_and_a_duplicate_path_raises():
    out = {}

    class Paths(kiln.App):
        def setup(self):
            gui = kiln.Gui()
            out["top"] = gui.slider("speed", 0.5, 0.0, 1.0)
            with gui.folder("Flow"):
                out["flow"] = gui.slider("speed", 0.5, 0.0, 1.0)
                with gui.folder("Deep"):
                    out["deep"] = gui.toggle("speed")
            gui.button("go", lambda: None)
            gui.button("go", lambda: None)  # buttons hold no Parameter: no path
            for make in (
                lambda: gui.toggle("speed"),
                lambda: gui.label("speed"),
            ):
                with pytest.raises(ValueError, match="'speed'"):
                    make()
            with gui.folder("Flow"):  # a second folder of the same name: same paths
                with pytest.raises(ValueError, match="Flow/speed"):
                    gui.slider("speed", 0.5, 0.0, 1.0)
            out["rows"] = len(gui._rows)
            out["other"] = kiln.Gui("Other").slider("speed", 1.0, 0.0, 2.0)  # another panel

    render_frames(Paths(), size=SIZE)
    assert [out[k].path for k in ("top", "flow", "deep", "other")] == [
        "speed",
        "Flow/speed",
        "Flow/Deep/speed",
        "speed",
    ]
    assert out["rows"] == 8  # 5 controls, 3 folders: the rejected controls were never added
    assert kiln.Parameter("free", 1.0).path == "free"


@pytest.mark.parametrize(
    ("bad", "value", "lo", "hi"),
    [("{.foo}", 0.5, 0.0, 1.0), ("{[0]}", 0.5, 0.0, 1.0), ("{:c}", 5, 0, 2_000_000)],
)
def test_a_format_that_fails_on_any_value_is_rejected_when_the_slider_is_made(bad, value, lo, hi):
    class Bad(kiln.App):
        def setup(self):
            gui = kiln.Gui()
            with pytest.raises(ValueError, match="bad format"):
                gui.slider("n", value, lo, hi, format=bad)  # "{:c}" fails only at the max

    render_frames(Bad(), size=SIZE)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda g: g.slider("n", 1.0, 1.0, 1.0), "slider 'n': min 1.0 must be less than max 1.0"),
        (lambda g: g.xy("p", (0.5, 0.5), 0.5, 0.5), "xy 'p': min 0.5 must be less than max 0.5"),
        (lambda g: g.range("r", (2, 2), 2, 2), "range 'r': min 2 must be less than max 2"),
        (lambda g: g.knobs(("k", 3, 3, 3)), "knob 'k': min 3 must be less than max 3"),
    ],
)
def test_a_span_with_min_equal_to_max_is_rejected(make, message):
    class Empty(kiln.App):
        def setup(self):
            gui = kiln.Gui()
            with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
                make(gui)

    render_frames(Empty(), size=SIZE)


def test_leaving_the_window_clears_hover_and_the_tooltip(pinned_clock):
    app, tips = watch_tips(Widgets)
    run(app, [(0, MouseMove(X, SLIDER_Y)), (45, MouseExit())], frames=52)
    assert tips[44] == "whole numbers" and tips[-1] is None
    assert app.gui._rows[0].hover == 0.0
    app, tips = watch_tips(Widgets)  # back in: hover and the delay start again
    run(app, [(0, MouseMove(X, SLIDER_Y)), (5, MouseExit()), (6, MouseMove(X, SLIDER_Y))])
    assert app.gui._rows[0].hover > 0.0


def test_the_cursor_follows_a_layout_change_under_a_still_pointer(cursor_calls):
    class Fold(Widgets):
        def update(self):
            if kiln.clock.frame == 3:
                self.gui.collapsed = True  # the toggle leaves from under the pointer

    run(Fold(), [(0, MouseMove(X, TOGGLE_Y))], frames=6)
    assert cursor_calls == ["hand", None]


def test_a_toggle_changed_while_folded_shows_its_state_when_unfolded(pinned_clock):
    knobs = {}

    class Snap(kiln.App):
        def setup(self):
            self.gui = kiln.Gui()
            with self.gui.folder("f"):
                self.on = self.gui.toggle("on")

        def update(self):
            frame, folder, toggle = kiln.clock.frame, *self.gui._rows
            knobs[frame] = toggle.knob  # as drawn last frame
            if frame == 2:
                folder.collapsed = True
            elif frame == 4:
                self.on.value = True
            elif frame == 6:
                folder.collapsed = False
            elif frame == 9:
                self.on.value = False  # shown all along: it eases

    render_frames(Snap(), frames=12, size=SIZE)
    assert knobs[7] == 1.0  # drawn once since unfolding: already on
    assert 0.0 < knobs[10] < 1.0  # a change in view still animates
