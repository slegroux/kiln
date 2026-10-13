"""kiln.Gui.knobs: a row of rotary controls (kiln-gui item 12).

The default panel sits at (16, 16), 260 wide: a knobs row spans x 26..266, is 70 pt tall and starts
at y 64. Three knobs share it in columns 80 wide: their centres are x 66, 146 and 226, y 90.
"""

import glfw
import pytest
from conftest import raises_bad_type

import kiln
from kiln.gui import theme
from kiln.testing import (
    KeyPress,
    MouseMove,
    MousePress,
    MouseRelease,
    MouseScroll,
    render_frames,
)

pytestmark = pytest.mark.gpu

SIZE = (400, 300)
BG = (20, 24, 32)
AWAY = MouseMove(390, 290)
CENTRES = [(66, 90), (146, 90), (226, 90)]


class Rack(kiln.App):
    def setup(self):
        self.gui = kiln.Gui()
        self.a, self.b, self.c = self.gui.knobs(
            ("cutoff", 0.0, 0.0, 1.0), ("res", 0.5, 0.0, 1.0), ("gain", 2, 0, 4), tip="a rack"
        )
        self.log = []

    def draw(self):
        kiln.background(*BG)

    def mouse_pressed(self, x, y, button):
        self.log.append((x, y))


def run(app, events, frames=None, **kwargs):
    frames = frames or max(f for f, *_ in events) + 2
    return render_frames(app, frames=frames, size=SIZE, events=events, **kwargs)


def pull(frame, knob, dy, steps=5, y_offset=0):
    """Press on ``knob`` and drag ``dy`` points down (negative is up), in steps; release there."""
    x, y = CENTRES[knob]
    events = [(frame, MousePress(x=x, y=y + y_offset))]
    for i in range(1, steps + 1):
        events.append((frame + i, MouseMove(x, y + y_offset + dy * i / steps)))
    events.append((frame + steps + 1, MouseRelease()))
    return events


def test_knobs_returns_one_parameter_per_knob_keyed_by_path():
    app = Rack()
    run(app, [(0, AWAY)], frames=2)
    assert [p.name for p in (app.a, app.b, app.c)] == ["cutoff", "res", "gain"]
    assert (app.a.kind, app.b.kind, app.c.kind) == ("float", "float", "int")
    assert set(app.gui._params) == {"cutoff", "res", "gain"}
    row = app.gui._rows[0]
    assert row.parameters() == (app.a, app.b, app.c) and row.height == 70


def test_the_api_validates():
    class Make(kiln.App):
        def setup(self):
            gui = kiln.Gui()
            with pytest.raises(ValueError):
                gui.knobs()
            for bad in (("a", 0.5, 1.0, 1.0), ("a", 2.0, 0.0, 1.0), ("a", 0.5, 1.0, 0.0)):
                with pytest.raises(ValueError):
                    gui.knobs(bad)
            with raises_bad_type(TypeError, param="knobs"):
                gui.knobs(("a", 0.5, 0.0))  # a knob is (name, value, min, max)
            with raises_bad_type(TypeError, param="knobs"):
                gui.knobs("a")
            with pytest.raises(ValueError, match="already has a control"):
                gui.knobs(("x", 0.0, 0.0, 1.0), ("x", 0.0, 0.0, 1.0))
            assert gui._params == {}  # the failed calls added nothing
            self.ok = gui.knobs(("x", 0.0, 0.0, 1.0))

    app = Make()
    run(app, [(0, AWAY)], frames=2)
    assert len(app.ok) == 1


def test_dragging_150_points_up_moves_a_knob_from_zero_to_one():
    app = Rack()
    run(app, pull(0, 0, -150))
    assert app.a.value == pytest.approx(1.0)
    app = Rack()
    run(app, pull(0, 0, -75))
    assert app.a.value == pytest.approx(0.5)
    app = Rack()
    run(app, pull(0, 1, 150))  # down takes it back: 0.5 to 0
    assert app.b.value == 0.0
    assert app.log == []  # the panel's, never the App's
    app = Rack()
    run(app, pull(0, 0, -400))  # far past: clamped
    assert app.a.value == 1.0


def test_a_press_alone_does_not_jump_the_value():
    app = Rack()
    run(app, [(0, MousePress(x=146, y=60 + 36)), (1, MouseRelease())])
    assert app.b.value == 0.5


def test_shift_moves_a_tenth_as_far():
    app = Rack()
    run(app, [(0, KeyPress(kiln.Key.LEFT_SHIFT))] + [(f + 1, e) for f, e in pull(0, 0, -150)])
    assert app.a.value == pytest.approx(0.1)


def test_each_knob_in_the_row_is_independent():
    app = Rack()
    run(app, pull(0, 1, -30) + pull(10, 2, -38, y_offset=4))
    assert app.a.value == 0.0
    assert app.b.value == pytest.approx(0.5 + 30 / 150)
    assert app.c.value == 3 and type(app.c.value) is int  # 2 + 38/150 * 4, rounded: an int


def test_the_press_takes_the_knob_nearest_across_the_row():
    app = Rack()
    run(app, [(0, MousePress(x=120, y=100)), (1, MouseMove(120, 70)), (2, MouseRelease())])
    assert app.b.value == pytest.approx(0.5 + 30 / 150)  # 120 is nearer 146 than 66
    assert app.a.value == 0.0


def test_a_double_click_resets_the_knob_under_the_pointer_only(pinned_clock):
    app = Rack()
    events = pull(0, 0, -75) + pull(8, 1, -30)
    events += [
        (16, MousePress(x=66, y=90)),
        (17, MouseRelease()),
        (18, MousePress(x=66, y=90)),
        (19, MouseRelease()),
    ]
    run(app, events)
    assert app.a.value == 0.0  # reset
    assert app.b.value == pytest.approx(0.7)  # untouched


def test_scroll_adjusts_the_knob_under_the_pointer_and_never_the_app():
    class Wheel(Rack):
        def mouse_scrolled(self, x, y, scroll_x, scroll_y):
            self.log.append(("scrolled", scroll_y))

    app = Wheel()
    events = [(0, MouseMove(146, 90)), (1, MouseScroll(0, 5)), (2, MouseScroll(0, -2))]
    run(app, events)
    assert app.b.value == pytest.approx(0.5 + 3 * 0.02)
    assert app.a.value == 0.0
    assert app.log == []


def test_the_held_knob_shows_its_value_in_place_of_its_name():
    class Watch(Rack):
        def setup(self):
            super().setup()
            self.texts = []

        def update(self):
            self.texts.append(list(self.gui._rows[0]._texts))

    app = Watch()
    run(app, pull(2, 1, -30), frames=12)
    assert app.texts[0] == ["", "", ""] or app.texts[0] == ["cutoff", "res", "gain"]
    assert "0.70" in [t[1] for t in app.texts]  # held, near the end of the drag
    assert app.texts[-1] == ["cutoff", "res", "gain"]


def test_the_cursor_is_a_vertical_arrow_over_a_knob_and_the_arrow_between():
    app = Rack()
    run(app, [(0, AWAY)], frames=2)
    row = app.gui._rows[0]
    assert row.cursor_at(66, 90) == "vresize"
    assert row.cursor_at(66 + 20, 90) == "vresize"
    assert row.cursor_at(106, 90) is None  # between two knobs
    assert row.cursor_at(66, 64 + 66) is None  # below, in the name


def test_the_arc_and_the_pointer_follow_the_value(pinned_clock):
    class At(Rack):
        def update(self):
            self.a.value = 1.0  # a full sweep: the arc ends at 45 degrees (lower right)

    shots = []
    run(At(), [(0, AWAY)], frames=4, on_frame=shots.append, with_gui=True)
    frame = shots[-1]
    cx, cy = CENTRES[0]
    # The arc passes 19 pt right of the centre (360 degrees) in the accent (orange) ...
    r, g, b = frame[cy, cx + 19, :3]
    assert r > 200 and b < 120
    # ... which the knob beside it (res = 0.5, a half sweep that stops at the top) has not reached.
    r2, _, b2 = frame[cy, CENTRES[1][0] + 19, :3]
    assert not (r2 > 200 and b2 < 120)
    # The pointer is a white line from 6 to 13 pt out, down and to the right at full value.
    assert min(frame[cy + 7, cx + 7, :3]) > 150


def test_a_knobs_row_is_two_segments_within_the_budget(pinned_clock, monkeypatch):
    from kiln.graphics.renderer import SDF, TEX, Renderer2D

    kinds = []
    original = Renderer2D.end_overlay

    def end_overlay(r):
        kinds.append([seg[0] for seg in r.segments])
        original(r)

    monkeypatch.setattr(Renderer2D, "end_overlay", end_overlay)
    run(Rack(), pull(1, 0, -100), frames=10)
    assert kinds[-1] == [SDF, TEX] and kinds[3] == [SDF, TEX]
    assert len(kinds[-1]) <= theme.SEGMENT_BUDGET


def test_an_int_knobs_small_scrolls_add_up_to_whole_steps():
    # "gain" is 0..4, so one scroll unit is 0.08 of a step.
    events = [(0, MouseMove(226, 90))] + [(i, MouseScroll(0, 5)) for i in range(1, 4)]
    seen = []

    class Watch(Rack):
        def update(self):
            seen.append(self.c.value)

    app = Watch()
    run(app, events, frames=6)
    assert seen[:4] == [2, 2, 2, 3]  # 0.4, 0.8, then 1.2 of a step: one whole step, 0.2 kept
    assert app.c.value == 3


def test_an_int_knobs_scroll_forgets_a_fraction_when_the_wheel_turns_back():
    app = Rack()
    events = [
        (0, MouseMove(226, 90)),
        (1, MouseScroll(0, 5)),
        (2, MouseScroll(0, -5)),
        (3, MouseScroll(0, -5)),
    ]
    run(app, events, frames=6)
    assert app.c.value == 2  # 0.4 up, then 0.4 and 0.8 down from zero: still under a step
    assert app.gui._rows[0]._notches == pytest.approx(-0.8)


def test_the_width_cache_of_the_value_texts_is_bounded():
    sizes = []

    class Watch(Rack):
        def update(self):
            sizes.append(len(self.gui._rows[0]._widths))

    app = Watch()
    run(app, pull(0, 0, -140, steps=140), frames=150)  # a fine float drag shows ~100 texts
    assert max(sizes) <= app.gui._rows[0].WIDTH_CACHE
    assert max(sizes) > 10  # it did cache


def test_the_knob_shows_a_vertical_resize_cursor(monkeypatch):
    calls = []
    kinds = {glfw.HAND_CURSOR: "hand", glfw.VRESIZE_CURSOR: "vresize"}
    monkeypatch.setattr(glfw, "create_standard_cursor", lambda shape: kinds[shape])
    monkeypatch.setattr(glfw, "destroy_cursor", lambda cursor: None)
    monkeypatch.setattr(glfw, "set_cursor", lambda handle, cursor: calls.append(cursor))
    run(Rack(), [(0, AWAY), (1, MouseMove(*CENTRES[0])), (2, AWAY)], frames=4)
    assert calls == ["vresize", None]
