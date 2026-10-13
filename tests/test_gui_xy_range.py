"""kiln.Gui.xy and kiln.Gui.range: the XY pad and the range slider (kiln-gui item 11).

The default panel sits at (16, 16), 260 wide: its rows span x 26..266 and the first starts at
y 64. An XY pad is 110 pt tall with its pad on the right (x 100..266); its handle travels 8 pt in
from the edges (x 108..258, y 72..166). A range slider is a 24 pt row with its track at x 100..182.
"""

import pytest
from conftest import raises_bad_type

import kiln
from kiln.gui import theme
from kiln.testing import (
    KeyPress,
    KeyRelease,
    MouseMove,
    MousePress,
    MouseRelease,
    render_frames,
)

pytestmark = pytest.mark.gpu

SIZE = (400, 300)
BG = (20, 24, 32)
AWAY = MouseMove(390, 290)
PAD = (100, 64, 266, 174)  # left, top, right, bottom of the pad
CENTRE = (183, 119)
TRACK_X, TRACK_W = 100, 82.453125  # the track gives way to the widest text, "0.0 to 10.0"
ROW_Y = 76  # the middle of a one-row panel's first (24 pt) row


class Pads(kiln.App):
    def setup(self):
        self.gui = kiln.Gui()
        self.pad = self.gui.xy("pan", (0.0, 0.0), -1.0, 1.0, tip="a pad")
        self.log = []

    def draw(self):
        kiln.background(*BG)

    def mouse_pressed(self, x, y, button):
        self.log.append((x, y))


class Ranges(kiln.App):
    def setup(self):
        self.gui = kiln.Gui()
        self.range = self.gui.range("cut", (2.0, 8.0), 0.0, 10.0, tip="a range")
        self.log = []

    def draw(self):
        kiln.background(*BG)

    def mouse_pressed(self, x, y, button):
        self.log.append((x, y))


def run(app, events, frames=None, **kwargs):
    frames = frames or max(f for f, *_ in events) + 2
    return render_frames(app, frames=frames, size=SIZE, events=events, **kwargs)


def drag(frame, start, end, y_start=None, y_end=None, steps=6):
    """Press at ``start``, move to ``end`` in steps, release there."""
    (x0, y0), (x1, y1) = start, end
    events = [(frame, MousePress(x=x0, y=y0))]
    for i in range(1, steps + 1):
        events.append(
            (frame + i, MouseMove(x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * i / steps))
        )
    events.append((frame + steps + 1, MouseRelease()))
    return events


def x_of(value, lo=0.0, hi=10.0):
    return TRACK_X + (value - lo) / (hi - lo) * TRACK_W


# --- the kinds ----------------------------------------------------------------------------


def test_xy_and_range_are_tuple_kinds():
    p = kiln.Parameter("p", (0.25, -0.5), -1.0, 1.0, kind="xy")
    assert p.kind == "xy" and p.value == (0.25, -0.5) and len(p) == 2
    x, y = p
    assert (x, y) == (0.25, -0.5) and p[1] == -0.5 and list(p) == [0.25, -0.5]
    p.value = (5, -5)  # clamped on both axes
    assert p.value == (1.0, -1.0)
    p.value = [0.5, 0.5]
    assert p.value == (0.5, 0.5) and type(p.value) is tuple
    p.reset()
    assert p.value == (0.25, -0.5)
    assert p._to_json() == [0.25, -0.5]
    p.value = (0.0, 0.0)
    p._from_json([0.25, -0.5])
    assert p.value == (0.25, -0.5)
    for bad, error in (
        ("ab", TypeError),
        (1.0, TypeError),
        ((1, 2, 3), ValueError),
        ((1, "x"), TypeError),
    ):
        with pytest.raises(error):
            p.value = bad
    with pytest.raises(ValueError, match="outside"):
        kiln.Parameter("p", (2.0, 0.0), -1.0, 1.0, kind="xy")


def test_a_range_keeps_low_first_and_inside_its_bounds():
    r = kiln.Parameter("r", (2.0, 8.0), 0.0, 10.0, kind="range")
    assert r.kind == "range" and tuple(r) == (2.0, 8.0)
    r.value = (-3, 50)
    assert r.value == (0.0, 10.0)
    r.value = (4, 4)  # equal is fine
    with pytest.raises(ValueError, match="low end first"):
        r.value = (5, 2)
    assert r.value == (4.0, 4.0)
    with pytest.raises(ValueError, match="low end first"):
        kiln.Parameter("r", (5, 2), 0, 10, kind="range")
    assert r._to_json() == [4.0, 4.0]


def test_the_api_validates_and_keys_by_path():
    class Make(kiln.App):
        def setup(self):
            gui = kiln.Gui()
            self.pad = gui.xy("pad")
            self.range = gui.range("r", (0, 1), 0, 4)
            with gui.folder("F"):
                self.inner = gui.xy("pad", (0.5, 0.5), 0, 1)
            for bad in (("a", (0, 0), 1, 1), ("b", (0, 0), 2, 1)):
                with pytest.raises(ValueError):
                    gui.xy(*bad)
            for bad in (("a", (0, 1), 1, 1), ("b", (0, 5), 0, 4), ("c", (3, 1), 0, 4)):
                with pytest.raises(ValueError):
                    gui.range(*bad)
            with raises_bad_type(TypeError, param="value"):
                gui.range("d", 3, 0, 4)
            with pytest.raises(ValueError, match="already has a control"):
                gui.xy("pad")
            self.keys = set(gui._params)

    app = Make()
    run(app, [(0, AWAY)], frames=2)
    assert app.pad.value == (0.0, 0.0) and app.pad.min == -1.0 and app.pad.max == 1.0
    assert app.range.value == (0.0, 1.0) and isinstance(app.range.min, float)
    assert app.keys == {"pad", "r", "F/pad"}


# --- the XY pad ---------------------------------------------------------------------------


def test_corner_drags_reach_min_min_and_max_max():
    app = Pads()
    run(app, drag(0, CENTRE, (PAD[0] - 40, PAD[1] - 40)))  # past the top left corner
    assert app.pad.value == (-1.0, -1.0)
    app = Pads()
    run(app, drag(0, CENTRE, (PAD[2] + 40, PAD[3] + 40)))
    assert app.pad.value == (1.0, 1.0)
    app = Pads()
    run(app, [(0, MousePress(x=PAD[0], y=PAD[1])), (1, MouseRelease())])  # a click on the corner
    assert app.pad.value == (-1.0, -1.0)
    assert app.log == []  # the panel's, never the App's


def test_a_click_jumps_to_the_pointer_and_the_centre_is_zero():
    app = Pads()
    run(app, [(0, MousePress(x=CENTRE[0], y=CENTRE[1])), (1, MouseRelease())])
    assert app.pad.value == pytest.approx((0.0, 0.0), abs=0.02)
    app = Pads()
    run(app, [(0, MousePress(x=108 + 150 * 0.75, y=72 + 94 * 0.25)), (1, MouseRelease())])
    assert app.pad.value == pytest.approx((0.5, -0.5), abs=0.02)


def test_shift_drags_a_tenth_as_far_and_works_mid_drag():
    plain, fine = Pads(), Pads()
    move = [(1, MouseMove(CENTRE[0] + 30, CENTRE[1] + 15)), (2, MouseRelease())]
    run(plain, [(0, MousePress(x=CENTRE[0], y=CENTRE[1]))] + move)
    run(
        fine,
        [(0, KeyPress(kiln.Key.LEFT_SHIFT)), (1, MousePress(x=CENTRE[0], y=CENTRE[1]))]
        + [(f + 1, e) for f, e in move],
    )
    (px, py), (fx, fy) = plain.pad.value, fine.pad.value
    assert px == pytest.approx(30 / 150 * 2, abs=0.03) and py == pytest.approx(
        15 / 94 * 2, abs=0.03
    )
    # The click itself jumps to the pointer (~0), then the drag is a tenth as far.
    assert fx == pytest.approx(px / 10, abs=0.02) and fy == pytest.approx(py / 10, abs=0.02)

    mid = Pads()
    events = [
        (0, MousePress(x=CENTRE[0], y=CENTRE[1])),
        (1, MouseMove(CENTRE[0] + 30, CENTRE[1])),
        (2, KeyPress(kiln.Key.LEFT_SHIFT)),
        (3, MouseMove(CENTRE[0] + 60, CENTRE[1])),
        (4, KeyRelease(kiln.Key.LEFT_SHIFT)),
        (5, MouseRelease()),
    ]
    run(mid, events)
    # 30 pt at full speed, then 30 pt at a tenth: (30 + 3) / 150 * 2.
    assert mid.pad.value[0] == pytest.approx(33 / 150 * 2, abs=0.03)


def test_a_double_click_resets_both_numbers(pinned_clock):
    class Start(Pads):
        def setup(self):
            self.gui = kiln.Gui()
            self.pad = self.gui.xy("pan", (0.5, -0.25), -1.0, 1.0)
            self.log = []

    app = Start()
    events = drag(0, CENTRE, (PAD[2], PAD[3]), steps=2)  # to (1, 1)
    events += [
        (25, MousePress(x=CENTRE[0], y=CENTRE[1])),
        (26, MouseRelease()),
        (27, MousePress(x=CENTRE[0], y=CENTRE[1])),
        (28, MouseRelease()),
    ]
    run(app, events)
    assert app.pad.value == (0.5, -0.25)


def test_a_press_in_the_label_column_does_nothing_and_stays_off_the_app():
    app = Pads()
    run(app, [(0, MousePress(x=40, y=100)), (1, MouseMove(200, 120)), (2, MouseRelease())])
    assert app.pad.value == (0.0, 0.0) and app.log == []


def test_the_pad_is_one_pad_tall_and_its_cursor_follows_the_part():
    app = Pads()
    run(app, [(0, AWAY)], frames=2)
    pad = app.gui._rows[0]
    assert pad.height == 110
    assert pad.cursor_at(*CENTRE) == "crosshair"
    assert pad.cursor_at(40, 100) is None  # the name and values


def test_the_handle_is_drawn_where_the_value_is():
    shots = []
    run(Pads(), [(0, AWAY)], frames=3, on_frame=shots.append, with_gui=True)
    cx, cy = 183, 119
    assert min(shots[-1][cy, cx, :3]) >= 240  # the white dot at the centre
    app = Pads()
    shots.clear()
    run(app, [(0, AWAY)], frames=4, on_frame=shots.append, with_gui=True)
    del app

    class Corner(Pads):
        def update(self):
            self.pad.value = (1.0, 1.0)

    shots.clear()
    run(Corner(), [(0, AWAY)], frames=4, on_frame=shots.append, with_gui=True)
    assert min(shots[-1][166, 258, :3]) >= 240  # the bottom right of the handle's travel


def test_the_values_show_with_a_sign(pinned_clock):
    class Show(Pads):
        def setup(self):
            super().setup()
            self.pad.value = (0.25, -0.5)

    app = Show()
    run(app, [(0, AWAY)], frames=3)
    assert app.gui._rows[0]._text == ("+0.25", "-0.50")


# --- the range slider ---------------------------------------------------------------------


def test_the_nearest_handle_grabs_and_moves_to_the_pointer():
    low = Ranges()
    run(low, drag(0, (x_of(3.0), ROW_Y), (x_of(1.0), ROW_Y)))  # nearer to 2 than to 8
    assert low.range.value == pytest.approx((1.0, 8.0), abs=0.1)
    high = Ranges()
    run(high, drag(0, (x_of(6.0), ROW_Y), (x_of(9.0), ROW_Y)))  # nearer to 8
    assert high.range.value == pytest.approx((2.0, 9.0), abs=0.1)
    assert low.log == high.log == []


def test_drags_to_the_ends_reach_min_and_max():
    app = Ranges()
    run(app, drag(0, (x_of(2.0), ROW_Y), (TRACK_X - 80, ROW_Y)))
    assert app.range.value == (0.0, 8.0)
    app = Ranges()
    run(app, drag(0, (x_of(8.0), ROW_Y), (TRACK_X + TRACK_W + 80, ROW_Y)))
    assert app.range.value == (2.0, 10.0)


def test_the_handles_never_cross():
    app = Ranges()
    run(app, drag(0, (x_of(2.0), ROW_Y), (x_of(9.5), ROW_Y)))  # the low one dragged past the high
    lo, hi = app.range.value
    assert lo == hi == pytest.approx(8.0)
    app = Ranges()
    run(app, drag(0, (x_of(8.0), ROW_Y), (x_of(0.5), ROW_Y)))  # the high one past the low
    lo, hi = app.range.value
    assert lo == hi == pytest.approx(2.0)


def test_meeting_handles_separate_to_the_side_of_the_press():
    class Met(Ranges):
        def setup(self):
            self.gui = kiln.Gui()
            self.range = self.gui.range("cut", (5.0, 5.0), 0.0, 10.0)
            self.log = []

    left, right = Met(), Met()
    run(left, drag(0, (x_of(5.0) - 3, ROW_Y), (x_of(2.0), ROW_Y)))
    run(right, drag(0, (x_of(5.0) + 3, ROW_Y), (x_of(8.0), ROW_Y)))
    assert left.range.value == pytest.approx((2.0, 5.0), abs=0.1)
    assert right.range.value == pytest.approx((5.0, 8.0), abs=0.1)


def test_range_shift_fine_and_double_click_reset(pinned_clock):
    plain, fine = Ranges(), Ranges()
    steps = [(x_of(2.0), ROW_Y), (x_of(2.0) + 20, ROW_Y)]
    run(plain, drag(0, *steps, steps=2))
    run(
        fine,
        [(0, KeyPress(kiln.Key.LEFT_SHIFT))] + [(f + 1, e) for f, e in drag(0, *steps, steps=2)],
    )
    assert plain.range.value[0] == pytest.approx(2.0 + 20 / TRACK_W * 10, abs=0.1)
    assert fine.range.value[0] == pytest.approx(2.0 + 20 / TRACK_W, abs=0.1)

    app = Ranges()
    events = drag(0, (x_of(2.0), ROW_Y), (x_of(5.0), ROW_Y), steps=2)
    events += [
        (25, MousePress(x=x_of(5.0), y=ROW_Y)),
        (26, MouseRelease()),
        (27, MousePress(x=x_of(5.0), y=ROW_Y)),
        (28, MouseRelease()),
    ]
    run(app, events)
    assert app.range.value == (2.0, 8.0)


def test_a_range_shows_both_ends_and_takes_a_format():
    class Fmt(Ranges):
        def setup(self):
            self.gui = kiln.Gui()
            self.range = self.gui.range("cut", (2.0, 8.0), 0.0, 10.0, format="{:.0f}Hz")
            self.plain = self.gui.range("plain", (0.0, 1.0), 0.0, 100.0)
            self.log = []

    app = Fmt()
    run(app, [(0, AWAY)], frames=3)
    assert app.gui._rows[0]._text == "2Hz to 8Hz"
    assert app.gui._rows[1]._text == "0.0 to 1.0"
    with pytest.raises(ValueError, match="format"):

        class Bad(Ranges):
            def setup(self):
                kiln.Gui().range("x", (0, 1), 0, 2, format="{.nope}")

        run(Bad(), [(0, AWAY)], frames=2)


def test_the_range_cursor_is_a_hand_on_a_handle_and_a_resize_arrow_elsewhere():
    app = Ranges()
    run(app, [(0, AWAY)], frames=2)
    row = app.gui._rows[0]
    assert row.cursor_at(x_of(2.0), ROW_Y) == "hand"
    assert row.cursor_at(x_of(8.0) + 4, ROW_Y) == "hand"
    assert row.cursor_at(x_of(5.0), ROW_Y) == "resize"
    assert row.cursor_at(40, ROW_Y) == "resize"


def test_the_handles_are_drawn_at_their_values():
    shots = []
    run(Ranges(), [(0, AWAY)], frames=3, on_frame=shots.append, with_gui=True)
    frame = shots[-1]
    for value in (2.0, 8.0):
        assert min(frame[ROW_Y, round(x_of(value)), :3]) >= 240
    assert min(frame[ROW_Y, round(x_of(5.0)), :3]) < 200  # the accent between them, not white


def test_xy_and_range_stay_within_the_segment_budget(pinned_clock, monkeypatch):
    from kiln.graphics.renderer import SDF, TEX, Renderer2D

    kinds = []
    original = Renderer2D.end_overlay

    def end_overlay(r):
        kinds.append([seg[0] for seg in r.segments])
        original(r)

    monkeypatch.setattr(Renderer2D, "end_overlay", end_overlay)

    class Both(Pads):
        def setup(self):
            super().setup()
            self.range = self.gui.range("cut", (2.0, 8.0), 0.0, 10.0)

    run(Both(), [(0, AWAY)], frames=5)
    assert kinds[-1] == [SDF, TEX] and len(kinds[-1]) <= theme.SEGMENT_BUDGET


@pytest.mark.parametrize(
    "args",
    [
        ((-1.0, -0.5), -1.0, 1.0, None),
        ((250.0, 750.0), 0.0, 1000.0, None),
        ((0.001, 0.002), 0.0, 0.01, None),
        ((-1000.0, 1000.0), -1000.0, 1000.0, None),
        ((-250.0, 750.0), -1000.0, 1000.0, "{:.0f}Hz"),
    ],
)
def test_the_range_text_never_runs_under_the_track_or_the_handles(args):
    value, lo, hi, fmt = args
    seen = []

    class Wide(Ranges):
        def setup(self):
            self.gui = kiln.Gui()
            self.range = self.gui.range("cut", value, lo, hi, format=fmt)
            self.log = []
            self.tour = [(lo, hi), (hi, hi), (lo, lo), value]

        def update(self):
            row = self.gui._rows[0]
            if kiln.clock.frame > 1:  # what the last frame drew
                x, _, w, _ = row.rect
                tx, tw = row._track()
                seen.append((x + w - theme.TEXT_INSET - row._text_width, tx + tw, tw, row._text))
            self.range.value = self.tour[kiln.clock.frame % len(self.tour)]

    run(Wide(), [(0, AWAY)], frames=12)
    assert len(seen) >= 8
    for text_left, track_end, track_w, text in seen:
        assert track_w > 20, text  # a usable track is left
        assert text_left >= track_end + 7, text  # clear of the high handle (radius 7)
        assert " to " in text and "--" not in text, text


def test_the_range_track_does_not_move_while_a_handle_is_dragged():
    app = Ranges()
    run(app, drag(0, (x_of(2.0), ROW_Y), (x_of(9.0), ROW_Y)), on_frame=lambda f: None)
    assert app.gui._rows[0]._track() == (TRACK_X, TRACK_W)


@pytest.fixture
def cursor_calls(monkeypatch):
    """Records glfw.set_cursor as a list of cursor kinds (None is the arrow)."""
    import glfw

    calls = []
    kinds = {glfw.HAND_CURSOR: "hand", glfw.HRESIZE_CURSOR: "resize"}
    kinds[glfw.CROSSHAIR_CURSOR] = "crosshair"
    monkeypatch.setattr(glfw, "create_standard_cursor", lambda shape: kinds[shape])
    monkeypatch.setattr(glfw, "destroy_cursor", lambda cursor: None)
    monkeypatch.setattr(glfw, "set_cursor", lambda handle, cursor: calls.append(cursor))
    return calls


def test_the_pad_shows_a_crosshair_cursor(cursor_calls):
    run(Pads(), [(0, AWAY), (1, MouseMove(*CENTRE))], frames=3)
    assert cursor_calls == ["crosshair"]
