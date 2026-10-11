"""kiln.Gui.color: the colour picker (kiln-gui item 5).

The default panel sits at (16, 16), 260 wide: its rows span x 26..266 and the first starts at
y 64. A closed picker is one 24 pt row; opened, an HSV square (96 pt) follows 4 pt below it, then
the hue bar and the alpha bar (10 pt each), 8 pt apart.
"""

import colorsys

import numpy as np
import pytest

import kiln
from kiln.events import Key
from kiln.gui import theme
from kiln.testing import KeyPress, KeyRelease, MouseMove, MousePress, MouseRelease, render_frames

pytestmark = pytest.mark.gpu

SIZE = (400, 300)
BG = (20, 24, 32)
AWAY = MouseMove(390, 290)
LEFT, RIGHT = 26, 266
ROW_Y = 76  # the swatch row
SQUARE = (92, 188)  # the square's top and bottom
HUE_Y, ALPHA_Y = 205, 223  # the bars' middles when the picker is open
ORANGE = kiln.Color(255, 122, 69)


class Picker(kiln.App):
    def setup(self):
        self.gui = kiln.Gui()
        self.color = self.gui.color("fill", ORANGE, tip="a colour")
        self.after = self.gui.slider("after", 0.5, 0.0, 1.0)

    def draw(self):
        kiln.background(*BG)
        kiln.set_color(self.color)
        kiln.draw_rectangle(300, 100, 60, 60)


def run(app, events, frames=None, **kwargs):
    frames = frames or max(f for f, *_ in events) + 2
    return render_frames(app, frames=frames, size=SIZE, events=events, **kwargs)


def click(frame, x, y):
    return [(frame, MousePress(x=x, y=y)), (frame + 1, MouseRelease())]


def open_picker(frame=0):
    return click(frame, 100, ROW_Y)


def hsv(color):
    return colorsys.rgb_to_hsv(*(c / 255 for c in color[:3]))


def channels(color):
    return np.array(tuple(color), float)


def test_the_corners_of_the_square_are_white_black_and_the_pure_hue():
    h = hsv(ORANGE)[0]
    pure = np.array([*colorsys.hsv_to_rgb(h, 1, 1)]) * 255
    corners = {
        "top left": (LEFT, SQUARE[0], (255, 255, 255)),
        "top right": (RIGHT, SQUARE[0], pure),
        "bottom left": (LEFT, SQUARE[1], (0, 0, 0)),
        "bottom right": (RIGHT, SQUARE[1], (0, 0, 0)),
    }
    for name, (x, y, expected) in corners.items():
        app = Picker()
        run(app, open_picker() + click(3, x, y))
        assert channels(app.color.value)[:3] == pytest.approx(expected, abs=1), name
        assert app.color.value.a == 255, name


def test_clicks_past_the_square_clamp_to_its_edge():
    app = Picker()
    # Press inside, then drag far beyond the corner.
    run(app, open_picker() + [(3, MousePress(x=100, y=150)), (4, MouseMove(900, -500))])
    pure = np.array([*colorsys.hsv_to_rgb(hsv(ORANGE)[0], 1, 1)]) * 255
    assert channels(app.color.value)[:3] == pytest.approx(pure, abs=1)


def test_dragging_the_hue_keeps_saturation_and_value():
    class Watch(Picker):
        def setup(self):
            super().setup()
            self.seen = []
            self.color.on_change(lambda c: self.seen.append(hsv(c)))

    app = Watch()
    s0, v0 = hsv(ORANGE)[1:]
    events = open_picker() + [(3, MousePress(x=LEFT + 10, y=HUE_Y))]
    events += [(4 + i, MouseMove(LEFT + 10 + i * 20, HUE_Y)) for i in range(11)]
    events += [(16, MouseRelease())]
    run(app, events)
    assert len(app.seen) >= 8
    for _, s, v in app.seen:
        assert s == pytest.approx(s0, abs=0.01)
        assert v == pytest.approx(v0, abs=0.01)
    assert len({round(h, 2) for h, _, _ in app.seen}) >= 8  # and the hue really moved


def test_the_alpha_bar_runs_from_clear_to_opaque():
    results = {}
    for name, x in (("left", LEFT), ("middle", LEFT + 120), ("right", RIGHT)):
        app = Picker()
        run(app, open_picker() + click(3, x, ALPHA_Y))
        results[name] = app.color.value
    assert results["left"].a == pytest.approx(0, abs=1)
    assert results["middle"].a == pytest.approx(255 / 2, abs=1.5)
    assert results["right"].a == pytest.approx(255, abs=1)
    for color in results.values():  # alpha leaves the colour alone
        assert channels(color)[:3] == pytest.approx(tuple(ORANGE)[:3], abs=1)


def test_the_value_is_a_color_that_set_color_takes_directly():
    app = Picker()
    shot = []
    run(app, [(0, AWAY)], frames=3, on_frame=shot.append)
    assert isinstance(app.color.value, kiln.Color) and app.color.kind == "color"
    assert app.color.value == ORANGE and app.color.default == ORANGE
    assert tuple(app.color) == (255, 122, 69, 255) and len(app.color) == 4
    r, g, b, _ = shot[-1][130, 330, :4]  # inside the rectangle the sketch filled with it
    assert (r, g, b) == (255, 122, 69)


def test_a_color_or_channels_set_it_and_the_picker_follows():
    app = Picker()
    run(app, [(0, AWAY)], frames=2)
    app.color.value = kiln.Color(10, 20, 30, 40)
    assert app.color.value == kiln.Color(10, 20, 30, 40)
    app.color.value = (1, 2, 3)
    assert app.color.value == kiln.Color(1, 2, 3, 255)
    app.color.value = (300, -5, 7, 999)  # clamped to 0-255
    assert app.color.value == kiln.Color(255, 0, 7, 255)
    app.color.reset()
    assert app.color.value == ORANGE
    with pytest.raises(TypeError):
        app.color.value = "red"
    with pytest.raises(ValueError):
        app.color.value = (1, 2)
    with pytest.raises(TypeError):
        app.color.value = (1, 2, "x")
    assert app.color.value == ORANGE


def test_the_stored_color_is_a_copy():
    c = kiln.Color(1, 2, 3)
    p = kiln.Parameter("c", c)
    c.r = 99
    assert p.value.r == 1 and p.default.r == 1


def test_json_round_trips_through_the_kind():
    p = kiln.Parameter("c", kiln.Color(10, 20, 30, 40))
    data = p._to_json()
    assert data == [10.0, 20.0, 30.0, 40.0]
    p.value = (0, 0, 0)
    p._from_json(data)
    assert p.value == kiln.Color(10, 20, 30, 40)


def test_a_picker_forgets_no_hue_when_the_colour_goes_grey():
    class Grey(Picker):
        def update(self):
            if kiln.get_frame_num() == 2:
                self.color.value = (255, 255, 255)  # white has no hue of its own

    app = Grey()
    # A click on the hue bar picks a hue but leaves white white; then the top right corner
    # of the square shows that hue at full saturation.
    run(app, open_picker() + click(3, LEFT + 60, HUE_Y), frames=6)
    assert app.color.value == kiln.Color(255, 255, 255, 255)
    run(app := Grey(), open_picker() + click(3, LEFT + 60, HUE_Y) + click(6, RIGHT, SQUARE[0]))
    pure = np.array([*colorsys.hsv_to_rgb(60 / 240, 1, 1)]) * 255
    assert channels(app.color.value)[:3] == pytest.approx(pure, abs=2)


def test_opening_grows_the_row_and_the_rows_below_move():
    class Watch(Picker):
        def setup(self):
            super().setup()
            self.heights = []

        def update(self):
            self.heights.append((self.gui._rows[0].height, self.gui.height))

    app = Watch()
    run(app, click(1, 100, ROW_Y) + click(5, 100, ROW_Y), frames=9)
    closed = app.heights[0]
    assert closed[0] == theme.ROW
    opened = app.heights[3]
    assert opened[0] == 24 + 4 + 96 + 8 + 10 + 8 + 10 + 4
    assert opened[1] == closed[1] + opened[0] - theme.ROW
    assert app.heights[-1] == closed


def test_opening_and_closing_leaves_the_colour_and_the_row_below_takes_its_clicks():
    app = Picker()
    # Open, close, then click the slider that is back where it was (y 64 + 24 + 4 + 12).
    run(app, open_picker() + click(3, 100, ROW_Y) + click(6, LEFT + 6, 64 + 24 + 4 + 12))
    assert app.color.value == ORANGE
    assert app.after.value < 0.1


def test_the_cursor_follows_the_part_under_the_pointer():
    app = Picker()
    run(app, open_picker(), frames=4)
    picker = app.gui._rows[0]
    assert picker.cursor_at(100, ROW_Y) == "hand"
    assert picker.cursor_at(100, 140) == "hand"  # the square
    assert picker.cursor_at(100, HUE_Y) == "resize"
    assert picker.cursor_at(100, ALPHA_Y) == "resize"


def test_works_in_a_folder_and_keys_by_path():
    class Folded(kiln.App):
        def setup(self):
            self.gui = kiln.Gui()
            with self.gui.folder("Flow"):
                self.color = self.gui.color("fill", ORANGE)
            self.top = self.gui.color("fill", (1, 2, 3))

    app = Folded()
    run(app, [(0, AWAY)], frames=2)
    assert set(app.gui._params) == {"Flow/fill", "fill"}
    assert app.color.path == "Flow/fill"
    with pytest.raises(ValueError, match="already has a control"):
        app.gui.color("fill", ORANGE)


def test_the_open_picker_adds_a_gradient_and_a_marks_segment_within_the_budget():
    from kiln.graphics.renderer import SDF, TEX, TMESH, Renderer2D

    kinds = []
    original = Renderer2D.end_overlay

    def end_overlay(r):
        kinds.append([seg[0] for seg in r.segments])
        original(r)

    Renderer2D.end_overlay = end_overlay
    try:
        run(Picker(), open_picker(3) + [(6, AWAY)], frames=9)
    finally:
        Renderer2D.end_overlay = original
    assert kinds[1] == [SDF, TEX]  # frame 1, closed: the same two segments as any panel
    assert kinds[-1] == [SDF, TMESH, SDF, TEX]
    assert len(kinds[-1]) <= theme.SEGMENT_BUDGET


def test_the_gradients_are_drawn_where_they_say():
    h = hsv(ORANGE)[0]
    pure = np.array([*colorsys.hsv_to_rgb(h, 1, 1)]) * 255
    shots = []
    run(Picker(), open_picker() + [(4, AWAY)], frames=8, on_frame=shots.append, with_gui=True)
    frame = shots[-1][..., :3].astype(float)

    def at(x, y):
        return frame[y, x]

    assert at(LEFT + 2, SQUARE[0] + 2) == pytest.approx((255, 255, 255), abs=14)
    assert at(RIGHT - 2, SQUARE[0] + 2) == pytest.approx(pure, abs=14)
    assert at(LEFT + 2, SQUARE[1] - 2) == pytest.approx((0, 0, 0), abs=14)
    assert at(RIGHT - 2, SQUARE[1] - 2) == pytest.approx((0, 0, 0), abs=14)
    # The hue bar's stops: red, green, blue at 0, 1/3 and 2/3 of its width.
    width = RIGHT - LEFT
    assert at(LEFT + 2, HUE_Y) == pytest.approx((255, 0, 0), abs=20)
    assert at(LEFT + width // 3, HUE_Y) == pytest.approx((0, 255, 0), abs=20)
    assert at(LEFT + 2 * width // 3, HUE_Y) == pytest.approx((0, 0, 255), abs=20)


def test_hiding_the_panel_ends_the_drag():
    app = Picker()
    run(app, open_picker() + [(3, MousePress(x=100, y=140))], frames=6)
    picker = app.gui._rows[0]
    assert picker.part == "square"
    app.gui.visible = False
    assert picker.part is None


class Counting(Picker):
    """Counts the frames it runs and the keys it hears: Esc quitting cuts the frames short."""

    def setup(self):
        super().setup()
        self.frames = 0
        self.keys = []

    def update(self):
        self.frames += 1

    def key_pressed(self, key):
        self.keys.append(key)


def esc(frame):
    return [(frame, KeyPress(Key.ESC)), (frame + 1, KeyRelease(Key.ESC))]


def test_esc_closes_an_open_picker_and_does_not_quit():
    app = Counting()
    run(app, open_picker() + esc(3), frames=10)
    assert not app.gui._rows[0].open
    assert app.frames == 10 and app.keys == []  # the window stayed open; the sketch heard nothing


def test_esc_with_no_picker_open_still_quits():
    app = Counting()
    run(app, open_picker() + click(3, 100, ROW_Y) + esc(6), frames=12)  # opened, then closed
    assert app.frames < 12


def test_esc_with_the_picker_closed_from_the_start_quits():
    app = Counting()
    run(app, esc(2), frames=10)
    assert app.frames < 10


def test_the_segment_budget_is_per_panel_with_a_picker_and_a_dropdown_open(monkeypatch):
    from kiln.graphics.renderer import Renderer2D

    kinds = []
    original = Renderer2D.end_overlay

    def end_overlay(r):
        kinds.append([seg[0] for seg in r.segments])
        original(r)

    monkeypatch.setattr(Renderer2D, "end_overlay", end_overlay)

    class Both(Picker):
        def setup(self):
            super().setup()
            self.pick = self.gui.choice("mode", ("a", "b", "c", "d", "e"))

    # Open the picker, then the dropdown below it (the picker grows the panel, so find the box).
    app = Both()
    run(app, open_picker() + [(4, AWAY)], frames=6)
    box = next(row for row in app.gui._rows if row.param.name == "mode")
    bx, by, bw, bh = box.rect
    run(Both(), open_picker() + click(4, bx + bw / 2, by + bh / 2) + [(7, AWAY)], frames=9)
    one_panel = kinds[-1]
    assert len(one_panel) == theme.SEGMENT_BUDGET + theme.POPUP_SEGMENTS == 6

    # A second panel with its own open picker adds its own segments: the bound is per panel.
    kinds.clear()

    class Two(Picker):
        def setup(self):
            super().setup()
            self.other = kiln.Gui("Other", x=290, y=16, width=100)
            self.other.color("tint", ORANGE)

    two = Two()
    events = open_picker() + click(3, 340, ROW_Y) + [(6, AWAY)]
    run(two, events, frames=9)
    assert all(row.open for gui in (two.gui, two.other) for row in gui._rows[:1])
    assert theme.SEGMENT_BUDGET < len(kinds[-1]) <= 2 * theme.SEGMENT_BUDGET
