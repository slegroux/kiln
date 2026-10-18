"""kiln.Gui.steps: the step grid.

The default panel sits at (16, 16), 260 wide: a grid row spans x 26..266 and starts at y 64.
Cells start at x 86, each 11 wide, and the first track's cells at y 68, each track 14 tall:
cell (track r, step c) is centred on (86 + 11 (c + 0.5), 68 + 14 (r + 0.5)).
"""

import functools

import numpy as np
import pytest
from _sketch import run_events
from conftest import raises_bad_type

import kiln
from kiln.testing import (
    KeyPress,
    MouseMove,
    MousePress,
    MouseRelease,
)

SIZE = (400, 300)
run = functools.partial(run_events, size=SIZE)
BG = (20, 24, 32)
AWAY = MouseMove(390, 290)
PATTERN = "x...X..x..x.X..."


def at(r, c):
    return 86 + 11 * (c + 0.5), 68 + 14 * (r + 0.5)


class Machine(kiln.App):
    start = None  # the starting rows; a run calls setup again, so state is set through it

    def setup(self):
        self.gui = kiln.Gui()
        self.grid = self.gui.steps("beat", ["kick", "snare", "hat"], value=self.start, tip="a beat")
        self.log = []

    def draw(self):
        kiln.background(*BG)

    def mouse_pressed(self, x, y, button):
        self.log.append((x, y))


def click(frame, r, c):
    x, y = at(r, c)
    return [(frame, MousePress(x=x, y=y)), (frame + 1, MouseRelease())]


@pytest.mark.gpu
def test_a_new_grid_is_all_off_and_a_kind_of_its_own():
    app = Machine()
    run(app, [(0, AWAY)], frames=2)
    assert app.grid.kind == "grid"
    assert app.grid.value == ((0,) * 16,) * 3 and app.grid.tracks == ("kick", "snare", "hat")
    assert len(app.grid) == 3 and app.grid[0] == (0,) * 16
    assert app.gui._rows[0].height == 3 * 14 + 8


@pytest.mark.gpu
def test_click_toggles_hit_and_shift_click_sets_accent():
    app = Machine()
    events = click(0, 0, 0) + click(2, 1, 3)  # kick 0 on; snare 3 on
    events += click(4, 0, 0)  # kick 0 off again
    events += [(6, KeyPress(kiln.Key.LEFT_SHIFT))] + [(f + 7, e) for f, e in click(0, 2, 5)]
    events += [(f + 7, e) for f, e in click(3, 2, 5)]  # shift-click an accent: off
    events += [(f + 7, e) for f, e in click(6, 2, 6)]  # accent on 6 stays
    run(app, events)
    grid = app.grid.value
    assert grid[0][0] == 0 and grid[1][3] == 1
    assert grid[2][5] == 0 and grid[2][6] == 2
    assert app.log == []  # the App never saw a press


@pytest.mark.gpu
def test_a_plain_click_on_an_accent_turns_it_off():
    app = Machine()
    app.start = [[2] + [0] * 15] + [[0] * 16] * 2
    run(app, click(0, 0, 0))
    assert app.grid[0][0] == 0


@pytest.mark.gpu
def test_a_drag_paints_the_pressed_value_across_cells_and_rows():
    app = Machine()
    x0, y0 = at(0, 2)
    x1, y1 = at(1, 7)
    events = [
        (0, MousePress(x=x0, y=y0)),
        (1, MouseMove(*at(0, 5))),
        (2, MouseMove(x1, y1)),
        (3, MouseRelease()),
    ]
    run(app, events)
    assert app.grid[0][:2] == (0, 0) and app.grid[0][2:6] == (1,) * 4  # the jump from 2 to 5 too
    assert app.grid[1][7] == 1 and app.grid[1][:5] == (0,) * 5  # across rows, on the diagonal
    assert app.grid[2] == (0,) * 16


@pytest.mark.gpu
def test_a_drag_that_began_on_a_hit_erases():
    app = Machine()
    app.start = [[1] * 16, [0] * 16, [0] * 16]
    x0, y0 = at(0, 4)
    run(app, [(0, MousePress(x=x0, y=y0)), (1, MouseMove(*at(0, 8))), (2, MouseRelease())])
    assert app.grid[0] == (1,) * 4 + (0,) * 5 + (1,) * 7


@pytest.mark.gpu
def test_a_double_click_on_a_name_clears_the_row(pinned_clock):
    app = Machine()
    app.start = [[1] * 16, [0] * 16, [1] * 16]
    y = 68 + 14 * 2.5
    run(
        app,
        [
            (0, MousePress(x=40, y=y)),
            (1, MouseRelease()),
            (3, MousePress(x=40, y=y)),
            (4, MouseRelease()),
        ],
    )
    assert app.grid.patterns["hat"] == "." * 16
    assert app.grid.patterns["kick"] == "x" * 16


@pytest.mark.gpu
def test_pattern_and_set_pattern_round_trip():
    app = Machine()
    run(app, [(0, AWAY)], frames=2)
    app.grid.patterns["snare"] = PATTERN
    assert app.grid.patterns["snare"] == PATTERN
    assert app.grid.patterns[1] == PATTERN
    assert app.grid[1] == (1, 0, 0, 0, 2, 0, 0, 1, 0, 0, 1, 0, 2, 0, 0, 0)
    app.grid.patterns[0] = "x... x... | X... ...."
    assert app.grid.patterns["kick"] == "x...x...X......."
    assert app.grid.patterns["hat"] == "." * 16
    for bad in ("x...", "x...x...x...x..?", PATTERN + "x"):
        with pytest.raises(ValueError, match="pattern"):
            app.grid.patterns["kick"] = bad
    with pytest.raises(KeyError, match="track"):
        app.grid.patterns["tom"]
    assert app.grid.patterns["kick"] == "x...x...X......."


@pytest.mark.gpu
def test_the_value_is_validated_and_immutable():
    app = Machine()
    run(app, [(0, AWAY)], frames=2)
    for bad in ([[0] * 16] * 2, [[0] * 15] * 3, [[3] * 16] * 3, [[0.5] * 16] * 3, 5):
        with pytest.raises((ValueError, TypeError)):
            app.grid.value = bad
    app.grid.value = [[1] * 16, [2] * 16, [0] * 16]
    assert isinstance(app.grid.value, tuple) and isinstance(app.grid.value[0], tuple)
    seen = []
    app.grid.on_change(seen.append)
    app.grid.value = app.grid.value
    assert seen == []
    app.grid.reset()
    assert app.grid.value == ((0,) * 16,) * 3 and len(seen) == 1


@pytest.mark.gpu
def test_a_preset_round_trips(tmp_path):
    app = Machine()
    run(app, [(0, AWAY)], frames=2)
    app.grid.patterns["kick"] = PATTERN
    path = tmp_path / "preset.json"
    app.gui.save(path)
    app.grid.reset()
    assert app.grid.patterns["kick"] == "." * 16
    app.gui.load(path)
    assert app.grid.patterns["kick"] == PATTERN and app.grid.kind == "grid"


@pytest.mark.gpu
@pytest.mark.kiln_messages
def test_steps_checks_its_arguments():
    class Check(kiln.App):
        def setup(self):
            check_arguments(kiln.Gui())

    run(Check(), [(0, AWAY)], frames=2)


def check_arguments(gui):
    with pytest.raises(TypeError):
        gui.steps("a", [])
    with pytest.raises(ValueError, match="different"):
        gui.steps("a", ["x", "x"])
    with pytest.raises(ValueError, match="at least 1"):
        gui.steps("a", ["x"], steps=0)
    with pytest.raises(ValueError, match="cells"):
        gui.steps("a", ["x"], 4, [[0, 1, 2]])
    with pytest.raises(ValueError, match="do not fit"):
        gui.steps("a", ["x"], steps=500)
    gui.steps("np", ["x"], steps=np.int64(8))
    g = gui.steps("a", ["x", "y"], 4, [[0, 1, 2, 0], [1, 1, 1, 1]])
    assert g.patterns["x"] == ".xX." and g.default == g.value
    with pytest.raises(ValueError, match="already has a control"):
        gui.steps("a", ["x"])
    for bad in ("2", 1.5, True):
        with raises_bad_type(TypeError, param="step"):
            g.playhead = bad
    g.playhead = 3
    assert g.playhead == 3
    g.playhead = None
    assert g.playhead is None


@pytest.mark.gpu
def test_the_cells_the_playhead_and_the_bar_lines_are_drawn(pinned_clock):
    class Play(Machine):
        def update(self):
            self.grid.playhead = 5

    shots = []
    app = Play()
    app.start = [[1, 2] + [0] * 14, [0] * 16, [0] * 16]  # kick: a hit at 0, an accent at 1
    run(app, [(0, AWAY)], frames=4, on_frame=shots.append, with_gui=True)
    frame = shots[-1]

    def px(r, c):
        x, y = at(r, c)
        return frame[int(y), int(x), :3].astype(int)

    hit, accent, rest, rest_play = px(0, 0), px(0, 1), px(1, 2), px(1, 5)
    assert hit[0] > 150 and hit[2] < 120  # accent colour: orange
    assert accent[0] > hit[0] and accent[2] > hit[2]  # brighter than a hit
    assert max(rest) < 90  # a rest is faint
    assert sum(rest_play) > sum(rest) + 20  # the playhead's column is lit
    assert sum(px(2, 5)) > sum(px(2, 4)) + 20 and sum(px(0, 5)) > sum(px(0, 6)) + 20
    bar_x = 86 + 11 * 4
    bar = frame[68 + 7, bar_x, :3].astype(int)
    gap = frame[68 + 7, bar_x - 5, :3].astype(int)  # beside it, under the previous cell
    assert sum(bar) > 0 and sum(gap) > 0


@pytest.mark.gpu
def test_a_grid_is_two_segments_within_the_budget(pinned_clock, monkeypatch):
    from kiln.graphics.renderer import SDF, TEX, Renderer2D

    kinds = []
    original = Renderer2D.end_overlay

    def end_overlay(r):
        kinds.append([seg[0] for seg in r.segments])
        original(r)

    monkeypatch.setattr(Renderer2D, "end_overlay", end_overlay)

    class Big(kiln.App):
        def setup(self):
            self.gui = kiln.Gui()
            self.grid = self.gui.steps("drums", [f"t{i}" for i in range(8)], 16)
            self.grid.playhead = 3

    run(Big(), [(0, AWAY)], frames=5)
    assert kinds[-1] == [SDF, TEX] and len(kinds[-1]) <= 4


@pytest.mark.gpu
def test_the_cursor_is_a_hand_over_cells_only():
    app = Machine()
    run(app, [(0, AWAY)], frames=2)
    row = app.gui._rows[0]
    assert row.cursor_at(*at(1, 4)) == "hand"
    assert row.cursor_at(40, 80) is None  # over a name
    assert row.cursor_at(*at(0, 0)) == "hand"


def test_on_change_returns_a_remover(pinned_clock):
    p = kiln.Parameter("x", 1.0)
    calls = []
    off = p.on_change(calls.append)
    p.value = 2.0
    off()
    off()  # twice: nothing
    p.value = 3.0
    assert calls == [2.0]


def test_removing_inside_a_listener_skips_nobody():
    p = kiln.Parameter("x", 1.0)
    log = []
    offs = []

    def first(v):
        log.append(("first", v))
        offs[0]()

    offs.append(p.on_change(first))
    p.on_change(lambda v: log.append(("second", v)))
    p.value = 2.0
    p.value = 3.0
    assert log == [("first", 2.0), ("second", 2.0), ("second", 3.0)]


def test_a_listener_is_removed_by_identity_not_equality():
    class Eq:
        def __eq__(self, other):
            return True

        __hash__ = None

        def __call__(self, v):
            pass

    a, b = Eq(), Eq()
    p = kiln.Parameter("x", 1.0)
    p.on_change(a)
    off_b = p.on_change(b)
    off_b()
    assert len(p._listeners) == 1 and p._listeners[0] is a
