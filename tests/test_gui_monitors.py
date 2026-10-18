"""kiln.Gui monitors: graph and meter.

Both read a function once per frame, are read-only, and never capture input. Timed tests take
``pinned_clock`` (every frame lasts 1/60 s) so the peak hold and fall are frame-exact.
"""

import pytest
from conftest import raises_bad_type

import kiln
from kiln import _state
from kiln.gui import theme, widgets
from kiln.testing import MouseMove, MousePress, MouseRelease, render_frames

pytestmark = pytest.mark.gpu

SIZE = (400, 300)
X = 100
GRAPH_Y, METER_Y = 90, 134  # the graph row spans y 64..118, the meter row 122..146


class Monitors(kiln.App):
    """A graph over a meter, driven by ``self.signal`` (a list indexed by frame, or a number)."""

    signal = 0.5

    def setup(self):
        self.log = []
        self.reads = []
        self.gui = kiln.Gui("Monitors")
        self.gui.graph("signal", self.read, 0, 1, tip="a graph")
        self.gui.meter("level", self.read, tip="a meter")
        self.layer = _state.window.gui_layer

    def read(self):
        self.reads.append(kiln.clock.frame)
        s = self.signal
        return s[min(kiln.clock.frame, len(s) - 1)] if isinstance(s, list) else s

    def draw(self):
        kiln.background(20)

    def mouse_pressed(self, x, y, button):
        self.log.append(("pressed", x, y))

    def mouse_dragged(self, x, y, button):
        self.log.append(("dragged", x, y))

    def mouse_released(self, x, y, button):
        self.log.append(("released", x, y))


def run(app, events=(), frames=30, **kwargs):
    return render_frames(app, frames=frames, size=SIZE, events=list(events), **kwargs)


def rows(app):
    graph, meter = app.gui._rows
    return graph, meter


# --- graph -----------------------------------------------------------------------------------


def test_the_graph_reads_once_per_frame_and_keeps_a_bounded_history(pinned_clock):
    app = Monitors()
    frames = theme.GRAPH_HISTORY * 2 + 10
    run(app, frames=frames)
    graph, _ = rows(app)
    assert len(graph.history) == theme.GRAPH_HISTORY == graph.history.maxlen
    # The graph and the meter each read once per frame: never twice.
    assert sorted(app.reads) == [f for f in range(frames) for _ in (0, 1)]


def test_the_graph_clamps_values_outside_min_and_max_but_shows_the_real_one(pinned_clock):
    app = Monitors()
    app.signal = [-5.0, 0.25, 7.0, 7.0]
    run(app, frames=4)
    graph, _ = rows(app)
    assert list(graph.history) == [0.0, 0.25, 1.0, 1.0]
    assert graph.current == 7.0
    assert graph._text == "7.00"


def test_a_nan_reads_as_the_minimum(pinned_clock):
    app = Monitors()
    app.signal = float("nan")
    run(app, frames=3)
    graph, meter = rows(app)
    assert list(graph.history) == [0.0, 0.0, 0.0] and meter.level == 0.0


def test_the_graph_line_is_one_bulk_call_however_long_the_history(pinned_clock, monkeypatch):
    calls = []
    original = widgets.lines

    def counting(p1, p2, color=None):
        calls.append(len(p1))
        original(p1, p2, color)

    monkeypatch.setattr(widgets, "lines", counting)
    app = Monitors()
    app.signal = [i % 7 / 7 for i in range(400)]
    run(app, frames=300)
    # One call per drawn frame once there is a line (two points), carrying all its segments.
    assert len(calls) == 299
    assert calls[-1] == theme.GRAPH_HISTORY - 1


def test_the_line_sits_inside_its_well_and_the_newest_value_is_at_the_right(pinned_clock):
    app = Monitors()
    app.signal = [0.0] * 119 + [1.0]
    frame = run(app, frames=120, with_gui=True)
    x, y, w, h = rows(app)[0].rect
    gx, gy = x + theme.MONITOR_X, y + theme.GRAPH_INSET
    gw, gh = w - theme.MONITOR_X - theme.GRAPH_INSET, h - 2 * theme.GRAPH_INSET

    def orange(px, py):  # the accent line's pixel, not the grey well
        r, g, b = (int(c) for c in frame[int(py), int(px), :3])
        return r > 150 and b < 140 and r - b > 80

    # Flat at the bottom, then a rise at the right edge.
    assert orange(gx + gw / 2, gy + gh - theme.GRAPH_PAD - 1)
    assert not orange(gx + gw / 2, gy + gh / 2)
    assert any(orange(gx + gw - 4, gy + k) for k in range(2, int(gh) - 2))


def test_the_graph_alone_is_inside_the_segment_budget(pinned_clock, monkeypatch):
    from kiln.graphics.renderer import SDF, TEX, Renderer2D

    kinds = []
    original = Renderer2D.end_overlay

    def end_overlay(r):
        kinds.append([seg[0] for seg in r.segments])
        original(r)

    monkeypatch.setattr(Renderer2D, "end_overlay", end_overlay)
    run(Monitors(), frames=130)
    assert kinds[-1] == [SDF, TEX]  # graph, meter and their text: still two draws


# --- meter -----------------------------------------------------------------------------------


def test_the_meter_clamps_and_its_peak_holds_then_decays_on_the_frame_clock(pinned_clock):
    app = Monitors()
    hold = int(theme.METER_HOLD * 60)
    app.signal = [0.0, 0.9, 5.0] + [0.2] * 200  # 5.0 clamps to 1.0
    peaks, levels = [], []
    run(
        app,
        frames=203,
        on_frame=lambda _: (peaks.append(rows(app)[1].peak), levels.append(rows(app)[1].level)),
    )
    assert levels[2] == 1.0 and peaks[2] == 1.0
    assert peaks[3 + hold - 3] == 1.0  # still held
    # After the hold the peak falls METER_FALL per second, frame by frame, toward the level.
    fall = theme.METER_FALL / 60
    later = peaks[3 + hold + 10 : 3 + hold + 15]
    assert all(a > b for a, b in zip(later, later[1:], strict=False))
    assert later[0] - later[1] == pytest.approx(fall)
    assert peaks[-1] == pytest.approx(0.2)  # and it comes to rest on the level


def test_a_higher_level_takes_the_peak_at_once_and_restarts_the_hold(pinned_clock):
    app = Monitors()
    app.signal = [0.9] + [0.3] * 40 + [0.6] * 100
    peaks = []
    run(app, frames=60, on_frame=lambda _: peaks.append(rows(app)[1].peak))
    assert peaks[0] == 0.9 and peaks[40] == 0.9  # inside the 0.8 s hold
    app = Monitors()
    app.signal = [0.5] * 20 + [0.6] * 100  # a rise during the hold
    peaks = []
    run(app, frames=60, on_frame=lambda _: peaks.append(rows(app)[1].peak))
    assert peaks[19] == 0.5 and peaks[20] == 0.6 and peaks[60 - 1] == 0.6


def test_lit_segments_follow_the_level(pinned_clock):
    def lit(level):
        app = Monitors()
        app.signal = level
        frame = run(app, frames=4, with_gui=True)
        x, y, w, h = rows(app)[1].rect
        mw = w - theme.MONITOR_X - theme.GRAPH_INSET
        step, cy = mw / theme.METER_SEGMENTS, int(y + h / 2)
        bright = [
            int(frame[cy, int(x + theme.MONITOR_X + (i + 0.5) * step), :3].max())
            for i in range(theme.METER_SEGMENTS)
        ]
        return sum(b > 120 for b in bright)

    assert lit(0.0) == 0
    assert lit(0.5) == pytest.approx(12, abs=1)
    assert lit(1.0) == theme.METER_SEGMENTS
    assert lit(7.0) == theme.METER_SEGMENTS  # clamped


# --- read-only -------------------------------------------------------------------------------


def test_a_press_on_a_monitor_never_reaches_the_app_and_captures_nothing(pinned_clock):
    app = Monitors()
    events = [
        (1, MousePress(x=X, y=GRAPH_Y)),
        (2, MouseMove(X + 30, GRAPH_Y)),
        (3, MouseRelease()),
        (5, MousePress(x=X, y=METER_Y)),
        (6, MouseMove(X + 30, METER_Y + 5)),
        (7, MouseRelease()),
        (9, MousePress(x=380, y=280)),  # off the panel: the App's
        (10, MouseRelease()),
    ]
    run(app, events, frames=14)
    assert app.log == [("pressed", 380, 280), ("released", 380, 280)]
    assert app.gui._active is None and app.layer._captured is None


def test_monitors_take_no_input_and_save_nothing(pinned_clock, tmp_path):
    app = Monitors()
    run(app, frames=2)
    for row in rows(app):
        assert row.parameters() == () and row.cursor is None and row.saved is False
    assert app.gui._params == {}
    app.gui.save(tmp_path / "p.json")
    assert (tmp_path / "p.json").read_text().strip() == "{}"


def test_a_folded_monitor_is_not_drawn_so_not_read(pinned_clock):
    class Folded(Monitors):
        def setup(self):
            self.reads = []
            self.gui = kiln.Gui("Folded")
            with self.gui.folder("Watch", collapsed=True):
                self.gui.graph("signal", self.read, 0, 1)

    app = Folded()
    run(app, frames=10)
    assert app.reads == []  # not drawn, so not read


@pytest.mark.kiln_messages
def test_bad_arguments_raise():
    class Bad(kiln.App):
        def setup(self):
            self.gui = kiln.Gui("Bad")

    app = Bad()
    render_frames(app, frames=1, size=SIZE)
    with pytest.raises(ValueError, match="less than"):
        app.gui.graph("g", lambda: 0, 1, 1)
    with raises_bad_type(TypeError, match="callable", param="fn"):
        app.gui.graph("g", 3, 0, 1)
    with raises_bad_type(TypeError, match="callable", param="fn"):
        app.gui.meter("m", 0.5)
    with raises_bad_type(TypeError, match="numbers", param="min"):
        app.gui.graph("g", lambda: 0, "a", 1)
