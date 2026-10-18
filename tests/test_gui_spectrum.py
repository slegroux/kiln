"""kiln.Gui spectrum and scope (kiln-gui-sound #2).

Both read a function once per drawn frame, are read-only and never capture input. Timed tests take
``pinned_clock`` (every frame lasts 1/60 s) so the peak caps hold and fall frame-exactly.
"""

import numpy as np
import pytest
from conftest import raises_bad_type

import kiln
from kiln import _state
from kiln.gui import theme, widgets
from kiln.testing import MouseMove, MousePress, MouseRelease, render_frames

pytestmark = pytest.mark.gpu

SIZE = (400, 300)


class Displays(kiln.App):
    """A spectrum over a scope; ``self.spectrum`` and ``self.wave`` are what they read."""

    spectrum = [1.0, 0.5, 0.0, 0.25]
    wave = [0.0, 1.0, -1.0, 0.0]
    kwargs = {"log": False}

    def setup(self):
        self.log = []
        self.reads = []
        self.gui = kiln.Gui("Displays")
        self.gui.spectrum("bands", self.read_spectrum, tip="a spectrum", **self.kwargs)
        self.gui.scope("wave", self.read_wave, tip="a scope")
        self.layer = _state.window.gui_layer

    def read_spectrum(self):
        self.reads.append(("spectrum", kiln.clock.frame))
        s = self.spectrum
        return s(kiln.clock.frame) if callable(s) else s

    def read_wave(self):
        self.reads.append(("scope", kiln.clock.frame))
        return self.wave

    def draw(self):
        kiln.background(20)

    def mouse_pressed(self, x, y, button):
        self.log.append(("pressed", x, y))

    def mouse_dragged(self, x, y, button):
        self.log.append(("dragged", x, y))

    def mouse_released(self, x, y, button):
        self.log.append(("released", x, y))


def run(app, events=(), frames=10, **kwargs):
    return render_frames(app, frames=frames, size=SIZE, events=list(events), **kwargs)


def rows(app):
    spectrum, scope = app.gui._rows
    return spectrum, scope


def well(row):
    x, y, w, h = row.rect
    gx, gy = x + theme.MONITOR_X, y + theme.GRAPH_INSET
    gw, gh = w - theme.MONITOR_X - theme.GRAPH_INSET, h - 2 * theme.GRAPH_INSET
    pad = theme.GRAPH_PAD
    return gx + pad, gy + pad, gw - 2 * pad, gh - 2 * pad  # the area bars and the wave use


def orange(frame, px, py):
    r, g, b = (int(c) for c in frame[int(py), int(px), :3])
    return r > 150 and b < 140 and r - b > 80


# --- spectrum --------------------------------------------------------------------------------


def test_bars_have_the_heights_of_the_array(pinned_clock):
    app = Displays()
    frame = run(app, with_gui=True)
    ix, iy, iw, ih = well(rows(app)[0])
    step = iw / 4
    bottom = iy + ih
    for i, level in enumerate(app.spectrum):
        cx = ix + (i + 0.5) * step
        top = bottom - level * ih
        if level > 0:
            assert orange(frame, cx, top + 2) and orange(frame, cx, bottom - 1)
        assert not orange(frame, cx, top - 6)  # above the bar and its cap
        if level < 1:
            assert not orange(frame, cx, bottom - ih)  # the top of the well
    # Bar 2 is 0: nothing orange at the bottom.
    assert not orange(frame, ix + 2.5 * step, bottom - 6)


def test_values_outside_the_range_clamp_and_nan_and_inf_read_as_zero(pinned_clock):
    app = Displays()
    app.spectrum = np.array([7.0, -3.0, np.nan, np.inf, -np.inf, 0.5])
    app.wave = np.array([5.0, -5.0, np.nan, np.inf, -np.inf, 0.25])
    run(app, frames=3)
    spectrum, scope = rows(app)
    assert list(spectrum.levels) == [1.0, 0.0, 0.0, 0.0, 0.0, 0.5]
    assert list(scope.samples) == [1.0, -1.0, 0.0, 0.0, 0.0, 0.25]
    assert np.isfinite(spectrum.peaks).all()


def test_an_empty_array_draws_nothing_and_does_not_raise(pinned_clock):
    app = Displays()
    app.spectrum = []
    app.wave = []
    run(app, frames=4, with_gui=True)
    spectrum, scope = rows(app)
    assert len(spectrum.levels) == 0 and len(scope.samples) == 0


def test_bands_group_the_input_by_the_largest_value(pinned_clock):
    app = Displays()
    app.spectrum = [0.1, 0.9, 0.2, 0.3, 0.8, 0.0, 0.4, 0.5]
    app.kwargs = {"bands": 4, "log": False}
    run(app, frames=2)
    assert list(rows(app)[0].levels) == [0.9, 0.3, 0.8, 0.5]
    # More bands than values repeats values; the bar count is what was asked for.
    app = Displays()
    app.spectrum = [0.2, 0.6]
    app.kwargs = {"bands": 6, "log": False}
    run(app, frames=2)
    assert list(rows(app)[0].levels) == [0.2, 0.2, 0.2, 0.6, 0.6, 0.6]


def test_log_gives_the_bass_more_bars_and_the_treble_fewer(pinned_clock):
    app = Displays()
    app.spectrum = [1.0] + [0.0] * 63  # only the lowest bin is loud
    app.kwargs = {"bands": 16, "log": True}
    run(app, frames=2)
    log_bars = int((rows(app)[0].levels > 0).sum())
    app = Displays()
    app.spectrum = [1.0] + [0.0] * 63
    app.kwargs = {"bands": 16, "log": False}
    run(app, frames=2)
    assert int((rows(app)[0].levels > 0).sum()) == 1
    assert log_bars > 1
    # And a loud treble bin lights one bar only, the last.
    app = Displays()
    app.spectrum = [0.0] * 63 + [1.0]
    app.kwargs = {"bands": 16, "log": True}
    run(app, frames=2)
    levels = rows(app)[0].levels
    assert list(np.flatnonzero(levels)) == [15]


def test_as_many_bars_as_values_are_drawn_as_given_whatever_log_says(pinned_clock):
    ramp = [(i + 1) / 64 for i in range(64)]
    for kwargs in ({}, {"log": True}, {"bands": 64, "log": True}, {"bands": 64, "log": False}):
        app = Displays()
        app.spectrum = ramp
        app.kwargs = kwargs
        run(app, frames=2)
        levels = rows(app)[0].levels
        assert list(levels) == ramp, kwargs
        assert len(set(levels)) == 64


def test_log_reduces_a_longer_linear_input_to_log_grouped_bars(pinned_clock):
    ramp = [(i + 1) / 512 for i in range(512)]
    got = {}
    for log in (True, False):
        app = Displays()
        app.spectrum = ramp
        app.kwargs = {"bands": 64, "log": log}
        run(app, frames=2)
        got[log] = rows(app)[0].levels
    assert len(got[True]) == len(got[False]) == 64
    assert got[False][0] == pytest.approx(8 / 512)  # even groups of 8 bins
    assert got[True][0] <= 2 / 512 and got[True][32] < 0.1 < got[False][32]
    assert got[True][-1] == 1.0 and np.all(np.diff(got[True]) >= 0)


def test_peak_caps_hold_then_fall_on_the_frame_clock(pinned_clock):
    app = Displays()
    hold = int(round(theme.SPECTRUM_HOLD * 60))
    app.spectrum = lambda frame: [1.0, 0.2] if frame == 0 else [0.0, 0.2]
    peaks = []
    run(app, frames=hold + 80, on_frame=lambda _: peaks.append(rows(app)[0].peaks.copy()))
    assert peaks[0][0] == 1.0 and peaks[hold - 2][0] == 1.0  # still held
    fall = theme.SPECTRUM_FALL / 60
    later = [p[0] for p in peaks[hold + 5 : hold + 10]]
    assert all(a > b for a, b in zip(later, later[1:], strict=False))
    assert later[0] - later[1] == pytest.approx(fall)
    assert peaks[-1][0] < 1.0 and peaks[-1][0] == pytest.approx(
        max(0.0, 1.0 - fall * (len(peaks) - hold)), abs=0.05
    )
    assert all(
        p[1] == pytest.approx(0.2) for p in peaks
    )  # a bar that never drops keeps its cap on it


def test_a_higher_bar_takes_the_cap_at_once(pinned_clock):
    app = Displays()
    app.spectrum = lambda frame: [0.3] if frame < 10 else [0.8]
    peaks = []
    run(app, frames=14, on_frame=lambda _: peaks.append(float(rows(app)[0].peaks[0])))
    assert peaks[9] == pytest.approx(0.3) and peaks[10] == pytest.approx(0.8)


def test_bars_and_caps_are_one_bulk_call_each(pinned_clock, monkeypatch):
    calls = []
    original = widgets.rects

    def counting(xy, size, color=None):
        calls.append(len(xy))
        original(xy, size, color)

    monkeypatch.setattr(widgets, "rects", counting)
    app = Displays()
    app.spectrum = list(np.linspace(0, 1, 64))
    app.kwargs = {}
    run(app, frames=5)
    assert calls == [64] * 10  # bars then caps, once per drawn frame


# --- scope -----------------------------------------------------------------------------------


def test_the_scope_is_one_draw_lines_call_however_long_the_wave(pinned_clock, monkeypatch):
    calls = []
    original = widgets.lines

    def counting(p1, p2, color=None):
        calls.append(len(p1))
        original(p1, p2, color)

    monkeypatch.setattr(widgets, "lines", counting)
    app = Displays()
    app.wave = np.sin(np.linspace(0, 20, 1024))
    run(app, frames=6)
    assert calls == [1023] * 6


def test_the_scope_draws_the_wave_over_a_centre_line(pinned_clock):
    app = Displays()
    app.wave = np.where(np.arange(64) < 32, 1.0, -1.0)  # high on the left half, low on the right
    frame = run(app, with_gui=True)
    ix, iy, iw, ih = well(rows(app)[1])
    mid = iy + ih / 2
    assert orange(frame, ix + iw * 0.25, mid - ih / 2)  # up there on the left
    assert not orange(frame, ix + iw * 0.25, mid + ih / 2)
    assert orange(frame, ix + iw * 0.75, mid + ih / 2)  # down there on the right
    assert not orange(frame, ix + iw * 0.75, mid - ih / 2)
    # The centre line is a faint grey: lighter than the well, never the accent.
    centre = frame[int(mid), int(ix + iw * 0.5 - 20), :3].astype(int)
    well_ink = frame[int(mid) - 12, int(ix + iw * 0.5 - 20), :3].astype(int)
    assert centre.sum() > well_ink.sum() and not orange(frame, ix + iw * 0.5 - 20, mid)


def test_a_scope_of_one_sample_or_none_draws_the_centre_line_only(pinned_clock, monkeypatch):
    calls = []
    monkeypatch.setattr(widgets, "lines", lambda *a, **k: calls.append(1))
    for wave in ([], [0.5]):
        app = Displays()
        app.wave = wave
        run(app, frames=3)
    assert calls == []


# --- both ------------------------------------------------------------------------------------


def test_each_reads_once_per_frame_and_a_folded_one_is_not_read(pinned_clock):
    app = Displays()
    run(app, frames=8)
    assert sorted(app.reads) == sorted(
        [(name, f) for f in range(8) for name in ("spectrum", "scope")]
    )

    class Folded(Displays):
        def setup(self):
            self.log, self.reads = [], []
            self.gui = kiln.Gui("Folded")
            with self.gui.folder("Watch", collapsed=True):
                self.gui.spectrum("bands", self.read_spectrum)
                self.gui.scope("wave", self.read_wave)

    app = Folded()
    run(app, frames=6)
    assert app.reads == []


def test_the_rows_are_taller_than_a_slider_and_fit_the_theme(pinned_clock):
    app = Displays()
    run(app, frames=2)
    for row in rows(app):
        assert row.height == theme.DISPLAY_ROW > theme.ROW
        assert row.rect[3] == theme.DISPLAY_ROW


def test_a_press_on_either_never_reaches_the_app_and_captures_nothing(pinned_clock):
    app = Displays()
    run(app, frames=2)
    first, second = (int(r.rect[1] + r.rect[3] / 2) for r in rows(app))
    events = [
        (1, MousePress(x=150, y=first)),
        (2, MouseMove(180, first + 3)),
        (3, MouseRelease()),
        (5, MousePress(x=150, y=second)),
        (6, MouseMove(180, second + 3)),
        (7, MouseRelease()),
        (9, MousePress(x=380, y=290)),  # off the panel: the App's
        (10, MouseRelease()),
    ]
    app = Displays()
    run(app, events, frames=14)
    assert app.log == [("pressed", 380, 290), ("released", 380, 290)]
    assert app.gui._active is None and app.layer._captured is None


def test_they_take_no_input_and_save_nothing(pinned_clock, tmp_path):
    app = Displays()
    run(app, frames=2)
    for row in rows(app):
        assert row.parameters() == () and row.cursor is None and row.saved is False
    assert app.gui._params == {}
    app.gui.save(tmp_path / "p.json")
    assert (tmp_path / "p.json").read_text().strip() == "{}"


def test_the_panel_stays_inside_the_segment_budget_with_and_without_a_tip(
    pinned_clock, monkeypatch
):
    from kiln.graphics.renderer import SDF, TEX, Renderer2D

    kinds = []
    original = Renderer2D.end_overlay

    def end_overlay(r):
        kinds.append([seg[0] for seg in r.segments])
        original(r)

    monkeypatch.setattr(Renderer2D, "end_overlay", end_overlay)
    app = Displays()
    run(app, frames=5)
    assert kinds[-1] == [SDF, TEX]  # bars, caps, wave, rows and text: two draws
    row = rows(app)[0]
    hover = MouseMove(int(row.rect[0] + 100), int(row.rect[1] + 20))
    kinds.clear()
    run(Displays(), [(1, hover)], frames=90)
    assert len(kinds[-1]) <= 4  # the tooltip adds its own two


@pytest.mark.kiln_messages
def test_bad_arguments_raise():
    class Bad(kiln.App):
        def setup(self):
            self.gui = kiln.Gui("Bad")

    app = Bad()
    render_frames(app, frames=1, size=SIZE)
    with raises_bad_type(TypeError, match="callable", param="fn"):
        app.gui.spectrum("s", 0.5)
    with raises_bad_type(TypeError, match="callable", param="fn"):
        app.gui.scope("s", [0.0])
    with pytest.raises(ValueError, match="at least 1"):
        app.gui.spectrum("s", lambda: [0.0], bands=0)
    with raises_bad_type(TypeError, match="int", param="bands"):
        app.gui.spectrum("s", lambda: [0.0], bands=2.5)
