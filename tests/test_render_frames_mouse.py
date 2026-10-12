"""render_frames starts the mouse outside the window, whatever the real pointer does.

Before, a scripted run seeded the mouse from the real cursor: with the pointer resting
where the hidden window's panel sits, a row was hovered, a tooltip opened after 0.6 s
and the panel drew two more segments.
"""

import glfw
import pytest

import kiln
from kiln.graphics.renderer import SDF, TEX, Renderer2D
from kiln.testing import MouseMove, render_frames

pytestmark = pytest.mark.gpu

OVER_THE_FIRST_ROW = (60.0, 70.0)  # inside a default panel's first row


class Probe(kiln.App):
    def setup(self):
        self.gui = kiln.Gui("Probe")
        self.gui.graph("signal", lambda: 0.5, 0, 1, tip="a graph")
        self.seen = []

    def update(self):
        self.seen.append((self.mouse_x, self.mouse_y))


def test_the_mouse_starts_outside_the_window_whatever_the_real_pointer(monkeypatch):
    monkeypatch.setattr(glfw, "get_cursor_pos", lambda handle: OVER_THE_FIRST_ROW)
    app = Probe()
    render_frames(app, frames=3, size=(300, 200))
    assert app.seen == [(-1.0, -1.0)] * 3


def test_a_scripted_move_still_moves_the_mouse(monkeypatch):
    monkeypatch.setattr(glfw, "get_cursor_pos", lambda handle: OVER_THE_FIRST_ROW)
    app = Probe()
    render_frames(app, frames=3, size=(300, 200), events=[(1, MouseMove(10, 20))])
    assert app.seen[0] == (-1.0, -1.0)
    assert app.seen[2] == (10.0, 20.0)


def test_no_tooltip_opens_under_a_resting_real_pointer(pinned_clock, monkeypatch):
    monkeypatch.setattr(glfw, "get_cursor_pos", lambda handle: OVER_THE_FIRST_ROW)
    kinds = []
    original = Renderer2D.end_overlay

    def end_overlay(r):
        kinds.append([seg[0] for seg in r.segments])
        original(r)

    monkeypatch.setattr(Renderer2D, "end_overlay", end_overlay)
    render_frames(Probe(), frames=130, size=(300, 200))  # past the 0.6 s tooltip delay
    assert kinds[-1] == [SDF, TEX]
