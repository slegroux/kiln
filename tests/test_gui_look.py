"""The look sign-off: the drag marker hides under text, and slider ``format=``."""

import numpy as np
import pytest
from conftest import raises_bad_type

import kiln
from kiln.gui import theme
from kiln.testing import MouseMove, MousePress, render_frames

pytestmark = pytest.mark.gpu

SIZE = (300, 120)
RATIO = 2
ROW_X0, ROW_W, ROW_Y = 26, 240, 76 - 12  # the first row of a default panel is y 64..88


class One(kiln.App):
    def setup(self):
        self.gui = kiln.Gui("Look")
        self.amount = self.gui.slider("amount", 0.5, 0.0, 1.0, format=self.format)

    format = None

    def draw(self):
        kiln.background(20, 24, 32)


def drag_render(fraction, pinned_clock, hide_marker=False, monkeypatch=None):
    """The panel mid-drag with the slider at ``fraction``, as pixels."""
    if hide_marker:
        monkeypatch.setattr(theme, "DRAG_MARKER", (255, 255, 255, 0))
    x = ROW_X0 + ROW_W * fraction
    events = [(1, MousePress(x=x, y=ROW_Y + 12)), (2, MouseMove(x, ROW_Y + 12))]
    return render_frames(
        One(), frames=12, size=SIZE, pixel_ratio=RATIO, events=events, with_gui=True
    ).astype(int)


def box(pixels, x0, x1):
    """The pixels of the row between points x0 and x1, over the cap height of its text."""
    cy = ROW_Y + 12
    return pixels[(cy - 6) * RATIO : (cy + 6) * RATIO, x0 * RATIO : x1 * RATIO]


def test_the_drag_marker_hides_inside_the_label(pinned_clock, monkeypatch):
    # The marker sits at x ~ 52..54, inside "amount" (which starts at x 36).
    f = 0.11
    with_marker = drag_render(f, pinned_clock)
    without = drag_render(f, pinned_clock, hide_marker=True, monkeypatch=monkeypatch)
    assert np.array_equal(box(with_marker, 36, 70), box(without, 36, 70))


def test_the_drag_marker_still_shows_in_the_clear(pinned_clock, monkeypatch):
    f = 0.5  # x = 146: between the label and the value
    with_marker = drag_render(f, pinned_clock)
    without = drag_render(f, pinned_clock, hide_marker=True, monkeypatch=monkeypatch)
    assert np.abs(box(with_marker, 140, 150) - box(without, 140, 150)).max() > 100


def shown(value_format, value=0.5):
    """The text a slider shows, from the slider itself."""
    out = {}

    class Probe(One):
        format = value_format

        def draw(self):
            out["text"] = self.gui._rows[0]
            self.gui._layout()
            self.gui._rows[0].draw_shapes(self.gui._layer.fonts, (255, 0, 0), False)

    render_frames(Probe(), size=SIZE)
    return out["text"]._value_text


def test_the_automatic_display_has_decimals_from_the_range():
    assert shown(None) == "0.50"


@pytest.mark.parametrize(
    "pattern, text", [("{:.3f}", "0.500"), ("{:.0%}", "50%"), ("{:.1f} px", "0.5 px")]
)
def test_format_overrides_the_display(pattern, text):
    assert shown(pattern) == text


def test_format_applies_to_an_int_slider_too():
    gui_text = {}

    class Ints(kiln.App):
        def setup(self):
            self.gui = kiln.Gui("Ints")
            self.n = self.gui.slider("n", 1500, 0, 3000, format="{:,} px")

        def draw(self):
            self.gui._layout()
            row = self.gui._rows[0]
            row.draw_shapes(self.gui._layer.fonts, (255, 0, 0), False)
            gui_text["t"] = row._value_text

    render_frames(Ints(), size=SIZE)
    assert gui_text["t"] == "1,500 px"


@pytest.mark.kiln_messages
@pytest.mark.parametrize("bad", ["{:q}", "{", "{0}{1}", 3])
def test_a_bad_format_is_rejected_when_the_slider_is_made(bad):
    class Bad(kiln.App):
        def setup(self):
            self.gui = kiln.Gui("Bad")
            with raises_bad_type((ValueError, TypeError), param="format"):
                self.gui.slider("n", 0.5, 0.0, 1.0, format=bad)

    render_frames(Bad(), size=SIZE)
