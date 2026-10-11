"""A panel of controls that shape a circle: the openFrameworks guiExample with Kiln's Gui.

Inspired by the openFrameworks guiExample, MIT:
https://github.com/openframeworks/openFrameworks/tree/master/examples/gui/guiExample
Copyright (c) 2025 - openFrameworks Community; see NOTICE in this directory.

The original builds an ofxPanel of a radius slider, a colour slider, a circle-resolution slider,
a "two circles" toggle, a button and a screen-size label. This port keeps all of them and uses
Kiln's own controls where oF used its own: a colour picker (an HSV square) for the colour, and a
folder for the rings. Kiln draws a circle as a distance field, so it has no segment count;
"resolution" here is the number of sides of the polygon the circle is drawn as, which is what
the slider shows in oF too: three sides is a triangle, ninety is a circle.

``kiln.Gui`` draws itself on top of the sketch after ``draw``, so there is no ``gui.draw()``, and
it keeps its own clicks: a click on the panel works a control, a click anywhere else moves the
circle.

Drag the radius slider (hold Shift for fine steps, double-click to reset). Pick a colour, take the
resolution down to 3, flip "filled" and "two circles", press "centre" to bring the circle back,
fold the Rings folder. Hover a control for a tip. Drag the header to move the panel, click its
chevron to fold it, press Tab to hide it.

Run: uv run python examples/09_gui.py [--frames N]
"""

import math

from _common import run_example

import kiln

WIDTH, HEIGHT = 1024, 768
BG = (11, 11, 16)
EMBER = (255, 122, 69)


class GuiExample(kiln.App):
    def setup(self):
        kiln.set_frame_rate(60)
        self.gui = kiln.Gui("Circle")
        self.radius = self.gui.slider("radius", 140.0, 10.0, 300.0, tip="the circle's size")
        self.color = self.gui.color("color", kiln.Color(*EMBER), tip="click to pick a colour")
        self.resolution = self.gui.slider(
            "resolution", 40, 3, 90, tip="how many sides the circle is drawn with"
        )
        self.filled = self.gui.toggle("filled", True, tip="a disc, or only its outline")
        self.two = self.gui.toggle("two circles", False, tip="a second, fainter circle")
        self.gui.button("centre", self.recentre, tip="put the circle back in the middle")
        self.gui.label("screen size", f"{WIDTH} x {HEIGHT}")
        self.fps = self.gui.label("frame rate")
        with self.gui.folder("Rings"):
            self.halo = self.gui.toggle("soft halo", True, tip="fading rings around the circle")
            self.ring = self.gui.toggle("breathing ring", True)
            self.wobble = self.gui.slider("wobble", 6, 0, 24, tip="how far the ring breathes")
        self.recentre()

    def recentre(self):
        self.centre = (WIDTH * 0.58, HEIGHT / 2)

    def update(self):
        self.fps.value = f"{kiln.get_frame_rate():.0f}"

    def polygon(self, x, y, r):
        """A circle at (x, y) drawn with ``resolution`` sides, its first corner on top."""
        kiln.begin_shape()
        for i in range(self.resolution):
            a = i / self.resolution * math.tau - math.pi / 2
            kiln.vertex(x + r * math.cos(a), y + r * math.sin(a))
        kiln.end_shape(close=True)

    def draw(self):
        kiln.background(*BG)
        x, y = self.centre
        r = self.radius.value
        # A soft halo of fading rings, then the circle itself.
        for i in range(12 if self.halo else 0, 0, -1):
            kiln.set_color(self.color, 6)
            kiln.draw_circle(x, y, r + i * 6)
        if self.two:
            kiln.set_color(self.color, 90)
            self.polygon(x + r * 0.9, y - r * 0.35, r * 0.6)
        kiln.set_color(self.color)
        if not self.filled:
            kiln.no_fill()
            kiln.set_line_width(3)
        self.polygon(x, y, r)
        kiln.fill()
        # A slow ring breathing around it.
        if self.ring:
            t = kiln.get_elapsed_time()
            kiln.no_fill()
            kiln.set_line_width(1.5)
            kiln.set_color(255, 255, 255, 60)
            kiln.draw_circle(x, y, r + 24 + self.wobble * math.sin(t * 2))
            kiln.fill()

    def mouse_pressed(self, x, y, button):
        # Only clicks outside the panel get here.
        self.centre = (x, y)


if __name__ == "__main__":
    run_example(GuiExample(), WIDTH, HEIGHT, "gui example")
