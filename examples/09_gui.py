"""A panel of controls that shape a circle: a slider, a toggle, a button, a label and a folder.

Inspired by the openFrameworks guiExample, MIT:
https://github.com/openframeworks/openFrameworks/tree/master/examples/gui/guiExample
Copyright (c) 2025 - openFrameworks Community; see NOTICE in this directory.

The original builds an ofxPanel of sliders, toggles and a button that shape a circle.
``kiln.Gui`` draws itself on top of the sketch after ``draw``, so there is no
``gui.draw()``, and it keeps its own clicks: a click on the panel works a control, a
click anywhere else moves the circle.

Drag the radius slider (hold Shift for fine steps, double-click to reset). Flip the toggles,
press the button to centre the circle, fold the Rings folder. Hover a control for a tip.
Drag the header to move the panel, click its chevron to fold it, press Tab to hide it.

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
        self.halo = self.gui.toggle("halo", True, tip="soft rings around the circle")
        self.gui.button("centre", self.recentre, tip="put the circle back in the middle")
        self.fps = self.gui.label("frame rate")
        with self.gui.folder("Rings"):
            self.ring = self.gui.toggle("breathing ring", True)
            self.wobble = self.gui.slider("wobble", 6, 0, 24, tip="how far the ring breathes")
        self.recentre()

    def recentre(self):
        self.centre = (WIDTH * 0.58, HEIGHT / 2)

    def update(self):
        self.fps.value = f"{kiln.get_frame_rate():.0f}"

    def draw(self):
        kiln.background(*BG)
        x, y = self.centre
        r = self.radius.value
        # A soft halo of fading rings, then the circle.
        for i in range(12 if self.halo else 0, 0, -1):
            kiln.set_color(*EMBER, 6)
            kiln.draw_circle(x, y, r + i * 6)
        kiln.set_color(*EMBER)
        kiln.draw_circle(x, y, r)
        # A slow ring breathing around it.
        t = kiln.get_elapsed_time()
        if self.ring:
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
