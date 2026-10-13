"""Basic shapes: circles, rectangles, transparency and lines.

Ported from openFrameworks, MIT:
https://github.com/openframeworks/openFrameworks/tree/master/examples/graphics/graphicsExample
Copyright (c) 2025 - openFrameworks Community; see NOTICE in this directory.

Press 's' to toggle thick lines. (oF's 's' toggles anti-aliasing; Kiln shapes
are always anti-aliased, so the key switches the line width instead.)

Run: uv run python examples/01_graphics.py [--frames N]
"""

import math

from _common import run_example

import kiln


class GraphicsExample(kiln.App):
    def setup(self):
        self.counter = 0.0
        self.thick = False
        kiln.background(255, 255, 255)
        kiln.window.title = "graphics example"
        kiln.clock.target_fps = 60

    def update(self):
        # Slowly increment the counter.
        self.counter += 0.033

    def draw(self):
        # --- circles
        kiln.fill(255, 130, 0)
        radius = 50 + 10 * math.sin(self.counter)
        kiln.fill(255, 130, 0)
        kiln.stroke(None)
        kiln.circle(100, 400, radius)

        # Now just an outline.
        kiln.fill(None)
        kiln.stroke("#cccccc")
        kiln.circle(100, 400, 80)

        kiln.stroke("#000000")
        with kiln.style(fill="#000000"):
            kiln.text("circle", 75, 500)

        # --- rectangles
        kiln.stroke(None)
        for _ in range(200):
            kiln.fill(int(kiln.random(0, 255)), int(kiln.random(0, 255)), int(kiln.random(0, 255)))
            kiln.rect(
                kiln.random(250, 350),
                kiln.random(350, 450),
                kiln.random(10, 20),
                kiln.random(10, 20),
            )
        kiln.fill("#000000")
        kiln.text("rectangles", 275, 500)

        # --- transparency
        kiln.fill("#00ff33")
        kiln.rect(400, 350, 100, 100)
        # Alpha blending is on by default in Kiln; enabling it is harmless and mirrors the original.
        kiln.blend(kiln.Blend.ALPHA)
        kiln.fill(255, 0, 0, 127)  # red, 50% transparent
        kiln.rect(450, 430, 100, 33)
        kiln.fill(255, 0, 0, int(self.counter * 10.0) % 255)  # red, variable transparent
        kiln.rect(450, 370, 100, 33)
        kiln.blend(kiln.Blend.REPLACE)

        kiln.fill("#000000")
        kiln.text("transparency", 410, 500)

        # --- lines
        kiln.stroke(width=2 if self.thick else 1)
        kiln.fill("#ff0000")
        for i in range(20):
            kiln.line(600, 300 + i * 5, 800, 250 + i * 10)
        kiln.stroke(width=1)

        kiln.fill("#000000")
        kiln.text("lines\npress 's' to toggle thick lines", 600, 500)

    def key_pressed(self, key):
        if key == ord("s"):
            self.thick = not self.thick


if __name__ == "__main__":
    run_example(GraphicsExample(), 1024, 768, "graphics example")
