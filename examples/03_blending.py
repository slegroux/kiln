"""Blend modes: a rainbow follows the mouse and mixes with what is behind it.

Ported from openFrameworks, MIT:
https://github.com/openframeworks/openFrameworks/tree/master/examples/graphics/blendingExample
Copyright (c) 2025 - openFrameworks Community; see NOTICE in this directory.

The original draws a rainbow image and TrueType text. This port predates
kiln.Image and kiln.Font, so the rainbow is drawn from rectangles and
the text is bitmap text.
Press 1 to 5 to switch between alpha, add, multiply, subtract and screen.

Run: uv run python examples/03_blending.py [--frames N]
"""

from _common import run_example

import kiln

MODES = {
    ord("1"): (kiln.Blend.ALPHA, "Alpha"),
    ord("2"): (kiln.Blend.ADD, "Add"),
    ord("3"): (kiln.Blend.MULTIPLY, "Multiply"),
    ord("4"): (kiln.Blend.SUBTRACT, "Subtract"),
    ord("5"): (kiln.Blend.SCREEN, "Screen"),
}


class BlendingExample(kiln.App):
    def setup(self):
        self.event_string = "Alpha"
        self.blend_mode = kiln.Blend.ALPHA
        kiln.background(50, 50, 50)

    def draw(self):
        kiln.blend(kiln.Blend.ALPHA)

        for text, x, y in [
            (self.event_string, 100, 200),
            ("Press 1 - 5 to switch blend modes", 100, 100),
        ]:
            kiln.fill("#ffffff")
            kiln.text(text, x - 2, y - 2, scale=3)
            kiln.fill(255, 122, 220)
            kiln.text(text, x, y, scale=3)

        kiln.fill(255, 255, 255, 255)
        kiln.blend(self.blend_mode)
        self.draw_rainbow(kiln.mouse.x, kiln.mouse.y)
        kiln.blend(kiln.Blend.REPLACE)

    def draw_rainbow(self, x, y):
        """Seven stripes of a 256 x 256 rainbow, standing in for rainbow.tiff."""
        kiln.stroke(None)
        for i in range(7):
            kiln.fill(kiln.Color.from_hsb(i * 36, 220, 255))
            kiln.rect(x, y + i * 36, 256, 36)

    def key_pressed(self, key):
        if key in MODES:
            self.blend_mode, self.event_string = MODES[key]


if __name__ == "__main__":
    run_example(BlendingExample(), 1024, 768, "blending example")
