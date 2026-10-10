"""Blend modes: a rainbow follows the mouse and mixes with what is behind it.

Ported from openFrameworks, MIT:
https://github.com/openframeworks/openFrameworks/tree/master/examples/graphics/blendingExample
Copyright (c) 2025 - openFrameworks Community; see NOTICE in this directory.

The original draws a rainbow image and TrueType text. This port predates
kiln.Image, and Kiln has no TrueType text yet, so the rainbow is drawn from
rectangles and the text is bitmap text.
Press 1 to 5 to switch between alpha, add, multiply, subtract and screen.

Run: uv run python examples/03_blending.py [--frames N]
"""

from _common import run_example

import kiln

MODES = {
    ord("1"): (kiln.BlendMode.ALPHA, "Alpha"),
    ord("2"): (kiln.BlendMode.ADD, "Add"),
    ord("3"): (kiln.BlendMode.MULTIPLY, "Multiply"),
    ord("4"): (kiln.BlendMode.SUBTRACT, "Subtract"),
    ord("5"): (kiln.BlendMode.SCREEN, "Screen"),
}


class BlendingExample(kiln.App):
    def setup(self):
        self.event_string = "Alpha"
        self.blend_mode = kiln.BlendMode.ALPHA
        kiln.background(50, 50, 50)

    def draw(self):
        kiln.enable_blend_mode(kiln.BlendMode.ALPHA)

        for text, x, y in [
            (self.event_string, 100, 200),
            ("Press 1 - 5 to switch blend modes", 100, 100),
        ]:
            kiln.set_hex_color(0xFFFFFF)
            kiln.draw_bitmap_string(text, x - 2, y - 2, 3)
            kiln.set_color(255, 122, 220)
            kiln.draw_bitmap_string(text, x, y, 3)

        kiln.set_color(255, 255, 255, 255)
        kiln.enable_blend_mode(self.blend_mode)
        self.draw_rainbow(self.mouse_x, self.mouse_y)
        kiln.disable_blend_mode()

    def draw_rainbow(self, x, y):
        """Seven stripes of a 256 x 256 rainbow, standing in for rainbow.tiff."""
        kiln.fill()
        for i in range(7):
            kiln.set_color(kiln.Color.from_hsb(i * 36, 220, 255))
            kiln.draw_rectangle(x, y + i * 36, 256, 36)

    def key_pressed(self, key):
        if key in MODES:
            self.blend_mode, self.event_string = MODES[key]


if __name__ == "__main__":
    run_example(BlendingExample(), 1024, 768, "blending example")
