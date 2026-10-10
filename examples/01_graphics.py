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
        kiln.set_circle_resolution(50)
        kiln.background(255, 255, 255)
        kiln.set_window_title("graphics example")
        kiln.set_frame_rate(60)

    def update(self):
        # Slowly increment the counter.
        self.counter += 0.033

    def draw(self):
        # --- circles
        kiln.set_color(255, 130, 0)
        radius = 50 + 10 * math.sin(self.counter)
        kiln.fill()
        kiln.draw_circle(100, 400, radius)

        # Now just an outline.
        kiln.no_fill()
        kiln.set_hex_color(0xCCCCCC)
        kiln.draw_circle(100, 400, 80)

        kiln.set_hex_color(0x000000)
        kiln.draw_bitmap_string("circle", 75, 500)

        # --- rectangles
        kiln.fill()
        for _ in range(200):
            kiln.set_color(
                int(kiln.random(0, 255)), int(kiln.random(0, 255)), int(kiln.random(0, 255))
            )
            kiln.draw_rectangle(
                kiln.random(250, 350),
                kiln.random(350, 450),
                kiln.random(10, 20),
                kiln.random(10, 20),
            )
        kiln.set_hex_color(0x000000)
        kiln.draw_bitmap_string("rectangles", 275, 500)

        # --- transparency
        kiln.set_hex_color(0x00FF33)
        kiln.draw_rectangle(400, 350, 100, 100)
        # Alpha blending is on by default in Kiln; enabling it is harmless and mirrors oF.
        kiln.enable_alpha_blending()
        kiln.set_color(255, 0, 0, 127)  # red, 50% transparent
        kiln.draw_rectangle(450, 430, 100, 33)
        kiln.set_color(255, 0, 0, int(self.counter * 10.0) % 255)  # red, variable transparent
        kiln.draw_rectangle(450, 370, 100, 33)
        kiln.disable_alpha_blending()

        kiln.set_hex_color(0x000000)
        kiln.draw_bitmap_string("transparency", 410, 500)

        # --- lines
        kiln.set_line_width(2 if self.thick else 1)
        kiln.set_hex_color(0xFF0000)
        for i in range(20):
            kiln.draw_line(600, 300 + i * 5, 800, 250 + i * 10)
        kiln.set_line_width(1)

        kiln.set_hex_color(0x000000)
        kiln.draw_bitmap_string("lines\npress 's' to toggle thick lines", 600, 500)

    def key_pressed(self, key):
        if key == ord("s"):
            self.thick = not self.thick


if __name__ == "__main__":
    run_example(GraphicsExample(), 1024, 768, "graphics example")
