"""Loading an image, and reading its pixels back: a halftone print and a loupe.

Inspired by the openFrameworks imageLoaderExample and imageSubsectionExample, MIT:
https://github.com/openframeworks/openFrameworks/tree/master/examples/input_output/imageLoaderExample
https://github.com/openframeworks/openFrameworks/tree/master/examples/graphics/imageSubsectionExample
Copyright (c) 2025 - openFrameworks Community; see NOTICE in this directory.

The picture is a Ming porcelain jar painted with a dragon in cobalt blue (early 15th
century), from The Metropolitan Museum of Art, in the public domain (see NOTICE). Move
the mouse over it for a magnifying glass (draw_subsection), press 'c' to give the
halftone the jar's own colours.

The original loops over every pixel with getColor and draws one circle each;
Kiln averages blocks of pixels with numpy and draws all the circles in one call.

The halftone leaves out the picture's neutral grey studio backdrop: a cell whose
channels differ by NEUTRAL_CHROMA or less gets no dot. A picture with almost no
colour (a greyscale one) has nothing to tell apart that way, so the mask turns
itself off for it, and every dark cell gets its dot.

Run: uv run python examples/05_image_loader.py [--frames N]
"""

import math
from pathlib import Path

import numpy as np
from _common import run_example

import kiln

JAR = Path(__file__).resolve().parent.parent / "docs/assets/images/ming-jar-dragon.jpg"
PAPER = (236, 228, 212)
INK = (28, 30, 52)
CELL = 4  # a halftone cell is CELL x CELL image pixels
LOOP = 50  # the loupe looks at a LOOP x LOOP piece of the jar...
LOUPE = 150  # ...and shows it this many points wide
JAR_X, JAR_Y = 30, 60  # the original's top-left corner
HALFTONE_X = 440
LUMA = np.array([0.299, 0.587, 0.114])
NEUTRAL_CHROMA = 4  # a colour whose channels span this much or less (of 255) is grey


class ImageLoaderExample(kiln.App):
    def setup(self):
        kiln.set_frame_rate(60)
        self.jar = kiln.Image(JAR)
        self.coloured = False
        self.look = (195.0, 140.0)  # where the loupe looks, in image pixels

        rgb = self.jar.get_pixels()[..., :3].astype(float)
        h, w = rgb.shape[0] // CELL * CELL, rgb.shape[1] // CELL * CELL
        # The mean colour of each CELL x CELL block: the image, shrunk with a box filter.
        cells = rgb[:h, :w].reshape(h // CELL, CELL, w // CELL, CELL, 3).mean(axis=(1, 3))
        brightness = (cells @ LUMA) / 255
        rows, cols = brightness.shape
        gx, gy = np.meshgrid(np.arange(cols), np.arange(rows))
        self.centres = (np.column_stack([gx.ravel(), gy.ravel()]) + 0.5) * CELL
        # Dark parts get big dots, light parts small ones, as in the oF loop.
        radii = (1 - brightness.ravel()) ** 1.2 * (CELL * 0.75)
        # Light parts get no dot at all, nor does the backdrop: it is pure grey, the glazed
        # porcelain is not. Unless nearly all the picture is grey: then nothing is masked.
        chroma = np.ptp(cells, axis=-1).ravel()
        colourful = chroma > NEUTRAL_CHROMA
        if np.percentile(chroma, 95) <= NEUTRAL_CHROMA:
            colourful[:] = True
        keep = (radii > 0.3) & colourful
        self.centres = self.centres[keep]
        self.radii = radii[keep]
        self.cell_colours = cells.reshape(-1, 3)[keep] * 0.8  # a little deeper, like ink

        # A quarter-size grayscale copy, tinted at draw time like oF's tdfSmall.
        gray = rgb[: rgb.shape[0] // 4 * 4, : rgb.shape[1] // 4 * 4] @ LUMA
        gray = gray.reshape(gray.shape[0] // 4, 4, gray.shape[1] // 4, 4).mean(axis=(1, 3))
        self.small = kiln.Image.from_pixels(gray.round().astype(np.uint8)[..., None])

    def draw(self):
        t = kiln.get_frame_num() / 60
        kiln.background(*PAPER)
        kiln.set_color(*INK)
        kiln.draw_bitmap_string("original", JAR_X, JAR_Y - 14)
        kiln.draw_bitmap_string(
            f"halftone: {len(self.radii)} circles, one draw call", HALFTONE_X, JAR_Y - 14
        )
        kiln.draw_bitmap_string("grayscale, 1/4 size", 850, JAR_Y - 14)
        kiln.draw_bitmap_string("loupe", 850, 250)
        kiln.draw_bitmap_string("alpha", 850, 436)

        # The original, at one image pixel per point.
        kiln.set_color(255)
        self.jar.draw(JAR_X, JAR_Y)

        # The halftone: brightness picks each circle's size.
        kiln.push_matrix()
        kiln.translate(HALFTONE_X, JAR_Y)
        colours = self.cell_colours if self.coloured else INK
        kiln.draw_circles(self.centres, self.radii, colours)
        kiln.pop_matrix()

        # Transparency: the jar fades in and out over a striped card.
        kiln.set_color(*INK)
        for i in range(8):
            kiln.draw_rectangle(850, 450 + i * 28, 150, 14)
        kiln.set_color(255, 255, 255, 127 + 127 * math.sin(t * 1.3))
        self.jar.draw(850, 450, 150, 215)

        # A small grayscale copy, tinted red.
        kiln.set_color(200, 50, 50)
        self.small.draw(850, JAR_Y)

        # The loupe: part of the jar, magnified, with the area it shows outlined.
        sx, sy = self.look
        kiln.set_color(255)
        self.jar.draw_subsection(850, 262, LOUPE, LOUPE, sx - LOOP / 2, sy - LOOP / 2, LOOP, LOOP)
        kiln.no_fill()
        kiln.set_line_width(2)
        kiln.set_color(200, 50, 50)
        kiln.draw_rectangle(850, 262, LOUPE, LOUPE)
        kiln.draw_rectangle(JAR_X + sx - LOOP / 2, JAR_Y + sy - LOOP / 2, LOOP, LOOP)
        kiln.fill()
        kiln.set_line_width(1)

        kiln.set_color(*INK)
        kiln.draw_bitmap_string(
            f"{self.jar.width} x {self.jar.height} pixels: "
            "a Ming jar with a dragon (The Met, 37.191.1)\n"
            "move the mouse over the jar for the loupe\n"
            "press 'c' to colour the halftone",
            JAR_X,
            JAR_Y + self.jar.height + 30,
        )

    def mouse_moved(self, x, y):
        # Only while the mouse is over the original.
        px, py = x - JAR_X, y - JAR_Y
        if 0 <= px < self.jar.width and 0 <= py < self.jar.height:
            half = LOOP / 2
            self.look = (
                kiln.clamp(px, half, self.jar.width - half),
                kiln.clamp(py, half, self.jar.height - half),
            )

    def key_pressed(self, key):
        if key == ord("c"):
            self.coloured = not self.coloured


if __name__ == "__main__":
    run_example(ImageLoaderExample(), 1024, 768, "image loader example")
