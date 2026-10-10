"""Trails: an Fbo that fades a little every frame, 8-bit against floating point.

Ported from openFrameworks, MIT:
https://github.com/openframeworks/openFrameworks/tree/master/examples/gl/fboTrailsExample
Copyright (c) 2025 - openFrameworks Community; see NOTICE in this directory.

Each Fbo keeps its pixels from frame to frame. Every frame fades what is there by
drawing a rectangle over it with a small alpha, then draws the new shapes on top:
a turning cube, a circle at the mouse and a bar sweeping along the bottom. The
fade is the same in both Fbos, but the 8-bit one cannot store the tiny steps: with
a small fade amount its dimmer trails round back up and never go away, while the
floating-point Fbo fades out completely.

Hold 1, 2 or 3 for a fade of 1, 5 or 15 (40 otherwise); hold c to clear every
frame; move the mouse to draw.

Oriented to Kiln: the Fbo is drawn into with ``with fbo:``, and the cube is a
wireframe projected with numpy (Kiln draws in 2D). Both Fbos start opaque black
and fade to black, so the 8-bit residue is easy to see.

Run: uv run python examples/06_fbo_trails.py [--frames N]
"""

import math

import numpy as np
from _common import run_example

import kiln

SIDE = 500  # each Fbo is SIDE x SIDE pixels
GAP = 10
TOP = 44  # the Fbos' top edge, in the window
FADES = {ord("1"): 1, ord("2"): 5, ord("3"): 15}
CUBE = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * 80
EDGES = [
    (a, b)
    for a in range(8)
    for b in range(a + 1, 8)
    if np.count_nonzero(CUBE[a] != CUBE[b]) == 1  # corners that differ along one axis only
]


def rotation(axis, angle):
    """Returns the 3x3 matrix turning by ``angle`` radians about ``axis`` (Rodrigues)."""
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


class FboTrailsExample(kiln.App):
    def setup(self):
        kiln.set_frame_rate(60)
        kiln.background(0)
        self.fade = 40
        self.fbos = [
            kiln.Fbo(SIDE, SIDE),  # 8 bits per channel
            kiln.Fbo(SIDE, SIDE, kiln.TextureFormat.RGBA32F),  # 32-bit floats
        ]
        for fbo in self.fbos:
            with fbo:
                kiln.clear(0, 0, 0, 255)

    def update(self):
        self.fade = 40
        for key, amount in FADES.items():
            if kiln.get_key_pressed(key):
                self.fade = amount
        for fbo in self.fbos:
            with fbo:
                self.draw_into_fbo()

    def draw_into_fbo(self):
        """Fades what the Fbo already holds, then draws this frame's shapes on top."""
        t = kiln.get_elapsed_time()
        if kiln.get_key_pressed(ord("c")):
            kiln.clear(0, 0, 0, 255)  # no trails at all

        # 1 - Fade: a see-through black rectangle the size of the Fbo.
        kiln.fill()
        kiln.set_color(0, 0, 0, self.fade)
        kiln.draw_rectangle(0, 0, SIDE, SIDE)

        # 2 - Draw: a cube turning about an axis, in a colour that drifts with time.
        kiln.set_color(kiln.Color.from_hsb((t * 40) % 255, 150, 255))
        p = CUBE @ rotation((1, 0, 0.5), math.radians(t * 30)).T
        scale = 500 / (500 + p[:, 2])  # a little perspective
        xy = p[:, :2] * scale[:, None] + SIDE / 2
        a, b = np.array(EDGES).T
        kiln.set_line_width(2)
        kiln.draw_lines(xy[a], xy[b])

        # A circle at the mouse; the left Fbo is at x = GAP, the right one beside it.
        kiln.draw_circle(kiln.get_mouse_x() % (SIDE + GAP), kiln.get_mouse_y() - TOP, 8)

        # A bar sweeps along the bottom, wrapping at the edge.
        kiln.draw_rectangle((t * 125) % SIDE, SIDE - 30, 3, 30)

    def draw(self):
        kiln.background(0)
        kiln.set_color(255)
        for i, fbo in enumerate(self.fbos):
            fbo.draw(GAP + i * (SIDE + GAP), TOP)
        kiln.draw_bitmap_string("8-bit Fbo: dim trails stay", GAP + 4, TOP - 14)
        kiln.draw_bitmap_string(
            "float Fbo (RGBA32F): trails fade away", SIDE + 2 * GAP + 4, TOP - 14
        )
        kiln.draw_bitmap_string(
            f"Current fade amount = {self.fade}\n"
            "Hold '1' for a fade of 1, '2' for 5, '3' for 15\n"
            "Hold 'c' to clear the Fbos every frame\n"
            "Move the mouse to draw with a circle",
            GAP + 4,
            TOP + SIDE + 20,
        )


if __name__ == "__main__":
    run_example(FboTrailsExample(), 2 * SIDE + 3 * GAP, 680, "fbo trails example")
