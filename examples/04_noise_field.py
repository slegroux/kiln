"""A noise field blowing particles around, like pollen in the wind.

Ported from openFrameworks, MIT:
https://github.com/openframeworks/openFrameworks/tree/master/examples/math/noiseField2dExample
Copyright (c) 2025 - openFrameworks Community; see NOTICE in this directory.

A 2D slice of a 3D noise field gives each particle its direction. Click to
reset the particles, press any key to toggle the debug view of the field.

The original keeps every position in an ofMesh and redraws the whole history
each frame. Kiln draws each frame's points once, onto the picture that is
already there (background auto-clearing is off), and does the maths for all
4096 particles at once with numpy.

Run: uv run python examples/04_noise_field.py [--frames N]
"""

import math

import numpy as np
from _common import run_example

import kiln

N_POINTS = 4096  # points to draw
COMPLEXITY = 6  # wind complexity
POLLEN_MASS = 0.8  # pollen mass
TIME_SPEED = 0.02  # wind variation speed
PHASE = math.tau  # separates u-noise from v-noise
WIND_SPEED = 40  # wind vector magnitude, for debug
STEP = 10  # spatial sampling rate, for debug


class NoiseFieldExample(kiln.App):
    def get_field(self, x, y):
        """Samples the field at positions (arrays): returns (u, v), each in 0..1."""
        norm_x = x / kiln.get_width()
        norm_y = y / kiln.get_height()
        u = kiln.noise(self.t + PHASE, norm_x * COMPLEXITY + PHASE, norm_y * COMPLEXITY + PHASE)
        v = kiln.noise(self.t - PHASE, norm_x * COMPLEXITY - PHASE, norm_y * COMPLEXITY + PHASE)
        return u, v

    def random_points(self, n):
        width, height = kiln.get_window_size()
        return np.column_stack(
            [
                [kiln.random(0, width) for _ in range(n)],
                [kiln.random(0, height) for _ in range(n)],
            ]
        )

    def setup(self):
        self.debug_mode = False
        self.t = 0.0
        self.points = self.random_points(N_POINTS)
        kiln.set_vertical_sync(True)
        kiln.enable_alpha_blending()
        kiln.set_background_auto(False)
        kiln.background(255)

    def update(self):
        self.t = kiln.get_frame_num() * TIME_SPEED
        width, height = kiln.get_window_size()
        x, y = self.points[:, 0], self.points[:, 1]
        u, v = self.get_field(x, y)
        # The speed changes over time and over the field.
        speed = (1 + kiln.noise(self.t, u, v)) / POLLEN_MASS
        x = x + kiln.lerp(-speed, speed, u)
        y = y + kiln.lerp(-speed, speed, v)
        # Particles that leave the window start again somewhere random.
        out = (x < 0) | (x > width) | (y < 0) | (y > height)
        self.points = np.column_stack([x, y])
        self.points[out] = self.random_points(int(out.sum()))

    def draw(self):
        if self.debug_mode:
            kiln.background(255)
            # The field as a grid of small wind vectors.
            width, height = kiln.get_window_size()
            gx, gy = np.meshgrid(np.arange(0, width, STEP), np.arange(0, height, STEP))
            gx, gy = gx.ravel().astype(float), gy.ravel().astype(float)
            u, v = self.get_field(gx, gy)
            start = np.column_stack([gx, gy])
            end = start + np.column_stack(
                [kiln.lerp(-WIND_SPEED, WIND_SPEED, u), kiln.lerp(-WIND_SPEED, WIND_SPEED, v)]
            )
            kiln.draw_lines(start, end, (0, 0, 0))
            kiln.draw_circles(self.points, 2, kiln.Color.RED)
        else:
            # A little ink per frame, so the paths build up.
            kiln.draw_circles(self.points, 0.75, (0, 0, 0, 40))

        kiln.draw_bitmap_string_highlight(
            "click to reset\nhit any key for debug", 10, 10, kiln.Color.WHITE, kiln.Color.BLACK
        )

    def key_pressed(self, key):
        self.debug_mode = not self.debug_mode
        if not self.debug_mode:
            kiln.background(255)

    def mouse_pressed(self, x, y, button):
        self.points = self.random_points(N_POINTS)
        kiln.background(255)


if __name__ == "__main__":
    run_example(NoiseFieldExample(), 1024, 768, "noise field example")
