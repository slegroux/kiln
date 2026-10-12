"""The Kiln logo, drawn with Kiln.

A kiln vault with an ember glowing in its mouth, and a hearth line under it.
The ember flickers a little, driven by ``kiln.noise``. The static artwork in
``docs/assets/logo/`` is this sketch, frozen and exported as SVG.

Run: uv run python examples/logo.py [--frames N]
"""

import math

from _common import run_example

import kiln

SIZE = 400
EMBER = (255, 107, 82)  # Sisyphe accent, dark mode
GOLD = (255, 196, 92)
CREAM = (244, 236, 226)
BG = (18, 16, 20)


def vault(cx, base_y, w, h, color):
    """A kiln vault: a rectangular base under a semicircular roof, as one shape."""
    r = w / 2
    spring = base_y - (h - r)  # where the straight sides meet the curve
    kiln.set_color(*color)
    with kiln.shape(close=True):
        kiln.vertex(cx - r, base_y)
        kiln.vertex(cx - r, spring)
        for k in range(1, 40):
            a = math.pi + math.pi * k / 40
            kiln.vertex(cx + r * math.cos(a), spring + r * math.sin(a))
        kiln.vertex(cx + r, spring)
        kiln.vertex(cx + r, base_y)


def glow(x, y, r, color, strength):
    """A soft halo: stacked translucent discs, added to what is below."""
    steps = 10
    kiln.enable_blend_mode(kiln.BlendMode.ADD)
    for i in range(steps, 0, -1):
        kiln.set_color(*color, int(26 * strength))
        kiln.circle(x, y, r * (0.35 + 0.65 * i / steps))
    kiln.enable_alpha_blending()


class LogoExample(kiln.App):
    def setup(self):
        kiln.window.title = "Kiln"

    def draw(self):
        kiln.background(*BG)
        s = SIZE / 200  # the artwork is drawn on a 200 x 200 grid
        with kiln.transform():
            kiln.scale(s, s)
            flicker = kiln.noise(kiln.clock.time * 2.5)  # 0..1, smooth
            vault(100, 174, 150, 160, EMBER)
            vault(100, 174, 86, 96, BG)  # the mouth
            glow(100, 144, 44, GOLD, 0.8 + 0.5 * flicker)
            kiln.set_color(*GOLD)
            kiln.circle(100, 144, 12.5 + 1.5 * flicker)  # the ember
            kiln.set_color(*CREAM)
            kiln.draw_rect_rounded(5, 174, 190, 12, 6)  # the hearth


if __name__ == "__main__":
    run_example(LogoExample(), SIZE, SIZE, "Kiln logo")
