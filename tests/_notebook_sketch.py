"""A sketch for test_notebook.py: the red channel follows the clock (0 at 0 s, full at 1 s)."""

import kiln


class Fade(kiln.App):
    def draw(self):
        kiln.background(min(255, int(255 * kiln.clock.time)), 0, 0)
