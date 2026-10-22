"""A sketch for test_notebook.py: the red channel follows the clock (0 at 0 s, full at 1 s)."""

import kiln


class Fade(kiln.App):
    def draw(self):
        kiln.background(min(255, int(255 * kiln.clock.time)), 0, 0)


class Tuned(kiln.App):
    """The red channel is the ``level`` slider (0 to 1), read live."""

    def setup(self):
        self.gui = kiln.Gui("Tuned")
        self.level = self.gui.slider("level", 0.0, 0.0, 1.0)

    def draw(self):
        kiln.background(int(255 * self.level), 0, 0)


class Beep(kiln.App):
    """A loud tone from the first frame, with the pinned clock running."""

    def setup(self):
        self.synth = kiln.Synth()
        self.synth.note_on(440)
