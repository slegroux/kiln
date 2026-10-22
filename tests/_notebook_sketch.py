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


class TwoPanels(kiln.App):
    """Two Guis with a ``level`` slider each: a name that is ambiguous."""

    def setup(self):
        self.a = kiln.Gui("A")
        self.b = kiln.Gui("B")
        self.level_a = self.a.slider("level", 0.0, 0.0, 1.0)
        self.level_b = self.b.slider("level", 0.0, 0.0, 1.0)

    def draw(self):
        kiln.background(int(255 * self.level_a), int(255 * self.level_b), 0)


class Crash(kiln.App):
    def setup(self):
        import os

        os._exit(3)


class Broken(kiln.App):
    def setup(self):
        self.explode()

    def explode(self):
        raise RuntimeError("the sketch blew up")


class Drifts(kiln.App):
    """Changes its own ``level`` slider on frame 5, as a drag on the Gui panel would."""

    def setup(self):
        self.gui = kiln.Gui("Drifts")
        self.level = self.gui.slider("level", 0.0, 0.0, 1.0)

    def update(self):
        if kiln.clock.frame == 5:
            self.level.value = 0.75

    def draw(self):
        kiln.background(int(255 * self.level), 0, 0)


class Quits(kiln.App):
    """Closes its window on frame 3, as ESC does."""

    def update(self):
        if kiln.clock.frame == 3:
            kiln.exit()


class Noisy(kiln.App):
    """A random colour that depends on the seed."""

    def draw(self):
        kiln.background(int(kiln.random(255)), int(kiln.random(255)), 0)


class SeededNoisy(Noisy):
    def setup(self):
        kiln.random_seed(7)


class InitRandom(kiln.App):
    """A random red made in ``__init__``, before any setup: seeding has to come first."""

    def __init__(self):
        super().__init__()
        self.red = kiln.random(255)

    def draw(self):
        kiln.background(int(self.red), 0, 0)
