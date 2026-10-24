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


class SoundBars(kiln.App):
    """A synth whose cutoff is the slider, playing a note every 0.1 s; bars from the spectrum."""

    def setup(self):
        self.synth = kiln.Synth(polyphony=4)
        self.gui = kiln.Gui("Bars")
        self.cutoff = self.gui.slider("cutoff", 1400.0, 120.0, 9000.0)
        self.synth.bind("cutoff", self.cutoff)
        self.step = -1

    def update(self):
        step = int(kiln.clock.time * 10)
        if step != self.step:
            self.step = step
            self.synth.note_on(110.0 * 2 ** (step % 3), 0.8)

    def draw(self):
        kiln.background(0, 0, 0)
        for i, level in enumerate(kiln.master.spectrum(16)):
            kiln.fill(255, 255, 255)
            kiln.rect(i * 4, 32, 4, -float(level) * 32)


class ClockSound(kiln.App):
    """Red follows ``kiln.master.time``, the sound's clock; a synth makes it sound."""

    def setup(self):
        self.synth = kiln.Synth()
        self.synth.note_on(220.0, 0.5)

    def draw(self):
        kiln.background(min(255, int(255 * kiln.master.time)), 0, 0)


TINT = "uniform vec3 tint; vec4 shade(Material m) { return vec4(tint, 1.0); }"
GREEN = "vec4 shade(Material m) { return vec4(0.0, 1.0, 0.0, 1.0); }"


class Glows(kiln.App):
    """A rectangle over the window in the material of its ``glow`` Shader (green)."""

    def setup(self):
        self.glow = kiln.Shader(GREEN)

    def draw(self):
        kiln.background(0, 0, 0)
        with self.glow:
            kiln.rect(0, 0, kiln.window.width, kiln.window.height)


class Tinted(kiln.App):
    """A rectangle in the colour its ``tint`` uniform holds, set once in ``setup``; a slider."""

    def setup(self):
        self.glow = kiln.Shader(TINT)
        self.glow["tint"] = (0.0, 1.0, 0.0)
        self.gui = kiln.Gui("Tinted")
        self.amount = self.gui.slider("amount", 0.5, 0.0, 1.0)

    def draw(self):
        kiln.background(0, 0, 0)
        with self.glow:
            kiln.rect(0, 0, kiln.window.width, kiln.window.height)


class RawShader(kiln.App):
    """Holds a raw-program Shader under ``post``."""

    def setup(self):
        self.post = kiln.Shader(
            vertex="in vec4 position;\nvoid main() { gl_Position = position; }",
            fragment="out vec4 color;\nvoid main() { color = vec4(1.0); }",
        )

    def draw(self):
        kiln.background(0, 0, 0)
