"""A mouse synth: hold the button to play, move to change the sound.

Left to right is pitch, from 55 Hz to 880 Hz (four octaves). Bottom to top is
the filter cutoff, from dark (200 Hz) to bright (8 kHz). Press to start a note,
release to stop it; dragging glides from one pitch to the next.

Needs the sound extra: pip install "kiln-gl[sound]".

Run: uv run python examples/10_synth.py [--frames N]
"""

from _common import run_example

import kiln

LOW_HZ, HIGH_HZ = 55.0, 880.0
DARK_HZ, BRIGHT_HZ = 200.0, 8000.0


def exp_map(value, lo, hi, out_lo, out_hi):
    """Maps ``value`` from [lo, hi] onto [out_lo, out_hi] exponentially, as ears hear pitch."""
    t = kiln.map(value, lo, hi, 0.0, 1.0, clamp=True)
    return out_lo * (out_hi / out_lo) ** t


class SynthExample(kiln.App):
    def setup(self):
        # Mono and legato: a note_on while a note is held moves that note, so dragging bends it.
        self.synth = kiln.Synth(polyphony=1)
        self.playing = False
        kiln.clock.target_fps = 60

    def pitch(self):
        return exp_map(kiln.mouse.x, 0, kiln.window.width, LOW_HZ, HIGH_HZ)

    def cutoff(self):
        return exp_map(kiln.mouse.y, kiln.window.height, 0, DARK_HZ, BRIGHT_HZ)

    def update(self):
        # Turn the filter knob every frame; the synth glides to it, so it never clicks.
        self.synth.cutoff = self.cutoff()

    def draw(self):
        kiln.background(18, 16, 24)
        width, height = kiln.window.size
        brightness = kiln.map(self.cutoff(), DARK_HZ, BRIGHT_HZ, 0.0, 1.0)

        # Octave lines: every doubling of pitch is the same distance apart.
        kiln.fill(255, 255, 255, 30)
        for octave in range(5):
            x = width * octave / 4
            kiln.line(x, 0, x, height)

        radius = 40 if self.playing else 16
        kiln.fill(kiln.Color.from_hsb(20 + 30 * brightness, 200, 255, 220))
        kiln.circle(kiln.mouse.x, kiln.mouse.y, radius)
        with kiln.style(fill=kiln.Color.BLACK):
            kiln.text(
                f"pitch {self.pitch():6.1f} Hz   cutoff {self.cutoff():6.0f} Hz\n"
                "hold the mouse button to play",
                10,
                20,
                background=kiln.Color.WHITE,
            )

    def mouse_pressed(self, x, y, button):
        self.synth.note_on(self.pitch())
        self.playing = True

    def mouse_dragged(self, x, y, button):
        # The held note glides to the new pitch: one voice, sliding.
        self.synth.note_on(self.pitch())

    def mouse_released(self, x, y, button):
        self.synth.note_off()
        self.playing = False


if __name__ == "__main__":
    run_example(SynthExample(), 1024, 768, "synth example")
