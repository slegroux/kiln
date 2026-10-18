"""A Synth played and shaped from a MIDI controller.

Plug in a keyboard or a controller with knobs. The keys play the synth (`Synth.play`:
notes and pitch bend go to the sound engine from the MIDI thread, so a key sounds at the
next audio buffer). Controllers 74, 71 and 73, the usual cutoff, resonance and attack
knobs, turn those settings (`Synth.map`). The window shows the keys held, the knobs and
the last message (`App.midi_received`).

To bind a knob of your own, press `l`, then move it: the next controller moved turns the
cutoff (`Synth.map(input, "cutoff")`, MIDI learn).

Controls:

- keys and knobs of the first MIDI input (set `KILN_MIDI_INPUT` to pick another by name);
- l: learn the cutoff knob.

With no MIDI input (or without the midi extra, `pip install "kiln-gl[midi]"`) a fake
one plays a scripted tune and turns the knobs by itself. Needs the sound extra:
pip install "kiln-gl[sound]".

Run: uv run python examples/35_midi_synth.py [--frames N]
"""

import math
import os

from _common import midi_or_fake, run_example

import kiln
from kiln import midi

LOW, HIGH = 36, 84  # the keys drawn: C2 to C6
KNOBS = ((74, "cutoff"), (71, "resonance"), (73, "attack"))
TUNE = (57, 60, 64, 67, 64, 60, 62, 65, 69, 65, 62, 59)  # the fake player's notes
BLACK = {1, 3, 6, 8, 10}


class MidiSynthExample(kiln.App):
    def setup(self):
        self.fake = midi_or_fake("inputs")
        name = os.environ.get("KILN_MIDI_INPUT") or midi.inputs()[0]
        self.input = kiln.MidiInput(name)
        self.synth = kiln.Synth(polyphony=6)
        self.synth.play(self.input)
        self.synth.map(self.input, {cc: setting for cc, setting in KNOBS})
        self.last = "waiting for a note or a knob"
        self.step = -1

    def midi_received(self, message):
        if message.type in ("note_on", "note_off", "control_change", "pitch_bend"):
            self.last = (
                f"{message.type} {message.note or message.control or ''} {message.value:.2f}"
            )

    def update(self):
        if self.fake is not None:
            self.perform()

    def perform(self):
        """The fake player: a note every 20 frames, held for 15, the cutoff knob sweeping."""
        frame = kiln.clock.frame
        step, phase = divmod(frame, 20)
        if phase == 0:
            self.fake.inject([0x90, TUNE[step % len(TUNE)], 100])
        elif phase == 15:
            self.fake.inject([0x80, TUNE[step % len(TUNE)], 0])
        sweep = 0.5 + 0.5 * math.sin(frame / 90)
        self.fake.inject([0xB0, 74, int(20 + 100 * sweep)])

    def key_pressed(self, key):
        if key == ord("l"):
            self.synth.map(self.input, "cutoff")
            self.last = "learning: move a knob"

    def draw(self):
        kiln.background(16, 14, 26)
        width, height = kiln.window.size
        keys = [n for n in range(LOW, HIGH + 1) if n % 12 not in BLACK]
        key_w = width / len(keys)
        for i, note in enumerate(keys):
            held = self.input.notes.get(note)
            kiln.fill(kiln.Color.from_hsb(30, 220, 255) if held else kiln.Color(235, 235, 240))
            kiln.rect(i * key_w + 1, height * 0.62, key_w - 2, height * 0.3)
        for note in range(LOW, HIGH + 1):
            if note % 12 in BLACK and (held := self.input.notes.get(note)) is not None:
                x = (sum(1 for n in range(LOW, note) if n % 12 not in BLACK)) * key_w
                kiln.fill(kiln.Color.from_hsb(30, 220, 255))
                kiln.rect(x - key_w * 0.3, height * 0.62, key_w * 0.6, height * 0.18)
        # The knobs: an arc for each mapped controller's value, 0 to 1.
        for i, (cc, setting) in enumerate(KNOBS):
            x, y = width * (i + 1) / (len(KNOBS) + 1), height * 0.3
            value = self.input.cc[cc]
            kiln.fill(40, 36, 60)
            kiln.circle(x, y, 60)
            kiln.fill(kiln.Color.from_hsb(200 + 40 * i, 200, 255))
            kiln.circle(x, y, 10 + 50 * value)
            with kiln.style(fill=kiln.Color.WHITE):
                kiln.text(f"{setting} (CC {cc})", x - 60, y + 90)
        with kiln.style(fill=kiln.Color.WHITE):
            kiln.text(f"{self.input.name}: {self.last}", 10, 20)


if __name__ == "__main__":
    run_example(MidiSynthExample(), 1024, 768, "midi synth example")
