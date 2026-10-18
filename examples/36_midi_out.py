"""Kiln leads Ableton: MIDI clock and notes out over the IAC Driver.

A `MidiClock` sends 24 pulses a beat from a timer thread of its own, steady whatever the
frame rate, and a `MidiOutput` sends the notes: an arpeggio, one note an eighth, played by
the clock's beat. In Ableton Live, enable the IAC Driver (Audio MIDI Setup), then in
Settings > Link, Tempo & MIDI turn on Sync for the IAC Driver input (to follow Kiln's
clock) and Track for it (to play an instrument from the notes), and arm a MIDI track.

Controls:

- space: stop and start the transport (Live starts and stops with it);
- up, down: the tempo, 1 BPM a press.

The output is the first one named IAC, or a virtual port called "Kiln" when there is none
(Live lists it as an input). With no MIDI at all (or without the midi extra,
`pip install "kiln-gl[midi]"`) the example sends to a fake output and says so.

Run: uv run python examples/36_midi_out.py [--frames N]
"""

from _common import midi_or_fake, run_example

import kiln
from kiln import midi

ARPEGGIO = (57, 60, 64, 67, 72, 67, 64, 60)  # A minor, up and down
BPM = 122.0


class MidiOutExample(kiln.App):
    def setup(self):
        fake = midi_or_fake("outputs")
        iac = [name for name in midi.outputs() if "IAC" in name]
        self.out = kiln.MidiOutput(iac[0]) if iac else kiln.MidiOutput.virtual("Kiln")
        self.fake = fake
        self.clock = kiln.MidiClock(self.out, bpm=BPM)
        self.clock.start()
        self.step = -1
        self.note = None

    def update(self):
        # One note an eighth, half a beat.
        step = int(self.clock.beat * 2)
        if self.clock.playing and step != self.step:
            self.step = step
            if self.note is not None:
                self.out.note_off(self.note)
            self.note = ARPEGGIO[step % len(ARPEGGIO)]
            self.out.note_on(self.note, 0.8)
            self.out.control_change(74, 0.5 + 0.5 * self.clock.phase)  # a cutoff for Live to map

    def key_pressed(self, key):
        if key == ord(" "):
            if self.clock.playing:
                self.clock.stop()
                self.out.all_notes_off()
                self.note = None
            else:
                self.clock.start()
                self.step = -1
        elif key == kiln.Key.UP:
            self.clock.bpm += 1
        elif key == kiln.Key.DOWN:
            self.clock.bpm -= 1

    def draw(self):
        kiln.background(14, 18, 28)
        width, height = kiln.window.size
        # A pulse on every beat: the circle shrinks as the beat's phase runs from 0 to 1.
        kiln.fill(kiln.Color.from_hsb(160, 200, 255, 200))
        kiln.circle(width / 2, height / 2, 40 + 120 * (1 - self.clock.phase))
        for i, note in enumerate(ARPEGGIO):
            lit = self.note == note and i == self.step % len(ARPEGGIO)
            kiln.fill(kiln.Color.from_hsb(160, 200, 255) if lit else kiln.Color(60, 66, 84))
            kiln.rect(width / 2 - 200 + i * 52, height * 0.8 - (note - 55) * 4, 44, 20)
        state = "playing" if self.clock.playing else "stopped"
        with kiln.style(fill=kiln.Color.WHITE):
            kiln.text(
                f"{self.out.name}: {self.clock.bpm:.0f} BPM, {state}, beat {self.clock.beat:.1f}",
                10,
                20,
            )


if __name__ == "__main__":
    run_example(MidiOutExample(), 1024, 768, "midi out example")
