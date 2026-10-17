"""A step sequencer you can see: a beat plays, and the picture pulses exactly with it.

A kick, a hat, a bassline and an arpeggio run on `kiln.Sequencer` at 122 BPM. The
bass filter opens over the first eight bars (`ramp`). Every frame the sketch asks the
sequencer where the music is (`beat`, `bar`, `phase`) and which hits it just played
(`heard()`), and draws:

- a core that thumps on every beat and fades through it (`1 - phase`);
- rings that ripple out from each kick;
- a row of 16 step lights, each flashing when a kick or a hat is heard on it;
- the bar counter and the bass filter opening.

Live, `beat` follows the sound reaching the speaker, so a shape on the beat lands
with what you hear, however busy the frame.

Controls:

- move the mouse left and right: swing, from straight to a heavy shuffle (0 to 0.4);
- press space: stop, or start again from the top.

Under `--frames N` the sketch plays silently, and under KILN_AUDIO=offline it has no
device at all (tests and docs).

Needs the sound extra: pip install "kiln-gl[sound]".

Run: uv run python examples/18_sequencer.py [--frames N]
"""

import math
import sys

from _common import run_example

import kiln

BPM = 122.0
KICK = "x...x...x...x..."
HAT = "..x...x...x...xX"
BASS = ["A1", None, "A1", "A2", None, "A1", None, "C2"]  # "-" holds the note before it
BASS += ["A1", None, "A1", "G2", "-", "A1", "E2", None]
ARP = ["A4", "C5", "E5", "A5", "E5", "C5", "A4", "E4"]
MAX_SWING = 0.4
BACKGROUND = (12, 10, 18)
EMBER = (255, 107, 82)
STEEL = (110, 120, 200)
GLOW_FADE = 0.9  # a step light keeps this share of its flash each frame


def make_instruments():
    """Four simple synths: drums arrive as their own instruments later; these are sketches."""
    kick = kiln.Synth(polyphony=2)
    kick.osc1_wave, kick.osc2_level = "sine", 0.0
    kick.pitch_env_amount = 30.0  # the thump: the pitch falls 30 semitones in a flash
    kick.filter_attack, kick.filter_decay, kick.filter_sustain = 0.0, 0.04, 0.0
    kick.attack, kick.decay, kick.sustain, kick.release = 0.0, 0.3, 0.0, 0.05
    kick.cutoff, kick.volume = 4000.0, 1.0

    hat = kiln.Synth(polyphony=4)
    hat.osc1_level, hat.osc2_level, hat.noise_level = 0.0, 0.0, 1.0
    hat.filter_type, hat.cutoff, hat.resonance = "hp", 8000.0, 0.3
    hat.attack, hat.decay, hat.sustain, hat.release = 0.0, 0.04, 0.0, 0.03
    hat.volume = 0.35

    bass = kiln.Synth(polyphony=1)
    bass.osc2_level, bass.sub_level = 0.5, 0.6
    bass.resonance, bass.drive = 0.55, 0.4
    bass.filter_env_amount, bass.filter_decay, bass.filter_sustain = 2.0, 0.12, 0.0
    bass.decay, bass.sustain, bass.release = 0.2, 0.6, 0.05
    bass.volume = 0.7

    arp = kiln.Synth(polyphony=4)
    arp.osc1_wave, arp.osc2_wave, arp.detune = "pulse", "saw", 12.0
    arp.cutoff, arp.filter_env_amount, arp.filter_decay = 900.0, 3.0, 0.15
    arp.decay, arp.sustain, arp.release = 0.15, 0.2, 0.2
    arp.volume = 0.3
    return kick, hat, bass, arp


class SequencerExample(kiln.App):
    def setup(self):
        kiln.clock.target_fps = 60
        self.kick, self.hat, self.bass, self.arp = make_instruments()
        self.seq = kiln.Sequencer(bpm=BPM, swing=0.0)
        self.seq.pattern(self.kick, KICK, note="A1", gate=0.9)
        self.seq.pattern(self.hat, HAT, note="C6", gate=0.25)
        self.seq.notes(self.bass, BASS, gate=0.6)
        self.seq.notes(self.arp, ARP, gate=0.4)  # 8 steps against 16: it cycles twice a bar
        self.seq.ramp(self.bass, "cutoff", 150.0, 2400.0, bars=8)  # the filter opens
        self.seq.start()
        self.kicks = []  # the beat of each kick heard, for the rings
        self.glow = [(0.0, EMBER)] * 16  # each step light: its flash (1 on the hit) and colour

    def mouse_moved(self, x, y):
        self.seq.swing = kiln.map(x, 0, kiln.window.width, 0.0, MAX_SWING, clamp=True)

    def key_pressed(self, key):
        if key == ord(" "):
            if self.seq.playing:
                self.seq.stop()
            else:
                self.seq.start()
                self.kicks.clear()

    def draw(self):
        kiln.background(*BACKGROUND)
        width, height = kiln.window.size
        cx, cy = width / 2, height * 0.45
        beat, phase = self.seq.beat, self.seq.phase
        pulse = (1.0 - phase) ** 3  # 1 on the beat, falling away through it

        # What was just heard: a kick starts a ring, a kick or a hat flashes its step light.
        for hit in self.seq.heard():
            if hit.instrument is self.kick:
                self.kicks.append(hit.step / self.seq.steps_per_beat)
            if hit.instrument in (self.kick, self.hat):
                color = EMBER if hit.instrument is self.kick else STEEL
                self.glow[hit.step % 16] = (1.0, color)
        self.kicks = [born for born in self.kicks if beat - born < 2.0]

        # Ripples: one ring per kick, growing and fading for two beats.
        kiln.fill(None)
        kiln.stroke(width=3)
        for born in self.kicks:
            t = beat - born
            kiln.stroke(*EMBER, int(220 * (1.0 - t / 2.0)))
            kiln.circle(cx, cy, 90 + 160 * t)
        kiln.stroke(None)

        # The core: thumps on the beat.
        kiln.fill(kiln.Color.from_hsb(10 + 25 * pulse, 220, 120 + 135 * pulse))
        kiln.circle(cx, cy, 60 + 50 * pulse)

        # The step lights: 16 sixteenth notes, each flashing when it is heard.
        size = width / 20
        x0 = (width - 16 * size) / 2
        for i in range(16):
            x = x0 + i * size
            y = height * 0.82
            flash, color = self.glow[i]
            kiln.fill(*(int(a + (b - a) * flash) for a, b in zip((40, 36, 52), color, strict=True)))
            kiln.rect(x + 2, y, size - 4, size - 4)
            self.glow[i] = (flash * GLOW_FADE, color)

        opening = kiln.map(self.bass.cutoff, 150.0, 2400.0, 0.0, 1.0, clamp=True)
        kiln.fill(255, 255, 255, 50)
        kiln.rect(x0, height * 0.92, 16 * size, 6)
        kiln.fill(*EMBER, 200)
        kiln.rect(x0, height * 0.92, 16 * size * opening, 6)
        status = f"bar {self.seq.bar + 1}  beat {math.floor(beat) % 4 + 1}"
        with kiln.style(fill=kiln.Color.BLACK):
            kiln.text(
                f"{status}   swing {self.seq.swing:.2f}\nmouse x: swing   space: stop / start",
                10,
                20,
                background=kiln.Color.WHITE,
            )


if __name__ == "__main__":
    if "--frames" in sys.argv:
        kiln.master.volume = 0.0  # a scripted run: play silently
    run_example(SequencerExample(), 1024, 768, "sequencer example")
