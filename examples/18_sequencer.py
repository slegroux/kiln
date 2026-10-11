"""A step sequencer you can see: a beat plays, and the picture pulses exactly with it.

A kick, a hat, a bassline and an arpeggio run on `kiln.Sequencer` at 122 BPM. The
bass filter opens over the first eight bars (`ramp`). Every frame the sketch asks the
sequencer where the music is (`beat`, `bar`, `phase`) and draws:

- a core that thumps on every beat and fades through it (`1 - phase`);
- rings that ripple out from each kick;
- a row of 16 step lights, the one playing now lit, the kick's and hat's steps marked;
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
        kiln.set_frame_rate(60)
        self.kick, self.hat, self.bass, self.arp = make_instruments()
        self.seq = kiln.Sequencer(bpm=BPM, swing=0.0)
        self.seq.pattern(self.kick, KICK, note="A1", gate=0.9)
        self.seq.pattern(self.hat, HAT, note="C6", gate=0.25)
        self.seq.notes(self.bass, BASS, gate=0.6)
        self.seq.notes(self.arp, ARP, gate=0.4)  # 8 steps against 16: it cycles twice a bar
        self.seq.ramp(self.bass, "cutoff", 150.0, 2400.0, bars=8)  # the filter opens
        self.seq.start()

    def mouse_moved(self, x, y):
        self.seq.swing = kiln.map(x, 0, kiln.get_width(), 0.0, MAX_SWING, clamp=True)

    def key_pressed(self, key):
        if key == ord(" "):
            if self.seq.playing:
                self.seq.stop()
            else:
                self.seq.start()

    def draw(self):
        kiln.background(*BACKGROUND)
        width, height = kiln.get_window_size()
        cx, cy = width / 2, height * 0.45
        beat, phase = self.seq.beat, self.seq.phase
        pulse = (1.0 - phase) ** 3  # 1 on the beat, falling away through it

        # Ripples: one ring per kick (every beat), growing and fading for two beats.
        kiln.no_fill()
        kiln.set_line_width(3)
        for age in range(2):
            t = phase + age
            if beat - age < 0:
                continue
            kiln.set_color(*EMBER, int(220 * (1.0 - t / 2.0)))
            kiln.draw_circle(cx, cy, 90 + 160 * t)
        kiln.fill()

        # The core: thumps on the beat.
        kiln.set_color(kiln.Color.from_hsb(10 + 25 * pulse, 220, 120 + 135 * pulse))
        kiln.draw_circle(cx, cy, 60 + 50 * pulse)

        # The step lights: 16 sixteenth notes, the one being heard lit.
        step = int(beat * self.seq.steps_per_beat) % 16
        size = width / 20
        x0 = (width - 16 * size) / 2
        for i in range(16):
            x = x0 + i * size
            y = height * 0.82
            if i == step:
                kiln.set_color(*EMBER)
            elif KICK[i] != ".":
                kiln.set_color(120, 70, 60)
            elif HAT[i] != ".":
                kiln.set_color(70, 70, 100)
            else:
                kiln.set_color(40, 36, 52)
            kiln.draw_rectangle(x + 2, y, size - 4, size - 4)

        opening = kiln.map(self.bass.cutoff, 150.0, 2400.0, 0.0, 1.0, clamp=True)
        kiln.set_color(255, 255, 255, 50)
        kiln.draw_rectangle(x0, height * 0.92, 16 * size, 6)
        kiln.set_color(*EMBER, 200)
        kiln.draw_rectangle(x0, height * 0.92, 16 * size * opening, 6)
        kiln.draw_bitmap_string_highlight(
            f"bar {self.seq.bar + 1}  beat {math.floor(beat) % 4 + 1}   swing {self.seq.swing:.2f}"
            "\nmouse x: swing   space: stop / start",
            10,
            20,
            kiln.Color.WHITE,
            kiln.Color.BLACK,
        )


if __name__ == "__main__":
    if "--frames" in sys.argv:
        kiln.set_sound_volume(0.0)  # a scripted run: play silently
    run_example(SequencerExample(), 1024, 768, "sequencer example")
