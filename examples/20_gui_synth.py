"""A synth you play and shape from a panel, with the sound drawn live.

One panel holds the whole instrument: sliders and a waveform choice bound to the analog Synth
(``synth.bind("cutoff", cutoff)`` makes the Synth follow the slider, including a preset load,
with no code in the frame loop), a keyboard to play it, and a spectrum and a scope that read the
master output (``kiln.master.spectrum``, ``kiln.master.waveform``), so turning a knob changes the
picture as it changes the sound. Click or drag across the keys, or click the strip and play the
computer keys a w s e d f t g y h u j k.

Try the "saw" waveform with the cutoff low and the filter envelope high for a pluck, then raise
the resonance until the filter whistles.

Under ``--frames N`` the sketch plays itself silently, so a scripted run has something to draw.

Needs the sound extra: pip install "kiln-gl[sound]".

Run: uv run python examples/20_gui_synth.py [--frames N]
"""

import sys

from _common import run_example

import kiln
from kiln.sound import note_to_freq

WIDTH, HEIGHT = 640, 500
EMBER = (255, 122, 69)
DEMO_TUNE = (57, 60, 64, 67, 64, 60, 62, 65, 69, 65)  # a few notes for --frames, one per 10 frames


class GuiSynthExample(kiln.App):
    def __init__(self, demo: bool = False):
        self.demo = demo

    def setup(self):
        kiln.clock.target_fps = 60
        self.synth = kiln.Synth(polyphony=6)
        self.synth.fx = [kiln.Reverb(mix=0.18)]
        self.synth.release = 0.5
        self.synth.filter_decay = 0.35
        self.synth.filter_sustain = 0.15
        self.held = set()  # MIDI notes sounding from the keyboard
        self.build_panel()

    def build_panel(self):
        self.gui = kiln.Gui("Analog synth", x=16, y=16, width=420)
        gui, synth = self.gui, self.synth
        with gui.folder("Filter"):
            cutoff = gui.slider("cutoff", 1400.0, 120.0, 9000.0, format="{:.0f} Hz")
            resonance = gui.slider("resonance", 0.35, 0.0, 0.95)
            drive = gui.slider("drive", 0.3, 0.0, 1.0)
            env = gui.slider("filter env", 2.5, 0.0, 6.0, tip="how far each note opens the filter")
        wave = gui.choice("wave", ["sine", "triangle", "saw", "pulse"], "saw")
        volume = gui.slider("volume", 0.8, 0.0, 1.0)
        synth.bind("cutoff", cutoff)
        synth.bind("resonance", resonance)
        synth.bind("drive", drive)
        synth.bind("filter_env_amount", env)
        synth.bind("osc1_wave", wave)
        synth.bind("osc2_wave", wave)
        synth.bind("volume", volume)
        gui.keyboard("keys", "C3", 2, on_note=self.press, on_release=self.release)
        gui.spectrum("spectrum", lambda: kiln.master.spectrum(64))
        gui.scope("scope", lambda: kiln.master.waveform(512))

    def press(self, note, velocity=0.8):
        if note not in self.held:
            self.held.add(note)
            self.synth.note_on(note_to_freq(note), velocity)

    def release(self, note):
        if note in self.held:
            self.held.discard(note)
            self.synth.note_off(note_to_freq(note))

    def update(self):
        frame = kiln.clock.frame
        if self.demo and frame % 10 == 0:
            if frame:
                self.release(DEMO_TUNE[(frame // 10 - 1) % len(DEMO_TUNE)])
            self.press(DEMO_TUNE[frame // 10 % len(DEMO_TUNE)])

    def draw(self):
        """A soft ember glow beside the panel that swells with the level."""
        kiln.background(11, 11, 16)
        loud = min(kiln.master.level() * 10.0, 1.0)
        kiln.blend(kiln.Blend.ADD)
        for scale, alpha in ((1.0, 14), (0.7, 22), (0.4, 34)):
            kiln.fill(EMBER[0], EMBER[1], EMBER[2], alpha)
            kiln.circle(540, 250, (50 + 90 * loud) * scale)
        kiln.blend(kiln.Blend.ALPHA)


if __name__ == "__main__":
    scripted = "--frames" in sys.argv
    if scripted:
        kiln.master.volume = 0.0  # play silently; the analysis still sees the sound
    run_example(GuiSynthExample(demo=scripted), WIDTH, HEIGHT, "gui synth example")
