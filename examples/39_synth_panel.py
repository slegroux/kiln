"""A whole Synth on screen: knobs, choices and toggles for every control, in four styles.

`kiln.SynthPanel` draws a Synth's controls as panels and binds each to the sound, so a
turn changes what you hear. The number keys pick the layout, `panel.model`: it rebuilds the
panels in place and the sound stays. MIDI is optional: a keyboard plays the synth
(`Synth.play`), and an SFC-60 moves the knobs through its built-in map (`panel.map`). Click
the on-screen keyboard and play the computer keys otherwise. Set SoundForce controllers to
Jump pickup so a slider only takes over when it passes the knob. Needs the sound extra:
pip install "kiln-gl[sound]"; MIDI needs pip install "kiln-gl[midi]".

Controls:

- 1: every control; 2: Minimoog; 3: Juno-60; 4: Prophet-5; 5: OB-X;
- the panels' knobs, the preset buttons and the keyboard, with the mouse.

Run: uv run python examples/39_synth_panel.py [--frames N]
"""

from _common import run_example

import kiln

MODELS = {"1": "all", "2": "moog", "3": "juno", "4": "prophet", "5": "obx"}
SFC = "SFC-60"


class SynthPanelExample(kiln.App):
    def setup(self):
        self.synth = kiln.Synth(preset="chorus_pad")
        self.panel = kiln.SynthPanel(self.synth, model="juno", x=12, y=12)
        try:
            available = kiln.midi.inputs()
        except Exception:  # no midi extra: the panel works with the mouse
            available = []
        for name in available:
            if SFC in name:
                self.panel.map(kiln.MidiInput(name))
            elif "SFC" not in name and "IAC" not in name:
                self.synth.play(kiln.MidiInput(name), channel=None)

    def key_pressed(self, key):
        model = MODELS.get(chr(key)) if isinstance(key, int) and 0 <= key < 0x110000 else None
        if model:
            self.panel.model = model

    def draw(self):
        kiln.background(11, 11, 16)


if __name__ == "__main__":
    run_example(SynthPanelExample(), 1100, 860, "Synth panel")
