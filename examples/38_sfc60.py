"""The SFC-60 on screen: a Juno-60 faceplate that plays and turns the sound.

`kiln.SynthPanel(synth, model="sfc60")` draws the SoundForce SFC-60 as its front plate, bound
to a `Synth` set up like a Juno-60. The window is sized to fit the plate on your screen, as
large as 85% of it allows. With the real SFC-60 plugged in, `panel.map` moves the on-screen
faders with it, and a MIDI keyboard plays the synth. With no hardware the mouse works on
every control. Needs the sound extra:
pip install "kiln-gl[sound]"; MIDI needs pip install "kiln-gl[midi]".

Run: uv run python examples/38_sfc60.py [--frames N]
"""

from _common import run_example

import kiln

PAD = 14  # window points of margin around the plate
SFC = "SFC-60"


def fit(fraction=0.85):
    """The scale and window size that fit the whole plate in `fraction` of the screen."""
    import glfw

    from kiln.gui.faceplate_layouts import SFC60

    width, height = SFC60["plate"]
    left, top, right, bottom = SFC60["extent"]
    w, h = (right - left) * width, (bottom - top) * height
    glfw.init()
    monitor = glfw.get_primary_monitor()
    if monitor:
        _, _, screen_w, screen_h = glfw.get_monitor_workarea(monitor)
    else:  # no display to ask (asleep, or a headless render): a laptop-sized work area
        screen_w, screen_h = 1440, 900
    scale = min(fraction * screen_w / w, fraction * screen_h / h)
    return scale, round(w * scale) + 2 * PAD, round(h * scale) + 2 * PAD


SCALE, WIDTH, HEIGHT = fit()


class Sfc60Example(kiln.App):
    def setup(self):
        self.synth = kiln.Synth(preset="chorus_pad")
        self.panel = kiln.SynthPanel(self.synth, model="sfc60", x=PAD, y=PAD, scale=SCALE)
        try:
            available = kiln.midi.inputs()
        except Exception:  # no midi extra: the plate works with the mouse
            available = []
        for name in available:
            if SFC in name:
                self.panel.map(kiln.MidiInput(name))
            elif "IAC" not in name:
                self.synth.play(kiln.MidiInput(name), channel=None)

    def draw(self):
        kiln.background(24, 24, 28)


if __name__ == "__main__":
    run_example(Sfc60Example(), WIDTH, HEIGHT, "SFC-60")
