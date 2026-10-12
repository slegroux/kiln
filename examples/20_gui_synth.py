"""A synth you play and shape from a panel, with the sound drawn live.

A panel of sliders and a waveform choice are bound to the analog Synth: ``synth.bind("cutoff",
cutoff)`` makes the Synth follow the slider, including a preset load, with no code in the frame
loop. A keyboard along the bottom plays it: click or drag across the keys, or use the computer
keys a w s e d f t g y h u j k (a piano layout from middle C). The spectrum and the waveform behind
the keys come from the sound itself (``kiln.get_spectrum``, ``kiln.get_waveform``), so turning a
knob changes the picture as it changes the sound.

Try the "saw" waveform with the cutoff low and the filter envelope high for a pluck, then raise
the resonance until the filter whistles.

Under ``--frames N`` the sketch plays itself silently, so a scripted run has something to draw.

Needs the sound extra: pip install "kiln-gl[sound]".

Run: uv run python examples/20_gui_synth.py [--frames N]
"""

import sys

import numpy as np
from _common import run_example

import kiln
from kiln.sound import note_to_freq

WIDTH, HEIGHT = 1024, 640
BACKGROUND = (11, 11, 16)
EMBER = (255, 122, 69)
PANEL_W = 260
SCOPE_X = PANEL_W + 40  # the visuals sit to the right of the panel
KEYS_Y, KEYS_H = 500, 124
N_BANDS = 56
N_WAVE = 512
FIRST_NOTE, LAST_NOTE = 48, 72  # C3 to C5 on the drawn keyboard
BLACK = {1, 3, 6, 8, 10}  # pitch classes drawn as black keys
# The computer keys, as a piano's row: a w s e d f t g y h u j k is C4 to C5.
COMPUTER_KEYS = {ord(c): 60 + i for i, c in enumerate("awsedftgyhujk")}
DEMO_TUNE = (57, 60, 64, 67, 64, 60, 62, 65, 69, 65)  # a few notes for --frames, one per 10 frames


def white_keys():
    return [n for n in range(FIRST_NOTE, LAST_NOTE + 1) if n % 12 not in BLACK]


class GuiSynthExample(kiln.App):
    def __init__(self, demo: bool = False):
        self.demo = demo

    def setup(self):
        kiln.set_frame_rate(60)
        kiln.set_background_auto(False)
        self.synth = kiln.Synth(polyphony=6)
        self.synth.fx = [kiln.Reverb(mix=0.18)]
        self.synth.release = 0.5
        self.synth.filter_decay = 0.35
        self.synth.filter_sustain = 0.15
        self.build_panel()
        self.held = set()  # MIDI notes sounding from the keys or the mouse
        self.mouse_note = None
        self.bands = np.zeros(N_BANDS)
        self.peaks = np.zeros(N_BANDS)
        self.wave = np.zeros(N_WAVE)
        self.level = 0.0
        self.colors = np.array(
            [kiln.Color.from_hsb(8 + 40 * i / (N_BANDS - 1), 200, 255) for i in range(N_BANDS)]
        )[:, :3].astype(float)

    def build_panel(self):
        self.gui = kiln.Gui("Analog synth", width=PANEL_W)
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

    # --- playing ---------------------------------------------------------------------

    def press(self, note):
        if note not in self.held:
            self.held.add(note)
            self.synth.note_on(note_to_freq(note))

    def release(self, note):
        if note in self.held:
            self.held.discard(note)
            self.synth.note_off(note_to_freq(note))

    def key_pressed(self, key):
        if key in COMPUTER_KEYS:
            self.press(COMPUTER_KEYS[key])

    def key_released(self, key):
        if key in COMPUTER_KEYS:
            self.release(COMPUTER_KEYS[key])

    def key_rect(self, note):
        """(x, y, w, h) of a key on the drawn keyboard."""
        whites = white_keys()
        width = (WIDTH - 2 * 16) / len(whites)
        if note % 12 in BLACK:
            lower = whites.index(note - 1)
            return 16 + (lower + 0.68) * width, KEYS_Y, width * 0.64, KEYS_H * 0.6
        return 16 + whites.index(note) * width, KEYS_Y, width, KEYS_H

    def note_at(self, x, y):
        for note in sorted(range(FIRST_NOTE, LAST_NOTE + 1), key=lambda n: n % 12 not in BLACK):
            kx, ky, kw, kh = self.key_rect(note)
            if kx <= x < kx + kw and ky <= y < ky + kh:
                return note
        return None

    def mouse_pressed(self, x, y, button):
        self.slide_to(self.note_at(x, y))

    def mouse_dragged(self, x, y, button):
        if self.mouse_note is not None:
            self.slide_to(self.note_at(x, y))

    def mouse_released(self, x, y, button):
        self.slide_to(None)

    def slide_to(self, note):
        if note != self.mouse_note:
            if self.mouse_note is not None:
                self.release(self.mouse_note)
            self.mouse_note = note
            if note is not None:
                self.press(note)

    # --- frame -----------------------------------------------------------------------

    def update(self):
        frame = kiln.get_frame_num()
        if self.demo and frame % 10 == 0:
            if frame:
                self.release(DEMO_TUNE[(frame // 10 - 1) % len(DEMO_TUNE)])
            self.press(DEMO_TUNE[frame // 10 % len(DEMO_TUNE)])
        self.bands = kiln.get_spectrum(N_BANDS)
        self.level = kiln.get_level()
        self.wave = kiln.get_waveform(N_WAVE)
        self.peaks = np.maximum(self.bands, self.peaks - 0.7 / 60)

    def draw(self):
        kiln.enable_alpha_blending()
        kiln.background(*BACKGROUND)
        self.draw_glow()
        self.draw_bars()
        self.draw_scope()
        self.draw_keys()
        kiln.draw_bitmap_string_highlight(
            "click or drag the keys, or play  a w s e d f t g y h u j k",
            SCOPE_X,
            16,
            kiln.Color.WHITE,
            kiln.Color(*BACKGROUND),
        )

    def draw_glow(self):
        """A soft ember glow behind the sound that swells with the level."""
        loud = min(self.level * 10.0, 1.0)
        kiln.enable_blend_mode(kiln.BlendMode.ADD)
        for scale, alpha in ((1.0, 14), (0.7, 22), (0.4, 34)):
            kiln.set_color(EMBER[0], EMBER[1], EMBER[2], alpha)
            kiln.draw_circle(SCOPE_X + (WIDTH - SCOPE_X) / 2, 300, (120 + 200 * loud) * scale)
        kiln.enable_alpha_blending()

    def draw_bars(self):
        left, right = SCOPE_X, WIDTH - 16
        slot = (right - left) / N_BANDS
        base, tall = 440.0, 300.0
        x = left + np.arange(N_BANDS) * slot + slot * 0.12
        heights = np.maximum(tall * self.bands**1.1, 2.0)
        size = np.column_stack([np.full(N_BANDS, slot * 0.76), heights])
        kiln.draw_rectangles(
            np.column_stack([x, base - heights]),
            size,
            np.column_stack([self.colors, 110 + 145 * self.bands]),
        )
        caps = base - tall * self.peaks**1.1 - 5
        kiln.draw_rectangles(
            np.column_stack([x, caps]),
            np.column_stack([np.full(N_BANDS, slot * 0.76), np.full(N_BANDS, 3.0)]),
            (255, 255, 255, 170),
        )

    def draw_scope(self):
        left, right = SCOPE_X, WIDTH - 16
        xs = np.linspace(left, right, N_WAVE)
        ys = 150.0 - 70.0 * np.clip(self.wave * 3.0, -1.0, 1.0)
        points = np.column_stack([xs, ys])
        kiln.set_line_width(2.5)
        kiln.enable_blend_mode(kiln.BlendMode.ADD)
        kiln.draw_lines(points[:-1], points[1:], (120, 230, 255, 230))
        kiln.enable_alpha_blending()

    def draw_keys(self):
        notes = sorted(range(FIRST_NOTE, LAST_NOTE + 1), key=lambda n: n % 12 in BLACK)
        for note in notes:
            x, y, w, h = self.key_rect(note)
            black = note % 12 in BLACK
            down = note in self.held
            if down:
                kiln.set_color(*EMBER)
            else:
                kiln.set_color(*((22, 22, 30) if black else (232, 230, 238)))
            kiln.draw_rect_rounded(x + 1, y, w - 2, h, 4)


if __name__ == "__main__":
    scripted = "--frames" in sys.argv
    if scripted:
        kiln.set_sound_volume(0.0)  # play silently; the analysis still sees the sound
    run_example(GuiSynthExample(demo=scripted), WIDTH, HEIGHT, "gui synth example")
