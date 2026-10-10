"""A live sound visualizer: a synth plays, and its spectrum, waveform and level draw the picture.

A bass and a lead synth play a four-chord loop (Am, F, C, G), and you hear it.
Every frame the sketch reads the sound back and draws:

- the spectrum, 64 log-spaced bands low to high, as coloured bars with falling peak
  caps and a faint reflection (`kiln.get_spectrum`);
- the waveform, a steady oscilloscope line (`kiln.get_waveform`);
- pulsing rings and a glowing core that swell with the loudness (`kiln.get_level`).

Controls (what you do changes the sound, and the picture follows):

- move the mouse up and down: the lead's filter cutoff, dark (200 Hz) to bright (9 kHz).
  The bars on the right of the spectrum rise and fall with it.
- move the mouse left and right: transpose the whole tune, -12 to +12 semitones.
  The bars slide along the spectrum.
- press `m`: switch between the synth and your microphone (macOS asks once for
  permission). Nothing from the microphone is played back, so there is no feedback.
  `--mic` starts on the microphone.

Under `--frames N` the sketch plays silently, and under KILN_AUDIO=offline it
has no device at all (tests and docs).

Needs the sound extra: pip install "kiln-gl[sound]".

Run: uv run python examples/11_audio_reactive.py [--frames N] [--mic]
"""

import sys

import numpy as np
from _common import run_example

import kiln

N_BANDS = 64  # spectrum bands, low pitch to high
N_WAVE = 512  # waveform samples drawn
STEP_S = 0.25  # one sixteenth note: 4 steps a second
STEPS_PER_CHORD = 16
GATE_S = 0.18  # a note is held this long within its step, then released
PEAK_FALL_PER_S = 0.7  # how fast the peak caps fall, in full bar heights a second
SYNTH_GAIN = 12.0  # the rings swell this much with the synth's level (it peaks near -12 dBFS)
MIC_GAIN = 8.0  # and this much with a microphone's
DARK_HZ, BRIGHT_HZ = 200.0, 9000.0
BACKGROUND = (10, 9, 16)

# Am, F, C, G as (bass root, chord tones for the lead), in Hz.
CHORDS = [
    (55.00, [220.00, 261.63, 329.63]),
    (43.65, [174.61, 220.00, 261.63]),
    (65.41, [196.00, 261.63, 329.63]),
    (49.00, [196.00, 246.94, 293.66]),
]
ARP = [0, 1, 2, 1, 2, 1, 0, 1, 2, 1, 2, 1, 2, 1, 0, 1]  # which chord tone, per step
BASS_STEPS = (0, 6, 8, 14)  # steps where the bass plays


class AudioReactiveExample(kiln.App):
    def __init__(self, mic: bool = False):
        self.mic = mic

    def setup(self):
        self.bass = kiln.Synth()
        self.bass.volume = 1.0
        self.bass.cutoff = 300
        self.lead = kiln.Synth()
        self.lead.volume = 0.6
        self.bands = np.zeros(N_BANDS)
        self.peaks = np.zeros(N_BANDS)
        self.level = 0.0
        self.wave = np.zeros(N_WAVE)
        self.transpose = 1.0
        self.cutoff = 3000.0
        self.stream_has_input = False
        self.message = ""
        self.clock = 0.0  # seconds of sketch time: the score and the peak caps keep real time
        self.step = -1
        self.gate_open = False
        # A rainbow from red (lows) round to violet (highs), one colour per band.
        self.colors = np.array(
            [kiln.Color.from_hsb(8 + 190 * i / (N_BANDS - 1), 200, 255) for i in range(N_BANDS)]
        )[:, :3].astype(float)
        kiln.set_background_auto(False)
        kiln.set_frame_rate(60)
        if self.mic:
            self.use_microphone()

    @property
    def source(self):
        return "input" if self.mic else "output"

    def use_microphone(self):
        if not self.stream_has_input:
            try:
                kiln.SoundStream().setup(input_channels=1)  # the microphone feeds the analysis
            except (ValueError, RuntimeError) as error:
                self.message = f"no microphone: {error}"
                self.mic = False
                return
            self.stream_has_input = True
        self.message = ""
        self.mic = True
        self.bass.note_off()
        self.lead.note_off()

    def key_pressed(self, key):
        if key == ord("m"):
            if self.mic:
                self.mic = False
            else:
                self.use_microphone()

    def play(self):
        """The score: a note on every step, a release near its end."""
        step = int(self.clock / STEP_S)
        bar = step // STEPS_PER_CHORD % len(CHORDS)
        beat = step % STEPS_PER_CHORD
        root, tones = CHORDS[bar]
        if step != self.step:
            self.step = step
            octave = 2 if beat % 8 == 7 else 1
            self.lead.note_on(tones[ARP[beat]] * octave * self.transpose)
            if beat in BASS_STEPS:
                self.bass.note_on(root * self.transpose)
            self.gate_open = True
        elif self.gate_open and self.clock - step * STEP_S >= GATE_S:
            self.lead.note_off()
            self.bass.note_off()
            self.gate_open = False
        self.lead.cutoff = self.cutoff

    def update(self):
        width, height = kiln.get_window_size()
        # The mouse tunes the sound: x transposes in whole semitones, y turns the filter.
        semitones = round(kiln.map(self.mouse_x, 0, width, -12, 12, clamp=True))
        self.transpose = 2.0 ** (semitones / 12)
        t = kiln.map(self.mouse_y, height, 0, 0.0, 1.0, clamp=True)
        self.cutoff = DARK_HZ * (BRIGHT_HZ / DARK_HZ) ** t
        # Sketch time is the frame time, but never more than 0.1 s or less than 1/60 s, so a
        # stall can't skip the tune and offscreen renders keep a steady 60 fps tempo.
        dt = min(max(kiln.get_last_frame_time(), 1 / 60), 0.1)
        self.clock += dt
        if not self.mic:
            self.play()
        # Read the sound once per frame; the bands and the level are smoothed by its clock.
        self.bands = kiln.get_spectrum(N_BANDS, self.source)
        self.level = kiln.get_level(self.source)
        self.wave = kiln.get_waveform(N_WAVE, self.source)
        self.peaks = np.maximum(self.bands, self.peaks - PEAK_FALL_PER_S * dt)

    def draw(self):
        width, height = kiln.get_window_size()
        kiln.enable_alpha_blending()
        kiln.background(*BACKGROUND)
        cy = 0.30 * height  # the heart and the oscilloscope share this line
        self.draw_heart(width / 2, cy, 0.22 * height)
        self.draw_scope(width, cy, 0.14 * height)
        self.draw_bars(width, 0.60 * height, 0.86 * height, 0.46 * height)
        label = "microphone" if self.mic else f"synth  cutoff {self.cutoff:5.0f} Hz"
        kiln.draw_bitmap_string_highlight(
            f"{label}   level {self.level:4.2f}\n"
            "mouse: x transposes, y turns the filter   m: microphone"
            + (f"\n{self.message}" if self.message else ""),
            10,
            10,
            kiln.Color.WHITE,
            kiln.Color(*BACKGROUND),
        )

    def draw_heart(self, cx, cy, size):
        """Rings that ripple outward with the loudness, around a glowing core."""
        loud = min((MIC_GAIN if self.mic else SYNTH_GAIN) * self.level, 1.0)
        kiln.no_fill()
        for i in range(6):
            reach = size * (0.35 + 0.22 * i) * (1.0 + 0.9 * loud * (i + 1) / 6)
            kiln.set_line_width(2 + 3 * loud)
            kiln.set_color(*kiln.Color.from_hsb(8 + 22 * i, 190, 255, 200 - 28 * i))
            kiln.draw_circle(cx, cy, reach)
        kiln.fill()
        kiln.enable_blend_mode(kiln.BlendMode.ADD)
        for scale, color in (
            (1.0, (90, 25, 40, 90)),
            (0.6, (200, 70, 50, 120)),
            (0.3, (255, 180, 110, 200)),
        ):
            kiln.set_color(*color)
            kiln.draw_circle(cx, cy, size * (0.25 + 0.75 * loud) * scale)
        kiln.enable_alpha_blending()

    def draw_scope(self, width, cy, amplitude):
        """The waveform as a line, left to right."""
        x = np.linspace(0, width, N_WAVE)
        y = cy - amplitude * np.clip(self.wave * 3.0, -1.0, 1.0)
        points = np.column_stack([x, y])
        kiln.set_line_width(2.5)
        kiln.enable_blend_mode(kiln.BlendMode.ADD)
        kiln.draw_lines(points[:-1], points[1:], (120, 230, 255, 230))
        kiln.enable_alpha_blending()

    def draw_bars(self, width, top, base, tall):
        """The spectrum as bars from ``base`` up, with peak caps and a reflection below."""
        slot = width / N_BANDS
        x = np.arange(N_BANDS) * slot + slot * 0.12
        heights = tall * self.bands**1.2
        size = np.column_stack([np.full(N_BANDS, slot * 0.76), np.maximum(heights, 2.0)])
        bright = 120 + 135 * self.bands
        kiln.draw_rectangles(
            np.column_stack([x, base - size[:, 1]]), size, np.column_stack([self.colors, bright])
        )
        # The reflection: the same bars, shorter and faint, hanging below the base.
        mirror = np.column_stack([np.full(N_BANDS, slot * 0.76), 0.35 * size[:, 1]])
        kiln.draw_rectangles(
            np.column_stack([x, np.full(N_BANDS, base + 4.0)]),
            mirror,
            np.column_stack([self.colors, 55 * np.ones(N_BANDS)]),
        )
        # Peak caps fall slowly after each bar.
        caps = base - tall * self.peaks**1.2 - 5
        kiln.draw_rectangles(
            np.column_stack([x, caps]),
            np.column_stack([np.full(N_BANDS, slot * 0.76), np.full(N_BANDS, 3.0)]),
            (255, 255, 255, 190),
        )


if __name__ == "__main__":
    mic = "--mic" in sys.argv
    if mic:
        sys.argv.remove("--mic")
    if "--frames" in sys.argv:
        # A scripted run: play silently (the analysis still sees the sound).
        kiln.set_sound_volume(0.0)
    run_example(AudioReactiveExample(mic=mic), 1024, 768, "audio reactive example")
