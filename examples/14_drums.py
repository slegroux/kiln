"""A drum machine: a 16-step beat at 122 BPM that drives the picture.

Eight synthesised drums (``kiln.Kick``, ``kiln.Clap``, ``kiln.HiHat`` ... after the
TR-808 and TR-909) play a step pattern, one row each. The sketch keeps time from its
own clock in ``update()`` and hits each drum on its steps, and every hit lights the
picture: the kick pumps the big ring, the clap flashes the screen, the hats throw
sparks, and the spectrum glows along the bottom.

Controls:

- click a cell: off, then a hit, then an accent (``X``, louder and brighter), then off;
- space: stop and start;
- up and down arrows: tempo, 90 to 150 BPM.

Steps land on the frame they fall in, within one frame (about 17 ms). A sample-accurate
``Sequencer`` (item 13) will replace this clock.

Under ``--frames N`` the sketch plays silently. Needs the sound extra:
pip install "kiln-gl[sound]".

Run: uv run python examples/14_drums.py [--frames N]
"""

import math
import sys

import numpy as np
from _common import run_example

import kiln

STEPS = 16
BPM = 122.0
BACKGROUND = (12, 10, 18)
# (name, drum, volume, pattern): x is a hit, X an accent, . a rest.
TRACKS = [
    ("kick", kiln.Kick, 0.9, "X...X...X...X..."),
    ("clap", kiln.Clap, 0.55, "....X.......X..."),
    ("closed hat", kiln.HiHat, 0.35, "xx.xxx.xxx.xxx.x"),
    ("open hat", lambda: kiln.HiHat(open=True), 0.35, "..X...X...X...X."),
    ("snare", kiln.Snare, 0.4, "...............x"),
    ("rimshot", kiln.Rimshot, 0.35, "...x.......x...."),
    ("tom", kiln.Tom, 0.4, "..........x..x.."),
    ("cymbal", kiln.Cymbal, 0.25, "X..............."),
]
HUES = [0, 28, 140, 165, 45, 95, 200, 230]  # one colour per row
GRID_X, GRID_Y, CELL, GAP = 160, 40, 34, 4
N_BANDS = 48


class DrumsExample(kiln.App):
    def setup(self):
        self.names = [name for name, *_ in TRACKS]
        self.drums = []
        for _, make, volume, _ in TRACKS:
            drum = make()
            drum.volume = volume
            self.drums.append(drum)
        self.grid = [[{".": 0, "x": 1, "X": 2}[c] for c in pattern] for *_, pattern in TRACKS]
        self.bpm = BPM
        self.playing = True
        self.clock = 0.0  # seconds of sketch time
        self.next_step = 0  # the next step to play, counted from the start
        self.flash = np.zeros(len(TRACKS))  # each row's last hit, fading
        self.kick = 0.0
        self.sparks = []  # (x, y, vx, vy, life)
        self.bands = np.zeros(N_BANDS)
        self.hits = [0] * len(TRACKS)  # hits played per row (the tests read it)
        kiln.set_frame_rate(60)

    @property
    def step_s(self) -> float:
        return 60.0 / self.bpm / 4  # a sixteenth note

    def play_step(self, step: int) -> None:
        column = step % STEPS
        for row, drum in enumerate(self.drums):
            cell = self.grid[row][column]
            if cell:
                drum.hit(1.0 if cell == 2 else 0.7)
                self.hits[row] += 1
                self.flash[row] = 1.0 if cell == 2 else 0.7
                if self.names[row] == "kick":
                    self.kick = 1.0
                elif "hat" in self.names[row] or self.names[row] == "cymbal":
                    self.throw_sparks(row, 6 if cell == 2 else 3)

    def throw_sparks(self, row: int, count: int) -> None:
        width, height = kiln.get_window_size()
        for _ in range(count):
            angle = kiln.random(0, 2 * math.pi)
            speed = kiln.random(120, 420)
            self.sparks.append(
                [width * 0.5, height * 0.62, math.cos(angle) * speed, math.sin(angle) * speed, 1.0]
            )

    def update(self):
        # Sketch time is the frame time, clamped: a stall can't skip the beat, and an
        # offscreen render keeps a steady 60 fps tempo.
        dt = min(max(kiln.get_last_frame_time(), 1 / 60), 0.1)
        if self.playing:
            self.clock += dt
            while self.next_step * self.step_s <= self.clock:  # every step that has come
                self.play_step(self.next_step)
                self.next_step += 1
        self.flash *= math.exp(-dt / 0.12)
        self.kick *= math.exp(-dt / 0.18)
        for spark in self.sparks:
            spark[0] += spark[2] * dt
            spark[1] += spark[3] * dt
            spark[4] -= dt * 1.8
        self.sparks = [s for s in self.sparks if s[4] > 0]
        self.bands = kiln.get_spectrum(N_BANDS)

    def draw(self):
        width, height = kiln.get_window_size()
        clap = self.flash[self.names.index("clap")]
        kiln.background(*(int(c + 60 * clap) for c in BACKGROUND))
        self.draw_ring(width * 0.5, height * 0.62)
        for x, y, _, _, life in self.sparks:
            kiln.set_color(kiln.Color.from_hsb(150, 120, 255, int(255 * life)))
            kiln.draw_circle(x, y, 2 + 2 * life)
        self.draw_spectrum(width, height)
        self.draw_grid()
        kiln.set_color(255, 255, 255, 200)
        kiln.draw_bitmap_string(
            f"{self.bpm:.0f} BPM   click a cell: hit, accent, off   space: stop/start"
            "   up/down: tempo",
            GRID_X,
            GRID_Y - 14,
        )

    def draw_ring(self, x: float, y: float) -> None:
        radius = 70 + 90 * self.kick
        kiln.no_fill()
        kiln.set_line_width(3)
        for k in range(4):
            alpha = int(200 * (1 - k / 4) * (0.35 + 0.65 * self.kick))
            kiln.set_color(kiln.Color.from_hsb(8, 210, 255, alpha))
            kiln.draw_circle(x, y, radius + 14 * k * (1 + self.kick))
        kiln.fill()
        kiln.set_color(kiln.Color.from_hsb(12, 180, 255, int(80 + 150 * self.kick)))
        kiln.draw_circle(x, y, 30 + 40 * self.kick)

    def draw_spectrum(self, width: int, height: int) -> None:
        bar = width / N_BANDS
        for i, value in enumerate(self.bands):
            h = value * height * 0.28
            kiln.set_color(kiln.Color.from_hsb(10 + 200 * i / N_BANDS, 190, 255, 170))
            kiln.draw_rectangle(i * bar + 1, height - h, bar - 2, h)

    def draw_grid(self) -> None:
        playing = (self.next_step - 1) % STEPS
        for row, name in enumerate(self.names):
            y = GRID_Y + row * (CELL + GAP)
            glow = self.flash[row]
            kiln.set_color(kiln.Color.from_hsb(HUES[row], 160, 150 + int(105 * glow)))
            kiln.draw_bitmap_string(name, 20, y + CELL * 0.6)
            for column in range(STEPS):
                x = GRID_X + column * (CELL + GAP)
                cell = self.grid[row][column]
                lit = column == playing and self.playing
                brightness = (60, 170, 255)[cell]
                alpha = 255 if lit else (90 if cell == 0 else 210)
                if column % 4 == 0 and cell == 0:
                    brightness = 85  # mark the beats
                saturation = 150 if cell else 30
                kiln.set_color(kiln.Color.from_hsb(HUES[row], saturation, brightness, alpha))
                kiln.draw_rectangle(x, y, CELL, CELL)
                if lit:
                    kiln.no_fill()
                    kiln.set_color(255, 255, 255, 220)
                    kiln.draw_rectangle(x - 2, y - 2, CELL + 4, CELL + 4)
                    kiln.fill()

    def cell_at(self, x: float, y: float):
        column = int((x - GRID_X) // (CELL + GAP))
        row = int((y - GRID_Y) // (CELL + GAP))
        if 0 <= row < len(TRACKS) and 0 <= column < STEPS:
            return row, column
        return None

    def mouse_pressed(self, x, y, button):
        cell = self.cell_at(x, y)
        if cell is not None:
            row, column = cell
            self.grid[row][column] = (self.grid[row][column] + 1) % 3

    def key_pressed(self, key):
        if key == ord(" "):
            self.playing = not self.playing
        elif key == kiln.Key.UP:
            self.bpm = min(self.bpm + 2, 150.0)
        elif key == kiln.Key.DOWN:
            self.bpm = max(self.bpm - 2, 90.0)
        else:
            return
        # Keep the playhead where it is when the tempo or the transport changes.
        self.clock = self.next_step * self.step_s


if __name__ == "__main__":
    if "--frames" in sys.argv:
        kiln.set_sound_volume(0.0)  # a scripted run plays silently
    run_example(DrumsExample(), 1024, 600, "drums example")
