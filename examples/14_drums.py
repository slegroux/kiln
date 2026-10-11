"""A drum machine you can see: a 16-step beat at 122 BPM that lights the picture.

Eight synthesised drums (``kiln.Kick``, ``kiln.Clap``, ``kiln.HiHat`` ... after the
TR-808 and TR-909) play on a ``kiln.Sequencer``, one row of the grid each, every hit
on its exact sample. The picture follows the beat as it is heard
(``Sequencer.beat``): the kick pumps the sun, the clap flashes the sky, the hats
throw sparks, the cymbal sends out a wave, and the grid lights each step as it plays.

Controls:

- click a cell: off, then a hit, then an accent (``X``, louder and brighter), then off;
- space: stop, and start again from the top;
- up and down arrows: tempo, 90 to 150 BPM.

Under ``--frames N`` the sketch plays silently. Needs the sound extra:
pip install "kiln-gl[sound]".

Run: uv run python examples/14_drums.py [--frames N]
"""

import math
import sys

from _common import run_example

import kiln

WIDTH, HEIGHT = 1024, 768
STEPS = 16
BPM = 122.0
BACKGROUND = (10, 9, 16)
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
HUES = [8, 30, 150, 170, 48, 100, 205, 235]  # one colour per row (0..255 hue)
CELL, GAP = 30, 6
GRID_W = STEPS * (CELL + GAP) - GAP
GRID_X = (WIDTH - GRID_W) // 2
GRID_Y = 396
SUN_X, SUN_Y = WIDTH / 2, 196  # the sun stays above the grid: its widest wave is 190 px
WAVE_S = 1.6  # how long a cymbal wave travels
N_BANDS = 64
SYMBOLS = ".xX"


class DrumsExample(kiln.App):
    def setup(self):
        kiln.set_frame_rate(60)
        self.names = [name for name, *_ in TRACKS]
        self.drums = []
        for _, make, volume, _ in TRACKS:
            drum = make()
            drum.volume = volume
            self.drums.append(drum)
        self.grid = [[SYMBOLS.index(c) for c in pattern] for *_, pattern in TRACKS]
        self.seq = kiln.Sequencer(bpm=BPM)
        for row in range(len(TRACKS)):
            self.send_row(row)
        self.seq.start()
        self.heard = -1  # the last step heard, counted from the start
        self.flash = [0.0] * len(TRACKS)  # each row's last hit, fading
        self.pump = 0.0  # the kick
        self.sky = 0.0  # the clap
        self.waves = []  # cymbal waves: [age in seconds, strength]
        self.sparks = []  # [x, y, vx, vy, life, hue]
        self.bands = [0.0] * N_BANDS
        self.hits = [0] * len(TRACKS)  # hits heard per row (the tests read it)

    def send_row(self, row: int) -> None:
        """Gives the sequencer this row's pattern (it applies from the next step)."""
        self.seq.pattern(self.drums[row], "".join(SYMBOLS[c] for c in self.grid[row]))

    def on_step(self, step: int) -> None:
        """A step has just been heard: light what played on it."""
        column = step % STEPS
        for row, name in enumerate(self.names):
            cell = self.grid[row][column]
            if not cell:
                continue
            strength = 1.0 if cell == 2 else 0.7
            self.hits[row] += 1
            self.flash[row] = strength
            if name == "kick":
                self.pump = strength
            elif name == "clap":
                self.sky = strength
            elif name == "cymbal":
                self.waves.append([0.0, strength])
            elif "hat" in name:
                self.throw_sparks(10 if cell == 2 else 5, HUES[row])

    def throw_sparks(self, count: int, hue: float) -> None:
        for _ in range(count):
            angle = kiln.random(0, 2 * math.pi)
            speed = kiln.random(90, 260)
            radius = 70 + 30 * self.pump
            x = SUN_X + math.cos(angle) * radius
            y = SUN_Y + math.sin(angle) * radius
            self.sparks.append([x, y, math.cos(angle) * speed, math.sin(angle) * speed, 1.0, hue])

    def update(self):
        dt = min(max(kiln.get_last_frame_time(), 1 / 120), 0.1)
        if self.seq.playing:
            step = int(self.seq.beat * self.seq.steps_per_beat)
            for heard in range(self.heard + 1, step + 1):
                self.on_step(heard)
            self.heard = max(self.heard, step)
        self.flash = [f * math.exp(-dt / 0.15) for f in self.flash]
        self.pump *= math.exp(-dt / 0.2)
        self.sky *= math.exp(-dt / 0.12)
        for wave in self.waves:
            wave[0] += dt
        self.waves = [w for w in self.waves if w[0] < WAVE_S]
        for spark in self.sparks:
            spark[0] += spark[2] * dt
            spark[1] += spark[3] * dt
            spark[2] *= 0.985
            spark[3] *= 0.985
            spark[4] -= dt * 1.4
        # Sparks stop short of the grid: the picture above, the instrument below.
        self.sparks = [s for s in self.sparks if s[4] > 0 and s[1] < GRID_Y - 40]
        self.bands = kiln.get_spectrum(N_BANDS)

    def draw(self):
        kiln.background(*(int(c + 26 * self.sky) for c in BACKGROUND))
        self.draw_spectrum()
        kiln.enable_blend_mode(kiln.BlendMode.ADD)
        self.draw_sun()
        for x, y, _, _, life, hue in self.sparks:
            kiln.set_color(kiln.Color.from_hsb(hue, 120, 255, int(230 * life)))
            kiln.draw_circle(x, y, 1.5 + 2.0 * life)
        kiln.enable_blend_mode(kiln.BlendMode.ALPHA)
        self.draw_grid()
        stopped = "" if self.seq.playing else "   (stopped)"
        kiln.set_color(255, 255, 255, 150)
        kiln.draw_bitmap_string(
            f"{self.seq.bpm:.0f} BPM   bar {self.seq.bar + 1}{stopped}", GRID_X, GRID_Y - 30
        )
        kiln.set_color(255, 255, 255, 90)
        kiln.draw_bitmap_string(
            "click: hit, accent, off    space: stop / start    up / down: tempo",
            GRID_X,
            GRID_Y + len(TRACKS) * (CELL + GAP) + 14,
        )

    def draw_sun(self) -> None:
        pump = self.pump
        kiln.no_fill()
        kiln.set_line_width(2)
        # Cymbal waves: wide, faint rings that travel out and fade.
        for age, strength in self.waves:
            alpha = int(110 * strength * (1 - age / WAVE_S))
            kiln.set_color(kiln.Color.from_hsb(HUES[7], 110, 255, alpha))
            kiln.draw_circle(SUN_X, SUN_Y, 80 + 110 * age / WAVE_S)
        # The kick's halo: rings that open with each beat.
        for k in range(5):
            alpha = int((0.12 + 0.5 * pump) * 255 * (1 - k / 5))
            kiln.set_color(kiln.Color.from_hsb(10 + 6 * k, 200, 255, alpha))
            kiln.draw_circle(SUN_X, SUN_Y, 62 + 22 * pump + k * (9 + 16 * pump))
        kiln.fill()
        # The sun: soft layers, brightest at the core.
        for k in range(6):
            radius = (58 + 26 * pump) * (1 - k / 7)
            kiln.set_color(kiln.Color.from_hsb(14 + 5 * k, 220 - 25 * k, 255, 40 + 20 * k))
            kiln.draw_circle(SUN_X, SUN_Y, radius)

    def draw_spectrum(self) -> None:
        # A quiet horizon behind everything: short, faint bars along the bottom edge.
        bar = WIDTH / N_BANDS
        base = HEIGHT - 6
        for i, value in enumerate(self.bands):
            h = 3 + value * 36
            kiln.set_color(kiln.Color.from_hsb(10 + 180 * i / N_BANDS, 150, 200, 45))
            kiln.draw_rect_rounded(i * bar + 2, base - h, bar - 4, h, 2)

    def draw_grid(self) -> None:
        current = self.heard % STEPS if self.seq.playing and self.heard >= 0 else -1
        for row, name in enumerate(self.names):
            y = GRID_Y + row * (CELL + GAP)
            glow = self.flash[row]
            hue = HUES[row]
            kiln.set_color(kiln.Color.from_hsb(hue, 150, 140 + int(115 * glow)))
            kiln.draw_bitmap_string(name, GRID_X - 110, y + CELL * 0.65)
            for column in range(STEPS):
                x = GRID_X + column * (CELL + GAP)
                cell = self.grid[row][column]
                lit = column == current and cell
                if cell:
                    brightness = (170, 255)[cell - 1]
                    kiln.set_color(kiln.Color.from_hsb(hue, 170, brightness, 255 if lit else 200))
                else:
                    shade = 34 if column % 4 else 46  # mark the beats
                    kiln.set_color(shade, shade - 2, shade + 10)
                kiln.draw_rect_rounded(x, y, CELL, CELL, 6)
                if lit:  # a glow around the cell that is sounding
                    kiln.enable_blend_mode(kiln.BlendMode.ADD)
                    kiln.set_color(kiln.Color.from_hsb(hue, 120, 255, int(150 * glow)))
                    kiln.draw_rect_rounded(x - 4, y - 4, CELL + 8, CELL + 8, 9)
                    kiln.enable_blend_mode(kiln.BlendMode.ALPHA)
        if current >= 0:  # the playhead: a thin bar over the column being heard
            x = GRID_X + current * (CELL + GAP)
            kiln.set_color(255, 255, 255, 160)
            kiln.draw_rect_rounded(x, GRID_Y - 10, CELL, 3, 1.5)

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
            self.send_row(row)

    def key_pressed(self, key):
        if key == ord(" "):
            if self.seq.playing:
                self.seq.stop()
            else:
                self.heard = -1
                self.seq.start()
        elif key == kiln.Key.UP:
            self.seq.bpm = min(self.seq.bpm + 2, 150.0)
        elif key == kiln.Key.DOWN:
            self.seq.bpm = max(self.seq.bpm - 2, 90.0)


if __name__ == "__main__":
    if "--frames" in sys.argv:
        kiln.set_sound_volume(0.0)  # a scripted run plays silently
    run_example(DrumsExample(), WIDTH, HEIGHT, "drums example")
