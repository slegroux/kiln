"""Reactors: a Live track moves a shape, one line per mapping.

Five rows, one for each reactor in `kiln.react`, all fed by three tracks of a Live Set:

- `Pulse`: the square lights on each kick and falls; a harder kick lights it brighter.
- `Step`: each hi-hat hit moves the light one dot along.
- `Slot`: each note of the chords lights the key of its pitch, low to high, and it falls.
- `Follow`: the bar is as long as the hi-hats are loud, against the loudest they have been.
- `Hold`: the chord's keys stay lit for as long as the chord sounds.

Each reactor is made once and updated with its track every frame; what it returns, a level
from 0 to 1 or a row of them, is all the drawing uses. The sketch plays a five-second
recording of a Live Set over and over (`kiln.live.Set.replay`), so it runs without Ableton;
with the Kiln Tap device on your tracks, `kiln.live.Set(7400)` in its place reads Live as it
plays.

Keys    esc quit

Run: uv run python examples/41_live_react.py [--frames N] [--still PATH]
"""

from pathlib import Path

from _common import run_example

import kiln

W, H = 800, 480
TAKE = Path(__file__).parent.parent / "tests" / "data" / "notes.jsonl"
TAKE_SECONDS = 5.5  # the recording's length, and a short rest before it starts again
LEFT, ROW = 220, 88  # where the shapes start, and the height of a row
DARK, WARM, COOL = (30, 30, 40), (255, 180, 64), (90, 200, 255)


def lit(level, color):
    """``color`` at ``level``, over the dark of a shape that is out."""
    kiln.fill(*(d + (c - d) * level for d, c in zip(DARK, color, strict=True)))


class LiveReact(kiln.App):
    def setup(self):
        self.kick = kiln.react.Pulse(fall=0.25)
        self.hats = kiln.react.Step(8)
        self.keys = kiln.react.Slot(12)
        self.loud = kiln.react.Follow(ease=0.1)
        self.chord = kiln.react.Hold(12, release=0.6)
        self.rows = []
        self.rewind()

    def rewind(self):
        self.live = kiln.live.Set.replay(TAKE)
        self.played = 0.0

    def track(self, name):
        """The Set's track of that name, or None until its device has said so."""
        return next((t for t in self.live.tracks if t.name == name), None)

    def update(self):
        dt = kiln.clock.dt
        self.played += dt
        if self.played > TAKE_SECONDS:
            self.live.close()
            self.rewind()
        self.live.update(dt)
        kick, chords, hats = self.track("KICK"), self.track("CHORDS"), self.track("HATS")
        self.rows = [
            ("Pulse: the kick", self.kick.update(kick, dt)),
            ("Step: the hi-hats", self.hats.update(hats, dt)),
            ("Slot: the chords' notes", self.keys.update(chords, dt)),
            ("Follow: how loud the hats", self.loud.update(hats, dt)),
            ("Hold: the chords", self.chord.update(chords, dt)),
        ]

    def draw(self):
        kiln.background(10, 10, 16)
        kiln.stroke(None)
        for row, (label, value) in enumerate(self.rows):
            y = 30 + row * ROW
            kiln.fill(150, 150, 160)
            kiln.text(label, 16, y + 22)
            if label.startswith("Pulse"):
                lit(value, WARM)
                kiln.rect(LEFT, y, 56, 56)
            elif label.startswith("Follow"):
                lit(0.0, COOL)
                kiln.rect(LEFT, y + 16, 540, 24)
                lit(1.0, COOL)
                kiln.rect(LEFT, y + 16, 540 * value, 24)
            else:
                color = WARM if label.startswith("Step") else COOL
                for i, level in enumerate(value):
                    lit(level, color)
                    kiln.rect(LEFT + i * 45, y, 37, 56)


if __name__ == "__main__":
    run_example(LiveReact(), W, H, "Kiln - live reactors")
