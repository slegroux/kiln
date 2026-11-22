"""Reactors: a Live track moves a shape, one line per mapping.

A `kiln.react.Pulse` turns the hits of a track into a level that jumps and falls, and the
square is drawn with it: a harder kick lights it brighter. The sketch plays a five-second
recording of a Live Set over and over (`kiln.live.Set.replay`), so it runs without Ableton;
with the Kiln Tap device on your tracks, `kiln.live.Set(7400)` in its place reads Live as it
plays.

Keys    esc quit

Run: uv run python examples/41_live_react.py [--frames N] [--still PATH]
"""

from pathlib import Path

from _common import run_example

import kiln

W, H = 800, 400
TAKE = Path(__file__).parent.parent / "tests" / "data" / "notes.jsonl"
TAKE_SECONDS = 5.5  # the recording's length, and a short rest before it starts again


class LiveReact(kiln.App):
    def setup(self):
        self.kick = kiln.react.Pulse(fall=0.25)
        self.glow = 0.0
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
        self.glow = self.kick.update(self.track("KICK"), dt)

    def draw(self):
        kiln.background(10, 10, 16)
        kiln.stroke(None)
        side = 120 + 40 * self.glow  # the square swells a little as it lights
        kiln.fill(40 + 215 * self.glow, 30 + 150 * self.glow, 24 + 40 * self.glow)
        kiln.rect(W / 2 - side / 2, H / 2 - side / 2, side, side)
        kiln.fill(150, 150, 160)
        kiln.text("Pulse: the kick", 16, 16)


if __name__ == "__main__":
    run_example(LiveReact(), W, H, "Kiln - live reactors")
