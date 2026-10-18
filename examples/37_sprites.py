"""Sprites: a mixed flock of fired creatures, clay and glass, beating in time with its sound.

``kiln.cutout`` cuts ten museum objects off one shelf (see NOTICE): fish and turtles in glazed
steatite, faience, pottery, earthenware and Roman glass, from Egypt, China, Peru, Mexico,
Panama, France and Rome, all in the public domain. Each comes back as an ``Image`` with the
ground transparent and its long axis along +X. Every agent of one flock wears one of them (its
``wears`` field), so they flock with and flee from one another; ``kiln.images`` draws the agents
that wear a figure in one call, each at its position, turned to its heading, at its own size and
tinted by how crowded it is. A figure whose head is at its left is drawn with a negative width,
which mirrors it to lead with its head. The shelf is rebuilt by ``scripts/make_shelf.py``.

The figures move: ``bend="wave"`` sends a wave down the fish from head to tail, and
``bend="pulse"`` makes the round vessels breathe. What moves them is a rhythm,
``agents.Rhythm``, one for the whole flock, whose rate follows each agent's speed
(``beat_rate = BEAT * speed``): a swimmer at rest holds its phase and a darting one beats
fast, and how far it bends (``amp``) is its speed too. A figure's agents are a subset of the
flock, so each call is given their phases: ``math.tau * beat.phase()[mask]``. The same
rhythm is heard: ``agents.Voices`` plays it per sample as the loudness and brightness of the
voices of the ten fastest swimmers, so a tail is heard to beat when it is seen to.

Each agent follows the three rules of Craig Reynolds' boids (1987).

Keys    space pause   h caption   esc quit
Mouse   move it near the swimmers to scatter them

Run: uv run python examples/37_sprites.py [--frames N]
"""

import math
import warnings
from pathlib import Path

import numpy as np
from _common import run_example
from _kiln_touch import CLAY, caption

import kiln
from kiln import agents

W, H = 1280, 800
N = 300  # swimmers in the flock
VOICED = 10  # how many are heard at once, the fastest
CREDIT = "Fired creatures: Met, Art Institute of Chicago, Cleveland Museum of Art; CC0"
IMAGES = Path(__file__).resolve().parent.parent / "docs/assets/images"

# THE PICTURES, all in this one table: what to cut, which figures to keep and how each is worn.
# A picture is cut once, with its own ``cutout`` options, and ``count`` is how many figures it
# must give (the table's indices are read off a contact sheet, so a changed count says the order
# is not the one expected). Each figure: (picture, index on it, bend, side, length). ``side`` -1
# mirrors the figure, for one whose head is at its left once cut out; ``length`` is how long a
# swimmer wearing it is, in points.
PLATES = {
    # Ten objects on an even ground, cut in one call; ``holes`` fills the pale gaps of glazes.
    "shelf": dict(path=IMAGES / "kiln-shelf.jpg", options={"holes": 0.02}, count=10),
}
FIGURES = [
    ("shelf", 0, "wave", -1, 66.0),  # bolti fish dish, glazed steatite, Egypt
    ("shelf", 1, "wave", -1, 60.0),  # Tell el-Yahudiya fish vessel, Egypt
    ("shelf", 2, "wave", -1, 60.0),  # Tang sancai fish lamp, China
    ("shelf", 3, "wave", 1, 76.0),  # Niderviller faience trout box, France
    ("shelf", 4, "wave", 1, 52.0),  # faience fish amulet, Egypt
    ("shelf", 5, "wave", -1, 88.0),  # Roman glass fish bottle
    ("shelf", 6, "wave", 1, 68.0),  # Roman glass fish flask
    ("shelf", 7, "pulse", 1, 44.0),  # Nasca twin-fish bridge vessel, Peru
    ("shelf", 8, "pulse", 1, 42.0),  # Parita turtle jar, Panama
    ("shelf", 9, "pulse", 1, 46.0),  # Colima turtle vessel, Mexico
]
SIGHT = 70.0  # how far a swimmer sees its neighbours, in points
SPACE = 34.0  # the personal space it keeps
SEPARATE, ALIGN, COHERE, WANDER = 3.0, 1.4, 0.3, 90.0
FEAR = 160.0  # how close the mouse must come before a swimmer flees
CRUISE = 110.0  # points per second
MAX_SPEED = 190.0
BEAT = 0.03  # body cycles a second for each point a second of speed: 3 at cruise
CROWD = 10  # neighbours at which a swimmer is its brightest
# A minor pentatonic over two octaves from A2: the notes the voices take, in Hz.
SCALE = 110.0 * 2.0 ** (np.array([0, 3, 5, 7, 10, 12, 15, 17, 19, 22]) / 12)


def voice():
    """One voice: a soft Synth (its controls are attributes)."""
    synth = kiln.Synth()
    synth.cutoff = 1200.0
    synth.osc2_wave = "triangle"
    synth.detune = 4.0
    synth.attack = 0.3
    synth.release = 0.6
    synth.volume = 0.3
    return synth


class Swimmer(agents.Agent):
    wears: int = 0  # which figure it wears
    crowd: float = 0.0  # how crowded the swimmer is, 0 to 1, eased
    beat_rate: float = 0.0  # body cycles a second, which the flock's Rhythm reads
    pitch: float = 220.0  # its voice's note, Hz
    pan: float = 0.0  # where it is heard, -1 left to 1 right

    def step(self, dt, mx, my):
        count = 0
        for _other in self.neighbours:
            count += 1
        self.crowd += (min(count / CROWD, 1.0) - self.crowd) * min(1.0, 3.0 * dt)
        ax, ay = agents.align(self, SIGHT)
        cx, cy = agents.cohere(self, SIGHT)
        sx, sy = agents.separate(self, SPACE)
        wx, wy = agents.wander(self, WANDER)
        speed = max(math.hypot(self.vel[0], self.vel[1]), 1e-9)
        ease = (CRUISE / speed - 1.0) * 0.8  # back toward cruising speed
        fx, fy = 0.0, 0.0
        if math.hypot(self.pos[0] - mx, self.pos[1] - my) < FEAR:  # nan while the mouse is away
            fx, fy = agents.flee(self, (mx, my), MAX_SPEED)
        self.vel[0] += (ALIGN * ax + COHERE * cx + SEPARATE * sx + wx + ease * self.vel[0]) * dt
        self.vel[1] += (ALIGN * ay + COHERE * cy + SEPARATE * sy + wy + ease * self.vel[1]) * dt
        self.vel[0] += 4 * fx * dt
        self.vel[1] += 4 * fy * dt
        speed = math.hypot(self.vel[0], self.vel[1])
        if speed > MAX_SPEED:
            self.vel[0] *= MAX_SPEED / speed
            self.vel[1] *= MAX_SPEED / speed
        self.pos[0] = (self.pos[0] + self.vel[0] * dt) % W  # the world wraps around
        self.pos[1] = (self.pos[1] + self.vel[1] * dt) % H
        self.beat_rate = BEAT * math.hypot(self.vel[0], self.vel[1])  # faster, faster beats


class Sprites(kiln.App):
    def setup(self):
        kiln.window.title = "Sprites"
        kiln.clock.target_fps = 60
        kiln.window.background = CLAY
        # The plates' scan edges make cutout warn that it dropped some edge noise, which is
        # what it is for.
        cut = {}
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=r"cutout\(\): dropped a region", category=RuntimeWarning
            )
            for name, plate in PLATES.items():
                cut[name] = kiln.cutout(plate["path"], **plate["options"])
                assert len(cut[name]) == plate["count"], (
                    f"expected {plate['count']} figures on {name}, found {len(cut[name])}"
                )
        self.figures = [
            (cut[name][i], bend, side, length) for name, i, bend, side, length in FIGURES
        ]
        rng = self.rng = np.random.default_rng(1987)
        wears = rng.integers(0, len(self.figures), N)  # the figure each swimmer wears
        heading = rng.uniform(0, 2 * np.pi, N)
        self.pop = Swimmer.population(
            N,
            pos=rng.uniform((0, 0), (W, H), (N, 2)),
            vel=np.column_stack([np.cos(heading), np.sin(heading)]) * CRUISE,
            wears=wears,
            pitch=rng.choice(SCALE, N),
        )
        self.beat = agents.Rhythm(self.pop, rate="beat_rate", rng=rng)  # seen and heard
        self.voices = agents.Voices(self.pop, voice=voice, foreground=VOICED, bank=0, crowd=False)
        self.voices.bind(amp=self.beat, cutoff=(self.beat, 400.0, 3000.0), pitch="pitch", pan="pan")
        # Each swimmer's length, in points: its figure's own, a little different for each.
        lengths = np.array([length for _, _, _, length in self.figures])
        self.length = lengths[wears] * rng.uniform(0.8, 1.4, N)
        self.mouse = (math.nan, math.nan)
        self.paused = False
        self.caption = True

    def update(self):
        for dt in kiln.clock.fixed_steps(60):
            if not self.paused:
                self.pop.sense(SIGHT)
                Swimmer.run(self.pop, dt, *self.mouse, rng=self.rng)
        pop = self.pop
        pop.pan[:] = np.clip(2 * pop.pos[:, 0] / W - 1, -1, 1) * 0.8  # heard where it is
        self.voices.update(salience=np.hypot(*pop.vel.T))  # the fastest swimmers sound

    def draw(self):
        pop = self.pop
        heading = np.arctan2(pop.vel[:, 1], pop.vel[:, 0])
        tint = 255 - pop.crowd[:, None] * np.array([0, 50, 110])  # a crowded one warms
        amp = np.clip(np.hypot(*pop.vel.T) / MAX_SPEED, 0.15, 1.0)  # faster, bigger strokes
        phase = math.tau * self.beat.phase()  # in cycles: the clock the voices play by
        for i, (figure, bend, side, _) in enumerate(self.figures):
            mine = pop.wears == i  # one call for every swimmer wearing this figure
            kiln.images(
                figure,
                pop.pos[mine],
                side * self.length[mine],
                heading[mine],
                tint[mine],
                bend=bend,
                phase=phase[mine],
                amp=amp[mine],
            )
        if self.caption:
            title = "Sprites"
            line = f"{N} agents in {len(self.figures)} cut-out figures, one flock, tails beating"
            credit = CREDIT
            # The bitmap font is 8 pixels a character, twice that for the title.
            width = max(16 * len(title), 8 * len(line), 8 * len(credit)) + 24
            with kiln.style():  # a backing, so the credit reads over a dense flock
                kiln.blend(kiln.Blend.ALPHA)
                kiln.fill(*CLAY, 215)
                kiln.rect(12, kiln.window.height - 58, width, 56)
            caption(title, line, credit)

    def mouse_moved(self, x, y):
        self.mouse = (x, y)

    def mouse_exited(self, x, y):
        self.mouse = (math.nan, math.nan)

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(Sprites(), W, H, "Sprites")
