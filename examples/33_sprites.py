"""Sprites: schools wear figures cut from old plates, and beat their tails in time with their sound.

``kiln.cutout`` cuts the figures off two scanned plates, both in the public domain (see NOTICE):
the fishes of Louis Renard's *Poissons, ecrevisses et crabes* (Amsterdam, 1719) and the
medusae of Ernst Haeckel's *Kunstformen der Natur* (plate 16, 1904). Each figure comes back
as an ``Image`` with the paper transparent and its long axis along +X. Each figure is worn by
a school of agents, and ``kiln.images`` draws the whole school in one call: each at its
agent's position, turned to its heading, at its own size and tinted by how crowded it is.
The engraver drew the fish facing left, so they are drawn with a negative width, which
mirrors them to lead with their heads; a medusa's bell leads its tentacles.

The figures move: ``bend="wave"`` sends a wave down the fish from head to tail, and
``bend="pulse"`` makes the round medusae breathe. What moves them is a rhythm,
``agents.Rhythm``, whose rate follows each agent's speed (``beat_rate = BEAT * speed``): a
swimmer at rest holds its phase and a darting one beats fast, and how far it bends (``amp``)
is its speed too. The same rhythm is heard: ``agents.Voices`` plays it per sample as the
loudness and brightness of the voice of the fastest swimmer of each school, so a tail is
heard to beat when it is seen to.

Each agent follows the three rules of Craig Reynolds' boids (1987), with its own school.

Keys    space pause   h caption   esc quit
Mouse   move it near the swimmers to scatter them

Run: uv run python examples/33_sprites.py [--frames N]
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
SCHOOL = 30  # agents in a school, one school to a figure
IMAGES = Path(__file__).resolve().parent.parent / "docs/assets/images"
FISH_PLATE = IMAGES / "renard-1719-fish-23.jpg"
MEDUSA_PLATE = IMAGES / "haeckel-narcomedusae-16.jpg"
SIGHT = 70.0  # how far a swimmer sees its neighbours, in points
SPACE = 34.0  # the personal space it keeps
SEPARATE, ALIGN, COHERE, WANDER = 3.0, 1.4, 0.3, 90.0
FEAR = 160.0  # how close the mouse must come before a swimmer flees
CRUISE = 110.0  # points per second
MAX_SPEED = 190.0
BEAT = 0.03  # body cycles a second for each point a second of speed: 3 at cruise
CROWD = 10  # neighbours at which a swimmer is its brightest
# A minor pentatonic over two octaves from A2: the notes the schools' voices take, in Hz.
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
    crowd: float = 0.0  # how crowded the swimmer is, 0 to 1, eased
    beat_rate: float = 0.0  # body cycles a second, which the school's Rhythm reads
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
        # Each figure: its image, how it bends, which way round it is drawn (-1 mirrors it) and
        # about how long a swimmer wearing it is. The plates' scan edges make cutout warn that
        # it dropped some edge noise, which is what it is for. Which figures are which is read
        # off the contact sheets, so the counts say the order is the one expected.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=r"cutout\(\): dropped a region", category=RuntimeWarning
            )
            fish = kiln.cutout(FISH_PLATE)
            medusae = kiln.cutout(MEDUSA_PLATE, holes=0.002)
        assert len(fish) == 6, f"expected 6 fish on the plate, found {len(fish)}"
        assert len(medusae) == 8, f"expected 8 medusae on the plate, found {len(medusae)}"
        self.figures = [(image, "wave", -1, 70.0) for image in fish]
        # Three round top views breathe; the side view with trailing tentacles (bell at -X)
        # swims bell first. The others (two merged medusae, a pale detail...) are left out.
        self.figures += [(medusae[i], "pulse", 1, 48.0) for i in (0, 2, 7)]
        self.figures += [(medusae[4], "wave", -1, 56.0)]
        rng = self.rng = np.random.default_rng(1987)
        self.schools, self.beats, self.voices, self.lengths = [], [], [], []
        for figure, _, _, length in self.figures:
            heading = rng.uniform(0, 2 * np.pi, SCHOOL)
            school = Swimmer.population(
                SCHOOL,
                pos=rng.uniform((0, 0), (W, H), (SCHOOL, 2)),
                vel=np.column_stack([np.cos(heading), np.sin(heading)]) * CRUISE,
                pitch=rng.choice(SCALE, SCHOOL),
            )
            beat = agents.Rhythm(school, rate="beat_rate", rng=rng)  # seen and heard
            voices = agents.Voices(school, voice=voice, foreground=1, bank=0, crowd=False)
            voices.bind(amp=beat, cutoff=(beat, 400.0, 3000.0), pitch="pitch", pan="pan")
            self.schools.append(school)
            self.beats.append(beat)
            self.voices.append(voices)
            # Each swimmer's length, in proportion to its figure's size on the plate, softened.
            self.lengths.append(
                length * np.sqrt(figure.width / 600) * rng.uniform(0.8, 1.4, SCHOOL)
            )
        self.mouse = (math.nan, math.nan)
        self.paused = False
        self.caption = True

    def update(self):
        for dt in kiln.clock.fixed_steps(60):
            if not self.paused:
                for school in self.schools:
                    school.sense(SIGHT)
                    Swimmer.run(school, dt, *self.mouse, rng=self.rng)
        for school, voices in zip(self.schools, self.voices, strict=True):
            school.pan[:] = np.clip(2 * school.pos[:, 0] / W - 1, -1, 1) * 0.8  # heard where it is
            voices.update(salience=np.hypot(*school.vel.T))  # the fastest swimmer sounds

    def draw(self):
        for i, (figure, bend, side, _) in enumerate(self.figures):
            school = self.schools[i]
            heading = np.arctan2(school.vel[:, 1], school.vel[:, 0])
            tint = 255 - school.crowd[:, None] * np.array([0, 50, 110])  # a crowded one warms
            amp = np.clip(np.hypot(*school.vel.T) / MAX_SPEED, 0.15, 1.0)  # faster, bigger strokes
            kiln.images(
                figure,
                school.pos,
                side * self.lengths[i],
                heading,
                tint,
                bend=bend,
                phase=self.beats[i],  # the rhythm the voices play: seen as it is heard
                amp=amp,
            )
        if self.caption:
            caption(
                "Sprites",
                f"{SCHOOL * len(self.figures)} agents in {len(self.figures)} schools of cut-out"
                " figures, tails beating as heard",
                "Renard, Poissons, 1719, and Haeckel, Kunstformen der Natur, 1904: public domain",
            )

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
