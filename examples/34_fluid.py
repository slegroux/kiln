"""Fluid: a school of fish stirs a tank of real water, and the eddies it sheds carry its paint.

The water is an ``agents.Fluid`` with closed walls: a ``FlowField`` that is solved, so
the wake a fish drags behind it (``water.drag``) is carried by the flow, kept from piling
up and curled into vortices that outlast the swimmer, where on a plain ``FlowField`` it
would only spread and fade. Every fish drifts in the water (``agents.drift``) and so is
turned by the eddies of the school ahead of it. Each leaves glaze in a colour ``Field``
that the water carries (``paint.step(dt, flow=water)``), so the paint is drawn out into
swirls. The faint red and blue light behind it is the water's swirl, ``water.curl``, read
at the cells once a frame into a second ``Field`` and drawn as light: red where the water
turns one way, blue where it turns the other.

The sound is the fish's own body. Each fish beats its tail at a rate that follows how
fast it swims: an ``agents.Rhythm`` on the ``beat_rate`` field. The tail you see swing is
that rhythm's value, and ``agents.Voices`` plays the same rhythm, per sample, as the
loudness and the brightness of the fish's voice, so a fish is heard to beat its tail when
it is seen to. The six fish sounding are those caught in the strongest swirl, which
changes as the eddies move through the school, the next 24 hum, and the rest murmur.

Keys    space pause   h caption   esc quit

Run: uv run python examples/34_fluid.py [--frames N]
"""

import math

import numpy as np
from _common import run_example
from _kiln_touch import CLAY, caption, glaze, heat, with_alpha

import kiln
from kiln import agents

W, H = 1280, 800
FISH = 120
SIGHT = 50.0  # how far a fish sees its neighbours, in points
SPACE = 22.0  # the personal space a fish keeps
SEPARATE, ALIGN, COHERE, WANDER = 3.0, 1.0, 0.08, 60.0  # how hard each rule steers
CRUISE = 90.0  # the speed fish settle at, points per second
MAX_SPEED = 140.0
MARGIN = 120.0  # how far from the glass a fish starts to turn back
HOME = 0.15  # how hard the school is drawn back toward the middle of the tank
WATER = dict(speed=10.0, cap=30.0, wall=240.0)  # the background current
GLAZE_LIFE = 5.5  # seconds for the paint to fade to 1/e
GLAZE = 5.0  # how much paint a fish leaves per second
GLAZE_SCALE = 0.6  # an amount of paint that shows at 63% of full light
SWIRL_SCALE = 5.0  # a swirl of this many radians a second shows at 63% of full light
BEAT = 1.0 / 28.0  # tail beats a second for each point a second of speed: 3 Hz at cruise
DEPTH = 0.5  # how far a beat swings the tail and the voice
VOICED, HUMMING = 6, 24
MARGIN_SWIRL = 0.15  # how much stronger a swirl must be to take a voice
# A minor pentatonic over two octaves from A2: the pitches a fish is born with, in Hz.
SCALE = 110.0 * 2.0 ** (np.array([0, 3, 5, 7, 10, 12, 15, 17, 19, 22]) / 12)


def voice():
    """One fish's voice: a soft Synth (its controls are attributes)."""
    synth = kiln.Synth()
    synth.cutoff = 1200.0
    synth.osc2_wave = "triangle"
    synth.detune = 4.0
    synth.attack = 0.3  # a voice that passes to another fish swells in
    synth.release = 0.6
    synth.volume = 0.3
    return synth


class Fish(agents.Agent):
    beat_rate: float = 3.0  # tail beats a second, which the Rhythm reads
    pitch: float = 220.0  # its voice's note, Hz
    pan: float = 0.0  # where it is heard, -1 left to 1 right

    def step(self, dt, water):
        sx, sy = agents.separate(self, SPACE)
        ax, ay = agents.align(self, SIGHT)
        cx, cy = agents.cohere(self, SIGHT)
        wx, wy = agents.wander(self, WANDER)
        kx, ky = agents.contain(self, ((0.0, 0.0), (W, H)), MARGIN, CRUISE)
        hx, hy = agents.seek(self, (W / 2, H / 2), CRUISE)
        self.vel[0] += (SEPARATE * sx + ALIGN * ax + COHERE * cx + wx + 2 * kx + HOME * hx) * dt
        self.vel[1] += (SEPARATE * sy + ALIGN * ay + COHERE * cy + wy + 2 * ky + HOME * hy) * dt
        speed = math.sqrt(self.vel[0] * self.vel[0] + self.vel[1] * self.vel[1])
        settle = 1.0 + 0.5 * dt * (CRUISE - speed) / max(speed, 1.0)  # ease to cruising
        if speed * settle > MAX_SPEED:
            settle = MAX_SPEED / speed
        self.vel[0] *= settle
        self.vel[1] *= settle
        dx, dy = agents.drift(self, water)  # and the water carries it
        self.pos[0] = min(max(self.pos[0] + (self.vel[0] + dx) * dt, 0.0), W)
        self.pos[1] = min(max(self.pos[1] + (self.vel[1] + dy) * dt, 0.0), H)
        # A faster fish beats its tail faster: the speed it has now, after the easing.
        self.beat_rate = BEAT * math.sqrt(self.vel[0] * self.vel[0] + self.vel[1] * self.vel[1])


class FluidTank(kiln.App):
    def setup(self):
        kiln.window.title = "Fluid"
        kiln.clock.target_fps = 60
        kiln.window.background = CLAY
        self.rng = rng = np.random.default_rng(34)
        self.water = agents.Fluid((128, 80), (W, H), edge="closed")
        self.water.current(**WATER)
        self.paint = agents.Field(
            (256, 160), (W, H), channels=3, decay=1 / GLAZE_LIFE, edge="closed"
        )
        self.swirl = agents.Field((128, 80), (W, H), channels=3, edge="closed")
        nx, ny = self.swirl.shape  # the cells' centres, to read the water's swirl at
        cell = np.array(self.swirl.cell)
        grid = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij"), axis=-1)
        self.centres = ((grid + 0.5) * cell).reshape(-1, 2)
        heading = rng.uniform(0, 2 * np.pi, FISH)
        self.fish = Fish.population(
            FISH,
            pos=rng.normal((W / 2, H / 2), 80.0, (FISH, 2)),
            vel=CRUISE * np.column_stack([np.cos(heading), np.sin(heading)]),
            pitch=rng.choice(SCALE, FISH),
            beat_rate=np.full(FISH, BEAT * CRUISE),
        )
        names = rng.choice(["copper_red", "gold", "turquoise"], FISH)
        self.colours = np.array([glaze(name, 0.4)[0] for name in names]) / 255.0
        self.beat = agents.Rhythm(self.fish, rate="beat_rate", depth=DEPTH, rng=rng)
        self.voices = agents.Voices(
            self.fish, voice=voice, foreground=VOICED, bank=HUMMING, margin=MARGIN_SWIRL
        )
        self.voices.bind(amp=self.beat, cutoff=(self.beat, 400.0, 3000.0), pitch="pitch", pan="pan")
        self.paused = False
        self.caption = True

    def step(self, dt):
        """One simulation step: the school swims, drags the water, and the paint rides it."""
        fish, water = self.fish, self.water
        fish.sense(SIGHT)
        Fish.run(fish, dt, water, rng=self.rng)
        water.drag(fish.pos, fish.vel, dt)  # the school drags the water along
        water.step(dt)  # carried, spread, curled and kept from piling up
        self.paint.deposit(fish.pos, self.colours * (GLAZE * dt))
        self.paint.step(dt, flow=water)  # the paint rides the eddies, and fades

    def update(self):
        for dt in kiln.clock.fixed_steps(60):
            if not self.paused:
                self.step(dt)
        fish = self.fish
        fish.pan[:] = np.clip(2 * fish.pos[:, 0] / W - 1, -1, 1) * 0.8  # heard where it is
        curl = self.water.curl(self.centres).reshape(self.swirl.shape)
        self.swirl.values[..., 0] = np.maximum(curl, 0.0)  # red: one way round
        self.swirl.values[..., 2] = np.maximum(-curl, 0.0)  # blue: the other
        # The fish in the strongest swirl are heard: the school sounds where the water turns.
        self.voices.update(salience=np.abs(self.water.curl(fish.pos)))

    def draw(self):
        with kiln.style(tint=(255, 255, 255, 120)):
            self.swirl.draw(scale=SWIRL_SCALE)  # the water's swirl, as faint light
        self.paint.draw(scale=GLAZE_SCALE)  # the paint, as light, added to the ground
        fish = self.fish
        heading = fish.vel / np.maximum(np.linalg.norm(fish.vel, axis=1), 1e-9)[:, None]
        side = np.column_stack([-heading[:, 1], heading[:, 0]])
        swing = self.beat.value() / DEPTH  # -1 to 1: the tail's swing, the voice's rule
        heard = np.isin(fish.id, self.voices.ids)
        humming = np.isin(fish.id, self.voices.bank_ids)
        tier = np.maximum(2 * heard, humming)  # 0 murmur, 1 humming, 2 heard
        warmth = np.array([0.55, 0.7, 0.95])[tier] + 0.05 * swing
        colour = with_alpha(heat(warmth), np.array([170.0, 210.0, 255.0])[tier])
        tail = fish.pos - heading * 10.0 + side * (swing * 3.5)[:, None]
        with kiln.style():
            kiln.stroke(width=2.5)
            kiln.lines(tail, fish.pos, colour)
            kiln.fill(*heat(np.array([0.95]))[0])
            kiln.stroke(None)
            kiln.circles(
                fish.pos[heard], 4.0, with_alpha(heat(np.full(int(heard.sum()), 1.0)), 255)
            )
        if self.caption:
            caption(
                "Fluid",
                "wakes curl into eddies that carry the paint; the tails you see beat are heard",
                "kiln.agents",
            )

    def key_pressed(self, key):
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(FluidTank(), W, H, "Fluid")
