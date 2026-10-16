"""Breathing: sixty-four embers drift in the dark, and the eight nearest you are heard.

An ember is a class, ``Ember``: its fields are its size, its breathing rate, its note, its
pan and its age, and its ``step`` drifts it at a slow cruising speed, meandering by random
numbers of its own, and turns it back from the walls. Every ember breathes at its own slow
pace: an ``agents.Rhythm`` on the ``breath_rate`` field, whose value swells the ember's
size on screen and, through ``agents.Voices``, the loudness and the brightness (the
filter's cutoff) of its voice. The drawing and the sound read the same rule of time, so an
ember is heard to breathe in when it is seen to: the audio thread plays the rule per
sample, and nothing is streamed from the frames. The voices are given out once a frame,
after the steps, outside the run.

The eight embers most salient to the listener sound with a voice each (``foreground=8``):
the closest to the mouse, or to a listener that wanders while the mouse is away. The next
24 hum, each a quiet partial at its own pitch that breathes by the same rule
(``bank=24``), and the farthest breathe together as one soft murmur (the crowd), some 20 dB
under the voices. An ember keeps a
voice it has taken for a quarter of a second at least (``Voices``' ``hold``), and then
until another is closer than it by more than ``MARGIN`` points (``margin=``), so two
embers at the same distance never trade a voice back and forth. A voice that passes to
another ember releases its note while the new one swells in, without a click. Embers live
for a while, fade and die (``pop.kill``), and new ones are born (``pop.spawn``). Salience
is heard as it is seen: a fading ember counts as far away, so its voice goes to the next
closest before it dies, and a newborn takes one only once it glows. The far embers
smoulder, the humming ones warm a little, and the heard ones burn, each tied to the
listener by a thread; the most salient wears a ring.

Mouse   move it among the embers to listen to them
Keys    h caption   esc quit

Run: uv run python examples/21_breathing.py [--frames N]
"""

import math

import numpy as np
from _common import run_example
from _kiln_touch import ASH, CLAY, EMBER, caption, heat, with_alpha

import kiln
from kiln import Blend, agents

W, H = 1280, 800
N = 64
VOICED = 8  # embers heard at once with a voice each
HUMMING = 24  # the next ones, heard as a partial each; the rest are the crowd
MARGIN = 28.0  # how much closer, in points, an ember must be to take another's voice
DEPTH = 0.35  # how far a breath swells an ember, and its voice
SIZE = (7.0, 15.0)  # embers' radii, points, before the breath
BREATH = (0.12, 0.4)  # breaths a second
LIFE = (25.0, 70.0)  # seconds an ember lives
BORN, DYING = 2.0, 3.0  # seconds an ember takes to glow up when born, and to fade out
DRIFT, WANDER = 18.0, 14.0  # cruising speed, points per second, and its meander
BOUNDS = ((0, 0), (W, H))  # the room, for contain: its lowest and highest corner
# A minor pentatonic over two octaves from A2: the pitches an ember is born with, in Hz.
SCALE = 110.0 * 2.0 ** (np.array([0, 3, 5, 7, 10, 12, 15, 17, 19, 22]) / 12)
# How an ember is drawn by how it is heard: the crowd's, the humming ones' and the heard
# ones'. Its colour on the heat ramp, how much it brightens as it breathes in, how bright
# and how far its glow reaches, and how opaque its body is.
TONE = np.array([0.16, 0.22, 0.5])
BRIGHTEN = np.array([0.08, 0.08, 0.18])
HALO = np.array([0.35, 0.35, 1.0])
REACH = np.array([2.6, 2.6, 4.2])  # a heard ember's glow reaches further
BODY = np.array([170, 170, 230])


def voice():
    """One ember's voice: a dark, soft Synth (its controls are attributes)."""
    synth = kiln.Synth()
    synth.cutoff = 900.0
    synth.osc2_wave = "triangle"
    synth.detune = 5.0
    synth.attack = 0.4  # a voice that passes to another ember swells in
    synth.release = 0.8  # and the one it leaves breathes out
    synth.volume = 0.32
    return synth


class Ember(agents.Agent):
    size: float = 10.0  # its radius, points, before the breath
    breath_rate: float = 0.25  # breaths a second, which the Rhythm reads
    pitch: float = 110.0  # its voice's note, Hz
    pan: float = 0.0  # where it is heard, -1 left to 1 right
    age: float = 0.0  # seconds it has lived
    life: float = 40.0  # seconds it lives

    def step(self, dt):
        """Drifts the ember at cruising speed, meandering, and turns it back from the walls."""
        wx, wy = agents.wander(self, WANDER)
        cx, cy = agents.contain(self, BOUNDS, 90.0, DRIFT)
        # Ease toward cruising speed, along the ember's heading.
        speed = math.sqrt(self.vel[0] * self.vel[0] + self.vel[1] * self.vel[1])
        ease = DRIFT / max(speed, 1e-9)
        ax = wx + (self.vel[0] * ease - self.vel[0]) * 0.5 + 0.6 * cx
        ay = wy + (self.vel[1] * ease - self.vel[1]) * 0.5 + 0.6 * cy
        self.vel[0] += ax * dt
        self.vel[1] += ay * dt
        speed = math.sqrt(self.vel[0] * self.vel[0] + self.vel[1] * self.vel[1])
        if speed > 2 * DRIFT:
            self.vel[0] *= 2 * DRIFT / speed
            self.vel[1] *= 2 * DRIFT / speed
        self.pos[0] += self.vel[0] * dt
        self.pos[1] += self.vel[1] * dt


class Breathing(kiln.App):
    def setup(self):
        kiln.window.title = "Breathing"
        kiln.clock.target_fps = 60
        kiln.window.background = CLAY
        self.rng = np.random.default_rng(21)
        self.pop = Ember.population(N, **self.newborn(N))
        self.pop.age[:] = self.rng.uniform(0, 1, N) * self.pop.life  # already a while alive
        self.breath = agents.Rhythm(self.pop, rate="breath_rate", depth=DEPTH, rng=self.rng)
        self.voices = agents.Voices(
            self.pop, voice=voice, foreground=VOICED, bank=HUMMING, margin=MARGIN
        )
        self.voices.bind(
            amp=self.breath, cutoff=(self.breath, 350.0, 2400.0), pitch="pitch", pan="pan"
        )
        self.mouse = None  # where the mouse is, while it is in the window
        self.listener = np.array([W / 2, H / 2])
        self.salience = np.zeros(N)
        self.glow = np.zeros(N)
        self.caption = True

    def newborn(self, k):
        """The fields of ``k`` new embers, at random places in the room."""
        rng = self.rng
        heading = rng.uniform(0, 2 * np.pi, k)
        return {
            "pos": rng.uniform((0.08 * W, 0.1 * H), (0.92 * W, 0.9 * H), (k, 2)),
            "vel": np.column_stack([np.cos(heading), np.sin(heading)]) * DRIFT,
            "size": rng.uniform(*SIZE, k),
            "breath_rate": rng.uniform(*BREATH, k),
            "pitch": rng.choice(SCALE, k),
            "pan": np.zeros(k),
            "age": np.zeros(k),
            "life": rng.uniform(*LIFE, k),
        }

    def step(self, dt):
        pop = self.pop
        pop.age += dt
        pop.kill(pop.age > pop.life)  # a sounding ember that dies frees its voice
        if len(pop) < N and self.rng.random() < 0.5 * dt * (N - len(pop)):
            pop.spawn(1, **self.newborn(1))  # the room fills back, one at a time
        Ember.run(pop, dt, rng=self.rng)  # every ember's step, compiled

    def update(self):
        for dt in kiln.clock.fixed_steps(60):
            self.step(dt)
        t = kiln.clock.time
        wandering = (W / 2 + 0.36 * W * np.sin(0.11 * t), H / 2 + 0.3 * H * np.sin(0.17 * t + 1))
        self.listener = np.array(self.mouse if self.mouse is not None else wandering)
        pop = self.pop
        pop.pan[:] = np.clip(2 * pop.pos[:, 0] / W - 1, -1, 1) * 0.8  # heard where it is
        self.glow = np.clip(pop.age / BORN, 0, 1) * np.clip((pop.life - pop.age) / DYING, 0, 1)
        # Heard as it is seen: an ember that is fading out, or only glowing up, counts as
        # far away, so it gives its voice up before it dies and takes one once it shows.
        distance = np.linalg.norm(pop.pos - self.listener, axis=1)
        self.salience = -distance - 2 * W * (1 - self.glow)
        self.voices.update(salience=self.salience)  # once a frame, after the steps

    def draw(self):
        pop = self.pop
        swell = self.breath.value() / DEPTH  # -1 breathed out, 1 breathed in
        radius = pop.size * (1 + DEPTH * swell)
        glow = self.glow
        heard = np.isin(pop.id, self.voices.ids)
        humming = np.isin(pop.id, self.voices.bank_ids)
        tier = np.maximum(2 * heard, humming)  # 0 the crowd, 1 humming, 2 heard
        # The far embers smoulder dull red, the humming ones warm a little, the heard ones
        # burn orange, and every one brightens as it breathes in.
        t = TONE[tier] + BRIGHTEN[tier] * swell
        halo = HALO[tier] * glow
        reach = REACH[tier]
        with kiln.style():
            kiln.blend(Blend.ADD)
            kiln.circles(pop.pos, radius * reach, with_alpha(heat(t), 8 * halo))
            kiln.circles(pop.pos, radius * reach * 0.55, with_alpha(heat(t), 22 * halo))
            kiln.blend(Blend.ALPHA)
            kiln.circles(pop.pos, radius, with_alpha(heat(t + 0.08), BODY[tier] * glow))
            kiln.circles(pop.pos, radius * 0.45, with_alpha(heat(t + 0.3), 255 * glow))
        with kiln.style():
            kiln.fill(None)
            kiln.stroke(width=1)
            if heard.any():  # the listener's threads to what it hears, the nearest brightest
                kiln.lines(
                    np.broadcast_to(self.listener, (int(heard.sum()), 2)),
                    pop.pos[heard],
                    with_alpha(heat(np.full(int(heard.sum()), 0.5)), 30 * glow[heard]),
                )
                ears = np.flatnonzero(heard)
                most = int(ears[np.argmax(self.salience[ears])])
                kiln.stroke(*EMBER, 110)
                kiln.line(*self.listener, *pop.pos[most])
                kiln.stroke(width=2)
                kiln.stroke(*ASH, 200 * glow[most])
                kiln.circle(*pop.pos[most], radius[most] * 2.0 + 6)
            kiln.stroke(width=1)
            kiln.stroke(*ASH, 90)
            kiln.circle(*self.listener, 6)
        if self.caption:
            caption(
                "Breathing",
                f"{len(pop)} embers: {int(heard.sum())} heard, {int(humming.sum())} humming, the"
                " rest a murmur; each breathes seen and heard by one rule",
                "move the mouse to listen; a voice passes on only to an ember clearly closer",
            )

    def mouse_moved(self, x, y):
        self.mouse = (x, y)

    def mouse_exited(self, x, y):
        self.mouse = None  # the listener wanders again

    def key_pressed(self, key):
        if key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(Breathing(), W, H, "Breathing")
