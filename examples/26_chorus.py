"""Chorus: forty-eight singers drift in the dark, and a call heard is a call answered.

Every singer has a note of its own. Now and then one calls: ``agents.Messages`` carries
the call to every singer within ``REACH`` points (a ``"call"`` message with a ``pitch``),
and ``agents.Voices`` plays it as one short note from where the caller is
(``voices.play_calls``), so a call is heard once and received once by each singer it
reaches. A singer that hears a call answers it a moment later, a step up the scale from
what it heard, unless it has called too recently; so a call ripples out through the
flock, climbing, and dies away where the singers are sparse. Each call is drawn as a
ring spreading from its caller, starting when its note is heard (``voices.call_time``),
and each singer flares as it calls.

Mouse   click near a singer to make it call
Keys    h caption   esc quit

Run: uv run python examples/26_chorus.py [--frames N]
"""

import numpy as np
from _common import run_example
from _kiln_touch import CLAY, caption, glaze, with_alpha

import kiln
from kiln import Blend, agents

W, H = 1280, 800
N = 48
REACH = 170.0  # how far a call carries, points
ANSWER = (0.18, 0.45)  # seconds a singer takes to answer a call it heard
QUIET = 2.5  # seconds a singer stays quiet after it calls
CALLS = 0.02  # calls a second a singer makes on its own
ANSWERS = 0.7  # the chance a singer answers a call it heard
RING = 1.4  # seconds a call's ring takes to spread to REACH
DRIFT = 10.0  # cruising speed, points per second
# A major pentatonic over two octaves from A3: the notes the calls climb through, in Hz.
SCALE = 220.0 * 2.0 ** (np.array([0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24]) / 12)


def chirp():
    """A call's voice: a soft, bright Synth that rings on after its short note."""
    synth = kiln.Synth()
    synth.osc1_wave = "triangle"
    synth.osc2_level = 0.0
    synth.cutoff = 3200.0
    synth.attack = 0.008
    synth.release = 0.5
    synth.volume = 0.28
    return synth


class Chorus(kiln.App):
    def setup(self):
        kiln.window.title = "Chorus"
        kiln.clock.target_fps = 60
        kiln.window.background = CLAY
        self.rng = rng = np.random.default_rng(26)
        heading = rng.uniform(0, 2 * np.pi, N)
        self.pop = agents.Population(
            N,
            pos=rng.uniform((0.1 * W, 0.12 * H), (0.9 * W, 0.88 * H), (N, 2)),
            vel=np.column_stack([np.cos(heading), np.sin(heading)]) * DRIFT,
            note=rng.integers(0, 5, N),  # each singer's own note, a degree of SCALE
            pan=np.zeros(N),
            answer_in=np.full(N, np.inf),  # seconds until it answers, inf: it won't
            answer_note=np.zeros(N, int),  # the degree it will answer on
            sang=np.zeros(N, int),  # the degree it last called on
            quiet=rng.uniform(0, QUIET, N),  # seconds since it last called
        )
        self.msgs = agents.Messages(self.pop, topics=("call",), payload={"pitch": float})
        self.voices = agents.Voices(self.pop, foreground=0, bank=0, crowd=False)
        self.voices.bind(pan="pan")
        self.voices.play_calls(self.msgs, "call", instrument=chirp, duration=0.12)
        self.rings = []  # (x, y, when it is heard on kiln.clock.time, degree)
        self.flare = {}  # id -> when it called
        self.clicked = None
        self.caption = True

    def call(self, who, degree):
        """Singers ``who`` (indices) call, each on its scale degree in ``degree``."""
        pop = self.pop
        self.msgs.send(who, "call", radius=REACH, pitch=SCALE[degree])
        pop.sang[who] = degree
        pop.quiet[who] = 0.0
        pop.answer_in[who] = np.inf

    def step(self, dt):
        pop, rng = self.pop, self.rng
        pop.sense(REACH)
        self.msgs.deliver()  # the last step's calls reach the singers around their callers
        inbox = self.msgs.inbox("call")
        r = inbox.recipient  # a singer quiet for a while, and not about to answer, may answer
        ready = (pop.quiet[r] > QUIET) & np.isinf(pop.answer_in[r]) & (rng.random(len(r)) < ANSWERS)
        heard, first = np.unique(r[ready], return_index=True)  # the first call each heard
        degree = np.searchsorted(SCALE, inbox.pitch[ready][first] * 0.999)
        pop.answer_in[heard] = rng.uniform(*ANSWER, len(heard))
        pop.answer_note[heard] = (degree + 1) % len(SCALE)  # a step up from what it heard
        pop.quiet += dt
        pop.answer_in -= dt
        due = pop.answer_in <= 0.0
        alone = (pop.quiet > QUIET) & (rng.random(N) < CALLS * dt)
        if self.clicked is not None:
            alone[self.clicked] = True
            self.clicked = None
        callers = np.flatnonzero(due | alone)
        if len(callers):
            self.call(callers, np.where(due[callers], pop.answer_note[callers], pop.note[callers]))
        force = agents.wander(pop, 6.0, rng)
        force += 0.6 * agents.contain(pop, ((0, 0), (W, H)), 100.0, DRIFT)
        speed = np.linalg.norm(pop.vel, axis=1, keepdims=True)
        force += (pop.vel * (DRIFT / np.maximum(speed, 1e-9)) - pop.vel) * 0.5
        pop.vel += force * dt
        pop.step(dt, 2 * DRIFT)

    def update(self):
        pop = self.pop
        pop.pan[:] = np.clip(2 * pop.pos[:, 0] / W - 1, -1, 1) * 0.8  # a call is heard where it is
        for dt in kiln.clock.fixed_steps(60):
            self.step(dt)
        self.voices.update()  # plays the calls of this frame's steps, at the render horizon
        when = self.voices.call_time  # when this frame's calls are heard
        for who in pop.index_of(self.voices.call_ids):
            self.rings.append((*pop.pos[who], when, int(pop.sang[who])))
            self.flare[int(pop.id[who])] = when
        now = kiln.clock.time
        self.rings = [ring for ring in self.rings if now - ring[2] < RING]

    def draw(self):
        pop = self.pop
        now = kiln.clock.time
        with kiln.style():
            kiln.fill(None)
            for x, y, when, degree in self.rings:
                age = (now - when) / RING
                if age < 0.0:
                    continue  # not heard yet: the ring starts with its note
                colour = glaze("turquoise", 0.15 + 0.06 * degree)[0]
                kiln.stroke(*colour, 200 * (1 - age) ** 2)
                kiln.stroke(width=2.5 * (1 - age) + 0.5)
                kiln.circle(x, y, 6 + REACH * age**0.6)
        called = np.array([now - self.flare.get(int(i), -np.inf) for i in pop.id])
        flare = np.clip(1 - np.where(called >= 0, called, np.inf) / 0.6, 0, 1)
        colour = glaze("shino", 0.2 + 0.6 * (1 - flare))
        with kiln.style():
            kiln.blend(Blend.ADD)
            kiln.circles(pop.pos, 14 + 22 * flare, with_alpha(colour, 18 + 60 * flare))
            kiln.blend(Blend.ALPHA)
            kiln.circles(pop.pos, 4 + 3 * flare, with_alpha(colour, 230))
        if self.caption:
            caption(
                "Chorus",
                f"{N} singers: a call heard is answered a step higher, so calls ripple"
                " through the flock, each seen and heard at once",
                "click near a singer to make it call",
            )

    def mouse_pressed(self, x, y, button):
        d = np.linalg.norm(self.pop.pos - (x, y), axis=1)
        if d.min() < 60:
            self.clicked = int(np.argmin(d))

    def key_pressed(self, key):
        if key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    run_example(Chorus(), W, H, "Chorus")
