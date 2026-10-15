"""Protagonist: one creature of a breathing shoal has a mind of its own, and speaks.

Forty-eight small fish flock and breathe (an ``agents.Rhythm`` swells each one). One of
them, an old ray, is possessed by an ``agents.Minds``: every few seconds a model (Claude
Haiku, through the "minds" extra) reads what the ray is, sees and heard, and answers
with a ``goal``, a point to swim to, a ``mood``, and often a line to say. Goal and mood
are the population's intent fields, which only the mind writes: while the goal is set
and fresh (``pop.intent_age``) the ray leaves the shoal for it, coloured by its mood, and
when it gets there its mind is woken (``minds.wake``) to choose again; with no goal, or
a stale one, it flocks with the others. A line it says is a call: one message on
``"call"`` to the fish near it, voiced by ``voices.play_calls`` and written beside it.
While its mind thinks, a ring pulses around it. The frame loop never waits for the model.

The mind's goal is only a wish: the sketch holds it to the room before the ray swims
for it. Without the extra (``pip install "kiln-gl[minds]"``), or if its first calls all
fail (no Claude login? run ``claude`` once and ``/login``, or set ``ANTHROPIC_API_KEY``),
the shoal swims all the same: the ray just has no mind, and one note points at the
warning that says why. A call that fails later is asked again. ``--no-mind`` runs it
without a mind on purpose.

Keys    h caption   esc quit

Run: uv run python examples/22_protagonist.py [--frames N] [--no-mind]
"""

import sys
import textwrap

import numpy as np
from _common import run_example
from _kiln_touch import ASH, CLAY, EMBER, caption, glaze, with_alpha

import kiln
from kiln import Blend, agents

W, H = 1280, 800
N = 48
SIGHT, SPACE = 70.0, 26.0  # how far a fish sees the others, and the space it keeps
SEPARATE, ALIGN, COHERE, WANDER = 3.0, 1.0, 0.25, 60.0  # how hard each rule steers
CRUISE = 70.0  # the shoal's speed, points per second
SIZE = (4.0, 7.0)  # the fish's radii, points, before the breath
RAY_SIZE = 13.0
DEPTH = 0.3  # how far a breath swells a fish
BREATH = (0.15, 0.45)  # breaths a second
GOAL_FRESH = 25.0  # seconds a goal is followed after the mind set it
EVERY = 6.0  # seconds between two thoughts of the ray
GIVE_UP = 3  # failed calls, before any answer, after which the ray goes without a mind
MARGIN = 40.0  # the room a goal is held to, inside the window's edges
ARRIVED = 30.0  # how near the goal counts as there, points
HEARD = 420.0  # how far the ray's words carry, points
SPEECH = 6.0  # seconds a line stays written
MOODS = {"calm": ASH, "curious": glaze("gold", 0.4)[0], "afraid": EMBER}  # the ray, as it feels
PERSONA = (
    f"You are Pell, an old ray who swims with a shoal of small fish in a dark sea {W} "
    f"points wide and {H} tall (x grows right, y grows down). You are curious and like to "
    "lead the fish to new places, and you tell them what you see. Almost every time, say "
    "something short to them (under 60 characters)."
)
DESCRIBE = {
    "goal": f"the point (x, y) to swim to, inside {MARGIN:g}..{W - MARGIN:g} by "
    f"{MARGIN:g}..{H - MARGIN:g}; null to rejoin the shoal",
    "mood": "calm, curious or afraid",
}


def chirp():
    """The ray's voice: a low, soft Synth."""
    synth = kiln.Synth()
    synth.osc1_wave = "triangle"
    synth.cutoff = 1400.0
    synth.attack = 0.02
    synth.release = 0.9
    synth.volume = 0.3
    return synth


class Protagonist(kiln.App):
    def __init__(self, mind=True):
        super().__init__()
        self.mind = mind

    def setup(self):
        kiln.window.title = "Protagonist"
        kiln.clock.target_fps = 60
        kiln.window.background = CLAY
        self.rng = rng = np.random.default_rng(22)
        heading = rng.uniform(0, 2 * np.pi, N)
        self.pop = pop = agents.Population(
            N,
            intent=("goal", "mood"),
            pos=rng.uniform((0.25 * W, 0.25 * H), (0.75 * W, 0.75 * H), (N, 2)),
            vel=np.column_stack([np.cos(heading), np.sin(heading)]) * CRUISE,
            size=rng.uniform(*SIZE, N),
            breath_rate=rng.uniform(*BREATH, N),
            pitch=np.full(N, 146.8),  # D3: the ray's voice
            pan=np.zeros(N),
            goal=np.full((N, 2), np.nan),  # no goal: flock
            mood=np.array(["calm"] * N, object),
        )
        self.ray = int(pop.id[0])
        pop.size[0] = RAY_SIZE
        self.breath = agents.Rhythm(pop, rate="breath_rate", depth=DEPTH, rng=rng)
        self.msgs = agents.Messages(pop, topics=("call",), payload={"text": str, "pitch": float})
        self.voices = agents.Voices(pop, foreground=0, bank=0, crowd=False)
        self.voices.bind(pan="pan")
        self.voices.play_calls(self.msgs, "call", instrument=chirp, duration=0.35)
        self.minds = None
        if self.mind:
            self.minds = agents.Minds(
                pop,
                budget=1,
                describe=DESCRIBE,
                persona=PERSONA,
                every=EVERY,
                on=("arrived",),
                say=(self.msgs, "call", HEARD),
                timeout=30.0,
            )
            self.minds.possess(self.ray)
        else:
            print("[22] no mind: --no-mind; the ray flocks with the shoal")
        self.reached = None  # the goal the ray last reached, so it wakes its mind once
        self.ages = (np.inf, np.inf)  # the goal's and the mood's ages last frame
        self.speech = ("", -np.inf)  # the ray's last line, and when it was heard
        self.caption = True

    def mind_failed(self, why):
        """Takes the ray's mind away, saying why once: the shoal swims on without it."""
        print(f"[22] the ray has no mind: {why}")
        self.minds.release(self.ray)
        self.minds = None

    def goal(self, ray):
        """The mind's goal held to the room: what it answers is only ever a wish."""
        return np.clip(self.pop.goal[ray], MARGIN, (W - MARGIN, H - MARGIN))

    def step(self, dt):
        pop = self.pop
        pop.sense(HEARD)  # as far as the ray's words carry: the rules look nearer
        self.msgs.deliver()  # the ray's line reaches the fish near it
        inbox = self.msgs.inbox("call")
        said = np.flatnonzero(inbox.sender_id == self.ray)
        if len(said):
            self.speech = (str(inbox.text[said[0]]), kiln.clock.time)
        force = SEPARATE * agents.separate(pop, SPACE)
        force += ALIGN * agents.align(pop, SIGHT) + COHERE * agents.cohere(pop, SIGHT)
        force += agents.wander(pop, WANDER, self.rng)
        speed = np.linalg.norm(pop.vel, axis=1, keepdims=True)
        force += (pop.vel * (CRUISE / np.maximum(speed, 1e-9)) - pop.vel) * 0.5
        force += 2.0 * agents.contain(pop, ((0, 0), (W, H)), 80.0, CRUISE)
        ray = int(pop.index_of(self.ray))
        goal = self.goal(ray)
        fresh = pop.intent_age("goal")[ray] < GOAL_FRESH and np.isfinite(goal).all()
        if fresh:  # the mind's goal leads; the rules of the shoal wait
            fast = 1.6 if pop.mood[ray] == "afraid" else 1.2
            force[ray] = 4.0 * agents.arrive(pop, goal, fast * CRUISE, 120.0)[ray]
            there = np.linalg.norm(pop.pos[ray] - goal) < ARRIVED
            if there and self.minds is not None and self.reached != goal.tolist():
                self.reached = goal.tolist()
                self.minds.wake(self.ray, "arrived")
        pop.vel += force * dt
        pop.step(dt, 2 * CRUISE)

    def update(self):
        pop = self.pop
        if self.minds is not None:
            try:
                self.minds.update()  # never waits: asks the mind when due, applies answers
            except ImportError as error:
                self.mind_failed(str(error))
        if (
            self.minds is not None
            and self.minds.calls_failed >= GIVE_UP  # one failure may pass: it asks again
            and np.isinf(self.minds.answer_age[pop.index_of(self.ray)])
        ):
            self.mind_failed("its first calls failed: see the warning above")
        ray = int(pop.index_of(self.ray))
        ages = (pop.intent_age("goal")[ray], pop.intent_age("mood")[ray])
        if ages[0] < self.ages[0]:
            print(f"[22] goal applied: {np.round(pop.goal[ray], 1).tolist()}", flush=True)
        if ages[1] < self.ages[1]:
            print(f"[22] mood applied: {pop.mood[ray]}", flush=True)
        self.ages = ages
        pop.pan[:] = np.clip(2 * pop.pos[:, 0] / W - 1, -1, 1) * 0.8
        for dt in kiln.clock.fixed_steps(60):
            self.step(dt)
        self.voices.update()  # plays this frame's calls: the ray's lines
        if self.ray in self.voices.call_ids:
            print(f"[22] voiced say at {kiln.clock.time:.1f} s", flush=True)

    def draw(self):
        pop = self.pop
        now = kiln.clock.time
        swell = self.breath.value() / DEPTH  # -1 breathed out, 1 breathed in
        radius = pop.size * (1 + DEPTH * swell)
        ray = int(pop.index_of(self.ray))
        colour = MOODS.get(str(pop.mood[ray]), ASH)
        with kiln.style():
            kiln.blend(Blend.ADD)
            kiln.circles(
                pop.pos, radius * 2.6, with_alpha(glaze("turquoise", np.full(len(pop), 0.3)), 18)
            )
            kiln.blend(Blend.ALPHA)
            kiln.circles(pop.pos, radius, with_alpha(glaze("turquoise", 0.45 + 0.1 * swell), 200))
            kiln.fill(*colour, 240)
            kiln.circle(*pop.pos[ray], radius[ray])
        with kiln.style():
            kiln.fill(None)
            goal = self.goal(ray)
            if np.isfinite(goal).all() and pop.intent_age("goal")[ray] < GOAL_FRESH:
                kiln.stroke(*colour, 120)
                kiln.circle(*goal, 6)
                kiln.line(*pop.pos[ray], *goal)
            if self.minds is not None and self.ray in self.minds.thinking:
                pulse = 0.5 + 0.5 * np.sin(8 * now)  # thinking: a ring that breathes fast
                kiln.stroke(*ASH, 80 + 120 * pulse)
                kiln.stroke(width=1.5)
                kiln.circle(*pop.pos[ray], radius[ray] * 2 + 6 + 6 * pulse)
        text, when = self.speech
        if text and now - when < SPEECH:
            x, y = pop.pos[ray] + (radius[ray] + 10, -radius[ray])
            with kiln.style():
                kiln.fill(*ASH, 230 * min(1.0, 2 * (SPEECH - (now - when)) / SPEECH))
                kiln.text("\n".join(textwrap.wrap(text, 36)), x, y)
        if self.caption:
            mind = "a mind of its own" if self.minds is not None else "no mind"
            caption(
                "Protagonist",
                f"{N - 1} fish flock and breathe; the ray has {mind}: it sets its goal and mood,"
                " and speaks",
                "the model answers every few seconds; the frame never waits for it",
            )

    def key_pressed(self, key):
        if key == ord("h"):
            self.caption = not self.caption


if __name__ == "__main__":
    mind = "--no-mind" not in sys.argv
    if not mind:
        sys.argv.remove("--no-mind")
    run_example(Protagonist(mind), W, H, "Protagonist")
