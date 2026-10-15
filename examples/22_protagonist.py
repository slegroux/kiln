"""Protagonist: one creature of a breathing shoal has a mind of its own, and speaks.

Forty-eight small fish flock and breathe (an ``agents.Rhythm`` swells each one). One of
them, an old ray, is possessed by an ``agents.Minds``: every few seconds a model (Claude
Haiku, through the "minds" extra) reads what the ray is, sees and heard, and answers
with a ``goal``, a point to swim to, a ``mood``, and often a line to say. The sea gives it
reasons: a light drifts through it (food), a dark rock is a shelter, and now and then a
shadow sweeps by that the shoal flees. Their places are fields of the population, so the
ray's mind reads them with the rest. Goal and mood
are the population's intent fields, which only the mind writes: while the goal is set
and fresh (``pop.intent_age``) the ray leaves the shoal for it, coloured by its mood, and
when it gets there its mind is woken (``minds.wake``) to choose again; with no goal, or
a stale one, it flocks with the others. A line it says is a call: one message on
``"call"`` to the fish near it, voiced by ``voices.play_calls`` and written beside it;
some of the fish that hear it follow the ray for a while (they glow gold).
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
LIGHT_AT = (0.5 * W, 0.5 * H)  # the light drifts round here, on a slow loop
LIGHT_SWAY = (380.0, 230.0)
ROCK = (200.0, 620.0)  # the shelter
ROCK_SIZE = 46.0
SHADOW_EVERY, SHADOW_FROM, SHADOW_FOR = 20.0, 5.0, 12.0  # seconds: its cycle, arrival, stay
SHADOW_SIZE = 80.0
SCARE = 260.0  # how near the shadow frightens a fish, points
FOLLOW = 6.0  # seconds a fish follows the ray after it hears a call
LISTEN = 0.6  # the share of the fish that hear a call and follow
MOODS = {"calm": ASH, "curious": glaze("gold", 0.4)[0], "afraid": EMBER}  # the ray, as it feels
PERSONA = (
    f"You are Pell, an old ray who swims with a shoal of small fish in a dark sea {W} "
    f"points wide and {H} tall (x grows right, y grows down). You lead the fish, and you "
    "always have somewhere to go. Your fields tell the sea: light is the point of a drifting "
    "light, food for you and the shoal, always moving; rock is your shelter; shadow is a "
    "hunter's shadow sweeping across the sea, null when it is away; danger is 0 when no "
    "shadow is near and up to 1 when it is on you. Swim to the light when it is far from "
    "you, to the rock when danger is above 0.2, and to somewhere new in the dark when you "
    "have just arrived. Be afraid when danger is above 0.2, curious when you go to the "
    "light or somewhere new, calm only when resting. Almost every time, call to the fish "
    "(under 60 characters): tell them to follow you, or warn them."
)
DESCRIBE = {
    "goal": f"the point (x, y) to swim to, inside {MARGIN:g}..{W - MARGIN:g} by "
    f"{MARGIN:g}..{H - MARGIN:g}: the light, the rock or somewhere new; null only to rest "
    "with the shoal, which you do rarely",
    "mood": "one word: afraid when the shadow is near, curious on your way to the light or "
    "somewhere new, calm only at rest",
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
    def __init__(self, mind=True, think=None):
        """``think``: a scripted mind in place of the model, as the docs' video uses."""
        super().__init__()
        self.mind = mind
        self.think = think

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
            light=np.zeros((N, 2)),  # where the scene's things are, for every fish to read
            rock=np.zeros((N, 2)),
            shadow=np.full((N, 2), np.nan),  # NaN while the shadow is away
            danger=np.zeros(N),  # 1 with the shadow on a fish, 0 from SCARE away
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
                on=("arrived", "shadow"),
                say=(self.msgs, "call", HEARD),
                timeout=30.0,
                think=self.think,
            )
            self.minds.possess(self.ray)
        else:
            print("[22] no mind: --no-mind; the ray flocks with the shoal")
        self.follow_until = np.full(N, -np.inf)  # when each fish stops following the ray
        self.lane = 0.5 * H  # the row the shadow sweeps along, which follows the ray's
        self.alarmed = False  # whether the shadow was on the ray last step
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

    def scene(self, t):
        """Where the light and the shadow are at time ``t``; the shadow is None while away.

        The shadow sweeps across the sea, drifting to the ray's row as it goes.
        """
        light = np.array(LIGHT_AT) + LIGHT_SWAY * np.sin([0.11 * t, 0.17 * t + 1.0])
        local = t % SHADOW_EVERY
        if not SHADOW_FROM <= local < SHADOW_FROM + SHADOW_FOR:
            return light, None
        x = -SHADOW_SIZE + (W + 2 * SHADOW_SIZE) * (local - SHADOW_FROM) / SHADOW_FOR
        return light, np.array([x, self.lane])

    def step(self, dt):
        pop = self.pop
        now = kiln.clock.time
        self.lane += (pop.pos[pop.index_of(self.ray), 1] - self.lane) * min(1.0, 0.6 * dt)
        light, shadow = self.scene(now)
        pop.light[:] = light
        pop.rock[:] = ROCK
        pop.shadow[:] = np.nan if shadow is None else shadow
        pop.danger[:] = 0.0
        pop.sense(HEARD)  # as far as the ray's words carry: the rules look nearer
        self.msgs.deliver()  # the ray's line reaches the fish near it
        inbox = self.msgs.inbox("call")
        said = np.flatnonzero(inbox.sender_id == self.ray)
        if len(said):
            self.speech = (str(inbox.text[said[0]]), now)
        heard = inbox.recipient[inbox.sender_id == self.ray]
        self.follow_until[heard[self.rng.random(len(heard)) < LISTEN]] = now + FOLLOW
        force = SEPARATE * agents.separate(pop, SPACE)
        force += ALIGN * agents.align(pop, SIGHT) + COHERE * agents.cohere(pop, SIGHT)
        force += agents.wander(pop, WANDER, self.rng)
        speed = np.linalg.norm(pop.vel, axis=1, keepdims=True)
        force += (pop.vel * (CRUISE / np.maximum(speed, 1e-9)) - pop.vel) * 0.5
        force += 2.0 * agents.contain(pop, ((0, 0), (W, H)), 80.0, CRUISE)
        ray = int(pop.index_of(self.ray))
        follow = self.follow_until > now
        follow[ray] = False
        force += 1.5 * follow[:, None] * agents.arrive(pop, pop.pos[ray], CRUISE, 100.0)
        if shadow is not None:  # the fish flee the shadow, and the ray feels how near it is
            force += 3.0 * agents.flee(pop, shadow, 2 * CRUISE, SCARE)
            pop.danger[:] = np.clip(1 - np.linalg.norm(pop.pos - shadow, axis=1) / SCARE, 0, 1)
        alarmed = pop.danger[ray] > 0.2
        if alarmed and not self.alarmed and self.minds is not None:
            self.minds.wake(self.ray, "shadow")  # it is on the ray: its mind chooses again
        self.alarmed = alarmed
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
        light, shadow = self.scene(now)
        with kiln.style():
            kiln.blend(Blend.ADD)
            gold = glaze("gold", 0.1)[0]
            glow = 1 + 0.15 * np.sin(2 * now)
            for r, a in ((90, 10), (55, 18), (24, 40)):
                kiln.fill(*gold, a)
                kiln.circle(*light, r * glow)
            kiln.blend(Blend.ALPHA)
            kiln.fill(8, 5, 5, 235)
            kiln.stroke(*ASH, 40)
            kiln.circle(*ROCK, ROCK_SIZE)
            if shadow is not None:
                kiln.fill(6, 3, 3, 150)
                kiln.stroke(*EMBER, 70)
                kiln.circle(*shadow, SHADOW_SIZE)
        with kiln.style():
            kiln.blend(Blend.ADD)
            kiln.circles(
                pop.pos, radius * 2.6, with_alpha(glaze("turquoise", np.full(len(pop), 0.3)), 18)
            )
            heard = self.follow_until > now  # the fish that follow the ray glow gold
            kiln.circles(
                pop.pos[heard],
                radius[heard] * 2.2,
                with_alpha(glaze("gold", np.full(heard.sum(), 0.2)), 70),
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
