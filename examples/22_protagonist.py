"""Protagonist: one creature of a breathing shoal has a mind of its own, and speaks.

Forty-eight small fish flock and breathe (an ``agents.Rhythm`` swells each one). A fish is
a class, ``Fish``, and its ``step`` says what one fish does: flock, meander by random
numbers of its own, keep to the sea, flee the shadow, follow the ray when it was called,
and, for the ray, swim to its mind's goal. One of them, an old ray, is possessed by an
``agents.Minds``: every few seconds a model (Claude Haiku, through the "minds" extra)
reads what the ray is, sees and heard, and answers with a goal, a point to swim to
(``goal_x`` and ``goal_y``), a ``mood``, and often a line to say. The sea gives it
reasons: a light drifts through it (food), a dark rock is a shelter, and now and then a
shadow sweeps by that the shoal flees. Their places are fields of the fish, so the ray's
mind reads them with the rest. Goal and mood are the class's intent fields, which only
the mind writes, outside the step: while the goal is set and fresh
(``self.intent_age``) the ray leaves the shoal for it, coloured by its mood, and when it
gets there its mind is woken (``minds.wake``) to choose again; with no goal, or a stale
one, it flocks with the others. A line it says is a call: one message on ``"call"`` to
the fish near it, voiced by ``voices.play_calls`` and written beside it; some of the
fish that hear it follow the ray for a while (they glow gold). While its mind thinks, a
ring pulses around it. The frame loop never waits for the model.

The mind's goal and mood are only wishes: the goal is held to the room before the ray
swims for it, a goal is a point only when one answer gives both ``goal_x`` and ``goal_y``,
and a mood that isn't one of the three is read as calm. Without the extra
(``pip install "kiln-gl[minds]"``), or if its first calls all fail (no Claude login? run
``claude`` once and ``/login``, or set ``ANTHROPIC_API_KEY``), the shoal swims all the
same: the ray just has no mind, and one note points at the warning that says why. A call
that fails later is asked again. ``--no-mind`` runs it without a mind on purpose.

Keys    h caption   esc quit

Run: uv run python examples/22_protagonist.py [--frames N] [--no-mind]
"""

import math
import sys
import textwrap

import numba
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
# How close in age goal_x and goal_y must be to count as one answer's point, seconds: one
# answer lands both at once, and two answers land frames apart.
TOGETHER = 1e-3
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
CALM, CURIOUS, AFRAID = 0, 1, 2  # the ray's moods
MOOD_NAMES = ("calm", "curious", "afraid")
MOODS = (ASH, glaze("gold", 0.4)[0], EMBER)  # the ray, as it feels: indexed by its mood
BOUNDS = ((0, 0), (W, H))  # the sea, for contain: its lowest and highest corner
PERSONA = (
    f"You are Pell, an old ray who swims with a shoal of small fish in a dark sea {W} "
    f"points wide and {H} tall (x grows right, y grows down). You lead the fish, and you "
    "always have somewhere to go. Your fields tell the sea: light_x and light_y are the "
    "point of a drifting light, food for you and the shoal, always moving; rock_x and rock_y "
    "are your shelter; shadow_x and shadow_y are a hunter's shadow sweeping across the sea, "
    "null when it is away; danger is 0 when no shadow is near and up to 1 when it is on you. "
    "arrived is true when you have reached your goal; follow_until is a time for the fish "
    "that heard you, which you can leave alone. "
    "Swim to the light when it is far from you, to the rock when danger is above 0.2, and to "
    "somewhere new in the dark when you have just arrived. Be afraid when danger is above "
    "0.2, curious when you go to the light or somewhere new, calm only when resting. Almost "
    "every time, call to the fish (under 60 characters): tell them to follow you, or warn "
    "them."
)
DESCRIBE = {
    "goal_x": f"the x of the point to swim to, {MARGIN:g}..{W - MARGIN:g}: the light's, the "
    "rock's or somewhere new; null only to rest with the shoal, which you do rarely. Always "
    "give goal_x and goal_y together: one alone is not a goal",
    "goal_y": f"the y of the point to swim to, {MARGIN:g}..{H - MARGIN:g}; always given with "
    "goal_x",
    "mood": "one of 0, 1 or 2: 2 afraid when the shadow is near, 1 curious on your way to the "
    "light or somewhere new, 0 calm only at rest",
}


# What a mind answers is only a wish. These two are read by the step and by the sketch
# alike, so they are compiled (a step calls only @numba.njit functions of its own).
@numba.njit
def held(x, y):
    """A goal held to the room, MARGIN inside the window's edges."""
    return min(max(x, MARGIN), W - MARGIN), min(max(y, MARGIN), H - MARGIN)


@numba.njit
def mood_of(mood):
    """The mind's mood if it is one of the three, else calm."""
    return mood if CALM <= mood <= AFRAID else CALM


def chirp():
    """The ray's voice: a low, soft Synth."""
    synth = kiln.Synth()
    synth.osc1_wave = "triangle"
    synth.cutoff = 1400.0
    synth.attack = 0.02
    synth.release = 0.9
    synth.volume = 0.3
    return synth


class Fish(agents.Agent):
    intent = ("goal_x", "goal_y", "mood")  # what the ray's mind writes, and nothing else does
    goal_x: float = math.nan  # the point to swim to; NaN: no goal, flock
    goal_y: float = math.nan
    mood: int = CALM
    size: float = 5.0  # its radius, points, before the breath
    breath_rate: float = 0.3  # breaths a second, which the Rhythm reads
    pitch: float = 146.8  # D3: the ray's voice
    pan: float = 0.0
    # Where the sea's things are, for every fish to read; the shadow is NaN while away.
    light_x: float = 0.0
    light_y: float = 0.0
    rock_x: float = 0.0
    rock_y: float = 0.0
    shadow_x: float = math.nan
    shadow_y: float = math.nan
    danger: float = 0.0  # 1 with the shadow on a fish, 0 from SCARE away
    follow_until: float = -math.inf  # when it stops following the ray, on Kiln's clock
    arrived: bool = False  # the ray is at its goal: the sketch wakes its mind

    def step(self, dt, now, ray, rx, ry):
        """Flocks, meanders, keeps to the sea, flees the shadow and follows the ray's call.

        The ray, ``ray`` by its id at (``rx``, ``ry``), swims for its mind's goal instead
        while the goal is set and fresh, held to the room: the goal is only a wish. Both its
        fields must come from one answer (the same age), so an answer with only one of them
        never pairs a new x with an old y.
        """
        sx, sy = agents.separate(self, SPACE)
        lx, ly = agents.align(self, SIGHT)
        cx, cy = agents.cohere(self, SIGHT)
        wx, wy = agents.wander(self, WANDER)
        kx, ky = agents.contain(self, BOUNDS, 80.0, CRUISE)
        speed = math.sqrt(self.vel[0] * self.vel[0] + self.vel[1] * self.vel[1])
        ease = CRUISE / max(speed, 1e-9)  # toward cruising speed, along its heading
        ax = SEPARATE * sx + (ALIGN * lx + COHERE * cx) + wx
        ax = ax + (self.vel[0] * ease - self.vel[0]) * 0.5 + 2.0 * kx
        ay = SEPARATE * sy + (ALIGN * ly + COHERE * cy) + wy
        ay = ay + (self.vel[1] * ease - self.vel[1]) * 0.5 + 2.0 * ky
        if self.follow_until > now and self.id != ray:  # it heard the ray's call
            fx, fy = agents.arrive(self, (rx, ry), CRUISE, 100.0)
            ax += 1.5 * fx
            ay += 1.5 * fy
        self.danger = 0.0
        if not math.isnan(self.shadow_x):  # flee the shadow, and feel how near it is
            fx, fy = agents.flee(self, (self.shadow_x, self.shadow_y), 2 * CRUISE, SCARE)
            ax += 3.0 * fx
            ay += 3.0 * fy
            dx, dy = self.pos[0] - self.shadow_x, self.pos[1] - self.shadow_y
            near = 1.0 - math.sqrt(dx * dx + dy * dy) / SCARE
            self.danger = min(max(near, 0.0), 1.0)
        self.arrived = False
        has_goal = not math.isnan(self.goal_x) and not math.isnan(self.goal_y)
        age_x, age_y = self.intent_age("goal_x"), self.intent_age("goal_y")
        fresh = abs(age_x - age_y) < TOGETHER and max(age_x, age_y) < GOAL_FRESH  # one answer
        if self.id == ray and has_goal and fresh:
            # The mind's goal leads, held to the room; the rules of the shoal wait.
            gx, gy = held(self.goal_x, self.goal_y)
            fast = 1.6 if mood_of(self.mood) == AFRAID else 1.2
            fx, fy = agents.arrive(self, (gx, gy), fast * CRUISE, 120.0)
            ax, ay = 4.0 * fx, 4.0 * fy
            dx, dy = self.pos[0] - gx, self.pos[1] - gy
            self.arrived = math.sqrt(dx * dx + dy * dy) < ARRIVED
        self.vel[0] += ax * dt
        self.vel[1] += ay * dt
        speed = math.sqrt(self.vel[0] * self.vel[0] + self.vel[1] * self.vel[1])
        if speed > 2 * CRUISE:
            self.vel[0] *= 2 * CRUISE / speed
            self.vel[1] *= 2 * CRUISE / speed
        self.pos[0] += self.vel[0] * dt
        self.pos[1] += self.vel[1] * dt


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
        self.pop = pop = Fish.population(
            N,
            pos=rng.uniform((0.25 * W, 0.25 * H), (0.75 * W, 0.75 * H), (N, 2)),
            vel=np.column_stack([np.cos(heading), np.sin(heading)]) * CRUISE,
            size=rng.uniform(*SIZE, N),
            breath_rate=rng.uniform(*BREATH, N),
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
        """The goal the step follows, held to the room, or None: as the step reads it."""
        pop = self.pop
        x, y = pop.goal_x[ray], pop.goal_y[ray]
        age_x, age_y = pop.intent_age("goal_x")[ray], pop.intent_age("goal_y")[ray]
        if np.isnan(x) or np.isnan(y) or abs(age_x - age_y) >= TOGETHER:
            return None
        if max(age_x, age_y) >= GOAL_FRESH:
            return None
        return held(x, y)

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
        pop.light_x[:], pop.light_y[:] = light
        pop.rock_x[:], pop.rock_y[:] = ROCK
        pop.shadow_x[:], pop.shadow_y[:] = (np.nan, np.nan) if shadow is None else shadow
        pop.sense(HEARD)  # as far as the ray's words carry: the rules look nearer
        self.msgs.deliver()  # the ray's line reaches the fish near it
        inbox = self.msgs.inbox("call")
        said = np.flatnonzero(inbox.sender_id == self.ray)
        if len(said):
            self.speech = (str(inbox.text[said[0]]), now)
        heard = inbox.recipient[inbox.sender_id == self.ray]
        pop.follow_until[heard[self.rng.random(len(heard)) < LISTEN]] = now + FOLLOW
        ray = int(pop.index_of(self.ray))
        Fish.run(pop, dt, now, self.ray, *pop.pos[ray], rng=self.rng)  # every fish's step
        # What the step found, the sketch tells the ray's mind: the shadow is on it, or
        # it got where it was going. Its mind chooses again.
        alarmed = pop.danger[ray] > 0.2
        if alarmed and not self.alarmed and self.minds is not None:
            self.minds.wake(self.ray, "shadow")
        self.alarmed = alarmed
        goal = self.goal(ray)
        if pop.arrived[ray] and self.minds is not None and self.reached != goal:
            self.reached = goal
            self.minds.wake(self.ray, "arrived")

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
        ages = (pop.intent_age("goal_x")[ray], pop.intent_age("mood")[ray])
        if ages[0] < self.ages[0] and self.goal(ray) is not None:  # a whole new goal
            goal = np.round((pop.goal_x[ray], pop.goal_y[ray]), 1).tolist()
            print(f"[22] goal applied: {goal}", flush=True)
        if ages[1] < self.ages[1]:
            print(f"[22] mood applied: {MOOD_NAMES[mood_of(pop.mood[ray])]}", flush=True)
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
        colour = MOODS[mood_of(pop.mood[ray])]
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
            heard = pop.follow_until > now  # the fish that follow the ray glow gold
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
            if goal is not None:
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
