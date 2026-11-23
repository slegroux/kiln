"""Rhythm: a periodic quantity per agent (breathing, a wingbeat, a pulse) as a rule of time.

A ``Rhythm`` gives every agent a phase that advances at the agent's own rate, and a wave
that turns the phase into a number to draw by::

    pop = agents.Population(500, breath_rate=rng.uniform(0.2, 0.6, 500))
    breath = agents.Rhythm(pop, rate="breath_rate", depth=0.3, rng=rng)
    kiln.circles(pop.pos, 6 * (1 + breath.value()))

The phase is a function of time, not a counter stepped each frame, so it does not depend
on the frame rate, and two things that read the same rule at the same time agree. It is
piecewise linear in time: ``phase = anchor_phase + rate * (time - anchor_time)`` (in
cycles). Each agent keeps its anchor as population fields, so it follows the agent
through ``spawn`` and ``kill``.

Changes go through ``anchor()``, which starts a new segment for every agent whose rate
changed, all at one time, from the phase the old segment had reached. So the phase never
jumps, and when a change takes effect does not depend on when or how often the rhythm is
read. Kiln anchors every rhythm after each fixed step (``kiln.clock.fixed_steps``), at
the step's time, and once per frame, after ``App.update`` and before ``App.draw``, at the
frame's time; a reading in a running sketch that finds a change still waiting anchors it
first, at that same time. In a loop of your own (a test, a script), call ``anchor()``
after changing a rate: there a reading with a change waiting raises.

The clock is Kiln's (in a running sketch the start of the frame, so every reading in a
frame agrees; inside a fixed step the step's time, ``kiln.clock.step_time``; elsewhere
``kiln.clock.time``), except while sound is in use: the audio device is playing, or an
offline render is in progress (``kiln.sound.offline.rendering``). Then it is the heard
clock, ``kiln.master.time``, so a drawing follows what is heard, and an
``agents.Voices`` plays the same rule on the audio thread, per sample. Sound in use is
an explicit state: an engine loaded but stopped, or a sample clock that once moved,
leaves a rhythm on Kiln's clock, so a rhythm never freezes on an idle sample clock.

On the heard clock:

- The frame loop reads both clocks once per frame, at one instant after ``App.update``,
  as a pair, and maps a time of Kiln's clock (a fixed step's, the frame's) onto the
  heard clock through it, so a change written in a step lands at the same heard time at
  any frame rate. ``App.draw`` reads at the heard time read there.
- The heard clock never goes back within a stream: a reading earlier than the last one
  (jitter, a stale reading, a restarted device learning its latency) is held at the last
  one until the clock catches up, a short pause. A change of
  ``kiln.master.display_latency`` is no step of the clock: it applies at once, exactly,
  and moves only the drawing. An ``agents.Voices`` plays the rule on the sample clock
  as it is, so the sound never jumps, and the picture leads it by the latency, the
  time a frame takes to be seen.
- The source changes only at that reading, at a frame, by a pure shift of the time base:
  every phase carries over, with no jump and no frozen frame, also when the device's
  ``stop()`` or ``start()`` blocks ``App.update`` (the frame that switches is drawn at
  the reading, after it, and a change in the next frame's fixed steps, whose times come
  before that reading, takes effect there, on either clock).
- A change takes effect at the render horizon, the heard time the audio can still play
  it at exactly, which the drawing reaches a little later (the lag: the device's
  latency, the limiter's lookahead and a buffer or two, less a display latency; with
  one above that, the drawing is past the horizon, and a change takes effect at the
  drawn time). Until then a reading sees the old segment: each agent keeps a few past
  segments, as many as its changes within the lag need, so the drawing and the sound
  agree through a run of changes on consecutive frames.
- An anchor is never placed before the last one sent to the audio: an earlier time is
  moved up to it.

When a clock goes back (a new run, ``kiln.clock.reset()``), the anchors move with it, so
every phase carries over.
"""

from __future__ import annotations

import math
import sys
import weakref
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from kiln import _state, utils
from kiln._modes import Mode
from kiln.agents.population import Population

_ANCHORS = ("time", "phase", "rate", "ring", "anchored")

# An agent's starting phase hashes its id with the rhythm's seed (splitmix64's mixer).
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)

# A heard reading earlier than the last one, within a stream (jitter, a stale reading, a
# restarted device learning its latency), is held at the last one until the clock catches
# up. A step back larger than this is a new clock: the anchors move with it (went back).
_HOLD_MAX = 0.25
_RING_MAX = 64  # past segments kept per agent, at most


class Wave(Mode):
    """The shape of a rhythm's cycle, from -1 to 1.

    SINE, TRIANGLE and SAW are 0 at phase 0 and rising; SQUARE starts high, at 1.

    Attributes:
        SINE: A sine, from -1 to 1.
        TRIANGLE: A triangle, from -1 to 1, rising and falling at the same speed.
        SAW: A sawtooth, rising from -1 to 1 and then jumping back.
        SQUARE: 1 for the first half of the cycle and -1 for the second.

    See also: ``Rhythm``, ``Voices``.
    """

    SINE = "sine"
    TRIANGLE = "triangle"
    SAW = "saw"
    SQUARE = "square"


def _wave(wave: Wave, phase: np.ndarray) -> np.ndarray:
    """The wave at ``phase`` (cycles, in [0, 1)), from -1 to 1."""
    if wave is Wave.SINE:
        return np.sin(2.0 * math.pi * phase)
    if wave is Wave.TRIANGLE:
        return 4.0 * np.abs((phase - 0.25) % 1.0 - 0.5) - 1.0
    if wave is Wave.SAW:
        return 2.0 * ((phase + 0.5) % 1.0) - 1.0
    return np.where(phase < 0.5, 1.0, -1.0)


def _field_values(
    pop: Population, source: str | float, what: str, *, finite: bool = False
) -> np.ndarray:
    """``source`` as an (n,) float array: a field's values, or one number for all.

    ``finite`` also rejects a field with a NaN or an infinity in it.
    """
    n = len(pop)
    if isinstance(source, str):
        if not pop.has_field(source):
            raise ValueError(f"{what}={source!r} is not a field of the population")
        values = getattr(pop, source)
        if values.shape != (n,) or values.dtype.kind not in "fiu":
            raise ValueError(f"{what} field {source!r} must be a numeric (n,) array")
        values = values.astype(np.float64, copy=False)
        if finite:
            bad = ~np.isfinite(values)
            if bad.any():  # one NaN in the bank would silence every partial
                raise ValueError(
                    f"{what} field {source!r} must be finite, got {values[bad][0]} for agent"
                    f" {int(pop.id[bad][0])}"
                )
        return values
    value = float(source)
    if not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number, got {source!r}")
    return np.full(n, value)


def _pending(
    rate: np.ndarray, anchor_rate: np.ndarray, anchored: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The agents with no anchor yet, and those whose rate changed since theirs."""
    fresh = np.flatnonzero(~anchored)
    moved = np.flatnonzero(anchored & (rate != anchor_rate))  # NaN is always "moved"
    return fresh, moved


def _check_rates(rate: np.ndarray) -> None:
    if len(rate) and not (np.isfinite(rate).all() and (rate >= 0).all()):
        raise ValueError("rate must be finite and 0 or more")


# every live rhythm, anchored by the step and frame hooks
_rhythms = weakref.WeakSet()

# The clocks, read once per frame (``_latch_clocks``): Kiln's frame time, whether sound
# is in use, and while it is, the heard time and the lag to the render horizon. ``pair``
# is the latest (heard, kiln) reading taken while sound was in use: the map between the
# two clocks. ``frame_dt`` is the latest frame's length on Kiln's clock.
_latch: dict = {
    "kiln": None,
    "frame": None,  # the frame number the frame hook read the clocks in
    "switched": None,  # the frame number the source last changed in
    "switched_at": None,  # Kiln's time the frame hook read then: what that frame drew
    "sound": False,
    "pair": None,
    "lag": 0.0,
    "frame_dt": 0.0,
}


def _sound_effects():
    """``kiln.sound.effects`` while sound is in use (live, or an offline render), else None.

    Nothing is imported: with the sound modules not loaded, sound is not in use.
    """
    effects = sys.modules.get("kiln.sound.effects")
    if effects is not None and effects._in_use():
        return effects
    return None


def _latch_clocks(*, frame: bool = False) -> None:
    """Reads the clocks once, as a pair, and moves every rhythm whose source changed.

    The frame hook calls it (``frame``), so a source changes only at a frame, at the
    frame's own time, never in the middle of a step; ``anchor()`` outside any frame does
    too. Only the frame hook measures the frame's length: two readings a few
    microseconds apart, in a loop of the caller's own, would shrink it to nothing.
    """
    kiln_time = utils.clock.time  # now: both clocks are read at one instant
    effects = _sound_effects()
    last = _latch["kiln"]
    if frame and last is not None and kiln_time > last:
        _latch["frame_dt"] = kiln_time - last
    pair = _latch["pair"] if _latch["sound"] else None
    _latch["kiln"] = kiln_time
    _latch["frame"] = _state.frame_num if frame and _state.app is not None else None
    _latch["sound"] = effects is not None
    if effects is not None:
        heard, horizon = effects._heard_horizon()
        latency = effects.master.display_latency  # a knob: its changes apply at once
        sound = heard - latency
        if pair is not None and pair[0] - pair[2] - _HOLD_MAX <= sound < pair[0] - pair[2]:
            sound = pair[0] - pair[2]  # held: a step back waits for the clock
        heard = sound + latency
        # A change of the knob is no step of the clock, however large: the last readings
        # move with it. (Not ``_sent``: the audio's map of time has no latency in it.)
        if pair is not None and latency != pair[2]:
            for rhythm in tuple(_rhythms):
                if rhythm._clock == "sound" and rhythm._seen is not None:
                    rhythm._seen += latency - pair[2]
        _latch["pair"] = (heard, kiln_time, latency)
        _latch["lag"] = max(horizon - heard, 0.0)
    switched = [rhythm._follow() for rhythm in tuple(_rhythms)]
    if any(switched) and _state.app is not None:
        _latch["switched"] = _state.frame_num
        _latch["switched_at"] = kiln_time


def _anchor_steps() -> None:
    """Step hook: anchors every rhythm at the step's time.

    A rhythm whose rate is invalid is left as it is, so that its next reading raises, in
    the sketch's own code.
    """
    for rhythm in tuple(_rhythms):
        try:
            rhythm._anchor(None, moved=not rhythm._bound())
        except ValueError:
            pass


def _anchor_frame() -> None:
    """Frame hook: reads the clocks, then anchors every rhythm at the frame's time."""
    _latch_clocks(frame=True)
    _anchor_steps()


def _end_of_run() -> None:
    """Reset hook: a rhythm on the heard clock goes back to Kiln's, which a new run resets."""
    _latch["sound"] = False
    for rhythm in tuple(_rhythms):
        rhythm._follow()
    _latch.update(
        kiln=None, frame=None, switched=None, switched_at=None, pair=None, lag=0.0, frame_dt=0.0
    )


def _watch(rhythm: Rhythm) -> None:
    """Has Kiln anchor ``rhythm`` after every fixed step and once per frame."""
    _rhythms.add(rhythm)
    if _anchor_frame not in _state.frame_hooks:
        _state.frame_hooks.append(_anchor_frame)
    if _anchor_steps not in _state.step_hooks:
        _state.step_hooks.append(_anchor_steps)
    if _end_of_run not in _state.reset_hooks:
        _state.reset_hooks.append(_end_of_run)


def _frame_time() -> float:
    """Now, outside a step: the frame's time in a running sketch, else ``clock.time``.

    The frame's time is its start until the frame hook reads the clocks, after
    ``App.update``, and that reading from then on. The heard clock maps it through the
    pair read there, so ``App.draw`` reads the heard time the hook read.
    """
    if _state.app is not None:
        if _latch["frame"] == _state.frame_num and _latch["kiln"] is not None:
            return _latch["kiln"]
        return _state.frame_start - _state.start_time
    return utils.clock.time


def _kiln_frame_time() -> float:
    """The frame's time on Kiln's clock: its start, so every reading of a frame agrees.

    What ``App.update`` does after its fixed steps then never moves where a step's change
    lands: at the step's time. With frames on the step grid that is never before what
    the last frame drew; off it, as on any real clock, a step can trail that by up to a
    step (it runs once its whole length has passed). In the frame whose hook switched
    the source it is the hook's reading instead, so that a long ``App.update`` before
    the switch (a device's ``stop()`` draining its buffers) is drawn where it ended; a
    change in the next frame's steps lands no earlier than that (``Rhythm._anchor``).
    """
    if _state.app is not None and _latch["switched"] != _state.frame_num:
        return _state.frame_start - _state.start_time
    return _frame_time()


def _outside_a_frame() -> bool:
    """Neither in a running sketch nor in a fixed step: a loop of the caller's own."""
    return _state.app is None and _state.step_time is None


class Rhythm:
    """A rhythm per agent: a phase that advances at each agent's rate, read through a wave.

    The rate is in cycles per second, and may be a number or the name of a field of the
    population (one rate per agent, changed freely: the phase stays continuous). The
    depth scales the wave the same way. ``value()`` is ``depth * wave(phase)``, in
    ``[-depth, depth]``; ``phase()`` is the phase itself.

    A rate change takes effect when the rhythm is next anchored. In a running sketch that
    needs no call: a rate written in a step of ``kiln.clock.fixed_steps`` takes effect at
    that step's time, the same at any frame rate, and one written anywhere else
    (``App.update``, an event callback, ``kiln.call_soon``, ``App.draw``) at the frame's
    time, by the frame loop or by the first reading that finds it. Only a rate written
    in ``App.draw`` after the rhythm's last reading waits for the next frame.
    ``anchor(time=t)`` places a change exactly. Outside a running sketch, reading a
    rhythm whose rate changed, or whose population gained agents, since it was last
    anchored raises ``RuntimeError``, so a change is never lost, nor timed by when it
    happens to be read.

    While sound is in use the rhythm runs on the heard clock, ``Master.time``, so what it
    draws lines up with what is heard; with an ``agents.Voices`` playing it, a change takes
    effect at the horizon of the voices' next ``update``, where the sound can follow it
    exactly.

    The rhythm adds five fields to the population, named after ``name``: ``<name>_time``,
    ``<name>_phase`` and ``<name>_rate``, the anchor of the agent's current segment;
    ``<name>_ring``, the agent's past segments, newest first, as ``(time, phase, rate)``
    rows, so that a reading earlier than a change still sees the segment it falls in;
    and ``<name>_anchored``, whether the agent has an anchor yet. The agents present
    when the rhythm is made are anchored at time 0 of its clock; an agent spawned later
    is anchored when the rhythm next is. Each starts at phase 0, or, when ``rng`` is
    given, at a phase drawn from its id and a seed taken from ``rng`` once, here. So a
    crowd does not breathe in unison, and the phases depend neither on when the rhythm
    is read nor on what else draws from ``rng``.

    Args:
        pop: The population whose agents carry the rhythm.
        rate: Cycles per second, 0 or more: one number, or the name of a numeric field of
            ``pop`` holding one per agent. 0 holds the phase still.
        depth: The wave's amplitude: one number, or the name of a numeric field. 0 gives
            a constant 0.
        wave: The shape of the cycle, a ``Wave``.
        name: The prefix of the rhythm's fields. Give each rhythm of a population its own.
        rng: A ``numpy.random.Generator`` to seed the agents' starting phases; None starts
            them all at phase 0.

    Attributes:
        pop: The population.
        rate: The rate, as given.
        depth: The depth, as given.
        wave: The ``Wave``.
        name: The fields' prefix.

    Raises:
        ValueError: If ``rate`` or ``depth`` names something that is not a numeric
            ``(n,)`` field of the population or is not a finite number, a rate is
            negative, or one of the rhythm's fields already exists. The population is
            left as it was.

    See also: ``Wave``, ``Voices``, ``Master.time``.
    """

    def __init__(
        self,
        pop: Population,
        rate: str | float,
        depth: str | float = 1.0,
        wave: Wave | str = Wave.SINE,
        *,
        name: str = "rhythm",
        rng: np.random.Generator | None = None,
    ):
        self.pop = pop
        self.rate = rate
        self.depth = depth
        self.wave = Wave(wave)
        self.name = str(name)
        rates = _field_values(self.pop, rate, "rate")  # fail now, not at the first reading
        _check_rates(rates)
        _field_values(self.pop, depth, "depth")
        fields = [self._field(part) for part in _ANCHORS]
        taken = [f for f in fields if pop.has_field(f) or hasattr(pop, f)]
        if taken:
            raise ValueError(f"the population already has {taken}: give this rhythm its own name")
        self._seed = None if rng is None else np.uint64(rng.integers(0, 2**63))
        self._seen = None  # the clock at the last anchoring, to notice it going back
        # the clock the anchors are on: "kiln", or "sound" (the heard clock). Outside a
        # frame the latch is whatever the last loop left: read the clocks now. Inside one
        # the frame hook owns it (one reading a frame).
        if _outside_a_frame():
            _latch_clocks()
        self._clock = "sound" if _latch["sound"] and _sound_effects() is not None else "kiln"
        self._voices = weakref.WeakSet()  # the Voices that play it
        self._sent = None  # the latest render horizon the audio was given anchors up to
        self._unsent = np.zeros(0, np.int64)  # ids anchored since then
        self._resend = True  # every agent's anchor is new to the audio (none sent, or the
        # clock changed)
        # each agent's anchor as the audio was last given it: (ids, (time, phase, rate))
        self._played_ids = np.zeros(0, np.int64)
        self._played = np.zeros((0, 3))
        n = len(pop)
        start = self._start(pop.id)
        pop.add_field(fields[0], np.zeros(n))
        pop.add_field(fields[1], start)
        pop.add_field(fields[2], rates.copy())
        pop.add_field(fields[3], np.stack([np.zeros(n), start, rates], axis=1)[:, None, :])
        pop.add_field(fields[4], np.ones(n, bool))
        _watch(self)

    def __repr__(self) -> str:
        return f"<Rhythm {self.name!r} {self.wave.value} rate={self.rate!r} depth={self.depth!r}>"

    def _field(self, part: str) -> str:
        return f"{self.name}_{part}"

    def _anchors(self) -> tuple[np.ndarray, ...]:
        return tuple(getattr(self.pop, self._field(part)) for part in _ANCHORS)

    def _start(self, ids: np.ndarray) -> np.ndarray:
        """The starting phases of the agents with ``ids``: 0, or a hash of id and seed."""
        if self._seed is None:
            return np.zeros(len(ids))
        z = self._seed + ids.astype(np.uint64) * _GOLDEN
        z = (z ^ (z >> np.uint64(30))) * _MIX1
        z = (z ^ (z >> np.uint64(27))) * _MIX2
        z ^= z >> np.uint64(31)
        return (z >> np.uint64(11)).astype(np.float64) / 2.0**53

    # --- the clock

    def _on_heard(self, kiln_time: float) -> float:
        """A time of Kiln's clock mapped onto the heard clock, through the latched pair."""
        heard, kiln, _ = _latch["pair"]
        return heard + (kiln_time - kiln)

    def _frame_now(self) -> float:
        """The frame's time on the rhythm's clock (never a step's)."""
        if self._clock == "kiln":
            return _kiln_frame_time()
        return self._on_heard(_frame_time())

    def _now(self) -> float:
        """The rhythm's time now: the step's inside a fixed step, else the frame's."""
        step = _state.step_time
        if step is None:
            return self._frame_now()
        return step if self._clock == "kiln" else self._on_heard(step)

    def _default(self) -> float:
        """When a change takes effect by default: now, or on the heard clock the horizon."""
        return self._now() + (_latch["lag"] if self._clock == "sound" else 0.0)

    def _follow(self) -> bool:
        """Puts the anchors on the clock the latch says sound calls for, keeping every phase.

        Returns whether the source changed.
        """
        clock = "sound" if _latch["sound"] else "kiln"
        if clock == self._clock:
            return False
        heard, kiln, _ = _latch["pair"] if _latch["pair"] is not None else (0.0, 0.0, 0.0)
        delta = heard - kiln if clock == "sound" else kiln - heard
        self._shift(delta)
        if self._seen is not None:
            self._seen += delta
        self._clock = clock
        self._sent = None
        self._resend = True
        return True

    def _shift(self, delta: float) -> None:
        """Moves every anchor ``delta`` seconds: a new time base, with every phase kept."""
        anchor_time = getattr(self.pop, self._field("time"))
        anchor_time += delta
        ring = getattr(self.pop, self._field("ring"))
        ring[:, :, 0] += delta
        self._played[:, 0] += delta

    def _went_back(self) -> bool:
        if self._seen is None:
            return False
        # On Kiln's clock any step back is a new clock (a new run, kiln.clock.reset()).
        slack = _HOLD_MAX if self._clock == "sound" else 0.0
        return bool(self._frame_now() < self._seen - slack)  # the heard clock is numpy's

    def _bound(self) -> bool:
        """Whether a Voices plays the rhythm on the heard clock: it anchors the changes."""
        return self._clock == "sound" and len(self._voices) > 0

    def _sync(self) -> None:
        """Outside any frame (a loop of the caller's own), reads the clocks now.

        ``phase()`` and ``value()`` don't: they read the anchors and change nothing.
        """
        if _outside_a_frame():
            _latch_clocks()

    # --- the segments

    def _phases(self, rows: np.ndarray, time: float | np.ndarray) -> np.ndarray:
        """The phases of the agents at ``rows`` at ``time``, from the segment it falls in."""
        anchor_time, anchor_phase, anchor_rate, ring, _ = self._anchors()
        dt = time - anchor_time[rows]
        out = anchor_phase[rows] + anchor_rate[rows] * dt
        back = np.flatnonzero(dt < 0.0)
        if len(back):  # earlier than the anchor: the newest past segment that began by then
            past = ring[rows[back]]
            t = time if np.ndim(time) == 0 else np.asarray(time)[back]
            began = past[:, :, 0] <= np.reshape(t, (-1, 1))
            j = np.where(began.any(axis=1), began.argmax(axis=1), past.shape[1] - 1)
            seg = past[np.arange(len(back)), j]
            out[back] = seg[:, 1] + seg[:, 2] * (t - seg[:, 0])
        return out % 1.0

    def _room(self, rows: np.ndarray) -> None:
        """Adds a past segment to every agent's ring if ``rows``' oldest may still be read.

        A reading can come as far back as a frame or a fixed step before the frame's
        time; a segment that ends after that is kept.
        """
        anchor_time, _, _, ring, _ = self._anchors()
        size = ring.shape[1]
        if size >= _RING_MAX:
            return
        after = ring[rows, size - 2, 0] if size >= 2 else anchor_time[rows]
        steps = [1.0 / rate for rate in _state.fixed_clocks]
        floor = self._frame_now() - max([_latch["frame_dt"], *steps])
        if ((after > floor) & (ring[rows, size - 1, 0] < after)).any():
            name = self._field("ring")
            wider = np.concatenate([ring, ring[:, -1:]], axis=1)
            object.__setattr__(self.pop, name, wider)
            self.pop._shapes[name] = wider.shape[1:]

    def _sent_rows(self, rows: np.ndarray) -> np.ndarray:
        """Which of ``rows`` have a current anchor the audio already has (a Voices sent it)."""
        if self._clock != "sound" or self._sent is None or self._resend:
            return np.zeros(len(rows), bool)
        return ~np.isin(self.pop.id[rows], self._unsent)

    def _segment(self, rows: np.ndarray, time: float, rate: np.ndarray) -> None:
        """Starts a segment at ``time`` for ``rows``, from the phase reached by then.

        An anchor the audio already has is never changed: the new segment starts no
        earlier than it and goes after it, with the sent one kept in the ring (so the
        drawing reads, and ``_take`` continues from, what the audio plays). An unsent
        anchor is replaced, but never by one earlier than the segment before it.
        """
        anchor_time, _, _, ring, _ = self._anchors()
        sent = self._sent_rows(rows)
        # never before the segment it follows: a sent anchor, or the one before an
        # unsent anchor it replaces (which may itself be sent), so the ring stays in order
        floor = np.where(sent, anchor_time[rows], ring[rows, 0, 0])
        times = np.maximum(time, floor)
        phase = self._phases(rows, times)
        later = rows[(times > anchor_time[rows]) | sent]
        if len(later):
            self._room(later)
        anchor_time, anchor_phase, anchor_rate, ring, _ = self._anchors()
        if len(later):
            ring[later, 1:] = ring[later, :-1]
            ring[later, 0, 0] = anchor_time[later]
            ring[later, 0, 1] = anchor_phase[later]
            ring[later, 0, 2] = anchor_rate[later]
        anchor_time[rows] = times
        anchor_phase[rows] = phase
        anchor_rate[rows] = rate[rows]

    def _anchor(self, time: float | None, *, moved: bool) -> np.ndarray:
        """``anchor``, with the changed rates left waiting when ``moved`` is False."""
        anchor_time, anchor_phase, anchor_rate, ring, anchored = self._anchors()
        rate = _field_values(self.pop, self.rate, "rate")
        fresh, changed = _pending(rate, anchor_rate, anchored)
        if not moved:
            changed = changed[:0]
        _check_rates(rate[np.concatenate([fresh, changed])])
        out = [fresh, changed]
        now = self._frame_now()  # not the step's: step times trail the frame by up to a step
        if self._went_back():
            assert self._seen is not None  # a clock goes back only from a reading
            back = now - self._seen
            self._shift(back)
            if self._sent is not None:  # the horizon sent is in the old time base too
                self._sent += back
            out.append(np.arange(len(self.pop)))
            self._resend = True
        self._seen = now
        _watch(self)
        time = self._default() if time is None else float(time)
        if _state.app is not None and _latch["switched"] == _state.frame_num - 1:
            # the frame after a switch: its first steps come before what that one drew
            drawn = _latch["switched_at"]
            time = max(time, drawn if self._clock == "kiln" else self._on_heard(drawn))
        if self._clock == "sound" and self._sent is not None:
            time = max(time, self._sent)  # the audio has played up to there already
        if len(changed):
            self._segment(changed, time, rate)
        if len(fresh):
            anchor_time, anchor_phase, anchor_rate, ring, anchored = self._anchors()
            start = self._start(self.pop.id[fresh])
            anchor_time[fresh] = time
            anchor_phase[fresh] = start
            anchor_rate[fresh] = rate[fresh]
            ring[fresh] = np.stack([anchor_time[fresh], start, rate[fresh]], axis=1)[:, None, :]
            anchored[fresh] = True
        both = np.concatenate([fresh, changed])
        if len(both):
            self._unsent = np.union1d(self._unsent, self.pop.id[both])
        return np.unique(np.concatenate(out)).astype(np.int64)

    def _take(self, horizon: float) -> np.ndarray:
        """For ``Voices``: the agents whose anchors the audio has not had, as of ``horizon``.

        An anchor made since the last call, earlier than ``horizon``, moves up to it (the
        audio can't play it earlier; the drawing has not reached it yet), keeping the
        phase continuous. From then on no anchor goes before ``horizon``.
        """
        if self._resend:
            rows = np.arange(len(self.pop))
        else:
            rows = np.flatnonzero(np.isin(self.pop.id, self._unsent))
            anchor_time = getattr(self.pop, self._field("time"))
            for row in rows[anchor_time[rows] < horizon]:
                self._move_up(int(row), horizon)
        # Every agent's anchor counts as given to the audio from here on, though a Voices
        # sends only its slots' agents: an agent that takes a slot later is sent whole
        # then, so for it this is only a little stricter (its anchors are kept, not
        # replaced, and its ring may grow a segment).
        self._unsent = np.zeros(0, np.int64)
        self._resend = False
        self._sent = horizon if self._sent is None else max(self._sent, horizon)
        anchor_time, anchor_phase, anchor_rate, _, _ = self._anchors()
        self._played_ids = self.pop.id.copy()
        self._played = np.stack([anchor_time, anchor_phase, anchor_rate], axis=1)
        return rows

    def _move_up(self, row: int, horizon: float) -> None:
        """Moves agent ``row``'s anchor, made since the last ``_take``, up to ``horizon``.

        The audio has played, up to the horizon, the segment it was last given (or, for
        an agent it never had, the one before the anchor), so the moved anchor continues
        from that one; any segment made since then, before the horizon, is dropped (the
        drawing has not reached it).
        """
        anchor_time, anchor_phase, _, ring, _ = self._anchors()
        i = int(np.searchsorted(self._played_ids, self.pop.id[row]))
        if i < len(self._played_ids) and self._played_ids[i] == self.pop.id[row]:
            base = self._played[i].copy()
            newer = int(np.count_nonzero(ring[row, :, 0] > base[0]))  # newest first
            if newer:  # out of the ring, the oldest entry copied into the space
                ring[row, : len(ring[row]) - newer] = ring[row, newer:].copy()
                ring[row, len(ring[row]) - newer :] = ring[row, -1]
            if ring[row, 0, 0] != base[0] or ring[row, 0, 2] != base[2]:
                ring[row, 1:] = ring[row, :-1].copy()
                ring[row, 0] = base
        else:
            base = ring[row, 0].copy()
        anchor_phase[row] = (base[1] + base[2] * (horizon - base[0])) % 1.0
        anchor_time[row] = horizon

    def _segment_at(self, row: int, time: float) -> tuple[float, float, float]:
        """The ``(time, phase, rate)`` anchor of the segment agent ``row`` is in at ``time``."""
        anchor_time, anchor_phase, anchor_rate, ring, _ = self._anchors()
        if anchor_time[row] <= time:
            return float(anchor_time[row]), float(anchor_phase[row]), float(anchor_rate[row])
        began = np.flatnonzero(ring[row, :, 0] <= time)
        seg = ring[row, began[0] if len(began) else -1]
        return float(seg[0]), float(seg[1]), float(seg[2])

    # --- the public surface

    def anchor(self, time: float | None = None) -> np.ndarray:
        """Starts a segment at ``time`` for every agent whose rate changed or that is new.

        A changed agent's new segment starts from the phase its old one had reached at
        ``time``, so the phase never jumps; a new agent starts at its starting phase. In
        a running sketch Kiln calls it after every fixed step, at the step's time, and
        once per frame, after ``App.update`` and before ``App.draw``, at the frame's
        time. Call it yourself to place a change exactly (``time=``), or after changing a
        rate where no sketch runs.

        When the rhythm's clock has gone back since the last anchoring (a new run,
        ``kiln.clock.reset()``), it first moves every anchor with it, keeping every
        phase. On the heard clock (while sound is in use) the default time is the render
        horizon, and a time before the last one the audio was given is moved up to it.

        Args:
            time: When the changes take effect, in seconds on the rhythm's clock; None,
                the default, is now (inside a fixed step, the step's time), or on the
                heard clock the render horizon.

        Returns:
            The ``(k,)`` int64 indices of the agents whose anchor changed, in order:
            every agent when the clock went back.

        Raises:
            ValueError: If a changed rate is negative or not finite. Nothing changes.
        """
        self._sync()
        return self._anchor(time, moved=True)

    def phase(self, time: float | None = None) -> np.ndarray:
        """Returns every agent's phase, in cycles from 0 to below 1.

        A reading changes nothing, except in a running sketch, where a change still
        waiting (a rate written, agents spawned) is anchored first, at the time the frame
        loop would have used. On the heard clock a waiting rate change is left for the
        frame loop (or ``Voices.update``): it takes effect at the horizon, after any
        reading at the heard time. There, readings in ``App.update`` and in ``App.draw``
        of one frame differ: update reads the frame's start mapped through the last
        frame's clocks, draw the heard time read after ``App.update``.

        Args:
            time: The time to read at, in seconds on the rhythm's clock; None, the
                default, is now: the frame's time in a running sketch (the step's time
                inside a fixed step), else ``kiln.clock.time``; on the heard clock, the
                same times mapped onto it.

        Returns:
            An ``(n,)`` float64 array.

        Raises:
            RuntimeError: Outside a running sketch, if a rate changed, or agents were
                spawned, since the rhythm was last anchored, or its clock went back.
            ValueError: If such a changed rate is negative or not finite.
        """
        _, _, anchor_rate, _, anchored = self._anchors()
        rate = _field_values(self.pop, self.rate, "rate")
        fresh, moved = _pending(rate, anchor_rate, anchored)
        went_back = self._went_back()
        if _state.app is not None:
            if self._clock == "kiln" and (len(fresh) or len(moved) or went_back):
                self.anchor()  # what the frame loop would do, at the same time
            elif self._clock == "sound":
                _check_rates(rate[moved])
                if len(fresh) or went_back:
                    self._anchor(None, moved=False)
        elif len(fresh) or len(moved):
            _check_rates(rate[np.concatenate([fresh, moved])])
            raise RuntimeError(
                f"rhythm {self.name!r}: {len(moved)} rate(s) changed and {len(fresh)} agent(s)"
                " were born since it was last anchored; call rhythm.anchor() after changing"
                " them (a running sketch does it for you)"
            )
        elif went_back:
            raise RuntimeError(
                f"rhythm {self.name!r}: its clock went back since it was last anchored"
                " (kiln.clock.reset(), a new run); call rhythm.anchor() to carry the phases"
                " over"
            )
        _watch(self)
        time = self._now() if time is None else float(time)
        return self._phases(np.arange(len(self.pop)), time)

    def value(self, time: float | None = None) -> np.ndarray:
        """Returns ``depth * wave(phase)`` for every agent, from ``-depth`` to ``depth``.

        Like ``phase()``, it anchors a change still waiting first in a running sketch.

        Args:
            time: As for ``phase()``.

        Returns:
            An ``(n,)`` float64 array.

        Raises:
            RuntimeError: As for ``phase()``.
            ValueError: As for ``phase()``, or if ``depth`` is not a finite number or a
                numeric field.
        """
        phase = self.phase(time)
        return _field_values(self.pop, self.depth, "depth") * _wave(self.wave, phase)


def heard(times: Sequence[ArrayLike], t: float, n: int, hold: float) -> np.ndarray:
    """Gives each agent a level, 0 to 1, that a recent event in its train lights and time dims.

    ``times`` holds ``k`` trains of event times, in seconds, each sorted. Agent ``i``
    listens to train ``i % k``: its level is 1 at the train's latest event at or before
    ``t``, and falls from there as ``exp(-(t - last) / hold)``, so after ``hold`` seconds
    1/e (37 %) is left. Before the train's first event, and for an empty train, it is 0.
    Like a ``Rhythm``, it is a rule of time, not a counter stepped each frame: the same
    ``t`` gives the same levels at any frame rate.

    It is ``kiln.react.Pulse`` in its per-agent form, for recorded or generated event
    trains: a ``Pulse`` follows one live track a frame at a time and keeps its level in
    itself, and ``heard`` reads any ``t`` of ``k`` trains for ``n`` agents at once. Unlike
    a ``Pulse``, every event lights to 1 (there is no brightness), and the tail is never
    cut to 0. A spike train quickens agents::

        level = agents.heard([kicks, snares], kiln.clock.time, len(pop), hold=0.3)
        pop.vel[:] = heading * (speed * (1 + gain * level))[:, None]
        pop.step(dt, max_speed=math.inf)

    Args:
        times: ``k`` trains, ``k`` 1 or more; each a sequence or 1-D array of finite event
            times in seconds, in order (equal times are allowed), and possibly empty.
        t: The time to read, in seconds, finite.
        n: The number of agents, 0 or more.
        hold: Seconds the level takes to fall to 1/e, above 0 and finite.

    Returns:
        An ``(n,)`` float64 array, from 0 to 1.

    Raises:
        ValueError: If ``times`` has no train, a train is not 1-D, not finite or not in
            order, ``t`` is not finite, ``n`` is not a whole number of 0 or more, or
            ``hold`` is not a finite number above 0.

    See also: ``Rhythm``, ``kiln.react.Pulse``.
    """
    trains = [np.asarray(train, np.float64) for train in times]
    if not trains:
        raise ValueError("times must hold at least one train of event times")
    for j, train in enumerate(trains):
        if train.ndim != 1 or not np.isfinite(train).all():
            raise ValueError(f"train {j} of times must be a 1-D array of finite times")
        if (np.diff(train) < 0).any():
            raise ValueError(f"train {j} of times must be sorted, earliest first")
    if not math.isfinite(t):
        raise ValueError(f"t must be finite, got {t!r}")
    if isinstance(n, bool) or n < 0:
        raise ValueError(f"n must be a whole number of 0 or more, got {n!r}")
    if not (math.isfinite(hold) and hold > 0):
        raise ValueError(f"hold must be finite and above 0, got {hold!r}")
    levels = np.zeros(len(trains))
    for j, train in enumerate(trains):
        before = np.searchsorted(train, t, side="right")  # events at or before t
        if before:
            levels[j] = math.exp(-(t - train[before - 1]) / hold)
    return levels[np.arange(n) % len(trains)]
