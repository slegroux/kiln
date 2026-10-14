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

Reading is pure: ``phase()`` and ``value()`` change nothing. Changes go through
``update()``, which starts a new segment for every agent whose rate changed, all at one
time, from the phase the old segment had reached. So the phase never jumps, and when a
change takes effect does not depend on when or how often the rhythm is read. Kiln calls
``update()`` on every rhythm after each fixed step (``kiln.clock.fixed_steps``), at the
step's time, and once per frame, after ``App.update`` and before ``App.draw``, for what
was written outside a step. In a loop of your own (a test, a script), call it after
changing a rate.

The clock is ``kiln.master.time`` (the sound as heard) while sound is in use, so a
drawing follows what is heard, and ``kiln.clock.time`` otherwise, which a pinned clock
makes deterministic. Inside a fixed step, "now" is the step's time
(``kiln.clock.step_time``), so a step reads and writes the rhythm at the same time at
any frame rate. Sound is in use while the audio device is running, or while sound is
rendered offline (the sample clock has moved since the rhythm began watching it). When
``update()`` finds that the clock has changed, it moves the anchors onto the new one,
so every phase carries over.
"""

from __future__ import annotations

import math
import sys
import weakref

import numpy as np

from kiln import _state, utils
from kiln._modes import Mode
from kiln.agents.population import Population

_ANCHORS = ("time", "phase", "rate", "rate_before", "anchored")

# An agent's starting phase hashes its id with the rhythm's seed (splitmix64's mixer).
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)


class Wave(Mode):
    """The shape of a rhythm's cycle, from -1 to 1.

    SINE, TRIANGLE and SAW are 0 at phase 0 and rising; SQUARE starts high, at 1.

    Attributes:
        SINE: A sine, from -1 to 1.
        TRIANGLE: A triangle, from -1 to 1, rising and falling at the same speed.
        SAW: A sawtooth, rising from -1 to 1 and then jumping back.
        SQUARE: 1 for the first half of the cycle and -1 for the second.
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


def _check_rates(rate: np.ndarray) -> None:
    if len(rate) and not (np.isfinite(rate).all() and (rate >= 0).all()):
        raise ValueError("rate must be finite and 0 or more")


# every live rhythm, updated by the frame hook
_rhythms = weakref.WeakSet()


def _update_each() -> None:
    """Step hook: every rhythm's ``update()``, at the step's time.

    A rhythm whose rate is invalid is left as it is, so that its next reading raises, in
    the sketch's own code.
    """
    for rhythm in tuple(_rhythms):
        try:
            rhythm.update()
        except ValueError:
            pass


def _update_all() -> None:
    """Frame hook: every rhythm's ``update()``, once per frame, before ``App.draw``.

    It keeps itself last, after the sound's frame clock, so it reads the same heard time
    as the drawing does.
    """
    _update_each()
    hooks = _state.frame_hooks
    if hooks and hooks[-1] is not _update_all and _update_all in hooks:
        hooks.remove(_update_all)
        hooks.append(_update_all)


def _watch(rhythm: Rhythm) -> None:
    """Has Kiln update ``rhythm`` after every fixed step and once per frame."""
    _rhythms.add(rhythm)
    if _update_all not in _state.frame_hooks:
        _state.frame_hooks.append(_update_all)
    if _update_each not in _state.step_hooks:
        _state.step_hooks.append(_update_each)


class Rhythm:
    """A rhythm per agent: a phase that advances at each agent's rate, read through a wave.

    The rate is in cycles per second, and may be a number or the name of a field of the
    population (one rate per agent, changed freely: the phase stays continuous). The
    depth scales the wave the same way. ``value()`` is ``depth * wave(phase)``, in
    ``[-depth, depth]``; ``phase()`` is the phase itself.

    A rate change takes effect at the next ``update()``, which Kiln calls after every
    fixed step and once per frame: a rate written in a step of
    ``kiln.clock.fixed_steps`` takes effect at that step's time, the same at any frame
    rate, and one written elsewhere in ``App.update`` at the frame's time.
    ``update(time=t)`` places a change exactly.
    Reading a rhythm whose rate changed, or whose population gained agents, since its
    last update raises ``RuntimeError``, so a change is never lost, nor timed by when it
    happens to be read.

    The rhythm adds five fields to the population, named after ``name``: ``<name>_time``,
    ``<name>_phase`` and ``<name>_rate``, the anchor of the agent's current segment;
    ``<name>_rate_before``, the rate before the anchor's time, so that a reading earlier
    than a change still sees the old segment; and ``<name>_anchored``, whether the agent
    has an anchor yet. The agents present when the rhythm is made are anchored at time 0
    of its clock; an agent spawned later is anchored by the first update that sees it.
    Each starts at phase 0, or, when ``rng`` is given, at a phase drawn from its id and a
    seed taken from ``rng`` once, here. So a crowd does not breathe in unison, and the
    phases depend neither on when the rhythm is read nor on what else draws from ``rng``.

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
        rates = self._read(rate, "rate")  # fail now, not at the first reading
        _check_rates(rates)
        self._read(depth, "depth")
        fields = [self._field(part) for part in _ANCHORS]
        taken = [f for f in fields if pop.has_field(f) or hasattr(pop, f)]
        if taken:
            raise ValueError(f"the population already has {taken}: give this rhythm its own name")
        self._seed = None if rng is None else np.uint64(rng.integers(0, 2**63))
        self._rendered = None  # the sample clock when this rhythm began watching it
        self._clock = "kiln" if self._sound_time() is None else "sound"
        n = len(pop)
        pop.add_field(fields[0], np.zeros(n))
        pop.add_field(fields[1], self._start(pop.id))
        pop.add_field(fields[2], rates.copy())
        pop.add_field(fields[3], rates.copy())
        pop.add_field(fields[4], np.ones(n, bool))
        _watch(self)

    def __repr__(self) -> str:
        return f"<Rhythm {self.name!r} {self.wave.value} rate={self.rate!r} depth={self.depth!r}>"

    def _field(self, part: str) -> str:
        return f"{self.name}_{part}"

    def _anchors(self) -> tuple[np.ndarray, ...]:
        return tuple(getattr(self.pop, self._field(part)) for part in _ANCHORS)

    def _read(self, source: str | float, what: str) -> np.ndarray:
        """``source`` as an (n,) float array: a field's values, or one number for all."""
        n = len(self.pop)
        if isinstance(source, str):
            if not self.pop.has_field(source):
                raise ValueError(f"{what}={source!r} is not a field of the population")
            values = getattr(self.pop, source)
            if values.shape != (n,) or values.dtype.kind not in "fiu":
                raise ValueError(f"{what} field {source!r} must be a numeric (n,) array")
            return values.astype(np.float64, copy=False)
        value = float(source)
        if not math.isfinite(value):
            raise ValueError(f"{what} must be a finite number, got {source!r}")
        return np.full(n, value)

    def _start(self, ids: np.ndarray) -> np.ndarray:
        """The starting phases of the agents with ``ids``: 0, or a hash of id and seed."""
        if self._seed is None:
            return np.zeros(len(ids))
        z = self._seed + ids.astype(np.uint64) * _GOLDEN
        z = (z ^ (z >> np.uint64(30))) * _MIX1
        z = (z ^ (z >> np.uint64(27))) * _MIX2
        z ^= z >> np.uint64(31)
        return (z >> np.uint64(11)).astype(np.float64) / 2.0**53

    def _sound_time(self) -> float | None:
        """``kiln.master.time`` while sound is in use, else None.

        In use: the audio device is running, or, with it stopped, the sample clock has
        moved since this rhythm began watching it (sound rendered offline).
        """
        if "kiln.sound._shared" not in sys.modules:  # nothing touched the sound: it is silent
            return None
        from kiln.sound import effects  # NumPy only, like _shared

        if effects._live():
            self._rendered = None  # once the device stops, watch the sample clock afresh
            return effects.master.time
        samples = float(effects._shared.block[effects._shared.H_FRAMES])
        if self._rendered is None:
            self._rendered = samples
            return None
        return effects.master.time if samples != self._rendered else None

    def _now(self) -> float:
        """The time now on the clock the anchors are on: inside a fixed step, the step's."""
        step = _state.step_time
        if self._clock == "sound":
            from kiln.sound.effects import master

            return master.time if step is None else master.time + step - utils.clock.time
        return utils.clock.time if step is None else step

    def _pending(
        self, rate: np.ndarray, anchor_rate: np.ndarray, anchored: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The agents with no anchor yet, and those whose rate changed since theirs."""
        fresh = np.flatnonzero(~anchored)
        moved = np.flatnonzero(anchored & (rate != anchor_rate))  # NaN is always "moved"
        return fresh, moved

    def update(self, time: float | None = None) -> np.ndarray:
        """Starts a segment at ``time`` for every agent whose rate changed or that is new.

        A changed agent's new segment starts from the phase its old one had reached at
        ``time``, so the phase never jumps; a new agent starts at its starting phase. Kiln
        calls it after every fixed step, at the step's time, and once per frame, after
        ``App.update`` and before ``App.draw``. Call it yourself to place a change
        exactly (``time=``), or after changing a rate where no frame loop runs.

        It also follows the sound: when sound starts or stops being in use, it moves the
        anchors onto the new clock, keeping every phase.

        Args:
            time: When the changes take effect, in seconds on the rhythm's clock; None,
                the default, is now (inside a fixed step, the step's time).

        Returns:
            The ``(k,)`` int64 indices of the agents whose anchor changed, in order:
            every agent when the clock changed.

        Raises:
            ValueError: If a changed rate is negative or not finite. Nothing changes.
        """
        anchor_time, anchor_phase, anchor_rate, before, anchored = self._anchors()
        rate = self._read(self.rate, "rate")
        fresh, moved = self._pending(rate, anchor_rate, anchored)
        _check_rates(rate[np.concatenate([fresh, moved])])
        changed = [fresh, moved]
        sound = self._sound_time()
        clock = "kiln" if sound is None else "sound"
        if clock != self._clock:  # the same moment on both clocks: the phases carry over
            anchor_time += (utils.clock.time if sound is None else sound) - self._now()
            self._clock = clock
            changed.append(np.arange(len(self.pop)))
        _watch(self)
        time = self._now() if time is None else float(time)
        if len(moved):  # the old segment, up to now: the new one starts where it got to
            dt = time - anchor_time[moved]
            old = np.where(dt >= 0.0, anchor_rate[moved], before[moved])
            anchor_phase[moved] = (anchor_phase[moved] + old * dt) % 1.0
            before[moved] = old
        if len(fresh):
            anchor_phase[fresh] = self._start(self.pop.id[fresh])
            before[fresh] = rate[fresh]
            anchored[fresh] = True
        both = np.concatenate([fresh, moved])
        anchor_time[both] = time
        anchor_rate[both] = rate[both]
        return np.unique(np.concatenate(changed)).astype(np.int64)

    def phase(self, time: float | None = None) -> np.ndarray:
        """Returns every agent's phase, in cycles from 0 to below 1. Changes nothing.

        Args:
            time: The time to read at, in seconds on the rhythm's clock; None, the
                default, is now: ``kiln.master.time`` while sound is in use, else
                ``kiln.clock.time`` (inside a fixed step, the step's time).

        Returns:
            An ``(n,)`` float64 array.

        Raises:
            RuntimeError: If a rate changed, or agents were spawned, since the last
                ``update()``.
            ValueError: If such a changed rate is negative or not finite.
        """
        anchor_time, anchor_phase, anchor_rate, before, anchored = self._anchors()
        rate = self._read(self.rate, "rate")
        fresh, moved = self._pending(rate, anchor_rate, anchored)
        if len(fresh) or len(moved):
            _check_rates(rate[np.concatenate([fresh, moved])])
            raise RuntimeError(
                f"rhythm {self.name!r}: {len(moved)} rate(s) changed and {len(fresh)} agent(s)"
                " were born since its last update(); call rhythm.update() after changing"
                " them (Kiln calls it after every fixed step, and once per frame before draw)"
            )
        _watch(self)
        dt = (self._now() if time is None else float(time)) - anchor_time
        return (anchor_phase + np.where(dt >= 0.0, anchor_rate, before) * dt) % 1.0

    def value(self, time: float | None = None) -> np.ndarray:
        """Returns ``depth * wave(phase)`` for every agent, from ``-depth`` to ``depth``.

        Args:
            time: The time to read at, in seconds on the rhythm's clock; None, the
                default, is now: ``kiln.master.time`` while sound is in use, else
                ``kiln.clock.time`` (inside a fixed step, the step's time).

        Returns:
            An ``(n,)`` float64 array.

        Raises:
            RuntimeError: If a rate changed, or agents were spawned, since the last
                ``update()``.
            ValueError: If such a changed rate is negative or not finite, or ``depth``
                is not.
        """
        phase = self.phase(time)
        return self._read(self.depth, "depth") * _wave(self.wave, phase)
