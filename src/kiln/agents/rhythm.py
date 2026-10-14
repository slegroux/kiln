"""Rhythm: a periodic quantity per agent (breathing, a wingbeat, a pulse) as a rule of time.

A ``Rhythm`` gives every agent a phase that advances at the agent's own rate, and a wave
that turns the phase into a number to draw by::

    pop = agents.Population(500, breath_rate=rng.uniform(0.2, 0.6, 500))
    breath = agents.Rhythm(pop, rate="breath_rate", depth=0.3, rng=rng)
    kiln.circles(pop.pos, 6 * (1 + breath.value()))

The phase is a function of time, not a counter stepped each frame, so it does not depend
on the frame rate, and two things that read the same rule at the same time agree. It is
piecewise linear in time: ``phase = anchor_phase + anchor_rate * (time - anchor_time)``
(in cycles). Each agent keeps its anchor, the three numbers, as population fields, so
they follow the agents through ``spawn`` and ``kill``. When an agent's rate changes, the
next reading starts a new segment at that moment, from the phase the old segment had
reached, so the phase never jumps.

The time it reads is ``kiln.master.time`` (the sound as heard) when the sound engine is
already loaded, so a drawing follows what is heard, and ``kiln.clock.time`` otherwise,
which a pinned clock makes deterministic.
"""

from __future__ import annotations

import math
import sys

import numpy as np

from kiln import utils
from kiln._modes import Mode
from kiln.agents.population import Population

_ANCHORS = ("time", "phase", "rate", "set")


class Wave(Mode):
    """The shape of a rhythm's cycle. Every wave starts at 0 and rises at phase 0.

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


def _now() -> float:
    """The time a rhythm is read at: the heard clock if sound is loaded, else Kiln's."""
    if "kiln.sound._engine" in sys.modules:
        from kiln.sound.effects import master

        return master.time
    return utils.clock.time


class Rhythm:
    """A rhythm per agent: a phase that advances at each agent's rate, read through a wave.

    The rate is in cycles per second, and may be a number or the name of a field of the
    population (one rate per agent, changed freely: the phase stays continuous). The
    depth scales the wave the same way. ``value()`` is ``depth * wave(phase)``, in
    ``[-depth, depth]``; ``phase()`` is the phase itself.

    The rhythm adds four fields to the population, named after ``name``: ``<name>_time``,
    ``<name>_phase`` and ``<name>_rate`` (the anchor of the agent's current segment) and
    ``<name>_set`` (whether the agent has an anchor yet). Agents with no anchor, those
    present when the rhythm was made and those spawned later, start at their first
    reading: at phase 0, or at a random phase when ``rng`` is given, so a crowd does not
    breathe in unison.

    Args:
        pop: The population whose agents carry the rhythm.
        rate: Cycles per second, 0 or more: one number, or the name of a numeric field of
            ``pop`` holding one per agent. 0 holds the phase still.
        depth: The wave's amplitude: one number, or the name of a numeric field. 0 gives
            a constant 0.
        wave: The shape of the cycle, a ``Wave``.
        name: The prefix of the rhythm's fields. Give each rhythm of a population its own.
        rng: A ``numpy.random.Generator`` for the agents' starting phases; None starts
            them all at phase 0.

    Attributes:
        pop: The population.
        rate: The rate, as given.
        depth: The depth, as given.
        wave: The ``Wave``.
        name: The fields' prefix.

    Raises:
        ValueError: If ``rate`` or ``depth`` names something that is not a numeric
            ``(n,)`` field of the population or is not a finite number, ``rate`` is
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
        self._rng = rng
        self._read(rate, "rate")  # fail now, not at the first reading
        self._read(depth, "depth")
        fields = [self._field(part) for part in _ANCHORS]
        taken = [f for f in fields if pop.has_field(f) or hasattr(pop, f)]
        if taken:
            raise ValueError(f"the population already has {taken}: give this rhythm its own name")
        n = len(pop)
        pop.add_field(fields[0], np.zeros(n))
        pop.add_field(fields[1], np.zeros(n))
        pop.add_field(fields[2], np.zeros(n))
        pop.add_field(fields[3], np.zeros(n, bool))

    def __repr__(self) -> str:
        return f"<Rhythm {self.name!r} {self.wave.value} rate={self.rate!r} depth={self.depth!r}>"

    def _field(self, part: str) -> str:
        return f"{self.name}_{part}"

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

    def _sync(self, time: float) -> None:
        """Starts a segment at ``time`` for every agent with no anchor or a changed rate."""
        pop = self.pop
        rate = self._read(self.rate, "rate")
        t0, phase, anchor_rate, anchored = (
            getattr(pop, self._field(part)) for part in ("time", "phase", "rate", "set")
        )
        fresh = np.flatnonzero(~anchored)
        moved = np.flatnonzero(anchored & (rate != anchor_rate))  # NaN is always "moved"
        for idx in (fresh, moved):
            if len(idx) and not (np.isfinite(rate[idx]).all() and (rate[idx] >= 0).all()):
                raise ValueError("rate must be finite and 0 or more")
        if len(fresh):
            phase[fresh] = self._rng.random(len(fresh)) if self._rng is not None else 0.0
            anchored[fresh] = True
        if len(moved):  # the old segment, up to now: the new one starts where it got to
            phase[moved] = (phase[moved] + anchor_rate[moved] * (time - t0[moved])) % 1.0
        both = np.concatenate([fresh, moved])
        t0[both] = time
        anchor_rate[both] = rate[both]

    def phase(self, time: float | None = None) -> np.ndarray:
        """Returns every agent's phase, in cycles from 0 to below 1.

        Args:
            time: The time to read at, in seconds; None, the default, reads
                ``kiln.master.time`` if the sound engine is loaded and ``kiln.clock.time``
                otherwise.

        Returns:
            An ``(n,)`` float64 array.

        Raises:
            ValueError: If a rate is negative or not finite.
        """
        time = _now() if time is None else float(time)
        self._sync(time)
        pop = self.pop
        t0, phase, rate = (getattr(pop, self._field(part)) for part in ("time", "phase", "rate"))
        return (phase + rate * (time - t0)) % 1.0

    def value(self, time: float | None = None) -> np.ndarray:
        """Returns ``depth * wave(phase)`` for every agent, from ``-depth`` to ``depth``.

        Args:
            time: The time to read at, in seconds; None, the default, reads
                ``kiln.master.time`` if the sound engine is loaded and ``kiln.clock.time``
                otherwise.

        Returns:
            An ``(n,)`` float64 array.

        Raises:
            ValueError: If a rate is negative or not finite, or ``depth`` is not.
        """
        phase = self.phase(time)
        return self._read(self.depth, "depth") * _wave(self.wave, phase)
