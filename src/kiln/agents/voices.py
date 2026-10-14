"""Voices: the agents a sketch hears, each one a voice that plays its body's rules.

A ``Voices`` gives the most salient agents of a population a voice each: a single-voice
slot instrument (a ``kiln.Synth`` by default) that holds a note while its agent is in the
foreground. ``bind`` says what of the body the voice plays: a ``Rhythm`` that moves its
loudness and its cutoff, and fields for its pitch and its pan::

    def voice():  # a Synth's controls are attributes, set on the new instrument
        synth = kiln.Synth()
        synth.cutoff = 900.0
        return synth

    breath = agents.Rhythm(pop, rate="breath_rate", depth=0.3, rng=rng)
    voices = agents.Voices(pop, voice=voice, foreground=1)
    voices.bind(amp=breath, cutoff=(breath, 400.0, 2400.0), pitch="pitch", pan="pan")
    ...
    voices.update(salience=-np.linalg.norm(pop.pos - listener, axis=1))  # once per frame
    kiln.circles(pop.pos, 6 * (1 + breath.value()))                       # in draw

The rhythm is shared, not streamed: the audio thread evaluates the same rule per sample
(``A_RHYTHM_*`` in ``kiln.sound._shared``), from anchors that ``update`` sends as timed
controls on the sample where they take effect, the render horizon. So the shape you see
breathing and the sound you hear breathe in phase, at any frame rate, and a change of
rate carries the phase on without a jump.

``kiln.sound`` is imported when a ``Voices`` is made, not before: ``kiln.agents`` stays
importable without the sound extra.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from kiln.agents.population import Population
from kiln.agents.rhythm import Rhythm, Wave

_WAVES = tuple(Wave)  # the kernel's numbering of A_RHYTHM_WAVE


class Voices:
    """Gives the population's most salient agents a voice each, playing their rules.

    Each of the ``foreground`` slots is an instrument of its own, made by ``voice()``
    and set to one voice (``polyphony=1``), so every sounding agent has its own
    controls and its own pan. ``update(salience=...)``, once per frame, gives the slots
    to the agents of highest salience (an agent keeps its slot while it stays among
    them); a slot that changes hands releases its note and starts the new agent's. An
    agent that dies leaves its slot.

    What the voices play comes from ``bind``: a ``Rhythm`` that moves the loudness
    (``amp``) and the cutoff (``cutoff``), on the audio thread, per sample, in phase with
    what is drawn by ``rhythm.value()`` (the drawing ahead by
    ``kiln.master.display_latency``, the time a frame takes to be seen); the pitch; and
    the pan. The rhythm follows the
    heard clock while sound is in use (the device plays, or
    ``kiln.sound.offline.rendering``); until it does, the voices play with the rhythm
    off.

    Args:
        pop: The population whose agents get the voices.
        voice: Makes one slot's instrument, called ``foreground`` times, here: a class
            or a function returning a ``kiln.Synth`` or a ``kiln.Pluck`` (the voices that
            play a rhythm). None makes a default ``kiln.Synth``.
        foreground: How many agents sound at once, 0 or more (0: none).

    Attributes:
        pop: The population.
        foreground: How many slots there are.
        instruments: The slots' instruments, a tuple.
        ids: The ``(foreground,)`` int64 ids of the agents the slots play, -1 for a
            free slot (read-only; a copy).

    Raises:
        ValueError: If ``foreground`` is negative, or ``voice`` makes an instrument that
            can't play a rhythm.
        ImportError: The "sound" extra is not installed.
    """

    def __init__(
        self,
        pop: Population,
        voice: Callable[[], Any] | None = None,
        *,
        foreground: int = 8,
    ):
        import kiln
        from kiln.sound._shared import KIND_ANALOG

        foreground = int(foreground)
        if foreground < 0:
            raise ValueError(f"foreground must be 0 or more, got {foreground}")
        self.pop = pop
        self.foreground = foreground
        make = kiln.Synth if voice is None else voice
        instruments = []
        for _ in range(foreground):
            instrument = make()
            if getattr(instrument, "_KIND", None) != KIND_ANALOG:
                raise ValueError(
                    "voice must make a kiln.Synth or a kiln.Pluck (the instruments that play"
                    f" a rhythm), got {instrument!r}"
                )
            instrument.polyphony = 1
            instruments.append(instrument)
        self.instruments = tuple(instruments)
        self._ids = np.full(foreground, -1, np.int64)
        self._amp: Rhythm | None = None
        self._cutoff: tuple[Rhythm, float, float] | None = None
        self._pitch: str | float = 220.0
        self._pan: str | float = 0.0
        # what each slot was last sent: (pitch, pan, depth_amp, depth_cutoff, wave, base)
        self._last: list[tuple | None] = [None] * foreground
        self._ruled = np.zeros(foreground, bool)  # the slot plays its agent's rhythm
        # what each slot has queued ahead of the horizon: {sample: (time, phase, rate)}
        self._ahead: list[dict[float, tuple]] = [{} for _ in range(foreground)]

    def __repr__(self) -> str:
        return f"<Voices foreground={self.foreground} sounding={int((self._ids >= 0).sum())}>"

    @property
    def ids(self) -> np.ndarray:
        """The ids of the agents the slots play, -1 for a free slot."""
        return self._ids.copy()

    def bind(
        self,
        *,
        amp: Rhythm | None = None,
        cutoff: tuple[Rhythm, float, float] | None = None,
        pitch: str | float = 220.0,
        pan: str | float = 0.0,
    ) -> None:
        """Says what each voice plays of its agent; the next ``update`` sends it.

        Args:
            amp: A ``Rhythm`` whose value moves the loudness: the voice's gain is
                ``1 + value`` (so a depth of 0.3 swings it from 0.7 to 1.3, as
                ``size * (1 + value)`` swings a drawing). None leaves it steady.
            cutoff: ``(rhythm, low, high)``: the cutoff sweeps from ``low`` Hz at the
                bottom of the rhythm's wave to ``high`` Hz at its top, evenly in octaves,
                whatever the rhythm's depth. None leaves the instrument's cutoff alone.
            pitch: The note, in Hz: a number, or the name of a field of the population
                with one per agent. A change of pitch glides the held note there.
            pan: The stereo position, -1 (left) to 1 (right): a number, or the name of a
                field (clamped).

        Raises:
            ValueError: If ``amp`` and ``cutoff`` name two rhythms (a voice plays one
                rule), a rhythm is of another population or already played by another
                live ``Voices`` (a rhythm plays through one at a time; ``bind()`` with
                no rhythm frees it), ``low`` and ``high`` are not
                20 Hz or more with ``low <= high``, or ``pitch`` or ``pan`` names no
                numeric field.
        """
        rhythms = [r for r in (amp, None if cutoff is None else cutoff[0]) if r is not None]
        if len({id(r) for r in rhythms}) > 1:
            raise ValueError("amp and cutoff must be the same Rhythm: a voice plays one rule")
        if any(r.pop is not self.pop for r in rhythms):
            raise ValueError("the rhythm belongs to another population")
        if any(v is not self for r in rhythms for v in r._voices):
            raise ValueError(
                f"rhythm {rhythms[0].name!r} is already played by another Voices: a rhythm"
                " plays through one Voices at a time (bind that one to nothing to free it)"
            )
        if cutoff is not None:
            rhythm, low, high = cutoff
            low, high = float(low), float(high)
            if not (20.0 <= low <= high and math.isfinite(high)):
                raise ValueError(f"cutoff needs 20 <= low <= high (Hz), got {low}, {high}")
            cutoff = (rhythm, low, high)
        for name, source in (("pitch", pitch), ("pan", pan)):
            self._values(source, name)  # fail now
        old = self._rhythm()
        self._amp, self._cutoff = amp, cutoff
        self._pitch, self._pan = pitch, pan
        if old is not None:
            old._voices.discard(self)
        if self._rhythm() is not None:
            self._rhythm()._voices.add(self)
        self._ruled[:] = False  # every slot gets the new binding at the next update
        self._last = [None] * self.foreground

    def _rhythm(self) -> Rhythm | None:
        return self._amp if self._amp is not None else (self._cutoff or (None,))[0]

    def _values(self, source: str | float, what: str) -> np.ndarray:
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

    def _chosen(self, salience: ArrayLike | None) -> np.ndarray:
        """The ids of the ``foreground`` most salient agents (an agent in a slot wins ties)."""
        n = len(self.pop)
        if salience is None:
            score = np.zeros(n)
        else:
            score = np.asarray(salience, dtype=np.float64)
            if score.shape != (n,):
                raise ValueError(f"salience needs shape ({n},), got {score.shape}")
            score = np.where(np.isnan(score), -np.inf, score)
        held = np.isin(self.pop.id, self._ids)
        order = np.lexsort((~held, -score))  # by salience, then holders first, then index
        return self.pop.id[order[: self.foreground]]

    def update(self, salience: ArrayLike | None = None) -> None:
        """Gives the slots to the most salient agents and sends what they play. Once a frame.

        Call it in ``App.update``, after the simulation's steps. It anchors the bound
        rhythm at the render horizon (``Rhythm.anchor(time=horizon)``), or at the
        frame's time when the drawing is past it (a ``display_latency`` above the lag),
        so the rate changes of this frame take effect where the audio can play them
        exactly, and sends each sounding agent's anchors that the audio has not had yet
        as timed controls on their samples. A slot that changes hands gets its note,
        pitch, pan and rhythm on the same sample. With a Voices playing a rhythm, a rate
        written in a fixed step (or anywhere in a frame) takes effect at the next
        update's horizon, within a frame of when it was written, the earliest the audio
        can play it exactly.

        Args:
            salience: One number per agent: the agents of highest salience sound (ties
                go to an agent already sounding, then to the lower index). None ranks
                every agent the same, so the slots keep their agents and fill in order.

        Raises:
            ValueError: If ``salience`` has not one value per agent, or the bound
                rhythm's rate is invalid.
        """
        from kiln.sound import effects
        from kiln.sound._shared import (
            A_CUTOFF,
            A_RHYTHM_DEPTH_AMP,
            A_RHYTHM_DEPTH_CUTOFF,
            A_RHYTHM_WAVE,
            P_CTRL,
            P_PAN,
        )

        chosen = self._chosen(salience)
        _, horizon = effects._heard_horizon()
        rhythm = self._rhythm()
        resend = np.zeros(0, np.int64)
        ruled = False  # the rhythm is on the heard clock, so the audio can play it
        if rhythm is not None:
            rhythm._sync()
            if rhythm._clock == "sound":
                # with a display latency above the lag the drawing is past the horizon
                horizon = max(horizon, rhythm._now())  # never before what was drawn
                rhythm.anchor(time=horizon)
                resend = rhythm._take(horizon)
                ruled = True
        at = effects._sample_at(horizon)
        ids = self.pop.id
        pitch = self._values(self._pitch, "pitch")
        pan = np.clip(self._values(self._pan, "pan"), -1.0, 1.0)
        depth = None if rhythm is None else rhythm._read(rhythm.depth, "depth")
        wave = 0.0 if rhythm is None else float(_WAVES.index(rhythm.wave))
        octaves = base = 0.0
        if self._cutoff is not None:
            _, low, high = self._cutoff
            base = min(math.sqrt(low * high), 20000.0)  # the Synth's range
            octaves = 0.5 * math.log2(high / low) if ruled else 0.0
        for k, instrument in enumerate(self.instruments):
            old = int(self._ids[k])
            new = old if old in chosen else -1
            if new < 0:
                new = next((int(i) for i in chosen if i not in self._ids), -1)
            if new != old:
                if old >= 0:
                    instrument._note_off_at(at, None)
                self._ids[k] = new
                self._last[k] = None
                self._ruled[k] = False
            if new < 0:
                continue
            row = int(np.searchsorted(ids, new))
            amp = float(depth[row]) if ruled and self._amp is not None else 0.0
            now = (float(pitch[row]), float(pan[row]), amp, octaves, wave, base)
            last = self._last[k]
            ahead = {t: seg for t, seg in self._ahead[k].items() if t > at}
            if ruled and (not self._ruled[k] or row in resend):
                ahead = self._send_rule(instrument, rhythm, row, horizon, at, ahead)
            self._ahead[k] = ahead
            self._ruled[k] = ruled
            if last is None or last[1] != now[1]:
                _control(instrument, P_PAN, now[1], at)
            if last is None or last[2:] != now[2:]:
                _control(instrument, P_CTRL + A_RHYTHM_DEPTH_AMP, amp, at)
                _control(instrument, P_CTRL + A_RHYTHM_DEPTH_CUTOFF, octaves, at)
                _control(instrument, P_CTRL + A_RHYTHM_WAVE, wave, at)
                if self._cutoff is not None:
                    _control(instrument, P_CTRL + A_CUTOFF, base, at)
            if last is None or last[0] != now[0]:
                instrument._note_on_at(at, now[0], 1.0)  # legato: a held note glides there
            self._last[k] = now

    @staticmethod
    def _send_rule(
        instrument,
        rhythm: Rhythm,
        row: int,
        horizon: float,
        at: float,
        ahead: dict[float, tuple],
    ) -> dict[float, tuple]:
        """Sends agent ``row``'s rule from ``horizon`` on; returns what is then queued ahead.

        The segment the agent is in at the horizon goes on the horizon's sample, then
        every segment that starts later, oldest first, the current anchor last, each on
        its own sample, as three controls (rate, phase, anchor sample). Two segments on
        one sample (an anchor and a later one at the same time) send only the later, the
        one in force. ``ahead`` is what the slot already has queued past the horizon, the
        last trio on each sample, ``{sample: (time, phase, rate)}``: a sample whose last
        queued trio is already the one in force is not sent again.

        Every sample in ``ahead`` the rule doesn't send on is reconciled too: it gets the
        segment this agent is in there, after the old trio in the queue (events due on
        one sample apply in queue order), unless that is the one queued already. So
        nothing queued before sounds stale: not the last agent's rule, when the slot
        changed hands, nor anchors the rhythm moved (a clock switch), nor a trio queued
        for this agent that a later change of its rate came before.
        """
        from kiln.sound import _shared, effects
        from kiln.sound._shared import A_RHYTHM_PHASE, A_RHYTHM_RATE, A_RHYTHM_SAMPLE, P_CTRL

        anchor_time, anchor_phase, anchor_rate, ring, _ = rhythm._anchors()
        later = [tuple(map(float, seg)) for seg in ring[row, ::-1] if seg[0] > horizon]
        if anchor_time[row] > horizon:
            later.append(
                (float(anchor_time[row]), float(anchor_phase[row]), float(anchor_rate[row]))
            )
        segments = [rhythm._segment_at(row, horizon)]
        for seg in sorted(later, key=lambda seg: seg[0]):  # stable: the newer last on a tie
            if seg != segments[-1]:  # a ring can hold copies of one anchor
                segments.append(seg)
        final = {}  # the trio in force on each sample: the last one sent there
        for seg in segments:
            final[max(effects._sample_at(seg[0]), at)] = seg
        sr = float(_shared.block[_shared.H_SR])
        for when in sorted(set(ahead) - set(final)):  # queued from before: reconciled
            final[when] = rhythm._segment_at(row, when / sr)
        # a sample whose last queued trio is the one in force already needs nothing more
        sends = [(when, seg) for when, seg in final.items() if ahead.get(when) != seg]
        queued = dict(ahead)
        for when, seg in sends:
            time, phase, rate = seg
            sample = effects._sample_at(time)
            _control(instrument, P_CTRL + A_RHYTHM_RATE, rate, when)
            _control(instrument, P_CTRL + A_RHYTHM_PHASE, phase, when)
            _control(instrument, P_CTRL + A_RHYTHM_SAMPLE, sample, when)
            if when > at:
                queued[when] = seg
        return queued


def _control(instrument, index: int, value: float, at: float) -> None:
    """Writes control ``index`` of ``instrument`` on sample ``at``, through the event queue."""
    from kiln.sound._shared import EV_CONTROL

    instrument._push(EV_CONTROL, float(index), float(value), float(at))
