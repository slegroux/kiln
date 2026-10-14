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
    voices = agents.Voices(pop, voice=voice, foreground=8)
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
from kiln.agents.rhythm import Rhythm, Wave, _kiln_frame_time

_WAVES = tuple(Wave)  # the kernel's numbering of A_RHYTHM_WAVE


class Voices:
    """Gives the population's most salient agents a voice each, playing their rules.

    Each of the ``foreground`` slots is an instrument of its own, made by ``voice()``
    and set to one voice (``polyphony=1``), so every sounding agent has its own
    controls and its own pan. ``update(salience=...)``, once per frame, gives the slots
    to the agents of highest salience, with hysteresis of two kinds:

    - ``hold`` (seconds, on by default): an agent keeps a slot it has just taken for at
      least that long, so however the salience jitters, a slot changes hands at most
      about once per ``hold``. It runs on Kiln's clock at each frame's start, so
      the same salience over time gives the same swaps at any frame rate, each within
      a frame of the same time.
    - ``margin`` (in salience's units, off by default): after that, an agent keeps its
      slot until another one is more salient than it by more than ``margin``; the old
      holder must then gain more than ``2 * margin`` on the new one to take it back.
      Set it above the peak-to-peak jitter of your salience, and agents of nearly equal
      salience never trade a slot at all.

    Ties go to the agent holding a slot, then to the lower id. An agent that dies frees
    its slot at once, ``hold`` or not, and a free slot goes to the most salient agent
    without one, a newborn too.

    A slot that changes hands releases its note and starts the new agent's on the same
    sample, so the swap is as smooth as the voice's envelope: the old note's release
    tail plays on with the rule it had (its own copy, in the kernel) while the new note
    attacks. With a Synth's attack of 5 ms (the default) or more a swap is free of
    clicks; a shorter attack clicks at any note's start. A ``kiln.Pluck`` plucks once
    when its slot changes hands and then decays, so it plays its agent's rule only
    while the pluck rings. The release tails sound beside the held notes, within the
    kernel's budget of 24 sounding voices.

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
        hold: Seconds an agent keeps a slot it has taken before another can take it, 0
            or more (0: no hold). Its death frees the slot sooner.
        margin: How much more salient than an agent holding a slot another agent must be
            to take it, in the units of ``salience``, 0 or more (0: none, a tie keeps
            the holder). Set it above the peak-to-peak jitter of your salience (a few
            points, for a distance).

    Attributes:
        pop: The population.
        foreground: How many slots there are.
        hold: The least time an agent keeps a slot, seconds.
        margin: The salience a challenger must beat a holder by.
        instruments: The slots' instruments, a tuple.
        ids: The ``(foreground,)`` int64 ids of the agents the slots play, -1 for a
            free slot (read-only; a copy).

    Raises:
        ValueError: If ``foreground``, ``hold`` or ``margin`` is negative or not
            finite, or ``voice`` makes an instrument that can't play a rhythm.
        ImportError: The "sound" extra is not installed.
    """

    def __init__(
        self,
        pop: Population,
        voice: Callable[[], Any] | None = None,
        *,
        foreground: int = 8,
        hold: float = 0.25,
        margin: float = 0.0,
    ):
        import kiln
        from kiln.sound._shared import KIND_ANALOG

        foreground = int(foreground)
        if foreground < 0:
            raise ValueError(f"foreground must be 0 or more, got {foreground}")
        hold, margin = float(hold), float(margin)
        for name, value in (("hold", hold), ("margin", margin)):
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be a finite number, 0 or more, got {value}")
        self.pop = pop
        self.foreground = foreground
        self.hold = hold
        self.margin = margin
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
        self._since = np.full(foreground, -np.inf)  # when each holder took its slot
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

    def _chosen(self, salience: ArrayLike | None, now: float) -> np.ndarray:
        """The ids of the agents to sound at Kiln's time ``now``, most salient first.

        A holder that took its slot less than ``hold`` ago counts as infinitely salient,
        so it stays; any other holder counts ``margin`` more salient than it is, so
        another agent takes its slot only by beating it by more than that. Ties go to
        holders, then to the lower id (``pop.id`` stays sorted, so the lower index too).
        """
        ids = self.pop.id
        if salience is None:
            score = np.zeros(len(ids))
        else:
            score = np.asarray(salience, dtype=np.float64)
            if score.shape != ids.shape:
                raise ValueError(f"salience needs shape ({len(ids)},), got {score.shape}")
            score = np.where(np.isnan(score), -np.inf, score)
        held = np.isin(ids, self._ids)
        age = now - self._since  # a clock gone back (a new run) holds nothing
        young = self._ids[(self._ids >= 0) & (age >= 0.0) & (age < self.hold - 1e-9)]
        score = np.where(np.isin(ids, young), np.inf, score + self.margin * held)
        order = np.lexsort((~held, -score))  # stable: the lower id first on a tie
        return ids[order[: self.foreground]]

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
            salience: One number per agent, larger for more salient (NaN ranks last,
                like -inf): the agents of highest salience sound, an agent holding a
                slot keeping it for ``hold`` seconds at least, and then until another
                beats it by more than ``margin`` (ties go to an agent already sounding,
                then to the lower id). None ranks every agent the same, so the slots
                keep their agents and fill by id.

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

        frame_time = _kiln_frame_time()  # the hold's clock: Kiln's, at the frame's start
        chosen = self._chosen(salience, frame_time)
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
                self._since[k] = frame_time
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
