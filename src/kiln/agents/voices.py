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
    voices = agents.Voices(pop, voice=voice, foreground=8, bank=256)
    voices.bind(amp=breath, cutoff=(breath, 400.0, 2400.0), pitch="pitch", pan="pan")
    ...
    voices.update(salience=-np.linalg.norm(pop.pos - listener, axis=1))  # once per frame
    kiln.circles(pop.pos, 6 * (1 + breath.value()))                       # in draw

Agents call to each other with sounds that are messages too: ``play_calls`` plays every
call sent on a topic of an ``agents.Messages`` as one short note from its sender, heard
on the frame it is drawn::

    msgs = agents.Messages(pop, topics=("call",), payload={"pitch": float})
    voices.play_calls(msgs, "call", instrument=chirp)  # once; update plays them
    ...
    msgs.send(callers, "call", radius=120.0, pitch=pop.pitch[callers])  # in a step

A population of thousands is heard as a whole in three tiers, inside the kernel's budget
of 24 sounding voices: the ``foreground`` agents with full voices; the ``bank``, the
agents ranked just below them, as one quiet partial each (1/80 of a voice); and the
``crowd``, everyone else, as one texture made from their statistics. Every live ``Voices``
and every music note share the 24, so a ``Voices`` that would not fit beside the others is
refused.

The rhythm is shared, not streamed: the audio thread evaluates the same rule per sample
(``A_RHYTHM_*`` in ``kiln.sound._shared``), from anchors that ``update`` sends as timed
events on the sample where they take effect, the render horizon, and the bank's partials
play the same rule from their rows. So the shape you see breathing and the sound you hear
breathe in phase, at any frame rate, a change of rate carries the phase on without a
jump, and an agent that moves between the bank and the foreground keeps its phase.

``kiln.sound`` is imported when a ``Voices`` is made, not before: ``kiln.agents`` stays
importable without the sound extra.
"""

from __future__ import annotations

import gc
import math
import weakref
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from kiln.agents.messages import Messages
from kiln.agents.population import Population
from kiln.agents.rhythm import Rhythm, Wave, _kiln_frame_time, _wave

_WAVES = tuple(Wave)  # the kernel's numbering of A_RHYTHM_WAVE
_PARTIAL = 0.0035  # a bank partial's amplitude: about -52 dBFS RMS, 256 of them about -28
_FAR = 0.5  # a crowd agent is half as loud as a partial: it is farther away
_DRAIN_S = 0.25  # a bank row whose agent has left is silent by then, and can pass on
_live: weakref.WeakSet = weakref.WeakSet()  # the Voices alive: they share the 24 voices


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

    The ``bank`` hears the agents ranked next, the most salient after the foreground,
    each as one wavetable partial at its pitch and pan (``bind``) whose loudness and
    brightness follow the same rhythm, per sample, in phase with the drawing and with
    the agent's own voice when it moves to the foreground or back. Its rows go by
    salience with the same ``hold`` and ``margin``. A partial never steps: it fades in
    and out over about 20 ms, and a row that its agent leaves (a death, a move to the
    foreground, another agent ranked above it) passes to another only once it has faded
    out, so it never slides from one agent's pitch to another's. A partial costs 1/80
    of a voice, so 256 cost 3.2. The ``crowd`` hears everyone else, the agents
    with neither a slot nor a row, as statistics only: their number, mean pitch and its
    spread, their mean pan and the rhythm's mean loudness over them make two bands of
    noise, at their mean pitch and an octave above, as loud as that many agents
    together. A bank partial and a crowd agent are quieter than a voice, about -52 and
    -58 dBFS each.

    What the voices play comes from ``bind``: a ``Rhythm`` that moves the loudness
    (``amp``) and the cutoff (``cutoff``), on the audio thread, per sample, in phase with
    what is drawn by ``rhythm.value()`` (the drawing ahead by
    ``kiln.master.display_latency``, the time a frame takes to be seen); the pitch; and
    the pan. The rhythm follows the
    heard clock while sound is in use (the device plays, or
    ``kiln.sound.offline.rendering``); until it does, the voices play with the rhythm
    off.

    Calls are heard through it too: ``play_calls(msgs, topic, instrument=...)`` plays each
    message sent on a topic as one short note from its sender, on a few instruments of
    their own (``polyphony``, 4 by default), and ``update`` plays the calls sent since the
    last one at the render horizon, so a call drawn on this frame is heard with it.

    Args:
        pop: The population whose agents get the voices.
        voice: Makes one slot's instrument, called ``foreground`` times, here: a class
            or a function returning a ``kiln.Synth`` or a ``kiln.Pluck`` (the voices that
            play a rhythm). None makes a default ``kiln.Synth``.
        foreground: How many agents sound at once with a voice of their own, 0 or more
            (0: none).
        bank: How many agents sound next, as a partial each, 0 to 1,024 (0: none).
            ``foreground``, the bank and the crowd together must fit the 24 sounding
            voices, with those of every other live ``Voices``.
        crowd: Whether everyone else sounds together, as one texture (False: silent).
        hold: Seconds an agent keeps a slot it has taken before another can take it, 0
            or more (0: no hold). Its death frees the slot sooner.
        margin: How much more salient than an agent holding a slot another agent must be
            to take it, in the units of ``salience``, 0 or more (0: none, a tie keeps
            the holder). Set it above the peak-to-peak jitter of your salience (a few
            points, for a distance).

    Attributes:
        pop: The population.
        foreground: How many slots there are.
        bank: How many bank rows there are.
        crowd: Whether the crowd sounds.
        hold: The least time an agent keeps a slot, seconds.
        margin: The salience a challenger must beat a holder by.
        instruments: The slots' instruments, a tuple.
        ids: The ``(foreground,)`` int64 ids of the agents the slots play, -1 for a
            free slot (read-only; a copy).
        bank_ids: The ``(bank,)`` int64 ids of the agents the bank's rows play, -1 for a
            row that is free or fading out (read-only; a copy).
        call_ids: The int64 ids of the agents whose calls the last ``update`` played, in
            the order they were sent (read-only; a copy).
        call_time: When those calls are heard, in seconds on ``kiln.clock.time``: draw a
            call as starting then and it is seen with its sound. None before any call.
        calls_dropped: How many calls were not played because more were sent in a frame
            than ``play_calls``' ``polyphony``.

    Raises:
        ValueError: If ``foreground``, ``hold`` or ``margin`` is negative or not
            finite, ``bank`` is not 0 to 1,024, the tiers together cost more than what
            the live ``Voices`` leave of the 24 sounding voices, or ``voice`` makes an
            instrument that can't play a rhythm.
        RuntimeError: Other ``Voices`` hold so much of the bank's 1,024 rows that
            ``bank`` of them are not free in a row.
        ImportError: The "sound" extra is not installed.
    """

    def __init__(
        self,
        pop: Population,
        voice: Callable[[], Any] | None = None,
        *,
        foreground: int = 8,
        bank: int = 256,
        crowd: bool = True,
        hold: float = 0.25,
        margin: float = 0.0,
    ):
        import kiln
        from kiln.sound import _fntable, _shared
        from kiln.sound._shared import BANK_MAX, KIND_ANALOG
        from kiln.sound.instrument import _Bank, _Crowd

        foreground, bank, crowd = int(foreground), int(bank), bool(crowd)
        if foreground < 0:
            raise ValueError(f"foreground must be 0 or more, got {foreground}")
        if not 0 <= bank <= BANK_MAX:
            raise ValueError(f"bank must be 0 to {BANK_MAX}, got {bank}")
        cost = foreground + bank * _shared.BANK_ROW_COST + crowd * _shared.CROWD_COST
        _check_cost(cost, f"foreground={foreground}, bank={bank} and the crowd cost")
        hold, margin = float(hold), float(margin)
        for name, value in (("hold", hold), ("margin", margin)):
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be a finite number, 0 or more, got {value}")
        self.pop = pop
        self.foreground = foreground
        self._cost = cost  # of the 24 sounding voices that every live Voices shares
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
        self.bank = bank
        self.crowd = crowd
        self._rows = np.full(bank, -1, np.int64)  # the agent each bank row plays, -1: none
        self._owner = np.full(bank, -1, np.int64)  # ... or played last, while it fades out
        self._row_since = np.full(bank, -np.inf)  # when it took the row, on Kiln's clock
        self._row_free = np.zeros(bank)  # the sample a row's last agent is silent by
        self._noted: dict[int, float] = {}  # instrument slot -> the sample its note was sent
        self._pair: tuple = ()
        if bank:
            _fntable.install(_shared.FN_BANK)
            try:
                self._first = _shared.alloc_bank(bank)
            except RuntimeError:  # a dropped Voices held in a reference cycle frees its rows
                gc.collect()  # only when collected, as an App re-run in a REPL leaves them
                self._first = _shared.alloc_bank(bank)
            weakref.finalize(self, _shared.free_bank, self._first, bank)
            left, right = _Bank(polyphony=1), _Bank(polyphony=1)  # panned hard left, right
            left.pan, right.pan = -1.0, 1.0
            for index, value in (
                (_shared.BANK_FIRST, self._first),
                (_shared.BANK_ROWS, bank),
                (_shared.BANK_PAIR, right._slot),
                (_shared.BANK_PAIR_GEN, right._gen),
            ):
                _shared.block[_shared.param(left._slot, _shared.P_CTRL + index)] = value
            _shared.publish()
            self._pair = (left, right)
        self._crowd = None
        if crowd:
            _fntable.install(_shared.FN_CROWD)
            self._crowd = _Crowd(polyphony=1)
        self._calls: tuple | None = None  # (msgs, topic) that play_calls plays
        self._callers: tuple = ()  # the calls' instruments, one voice each
        self._duration = 0.0
        self._caller_start = self._caller_end = np.zeros(0)
        self._sent: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # calls not played yet
        self._call_ids = np.empty(0, np.int64)
        self._call_time: float | None = None
        self._dropped = 0  # calls past the polyphony of a frame
        _live.add(self)

    def __repr__(self) -> str:
        return (
            f"<Voices foreground={self.foreground} sounding={int((self._ids >= 0).sum())}"
            f" bank={self.bank} crowd={self.crowd}>"
        )

    @property
    def ids(self) -> np.ndarray:
        """The ids of the agents the slots play, -1 for a free slot."""
        return self._ids.copy()

    @property
    def bank_ids(self) -> np.ndarray:
        """The ids of the agents the bank's rows play, -1 for a free or fading row."""
        return self._rows.copy()

    @property
    def call_ids(self) -> np.ndarray:
        """The ids of the agents whose calls the last ``update`` played, in send order."""
        return self._call_ids.copy()

    @property
    def call_time(self) -> float | None:
        """When the last ``update``'s calls are heard, on ``kiln.clock.time``; None when it
        played none."""
        return self._call_time

    @property
    def calls_dropped(self) -> int:
        """How many calls were not played, those past ``polyphony`` in a frame: a running
        total since ``Voices`` was made, never reset (compare two frames' for one frame's)."""
        return self._dropped

    def play_calls(
        self,
        msgs: Messages | None,
        topic: str | None = None,
        *,
        instrument: Callable[[], Any] | None = None,
        polyphony: int = 4,
        duration: float = 0.2,
    ) -> None:
        """Plays every message sent on ``topic`` as one note from its sender. Once.

        From then on, each sender of a ``msgs.send(..., topic)`` call plays one note of
        ``duration`` seconds, at the pitch of the messages' ``pitch`` payload column when
        they have one and the bound pitch (``bind``) otherwise, panned at the sender's
        bound pan. Both are read at ``send``, so a sender that dies before its call is
        heard is still heard. ``update`` plays the calls sent since the last ``update`` on
        one sample, the render horizon, where the rhythms' anchors go: a call sent in
        this frame's steps is heard when this frame is seen (``call_time``), and every
        call is one note and one message to each of its recipients. The calls sent wait
        for the next ``update``, so call it every frame while calls are played.

        The calls play on ``polyphony`` instruments of their own, one voice each, so every
        call has its own pan. A call takes an instrument whose note is over, or else
        steals the note that started first. A frame's calls past ``polyphony`` are not
        played (``calls_dropped`` counts them): a frame never starts more notes than the
        instruments, which count as ``polyphony`` of the 24 sounding voices. While sound
        is not in use (no device playing, no offline render in progress) nothing is
        heard, and calls play no note; ``call_ids`` and ``call_time`` still say which
        would. One ``Voices`` plays a topic at a time; calling it again replaces what it
        played, and ``play_calls(None)`` stops it.

        Args:
            msgs: The ``agents.Messages`` of this population whose calls are heard, or
                None to stop.
            topic: One of its topics.
            instrument: Makes one of the calls' instruments, called ``polyphony`` times
                here: a class or a function returning a ``kiln.Synth``, a ``kiln.Pluck``
                or any instrument with notes. None makes a default ``kiln.Synth``.
            polyphony: How many calls sound at once, 1 or more.
            duration: How long each call's note is held, in seconds, above 0 and up to 5
                (its release follows).

        Raises:
            ValueError: If ``msgs`` is of another population, ``topic`` is not one of its
                topics or is played by another live ``Voices``, ``polyphony`` or
                ``duration`` is out of range, the instruments would cost more of the 24
                sounding voices than the live ``Voices`` leave, or ``instrument`` makes no
                instrument with notes.
        """
        import kiln
        from kiln.sound._shared import KIND_BANK, KIND_CROWD
        from kiln.sound.instrument import Instrument

        if msgs is None:
            self._stop_calls()
            self._cost -= len(self._callers)
            self._callers = ()
            return
        if msgs.pop is not self.pop:
            raise ValueError("the messages belong to another population")
        topic = msgs._topic(str(topic))
        player = msgs._players.get(topic)
        if player is not None and player() not in (None, self):
            raise ValueError(
                f"topic {topic!r} is already played by another Voices: a topic plays through"
                " one Voices at a time (play_calls(None) on that one frees it)"
            )
        if int(polyphony) != polyphony or polyphony < 1:
            raise ValueError(f"polyphony must be a whole number, 1 or more, got {polyphony}")
        duration = float(duration)
        if not (math.isfinite(duration) and 0.0 < duration <= 5.0):
            raise ValueError(f"duration must be above 0 and up to 5 seconds, got {duration}")
        polyphony = int(polyphony)
        cost = self._cost - len(self._callers) + polyphony
        _check_cost(cost, f"these Voices with calls of polyphony={polyphony} cost", mine=self)
        make = kiln.Synth if instrument is None else instrument
        callers = []
        for _ in range(polyphony):
            caller = make()
            if not isinstance(caller, Instrument) or caller._KIND in (KIND_BANK, KIND_CROWD):
                raise ValueError(f"instrument must make an instrument with notes, got {caller!r}")
            caller.polyphony = 1
            callers.append(caller)
        self._stop_calls()
        self._cost = cost
        self._calls = (msgs, topic)
        msgs._players[topic] = weakref.ref(self)
        self._callers = tuple(callers)
        self._duration = duration
        self._caller_start = np.full(polyphony, -np.inf)  # the sample each note started on
        self._caller_end = np.full(polyphony, -np.inf)  # ... and is released on

    def _stop_calls(self) -> None:
        """Stops playing the calls of ``play_calls``; their instruments are kept."""
        if self._calls is not None:
            msgs, topic = self._calls
            if msgs._players.get(topic, lambda: None)() is self:
                del msgs._players[topic]
        self._calls = None
        self._sent = []

    def _called(self, senders: np.ndarray, columns: dict[str, np.ndarray]) -> None:
        """Keeps the calls of agents ``senders`` for ``update``: what ``Messages.send`` sends.

        Their pitch and pan are read now, at the send, while every sender is alive.
        """
        if "pitch" in columns:
            pitch = np.asarray(columns["pitch"], np.float64)
        else:
            pitch = self._values(self._pitch, "pitch")[senders]
        bad = ~(np.isfinite(pitch) & (pitch > 0.0))
        if bad.any():
            raise ValueError(
                f"a call's pitch must be a positive, finite number of Hz, got {pitch[bad][0]}"
                f" from agent {int(self.pop.id[senders][bad][0])}"
            )
        pan = np.clip(self._values(self._pan, "pan")[senders], -1.0, 1.0)
        self._sent.append((self.pop.id[senders].copy(), pitch.copy(), pan))

    def _play_calls(self, at: float, frame_time: float, delay: float) -> None:
        """Plays the calls sent since the last update on sample ``at``, heard ``delay``
        seconds after the frame's ``frame_time`` on Kiln's clock."""
        from kiln.sound import _shared, effects
        from kiln.sound._shared import H_SR, P_PAN

        sent, self._sent = self._sent, []
        if not sent:
            self._call_ids = np.empty(0, np.int64)
            self._call_time = None
            return
        ids, pitch, pan = (np.concatenate(part) for part in zip(*sent, strict=True))
        k = len(self._callers)
        self._dropped += max(len(ids) - k, 0)
        self._call_ids = ids[:k]
        heard = effects._in_use()
        self._call_time = frame_time + (delay if heard else 0.0)
        if not heard:
            return  # nothing hears them: no note waits in the queue for a stream
        end = at + self._duration * float(_shared.block[H_SR])
        free = np.ones(k, bool)
        for freq, side in zip(pitch[:k], pan[:k], strict=False):
            order = [int(c) for c in np.argsort(self._caller_start, kind="stable") if free[c]]
            c = next((c for c in order if self._caller_end[c] <= at), order[0])  # or the oldest
            free[c] = False
            caller = self._callers[c]
            if self._caller_end[c] > at:
                caller._note_off_at(at, None)  # stolen: its note ends here
            _control(caller, P_PAN, float(side), at)
            note = caller._note_on_at(at, float(freq), 1.0)
            # its own release: a stolen note's, still queued at this pitch, misses it
            caller._note_off_at(end, float(freq), note=note)
            self._caller_start[c], self._caller_end[c] = at, end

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
                numeric field or is not finite.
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
        new = self._rhythm()
        if new is not None:
            new._voices.add(self)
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
            values = values.astype(np.float64, copy=False)
            bad = ~np.isfinite(values)
            if bad.any():  # one NaN in the bank would silence every partial
                raise ValueError(
                    f"{what} field {source!r} must be finite, got {values[bad][0]} for agent"
                    f" {int(self.pop.id[bad][0])}"
                )
            return values
        value = float(source)
        if not math.isfinite(value):
            raise ValueError(f"{what} must be a finite number, got {source!r}")
        return np.full(n, value)

    def _score(self, salience: ArrayLike | None) -> np.ndarray:
        """``salience`` as an (n,) float64 array, NaN as -inf; None is 0 for every agent."""
        n = len(self.pop)
        if salience is None:
            return np.zeros(n)
        score = np.asarray(salience, dtype=np.float64)
        if score.shape != (n,):
            raise ValueError(f"salience needs shape ({n},), got {score.shape}")
        return np.where(np.isnan(score), -np.inf, score)

    def _ranked(
        self, score: np.ndarray, holders: np.ndarray, since: np.ndarray, now: float
    ) -> np.ndarray:
        """The agents' indices, most salient first, with ``holders``' hysteresis.

        A holder that took its place (slot or row) less than ``hold`` before Kiln's time
        ``now`` counts as infinitely salient, so it stays; any other holder counts
        ``margin`` more salient than it is, so another agent takes its place only by
        beating it by more than that. Ties go to holders, then to the lower id
        (``pop.id`` stays sorted, so the lower index too).
        """
        ids = self.pop.id
        held = np.isin(ids, holders)
        age = now - since  # a clock gone back (a new run) holds nothing
        young = holders[(holders >= 0) & (age >= 0.0) & (age < self.hold - 1e-9)]
        score = np.where(np.isin(ids, young), np.inf, score + self.margin * held)
        return np.lexsort((~held, -score))  # stable: the lower id first on a tie

    def _chosen(self, score: np.ndarray, now: float) -> np.ndarray:
        """The ids of the agents to sound at Kiln's time ``now``, most salient first."""
        order = self._ranked(score, self._ids, self._since, now)
        return self.pop.id[order[: self.foreground]]

    def _banked(self, score: np.ndarray, chosen: np.ndarray, now: float) -> np.ndarray:
        """The ids of the agents for the bank, most salient first: the next after ``chosen``."""
        order = self._ranked(score, self._rows, self._row_since, now)
        ids = self.pop.id[order]
        return ids[~np.isin(ids, chosen)][: self.bank]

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

        The bank's rows go to the next most salient agents, by the same rules; each row
        then carries its agent's rhythm as the segment in force and the next one, and
        the table is published whole (a seqlock). The crowd's statistics are worked out
        over everyone else. The calls sent since the last update (``play_calls``) start
        on the horizon's sample too.

        Args:
            salience: One number per agent, larger for more salient (NaN ranks last,
                like -inf): the agents of highest salience sound, an agent holding a
                slot (or a bank row) keeping it for ``hold`` seconds at least, and then
                until another beats it by more than ``margin`` (ties go to an agent
                already sounding, then to the lower id). None ranks every agent the
                same, so the slots keep their agents and fill by id.

        Raises:
            ValueError: If ``salience`` has not one value per agent, an agent's pitch or
                pan is not finite (NaN or infinite), or the bound rhythm's rate is invalid.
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
        score = self._score(salience)
        chosen = self._chosen(score, frame_time)
        heard, horizon = effects._heard_horizon()
        rhythm = self._rhythm()
        ids = self.pop.id
        # Read before the rhythm is anchored: a refusal then leaves its changes for the next update.
        pitch = self._values(self._pitch, "pitch")
        pan = np.clip(self._values(self._pan, "pan"), -1.0, 1.0)
        depth = None if rhythm is None else rhythm._read(rhythm.depth, "depth")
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
            amp = (
                float(depth[row]) if depth is not None and ruled and self._amp is not None else 0.0
            )
            now = (float(pitch[row]), float(pan[row]), amp, octaves, wave, base)
            last = self._last[k]
            ahead = {t: seg for t, seg in self._ahead[k].items() if t > at}
            if rhythm is not None and ruled and (not self._ruled[k] or row in resend):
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
        rows = np.zeros(0, np.int64)
        if self.bank:
            rule = (rhythm, depth, wave) if ruled else None
            rows = self._update_bank(score, chosen, frame_time, pitch, pan, rule)
        if self._crowd is not None:
            rest = np.ones(len(ids), bool)
            rest[np.searchsorted(ids, chosen)] = False
            rest[rows] = False
            self._update_crowd(np.flatnonzero(rest), pitch, pan, rhythm if ruled else None, horizon)
        self._play_calls(at, frame_time, horizon - heard)

    def _update_bank(self, score, chosen, frame_time, pitch, pan, rule) -> np.ndarray:
        """Gives the bank's rows to the next most salient agents and publishes the table.

        A row whose agent leaves fades out (its level goes to 0) at the agent's pitch,
        pan and rule, which follow it while it lives (a dead one's stay as they were),
        and passes on only after ``_DRAIN_S`` on the sample clock, when it is silent; an
        agent waiting for a row meanwhile is in the crowd. Returns the indices of the
        agents the rows play.
        """
        from kiln.sound import _shared
        from kiln.sound._shared import (
            BANK_WAVE,
            BK_BRIGHT,
            BK_DEPTH,
            BK_FREQ,
            BK_LEFT,
            BK_LEVEL,
            BK_NEXT_PHASE,
            BK_RATE,
            BK_RIGHT,
            H_FRAMES,
            H_SR,
            P_CTRL,
        )

        block = _shared.block
        sr, now = float(block[H_SR]), float(block[H_FRAMES])
        members = self._banked(score, chosen, frame_time)  # most salient first
        rows = self._rows
        table = _shared.bank_rows[self._first : self._first + self.bank]  # a view
        gone = (rows >= 0) & ~np.isin(rows, members)
        rows[gone] = -1
        self._row_free[gone] = now + _DRAIN_S * sr
        table[gone, BK_LEVEL] = 0.0  # it fades out at its own pitch, pan and rule
        waiting = members[~np.isin(members, rows)]
        free = np.flatnonzero((rows < 0) & (self._row_free <= now))[: len(waiting)]
        rows[free] = waiting[: len(free)]
        self._row_since[free] = frame_time
        owner = self._owner
        owner[rows >= 0] = rows[rows >= 0]
        ids = self.pop.id
        fading = (rows < 0) & (self._row_free > now) & np.isin(owner, ids)  # agent alive
        held = np.flatnonzero((rows >= 0) | fading)
        agents = np.searchsorted(ids, owner[held])
        table[held, BK_FREQ] = np.clip(pitch[agents], 20.0, 0.45 * sr)  # as the crowd: no DC
        table[held, BK_LEVEL] = np.where(rows[held] >= 0, _PARTIAL, 0.0)
        angle = (pan[agents] + 1.0) * (0.25 * math.pi)  # equal power, as the buses pan
        table[held, BK_LEFT] = np.cos(angle)
        table[held, BK_RIGHT] = np.sin(angle)
        wave = 0.0
        if rule is None:  # no rhythm on the heard clock: a steady partial
            table[held, BK_RATE : BK_NEXT_PHASE + 1] = (0.0, 0.0, math.inf, 0.0, 0.0)
            table[held, BK_DEPTH] = table[held, BK_BRIGHT] = 0.0
        else:
            rhythm, depth, wave = rule
            table[held, BK_RATE : BK_NEXT_PHASE + 1] = _rules(rhythm, agents, now / sr, sr)
            table[held, BK_DEPTH] = depth[agents] if self._amp is not None else 0.0
            table[held, BK_BRIGHT] = 0.0 if self._cutoff is None else 1.0
        left = self._pair[0]
        block[_shared.param(left._slot, P_CTRL + BANK_WAVE)] = wave
        _shared.publish_bank()
        self._hold_note(left)
        return agents[rows[held] >= 0]

    def _update_crowd(self, rest, pitch, pan, rhythm, horizon) -> None:
        """Writes the statistics of the agents at ``rest`` (everyone else) to the crowd."""
        from kiln.sound import _shared
        from kiln.sound._shared import (
            CROWD_COUNT,
            CROWD_LEVEL,
            CROWD_LOUDNESS,
            CROWD_PITCH,
            CROWD_SPREAD,
            P_CTRL,
        )

        count = len(rest)
        octaves = np.log2(np.maximum(pitch[rest], 20.0)) if count else np.zeros(1)
        loudness = 1.0
        if count and rhythm is not None and self._amp is not None:  # the mass breathes too
            w = _wave(rhythm.wave, rhythm._phases(rest, horizon))
            depth = rhythm._read(rhythm.depth, "depth")[rest]
            loudness = float(np.maximum(1.0 + depth * w, 0.0).mean())
        crowd = self._crowd
        assert crowd is not None  # update calls this only with a crowd
        for index, value in (
            (CROWD_COUNT, count),
            (CROWD_PITCH, 2.0 ** octaves.mean()),
            (CROWD_SPREAD, octaves.std()),
            (CROWD_LEVEL, _PARTIAL / math.sqrt(2.0) * _FAR),
            (CROWD_LOUDNESS, loudness),
        ):
            _shared.block[_shared.param(crowd._slot, P_CTRL + index)] = value
        crowd.pan = float(pan[rest].mean()) if count else 0.0  # publishes
        self._hold_note(crowd)

    def _hold_note(self, instrument) -> None:
        """Starts the one note a bank or crowd instrument holds, when it isn't sounding.

        A new ``Voices``, or a run's end (which releases every note), leaves it silent; a
        note sent within the last two buffers is not sent again.
        """
        from kiln.sound import _shared
        from kiln.sound._shared import (
            H_BUFFER,
            H_FRAMES,
            V_ACTIVE,
            V_GATE,
            V_GEN,
            V_INSTR,
        )

        block = _shared.block
        voices = block[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(_shared.MAX_VOICES, -1)
        mine = (voices[:, V_INSTR] == instrument._slot) & (voices[:, V_GEN] == instrument._gen)
        if (mine & (voices[:, V_ACTIVE] != 0.0) & (voices[:, V_GATE] > 0.0)).any():
            return
        sent = self._noted.get(instrument._slot)
        if sent is not None and block[H_FRAMES] < sent + 2 * block[H_BUFFER]:
            return
        instrument._note_on_at(0.0, 1.0, 1.0)
        self._noted[instrument._slot] = float(block[H_FRAMES])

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
        its own sample, as one ``EV_RULE`` event (the rate, and the phase at sample 0),
        so it never applies in part. Two segments on one sample (an anchor and a later
        one at the same time) send only the later, the one in force. ``ahead`` is what
        the slot already has queued past the horizon, the last segment on each sample,
        ``{sample: (time, phase, rate)}``: a sample whose last queued segment is already
        the one in force is not sent again.

        Every sample in ``ahead`` the rule doesn't send on is reconciled too: it gets the
        segment this agent is in there, after the old one in the queue (events due on
        one sample apply in queue order), unless that is the one queued already. So
        nothing queued before sounds stale: not the last agent's rule, when the slot
        changed hands, nor anchors the rhythm moved (a clock switch), nor a segment
        queued for this agent that a later change of its rate came before.
        """
        from kiln.sound import _shared, effects
        from kiln.sound._shared import EV_RULE

        anchor_time, anchor_phase, anchor_rate, ring, _ = rhythm._anchors()
        later = [
            (float(seg[0]), float(seg[1]), float(seg[2]))
            for seg in ring[row, ::-1]
            if seg[0] > horizon
        ]
        if anchor_time[row] > horizon:
            later.append(
                (float(anchor_time[row]), float(anchor_phase[row]), float(anchor_rate[row]))
            )
        segments = [rhythm._segment_at(row, horizon)]
        for seg in sorted(later, key=lambda seg: seg[0]):  # stable: the newer last on a tie
            if seg != segments[-1]:  # a ring can hold copies of one anchor
                segments.append(seg)
        final = {}  # the segment in force on each sample: the last one sent there
        for seg in segments:
            final[max(effects._sample_at(seg[0]), at)] = seg
        sr = float(_shared.block[_shared.H_SR])
        for when in sorted(set(ahead) - set(final)):  # queued from before: reconciled
            final[when] = rhythm._segment_at(row, when / sr)
        # a sample whose last queued segment is the one in force already needs nothing more
        sends = [(when, seg) for when, seg in final.items() if ahead.get(when) != seg]
        queued = dict(ahead)
        for when, seg in sends:
            time, phase, rate = seg
            at_zero = (phase - rate * effects._sample_at(time) / sr) % 1.0  # at sample 0
            instrument._push(EV_RULE, rate, at_zero, float(when))
            if when > at:
                queued[when] = seg
        return queued


def _rules(rhythm: Rhythm, rows: np.ndarray, time: float, sr: float) -> np.ndarray:
    """The bank's rule for agents ``rows`` from ``time`` (seconds, on the sample clock) on.

    One row of ``(rate, phase at sample 0, the next segment's first sample, its rate,
    its phase at sample 0)`` per agent: the segment in force at ``time`` and the earliest
    one after it (``inf`` and the same segment when there is none), as
    ``Rhythm._segment_at`` reads them.
    """
    anchor_time, anchor_phase, anchor_rate, ring, _ = rhythm._anchors()
    times = np.concatenate([anchor_time[rows, None], ring[rows, :, 0]], axis=1)  # newest first
    phases = np.concatenate([anchor_phase[rows, None], ring[rows, :, 1]], axis=1)
    rates = np.concatenate([anchor_rate[rows, None], ring[rows, :, 2]], axis=1)
    k = np.arange(len(rows))
    began = times <= time
    now = np.where(began.any(axis=1), began.argmax(axis=1), times.shape[1] - 1)
    switch = np.where(times > time, times, np.inf).min(axis=1)
    then = (times <= switch[:, None]).argmax(axis=1)  # the newest begun by the switch
    out = np.empty((len(rows), 5))
    for column, j in ((0, now), (3, then)):
        out[:, column] = rates[k, j]
        out[:, column + 1] = (phases[k, j] - rates[k, j] * times[k, j]) % 1.0
    out[:, 2] = switch * sr
    return out


def _check_cost(cost: float, what: str, mine: Voices | None = None) -> None:
    """Raises ValueError unless ``cost`` sounding voices fit beside the other live Voices.

    ``what`` names what costs it, for the message; ``mine`` is a Voices whose own cost
    ``cost`` replaces.
    """
    from kiln.sound._shared import SOUNDING_MAX

    if cost > SOUNDING_MAX:
        raise ValueError(
            f"{what} {cost:.1f} sounding voices, more than the {SOUNDING_MAX} the kernel"
            " plays: give fewer"
        )
    if cost + sum(v._cost for v in _live if v is not mine) > SOUNDING_MAX:
        gc.collect()  # a dropped Voices held in a reference cycle, as for the bank's rows
        left = SOUNDING_MAX - sum(v._cost for v in _live if v is not mine)
        if cost > left:
            raise ValueError(
                f"{what} {cost:.1f} sounding voices, but the other live Voices hold"
                f" {SOUNDING_MAX - left:.1f} of the {SOUNDING_MAX} the kernel plays and"
                f" {left:.1f} are left: give fewer, or drop a Voices"
            )


def _control(instrument, index: int, value: float, at: float) -> None:
    """Writes control ``index`` of ``instrument`` on sample ``at``, through the event queue."""
    from kiln.sound._shared import EV_CONTROL

    instrument._push(EV_CONTROL, float(index), float(value), float(at))
