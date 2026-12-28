"""Sequencer: step patterns, notes and automation, on the sample, with a beat clock for visuals.

Lookahead scheduling ("A Tale of Two Clocks"): the audio thread never runs Python, so
the sequencer schedules from the main thread. About ``LOOKAHEAD_S`` ahead of the sample
clock, it turns steps into timed note events (``Instrument._note_on_at``), and the
kernel starts each one on its exact sample. Live, kiln's frame loop calls it once per
frame (``kiln._state.frame_hooks``); ``offline.render`` calls it before every buffer.
"""

import math
import re
import warnings
import weakref
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

from kiln import _state
from kiln.sound import _shared
from kiln.sound._shared import H_BUFFER, H_SR
from kiln.sound.effects import _hook_clock, _live, master

LOOKAHEAD_S = 0.1  # how far ahead of the sample clock steps are scheduled
BEATS_PER_BAR = 4  # bars are 4/4: ``bar`` and ``ramp`` count four beats each
VELOCITY = 0.8  # a hit ("x") or a note
ACCENT_VELOCITY = 1.0  # an accented hit ("X")
DEFAULT_GATE = 0.5  # how much of its step a note is held; repeated in the methods' signatures
RAMP_STEP = 256  # samples between the values of a ramp (about 5 ms: the control's own glide)
RAMP_ARM_S = 2.0  # how far ahead of its bar a ramp's first value is queued (see ``ramp``)
TIE = "-"
_NOTE = re.compile(r"([A-Ga-g])([#b]?)(-?\d+)")
_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

HITS_KEPT = 4096  # hits remembered for ``heard()``; a sketch that never asks loses the oldest

MIN_BPM = 20.0  # a step stays well inside how far ahead an event may be scheduled
if TYPE_CHECKING:  # declared here, as beartype can't resolve the class before it is defined
    _running: "set[Sequencer]"
_running = set()  # started and not stopped: held, so they play on when dropped
_all: weakref.WeakSet = weakref.WeakSet()  # every Sequencer alive: a stopped one still holds hits
_warned_no_loop = False


def note_to_freq(note) -> float:
    """The pitch of a note in Hz, from a name ("A1", "C#4", "Eb3"; A4 is 440 Hz) or a MIDI number.

    ``note_to_freq("A4")`` and ``note_to_freq(69)`` are both 440.0, and a MIDI number
    may be fractional (69.5 is a quarter tone up). It is what ``synth.note_on`` wants::

        synth.note_on(kiln.note_to_freq("C#3"))

    Raises:
        ValueError: Not a note name or a finite number.
    """
    if isinstance(note, str):
        match = _NOTE.fullmatch(note.strip())
        if match is None:
            raise ValueError(f"not a note name: {note!r} (try 'A1', 'C#4' or 'Eb3')")
        letter, accidental, octave = match.groups()
        midi = 12 * (int(octave) + 1) + _SEMITONE[letter.upper()]
        midi += {"#": 1, "b": -1, "": 0}[accidental]
    elif isinstance(note, int | float) and not isinstance(note, bool):
        midi = float(note)
        if not math.isfinite(midi):
            raise ValueError(f"a MIDI note number must be finite, got {note}")
    else:
        raise ValueError(f"a note is a name such as 'A1' or a MIDI number, got {note!r}")
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def _check_gate(gate) -> float:
    gate = float(gate)
    if not 0.0 < gate <= 1.0:
        raise ValueError(f"gate is the share of a step a note is held, 0 to 1, got {gate}")
    return gate


@dataclass(frozen=True, slots=True)
class Hit:
    """One note the sequencer played, as returned by ``Sequencer.heard()``.

    Attributes:
        instrument: The instrument that played it.
        step: The step it sits on, counted from 0 at ``start()``, never wrapping: step
            ``k`` of a 16-step pattern is ``step % 16``, and ``step / steps_per_beat``
            is its beat.
        accent: True for an accented hit (``X``); False for ``x`` and for every note.
        note: The pitch, as a MIDI number (69.0 is A4; ``note_to_freq`` gives its Hz).
            A drum pattern without a ``note`` reports the drum's tune, as a MIDI number.
        time: When it was heard, in seconds on ``kiln.master.time``, swing included.

    See also: ``Sequencer``, ``Master.time``.
    """

    instrument: object
    step: int
    accent: bool
    note: float
    time: float


class _Track:
    """One instrument's steps: each is None (rest), TIE, or a chord ((freq, velocity), ...)."""

    def __init__(self, instrument, steps: list, gate: float) -> None:
        self.instrument = instrument
        self.steps = steps
        self.gate = gate
        # The pitches held across a tie, until its last step.
        self.open: tuple[float, ...] | None = None


class _Ramp:
    def __init__(self, instrument, control: str, start: float, end: float, beats, order: int):
        self.instrument = instrument
        self.control = control
        self.start = start
        self.end = end
        self.beats = beats  # (first, last): where it starts and ends, in beats
        self.order = order  # which was asked first, to break a tie between equal starts
        self.armed = False  # its first value is queued
        self.cursor = 0.0  # the sample of the next value to queue


class Sequencer:
    """Plays instruments in steps, on the beat to the sample, and keeps time for visuals.

    Give each instrument a ``pattern`` of hits, a line of ``notes`` or a progression of
    ``chords``, one per step, then ``start()``. Steps are 16th notes by default
    (``steps_per_beat=4``) and bars have four beats. Each instrument's steps loop on
    their own length, so a 3-step pattern against a 16-step one makes a polyrhythm.

        seq = kiln.Sequencer(bpm=122)
        seq.pattern(kick, "x...x...x...x...")
        seq.pattern(hat, "..x...x...x...xX")
        seq.notes(bass, ["A1", "-", None, "A1", "C2", None, "E2", "-"])
        seq.chords(pad, [["A3", "C4", "E4"], "-", "-", "-", ["F3", "A3", "C4"], "-", "-", "-"])
        seq.ramp(bass, "cutoff", 200, 2000, bars=8, at_bar=4)
        seq.start()

    In ``draw()``, ``beat``, ``bar`` and ``phase`` tell where the music is, as it is
    heard: ``1 - seq.phase`` is a pulse that peaks on every beat.

    Every note, and the start of every ramp, is on its exact sample. The sequencer works
    ahead of the music (``LOOKAHEAD_S``, 0.1 s): kiln's frame loop asks it, once per
    frame, for the notes due in the next 0.1 s, which go to the audio thread with their
    sample time. So it plays while a sketch runs (``kiln.run``) or while
    ``kiln.sound.offline.render`` renders, and frames may come late by up to 0.1 s
    without a note moving.

    **A Sequencer plays inside a kiln sketch, or with ``offline.render``.** In a plain
    script, the REPL or a notebook nothing asks it for the next steps: on an audio
    device it plays 0.1 s and stops, and ``start()`` warns. A started sequencer plays
    until ``stop()`` or the end of the sketch's run, even if you keep no reference to it.

    If the main thread stalls for longer than that, the steps whose time has already
    passed are skipped, not played late in a burst; the sequencer carries on in time
    from the next step. Changes (a new pattern, ``bpm``, ``swing``, ``stop``) apply to
    the steps not scheduled yet, about 0.1 s ahead.

    Args:
        bpm: Tempo, beats per minute, 20 to 999.
        swing: How late every second step of a beat comes (steps 1, 3, ... counted
            from the beat), as a share of a step, 0 (straight) to below 1. 0.2 delays
            the off-beat 16ths by a fifth of a step; about 0.33 is a triplet shuffle.
            The beat itself is never moved, so with 3 steps a beat only the middle one
            swings.
        steps_per_beat: Steps in a beat: 4 for 16th notes, 2 for 8ths, 3 for triplets.

    Attributes:
        bpm: Tempo, beats per minute; a change applies from the next step.
        swing: The swing amount; a change applies from the next step.
        playing: True from ``start()`` until ``stop()`` (read-only).
        next_step: The first step a change can still reach (read-only).

    See also: ``Hit``, ``Synth``, ``Kick``, ``Sample``.
    """

    def __init__(self, bpm: float = 120.0, swing: float = 0.0, steps_per_beat: int = 4):
        _shared.require_sound_extra()
        _load_event_path()
        if int(steps_per_beat) != steps_per_beat or steps_per_beat < 1:
            raise ValueError(f"steps_per_beat must be a whole number above 0, got {steps_per_beat}")
        self._steps_per_beat = int(steps_per_beat)
        self.bpm = bpm
        self.swing = swing
        self._tracks: dict[int, _Track] = {}
        self._ramps: list[_Ramp] = []
        self._ramp_count = 0
        self._queued: dict = {}  # (instrument, control): last sample queued
        self._running = False
        self._grid = 0.0  # sample time of the next step to schedule (before swing)
        self._step = 0  # its number, from 0 at start()
        self._map: deque = deque(maxlen=512)  # (grid sample, step, samples per step)
        self._stopped_at = None  # where the music ends after stop(), in samples
        self._skipped = 0  # steps skipped because their time had passed
        self._hits: deque = deque(maxlen=HITS_KEPT)  # (sample, Hit) scheduled, not yet heard()
        _all.add(self)

    @property
    def bpm(self) -> float:
        """Tempo, beats per minute; a change applies from the next step."""
        return self._bpm

    @bpm.setter
    def bpm(self, value: float) -> None:
        value = float(value)
        if not MIN_BPM <= value <= 999.0:
            raise ValueError(f"bpm must be from {MIN_BPM:g} to 999, got {value}")
        self._bpm = value

    @property
    def swing(self) -> float:
        """How late every second step of a beat comes, as a share of a step (0 to below 1)."""
        return self._swing

    @swing.setter
    def swing(self, value: float) -> None:
        value = float(value)
        if not 0.0 <= value < 1.0:
            raise ValueError(f"swing must be from 0 to below 1, got {value}")
        self._swing = value

    @property
    def steps_per_beat(self) -> int:
        """Steps in a beat, as given to the constructor."""
        return self._steps_per_beat

    def pattern(
        self, instrument, steps: str, note: str | int | None = None, gate: float = 0.5
    ) -> None:
        """Gives ``instrument`` a rhythm: one character per step.

        ``x`` is a hit, ``X`` an accented (louder) hit, ``.`` a rest; spaces and ``|``
        are ignored, so ``"x... x... | x... x..."`` reads in beats. A hit is a
        ``note_on`` at ``note`` (drums and Samples ring to their own end);
        synths are released after ``gate`` of the step. The pattern replaces the
        instrument's previous pattern or notes, from the next step; an empty pattern
        removes the instrument.

        Args:
            instrument (Instrument): The instrument to play (a ``Synth``, a drum, a
                ``Sample``, ...).
            steps: The rhythm, such as ``"x...x...X..x...."``.
            note: The pitch of every hit: a name ("A1", "C#4") or a MIDI number. By
                default a drum plays at its ``tune`` (as ``hit()`` does), anything
                else at C4.
            gate: How much of a step a hit is held, above 0 to 1 (default 0.5).

        Raises:
            ValueError: An unknown character in ``steps``, or a bad note or gate.
        """
        if note is None:
            tune = getattr(instrument, "tune", None) if hasattr(instrument, "hit") else None
            freq = float(tune) if tune is not None else note_to_freq("C4")
        else:
            freq = note_to_freq(note)
        tokens = []
        for char in steps:
            if char in " |":
                continue
            if char not in "xX.":
                raise ValueError(f"a pattern uses x (hit), X (accent) and . (rest); got {char!r}")
            velocity = {"x": VELOCITY, "X": ACCENT_VELOCITY}.get(char)
            tokens.append(None if velocity is None else ((freq, velocity),))
        self._set_track(instrument, tokens, gate)

    def notes(self, instrument, notes: list, gate: float = 0.5) -> None:
        """Gives ``instrument`` a line of notes, one per step.

        Each step is a note name (``"A1"``, ``"C#4"``, ``"Eb3"``; A4 is 440 Hz), a MIDI
        number (``45``), ``None`` for a rest, or ``"-"`` to hold the note before it for
        one more step (a tie). A note is released after ``gate`` of its last step. The
        line replaces the instrument's previous pattern or notes, from the next step; an
        empty list removes the instrument.

        Args:
            instrument (Instrument): The instrument to play.
            notes: The steps, such as ``["A1", "-", None, "C2"]``.
            gate: How much of its last step a note is held, above 0 to 1 (default 0.5).

        Raises:
            ValueError: A step that is not a note, ``None`` or ``"-"``, or a bad gate.
        """
        tokens = []
        for note in notes:
            if note is None or note == TIE:
                tokens.append(note)
            else:
                tokens.append(((note_to_freq(note), VELOCITY),))
        self._set_track(instrument, tokens, gate)

    def chords(self, instrument, steps: list, gate: float = 0.5) -> None:
        """Gives ``instrument`` a chord progression, one step at a time.

        A step is a list of notes (names such as ``"A3"``, ``"C#4"``, or MIDI numbers),
        ``None`` for a rest, or ``"-"`` to hold the chord before it for one more step (a
        tie). All the notes of a chord start on the same sample and are released
        together, after ``gate`` of the chord's last step. ``chords`` is to progressions
        what ``notes`` is to melodies, and replaces the instrument's previous pattern,
        notes or chords, from the next step; an empty list removes the instrument.

            seq.chords(pad, [["A3", "C4", "E4"], "-", "-", "-",
                             ["F3", "A3", "C4"], "-", "-", None])

        A chord that ends rings out its release while the next chord starts, so the
        instrument needs a voice for each: set its ``polyphony`` to at least twice the
        biggest chord (8 for triads and four-note chords, the default). With fewer, the
        new chord steals the voices still releasing and cuts that tail short; a warning
        says so.

        Args:
            instrument (Instrument): The instrument to play, usually a ``Synth`` with a slow
                release.
            steps: The progression, such as ``[["A3", "C4", "E4"], "-", None]``.
            gate: How much of its last step a chord is held, above 0 to 1 (default 0.5).

        Raises:
            ValueError: A step that is not a list of notes, ``None`` or ``"-"``, an empty
                chord, or a bad gate.
        """
        tokens = []
        for step in steps:
            if step is None or (isinstance(step, str) and step == TIE):
                tokens.append(step)
                continue
            if isinstance(step, str) or not hasattr(step, "__iter__"):
                raise ValueError(
                    f"a chord step is a list of notes, None or '-', got {step!r}"
                    " (use notes() for a melody)"
                )
            freqs = list(dict.fromkeys(note_to_freq(note) for note in step))  # a repeated note once
            if not freqs:
                raise ValueError("a chord has at least one note; use None for a rest")
            tokens.append(tuple((freq, VELOCITY) for freq in freqs))
        voices = getattr(instrument, "polyphony", None)
        biggest = max((len(t) for t in tokens if isinstance(t, tuple)), default=0)
        if voices is not None and voices < 2 * biggest:
            warnings.warn(
                f"a {biggest}-note chord needs polyphony of {2 * biggest} (at most 16 per"
                f" instrument) so that a chord can ring out while the next starts; the"
                f" instrument has {voices}, so releases will be cut short",
                RuntimeWarning,
                stacklevel=2,
            )
        self._set_track(instrument, tokens, gate)

    def _set_track(self, instrument, tokens: list, gate: float) -> None:
        if not hasattr(instrument, "_note_on_at"):
            raise ValueError(f"the sequencer plays instruments, got {instrument!r}")
        gate = _check_gate(gate)
        old = self._tracks.pop(id(instrument), None)
        if old is not None and old.open is not None:  # tied notes: they end here
            for freq in old.open:
                old.instrument._note_off_at(self._grid if self._running else 0.0, freq)
        if tokens:
            self._tracks[id(instrument)] = _Track(instrument, tokens, gate)

    def ramp(
        self,
        instrument,
        control: str,
        start: float,
        end: float,
        bars: float,
        at_bar: float | None = None,
    ) -> None:
        """Moves a control of ``instrument`` from ``start`` to ``end`` over ``bars`` bars.

        Long automation, such as a 16-bar filter opening. The ramp begins on a bar line,
        exactly on that bar's first sample, and reaches ``end`` on the bar line ``bars``
        later, then stays there. Its start is on the sample because the whole ramp goes
        to the audio thread as timed control events, like notes: the first value is
        queued up to ``RAMP_ARM_S`` (2 s) before its bar, the rest ahead of the music
        within ``LOOKAHEAD_S``, a value about every 5 ms along a straight line (the
        control's own glide smooths them), and nothing depends on a frame arriving near
        the bar. Issue it many bars early, or call it from ``setup()`` with ``at_bar``;
        a main thread that stalls through the bar still gets the ramp started on time. A
        stall longer than 0.1 s, once the ramp is under way, pauses it where it is, and
        when frames resume it jumps (one step, the control's glide smoothing it) to the
        place it should have reached.

        Ramps on one control queue in time order: a later ramp takes over from its own
        start, and the earlier one runs until then (two asked for the same bar: the
        later wins). A tempo change after the first value is queued (the 2 s before the
        bar) does not move that start.

        Args:
            instrument (Instrument): The instrument whose control moves.
            control: The control's name, such as ``"cutoff"`` or ``"volume"``.
            start: The value on the first bar line.
            end: The value ``bars`` bars later.
            bars: How long the ramp lasts, in bars (above 0).
            at_bar: The bar it starts on, counted from 0 at ``start()``. By default the
                next bar line (bar 0 before ``start()``). A bar that has already
                passed starts the ramp at once, at the value it would have by now.

        Raises:
            ValueError: ``control`` is not a control of ``instrument``, ``bars`` is not
                above 0, or ``at_bar`` is negative.
        """
        bars = float(bars)
        if not bars > 0.0:
            raise ValueError(f"bars must be above 0, got {bars}")
        if not (math.isfinite(float(start)) and math.isfinite(float(end))):
            raise ValueError(f"start and end must be finite numbers, got {start} and {end}")
        instrument._control(control)  # raises ValueError for an unknown control
        if at_bar is not None:
            if not float(at_bar) >= 0.0:
                raise ValueError(f"at_bar is a bar number from 0, got {at_bar}")
            first = BEATS_PER_BAR * float(at_bar)
        elif self._running:
            now = self._beat_at(self._now())
            first = BEATS_PER_BAR * math.ceil(max(now, 0.0) / BEATS_PER_BAR)
        else:
            first = 0.0
        beats = (first, first + BEATS_PER_BAR * bars)
        self._ramp_count += 1
        self._ramps.append(
            _Ramp(instrument, control, float(start), float(end), beats, self._ramp_count)
        )

    def start(self) -> None:
        """Starts playing from step 0, bar 0. Does nothing while it plays.

        The first step sounds ``LOOKAHEAD_S`` (0.1 s) after the call on an audio device,
        at once when rendering offline. It plays on a kiln sketch's frames (``kiln.run``)
        or in ``offline.render``; started on an audio device with no sketch running, it
        warns, because nothing would play past 0.1 s.
        """
        if self._running:
            return
        global _warned_no_loop
        if _live() and _state.app is None and not _warned_no_loop:
            _warned_no_loop = True
            warnings.warn(
                "the Sequencer plays while a sketch runs (kiln.run) or while"
                " kiln.sound.offline.render renders; nothing asks it for steps here,"
                " so it stops after 0.1 s",
                RuntimeWarning,
                stacklevel=2,
            )
        now = self._now()
        ahead = LOOKAHEAD_S * _shared.block[H_SR] if _live() else 0.0
        self._grid = float(round(now + ahead))
        self._step = 0
        self._map.clear()
        self._stopped_at = None
        self._hits.clear()
        for track in self._tracks.values():
            track.open = None
        for ramp in self._ramps:
            ramp.armed = False
        self._queued.clear()
        self._running = True
        _running.add(self)
        _hook_clock()  # ``beat`` reads the heard clock once per frame
        if _tick_all not in _state.frame_hooks:
            _state.frame_hooks.append(_tick_all)
        if _stop_all not in _state.reset_hooks:
            _state.reset_hooks.append(_stop_all)
        self._tick(now)

    def stop(self) -> None:
        """Stops scheduling steps.

        The steps already scheduled (up to ``LOOKAHEAD_S``, 0.1 s) still play, and a note
        held across a tie is released where the next step would have started. ``beat``
        stops there too. ``start()`` plays again from the beginning. Every sequencer
        still playing stops when the sketch's run ends.
        """
        if not self._running:
            return
        self._running = False
        _running.discard(self)
        self._stopped_at = self._grid
        for track in self._tracks.values():
            if track.open is not None:
                for freq in track.open:
                    track.instrument._note_off_at(self._grid, freq)
                track.open = None

    @property
    def playing(self) -> bool:
        """True from ``start()`` until ``stop()``."""
        return self._running

    @property
    def next_step(self) -> int:
        """The first step not scheduled yet, counted from 0 at ``start()``, never wrapping.

        The steps before it are already on their way to the speaker, up to ``LOOKAHEAD_S``
        ahead of what you hear: a change to a pattern is heard from this step on. Use it to
        write a change that has to fall on a given step, such as a fill::

            fill_at = (seq.next_step // 16 + 1) * 16  # the start of the next whole bar

        To know where the music is, use ``beat``. Before ``start()`` it is 0, and after
        ``stop()`` it stays where the music ended.
        """
        return self._step

    @property
    def beat(self) -> float:
        """Beats since ``start()``, as heard: 0.0 on the first step, 1.0 a beat later.

        It counts on ``kiln.master.time``: live, the sound reaching the speaker (the
        device's output latency and the master limiter's lookahead are taken off, and
        ``master.display_latency`` added), so what you draw on a beat lines up with
        what you hear; offline, the limiter's lookahead is taken off. 0 before
        the first step, and it stays where the music stopped after ``stop()``.
        """
        if not self._map:
            return 0.0
        heard = master.time * _shared.block[H_SR]
        if self._stopped_at is not None:
            heard = min(heard, self._stopped_at)
        return max(self._beat_at(heard), 0.0)

    def heard(self) -> list[Hit]:
        """The hits heard since the last call, oldest first: what to draw this frame.

        Call it once a frame, in ``draw()``. In ``update()`` it reads the clock of the
        frame before (``master.time`` is refreshed after ``update()``), so the hits come a
        frame late. A hit is reported in the frame
        it reaches the speakers, on the same clock as ``beat`` (not when it was scheduled,
        ``LOOKAHEAD_S`` earlier), at its swung time. Every note of a chord is a hit of
        its own, on the same step; a rest, a tie's hold and a step the sequencer skipped
        after a stall are not hits.

            for hit in seq.heard():
                if hit.instrument is kick:
                    pulse = 1.0
                elif hit.accent:
                    flash(hit.step % 16)

        The first call after ``start()`` returns the hits heard since ``start()``. Hits
        are kept until they are asked for, up to ``HITS_KEPT`` of them. After ``stop()``
        the hits already scheduled are still heard as they play out, but ``start()``
        again forgets those not yet asked for: ask before restarting.

        ``hit.time`` is on ``kiln.master.time``'s clock. A sketch that animates on
        ``kiln.clock`` converts it with ``clock.time - (kiln.master.time - hit.time)``,
        the clock time at which the hit was heard. A positive ``master.display_latency``
        above about ``LOOKAHEAD_S`` (0.1 s, plus the output latency and the limiter's
        lookahead, less up to a frame) asks for hits before they are scheduled, so they
        are reported when they are scheduled, late by the difference. Offline, the
        first steps after ``start()`` come later still (0.165 s against 0.065 s settled,
        with ``display_latency=0.15``).

        Returns:
            The ``Hit`` of every note heard since the last call; empty if none.
        """
        heard = master.time * _shared.block[H_SR]
        out = []
        while self._hits and self._hits[0][0] <= heard:
            out.append(self._hits.popleft()[1])
        return out

    @property
    def bar(self) -> int:
        """The bar being heard, from 0: four beats each."""
        return int(self.beat // BEATS_PER_BAR)

    @property
    def phase(self) -> float:
        """How far through the current beat the music is, 0 (on the beat) to below 1."""
        return self.beat % 1.0

    def _now(self) -> float:
        from kiln.sound._events import sample_time

        return sample_time(_shared.block)

    def _step_len(self) -> float:
        return _shared.block[H_SR] * 60.0 / (self._bpm * self._steps_per_beat)

    def _beat_at(self, sample: float) -> float:
        """The beat at ``sample``, from the steps scheduled so far (tempo changes included)."""
        if not self._map:
            return 0.0
        entry = self._map[0]  # before the first step: counted back from it
        for scheduled in reversed(self._map):
            if scheduled[0] <= sample:
                entry = scheduled
                break
        grid, step, length = entry
        return (step + (sample - grid) / length) / self._steps_per_beat

    def _tick(self, now: float) -> None:
        """Schedules every step that starts before ``now + LOOKAHEAD_S``; moves the ramps."""
        if not self._running:
            return
        horizon = now + LOOKAHEAD_S * _shared.block[H_SR]
        # Live, the buffer starting at ``now`` may be rendering already: a step inside it
        # would come up to a buffer late, so it counts as passed.
        margin = _shared.block[H_BUFFER] if _live() else 0.0
        while self._grid < horizon:
            step, length = self._step, self._step_len()
            on = round(self._grid + self._swing_of(step, length))
            following = round(self._grid + length + self._swing_of(step + 1, length))
            late = bool(on < now + margin)  # its time has passed (the main thread stalled): skip it
            self._skipped += late
            # The step is done before anything is pushed: an error can't replay it.
            self._map.append((self._grid, step, length))
            self._grid += length
            self._step += 1
            for track in list(self._tracks.values()):
                self._play(track, step, on, following, length, late)
        self._tick_ramps(now)

    def _sample_of(self, beat: float) -> float:
        """The sample ``beat`` falls on: the scheduled steps, then this step's length onward.

        Before the first step is scheduled (live, ``start()`` puts it ``LOOKAHEAD_S``
        ahead), counted from the next step to schedule, at ``_grid``.
        """
        step_f = beat * self._steps_per_beat
        if not self._map:
            return self._grid + (step_f - self._step) * self._step_len()
        entry = next((e for e in reversed(self._map) if e[1] <= step_f), self._map[0])
        return entry[0] + (step_f - entry[1]) * entry[2]

    def _tick_ramps(self, now: float) -> None:
        """Queues the control values of every ramp, as timed events on their samples.

        A ramp's first value is queued once its bar is within ``RAMP_ARM_S``; the rest
        follow within ``LOOKAHEAD_S``, a value every ``RAMP_STEP`` samples. A sample
        already past (a stall) is replaced by "now" with the value for now.
        """
        sr = _shared.block[H_SR]
        reach, arm = now + LOOKAHEAD_S * sr, now + RAMP_ARM_S * sr
        for ramp in list(self._ramps):
            first, last = ramp.beats
            stop_beat = last  # a ramp asked for later on this control takes over at its start
            for other in self._ramps:
                if (
                    other is not ramp
                    and other.instrument is ramp.instrument
                    and other.control == ramp.control
                    and (other.beats[0], other.order) > (first, ramp.order)
                ):
                    stop_beat = min(stop_beat, other.beats[0])
            if stop_beat <= first:  # taken over on its first bar line: it never sounds
                self._ramps.remove(ramp)
                continue
            begin, stop = self._sample_of(first), self._sample_of(stop_beat)
            if not ramp.armed:
                if begin > arm:
                    continue
                ramp.armed = True
                # A ramp that this one takes over from may have queued its tail past the bar
                # (this one was asked for late): its values would overwrite ours, so ours go after.
                tail = self._queued.get((id(ramp.instrument), ramp.control), -1.0) + 1.0
                ramp.cursor = max(begin, now, tail)
                self._queue_ramp(ramp, ramp.cursor, begin)
                ramp.cursor += RAMP_STEP
            ramp.cursor = max(ramp.cursor, now)
            while ramp.cursor < min(reach, stop):
                self._queue_ramp(ramp, ramp.cursor, begin)
                ramp.cursor += RAMP_STEP
            if ramp.cursor >= stop:  # its last value, on the bar line it ends on
                if stop_beat == last:
                    at = max(round(stop), 0)
                    ramp.instrument._control_at(at, ramp.control, ramp.end)
                    key = (id(ramp.instrument), ramp.control)
                    self._queued[key] = max(self._queued.get(key, -1.0), at)
                self._ramps.remove(ramp)

    def _queue_ramp(self, ramp: _Ramp, sample: float, begin: float) -> None:
        """Queues the ramp's value on ``sample``: ``start`` at ``begin``, then along the line."""
        first, last = ramp.beats
        x = 0.0 if sample <= begin else (self._beat_at(sample) - first) / (last - first)
        x = min(max(x, 0.0), 1.0)
        value = ramp.start + (ramp.end - ramp.start) * x
        ramp.instrument._control_at(round(sample), ramp.control, value)
        key = (id(ramp.instrument), ramp.control)
        self._queued[key] = max(self._queued.get(key, -1.0), round(sample))

    def _hit(self, instrument, step: int, on: int, freq: float, velocity: float) -> Hit:
        note = 69.0 + 12.0 * math.log2(freq / 440.0)
        time = float(on / _shared.block[H_SR])
        return Hit(instrument, step, velocity == ACCENT_VELOCITY, note, time)

    def _swing_of(self, step: int, length: float) -> float:
        """The swing delay of ``step``: every second step within its beat."""
        return self._swing * length if (step % self._steps_per_beat) % 2 else 0.0

    def _play(
        self, track: _Track, step: int, on: int, following: int, length: float, late: bool
    ) -> None:
        """Schedules ``track``'s ``step``, which starts on sample ``on``.

        Works out the step's events first and pushes them together, so a failure can't
        leave a note started without its release.
        """
        n = len(track.steps)
        token = track.steps[step % n]
        after = track.steps[(step + 1) % n]
        instrument = track.instrument
        if token is None or (token == TIE and track.open is None):
            return
        release = None  # (at, freqs): notes this step ends, before anything starts
        start = None  # (at, notes): the (freq, velocity) pairs this step starts
        end = None  # (at, freqs): the release of the notes this step plays
        if token == TIE:
            freqs = track.open
            assert freqs is not None  # a tie with nothing open returned above
            if late:  # its end has passed: release it now
                release, track.open = (0.0, freqs), None
                freqs = ()
        else:
            if track.open is not None:  # a pitch after a tie chain cut short by an edit
                release, track.open = (on, track.open), None
            freqs = () if late else tuple(freq for freq, _ in token)
            if freqs:
                start = (on, token)
        if freqs and not getattr(instrument, "_ONE_SHOT", False):  # drums ring out
            if after == TIE:
                track.open = freqs
            else:
                end = (max(min(round(on + track.gate * length), following), on + 1), freqs)
                track.open = None
        if release is not None:
            for freq in release[1]:
                instrument._note_off_at(release[0], freq)
        if start is not None:
            for freq, velocity in start[1]:
                instrument._note_on_at(start[0], freq, velocity)
                self._hits.append((start[0], self._hit(instrument, step, start[0], freq, velocity)))
        if end is not None:
            for freq in end[1]:
                instrument._note_off_at(end[0], freq)


def _stop_all() -> None:
    """Stops every sequencer still playing, releasing its notes: a run has ended.

    The hits of every sequencer, stopped ones too, are dropped: they belong to a
    run that has ended (offline, the clock restarts at 0).
    """
    for sequencer in list(_all):  # first: a stop() that raises must not skip it
        sequencer._hits.clear()
    for sequencer in list(_running):
        sequencer.stop()


def _load_event_path() -> None:
    """Compiles (or loads from the cache) the event functions now, not at the first step.

    A cold compile takes up to a second; done inside ``start()``, it would make the
    first steps late. The push goes to a copy of the block, so nothing is played.
    """
    import numpy as np

    from kiln.sound._events import push_event, sample_time

    scratch = np.zeros_like(_shared.block)
    push_event(scratch, 0.0, 0.0, 0.0, 0.0, 0.0)
    sample_time(scratch)


def _tick_all() -> None:
    """Schedules every running sequencer: once per frame live, once per buffer offline."""
    if not _running:
        return
    from kiln.sound._events import sample_time

    now = sample_time(_shared.block)
    for sequencer in list(_running):
        try:
            sequencer._tick(now)
        except Exception as error:  # one sequencer's failure must not freeze the others
            warnings.warn(
                f"a sequencer raised {error!r} and was stopped",
                RuntimeWarning,
                stacklevel=2,
            )
            try:
                sequencer.stop()
            except Exception:  # noqa: S110  (its notes stay; the run end releases them)
                _running.discard(sequencer)
