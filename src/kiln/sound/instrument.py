"""Instruments: play notes and turn knobs from Python, while compiled code makes the sound."""

import itertools
import math
import sys
import time

from kiln.sound import _shared
from kiln.sound._shared import (
    EV_NOTE_OFF,
    EV_NOTE_ON,
    KIND_SAW,
    MAX_INSTR,
    MAX_VOICES,
    P_ACTIVE,
    P_CTRL,
    P_GEN,
    P_KIND,
    P_POLYPHONY,
    P_VOLUME,
)
from kiln.sound.stream import _ensure_output, _preload_output

_generations = itertools.count(1)  # P_GEN values: never reused, so stale events are recognised
_QUEUE_WAIT_S = 1.0  # how long a push waits for the audio thread to drain a full queue
MAX_AHEAD_S = 10.0  # how far ahead of the stream clock an event may be scheduled


class _Control:
    """A named control: an attribute whose writes glide on the audio thread."""

    def __init__(self, index: int, default: float, low: float, high: float, doc: str) -> None:
        self.index = index
        self.default = default
        self.low = low
        self.high = high
        self.__doc__ = doc

    def __set_name__(self, owner, name: str) -> None:
        self.name = name

    def __get__(self, instrument, owner=None):
        if instrument is None:
            return self
        return float(_shared.block[_shared.param(instrument._slot, self.index)])

    def __set__(self, instrument, value: float) -> None:
        instrument.control_change(self.name, value)


class Instrument:
    """Something you play with notes and shape with named controls.

    Equivalent to STK's Instrmnt. Subclasses (``Synth``) choose the sound; this
    base class carries what every instrument shares: ``note_on``, ``note_off``,
    ``control_change`` and the ``volume`` control.

    Creating an instrument loads the sound engine and, unless ``KILN_AUDIO`` is
    ``offline``, opens the default audio device (see ``SoundStream``). It sounds
    for as long as the object exists: when the last reference goes, its voice
    stops. Notes and controls are written to shared memory and picked up by the
    audio thread at its next buffer, within about 5 ms.

    Named controls are attributes, and every write glides over about 5 ms, so
    turning a knob every frame never clicks. ``control_change(name, value)`` is
    the same write by name. Values outside a control's range are clamped.

    Notes are queued in order and never dropped: ten ``note_on`` calls in one
    frame play ten notes, and a ``note_on`` with its ``note_off`` in the same
    ``update()`` still sounds for one buffer (about 5 ms).

    An instrument holds up to ``polyphony`` notes at once (8 by default), so
    several ``note_on`` calls make a chord. A note beyond that releases the oldest
    held note to make room (voice stealing). With ``polyphony=1`` the instrument
    is mono and legato: a ``note_on`` while a note is held moves that note to the
    new pitch, gliding, without starting it again. That is how you bend a note:
    call ``note_on`` with each new pitch while the mouse is down. After a
    ``note_off``, the next note starts fresh.

    Args:
        polyphony: How many notes it holds at once, 1 to 256. 1 is mono legato.

    Attributes:
        volume: Output level, 0 to 1 (default 0.5).
        polyphony: How many notes it holds at once; changing it applies from the
            next note.
    """

    _KIND: int | None = None

    volume = _Control(P_VOLUME, 0.5, 0.0, 1.0, "Output level, 0 to 1.")

    def __init__(self, polyphony: int = _shared.DEFAULT_POLYPHONY) -> None:
        if self._KIND is None:
            raise TypeError("Instrument is a base class; create a Synth (or another subclass)")
        self._slot = None
        polyphony = _check_polyphony(polyphony)
        _preload_output()
        _shared.require_sound_extra()
        from kiln.sound._atomics import publish
        from kiln.sound._events import push_event

        self._push_event = push_event
        slot = _shared.alloc_slot()
        block = _shared.block
        start = _shared.param(slot, 0)
        # The new generation first: from then on the audio thread treats the slot's old
        # voices and queued events as another instrument's. The record is only announced
        # (P_ACTIVE, after a fence) once it is complete.
        self._gen = next(_generations)
        block[start + P_GEN] = self._gen
        block[start : start + P_GEN] = 0.0
        block[start + P_GEN + 1 : start + _shared.PARAM_W] = 0.0
        block[start + P_KIND] = self._KIND
        for control in self._controls().values():
            block[start + control.index] = control.default
        block[start + P_POLYPHONY] = polyphony
        publish(block, start + P_ACTIVE, 1.0)
        _shared.publish()
        self._slot = slot
        _ensure_output()

    @property
    def polyphony(self) -> int:
        """How many notes the instrument holds at once, 1 to 256; 1 is mono legato."""
        return int(_shared.block[_shared.param(self._slot, P_POLYPHONY)])

    @polyphony.setter
    def polyphony(self, value: int) -> None:
        _shared.block[_shared.param(self._slot, P_POLYPHONY)] = _check_polyphony(value)

    @classmethod
    def _controls(cls) -> dict[str, _Control]:
        found: dict[str, _Control] = {}
        for klass in reversed(cls.__mro__):
            for name, value in vars(klass).items():
                if isinstance(value, _Control):
                    found[name] = value
        return found

    def note_on(self, freq: float, velocity: float = 1.0) -> None:
        """Starts a note. Equivalent to STK's Instrmnt::noteOn.

        With ``polyphony=1`` and a note held, moves that note to ``freq`` instead
        (legato; its velocity stays).

        Args:
            freq: Pitch in Hz, above 0. Pitches above half the sample rate (the
                highest the stream can play) are clamped to it.
            velocity: Loudness, 0 to 1 (clamped).

        Raises:
            ValueError: ``freq`` is not a positive, finite number, or ``velocity``
                is not finite.
        """
        self._note_on_at(0.0, freq, velocity)

    def _note_on_at(self, at: float, freq: float, velocity: float) -> None:
        """``note_on`` on sample ``at`` of the stream clock (``_events.sample_time``); 0 is now."""
        freq = float(freq)
        if not (math.isfinite(freq) and freq > 0.0):
            raise ValueError(f"freq must be a positive number of Hz, got {freq}")
        velocity = float(velocity)
        if not math.isfinite(velocity):
            raise ValueError(f"velocity must be a finite number, 0 to 1, got {velocity}")
        freq = min(freq, 0.5 * _shared.block[_shared.H_SR])  # above Nyquist: Nyquist
        self._push(EV_NOTE_ON, freq, min(max(velocity, 0.0), 1.0), float(at))

    def note_off(self, freq: float | None = None, velocity: float = 0.0) -> None:
        """Releases held notes. Equivalent to STK's Instrmnt::noteOff.

        Args:
            freq: Release the held notes at this pitch (the value given to
                ``note_on``, matched within a quarter semitone); None releases every
                held note. A pitch that is not held does nothing. With
                ``polyphony=1`` only the latest pitch is held: there is no note stack,
                so releasing it is silence even if an earlier key is still down.
            velocity: Release velocity, accepted for STK parity and unused for now.
        """
        self._note_off_at(0.0, freq, velocity)

    def _note_off_at(self, at: float, freq: float | None, velocity: float = 0.0) -> None:
        """``note_off`` on sample ``at`` of the stream clock; 0 is now."""
        if freq is None:
            freq = 0.0  # the queue's "every held note"
        else:
            freq = float(freq)
            if not (math.isfinite(freq) and freq > 0.0):
                return
            freq = min(freq, 0.5 * _shared.block[_shared.H_SR])  # as note_on stored it
        self._push(EV_NOTE_OFF, freq, float(velocity), float(at))

    def _push(self, kind: int, a: float, b: float, at: float) -> None:
        """Queues an event for the audio thread, waiting while the queue is full.

        ``at`` is a sample of the stream clock (``_events.sample_time``), 0 for "now", at
        most ``MAX_AHEAD_S`` ahead: the schedule holds ``SCHED_CAP`` future events.
        """
        block = _shared.block
        if not math.isfinite(at):
            raise ValueError(f"at must be a finite sample time, got {at}")
        if at - block[_shared.H_FRAMES] > MAX_AHEAD_S * block[_shared.H_SR]:
            raise ValueError(f"at is more than {MAX_AHEAD_S:g} s ahead of the stream clock")
        instrument = float(self._slot + MAX_INSTR * self._gen)
        deadline = None
        while not self._push_event(block, instrument, float(kind), a, b, at):
            engine = sys.modules.get("kiln.sound._engine")
            if engine is None or not engine.is_running():
                raise RuntimeError(
                    f"{_shared.EVENT_CAP} notes are waiting and no audio stream is playing"
                    " them: start the stream, or render offline (kiln.sound.offline.render)"
                )
            if deadline is None:
                deadline = time.monotonic() + _QUEUE_WAIT_S
            elif time.monotonic() > deadline:
                raise RuntimeError("the audio thread stopped draining the note queue")
            time.sleep(0.001)
        _shared.publish()

    def control_change(self, name: str, value: float) -> None:
        """Sets a named control; the sound glides to it over about 5 ms.

        Equivalent to STK's Instrmnt::controlChange, with names instead of MIDI
        numbers. ``synth.control_change("cutoff", 800)`` is ``synth.cutoff = 800``.

        Args:
            name: A control of this instrument, such as ``"cutoff"`` or ``"volume"``.
            value: The new value, clamped to the control's range.

        Raises:
            ValueError: ``name`` is not a control of this instrument, or ``value`` is NaN.
        """
        control = self._controls().get(name)
        if control is None:
            known = ", ".join(sorted(self._controls()))
            raise ValueError(f"{type(self).__name__} has no control {name!r}; it has {known}")
        value = float(value)
        if math.isnan(value):
            raise ValueError(f"{name} cannot be NaN")
        _shared.block[_shared.param(self._slot, control.index)] = min(
            max(value, control.low), control.high
        )
        _shared.publish()

    def __del__(self) -> None:
        slot = getattr(self, "_slot", None)
        if slot is not None:
            self._slot = None
            _shared.free_slot(slot)


class Synth(Instrument):
    """A simple subtractive synth: detuned saws through a low-pass filter.

    Kiln-specific, no oF equivalent (STK's subtractive instruments, such as
    Moog, are the closest). Four slightly detuned sawtooth waves make a thick,
    buzzy tone; a low-pass filter at ``cutoff`` darkens it; a gate envelope
    (5 ms attack, 30 ms release) shapes each note.

        synth = kiln.Synth()
        synth.note_on(220)
        synth.cutoff = 800.0   # darker, glided over about 5 ms
        synth.note_off()

    Attributes:
        cutoff: Low-pass cutoff in Hz, 20 to 20000 (default 2000).
        volume: Output level, 0 to 1 (default 0.5).
    """

    _KIND = KIND_SAW

    cutoff = _Control(P_CTRL + 0, 2000.0, 20.0, 20000.0, "Low-pass cutoff in Hz, 20 to 20000.")


def _check_polyphony(value) -> int:
    polyphony = int(value)
    if polyphony != value or not 1 <= polyphony <= MAX_VOICES:
        raise ValueError(f"polyphony must be a whole number from 1 to {MAX_VOICES}, got {value}")
    return polyphony
