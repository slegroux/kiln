"""Instruments: play notes and turn knobs from Python, while compiled code makes the sound."""

import math

from kiln.sound import _shared
from kiln.sound._shared import (
    KIND_SAW,
    P_ACTIVE,
    P_CTRL,
    P_FREQ,
    P_GATE,
    P_KIND,
    P_NOTE_SEQ,
    P_VELOCITY,
    P_VOLUME,
)
from kiln.sound.stream import _ensure_output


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

    This first engine is monophonic: one note at a time. A ``note_on`` while a
    note is held glides to the new pitch; after a ``note_off`` it starts fresh.
    Notes are "latest write wins": a ``note_off`` and ``note_on`` in the same
    5 ms buffer sound as one held note.

    Attributes:
        volume: Output level, 0 to 1 (default 0.5).
    """

    _KIND: int | None = None

    volume = _Control(P_VOLUME, 0.5, 0.0, 1.0, "Output level, 0 to 1.")

    def __init__(self) -> None:
        if self._KIND is None:
            raise TypeError("Instrument is a base class; create a Synth (or another subclass)")
        _shared.require_sound_extra()
        self._slot = None
        slot = _shared.alloc_slot()
        block = _shared.block
        start = _shared.param(slot, 0)
        block[start : start + _shared.PARAM_W] = 0.0
        block[start + P_KIND] = self._KIND
        for control in self._controls().values():
            block[start + control.index] = control.default
        block[start + P_ACTIVE] = 1.0
        _shared.publish()
        self._slot = slot
        self._note: float | None = None
        _ensure_output()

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

        Args:
            freq: Pitch in Hz, above 0. Pitches above half the sample rate (the
                highest the stream can play) are clamped to it.
            velocity: Loudness, 0 to 1 (clamped).

        Raises:
            ValueError: ``freq`` is not a positive, finite number, or ``velocity``
                is not finite.
        """
        freq = float(freq)
        if not (math.isfinite(freq) and freq > 0.0):
            raise ValueError(f"freq must be a positive number of Hz, got {freq}")
        velocity = float(velocity)
        if not math.isfinite(velocity):
            raise ValueError(f"velocity must be a finite number, 0 to 1, got {velocity}")
        velocity = min(max(velocity, 0.0), 1.0)
        block = _shared.block
        nyquist = 0.5 * block[_shared.H_SR]
        block[_shared.param(self._slot, P_FREQ)] = min(freq, nyquist)
        block[_shared.param(self._slot, P_VELOCITY)] = velocity
        block[_shared.param(self._slot, P_GATE)] = 1.0
        block[_shared.param(self._slot, P_NOTE_SEQ)] = _shared.publish()
        self._note = freq

    def note_off(self, freq: float | None = None, velocity: float = 0.0) -> None:
        """Releases the note. Equivalent to STK's Instrmnt::noteOff.

        Args:
            freq: Release only if this is the note playing; None releases whatever plays.
            velocity: Release velocity, accepted for STK parity and unused for now.
        """
        if freq is not None and float(freq) != self._note:
            return
        block = _shared.block
        block[_shared.param(self._slot, P_GATE)] = 0.0
        block[_shared.param(self._slot, P_NOTE_SEQ)] = _shared.publish()
        self._note = None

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
