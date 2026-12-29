"""Instruments: play notes and turn knobs from Python, while compiled code makes the sound."""

import itertools
import math
import sys
import threading
import warnings
import weakref
from collections.abc import Sequence
from typing import Any

from kiln import _state
from kiln.midi import MidiInput
from kiln.sound import _shared, effects
from kiln.sound._bind import Bindable
from kiln.sound._shared import (
    A_AMP_SOURCE,
    A_ATTACK,
    A_BEND,
    A_CUTOFF,
    A_DECAY,
    A_DETUNE,
    A_DRIFT,
    A_DRIVE,
    A_ENV_MODEL,
    A_FILTER_ATTACK,
    A_FILTER_DECAY,
    A_FILTER_ENV_AMOUNT,
    A_FILTER_ENV_TO_OSC1,
    A_FILTER_ENV_TO_PWM,
    A_FILTER_RELEASE,
    A_FILTER_SUSTAIN,
    A_FILTER_TYPE,
    A_GLIDE,
    A_HIGHPASS,
    A_KEYTRACK,
    A_LFO_DELAY,
    A_LFO_MODE,
    A_LFO_RATE,
    A_LFO_SHAPE,
    A_LFO_TO_CUTOFF,
    A_LFO_TO_PITCH,
    A_LFO_TO_PWM,
    A_NOISE_COLOR,
    A_NOISE_LEVEL,
    A_OSC1_LEVEL,
    A_OSC1_MODEL,
    A_OSC1_OCTAVE,
    A_OSC1_WAVE,
    A_OSC2_LEVEL,
    A_OSC2_OCTAVE,
    A_OSC2_TO_CUTOFF,
    A_OSC2_TO_OSC1,
    A_OSC2_TO_PWM,
    A_OSC2_WAVE,
    A_OSC3_DETUNE,
    A_OSC3_LEVEL,
    A_OSC3_OCTAVE,
    A_OSC3_TO_CUTOFF,
    A_OSC3_TO_PITCH,
    A_OSC3_TRACK,
    A_OSC3_WAVE,
    A_PITCH_ENV_AMOUNT,
    A_PLUCK_BRIGHTNESS,
    A_PLUCK_DECAY,
    A_PULSE_WIDTH,
    A_RELEASE,
    A_RESONANCE,
    A_SUB_LEVEL,
    A_SUSTAIN,
    A_SYNC,
    A_TOLERANCE,
    A_UNISON,
    A_UNISON_DETUNE,
    A_UNISON_SPREAD,
    EV_CONTROL,
    EV_NOTE_OFF,
    EV_NOTE_ON,
    KIND_ANALOG,
    KIND_BANK,
    KIND_CROWD,
    KIND_SFX,
    MAX_INSTR,
    P_ACTIVE,
    P_CTRL,
    P_GEN,
    P_KIND,
    P_PAN,
    P_POLYPHONY,
    P_VOLUME,
    SFX_ARP,
    SFX_ARP_TIME,
    SFX_ATTACK,
    SFX_CUTOFF,
    SFX_CUTOFF_SWEEP,
    SFX_DECAY,
    SFX_DELTA_SLIDE,
    SFX_HP_CUTOFF,
    SFX_HP_SWEEP,
    SFX_MIN_FREQ,
    SFX_PHASER_DELAY,
    SFX_PHASER_SWEEP,
    SFX_PULSE_WIDTH,
    SFX_PULSE_WIDTH_SWEEP,
    SFX_PUNCH,
    SFX_REPEAT,
    SFX_RESONANCE,
    SFX_SLIDE,
    SFX_SUSTAIN,
    SFX_TUNE,
    SFX_VIBRATO_DEPTH,
    SFX_VIBRATO_RATE,
    SFX_WAVE,
    SOUNDING_PER_INSTRUMENT,
    UNISON_MAX,
)
from kiln.sound.stream import _ensure_output, _preload_output

_generations = itertools.count(1)  # P_GEN values: never reused, so stale events are recognised
_DROPPED = -1.0  # the id of an event the full queue dropped: no note, and 0 would mean "any"
_dropping = False  # a live push found the queue full; the next one that fits ends the outage
MAX_AHEAD_S = 10.0  # how far ahead of the stream clock an event may be scheduled
_STARTED_CAP = 256  # the started notes a Synth remembers for a freq-only release

# Synth's named options, in the kernel's numbering (dsp.osc, dsp.filter, dsp.lfo).
WAVES = ("sine", "triangle", "saw", "pulse", "tri_saw", "reverse_saw")
WAVE_MIX = 64  # dsp.osc.MIX: a mixed wave is stored as WAVE_MIX + a bitmask of its shapes
FILTERS = ("lp", "bp", "hp", "ladder", "notch", "lp24", "ir3109")
AMP_SOURCES = ("amp", "filter", "gate")  # _kernel's amp_source numbering
LFO_SHAPES = ("sine", "triangle", "saw", "square", "sample_hold")
LFO_MODES = ("key", "free")  # _kernel's lfo_mode numbering
OSC1_MODELS = ("vco", "dco")  # _kernel's osc1_model numbering
ENV_MODELS = ("analog", "juno")  # _kernel's env_model numbering
SFX_WAVES = ("square", "saw", "sine", "noise")  # dsp.sfxr's numbering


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

    def __get__(self, instrument, owner=None) -> Any:  # the control, or its value
        if instrument is None:
            return self
        return float(_shared.block[_shared.param(instrument._slot, self.index)])

    def __set__(self, instrument, value: float | str | None) -> None:
        instrument.control_change(self.name, value)

    def number(self, value) -> float:
        """The number stored for ``value``. Raises ValueError for NaN."""
        value = float(value)
        if math.isnan(value):
            raise ValueError(f"{self.name} cannot be NaN")
        return value

    def writes(self, value: float) -> list[tuple[int, float]]:
        """The (parameter index, number) pairs a write of ``value`` stores."""
        return [(self.index, value)]


class _Choice(_Control):
    """A control that picks one of a few named options; it reads back as the name."""

    def __init__(self, index: int, choices: tuple[str, ...], default: str, doc: str) -> None:
        super().__init__(index, float(choices.index(default)), 0.0, len(choices) - 1.0, doc)
        self.choices = choices

    def __get__(self, instrument, owner=None) -> Any:  # the control, or its value
        if instrument is None:
            return self
        return self.choices[int(super().__get__(instrument, owner))]

    def number(self, value) -> float:
        """The option's index in the kernel's numbering, from its name (names only)."""
        if not isinstance(value, str) or value not in self.choices:
            raise ValueError(f"{self.name} is one of {', '.join(self.choices)}; got {value!r}")
        return float(self.choices.index(value))


class _Wave(_Choice):
    """A waveform: one of ``WAVES``, or a mix of them joined by ``+`` (``"saw+pulse"``).

    One shape is stored as its index, as a ``_Choice`` stores it; a mix as ``WAVE_MIX``
    plus a bitmask of its shapes. A mix reads back with its shapes in ``WAVES`` order
    (``"pulse+saw"`` reads ``"saw+pulse"``). A ``choice`` Parameter can bind it to
    shapes and mixes.
    """

    def __init__(self, index: int, default: str, doc: str) -> None:
        super().__init__(index, WAVES, default, doc)
        self.high = WAVE_MIX + (1 << len(WAVES)) - 1.0

    def __get__(self, instrument, owner=None) -> Any:  # the control, or its value
        if instrument is None:
            return self
        number = int(_Control.__get__(self, instrument, owner))
        if number < WAVE_MIX:
            return WAVES[number]
        bits = number - WAVE_MIX
        return "+".join(name for i, name in enumerate(WAVES) if bits >> i & 1)

    def number(self, value) -> float:
        """The kernel's number for a shape or a ``+``-joined mix of shapes."""
        if not isinstance(value, str):
            raise ValueError(f"{self.name} is a waveform name, such as 'saw+pulse'; got {value!r}")
        names = {name.strip() for name in value.split("+")}
        unknown = sorted(names - set(WAVES))
        if unknown:
            got = ", ".join(map(repr, unknown))
            raise ValueError(f"{self.name} mixes {', '.join(WAVES)} with '+'; got {got}")
        if {"saw", "reverse_saw"} <= names:
            raise ValueError(f"{self.name}: 'saw' and 'reverse_saw' cancel each other out")
        if len(names) == 1:
            return float(WAVES.index(names.pop()))
        return float(WAVE_MIX + sum(1 << WAVES.index(name) for name in names))


class _Switch(_Control):
    """An on/off control; it reads back as a bool and switches at the next buffer."""

    def __get__(self, instrument, owner=None) -> Any:  # the control, or its value
        if instrument is None:
            return self
        return super().__get__(instrument, owner) >= 0.5

    def number(self, value) -> float:
        """1 for True, 0 for False (bools only)."""
        if not isinstance(value, bool):
            raise ValueError(f"{self.name} is True or False; got {value!r}")
        return 1.0 if value else 0.0


class _Highpass(_Control):
    """A cutoff in Hz that can be off: reads back as None when off (stored as 0)."""

    def __get__(self, instrument, owner=None) -> Any:  # the control, or its value
        if instrument is None:
            return self
        value = super().__get__(instrument, owner)
        return None if value <= 0.0 else value

    def number(self, value) -> float:
        """0 for None (off); else Hz, at least 20. Raises ValueError for NaN or below 0."""
        if value is None:
            return 0.0
        if isinstance(value, bool):
            raise ValueError(f"{self.name} is a cutoff in Hz, or None for off; got {value!r}")
        value = super().number(value)
        if value < 0.0:
            raise ValueError(f"{self.name} is a cutoff in Hz, or None for off; got {value!r}")
        return 0.0 if value == 0.0 else max(value, 20.0)


class _Octave(_Control):
    """A whole number of octaves, -2 to 2 (clamped), as a footage switch: 0 is 8'."""

    def __init__(self, index: int, doc: str) -> None:
        super().__init__(index, 0.0, -2.0, 2.0, doc)

    def __get__(self, instrument, owner=None) -> Any:  # the control, or its value
        if instrument is None:
            return self
        return int(super().__get__(instrument, owner))

    def number(self, value) -> float:
        """The octave as a float; raises ValueError for a fraction, NaN or a bool."""
        if isinstance(value, bool) or not float(value).is_integer():
            raise ValueError(f"{self.name} is a whole number of octaves, -2 to 2; got {value!r}")
        return float(value)


class _Copies(_Control):
    """A whole number of unison copies, 1 to ``UNISON_MAX`` (clamped)."""

    def __get__(self, instrument, owner=None) -> Any:  # the control, or its value
        if instrument is None:
            return self
        return int(super().__get__(instrument, owner))

    def number(self, value) -> float:
        """The count as a float; raises ValueError for a fraction, NaN or a bool."""
        if isinstance(value, bool) or not float(value).is_integer():
            raise ValueError(f"{self.name} is a whole number, 1 to {UNISON_MAX}; got {value!r}")
        return float(value)


# Every live Instrument, so a run's end can release what a sketch left held.
_live: weakref.WeakSet = weakref.WeakSet()


def _release_all() -> None:
    """Releases every held note of every live instrument: a run has ended.

    A note held in ``setup`` with no ``note_off`` would otherwise sound on while the
    app object outlives ``kiln.run`` (a REPL, a notebook). The release uses each
    instrument's own envelope, so drums, Sfx and Pluck end as they normally do. It never
    waits: an instrument whose event queue is full is skipped (with no stream to drain
    it nothing is playing it; with one, the run end must not block the window closing).
    """
    block = _shared.block
    for instrument in list(_live):
        event = float(instrument._slot + MAX_INSTR * instrument._gen)
        instrument._push_event(block, event, float(EV_NOTE_OFF), 0.0, 0.0, 0.0)
        if isinstance(instrument, Synth):  # a pitch bend left by Synth.play
            block[_shared.param(instrument._slot, P_CTRL + A_BEND)] = 0.0
    _shared.publish()


_release_all._reset_order = 0  # type: ignore[attr-defined]  (before the sequencers stop)


def _warn_dropping() -> None:
    """Warns that notes are being dropped, at the first frame outside Kiln.

    Not through the warnings registry of that line: the default filter would show only the
    first outage of the run, and the caller keeps one warning to an outage itself.
    """
    frame = sys._getframe(1)
    while frame.f_back is not None and frame.f_code.co_filename.startswith(_state._INSIDE):
        frame = frame.f_back
    warnings.warn_explicit(
        f"the audio thread is {_shared.EVENT_CAP} notes behind, so notes are dropped until"
        " it catches up",
        RuntimeWarning,
        frame.f_code.co_filename,
        frame.f_lineno or 0,
        registry=None,
    )


class Instrument(Bindable):
    """Something you play with notes and shape with named controls.

    Subclasses (``Synth``) choose the sound; this base class carries what every
    instrument shares: ``note_on``, ``note_off``, ``control_change`` and the
    ``volume`` control.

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

    A voice budget keeps the sound from overrunning the audio thread: at most
    16 voices sound per instrument (held notes and fading release tails
    together; ``polyphony`` is clamped to 16) and at most 24 synth voices' worth
    across all instruments (a drum hit costs a fraction of one). Past that, the
    quietest release tail, else the oldest held note, fades out within 5 ms
    (less than one voice over, as drums make it, is let be), and a burst of new
    synth notes beyond the total waits one buffer (about 5 ms) for room; drum
    hits never wait. A release tail stops once it falls below -90 dBFS. Both caps
    weigh a Synth voice by what it costs to render: 1 plain, more with osc3 on, sync
    or audio-rate modulation (about 1.15 to 1.9). A ``unison`` note is its copies
    together: it starts, is stolen and fades as one note, never in part.

    Args:
        polyphony: How many notes it holds at once, 1 to 16, 8 by default (more is clamped to
            16). 1 is mono legato.

    Attributes:
        volume: Output level, 0 to 1 (default 0.5).
        pan: Stereo position, -1 (left) to 1 (right), default 0 (centre). Equal
            power: a sound panned to one side is as loud as in the centre.
        polyphony: How many notes it holds at once, 1 to 16; changing it applies
            from the next note. It reads back what was set, but a ``Synth`` holds at
            most ``16 // cost`` notes, a note's cost counting its ``unison`` copies and
            their weight (1 plain, about 1.15 to 1.9 with osc3, sync or modulation):
            ``unison=8`` holds 2 notes, a Poly-Mod patch 9. A note past that releases
            the oldest held note, which rings out its release.
        fx: This instrument's effects, in order (a list of ``Effect``; empty by
            default). Assign a new list to change them: effects that leave fade out
            and new ones fade in, over 20 ms, so it never clicks.
            ``kiln.master.fx`` processes every instrument.

    See also: ``Synth``, ``Effect``, ``Master``.
    """

    _KIND: int | None = None
    # Synth.map's learning, while it waits for a setting and a controller to pair: [input,
    # setting or None, controller or None]. None when not learning (always, but on a Synth).
    _learning: list | None = None
    # The instrument's row in the shared block: unset until __init__ allocates it, None
    # once __del__ frees it; every read is in between.
    _slot: int

    volume = _Control(P_VOLUME, 0.5, 0.0, 1.0, "Output level, 0 to 1.")
    # pan alone has its own reference entry, so it alone carries an attribute docstring:
    # griffe cannot read the text a _Control stores in its __doc__.
    pan = _Control(P_PAN, 0.0, -1.0, 1.0, "Stereo position, -1 (left) to 1 (right).")
    """Stereo position, -1 (left) to 1 (right); 0 is the centre.

    Equal power: a sound panned to one side is as loud as in the centre. A write glides
    over about 5 ms, so panning every frame never clicks.
    """

    def __init__(self, polyphony: int = 8) -> None:  # 8 is _shared.DEFAULT_POLYPHONY
        if self._KIND is None:
            raise TypeError("Instrument is a base class; create a Synth (or another subclass)")
        self._slot = None  # pyright: ignore[reportAttributeAccessIssue]  (see _slot)
        self._fx: list = []
        polyphony = _check_polyphony(polyphony)
        _preload_output()
        _shared.require_sound_extra()
        from kiln.sound import _fntable
        from kiln.sound._atomics import publish
        from kiln.sound._events import push_event

        _fntable.install_builtin()  # every effect, the bank and the crowd, before a click needs one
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
        effects._clear_chain(slot)
        publish(block, start + P_ACTIVE, 1.0)
        _shared.publish()
        self._slot = slot
        _live.add(self)
        if _release_all not in _state.reset_hooks:
            _state.reset_hooks.append(_release_all)
        _ensure_output()

    @property
    def polyphony(self) -> int:
        """How many notes the instrument holds at once, 1 to 16 (clamped); 1 is mono legato."""
        return int(_shared.block[_shared.param(self._slot, P_POLYPHONY)])

    @polyphony.setter
    def polyphony(self, value: int) -> None:
        _shared.block[_shared.param(self._slot, P_POLYPHONY)] = _check_polyphony(value)

    @property
    def fx(self) -> list:
        """This instrument's effects, in order (a copy: assign a list to change them)."""
        return list(self._fx)

    @fx.setter
    def fx(self, effects_list) -> None:
        self._fx = effects._set_chain(self._slot, effects_list)

    @classmethod
    def _controls(cls) -> dict[str, _Control]:
        found: dict[str, _Control] = {}
        for klass in reversed(cls.__mro__):
            for name, value in vars(klass).items():
                if isinstance(value, _Control):
                    found[name] = value
        return found

    def note_on(self, freq: float, velocity: float = 1.0) -> None:
        """Starts a note.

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
        if isinstance(freq, str):
            raise ValueError(
                f"freq is a pitch in Hz, got {freq!r}; for a note's name write "
                f"note_on(kiln.note_to_freq({freq!r}))"
            )
        self._note_on_at(0.0, freq, velocity)

    def _note_on_at(self, at: float, freq: float, velocity: float) -> float:
        """``note_on`` on sample ``at`` of the stream clock (``_events.sample_time``); 0 is now.

        Returns the note, for ``_note_off_at`` to release it alone; ``_DROPPED`` for a note
        the full queue dropped, which never sounded and which no release takes for another.
        """
        freq = float(freq)
        if not (math.isfinite(freq) and freq > 0.0):
            raise ValueError(f"freq must be a positive number of Hz, got {freq}")
        velocity = float(velocity)
        if not math.isfinite(velocity):
            raise ValueError(f"velocity must be a finite number, 0 to 1, got {velocity}")
        freq = min(freq, 0.5 * _shared.block[_shared.H_SR])  # above Nyquist: Nyquist
        return self._push(EV_NOTE_ON, freq, min(max(velocity, 0.0), 1.0), float(at))

    def note_off(self, freq: float | None = None, velocity: float = 0.0) -> None:
        """Releases held notes.

        Args:
            freq: Release the held notes at this pitch (the value given to
                ``note_on``, matched within a quarter semitone); None releases every
                held note. A pitch that is not held does nothing. With
                ``polyphony=1`` only the latest pitch is held: there is no note stack,
                so releasing it is silence even if an earlier key is still down.
            velocity: Release velocity, accepted for MIDI compatibility; the voices ignore it.
        """
        self._note_off_at(0.0, freq)

    def _note_off_at(self, at: float, freq: float | None, note: float = 0.0) -> None:
        """``note_off`` on sample ``at`` of the stream clock; 0 is now.

        A ``note`` from ``_note_on_at`` releases that note only, not a later one at
        ``freq`` that took over the instrument; 0 releases any; ``_DROPPED`` releases nothing.
        """
        if note == _DROPPED:
            return
        if freq is None:
            freq = 0.0  # the queue's "every held note"
        else:
            freq = float(freq)
            if not (math.isfinite(freq) and freq > 0.0):
                return
            freq = min(freq, 0.5 * _shared.block[_shared.H_SR])  # as note_on stored it
        self._push(EV_NOTE_OFF, freq, float(note), float(at))

    def _push(self, kind: int, a: float, b: float, at: float) -> float:
        """Queues an event for the audio thread; returns the event's id (its queue index + 1).

        ``at`` is a sample of the stream clock (``_events.sample_time``), 0 for "now", at
        most ``MAX_AHEAD_S`` ahead: the schedule holds ``SCHED_CAP`` future events.
        Never waits: the callback drains 16 buffers' worth of a full queue in 85 ms, so a
        push that finds it full faces an audio thread that is behind, such as a device
        being reopened. With a stream running it drops the event, counts it
        (``H_QUEUE_DROPPED``) and warns once for the outage, returning ``_DROPPED``: a burst of more
        than ``EVENT_CAP`` waiting events loses its tail. With no stream it raises, since
        nothing will drain it.
        """
        global _dropping
        block = _shared.block
        if not math.isfinite(at):
            raise ValueError(f"at must be a finite sample time, got {at}")
        if at - block[_shared.H_FRAMES] > MAX_AHEAD_S * block[_shared.H_SR]:
            raise ValueError(f"at is more than {MAX_AHEAD_S:g} s ahead of the stream clock")
        instrument = float(self._slot + MAX_INSTR * self._gen)
        event_id = self._push_event(block, instrument, float(kind), a, b, at)
        if not event_id:
            if not _shared.engine_running():
                raise RuntimeError(
                    f"{_shared.EVENT_CAP} notes are waiting and no audio stream is playing"
                    " them: start the stream, or render offline (kiln.sound.offline.render)"
                )
            block[_shared.H_QUEUE_DROPPED] += 1.0
            if not _dropping:
                _dropping = True
                _warn_dropping()
            return _DROPPED
        _dropping = False
        _shared.publish()
        return event_id

    def control_change(self, name: str, value: float | str | None) -> None:
        """Sets a named control; the sound glides to it over about 5 ms.

        Controls are named, not numbered. ``synth.control_change("cutoff", 800)`` is
        ``synth.cutoff = 800``.

        Args:
            name: A control of this instrument, such as ``"cutoff"`` or ``"volume"``.
            value: The new value, clamped to the control's range (or an option's name).

        Raises:
            ValueError: ``name`` is not a control of this instrument, or ``value`` is NaN.
        """
        control, value = self._checked_control(name, value)
        for index, number in control.writes(value):
            _shared.block[_shared.param(self._slot, index)] = number
        _shared.publish()
        if self._learning is not None and self._learning[1] is None:
            self._learning[1] = name  # the first setting written; map(input, name) fixed it
            self._learn()

    def _learn(self) -> None:
        """Binds the setting and the controller ``Synth.map`` is learning, once both are known."""

    def _control(self, name: str) -> _Control:
        control = self._controls().get(name)
        if control is None:
            known = ", ".join(sorted(self._controls()))
            raise ValueError(f"{type(self).__name__} has no control {name!r}; it has {known}")
        return control

    def _checked_control(self, name: str, value) -> "tuple[_Control, float]":
        """The control called ``name`` and ``value`` clamped to its range, as stored."""
        control = self._control(name)
        value = control.number(value)
        return control, min(max(value, control.low), control.high)

    def _bound_form(self, name: str) -> str:
        """``"choice"``, ``"switch"`` or ``"number"``: the Parameter kind ``name`` can follow."""
        control = self._control(name)
        if isinstance(control, _Choice):
            return "choice"
        return "switch" if isinstance(control, _Switch) else "number"

    def _bound_options(self, name: str) -> tuple:
        control = self._control(name)
        assert isinstance(control, _Choice)  # asked only of a choice control (_bound_form)
        return control.choices

    def _bound_accepts(self, name: str, option: str) -> bool:
        control = self._control(name)
        if not isinstance(control, _Wave):
            return super()._bound_accepts(name, option)
        try:  # a shape or a valid mix of shapes
            control.number(option)
        except ValueError:
            return False
        return True

    def _bound_write(self, name: str, value) -> None:
        self.control_change(name, value)

    def _control_at(self, at: float, name: str, value: float) -> None:
        """``control_change`` on sample ``at`` of the stream clock; 0 is the next buffer."""
        control, value = self._checked_control(name, value)
        for index, number in control.writes(value):
            self._push(EV_CONTROL, float(index), number, float(at))

    def __del__(self) -> None:
        slot = getattr(self, "_slot", None)
        if slot is not None and _shared is not None:  # None at interpreter exit
            self._slot = None  # pyright: ignore[reportAttributeAccessIssue]  (see _slot)
            self._unbind_all()
            effects._clear_chain(slot)
            for effect in self._fx:
                effect._owner = None
            _shared.free_slot(slot)


class Synth(Instrument):
    """A classic analog synth voice: three oscillators, a resonant filter, two envelopes, an LFO.

    Built the way a Minimoog or a Prophet is, from virtual-analog models (see
    ``kiln.sound.dsp``):

        osc1, osc2, osc3, sub, noise -> mixer -> drive -> filter -> amp

    Three band-limited oscillators, a square sub-oscillator an octave below osc1 and noise
    are mixed and driven into a resonant filter, 24 dB low-pass or 12 dB state-variable,
    after an optional ``highpass``. An amp envelope shapes each note's loudness, a filter
    envelope moves the cutoff (and, with ``pitch_env_amount``, the pitch), and an LFO
    wobbles pitch, cutoff or pulse width. Osc1 can be hard-synced to osc2, and osc2, osc3
    and the filter envelope can modulate pitch, pulse width and cutoff at audio rate.

        synth = kiln.Synth()
        synth.filter_type = "ladder"
        synth.cutoff = 800.0          # darker, glided over about 5 ms
        synth.resonance = 0.7         # a whistling peak at the cutoff
        synth.note_on(110)
        synth.note_off()

    Every attribute below is a control: set it at any time, or use
    ``control_change(name, value)``. Numbers outside a range are clamped.

    Attributes:
        osc1_wave: Oscillator 1 waveform (default "saw"): "sine", "triangle", "saw" (a
            ramp up, then a drop), "pulse", "tri_saw" (the Minimoog's triangle-sawtooth:
            the triangle and the saw summed and halved, a "shark fin") or "reverse_saw"
            (a ramp down, then a jump: the saw upside down, the same harmonics). Or a mix
            of them joined by "+", such as "saw+pulse" (a Juno-60's or a Prophet-5's
            mixed waves): each shape at full level, the sum divided by the square root
            of their count (equal power), so a mix is about as loud as one shape (within
            3 dB). In a mix the pulse is high at the top of the saw's ramp, as an analog
            core makes it, so "saw+pulse" adds up rather than cancelling. Mixes read back
            in the order above; "saw+reverse_saw" raises ValueError (they cancel).
        osc2_wave: Oscillator 2 waveform, the same choices (default "saw").
        osc3_wave: Oscillator 3 waveform, the same choices (default "saw").
        detune: Oscillator 2's pitch above oscillator 1, cents, -1200 to 1200
            (default 7: a slow, thick beating; 700 is a fifth, 1200 an octave).
        osc3_detune: Oscillator 3's pitch above oscillator 1, cents, -1200 to 1200
            (default 0). With ``osc3_track`` False it moves osc3's free rate instead.
        osc3_track: Whether oscillator 3 follows the note (default True). False is the
            Minimoog's oscillator 3 with keyboard control off: osc3 ignores the note, the
            glide and the pitch modulation, and runs at 2 Hz times
            ``2 ** (osc3_octave + osc3_detune / 1200)``, 0.25 to 16 Hz, the same for every
            note: a slow wobble in the mixer, at a low ``osc3_level``.
        osc1_octave: Oscillator 1 shifted by whole octaves, -2 to 2 (default 0), like a
            footage switch: -2 is 32', -1 16', 0 8', 1 4', 2 2'. The sub-oscillator
            follows it. A fraction raises ValueError; beyond the range is clamped.
        osc2_octave: Oscillator 2 shifted by whole octaves, -2 to 2 (default 0).
        osc3_octave: Oscillator 3 shifted by whole octaves, -2 to 2 (default 0).
        pulse_width: Duty cycle of the "pulse" waveform, 0.05 to 0.95 (default 0.5:
            square), for every oscillator playing a pulse.
        drift: How far each oscillator wanders off pitch, cents, 0 to 50 (default 3).
        osc1_level: Oscillator 1 in the mixer, 0 to 1 (default 1).
        osc2_level: Oscillator 2 in the mixer, 0 to 1 (default 0.7).
        osc3_level: Oscillator 3 in the mixer, 0 to 1 (default 0: off, and it costs nothing).
        sub_level: Square sub-oscillator one octave below oscillator 1, 0 to 1 (default 0).
        noise_level: Noise in the mixer, 0 to 1 (default 0).
        noise_color: "white" (default, hiss) or "pink" (rumble, -3 dB per octave).
        filter_type: "ladder" (default; the Minimoog's 24 dB low-pass, saturating at
            its input), "lp24" (a generic OTA-cascade 24 dB low-pass, as in the
            Prophet-5: the same slope, clean at the input, its resonance limited instead),
            "ir3109" (the Juno-60's VCF: four saturating OTA stages and the BA662
            resonance, whose compensation keeps the bass at full level at every
            resonance; it self-oscillates above about 0.89),
            or the 12 dB state-variable "lp", "bp", "hp" or "notch" (the Oberheim SEM's
            and OB-Xa's modes). Changing it clears the filter's memory.
        highpass: A one-pole (6 dB per octave) high-pass before the filter, cutoff in
            Hz, 20 to 20000, or None (default: off, and it costs nothing), as the
            Juno-60's HPF thins the bass out. 0 also turns it off. Its cutoff glides
            like ``cutoff``; turning it on or off crossfades over 5 ms.
        cutoff: Filter cutoff, Hz, 20 to 20000 (default 2000).
        resonance: Emphasis at the cutoff, 0 to 1 (default 0). The ladder and
            "lp24" whistle on their own (self-oscillate) above about 0.95, "ir3109" above
            about 0.89: at resonance 1, a sine at the cutoff (3% flat for "ir3109"), about
            -22 dBFS at the default volume for all three.
        keytrack: How much the cutoff follows the note, 0 to 1 (default 0; at 1 a note
            an octave up gets a cutoff an octave up, around middle C).
        drive: Filter input level, 0 to 1 (default 0.2): from warm to fuzzy.
        attack: Amp envelope attack, seconds, 0 to 20 (default 0.005).
        decay: Amp envelope decay to the sustain level, seconds, 0 to 20 (default 0.3).
        sustain: Amp level while the note is held, 0 to 1 (default 1). At 0 the
            voice frees itself once it falls silent, so a later `note_off` does nothing.
        release: Amp envelope release after ``note_off``, seconds, 0 to 20 (default 0.15).
        amp_source: What shapes the loudness (default "amp": the amp envelope above).
            "filter": the filter envelope's attack, decay, sustain and release, so the
            amp and the cutoff move together (the Juno-60's shared envelope); the amp
            envelope's settings are then unused. "gate": full level while the note is
            held, opening and closing over 5 ms so it never clicks (an organ). Applies
            at the next buffer.
        filter_attack: Filter envelope attack, seconds, 0 to 20 (default 0.005).
        filter_decay: Filter envelope decay, seconds, 0 to 20 (default 0.4).
        filter_sustain: Filter envelope sustain level, 0 to 1 (default 0.3).
        filter_release: Filter envelope release, seconds, 0 to 20 (default 0.2).
        filter_env_amount: How far the filter envelope moves the cutoff at its peak,
            octaves, -8 to 8 (default 0).
        pitch_env_amount: How far the filter envelope bends the pitch at its peak,
            semitones, -48 to 48 (default 0).
        lfo_rate: LFO speed, Hz, 0.01 to 50 (default 5).
        lfo_shape: "sine" (default), "triangle", "saw", "square" or "sample_hold" (random steps).
        lfo_to_pitch: Vibrato depth, semitones, -24 to 24 (default 0).
        lfo_to_cutoff: Wah depth, octaves, -8 to 8 (default 0).
        lfo_to_pwm: Pulse-width modulation depth, -0.45 to 0.45 (default 0).
        osc1_model: "vco" (default: a free-running oscillator that drifts) or "dco" (the
            Juno-60's digitally controlled oscillator: a divided clock, so no drift on any
            oscillator; a falling ramp, its pulse a comparator on it; the pulse width from
            a square, 0.5, to 0.95, an estimate; the sub a flip-flop on the ramp's resets,
            about +2.5 dB over the saw at full level, an estimate).
        env_model: "analog" (default: dsp.env's RC curves) or "juno" (the Juno-60's
            IR3R01 envelope, on both ADSRs: the attack charges toward 4/3 of its peak,
            so at half its time it is 2/3 of the way up; decay and release are RC
            curves whose time is three time constants; dsp.env cites the sources).
        lfo_mode: "key" (default): each note restarts its own LFO at its note-on. "free":
            the Juno's one LFO, running whether notes play or not, which every voice
            reads in step (a chord's notes wobble together; with "sample_hold", one
            random value for all of them).
        lfo_delay: How long each note's LFO depth takes to fade in after its note-on,
            seconds, 0 to 5 (default 0: at full depth from the start), as the Juno's
            DELAY. Applies to the depths on pitch, cutoff and pulse width.
        glide: Portamento with ``polyphony=1``: how long the pitch takes to slide to a
            note played while another is held, seconds, 0 to 10 (a time constant;
            default 0, with a 5 ms minimum).
        sync: Hard sync (default False): oscillator 1 restarts its cycle whenever
            oscillator 2 starts one, so osc2 sets the pitch and osc1's own pitch (its
            ``osc1_octave``, ``filter_env_to_osc1``, ``osc2_to_osc1``...) sets the
            harmonics: sweep osc1 for the classic sync lead. Band-limited at the reset
            (PolyBLEP and PolyBLAMP, at 8x); osc1 then sounds two 8x samples (about
            5 microseconds) late. The sub-oscillator is not synced.
        osc2_to_osc1: Cross-modulation: oscillator 2's wave bends oscillator 1's pitch at
            audio rate, semitones at full swing, -48 to 48 (default 0). Exponential, as
            an analog expo converter: FM with sidebands at osc1 plus and minus multiples
            of osc2. Osc2 modulates even at ``osc2_level`` 0.
        osc2_to_pwm: Oscillator 2's wave to oscillator 1's pulse width, -0.45 to 0.45
            (default 0), at audio rate (the Prophet-5's Poly-Mod to PW A).
        osc2_to_cutoff: Oscillator 2's wave to the cutoff, octaves at full swing, -8 to 8
            (default 0), at the filter's rate (4x).
        filter_env_to_osc1: The filter envelope to oscillator 1's pitch only, semitones
            at its peak, -48 to 48 (default 0; Poly-Mod's envelope to Freq A, the sync
            sweep). ``pitch_env_amount`` moves every oscillator instead.
        filter_env_to_pwm: The filter envelope to oscillator 1's pulse width, at its
            peak, -0.45 to 0.45 (default 0).
        osc3_to_pitch: Oscillator 3's wave to oscillators 1 and 2's pitch, semitones at
            full swing, -24 to 24 (default 0), exponential: vibrato from a free-running
            osc3 (``osc3_track`` False), FM from a tracking one (the Minimoog's
            modulation mix). Osc3 modulates even at ``osc3_level`` 0.
        osc3_to_cutoff: Oscillator 3's wave to the cutoff, octaves at full swing, -8 to 8
            (default 0), at the filter's rate.
        unison: Copies of each note, 1 to 8 (default 1: off). Each copy is a whole voice,
            detuned by its share of ``unison_detune`` and panned by its share of
            ``unison_spread``; ``note_off`` releases them all, and the voice budget starts,
            steals and fades them as one note. Applies from the next note. A patch with
            osc3 on (or modulating), ``sync`` or ``osc2_to_osc1`` plays at most 4 copies:
            a larger value is kept, and plays as 4 (no error). The copies count against
            the budget, so with ``unison`` 4 an instrument holds 4 notes (16 voices) at
            most, and fewer with costly settings (sync, modulation: see ``polyphony``).
            ``polyphony`` counts notes, not copies; ``polyphony=1`` stays mono and legato,
            all copies sliding together.
        unison_detune: How far apart the copies are, cents from the lowest to the highest,
            0 to 100 (default 20), spread evenly around the note. Live: it glides.
        unison_spread: How far the copies spread across the stereo field, 0 to 1 (default
            0.5): the lowest copy towards the left, the highest towards the right, equal
            power. Live: it glides. The instrument's ``pan`` then moves the whole image,
            as a balance: a hard ``pan`` of -1 or 1 silences the copies spread to the
            other side.
        tolerance: Voice-to-voice variation, as analog voice cards have it, 0 to 1
            (default 0: none). Each of the engine's voice rows has its own fixed offsets,
            the same on every run (so offline renders reproduce): at 1, pitch within +-10
            cents, cutoff within +-1/4 octave and envelope times x0.8 to x1.25, scaled
            by ``tolerance``. Drawn when a note starts: changes apply from the next note.
        volume: Output level, 0 to 1 (default 0.5).

    See also: ``Instrument``, ``sound.PRESETS``, ``MidiInput``.
    See the Synth tutorial.
    """

    _KIND = KIND_ANALOG

    osc1_wave = _Wave(P_CTRL + A_OSC1_WAVE, "saw", "Oscillator 1 waveform.")
    osc2_wave = _Wave(P_CTRL + A_OSC2_WAVE, "saw", "Oscillator 2 waveform.")
    osc3_wave = _Wave(P_CTRL + A_OSC3_WAVE, "saw", "Oscillator 3 waveform.")
    detune = _Control(P_CTRL + A_DETUNE, 7.0, -1200.0, 1200.0, "Oscillator 2 above 1, cents.")
    osc3_detune = _Control(
        P_CTRL + A_OSC3_DETUNE, 0.0, -1200.0, 1200.0, "Oscillator 3 above 1, cents."
    )
    osc3_track = _Switch(P_CTRL + A_OSC3_TRACK, 1.0, 0.0, 1.0, "Oscillator 3 follows the note.")
    osc1_octave = _Octave(P_CTRL + A_OSC1_OCTAVE, "Oscillator 1 octave shift.")
    osc2_octave = _Octave(P_CTRL + A_OSC2_OCTAVE, "Oscillator 2 octave shift.")
    osc3_octave = _Octave(P_CTRL + A_OSC3_OCTAVE, "Oscillator 3 octave shift.")
    pulse_width = _Control(P_CTRL + A_PULSE_WIDTH, 0.5, 0.05, 0.95, "Pulse duty cycle.")
    drift = _Control(P_CTRL + A_DRIFT, 3.0, 0.0, 50.0, "Oscillator drift, cents.")
    osc1_level = _Control(P_CTRL + A_OSC1_LEVEL, 1.0, 0.0, 1.0, "Oscillator 1 level.")
    osc2_level = _Control(P_CTRL + A_OSC2_LEVEL, 0.7, 0.0, 1.0, "Oscillator 2 level.")
    osc3_level = _Control(P_CTRL + A_OSC3_LEVEL, 0.0, 0.0, 1.0, "Oscillator 3 level.")
    sub_level = _Control(P_CTRL + A_SUB_LEVEL, 0.0, 0.0, 1.0, "Sub-oscillator level.")
    noise_level = _Control(P_CTRL + A_NOISE_LEVEL, 0.0, 0.0, 1.0, "Noise level.")
    noise_color = _Choice(P_CTRL + A_NOISE_COLOR, ("white", "pink"), "white", "Noise color.")
    filter_type = _Choice(P_CTRL + A_FILTER_TYPE, FILTERS, "ladder", "Filter type.")
    highpass = _Highpass(P_CTRL + A_HIGHPASS, 0.0, 0.0, 20000.0, "Pre-filter high-pass, Hz.")
    cutoff = _Control(P_CTRL + A_CUTOFF, 2000.0, 20.0, 20000.0, "Filter cutoff, Hz.")
    resonance = _Control(P_CTRL + A_RESONANCE, 0.0, 0.0, 1.0, "Filter resonance.")
    keytrack = _Control(P_CTRL + A_KEYTRACK, 0.0, 0.0, 1.0, "Cutoff follows the note.")
    drive = _Control(P_CTRL + A_DRIVE, 0.2, 0.0, 1.0, "Filter drive.")
    attack = _Control(P_CTRL + A_ATTACK, 0.005, 0.0, 20.0, "Amp attack, seconds.")
    decay = _Control(P_CTRL + A_DECAY, 0.3, 0.0, 20.0, "Amp decay, seconds.")
    sustain = _Control(P_CTRL + A_SUSTAIN, 1.0, 0.0, 1.0, "Amp sustain level.")
    release = _Control(P_CTRL + A_RELEASE, 0.15, 0.0, 20.0, "Amp release, seconds.")
    amp_source = _Choice(P_CTRL + A_AMP_SOURCE, AMP_SOURCES, "amp", "What shapes the loudness.")
    filter_attack = _Control(P_CTRL + A_FILTER_ATTACK, 0.005, 0.0, 20.0, "Filter attack, seconds.")
    filter_decay = _Control(P_CTRL + A_FILTER_DECAY, 0.4, 0.0, 20.0, "Filter decay, seconds.")
    filter_sustain = _Control(P_CTRL + A_FILTER_SUSTAIN, 0.3, 0.0, 1.0, "Filter sustain level.")
    filter_release = _Control(P_CTRL + A_FILTER_RELEASE, 0.2, 0.0, 20.0, "Filter release, seconds.")
    filter_env_amount = _Control(
        P_CTRL + A_FILTER_ENV_AMOUNT, 0.0, -8.0, 8.0, "Filter envelope to cutoff, octaves."
    )
    pitch_env_amount = _Control(
        P_CTRL + A_PITCH_ENV_AMOUNT, 0.0, -48.0, 48.0, "Filter envelope to pitch, semitones."
    )
    lfo_rate = _Control(P_CTRL + A_LFO_RATE, 5.0, 0.01, 50.0, "LFO rate, Hz.")
    lfo_shape = _Choice(P_CTRL + A_LFO_SHAPE, LFO_SHAPES, "sine", "LFO shape.")
    lfo_to_pitch = _Control(P_CTRL + A_LFO_TO_PITCH, 0.0, -24.0, 24.0, "Vibrato, semitones.")
    lfo_to_cutoff = _Control(P_CTRL + A_LFO_TO_CUTOFF, 0.0, -8.0, 8.0, "Wah, octaves.")
    lfo_to_pwm = _Control(P_CTRL + A_LFO_TO_PWM, 0.0, -0.45, 0.45, "Pulse-width modulation.")
    lfo_mode = _Choice(P_CTRL + A_LFO_MODE, LFO_MODES, "key", "LFO per note, or one free LFO.")
    osc1_model = _Choice(P_CTRL + A_OSC1_MODEL, OSC1_MODELS, "vco", "Osc1: a VCO or the Juno DCO.")
    env_model = _Choice(P_CTRL + A_ENV_MODEL, ENV_MODELS, "analog", "The ADSRs' curves.")
    lfo_delay = _Control(P_CTRL + A_LFO_DELAY, 0.0, 0.0, 5.0, "LFO fade-in after a note-on, s.")
    glide = _Control(P_CTRL + A_GLIDE, 0.0, 0.0, 10.0, "Portamento time, seconds.")
    sync = _Switch(P_CTRL + A_SYNC, 0.0, 0.0, 1.0, "Osc1 restarts with osc2's cycle.")
    osc2_to_osc1 = _Control(
        P_CTRL + A_OSC2_TO_OSC1, 0.0, -48.0, 48.0, "Osc2 to osc1's pitch (FM), semitones."
    )
    osc2_to_pwm = _Control(P_CTRL + A_OSC2_TO_PWM, 0.0, -0.45, 0.45, "Osc2 to osc1's pulse width.")
    osc2_to_cutoff = _Control(P_CTRL + A_OSC2_TO_CUTOFF, 0.0, -8.0, 8.0, "Osc2 to cutoff, octaves.")
    filter_env_to_osc1 = _Control(
        P_CTRL + A_FILTER_ENV_TO_OSC1, 0.0, -48.0, 48.0, "Filter envelope to osc1, semitones."
    )
    filter_env_to_pwm = _Control(
        P_CTRL + A_FILTER_ENV_TO_PWM, 0.0, -0.45, 0.45, "Filter envelope to osc1's pulse width."
    )
    osc3_to_pitch = _Control(
        P_CTRL + A_OSC3_TO_PITCH, 0.0, -24.0, 24.0, "Osc3 to osc1 and osc2's pitch, semitones."
    )
    osc3_to_cutoff = _Control(P_CTRL + A_OSC3_TO_CUTOFF, 0.0, -8.0, 8.0, "Osc3 to cutoff, octaves.")
    unison = _Copies(P_CTRL + A_UNISON, 1.0, 1.0, float(UNISON_MAX), "Copies of each note.")
    unison_detune = _Control(
        P_CTRL + A_UNISON_DETUNE, 20.0, 0.0, 100.0, "Unison copies' spread, cents."
    )
    unison_spread = _Control(P_CTRL + A_UNISON_SPREAD, 0.5, 0.0, 1.0, "Unison stereo spread.")
    tolerance = _Control(P_CTRL + A_TOLERANCE, 0.0, 0.0, 1.0, "Voice-to-voice variation.")

    _midi_maps: dict | None = None  # Synth.map's {input: {controller: setting}}
    _midi_played: dict | None = None  # Synth.play's {input: (held notes, [latest bend])}
    _panel: Any = None  # the kiln.SynthPanel bound to it, if any
    _panel_warned = False  # Synth.map warned once that the panel's knobs won't follow
    _arp: Any = None  # the arpeggiator its played keys go to while it is on, if any
    _transpose = 0.0  # Synth.transpose, semitones
    _velocity_sensitivity = 1.0  # Synth.velocity_sensitivity
    _tune = 0.0  # Synth.tune, semitones, added to the pitch bend
    _bend_range = 2.0  # Synth.bend_range: Synth.play's latest
    _bend = 0.0  # the latest pitch bend Synth.play received, -1 to 1

    def __init__(self, polyphony: int | None = None, preset: str | None = None) -> None:
        """A Synth at its defaults, or set up as ``preset`` (a name in ``kiln.sound.PRESETS``).

        Args:
            polyphony: Notes at once (default 8, or the preset's; 1 is mono and legato).
            preset: A preset's name, such as "mono_bass": its settings, polyphony and
                effects (a chorus, for some). Every setting can be changed afterwards.

        Raises:
            ValueError: An unknown preset.
        """
        from kiln.sound import presets

        found = presets.settings(preset) if preset is not None else {}
        preset_polyphony = found.pop("polyphony", _shared.DEFAULT_POLYPHONY)
        chorus = found.pop("chorus", None)
        # {note id: (freq given, freq it sounds at)}, from the threads notes start on
        self._started: dict[float, tuple[float, float]] = {}
        self._started_lock = threading.Lock()
        super().__init__(preset_polyphony if polyphony is None else polyphony)
        for name, value in found.items():  # control_change, so a misspelt name raises
            self.control_change(name, value)
        if chorus is not None:
            self.fx = [effects.Chorus(**chorus)]

    @property
    def transpose(self) -> float:
        """Semitones added to every note started from now on (default 0): 12 is an octave up.

        Notes from ``note_on``, ``Synth.play`` and a ``kiln.SynthPanel``'s keys all follow
        it, as a keyboard's octave switch does; notes held now keep their pitch.

        Raises:
            ValueError: Not a finite number.
        """
        return self._transpose

    @transpose.setter
    def transpose(self, value: float) -> None:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"transpose is a number of semitones, got {value}")
        self._transpose = value

    @property
    def velocity_sensitivity(self) -> float:
        """How much a note's velocity sets its loudness, 0 to 1 (clamped; default 1).

        At 1 a note plays at its velocity; at 0 every note plays at full velocity, as on
        an instrument whose keys don't sense it (a Juno-60); between, partly.

        Raises:
            ValueError: Not a finite number.
        """
        return self._velocity_sensitivity

    @velocity_sensitivity.setter
    def velocity_sensitivity(self, value: float) -> None:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"velocity_sensitivity is 0 to 1, got {value}")
        self._velocity_sensitivity = min(max(value, 0.0), 1.0)

    @property
    def tune(self) -> float:
        """A master tune, semitones, -1 to 1 (clamped; default 0): every note, held ones too.

        It moves the pitch through the pitch-bend path, gliding over about 5 ms, on top of
        the bend ``Synth.play`` receives.

        Raises:
            ValueError: Not a finite number.
        """
        return self._tune

    @tune.setter
    def tune(self, value: float) -> None:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"tune is a number of semitones, -1 to 1, got {value}")
        self._tune = min(max(value, -1.0), 1.0)
        self._write_bend()

    @property
    def bend_range(self) -> float:
        """How far a full pitch bend moves the pitch, semitones, 0 to 48 (``Synth.play``'s).

        Setting it rescales the bend held now.

        Raises:
            ValueError: Not 0 to 48.
        """
        return self._bend_range

    @bend_range.setter
    def bend_range(self, value: float) -> None:
        value = float(value)
        if not 0.0 <= value <= 48.0:
            raise ValueError(f"bend_range is 0 to 48 semitones, got {value}")
        self._bend_range = value
        self._write_bend()

    def _write_bend(self) -> None:
        """Writes the latest bend, scaled by ``bend_range``, plus ``tune``: on any thread."""
        block = _shared.block
        block[_shared.param(self._slot, P_CTRL + A_BEND)] = (
            self._bend * self._bend_range + self._tune
        )
        _shared.publish()

    def _note_on_at(self, at: float, freq: float, velocity: float) -> float:
        given = freq = float(freq)
        if self._transpose:
            freq = freq * 2.0 ** (self._transpose / 12.0)
        if self._velocity_sensitivity != 1.0:  # at 1, the velocity as given, bit for bit
            velocity = 1.0 + self._velocity_sensitivity * (float(velocity) - 1.0)
        note = super()._note_on_at(at, freq, velocity)
        if note == _DROPPED:
            return note
        with self._started_lock:  # a freq-only release finds it whatever the transpose is then
            started = self._started
            started.pop(note, None)
            started[note] = (given, freq)
            if len(started) > _STARTED_CAP:  # notes nobody released: forget the oldest
                del started[next(iter(started))]
        return note

    def _note_off_at(self, at: float, freq: float | None, note: float = 0.0) -> None:
        if note == _DROPPED:
            return
        if note:  # that note alone, whatever the transpose was when it started
            with self._started_lock:
                self._started.pop(note, None)
            freq = None
        elif freq is None:
            with self._started_lock:
                self._started.clear()
        else:
            given = target = float(freq)
            if self._transpose:
                freq = target = given * 2.0 ** (self._transpose / 12.0)
            if math.isfinite(given) and given > 0.0:
                # Notes at this pitch started under another transpose sound elsewhere:
                # release them where they sound too (a quarter semitone, as the voices match).
                others: list[float] = []
                with self._started_lock:
                    for started_id, (was, sounds) in list(self._started.items()):
                        if abs(math.log2(was / given)) <= 1.0 / 48.0:
                            del self._started[started_id]
                            if abs(math.log2(sounds / target)) > 1.0 / 48.0 and not any(
                                abs(math.log2(sounds / o)) <= 1.0 / 48.0 for o in others
                            ):
                                others.append(sounds)
                for sounds in others:
                    super()._note_off_at(at, sounds)
        super()._note_off_at(at, freq, note)

    def play(
        self, midi_input: MidiInput, channel: int | None = 1, bend_range: float | None = None
    ) -> None:
        """Plays this synth from a MIDI keyboard or controller: its notes and its pitch bend.

        The notes go into the sound engine straight from the input's own thread, as they
        arrive, without waiting for the next frame: a key sounds at the next audio buffer.
        Each key starts a note at its pitch (equal temperament, A4 = 440 Hz) and velocity
        (0 to 1), and its release ends that note. A pitch bend moves every note, held or
        released, by up to ``bend_range`` semitones, gliding over about 5 ms; all notes off
        (controller 123) and all sound off (120) release the notes held on their channel.

            keys = kiln.MidiInput("TINYKEY")
            synth = kiln.Synth(polyphony=6)
            synth.play(keys)                 # channel 1; channel=None plays every channel

        It plays for as long as the input is open (an input closes when the sketch ends);
        closing the input releases the notes it holds and puts the bend back to 0. Calling
        ``play`` again with the same input replaces the channel and the range: held notes
        carry over (their keys still release them) and the bend held now is rescaled to the
        new range. The input's messages still reach ``App.midi_received`` as usual.

        Args:
            midi_input: A ``kiln.MidiInput``.
            channel: The channel to play from, 1 to 16; None plays every channel.
            bend_range: How far a full pitch bend moves the pitch, semitones, 0 to 48;
                None keeps ``Synth.bend_range`` (2 at first, the MIDI convention).

        Raises:
            TypeError: ``midi_input`` is not a ``kiln.MidiInput``; ``note_on`` plays one note.
            ValueError: ``channel`` is not 1 to 16 or None, or ``bend_range`` not 0 to 48.
        """
        if not hasattr(midi_input, "_listen"):
            raise TypeError(
                f"play takes a kiln.MidiInput, a keyboard to play from, got {midi_input!r}; to "
                'play one note write note_on(kiln.note_to_freq("C4"))'
            )
        if channel is not None and channel not in range(1, 17):
            raise ValueError(f"channel is 1 to 16, or None for every channel; got {channel!r}")
        bend_range = self._bend_range if bend_range is None else float(bend_range)
        if not 0.0 <= bend_range <= 48.0:
            raise ValueError(f"bend_range is 0 to 48 semitones, got {bend_range}")
        from kiln.sound.sequencer import note_to_freq as _freq

        if self._midi_played is None:
            self._midi_played = {}
        # Per input, kept across a second play(): {(channel, key): note id} and the latest
        # bend, -1 to 1. Only the input's thread changes them while it plays.
        held, last_bend = self._midi_played.setdefault(midi_input, ({}, [0.0]))
        self._bend, self._bend_range = last_bend[0], bend_range
        self._write_bend()  # a new range rescales the bend held now

        def on_message(message) -> None:  # the input's thread
            kind = message.type
            if channel is not None and message.channel != channel:
                return
            arp = self._arp
            if arp is not None and arp.on and kind in ("note_on", "note_off"):
                if kind == "note_on":
                    arp.note_on(message.note, message.value)
                    return
                arp.note_off(message.note)  # and a key held from before the arp, below
            if kind == "note_on":
                key = (message.channel, message.note)
                old = held.pop(key, None)
                if old is not None:  # the same key again, with no release between
                    self._note_off_at(0.0, _freq(message.note), old)
                held[key] = self._note_on_at(0.0, _freq(message.note), message.value)
            elif kind == "note_off":
                old = held.pop((message.channel, message.note), None)
                if old is not None:
                    self._note_off_at(0.0, _freq(message.note), old)
            elif kind == "pitch_bend":
                last_bend[0] = self._bend = message.value
                self._write_bend()
            elif kind == "control_change" and message.control in (120, 123):
                for key in [k for k in held if k[0] == message.channel]:
                    self._note_off_at(0.0, _freq(key[1]), held.pop(key))
            elif kind == "control_change" and message.control == 121:  # reset controllers
                last_bend[0] = self._bend = 0.0
                self._write_bend()

        def on_bend(message) -> None:  # the main thread: a panel's bender depths follow
            if message.type != "pitch_bend":
                return
            if channel is not None and message.channel != channel:
                return
            bent = getattr(self._panel, "_bent", None)
            if bent is not None:
                bent(message.value)

        def on_close() -> None:  # the main thread, the port closed: let go of its notes
            played = self._midi_played or {}
            played.pop(midi_input, None)
            for note_id in list(held.values()):
                self._note_off_at(0.0, None, note_id)
            held.clear()
            self._bend = 0.0
            self._write_bend()

        midi_input._listen((id(self), "play"), on_message, thread=True, on_close=on_close)
        midi_input._listen((id(self), "bend"), on_bend, thread=False)

    def map(self, midi_input: MidiInput, mapping: "dict[int, str] | str | None" = None) -> None:
        """Lets a MIDI controller's knobs and faders turn this synth's settings.

        A controller's value, 0 to 1, is spread over the setting's range: evenly, or evenly
        in octaves for a setting that spans a thousandfold (``cutoff``, ``lfo_rate``), or on
        a cubic taper for the times and ``detune`` (``high * value ** 3``, and ``detune`` cubic
        about 0), so the short times and small detunes get most of the knob; a setting with
        options (``filter_type``) takes them in steps. Each move is written as
        ``synth.cutoff = ...`` is, on the main thread just before ``App.midi_received``, so
        it glides over about 5 ms. Mapping adds to what is mapped already, on any channel.

            synth.map(sfc, {74: "cutoff", 71: "resonance", 73: "attack"})
            synth.map(sfc, "cutoff")     # learn: the next controller moved turns cutoff
            synth.map(sfc)               # learn: the next setting changed and the next
                                         # controller moved, in either order, pair up

        Learning without a setting pairs the first setting written, from code or from a
        bound ``kiln.Gui`` control, with the next controller moved on ``midi_input``: touch
        a knob on screen, then turn one on the controller. When the controller's move
        completes the pairing, that move also writes the setting; when the setting comes
        second, the controller's next move does. ``map`` again stops the learning.

        Args:
            midi_input: A ``kiln.MidiInput``.
            mapping: ``{controller: setting}``, controllers 0 to 127; or a setting's name,
                to learn the controller for it; or None, to learn both.

        Raises:
            ValueError: A setting this synth doesn't have, or a controller not 0 to 127.
        """
        if self._panel is not None and mapping is not None and not self._panel_warned:
            self._panel_warned = True
            warnings.warn(
                "this Synth has a SynthPanel: the panel's knobs won't follow; use panel.map",
                stacklevel=2,
            )
        if isinstance(mapping, str) or mapping is None:
            if mapping is not None:
                self._control(mapping)
            self._learning = [midi_input, mapping, None]
            mapping = {}
        else:
            self._learning = None
            for cc, name in mapping.items():
                if not (isinstance(cc, int) and 0 <= cc <= 127):
                    raise ValueError(f"a controller is 0 to 127, got {cc!r}")
                self._control(name)
        if self._midi_maps is None:
            self._midi_maps = {}
        mapped = self._midi_maps.setdefault(midi_input, {})
        mapped.update(mapping)

        def on_message(message) -> None:  # the main thread
            if message.type != "control_change":
                return
            learning = self._learning
            if learning is not None and learning[0] is midi_input:
                learning[2] = message.control
                self._learn()
            name = mapped.get(message.control)
            if name is not None:
                self._write_from_controller(name, message.value)

        midi_input._listen((id(self), "map"), on_message, thread=False)

    def _learn(self) -> None:
        learning = self._learning
        if learning is None or learning[1] is None or learning[2] is None:
            return
        self._learning = None
        midi_input, name, cc = learning
        assert self._midi_maps is not None  # map() made it before learning
        self._midi_maps[midi_input][cc] = name  # the controller's next move writes it

    def _write_from_controller(self, name: str, value: float) -> None:
        """Writes ``name`` from a controller's 0..1 (not a setting change ``map(input)`` learns)."""
        control, number = self._checked_control(name, _from_controller(self._control(name), value))
        for index, x in control.writes(number):
            _shared.block[_shared.param(self._slot, index)] = x
        _shared.publish()


# Synth.map spreads these on a cubic taper: the short times and small detunes are the useful ones.
_TAPERED = frozenset(
    (
        "attack",
        "decay",
        "release",
        "filter_attack",
        "filter_decay",
        "filter_release",
        "glide",
        "detune",
    )
)


def _from_controller(control: _Control, value: float):
    """A controller's ``value``, 0 to 1, spread over ``control``'s range (its options, in steps)."""
    if isinstance(control, _Choice):
        return _controller_value(value, control.name, choices=control.choices)
    return _controller_value(value, control.name, control.low, control.high)


def _controller_value(
    value: float, name: str, low: float = 0.0, high: float = 1.0, choices: Sequence = ()
):
    """A controller's ``value``, 0 to 1, spread over ``low`` to ``high`` as ``Synth.map`` does.

    With ``choices``, it picks one in even steps. Otherwise ``name`` picks the spread: a
    cubic taper for the times and ``detune`` (cubic about 0 when ``low`` isn't 0), even in
    octaves for a range spanning a thousandfold (``cutoff``, ``lfo_rate``), else even.
    ``Synth.map`` and ``kiln.SynthPanel.map`` both scale with it.
    """
    if choices:
        return choices[min(int(value * len(choices)), len(choices) - 1)]
    if name in _TAPERED:  # times from 0, detune about 0: a cubic taper
        return high * (value**3 if low == 0.0 else (2.0 * value - 1.0) ** 3)
    if low > 0.0 and high >= 1000.0 * low:  # cutoff, lfo_rate: even in octaves
        return low * (high / low) ** value
    return low + value * (high - low)


class _Macro(_Control):
    """A control that turns several of the analog voice's knobs at once.

    It stores its own value (beside the analog controls, where the kernel does not
    look) and writes what ``spread(value)`` returns: ``(analog control, number)``
    pairs, clamped to the range of the control they set.
    """

    def __init__(self, index: int, default: float, low: float, high: float, doc: str, spread):
        super().__init__(index, default, low, high, doc)
        self.spread = spread

    def writes(self, value: float) -> list[tuple[int, float]]:
        return [(self.index, value)] + [
            (P_CTRL + a, min(max(x, lo), hi)) for a, x, lo, hi in self.spread(value)
        ]


def _pluck_decay(decay: float) -> list[tuple[int, float, float, float]]:
    """The amp and filter decays for a pluck that falls 40 dB in ``decay`` seconds.

    The amp envelope's exponential reaches zero at twice the time it takes to fall
    40 dB. The filter closes faster, in about a third of the time and in 80 to 450 ms:
    the snap that makes the note.
    """
    return [
        (A_DECAY, 2.0 * decay, 0.0, 20.0),
        (A_FILTER_DECAY, 0.06 + 0.25 * decay, 0.08, 0.45),
    ]


def _pluck_brightness(brightness: float) -> list[tuple[int, float, float, float]]:
    """The filter's resting cutoff (120 Hz to 1 kHz) and its envelope's reach
    (2 to 5 octaves): dull notes barely open the filter, bright ones fling it wide."""
    return [
        (A_CUTOFF, 120.0 * 2.0 ** (3.06 * brightness), 20.0, 20000.0),
        (A_FILTER_ENV_AMOUNT, 2.0 + 3.0 * brightness, -8.0, 8.0),
    ]


class Pluck(Instrument):
    """A synth pluck: the short, bright, filter-snapped note of melodic techno and trance.

    The analog voice with a pluck patch fixed in place: two saws a few cents apart
    and a square sub an octave down, through a resonant 24 dB ladder low-pass with
    a touch of drive. Each note opens the filter wide and snaps it shut within a
    couple of hundred milliseconds, while the amp envelope (no sustain) lets the
    note fade away on its own, so a note needs no ``note_off``; ``note_off`` damps
    it in 80 ms.

        lead = kiln.Pluck()
        lead.decay = 0.4
        lead.fx = [kiln.Delay(time=0.28, ping_pong=True), kiln.Reverb()]
        for freq in (220.0, 261.6, 329.6, 440.0):   # an A minor arpeggio
            lead.note_on(freq)

    It holds ``polyphony`` notes at once (6 by default): a seventh damps the oldest.
    With ``polyphony=1`` every note plucks again instead of gliding. A pluck is an
    analog voice, so it costs one voice of the voice budget, and a six-note chord
    costs six of the 24. Its patch is not editable; for another sound, use ``Synth``.

    Args:
        polyphony: Notes that ring at once, 1 to 16 (default 6).

    Attributes:
        decay: Time for a note to fall 40 dB, seconds, 0.05 to 10 (default 0.5).
            The filter's snap lengthens with it, from 80 to 450 ms.
        brightness: Tone, 0 (a dull, rounded blip) to 1 (a bright, biting zap);
            default 0.5. It sets how high the filter starts and how far it opens.
        volume: Output level, 0 to 1 (default 0.8).

    See also: ``Synth``, ``Sequencer``, ``Instrument``.
    """

    _KIND = KIND_ANALOG

    # The patch, in analog controls (names as on Synth): everything but decay and brightness.
    _PATCH = {
        A_OSC1_WAVE: 2.0,  # saw
        A_OSC2_WAVE: 2.0,
        A_DETUNE: 9.0,
        A_DRIFT: 3.0,
        A_OSC1_LEVEL: 1.0,
        A_OSC2_LEVEL: 0.85,
        A_SUB_LEVEL: 0.35,
        A_FILTER_TYPE: 3.0,  # ladder
        A_RESONANCE: 0.35,
        A_DRIVE: 0.45,
        A_KEYTRACK: 0.7,
        A_ATTACK: 0.001,
        A_SUSTAIN: 0.0,
        A_RELEASE: 0.08,
        A_FILTER_ATTACK: 0.001,
        A_FILTER_SUSTAIN: 0.0,
        A_FILTER_RELEASE: 0.08,
    }

    decay = _Macro(
        P_CTRL + A_PLUCK_DECAY, 0.5, 0.05, 10.0, "Time to fall 40 dB, seconds.", _pluck_decay
    )
    brightness = _Macro(
        P_CTRL + A_PLUCK_BRIGHTNESS, 0.5, 0.0, 1.0, "Tone, dull to bright.", _pluck_brightness
    )

    def __init__(self, polyphony: int = 6) -> None:
        super().__init__(polyphony)
        block = _shared.block
        block[_shared.param(self._slot, P_VOLUME)] = 0.8
        for index, number in self._PATCH.items():
            block[_shared.param(self._slot, P_CTRL + index)] = number
        for control in (Pluck.decay, Pluck.brightness):
            for index, number in control.writes(control.default):
                block[_shared.param(self._slot, index)] = number

    def _note_on_at(self, at: float, freq: float, velocity: float) -> float:
        if self.polyphony == 1:
            self._note_off_at(at, None)  # pluck again: the held note damps, none glides
        return super()._note_on_at(at, freq, velocity)


class _Queued(_Control):
    """A control written in order with the notes, through the event queue.

    It reads back as last set, at once; the audio thread applies it just before the
    notes queued after it, so every hit sounds with the values set before it.
    """

    def __get__(self, instrument, owner=None) -> Any:  # the control, or its value
        if instrument is None:
            return self
        return instrument._values[self.index]


class _QueuedChoice(_Choice, _Queued):
    """A ``_Queued`` control that picks one of a few named options.

    ``_Choice.__get__``'s ``super()`` reaches ``_Queued.__get__``, so it reads the
    queued value back as the option's name.
    """


def _sfx(index: int, default: float, low: float, high: float, doc: str) -> _Queued:
    return _Queued(P_CTRL + index, default, low, high, doc)


class Sfx(Instrument):
    """Retro game sound effects, made from about twenty numbers, as DrPetter's sfxr makes them.

    ``play(preset)`` rolls a new sound from one of sfxr's generators, a coin, a
    jump, a hit, a laser, ..., and plays it. A seed makes it repeatable: the same
    preset and seed are always the same sound, so a game can give each event its
    own. ``hit()`` plays the current sound again.

        sfx = kiln.Sfx()
        sfx.play("coin", seed=3)     # the same coin every time
        sfx.play("laser")            # a new laser every time
        sfx.slide = -40.0            # tweak it: fall faster, 40 octaves a second
        sfx.hit()

    The sound is a waveform whose pitch starts at ``tune``, slides and wobbles,
    shaped by an envelope (``attack``, ``sustain`` with its ``punch``, ``decay``) and
    through a sweeping comb, low-pass and high-pass (``kiln.sound.dsp.sfxr`` has the
    model). Each hit plays the envelope through and stops: an ``Sfx`` is a one-shot,
    like a drum, so a ``Sequencer`` pattern plays it at ``tune`` with no
    ``note_off``. ``note_on(freq)`` plays the sound transposed to start at ``freq``.

    Every attribute below is a control: set it at any time, or use
    ``control_change(name, value)``. Unlike other instruments' controls, these are
    queued in order with the notes: the values set before a ``hit`` are the ones it
    plays with, even several hits in one frame. A hit reads them once, at its start.

    Args:
        polyphony: Sounds that play at once, 1 to 16 (default 8): one more cuts the
            oldest short.

    Attributes:
        wave: "square" (default), "saw", "sine" or "noise".
        attack: Seconds the level takes to rise, 0 to 5 (default 0).
        sustain: Seconds it holds, 0 to 5 (default 0.2).
        punch: How far above full the sustain starts, falling to full, 0 to 1
            (default 0; 1 starts at three times).
        decay: Seconds it takes to fall to silence, 0 to 5 (default 0.36).
        tune: Starting pitch, Hz, 20 to 12000 (default 321).
        min_freq: A falling pitch stops the sound here, Hz, 0 to 12000 (default 0:
            it never stops; the pitch rests at 3.5 Hz).
        slide: Pitch slide, octaves per second, -700 to 700 (default 0).
        delta_slide: How fast the slide itself changes, octaves per second per second,
            -3000 to 3000 (default 0).
        vibrato_depth: Vibrato, semitones, 0 to 12 (default 0).
        vibrato_rate: Vibrato speed, Hz, 0 to 100 (default 0).
        arp: A pitch jump, as a multiple of the pitch, 0.05 to 20 (default 1: none;
            2 jumps an octave up), after ``arp_time``.
        arp_time: Seconds before the jump, 0 to 1 (default 0: none).
        pulse_width: The square's duty cycle, 0 to 0.5 (default 0.5: square; 0.1 is
            thin and nasal).
        pulse_width_sweep: How fast the duty cycle moves, per second, -3 to 3 (default 0).
        repeat: Seconds after which the pitch, slide, duty and jump start over,
            0 to 1 (default 0: never). The envelope runs on.
        phaser_delay: A copy of the sound this many milliseconds late is added, 0 to
            2.9 (default 0: none, the sound doubled): a comb, sfxr's "phaser".
        phaser_sweep: How fast that delay moves, milliseconds per second, -125 to 125
            (default 0).
        cutoff: Resonant low-pass cutoff, Hz, 10 to 20000 (default 20000: off).
        cutoff_sweep: Its sweep, octaves per second, -30 to 30 (default 0).
        resonance: The low-pass's emphasis at the cutoff, 0 to 1 (default 0).
        hp_cutoff: High-pass cutoff, Hz, 0 to 6000 (default 0: only DC is removed).
        hp_sweep: Its sweep, octaves per second, -20 to 20 (default 0).
        volume: Output level, 0 to 1 (default 0.5).

    See also: ``Pluck``, ``Sample``, ``Instrument``.
    """

    _KIND = KIND_SFX
    _ONE_SHOT = True  # the Sequencer sends no note_off

    wave = _QueuedChoice(P_CTRL + SFX_WAVE, SFX_WAVES, "square", "Waveform.")
    attack = _sfx(SFX_ATTACK, 0.0, 0.0, 5.0, "Attack, seconds.")
    sustain = _sfx(SFX_SUSTAIN, 0.204, 0.0, 5.0, "Sustain, seconds.")
    punch = _sfx(SFX_PUNCH, 0.0, 0.0, 1.0, "Sustain punch.")
    decay = _sfx(SFX_DECAY, 0.363, 0.0, 5.0, "Decay, seconds.")
    tune = _sfx(SFX_TUNE, 321.0, 20.0, 12000.0, "Starting pitch, Hz.")
    min_freq = _sfx(SFX_MIN_FREQ, 0.0, 0.0, 12000.0, "Pitch that stops a falling sound, Hz.")
    slide = _sfx(SFX_SLIDE, 0.0, -700.0, 700.0, "Pitch slide, octaves per second.")
    delta_slide = _sfx(SFX_DELTA_SLIDE, 0.0, -3000.0, 3000.0, "Slide change, octaves/s/s.")
    vibrato_depth = _sfx(SFX_VIBRATO_DEPTH, 0.0, 0.0, 12.0, "Vibrato, semitones.")
    vibrato_rate = _sfx(SFX_VIBRATO_RATE, 0.0, 0.0, 100.0, "Vibrato speed, Hz.")
    arp = _sfx(SFX_ARP, 1.0, 0.05, 20.0, "Pitch jump, a multiple.")
    arp_time = _sfx(SFX_ARP_TIME, 0.0, 0.0, 1.0, "Seconds before the jump.")
    pulse_width = _sfx(SFX_PULSE_WIDTH, 0.5, 0.0, 0.5, "Square duty cycle.")
    pulse_width_sweep = _sfx(SFX_PULSE_WIDTH_SWEEP, 0.0, -3.0, 3.0, "Duty sweep, per second.")
    repeat = _sfx(SFX_REPEAT, 0.0, 0.0, 1.0, "Restart period, seconds.")
    phaser_delay = _sfx(SFX_PHASER_DELAY, 0.0, 0.0, 2.9, "Comb delay, milliseconds.")
    phaser_sweep = _sfx(SFX_PHASER_SWEEP, 0.0, -125.0, 125.0, "Comb sweep, ms per second.")
    cutoff = _sfx(SFX_CUTOFF, 20000.0, 10.0, 20000.0, "Low-pass cutoff, Hz.")
    cutoff_sweep = _sfx(SFX_CUTOFF_SWEEP, 0.0, -30.0, 30.0, "Low-pass sweep, octaves/s.")
    resonance = _sfx(SFX_RESONANCE, 0.0, 0.0, 1.0, "Low-pass resonance.")
    hp_cutoff = _sfx(SFX_HP_CUTOFF, 0.0, 0.0, 6000.0, "High-pass cutoff, Hz.")
    hp_sweep = _sfx(SFX_HP_SWEEP, 0.0, -20.0, 20.0, "High-pass sweep, octaves/s.")

    def __init__(self, polyphony: int = 8) -> None:  # 8 is _shared.DEFAULT_POLYPHONY
        self._values = {c.index: c.default for c in self._controls().values()}
        super().__init__(polyphony)

    def control_change(self, name: str, value: float | str | None) -> None:
        """Sets a named control, in order with the notes: the next hit plays with it.

        Args:
            name: A control of this instrument, such as ``"slide"`` or ``"volume"``.
            value: The new value, clamped to the control's range (or an option's name).

        Raises:
            ValueError: ``name`` is not a control of this instrument, or ``value`` is NaN.
        """
        control, number = self._checked_control(name, value)
        if not isinstance(control, _Queued):
            super().control_change(name, value)
            return
        self._values[control.index] = number
        self._push(EV_CONTROL, float(control.index), number, 0.0)

    def hit(self, velocity: float = 1.0) -> None:
        """Plays the current sound. The same as ``note_on(self.tune, velocity)``.

        Args:
            velocity: Loudness, 0 to 1 (clamped).
        """
        self.note_on(self.tune, velocity)

    def play(self, preset: str = "random", seed: int | None = None) -> None:
        """Rolls a sound from one of sfxr's generators, makes it the current sound, plays it.

        Args:
            preset: "coin", "jump", "hit", "laser", "powerup", "blip", "explosion",
                or "random" (any sound at all, within 2 seconds).
            seed: Any integer: the same preset and seed are always the same sound.
                None (the default) rolls a new one every time.

        Raises:
            ValueError: An unknown preset.
        """
        from kiln.sound.dsp import sfxr

        params = sfxr.generate(preset, seed)
        for name, value in params.items():
            if name == "wave":
                value = SFX_WAVES[int(value)]
            control = self._control(name)
            if control.number(value) != self._values[control.index]:
                self.control_change(name, value)
        self.hit()


class _Bank(Instrument):
    """The agents' bank of partials: one voice plays a run of the bank table's rows.

    ``kiln.agents.Voices`` makes two, a pair panned hard left and right, and holds one note
    on the first; its controls (``_shared``, ``BANK_*``) say which rows it plays and which
    instrument takes the right channel. Not public.
    """

    _KIND = KIND_BANK


class _Crowd(Instrument):
    """The agents' crowd: one voice sounds the statistics in its controls (``CROWD_*``).

    ``kiln.agents.Voices`` makes it, holds one note on it and writes the statistics each
    frame. Not public.
    """

    _KIND = KIND_CROWD


def _check_polyphony(value) -> int:
    """A whole number of at least 1, clamped to the per-instrument voice budget."""
    polyphony = int(value)
    if polyphony != value or polyphony < 1:
        raise ValueError(f"polyphony must be a whole number, 1 or more, got {value}")
    return min(polyphony, SOUNDING_PER_INSTRUMENT)
