"""Instruments: play notes and turn knobs from Python, while compiled code makes the sound."""

import math

from kiln.sound import _shared
from kiln.sound._shared import (
    A_ATTACK,
    A_CUTOFF,
    A_DECAY,
    A_DETUNE,
    A_DRIFT,
    A_DRIVE,
    A_FILTER_ATTACK,
    A_FILTER_DECAY,
    A_FILTER_ENV_AMOUNT,
    A_FILTER_RELEASE,
    A_FILTER_SUSTAIN,
    A_FILTER_TYPE,
    A_GLIDE,
    A_KEYTRACK,
    A_LFO_RATE,
    A_LFO_SHAPE,
    A_LFO_TO_CUTOFF,
    A_LFO_TO_PITCH,
    A_LFO_TO_PWM,
    A_NOISE_COLOR,
    A_NOISE_LEVEL,
    A_OSC1_LEVEL,
    A_OSC1_WAVE,
    A_OSC2_LEVEL,
    A_OSC2_WAVE,
    A_PITCH_ENV_AMOUNT,
    A_PULSE_WIDTH,
    A_RELEASE,
    A_RESONANCE,
    A_SUB_LEVEL,
    A_SUSTAIN,
    KIND_ANALOG,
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

# Synth's named options, in the kernel's numbering (dsp.osc, dsp.filter, dsp.lfo).
WAVES = ("sine", "triangle", "saw", "pulse")
FILTERS = ("lp", "bp", "hp", "ladder")
LFO_SHAPES = ("sine", "triangle", "saw", "square", "sample_hold")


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

    def number(self, value) -> float:
        """The number stored for ``value``. Raises ValueError for NaN."""
        value = float(value)
        if math.isnan(value):
            raise ValueError(f"{self.name} cannot be NaN")
        return value


class _Choice(_Control):
    """A control that picks one of a few named options; it reads back as the name."""

    def __init__(self, index: int, choices: tuple[str, ...], default: str, doc: str) -> None:
        super().__init__(index, float(choices.index(default)), 0.0, len(choices) - 1.0, doc)
        self.choices = choices

    def __get__(self, instrument, owner=None):
        if instrument is None:
            return self
        return self.choices[int(super().__get__(instrument, owner))]

    def number(self, value) -> float:
        """The option's index in the kernel's numbering, from its name (names only)."""
        if not isinstance(value, str) or value not in self.choices:
            raise ValueError(f"{self.name} is one of {', '.join(self.choices)}; got {value!r}")
        return float(self.choices.index(value))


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
            value: The new value, clamped to the control's range (or an option's name).

        Raises:
            ValueError: ``name`` is not a control of this instrument, or ``value`` is NaN.
        """
        control = self._controls().get(name)
        if control is None:
            known = ", ".join(sorted(self._controls()))
            raise ValueError(f"{type(self).__name__} has no control {name!r}; it has {known}")
        value = control.number(value)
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
    """A classic analog synth voice: two oscillators, a resonant filter, two envelopes, an LFO.

    Kiln-specific, no oF equivalent (STK's subtractive instruments, such as
    Moog, are the closest). Built the way a Minimoog or a Prophet is, from
    virtual-analog models (see ``kiln.sound.dsp``):

        osc1, osc2, sub, noise -> mixer -> drive -> filter -> amp

    Two band-limited oscillators (``osc1_wave``, ``osc2_wave``: ``"sine"``,
    ``"triangle"``, ``"saw"``, ``"pulse"``), osc2 ``detune`` cents above osc1, a
    square sub-oscillator an octave down and noise are mixed and driven into a
    filter: a resonant 24 dB ``"ladder"`` low-pass, or a 12 dB state-variable
    ``"lp"``, ``"bp"`` or ``"hp"``. An amp envelope shapes the loudness of each
    note; a filter envelope moves the cutoff (and, with ``pitch_env_amount``,
    the pitch); an LFO wobbles pitch, cutoff or pulse width. Each oscillator
    drifts slightly, as analog ones do.

        synth = kiln.Synth()
        synth.filter_type = "ladder"
        synth.cutoff = 800.0          # darker, glided over about 5 ms
        synth.resonance = 0.7         # a whistling peak at the cutoff
        synth.note_on(110)
        synth.note_off()

    Every attribute below is a control: set it at any time, or use
    ``control_change(name, value)``. Numbers outside a range are clamped.

    Attributes:
        osc1_wave: Oscillator 1 waveform: "sine", "triangle", "saw" (default) or "pulse".
        osc2_wave: Oscillator 2 waveform, the same choices (default "saw").
        detune: Oscillator 2's pitch above oscillator 1, cents, -1200 to 1200
            (default 7: a slow, thick beating; 700 is a fifth, 1200 an octave).
        pulse_width: Duty cycle of the "pulse" waveform, 0.05 to 0.95 (default 0.5: square).
        drift: How far each oscillator wanders off pitch, cents, 0 to 50 (default 3).
        osc1_level: Oscillator 1 in the mixer, 0 to 1 (default 1).
        osc2_level: Oscillator 2 in the mixer, 0 to 1 (default 0.7).
        sub_level: Square sub-oscillator one octave below oscillator 1, 0 to 1 (default 0).
        noise_level: Noise in the mixer, 0 to 1 (default 0).
        noise_color: "white" (default, hiss) or "pink" (rumble, -3 dB per octave).
        filter_type: "ladder" (default; 24 dB low-pass), "lp", "bp" or "hp" (12 dB).
        cutoff: Filter cutoff, Hz, 20 to 20000 (default 2000).
        resonance: Emphasis at the cutoff, 0 to 1 (default 0). The ladder
            whistles on its own (self-oscillates) above about 0.95.
        keytrack: How much the cutoff follows the note, 0 to 1 (default 0; at 1 a note
            an octave up gets a cutoff an octave up, around middle C).
        drive: Filter input level, 0 to 1 (default 0.2): from warm to fuzzy.
        attack: Amp envelope attack, seconds, 0 to 20 (default 0.005).
        decay: Amp envelope decay to the sustain level, seconds, 0 to 20 (default 0.3).
        sustain: Amp level while the note is held, 0 to 1 (default 1).
        release: Amp envelope release after ``note_off``, seconds, 0 to 20 (default 0.15).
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
        glide: Portamento: how long the pitch takes to slide to a new note, seconds,
            0 to 10 (a time constant; default 0, with a 5 ms minimum while a note is held).
        volume: Output level, 0 to 1 (default 0.5).
    """

    _KIND = KIND_ANALOG

    osc1_wave = _Choice(P_CTRL + A_OSC1_WAVE, WAVES, "saw", "Oscillator 1 waveform.")
    osc2_wave = _Choice(P_CTRL + A_OSC2_WAVE, WAVES, "saw", "Oscillator 2 waveform.")
    detune = _Control(P_CTRL + A_DETUNE, 7.0, -1200.0, 1200.0, "Oscillator 2 above 1, cents.")
    pulse_width = _Control(P_CTRL + A_PULSE_WIDTH, 0.5, 0.05, 0.95, "Pulse duty cycle.")
    drift = _Control(P_CTRL + A_DRIFT, 3.0, 0.0, 50.0, "Oscillator drift, cents.")
    osc1_level = _Control(P_CTRL + A_OSC1_LEVEL, 1.0, 0.0, 1.0, "Oscillator 1 level.")
    osc2_level = _Control(P_CTRL + A_OSC2_LEVEL, 0.7, 0.0, 1.0, "Oscillator 2 level.")
    sub_level = _Control(P_CTRL + A_SUB_LEVEL, 0.0, 0.0, 1.0, "Sub-oscillator level.")
    noise_level = _Control(P_CTRL + A_NOISE_LEVEL, 0.0, 0.0, 1.0, "Noise level.")
    noise_color = _Choice(P_CTRL + A_NOISE_COLOR, ("white", "pink"), "white", "Noise color.")
    filter_type = _Choice(P_CTRL + A_FILTER_TYPE, FILTERS, "ladder", "Filter type.")
    cutoff = _Control(P_CTRL + A_CUTOFF, 2000.0, 20.0, 20000.0, "Filter cutoff, Hz.")
    resonance = _Control(P_CTRL + A_RESONANCE, 0.0, 0.0, 1.0, "Filter resonance.")
    keytrack = _Control(P_CTRL + A_KEYTRACK, 0.0, 0.0, 1.0, "Cutoff follows the note.")
    drive = _Control(P_CTRL + A_DRIVE, 0.2, 0.0, 1.0, "Filter drive.")
    attack = _Control(P_CTRL + A_ATTACK, 0.005, 0.0, 20.0, "Amp attack, seconds.")
    decay = _Control(P_CTRL + A_DECAY, 0.3, 0.0, 20.0, "Amp decay, seconds.")
    sustain = _Control(P_CTRL + A_SUSTAIN, 1.0, 0.0, 1.0, "Amp sustain level.")
    release = _Control(P_CTRL + A_RELEASE, 0.15, 0.0, 20.0, "Amp release, seconds.")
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
    glide = _Control(P_CTRL + A_GLIDE, 0.0, 0.0, 10.0, "Portamento time, seconds.")
