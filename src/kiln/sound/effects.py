"""Effects for instruments and the master bus, and the master limiter.

An effect is an object with attributes, like an instrument: ``Delay``,
``Reverb``, ``Chorus``, ``Flanger``, ``Phaser``, ``Drive`` and ``Bitcrush``.
Put effects in a list on an instrument (``synth.fx = [...]``) to process only
that instrument, or on ``kiln.master.fx`` to process everything; they run in
list order. Every attribute write glides on the audio thread over about 20 ms,
so effects can be played like knobs.

The DSP is in ``kiln.sound.dsp.fx``. This module imports only NumPy: creating
an effect writes its record into the shared block, and assigning a list writes
the effects' slot numbers into a chain the audio thread swaps in whole.
"""

import itertools
import math

from kiln import _state
from kiln.sound import _shared
from kiln.sound._shared import (
    BC_BITS,
    BC_MIX,
    BC_RATE,
    CH_DEPTH,
    CH_MIX,
    CH_RATE,
    DL_FEEDBACK,
    DL_MIX,
    DL_PING_PONG,
    DL_TIME,
    DL_TONE,
    DR_DRIVE,
    DR_MIX,
    FL_DEPTH,
    FL_FEEDBACK,
    FL_MIX,
    FL_RATE,
    FX_BITCRUSH,
    FX_CHORUS,
    FX_DELAY,
    FX_DRIVE,
    FX_FLANGER,
    FX_MEMORY,
    FX_NONE,
    FX_PHASER,
    FX_REVERB,
    FXP_GEN,
    FXP_MEM,
    FXP_MEM_LEN,
    FXP_OFF,
    FXP_PARAM,
    FXP_PRESENCE,
    FXP_TYPE,
    FXP_W,
    LIM_CEILING,
    LIM_LOOKAHEAD,
    LIM_MAX_S,
    LIM_OFF,
    LIM_REDUCTION,
    LIM_RELEASE,
    MASTER,
    MAX_CHAIN,
    PH_DEPTH,
    PH_FEEDBACK,
    PH_MIX,
    PH_RATE,
    RV_DAMPING,
    RV_DECAY,
    RV_MIX,
    RV_SIZE,
)

_generations = itertools.count(1)  # FXP_GEN values: never reused


class _Param:
    """An effect parameter: an attribute whose writes glide on the audio thread."""

    def __init__(self, index: int, low: float, high: float, doc: str) -> None:
        self.index = index
        self.low = low
        self.high = high
        self.__doc__ = doc

    def __set_name__(self, owner, name: str) -> None:
        self.name = name

    def __get__(self, effect, owner=None):
        if effect is None:
            return self
        return float(_shared.block[effect._record + FXP_PARAM + self.index])

    def __set__(self, effect, value: float) -> None:
        value = float(value)
        if math.isnan(value):
            raise ValueError(f"{self.name} cannot be NaN")
        _shared.block[effect._record + FXP_PARAM + self.index] = min(
            max(value, self.low), self.high
        )
        _shared.publish()


class _Switch(_Param):
    """An on/off parameter; it reads back as a bool (the sound crossfades between the two)."""

    def __get__(self, effect, owner=None):
        if effect is None:
            return self
        return super().__get__(effect, owner) >= 0.5

    def __set__(self, effect, value: bool) -> None:
        super().__set__(effect, 1.0 if value else 0.0)


class Effect:
    """A sound effect: put it in ``synth.fx`` or ``kiln.master.fx``.

    The subclasses are the effects: ``Delay``, ``Reverb``, ``Chorus``, ``Flanger``, ``Phaser``,
    ``Drive`` and ``Bitcrush``. Their attributes are parameters: set them at any
    time, and the sound glides to the new value over about 20 ms. Numbers outside
    a parameter's range are clamped. Every effect has ``mix``, from 0 (dry: the
    sound passes unchanged, bit for bit) to 1 (only the effect).

    An effect is in one list at a time. It keeps its state (an echo still
    ringing, a reverb tail) while it stays in a list; a new effect starts silent.

    Raises:
        ImportError: The "sound" extra is not installed.
        RuntimeError: Too many effects at once (64), or no effect memory left.
    """

    _TYPE: int | None = None

    def __init__(self) -> None:
        if self._TYPE is None:
            raise TypeError("Effect is a base class; create a Delay, Reverb, ...")
        self._slot = None
        self._owner = None
        _shared.require_sound_extra()
        from kiln.sound import _fntable
        from kiln.sound._atomics import publish

        _fntable.install(self._TYPE)  # this type's compiled function, before it can play

        memory = FX_MEMORY[self._TYPE]
        slot, offset = _shared.alloc_effect(memory)
        self._slot, self._memory, self._memory_len = slot, offset, memory
        record = self._record = FXP_OFF + slot * FXP_W
        block = _shared.block
        # Free and invalid first (the kernel skips generation 0), then the record and
        # the cleared memory, then the type, and the new generation last, after a fence:
        # the audio thread resets its state when it meets that generation.
        block[record + FXP_TYPE] = FX_NONE
        publish(block, record + FXP_GEN, 0.0)
        block[record + FXP_MEM] = offset
        block[record + FXP_MEM_LEN] = memory
        block[record + FXP_PRESENCE] = 1.0
        block[record + FXP_PARAM : record + FXP_W] = 0.0
        block[offset : offset + memory] = 0.0
        publish(block, record + FXP_TYPE, float(self._TYPE))
        publish(block, record + FXP_GEN, float(next(_generations)))

    def _set(self, **values) -> None:
        for name, value in values.items():
            setattr(self, name, value)

    def __del__(self) -> None:
        slot = getattr(self, "_slot", None)
        if slot is not None:
            self._slot = None
            _shared.release_effect(slot, self._memory, self._memory_len)


class Delay(Effect):
    """Echoes: the sound repeats after ``time``, each repeat ``feedback`` times quieter.

    Ported from STK's DelayL and Echo (Perry Cook and Gary Scavone). For echoes
    in time with a tempo, give ``time`` in beats: ``60 / bpm * 0.75`` is a dotted
    eighth. Gliding ``time`` bends the repeats, like a tape echo.

        echo = kiln.Delay(time=60 / 122 * 0.75, feedback=0.45, ping_pong=True)
        synth.fx = [echo]

    Args:
        time: Seconds between repeats, 0.001 to 2.5 (at most 2.7 s at 48 kHz).
        feedback: How much of each repeat comes back, 0 to 0.98.
        tone: Brightness of the repeats, 0 (each repeat darker) to 1 (unchanged).
        ping_pong: True bounces the repeats between left and right.
        mix: Dry 0 to wet 1.
    """

    _TYPE = FX_DELAY
    time = _Param(DL_TIME, 0.001, 2.5, "Seconds between repeats.")
    feedback = _Param(DL_FEEDBACK, 0.0, 0.98, "How much of each repeat comes back.")
    tone = _Param(DL_TONE, 0.0, 1.0, "Brightness of the repeats.")
    ping_pong = _Switch(DL_PING_PONG, 0.0, 1.0, "Repeats bounce between left and right.")
    mix = _Param(DL_MIX, 0.0, 1.0, "Dry 0 to wet 1.")

    def __init__(
        self,
        time: float = 0.375,
        feedback: float = 0.4,
        tone: float = 0.6,
        ping_pong: bool = False,
        mix: float = 0.3,
    ) -> None:
        super().__init__()
        self._set(time=time, feedback=feedback, tone=tone, ping_pong=ping_pong, mix=mix)


class Reverb(Effect):
    """A plate reverb: the sound blooms into a room-like tail.

    Jon Dattorro's plate (1997), the classic
    studio-plate algorithm, not FreeVerb.

        synth.fx = [kiln.Reverb(size=0.8, decay=3.0, mix=0.3)]

    Args:
        size: How big the plate is, 0 to 1: small and dense to large and spacious.
        decay: Seconds the tail takes to fall by 60 dB (RT60), 0.1 to 20.
        damping: 0 (bright tail) to 1 (highs die out quickly, a darker room).
        mix: Dry 0 to wet 1.
    """

    _TYPE = FX_REVERB
    size = _Param(RV_SIZE, 0.0, 1.0, "Plate size, 0 to 1.")
    decay = _Param(RV_DECAY, 0.1, 20.0, "Tail length (RT60), seconds.")
    damping = _Param(RV_DAMPING, 0.0, 1.0, "How fast the highs die out.")
    mix = _Param(RV_MIX, 0.0, 1.0, "Dry 0 to wet 1.")

    def __init__(
        self, size: float = 0.7, decay: float = 2.0, damping: float = 0.3, mix: float = 0.25
    ) -> None:
        super().__init__()
        self._set(size=size, decay=decay, damping=damping, mix=mix)


class Chorus(Effect):
    """The Roland Juno-60's chorus: a slow shimmer that spreads the sound wide.

    A bucket-brigade-style delay swept by a
    triangle, read in opposite phase on left and right.

    Args:
        rate: LFO speed, Hz, 0.05 to 10 (0.513 is the Juno's mode I, 0.863 mode II).
        depth: Sweep depth, 0 to 1 (1 is the Juno's, 1.7 to 5.4 ms).
        mix: Dry 0 to wet 1 (0.5, half and half, is the Juno's).
    """

    _TYPE = FX_CHORUS
    rate = _Param(CH_RATE, 0.05, 10.0, "LFO speed, Hz.")
    depth = _Param(CH_DEPTH, 0.0, 1.0, "Sweep depth.")
    mix = _Param(CH_MIX, 0.0, 1.0, "Dry 0 to wet 1.")

    def __init__(self, rate: float = 0.513, depth: float = 1.0, mix: float = 0.5) -> None:
        super().__init__()
        self._set(rate=rate, depth=depth, mix=mix)


class Flanger(Effect):
    """A flanger: a jet-plane whoosh from a very short, sweeping delay.

    Args:
        rate: LFO speed, Hz, 0.01 to 10.
        depth: Sweep depth, 0 to 1 (the delay sweeps from 0.3 ms up to 4.3 ms).
        feedback: Resonance, -0.95 to 0.95 (negative sounds hollow).
        mix: Dry 0 to wet 1 (0.5 gives the deepest notches).
    """

    _TYPE = FX_FLANGER
    rate = _Param(FL_RATE, 0.01, 10.0, "LFO speed, Hz.")
    depth = _Param(FL_DEPTH, 0.0, 1.0, "Sweep depth.")
    feedback = _Param(FL_FEEDBACK, -0.95, 0.95, "Resonance.")
    mix = _Param(FL_MIX, 0.0, 1.0, "Dry 0 to wet 1.")

    def __init__(
        self, rate: float = 0.2, depth: float = 0.7, feedback: float = 0.5, mix: float = 0.5
    ) -> None:
        super().__init__()
        self._set(rate=rate, depth=depth, feedback=feedback, mix=mix)


class Phaser(Effect):
    """A phaser: notches that sweep up and down the spectrum.

    Four swept all-pass stages, as in the MXR
    Phase 90.

    Args:
        rate: LFO speed, Hz, 0.01 to 10.
        depth: Sweep width, 0 to 1 (1 sweeps 3 octaves either side of 700 Hz).
        feedback: Resonance, -0.9 to 0.9.
        mix: Dry 0 to wet 1 (0.5 gives the deepest notches).
    """

    _TYPE = FX_PHASER
    rate = _Param(PH_RATE, 0.01, 10.0, "LFO speed, Hz.")
    depth = _Param(PH_DEPTH, 0.0, 1.0, "Sweep width.")
    feedback = _Param(PH_FEEDBACK, -0.9, 0.9, "Resonance.")
    mix = _Param(PH_MIX, 0.0, 1.0, "Dry 0 to wet 1.")

    def __init__(
        self, rate: float = 0.4, depth: float = 0.7, feedback: float = 0.3, mix: float = 0.5
    ) -> None:
        super().__init__()
        self._set(rate=rate, depth=depth, feedback=feedback, mix=mix)


class Drive(Effect):
    """Saturation: from warm to fuzzy, adding odd harmonics.

    A ``tanh`` waveshaper, oversampled four
    times and anti-aliased, so loud driven highs do not fold back as grit.

    Args:
        drive: 0 (gentle) to 1 (36 dB into the curve: fuzz).
        mix: Dry 0 to wet 1.
    """

    _TYPE = FX_DRIVE
    drive = _Param(DR_DRIVE, 0.0, 1.0, "Amount, 0 to 1.")
    mix = _Param(DR_MIX, 0.0, 1.0, "Dry 0 to wet 1.")

    def __init__(self, drive: float = 0.5, mix: float = 1.0) -> None:
        super().__init__()
        self._set(drive=drive, mix=mix)


class Bitcrush(Effect):
    """Lo-fi: fewer bits and a lower sample rate, like old samplers and game consoles.

    Args:
        bits: Bit depth, 1 to 16 (4 bits is 16 levels); fractions blend smoothly.
        rate: Sample rate it holds the sound at, Hz, 100 to 48000 (no filter: it aliases).
        mix: Dry 0 to wet 1.
    """

    _TYPE = FX_BITCRUSH
    bits = _Param(BC_BITS, 1.0, 16.0, "Bit depth.")
    rate = _Param(BC_RATE, 100.0, 48000.0, "Sample-and-hold rate, Hz.")
    mix = _Param(BC_MIX, 0.0, 1.0, "Dry 0 to wet 1.")

    def __init__(self, bits: float = 8.0, rate: float = 11025.0, mix: float = 1.0) -> None:
        super().__init__()
        self._set(bits=bits, rate=rate, mix=mix)


def _set_chain(row: int, effects, current: list) -> list:
    """Publishes ``effects`` as chain ``row`` and returns the new list (the owner keeps it).

    Fills the half of the double-buffered row that the audio thread is not reading,
    then flips the selector after a fence: the kernel sees the old chain or the new
    one, whole.
    """
    effects = list(effects)
    for effect in effects:
        if not isinstance(effect, Effect):
            raise TypeError(f"fx takes Effect objects (Delay, Reverb, ...), got {effect!r}")
        if effect._owner is not None and effect._owner != row:
            raise ValueError("this effect is already in another fx list; create another one")
    if len({id(e) for e in effects}) != len(effects):
        raise ValueError("an effect can only appear once in an fx list")
    if len(effects) > MAX_CHAIN:
        raise ValueError(f"an fx list holds at most {MAX_CHAIN} effects")
    if not effects and not current:
        return []
    from kiln.sound._atomics import publish

    block = _shared.block
    c = _shared.chain(row)
    half = 0 if block[c] != 0.0 else 1  # the half the audio thread is not reading
    base = c + 1 + half * (1 + MAX_CHAIN)
    block[base + 1 : base + 1 + MAX_CHAIN] = 0.0
    for i, effect in enumerate(effects):
        block[base + 1 + i] = effect._slot
    block[base] = len(effects)
    publish(block, c, float(half))
    for effect in current:
        effect._owner = None
    for effect in effects:
        effect._owner = row
    _shared.publish()
    return effects


def _clear_chain(row: int) -> None:
    """Empties chain ``row`` (its instrument is gone); safe at any time, no Numba needed."""
    c = _shared.chain(row)
    block = _shared.block
    block[c + 1] = 0.0
    block[c + 2 + MAX_CHAIN] = 0.0


class Limiter:
    """The master limiter: always on, it keeps the output at or under ``ceiling``.

    A lookahead brickwall limiter on the master
    bus, after ``kiln.master.fx``. It sees each peak ``lookahead`` seconds before
    it plays and turns the gain down smoothly just enough, so no sample goes over
    the ceiling and nothing clips; below the ceiling it changes nothing. The price
    is ``lookahead`` seconds of latency (2 ms by default). Reach it as
    ``kiln.master.limiter``.

    Attributes:
        ceiling: The highest output level, dBFS, -40 to 0 (default -1).
        release: How fast the gain comes back after a peak, seconds, 0.05 to 2
            (default 0.1). It starts 20 ms after the peak, so a held note or chord
            is turned down evenly, without distortion.
        lookahead: How far ahead it looks, seconds, 0 to 0.005 (default 0.002). It
            is also the latency it adds; changing it restarts the limiter (a click).
        reduction: The most the limiter has turned the gain down since you last
            read it, dB (0 or negative); reading it starts over, so read it once a
            frame for a meter. Read-only.
    """

    @property
    def ceiling(self) -> float:
        """The highest output level, dBFS."""
        return float(_shared.block[LIM_OFF + LIM_CEILING])

    @ceiling.setter
    def ceiling(self, value: float) -> None:
        _set_setting(LIM_CEILING, value, -40.0, 0.0, "ceiling")

    @property
    def release(self) -> float:
        """Seconds the gain takes to come back after a peak."""
        return float(_shared.block[LIM_OFF + LIM_RELEASE])

    @release.setter
    def release(self, value: float) -> None:
        _set_setting(LIM_RELEASE, value, 0.05, 2.0, "release")

    @property
    def lookahead(self) -> float:
        """Seconds it looks ahead, which is also the latency it adds."""
        return float(_shared.block[LIM_OFF + LIM_LOOKAHEAD])

    @lookahead.setter
    def lookahead(self, value: float) -> None:
        _set_setting(LIM_LOOKAHEAD, value, 0.0, LIM_MAX_S, "lookahead")

    @property
    def reduction(self) -> float:
        """The most gain reduction since the last read, dB (0 when the limiter was idle)."""
        gain = float(_shared.block[LIM_OFF + LIM_REDUCTION])
        _shared.block[LIM_OFF + LIM_REDUCTION] = 1.0
        return 20.0 * math.log10(gain) if 0.0 < gain < 1.0 else 0.0


def _set_setting(index: int, value: float, low: float, high: float, name: str) -> None:
    value = float(value)
    if math.isnan(value):
        raise ValueError(f"{name} cannot be NaN")
    _shared.block[LIM_OFF + index] = min(max(value, low), high)
    _shared.publish()


class Master:
    """The master bus: everything you hear passes through it.

    Reach it as ``kiln.master``.

        kiln.master.fx = [kiln.Reverb(mix=0.2)]   # every instrument, one room
        kiln.master.limiter.ceiling = -3.0

    Attributes:
        fx: The effects every instrument goes through, in order (a list; empty by
            default). Assign a new list to change them; it swaps in whole, without
            a glitch. When a sketch's window closes, the list is emptied.
        limiter: The always-on output ``Limiter``.
    """

    def __init__(self) -> None:
        self._fx: list = []
        self.limiter = Limiter()

    @property
    def fx(self) -> list:
        """The master's effects, in order (a copy: assign a list to change them)."""
        return list(self._fx)

    @fx.setter
    def fx(self, effects) -> None:
        self._fx = _set_chain(MASTER, effects, self._fx)
        if self._fx and _clear_master not in _state.reset_hooks:
            _state.reset_hooks.append(_clear_master)  # a sketch's effects end with it


def _clear_master() -> None:
    """Empties ``kiln.master.fx`` when a run ends, as the Sequencer stops there."""
    if master._fx:
        master.fx = []


master = Master()
