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
import sys
from typing import Any, Final

from numpy.typing import NDArray  # at run time: beartype resolves the return types

from kiln import _state
from kiln.sound import _shared
from kiln.sound._bind import Bindable
from kiln.sound._shared import (
    BC_BITS,
    BC_MIX,
    BC_RATE,
    CH_DEPTH,
    CH_MIX,
    CH_MODE,
    CH_RATE,
    CHAIN_SLOTS,
    CTRL_LOG_LEN,
    CTRL_LOG_OFF,
    CTRL_LOG_W,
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
    FX_FADE_S,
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
    H_BUFFER,
    H_CTRL_LOGN,
    H_SR,
    LIM_CEILING,
    LIM_LOOKAHEAD,
    LIM_MAX_S,
    LIM_OFF,
    LIM_PRE,
    LIM_REDUCTION,
    LIM_RELEASE,
    MASTER,
    MAX_CHAIN,
    PH_DEPTH,
    PH_FEEDBACK,
    PH_MIX,
    PH_RATE,
    PRE_GAIN_MAX_DB,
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

    def __get__(self, effect, owner=None) -> Any:  # the parameter, or its value
        if effect is None:
            return self
        return float(_shared.block[effect._record + FXP_PARAM + self.index])

    def __set__(self, effect, value: float) -> None:
        value = _shared.clamped(value, self.low, self.high, self.name)
        _shared.block[effect._record + FXP_PARAM + self.index] = value
        _shared.publish()


class _Switch(_Param):
    """An on/off parameter; it reads back as a bool (the sound crossfades between the two)."""

    def __get__(self, effect, owner=None) -> Any:  # the parameter, or its value
        if effect is None:
            return self
        return super().__get__(effect, owner) >= 0.5

    def __set__(self, effect, value: bool) -> None:
        super().__set__(effect, 1.0 if value else 0.0)


class _ChorusMode(_Param):
    """``Chorus.mode``: one of ``choices``, stored as its index; a Juno-60 mode also sets
    the chorus's rate and depth to its own (``Chorus.JUNO``)."""

    def __init__(self, index: int, choices: tuple[str, ...], doc: str) -> None:
        super().__init__(index, 0.0, len(choices) - 1.0, doc)
        self.choices = choices

    def __get__(self, effect, owner=None) -> Any:  # the parameter, or its value
        if effect is None:
            return self
        return self.choices[int(super().__get__(effect, owner))]

    def __set__(self, effect, value: str) -> None:
        if value not in self.choices:
            raise ValueError(f"{self.name} {value!r}: one of {', '.join(self.choices)}")
        if value in effect.JUNO:
            effect.rate, effect.depth = effect.JUNO[value]
        super().__set__(effect, float(self.choices.index(value)))


class Effect(Bindable):
    """A sound effect: put it in ``synth.fx`` or ``kiln.master.fx``.

    The subclasses are the effects: ``Delay``, ``Reverb``, ``Chorus``, ``Flanger``, ``Phaser``,
    ``Drive`` and ``Bitcrush``. Their attributes are parameters: set them at any
    time, and the sound glides to the new value over about 20 ms. Numbers outside
    a parameter's range are clamped. Every effect has ``mix``, from 0 (dry: the
    sound passes unchanged, bit for bit) to 1 (only the effect).

    An effect is in one list at a time. It keeps its state (an echo still
    ringing, a reverb tail) while it stays in a list; a new effect starts silent.

    Effects share one budget for the whole process: 64 at once, and memory for
    about 32 delays or 80 reverbs (a flanger or a chorus takes a little; a phaser,
    a drive or a bitcrush takes none). An effect gives its slot and memory back
    when nothing refers to it any more, not when it leaves its list: one kept on
    ``self``, in a list of your own, or by an app a test keeps after its run
    still counts. Drop such references once you are done with them (in
    ``App.exit``, say) when you build many apps in one process.

    Raises:
        ImportError: The "sound" extra is not installed.
        RuntimeError: Too many effects at once (64), or no effect memory left.

    See also: ``Instrument.fx``, ``Master``, ``Effect.bind``.
    """

    _TYPE: int | None = None

    def __init__(self) -> None:
        if self._TYPE is None:
            raise TypeError("Effect is a base class; create a Delay, Reverb, ...")
        self._slot = None
        self._owner = None  # the chain row it is in (also while fading out of it)
        self._fading_since = None  # H_FRAMES when it left its fx list, while it fades
        _shared.require_sound_extra()
        from kiln.sound import _fntable
        from kiln.sound._atomics import publish

        _fntable.install(self._TYPE)  # this type's compiled function, before it can play

        memory = FX_MEMORY[self._TYPE]
        try:
            slot, offset = _shared.alloc_effect(memory)
        except RuntimeError:  # effects still fading out of their lists hold memory: cut them
            _drop_fading()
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

    def _restart(self) -> None:
        """Clears the memory and publishes a new generation: the next use starts silent.

        Only while the effect is faded out (the kernel skips it): Python clears the
        memory, then the new generation makes the audio thread reset the state.
        """
        from kiln.sound._atomics import publish

        block = _shared.block
        block[self._memory : self._memory + self._memory_len] = 0.0
        publish(block, self._record + FXP_GEN, float(next(_generations)))

    def _bound_form(self, name: str) -> str:
        """``"switch"`` or ``"number"``: what kind of Parameter ``name`` can follow."""
        param = getattr(type(self), name, None)
        if not isinstance(param, _Param):
            known = ", ".join(
                sorted(k for k, v in vars(type(self)).items() if isinstance(v, _Param))
            )
            raise ValueError(f"{type(self).__name__} has no parameter {name!r}; it has {known}")
        if isinstance(param, _ChorusMode):
            raise ValueError(
                f"{type(self).__name__}.{name} is a choice ({', '.join(param.choices)}), "
                f"not a number: set it, it can't be bound to a Parameter"
            )
        return "switch" if isinstance(param, _Switch) else "number"

    def _bound_write(self, name: str, value) -> None:
        setattr(self, name, value)

    def _set(self, **values) -> None:
        for name, value in values.items():
            setattr(self, name, value)

    def __del__(self) -> None:
        slot = getattr(self, "_slot", None)
        if slot is not None:
            self._slot = None
            self._unbind_all()
            if _shared is not None:  # None at interpreter exit: nothing to give back then
                _shared.release_effect(slot, self._memory, self._memory_len)


class Delay(Effect):
    """Echoes: the sound repeats after ``time``, each repeat ``feedback`` times quieter.

    Ported from STK's DelayL and Echo (Perry Cook and Gary Scavone). For echoes
    in time with a tempo, give ``time`` in beats: ``60 / bpm * 0.75`` is a dotted
    eighth. Gliding ``time`` bends the repeats, like a tape echo.

        echo = kiln.Delay(time=60 / 122 * 0.75, feedback=0.45, ping_pong=True)
        synth.fx = [echo]

    Args:
        time: Seconds between repeats, 0.001 to 2.5. The line holds 131,072 samples, so
            above 52 kHz the longest is shorter: 1.36 s at 96 kHz.
        feedback: How much of each repeat comes back, 0 to 0.98.
        tone: Brightness of the repeats, 0 (each repeat darker) to 1 (unchanged).
        ping_pong: True bounces the repeats between left and right.
        mix: Dry 0 to wet 1.

    See also: ``Reverb``, ``Effect``, ``Master``.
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

    Jon Dattorro's plate (1997), the classic studio-plate algorithm, not
    FreeVerb.

        synth.fx = [kiln.Reverb(size=0.8, decay=3.0, mix=0.3)]

    Args:
        size: How big the plate is, 0 to 1: small and dense to large and spacious.
        decay: Seconds the tail takes to fall by 60 dB (RT60), 0.1 to 20; within about
            10 % from 1 s up. Shorter settings come out a little longer, since the
            plate's own loop sets a floor (0.5 s measures about 0.64 s at size 0.7).
        damping: 0 (bright tail) to 1 (highs die out quickly, a darker room).
        mix: Dry 0 to wet 1.

    See also: ``Delay``, ``Effect``, ``Master``.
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

    A bucket-brigade-style delay swept by a triangle, read in opposite phase on
    left and right.

    ``mode`` picks the Juno-60's own buttons, modelled on its circuit: "I" (a 0.5 Hz
    triangle), "II" (0.8 Hz) and "I+II" (both pressed: a fast 8 Hz sine, its sweep 0.13
    of the others'). They run the MN3009 BBD's 1.5 to 4.9 ms delay between its
    5th-order input and output low-passes, about 6.5 and 8.8 kHz (Holters & Parker,
    DAFx-18), so the wet sound is darker than "free"'s. Choosing one sets ``rate`` and
    ``depth`` to its values (``dsp.fx`` cites the sources); the BBD's hiss is not
    modelled (no published level). "free", the default, is the chorus as it was: any
    rate and depth, 1.66 to 5.35 ms, 9 kHz filters.

        kiln.Chorus(mode="II")

    Args:
        rate: LFO speed, Hz, 0.05 to 10 (0.513 is the Juno's mode I, 0.863 mode II).
        depth: Sweep depth, 0 to 1 (1 is the Juno's, 1.7 to 5.4 ms).
        mix: Dry 0 to wet 1 (0.5, half and half, is the Juno's).
        mode: "free" (default), "I", "II" or "I+II". A Juno mode sets ``rate`` and
            ``depth`` to its own (set them afterwards to depart from it).

    See also: ``Flanger``, ``Phaser``, ``Effect``.
    """

    _TYPE = FX_CHORUS
    # The Juno-60 modes' (rate Hz, depth): dsp.fx's sources (juno-60-numbers.md section 7).
    JUNO = {"I": (0.5, 1.0), "II": (0.8, 1.0), "I+II": (8.0, 0.13)}
    rate = _Param(CH_RATE, 0.05, 10.0, "LFO speed, Hz.")
    depth = _Param(CH_DEPTH, 0.0, 1.0, "Sweep depth.")
    mix = _Param(CH_MIX, 0.0, 1.0, "Dry 0 to wet 1.")
    mode = _ChorusMode(CH_MODE, ("free", "I", "II", "I+II"), "free, or a Juno-60 mode.")

    def __init__(
        self, rate: float = 0.513, depth: float = 1.0, mix: float = 0.5, mode: str = "free"
    ) -> None:
        super().__init__()
        self._set(rate=rate, depth=depth, mix=mix, mode=mode)


class Flanger(Effect):
    """A flanger: a jet-plane whoosh from a very short, sweeping delay.

    Args:
        rate: LFO speed, Hz, 0.01 to 10.
        depth: Sweep depth, 0 to 1 (the delay sweeps from 0.3 ms up to 4.3 ms).
        feedback: Resonance, -0.95 to 0.95 (negative sounds hollow).
        mix: Dry 0 to wet 1 (0.5 gives the deepest notches).

    See also: ``Chorus``, ``Phaser``, ``Effect``.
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

    Four swept all-pass stages, as in the MXR Phase 90.

    Args:
        rate: LFO speed, Hz, 0.01 to 10.
        depth: Sweep width, 0 to 1 (1 sweeps 3 octaves either side of 700 Hz).
        feedback: Resonance, -0.9 to 0.9.
        mix: Dry 0 to wet 1 (0.5 gives the deepest notches).

    See also: ``Chorus``, ``Flanger``, ``Effect``.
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

    A ``tanh`` waveshaper, oversampled four times and anti-aliased, so loud
    driven highs do not fold back as grit.

    Args:
        drive: 0 (gentle) to 1 (36 dB into the curve: fuzz).
        mix: Dry 0 to wet 1.

    See also: ``Bitcrush``, ``Effect``, ``Master.gain``.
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

    See also: ``Drive``, ``Effect``, ``Master``.
    """

    _TYPE = FX_BITCRUSH
    bits = _Param(BC_BITS, 1.0, 16.0, "Bit depth.")
    rate = _Param(BC_RATE, 100.0, 48000.0, "Sample-and-hold rate, Hz.")
    mix = _Param(BC_MIX, 0.0, 1.0, "Dry 0 to wet 1.")

    def __init__(self, bits: float = 8.0, rate: float = 11025.0, mix: float = 1.0) -> None:
        super().__init__()
        self._set(bits=bits, rate=rate, mix=mix)


# Each row's chain as the kernel sees it: the fx list plus the effects fading out of it.
_rows: dict[int, list] = {}


def _set_chain(row: int, effects) -> list:
    """Publishes ``effects`` as chain ``row`` and returns the new list (the owner keeps it).

    The old chain and the new list are merged in order: an effect that leaves stays in
    the chain, fading out over ``FX_FADE_S``, and one that arrives fades in, so the
    change is smooth. An effect fading out of another list is taken from it at once; if
    the audio thread is in the middle of a buffer it may still run it there once more,
    so in that one buffer it runs in both lists (a moved effect's sound can stutter
    once). An effect back in a list after it faded out starts silent, with its memory
    cleared. The chain is written through the seqlock (``_shared``), so the kernel
    always reads a whole chain.
    """
    effects = list(effects)
    for effect in effects:
        if not isinstance(effect, Effect):
            raise TypeError(f"fx takes Effect objects (Delay, Reverb, ...), got {effect!r}")
        if effect._owner is not None and effect._owner != row and effect._fading_since is None:
            raise ValueError("this effect is already in another fx list; create another one")
    if len({id(e) for e in effects}) != len(effects):
        raise ValueError("an effect can only appear once in an fx list")
    if len(effects) > MAX_CHAIN:
        raise ValueError(f"an fx list holds at most {MAX_CHAIN} effects")
    for effect in effects:
        if effect._owner is not None and effect._owner != row:  # fading out elsewhere
            other = effect._owner
            _write(other, [e for e in _rows.get(other, []) if e is not effect])
    chain = _merge([e for e in _rows.get(row, []) if not _faded(e)], effects)
    while len(chain) > CHAIN_SLOTS:  # too many still fading: the oldest go at once
        chain.remove(min((e for e in chain if e._fading_since is not None),
                         key=lambda e: e._fading_since))  # fmt: skip
    now = _shared.block[_shared.H_FRAMES]
    for effect in chain:
        playing = any(effect is e for e in effects)
        if playing and effect._fading_since is not None and _faded(effect):
            effect._restart()  # back after fading out: start silent, not on its frozen tail
        if playing:
            effect._fading_since = None
        elif effect._fading_since is None:
            effect._fading_since = now
        _shared.block[effect._record + FXP_PRESENCE] = 1.0 if playing else 0.0
    _write(row, chain)
    return effects


def _drop_fading() -> None:
    """Takes every effect still fading out of its list out at once (memory is short).

    The fade is cut, so it may click; it frees their slots and memory, after the
    audio thread is done with them (up to ``RECLAIM_BUFFERS`` buffers, waited for here).
    """
    import time

    _cut_fading()  # in a function: no reference to the dropped effects survives it
    if _shared.engine_running():
        block = _shared.block
        wait = (_shared.RECLAIM_BUFFERS + 1) * block[H_BUFFER] / block[H_SR]
        time.sleep(wait)
    _shared.reclaim_effects()


def _cut_fading() -> None:
    """Rewrites every chain without its fading effects (they are then referenced nowhere)."""
    for row in list(_rows):
        chain = _rows[row]
        if any(e._fading_since is not None for e in chain):
            _write(row, [e for e in chain if e._fading_since is None])


def _faded(effect) -> bool:
    """True once an effect that left its list has finished fading out."""
    if effect._fading_since is None:
        return False
    block = _shared.block
    done = FX_FADE_S * block[H_SR] + 2 * block[H_BUFFER]
    return bool(block[_shared.H_FRAMES] - effect._fading_since >= done)


def _merge(old: list, new: list) -> list:
    """``new`` with the effects of ``old`` that it drops kept in place (an ordered merge).

    The effects common to both keep their order where they can (the longest common
    subsequence); one that moved is taken at its new place, an instant change.
    """
    n, m = len(old), len(new)
    common = [[0] * (m + 1) for _ in range(n + 1)]
    for i in reversed(range(n)):
        for j in reversed(range(m)):
            if old[i] is new[j]:
                common[i][j] = common[i + 1][j + 1] + 1
            else:
                common[i][j] = max(common[i + 1][j], common[i][j + 1])
    merged, i, j = [], 0, 0
    while i < n or j < m:
        if i < n and j < m and old[i] is new[j]:
            merged.append(new[j])
            i, j = i + 1, j + 1
        elif j == m or (i < n and common[i + 1][j] >= common[i][j + 1]):
            if not any(old[i] is e for e in new):
                merged.append(old[i])  # leaving: it fades out where it was
            i += 1
        else:
            merged.append(new[j])
            j += 1
    return merged


def _write(row: int, chain: list) -> None:
    """Publishes ``chain`` as row ``row`` through the seqlock: the free half, then the version."""
    from kiln.sound._atomics import publish

    block = _shared.block
    c = _shared.chain(row)
    version = block[c]
    # A fence first (republishing the same version), so the writes below cannot become
    # visible before an earlier publication of this row.
    publish(block, c, version)
    base = c + 1 + ((int(version) + 1) & 1) * (1 + CHAIN_SLOTS)
    block[base + 1 : base + 1 + CHAIN_SLOTS] = -1.0
    for i, effect in enumerate(chain):
        block[base + 1 + i] = effect._slot
    block[base] = len(chain)
    publish(block, c, version + 1.0)
    for effect in _rows.get(row, []):
        if not any(effect is e for e in chain):
            effect._owner = None
            effect._fading_since = None
    for effect in chain:
        effect._owner = row
    if chain:
        _rows[row] = chain
    else:
        _rows.pop(row, None)
    _shared.publish()


def _clear_chain(row: int) -> None:
    """Empties chain ``row`` at once (its instrument is new, or gone). Safe in ``__del__``."""
    block = _shared.block
    c = _shared.chain(row)
    block[c + 1] = 0.0
    block[c + 2 + CHAIN_SLOTS] = 0.0
    # The same half, a new version: a reader mid-copy starts over. Published through the
    # fence, so the emptied counts cannot become visible after the version.
    try:
        from kiln.sound._atomics import publish

        publish(block, c, block[c] + 2.0)
    except Exception:  # interpreter exit (publish may be None): no audio thread is reading
        block[c] += 2.0
    for effect in _rows.pop(row, []):
        effect._owner = None
        effect._fading_since = None


class Limiter:
    """The master limiter: always on, it keeps the output at or under ``ceiling``.

    A lookahead brickwall limiter on the master bus, after ``kiln.master.fx``. It
    sees each peak ``lookahead`` seconds before it plays and turns the gain down
    smoothly just enough, so no sample goes over the ceiling and nothing clips;
    below the ceiling it changes nothing. The price is ``lookahead`` seconds of
    latency (2 ms by default). Reach it as ``kiln.master.limiter``.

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

    See also: ``Master``, ``Master.gain``, ``Drive``.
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
    _shared.block[LIM_OFF + index] = _shared.clamped(value, low, high, name)
    _shared.publish()
    _register_clear_master()


class _Listened:
    """Reading a sound back, to drive visuals: ``level()``, ``spectrum()`` and ``waveform()``.

    The readings come from ``kiln.sound.analysis`` (which loads Numba on first use).
    """

    _source = "output"

    def level(self) -> float:
        """Returns how loud the sound is right now, from 0 to 1.

        The level is the RMS (root mean square) of the newest 1024 samples (21 ms
        at 48 kHz), so a sine of peak 0.5 (-6 dBFS) reads 0.354 and a full-scale
        square wave reads 1.0. It is linear in amplitude, not decibels: quiet
        sounds read small, which suits sizes and brightness. A rise shows at once
        and a fall decays by 1/e every 0.12 s. Call it once per frame.

        The 21 ms window is shorter than the beating of a ``Synth``'s detuned voices,
        so its level moves by about 15% around its mean.

        Raises:
            ImportError: The "sound" extra is not installed.
        """
        from kiln.sound import analysis

        return analysis._level(self._source)

    def spectrum(self, bands: int = 128) -> "NDArray":
        """Returns the loudness of ``bands`` log-spaced pitch bands (40 Hz to 16 kHz), each 0 to 1.

        Ready-to-draw log bands in decibels, not raw linear FFT bins. Call it in
        ``draw()`` and size circles or bars by the values:

            levels = kiln.master.spectrum(32)
            for i, level in enumerate(levels):
                kiln.rect(i * 20, 400, 16, -level * 300)

        How it is measured:

        - **Samples:** the newest 2048 (42.7 ms at 48 kHz), at most one audio
          buffer old.
        - **Window and FFT:** a Hann window, then a real FFT. Each bin is scaled so a
          full-scale sine reads 0 dB, whatever the window.
        - **Bands:** log-spaced, so each band is the same musical interval wide:
          edge ``i`` is ``40 * (top / 40) ** (i / bands)`` Hz, where ``top`` is 16 kHz,
          or 0.45 of the sample rate if that is lower (at 48 kHz, 128 bands are about
          0.8 of a semitone each).
          A band reads the larger of its loudest bin and the spectrum at its centre;
          a band narrower than one bin (the lowest ones) reads only its centre, so
          low bands move smoothly.
        - **Scaling:** decibels from -80 dB (0.0) to 0 dB (1.0), linear in dB, so
          quiet detail shows and a sine at -6 dBFS reads 0.93.
        - **Smoothing:** as ``level``'s, a rise shows at once and a fall decays by
          1/e every 0.12 s. Call it once per frame, as the smoothing runs by the
          sound's clock, not by calls.

        The detuned voices of a ``Synth`` beat, so single harmonics shimmer a little.

        Args:
            bands: How many bands to return, 1 to 1024.

        Returns:
            A float64 NumPy array of ``bands`` values from 0 to 1, lowest pitch first.

        Raises:
            ImportError: The "sound" extra is not installed.
            ValueError: ``bands`` is out of range.
        """
        from kiln.sound import analysis

        return analysis._spectrum(bands, self._source)

    def waveform(self, n: int = 512) -> "NDArray":
        """Returns ``n`` of the newest samples (-1 to 1), for an oscilloscope line.

        The samples are not smoothed. To keep a steady picture, the line starts at
        the first rising zero crossing (the wave going from below zero to above it,
        after removing any DC offset) within the newest ``2 * n`` samples, as an
        oscilloscope's trigger does; a sound with no crossing (silence) returns the
        newest ``n`` samples as they are. At 48 kHz, 512 samples are 10.7 ms: two
        cycles of a 190 Hz note.

            wave = kiln.master.waveform(256)
            points = np.column_stack([np.linspace(0, 1024, 256), 384 - 200 * wave])

        Args:
            n: How many samples to return, 2 to 2048.

        Returns:
            A float64 NumPy array of ``n`` samples, oldest first.

        Raises:
            ImportError: The "sound" extra is not installed.
            ValueError: ``n`` is out of range.
        """
        from kiln.sound import analysis

        return analysis._waveform(n, self._source)


# live: the sample reaching the speaker, read once per frame (``_frame_clock``)
_clock: dict[str, float | None] = {"heard": None}


_live = _shared.engine_running  # a module name, so tests can pin it


def _heard(now: float) -> float | None:
    """The sample reaching the speaker, from the latest DAC time the kernel logged.

    Offline (no stream), the sample clock itself less the limiter's lookahead. None
    while the engine is busy reopening a lost stream: the caller keeps its last reading
    rather than wait.
    """
    engine = sys.modules.get("kiln.sound._engine")
    latency = _shared.limiter_latency()  # the master limiter's lookahead delays the sound
    if engine is None or not engine.is_open():
        return now - latency
    block = _shared.block
    logged = int(block[H_CTRL_LOGN])
    if logged == 0:
        return now - latency
    e = CTRL_LOG_OFF + ((logged - 1) % CTRL_LOG_LEN) * CTRL_LOG_W
    dac, first = block[e + 2], block[e + 3]  # that buffer's first sample reaches the DAC then
    try:
        stream_time = engine.stream_time(wait=False)
    except RuntimeError:  # the stream closed meanwhile
        return now - latency
    if stream_time is None:
        return None
    heard = first + (stream_time - dac) * block[H_SR]
    if dac <= 0.0 or not now - block[H_SR] <= heard <= now + block[H_BUFFER]:
        return now - latency  # no DAC time from this device, or an anchor from another stream
    return heard - latency


def _frame_clock() -> None:
    """Frame hook: reads the heard clock once, so every read in a frame agrees.

    Live, it also publishes a control entry, so the next frame has a fresh DAC time.
    """
    from kiln.sound._events import sample_time

    if not _live():
        _clock["heard"] = None
        return
    heard = _heard(sample_time(_shared.block))
    if heard is not None:  # else keep the last reading (a stream being reopened)
        _clock["heard"] = heard
    _shared.publish()


# Offline renders in progress (``offline.rendering``): while one is, sound is in use.
_offline_renders = 0
# How far past the samples rendered a timed event is still sure to fire on its sample:
# the audio thread may be mixing the next buffer while Python writes the event.
HORIZON_BUFFERS = 2


def _in_use() -> bool:
    """Whether sound is in use: the device is running, or an offline render is in progress.

    What a ``kiln.agents.Rhythm`` follows the heard clock by. Neither an engine that is
    loaded but stopped, nor a sample clock that has moved, counts: a render made once
    and left idle must not stop the clock that drawings follow.
    """
    return _offline_renders > 0 or _live()


def _heard_horizon() -> tuple[float, float]:
    """``(heard, horizon)`` in seconds, read now, not clamped at 0.

    ``heard`` is ``master.time`` read fresh (not the frame's reading), ``display_latency``
    included: the time to draw by. ``horizon`` is the earliest time a timed event written
    now still sounds on its sample, ``HORIZON_BUFFERS`` buffers past the samples rendered,
    on the sample clock's own base (``_sample_at``), which the latency does not move. A
    rule of time anchored at the horizon is heard exactly; the visuals, which follow
    ``heard``, meet the anchor ``horizon - heard`` later (the lag: the device's latency,
    the limiter's lookahead and the buffers ahead, less ``display_latency``; below 0 when
    the latency is larger, as the drawing is ahead of the sound by it).
    """
    from kiln.sound._events import sample_time

    block = _shared.block
    now = sample_time(block)
    heard = None
    if _live():
        heard = _heard(now)
        if heard is None:  # a stream being reopened: the frame's last reading
            heard = _clock["heard"]
    if heard is None:
        heard = now - _shared.limiter_latency()
    sr = float(block[H_SR])
    ahead = HORIZON_BUFFERS * float(block[H_BUFFER])
    return heard / sr + master._display_latency, (now + ahead) / sr


def _sample_at(seconds: float) -> float:
    """The sample of the clock (``H_FRAMES``) that plays a rule's time ``seconds``.

    The audio plays a rule of the heard clock on the sample clock as it is, so
    ``display_latency`` moves only the drawing, never the sound: the sample is heard when
    ``master.time`` reads ``seconds`` plus the latency, which is when a frame drawn at
    ``seconds`` is seen.
    """
    return seconds * float(_shared.block[H_SR])


def _hook_clock() -> None:
    """Has the frame loop read the heard clock once per frame (``master.time``).

    The end of the run takes the hook out again (``_clear_master``).
    """
    if _frame_clock not in _state.frame_hooks:
        _state.frame_hooks.append(_frame_clock)
    _register_clear_master()


class Mic(_Listened):
    """The microphone, read back: ``kiln.mic.level()``, ``.spectrum()``, ``.waveform()``.

    The first input channel of the stream; open one with
    ``SoundStream().open(input_channels=1)``. Without one, every reading is 0.

    See also: ``Master``, ``SoundStream``, ``Master.level``.
    """

    _source = "input"

    def __repr__(self) -> str:
        return "<kiln.mic>"


class Master(_Listened):
    """The master bus: everything you hear passes through it.

    Reach it as ``kiln.master``.

        kiln.master.fx = [kiln.Reverb(mix=0.2)]   # every instrument, one room
        kiln.master.limiter.ceiling = -3.0
        kiln.master.gain = 12                     # push the mix into the limiter
        kiln.master.volume = 0.5                  # half as loud at the speakers
        size = 100 * kiln.master.level()          # how loud it is now, 0 to 1

    ``level()``, ``spectrum()`` and ``waveform()`` read the mix back to drive
    visuals; ``kiln.mic`` reads the microphone the same way.

    Attributes:
        fx: The effects every instrument goes through, in order (a list; empty by
            default). Assign a new list to change them: effects that leave fade out
            and new ones fade in, over 20 ms, so it never clicks. When a sketch's
            window closes, the list is emptied.
        gain: Gain in dB applied to the whole mix just before the limiter, -24 to
            +24 (default 0). Raise it to push a mix into the limiter, which holds the
            peaks at its ceiling. It glides over 20 ms, so changing it never clicks.
        limiter: The always-on output ``Limiter``.
        volume: The level sent to the speakers, 0 (mute) to 1 (full, the default),
            after the limiter. The analysis is taken before it, so muting does not
            blank ``level()``, ``spectrum()`` or ``waveform()``.
        time: Seconds of sound heard so far, the clock to draw by (read-only); see
            ``display_latency``.
        display_latency: Seconds added to ``time`` for the delay between drawing a
            frame and seeing it, -1 to 1 (default 0).

    ``time`` is the clock a drawing should follow to line up with what is heard::

        kiln.circle(x, y, 50 + 10 * math.sin(kiln.master.time * 2 * math.pi))

    When a sketch's window closes, ``fx``, ``gain``, ``volume``, ``display_latency`` and
    the limiter's settings go back to their defaults, so every run starts from the same sound. Set
    them in ``setup`` (or before ``kiln.run``, for the first run).

    See also: ``Limiter``, ``Effect``, ``kiln.mic``.
    """

    def __repr__(self) -> str:
        return "<kiln.master>"

    def __init__(self) -> None:
        self._fx: list = []
        self._display_latency = 0.0
        self.limiter = Limiter()

    @property
    def gain(self) -> float:
        """The gain before the limiter, dB."""
        return float(_shared.block[LIM_OFF + LIM_PRE])

    @gain.setter
    def gain(self, value: float) -> None:
        _set_setting(LIM_PRE, value, -PRE_GAIN_MAX_DB, PRE_GAIN_MAX_DB, "gain")

    @property
    def volume(self) -> float:
        """The level sent to the speakers, 0 to 1 (clamped when set)."""
        return float(_shared.block[_shared.H_OUT_GAIN])

    @volume.setter
    def volume(self, volume: float) -> None:
        volume = _shared.clamped(volume, 0.0, 1.0, "master.volume")
        _shared.require_sound_extra()
        from kiln.sound._atomics import publish

        publish(_shared.block, _shared.H_OUT_GAIN, volume)
        _register_clear_master()

    @property
    def time(self) -> float:
        """Seconds of sound heard so far, plus ``display_latency``; never below 0.

        Live, it follows the sound reaching the speaker: the clock of the samples
        rendered, less the device's output latency (when the device reports it) and the
        master limiter's lookahead. Offline, it is the sample clock less the limiter's
        lookahead, over the sample rate. The frame loop reads it once per frame, so every
        read in a frame agrees. Offline it is monotonic; live it may step back by
        sub-millisecond jitter (the device's clock against the samples rendered), so
        take a difference of two readings as approximate. Draw by it what must line up
        with a sound (``Sequencer.beat`` counts on it); it runs on the audio clock, not
        ``kiln.clock.time``, and starts at 0 with the first buffer, not with the sketch.
        """
        from kiln.sound._events import sample_time

        block = _shared.block
        now = sample_time(block)
        heard = None
        if _live():
            _hook_clock()
            heard = _clock["heard"]
            if heard is None:
                heard = _heard(now)
        if heard is None:
            heard = now - _shared.limiter_latency()
        return max(heard / float(block[H_SR]) + self._display_latency, 0.0)

    @property
    def display_latency(self) -> float:
        """Seconds a frame takes from being drawn to being seen, added to ``time``.

        The sound's own delay is taken off already; what a display adds is not known to
        the audio device. Set it so a drawing lines up with the sound: positive when the
        picture is late (a slow display), negative when the sound is (wireless speakers).
        -1 to 1 (clamped), 0 by default. A latency above about ``LOOKAHEAD_S`` (0.1 s) plus
        the output latency and the limiter's lookahead makes ``Sequencer.heard()`` report
        hits late, when they are scheduled.
        """
        return self._display_latency

    @display_latency.setter
    def display_latency(self, seconds: float) -> None:
        seconds = float(seconds)
        if math.isnan(seconds):
            raise ValueError("display_latency cannot be NaN")
        self._display_latency = min(max(seconds, -1.0), 1.0)
        _register_clear_master()

    @property
    def fx(self) -> list:
        """The master's effects, in order (a copy: assign a list to change them)."""
        return list(self._fx)

    @fx.setter
    def fx(self, effects) -> None:
        self._fx = _set_chain(MASTER, effects)
        if self._fx:
            _register_clear_master()


def _register_clear_master() -> None:
    """Makes the end of a run undo what a sketch set on the master."""
    if _clear_master not in _state.reset_hooks:
        _state.reset_hooks.append(_clear_master)


# The limiter record's settings a run's end puts back, with ``master.fx``: (index, default).
_MASTER_DEFAULTS = (
    (LIM_CEILING, _shared.LIMITER_CEILING_DB),
    (LIM_RELEASE, _shared.LIMITER_RELEASE_S),
    (LIM_LOOKAHEAD, _shared.LIMITER_LOOKAHEAD_S),
    (LIM_PRE, 0.0),
)


def _clear_master() -> None:
    """Resets the master when a run ends, as the Sequencer stops there.

    ``master.gain``, the limiter's settings and ``master.volume`` go back to their
    defaults, and ``master.fx`` is emptied, so every run starts from the same sound
    (the end of a run, not its start: settings made before ``kiln.run`` still apply
    to that run). The effects fade out (a stream may still be playing), then the
    master row lets them go, so they don't outlive the sketch until the next
    assignment.
    """
    import time

    if _frame_clock in _state.frame_hooks:  # a run that read master.time hooked the frame loop
        _state.frame_hooks.remove(_frame_clock)
    _clock["heard"] = None
    block = _shared.block
    changed = False
    for index, default in _MASTER_DEFAULTS:
        if block[LIM_OFF + index] != default:  # lookahead restarts the limiter: only if set
            block[LIM_OFF + index] = default
            changed = True
    if changed:
        _shared.publish()
    if block[_shared.H_OUT_GAIN] != 1.0:
        from kiln.sound._atomics import publish

        publish(block, _shared.H_OUT_GAIN, 1.0)
    master._display_latency = 0.0
    if master._fx:
        master.fx = []
    if MASTER not in _rows:
        return
    if _shared.engine_running():
        block = _shared.block
        time.sleep(FX_FADE_S + 2 * block[H_BUFFER] / block[H_SR])
    _clear_chain(MASTER)


_clear_master._reset_order = 2  # type: ignore[attr-defined]  (last: notes release through it)

master: Final[Master] = Master()
"""The master bus, a ``Master``: ``kiln.master.fx``, ``kiln.master.level()``."""
mic: Final[Mic] = Mic()
"""The microphone, a ``Mic``: ``kiln.mic.level()``, ``kiln.mic.spectrum()``."""
