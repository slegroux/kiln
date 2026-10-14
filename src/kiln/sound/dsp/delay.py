"""The delay line, ported from STK (the Synthesis ToolKit, Perry Cook and Gary Scavone).

STK's licence is MIT-style; the credit is in Kiln's ``NOTICE``. The sfx phaser comb
(``dsp.sfxr``) runs on ``delay_l`` (STK's DelayL); the effects' lines (``dsp.fx``) use
the same interpolation on power-of-two buffers.

Stateful units take ``(st, o, ...)``: their state lives at ``st[o:]`` (see
``kiln.sound.dsp``).
"""

from numba import njit

_JIT = {"cache": True, "nogil": True, "error_model": "numpy"}


@njit(**_JIT)
def delay_l(st, o, length, x, delay):
    """One sample of a linearly interpolating delay line. ``length + 1`` slots.

    Ported from STK's DelayL: writes ``x``, then reads ``delay`` samples back,
    interpolating linearly between the two nearest samples, so the delay can
    be fractional and can sweep smoothly. A delay of 0 returns ``x``.

    Args:
        st, o: State: ``st[o]`` is the write index, ``st[o + 1 : o + 1 + length]``
            the samples.
        length: The buffer length in samples (the longest delay is ``length - 1``).
        x: Input sample.
        delay: Delay in samples, clamped to ``[0, length - 1]``.

    Returns:
        The input from ``delay`` samples ago.
    """
    write = int(st[o])
    st[o + 1 + write] = x
    delay = min(max(delay, 0.0), length - 1.0)
    read = write - delay
    if read < 0.0:
        read += length
    i = int(read)
    frac = read - i
    j = i + 1 if i + 1 < length else 0
    y = st[o + 1 + i] * (1.0 - frac) + st[o + 1 + j] * frac
    st[o] = float(write + 1 if write + 1 < length else 0)
    return y
