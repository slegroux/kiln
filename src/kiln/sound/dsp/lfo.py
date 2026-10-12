"""Low-frequency oscillator: sine, triangle, saw, square and sample-and-hold.

An LFO is a slow oscillator used to move something else: pitch (vibrato),
cutoff (wah) or pulse width (the chorus-like shimmer of PWM). Its output is in
``[-1, 1]``; the voice scales it by each target's amount. The phase is in
cycles; every shape starts at 0 going up, except the square (+1 for the first
half) and sample-and-hold (a new random value each cycle).

Stateful units take ``(st, o, ...)``: their state lives at ``st[o:]`` (see
``kiln.sound.dsp``).
"""

import math

from numba import njit

from kiln.sound.dsp.osc import white

_JIT = {"cache": True, "nogil": True, "error_model": "numpy"}

# Shapes, in the order of Synth's lfo_shape choices.
SINE = 0
TRIANGLE = 1
SAW = 2
SQUARE = 3
SAMPLE_HOLD = 4

LFO_SLOTS = 2


@njit(**_JIT)
def lfo(st, o, inc, shape, rng):
    """One sample of the LFO. Two slots: phase and the held random value.

    Args:
        st, o: State (phase in cycles, held value).
        inc: Phase increment per sample (rate over sample rate).
        shape: ``SINE``, ``TRIANGLE``, ``SAW``, ``SQUARE`` or ``SAMPLE_HOLD``.
        rng: Offset in ``st`` of a ``white`` noise slot, drawn once per cycle
            for sample-and-hold.

    Returns:
        The LFO value, in ``[-1, 1]``.
    """
    phase = st[o] + inc
    if phase >= 1.0:
        phase -= math.floor(phase)
        if shape == SAMPLE_HOLD:
            st[o + 1] = white(st, rng)
    st[o] = phase
    if shape == SINE:
        return math.sin(2.0 * math.pi * phase)
    if shape == TRIANGLE:
        if phase < 0.25:
            return 4.0 * phase
        if phase < 0.75:
            return 2.0 - 4.0 * phase
        return 4.0 * phase - 4.0
    if shape == SAW:
        return 2.0 * phase if phase < 0.5 else 2.0 * phase - 2.0
    if shape == SQUARE:
        return 1.0 if phase < 0.5 else -1.0
    return st[o + 1]
