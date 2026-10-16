"""The agents' crowd (``KIND_CROWD``) for the function table: everyone else, as one sound.

``kiln.agents.Voices`` hears the agents beyond its foreground and its bank as statistics
only, which it writes as the crowd instrument's controls (``_shared``, ``CROWD_*``): how
many they are, their mean pitch and its spread, one agent's loudness and the rhythm's
mean gain over them. The crowd voice turns them into a breath of noise in two bands, at
the mean pitch and an octave above (at half its level), each as wide as the pitches
spread, and as loud as that many agents together (``sqrt(count)`` times one, as
unrelated sounds add). The statistics glide over ``CROWD_GLIDE_S``: they move once a
frame. ``a`` is the voice record; ``left`` the scratch it adds into.
"""

import math

from numba import cfunc, njit
from numba.np.numpy_support import carray

from kiln.sound._shared import (
    AG_FADE_S,
    AG_GAIN,
    AG_PRIV,
    CROWD_COUNT,
    CROWD_GLIDE_S,
    CROWD_LEVEL,
    CROWD_LOUDNESS,
    CROWD_PITCH,
    CROWD_SPREAD,
    P_CTRL,
    PARAM_OFF,
    PARAM_W,
    V_ACTIVE,
    V_GATE,
    V_INSTR,
    V_STATE,
)
from kiln.sound.dsp import filter as flt
from kiln.sound.dsp import osc
from kiln.sound.fxc import OPTIONS, SIGNATURE

# Its state, from AG_PRIV: the noise, the two bands' filters, then the glided statistics.
RNG = 0
BAND = 1  # 2 slots
OCTAVE = 3  # 2 slots
PITCH = 5  # log2 Hz
SPREAD = 6  # octaves
LEVEL = 7  # amplitude
UPPER = 0.5  # the octave band's level
_JIT = {"cache": True, "nogil": True, "error_model": "numpy"}


@njit(**_JIT)
def _band(freq, half, sr):
    """``(g, damping, gain)`` of a band-pass at ``freq`` whose -3 dB band is ``2 * half * freq``
    wide, with the gain that gives white noise in [-1, 1) an RMS of 1 through it."""
    freq = min(freq, 0.4 * sr)
    # the band's noise power is (1/3) (pi/2) (2 half freq) / (sr/2), its peak gain 1 / (2 half)
    return flt.prewarp(freq, sr), half, math.sqrt(6.0 * half * sr / (math.pi * freq))


@njit(**_JIT)
def render(st, v, t0, left, right, n, sr):
    """Adds crowd voice ``v``, ``n`` samples, at ``left``."""
    p = PARAM_OFF + int(st[v + V_INSTR]) * PARAM_W + P_CTRL
    s = v + V_STATE
    q = s + AG_PRIV
    g0 = st[s + AG_GAIN]
    step = n / (AG_FADE_S * sr)
    g1 = min(g0 + step, 1.0) if st[v + V_GATE] > 0.0 else max(g0 - step, 0.0)
    count = max(st[p + CROWD_COUNT], 0.0)
    level = st[p + CROWD_LEVEL] * math.sqrt(count) * max(st[p + CROWD_LOUDNESS], 0.0)
    e = math.exp(-n / (CROWD_GLIDE_S * sr))
    l0 = st[q + LEVEL]
    controls = level + st[p + CROWD_PITCH] + st[p + CROWD_SPREAD]
    if not (math.isfinite(controls) and math.isfinite(l0 + st[q + PITCH] + st[q + SPREAD])):
        # a NaN would stay in the level and the filters: this crowd starts afresh, and
        # stays silent for this block
        st[q + LEVEL] = st[q + PITCH] = st[q + SPREAD] = 0.0
        for i in range(4):  # the two bands' filter memory
            st[q + BAND + i] = 0.0
        l0 = level = 0.0
    l1 = level + (l0 - level) * e
    if abs(l1 - level) <= 1e-9:
        l1 = level
    if l0 != 0.0 or l1 != 0.0:
        pitch = math.log2(min(max(st[p + CROWD_PITCH], 30.0), 0.2 * sr))
        spread = min(max(st[p + CROWD_SPREAD], 0.05), 4.0)
        if l0 == 0.0:  # from silence: the statistics as they are
            st[q + PITCH], st[q + SPREAD] = pitch, spread
        st[q + PITCH] = pitch + (st[q + PITCH] - pitch) * e
        st[q + SPREAD] = spread + (st[q + SPREAD] - spread) * e
        freq = 2.0 ** st[q + PITCH]
        width = 2.0 ** (0.5 * st[q + SPREAD]) - 2.0 ** (-0.5 * st[q + SPREAD])  # of the band
        half = min(max(0.5 * width, 0.02), 1.0)
        ga, ra, na = _band(freq, half, sr)
        gb, rb, nb = _band(2.0 * freq, half, sr)
        norm = 1.0 / math.sqrt(1.0 + UPPER * UPPER)
        for i in range(n):
            g = (g0 + (g1 - g0) * (i + 1.0) / n) * (l0 + (l1 - l0) * (i + 1.0) / n) * norm
            w = osc.white(st, q + RNG)
            y = na * flt.svf_linear(st, q + BAND, w, ga, ra, flt.BANDPASS)
            y += UPPER * nb * flt.svf_linear(st, q + OCTAVE, w, gb, rb, flt.BANDPASS)
            st[left + i] += y * g
        flt.flush(st, q + BAND, 4)
    st[q + LEVEL] = l1
    st[s + AG_GAIN] = g1
    if g1 == 0.0 and st[v + V_GATE] == 0.0:
        st[v + V_ACTIVE] = 0.0


@cfunc(SIGNATURE, **OPTIONS)
def function(ptr, length, v, t0, left, right, n, sr):
    """Adds crowd voice ``v`` for one chunk at ``left``."""
    render(carray(ptr, (length,)), v, t0, left, right, n, sr)
