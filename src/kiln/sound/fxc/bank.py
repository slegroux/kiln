"""The agents' bank (``KIND_BANK``) for the function table: a partial per row of the bank.

``kiln.agents.Voices`` gives each agent ranked just below its foreground a row of the
bank table (``_shared``, ``BK_*``): its pitch, level and pan, and its rhythm's rule. One
bank voice plays a run of rows (``a`` is its voice record, ``b`` its chunk's first sample
on the ``H_FRAMES`` clock, ``left`` and ``right`` the scratch rows it adds into).

Each row is one wavetable partial (a 2048-point sine, read with linear interpolation),
cheap enough for a thousand of them, and its loudness and brightness follow its rhythm's
rule as the analog voice's do (``A_RHYTHM_*``): the gain is ``max(1 + depth * w, 0)``
and the brightness adds up to ``BK_BRIGHT`` of two overtones (a polynomial of the sine,
no second lookup) from the wave's bottom to its top. The rule is exact at every
``KNOT``-th sample of the clock and at each chunk's ends, and linear in between (about
0.7 ms), so an agent sounds in phase with its drawing and with its own voice in the
foreground: the rule is a function of the sample, not of where it was played. A row's
amplitudes and pitch glide over ``BANK_GLIDE_S``, and a row whose amplitude is below
``FRESH`` takes its pitch at once, so a row that passes to another agent fades out at its
old pitch and fades in at the new one, and never steps.
"""

import math

import numpy as np
from numba import cfunc, njit
from numba.np.numpy_support import carray

from kiln.sound._kernel import RHYTHM_EDGE_S, _memory, _rhythm_wave
from kiln.sound._shared import (
    AG_FADE_S,
    AG_GAIN,
    AG_ROWS,
    BANK_COPY_OFF,
    BANK_FIRST,
    BANK_GLIDE_S,
    BANK_HALF,
    BANK_MAX,
    BANK_ROWS,
    BANK_STATE,
    BANK_W,
    BANK_WAVE,
    BK_BRIGHT,
    BK_DEPTH,
    BK_FREQ,
    BK_LEFT,
    BK_LEVEL,
    BK_NEXT_PHASE,
    BK_NEXT_RATE,
    BK_PHASE,
    BK_RATE,
    BK_RIGHT,
    BK_SWITCH,
    P_CTRL,
    PARAM_OFF,
    PARAM_W,
    V_ACTIVE,
    V_GATE,
    V_INSTR,
    V_STATE,
)
from kiln.sound.fxc import OPTIONS, SIGNATURE

TABLE = 2048
SINE = np.sin(2.0 * np.pi * np.arange(TABLE + 1) / TABLE)  # one guard point
KNOT = 32  # the rule is exact on every KNOT-th sample, linear between
FRESH = 1e-6  # a row quieter than this takes its pitch at once
SILENT = 1e-9  # a row fading out that far is silent (0)
_JIT = {"cache": True, "nogil": True, "error_model": "numpy"}


@njit(**_JIT)
def _sine(phase):
    """The table's sine at ``phase``, cycles in [0, 1)."""
    x = phase * TABLE
    i = min(max(int(x), 0), TABLE - 1)  # inside the table, whatever the phase
    return SINE[i] + (SINE[i + 1] - SINE[i]) * (x - i)


@njit(**_JIT)
def _rule(st, row, s, sr, wave, depth, bright):
    """``(gain, brightness)`` of the rule of bank row ``row`` at sample ``s``."""
    if s < st[row + BK_SWITCH]:
        rate, phase = st[row + BK_RATE], st[row + BK_PHASE]
    else:
        rate, phase = st[row + BK_NEXT_RATE], st[row + BK_NEXT_PHASE]
    rate = max(rate, 0.0)
    phase += rate * s / sr
    phase -= math.floor(phase)
    if wave == 0:
        w = _sine(phase)
    else:
        w = _rhythm_wave(wave, phase, min(rate * RHYTHM_EDGE_S, 0.25))
    return max(1.0 + depth * w, 0.0), bright * 0.5 * (1.0 + w)


@njit(**_JIT)
def _below_nyquist(f, sr):
    """How much of the overtones a partial at ``f`` Hz keeps: 1, down to 0 as its third
    harmonic nears Nyquist (0.45 * sr)."""
    return min(max((0.45 - 3.0 * f / sr) / 0.15, 0.0), 1.0)


@njit(**_JIT)
def _toward(x, target, e):
    """One chunk of a glide of ``x`` to ``target`` (``e`` = exp(-chunk / time constant))."""
    y = target + (x - target) * e
    return target if abs(y - target) <= SILENT else y


@njit(**_JIT)
def render(st, v, t0, left, right, n, sr):
    """Adds bank voice ``v``'s rows, ``n`` samples from sample ``t0``, at ``left``/``right``."""
    p = PARAM_OFF + int(st[v + V_INSTR]) * PARAM_W + P_CTRL
    s = v + V_STATE
    copy = BANK_COPY_OFF + 2 + int(st[BANK_COPY_OFF + 1]) * BANK_HALF
    first = max(int(st[p + BANK_FIRST]), 0)
    end = min(first + int(st[p + BANK_ROWS]), int(st[copy]), BANK_MAX)
    wave = int(st[p + BANK_WAVE])
    mem = _memory(v)
    e = math.exp(-n / (BANK_GLIDE_S * sr))
    sounding = 0
    for r in range(first, end):
        row = copy + 1 + r * BANK_W
        m = mem + (r - first) * BANK_STATE
        level = st[row + BK_LEVEL]
        to_l, to_r = level * st[row + BK_LEFT], level * st[row + BK_RIGHT]
        al, ar = st[m + 1], st[m + 2]
        given = to_l + to_r + st[row + BK_FREQ] + st[row + BK_DEPTH] + st[row + BK_BRIGHT]
        if not (math.isfinite(given) and math.isfinite(st[m] + al + ar + st[m + 3])):
            # a NaN would spread to the whole bank, and stay: this row starts afresh, silent
            st[m] = ((r - first) * 0.6180339887498949) % 1.0  # as _start_agents spreads it
            st[m + 1] = st[m + 2] = st[m + 3] = 0.0
            continue
        if al == 0.0 and ar == 0.0 and to_l == 0.0 and to_r == 0.0:
            continue  # silent, and staying so
        sounding += 1
        if abs(al) + abs(ar) < FRESH:
            st[m + 3] = st[row + BK_FREQ]  # (nearly) silent: it takes its pitch at once
        al1, ar1 = _toward(al, to_l, e), _toward(ar, to_r, e)
        f0 = st[m + 3]
        f1 = _toward(f0, st[row + BK_FREQ], e)
        inc, dinc = f0 / sr, (f1 - f0) / (sr * n)
        depth = st[row + BK_DEPTH]
        # the overtones (up to the third) stay below Nyquist: they fade out on the way,
        # from the chunk's first pitch to its last, as the pitch glides
        n0, n1 = _below_nyquist(f0, sr), _below_nyquist(f1, sr)
        bright = st[row + BK_BRIGHT] if n0 != 0.0 or n1 != 0.0 else 0.0
        ruled = depth != 0.0 or bright != 0.0
        ga, ba = _rule(st, row, t0, sr, wave, depth, bright) if ruled else (1.0, 0.0)
        ba *= n0
        ph = st[m]
        j = 0
        while j < n:
            jb = min(n, ((t0 + j) // KNOT + 1) * KNOT - t0)
            gb, bb = _rule(st, row, t0 + jb, sr, wave, depth, bright) if ruled else (1.0, 0.0)
            bb *= n0 + (n1 - n0) * jb / n
            span = jb - j
            xl = (al + (al1 - al) * j / n) * ga
            xr = (ar + (ar1 - ar) * j / n) * ga
            dl = ((al + (al1 - al) * jb / n) * gb - xl) / span
            dr = ((ar + (ar1 - ar) * jb / n) * gb - xr) / span
            if ba == 0.0 and bb == 0.0:
                for i in range(j, jb):
                    y = _sine(ph)
                    st[left + i] += y * xl
                    st[right + i] += y * xr
                    xl += dl
                    xr += dr
                    ph += inc
                    inc += dinc
                    if ph >= 1.0:
                        ph -= 1.0
            else:
                b, db = ba, (bb - ba) / span
                for i in range(j, jb):
                    y = _sine(ph)
                    y2 = y * y  # the second and third harmonics of the sine, from it
                    y += b * (0.6 * (2.0 * y2 - 1.0) + 0.4 * y * (3.0 - 4.0 * y2))
                    st[left + i] += y * xl
                    st[right + i] += y * xr
                    xl += dl
                    xr += dr
                    b += db
                    ph += inc
                    inc += dinc
                    if ph >= 1.0:
                        ph -= 1.0
            ga, ba = gb, bb
            j = jb
        st[m] = ph
        st[m + 1] = al1
        st[m + 2] = ar1
        st[m + 3] = f1
    # The note's gain: in from its start, out from its release, over AG_FADE_S.
    g0 = st[s + AG_GAIN]
    step = n / (AG_FADE_S * sr)
    g1 = min(g0 + step, 1.0) if st[v + V_GATE] > 0.0 else max(g0 - step, 0.0)
    if g0 != 1.0 or g1 != 1.0:
        for i in range(n):
            g = g0 + (g1 - g0) * (i + 1.0) / n
            st[left + i] *= g
            st[right + i] *= g
    st[s + AG_GAIN] = g1
    st[s + AG_ROWS] = sounding
    if g1 == 0.0 and st[v + V_GATE] == 0.0:
        st[v + V_ACTIVE] = 0.0


@cfunc(SIGNATURE, **OPTIONS)
def function(ptr, length, v, t0, left, right, n, sr):
    """Adds the rows of bank voice ``v`` for one chunk at ``left``/``right``."""
    render(carray(ptr, (length,)), v, t0, left, right, n, sr)
