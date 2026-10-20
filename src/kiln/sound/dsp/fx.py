"""Effects and the master limiter: stereo processors that run in place on a bus.

Every effect works on a chunk of ``n`` samples of a stereo bus (``bl``, ``br``,
offsets into ``st``) and replaces it with ``dry + mix * (wet - dry)``, so at
``mix`` 0 the bus comes out bit for bit as it went in. ``process`` is the one
entry point the kernel calls: it reads the effect's param record (``p``, written
by Python) and its state record (``s``, the audio thread's), resets the state and
memory when the record's generation changes, glides every parameter toward its
target over ``FX_GLIDE_S`` (linearly across the chunk, along a one-pole curve
from chunk to chunk), and dispatches on the type. Layout: ``_shared``
(``FXP_*``, ``FXS_*``, the ``*_`` parameter tables and ``FX_MEMORY``).

The methods:

- ``delay``: stereo or ping-pong echo with feedback and a tone low-pass in the
  loop, on the linearly interpolating line ported from STK's DelayL, with the dry
  and wet blend of STK's Echo (Perry Cook and Gary Scavone; credit in ``NOTICE``).
- ``reverb``: Jon Dattorro's plate ("Effect Design, Part 1: Reverberator and
  Other Filters", JAES 45(9), 1997): a band-limiting input filter, four input
  diffusers, and a figure-eight tank of two modulated all-passes, delays, damping
  low-passes and decay all-passes, with the paper's fourteen output taps.
- ``chorus``: the Roland Juno-60's bucket-brigade chorus: one delay of 1.66 to
  5.35 ms swept by a triangle LFO (0.513 Hz in mode I, 0.863 Hz in mode II),
  read in opposite phase for left and right, with the BBD's low-pass filters
  around it. Its Juno-60 modes I, II and I+II (``chorus_juno``) model the MN3009
  BBD's delay range and its 5th-order input and output filters (Holters & Parker).
- ``flanger``: a 0.3 to 4.3 ms delay swept by a sine, with feedback, the right
  channel a quarter cycle behind the left.
- ``phaser``: four first-order all-passes whose break frequency an LFO sweeps
  exponentially (the MXR Phase 90's topology), with feedback; mixed half and
  half, each pair of 180-degree points is a notch.
- ``drive``: ``tanh`` with antiderivative anti-aliasing (``filter.tanh_adaa``) at
  four times the sample rate, up and down through the polyphase half-bands of
  ``filter``.
- ``bitcrush``: sample-and-hold at ``rate`` Hz, then rounding to ``bits`` bits.
- ``limiter``: the master's lookahead brickwall limiter.

Nothing here allocates, locks or touches Python objects.
"""

import math

from numba import njit

from kiln.sound._atomics import fence
from kiln.sound._shared import (
    BC_BITS,
    BC_MIX,
    BC_RATE,
    CH_DEPTH,
    CH_MIX,
    CH_MODE,
    CH_RATE,
    CHORUS_LINE,
    DELAY_LINE,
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
    FLANGER_LINE,
    FX_FADE_S,
    FX_MEMORY,
    FX_PARAMS,
    FXP_GEN,
    FXP_MEM,
    FXP_MEM_LEN,
    FXP_PARAM,
    FXP_PRESENCE,
    FXP_TYPE,
    FXS_CUR,
    FXS_END,
    FXS_GEN,
    FXS_PRESENCE,
    FXS_PRIV,
    FXS_W,
    LIM_AVERAGE,
    LIM_C,
    LIM_CEILING,
    LIM_GAIN,
    LIM_HEAD,
    LIM_LEN,
    LIM_LOOKAHEAD,
    LIM_MAX_S,
    LIM_N,
    LIM_OVER,
    LIM_PRE,
    LIM_PRE_C,
    LIM_REDUCTION,
    LIM_RELEASE,
    LIM_T,
    LIM_TAIL,
    PH_DEPTH,
    PH_FEEDBACK,
    PH_MIX,
    PH_RATE,
    PRE_GAIN_MAX_DB,
    REVERB_LINES,
    RV_DAMPING,
    RV_DECAY,
    RV_MIX,
    RV_SIZE,
)
from kiln.sound.dsp import filter as flt

_JIT = {"cache": True, "nogil": True, "error_model": "numpy"}

FX_GLIDE_S = 0.02  # effect parameters glide with this time constant
# The memory each type needs, by type number (a tuple: the kernel indexes it at run time).
FX_MEMORY_OF = tuple(FX_MEMORY.get(k, 0) for k in range(8))
LIMITER_GLIDE_S = 0.005  # the limiter's ceiling
PRE_GAIN_GLIDE_S = 0.02  # the master gain before the limiter
# The limiter holds its lowest gain this long after the lookahead window before it
# releases: longer than half a period down to 25 Hz, so the gain stays still across the
# peaks of a held note or chord instead of rippling at audio rate (which is distortion).
LIMITER_HOLD_S = 0.02
LIMITER_MIN_RELEASE_S = 0.05  # shorter releases pump and distort
# Program-dependent release. When nothing in the lookahead and hold window is over the
# ceiling, the gain releases straight toward 1 over ``release``: a kick or a burst is
# ducked and let go. While the window has needed reduction for longer than the hold (a
# chord held over the ceiling), the gain releases only to a slow average of itself, so
# it settles at the chord's typical reduction and trims its peaks from there instead of
# pumping up and down with them. The average drifts back to 1 over LIMITER_RECOVER_S.
LIMITER_AVERAGE_S = 0.3
LIMITER_RECOVER_S = 1.0


@njit(**_JIT)
def _finite(x):
    """``x``, or 0 when it is NaN or infinite."""
    return x if x - x == 0.0 else 0.0


@njit(**_JIT)
def _glide(a, target, k):
    """One chunk of a one-pole glide from ``a`` to ``target`` (``k`` = exp(-n / tau)), snapped."""
    b = target + (a - target) * k
    return target if abs(target - b) <= 1e-9 * max(1.0, abs(target)) else b


# --- the generic slot ---------------------------------------------------------------


@njit(**_JIT)
def begin(st, length, p, s, n, sr, kind):
    """Gets the effect at param record ``p`` and state record ``s`` ready for a chunk.

    Returns False when it must not run: a free or other-typed slot, generation 0 (a
    record being written), memory outside ``st`` or too small for the type, or an
    effect faded out of its chain (then the bus passes through untouched).

    On a new generation it resets the state record (Python cleared the memory when it
    allocated it) and starts the glides at their targets, and the presence ramp at 0,
    so a new effect fades in over ``FX_FADE_S``. Then it glides every parameter toward
    its target over ``FX_GLIDE_S`` (``FXS_END`` holds this chunk's end values) and
    moves the presence ramp toward ``FXP_PRESENCE``.
    """
    if int(st[p + FXP_TYPE]) != kind:
        return False
    gen = st[p + FXP_GEN]
    if gen == 0.0:
        return False
    fence()  # the record was published before its gen: read it after
    mem = int(st[p + FXP_MEM])
    if mem < 0 or mem + FX_MEMORY_OF[kind] > length or st[p + FXP_MEM_LEN] < FX_MEMORY_OF[kind]:
        return False
    if st[s + FXS_GEN] != gen:
        for i in range(1, FXS_W):
            st[s + i] = 0.0
        for i in range(FX_PARAMS):
            st[s + FXS_CUR + i] = st[p + FXP_PARAM + i]
        st[s + FXS_GEN] = gen
    presence = st[s + FXS_PRESENCE]
    target = 1.0 if st[p + FXP_PRESENCE] > 0.5 else 0.0
    if presence == 0.0 and target == 0.0:
        return False
    k = math.exp(-n / (FX_GLIDE_S * sr))
    for i in range(FX_PARAMS):
        st[s + FXS_END + i] = _glide(st[s + FXS_CUR + i], st[p + FXP_PARAM + i], k)
    return True


@njit(**_JIT)
def finish(st, s, p, n, sr):
    """Ends the chunk: the glides and the presence ramp move on to their end values."""
    for i in range(FX_PARAMS):
        st[s + FXS_CUR + i] = st[s + FXS_END + i]
    st[s + FXS_PRESENCE] = _presence_end(st, s, p, n, sr)


@njit(**_JIT)
def _presence_end(st, s, p, n, sr):
    """Where the presence ramp stands after ``n`` samples (linear, ``FX_FADE_S`` end to end)."""
    presence = st[s + FXS_PRESENCE]
    step = n / (FX_FADE_S * sr)
    if st[p + FXP_PRESENCE] > 0.5:
        return min(1.0, presence + step)
    return max(0.0, presence - step)


@njit(**_JIT)
def _mix_ramp(st, s, p, i, n, sr):
    """(start, step) of the mix, parameter ``i``, times the presence ramp, over the chunk.

    A faded-in effect at ``mix`` 0 contributes exactly nothing: the bus is unchanged.
    """
    a = st[s + FXS_CUR + i] * st[s + FXS_PRESENCE]
    b = st[s + FXS_END + i] * _presence_end(st, s, p, n, sr)
    return a, (b - a) / n


@njit(**_JIT)
def _ramp(st, s, i, n):
    """Parameter ``i`` over the chunk, (start, step): sample ``j`` is ``start + step (j + 1)``."""
    a = st[s + FXS_CUR + i]
    return a, (st[s + FXS_END + i] - a) / n


@njit(**_JIT)
def _read(st, base, mask, write, d):
    """The sample ``d`` (fractional: linear) behind ``write`` on a line ``mask + 1`` long."""
    i = int(d)
    frac = d - i
    a = st[base + ((write - i) & mask)]
    b = st[base + ((write - i - 1) & mask)]
    return a + frac * (b - a)


# --- delay ----------------------------------------------------------------------------

DELAY_TONE_LOW = 400.0  # tone 0: the repeats are low-passed at 400 Hz


@njit(**_JIT)
def delay(st, p, s, bl, br, n, sr):
    """Stereo or ping-pong echo. State: write index, two tone low-passes. Memory: two lines.

    Each channel's line holds its input plus ``feedback`` times its tone-filtered
    output; with ``ping_pong`` the input is summed to mono into the left line and
    each line feeds the other, so the echoes alternate left, right, left. The read
    is STK's DelayL (linear interpolation), so a gliding ``time`` sweeps smoothly,
    like tape. ``tone`` 1 leaves the repeats untouched; lower, each repeat is darker.
    """
    mem = int(st[p + FXP_MEM])
    mask = DELAY_LINE - 1
    left = mem
    right = mem + DELAY_LINE
    w = int(st[s + FXS_PRIV])
    t0, dt = _ramp(st, s, DL_TIME, n)
    f0, df = _ramp(st, s, DL_FEEDBACK, n)
    pp0, dpp = _ramp(st, s, DL_PING_PONG, n)
    m0, dm = _mix_ramp(st, s, p, DL_MIX, n, sr)
    tone = min(max(st[s + FXS_END + DL_TONE], 0.0), 1.0)
    cutoff = DELAY_TONE_LOW * (0.45 * sr / DELAY_TONE_LOW) ** tone
    pole = math.exp(-2.0 * math.pi * cutoff / sr) * min(1.0, 20.0 * (1.0 - tone))
    lo = s + FXS_PRIV + 1
    longest = DELAY_LINE - 2.0
    for j in range(n):
        x = j + 1.0
        d = min(max((t0 + dt * x) * sr, 1.0), longest)
        fb = f0 + df * x
        pp = pp0 + dpp * x
        mix = m0 + dm * x
        il = st[bl + j]
        ir = st[br + j]
        w = (w + 1) & mask  # this sample's slot; the reads are d >= 1 samples older
        yl = _read(st, left, mask, w, d)
        yr = _read(st, right, mask, w, d)
        el = fb * flt.one_pole(st, lo, yl, pole)
        er = fb * flt.one_pole(st, lo + 1, yr, pole)
        mono = 0.5 * (il + ir)
        st[left + w] = _finite((1.0 - pp) * (il + el) + pp * (mono + er))
        st[right + w] = _finite((1.0 - pp) * (ir + er) + pp * el)
        st[bl + j] = il + mix * (yl - il)
        st[br + j] = ir + mix * (yr - ir)
    st[s + FXS_PRIV] = w
    flt.flush(st, lo, 2)


# --- reverb ---------------------------------------------------------------------------

DATTORRO_SR = 29761.0
# Dattorro's delay lengths at 29761 Hz, in REVERB_LINES order: four input diffusers,
# then per tank half a modulated all-pass, a delay, a decay all-pass and a delay.
DATTORRO = (142, 107, 379, 277, 672, 4453, 1800, 3720, 908, 4217, 2656, 3163)
INPUT_DIFFUSION = (0.75, 0.75, 0.625, 0.625)
DECAY_DIFFUSION_1 = 0.7
DECAY_DIFFUSION_2 = 0.5
EXCURSION = 16.0  # the tank all-passes' modulation, samples at 29761 Hz
MOD_HZ = 0.7
BANDWIDTH = 0.9995
# The mean time between the tank's decay multiplications (two per half), at 29761 Hz.
DECAY_SEGMENT = (672 + 4453 + 1800 + 3720 + 908 + 4217 + 2656 + 3163) / 4.0
# Output taps at 29761 Hz (Dattorro's Table 2): line, position and sign, left then right.
TAP_L_LINE = (9, 9, 10, 11, 5, 6, 7)
TAP_L_POS = (266, 2974, 1913, 1996, 1990, 187, 1066)
TAP_L_SIGN = (1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0)
TAP_R_LINE = (5, 5, 6, 7, 9, 10, 11)
TAP_R_POS = (353, 3627, 1228, 2673, 2111, 335, 121)
TAP_R_SIGN = (1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0)
# Where each line starts in the reverb's memory.
REVERB_BASES = tuple(sum(REVERB_LINES[:i]) for i in range(12))
REVERB_OUT = 0.6


@njit(**_JIT)
def reverb_scale(size, sr):
    """Samples per Dattorro sample at ``size`` (0 to 1: a quarter of the plate to all of it)."""
    return (0.25 + 0.75 * min(max(size, 0.0), 1.0)) * sr / DATTORRO_SR


@njit(**_JIT)
def _line_length(i, scale):
    """Line ``i``'s delay in whole samples at ``scale``, within its memory (minus the swing)."""
    room = REVERB_LINES[i] - 2.0 - (EXCURSION * scale + 2.0 if i == 4 or i == 8 else 0.0)
    return max(1, min(int(DATTORRO[i] * scale + 0.5), int(room)))


@njit(**_JIT)
def _reverb_lengths(scale):
    """The twelve delays at ``scale``, as a tuple (nothing allocated)."""
    return (
        _line_length(0, scale), _line_length(1, scale), _line_length(2, scale),
        _line_length(3, scale), _line_length(4, scale), _line_length(5, scale),
        _line_length(6, scale), _line_length(7, scale), _line_length(8, scale),
        _line_length(9, scale), _line_length(10, scale), _line_length(11, scale),
    )  # fmt: skip


@njit(**_JIT)
def _allpass(st, base, mask, t, d, g, x):
    """A Schroeder all-pass on a line: ``v = x - g z``, line <- v, ``y = z + g v``."""
    z = st[base + ((t - d) & mask)]
    v = x - g * z
    st[base + (t & mask)] = v
    return z + g * v


@njit(**_JIT)
def reverb(st, p, s, bl, br, n, sr):
    """Dattorro's plate. State: time, input low-pass, two damping low-passes, two tank outputs.

    ``size`` scales every delay of the plate (the lengths are recomputed per chunk,
    rounded to whole samples); ``decay`` is the RT60 in seconds: each of the tank's
    decay multiplications takes ``10 ** (-3 T / decay)``, with T the mean time
    between them, so the tail falls 60 dB in ``decay`` seconds whatever the size.
    ``damping`` low-passes the tank, so highs die sooner.
    """
    mem = int(st[p + FXP_MEM])
    ps = s + FXS_PRIV
    t = int(st[ps])
    scale = reverb_scale(st[s + FXS_END + RV_SIZE], sr)
    rt60 = max(st[s + FXS_END + RV_DECAY], 0.01)
    damp = 0.85 * min(max(st[s + FXS_END + RV_DAMPING], 0.0), 1.0)
    g = 10.0 ** (-3.0 * DECAY_SEGMENT * scale / sr / rt60)
    m0, dm = _mix_ramp(st, s, p, RV_MIX, n, sr)
    lengths = _reverb_lengths(scale)
    exc = EXCURSION * scale
    phase_inc = MOD_HZ / sr
    for j in range(n):
        il = st[bl + j]
        ir = st[br + j]
        x = 0.5 * (il + ir)
        a = BANDWIDTH * x + (1.0 - BANDWIDTH) * st[ps + 1]
        st[ps + 1] = a
        for i in range(4):
            a = _allpass(
                st,
                mem + REVERB_BASES[i],
                (REVERB_LINES[i] - 1),
                t,
                lengths[i],
                INPUT_DIFFUSION[i],
                a,
            )
        last_l = st[mem + REVERB_BASES[7] + ((t - lengths[7]) & (REVERB_LINES[7] - 1))]
        last_r = st[mem + REVERB_BASES[11] + ((t - lengths[11]) & (REVERB_LINES[11] - 1))]
        phase = st[ps + 6] + phase_inc
        if phase >= 1.0:
            phase -= 1.0
        st[ps + 6] = phase
        mod_l = math.sin(2.0 * math.pi * phase)
        mod_r = math.cos(2.0 * math.pi * phase)
        for half in range(2):
            h = 4 if half == 0 else 8
            u = a + g * (last_r if half == 0 else last_l)
            # The modulated all-pass (decay diffusion 1; Dattorro's sign is negative).
            swing = lengths[h] + exc * (mod_l if half == 0 else mod_r)
            z = _read(st, mem + REVERB_BASES[h], (REVERB_LINES[h] - 1), t, swing)
            v = u + DECAY_DIFFUSION_1 * z
            st[mem + REVERB_BASES[h] + (t & (REVERB_LINES[h] - 1))] = v
            u = z - DECAY_DIFFUSION_1 * v
            # Delay, damping, decay.
            z = st[mem + REVERB_BASES[h + 1] + ((t - lengths[h + 1]) & (REVERB_LINES[h + 1] - 1))]
            st[mem + REVERB_BASES[h + 1] + (t & (REVERB_LINES[h + 1] - 1))] = u
            lo = ps + 2 + half
            z = (1.0 - damp) * z + damp * st[lo]
            st[lo] = z
            # Decay all-pass, then the last delay (its output crosses to the other half).
            u = _allpass(
                st,
                mem + REVERB_BASES[h + 2],
                (REVERB_LINES[h + 2] - 1),
                t,
                lengths[h + 2],
                DECAY_DIFFUSION_2,
                g * z,
            )
            st[mem + REVERB_BASES[h + 3] + (t & (REVERB_LINES[h + 3] - 1))] = _finite(u)
        yl = 0.0
        yr = 0.0
        for k in range(7):
            line = TAP_L_LINE[k]
            d = min(int(TAP_L_POS[k] * scale + 0.5), lengths[line])
            yl += (
                TAP_L_SIGN[k] * st[mem + REVERB_BASES[line] + ((t - d) & (REVERB_LINES[line] - 1))]
            )
            line = TAP_R_LINE[k]
            d = min(int(TAP_R_POS[k] * scale + 0.5), lengths[line])
            yr += (
                TAP_R_SIGN[k] * st[mem + REVERB_BASES[line] + ((t - d) & (REVERB_LINES[line] - 1))]
            )
        mix = m0 + dm * (j + 1.0)
        st[bl + j] = il + mix * (REVERB_OUT * yl - il)
        st[br + j] = ir + mix * (REVERB_OUT * yr - ir)
        t = (t + 1) & 0xFFFFF
    st[ps] = t
    flt.flush(st, ps + 1, 3)


# --- chorus ---------------------------------------------------------------------------

JUNO_CENTRE_S = 0.5 * (0.00166 + 0.00535)  # the Juno-60 BBD's delay range, 1.66 to 5.35 ms
JUNO_SWING_S = 0.5 * (0.00535 - 0.00166)
BBD_HZ = 9000.0  # the BBD's anti-alias and reconstruction low-passes


@njit(**_JIT)
def chorus_delay(phase, depth, right):
    """The Juno chorus's delay in seconds at LFO ``phase`` (cycles), for the left or right tap."""
    tri = 4.0 * abs(phase - 0.5) - 1.0  # triangle, -1 at phase 0.5
    swing = JUNO_SWING_S * depth * (-tri if right else tri)
    return JUNO_CENTRE_S + swing


@njit(**_JIT)
def chorus(st, p, s, bl, br, n, sr):
    """Juno-60 chorus. State: write index, LFO phase, three SVF low-passes. Memory: one line.

    The input, summed to mono and low-passed (the BBD's input filter), goes into
    one delay; two taps read it with the triangle LFO in opposite phase and are
    low-passed again (the reconstruction filters): left and right swing apart,
    the Juno's wide shimmer. ``depth`` scales the swing (1 is the Juno's).
    """
    mode = st[p + FXP_PARAM + CH_MODE]
    ps = s + FXS_PRIV
    if st[ps + 23] != mode:  # a new mode starts its BBD filters from rest (no click)
        for i in range(8, 23):
            st[ps + i] = 0.0
        st[ps + 23] = mode
    if mode >= 0.5:
        chorus_juno(st, p, s, bl, br, n, sr, mode >= 2.5)
        return
    mem = int(st[p + FXP_MEM])
    mask = CHORUS_LINE - 1
    w = int(st[ps])
    phase = st[ps + 1]
    r0, dr = _ramp(st, s, CH_RATE, n)
    d0, dd = _ramp(st, s, CH_DEPTH, n)
    m0, dm = _mix_ramp(st, s, p, CH_MIX, n, sr)
    g = flt.prewarp(min(BBD_HZ, 0.45 * sr), sr)
    damping = flt.svf_damping(0.0)
    longest = CHORUS_LINE - 3.0
    for j in range(n):
        x = j + 1.0
        il = st[bl + j]
        ir = st[br + j]
        into = flt.svf(st, ps + 2, 0.5 * (il + ir), g, damping, flt.LOWPASS)
        w = (w + 1) & mask
        st[mem + w] = _finite(into)
        depth = d0 + dd * x
        yl = _read(st, mem, mask, w, min(chorus_delay(phase, depth, False) * sr, longest))
        yr = _read(st, mem, mask, w, min(chorus_delay(phase, depth, True) * sr, longest))
        yl = flt.svf(st, ps + 4, yl, g, damping, flt.LOWPASS)
        yr = flt.svf(st, ps + 6, yr, g, damping, flt.LOWPASS)
        phase += (r0 + dr * x) / sr
        if phase >= 1.0:
            phase -= math.floor(phase)
        mix = m0 + dm * x
        st[bl + j] = il + mix * (yl - il)
        st[br + j] = ir + mix * (yr - ir)
    st[ps] = w
    st[ps + 1] = phase
    flt.flush(st, ps + 2, 6)


# The Juno-60 modes. Sources (kiln-juno-match juno-60-numbers.md section 7):
# - Holters & Parker, "A Combined Model for a Bucket Brigade Device and its Input and
#   Output Filters", DAFx-18: two 256-stage MN3009s, delay = 256 / (2 f_clk), the
#   Juno-60's lowest clock about 26 kHz (so at most 4.9 ms), and Table 1's poles of its
#   5th-order all-pole input and output low-passes (about 6.5 and 8.8 kHz at -3 dB).
# - Raffel & Smith, "Practical Modeling of Bucket-Brigade Device Circuits", DAFx-10, and
#   Huovilainen, DAFx-05: the cheaper form used here, a modulated fractional delay
#   between the filters run as fixed IIRs.
# - The rates: Juno-60 owners' scope readings (GroupDIY, "Juno-60 chorus LFO frequency
#   too fast"): I 0.43 to 0.5 Hz, II 0.71 to 0.83 Hz, triangles; I+II a sine a little
#   over 8 Hz, its swing about 0.13 of I's (the Juno-6 schematic's 2.6 Vpp of 20 Vpp).
# - One LFO, the second BBD clocked through an inverter: the taps swing in antiphase
#   (KR-106's CHORUS_SPEC measurement, -179 degrees; read as a document, no code).
# ESTIMATE: the shortest delay. Only the longest is documented; 1.5 ms puts the centre
# at 3.2 ms, between KR-106's measured 3 ms and its model's 3.5 ms.
JUNO_BBD_MAX_S = 256.0 / (2.0 * 26000.0)
JUNO_BBD_MIN_S = 0.0015
JUNO_BBD_CENTRE_S = 0.5 * (JUNO_BBD_MAX_S + JUNO_BBD_MIN_S)
JUNO_BBD_SWING_S = 0.5 * (JUNO_BBD_MAX_S - JUNO_BBD_MIN_S)
# Holters & Parker Table 1, in rad/s: each filter's real pole, then its two pole pairs as
# (-real part, imaginary part). The bias high-passes in front are left out (DC only).
JUNO_IN_POLE = 46580.0
JUNO_IN_PAIRS = ((55482.0, 25082.0), (26292.0, 59437.0))
JUNO_OUT_POLE = 176261.0
JUNO_OUT_PAIRS = ((51468.0, 21437.0), (26276.0, 59699.0))
# Their -3 dB corners, computed from those poles (the tests measure against them).
JUNO_IN_HZ = 6525.0
JUNO_OUT_HZ = 8774.0


@njit(**_JIT)
def juno_chorus_delay(phase, depth, right, sine):
    """A Juno-60 mode's delay in seconds at LFO ``phase``: triangle (I, II) or ``sine`` (I+II)."""
    if sine:
        wave = math.sin(2.0 * math.pi * phase)
    else:
        wave = 4.0 * abs(phase - 0.5) - 1.0
    swing = JUNO_BBD_SWING_S * depth * (-wave if right else wave)
    return JUNO_BBD_CENTRE_S + swing


@njit(**_JIT)
def _lowpass1(st, o, x, g):
    """A one-pole TPT low-pass, ``1 / (1 + s)``. One slot."""
    s1 = st[o]
    v = (x - s1) * g / (1.0 + g)
    lp = v + s1
    st[o] = lp + v
    return lp


@njit(**_JIT)
def bbd_coefficients(pole, pairs, sr):
    """``bbd_filter``'s coefficients at ``sr``: the one-pole's gain, then each pole pair's
    SVF gain and damping. Computed once per buffer, out of the sample loop."""
    w0a = math.hypot(pairs[0][0], pairs[0][1])
    w0b = math.hypot(pairs[1][0], pairs[1][1])
    return (
        flt.prewarp(pole / (2.0 * math.pi), sr),
        flt.prewarp(w0a / (2.0 * math.pi), sr),
        pairs[0][0] / w0a,
        flt.prewarp(w0b / (2.0 * math.pi), sr),
        pairs[1][0] / w0b,
    )


@njit(**_JIT)
def bbd_filter(st, o, x, c):
    """A Juno-60 BBD filter: the 5th-order all-pole low-pass, unity at DC. Five slots.

    ``c`` comes from ``bbd_coefficients``. A one-pole for the real pole and a TPT SVF
    low-pass per pole pair, each prewarped at its own natural frequency. Of the bilinear
    transform's choices this keeps the whole curve closest to the analog one at 48 kHz:
    the input and output filters in cascade stay within 0.5 dB of it up to 10 kHz, each
    filter's -3 dB point 2 to 4% above the analog's; prewarping each filter at its corner
    instead puts the corners exactly but loses 3 dB at 10 kHz. ``flt.prewarp`` clamps
    every frequency below 0.49 * sr, so at 44.1 and 48 kHz the output filter's 28 kHz
    real pole sits at 0.49 * sr instead.
    """
    y = _lowpass1(st, o, x, c[0])
    y = flt.svf_linear(st, o + 1, y, c[1], c[2], flt.LOWPASS)
    return flt.svf_linear(st, o + 3, y, c[3], c[4], flt.LOWPASS)


@njit(**_JIT)
def _read_cubic(st, base, mask, write, d):
    """The sample ``d`` (fractional: cubic Hermite) behind ``write`` on a line ``mask + 1`` long."""
    i = int(d)
    t = d - i
    xm = st[base + ((write - i + 1) & mask)]
    x0 = st[base + ((write - i) & mask)]
    x1 = st[base + ((write - i - 1) & mask)]
    x2 = st[base + ((write - i - 2) & mask)]
    c1 = 0.5 * (x1 - xm)
    c2 = xm - 2.5 * x0 + 2.0 * x1 - 0.5 * x2
    c3 = 0.5 * (x2 - xm) + 1.5 * (x0 - x1)
    return ((c3 * t + c2) * t + c1) * t + x0


@njit(**_JIT)
def chorus_juno(st, p, s, bl, br, n, sr, sine):
    """The Juno-60 chorus's modes. State: write index, LFO phase, three BBD filters
    (``ps + 8`` to ``ps + 22``, cleared by ``chorus`` when the mode changes, which keeps
    the mode last run in ``ps + 23``).

    The input, summed to mono, goes through the input filter into one line (the two
    BBDs share their input); two taps read it in antiphase over 1.5 to 4.9 ms, each
    through its own output filter. ``rate`` and ``depth`` come from the mode
    (``kiln.Chorus``), the LFO a triangle for I and II and a sine for I+II.
    """
    mem = int(st[p + FXP_MEM])
    mask = CHORUS_LINE - 1
    ps = s + FXS_PRIV
    w = int(st[ps])
    phase = st[ps + 1]
    r0, dr = _ramp(st, s, CH_RATE, n)
    d0, dd = _ramp(st, s, CH_DEPTH, n)
    m0, dm = _mix_ramp(st, s, p, CH_MIX, n, sr)
    longest = CHORUS_LINE - 4.0
    cin = bbd_coefficients(JUNO_IN_POLE, JUNO_IN_PAIRS, sr)
    cout = bbd_coefficients(JUNO_OUT_POLE, JUNO_OUT_PAIRS, sr)
    for j in range(n):
        x = j + 1.0
        il = st[bl + j]
        ir = st[br + j]
        into = bbd_filter(st, ps + 8, 0.5 * (il + ir), cin)
        w = (w + 1) & mask
        st[mem + w] = _finite(into)
        depth = d0 + dd * x
        dl = min(juno_chorus_delay(phase, depth, False, sine) * sr, longest)
        dr_ = min(juno_chorus_delay(phase, depth, True, sine) * sr, longest)
        yl = _read_cubic(st, mem, mask, w, dl)
        yr = _read_cubic(st, mem, mask, w, dr_)
        yl = bbd_filter(st, ps + 13, yl, cout)
        yr = bbd_filter(st, ps + 18, yr, cout)
        phase += (r0 + dr * x) / sr
        if phase >= 1.0:
            phase -= math.floor(phase)
        mix = m0 + dm * x
        st[bl + j] = il + mix * (yl - il)
        st[br + j] = ir + mix * (yr - ir)
    st[ps] = w
    st[ps + 1] = phase
    flt.flush(st, ps + 8, 15)


# --- flanger --------------------------------------------------------------------------

FLANGER_MIN_S = 0.0003
FLANGER_SWING_S = 0.004


@njit(**_JIT)
def flanger_delay(phase, depth):
    """The flanger's delay in seconds at LFO ``phase`` (cycles): 0.3 ms up to 0.3 + 4 depth ms."""
    return FLANGER_MIN_S + FLANGER_SWING_S * depth * (0.5 - 0.5 * math.cos(2.0 * math.pi * phase))


@njit(**_JIT)
def flanger(st, p, s, bl, br, n, sr):
    """Flanger. State: write index, LFO phase, last outputs. Memory: two lines.

    Each channel's line holds its input plus ``feedback`` times its output (negative
    feedback hollows instead of rings); the right LFO runs a quarter cycle behind.
    """
    mem = int(st[p + FXP_MEM])
    mask = FLANGER_LINE - 1
    ps = s + FXS_PRIV
    w = int(st[ps])
    phase = st[ps + 1]
    r0, dr = _ramp(st, s, FL_RATE, n)
    d0, dd = _ramp(st, s, FL_DEPTH, n)
    f0, df = _ramp(st, s, FL_FEEDBACK, n)
    m0, dm = _mix_ramp(st, s, p, FL_MIX, n, sr)
    longest = FLANGER_LINE - 3.0
    for j in range(n):
        x = j + 1.0
        il = st[bl + j]
        ir = st[br + j]
        depth = d0 + dd * x
        fb = f0 + df * x
        w = (w + 1) & mask
        yl = _read(st, mem, mask, w - 1, min(flanger_delay(phase, depth) * sr - 1.0, longest))
        right_phase = phase - 0.25
        yr = _read(
            st, mem + FLANGER_LINE, mask, w - 1,
            min(flanger_delay(right_phase, depth) * sr - 1.0, longest),
        )  # fmt: skip
        st[mem + w] = _finite(il + fb * yl)
        st[mem + FLANGER_LINE + w] = _finite(ir + fb * yr)
        phase += (r0 + dr * x) / sr
        if phase >= 1.0:
            phase -= math.floor(phase)
        mix = m0 + dm * x
        st[bl + j] = il + mix * (yl - il)
        st[br + j] = ir + mix * (yr - ir)
    st[ps] = w
    st[ps + 1] = phase


# --- phaser ---------------------------------------------------------------------------

PHASER_STAGES = 4
PHASER_CENTRE_HZ = 700.0
PHASER_OCTAVES = 3.0  # depth 1 sweeps the all-passes 3 octaves either side of the centre


@njit(**_JIT)
def phaser_break(phase, depth, sr):
    """The all-passes' break frequency, Hz, at LFO ``phase`` (cycles)."""
    f = PHASER_CENTRE_HZ * 2.0 ** (PHASER_OCTAVES * depth * math.sin(2.0 * math.pi * phase))
    return min(f, 0.45 * sr)


@njit(**_JIT)
def phaser_coefficient(f, sr):
    """Coefficient ``a`` of the all-pass ``(a + z^-1) / (1 + a z^-1)`` breaking at ``f`` Hz."""
    t = math.tan(math.pi * f / sr)
    return (t - 1.0) / (t + 1.0)


@njit(**_JIT)
def phaser(st, p, s, bl, br, n, sr):
    """Phaser. State: LFO phase, 2 x 4 all-pass states, last outputs (feedback).

    The right channel's LFO runs a quarter cycle behind the left's.
    """
    ps = s + FXS_PRIV
    phase = st[ps]
    r0, dr = _ramp(st, s, PH_RATE, n)
    d0, dd = _ramp(st, s, PH_DEPTH, n)
    f0, df = _ramp(st, s, PH_FEEDBACK, n)
    m0, dm = _mix_ramp(st, s, p, PH_MIX, n, sr)
    for j in range(n):
        x = j + 1.0
        depth = d0 + dd * x
        fb = f0 + df * x
        mix = m0 + dm * x
        for c in range(2):
            b = bl if c == 0 else br
            dry = st[b + j]
            a = phaser_coefficient(phaser_break(phase - 0.25 * c, depth, sr), sr)
            o = ps + 1 + PHASER_STAGES * c
            y = dry + fb * st[ps + 9 + c]
            for k in range(PHASER_STAGES):
                v = a * y + st[o + k]
                st[o + k] = y - a * v
                y = v
            y = _finite(y)
            st[ps + 9 + c] = y
            st[b + j] = dry + mix * (y - dry)
        phase += (r0 + dr * x) / sr
        if phase >= 1.0:
            phase -= math.floor(phase)
    st[ps] = phase
    flt.flush(st, ps + 1, 2 * PHASER_STAGES + 2)


# --- drive ----------------------------------------------------------------------------

DRIVE_DB = 36.0  # drive 1 raises the input by 36 dB into the tanh ...
DRIVE_STATE = 30  # per channel: up 1x-2x (8), up 2x-4x (6), down 4x-2x (6), 2x-1x (8), ADAA (2)


@njit(**_JIT)
def halfband_up(st, o, x, even, odd):
    """Interpolates by two: one sample in, two out (oldest first). ``len(even) + len(odd)`` slots.

    The polyphase IIR half-band of ``filter.halfband_down`` run the other way (as in
    Laurent de Soras' HIIR ``Upsampler2x``): both branches see ``x`` at the low rate,
    ``A0`` gives the even output and ``A1`` the odd one (with gain 2 for the zeros).
    """
    a = x
    for i in range(len(even)):
        c = even[i]
        y = c * a + st[o + i]
        st[o + i] = a - c * y
        a = y
    b = x
    o += len(even)
    for i in range(len(odd)):
        c = odd[i]
        y = c * b + st[o + i]
        st[o + i] = b - c * y
        b = y
    return a, b


@njit(**_JIT)
def _drive4(st, o, x, gain):
    """One stream sample of 4x-oversampled ``tanh`` (ADAA) on channel state at ``o``."""
    u0, u1 = halfband_up(st, o, x, flt.HALFBAND_EVEN, flt.HALFBAND_ODD)
    a0, a1 = halfband_up(st, o + 8, u0, flt.HALFBAND_4X_EVEN, flt.HALFBAND_4X_ODD)
    b0, b1 = halfband_up(st, o + 8, u1, flt.HALFBAND_4X_EVEN, flt.HALFBAND_4X_ODD)
    a0 = flt.tanh_adaa(st, o + 28, gain * a0)
    a1 = flt.tanh_adaa(st, o + 28, gain * a1)
    b0 = flt.tanh_adaa(st, o + 28, gain * b0)
    b1 = flt.tanh_adaa(st, o + 28, gain * b1)
    d0 = flt.halfband_down(st, o + 14, a0, a1, flt.HALFBAND_4X_EVEN, flt.HALFBAND_4X_ODD)
    d1 = flt.halfband_down(st, o + 14, b0, b1, flt.HALFBAND_4X_EVEN, flt.HALFBAND_4X_ODD)
    return flt.halfband_down(st, o + 20, d0, d1, flt.HALFBAND_EVEN, flt.HALFBAND_ODD)


@njit(**_JIT)
def drive(st, p, s, bl, br, n, sr):
    """Drive. State: ``DRIVE_STATE`` slots per channel.

    The input is raised by up to ``DRIVE_DB`` into ``tanh`` and the output gives back
    half of that in dB, so drive adds odd harmonics and some loudness. ``tanh`` runs
    with ADAA at four times the sample rate, between half-band interpolators and
    decimators, so its harmonics above the audio band do not fold back.
    """
    ps = s + FXS_PRIV
    g0, dg = _ramp(st, s, DR_DRIVE, n)
    m0, dm = _mix_ramp(st, s, p, DR_MIX, n, sr)
    db = math.log(10.0) * DRIVE_DB / 20.0
    for j in range(n):
        x = j + 1.0
        amount = g0 + dg * x
        gain_in = math.exp(db * amount)
        gain_out = math.exp(-0.5 * db * amount)
        mix = m0 + dm * x
        il = st[bl + j]
        ir = st[br + j]
        yl = gain_out * _drive4(st, ps, il, gain_in)
        yr = gain_out * _drive4(st, ps + DRIVE_STATE, ir, gain_in)
        st[bl + j] = il + mix * (yl - il)
        st[br + j] = ir + mix * (yr - ir)
    flt.flush(st, ps, 2 * DRIVE_STATE)


# --- bitcrush -------------------------------------------------------------------------


@njit(**_JIT)
def crush(x, bits):
    """``x`` rounded to ``bits`` bits: ``2 ** bits`` levels, from -1 to just under 1, with 0."""
    half = 2.0 ** (bits - 1.0)
    q = math.floor(x * half + 0.5)
    return min(max(q, -half), half - 1.0) / half


@njit(**_JIT)
def bitcrush(st, p, s, bl, br, n, sr):
    """Bitcrush. State: the hold phase and the two held samples.

    Holds the input ``rate`` times a second (no filter, so it aliases: that is the
    sound) and rounds each held sample to ``bits`` bits.
    """
    ps = s + FXS_PRIV
    phase = st[ps]
    b0, db = _ramp(st, s, BC_BITS, n)
    r0, dr = _ramp(st, s, BC_RATE, n)
    m0, dm = _mix_ramp(st, s, p, BC_MIX, n, sr)
    for j in range(n):
        x = j + 1.0
        il = st[bl + j]
        ir = st[br + j]
        if phase <= 0.0:  # time for a new sample
            bits = b0 + db * x
            st[ps + 1] = crush(il, bits)
            st[ps + 2] = crush(ir, bits)
            phase += 1.0
        phase -= (r0 + dr * x) / sr
        mix = m0 + dm * x
        st[bl + j] = il + mix * (st[ps + 1] - il)
        st[br + j] = ir + mix * (st[ps + 2] - ir)
    st[ps] = phase


# --- the master limiter ---------------------------------------------------------------


@njit(**_JIT)
def limiter_samples(lookahead, sr):
    """The lookahead in whole samples (also the latency the limiter adds)."""
    return min(int(round(min(max(lookahead, 0.0), LIM_MAX_S) * sr)), LIM_LEN - 2)


@njit(**_JIT)
def limiter(st, s, mem, bl, br, n, sr):
    """The master's lookahead brickwall limiter, in place on ``n`` stereo samples.

    No sample leaves louder than the ceiling, and below it the signal passes
    untouched, only ``N`` samples (the lookahead) late. Per sample, the gain that
    would bring the louder channel to the ceiling goes through a sliding minimum
    over the next ``N + 1`` samples (a monotonic deque), an exponential release
    toward 1, and a moving average over ``N + 1`` samples; the audio is delayed by
    ``N``. The minimum holds a peak's gain for the whole average window, so the
    smoothed gain has reached it, without a step, by the time the peak comes out.
    The minimum is held ``LIMITER_HOLD_S`` longer than that before the release
    starts, so between the peaks of a sustained sound the gain does not move: no
    gain ripple at the signal's frequency, no added distortion. The release is
    program-dependent (``LIMITER_AVERAGE_S``): straight back to 1 over ``release``
    after a burst, but only to the slow average while the reduction is sustained.
    A last clamp at the ceiling only catches rounding.

    Args:
        st: The float64 array.
        s: The limiter record (``LIM_*``): ceiling dBFS, release and lookahead
            seconds (settings), then state.
        mem: Five lines of ``LIM_LEN``: delay left and right, deque times and
            values, the average's window.
        bl, br: The bus.
        n: Samples.
        sr: Sample rate, Hz.
    """
    mask = LIM_LEN - 1
    dly_l = mem
    dly_r = mem + LIM_LEN
    dq_t = mem + 2 * LIM_LEN
    dq_v = mem + 3 * LIM_LEN
    box = mem + 4 * LIM_LEN
    big_n = limiter_samples(st[s + LIM_LOOKAHEAD], sr)
    target = 10.0 ** (min(max(st[s + LIM_CEILING], -40.0), 0.0) / 20.0)
    if st[s + LIM_N] != big_n + 1:  # first use, or a new lookahead: start clean
        for i in range(4 * LIM_LEN):
            st[mem + i] = 0.0
        for i in range(LIM_LEN):
            st[box + i] = 1.0
        st[s + LIM_N] = big_n + 1
        st[s + LIM_T] = 0.0
        st[s + LIM_HEAD] = 0.0
        st[s + LIM_TAIL] = 0.0
        st[s + LIM_GAIN] = 1.0
        st[s + LIM_AVERAGE] = 1.0
        st[s + LIM_OVER] = 0.0
        st[s + LIM_REDUCTION] = 1.0
        st[s + LIM_C] = target
    width = big_n + 1
    hold = min(int(round(LIMITER_HOLD_S * sr)), LIM_LEN - 2 - width)
    window = width + hold  # the sliding minimum's span; at least the average's
    t = int(st[s + LIM_T])
    head = int(st[s + LIM_HEAD])
    tail = int(st[s + LIM_TAIL])
    r = st[s + LIM_GAIN]
    average = st[s + LIM_AVERAGE]
    over = int(st[s + LIM_OVER])
    k_avg = 1.0 - math.exp(-1.0 / (LIMITER_AVERAGE_S * sr))
    k_rec = 1.0 - math.exp(-1.0 / (LIMITER_RECOVER_S * sr))
    c0 = st[s + LIM_C]
    c1 = _glide(c0, target, math.exp(-n / (LIMITER_GLIDE_S * sr)))
    dc = (c1 - c0) / n
    pre_db = st[s + LIM_PRE]
    pre_db = pre_db if pre_db == pre_db else 0.0  # NaN: no gain
    pre = 10.0 ** (min(max(pre_db, -PRE_GAIN_MAX_DB), PRE_GAIN_MAX_DB) / 20.0)
    p0 = st[s + LIM_PRE_C]
    if p0 == 0.0:  # first use: no glide from nothing
        p0 = pre
    p1 = _glide(p0, pre, math.exp(-n / (PRE_GAIN_GLIDE_S * sr)))
    dp = (p1 - p0) / n
    k_rel = 1.0 - math.exp(-1.0 / (max(st[s + LIM_RELEASE], LIMITER_MIN_RELEASE_S) * sr))
    total = 0.0  # the average's window, summed afresh each chunk (no drift)
    for i in range(1, width):
        total += st[box + ((t - i) & mask)]
    lowest = 1.0
    for j in range(n):
        c = c0 + dc * (j + 1.0)
        xl = _finite(st[bl + j])
        xr = _finite(st[br + j])
        if p0 != 1.0 or p1 != 1.0:  # the master gain, ramped within the chunk
            m = p0 + dp * (j + 1.0)
            xl *= m
            xr *= m
        peak = max(abs(xl), abs(xr))
        g = c / peak if peak > c else 1.0
        while tail > head and st[dq_v + ((tail - 1) & mask)] >= g:
            tail -= 1
        st[dq_v + (tail & mask)] = g
        st[dq_t + (tail & mask)] = t
        tail += 1
        while st[dq_t + (head & mask)] <= t - window:
            head += 1
        held = st[dq_v + (head & mask)]
        over = over + 1 if held < 1.0 else 0
        floor = average if over > hold else 1.0  # sustained: back to the average only
        r += k_rel * (floor - r) if r < floor else 0.0
        if held < r:
            r = held
        average += k_avg * (r - average) + k_rec * (1.0 - average)
        if average > 1.0 - 1e-9:
            average = 1.0
            if r > 1.0 - 1e-9:
                r = 1.0
        total += r
        st[box + (t & mask)] = r
        gain = total / width
        total -= st[box + ((t - width + 1) & mask)]
        lowest = min(lowest, gain)
        st[dly_l + (t & mask)] = xl
        st[dly_r + (t & mask)] = xr
        safe = c * (1.0 - 2.0**-23)  # stays at or under c after rounding to float32
        yl = st[dly_l + ((t - big_n) & mask)] * gain
        yr = st[dly_r + ((t - big_n) & mask)] * gain
        st[bl + j] = min(max(yl, -safe), safe)
        st[br + j] = min(max(yr, -safe), safe)
        t += 1
    st[s + LIM_T] = t
    st[s + LIM_HEAD] = head
    st[s + LIM_TAIL] = tail
    st[s + LIM_GAIN] = r
    st[s + LIM_AVERAGE] = average
    st[s + LIM_OVER] = over
    st[s + LIM_C] = c1
    st[s + LIM_PRE_C] = p1
    st[s + LIM_REDUCTION] = min(st[s + LIM_REDUCTION], lowest)  # until Python reads it
