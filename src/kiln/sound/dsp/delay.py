"""Delay lines and the plucked string, ported from STK (the Synthesis ToolKit, Perry Cook
and Gary Scavone).

STK's licence is MIT-style; the credit is in Kiln's ``NOTICE``. Echo and chorus
build on ``delay_l`` (STK's DelayL); the plucked string (``pluck_start``,
``pluck_render``: STK's Plucked) on ``allpass`` (the fractional part of STK's
DelayA), with its loop in the voice's row of voice memory.

Stateful units take ``(st, o, ...)``: their state lives at ``st[o:]`` (see
``kiln.sound.dsp``).
"""

import math

from numba import njit

from kiln.sound.dsp import drums, osc
from kiln.sound.dsp import filter as flt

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


@njit(**_JIT)
def allpass_coefficient(delay, w):
    """The first-order allpass coefficient whose phase delay at ``w`` is exactly ``delay``.

    The fractional part of STK's DelayA, which uses Thiran's ``(1 - d) / (1 + d)``:
    the same allpass, with its coefficient solved at one frequency instead of at DC,
    ``sin(w (1 - d) / 2) / sin(w (1 + d) / 2)``, so a string tuned with it is in tune
    at its fundamental at any pitch (the two agree as ``w`` goes to 0).

    Args:
        delay: The phase delay wanted, samples, 0.5 to 1.5 (STK's range, where the
            phase delay is flattest).
        w: The frequency it must be exact at, radians per sample, below pi / 2.

    Returns:
        ``eta`` for ``allpass``.
    """
    return math.sin(0.5 * w * (1.0 - delay)) / math.sin(0.5 * w * (1.0 + delay))


@njit(**_JIT)
def allpass(st, o, x, eta):
    """One sample of the first-order allpass ``(eta + z^-1) / (1 + eta z^-1)``. Two slots.

    STK's DelayA interpolation: a fractional delay with a flat magnitude, so it adds
    no damping to a feedback loop (linear interpolation would, more at some pitches
    than others).
    """
    y = eta * x + st[o] - eta * st[o + 1]
    st[o] = x
    st[o + 1] = y
    return y


# The plucked string (kiln.Pluck): state from o, after the header it shares with the
# drums (dsp.drums: RNG .. VOL, fade, fading, loudness), and its loop in voice memory.
S_W = drums.X  # write index in the voice's memory row
S_N = S_W + 1  # whole samples of delay
S_ETA = S_W + 2  # allpass coefficient (the fraction)
S_AP = S_W + 3  # allpass state (2)
S_A = S_W + 5  # loop filter pole
S_LP = S_W + 6  # loop filter state
S_G = S_W + 7  # loop gain now (glides to S_G_HELD, or to S_G_DAMP after note_off)
S_G_HELD = S_W + 8
S_G_DAMP = S_W + 9
S_HMAG = S_W + 10  # the loop filter's gain at the fundamental
S_PERIOD = S_W + 11  # the period, samples
S_KG = S_W + 12  # the loop gain's glide coefficient
S_DC = S_W + 13  # the output's DC blocker (2): the loop keeps DC longest
S_DC_POLE = S_W + 15
PLUCK_SLOTS = S_W + 16

LOOP_POLE = 0.8  # the loop filter's pole at brightness 0 (0 at brightness 1)
PICK_POLE = 0.9  # the pick filter's pole at brightness 0, velocity 0
G_MAX = 0.99999  # the loop gain never reaches 1: the string always decays
DAMP_S = 0.08  # a damped string (note_off) falls 60 dB in this long
DAMP_GLIDE_S = 0.002  # the loop gain glides between held and damped over this
DC_HZ = 10.0  # the output's DC blocker
SHAPE_MIX = 1.0  # the pick's triangle, at this RMS over the noise's
ONSET_S = 0.005  # decay is measured from the level this far into the note
PLUCK_GAIN = 0.5  # a pluck at velocity 1 and volume 1 peaks near -6 dBFS
PLUCK_MIN_PERIOD = 8.0  # the highest pitch is sample rate / 8 (6 kHz at 48 kHz)
LOW_HARMONICS = 6  # harmonics whose power is always measured at the pluck
MEASURE_OPS = 8192  # samples times harmonics measured at most beyond those (the rest estimated)
HARMONICS = 256  # harmonics the decay is solved over
# What a pluck costs the audio thread, as a share of one analog Synth voice (measured,
# with a margin: tests/test_sound_pluck_sfx.py checks it).
PLUCK_COST = 0.05


@njit(**_JIT)
def _loop_gain(a, w):
    """The one-pole loop filter's gain at ``w``: ``(1 - a) / |1 - a e^(-iw)|``."""
    return (1.0 - a) / math.sqrt(1.0 - 2.0 * a * math.cos(w) + a * a)


@njit(**_JIT)
def _pick_shape(w, pole, gap):
    """The expected power of the pick's excitation at ``w``: its filter times its comb."""
    lp = (1.0 - pole) ** 2 / (1.0 - 2.0 * pole * math.cos(w) + pole * pole)
    if gap >= 1:
        lp *= 4.0 * math.sin(0.5 * w * gap) ** 2
    return lp


@njit(**_JIT)
def _filter_delay(a, w):
    """The one-pole loop filter's phase delay at ``w``, samples."""
    return math.atan2(a * math.sin(w), 1.0 - a * math.cos(w)) / w


@njit(**_JIT)
def _length(period, a, w):
    """Whole samples of loop delay: the rest of the period is the allpass's 0.5 to 1.5."""
    return int(period - _filter_delay(a, w) - 0.5)


@njit(**_JIT)
def _excite(st, o, m, n, seed, pole, pick):
    """Fills the loop's ``n`` samples with the pick's excitation.

    Noise through the pick filter, then the pick-position comb, with its mean removed
    (the loop keeps DC longest) and its peak at 1.
    """
    osc.seed(st, o + drums.RNG, seed)
    for _ in range(8):  # xorshift's first outputs from nearby seeds are alike: skip them
        osc.white(st, o + drums.RNG)
    y = 0.0
    for i in range(n):
        y = (1.0 - pole) * osc.white(st, o + drums.RNG) + pole * y
        st[m + i] = y
    gap = _gap(pick, n)
    if gap >= 1:
        for i in range(n - 1, gap - 1, -1):
            st[m + i] -= st[m + i - gap]
    # Plus the string's shape under the pick: a triangle with its apex at the pick, so
    # the fundamental is always strong (noise alone leaves its level to chance).
    noise = 0.0
    for i in range(n):
        noise += st[m + i] * st[m + i]
    scale = SHAPE_MIX * math.sqrt(3.0 * noise / n)  # a 0..1 triangle's RMS is 1/sqrt(3)
    apex = min(max(gap, 1), n - 1)
    for i in range(n):
        shape = i / apex if i < apex else (n - i) / (n - apex)
        st[m + i] += scale * shape
    mean = 0.0
    for i in range(n):
        mean += st[m + i]
    mean /= n
    peak = 1e-9
    for i in range(n):
        st[m + i] -= mean
        peak = max(peak, abs(st[m + i]))
    for i in range(n):
        st[m + i] /= peak


@njit(**_JIT)
def _gap(pick, n):
    return int(min(max(pick, 0.0), 0.5) * n + 0.5)


@njit(**_JIT)
def _measure(st, m, length, n, pole, pick):
    """The excitation's power per harmonic, for ``_string_gain``.

    The loop's n samples are one period, so harmonic k's power p_k is their DFT at
    bin k. It is measured for as many harmonics as about ``MEASURE_OPS`` steps allow
    (at least ``LOW_HARMONICS``, which ring longest; every one for high notes) and
    written to the memory row past the loop; the rest follow the expected shape of
    the pick filter and comb.

    Returns:
        (low, harmonics, rest): harmonics measured, harmonics counted, and the scale
        of the expected shape for the others.
    """
    harmonics = min(n // 2, HARMONICS)
    low = min(harmonics, max(LOW_HARMONICS, MEASURE_OPS // n), length - n - 2)
    scratch = m + n
    wc = 2.0 * math.pi / n  # bin 1 of the loop's samples
    power = 0.0
    for i in range(n):
        power += st[m + i] * st[m + i]
    power /= n
    measured = 0.0
    for k in range(1, low + 1):
        coef = 2.0 * math.cos(k * wc)
        s1 = 0.0
        s2 = 0.0
        for i in range(n):  # Goertzel's recurrence: one multiply per sample
            s1, s2 = st[m + i] + coef * s1 - s2, s1
        st[scratch + k] = 2.0 * (s1 * s1 + s2 * s2 - coef * s1 * s2) / (n * n)
        measured += st[scratch + k]
    gap = _gap(pick, n)
    shape = 0.0
    for k in range(low + 1, harmonics + 1):
        shape += _pick_shape(k * wc, pole, gap)
    rest = max(power - measured, 0.0) / shape if shape > 0.0 else 0.0
    return low, harmonics, rest


@njit(**_JIT)
def _string_gain(st, m, n, a, w, period, sr, span, low, harmonics, rest, pole, pick):
    """The loop gain that leaves 1e-6 of the string's energy after ``span / 2`` periods.

    Relative to the energy ``ONSET_S`` in, what is heard as the start of the note.
    Each harmonic k loses ``g * h_k`` per period (``h_k``: the loop filter's gain
    there), so the energy after ``x`` periods is ``g^(2x) * sum(p_k h_k^(2x))``:
    solved for g in one pass, with the excitation's powers from ``_measure``.
    """
    p = m + n
    wc = 2.0 * math.pi / n
    gap = _gap(pick, n)
    onset = max(2.0 * ONSET_S * sr / period, 2.0)  # at least one period in, times two
    span = max(span, onset + 1.0)
    first = 0.0
    top = -math.inf  # log(sum(p_k h_k^span)), summed in the log domain: it underflows
    total = 0.0
    for k in range(1, harmonics + 1):
        pk = st[p + k] if k <= low else rest * _pick_shape(k * wc, pole, gap)
        if pk <= 0.0:
            continue
        log_h = math.log(max(_loop_gain(a, k * w), 1e-300))
        first += pk * math.exp(onset * log_h)
        term = math.log(pk) + span * log_h
        if term > top:
            total = total * math.exp(top - term) + 1.0
            top = term
        else:
            total += math.exp(term - top)
    if first <= 0.0:
        return G_MAX
    return math.exp((math.log(1e-6 * first) - top - math.log(total)) / (span - onset))


@njit(**_JIT)
def pluck_start(st, o, m, length, sr, seed, freq, velocity, decay, brightness, pick, volume):
    """Plucks a string: fills its loop with the pick's noise and tunes the loop.

    Ported from STK's Plucked (Perry Cook and Gary Scavone): the Karplus-Strong string,
    a delay line one period long that feeds back through a loop filter and a loop gain,
    excited by noise through a one-pole pick filter. As in STK, the delay line is
    allpass-interpolated (DelayA) and shortened by the loop filter's phase delay at the
    fundamental, so the pitch is exact. Kiln's changes:

    - The loop filter is a one-pole low-pass whose pole is the ``brightness`` control
      (STK's is a fixed two-point average), and the pick filter darkens with it.
    - The pick position is a comb on the excitation (Jaffe and Smith, "Extensions of
      the Karplus-Strong plucked-string algorithm", CMJ 1983): a string plucked at
      ``pick`` of its length has no harmonics with a node there.
    - The loop gain is set from ``decay``: the energy left in all the harmonics, each
      losing its own share per period, is 60 dB down at ``decay``. Where the loop
      filter alone would damp the string faster, it is brightened instead.

    Args:
        st, o: State (``PLUCK_SLOTS`` slots).
        m, length: The loop's memory, ``st[m : m + length]``; ``length`` is a power of two.
        sr: Sample rate, Hz.
        seed: Any integer; a new one per pluck.
        freq: Pitch, Hz (clamped to ``sr / (length - 4)`` .. ``sr / PLUCK_MIN_PERIOD``).
        velocity: 0 to 1: level, and brightness of the pick.
        decay: Seconds to fall 60 dB while held.
        brightness: 0 (a dull thump) to 1 (a wiry ring).
        pick: Where the string is plucked, 0 to 0.5 of its length (0: no comb).
        volume: The instrument's volume now.
    """
    for i in range(PLUCK_SLOTS):
        st[o + i] = 0.0
    f = min(max(freq, sr / (length - 4.0)), sr / PLUCK_MIN_PERIOD)
    period = sr / f
    w = 2.0 * math.pi / period
    v = min(max(velocity, 0.0), 1.0)
    b = min(max(brightness, 0.0), 1.0)
    span = 2.0 * max(decay, 0.01) * f  # periods in decay, times two (energy)
    pole = PICK_POLE * (1.0 - b) * (1.0 - 0.3 * v)
    a = LOOP_POLE * (1.0 - b)
    n = _length(period, a, w)
    # The loop gain that brings the whole sound 60 dB down at decay: solved over the
    # excitation's harmonics (``_string_gain``). If the loop filter is too dark to ring
    # that long, it is brightened just enough, which shortens its delay: the loop is
    # then refilled at the new length.
    a0 = a
    for _ in range(4):
        _excite(st, o, m, n, seed, pole, pick)
        low, harmonics, rest = _measure(st, m, length, n, pole, pick)
        a = a0
        g = _string_gain(st, m, n, a, w, period, sr, span, low, harmonics, rest, pole, pick)
        if g <= G_MAX:
            break
        lo = 0.0
        hi = a0
        for _ in range(30):
            a = 0.5 * (lo + hi)
            if (
                _string_gain(st, m, n, a, w, period, sr, span, low, harmonics, rest, pole, pick)
                > G_MAX
            ):
                hi = a
            else:
                lo = a
        a = lo
        g = _string_gain(st, m, n, a, w, period, sr, span, low, harmonics, rest, pole, pick)
        longer = _length(period, a, w)
        if longer == n:
            break
        n = longer  # refill at the new length (the same noise), and solve again
    g = min(g, G_MAX)
    hmag = _loop_gain(a, w)
    # Within 0.5 to 1.5 but where the refills did not settle (then still stable).
    fraction = min(max(period - n - _filter_delay(a, w), 0.2), 2.0)
    st[o + S_W] = n
    st[o + S_N] = n
    st[o + S_ETA] = allpass_coefficient(fraction, w)
    st[o + S_A] = a
    st[o + S_G] = g
    st[o + S_G_HELD] = g
    st[o + S_G_DAMP] = min(10.0 ** (-3.0 / (DAMP_S * f)) / hmag, g)
    st[o + S_HMAG] = hmag
    st[o + S_PERIOD] = period
    st[o + S_KG] = 1.0 - math.exp(-1.0 / (DAMP_GLIDE_S * sr))
    st[o + S_DC_POLE] = math.exp(-2.0 * math.pi * DC_HZ / sr)
    st[o + drums.VOL] = volume
    st[o + drums.GAIN] = v * PLUCK_GAIN
    st[o + drums.LEVEL] = 1.0


@njit(**_JIT)
def pluck_render(st, o, m, length, bus, n, gate, vol_target, k):
    """Adds ``n`` samples of the string to ``st[bus:]``; returns how loud it still is.

    Args:
        st, o: State.
        m, length: The loop's memory, as given to ``pluck_start``.
        bus: Offset of the mix bus in ``st``.
        n: Samples.
        gate: Above 0 while the note is held; at 0 the string is damped.
        vol_target: The instrument's volume; the voice glides to it with coefficient ``k``.
        k: The control glide coefficient.

    Returns:
        The fundamental's amplitude now, full scale; 0 once a fade-out has ended. The
        voice stops when this falls below -90 dBFS.
    """
    mask = length - 1
    write = int(st[o + S_W])
    delay = int(st[o + S_N])
    eta = st[o + S_ETA]
    a = st[o + S_A]
    lp = st[o + S_LP]
    g = st[o + S_G]
    target = st[o + S_G_HELD] if gate > 0.0 else st[o + S_G_DAMP]
    kg = st[o + S_KG]
    dc_pole = st[o + S_DC_POLE]
    for j in range(n):
        x = allpass(st, o + S_AP, st[m + ((write - delay) & mask)], eta)
        lp = (1.0 - a) * x + a * lp
        g += kg * (target - g)
        y = g * lp
        st[m + write] = y
        write = (write + 1) & mask
        y = flt.dc_block(st, o + S_DC, y, dc_pole)
        st[bus + j] += drums._out(st, o, y, vol_target, k)
    st[o + S_W] = write
    st[o + S_LP] = lp if abs(lp) >= 1e-30 else 0.0
    st[o + S_G] = g
    flt.flush(st, o + S_AP, 2)
    flt.flush(st, o + S_DC, 2)
    level = st[o + drums.LEVEL] * (g * st[o + S_HMAG]) ** (n / st[o + S_PERIOD])
    st[o + drums.LEVEL] = level
    if drums.fading(st, o) and st[o + drums.FADE] - 1.0 >= st[o + drums.FADE_N]:
        return 0.0
    return level * st[o + drums.GAIN] * max(st[o + drums.VOL], vol_target)
