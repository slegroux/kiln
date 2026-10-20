"""Filters: zero-delay-feedback analog models, STK's simple filters, and a half-band decimator.

The analog filters are topology-preserving transforms (TPT) of their analog
circuits, solved without a unit delay in the feedback loop ("zero-delay
feedback", ZDF), so cutoff and resonance behave as on the analog prototype up
to high frequencies and can be modulated every sample (Vadim Zavalishin, *The
Art of VA Filter Design*, rev. 2.1, chapters 3 to 6):

- ``svf``: the state-variable filter (low-pass, band-pass, high-pass, notch; 12 dB
  per octave), with a soft limiter in its damping path, the feedback that sets the
  resonance, which only bites near self-oscillation levels.
- ``ladder``: the Moog-style four-pole (24 dB per octave) low-pass, with a
  ``tanh`` on the input stage inside the feedback loop. It is a linearised
  zero-delay solve with input-stage saturation: a simplification of Antti
  Huovilainen's non-linear ladder ("Non-linear digital implementation of the
  Moog ladder filter", DAFx 2004), which saturates every stage. Loud input and
  high resonance compress, and at maximum resonance it self-oscillates as a
  sine at the cutoff, with bounded output.
- ``ota_lowpass``: a generic four-pole (24 dB per octave) OTA-cascade low-pass, in
  the manner of the Prophet-5 (the Juno-60's is ``ir3109``): the ladder's linear
  response, but clean at the input, with a soft limiter in the resonance feedback
  instead, so loud notes keep their shape and the resonance, not the signal, compresses. It
  self-oscillates above the same feedback (resonance about 0.95), as a sine
  bounded by ``OTA_LIMIT``.
- ``ir3109``: the Juno-60's VCF, Roland's IR3109 (four OTA one-pole stages, each
  saturating as a differential pair) with the BA662 resonance loop, whose input-side
  compensation keeps the passband at unity at every resonance. It self-oscillates
  above resonance 0.89.
- ``highpass``: a one-pole (6 dB per octave) high-pass, the Juno's pre-filter HPF.

All take ``g = prewarp(cutoff, sample_rate)``.

Waveshapers: ``tanh_adaa`` and ``knee_adaa`` are memoryless saturators with
first-order antiderivative anti-aliasing (ADAA: Parker, Zavalishin and Le
Bivic, "Reducing the aliasing of nonlinear waveshaping using continuous-time
convolution", DAFx 2016): each output is the average of the curve over the
straight line between the last two inputs, ``(F(x) - F(x1)) / (x - x1)`` with
``F`` the curve's antiderivative. That removes most of the harmonics a hard
curve would fold back, at the cost of a half-sample delay (so ADAA is kept out
of the ladder's feedback loop, where that delay would detune the resonance:
-7% at a 5 kHz cutoff at 96 kHz).

The analog voice runs its oscillators and drive at eight times the sample
rate, the filters at twice, and returns to the stream rate through
``halfband_down``.

Stateful units take ``(st, o, ...)``: their state lives at ``st[o:]`` (see
``kiln.sound.dsp``).
"""

import math

import numpy as np
from numba import njit

_JIT = {"cache": True, "nogil": True, "error_model": "numpy"}

# SVF outputs (Synth's filter_type numbers 0 to 2, and 4; 3 is the ladder).
LOWPASS = 0
BANDPASS = 1
HIGHPASS = 2
NOTCH = 4

# The SVF's resonance limiter bites when the band-pass swing passes this many times
# the filter's Q, which a +-1 input only reaches when the resonance builds up near
# self-oscillation.
SVF_SATURATION = 3.0
# The ladder's feedback gain at resonance 1; it self-oscillates above 4.
LADDER_K_MAX = 4.2
# ota_lowpass's feedback limiter: the output level (before the passband gain-back) past
# which the resonance feedback compresses. It bounds the self-oscillation.
OTA_LIMIT = 0.5
# ir3109's BA662 feedback gain at resonance 1; the four equal poles self-oscillate at 4,
# so the threshold is resonance 4 / 4.5 = 0.89 (SoundForce reports about 90% RES).
IR3109_K_MAX = 4.5
# ir3109's OTA stages: each integrates IR3109_LEVEL * tanh(difference / IR3109_LEVEL),
# the differential pair's curve with its 2 Vt scaled to this signal level. Lower levels
# squeeze the stages harder and flatten the self-oscillation: 822 Hz for a 1 kHz cutoff at
# 1.0, 902 at 2.0, 969 at 4.0 (in the voice, resonance 1).
IR3109_LEVEL = 4.0
# ir3109's BA662: its output is k * IR3109_FB_LEVEL * tanh((x - y) / IR3109_FB_LEVEL).
# Its saturation, not the stages', bounds the self-oscillation (a uniform squeeze of
# the four stages only lowers the frequency where the loop gain is k / 4).
IR3109_FB_LEVEL = 1.0


@njit(**_JIT)
def prewarp(cutoff, sr):
    """The TPT integrator gain ``g = tan(pi * cutoff / sr)`` (bilinear transform, prewarped).

    The cutoff is clamped below ``0.49 * sr``.
    """
    return math.tan(math.pi * min(cutoff, 0.49 * sr) / sr)


@njit(**_JIT)
def svf_damping(resonance):
    """SVF damping ``R`` for a resonance from 0 to 1.

    0 is the Butterworth response (``R = 0.707``, no peak); every 1/6 of the range
    doubles the Q, up to Q = 45 (a 33 dB peak) at 1.
    """
    return 0.7071067811865476 * 2.0 ** (-6.0 * min(max(resonance, 0.0), 1.0))


@njit(**_JIT)
def svf(st, o, x, g, damping, mode):
    """One sample of Zavalishin's TPT state-variable filter. Two slots.

    The linear part is the analog SVF solved without delay (Zavalishin, ch. 4):
    ``LP = 1 / (s^2 + 2 R s + 1)``, ``BP = s / (...)``, ``HP = s^2 / (...)`` and
    ``NOTCH = LP + HP = (s^2 + 1) / (...)``, with ``s`` normalised to the cutoff.
    The damping path, which sets the resonance, has a soft limiter in it, as the diode
    limiters in the resonance loop of analog SVFs do: band-pass swings beyond about ``L
    = SVF_SATURATION * Q`` get extra damping ``1 - L tanh(bp / L) / bp``, so the
    resonance compresses instead of growing without bound. Scaling ``L`` with ``Q``
    keeps the whole resonance range audible: an input of 0.5 at the cutoff stays within
    3 dB of the linear peak up to resonance 0.9. The limiter is linearised at the
    zero-delay estimate of the band-pass output and the loop is solved again with that
    damping, so every sample is a stable linear TPT step.

    Args:
        st, o: State (two slots: the band-pass and low-pass integrators).
        x: Input sample.
        g: ``prewarp(cutoff, sr)``.
        damping: ``R`` from ``svf_damping``; ``Q = 1 / (2 R)``.
        mode: ``LOWPASS``, ``BANDPASS``, ``HIGHPASS`` or ``NOTCH``.

    Returns:
        The output sample for ``mode``.
    """
    s1 = st[o]
    s2 = st[o + 1]
    r2 = 2.0 * damping
    bp = g * (x - (r2 + g) * s1 - s2) / (1.0 + g * (r2 + g)) + s1
    if abs(bp) > 1e-9:
        level = SVF_SATURATION / r2  # SVF_SATURATION * Q
        r2 += 1.0 - level * math.tanh(bp / level) / bp
    hp = (x - (r2 + g) * s1 - s2) / (1.0 + g * (r2 + g))
    v1 = g * hp
    bp = v1 + s1
    v2 = g * bp
    lp = v2 + s2
    st[o] = bp + v1
    st[o + 1] = lp + v2
    if mode == LOWPASS:
        return lp
    if mode == BANDPASS:
        return bp
    if mode == NOTCH:
        return lp + hp
    return hp


@njit(**_JIT)
def svf_linear(st, o, x, g, damping, mode):
    """One sample of the linear TPT state-variable filter: ``svf`` without its limiter. Two slots.

    The same zero-delay solve (Zavalishin, ch. 4) and the same state, for low-Q bands
    that never approach self-oscillation (the drums' band-passes and high-passes):
    half the cost of ``svf``, which spends a ``tanh`` per sample on its limiter.

    Args:
        st, o: State (two slots: the band-pass and low-pass integrators).
        x: Input sample.
        g: ``prewarp(cutoff, sr)``.
        damping: ``R``; ``Q = 1 / (2 R)``.
        mode: ``LOWPASS``, ``BANDPASS`` or ``HIGHPASS``.
    """
    s1 = st[o]
    s2 = st[o + 1]
    r2 = 2.0 * damping
    hp = (x - (r2 + g) * s1 - s2) / (1.0 + g * (r2 + g))
    v1 = g * hp
    bp = v1 + s1
    v2 = g * bp
    lp = v2 + s2
    st[o] = bp + v1
    st[o + 1] = lp + v2
    if mode == LOWPASS:
        return lp
    if mode == BANDPASS:
        return bp
    return hp


@njit(**_JIT)
def ladder(st, o, x, g, k):
    """One sample of the four-pole ladder low-pass with in-loop saturation. Four slots.

    Four TPT one-pole stages with global negative feedback ``k``. The
    zero-delay loop is solved for the linear ladder (Zavalishin, ch. 5), and
    the solved stage-one input goes through ``tanh`` before the stages run,
    which puts the saturation inside the feedback loop. This is a single,
    linearised pass with input-stage saturation only, a simplification of
    Huovilainen's model (which saturates every stage). The output is scaled by
    ``1 + k / 2``, which gives back half of the passband the feedback takes away
    (a ladder's DC gain is ``1 / (1 + k)``).

    Small signals see the linear response
    ``(1 + k / 2) / ((1 + s)^4 + k)``, with ``s`` normalised to the cutoff. Above
    ``k = 4`` it self-oscillates at the cutoff; the ``tanh`` bounds the swing.
    Up to a quarter of the sample rate the output stays within +-(1 + k / 2); near
    Nyquist the bilinear stages overshoot a little (measured: 1.45 times that at
    0.42 of the sample rate, on loud noise).

    Args:
        st, o: State (four slots, one per stage).
        x: Input sample.
        g: ``prewarp(cutoff, sr)``.
        k: Feedback (resonance), 0 to ``LADDER_K_MAX``.

    Returns:
        The low-pass output sample.
    """
    big_g = g / (1.0 + g)
    s1 = st[o]
    s2 = st[o + 1]
    s3 = st[o + 2]
    s4 = st[o + 3]
    # Each stage's output is G * input + s / (1 + g); chain them to the ladder output.
    h = 1.0 / (1.0 + g)
    sigma = big_g * (big_g * (big_g * s1 * h + s2 * h) + s3 * h) + s4 * h
    g4 = big_g * big_g * big_g * big_g
    u = math.tanh((x - k * sigma) / (1.0 + k * g4))
    v = (u - s1) * big_g
    y1 = v + s1
    st[o] = y1 + v
    v = (y1 - s2) * big_g
    y2 = v + s2
    st[o + 1] = y2 + v
    v = (y2 - s3) * big_g
    y3 = v + s3
    st[o + 2] = y3 + v
    v = (y3 - s4) * big_g
    y4 = v + s4
    st[o + 3] = y4 + v
    return y4 * (1.0 + 0.5 * k)


@njit(**_JIT)
def ota_lowpass(st, o, x, g, k):
    """One sample of the OTA-cascade four-pole low-pass. Four slots.

    Four TPT one-pole stages with global negative feedback ``k``, as in ``ladder``
    (the same zero-delay solve, Zavalishin ch. 5, and the same small-signal
    response ``(1 + k / 2) / ((1 + s)^4 + k)``), with the non-linearity where the
    OTA polysynths' resonance circuits put it: in the feedback path, not at the
    input. The linear loop is solved once to estimate the output ``y``; the
    feedback is then limited to ``OTA_LIMIT * tanh(y / OTA_LIMIT)``, linearised
    as an effective gain ``k * OTA_LIMIT * tanh(y / OTA_LIMIT) / y``, and the loop
    is solved again with it (the ``svf`` limiter's method), so every sample is a
    stable linear TPT step. Loud input passes the stages unclipped, and a strong
    resonance compresses instead.

    Above ``k = 4`` it self-oscillates at the cutoff: the limiter lets the
    feedback settle where the loop gain is 1, so the sine stays bounded: about half
    of ``OTA_LIMIT`` before the gain-back, 0.7 after it at ``LADDER_K_MAX``, as loud
    as the ladder sings in the voice (``tests/test_sound_classic.py``).

    Args:
        st, o: State (four slots, one per stage).
        x: Input sample.
        g: ``prewarp(cutoff, sr)``.
        k: Feedback (resonance), 0 to ``LADDER_K_MAX``.

    Returns:
        The low-pass output sample.
    """
    big_g = g / (1.0 + g)
    s1 = st[o]
    s2 = st[o + 1]
    s3 = st[o + 2]
    s4 = st[o + 3]
    h = 1.0 / (1.0 + g)
    sigma = big_g * (big_g * (big_g * s1 * h + s2 * h) + s3 * h) + s4 * h
    g4 = big_g * big_g * big_g * big_g
    y = (g4 * x + sigma) / (1.0 + k * g4)  # the linear loop's output
    ke = k
    if abs(y) > 1e-9:
        ke = k * OTA_LIMIT * math.tanh(y / OTA_LIMIT) / y
    u = (x - ke * sigma) / (1.0 + ke * g4)
    v = (u - s1) * big_g
    y1 = v + s1
    st[o] = y1 + v
    v = (y1 - s2) * big_g
    y2 = v + s2
    st[o + 1] = y2 + v
    v = (y2 - s3) * big_g
    y3 = v + s3
    st[o + 2] = y3 + v
    v = (y3 - s4) * big_g
    y4 = v + s4
    st[o + 3] = y4 + v
    return y4 * (1.0 + 0.5 * k)


@njit(**_JIT)
def ir3109(st, o, x, g, k):
    """One sample of the IR3109 four-pole low-pass with the Juno-60's BA662 resonance. Four slots.

    The circuit (Electric Druid, "IR3109 OTA filter chip", the Juno-6 section): four
    OTA integrators, each buffered, with one exponential converter for all four; a
    BA662 OTA takes the filter output on its inverting input and the filter input on
    its non-inverting one, and its output ``k (x - y)`` is summed with ``x`` at the
    filter input. The stages therefore see ``u = (1 + k) x - k y``: the feedback is
    regenerative at the cutoff (45 degrees a stage, 180 in all), and the DC gain is
    ``(1 + k) / (1 + k) = 1`` at every resonance, so the passband compensation is
    built in rather than an ad-hoc gain-back. The small-signal response is
    ``(1 + k) / ((1 + s)^4 + k)``, with ``s`` normalised to the cutoff; four equal
    poles self-oscillate at ``k = 4``, at the cutoff.

    Each stage is a TPT one-pole (Zavalishin, *The Art of VA Filter Design*, rev. 2.1,
    ch. 3 and 5; Urs Heckmann, "One Pole Unlimited") whose OTA integrates
    ``L tanh((in - out) / L)`` of its input difference, ``L = IR3109_LEVEL``: the
    differential pair's ``tanh(Vdiff / 2 Vt)``. The BA662 is an OTA too: its output is
    ``k F tanh((x - y) / F)``, ``F = IR3109_FB_LEVEL``. The zero-delay loop is solved
    once with everything linear. The BA662's ``tanh`` is linearised at that estimate of
    ``x - y``, as an effective feedback ``k tanh(e) / e`` (``e = (x - y) / F``), and
    each stage's at its estimated difference ``d``, as a conductance
    ``tanh(d / L) / (d / L)`` that scales its integrator gain; the loop is solved again
    with those gains (the ``svf`` limiter's method), so every sample is a stable linear
    TPT step. Small signals see the linear filter; loud ones slew-limit stage by stage.
    The BA662's saturation bounds the self-oscillation, settling where its effective
    feedback is 4: a near-sine, as loud as ``ota_lowpass``'s. (Squeezing the four stages
    alike would only lower the frequency where the loop gain is ``k / 4``; their
    compression flattens the sine a little, -3% at ``IR3109_LEVEL`` 4.)
    The voice runs it at four times the stream rate.

    Args:
        st, o: State (four slots, one per stage).
        x: Input sample.
        g: ``prewarp(cutoff, sr)``.
        k: The BA662 feedback (resonance), 0 to ``IR3109_K_MAX``, before its saturation.

    Returns:
        The low-pass output sample.
    """
    s1 = st[o]
    s2 = st[o + 1]
    s3 = st[o + 2]
    s4 = st[o + 3]
    # The linear loop: every stage at gain g, the BA662 at k.
    big_g = g / (1.0 + g)
    h = 1.0 / (1.0 + g)
    sigma = big_g * (big_g * (big_g * s1 * h + s2 * h) + s3 * h) + s4 * h
    g4 = big_g * big_g * big_g * big_g
    y = (g4 * (1.0 + k) * x + sigma) / (1.0 + k * g4)
    # The BA662's tanh, linearised at that estimate of its difference x - y.
    e = (x - y) / IR3109_FB_LEVEL
    ke = k * math.tanh(e) / e if abs(e) > 1e-6 else k
    # Each stage's difference there, and the conductance its tanh leaves at it.
    u = x + ke * (x - y)
    y1 = big_g * u + s1 * h
    y2 = big_g * y1 + s2 * h
    y3 = big_g * y2 + s3 * h
    y4 = big_g * y3 + s4 * h
    inv = 1.0 / IR3109_LEVEL
    d = (u - y1) * inv
    g1 = g * math.tanh(d) / d if abs(d) > 1e-6 else g
    d = (y1 - y2) * inv
    g2 = g * math.tanh(d) / d if abs(d) > 1e-6 else g
    d = (y2 - y3) * inv
    g3 = g * math.tanh(d) / d if abs(d) > 1e-6 else g
    d = (y3 - y4) * inv
    g4s = g * math.tanh(d) / d if abs(d) > 1e-6 else g
    # The loop again, with those gains.
    a1 = g1 / (1.0 + g1)
    a2 = g2 / (1.0 + g2)
    a3 = g3 / (1.0 + g3)
    a4 = g4s / (1.0 + g4s)
    b1 = s1 / (1.0 + g1)
    b2 = s2 / (1.0 + g2)
    b3 = s3 / (1.0 + g3)
    b4 = s4 / (1.0 + g4s)
    gp = a1 * a2 * a3 * a4
    sigma = a4 * (a3 * (a2 * b1 + b2) + b3) + b4
    y = (gp * (1.0 + ke) * x + sigma) / (1.0 + ke * gp)
    u = x + ke * (x - y)
    v = (u - s1) * a1
    y1 = v + s1
    st[o] = y1 + v
    v = (y1 - s2) * a2
    y2 = v + s2
    st[o + 1] = y2 + v
    v = (y2 - s3) * a3
    y3 = v + s3
    st[o + 2] = y3 + v
    v = (y3 - s4) * a4
    y4 = v + s4
    st[o + 3] = y4 + v
    return y4


@njit(**_JIT)
def highpass(st, o, x, g):
    """One sample of a one-pole TPT high-pass (6 dB per octave). One slot.

    ``HP = s / (s + 1)``, with ``s`` normalised to the cutoff: the input minus a
    zero-delay one-pole low-pass (Zavalishin, ch. 3).

    Args:
        st, o: State (the low-pass integrator).
        x: Input sample.
        g: ``prewarp(cutoff, sr)``.
    """
    s1 = st[o]
    v = (x - s1) * g / (1.0 + g)
    lp = v + s1
    st[o] = lp + v
    return x - lp


@njit(**_JIT)
def one_pole(st, o, x, pole):
    """A one-pole low-pass, ``y = (1 - pole) x + pole y[-1]``. One slot.

    Modelled on STK's OnePole (``setPole``), with unity gain at DC.
    """
    y = (1.0 - pole) * x + pole * st[o]
    st[o] = y
    return y


@njit(**_JIT)
def dc_block(st, o, x, pole):
    """A DC blocker, ``y = x - x[-1] + pole y[-1]``. Two slots.

    Modelled on STK's PoleZero with ``setBlockZero(pole)``. A pole of
    ``exp(-2 pi 10 / sr)`` puts the corner at 10 Hz.
    """
    y = x - st[o] + pole * st[o + 1]
    st[o] = x
    st[o + 1] = y
    return y


LN2 = math.log(2.0)


@njit(**_JIT)
def log_cosh(x):
    """``log(cosh(x))``, the antiderivative of ``tanh``, without overflow."""
    a = abs(x)
    return a + math.log1p(math.exp(-2.0 * a)) - LN2


@njit(**_JIT)
def tanh_adaa(st, o, x):
    """``tanh(x)`` with first-order antiderivative anti-aliasing. Two slots.

    Returns ``(log cosh(x) - log cosh(x1)) / (x - x1)``, the mean of ``tanh`` between
    the previous input ``x1`` and ``x`` (``tanh`` of their midpoint when they are
    within 1e-5). Small, slow signals see ``tanh``, half a sample late.

    Args:
        st, o: State (the previous input and its ``log_cosh``).
        x: Input sample.
    """
    f = log_cosh(x)
    d = x - st[o]
    if abs(d) > 1e-5:
        y = (f - st[o + 1]) / d
    else:
        y = math.tanh(0.5 * (x + st[o]))
    st[o] = x
    st[o + 1] = f
    return y


@njit(**_JIT)
def knee(x, k, ceiling):
    """A soft ceiling: ``x`` up to ``|x| = k``, then a ``tanh`` bend toward ``+-ceiling``."""
    a = abs(x)
    if a <= k:
        return x
    room = ceiling - k
    return math.copysign(k + room * math.tanh((a - k) / room), x)


@njit(**_JIT)
def _knee_integral(x, k, ceiling):
    a = abs(x)
    if a <= k:
        return 0.5 * x * x
    room = ceiling - k
    return 0.5 * k * k + k * (a - k) + room * room * log_cosh((a - k) / room)


@njit(**_JIT)
def knee_adaa(st, o, x, k, ceiling):
    """``knee(x, k, ceiling)`` with first-order antiderivative anti-aliasing. Two slots.

    Below ``k`` it is exactly linear, half a sample late. See ``tanh_adaa``.
    """
    f = _knee_integral(x, k, ceiling)
    d = x - st[o]
    if abs(d) > 1e-5:
        y = (f - st[o + 1]) / d
    else:
        y = knee(0.5 * (x + st[o]), k, ceiling)
    st[o] = x
    st[o + 1] = f
    return y


def halfband_coefficients(n: int, transition: float) -> np.ndarray:
    """Allpass coefficients of an elliptic polyphase IIR half-band low-pass.

    The Valenzuela-Constantinides design, as computed in Laurent de Soras'
    HIIR library (``PolyphaseIir2Designer``). ``transition`` is the half-width
    of the transition band as a fraction of the high sample rate: the passband
    ends at ``0.25 - transition`` and the stopband starts at ``0.25 + transition``.

    Returns:
        ``n`` coefficients; even indices form one allpass branch, odd the other.
    """
    k = math.tan((1.0 - 2.0 * transition) * math.pi / 4.0) ** 2
    kk = (1.0 - k * k) ** 0.25
    e = 0.5 * (1.0 - kk) / (1.0 + kk)
    e4 = e**4
    q = e * (1.0 + e4 * (2.0 + e4 * (15.0 + 150.0 * e4)))
    order = 2 * n + 1
    coefs = []
    for index in range(n):
        c = index + 1
        num, i, sign = 0.0, 0, 1.0
        while True:
            term = q ** (i * (i + 1)) * math.sin((2 * i + 1) * c * math.pi / order) * sign
            num += term
            sign, i = -sign, i + 1
            if abs(term) < 1e-100:
                break
        den, i, sign = 0.0, 1, -1.0
        while True:
            term = q ** (i * i) * math.cos(2 * i * c * math.pi / order) * sign
            den += term
            sign, i = -sign, i + 1
            if abs(term) < 1e-100:
                break
        ww = num * q**0.25 / (den + 0.5)
        wwsq = ww * ww
        x = math.sqrt((1.0 - wwsq * k) * (1.0 - wwsq / k)) / (1.0 + wwsq)
        coefs.append((1.0 - x) / (1.0 + x))
    return np.array(coefs)


# 2x to 1x: eight coefficients with a 0.04 transition. At 2x 48 kHz the passband is flat
# (ripple below 1e-9 dB) to 20.2 kHz and the stopband, from 27.8 kHz, is 99 dB down.
HALFBAND = halfband_coefficients(8, 0.04)
HALFBAND_EVEN = HALFBAND[0::2].copy()
HALFBAND_ODD = HALFBAND[1::2].copy()
# 4x to 2x: six coefficients with a 0.1 transition. At 4x 48 kHz the passband is flat to
# 28.8 kHz and the stopband, from 67.2 kHz (what would fold below 28.8 kHz), is 104 dB down.
HALFBAND_4X = halfband_coefficients(6, 0.1)
HALFBAND_4X_EVEN = HALFBAND_4X[0::2].copy()
HALFBAND_4X_ODD = HALFBAND_4X[1::2].copy()


@njit(**_JIT)
def halfband_down(st, o, x0, x1, even, odd):
    """Decimates by two: two samples at the high rate in, one sample out.

    The polyphase IIR half-band ``H(z) = (A0(z^2) + z^-1 A1(z^2)) / 2``, with
    ``A0`` and ``A1`` cascades of first-order allpasses (``even`` and ``odd``,
    from ``halfband_coefficients``), evaluated at the odd output phase:
    ``y = (A0(x1) + A1(x0)) / 2``, each branch running at the low rate. Each
    allpass is ``(a + z^-1) / (1 + a z^-1)`` in transposed form, one slot each.

    Args:
        st, o: State: ``len(even) + len(odd)`` slots.
        x0, x1: Two consecutive samples at the high rate, oldest first.
        even, odd: The coefficient branches: ``HALFBAND_EVEN`` and ``HALFBAND_ODD``
            (2x to 1x), or ``HALFBAND_4X_EVEN`` and ``HALFBAND_4X_ODD`` (4x to 2x).
    """
    a = x1
    for i in range(len(even)):
        c = even[i]
        y = c * a + st[o + i]
        st[o + i] = a - c * y
        a = y
    b = x0
    o += len(even)
    for i in range(len(odd)):
        c = odd[i]
        y = c * b + st[o + i]
        st[o + i] = b - c * y
        b = y
    return 0.5 * (a + b)


@njit(**_JIT)
def flush(st, o, n):
    """Snaps ``n`` state slots from ``st[o]`` that are below 1e-30 to 0 (no denormals)."""
    for i in range(n):
        if abs(st[o + i]) < 1e-30:
            st[o + i] = 0.0
