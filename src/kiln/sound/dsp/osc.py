"""Oscillators and noise: band-limited classic waveforms, analog drift, white and pink noise.

The waveforms are the naive ones with their corners rounded off by
polynomial band-limited corrections, which costs a few multiplies per sample
instead of a wavetable:

- PolyBLEP (band-limited step) for the jumps of the saw and the pulse:
  Välimäki and Huovilainen, "Antialiasing oscillators in subtractive
  synthesis", IEEE Signal Process. Mag., 2007 (the two-sample residual).
- PolyBLAMP (band-limited ramp) for the slope changes of the triangle:
  Esqueda, Välimäki and Bilbao, "Rounding corners with BLAMP", DAFx 2016. The
  two-sample BLAMP residual used here is the integral of the BLEP one,
  ``(1 - |x|)**3 / 6`` at ``x`` samples from the corner.

Two-sample corrections leave aliases about 25 dB down at 4 kHz on their own.
The analog voice runs the oscillators at eight times the sample rate, spreads
each correction over four of those samples (passing ``2 * dt``), and decimates
through half-band filters (``filter.halfband_down``): the audible aliases of a
4 kHz saw or pulse fall below -80 dB (``tests/test_sound_dsp.py`` measures it).

Phases are in cycles, in ``[0, 1)``. ``dt`` is the width of the corrections in
cycles: the phase increment per sample (frequency over sample rate), or a
multiple of it for wider corrections. It must stay below 0.5.

Stateful units take ``(st, o, ...)``: their state lives at ``st[o:]`` (see
``kiln.sound.dsp``).
"""

import math

from numba import njit

_JIT = {"cache": True, "nogil": True, "error_model": "numpy"}

# Waveform numbers, in the order of Synth's osc1_wave/osc2_wave/osc3_wave choices.
SINE = 0
TRIANGLE = 1
SAW = 2
PULSE = 3
TRI_SAW = 4
REVERSE_SAW = 5
SHAPES = 6
# A mixed wave's number: MIX plus a bitmask of its shapes (bit ``i`` for shape ``i``), so
# "saw+pulse" is ``MIX + (1 << SAW) + (1 << PULSE)``. Below MIX a number is one shape.
MIX = 64

TWO_PI = 2.0 * math.pi


@njit(**_JIT)
def poly_blep(t, dt):
    """The two-sample PolyBLEP residual of a unit upward step at phase 0.

    Add ``h * poly_blep(t, dt)`` to a naive waveform that jumps by ``h`` at
    phase 0 to band-limit the jump (Välimäki and Huovilainen 2007).

    Args:
        t: Phase in cycles, ``[0, 1)``.
        dt: Phase increment per sample, below 0.5.

    Returns:
        The correction: non-zero only within one sample of the jump.
    """
    if t < dt:
        x = t / dt - 1.0
        return -0.5 * x * x
    if t > 1.0 - dt:
        x = (t - 1.0) / dt + 1.0
        return 0.5 * x * x
    return 0.0


@njit(**_JIT)
def poly_blamp(t, dt):
    """The two-sample PolyBLAMP residual of a unit slope change at phase 0.

    Add ``m * poly_blamp(t, dt)`` to a naive waveform whose slope (per sample)
    grows by ``m`` at phase 0 to band-limit the corner (Esqueda, Välimäki and
    Bilbao 2016): ``(1 - |x|)**3 / 6`` at ``x`` samples from the corner.

    Args:
        t: Phase in cycles, ``[0, 1)``.
        dt: Phase increment per sample, below 0.5.

    Returns:
        The correction: non-zero only within one sample of the corner.
    """
    if t < dt:
        x = 1.0 - t / dt
        return x * x * x / 6.0
    if t > 1.0 - dt:
        x = 1.0 + (t - 1.0) / dt
        return x * x * x / 6.0
    return 0.0


@njit(**_JIT)
def sine(t):
    """A sine at phase ``t`` (cycles), from 0 going up."""
    return math.sin(TWO_PI * t)


@njit(**_JIT)
def saw(t, dt):
    """A PolyBLEP sawtooth, rising from -1 to 1 and jumping down at phase 0."""
    return 2.0 * t - 1.0 - 2.0 * poly_blep(t, dt)


@njit(**_JIT)
def pulse(t, dt, width):
    """A PolyBLEP pulse: +1 for the first ``width`` of the cycle, -1 after, DC removed.

    ``width`` 0.5 is a square. The mean, ``2 * width - 1``, is subtracted so that
    pulse-width modulation does not move the DC level (analog oscillators are
    AC-coupled).

    Args:
        t: Phase in cycles, ``[0, 1)``.
        dt: Phase increment per sample, below 0.5.
        width: Duty cycle, 0 to 1. Within ``dt`` of 0 or 1 the two edges' corrections
            overlap and add, which stays band-limited.
    """
    naive = 1.0 if t < width else -1.0
    down = t - width
    if down < 0.0:
        down += 1.0
    return naive + 2.0 * poly_blep(t, dt) - 2.0 * poly_blep(down, dt) - (2.0 * width - 1.0)


@njit(**_JIT)
def triangle(t, dt):
    """A PolyBLAMP triangle: -1 at phase 0, +1 at phase 0.5.

    The slope (per sample) turns by ``+8 dt`` at the trough and ``-8 dt`` at the
    peak; each corner gets its BLAMP correction.
    """
    naive = 1.0 - 4.0 * abs(t - 0.5)
    peak = t - 0.5
    if peak < 0.0:
        peak += 1.0
    return naive + 8.0 * dt * (poly_blamp(t, dt) - poly_blamp(peak, dt))


@njit(**_JIT)
def reverse_saw(t, dt):
    """A PolyBLEP reverse sawtooth: the saw upside down, falling from 1 to -1 and jumping up.

    It has the saw's spectrum (the same harmonics, inverted); on its own it sounds the
    same, and it differs only beside another oscillator or as a modulation shape.
    """
    return -saw(t, dt)


@njit(**_JIT)
def tri_saw(t, dt):
    """The triangle-sawtooth of the Minimoog's oscillators 1 and 2: triangle plus saw, halved.

    The sum of ``triangle`` and ``saw`` (both from -1 at phase 0), halved: a steep rise to
    0.5 at half the cycle, a gentle fall to 0, and a drop back to -1, the "shark fin". Its
    harmonics are the saw's (every one, falling 6 dB an octave) with the triangle's odd
    ones added in quadrature, so it is a saw with a stronger, rounder low end. Both parts
    keep their own band-limiting (PolyBLEP at the drop, PolyBLAMP at the corners).
    """
    return 0.5 * (triangle(t, dt) + saw(t, dt))


@njit(**_JIT)
def wave(shape, t, dt, width):
    """One of the waveforms by number: SINE ... REVERSE_SAW (PULSE with ``width``)."""
    if shape == SAW:
        return saw(t, dt)
    if shape == PULSE:
        return pulse(t, dt, width)
    if shape == TRIANGLE:
        return triangle(t, dt)
    if shape == TRI_SAW:
        return tri_saw(t, dt)
    if shape == REVERSE_SAW:
        return reverse_saw(t, dt)
    return sine(t)


@njit(**_JIT)
def mixed(bits, t, dt, width):
    """The mix of the shapes in ``bits`` (bit ``i`` for shape ``i``), at equal power.

    A mix sums its shapes, each at full level, and divides by the square root of their
    count: equal power, so a mix of shapes sounds about as loud as one of them (their
    harmonics mostly add in power), though its peaks can be higher (the drive after the
    mixer rounds them, as an analog mixer's does). A Juno-60 or a Prophet-5 sums its
    waves in the same way, with no normalisation at all.

    In a mix the pulse is high over the last ``width`` of the cycle, at the top of the
    saw's ramp, as an analog core makes it (a comparator on the ramp): "saw+pulse" adds
    up into a stepped ramp instead of cancelling. Alone, a pulse is high first (``pulse``).

    A waveform number ``w`` from ``MIX`` up is ``mixed(w - MIX, ...)``; below it, ``wave``.
    The caller branches, so a single shape never pays for the mix's loop.

    Args:
        bits: The shapes, a bitmask over ``SINE`` ... ``REVERSE_SAW``.
        t, dt, width: As for ``wave``.
    """
    y = 0.0
    count = 0
    for shape in range(SHAPES):
        if (bits >> shape) & 1:
            if shape == PULSE:
                high = t + width  # high from 1 - width: on the ramp's top
                if high >= 1.0:
                    high -= 1.0
                y += pulse(high, dt, width)
            else:
                y += wave(shape, t, dt, width)
            count += 1
    if count == 0:
        return 0.0
    return y / math.sqrt(count)


@njit(**_JIT)
def seed(st, o, value):
    """Seeds the white-noise generator at ``st[o]`` (one slot) from any integer."""
    s = (int(value) * 2654435761 + 0x9E3779B9) & 0xFFFFFFFF
    st[o] = float(s if s != 0 else 1)


@njit(**_JIT)
def white(st, o):
    """White noise, uniform in ``[-1, 1)``: Marsaglia's xorshift32. One slot, seed with ``seed``.

    Modelled on STK's Noise (a different generator, the same meaning).
    """
    s = int(st[o])
    s ^= (s << 13) & 0xFFFFFFFF
    s ^= s >> 17
    s ^= (s << 5) & 0xFFFFFFFF
    st[o] = float(s)
    return s * (1.0 / 2147483648.0) - 1.0


@njit(**_JIT)
def pink(st, o, w):
    """Pink noise (-3 dB per octave) from a white sample ``w``. Seven slots.

    Paul Kellett's refined pink filter (music-dsp, 1999): seven one-pole
    sections whose sum approximates 1/f within 0.05 dB above 9 Hz at 44.1 kHz.
    At 48 kHz its corners move up by 9%; the slope stays -3 dB per octave.
    Scaled so its level is close to the white noise it is made from.
    """
    b0 = 0.99886 * st[o] + w * 0.0555179
    b1 = 0.99332 * st[o + 1] + w * 0.0750759
    b2 = 0.96900 * st[o + 2] + w * 0.1538520
    b3 = 0.86650 * st[o + 3] + w * 0.3104856
    b4 = 0.55000 * st[o + 4] + w * 0.5329522
    b5 = -0.7616 * st[o + 5] - w * 0.0168980
    y = b0 + b1 + b2 + b3 + b4 + b5 + st[o + 6] + w * 0.5362
    st[o] = b0
    st[o + 1] = b1
    st[o + 2] = b2
    st[o + 3] = b3
    st[o + 4] = b4
    st[o + 5] = b5
    st[o + 6] = w * 0.115926
    return y * 0.25


# Drift: a slow random wander, low-passed white noise squashed into (-1, 1).
DRIFT_HZ = 0.4  # corner of the wander, Hz: a few slow swings per second
DRIFT_SPREAD = 0.7  # how much of the (-1, 1) range a typical excursion uses


@njit(**_JIT)
def drift_coefs(sr):
    """Returns ``(a, scale)`` for ``drift`` at sample rate ``sr``."""
    a = 1.0 - math.exp(-TWO_PI * DRIFT_HZ / sr)
    # Uniform white noise has variance 1/3; a one-pole keeps a / (2 - a) of it.
    std = math.sqrt(a / (2.0 - a) / 3.0)
    return a, DRIFT_SPREAD / std


@njit(**_JIT)
def drift(st, o, w, a, scale):
    """Analog oscillator drift: a value in (-1, 1) that wanders slowly. One slot.

    White noise ``w`` through a one-pole low-pass at ``DRIFT_HZ``, normalised to
    unit spread and squashed by ``tanh``, so the drift never exceeds its range:
    multiply by the drift depth in cents. Each voice and each oscillator gets
    its own wander, so a chord's notes beat slowly against each other, like the
    free-running oscillators of an analog polysynth.

    Args:
        st, o: State (one slot: the low-passed noise).
        w: A white-noise sample in ``[-1, 1)``.
        a, scale: From ``drift_coefs(sr)``.
    """
    y = st[o] + a * (w - st[o])
    st[o] = y
    return math.tanh(y * scale)
