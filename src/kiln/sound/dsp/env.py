"""Envelopes: an ADSR with exponential RC segments, and a one-pole glide.

An analog envelope generator charges and discharges a capacitor, so every
segment is an exponential approaching a target voltage, and a comparator ends
the attack when the level crosses the top. ``adsr`` models exactly that:

- attack charges toward ``1 + ATTACK_RATIO`` and ends on crossing 1;
- decay discharges toward a point just below ``sustain`` and stops at it;
- release discharges toward just below 0 and stops at 0, which ends the note.

Aiming past the end point makes each segment a pure exponential that still
reaches its end in exactly the time set (to the sample): from 0, the attack
takes ``attack`` seconds; from 1, the decay takes ``decay`` seconds to reach
the sustain level; and the release takes ``release`` seconds to reach 0 from
wherever it starts, because its target is scaled to the level it starts from. The ratios
set the curvature: 0.3 gives the attack its convex, analog charge shape;
1e-4 makes decay and release fall quickly, then settle (the level is down
60 dB at three quarters of the release time). The coefficient form follows
Nigel Redmon's "Envelope generators" (EarLevel Engineering, 2013).

Times and the sustain level mean what they mean in STK's ADSR; the segments
are exponential rather than STK's linear ramps.

Stateful units take ``(st, o, ...)``: their state lives at ``st[o:]`` (see
``kiln.sound.dsp``).
"""

import math

from numba import njit

_JIT = {"cache": True, "nogil": True, "error_model": "numpy"}

# Stages.
IDLE = 0
ATTACK = 1
DECAY = 2
SUSTAIN = 3
RELEASE = 4

ATTACK_RATIO = 0.3
DECAY_RATIO = 1e-4
RELEASE_RATIO = 1e-4

ADSR_SLOTS = 3


@njit(**_JIT)
def rc_coef(seconds, sr, ratio):
    """The per-sample coefficient of a segment that ends ``seconds`` after it starts.

    A segment from 0 toward ``1 + ratio`` crosses 1 after ``seconds * sr`` samples
    (at least one) when each sample does ``level = target + (level - target) * coef``.
    """
    n = max(seconds * sr, 1.0)
    return math.exp(-math.log((1.0 + ratio) / ratio) / n)


@njit(**_JIT)
def adsr_gate(st, o, on):
    """Opens (``on`` True: attack) or closes (release) the envelope at ``st[o]`` (three slots).

    Equivalent to STK's ADSR::keyOn and ADSR::keyOff. Both start from the
    current level, as an analog envelope does: a retriggered note attacks from
    where its release had got to.
    """
    if on:
        st[o + 1] = ATTACK
    elif st[o + 1] != IDLE:
        st[o + 1] = RELEASE
        st[o + 2] = -RELEASE_RATIO * st[o]


@njit(**_JIT)
def adsr(st, o, attack_coef, decay_coef, sustain, release_coef):
    """One sample of the exponential ADSR. Three slots: level, stage and release target.

    Equivalent to STK's ADSR::tick, with exponential RC segments.

    Args:
        st, o: State (level, stage, release target).
        attack_coef: ``rc_coef(attack, sr, ATTACK_RATIO)``.
        decay_coef: ``rc_coef(decay, sr, DECAY_RATIO)``.
        sustain: Sustain level, 0 to 1.
        release_coef: ``rc_coef(release, sr, RELEASE_RATIO)``.

    Returns:
        The level, 0 to 1.
    """
    level = st[o]
    stage = st[o + 1]
    if stage == ATTACK:
        target = 1.0 + ATTACK_RATIO
        level = target + (level - target) * attack_coef
        if level >= 1.0:
            level = 1.0
            st[o + 1] = DECAY
    elif stage == DECAY:
        target = sustain - DECAY_RATIO * (1.0 - sustain)
        level = target + (level - target) * decay_coef
        if level <= sustain:
            level = sustain
            st[o + 1] = SUSTAIN
    elif stage == SUSTAIN:
        # A sustain knob turned while holding glides at the decay rate.
        level = sustain + (level - sustain) * decay_coef
    elif stage == RELEASE:
        target = st[o + 2]
        level = target + (level - target) * release_coef
        if level <= 0.0:
            level = 0.0
            st[o + 1] = IDLE
    st[o] = level
    return level


@njit(**_JIT)
def glide_coef(seconds, sr):
    """The coefficient of a one-pole glide with time constant ``seconds`` (0: instant)."""
    if seconds <= 0.0:
        return 1.0
    return 1.0 - math.exp(-1.0 / (seconds * sr))


@njit(**_JIT)
def glide(y, target, k):
    """One sample of a one-pole glide toward ``target``: an RC smoother, as on a control voltage."""
    return y + k * (target - y)
