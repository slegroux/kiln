"""Envelopes: an ADSR with exponential RC segments, and a one-pole glide coefficient.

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

The Juno-60's IR3R01 envelope (``Synth.env_model = "juno"``) is the same RC circuit
with its own targets, ``JUNO_ATTACK_RATIO`` and ``JUNO_DR_RATIO``: the attack charges
toward 4/3 of the trip level (a 10 V supply against a 7.5 V comparator), which puts
the attack's midpoint, at half its time, at 2/3 of the peak, as measured on the
hardware; decay and release aim far enough past their end that the time set is three
time constants (the documented 12 s range is 3 x a 4 s tau). Sources, collected in
kiln-juno-match's ``juno-60-numbers.md`` section 4: the Roland Juno-60 specifications
(A 1 ms to 3 s, D and R 2 ms to 12 s); AMSynths, "Roland IR3R01 clone" (2019) for the
circuit; and the KR-106 project's ADSR measurement documents (prose, not code) for
the overshoot target, the pure-RC fit and the 4 s tau.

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
# The Juno-60 envelope ("juno"): attack toward 10 V / 7.5 V = 4/3; decay and release end
# after three time constants, 1 / (e^3 - 1) of the distance past their end.
JUNO_ATTACK_RATIO = 1.0 / 3.0
JUNO_DR_RATIO = 1.0 / (math.exp(3.0) - 1.0)


@njit(**_JIT)
def rc_coef(seconds, sr, ratio):
    """The per-sample coefficient of a segment that ends ``seconds`` after it starts.

    A segment from 0 toward ``1 + ratio`` crosses 1 after ``seconds * sr`` samples
    (at least one) when each sample does ``level = target + (level - target) * coef``.
    """
    n = max(seconds * sr, 1.0)
    return math.exp(-math.log((1.0 + ratio) / ratio) / n)


@njit(**_JIT)
def adsr_gate(st, o, on, release_ratio=RELEASE_RATIO):
    """Opens (``on`` True: attack) or closes (release) the envelope at ``st[o]`` (three slots).

    Modelled on STK's ADSR::keyOn and ADSR::keyOff. Both start from the
    current level, as an analog envelope does: a retriggered note attacks from
    where its release had got to.
    """
    if on:
        st[o + 1] = ATTACK
    elif st[o + 1] != IDLE:
        st[o + 1] = RELEASE
        st[o + 2] = -release_ratio * st[o]


@njit(**_JIT)
def adsr(
    st,
    o,
    attack_coef,
    decay_coef,
    sustain,
    release_coef,
    attack_ratio=ATTACK_RATIO,
    decay_ratio=DECAY_RATIO,
):
    """One sample of the exponential ADSR. Three slots: level, stage and release target.

    Modelled on STK's ADSR::tick, with exponential RC segments.

    Args:
        st, o: State (level, stage, release target).
        attack_coef: ``rc_coef(attack, sr, ATTACK_RATIO)``.
        decay_coef: ``rc_coef(decay, sr, DECAY_RATIO)``.
        sustain: Sustain level, 0 to 1.
        release_coef: ``rc_coef(release, sr, RELEASE_RATIO)``.
        attack_ratio, decay_ratio: The ratios the coefficients were made with (the
            release's is ``adsr_gate``'s): ``JUNO_ATTACK_RATIO`` and ``JUNO_DR_RATIO``
            for the Juno-60's envelope.

    Returns:
        The level, 0 to 1.
    """
    level = st[o]
    stage = st[o + 1]
    if stage == ATTACK:
        target = 1.0 + attack_ratio
        level = target + (level - target) * attack_coef
        if level >= 1.0:
            level = 1.0
            st[o + 1] = DECAY
    elif stage == DECAY:
        target = sustain - decay_ratio * (1.0 - sustain)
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
