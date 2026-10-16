"""Random numbers for one agent: what ``self.random()`` and ``self.normal(mu, sigma)`` draw.

A draw is a function of three numbers and nothing else: the run's key, the agent's id,
and which draw of the agent's step it is (the first is 0), which the agent's row of
``draws`` counts. ``run`` takes the key from the generator it is passed, once a run, so
the same seed gives the same runs, and each run draws afresh. With no state to share, the
agents draw the same numbers on one core or on all of them, in any order, and an agent
keeps its numbers when others are spawned or killed: its id is its own.

The generator is Philox-4x32-10 (Salmon, Moraes, Dror and Shaw, "Parallel random numbers:
as easy as 1, 2, 3", SC 2011): ten rounds that mix a 128-bit counter under a 64-bit key,
with 32-bit multiplies. Its authors found no failure in TestU01's BigCrush, including for
counters that count up one at a time, which is what neighbouring ids and draws are. The
counter is ``(draw, 0, id's low 32 bits, id's high 32 bits)`` and the key is the run's.

Each draw takes one block of 128 bits: a uniform number from its first 53, two normal
ones from its two halves by Box and Muller's transform. ``self.normal`` keeps the first
and ``agents.wander(self, ...)`` both.

``units`` is written twice: with Python's integers, for a step with ``debug=True``, and
with numba's 64-bit unsigned ones, for a compiled step, where a plain integer constant
would turn the arithmetic signed. The two give the same bits; the rest is written once
and is the same code in both, so a debug step draws exactly what the compiled one draws on
one machine: both call its libm for ``log`` and ``cos``. A compiled step calls the draws'
twins (``_one.compiled``), in which ``units`` is ``_units_u64``.

This module imports numba, so only the compile path imports it.
"""

from __future__ import annotations

import math

import numpy as np
from numba.extending import register_jitable

_M0, _M1 = 0xD2511F53, 0xCD9E8D57  # Philox-4x32's multipliers
_W0, _W1 = 0x9E3779B9, 0xBB67AE85  # what the key moves by each round (Weyl's sequence)
_LOW = 0xFFFFFFFF
_ROUNDS = 10
_UNIT = 2.0**-53  # 53 bits make a float64 in [0, 1), a multiple of this
_TAU = 2.0 * math.pi
_QUARTER = math.pi / 2


def philox(c0: int, c1: int, c2: int, c3: int, k0: int, k1: int) -> tuple[int, int, int, int]:
    """Philox-4x32-10 of the counter ``(c0, c1, c2, c3)`` under the key ``(k0, k1)``.

    Every number is a Python integer below 2**32. This is the reference ``units`` is
    checked against: Random123's known answers (tests).
    """
    for r in range(_ROUNDS):
        if r > 0:
            k0, k1 = (k0 + _W0) & _LOW, (k1 + _W1) & _LOW
        p0, p1 = _M0 * c0, _M1 * c2
        c0, c1, c2, c3 = (p1 >> 32) ^ c1 ^ k0, p1 & _LOW, (p0 >> 32) ^ c3 ^ k1, p0 & _LOW
    return c0, c1, c2, c3


def units(key, ident, draw) -> tuple[float, float]:
    """Two numbers in [0, 1), 53 bits each: the block for ``draw`` of agent ``ident``.

    Args:
        key: The run's key, 64 bits.
        ident: The agent's id.
        draw: Which draw of the agent's step this is, from 0.
    """
    key, ident, draw = int(key), int(ident), int(draw)
    x0, x1, x2, x3 = philox(
        draw & _LOW, draw >> 32, ident & _LOW, (ident >> 32) & _LOW, key & _LOW, key >> 32
    )
    return (((x0 << 32) | x1) >> 11) * _UNIT, (((x2 << 32) | x3) >> 11) * _UNIT


# units, compiled: every constant an unsigned 64-bit one, so no step turns the maths signed
_U = np.uint64
_M0U, _M1U, _W0U, _W1U, _LOWU = _U(_M0), _U(_M1), _U(_W0), _U(_W1), _U(_LOW)
_S11, _S32 = _U(11), _U(32)


def _units_u64(key, ident, draw):
    """``units``, compiled: a compiled step's draws call it, not inlined (``_one.compiled``).

    Spliced into every draw before numba types the step, its rounds took numba's SSA
    pass seconds in a tree of many draws; called, a draw costs a few nanoseconds more.
    """
    k, i, d = _U(key), _U(ident), _U(draw)
    c0, c1, c2, c3 = d & _LOWU, d >> _S32, i & _LOWU, i >> _S32
    k0, k1 = k & _LOWU, k >> _S32
    for r in range(_ROUNDS):
        if r > 0:
            k0, k1 = (k0 + _W0U) & _LOWU, (k1 + _W1U) & _LOWU
        p0, p1 = _M0U * c0, _M1U * c2
        c0, c1, c2, c3 = (p1 >> _S32) ^ c1 ^ k0, p1 & _LOWU, (p0 >> _S32) ^ c3 ^ k1, p0 & _LOWU
    a = ((c0 << _S32) | c1) >> _S11
    b = ((c2 << _S32) | c3) >> _S11
    return np.float64(a) * _UNIT, np.float64(b) * _UNIT


@register_jitable  # called, not inlined: a raise in the agents' loop keeps it off all cores
def _refuse(message):
    raise ValueError(message)


def gauss(key, ident, draw):
    """Two independent standard normal numbers from one block (Box and Muller).

    The second is ``r cos(a - pi / 2)``, which is ``r sin(a)`` but for rounding: compiled,
    a sine and a cosine of one angle become one call (``sincos``) whose sine can differ
    from Python's in the last bit, and the debug step would no longer draw the same.
    """
    u, v = units(key, ident, draw)
    r = math.sqrt(-2.0 * math.log(1.0 - u))  # 1 - u is in (0, 1]: never log(0)
    a = _TAU * v
    return r * math.cos(a), r * math.cos(a - _QUARTER)


def take(draws, row):
    """The next draw's number of the agent in ``row``, counted on in ``draws``."""
    draw = draws[row]
    draws[row] = draw + 1
    return draw


def random(key, ident, draws, row):
    """``self.random()``: a number in [0, 1), uniformly."""
    return units(key, ident, take(draws, row))[0]


def normal(key, ident, draws, row, mu, sigma):
    """``self.normal(mu, sigma)``: a normal number, around ``mu`` by ``sigma``."""
    if sigma < 0:
        _refuse("sigma must be 0 or more")
    return mu + sigma * gauss(key, ident, take(draws, row))[0]
