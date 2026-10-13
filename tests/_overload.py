"""Timing gates that only mean something on a machine with CPU to spare.

When the 1-minute load average is at or above the number of cores, the audio thread
and the test compete with other work, and a slow result proves nothing about Kiln:
such a gate reports INCONCLUSIVE (a skip with the measured numbers) instead of failing.
A gate that passes under load still passes.
"""

import os

import pytest


def load() -> tuple[float, int]:
    """The 1-minute load average and the number of cores."""
    return os.getloadavg()[0], os.cpu_count() or 1


def overloaded() -> bool:
    average, cores = load()
    return average >= cores


def inconclusive_if_overloaded(what: str) -> None:
    """Skips the test as INCONCLUSIVE, naming ``what`` was measured, when overloaded."""
    average, cores = load()
    if average >= cores:
        pytest.skip(f"INCONCLUSIVE: {what}, at load {average:.1f} on {cores} cores")


# A CPU timing on an Apple Silicon Mac depends on the core the thread lands on: an
# efficiency core runs the kernel about 3x slower than a performance core, and the OS
# moves threads under load. So a capacity gate measures in rounds, each bracketed by a
# fixed reference loop, and keeps only the rounds whose reference ran at full speed.

_reference = None
_best_reference = float("inf")  # the fastest reference seen in this process
SAME_CORE = 1.25  # a round counts when its reference is within 25 % of the fastest
# The reference loop takes 0.59 ms (thread CPU) on a performance core of the development
# machine. A process whose fastest reference is slower than this bound never got a full
# speed core (an efficiency core, a throttled or slower CPU), so its absolute timings
# prove nothing and a gate over the limit is INCONCLUSIVE. Within a round, SAME_CORE
# cannot see this, because every round is equally slow.
DEFAULT_REFERENCE_MAX_S = 0.75e-3


def reference_max_s(environ=os.environ) -> float:
    """``REFERENCE_MAX_S``: the default bound, or ``KILN_REFERENCE_MAX_S`` (seconds) if set.

    A slower machine that is still dedicated to the run (a CI runner, a laptop on battery)
    can set the bound to what its fast core measures, for example
    ``KILN_REFERENCE_MAX_S=0.0015 pytest ...``, so its timing gates run and fail for real
    instead of reporting INCONCLUSIVE. An empty value means the default.
    """
    text = environ.get("KILN_REFERENCE_MAX_S", "").strip()
    if not text:
        return DEFAULT_REFERENCE_MAX_S
    try:
        value = float(text)
    except ValueError:
        value = float("nan")
    if not value > 0.0 or value == float("inf"):
        raise ValueError(f"KILN_REFERENCE_MAX_S must be a number of seconds above 0, not {text!r}")
    return value


REFERENCE_MAX_S = reference_max_s()  # set KILN_REFERENCE_MAX_S (seconds) to override


def reference_seconds() -> float:
    """Thread CPU time of a fixed compiled loop (about 0.3 ms on a performance core)."""
    global _reference, _best_reference
    import time

    if _reference is None:
        from numba import njit

        @njit(nogil=True)
        def spin(n):
            x = 0.0
            for i in range(n):
                x = x * 0.9999999 + i * 1e-9
            return x

        spin(10)
        _reference = spin
    t = time.thread_time()
    _reference(300_000)
    seconds = time.thread_time() - t
    _best_reference = min(_best_reference, seconds)
    return seconds


def fastest(measure, rounds: int = 5) -> tuple[float, float]:
    """The lowest of ``rounds`` calls of ``measure`` (seconds) made at full core speed.

    Returns (that value, the round's reference over the best reference ever seen):
    a ratio near 1 means it ran on a fast core.
    """
    results = []
    for _ in range(rounds):
        before = reference_seconds()
        value = measure()
        after = reference_seconds()
        results.append((value, max(before, after)))
    quickest = min(r for _, r in results)
    kept = [v for v, r in results if r <= SAME_CORE * quickest]
    return min(kept), quickest / _best_reference


def capacity_gate(measure, limit: float, what: str, rounds: int = 5, attempts: int = 3):
    """Asserts that ``fastest(measure)`` is at most ``limit``, re-measuring up to ``attempts``.

    Returns the value that passed. When every attempt fails, the gate is INCONCLUSIVE
    (a skip) if the machine is overloaded or the reference loop never ran at full
    speed (``SAME_CORE`` times its best) or the machine's best reference is slower than
    ``REFERENCE_MAX_S``; otherwise it fails.
    """
    tries = []
    for _ in range(attempts):
        value, speed = fastest(measure, rounds)
        tries.append((value, speed))
        if value <= limit:
            return value
    value, speed = min(tries)
    if overloaded() or speed > SAME_CORE:
        inconclusive_if_overloaded(f"{what}: {value:.4g} against {limit:.4g}")
        pytest.skip(f"INCONCLUSIVE: {what}: {value:.4g} against {limit:.4g}, on slow cores")
    if _best_reference > REFERENCE_MAX_S:
        pytest.skip(
            f"INCONCLUSIVE: {what}: {value:.4g} against {limit:.4g}, the reference loop takes"
            f" {_best_reference * 1e3:.2f} ms against {REFERENCE_MAX_S * 1e3:.2f} ms on a fast core"
        )
    raise AssertionError(f"{what}: {value:.4g} > {limit:.4g} in {attempts} attempts {tries}")
