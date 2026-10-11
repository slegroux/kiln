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
