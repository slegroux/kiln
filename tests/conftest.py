"""Shared test setup."""

import os

import pytest

# Test windows (hidden or visible) never take focus from the terminal or editor.
os.environ.setdefault("KILN_BACKGROUND", "1")

PINNED_FPS = 60.0


@pytest.fixture
def pinned_clock():
    """Runs Kiln's frame clock off the frame number, through ``kiln.testing.pinned_clock``.

    Frame n starts at ``n / 60`` s and every frame lasts exactly 1/60 s, whatever
    the machine's load: ``last_frame_time``, ``frame_start``, ``get_elapsed_time``
    and ``kiln_time`` are all frame-exact, and frames are not paced. Use it for any
    test that depends on time (fades, double-clicks). Yields the frame rate.
    """
    from kiln.testing import pinned_clock as pin

    with pin(PINNED_FPS):
        yield PINNED_FPS
