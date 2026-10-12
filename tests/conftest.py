"""Shared test setup."""

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# Test windows (hidden or visible) never take focus from the terminal or editor.
os.environ.setdefault("KILN_BACKGROUND", "1")

PINNED_FPS = 60.0
EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def load_example(filename: str):
    """Imports an example file without running it; its helpers (``_common``) sit next to it."""
    if str(EXAMPLES) not in sys.path:
        sys.path.insert(0, str(EXAMPLES))
    spec = importlib.util.spec_from_file_location("example_" + filename[:2], EXAMPLES / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pytest_collection_modifyitems(config, items):
    """Leaves out the ``sim`` tests unless the ``-m`` expression names them (``-m sim``).

    A hook rather than ``-m "not sim"`` in addopts, because a ``-m`` on the command line
    (CI's ``-m "not gpu"``) replaces the one in addopts instead of adding to it.
    """
    if "sim" in config.getoption("markexpr", ""):
        return
    sims = [item for item in items if item.get_closest_marker("sim")]
    if sims:
        config.hook.pytest_deselected(items=sims)
        items[:] = [item for item in items if not item.get_closest_marker("sim")]


@pytest.fixture
def pinned_clock(monkeypatch):
    """Runs Kiln's frame clock off the frame number, as ``docs/_render.py::pinned_clock`` does.

    Frame n starts at ``n / 60`` s and every frame lasts exactly 1/60 s, whatever
    the machine's load: ``last_frame_time``, ``frame_start``, ``get_elapsed_time``
    and ``kiln_time`` are all frame-exact, and frames are not paced. Use it for any
    test that depends on time (fades, double-clicks). Yields the frame rate.
    """
    from kiln import _state, utils

    fps = PINNED_FPS

    def start_run():
        _state.start_time = _state.frame_start = 0.0
        _state.frame_num = 0
        _state.frame_rate = fps
        _state.last_frame_time = 0.0

    def restart_frame_clock():
        _state.frame_start = _state.frame_num / fps

    def finish_frame():
        _state.frame_num += 1
        _state.frame_start = _state.frame_num / fps
        _state.last_frame_time = 1.0 / fps
        _state.frame_rate = fps

    for name in ("start_time", "frame_start", "frame_num", "frame_rate", "last_frame_time"):
        monkeypatch.setattr(_state, name, getattr(_state, name))  # restored afterwards
    monkeypatch.setattr(_state, "start_run", start_run)
    monkeypatch.setattr(_state, "restart_frame_clock", restart_frame_clock)
    monkeypatch.setattr(_state, "finish_frame", finish_frame)
    monkeypatch.setattr(utils, "time", SimpleNamespace(perf_counter=lambda: _state.frame_num / fps))
    yield fps
