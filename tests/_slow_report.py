"""A creep guard: fails the run for every test not marked ``slow`` that takes over ``LIMIT``.

The default gate has to stay fast, and a slow test slips in one test at a time. With
``KILN_SLOW_REPORT=1`` (``scripts/ci_local.sh`` sets it for its test steps) the session ends
with one ``SLOW-REPORT WARN`` line for each test whose setup, call and teardown together took
more than ``LIMIT`` seconds, that is not marked ``slow``, and that ``tests/over_one_second.py``
does not allow, and a run with any such line exits 1. Mark the test ``slow``, speed it up, or
allow it there with its reason. Under xdist the report is printed, and the exit status set, by
the controller, which sees every worker's results.
"""

import fnmatch
import os

import pytest
from over_one_second import ALLOWED

# 1.5 s, not 1: a test near a second moves in and out with the load, and a gate that fails
# at random is ignored. Creep is a new test at 2 s and more.
LIMIT = 1.5
_seconds: dict[str, float] = {}
_marked_slow: set[str] = set()


def _enabled() -> bool:
    return os.environ.get("KILN_SLOW_REPORT", "").strip().lower() in ("1", "true", "yes", "on")


def pytest_runtest_logreport(report):
    if not _enabled():
        return
    _seconds[report.nodeid] = _seconds.get(report.nodeid, 0.0) + report.duration
    if "slow" in report.keywords:
        _marked_slow.add(report.nodeid)


def _allowed(nodeid: str) -> bool:
    return any(fnmatch.fnmatchcase(nodeid, pattern) for pattern in ALLOWED)


def _split(seconds: dict[str, float], marked_slow: set[str]) -> tuple[list, list]:
    """The (allowed, named) tests over ``LIMIT``, each a (seconds, node id) list, longest first."""
    over = sorted(
        (
            (taken, nodeid)
            for nodeid, taken in seconds.items()
            if taken > LIMIT and nodeid not in marked_slow
        ),
        reverse=True,
    )
    return [pair for pair in over if _allowed(pair[1])], [
        pair for pair in over if not _allowed(pair[1])
    ]


def pytest_sessionfinish(session, exitstatus):
    """Fails a run that passed, but named a test: the gate stops on a new slow test."""
    if not _enabled() or hasattr(session.config, "workerinput"):  # workers report to the controller
        return
    if _split(_seconds, _marked_slow)[1] and session.exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter):
    if not _enabled():
        return
    allowed, named = _split(_seconds, _marked_slow)
    terminalreporter.section("slow-test report")
    terminalreporter.write_line(
        f"SLOW-REPORT {len(named)} tests not marked slow took over {LIMIT:g} s and are not "
        f"allowed ({len(allowed)} allowed; see tests/over_one_second.py)"
    )
    for seconds, nodeid in named:
        terminalreporter.write_line(f"SLOW-REPORT WARN {nodeid} {seconds:.2f} s")
