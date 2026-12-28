"""A creep guard: names every test not marked ``slow`` that takes over a second.

The default gate has to stay fast, and a slow test slips in one test at a time. With
``KILN_SLOW_REPORT=1`` (``scripts/ci_local.sh`` sets it for its test steps) the session ends
with one ``SLOW-REPORT WARN`` line for each test whose setup, call and teardown together took
more than ``NEAR`` seconds, that is not marked ``slow``, and that ``tests/over_one_second.py``
does not allow, longest first. It never fails a run: how long a test takes depends on what else
the machine is doing. Speed a named test up, mark it ``slow``, or allow it there with its
reason. Under xdist the report is printed by the controller, which sees every worker's results.
"""

import fnmatch
import os

from over_one_second import ALLOWED

NEAR = 1.0  # a test over it is named
_seconds: dict[str, float] = {}
_marked_slow: set[str] = set()


def _on() -> bool:
    value = os.environ.get("KILN_SLOW_REPORT", "").strip().lower()
    return value in ("1", "true", "yes", "on")


def pytest_runtest_logreport(report):
    if not _on():
        return
    _seconds[report.nodeid] = _seconds.get(report.nodeid, 0.0) + report.duration
    if "slow" in report.keywords:
        _marked_slow.add(report.nodeid)


def _allowed(nodeid: str) -> bool:
    return any(fnmatch.fnmatchcase(nodeid, pattern) for pattern in ALLOWED)


def _split(seconds: dict[str, float], marked_slow: set[str]) -> tuple[list, list]:
    """The (allowed, named) tests, each a (seconds, node id) list, longest first: all are over
    ``NEAR`` and not marked slow."""
    over = sorted(
        (
            (taken, nodeid)
            for nodeid, taken in seconds.items()
            if taken > NEAR and nodeid not in marked_slow
        ),
        reverse=True,
    )
    return (
        [pair for pair in over if _allowed(pair[1])],
        [pair for pair in over if not _allowed(pair[1])],
    )


def pytest_terminal_summary(terminalreporter):
    if not _on():
        return
    allowed, named = _split(_seconds, _marked_slow)
    terminalreporter.section("slow-test report")
    terminalreporter.write_line(
        f"SLOW-REPORT {len(named)} tests not marked slow took over {NEAR:g} s and are not allowed "
        f"({len(allowed)} allowed; see tests/over_one_second.py)"
    )
    for seconds, nodeid in named:
        terminalreporter.write_line(f"SLOW-REPORT WARN {nodeid} {seconds:.2f} s")
