"""A creep guard: names every test not marked ``slow`` that takes over a second.

The default gate has to stay fast, and a slow test slips in one test at a time. With
``KILN_SLOW_REPORT=1`` (``scripts/ci_local.sh`` sets it for its test steps) the session ends
with one ``SLOW-REPORT WARN`` line for each test whose setup, call and teardown together took
more than ``LIMIT`` seconds, that is not marked ``slow``, and that ``tests/over_one_second.py``
does not allow. It reports and never fails the run. Under xdist the report is printed by the
controller, which sees every worker's results.
"""

import fnmatch
import os

from over_one_second import ALLOWED

LIMIT = 1.0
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


def pytest_terminal_summary(terminalreporter):
    if not _enabled():
        return
    over = sorted(
        (
            (seconds, nodeid)
            for nodeid, seconds in _seconds.items()
            if seconds > LIMIT and nodeid not in _marked_slow
        ),
        reverse=True,
    )
    allowed = [pair for pair in over if _allowed(pair[1])]
    named = [pair for pair in over if not _allowed(pair[1])]
    terminalreporter.section("slow-test report")
    terminalreporter.write_line(
        f"SLOW-REPORT {len(named)} tests not marked slow took over {LIMIT:g} s and are not "
        f"allowed ({len(allowed)} allowed; see tests/over_one_second.py)"
    )
    for seconds, nodeid in named:
        terminalreporter.write_line(f"SLOW-REPORT WARN {nodeid} {seconds:.2f} s")
