"""A creep guard: names every test not marked ``slow`` that takes over a second.

The default gate has to stay fast, and a slow test slips in one test at a time. With
``KILN_SLOW_REPORT=1`` (``scripts/ci_local.sh`` sets it for its test steps) the session ends
with one ``SLOW-REPORT WARN`` line for each test whose setup, call and teardown together took
more than ``NEAR`` seconds, that is not marked ``slow``, and that ``tests/over_one_second.py``
does not allow. That only reports. With ``KILN_SLOW_REPORT=fail`` (the gate sets it for the
one step whose logs the allow-list was built from) a test over ``LIMIT`` seconds is a
``SLOW-REPORT FAIL`` line instead, and the run exits 1: mark the test ``slow``, speed it up,
or allow it there with its reason. Under xdist the report is printed, and the exit status
set, by the controller, which sees every worker's results.
"""

import fnmatch
import os

import pytest
from over_one_second import ALLOWED

NEAR = 1.0  # a test over it is named
# 1.5 s, not 1, fails: a test near a second moves in and out with the load, and a gate that
# fails at random is ignored. Creep is a new test at 2 s and more.
LIMIT = 1.5
_seconds: dict[str, float] = {}
_marked_slow: set[str] = set()


def _mode() -> str:
    """ "off", "report" (KILN_SLOW_REPORT=1) or "fail" (KILN_SLOW_REPORT=fail)."""
    value = os.environ.get("KILN_SLOW_REPORT", "").strip().lower()
    if value == "fail":
        return "fail"
    return "report" if value in ("1", "true", "yes", "on") else "off"


def pytest_runtest_logreport(report):
    if _mode() == "off":
        return
    _seconds[report.nodeid] = _seconds.get(report.nodeid, 0.0) + report.duration
    if "slow" in report.keywords:
        _marked_slow.add(report.nodeid)


def _allowed(nodeid: str) -> bool:
    return any(fnmatch.fnmatchcase(nodeid, pattern) for pattern in ALLOWED)


def _split(seconds: dict[str, float], marked_slow: set[str]) -> tuple[list, list, list]:
    """The (allowed, near, over) tests, each a (seconds, node id) list, longest first.

    All three are over ``NEAR`` and not marked slow. ``over`` is not allowed and over
    ``LIMIT``; ``near`` is not allowed and between the two.
    """
    named = sorted(
        (
            (taken, nodeid)
            for nodeid, taken in seconds.items()
            if taken > NEAR and nodeid not in marked_slow
        ),
        reverse=True,
    )
    allowed = [pair for pair in named if _allowed(pair[1])]
    rest = [pair for pair in named if not _allowed(pair[1])]
    return (
        allowed,
        [pair for pair in rest if pair[0] <= LIMIT],
        [pair for pair in rest if pair[0] > LIMIT],
    )


def pytest_sessionfinish(session, exitstatus):
    """Fails a run that passed but named a test over the limit (only in "fail" mode).

    When the guard is the only thing failing the run (every test passed, nothing collected wrongly,
    no interrupt, ``session.testsfailed`` 0), the over-limit node ids are also written, one a line,
    to the file named by ``KILN_SLOW_REPORT_IDS``. The gate does not take that file on trust: it
    forgives the step only when the step's log agrees (no failed test, no error, and the ids are
    the ``SLOW-REPORT FAIL`` lines).
    """
    if _mode() != "fail" or hasattr(session.config, "workerinput"):  # workers: controller reports
        return
    over = _split(_seconds, _marked_slow)[2]
    if over and session.exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        ids_file = os.environ.get("KILN_SLOW_REPORT_IDS")
        if ids_file and not getattr(session, "testsfailed", 0):
            with open(ids_file, "w") as out:
                out.writelines(f"{nodeid}\n" for _, nodeid in over)


def pytest_terminal_summary(terminalreporter):
    mode = _mode()
    if mode == "off":
        return
    allowed, near, over = _split(_seconds, _marked_slow)
    verdict = "FAIL" if mode == "fail" else "WARN"
    terminalreporter.section("slow-test report")
    terminalreporter.write_line(
        f"SLOW-REPORT {len(near) + len(over)} tests not marked slow took over {NEAR:g} s and "
        f"are not allowed ({len(over)} over {LIMIT:g} s: {verdict}; {len(allowed)} allowed; "
        "see tests/over_one_second.py)"
    )
    for seconds, nodeid in over:
        terminalreporter.write_line(f"SLOW-REPORT {verdict} {nodeid} {seconds:.2f} s")
    for seconds, nodeid in near:
        terminalreporter.write_line(f"SLOW-REPORT WARN {nodeid} {seconds:.2f} s")
