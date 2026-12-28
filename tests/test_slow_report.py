"""The creep guard names a new slow test, and only names it."""

from types import SimpleNamespace

import _slow_report
import pytest
from over_one_second import ALLOWED

NEW = "tests/test_new.py::test_a_new_slow_one"


def test_a_test_over_the_line_is_named_unless_marked_or_allowed():
    allowed_id = next(iter(ALLOWED)).replace("*", "x")
    seconds = {
        NEW: _slow_report.NEAR + 0.5,
        "tests/test_new.py::test_a_slower_one": _slow_report.NEAR + 3.0,
        "tests/test_new.py::test_a_quick_one": _slow_report.NEAR - 0.1,
        "tests/test_new.py::test_a_marked_one": 9.0,
        allowed_id: 9.0,
    }
    allowed, named = _slow_report._split(seconds, {"tests/test_new.py::test_a_marked_one"})
    assert [nodeid for _, nodeid in named] == ["tests/test_new.py::test_a_slower_one", NEW]
    assert [nodeid for _, nodeid in allowed] == [allowed_id]


@pytest.mark.parametrize("switch, reports", [("1", True), (None, False), ("0", False)])
def test_the_report_warns_and_leaves_the_run_passing(monkeypatch, switch, reports):
    if switch is None:
        monkeypatch.delenv("KILN_SLOW_REPORT", raising=False)
    else:
        monkeypatch.setenv("KILN_SLOW_REPORT", switch)
    monkeypatch.setattr(_slow_report, "_seconds", {NEW: 9.0})
    lines = []
    out = SimpleNamespace(section=lambda title: None, write_line=lines.append)
    _slow_report.pytest_terminal_summary(out)
    assert (f"SLOW-REPORT WARN {NEW} 9.00 s" in lines) == reports
    assert not hasattr(_slow_report, "pytest_sessionfinish")  # nothing here can fail a run
