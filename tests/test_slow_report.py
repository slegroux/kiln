"""The creep guard names a new slow test and fails the run; allowed and slow-marked ones pass."""

from types import SimpleNamespace

import _slow_report
import pytest
from over_one_second import ALLOWED


def test_only_a_new_test_over_the_limit_is_named():
    allowed_id = next(iter(ALLOWED)).replace("*", "x")
    seconds = {
        "tests/test_new.py::test_a_new_slow_one": _slow_report.LIMIT + 0.5,
        "tests/test_new.py::test_a_quick_one": _slow_report.LIMIT - 0.1,
        "tests/test_new.py::test_a_marked_one": 9.0,
        allowed_id: 9.0,
    }
    allowed, named = _slow_report._split(seconds, {"tests/test_new.py::test_a_marked_one"})
    assert [nodeid for _, nodeid in named] == ["tests/test_new.py::test_a_new_slow_one"]
    assert [nodeid for _, nodeid in allowed] == [allowed_id]


@pytest.mark.parametrize("named, status", [(True, 1), (False, 0)])
def test_a_named_test_fails_a_passing_run(monkeypatch, named, status):
    monkeypatch.setenv("KILN_SLOW_REPORT", "1")
    slow = {"tests/test_new.py::test_a_new_slow_one": 9.0} if named else {}
    monkeypatch.setattr(_slow_report, "_seconds", slow)
    session = SimpleNamespace(config=SimpleNamespace(), exitstatus=pytest.ExitCode.OK)
    _slow_report.pytest_sessionfinish(session, session.exitstatus)
    assert session.exitstatus == status


def test_the_guard_is_off_without_the_switch(monkeypatch):
    monkeypatch.delenv("KILN_SLOW_REPORT", raising=False)
    monkeypatch.setattr(_slow_report, "_seconds", {"tests/test_new.py::test_slow": 9.0})
    session = SimpleNamespace(config=SimpleNamespace(), exitstatus=pytest.ExitCode.OK)
    _slow_report.pytest_sessionfinish(session, session.exitstatus)
    assert session.exitstatus == pytest.ExitCode.OK
