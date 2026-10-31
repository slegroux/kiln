"""The creep guard names a new slow test; in fail mode one over the limit fails the run."""

from types import SimpleNamespace

import _slow_report
import pytest
from over_one_second import ALLOWED


def test_a_test_is_named_by_how_far_over_it_is():
    allowed_id = next(iter(ALLOWED)).replace("*", "x")
    seconds = {
        "tests/test_new.py::test_a_new_slow_one": _slow_report.LIMIT + 0.5,
        "tests/test_new.py::test_a_near_one": (_slow_report.NEAR + _slow_report.LIMIT) / 2,
        "tests/test_new.py::test_a_quick_one": _slow_report.NEAR - 0.1,
        "tests/test_new.py::test_a_marked_one": 9.0,
        allowed_id: 9.0,
    }
    allowed, near, over = _slow_report._split(seconds, {"tests/test_new.py::test_a_marked_one"})
    assert [nodeid for _, nodeid in over] == ["tests/test_new.py::test_a_new_slow_one"]
    assert [nodeid for _, nodeid in near] == ["tests/test_new.py::test_a_near_one"]
    assert [nodeid for _, nodeid in allowed] == [allowed_id]


def _finish(monkeypatch, switch, seconds):
    if switch is None:
        monkeypatch.delenv("KILN_SLOW_REPORT", raising=False)
    else:
        monkeypatch.setenv("KILN_SLOW_REPORT", switch)
    monkeypatch.setattr(_slow_report, "_seconds", seconds)
    session = SimpleNamespace(config=SimpleNamespace(), exitstatus=pytest.ExitCode.OK)
    _slow_report.pytest_sessionfinish(session, session.exitstatus)
    return session.exitstatus


OVER = {"tests/test_new.py::test_a_new_slow_one": 9.0}
NEAR = {"tests/test_new.py::test_a_near_one": 1.2}


@pytest.mark.parametrize(
    "switch, seconds, status",
    [
        ("fail", OVER, 1),  # the gate's checked step: a new slow test fails it
        ("fail", NEAR, 0),  # between 1 and 1.5 s: named, never fails
        ("fail", {}, 0),
        ("1", OVER, 0),  # every other step: reports only
        (None, OVER, 0),  # off without the switch
    ],
)
def test_only_fail_mode_fails_a_passing_run_and_only_for_a_test_over_the_limit(
    monkeypatch, switch, seconds, status
):
    assert _finish(monkeypatch, switch, seconds) == status
