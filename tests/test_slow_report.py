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


@pytest.fixture(autouse=True)
def _no_inherited_ids_file(monkeypatch):
    """The gate runs this file with its own ``KILN_SLOW_REPORT_IDS`` set: no case here may write
    to it (a made-up id in it would read as a real over-the-limit test)."""
    monkeypatch.delenv("KILN_SLOW_REPORT_IDS", raising=False)


def _finish(monkeypatch, switch, seconds):
    monkeypatch.delenv("KILN_SLOW_REPORT_IDS", raising=False)  # whatever the caller set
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


def _finish_with(monkeypatch, status, seconds, ids_file):
    monkeypatch.setenv("KILN_SLOW_REPORT", "fail")
    if ids_file is None:
        monkeypatch.delenv("KILN_SLOW_REPORT_IDS", raising=False)
    else:
        monkeypatch.setenv("KILN_SLOW_REPORT_IDS", str(ids_file))
    monkeypatch.setattr(_slow_report, "_seconds", seconds)
    session = SimpleNamespace(config=SimpleNamespace(), exitstatus=status)
    _slow_report.pytest_sessionfinish(session, session.exitstatus)
    return session.exitstatus


def test_the_guard_alone_failing_a_run_names_its_tests_in_the_ids_file(monkeypatch, tmp_path):
    ids = tmp_path / "ids"
    two = {**OVER, "tests/test_new.py::test_b[x]": 5.0, **NEAR}
    assert _finish_with(monkeypatch, pytest.ExitCode.OK, two, ids) == 1
    assert sorted(ids.read_text().splitlines()) == [
        "tests/test_new.py::test_a_new_slow_one",
        "tests/test_new.py::test_b[x]",
    ]


@pytest.mark.parametrize(
    "status",
    [pytest.ExitCode.TESTS_FAILED, pytest.ExitCode.INTERRUPTED, pytest.ExitCode.INTERNAL_ERROR],
)
def test_a_run_that_failed_for_another_reason_leaves_no_ids_file(monkeypatch, tmp_path, status):
    ids = tmp_path / "ids"
    assert _finish_with(monkeypatch, status, OVER, ids) == status  # not the guard's to claim
    assert not ids.exists()


def test_no_ids_file_without_a_name_for_it_and_none_for_a_run_with_nothing_over(
    monkeypatch, tmp_path
):
    assert _finish_with(monkeypatch, pytest.ExitCode.OK, OVER, None) == 1
    ids = tmp_path / "ids"
    assert _finish_with(monkeypatch, pytest.ExitCode.OK, NEAR, ids) == 0
    assert not ids.exists()


def test_a_case_that_fails_the_guard_leaves_the_ids_file_the_gate_gave_this_run_untouched(
    monkeypatch, tmp_path
):
    gate_ids = tmp_path / "gate-ids"
    monkeypatch.setenv("KILN_SLOW_REPORT_IDS", str(gate_ids))  # as the gate sets it, per step
    assert _finish(monkeypatch, "fail", OVER) == 1
    assert not gate_ids.exists()


def test_a_session_with_a_failed_test_is_not_the_guards_to_claim_whatever_its_status(
    monkeypatch, tmp_path
):
    ids = tmp_path / "ids"
    monkeypatch.setenv("KILN_SLOW_REPORT", "fail")
    monkeypatch.setenv("KILN_SLOW_REPORT_IDS", str(ids))
    monkeypatch.setattr(_slow_report, "_seconds", OVER)
    session = SimpleNamespace(
        config=SimpleNamespace(), exitstatus=pytest.ExitCode.OK, testsfailed=1
    )
    _slow_report.pytest_sessionfinish(session, session.exitstatus)
    assert not ids.exists()
