"""The timing-gate helpers in ``_overload``: the reference bound and its environment override."""

import pytest
from _overload import DEFAULT_REFERENCE_MAX_S, reference_max_s


def test_reference_bound_is_the_default_when_the_variable_is_unset():
    assert reference_max_s({}) == DEFAULT_REFERENCE_MAX_S


def test_reference_bound_is_the_default_when_the_variable_is_empty():
    assert reference_max_s({"KILN_REFERENCE_MAX_S": "  "}) == DEFAULT_REFERENCE_MAX_S


def test_reference_bound_reads_seconds_from_the_variable():
    assert reference_max_s({"KILN_REFERENCE_MAX_S": "0.0015"}) == pytest.approx(1.5e-3)


@pytest.mark.parametrize("text", ["fast", "0", "-1", "nan", "inf"])
def test_reference_bound_rejects_a_value_that_is_not_a_positive_number(text):
    with pytest.raises(ValueError, match="KILN_REFERENCE_MAX_S"):
        reference_max_s({"KILN_REFERENCE_MAX_S": text})
