"""Parameter.options: a choice's option list, read-only; None for every other kind."""

import pytest

from kiln.gui.parameter import Parameter, choice_kind


def test_a_choice_lists_its_options_in_order():
    p = Parameter("shape", "dashes", kind=choice_kind(("dots", "dashes", "rings")))
    assert p.options == ("dots", "dashes", "rings")
    assert isinstance(p.options, tuple)


def test_other_kinds_have_no_options():
    assert Parameter("speed", 1.0, 0.0, 2.0).options is None
    assert Parameter("on", True).options is None
    assert Parameter("caption", "kiln").options is None


def test_options_are_read_only():
    p = Parameter("shape", "dots", kind=choice_kind(("dots", "rings")))
    with pytest.raises(AttributeError):
        p.options = ("a", "b")
