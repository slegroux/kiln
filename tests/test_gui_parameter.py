"""Parameter reads like the number it holds (kiln-gui item 3). No window needed."""

import math

import pytest

from kiln.gui.parameter import Parameter


def test_arithmetic_on_both_sides_gives_plain_numbers():
    p = Parameter("p", 6.0, 0.0, 10.0)
    for result, expected in [
        (p + 1, 7.0),
        (1 + p, 7.0),
        (p - 1, 5.0),
        (10 - p, 4.0),
        (p * 2, 12.0),
        (2 * p, 12.0),
        (p / 4, 1.5),
        (12 / p, 2.0),
        (p // 4, 1.0),
        (13 // p, 2.0),
        (p % 4, 2.0),
        (14 % p, 2.0),
        (p**2, 36.0),
        (2**p, 64.0),
        (-p, -6.0),
        (+p, 6.0),
        (abs(Parameter("n", -3.5)), 3.5),
        (p + Parameter("q", 1.5), 7.5),
        (divmod(p, 4), (1.0, 2.0)),
    ]:
        assert result == expected
        assert not isinstance(result, Parameter)


def test_arithmetic_with_something_else_is_a_type_error():
    p = Parameter("p", 1.0)
    with pytest.raises(TypeError):
        p + "a"
    with pytest.raises(TypeError):
        [] * p + None


def test_comparisons_compare_values():
    p = Parameter("p", 3.0, 0.0, 10.0)
    assert p == 3.0 and p == 3 and 3 == p
    assert p != 4 and not p != 3
    assert p < 4 and p <= 3 and p > 2 and p >= 3
    assert 2 < p and 4 > p
    assert p == Parameter("other", 3.0)
    assert (p == "3") is False


def test_hash_is_by_identity():
    a, b = Parameter("a", 3.0), Parameter("b", 3.0)
    assert a == b and hash(a) != hash(b)
    assert len({a: 1, b: 2}) == 2
    assert {a: 1}[a] == 1
    assert len({a, b}) == 2


def test_conversions():
    f = Parameter("f", 2.6, 0.0, 5.0)
    assert float(f) == 2.6 and int(f) == 2 and round(f) == 3 and round(f, 1) == 2.6
    assert isinstance(round(f), int)
    assert math.sqrt(Parameter("s", 9.0)) == 3.0
    assert bool(Parameter("z", 0.0, 0.0, 1.0)) is False
    assert bool(f) is True
    i = Parameter("i", 4, 0, 9)
    assert float(i) == 4.0 and int(i) == 4 and round(i) == 4


def test_an_int_parameter_is_an_index_and_a_float_one_is_not():
    count = Parameter("count", 3, 1, 12)
    assert list(range(count)) == [0, 1, 2]
    assert [10, 20, 30, 40][count] == 40
    with pytest.raises(TypeError):
        range(Parameter("size", 3.0, 1.0, 12.0))


def test_value_stays_the_way_to_set_it_and_augmented_assignment_rebinds():
    p = Parameter("p", 2, 0, 5)
    q = p
    q += 1
    assert q == 3 and not isinstance(q, Parameter)
    assert p.value == 2  # untouched
    p.value += 1
    assert p.value == 3
    p.value = 99
    assert p.value == 5  # clamped, as ever
