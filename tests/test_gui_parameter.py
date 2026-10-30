"""Parameter reads like the number it holds. No window needed."""

import math

import numpy as np
import pytest

from kiln.color import Color
from kiln.gui.parameter import KINDS, STR, TUPLE, Kind, Parameter, _clamp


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


def test_hash_is_unhashable_because_it_compares_by_value():
    a, b = Parameter("a", 3.0), Parameter("b", 3.0)
    assert a == b
    with pytest.raises(TypeError):
        hash(a)
    with pytest.raises(TypeError):
        _ = {a: 1}
    with pytest.raises(TypeError):
        _ = {a}
    assert len({id(a): 1, id(b): 2}) == 2


def test_colour_value_is_a_copy_so_reassigning_it_changes_and_notifies():
    p = Parameter("c", Color(10, 20, 30))
    seen = []
    p.on_change(seen.append)
    c = p.value
    c.g = 200
    assert p.value.g == 20 and p.default.g == 20
    p.value = c
    assert p.value.g == 200 and p.default.g == 20
    assert len(seen) == 1 and seen[0].g == 200
    seen[0].g = 7
    assert p.value.g == 200
    p.reset()
    assert p.value.g == 20 and len(seen) == 2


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


# --- text and numpy ----------------------------------------------------------


def test_f_strings_and_str_read_the_value():
    p = Parameter("r", 3.0, 0.0, 10.0)
    assert f"{p:.2f}" == "3.00" and f"{p}" == "3.0" and str(p) == "3.0"
    assert f"{Parameter('n', 1500, 0, 3000):,}" == "1,500"
    assert f"{Parameter('on', True)}" == "True" and str(Parameter("s", "hi")) == "hi"
    assert repr(p).startswith("Parameter('r', 3.0")  # repr stays the debugging view


def test_numpy_reads_the_value_never_an_object_array():
    p = Parameter("p", 3.0, 0.0, 10.0)
    arr = np.array([1.0, 2.0])
    for result in (p * arr, arr * p, np.linspace(0, p, 3), np.array([p, p])):
        assert result.dtype == np.float64
    np.testing.assert_allclose(p * arr, [3.0, 6.0])
    np.testing.assert_allclose(arr * p, [3.0, 6.0])
    np.testing.assert_allclose(np.linspace(0, p, 3), [0.0, 1.5, 3.0])
    assert np.sin(p) == pytest.approx(math.sin(3.0)) and isinstance(np.sin(p), np.floating)
    assert np.clip(p, 0, 1) == 1.0
    assert np.asarray(p, dtype=np.float32).dtype == np.float32
    assert np.asarray(Parameter("n", 4, 0, 9)).dtype.kind == "i"
    with pytest.raises(ValueError, match="copy"):
        np.asarray(p, copy=False)  # numpy 2: a scalar's array is always a copy


def test_bool_and_str_parameters_read_sensibly_and_refuse_arithmetic():
    on, text = Parameter("on", True), Parameter("text", "7")
    assert np.asarray(on).dtype == np.bool_ and int(on) == 1 and float(on) == 1.0
    assert on == True and text == "7" and bool(text)  # noqa: E712
    assert np.asarray(text).dtype.kind == "U"
    for op in (lambda: on + 1, lambda: 1 + on, lambda: -on, lambda: on < 2, lambda: text * 2):
        with pytest.raises(TypeError, match="not a number"):
            op()
    with pytest.raises(TypeError):
        float(text)
    with pytest.raises(TypeError):
        round(on)


# --- setting from numpy and from another Parameter ---------------------------------


def test_numpy_scalars_and_parameters_are_values():
    n = Parameter("n", np.int64(4), np.int32(0), 10)
    assert n.kind == "int" and type(n.value) is int and type(n.max) is int
    n.value = np.int64(7)
    assert n.value == 7 and type(n.value) is int
    n.value = np.float32(2.6)
    assert n.value == 3
    f = Parameter("f", 0.5, 0.0, 1.0)
    f.value = np.float32(0.25)
    assert f.value == 0.25 and type(f.value) is float
    f.value = Parameter("other", 0.75)
    assert f.value == 0.75
    n.value = Parameter("big", 99.0)
    assert n.value == 10  # converted and clamped like any value
    on = Parameter("on", np.bool_(False))
    assert on.kind == "bool" and on.value is False
    with pytest.raises(TypeError):
        n.value = np.bool_(True)  # a bool is not a number


# --- the kind table ----------------------------------------------------------------


def test_each_built_in_kind_comes_from_the_table():
    assert list(KINDS)[:4] == ["bool", "int", "float", "str"]  # kinds added later follow
    kinds = [Parameter(*args).kind for args in [("a", 1, 0, 2), ("b", 1, 0, 2.0), ("c", True)]]
    assert kinds + [Parameter("d", "x").kind] == ["int", "float", "bool", "str"]
    with pytest.raises(TypeError, match="number, bool, str or kiln.Color"):
        Parameter("e", None)
    with pytest.raises(ValueError, match="no kind"):
        Parameter("f", 1.0, kind="nope")


def test_values_go_to_and_from_json_through_their_kind():
    import json

    for param, changed in [
        (Parameter("f", 0.5, 0.0, 1.0), 0.75),
        (Parameter("i", 3, 0, 9), 8),
        (Parameter("b", False), True),
        (Parameter("s", "a"), "b"),
    ]:
        param.value = changed
        saved = json.loads(json.dumps(param._to_json()))
        param.reset()
        param._from_json(saved)
        assert param.value == changed and type(param.value) is type(changed)
    i = Parameter("i", 3, 0, 9)
    i._from_json(42)
    assert i.value == 9  # a preset entry is converted and clamped like any value


def _coerce_pair(value, lo, hi):
    x, y = value
    return tuple(_clamp(float(v), lo, hi) for v in (x, y))


def test_a_new_kind_is_one_table_entry_and_a_tuple_kind_indexes_and_iterates(monkeypatch):
    import kiln

    pair = Kind("pair", TUPLE, _coerce_pair, bound=float, to_json=list, from_json=tuple)
    monkeypatch.setitem(KINDS, "pair", pair)
    p = Parameter("p", (0.25, 0.5), 0.0, 1.0, kind="pair")
    assert p.kind == "pair" and p == (0.25, 0.5) and len(p) == 2 and p[1] == 0.5
    x, y = p
    assert (x, y) == (0.25, 0.5) and list(p) == [0.25, 0.5]
    np.testing.assert_allclose(np.asarray(p) * 2, [0.5, 1.0])
    p.value = (2.0, -1.0)
    assert p.value == (1.0, 0.0)  # clamped by the kind
    assert p._to_json() == [1.0, 0.0]
    with pytest.raises(TypeError, match="not a number"):
        p * 2
    with pytest.raises(ValueError, match="outside"):
        Parameter("q", (2.0, 0.0), 0.0, 1.0, kind="pair")
    # A kind made per Parameter (a choice's options) is passed itself.
    one_of = Kind("choice", STR, lambda v, lo, hi: v if v in ("a", "b") else "a")
    c = Parameter("c", "b", kind=one_of)
    c.value = "zzz"
    assert c.value == "a" and c.kind == "choice"
    # Only a tuple kind iterates: kiln's colour functions take anything with __iter__
    # as a colour, so a number Parameter must not have one.
    assert hasattr(p, "__iter__") and not hasattr(Parameter("g", 128.0), "__iter__")
    assert kiln.graphics._rgba(Parameter("g", 51.0), None, None, 255)[0] == pytest.approx(0.2)


def test_lists_of_parameters_are_searched_by_identity_in_kiln():
    # == compares values, so list.index finds an equal Parameter: Kiln's own code
    # uses `is` (this pins the pitfall the module docstring warns about).
    a, b = Parameter("a", 3.0), Parameter("b", 3.0)
    assert [a, b].index(b) == 0
    assert next(i for i, p in enumerate([a, b]) if p is b) == 1


def test_trunc_floor_and_ceil_read_the_value():
    import math

    p = Parameter("x", 2.5, 0.0, 5.0)
    assert (math.trunc(p), math.floor(p), math.ceil(p)) == (2, 2, 3)
    assert math.floor(Parameter("y", -2.5, -5.0, 5.0)) == -3
    with pytest.raises(TypeError):
        math.floor(Parameter("s", "text"))


def test_a_raising_listener_is_warned_about_and_the_others_still_run():
    p = Parameter("speed", 1.0, 0.0, 10.0)
    seen = []

    def broken(value):
        raise RuntimeError("sketch listener failed")

    p.on_change(broken)
    p.on_change(seen.append)
    with pytest.warns(RuntimeWarning, match="broken.*sketch listener failed") as caught:
        p.value = 5.0
    assert len(caught) == 1
    assert p.value == 5.0
    assert seen == [5.0]
