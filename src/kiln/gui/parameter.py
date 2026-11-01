"""Parameter: a named value with a range and a default, the model behind every Gui control.

Kinds
-----
What a Parameter holds is its *kind*, an entry in ``KINDS``. A kind says how a
value is checked and converted (``coerce``), how its bounds are converted
(``bound``, or None for a kind with no min and max), how it goes to and from
JSON for presets (``to_json``, ``from_json``), whether the starting value alone
picks it (``infer``), and which protocol the Parameter speaks:

- ``NUMBER`` (float, int): arithmetic on both sides, comparisons, ``round``,
  ``float()``, ``int()``, and ``__index__`` for an int.
- ``BOOL`` (bool): ``bool()``, ``int()`` and ``float()``; no arithmetic.
- ``STR`` (str): ``str()`` and ``format()`` only.
- ``TUPLE`` (color, xy, range): ``len()``, indexing and iteration, so
  ``x, y = param`` and ``kiln.fill(param)`` work; no arithmetic.

Every kind also gets ``==`` and ``!=`` against its value, ``bool()``, ``str()``,
``format()`` (so ``f"{param:.2f}"`` works) and ``__array__`` (so numpy reads
the value, never an object array). An operation outside a kind's protocol raises
a TypeError that names the kind.

Adding a kind is one ``Kind`` and one ``register`` call here, never a branch in
``Parameter``. ``xy`` (below, ``_coerce_xy``) is a complete example; a
hypothetical ``"angle"`` kind would be::

    def _coerce_angle(value, lo, hi):  # degrees, wrapped into [0, 360)
        return float(_real(value)) % 360.0     # TypeError/ValueError for a bad value

    register(Kind("angle", NUMBER, _coerce_angle, to_json=float, from_json=float))

``coerce(value, min, max)`` returns the value as stored (a plain Python value,
immutable) or raises TypeError/ValueError with a message that reads after
"value " ("must be a number, got 'a'"); it clamps to the bounds when they are
not None. ``Parameter`` rejects a starting value that ``coerce`` would clamp.
A kind with ``infer=None`` is chosen by name: ``Parameter(..., kind="xy")``,
which ``Gui.xy`` passes. A kind that needs data of its own (a choice's
options) is made per Parameter, by ``choice_kind(options)``, and passed as
``kind=`` itself. Register a kind after ``str`` unless its ``infer`` must win
over the built-in ones.

Paths and presets
-----------------
``Parameter.path`` is the name with the folders around its control, joined by
``/`` (``"Flow/speed"``); a Parameter made outside a Gui has its name as its
path. Presets key by path, so two controls may share a name in different
folders. Two Parameters with the same path in one Gui raise ValueError when the
second control is made. ``_to_json``/``_from_json`` read and set a value through
its kind.

Identity
--------
``==`` compares values, so ``list.index``, ``list.remove`` and ``in`` find *an
equal* Parameter, not *this* one. Code that searches Parameters uses ``is``,
``id`` or paths, never those.
"""

import math
import numbers
import operator
import warnings
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from typing import Any, TypeGuard

import numpy as np

from kiln.color import Color

NUMBER, BOOL, STR, TUPLE = "number", "bool", "str", "tuple"


def _same(value: Any) -> Any:
    return value


def _real(value: Any) -> Any:
    """``value`` if it is a finite real number (numpy scalars too, never a bool)."""
    if isinstance(value, bool | np.bool_) or not isinstance(value, numbers.Real):
        raise TypeError(f"must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"must be finite, got {value!r}")
    return value


def _integral(value: Any) -> TypeGuard[int]:  # a Python or numpy int, not a bool
    return isinstance(value, numbers.Integral) and not isinstance(value, bool | np.bool_)


def _clamp(value: Any, lo: Any, hi: Any) -> Any:
    if lo is not None and value < lo:
        return lo
    if hi is not None and value > hi:
        return hi
    return value


def _coerce_float(value: Any, lo: Any, hi: Any) -> float:
    return _clamp(float(_real(value)), lo, hi)


def _coerce_int(value: Any, lo: Any, hi: Any) -> int:
    value = _real(value)
    return _clamp(int(value) if _integral(value) else round(float(value)), lo, hi)


def _bound_float(bound: Any) -> float:
    return float(_real(bound))


def _bound_int(bound: Any) -> int:
    return int(_real(bound))


@dataclass(frozen=True)
class Kind:
    """One kind of Parameter value: how it is checked, bounded, saved and used.

    Attributes:
        name: The kind's name, ``Parameter.kind`` (``"float"``, ``"xy"``...).
        protocol: ``NUMBER``, ``BOOL``, ``STR`` or ``TUPLE``: the operations the
            Parameter offers (see the module docstring).
        coerce: ``coerce(value, min, max)``: the value as stored, clamped to the
            bounds that are not None; raises TypeError or ValueError.
        bound: Converts ``min`` and ``max``; None for a kind without bounds.
        to_json: The value as JSON (a preset entry).
        from_json: A preset entry back to a value ``coerce`` accepts.
        infer: ``infer(value, min, max)``: true when a starting value picks this
            kind; None for a kind chosen only by name.
        options: The values a choice may take, in order; None for other kinds.
    """

    name: str
    protocol: str
    coerce: Callable[[Any, Any, Any], Any]
    bound: Callable[[Any], Any] | None = None
    to_json: Callable[[Any], Any] = _same
    from_json: Callable[[Any], Any] = _same
    infer: Callable[[Any, Any, Any], bool] | None = None
    options: tuple[str, ...] | None = None


KINDS: dict[str, Kind] = {}


def register(kind: Kind) -> Kind:
    """Adds ``kind`` to ``KINDS``; inference tries kinds in registration order."""
    KINDS[kind.name] = kind
    return kind


def _bool_from_json(data: Any) -> bool:
    """A preset's flag: a JSON bool, or 0 or 1 (``"false"`` is rejected; ``bool()`` says True)."""
    if isinstance(data, bool | np.bool_) or (isinstance(data, int) and data in (0, 1)):
        return bool(data)
    raise TypeError(f"must be true or false, got {data!r}")


register(
    Kind(
        "bool",
        BOOL,
        lambda value, lo, hi: bool(value),
        from_json=_bool_from_json,
        infer=lambda value, lo, hi: isinstance(value, bool | np.bool_),
    )
)
register(
    Kind(
        "int",
        NUMBER,
        _coerce_int,
        bound=_bound_int,
        infer=lambda value, lo, hi: (
            all(_integral(n) for n in (value, lo, hi) if n is not None) and value is not None
        ),
    )
)
register(
    Kind(
        "float",
        NUMBER,
        _coerce_float,
        bound=_bound_float,
        infer=lambda value, lo, hi: isinstance(value, numbers.Real),
    )
)


def _str_from_json(data: Any) -> str:
    """A preset's text: only a JSON string (the setter alone would ``str()`` anything)."""
    if not isinstance(data, str):
        raise TypeError(f"must be a string, got {data!r}")
    return data


register(
    Kind(
        "str",
        STR,
        lambda value, lo, hi: str(value),
        from_json=_str_from_json,
        infer=lambda value, lo, hi: isinstance(value, str),
    )
)


def _own(value: Any) -> Any:
    """``value``, or a copy of it when it is a Color (the one mutable value a Parameter holds)."""
    return Color(*value) if isinstance(value, Color) else value


def _coerce_color(value: Any, lo: Any, hi: Any) -> Color:
    """A fresh Color from a Color or (r, g, b[, a]), each channel clamped to 0-255."""
    try:
        channels = tuple(value)
    except TypeError:
        raise TypeError(f"must be a Color or (r, g, b[, a]), got {value!r}") from None
    if len(channels) not in (3, 4):
        raise ValueError(f"needs 3 or 4 channels (r, g, b[, a]), got {len(channels)}")
    r, g, b, *alpha = (min(255.0, max(0.0, float(_real(c)))) for c in channels)
    return Color(r, g, b, alpha[0] if alpha else 255.0)


register(
    Kind(
        "color",
        TUPLE,
        _coerce_color,
        to_json=list,
        infer=lambda value, lo, hi: isinstance(value, Color),
    )
)


def _pair(value: Any) -> tuple[Any, Any]:
    """``value`` as two real numbers (a, b), or TypeError/ValueError."""
    try:
        a, b = value
    except TypeError:
        raise TypeError(f"must be a pair of numbers, got {value!r}") from None
    except ValueError:
        raise ValueError(f"must be a pair of numbers, got {value!r}") from None
    return _real(a), _real(b)


def _coerce_xy(value: Any, lo: Any, hi: Any) -> tuple[float, float]:
    x, y = _pair(value)
    return (_clamp(float(x), lo, hi), _clamp(float(y), lo, hi))


def _coerce_range(value: Any, lo: Any, hi: Any) -> tuple[float, float]:
    a, b = _pair(value)
    if a > b:
        raise ValueError(f"must have its low end first, got ({a}, {b})")
    return (_clamp(float(a), lo, hi), _clamp(float(b), lo, hi))


# xy: a point in [min, max] on both axes; range: (low, high) in [min, max], low <= high.
# Both are chosen by name (Gui.xy, Gui.range), never inferred from a value.
register(Kind("xy", TUPLE, _coerce_xy, bound=_bound_float, to_json=list, from_json=tuple))
register(Kind("range", TUPLE, _coerce_range, bound=_bound_float, to_json=list, from_json=tuple))


def _checked(name: str, what: str, fn: Callable[..., Any], *args: Any) -> Any:
    """``fn(*args)``, its TypeError or ValueError reworded to name the Parameter."""
    try:
        return fn(*args)
    except (TypeError, ValueError) as error:
        raise type(error)(f"Parameter {name!r}: {what} {error}") from None


def _kind_for(name: str, value: Any, lo: Any, hi: Any, kind: "str | Kind | None") -> Kind:
    if isinstance(kind, Kind):
        return kind
    if kind is not None:
        if kind not in KINDS:
            raise ValueError(f"Parameter {name!r}: no kind {kind!r} (known: {', '.join(KINDS)})")
        return KINDS[kind]
    for candidate in KINDS.values():
        if candidate.infer is not None and candidate.infer(value, lo, hi):
            return candidate
    raise TypeError(
        f"Parameter {name!r}: value must be a number, bool, str or kiln.Color, got {value!r}"
    )


def _number(other: Any) -> Any:
    """``other`` as a plain number (a Parameter gives its value), or NotImplemented."""
    if isinstance(other, Parameter):
        return other._value
    return other if isinstance(other, numbers.Real) else NotImplemented


def _binary(op: Callable[[Any, Any], Any], reflected: bool = False) -> Callable[[Any, Any], Any]:
    def method(self: "Parameter", other: Any) -> Any:
        self._require(NUMBER)
        other = _number(other)
        if other is NotImplemented:
            return NotImplemented
        return op(other, self._value) if reflected else op(self._value, other)

    return method


def _unary(op: Callable[[Any], Any], *protocols: str) -> Callable[["Parameter"], Any]:
    def method(self: "Parameter") -> Any:
        self._require(*protocols)
        return op(self._value)

    return method


class Parameter:
    """A named value with a range, a default and change listeners.

    ``Gui.slider`` (and every other ``Gui`` control) makes one and returns it; read it
    wherever the sketch needs it. It has one of nine kinds: ``float``, ``int``, ``bool``,
    ``str``, ``color``, ``xy``, ``range``, ``choice`` and ``grid``. The starting value
    picks ``int`` (the value and both bounds are ints), ``float`` (other numbers),
    ``bool`` (a toggle's), ``str`` (a label's or text field's) and ``color`` (a
    ``Color``); ``Gui.xy``, ``Gui.range`` and ``Gui.choice`` name theirs. Setting
    ``value`` converts to that kind and clamps to ``[min, max]``, so a Parameter never
    holds a value its control can't show, whoever set it (the panel, the sketch or a preset
    ``Gui.load`` reads). numpy numbers and another Parameter are fine values.

    A number Parameter reads like the number it holds, so ``kiln.circle(x, y, radius)``
    works without ``.value``; the result of reading it is a plain number, never a
    Parameter. To set it, assign ``.value``: ``p += 1`` only rebinds the name ``p`` to a
    plain number. Every kind formats and prints as its value and compares equal to it. A
    bool Parameter reads with ``bool(p)`` or ``if p:`` and a str one with ``str(p)``;
    neither does arithmetic. It is not a ``float`` subclass.

    | Name | What it does |
    |---|---|
    | ``value`` | The current value. Set it to change it; it is clamped to ``[min, max]``. |
    | arithmetic, comparisons, ``float()``, ``int()``, ``round()``, ``abs()`` | A plain number. |
    | f-strings, ``str()`` | Show the value: ``f"r = {radius:.1f}"`` gives ``r = 80.0``. |
    | numpy | Reads the value: ``np.sin(angle)``, ``points * scale`` give plain float arrays. |
    | ``range(count)`` | Works for an int Parameter (an index). A float one raises TypeError. |
    | ``max(p, 0.2)``, ``min``, ``sorted``, ``kiln.clamp`` | Can hand back the Parameter, live. |
    | ``json.dumps(p)`` | Fails: it is not a float. Dump ``p.value`` (or keep ``float(p)``). |
    | ``default`` | The value it started with. |
    | ``min``, ``max`` | The ends of the range. |
    | ``reset()`` | Goes back to ``default``, as a double-click on the control does. |
    | ``on_change(fn)`` | Calls ``fn(value)`` on every change, whoever made it; a no-op set, no. |
    | ``on_change`` returns | A function that removes the listener: ``off = p.on_change(fn)``. |
    | ``path`` | The name with its folders, such as ``"Look/size"``. |
    | ``kind`` | The kind's name: ``"float"``, ``"int"``, ``"bool"``, ``"str"`` and so on. |

    ``==`` compares values (``p == 3.0``), so a Parameter is unhashable: it can't be a
    dict key or set member (``hash(p)`` raises TypeError). To look something up by a
    Parameter, key on ``id(p)``; to look it up by what a control holds, key on ``.value``
    (or ``str(p)``). ``list.index`` and ``in`` on a list find an equal Parameter, not
    necessarily the same one.

    Args:
        name: The name shown next to the control.
        value: The starting value, which is also the default.
        min: The smallest value, or None for no lower bound.
        max: The largest value, or None for no upper bound.
        kind: Only for kinds a value can't tell apart (``Gui`` passes it); leave it out.

    Raises:
        TypeError: ``value``, ``min`` or ``max`` is not a number (a bool or str ``value``
            is also fine, with no bounds).
        ValueError: ``value``, ``min`` or ``max`` is NaN or infinite, ``min`` is greater
            than ``max``, or ``value`` is outside them.

    See also: ``Gui``, ``Instrument.bind``, ``Effect.bind``.
    """

    def __init__(
        self,
        name: str,
        value: Any,
        min: float | numbers.Real | None = None,
        max: float | numbers.Real | None = None,
        *,
        kind: "str | Kind | None" = None,
    ) -> None:
        if isinstance(value, Parameter):
            value = value._value
        k = _kind_for(name, value, min, max, kind)
        lo: float | None = None  # the bounds as the kind keeps them (an int's are ints)
        hi: float | None = None
        if k.bound is None:
            if min is not None or max is not None:
                raise TypeError(f"Parameter {name!r}: a {k.name} has no min or max")
        else:
            lo = None if min is None else _checked(name, "min", k.bound, min)
            hi = None if max is None else _checked(name, "max", k.bound, max)
            if lo is not None and hi is not None and lo > hi:
                raise ValueError(f"Parameter {name!r}: min {lo} is greater than max {hi}")
        start = _checked(name, "value", k.coerce, value, None, None)
        if k.coerce(start, lo, hi) != start:
            raise ValueError(f"Parameter {name!r}: value {value} is outside [{lo}, {hi}]")
        self._kind = k
        self._name = self._path = name
        self._min, self._max = lo, hi
        self._default = _own(start)
        self._value = _own(start)
        self._listeners: list[Callable[[Any], None]] = []
        if k.protocol == TUPLE and type(self) is Parameter:
            self.__class__ = _SequenceParameter

    @property
    def name(self) -> str:
        """The name shown next to the control."""
        return self._name

    @property
    def path(self) -> str:
        """The name with its folders, ``"Flow/speed"``: unique in its Gui, the preset key."""
        return self._path

    @property
    def kind(self) -> str:
        """The kind's name: ``"float"``, ``"int"``, ``"bool"``, ``"str"``, ``"color"``, ``"xy"``,
        ``"range"``, ``"choice"`` or ``"grid"``."""
        return self._kind.name

    @property
    def options(self) -> tuple[str, ...] | None:
        """A choice's options, in order, as a tuple; None for every other kind."""
        return self._kind.options

    @property
    def default(self) -> Any:
        """The value it started with, which ``reset`` goes back to."""
        return _own(self._default)

    @property
    def min(self) -> float | None:
        """The smallest value, or None."""
        return self._min

    @property
    def max(self) -> float | None:
        """The largest value, or None."""
        return self._max

    @property
    def value(self) -> Any:
        """The current value.

        Setting it converts to the Parameter's kind (an int Parameter rounds;
        numpy numbers and another Parameter's value are fine), clamps to
        ``[min, max]``, and calls every ``on_change`` listener if the value
        changed. It raises TypeError for a non-number and ValueError for NaN or
        an infinity. A bool Parameter takes ``bool(value)`` and a str one ``str(value)``; a
        color takes a ``Color`` or 3 or 4 channels, and an xy or range a pair of numbers.
        A color is handed out as a copy: change a channel and assign it back to set it.
        """
        return _own(self._value)

    @value.setter
    def value(self, value: Any) -> None:
        if isinstance(value, Parameter):
            value = value._value
        value = _checked(self._name, "value", self._kind.coerce, value, self._min, self._max)
        if value == self._value:
            return
        self._value = value
        for listener in list(self._listeners):
            try:
                listener(_own(value))
            except Exception as error:
                name = getattr(listener, "__qualname__", listener)
                warnings.warn(
                    f"Parameter {self._name!r}: listener {name} raised {error!r}; "
                    "the value is set and the other listeners still ran",
                    RuntimeWarning,
                    stacklevel=2,
                )

    def on_change(self, fn: Callable[[Any], None]) -> Callable[[], None]:
        """Calls ``fn(value)`` whenever the value changes.

        Listeners run in the order they were added, right after the change,
        whatever changed the value. Setting the value it already has calls nobody. A
        listener removed during a notification (by an earlier listener) still gets that
        one notification, and none after it. A listener that raises does not undo the
        change or stop the others: the value stays set, the rest of the listeners still
        run, and one RuntimeWarning names the listener and its error.

        Args:
            fn: Called with the new value.

        Returns:
            A function that removes this listener: calling it again does nothing, and
            it is safe to call from inside a listener.
        """
        self._listeners.append(fn)
        removed = False

        def off() -> None:
            nonlocal removed
            if removed:
                return
            removed = True
            for i, listener in enumerate(self._listeners):
                if listener is fn:  # identity: never ==
                    del self._listeners[i]
                    return

        return off

    def reset(self) -> None:
        """Sets the value back to the default (as a double-click on its control does)."""
        self.value = _own(self._default)

    def _to_json(self) -> Any:
        """The value as JSON, through the kind (a preset entry)."""
        return self._kind.to_json(self._value)

    def _from_json(self, data: Any) -> None:
        """Sets the value from a preset entry, through the kind (converted and clamped)."""
        self.value = self._kind.from_json(data)

    def _require(self, *protocols: str) -> None:
        if self._kind.protocol not in protocols:
            raise TypeError(
                f"Parameter {self._name!r} holds a {self._kind.name}, which is not a number: "
                "read .value"
            )

    # --- number-like: every operation reads the current value and returns a plain number ---

    __add__ = _binary(operator.add)
    __radd__ = _binary(operator.add, True)
    __sub__ = _binary(operator.sub)
    __rsub__ = _binary(operator.sub, True)
    __mul__ = _binary(operator.mul)
    __rmul__ = _binary(operator.mul, True)
    __truediv__ = _binary(operator.truediv)
    __rtruediv__ = _binary(operator.truediv, True)
    __floordiv__ = _binary(operator.floordiv)
    __rfloordiv__ = _binary(operator.floordiv, True)
    __mod__ = _binary(operator.mod)
    __rmod__ = _binary(operator.mod, True)
    __pow__ = _binary(operator.pow)
    __rpow__ = _binary(operator.pow, True)
    __divmod__ = _binary(divmod)
    __rdivmod__ = _binary(divmod, True)
    __lt__ = _binary(operator.lt)
    __le__ = _binary(operator.le)
    __gt__ = _binary(operator.gt)
    __ge__ = _binary(operator.ge)
    __neg__ = _unary(operator.neg, NUMBER)
    __pos__ = _unary(operator.pos, NUMBER)
    __abs__ = _unary(abs, NUMBER)
    __float__ = _unary(float, NUMBER, BOOL)
    __int__ = _unary(int, NUMBER, BOOL)
    __trunc__ = _unary(math.trunc, NUMBER)
    __floor__ = _unary(math.floor, NUMBER)
    __ceil__ = _unary(math.ceil, NUMBER)
    __hash__ = None  # type: ignore[assignment]  # equal by value, so unhashable

    # --- every kind: equality, truth, text and numpy read the value ---

    def __eq__(self, other: Any) -> Any:
        return self._value == (other._value if isinstance(other, Parameter) else other)

    def __ne__(self, other: Any) -> Any:
        return self._value != (other._value if isinstance(other, Parameter) else other)

    def __bool__(self) -> bool:
        return bool(self._value)

    def __str__(self) -> str:
        return str(self._value)

    def __format__(self, spec: str) -> str:
        return format(self._value, spec)

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        if copy is False:
            raise ValueError(f"Parameter {self._name!r}: an array of its value is always a copy")
        return np.asarray(self._value, dtype=dtype)

    def __round__(self, ndigits: int | None = None) -> Any:
        self._require(NUMBER)
        return round(self._value, ndigits)

    def __index__(self) -> int:
        if self._kind.name != "int":
            raise TypeError(
                f"Parameter {self._name!r} is a {self._kind.name}, not usable as an index"
            )
        return self._value

    def __repr__(self) -> str:
        return f"Parameter({self._name!r}, {self._value!r}, min={self._min!r}, max={self._max!r})"


class _SequenceParameter(Parameter):
    """A Parameter of a ``TUPLE`` kind: it has a length, indexes and iterates like its value.

    These live on a subclass, not on Parameter, because Kiln's colour functions
    treat anything with ``__iter__`` as a colour: a float Parameter must not have one.
    """

    def __len__(self) -> int:
        return len(self._value)

    def __getitem__(self, index: Any) -> Any:
        return self._value[index]

    def __iter__(self):
        return iter(self._value)


def choice_kind(options: tuple[str, ...]) -> Kind:
    """The kind of a ``Gui.choice`` Parameter: its value is one of ``options``.

    Made per Parameter, since each choice has its own options; no bounds, and
    the ``STR`` protocol (``str()``, ``format()``, ``==`` against an option).
    """

    def coerce(value: Any, lo: Any, hi: Any) -> str:
        if value not in options:
            listed = ", ".join(repr(option) for option in options)
            raise ValueError(f"must be one of {listed}, got {value!r}")
        return options[options.index(value)]

    return Kind("choice", STR, coerce, options=tuple(options))


_GLYPHS = ".xX"  # a cell's value 0, 1, 2 in the sequencer's string form


def _grid_kind(rows: int, steps: int) -> Kind:
    """The kind of a ``Gui.steps`` Parameter: ``rows`` rows of ``steps`` cells, each 0, 1 or 2."""

    def coerce(value: Any, lo: Any, hi: Any) -> tuple[tuple[int, ...], ...]:
        try:
            grid = tuple(tuple(row) for row in value)
        except TypeError:
            raise TypeError(f"must be {rows} rows of {steps} cells, got {value!r}") from None
        if len(grid) != rows or any(len(row) != steps for row in grid):
            raise ValueError(f"must be {rows} rows of {steps} cells")
        for row in grid:
            for cell in row:
                if not (_integral(cell) or isinstance(cell, bool | np.bool_)) or cell not in (
                    0,
                    1,
                    2,
                ):
                    raise ValueError(f"cells are 0, 1 or 2, got {cell!r}")
        return tuple(tuple(int(cell) for cell in row) for row in grid)

    return Kind("grid", TUPLE, coerce, to_json=lambda v: [list(row) for row in v])


class GridParameter(_SequenceParameter):
    """The Parameter of a ``Gui.steps`` grid: a tuple of rows of 0, 1 or 2 cells.

    Rows index and iterate like tuples. It adds the track names, the ``playhead`` the
    sketch sets, and the sequencer's string form for a row: ``x`` a hit, ``X`` an
    accent, ``.`` a rest.
    """

    def __init__(self, name: str, tracks: tuple[str, ...], steps: int, value: Any = None) -> None:
        self._tracks = tracks
        self._steps = steps
        self._playhead: int | None = None
        if value is None:
            value = ((0,) * steps,) * len(tracks)
        super().__init__(name, value, kind=_grid_kind(len(tracks), steps))

    @property
    def tracks(self) -> tuple[str, ...]:
        """The row names, top to bottom."""
        return self._tracks

    @property
    def steps(self) -> int:
        """The number of steps in a row."""
        return self._steps

    @property
    def playhead(self) -> int | None:
        """The step highlighted by a moving column, or None for none (set it each frame).

        Raises:
            TypeError: Set to something that is neither an int nor None.
        """
        return self._playhead

    @playhead.setter
    def playhead(self, step: int | None) -> None:
        if step is not None and not _integral(step):
            raise TypeError(f"Parameter {self._name!r}: playhead must be an int or None")
        self._playhead = None if step is None else int(step)

    def _row(self, track: "str | int") -> int:
        """The row of ``track``, which ``GridPatterns._check`` has already validated."""
        return self._tracks.index(track) if isinstance(track, str) else int(track)

    @property
    def patterns(self) -> "GridPatterns":
        """The rows as strings, keyed by track name or index: ``grid.patterns["kick"]``.

        A row reads as one character a step: ``x`` hit, ``X`` accent, ``.`` rest
        (``"x...X..x..x.X..."``). Setting one, ``grid.patterns["kick"] = "x... x... |
        X..x ...."``, ignores spaces and ``|``, so it reads like a bar.

        ``patterns`` is a mutable mapping (see ``GridPatterns``): ``"kick" in
        grid.patterns``, ``dict(grid.patterns)``, ``grid.patterns.update(...)``.

        Raises:
            KeyError: No such track.
            ValueError: A character that is not ``x``, ``X`` or ``.``, or the wrong
                number of steps.
        """
        return GridPatterns(self)

    def _pattern(self, track: "str | int") -> str:
        return "".join(_GLYPHS[cell] for cell in self._value[self._row(track)])

    def _set_pattern(self, track: "str | int", pattern: str) -> None:
        row = self._row(track)
        text = "".join(c for c in pattern if c not in " |")
        if len(text) != self._steps or any(c not in _GLYPHS for c in text):
            raise ValueError(
                f"Parameter {self._name!r}: a pattern is {self._steps} of x, X, ., got {pattern!r}"
            )
        cells = tuple(_GLYPHS.index(c) for c in text)
        self.value = (*self._value[:row], cells, *self._value[row + 1 :])


class GridPatterns(MutableMapping):
    """``GridParameter.patterns``: a grid's rows as strings, keyed by track name or index.

    A mutable mapping over the grid's fixed tracks: ``in``, ``get``, ``keys``,
    ``items``, ``update`` and ``dict()`` work, with the track names as keys
    (an index in range is accepted too). An unknown track raises ``KeyError``.
    Deleting raises ``TypeError``: the tracks are fixed by the grid, so a row
    cannot go; set it to rests (``"." * steps``) to clear it.
    """

    __slots__ = ("_grid",)

    def __init__(self, grid: GridParameter) -> None:
        self._grid = grid

    def __contains__(self, track: object) -> bool:
        if isinstance(track, str):
            return track in self._grid.tracks
        return _integral(track) and 0 <= track < len(self._grid.tracks)

    def _check(self, track: "str | int") -> None:
        if track not in self:
            raise KeyError(f"Parameter {self._grid._name!r}: no track {track!r}")

    def __getitem__(self, track: "str | int") -> str:
        self._check(track)
        return self._grid._pattern(track)

    def __setitem__(self, track: "str | int", pattern: str) -> None:
        self._check(track)
        self._grid._set_pattern(track, pattern)

    def __delitem__(self, track: "str | int") -> None:
        raise TypeError(
            f"Parameter {self._grid._name!r}: a grid's tracks are fixed; set "
            "patterns[track] to rests ('.' * steps) to clear one"
        )

    def __iter__(self):
        return iter(self._grid.tracks)

    def __len__(self) -> int:
        return len(self._grid.tracks)

    def __repr__(self) -> str:
        return f"<GridParameter.patterns {dict(self)}>"
