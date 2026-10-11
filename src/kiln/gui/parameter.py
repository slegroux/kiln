"""Parameter: a named value with a range and a default, the model behind every Gui control."""

import math
import numbers
import operator
from collections.abc import Callable
from typing import Any


def _number(other: Any) -> Any:
    """``other`` as a plain number (a Parameter gives its value), or NotImplemented."""
    if isinstance(other, Parameter):
        return other._value
    return other if isinstance(other, numbers.Real | str) else NotImplemented


def _binary(op: Callable[[Any, Any], Any], reflected: bool = False) -> Callable[[Any, Any], Any]:
    def method(self: "Parameter", other: Any) -> Any:
        other = _number(other)
        if other is NotImplemented:
            return NotImplemented
        return op(other, self._value) if reflected else op(self._value, other)

    return method


def _unary(op: Callable[[Any], Any]) -> Callable[["Parameter"], Any]:
    return lambda self: op(self._value)


class Parameter:
    """A named number with a range, a default and change listeners. Equivalent to ofParameter.

    ``Gui.slider`` makes one and returns it; read ``value`` wherever the sketch
    needs it. Its kind is fixed by the value it starts with: an ``int`` when the
    value and both bounds are ints, otherwise a ``float``. Setting ``value``
    converts to that kind and clamps to ``[min, max]``, so a Parameter never
    holds a value its control can't show, whoever set it (the panel, the
    sketch, or later a preset or an OSC message).

    A Parameter reads like the number it holds, so ``kiln.draw_circle(x, y, radius)``
    works without ``.value``. Arithmetic with numbers (on either side), unary
    ``-``/``+``/``abs``, ``round``, comparisons, ``float()``, ``int()`` and
    ``bool()`` all use the current value and give a plain number (or bool), never
    a Parameter. An int Parameter also works as an index, so ``range(count)`` works;
    a float one raises TypeError there. It is not a ``float`` subclass. To set it,
    assign ``.value``: ``p += 1`` only rebinds the name ``p`` to a plain number.

    A ``bool`` value makes a toggle's Parameter (``bool(p)`` is the state; no bounds),
    and a ``str`` value a label's (setting it converts anything to text; no bounds).

    ``==`` compares values (``p == 3.0``), but ``hash`` stays by identity, so a
    Parameter can still be a dict key or set member, and two equal Parameters are
    different keys.

    Args:
        name: The name shown next to the control.
        value: The starting value, which is also the default.
        min: The smallest value, or None for no lower bound.
        max: The largest value, or None for no upper bound.

    Raises:
        TypeError: ``value``, ``min`` or ``max`` is not a number (a bool or str ``value``
            is also fine, with no bounds).
        ValueError: ``value``, ``min`` or ``max`` is NaN or infinite, ``min`` is greater
            than ``max``, or ``value`` is outside them.
    """

    def __init__(
        self, name: str, value: float, min: float | None = None, max: float | None = None
    ) -> None:
        if isinstance(value, bool | str):
            if min is not None or max is not None:
                raise TypeError(f"Parameter {name!r}: a {type(value).__name__} has no min or max")
            self._kind = type(value)
            self._name, self._min, self._max = name, None, None
            self._default = self._value = value
            self._listeners: list[Callable[[Any], None]] = []
            return
        for what, number in (("value", value), ("min", min), ("max", max)):
            if (number is not None or what == "value") and (
                isinstance(number, bool) or not isinstance(number, int | float)
            ):
                raise TypeError(f"Parameter {name!r}: {what} must be a number, got {number!r}")
            if number is not None and not math.isfinite(number):
                raise ValueError(f"Parameter {name!r}: {what} must be finite, got {number!r}")
        bounds = [b for b in (min, max) if b is not None]
        self._kind = int if all(isinstance(n, int) for n in [value, *bounds]) else float
        if min is not None and max is not None and min > max:
            raise ValueError(f"Parameter {name!r}: min {min} is greater than max {max}")
        if (min is not None and value < min) or (max is not None and value > max):
            raise ValueError(f"Parameter {name!r}: value {value} is outside [{min}, {max}]")
        self._name = name
        self._min = None if min is None else self._kind(min)
        self._max = None if max is None else self._kind(max)
        self._default = self._kind(value)
        self._value = self._default
        self._listeners = []

    @property
    def name(self) -> str:
        """The name shown next to the control. Equivalent to ofParameter::getName."""
        return self._name

    @property
    def default(self) -> float:
        """The value it started with, which ``reset`` goes back to. Kiln-specific."""
        return self._default

    @property
    def min(self) -> float | None:
        """The smallest value, or None. Equivalent to ofParameter::getMin."""
        return self._min

    @property
    def max(self) -> float | None:
        """The largest value, or None. Equivalent to ofParameter::getMax."""
        return self._max

    @property
    def value(self) -> float:
        """The current value. Equivalent to ofParameter::get and ofParameter::set.

        Setting it converts to the Parameter's kind (``int`` or ``float``; an
        int Parameter rounds), clamps to ``[min, max]``, and calls every
        ``on_change`` listener if the value changed. It raises TypeError for a
        non-number and ValueError for NaN or an infinity. A bool Parameter takes
        ``bool(value)`` and a str one ``str(value)``.
        """
        return self._value

    @value.setter
    def value(self, value: float) -> None:
        if self._kind is bool or self._kind is str:
            value = self._kind(value)
            if value != self._value:
                self._value = value
                for listener in list(self._listeners):
                    listener(value)
            return
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"Parameter {self._name!r}: value must be a number, got {value!r}")
        if not math.isfinite(value):
            raise ValueError(f"Parameter {self._name!r}: value must be finite, got {value!r}")
        value = self._kind(round(value)) if self._kind is int else float(value)
        if self._min is not None and value < self._min:
            value = self._min
        if self._max is not None and value > self._max:
            value = self._max
        if value == self._value:
            return
        self._value = value
        for listener in list(self._listeners):
            listener(value)

    def on_change(self, fn: Callable[[Any], None]) -> None:
        """Calls ``fn(value)`` whenever the value changes. Equivalent to ofParameter::addListener.

        Listeners run in the order they were added, right after the change,
        whatever changed the value. Setting the value it already has calls nobody.

        Args:
            fn: Called with the new value.
        """
        self._listeners.append(fn)

    def reset(self) -> None:
        """Sets the value back to the default (as a double-click on its control does).

        Kiln-specific, no oF equivalent.
        """
        self.value = self._default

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
    __eq__ = _binary(operator.eq)
    __ne__ = _binary(operator.ne)
    __lt__ = _binary(operator.lt)
    __le__ = _binary(operator.le)
    __gt__ = _binary(operator.gt)
    __ge__ = _binary(operator.ge)
    __neg__ = _unary(operator.neg)
    __pos__ = _unary(operator.pos)
    __abs__ = _unary(abs)
    __float__ = _unary(float)
    __int__ = _unary(int)
    __bool__ = _unary(bool)
    __hash__ = object.__hash__  # by identity, whatever __eq__ says

    def __round__(self, ndigits: int | None = None) -> Any:
        return round(self._value, ndigits)

    def __index__(self) -> int:
        if self._kind is not int:
            raise TypeError(
                f"Parameter {self._name!r} is a {self._kind.__name__}, not usable as an index"
            )
        return self._value

    def __repr__(self) -> str:
        return f"Parameter({self._name!r}, {self._value!r}, min={self._min!r}, max={self._max!r})"
