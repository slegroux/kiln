"""Parameter: a named value with a range and a default, the model behind every Gui control."""

import math
from collections.abc import Callable
from typing import Any


class Parameter:
    """A named number with a range, a default and change listeners. Equivalent to ofParameter.

    ``Gui.slider`` makes one and returns it; read ``value`` wherever the sketch
    needs it. Its kind is fixed by the value it starts with: an ``int`` when the
    value and both bounds are ints, otherwise a ``float``. Setting ``value``
    converts to that kind and clamps to ``[min, max]``, so a Parameter never
    holds a value its control can't show, whoever set it (the panel, the
    sketch, or later a preset or an OSC message).

    Args:
        name: The name shown next to the control.
        value: The starting value, which is also the default.
        min: The smallest value, or None for no lower bound.
        max: The largest value, or None for no upper bound.

    Raises:
        TypeError: ``value``, ``min`` or ``max`` is not a number (bools are not numbers here).
        ValueError: ``value``, ``min`` or ``max`` is NaN or infinite, ``min`` is greater
            than ``max``, or ``value`` is outside them.
    """

    def __init__(
        self, name: str, value: float, min: float | None = None, max: float | None = None
    ) -> None:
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
        self._listeners: list[Callable[[Any], None]] = []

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
        non-number and ValueError for NaN or an infinity.
        """
        return self._value

    @value.setter
    def value(self, value: float) -> None:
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

    def __repr__(self) -> str:
        return f"Parameter({self._name!r}, {self._value!r}, min={self._min!r}, max={self._max!r})"
