"""Binding a kiln-gui Parameter to a sound control (``bind``, ``unbind``)."""

import weakref
from typing import TYPE_CHECKING, Any

from kiln.gui.parameter import Parameter

# Which Parameter kinds can drive which kind of control.
_ACCEPTS = {"choice": ("choice",), "switch": ("bool",), "number": ("float", "int")}


class Bindable:
    """Mixin: ``bind`` and ``unbind`` for a class with ``_bound_form`` and ``_bound_write``."""

    if TYPE_CHECKING:  # what the class provides (``_bound_options`` for its choice controls)

        def _bound_form(self, name: str) -> str: ...
        def _bound_options(self, name: str) -> tuple: ...
        def _bound_accepts(self, name: str, option: str) -> bool: ...
        def _bound_write(self, name: str, value: Any) -> None: ...

    def bind(self, name: str, param: Parameter) -> None:
        """Makes a control follow a ``kiln.Gui`` Parameter.

        The control takes the Parameter's value now, then follows it: every slider
        move, and every preset load, reaches the sound through the control's usual
        write, so it glides over the same few milliseconds as a write from code.
        A ``choice`` Parameter drives a control that picks an option (a ``Synth``'s
        ``osc1_wave``, mixes such as ``"saw+pulse"`` included, or ``filter_type``); a
        number Parameter (a slider or a knob) drives a numeric control, clamped to the
        control's range. Binding a control again replaces its earlier binding.

        Bind once, for example in ``setup()``, not every frame. Binding again, or
        ``unbind``, removes the earlier listener from the Parameter, so none pile up.

        The binding lasts as long as the Parameter and this object do: when this
        object goes away the Parameter is let go. ``unbind`` ends it sooner.
        Hiding a panel does not: its Parameters keep working.

        Args:
            name: A control of this object, such as ``"cutoff"``.
            param: A ``Parameter`` from ``Gui.slider``, ``Gui.choice`` and the like.

        Raises:
            ValueError: ``name`` is not a control, or a ``choice`` Parameter offers an
                option the control doesn't have (checked for every option, so a later
                move or preset load can't fail).
            TypeError: The Parameter's kind doesn't fit the control (an ``xy`` pad
                on a numeric control, a slider on a waveform choice).
        """
        form = self._bound_form(name)
        kind = getattr(param, "kind", None)
        if kind not in _ACCEPTS[form]:
            raise TypeError(
                f"{type(self).__name__}.{name} takes a {' or '.join(_ACCEPTS[form])} Parameter,"
                f" got {kind or type(param).__name__!r}"
            )
        if form == "choice":
            options = param.options or ()  # a choice always has options
            lacking = [o for o in options if not self._bound_accepts(name, o)]
            if lacking:
                raise ValueError(
                    f"{type(self).__name__}.{name} has no option {', '.join(map(repr, lacking))}"
                    f" (it has {', '.join(self._bound_options(name))})"
                )
        bindings = self.__dict__.setdefault("_bindings", {})
        self._bound_write(name, param.value)  # a bad starting value raises before anything changes
        self.unbind(name)
        token = object()
        owner = weakref.ref(self)

        def listener(value) -> None:
            target = owner()
            if (
                target is None
                or target.__dict__.get("_bindings", {}).get(name, (None,))[0] is not token
            ):
                off()  # the owner is gone or this control is bound to something else
                return
            target._bound_write(name, value)

        off = param.on_change(listener)
        bindings[name] = (token, off)

    def _bound_accepts(self, name: str, option: str) -> bool:
        """Whether choice control ``name`` takes ``option``: one of its options by default."""
        return option in self._bound_options(name)

    def unbind(self, name: str) -> None:
        """Stops a control following its Parameter; it keeps its last value (no-op if unbound)."""
        entry = self.__dict__.get("_bindings", {}).pop(name, None)
        if entry is not None:
            entry[1]()

    def _unbind_all(self) -> None:
        for name in list(self.__dict__.get("_bindings", {})):
            self.unbind(name)
