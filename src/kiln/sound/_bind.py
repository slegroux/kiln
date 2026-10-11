"""Binding a kiln-gui Parameter to a sound control (``bind``, ``unbind``)."""

import weakref

# Which Parameter kinds can drive which kind of control.
_ACCEPTS = {"choice": ("choice",), "switch": ("bool",), "number": ("float", "int")}


def _options(param) -> tuple:
    """The options of a ``choice`` Parameter (kept in its kind's closure), or ()."""
    for cell in getattr(param._kind.coerce, "__closure__", None) or ():
        if isinstance(cell.cell_contents, tuple):
            return cell.cell_contents
    return ()


def _nothing() -> None:
    pass


class Bindable:
    """Mixin: ``bind`` and ``unbind`` for a class with ``_bound_form`` and ``_bound_write``."""

    def bind(self, name: str, param) -> None:
        """Makes a control follow a ``kiln.Gui`` Parameter.

        The control takes the Parameter's value now, then follows it: every slider
        move, and every preset load, reaches the sound through the control's usual
        write, so it glides over the same few milliseconds as a write from code.
        A ``choice`` Parameter drives a control that picks an option (a ``Synth``'s
        ``osc1_wave`` or ``filter_type``); a number Parameter (a slider or a knob)
        drives a numeric control, clamped to the control's range. Binding a control
        again replaces its earlier binding.

        Bind once, for example in ``setup()``, not every frame: until the Parameter can
        drop a listener, each ``bind`` call leaves an inert one on it.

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
            lacking = [o for o in _options(param) if o not in self._bound_options(name)]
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

        # Drop the "or _nothing" guard once on_change returns its unsubscribe function
        # on every branch (kiln-gui-sound); until then it returns None.
        off = param.on_change(listener) or _nothing
        bindings[name] = (token, off)

    def unbind(self, name: str) -> None:
        """Stops a control following its Parameter; it keeps its last value (no-op if unbound)."""
        entry = self.__dict__.get("_bindings", {}).pop(name, None)
        if entry is not None:
            entry[1]()

    def _unbind_all(self) -> None:
        for name in list(self.__dict__.get("_bindings", {})):
            self.unbind(name)
