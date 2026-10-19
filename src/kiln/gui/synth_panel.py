"""kiln.SynthPanel: a whole ``kiln.Synth`` on screen, built from a layout in ``synth_layouts``."""

from typing import Any

from kiln.gui import synth_layouts
from kiln.gui.panel import Gui
from kiln.gui.parameter import Parameter
from kiln.sound import _shared, effects, instrument, note_to_freq, presets
from kiln.sound.instrument import Synth

_GAP = 12  # points between two columns


class SynthPanel:
    """Every control of a ``kiln.Synth`` as knobs, choices and toggles, on ``kiln.Gui`` panels.

    Make it in ``setup``. Each knob is bound to its Synth control (``Synth.bind``), so a
    turn changes the sound and the knob always shows what is heard::

        def setup(self):
            self.synth = kiln.Synth(preset="mono_bass")
            self.panel = kiln.SynthPanel(self.synth)

    The panel starts from the Synth's current settings. A presets folder has a button per
    ``kiln.sound.PRESETS`` entry: it sets the knobs to that preset, and the Synth follows,
    with the preset's polyphony and chorus. A keyboard plays the Synth (click it, then
    play the computer keys), and a scope and a spectrum show the master output.

    ``panel["cutoff"]`` is the Parameter of a control, by its Synth name.

    Args:
        synth: The Synth to edit.
        model: The layout, a name in ``kiln.gui.synth_layouts.LAYOUTS`` ("all": every
            control).
        x: The first panel's left edge, in window points; the others follow to its right.
        y: The panels' top edge, in window points.
        midi: A MIDI controller to map onto the knobs (``map``); None for none.

    Raises:
        ValueError: An unknown model.
        RuntimeError: No App is running (as for ``kiln.Gui``).
    """

    def __init__(
        self, synth: Synth, model: str = "all", x: float = 16, y: float = 16, midi=None
    ) -> None:
        self.synth = synth
        self.x = float(x)
        self.y = float(y)
        self._guis: list[Gui] = []
        self._params: dict[str, Parameter] = {}
        self._chorus: Any = None  # the chorus the last preset put in the Synth's effects
        self.model = model
        if midi is not None:
            self.map(midi)

    @property
    def model(self) -> str:
        """The layout shown, a name in ``synth_layouts.LAYOUTS``. Setting it rebuilds the panel.

        The Synth keeps its settings, so the controls two layouts share keep their values.

        Raises:
            ValueError: An unknown model.
        """
        return self._model

    @model.setter
    def model(self, value: str) -> None:
        if value not in synth_layouts.LAYOUTS:
            known = ", ".join(map(repr, synth_layouts.LAYOUTS))
            raise ValueError(f"SynthPanel model is one of {known}; got {value!r}")
        self.remove()
        self._model = value
        self._build(synth_layouts.LAYOUTS[value])

    @property
    def panels(self) -> tuple[Gui, ...]:
        """The ``kiln.Gui`` panels, left to right."""
        return tuple(self._guis)

    def __getitem__(self, name: str) -> Parameter:
        """The Parameter of Synth control ``name`` (``panel["cutoff"].value = 800``).

        Raises:
            KeyError: The layout has no control ``name``.
        """
        return self._params[name]

    def map(self, midi_input, cc_map: dict | None = None) -> None:
        """Maps a MIDI controller's knobs and sliders onto the panel's knobs (not yet).

        The knobs will move with the controller and drive the Synth, so the screen,
        the controller and the sound agree. With ``cc_map`` None, a known controller
        uses its built-in map.

        Raises:
            NotImplementedError: Always, for now.
        """
        raise NotImplementedError("SynthPanel.map is not implemented yet")

    def remove(self) -> None:
        """Takes the panels off the window and lets the Synth go its own way (keeps its values).

        Removing it again does nothing.
        """
        for name in self._params:
            self.synth.unbind(name)
        for gui in self._guis:
            gui.remove()
        self._guis = []
        self._params = {}

    # -- building -----------------------------------------------------------------------

    def _build(self, layout: dict) -> None:
        x = self.x
        for title, width in layout["columns"]:
            self._guis.append(Gui(title, x=x, y=self.y, width=width))
            x += width + _GAP
        with self._guis[0].folder("Presets", collapsed=True):
            for name, description in presets.PRESETS.items():
                self._guis[0].button(name, lambda n=name: self._load_preset(n), tip=description)
        for section in layout["sections"]:
            gui = self._guis[section["column"]]
            with gui.folder(section["folder"]):
                for row in section["rows"]:
                    self._row(gui, row)
        for name, param in self._params.items():
            self.synth.bind(name, param)
        self._guis[layout["scope"]].scope("scope", lambda: effects.master.waveform(512))
        self._guis[layout["spectrum"]].spectrum("spectrum", lambda: effects.master.spectrum(64))
        self._guis[layout["keyboard"]].keyboard(
            "keys", "C2", 3, on_note=self._note_on, on_release=self._note_off
        )

    def _row(self, gui: Gui, row: list[dict]) -> None:
        knobs = [c for c in row if c["kind"] == "knob"]
        if knobs:
            specs = [(c["label"], self._start(c), *c["range"]) for c in knobs]
            for control, param in zip(knobs, gui.knobs(*specs), strict=True):
                self._params[control["name"]] = param
        for control in row:
            name, label = control["name"], control["label"]
            if control["kind"] == "toggle":
                self._params[name] = gui.toggle(label, bool(getattr(self.synth, name)))
            elif control["kind"] == "choice":
                options = self._options(control)
                value = getattr(self.synth, name)
                if value not in options:  # a mix the layout doesn't list
                    options = (*options, value)
                self._params[name] = gui.choice(label, options, value)

    def _options(self, control: dict) -> tuple[str, ...]:
        own = self.synth._control(control["name"])
        assert isinstance(own, instrument._Choice)  # a choice row edits a choice control
        extra = tuple(o for o in control.get("options", ()) if o not in own.choices)
        return (*own.choices, *extra)

    def _start(self, control: dict) -> float:
        """A knob's value now: the Synth's, inside the knob's range."""
        return self._clamped(control, getattr(self.synth, control["name"]))

    @staticmethod
    def _clamped(control: dict, value) -> float:
        low, high = control["range"]
        value = 0.0 if value is None else value  # highpass off
        if isinstance(low, int) and isinstance(high, int):
            value = int(value)
        return min(max(value, low), high)

    # -- behaviour ----------------------------------------------------------------------

    def _load_preset(self, name: str) -> None:
        """Sets every control to preset ``name``, or to its default where the preset has none.

        The knobs move and the Synth follows them; the preset's polyphony and chorus go
        straight to the Synth.
        """
        settings = presets.settings(name)
        self.synth.polyphony = settings.pop("polyphony", _shared.DEFAULT_POLYPHONY)
        chorus = settings.pop("chorus", None)
        fx = [e for e in self.synth.fx if e is not self._chorus]
        self._chorus = effects.Chorus(**chorus) if chorus is not None else None
        self.synth.fx = [self._chorus, *fx] if self._chorus is not None else fx
        for control in synth_layouts.controls(self._model):
            name = control["name"]
            value = settings.pop(name, _default(self.synth, name))
            if control["kind"] == "knob":
                value = self._clamped(control, value)
            self._params[name].value = value
        for name, value in settings.items():  # settings this layout has no control for
            self.synth.control_change(name, value)

    def _note_on(self, note: int, velocity: float) -> None:
        self.synth.note_on(note_to_freq(note), velocity)

    def _note_off(self, note: int) -> None:
        self.synth.note_off(note_to_freq(note))


def _default(synth: Synth, name: str) -> Any:
    """Control ``name``'s default, as it reads back (an option's name, a bool, an int)."""
    control = synth._control(name)
    if isinstance(control, instrument._Choice):
        return control.choices[int(control.default)]
    if isinstance(control, instrument._Switch):
        return control.default >= 0.5
    if isinstance(control, (instrument._Octave, instrument._Copies)):
        return int(control.default)
    return control.default
