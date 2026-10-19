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
        self._layout_controls: dict[str, dict] = {}  # the layout's control dicts, by name
        self._tokens: dict = {}  # the binds this panel made: {control: bind token}
        self._offs: list = []  # listeners the panel added itself (not binds), to remove
        self._midi_maps: dict = {}  # map's {input: {CC: control name}}
        self._learning: list | None = None  # map's learn: [input, control name, CC]
        self._quiet = False  # the knobs are moving from a CC or a preset: not a touch
        self._chorus: Any = None  # the chorus the last preset put in the Synth's effects
        self.model = model
        if midi is not None:
            self.map(midi)

    @property
    def model(self) -> str:
        """The layout shown, a name in ``synth_layouts.LAYOUTS``. Setting it rebuilds the panel.

        The Synth keeps its settings, so the controls two layouts share keep their values,
        and the MIDI maps stay. A model then sets its ``"pins"``: what it lacks is set
        so the Synth behaves like it (the Juno's ``osc2_level`` 0 and ``"lp24"`` filter).
        A choice showing the original's labels snaps the Synth to the nearest one.

        Raises:
            ValueError: An unknown model.
        """
        return self._model

    @model.setter
    def model(self, value: str) -> None:
        if value not in synth_layouts.LAYOUTS:
            known = ", ".join(map(repr, synth_layouts.LAYOUTS))
            raise ValueError(f"SynthPanel model is one of {known}; got {value!r}")
        self._unbuild()
        self._model = value
        layout = synth_layouts.LAYOUTS[value]
        for name, pinned in layout.get("pins", {}).items():
            setattr(self.synth, name, pinned)
        self._build(layout)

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

    def map(self, midi_input, cc_map: "dict[int, str] | None" = None) -> None:
        """Lets a MIDI controller's knobs and sliders turn the panel's knobs.

        A controller's move sets the knob (``panel[name].value``), and the knob drives the
        Synth, so the screen, the controller and the sound agree. The move is spread over
        the knob's range as ``Synth.map`` spreads it (the same tapers), on the main thread
        just before ``App.midi_received``. Controls the layout doesn't show are skipped.

            panel.map(sfc, {74: "cutoff", 71: "resonance"})
            panel.map(kiln.MidiInput("SFC-60"))  # the SFC-60's built-in map
            panel.map(keys)                       # learn: touch a knob, then move a CC

        With ``cc_map`` None, an input whose name holds a controller in
        ``synth_layouts.CC_MAPS`` (the SFC-60) uses its built-in map. Any other input,
        or ``cc_map={}``, learns: the next knob change pairs with the next controller
        moved, in either order, and that pair joins the input's map (a controller mapped
        already moves to the new knob); ``map`` again learns another. A knob change is
        any write to its Parameter: a turn on screen, or ``panel[name].value = ...`` from
        code (but not a controller's move or a preset load). A non-empty ``cc_map``
        (given or built in) replaces the input's earlier map. ``remove``, or closing the
        input, lets it go.

        Use this, not ``Synth.map``, for a Synth with a panel: ``Synth.map`` writes the
        Synth directly, so the knobs would not follow.

        Args:
            midi_input: A ``kiln.MidiInput``.
            cc_map: ``{controller: Synth control}``, controllers 0 to 127; None for the
                built-in map or learning; ``{}`` to learn.

        Raises:
            ValueError: A control the Synth doesn't have, or a controller not 0 to 127.
        """
        if cc_map is None:
            cc_map = synth_layouts.cc_map(midi_input.name)
        if not cc_map:  # learn, adding to what the input has
            self._learning = [midi_input, None, None]
            self._listen(midi_input, self._midi_maps.get(midi_input, {}))
            return
        for cc, name in cc_map.items():
            if not (isinstance(cc, int) and 0 <= cc <= 127):
                raise ValueError(f"a controller is 0 to 127, got {cc!r}")
            self.synth._control(name)  # raises ValueError for a control it doesn't have
        if self._learning is not None and self._learning[0] is midi_input:
            self._learning = None
        self._listen(midi_input, dict(cc_map))

    def remove(self) -> None:
        """Takes the panels off the window and lets the Synth go its own way (keeps its values).

        It also lets go of the MIDI inputs ``map`` mapped. Removing it again does nothing.
        """
        self._unbuild()
        for midi_input in self._midi_maps:
            midi_input._unlisten((id(self), "panel"))
        self._midi_maps = {}
        self._learning = None
        if self.synth._panel is self:
            self.synth._panel = None

    def _unbuild(self) -> None:
        bindings = self.synth.__dict__.get("_bindings", {})
        for name, token in self._tokens.items():  # only this panel's binds, still in place
            if bindings.get(name, (None,))[0] is token:
                self.synth.unbind(name)
        self._tokens = {}
        for off in self._offs:
            off()
        self._offs = []
        for gui in self._guis:
            gui.remove()
        self._guis = []
        self._params = {}
        self._layout_controls = {}

    # -- MIDI ---------------------------------------------------------------------------

    def _listen(self, midi_input, mapped: dict) -> None:
        """Turns the knobs from ``midi_input`` with ``mapped``, replacing its earlier map."""
        self._midi_maps[midi_input] = mapped

        def on_message(message) -> None:  # the main thread, just before midi_received
            if message.type != "control_change":
                return
            cc = message.control
            learning = self._learning
            if learning is not None and learning[0] is midi_input:
                learning[2] = cc
                self._learn()
            name = mapped.get(cc)
            if name is not None:
                self._turn(name, message.value)

        def on_close() -> None:  # the main thread, the input closed
            self._midi_maps.pop(midi_input, None)
            if self._learning is not None and self._learning[0] is midi_input:
                self._learning = None

        midi_input._listen((id(self), "panel"), on_message, thread=False, on_close=on_close)

    def _learn(self) -> None:
        """Pairs the knob touched and the controller moved, once both are known."""
        learning = self._learning
        if learning is None or learning[1] is None or learning[2] is None:
            return
        self._learning = None
        midi_input, name, cc = learning
        self._midi_maps[midi_input][cc] = name  # the controller's move writes it, below

    def _touched(self, name: str) -> None:
        """A knob changed: when learning, it is the knob to pair (unless a CC moved it)."""
        if self._learning is not None and not self._quiet:
            self._learning[1] = name
            self._learn()

    def _turn(self, name: str, value: float) -> None:
        """Sets knob ``name`` from a controller's 0..1, spread as ``Synth.map`` spreads it."""
        param = self._params.get(name)
        if param is None:  # not on this layout
            return
        control = self._layout_controls[name]
        if control["kind"] == "toggle":
            number = instrument._controller_value(value, name, choices=(False, True))
        elif control["kind"] in ("choice", "chorus"):
            number = instrument._controller_value(value, name, choices=param.options or ())
        else:
            low, high = control["range"]
            if isinstance(low, int) and isinstance(high, int):  # octaves, copies: in steps
                number = instrument._controller_value(value, name, choices=range(low, high + 1))
            else:
                number = instrument._controller_value(value, name, low, high)
        self._quiet = True
        try:
            param.value = number
        finally:
            self._quiet = False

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
            control = self._layout_controls[name]
            if "values" in control:  # the original's labels: write the value each stands for
                self._follow(param, lambda label, c=control: self._write_mapped(c, label))
            elif control["kind"] == "chorus":
                self._follow(param, self._set_chorus)
            else:
                self.synth.bind(name, param)
                self._tokens[name] = self.synth.__dict__["_bindings"][name][0]
            for other in control.get("also", ()):  # a Minimoog decay is its release too
                self._follow(param, lambda value, o=other: setattr(self.synth, o, value))
            self._offs.append(param.on_change(lambda _value, n=name: self._touched(n)))
        self.synth._panel = self
        self._guis[layout["scope"]].scope("scope", lambda: effects.master.waveform(512))
        self._guis[layout["spectrum"]].spectrum("spectrum", lambda: effects.master.spectrum(64))
        self._guis[layout["keyboard"]].keyboard(
            "keys", "C2", 3, on_note=self._note_on, on_release=self._note_off
        )

    def _row(self, gui: Gui, row: list[dict]) -> None:
        for control in row:
            self._layout_controls[control["name"]] = control
        knobs = [c for c in row if c["kind"] == "knob"]
        if knobs:
            specs = [(c["label"], self._start(c), *c["range"]) for c in knobs]
            for control, param in zip(knobs, gui.knobs(*specs), strict=True):
                self._params[control["name"]] = param
        for control in row:
            name, label = control["name"], control["label"]
            if control["kind"] == "toggle":
                self._params[name] = gui.toggle(label, bool(getattr(self.synth, name)))
            elif control["kind"] == "chorus":
                self._params[name] = gui.choice(label, control["options"], self._chorus_label())
            elif "values" in control:
                value = synth_layouts.to_label(control, getattr(self.synth, name))
                self._params[name] = gui.choice(label, control["options"], value)
            elif control["kind"] == "choice":
                options = self._options(control)
                value = getattr(self.synth, name)
                if value not in options:  # a mix the layout doesn't list
                    options = (*options, value)
                self._params[name] = gui.choice(label, options, value)

    def _follow(self, param: Parameter, write) -> None:
        """Writes ``param``'s value now and on every change, until the panel is rebuilt."""
        write(param.value)
        self._offs.append(param.on_change(write))

    def _write_mapped(self, control: dict, label: str) -> None:
        setattr(self.synth, control["name"], synth_layouts.to_value(control, label))

    def _chorus_label(self) -> str:
        """The chorus mode in the Synth's effects: the panel's chorus, or one already there."""
        if self._chorus is None:
            self._chorus = next((e for e in self.synth.fx if isinstance(e, effects.Chorus)), None)
        if self._chorus is None:
            return "off"
        rate = self._chorus.rate
        return min(synth_layouts.CHORUS, key=lambda m: abs(synth_layouts.CHORUS[m]["rate"] - rate))

    def _set_chorus(self, label: str) -> None:
        """Puts chorus mode ``label`` first in the Synth's effects ("off": none)."""
        if label == self._chorus_label():
            return
        fx = [e for e in self.synth.fx if e is not self._chorus]
        self._chorus = None
        if label != "off":
            self._chorus = effects.Chorus(**synth_layouts.CHORUS[label])
            fx = [self._chorus, *fx]
        self.synth.fx = fx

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
        straight to the Synth. The model's pins then hold (a Juno keeps its one DCO).
        """
        self._quiet = True  # a preset moves the knobs: not a touch to learn
        try:
            self._set_preset(name)
        finally:
            self._quiet = False

    def _set_preset(self, name: str) -> None:
        settings = presets.settings(name)
        self.synth.polyphony = settings.pop("polyphony", _shared.DEFAULT_POLYPHONY)
        chorus = settings.pop("chorus", None)
        fx = [e for e in self.synth.fx if e is not self._chorus]
        self._chorus = effects.Chorus(**chorus) if chorus is not None else None
        self.synth.fx = [self._chorus, *fx] if self._chorus is not None else fx
        for control in synth_layouts.controls(self._model):
            name = control["name"]
            if control["kind"] == "chorus":
                self._params[name].value = self._chorus_label()
                continue
            value = settings.pop(name, _default(self.synth, name))
            if "values" in control:
                value = synth_layouts.to_label(control, value)
            elif control["kind"] == "knob":
                value = self._clamped(control, value)
            for other in control.get("also", ()):  # the knob writes it
                settings.pop(other, None)
            self._params[name].value = value
        for name, value in settings.items():  # settings this layout has no control for
            self.synth.control_change(name, value)
        for name, value in synth_layouts.LAYOUTS[self._model].get("pins", {}).items():
            setattr(self.synth, name, value)  # the model stays itself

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
