"""kiln.SynthPanel: a whole ``kiln.Synth`` on screen, built from a layout in ``synth_layouts``."""

import hashlib
import json
import math
import os
import re
import sys
import time
import weakref
from pathlib import Path
from typing import Any

from kiln import _state
from kiln.gui import faceplate, faceplate_layouts, synth_layouts
from kiln.gui.panel import Gui, _write_atomic
from kiln.gui.parameter import Parameter, choice_kind
from kiln.midi import MidiInput
from kiln.sound import _shared, effects, instrument, note_to_freq, presets
from kiln.sound.arpeggiator import Arpeggiator
from kiln.sound.instrument import Synth

_GAP = 12  # points between two columns
_GAP_TIP = "not in Kiln yet"
_BARS = {"red": faceplate.RED, "blue": faceplate.BLUE, "grey": (205, 212, 222)}
_INKS = {"white": faceplate.INK, "dark": (52, 55, 62)}
_OCTAVES = {"+1": 12.0, "0": 0.0, "-1": -12.0}  # the OCT button's transpose, semitones
_ARP_MODES = {"UP": "up", "U&D": "up_down", "DOWN": "down"}
_BEND_DCO = 12.0  # semitones of bend at the top of the bender's DCO fader
_BEND_VCF = 4.0  # octaves of cutoff a full bend moves at the top of its VCF fader
_ARP_BPM = (30.0, 3.0)  # the arpeggiator's TEMPO fader: 30 bpm times 2 ** (3 * value)
_LFO_DELAY_MAX = 5.0  # seconds of LFO delay at the top of the DELAY fader (Synth's max)
_STATE_WRITE_S = 1.0  # a controller's state file is written at most this often, seconds
_SYNC_HINT = "Double-press SHIFT on the SFC-60 to sync every control"
_hinted = False  # the sync hint was printed, once a run


def _controller_dir() -> Path:
    """The folder of the controllers' state files, in the user's config folder.

    ``KILN_CONTROLLERS_DIR`` puts it elsewhere (the tests point it at a temporary folder).
    """
    if os.environ.get("KILN_CONTROLLERS_DIR"):
        return Path(os.environ["KILN_CONTROLLERS_DIR"])
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "kiln" / "controllers"


def _state_path(port: str) -> Path:
    """The state file of ``port``: a readable slug plus a short digest of the full name.

    The digest keeps ports whose names slug alike ("A/B" and "A_B") apart.
    """
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", port).strip("._") or "controller"
    digest = hashlib.sha1(port.encode(), usedforsecurity=False).hexdigest()[:8]
    return _controller_dir() / f"{name}-{digest}.json"


def _old_state_path(port: str) -> Path:
    """Where an earlier Kiln kept ``port``'s state, by slug alone (read if no new file exists)."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", port).strip("._") or "controller"
    return _controller_dir() / f"{name}.json"


def _read_state(port: str) -> dict[int, int]:
    """The last value of each controller ``port`` sent, 0 to 127; {} if none or unreadable."""
    path = _state_path(port)
    if not path.exists():
        path = _old_state_path(port)
    try:
        found = json.loads(path.read_text())["cc"]
        values = {int(cc): value for cc, value in found.items()}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {}
    ok = all(0 <= cc <= 127 and type(v) is int and 0 <= v <= 127 for cc, v in values.items())
    return values if ok else {}


def _write_state(port: str, values: dict[int, int]) -> None:
    """Saves ``values``; a folder it can't write to is ignored."""
    path = _state_path(port)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(path, json.dumps({"cc": {str(cc): v for cc, v in sorted(values.items())}}))
    except OSError:
        pass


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

    The ``"sfc60"`` faceplate's arpeggiator (ON/OFF, MODE, RANGE, TEMPO and HOLD) is
    ``kiln.sound.arpeggiator.Arpeggiator``, which stays out of the public API: its
    settings are the Juno's (three modes, three octave ranges) and its only use is
    behind the panel's buttons, so a sketch drives it through them;
    ``panel["arp_hold"].value = True`` is HOLD, which has no button on the plate.

    Args:
        synth: The Synth to edit.
        model: The layout: ``"all"`` (every control), ``"moog"``, ``"juno"``,
            ``"prophet"`` or ``"obx"`` (the controls of that classic, as Gui panels), or
            ``"sfc60"`` (the SoundForce SFC-60, drawn as its faceplate).
        x: The first panel's left edge, in window points; the others follow to its right.
        y: The panels' top edge, in window points.
        midi: A MIDI controller to map onto the knobs (``map``); None for none.
        scale: A faceplate's window points per panel unit (Gui panels ignore it).

    Raises:
        ValueError: An unknown model.
        RuntimeError: No sketch is running (as for ``kiln.Gui``).

    See also: ``Synth``, ``Gui``, ``MidiInput``.
    """

    def __init__(
        self,
        synth: Synth,
        model: str = "all",
        x: float = 16,
        y: float = 16,
        midi: MidiInput | None = None,
        scale: float = 1.0,
    ) -> None:
        self.synth = synth
        self.x = float(x)
        self.y = float(y)
        self.scale = float(scale)
        self._guis: list[Gui] = []
        self.faceplate: faceplate.Faceplate | None = None  # a hardware model's plate
        self._params: dict[str, Parameter] = {}
        self._layout_controls: dict[str, dict] = {}  # the layout's control dicts, by name
        self._tokens: dict = {}  # the binds this panel made: {control: bind token}
        self._offs: list = []  # listeners the panel added itself (not binds), to remove
        self._midi_maps: dict = {}  # map's {input: {CC: control name}}
        self._learning: list | None = None  # map's learn: [input, control name, CC]
        self._quiet = False  # the knobs are moving from a CC or a preset: not a touch
        self._chorus: Any = None  # the chorus the last preset put in the Synth's effects
        self._bend = 0.0  # the latest pitch bend, -1 to 1, for the bender's VCF/ENV/VOL
        self._unbent: dict[str, float] | None = None  # while bent, the values it bends
        self._pressed: dict[str, float] = {}  # a momentary button's last controller value
        self._saved: dict[str, float] = {}  # the Synth's settings a faceplate changes
        self._keys: dict[int, float] = {}  # the panel keyboard's held notes: {note: id}
        self.arp: Arpeggiator | None = None  # a faceplate's arpeggiator, if it has one
        self._states: dict = {}  # map's remembered inputs: {input: [{CC: 0..127}, dirty, at]}
        panel = weakref.ref(self)  # the frame hook doesn't keep the panel (and Synth) alive

        def save_hook() -> None:
            alive = panel()
            if alive is not None:
                alive._save_states()

        self._save_hook = save_hook
        self.model = model
        if midi is not None:
            self.map(midi)

    @property
    def model(self) -> str:
        """The layout shown, a name in ``synth_layouts.LAYOUTS``. Setting it rebuilds the panel.

        The Synth keeps its settings, so the controls two layouts share keep their values,
        and the MIDI maps stay. A model then sets its ``"pins"``: what it lacks is set
        so the Synth behaves like it (the Juno's ``osc2_level`` 0 and ``"ir3109"`` filter).
        A choice showing the original's labels snaps the Synth to the nearest one.

        Raises:
            ValueError: An unknown model.
        """
        return self._model

    @model.setter
    def model(self, value: str) -> None:
        plates = faceplate_layouts.FACEPLATES
        if value not in synth_layouts.LAYOUTS and value not in plates:
            known = ", ".join(map(repr, [*synth_layouts.LAYOUTS, *plates]))
            raise ValueError(f"SynthPanel model is one of {known}; got {value!r}")
        self._unbuild()
        self._model = value
        for name, pinned in self._pins().items():
            setattr(self.synth, name, pinned)
        if value in plates:
            self._build_plate(plates[value])
        else:
            self._build(synth_layouts.LAYOUTS[value])

    def _pins(self) -> dict:
        """The model's pins: a faceplate replica of a Juno takes the Juno layout's."""
        if self._model in faceplate_layouts.FACEPLATES:
            return synth_layouts.JUNO["pins"]
        return synth_layouts.LAYOUTS[self._model].get("pins", {})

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

    def map(
        self,
        midi_input: MidiInput,
        cc_map: "dict[int, str] | None" = None,
        remember: bool | None = None,
    ) -> None:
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

        With ``remember``, the last value each mapped controller sent is kept in a file
        per input (``kiln/controllers/<name>-<digest>.json`` in the user's config folder, or
        under ``KILN_CONTROLLERS_DIR`` when that is set; written at most once a second and
        on ``remove`` or the input's close), and mapping that input again first sets the
        controls to it, so the screen and the Synth start where the hardware was (buttons
        that only act, such as preset < >, aren't kept). Faders moved while Kiln was closed
        disagree with the file: double-press SHIFT on the SFC-60 to have it send every control.

        Use this, not ``Synth.map``, for a Synth with a panel: ``Synth.map`` writes the
        Synth directly, so the knobs would not follow.

        Args:
            midi_input: A ``kiln.MidiInput``.
            cc_map: ``{controller: Synth control}``, controllers 0 to 127; None for the
                built-in map or learning; ``{}`` to learn.
            remember: Keep and restore the controllers' values. None: on for a faceplate's
                built-in map (the SFC-60), off for any other map and for learning.

        Raises:
            ValueError: A control the Synth doesn't have, or a controller not 0 to 127.
        """
        built_in = False
        if cc_map is None:
            cc_map = synth_layouts.cc_map(midi_input.name)
            if cc_map is not None and self._model in faceplate_layouts.FACEPLATES:
                cc_map = faceplate_layouts.cc_map(self._model)  # buttons too
                built_in = True
        remember = built_in if remember is None else bool(remember)
        if not cc_map:  # learn, adding to what the input has
            self._learning = [midi_input, None, None]
            self._listen(midi_input, self._midi_maps.get(midi_input, {}))
            return
        for cc, name in cc_map.items():
            if not (isinstance(cc, int) and 0 <= cc <= 127):
                raise ValueError(f"a controller is 0 to 127, got {cc!r}")
            if name not in self._params:  # a faceplate's own control (a button) is fine
                self.synth._control(name)  # raises ValueError for a control it doesn't have
        if self._learning is not None and self._learning[0] is midi_input:
            self._learning = None
        self._listen(midi_input, dict(cc_map), remember)
        global _hinted
        if built_in and not _hinted:
            _hinted = True
            print(_SYNC_HINT)

    def remove(self) -> None:
        """Takes the panels off the window and lets the Synth go its own way (keeps its values).

        It also lets go of the MIDI inputs ``map`` mapped. Removing it again does nothing.
        """
        self._unbuild()
        self._save_states(force=True)
        self._states = {}
        if self._save_hook in _state.frame_hooks:
            _state.frame_hooks.remove(self._save_hook)
        for midi_input in self._midi_maps:
            midi_input._unlisten((id(self), "panel"))
        self._midi_maps = {}
        self._learning = None
        if self.synth._panel is self:
            self.synth._panel = None

    def _unbuild(self) -> None:
        if self._unbent is not None:  # bent: the values it bent back
            for name, value in self._unbent.items():
                setattr(self.synth, name, value)
            self._unbent = None
        self._pressed = {}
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
        if self.faceplate is not None:
            self.faceplate.remove()
            self.faceplate = None
        self._params = {}
        self._layout_controls = {}
        if self.arp is not None:  # leaving a faceplate: its settings back, the arp off
            for name, value in self._saved.items():
                setattr(self.synth, name, value)
            self._saved = {}
            self.arp.on = False
            if self.synth._arp is self.arp:
                self.synth._arp = None
            self.arp = None

    # -- MIDI ---------------------------------------------------------------------------

    def _listen(self, midi_input, mapped: dict, remember: bool = False) -> None:
        """Turns the knobs from ``midi_input`` with ``mapped``, replacing its earlier map.

        With ``remember``, first sets the controls to the values the input last sent, and
        keeps the values it sends from now on.
        """
        self._midi_maps[midi_input] = mapped
        self._states.pop(midi_input, None)
        if remember:
            saved = _read_state(midi_input.name)
            state = self._states[midi_input] = [saved, False, -math.inf]
            for cc, raw in saved.items():  # as the controller sent them
                name = mapped.get(cc)
                control = self._layout_controls.get(name or "")
                if name is not None and (control or {}).get("kind") != "momentary":
                    self._turn(name, raw / 127)
            state[0] = {cc: raw for cc, raw in saved.items() if cc in mapped}
            if self._save_hook not in _state.frame_hooks:
                _state.frame_hooks.append(self._save_hook)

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
                state = self._states.get(midi_input)
                control = self._layout_controls.get(name)
                if state is not None and (control or {}).get("kind") != "momentary":
                    state[0][cc], state[1] = message.raw[-1], True
                    self._save_states()

        def on_close() -> None:  # the main thread, the input closed
            self._save_states(force=True)
            self._states.pop(midi_input, None)
            self._midi_maps.pop(midi_input, None)
            if self._learning is not None and self._learning[0] is midi_input:
                self._learning = None

        midi_input._listen((id(self), "panel"), on_message, thread=False, on_close=on_close)

    def _save_states(self, force: bool = False) -> None:
        """Writes the remembered inputs' changed values, each at most once a second."""
        now = time.monotonic()
        for midi_input, state in self._states.items():
            if state[1] and (force or now - state[2] >= _STATE_WRITE_S):
                _write_state(midi_input.name, state[0])
                state[1], state[2] = False, now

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
        if control["kind"] in faceplate.KINDS or control["kind"] == "lamp":
            self._quiet = True
            try:
                self._press_button(name, control, param, value)
            finally:
                self._quiet = False
            return
        if control["kind"] == "fader":
            low, high = control["range"]
            self._quiet = True
            try:
                if control.get("write") == "time":  # its position: the write tapers it
                    param.value = float(value)
                else:
                    param.value = instrument._controller_value(value, control["setting"], low, high)
            finally:
                self._quiet = False
            return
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

    def _press_button(self, name: str, control: dict, param: Parameter, value: float) -> None:
        """A controller's button: the value it sends is its position.

        The SFC-60 keeps each switch's state itself and sends the new position on every
        press, spread over 0..127: a two-way switch sends 0 or 127, a three-way one 0, 63
        and 127, the five-way LFO SHAPE 0, 31, 63, 94 and 127 (measured 2026-10-19; each
        press sends a value one off first, then the final one). The top LED is 127 and
        the bottom one 0, except on switches marked ``ascending`` (LFO SHAPE: SINE is 0).
        A toggle is on above the middle. A position whose LED the Synth can't follow
        (LFO SYNC) leaves the control as it is. A momentary button acts once a press,
        on the first value above 0 after a 0.
        """
        kind = control["kind"]
        if kind in ("toggle", "lamp"):
            param.value = value >= 0.5
        elif kind == "momentary":
            last, self._pressed[name] = self._pressed.get(name, 0.0), value
            if value > 0 and last == 0:
                param.value = True
                param.value = False
        else:
            options = tuple(param.options or ())
            leds = tuple(control.get("leds") or ()) or options
            if not leds:
                return
            n = len(leds)
            step = value if control.get("ascending") else 1.0 - value
            label = leds[min(max(round(step * (n - 1)), 0), n - 1)]
            if label in options:
                param.value = label

    # -- a hardware faceplate -------------------------------------------------------------

    def _build_plate(self, layout: dict) -> None:
        """Draws ``layout`` as a faceplate and binds its supported controls to the Synth."""
        width, height = layout["plate"]
        left, top, right, bottom = layout["extent"]
        s = self.scale
        plate = faceplate.Faceplate(
            self.x - left * width * s,
            self.y - top * height * s,
            scale=s,
            width=width,
            height=height,
        )
        plate.extent = (left * width, top * height, (right - left) * width, (bottom - top) * height)
        self.faceplate = plate
        names = ("velocity_sensitivity", "transpose", "tune", "bend_range")
        self._saved = {name: getattr(self.synth, name) for name in names}  # remove restores
        self.synth.velocity_sensitivity = 0.0  # a Juno-60's keys have no velocity
        self.arp = Arpeggiator(self.synth)
        self.synth._arp = self.arp

        def at(point):
            return point[0] * width, point[1] * height

        for title, x0, x1, y0, foot, colour, ink in layout["sections"]:
            (nx0, ny0), (nx1, nfoot) = faceplate_layouts._n(x0, y0), faceplate_layouts._n(x1, foot)
            bar_w, frame = (nx1 - nx0) * width, (nfoot - ny0) * height - faceplate.BAR
            bottom_rule = faceplate.RED if foot > 1300 else None
            section = faceplate.Section(
                title, bar_w, frame, color=_BARS[colour], ink=_INKS[ink], bottom=bottom_rule
            )
            plate.add(section, *at((nx0, ny0)))
        for text, px, py, size, align, face, caps in layout["prints"]:
            slant = face != "Inter"
            mark = faceplate.Print(text, size, align, face, slant=slant, caps=caps)
            plate.add(mark, *at(faceplate_layouts._n(px, py)))
        for control in layout["controls"]:
            self._plate_control(plate, control, at)
        faders = [c for c in plate.controls if isinstance(c, faceplate.Fader)]
        reach = 2 * faceplate.SCALE_HALF + 2  # a neighbour this close shares the scale
        for f in faders:
            near = [g.pos[0] - f.pos[0] for g in faders if g is not f and g.pos[1] == f.pos[1]]
            f.sides = tuple(
                side for side in (-1, 1) if not any(0 < d * side <= reach for d in near)
            )
        for name, param in self._params.items():
            self._offs.append(param.on_change(lambda _value, n=name: self._touched(n)))
        self.synth._panel = self

    def _plate_control(self, plate, control: dict, at) -> None:
        cid, kind, setting = control["id"], control["kind"], control["setting"]
        self._layout_controls[cid] = control
        supported = not setting.startswith("gap") and setting != "none"
        tip = control["juno"] if supported else f"{control['juno']}: {_GAP_TIP}"
        labels = tuple(t for t in control.get("leds", ()) if t)
        if kind == "fader":
            low, high = control["range"]
            start = self._plate_start(control)
            param = Parameter(cid, min(max(start, low), high), low, high)
            widget = faceplate.Fader(
                param, control["label"], control.get("marks", ("0", "5", "10")), tip
            )
        elif kind == "lamp":
            param = Parameter(cid, False)
            widget = faceplate.Lamp(param, tip)
        else:
            if kind == "cycle":
                options = tuple(control.get("options", labels))
                param = Parameter(cid, self._plate_start(control), kind=choice_kind(options))
            else:
                param = Parameter(cid, bool(self._plate_start(control)))
            leds_at = None
            if "leds_at" in control:
                (lx, ly), (bx, by) = at(control["leds_at"]), at(control["at"])
                leds_at = (lx - bx, ly - by)
            widget = faceplate.Button(
                param,
                kind,
                leds=len(control["leds"]),
                labels=labels,
                leds_at=leds_at,
                pitch=control.get("pitch", 0.0) * plate.height or faceplate.LED_PITCH,
                tip=tip,
            )
        widget.disabled = not supported
        plate.add(widget, *at(control["at"]))
        self._params[cid] = param
        if supported:
            self._follow(param, lambda value, c=control: self._write_plate(c, value))

    def _plate_start(self, control: dict):
        """A faceplate control's value now, from the Synth (its default for a gap)."""
        synth, write, kind = self.synth, control.get("write"), control["kind"]
        setting = control["setting"]
        if setting.startswith("gap") or setting in ("none",) or write == "preset":
            if kind == "fader":
                low, high = control["range"]
                return 0.0 if low <= 0.0 <= high else low
            return control["leds"][0] if kind == "cycle" else False
        if write == "wave":
            wave = str(synth.osc1_wave)
            return synth.osc1_level > 0 and control["label"].lower() in wave
        if write == "sub":
            return synth.sub_level if kind == "fader" else synth.sub_level > 0
        if write == "positions":
            values = control["values"]
            hp = synth.highpass or 0.0
            index = min(range(len(values)), key=lambda i: abs(values[i] - hp))
            return index / (len(values) - 1)
        if write == "chorus":
            return self._chorus_label() in (control["label"], "I+II")
        if write == "glide":
            return synth.glide if kind == "fader" else ("I" if synth.glide > 0 else "OFF")
        if write == "lfo":
            return self._lfo_start(control)
        if write == "polarity":
            if kind == "fader":
                return abs(synth.filter_env_amount)
            return "-" if synth.filter_env_amount < 0 else "+"
        if write == "tune":
            return synth.tune
        if write == "delay":
            return math.sqrt(synth.lfo_delay / _LFO_DELAY_MAX)
        if write == "time":  # the Juno's exponential envelope times
            return synth_layouts.time_position(control["times"], getattr(synth, setting))
        if write == "octave":
            return min(_OCTAVES, key=lambda label: abs(_OCTAVES[label] - synth.transpose))
        if write == "bend":
            if control["id"] == "bend_dco":
                return min(synth.bend_range / _BEND_DCO, 1.0)
            return 0.0
        if write == "arp":
            return self._arp_start(control)
        if "values" in control:  # a cycle showing labels for Synth values
            value = getattr(synth, setting)
            values = control["values"]
            return control["leds"][values.index(value)] if value in values else control["leds"][0]
        return getattr(synth, setting)

    def _write_plate(self, control: dict, value) -> None:
        """Writes faceplate control ``control``'s new ``value`` to the Synth."""
        synth, write, params = self.synth, control.get("write"), self._params
        if write == "wave":
            pulse, saw = params.get("dco_pulse"), params.get("dco_saw")
            if pulse is None or saw is None:  # still building
                return
            waves = [w for w, on in (("saw", saw.value), ("pulse", pulse.value)) if on]
            synth.osc1_level = 1.0 if waves else 0.0
            if waves:
                synth.osc1_wave = "+".join(waves)
        elif write == "sub":
            on, level = params.get("sub_on"), params.get("sub_level")
            if on is not None and level is not None:
                synth.sub_level = float(level.value) if on.value else 0.0
        elif write == "positions":
            values = control["values"]
            synth.highpass = values[round(float(value) * (len(values) - 1))]
        elif write == "chorus":
            one, two = params.get("chorus_1"), params.get("chorus_2")
            if one is None or two is None:
                return
            both = one.value and two.value  # both buttons: the Juno's I+II
            self._set_chorus("I+II" if both else "I" if one.value else "II" if two.value else "off")
        elif write == "glide":
            mode, time = params.get("porta_mode"), params.get("glide")
            if mode is not None and time is not None:
                synth.glide = 0.0 if mode.value == "OFF" else float(time.value)
        elif write == "preset":
            if value:
                names = list(presets.PRESETS)
                current = getattr(self, "_preset", None)
                i = names.index(current) if current in names else -1
                self._preset = names[(i + control["step"]) % len(names)]
                self._load_plate_preset(self._preset)
        elif write == "lfo":
            self._write_lfo()
        elif write == "polarity":
            amount, sign = params.get("filter_env_amount"), params.get("env_polarity")
            if amount is not None and sign is not None:
                synth.filter_env_amount = float(amount.value) * (-1 if sign.value == "-" else 1)
                self._bent(self._bend, "filter_env_amount")
        elif write == "tune":
            synth.tune = float(value)
        elif write == "delay":  # a square taper: the short delays get most of the travel
            synth.lfo_delay = _LFO_DELAY_MAX * float(value) ** 2
        elif write == "time":
            setattr(synth, control["setting"], synth_layouts.time_seconds(control["times"], value))
        elif write == "octave":
            synth.transpose = _OCTAVES[value]
        elif write == "bend":
            if control["id"] == "bend_dco":
                synth.bend_range = float(value) * _BEND_DCO
            else:
                self._bent(self._bend)
        elif write == "arp":
            self._write_arp(control, value)
        elif "values" in control:
            setattr(synth, control["setting"], control["values"][control["leds"].index(value)])
        else:
            setattr(synth, control["setting"], value)
            if control["setting"] in ("cutoff", "volume"):
                self._bent(self._bend, control["setting"])

    def _lfo_start(self, control: dict):
        """An LFO depth's size, the PWM mode or INV, read from the Synth."""
        synth, cid = self.synth, control["id"]
        if cid == "pwm_mode":
            if synth.filter_env_to_pwm > 0:
                return "ENV"
            return "MAN" if synth.pulse_width > 0.5 and not synth.lfo_to_pwm else "LFO"
        if cid == "lfo_invert":
            return synth.lfo_to_pitch < 0 or synth.lfo_to_cutoff < 0
        if cid == "lfo_to_pwm":
            return max(abs(synth.lfo_to_pwm), synth.filter_env_to_pwm, synth.pulse_width - 0.5)
        return abs(getattr(synth, control["setting"]))

    def _write_lfo(self) -> None:
        """The LFO depths, inverted by INV; the PWM fader goes where the PWM mode says.

        LFO: the LFO's depth on the pulse width. MAN: a fixed pulse width, 0.5 up to 0.95.
        ENV: the filter envelope's depth on it.
        """
        p, synth = self._params, self.synth
        names = ("lfo_to_pitch", "lfo_to_cutoff", "lfo_to_pwm", "pwm_mode", "lfo_invert")
        if any(n not in p for n in names):  # still building
            return
        sign = -1.0 if p["lfo_invert"].value else 1.0
        synth.lfo_to_pitch = sign * float(p["lfo_to_pitch"].value)
        synth.lfo_to_cutoff = sign * float(p["lfo_to_cutoff"].value)
        depth, mode = float(p["lfo_to_pwm"].value), p["pwm_mode"].value
        synth.lfo_to_pwm = sign * depth if mode == "LFO" else 0.0
        synth.pulse_width = 0.5 + depth if mode == "MAN" else 0.5
        synth.filter_env_to_pwm = depth if mode == "ENV" else 0.0

    def _bent(self, value: float, moved: str | None = None) -> None:
        """A pitch bend, -1 to 1 (``Synth.play`` calls it on the main thread).

        The bender's VCF fader moves the cutoff, up to ``_BEND_VCF`` octaves for a full
        bend; ENV scales the filter envelope's amount and VOL the level, by up to the
        bend (a full bend down at the top of VOL is silence). It bends the Synth's values
        from where they were when the bend began, and puts them back when it ends; with
        every depth at 0 it changes nothing. ``moved``: the Synth setting a fader has just
        written, unbent, while bent. The faders keep showing the unbent values.
        """
        self._bend = float(value)
        p, synth = self._params, self.synth
        if any(n not in p for n in ("bend_vcf", "bend_env", "bend_vol")):  # still building
            return
        names = ("cutoff", "filter_env_amount", "volume")
        unbent = self._unbent
        if unbent is not None and moved is not None:
            unbent[moved] = getattr(synth, moved)
        b = self._bend
        vcf, env, vol = (float(p[n].value) for n in ("bend_vcf", "bend_env", "bend_vol"))
        if b == 0.0 or not (vcf or env or vol):  # no bend: the values it bent back
            if unbent is not None:
                for name in names:
                    setattr(synth, name, unbent[name])
                self._unbent = None
            return
        if unbent is None:
            unbent = self._unbent = {name: getattr(synth, name) for name in names}
        synth.cutoff = unbent["cutoff"] * 2.0 ** (_BEND_VCF * vcf * b)
        synth.filter_env_amount = unbent["filter_env_amount"] * (1.0 + env * b)
        synth.volume = unbent["volume"] * (1.0 + vol * b)

    def _arp_start(self, control: dict):
        arp, cid = self.arp, control["id"]
        assert arp is not None  # made before the controls
        if cid == "arp_on":
            return arp.on
        if cid == "arp_hold":
            return arp.hold
        if cid == "arp_mode":
            return next(k for k, v in _ARP_MODES.items() if v == arp.mode)
        if cid == "arp_range":
            return str(arp.octaves)
        low, octaves = _ARP_BPM  # arp_tempo
        return min(max(math.log2(arp.bpm / low) / octaves, 0.0), 1.0)

    def _write_arp(self, control: dict, value) -> None:
        arp, cid = self.arp, control["id"]
        if arp is None:
            return
        if cid == "arp_on":
            arp.on = bool(value)
        elif cid == "arp_hold":
            arp.hold = bool(value)
        elif cid == "arp_mode":
            arp.mode = _ARP_MODES[value]
        elif cid == "arp_range":
            arp.octaves = int(value)
        else:
            low, octaves = _ARP_BPM
            arp.bpm = low * 2.0 ** (octaves * float(value))

    def _load_plate_preset(self, name: str) -> None:
        """Loads preset ``name`` into the Synth, then moves the faceplate to match it."""
        self._quiet = True
        try:
            settings = presets.settings(name)
            self.synth.polyphony = settings.pop("polyphony", _shared.DEFAULT_POLYPHONY)
            settings.pop("chorus", None)
            for setting, value in settings.items():
                self.synth.control_change(setting, value)
            for setting, value in self._pins().items():
                setattr(self.synth, setting, value)
            for control in faceplate_layouts.FACEPLATES[self._model]["controls"]:
                if control.get("write") in ("preset", "chorus") or control["kind"] == "lamp":
                    continue
                if control["setting"].startswith("gap") or control["setting"] == "none":
                    continue
                self._params[control["id"]].value = self._plate_start(control)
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
            elif "times" in control:  # an exponential time knob: write the time it stands for
                self._follow(
                    param,
                    lambda v, c=control: setattr(
                        self.synth, c["name"], synth_layouts.time_seconds(c["times"], v)
                    ),
                )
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
        if self._chorus.mode in synth_layouts.CHORUS:  # a Juno-60 mode
            return self._chorus.mode
        rate = self._chorus.rate  # a "free" chorus (a preset's): the mode nearest its rate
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
        if "times" in control:
            return synth_layouts.time_position(
                control["times"], getattr(self.synth, control["name"])
            )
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
            elif "times" in control:
                value = synth_layouts.time_position(control["times"], value)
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
        if self.arp is not None and self.arp.on:
            self.arp.note_on(note, velocity)
            return
        old = self._keys.pop(note, None)
        if old is not None:
            self.synth._note_off_at(0.0, note_to_freq(note), old)
        self._keys[note] = self.synth._note_on_at(0.0, note_to_freq(note), velocity)

    def _note_off(self, note: int) -> None:
        if self.arp is not None and self.arp.on:
            self.arp.note_off(note)
        old = self._keys.pop(note, None)
        if old is not None:  # the note it started, whatever the transpose is now
            self.synth._note_off_at(0.0, note_to_freq(note), old)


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
