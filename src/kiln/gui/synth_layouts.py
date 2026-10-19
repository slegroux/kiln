"""Layouts for ``kiln.SynthPanel``: which ``kiln.Synth`` controls it shows, where, and how.

A layout is plain data, one dict per model in ``LAYOUTS``:

- ``"columns"``: one ``(title, width)`` per panel, left to right (two or three).
- ``"sections"``: the folders, top to bottom. Each has a ``"folder"`` name, the
  ``"column"`` it goes in (an index into ``"columns"``) and its ``"rows"``.
- A row is a list of controls. Knobs in one row share it; a choice or a toggle is a
  row of its own.
- A control is a dict:
  - ``"name"``: the Synth control it edits, such as ``"cutoff"``.
  - ``"label"``: the text on the panel.
  - ``"kind"``: ``"knob"``, ``"choice"`` or ``"toggle"``.
  - ``"range"``: a knob's ``(low, high)``, inside the Synth's own range. Ints make
    a knob that turns in whole steps (octaves, unison copies).
  - ``"options"``: a choice's options beyond the Synth's own, such as wave mixes.
    The Synth's options always come first.
- ``"scope"``, ``"spectrum"`` and ``"keyboard"``: the column each one closes.

The presets folder always opens the first column.
"""

# Mixed waves offered next to the single shapes (any "+"-joined mix is valid).
WAVE_MIXES = ("saw+pulse", "triangle+saw", "triangle+pulse")


def knob(name: str, label: str, low: float, high: float) -> dict:
    """A knob row entry for control ``name``, turning from ``low`` to ``high``."""
    return {"name": name, "label": label, "kind": "knob", "range": (low, high)}


def choice(name: str, label: str, options: tuple[str, ...] = ()) -> dict:
    """A choice of the Synth's options for ``name``, then ``options``."""
    return {"name": name, "label": label, "kind": "choice", "range": None, "options": options}


def toggle(name: str, label: str) -> dict:
    """An on/off switch for control ``name``."""
    return {"name": name, "label": label, "kind": "toggle", "range": None}


def _osc(i: int) -> dict:
    rows: list[list[dict]] = [
        [choice(f"osc{i}_wave", f"wave {i}", WAVE_MIXES)],
        [knob(f"osc{i}_octave", "octave", -2, 2)],
    ]
    if i == 2:
        rows[1].append(knob("detune", "detune ct", -1200.0, 1200.0))
    if i == 3:
        rows[1].append(knob("osc3_detune", "detune ct", -1200.0, 1200.0))
        rows.append([toggle("osc3_track", "keyboard track")])
    return {"folder": f"Osc {i}", "column": 0, "rows": rows}


ALL = {
    "columns": [("Oscillators", 360), ("Modulation", 340), ("Filter & envelopes", 352)],
    "sections": [
        _osc(1),
        _osc(2),
        _osc(3),
        {
            "folder": "Mixer",
            "column": 0,
            "rows": [
                [
                    knob("osc1_level", "osc 1", 0.0, 1.0),
                    knob("osc2_level", "osc 2", 0.0, 1.0),
                    knob("osc3_level", "osc 3", 0.0, 1.0),
                ],
                [
                    knob("sub_level", "sub", 0.0, 1.0),
                    knob("noise_level", "noise", 0.0, 1.0),
                    knob("pulse_width", "width", 0.05, 0.95),
                    knob("drift", "drift ct", 0.0, 50.0),
                ],
                [choice("noise_color", "noise color")],
            ],
        },
        {
            "folder": "Sync & Poly-Mod",
            "column": 1,
            "rows": [
                [toggle("sync", "sync osc1 > osc2")],
                [
                    knob("osc2_to_osc1", "osc2>osc1", -48.0, 48.0),
                    knob("osc2_to_pwm", "osc2>pw", -0.45, 0.45),
                    knob("osc2_to_cutoff", "osc2>cut", -8.0, 8.0),
                ],
                [
                    knob("filter_env_to_osc1", "fenv>osc1", -48.0, 48.0),
                    knob("filter_env_to_pwm", "fenv>pw", -0.45, 0.45),
                ],
                [
                    knob("osc3_to_pitch", "osc3>pitch", -24.0, 24.0),
                    knob("osc3_to_cutoff", "osc3>cut", -8.0, 8.0),
                ],
            ],
        },
        {
            "folder": "LFO",
            "column": 1,
            "rows": [
                [choice("lfo_shape", "shape")],
                [
                    knob("lfo_rate", "rate Hz", 0.01, 50.0),
                    knob("lfo_to_pitch", "lfo>pitch", -24.0, 24.0),
                    knob("lfo_to_cutoff", "lfo>cutoff", -8.0, 8.0),
                    knob("lfo_to_pwm", "lfo>pw", -0.45, 0.45),
                ],
            ],
        },
        {
            "folder": "Voice",
            "column": 1,
            "rows": [
                [
                    knob("glide", "glide s", 0.0, 2.0),
                    knob("volume", "volume", 0.0, 1.0),
                    knob("pan", "pan", -1.0, 1.0),
                ],
                [
                    knob("unison", "unison", 1, 8),
                    knob("unison_detune", "spread ct", 0.0, 100.0),
                    knob("unison_spread", "stereo", 0.0, 1.0),
                    knob("tolerance", "tolerance", 0.0, 1.0),
                ],
            ],
        },
        {
            "folder": "Filter",
            "column": 2,
            "rows": [
                [choice("filter_type", "type")],
                [knob("highpass", "HPF", 0.0, 2000.0)],  # 0: off (None)
                [
                    knob("cutoff", "cutoff", 20.0, 12000.0),
                    knob("resonance", "reso", 0.0, 1.0),
                    knob("drive", "drive", 0.0, 1.0),
                    knob("keytrack", "keytrack", 0.0, 1.0),
                ],
                [
                    knob("filter_env_amount", "env amt", -8.0, 8.0),
                    knob("pitch_env_amount", "pitch env", -24.0, 24.0),
                ],
            ],
        },
        {
            "folder": "Filter envelope",
            "column": 2,
            "rows": [
                [
                    knob("filter_attack", "A", 0.0, 10.0),
                    knob("filter_decay", "D", 0.0, 10.0),
                    knob("filter_sustain", "S", 0.0, 1.0),
                    knob("filter_release", "R", 0.0, 10.0),
                ]
            ],
        },
        {
            "folder": "Amp envelope",
            "column": 2,
            "rows": [
                [choice("amp_source", "source")],
                [
                    knob("attack", "A", 0.0, 10.0),
                    knob("decay", "D", 0.0, 10.0),
                    knob("sustain", "S", 0.0, 1.0),
                    knob("release", "R", 0.0, 10.0),
                ],
            ],
        },
    ],
    "scope": 0,
    "spectrum": 1,
    "keyboard": 2,
}

LAYOUTS: dict[str, dict] = {"all": ALL}


def controls(model: str) -> list[dict]:
    """Every control of layout ``model``, in panel order."""
    layout = LAYOUTS[model]
    return [c for section in layout["sections"] for row in section["rows"] for c in row]


# Built-in controller maps for ``SynthPanel.map``: {name in the input's name: {CC: control}}.
# The SoundForce SFC-60 V3's sliders (CCs from SoundForce's own mapped presets; set its
# takeover to Jump, or a slider does nothing until it crosses the knob's value).
SFC_60 = {
    27: "glide",
    13: "lfo_rate",
    16: "lfo_to_pitch",
    17: "pulse_width",
    18: "sub_level",
    19: "noise_level",
    26: "highpass",
    21: "cutoff",
    22: "resonance",
    23: "filter_env_amount",
    24: "lfo_to_cutoff",
    25: "keytrack",
    70: "volume",
    90: "attack",
    100: "decay",
    11: "sustain",
    12: "release",
    5: "detune",
}

CC_MAPS = {"SFC-60": SFC_60}


def cc_map(input_name: str) -> dict[int, str] | None:
    """The built-in map of the controller named in ``input_name``, or None for none."""
    for name, mapping in CC_MAPS.items():
        if name in input_name:
            return mapping
    return None
