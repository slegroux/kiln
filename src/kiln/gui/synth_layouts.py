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
  - ``"values"``: a choice that shows the original's labels (``"options"``) for
    Synth values, one value per label (``mapped``): footage for an octave, an HPF
    position for Hz. The panel writes the value and shows the label nearest it.
  - ``"also"``: further controls a knob writes with its own value (a Minimoog
    contour's decay is its release too).
  - A ``"chorus"`` control is the chorus effect, not a Synth control: its options
    are ``"off"`` and the ``CHORUS`` modes.
- ``"pins"``: ``{setting: value}`` for what the model lacks, set when the model is
  chosen, so the Synth behaves like that model (the Juno's one DCO, its filter).
- ``"scope"``, ``"spectrum"`` and ``"keyboard"``: the column each one closes.

The presets folder always opens the first column.
"""

import math

from kiln.gui.faceplate_layouts import ATTACK_S, DR_S

# Mixed waves offered next to the single shapes (any "+"-joined mix is valid).
WAVE_MIXES = ("saw+pulse", "triangle+saw", "triangle+pulse")


def knob(name: str, label: str, low: float, high: float) -> dict:
    """A knob row entry for control ``name``, turning from ``low`` to ``high``."""
    return {"name": name, "label": label, "kind": "knob", "range": (low, high)}


def time_knob(name: str, label: str, times: tuple[float, float]) -> dict:
    """A knob for envelope time ``name`` over ``times`` (seconds at 0 and at 1), growing
    exponentially between them as the Juno-60's faders do (the sfc60 faceplate's taper)."""
    return {**knob(name, label, 0.0, 1.0), "times": times}


def time_position(times: tuple[float, float], seconds: float) -> float:
    """Where ``seconds`` sits on a ``time_knob`` over ``times``, 0 to 1."""
    low, high = times
    return min(max(math.log(max(seconds, low) / low) / math.log(high / low), 0.0), 1.0)


def time_seconds(times: tuple[float, float], position: float) -> float:
    """The time a ``time_knob`` over ``times`` stands for at ``position``."""
    low, high = times
    return low * (high / low) ** float(position)


def choice(name: str, label: str, options: tuple[str, ...] = ()) -> dict:
    """A choice of the Synth's options for ``name``, then ``options``."""
    return {"name": name, "label": label, "kind": "choice", "range": None, "options": options}


def toggle(name: str, label: str) -> dict:
    """An on/off switch for control ``name``."""
    return {"name": name, "label": label, "kind": "toggle", "range": None}


def mapped(name: str, label: str, pairs: tuple[tuple[str, object], ...]) -> dict:
    """A choice of labels, each standing for a value of Synth control ``name``."""
    control = choice(name, label, tuple(text for text, _value in pairs))
    control["values"] = tuple(value for _text, value in pairs)
    return control


def to_label(control: dict, value) -> str:
    """The label of mapped choice ``control`` for Synth value ``value``: the nearest one."""
    values = control["values"]
    if isinstance(values[0], str):
        index = values.index(value) if value in values else 0
    else:
        number = 0.0 if value is None else float(value)  # a highpass that is off
        index = min(range(len(values)), key=lambda i: abs(values[i] - number))
    return control["options"][index]


def to_value(control: dict, label: str):
    """The Synth value of mapped choice ``control``'s label ``label``."""
    return control["values"][control["options"].index(label)]


# The chorus modes of a "chorus" control, as ``kiln.Chorus`` arguments: the Juno-60's own
# modes (its BBD and filters), I, II and both buttons together, I+II, the fast shallow
# 8 Hz sine (Chorus's docstring; stereo like I and II: the pack's sources disagree on
# whether the original's I+II is mono).
CHORUS: dict[str, dict] = {
    "I": dict(mode="I", rate=0.5, depth=1.0, mix=0.5),
    "II": dict(mode="II", rate=0.8, depth=1.0, mix=0.5),
    "I+II": dict(mode="I+II", rate=8.0, depth=0.13, mix=0.5),
}


def chorus(label: str) -> dict:
    """A choice of the chorus effect: off, or one of the ``CHORUS`` modes."""
    return {
        "name": "chorus",
        "label": label,
        "kind": "chorus",
        "range": None,
        "options": ("off", *CHORUS),
    }


# Footage for an octave control, as the Minimoog and the Juno label their range switches.
FEET = (("32'", -2), ("16'", -1), ("8'", 0), ("4'", 1), ("2'", 2))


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
                [choice("noise_color", "noise color"), choice("osc1_model", "osc 1 model")],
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
                [choice("lfo_shape", "shape"), choice("lfo_mode", "mode")],
                [
                    knob("lfo_rate", "rate Hz", 0.01, 50.0),
                    knob("lfo_delay", "delay s", 0.0, 5.0),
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
                [choice("env_model", "curves")],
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

# Mod routes the classics below lack (unless their layout shows one): pinned off.
_NO_MODS = dict(
    osc2_to_pwm=0.0,
    osc2_to_cutoff=0.0,
    filter_env_to_osc1=0.0,
    filter_env_to_pwm=0.0,
    pitch_env_amount=0.0,
)
_NO_OSC3_MODS = dict(osc3_to_pitch=0.0, osc3_to_cutoff=0.0)


def _adsr(prefix: str) -> list[dict]:
    return [
        knob(f"{prefix}attack", "attack", 0.0, 10.0),
        knob(f"{prefix}decay", "decay", 0.0, 10.0),
        knob(f"{prefix}sustain", "sustain", 0.0, 1.0),
        knob(f"{prefix}release", "release", 0.0, 10.0),
    ]


def _contour(prefix: str) -> list[dict]:
    """A Minimoog contour: attack, decay (the release too) and sustain."""
    decay = knob(f"{prefix}decay", "decay", 0.0, 10.0)
    decay["also"] = (f"{prefix}release",)
    return [
        knob(f"{prefix}attack", "attack", 0.0, 10.0),
        decay,
        knob(f"{prefix}sustain", "sustain", 0.0, 1.0),
    ]


# Minimoog Model D waveform switches (the two pulse widths share Kiln's one width).
_MOOG_WAVES = (("tri", "triangle"), ("tri-saw", "tri_saw"), ("saw", "saw"), ("square", "pulse"))
_MOOG_WAVES_3 = (
    ("tri", "triangle"),
    ("rev saw", "reverse_saw"),
    ("saw", "saw"),
    ("square", "pulse"),
)

MOOG = {
    "columns": [("Controllers & oscillators", 352), ("Mixer & output", 300), ("Modifiers", 360)],
    "sections": [
        {
            "folder": "Controllers",
            "column": 0,
            "rows": [
                [knob("glide", "glide s", 0.0, 2.0), knob("osc3_to_pitch", "osc mod", 0.0, 12.0)],
            ],
        },
        {
            "folder": "Oscillator bank",
            "column": 0,
            "rows": [
                [mapped("osc1_octave", "range 1", FEET)],
                [mapped("osc1_wave", "wave 1", _MOOG_WAVES)],
                [mapped("osc2_octave", "range 2", FEET)],
                [mapped("osc2_wave", "wave 2", _MOOG_WAVES)],
                [mapped("osc3_octave", "range 3", FEET)],
                [mapped("osc3_wave", "wave 3", _MOOG_WAVES_3)],
                [
                    knob("detune", "osc 2 ct", -700.0, 700.0),
                    knob("osc3_detune", "osc 3 ct", -700.0, 700.0),
                    knob("pulse_width", "width", 0.05, 0.95),
                ],
                [toggle("osc3_track", "osc 3 control")],
            ],
        },
        {
            "folder": "Mixer",
            "column": 1,
            "rows": [
                [
                    knob("osc1_level", "osc 1", 0.0, 1.0),
                    knob("osc2_level", "osc 2", 0.0, 1.0),
                    knob("osc3_level", "osc 3", 0.0, 1.0),
                    knob("noise_level", "noise", 0.0, 1.0),
                ],
                [choice("noise_color", "noise type")],
            ],
        },
        {"folder": "Output", "column": 1, "rows": [[knob("volume", "volume", 0.0, 1.0)]]},
        {
            "folder": "Filter",
            "column": 2,
            "rows": [
                [
                    knob("cutoff", "cutoff", 20.0, 12000.0),
                    knob("resonance", "emphasis", 0.0, 1.0),
                    knob("filter_env_amount", "contour", 0.0, 8.0),
                    knob("osc3_to_cutoff", "filter mod", 0.0, 8.0),
                ],
                [
                    mapped(
                        "keytrack",
                        "kbd control",
                        (("off", 0.0), ("1", 1 / 3), ("2", 2 / 3), ("1+2", 1.0)),
                    )
                ],
            ],
        },
        {"folder": "Filter contour", "column": 2, "rows": [_contour("filter_")]},
        {"folder": "Loudness contour", "column": 2, "rows": [_contour("")]},
    ],
    "pins": dict(
        _NO_MODS,
        osc2_to_osc1=0.0,
        polyphony=1,
        filter_type="ladder",
        amp_source="amp",
        sub_level=0.0,
        sync=False,
        highpass=None,
        lfo_to_pitch=0.0,
        lfo_to_cutoff=0.0,
        lfo_to_pwm=0.0,
        unison=1,
    ),
    "scope": 0,
    "spectrum": 1,
    "keyboard": 2,
}

# The Juno-60's HPF positions, Hz (0: off): one CA3080-buffered pole against R66 470k
# parallel R69 33k (Electric Druid, "Highpass filters in synths", Juno-60 section); the
# corners are the SoundForce VCF/VCA 6's (a Juno-60 clone, from its manual), as the
# capacitors are not published (kiln-juno-match juno-60-numbers.md section 3; E-series
# 22, 15 and 6.8 nF would give 235, 344 and 760 Hz).
JUNO_HPF = (("0", 0.0), ("1", 225.0), ("2", 339.0), ("3", 720.0))

JUNO = {
    "columns": [("LFO & DCO", 340), ("HPF & VCF", 340), ("VCA, ENV & chorus", 330)],
    "sections": [
        {"folder": "LFO", "column": 0, "rows": [[knob("lfo_rate", "rate Hz", 0.1, 20.0)]]},
        {
            "folder": "DCO",
            "column": 0,
            "rows": [
                [mapped("osc1_octave", "range", FEET[1:4])],
                [
                    knob("lfo_to_pitch", "LFO", 0.0, 12.0),
                    knob("lfo_to_pwm", "PWM", 0.0, 0.45),
                    knob("sub_level", "sub", 0.0, 1.0),
                    knob("noise_level", "noise", 0.0, 1.0),
                ],
                [
                    mapped(
                        "osc1_wave",
                        "wave",
                        (("pulse", "pulse"), ("saw", "saw"), ("pulse+saw", "saw+pulse")),
                    )
                ],
            ],
        },
        {
            "folder": "HPF",
            "column": 1,
            "rows": [
                [mapped("highpass", "freq", JUNO_HPF)],
            ],
        },
        {
            "folder": "VCF",
            "column": 1,
            "rows": [
                [
                    knob("cutoff", "freq", 20.0, 12000.0),
                    knob("resonance", "res", 0.0, 1.0),
                    knob("filter_env_amount", "env", -8.0, 8.0),
                ],
                [knob("lfo_to_cutoff", "LFO", 0.0, 8.0), knob("keytrack", "kybd", 0.0, 1.0)],
            ],
        },
        {
            "folder": "VCA",
            "column": 2,
            "rows": [
                [mapped("amp_source", "mode", (("env", "filter"), ("gate", "gate")))],
                [knob("volume", "level", 0.0, 1.0)],
            ],
        },
        {
            "folder": "ENV",
            "column": 2,
            "rows": [
                [
                    time_knob("filter_attack", "A", ATTACK_S),  # the Juno-60's 1 ms to 3 s
                    time_knob("filter_decay", "D", DR_S),  # and 2 ms to 12 s
                    knob("filter_sustain", "S", 0.0, 1.0),
                    time_knob("filter_release", "R", DR_S),
                ],
            ],
        },
        {"folder": "Chorus", "column": 2, "rows": [[chorus("chorus")]]},
    ],
    "pins": dict(
        _NO_MODS,
        **_NO_OSC3_MODS,
        osc2_to_osc1=0.0,
        polyphony=6,
        osc2_level=0.0,
        osc3_level=0.0,
        filter_type="ir3109",
        osc1_model="dco",
        env_model="juno",
        lfo_shape="triangle",
        lfo_mode="free",  # one LFO for every voice, running between notes
        sync=False,
        glide=0.0,
        unison=1,
    ),
    "scope": 0,
    "spectrum": 1,
    "keyboard": 2,
}

_PROPHET_A = (("saw", "saw"), ("pulse", "pulse"), ("saw+pulse", "saw+pulse"))
_PROPHET_B = (
    *_PROPHET_A,
    ("tri", "triangle"),
    ("tri+saw", "triangle+saw"),
    ("tri+pulse", "triangle+pulse"),
)

PROPHET = {
    "columns": [("Modulation", 340), ("Oscillators & mixer", 340), ("Filter & envelopes", 340)],
    "sections": [
        {
            "folder": "Poly-Mod",
            "column": 0,
            "rows": [
                [
                    knob("filter_env_to_osc1", "fenv>freqA", 0.0, 48.0),
                    knob("filter_env_to_pwm", "fenv>pwA", 0.0, 0.45),
                ],
                [
                    knob("osc2_to_osc1", "oscB>freqA", 0.0, 48.0),
                    knob("osc2_to_pwm", "oscB>pwA", 0.0, 0.45),
                    knob("osc2_to_cutoff", "oscB>filt", 0.0, 8.0),
                ],
            ],
        },
        {
            "folder": "LFO",
            "column": 0,
            "rows": [
                [
                    mapped(
                        "lfo_shape",
                        "shape",
                        (("saw", "saw"), ("tri", "triangle"), ("square", "square")),
                    )
                ],
                [knob("lfo_rate", "freq Hz", 0.02, 20.0)],
            ],
        },
        {
            "folder": "Wheel-Mod",
            "column": 0,
            "rows": [
                [
                    knob("lfo_to_pitch", "freq", 0.0, 12.0),
                    knob("lfo_to_pwm", "pw", 0.0, 0.45),
                    knob("lfo_to_cutoff", "filter", 0.0, 8.0),
                ],
            ],
        },
        {
            "folder": "Osc A",
            "column": 1,
            "rows": [
                [mapped("osc1_wave", "wave A", _PROPHET_A)],
                [knob("osc1_octave", "freq oct", -2, 2), knob("pulse_width", "pw", 0.05, 0.95)],
                [toggle("sync", "sync")],
            ],
        },
        {
            "folder": "Osc B",
            "column": 1,
            "rows": [
                [mapped("osc2_wave", "wave B", _PROPHET_B)],
                [knob("osc2_octave", "freq oct", -2, 2), knob("detune", "fine ct", -100.0, 100.0)],
            ],
        },
        {
            "folder": "Mixer",
            "column": 1,
            "rows": [
                [
                    knob("osc1_level", "osc A", 0.0, 1.0),
                    knob("osc2_level", "osc B", 0.0, 1.0),
                    knob("noise_level", "noise", 0.0, 1.0),
                ],
            ],
        },
        {
            "folder": "Filter",
            "column": 2,
            "rows": [
                [
                    knob("cutoff", "cutoff", 20.0, 12000.0),
                    knob("resonance", "res", 0.0, 1.0),
                    knob("filter_env_amount", "env amt", 0.0, 8.0),
                ],
                [mapped("keytrack", "keyboard", (("off", 0.0), ("half", 0.5), ("full", 1.0)))],
            ],
        },
        {"folder": "Filter envelope", "column": 2, "rows": [_adsr("filter_")]},
        {"folder": "Amp envelope", "column": 2, "rows": [_adsr("")]},
        {
            "folder": "Glide & unison",
            "column": 2,
            "rows": [
                [knob("glide", "glide s", 0.0, 2.0), knob("volume", "volume", 0.0, 1.0)],
                [mapped("unison", "unison", (("off", 1), ("on", 5)))],
            ],
        },
    ],
    "pins": dict(
        polyphony=5,
        osc3_level=0.0,
        sub_level=0.0,
        filter_type="lp24",
        amp_source="amp",
        highpass=None,
        osc3_to_pitch=0.0,
        osc3_to_cutoff=0.0,
        pitch_env_amount=0.0,
    ),
    "scope": 0,
    "spectrum": 1,
    "keyboard": 2,
}

_OBX_WAVES = (("saw", "saw"), ("pulse", "pulse"), ("saw+pulse", "saw+pulse"))

OBX = {
    "columns": [("Control & oscillators", 340), ("Filter", 330), ("Envelopes", 340)],
    "sections": [
        {
            "folder": "Control",
            "column": 0,
            "rows": [
                [
                    knob("glide", "portamento", 0.0, 2.0),
                    knob("unison_detune", "detune", 0.0, 50.0),
                    knob("volume", "volume", 0.0, 1.0),
                ],
                [mapped("unison", "unison", (("off", 1), ("on", 4)))],
            ],
        },
        {
            "folder": "Oscillators",
            "column": 0,
            "rows": [
                [mapped("osc1_wave", "osc 1", _OBX_WAVES)],
                [mapped("osc2_wave", "osc 2", _OBX_WAVES)],
                [
                    knob("osc1_octave", "osc 1 oct", -2, 2),
                    knob("osc2_octave", "osc 2 oct", -2, 2),
                    knob("detune", "osc 2 ct", -100.0, 100.0),
                ],
                [knob("osc2_to_osc1", "x-mod", 0.0, 48.0), knob("pulse_width", "pw", 0.05, 0.95)],
                [toggle("sync", "sync")],
            ],
        },
        {
            "folder": "Filter",
            "column": 1,
            "rows": [
                [
                    mapped(
                        "filter_type",
                        "mode",
                        (("LP", "lp"), ("BP", "bp"), ("HP", "hp"), ("notch", "notch")),
                    )
                ],
                [
                    knob("cutoff", "freq", 20.0, 12000.0),
                    knob("resonance", "res", 0.0, 1.0),
                    knob("filter_env_amount", "env mod", 0.0, 8.0),
                ],
                [
                    knob("keytrack", "kbd", 0.0, 1.0),
                    knob("lfo_to_cutoff", "lfo", 0.0, 8.0),
                    knob("lfo_rate", "rate Hz", 0.1, 20.0),
                ],
            ],
        },
        {"folder": "Filter envelope", "column": 2, "rows": [_adsr("filter_")]},
        {"folder": "Amp envelope", "column": 2, "rows": [_adsr("")]},
    ],
    "pins": dict(
        _NO_MODS,
        **_NO_OSC3_MODS,
        polyphony=8,
        osc3_level=0.0,
        sub_level=0.0,
        noise_level=0.0,
        osc1_level=1.0,
        osc2_level=1.0,
        amp_source="amp",
        highpass=None,
    ),
    "scope": 0,
    "spectrum": 1,
    "keyboard": 2,
}

LAYOUTS: dict[str, dict] = {"all": ALL, "moog": MOOG, "juno": JUNO, "prophet": PROPHET, "obx": OBX}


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
