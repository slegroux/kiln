"""Kiln: shape ideas in code, fire them into art. Creative coding for Python.

The module is the namespace: ``kiln.circle``, ``kiln.App``, ``kiln.mouse``. The naming
rules are on the docs' Naming page. ``llms.txt``, beside this file, is the guide for coding agents:
the shape of a sketch, how to look at what it drew, the calls and the mistakes to avoid.
"""

# The package version, read by hatch for the distribution's metadata.
__version__ = "0.5.0"

import os as _os

# KILN_TYPECHECK=1 checks every call into Kiln against its annotations, with beartype (the
# tests run this way); true, yes and on work too, in any case. It costs time on every call, so
# it is off unless asked for (0, false, no, off or empty). It must run before the submodules
# below are imported: beartype checks the modules imported after.
if _os.environ.get("KILN_TYPECHECK", "").strip().lower() in ("1", "true", "yes", "on"):
    import numbers as _numbers
    from typing import ForwardRef as _ForwardRef
    from typing import Union as _Union

    from kiln import _modes  # before the hook: it holds only the modes' base and names

    try:
        import numpy as _np
        import numpy.typing as _npt
        from beartype import BeartypeConf as _BeartypeConf
        from beartype import FrozenDict as _FrozenDict
        from beartype.claw import beartype_this_package as _beartype_this_package
    except ImportError as _error:
        raise ImportError(
            "KILN_TYPECHECK=1 checks Kiln's types with beartype, which is not installed: "
            "pip install beartype (or set KILN_TYPECHECK=0)"
        ) from _error
    _parameter = _ForwardRef("kiln.parameter.Parameter")  # imported when first checked
    _beartype_this_package(
        conf=_BeartypeConf(
            hint_overrides=_FrozenDict(
                {
                    # A number is any real number, numpy's included (an int is a float, as
                    # type checkers read annotations, and so is a numpy float32).
                    # A number Parameter reads as its number (``kiln.circle(x, y, radius)``).
                    # The check passes any Parameter, a toggle's or a choice's too: which
                    # kind it is depends on its value, which a type hint can't see.
                    float: _Union[float, _numbers.Real, _parameter],  # noqa: UP007
                    int: _Union[int, _numbers.Integral, _parameter],  # noqa: UP007
                    # beartype 0.22 can't read numpy 2's NDArray[...] aliases: check them
                    # as arrays.
                    _npt.NDArray: _np.ndarray,
                    _npt.NDArray[_np.number]: _np.ndarray,
                    # Anything numpy.asarray takes; beartype can't check numpy's nested
                    # sequence protocol, and Kiln checks the shape itself.
                    _npt.ArrayLike: object,
                    # A mode's name: its enum's lookup checks it (see kiln/_modes.py).
                    **dict.fromkeys(_modes.VALUE_ALIASES, str),
                }
            ),
            # The Numba-compiled modules: beartype's wrappers would be compiled with them.
            claw_skip_package_names=(
                "kiln.graphics._cutout_kernels",
                "kiln.sound._atomics",
                "kiln.sound._engine",
                "kiln.sound._events",
                "kiln.sound._fntable",
                "kiln.sound._kernel",
                "kiln.sound.analysis",
                "kiln.sound.dsp",
                "kiln.sound.fxc",
            ),
        )
    )

from typing import TYPE_CHECKING

from kiln._film import film
from kiln.app import App, run
from kiln.color import Color
from kiln.events import (
    DropInfo,
    Key,
    KeyEvent,
    MouseButton,
    MouseEvent,
    keys,
    mouse,
)
from kiln.graphics import (
    apply_matrix,
    background,
    bezier,
    bezier_vertex,
    blend,
    box,
    boxes,
    circle,
    circles,
    clear,
    clear_alpha,
    current_matrix,
    current_style,
    curve,
    curve_resolution,
    curve_vertex,
    cutout,
    cylinder,
    ellipse,
    ellipses,
    environment,
    fill,
    images,
    light,
    line,
    lines,
    material,
    next_contour,
    plane,
    rect,
    rect_mode,
    rects,
    reset_matrix,
    rotate,
    scale,
    shape,
    sphere,
    spheres,
    stroke,
    style,
    text,
    tint,
    transform,
    translate,
    triangle,
    vertex,
    vertices,
    winding,
)
from kiln.graphics._style import Blend, RectMode, Style, Winding
from kiln.graphics.camera import Camera
from kiln.graphics.fbo import Fbo
from kiln.graphics.image import Image, save_screen
from kiln.graphics.mesh import Mesh, PrimitiveMode
from kiln.graphics.model import Model
from kiln.graphics.nca import NCA, NCAModel
from kiln.graphics.post import Bloom, Trails
from kiln.graphics.shader import Shader, ShaderError
from kiln.graphics.texture import Texture, TextureFilter, TextureFormat, TextureWrap
from kiln.graphics.truetype import Font, Rect
from kiln.graphics.vbo import BufferUsage, Vbo
from kiln.gui import Gui, Parameter
from kiln.math import (
    clamp,
    dist,
    dist_squared,
    in_range,
    is_power_of_two,
    lerp,
    map,
    next_power_of_two,
    noise,
    normalize,
    random,
    random_gaussian,
    random_seed,
    sign,
    signed_noise,
    wrap,
)
from kiln.motion import Motion
from kiln.utils import call_soon, clock, exit, window
from kiln.video import Video, Webcam

__all__ = [
    "NCA",
    "App",
    "Blend",
    "Bloom",
    "BufferUsage",
    "Camera",
    "Color",
    "DropInfo",
    "Fbo",
    "Font",
    "Gui",
    "Image",
    "Key",
    "KeyEvent",
    "Mesh",
    "Model",
    "Motion",
    "MouseButton",
    "MouseEvent",
    "NCAModel",
    "Parameter",
    "PrimitiveMode",
    "Rect",
    "RectMode",
    "Shader",
    "ShaderError",
    "Style",
    "Texture",
    "TextureFilter",
    "TextureFormat",
    "TextureWrap",
    "Trails",
    "Vbo",
    "Video",
    "Webcam",
    "Winding",
    "apply_matrix",
    "background",
    "bezier",
    "bezier_vertex",
    "blend",
    "box",
    "boxes",
    "call_soon",
    "circle",
    "circles",
    "clamp",
    "clear",
    "clear_alpha",
    "clock",
    "current_matrix",
    "current_style",
    "curve",
    "curve_resolution",
    "curve_vertex",
    "cutout",
    "cylinder",
    "dist",
    "dist_squared",
    "ellipse",
    "ellipses",
    "environment",
    "exit",
    "fill",
    "film",
    "images",
    "in_range",
    "is_power_of_two",
    "keys",
    "lerp",
    "light",
    "line",
    "lines",
    "map",
    "material",
    "mouse",
    "next_contour",
    "next_power_of_two",
    "noise",
    "normalize",
    "plane",
    "random",
    "random_gaussian",
    "random_seed",
    "rect",
    "rect_mode",
    "rects",
    "reset_matrix",
    "rotate",
    "run",
    "save_screen",
    "scale",
    "shape",
    "sign",
    "signed_noise",
    "sphere",
    "spheres",
    "stroke",
    "style",
    "text",
    "tint",
    "transform",
    "translate",
    "triangle",
    "vertex",
    "vertices",
    "winding",
    "window",
    "wrap",
]

# Sound names are not in __all__ (a star import would load Numba); they resolve through
# __getattr__ and are listed by __dir__.
# Sound loads on first use: `import kiln` imports neither Numba nor PortAudio.
# (The TYPE_CHECKING import is for type checkers and the API reference only.)
if TYPE_CHECKING:
    from kiln.sound import (
        Clap,  # noqa: F401
        Cowbell,  # noqa: F401
        Cymbal,  # noqa: F401
        HiHat,  # noqa: F401
        Instrument,  # noqa: F401
        Kick,  # noqa: F401
        Pluck,  # noqa: F401
        Rimshot,  # noqa: F401
        Sample,  # noqa: F401
        Sequencer,  # noqa: F401
        Sfx,  # noqa: F401
        Snare,  # noqa: F401
        SoundStream,  # noqa: F401
        Synth,  # noqa: F401
        Tom,  # noqa: F401
        note_to_freq,  # noqa: F401
    )
    from kiln.sound.effects import (
        Bitcrush,  # noqa: F401
        Chorus,  # noqa: F401
        Delay,  # noqa: F401
        Drive,  # noqa: F401
        Effect,  # noqa: F401
        Flanger,  # noqa: F401
        Limiter,  # noqa: F401
        Master,  # noqa: F401
        Phaser,  # noqa: F401
        Reverb,  # noqa: F401
        master,  # noqa: F401
        mic,  # noqa: F401
    )

# MIDI names are not in __all__ either; they resolve through __getattr__, so `import kiln`
# never loads python-rtmidi (kiln.midi imports it when a port is listed or opened).
if TYPE_CHECKING:
    from kiln.midi import (
        MidiClock,  # noqa: F401
        MidiInput,  # noqa: F401
        MidiMessage,  # noqa: F401
        MidiOutput,  # noqa: F401
    )

# OSC names, and the `kiln.osc`, `kiln.live` and `kiln.react` modules themselves, resolve through
# __getattr__ as well: `import kiln` never loads kiln.osc (and so its sockets and threads) until
# one is used.
if TYPE_CHECKING:
    from kiln.osc import (
        OscBundle,  # noqa: F401
        OscMessage,  # noqa: F401
        OscReceiver,  # noqa: F401
        OscSender,  # noqa: F401
    )

# SynthPanel resolves through __getattr__ too: it edits a kiln.Synth, so it loads kiln.sound.
if TYPE_CHECKING:
    from kiln.gui.synth_panel import SynthPanel  # noqa: F401

# kiln.show, sweep, listen and launch use worker processes, so kiln.notebook loads on first use.
if TYPE_CHECKING:
    from kiln.notebook import launch, listen, show, sweep  # noqa: F401

_GUI_NAMES = ("SynthPanel",)
_NOTEBOOK_NAMES = ("launch", "listen", "show", "sweep")
_MIDI_NAMES = ("MidiClock", "MidiInput", "MidiMessage", "MidiOutput")
_OSC_NAMES = ("OscBundle", "OscMessage", "OscReceiver", "OscSender")
_SOUND_NAMES = (
    "Clap",
    "Cowbell",
    "Cymbal",
    "HiHat",
    "Instrument",
    "Kick",
    "Pluck",
    "Rimshot",
    "Sample",
    "Sequencer",
    "Sfx",
    "Snare",
    "SoundStream",
    "Synth",
    "Tom",
    "note_to_freq",
)
_EFFECT_NAMES = (
    "Bitcrush",
    "Chorus",
    "Delay",
    "Drive",
    "Effect",
    "Flanger",
    "Limiter",
    "Master",
    "Phaser",
    "Reverb",
    "master",
    "mic",
)


def __getattr__(name: str):
    if name in _SOUND_NAMES or name in _EFFECT_NAMES or name == "sound":
        import importlib

        sound = importlib.import_module("kiln.sound")
        return sound if name == "sound" else getattr(sound, name)
    if name in _MIDI_NAMES:
        from kiln import midi

        return getattr(midi, name)
    if name in _OSC_NAMES or name == "osc":
        import importlib

        osc = importlib.import_module("kiln.osc")
        return osc if name == "osc" else getattr(osc, name)
    if name in ("live", "react"):
        import importlib

        return importlib.import_module(f"kiln.{name}")
    if name in _GUI_NAMES:
        from kiln.gui import synth_panel

        return getattr(synth_panel, name)
    if name in _NOTEBOOK_NAMES:
        from kiln import notebook

        return getattr(notebook, name)
    from kiln._hints import missing  # not `from kiln import _hints`, which would ask here first

    raise AttributeError(missing(name, __dir__()))


def __dir__() -> list[str]:
    return sorted(
        {
            *globals(),
            *_GUI_NAMES,
            *_MIDI_NAMES,
            *_OSC_NAMES,
            "osc",
            "live",
            "react",
            *_NOTEBOOK_NAMES,
            *_SOUND_NAMES,
            *_EFFECT_NAMES,
            "sound",
        }
    )
