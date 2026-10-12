"""Kiln: shape ideas in code, fire them into art. Creative coding for Python.

The API follows openFrameworks, renamed to Python style, and the module is the
namespace: ``ofDrawCircle`` is ``kiln.circle`` and ``ofBaseApp`` is ``kiln.App``.
"""

# The package version, read by hatch for the distribution's metadata.
__version__ = "0.1.0"

from typing import TYPE_CHECKING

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
    begin_shape,
    bezier,
    bezier_vertex,
    circle,
    circles,
    clear,
    clear_alpha,
    current_matrix,
    current_style,
    curve,
    curve_resolution,
    curve_vertex,
    disable_alpha_blending,
    disable_blend_mode,
    draw_bitmap_string,
    draw_bitmap_string_highlight,
    draw_ellipse,
    draw_ellipses,
    draw_rect_rounded,
    draw_rect_rounded_corners,
    enable_alpha_blending,
    enable_blend_mode,
    end_shape,
    fill,
    get_rect_mode,
    line,
    lines,
    next_contour,
    no_fill,
    no_stroke,
    pop_matrix,
    pop_style,
    push_matrix,
    push_style,
    rect,
    rect_mode,
    rects,
    reset_matrix,
    rotate,
    scale,
    set_color,
    set_hex_color,
    set_line_width,
    set_stroke_color,
    set_style,
    translate,
    triangle,
    vertex,
    vertices,
    winding,
)
from kiln.graphics.fbo import Fbo
from kiln.graphics.image import Image, save_screen
from kiln.graphics.mesh import Mesh, PrimitiveMode
from kiln.graphics.shader import Shader, ShaderError
from kiln.graphics.style import BlendMode, PolyWindingMode, RectMode, Style
from kiln.graphics.texture import Texture, TextureFilter, TextureFormat, TextureWrap
from kiln.graphics.truetype import Font, Rect
from kiln.graphics.vbo import BufferUsage, Vbo
from kiln.gui import Gui, Parameter
from kiln.math import (
    clamp,
    deg_to_rad,
    dist,
    dist_squared,
    in_range,
    is_power_of_two,
    lerp,
    map,
    next_power_of_two,
    noise,
    normalize,
    rad_to_deg,
    random,
    random_gaussian,
    random_seed,
    random_uniform,
    sign,
    signed_noise,
    wrap,
)
from kiln.utils import call_soon, clock, exit, window

__all__ = [
    "App",
    "BlendMode",
    "BufferUsage",
    "Color",
    "DropInfo",
    "Fbo",
    "Font",
    "Gui",
    "Image",
    "Key",
    "KeyEvent",
    "Mesh",
    "MouseButton",
    "MouseEvent",
    "Parameter",
    "PolyWindingMode",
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
    "Vbo",
    "apply_matrix",
    "background",
    "begin_shape",
    "bezier",
    "bezier_vertex",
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
    "deg_to_rad",
    "disable_alpha_blending",
    "disable_blend_mode",
    "dist",
    "dist_squared",
    "draw_bitmap_string",
    "draw_bitmap_string_highlight",
    "draw_ellipse",
    "draw_ellipses",
    "draw_rect_rounded",
    "draw_rect_rounded_corners",
    "enable_alpha_blending",
    "enable_blend_mode",
    "end_shape",
    "exit",
    "fill",
    "get_rect_mode",
    "in_range",
    "is_power_of_two",
    "keys",
    "lerp",
    "line",
    "lines",
    "map",
    "mouse",
    "next_contour",
    "next_power_of_two",
    "no_fill",
    "no_stroke",
    "noise",
    "normalize",
    "pop_matrix",
    "pop_style",
    "push_matrix",
    "push_style",
    "rad_to_deg",
    "random",
    "random_gaussian",
    "random_seed",
    "random_uniform",
    "rect",
    "rect_mode",
    "rects",
    "reset_matrix",
    "rotate",
    "run",
    "save_screen",
    "scale",
    "set_color",
    "set_hex_color",
    "set_line_width",
    "set_stroke_color",
    "set_style",
    "sign",
    "signed_noise",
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
        Sequencer,  # noqa: F401
        Sfx,  # noqa: F401
        Snare,  # noqa: F401
        SoundStream,  # noqa: F401
        Synth,  # noqa: F401
        Tom,  # noqa: F401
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

_SOUND_NAMES = (
    "Clap",
    "Cowbell",
    "Cymbal",
    "HiHat",
    "Instrument",
    "Kick",
    "Pluck",
    "Rimshot",
    "Sequencer",
    "Sfx",
    "Snare",
    "SoundStream",
    "Synth",
    "Tom",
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
    raise AttributeError(f"module 'kiln' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_SOUND_NAMES, *_EFFECT_NAMES, "sound"})
