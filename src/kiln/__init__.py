"""Kiln: shape ideas in code, fire them into art. Creative coding for Python.

The API follows openFrameworks, renamed to Python style, and the module is the
namespace: ``ofDrawCircle`` is ``kiln.draw_circle`` and ``ofBaseApp`` is ``kiln.App``.
"""

# The package version, read by hatch for the distribution's metadata.
__version__ = "0.1.0"

from typing import TYPE_CHECKING

from kiln.app import App, run
from kiln.color import Color
from kiln.events import (
    DragInfo,
    Key,
    KeyEvent,
    MouseButton,
    MouseEvent,
    get_key_pressed,
    get_mouse_pressed,
    get_mouse_x,
    get_mouse_y,
    get_previous_mouse_x,
    get_previous_mouse_y,
    set_escape_quits_app,
)
from kiln.graphics import (
    background,
    begin_shape,
    bezier_vertex,
    clear,
    clear_alpha,
    curve_vertex,
    disable_alpha_blending,
    disable_blend_mode,
    draw_bezier,
    draw_bitmap_string,
    draw_bitmap_string_highlight,
    draw_circle,
    draw_circles,
    draw_curve,
    draw_ellipse,
    draw_ellipses,
    draw_line,
    draw_lines,
    draw_rect_rounded,
    draw_rect_rounded_corners,
    draw_rectangle,
    draw_rectangles,
    draw_triangle,
    enable_alpha_blending,
    enable_blend_mode,
    end_shape,
    fill,
    get_background_auto,
    get_background_color,
    get_current_matrix,
    get_rect_mode,
    get_style,
    load_identity_matrix,
    load_matrix,
    mult_matrix,
    next_contour,
    no_fill,
    no_stroke,
    pop_matrix,
    pop_style,
    push_matrix,
    push_style,
    rotate_deg,
    rotate_rad,
    rotate_z_deg,
    rotate_z_rad,
    scale,
    set_background_auto,
    set_background_color,
    set_circle_resolution,
    set_color,
    set_curve_resolution,
    set_hex_color,
    set_line_width,
    set_poly_mode,
    set_rect_mode,
    set_stroke_color,
    set_style,
    translate,
    vertex,
    vertices,
)
from kiln.graphics.fbo import Fbo
from kiln.graphics.image import Image, save_screen
from kiln.graphics.mesh import Mesh, PrimitiveMode
from kiln.graphics.shader import Shader, ShaderError
from kiln.graphics.style import BlendMode, PolyWindingMode, RectMode, Style
from kiln.graphics.texture import Texture, TextureFilter, TextureFormat, TextureWrap
from kiln.graphics.truetype import Rectangle, TrueTypeFont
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
    next_pow2,
    noise,
    normalize,
    rad_to_deg,
    random,
    random_gaussian,
    random_uniform,
    seed_random,
    sign,
    signed_noise,
    wrap,
)
from kiln.utils import (
    call_soon,
    exit,
    fixed_steps,
    get_elapsed_time,
    get_elapsed_time_millis,
    get_frame_num,
    get_frame_rate,
    get_height,
    get_last_frame_time,
    get_width,
    get_window_size,
    reset_elapsed_time_counter,
    set_frame_rate,
    set_fullscreen,
    set_vertical_sync,
    set_window_title,
    toggle_fullscreen,
)

__all__ = [
    "App",
    "BlendMode",
    "BufferUsage",
    "Color",
    "DragInfo",
    "Fbo",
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
    "RectMode",
    "Rectangle",
    "Shader",
    "ShaderError",
    "Style",
    "Texture",
    "TextureFilter",
    "TextureFormat",
    "TextureWrap",
    "TrueTypeFont",
    "Vbo",
    "background",
    "begin_shape",
    "bezier_vertex",
    "clamp",
    "clear",
    "clear_alpha",
    "curve_vertex",
    "deg_to_rad",
    "disable_alpha_blending",
    "disable_blend_mode",
    "dist",
    "dist_squared",
    "draw_bezier",
    "draw_bitmap_string",
    "draw_bitmap_string_highlight",
    "draw_circle",
    "draw_circles",
    "draw_curve",
    "draw_ellipse",
    "draw_ellipses",
    "draw_line",
    "draw_lines",
    "draw_rect_rounded",
    "draw_rect_rounded_corners",
    "draw_rectangle",
    "draw_rectangles",
    "draw_triangle",
    "enable_alpha_blending",
    "enable_blend_mode",
    "end_shape",
    "call_soon",
    "exit",
    "fixed_steps",
    "fill",
    "get_background_auto",
    "get_background_color",
    "get_current_matrix",
    "get_elapsed_time",
    "get_elapsed_time_millis",
    "get_frame_num",
    "get_frame_rate",
    "get_height",
    "get_key_pressed",
    "get_last_frame_time",
    "get_mouse_pressed",
    "get_mouse_x",
    "get_mouse_y",
    "get_previous_mouse_x",
    "get_previous_mouse_y",
    "get_rect_mode",
    "get_style",
    "get_width",
    "get_window_size",
    "in_range",
    "is_power_of_two",
    "lerp",
    "load_identity_matrix",
    "load_matrix",
    "map",
    "mult_matrix",
    "next_contour",
    "next_pow2",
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
    "random_uniform",
    "reset_elapsed_time_counter",
    "rotate_deg",
    "rotate_rad",
    "rotate_z_deg",
    "rotate_z_rad",
    "run",
    "save_screen",
    "scale",
    "seed_random",
    "set_background_auto",
    "set_background_color",
    "set_circle_resolution",
    "set_color",
    "set_curve_resolution",
    "set_escape_quits_app",
    "set_frame_rate",
    "set_fullscreen",
    "set_hex_color",
    "set_line_width",
    "set_poly_mode",
    "set_rect_mode",
    "set_stroke_color",
    "set_style",
    "set_vertical_sync",
    "set_window_title",
    "sign",
    "signed_noise",
    "toggle_fullscreen",
    "translate",
    "vertex",
    "vertices",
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
    from kiln.sound.analysis import get_level, get_spectrum, get_waveform  # noqa: F401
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
    )
    from kiln.sound.stream import get_sound_volume, set_sound_volume  # noqa: F401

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
)
_FUNCTION_MODULES = {
    "get_level": "kiln.sound.analysis",
    "get_spectrum": "kiln.sound.analysis",
    "get_waveform": "kiln.sound.analysis",
    "get_sound_volume": "kiln.sound.stream",
    "set_sound_volume": "kiln.sound.stream",
}


def __getattr__(name: str):
    if name in _SOUND_NAMES or name in _EFFECT_NAMES or name == "sound":
        import importlib

        sound = importlib.import_module("kiln.sound")
        return sound if name == "sound" else getattr(sound, name)
    if name in _FUNCTION_MODULES:
        import importlib

        return getattr(importlib.import_module(_FUNCTION_MODULES[name]), name)
    raise AttributeError(f"module 'kiln' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_SOUND_NAMES, *_EFFECT_NAMES, *_FUNCTION_MODULES, "sound"})
