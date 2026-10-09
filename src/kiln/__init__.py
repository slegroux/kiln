"""Kiln: an openFrameworks-style creative-coding framework for Python.

The module is the namespace: ``ofDrawCircle`` is ``kiln.draw_circle`` and
``ofBaseApp`` is ``kiln.App``.
"""

from kiln.app import App, run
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
    disable_blend_mode,
    draw_circle,
    enable_blend_mode,
    fill,
    no_fill,
    set_color,
    set_line_width,
)
from kiln.graphics.style import BlendMode

__all__ = [
    "App",
    "BlendMode",
    "background",
    "disable_blend_mode",
    "draw_circle",
    "enable_blend_mode",
    "fill",
    "no_fill",
    "run",
    "DragInfo",
    "Key",
    "KeyEvent",
    "MouseButton",
    "MouseEvent",
    "get_key_pressed",
    "get_mouse_pressed",
    "get_mouse_x",
    "get_mouse_y",
    "get_previous_mouse_x",
    "get_previous_mouse_y",
    "set_escape_quits_app",
    "set_color",
    "set_line_width",
]
