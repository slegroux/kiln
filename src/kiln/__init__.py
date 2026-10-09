"""Kiln: an openFrameworks-style creative-coding framework for Python.

The module is the namespace: ``ofDrawCircle`` is ``kiln.draw_circle`` and
``ofBaseApp`` is ``kiln.App``.
"""

from kiln.app import App, run
from kiln.graphics import (
    background,
    disable_blend_mode,
    draw_circle,
    enable_blend_mode,
    fill,
    get_current_matrix,
    get_style,
    load_identity_matrix,
    load_matrix,
    mult_matrix,
    no_fill,
    pop_matrix,
    pop_style,
    push_matrix,
    push_style,
    rotate_deg,
    rotate_rad,
    rotate_z_deg,
    rotate_z_rad,
    scale,
    set_color,
    set_line_width,
    set_style,
    translate,
)
from kiln.graphics.style import BlendMode, Style

__all__ = [
    "App",
    "BlendMode",
    "Style",
    "background",
    "disable_blend_mode",
    "draw_circle",
    "enable_blend_mode",
    "fill",
    "get_current_matrix",
    "get_style",
    "load_identity_matrix",
    "load_matrix",
    "mult_matrix",
    "no_fill",
    "pop_matrix",
    "pop_style",
    "push_matrix",
    "push_style",
    "rotate_deg",
    "rotate_rad",
    "rotate_z_deg",
    "rotate_z_rad",
    "run",
    "scale",
    "set_color",
    "set_line_width",
    "set_style",
    "translate",
]
