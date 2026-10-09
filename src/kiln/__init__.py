"""Kiln: an openFrameworks-style creative-coding framework for Python.

The module is the namespace: ``ofDrawCircle`` is ``kiln.draw_circle`` and
``ofBaseApp`` is ``kiln.App``.
"""

from kiln.app import App, run
from kiln.graphics import (
    background,
    disable_blend_mode,
    draw_circle,
    draw_ellipse,
    draw_line,
    draw_rect_rounded,
    draw_rect_rounded_corners,
    draw_rectangle,
    draw_triangle,
    enable_blend_mode,
    fill,
    get_rect_mode,
    no_fill,
    set_circle_resolution,
    set_color,
    set_curve_resolution,
    set_line_width,
    set_rect_mode,
)
from kiln.graphics.style import BlendMode, RectMode

__all__ = [
    "App",
    "BlendMode",
    "RectMode",
    "background",
    "disable_blend_mode",
    "draw_circle",
    "draw_ellipse",
    "draw_line",
    "draw_rect_rounded",
    "draw_rect_rounded_corners",
    "draw_rectangle",
    "draw_triangle",
    "enable_blend_mode",
    "fill",
    "get_rect_mode",
    "no_fill",
    "run",
    "set_circle_resolution",
    "set_color",
    "set_curve_resolution",
    "set_line_width",
    "set_rect_mode",
]
