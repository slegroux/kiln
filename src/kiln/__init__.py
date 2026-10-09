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
    "set_color",
    "set_line_width",
]
