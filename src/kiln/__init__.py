"""Kiln: an openFrameworks-style creative-coding framework for Python.

The module is the namespace: ``ofDrawCircle`` is ``kiln.draw_circle`` and
``ofBaseApp`` is ``kiln.App``.
"""

from kiln.app import App, run
from kiln.graphics import (
    background,
    draw_circle,
    fill,
    no_fill,
    set_color,
    set_line_width,
)
from kiln.graphics.style import BlendMode, Style

__all__ = [
    "App",
    "BlendMode",
    "Style",
    "background",
    "draw_circle",
    "fill",
    "no_fill",
    "run",
    "set_color",
    "set_line_width",
]
