"""Kiln: an openFrameworks-style creative-coding framework for Python.

The module is the namespace: ``ofDrawCircle`` is ``kiln.draw_circle`` and
``ofBaseApp`` is ``kiln.App``.
"""

from kiln.app import App, run
from kiln.graphics import background

__all__ = ["App", "background", "run"]
