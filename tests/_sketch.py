"""The sketch harness the rendering tests share: an App that runs a function, and ``render``.

A plain module beside ``_overload``: conftest sets ``KILN_TYPECHECK`` before anything imports
kiln, so this loads kiln only after it. Each test file keeps its own size and background by
binding them: ``render = functools.partial(render, size=(128, 128), bg=(0, 0, 0))``.
"""

from collections.abc import Callable

import numpy as np

import kiln
from kiln import _state
from kiln.testing import render_frames


class Sketch(kiln.App):
    """Calls ``fn(app)`` inside draw on a ``bg`` background, after ``setup`` and ``update``.

    ``renderer`` is the frame's renderer, for tests that read its batches.
    """

    def __init__(
        self,
        fn: Callable,
        setup: Callable | None = None,
        update: Callable | None = None,
        bg=0,
    ):
        self.fn, self._setup, self._update = fn, setup, update
        self.bg = bg if isinstance(bg, tuple) else (bg,)
        self.renderer = None

    def setup(self):
        if self._setup:
            self._setup(self)

    def update(self):
        if self._update:
            self._update(self)

    def draw(self):
        kiln.background(*self.bg)
        self.renderer = _state.renderer
        self.call()

    def call(self):
        self.fn(self)


class DrawSketch(Sketch):
    """A Sketch whose ``fn`` takes no argument: ``fn()``."""

    def call(self):
        self.fn()


def render_app(
    fn, setup=None, size=(64, 64), frames=1, *, update=None, bg=0, sketch=Sketch, **kwargs
):
    """Runs ``sketch(fn, setup, update, bg)`` and returns ``(pixels, app)``."""
    app = sketch(fn, setup, update, bg)
    return render_frames(app, frames=frames, size=size, **kwargs), app


def render(*args, **kwargs) -> np.ndarray:
    """``render_app`` that returns only the pixels."""
    return render_app(*args, **kwargs)[0]


def rgb(pixels, x, y):
    """The (r, g, b) of one pixel, as ints."""
    return tuple(int(c) for c in pixels[y, x, :3])


def run_events(app, events, *, size, frames=None, **kwargs):
    """Renders ``app`` for ``frames`` (default: two past the last event) with ``events`` scripted."""
    frames = frames or max(f for f, *_ in events) + 2
    return render_frames(app, frames=frames, size=size, events=events, **kwargs)
