"""Docs helpers: render a Kiln sketch offscreen and show it inline.

Used by the executed code cells in the tutorials, so each cell stays short:

    from _render import show
    show(draw_fn)                 # one frame as a PNG
    show_gif(MyApp(), frames=60)  # an animation as a GIF
"""

import base64
import io

import numpy as np
from IPython.display import HTML, Image, display
from PIL import Image as PILImage

import kiln
from kiln import _state
from kiln.testing import render_frames


class _DrawApp(kiln.App):
    """Wraps a plain draw function in an App."""

    def __init__(self, draw_fn):
        self._draw_fn = draw_fn

    def draw(self):
        self._draw_fn()


class _Recorder(kiln.App):
    """Forwards every call to ``app`` and snapshots the previous frame in update().

    ``render_frames`` only returns the last frame. At the start of update() the
    offscreen target still holds the frame drawn just before, so reading it there
    captures frames 0..n-2; render_frames' return value supplies frame n-1.
    """

    def __init__(self, app):
        self._app = app
        self.frames: list[np.ndarray] = []
        self._seen = 0

    def setup(self):
        self._app.setup()

    def update(self):
        if self._seen > 0:
            self.frames.append(_state.renderer.read_pixels())
        self._seen += 1
        self._app.update()

    def draw(self):
        self._app.draw()

    def exit(self):
        self._app.exit()


def _as_app(app_or_draw_fn):
    return app_or_draw_fn if isinstance(app_or_draw_fn, kiln.App) else _DrawApp(app_or_draw_fn)


def _png(pixels: np.ndarray) -> bytes:
    buf = io.BytesIO()
    PILImage.fromarray(pixels, "RGBA").save(buf, format="PNG")
    return buf.getvalue()


def show(app_or_draw_fn, frames: int = 1, size: tuple[int, int] = (400, 300)) -> None:
    """Renders an App (or a plain draw function) and displays the last frame as a PNG."""
    pixels = render_frames(_as_app(app_or_draw_fn), frames=frames, size=size)
    display(Image(data=_png(pixels), format="png", width=size[0]))


def show_gif(
    app_or_draw_fn, frames: int = 60, size: tuple[int, int] = (400, 300), fps: int = 30
) -> None:
    """Renders ``frames`` frames of an App and displays them as an animated GIF."""
    recorder = _Recorder(_as_app(app_or_draw_fn))
    last = render_frames(recorder, frames=frames, size=size)
    images = [PILImage.fromarray(f, "RGBA").convert("RGB") for f in [*recorder.frames, last]]
    buf = io.BytesIO()
    images[0].save(
        buf, format="GIF", save_all=True, append_images=images[1:], duration=1000 // fps, loop=0
    )
    # Jupyter has no image/gif output type, so embed the GIF in an HTML <img>.
    data = base64.b64encode(buf.getvalue()).decode()
    display(HTML(f'<img src="data:image/gif;base64,{data}" width="{size[0]}" alt="animation">'))
