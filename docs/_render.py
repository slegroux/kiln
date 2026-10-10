"""Docs helpers: render a Kiln sketch offscreen and show it inline.

Used by the executed code cells in the tutorials, so each cell stays short:

    from _render import show
    show(draw_fn)                 # one frame as a PNG
    show_gif(MyApp(), frames=60)  # an animation as a GIF

A page can make its GIFs light with one call in its hidden setup cell,
``compact_gifs("page-name")``: fewer frames, one shared palette, and each GIF
written to ``media/`` next to the page instead of inlined into it.
"""

import base64
import io
import os
from pathlib import Path

import numpy as np
from IPython.display import HTML, Image, display
from PIL import Image as PILImage

import kiln
from kiln.testing import render_frames

# show_gif's settings for the page being rendered (one kernel per page).
# The defaults are those of the pages written before compact_gifs.
_gifs = {"frames": 60, "fps": 30, "colors": None, "page": None, "count": 0}


class _DrawApp(kiln.App):
    """Wraps a plain draw function in an App."""

    def __init__(self, draw_fn):
        self._draw_fn = draw_fn

    def draw(self):
        self._draw_fn()


def _as_app(app_or_draw_fn):
    return app_or_draw_fn if isinstance(app_or_draw_fn, kiln.App) else _DrawApp(app_or_draw_fn)


def _png(pixels: np.ndarray) -> bytes:
    buf = io.BytesIO()
    PILImage.fromarray(pixels, "RGBA").save(buf, format="PNG")
    return buf.getvalue()


def show(
    app_or_draw_fn,
    frames: int = 1,
    size: tuple[int, int] = (400, 300),
    events=(),
    pixel_ratio: float = 1.0,
) -> None:
    """Renders an App (or a plain draw function) and displays the last frame as a PNG.

    ``events`` scripts input, as in ``kiln.testing.render_frames``. ``pixel_ratio=2`` renders
    at Retina density and displays at ``size``, for pages where detail matters (images).
    """
    pixels = render_frames(
        _as_app(app_or_draw_fn), frames=frames, size=size, events=events, pixel_ratio=pixel_ratio
    )
    display(Image(data=_png(pixels), format="png", width=size[0]))


def compact_gifs(page: str, frames: int = 30, fps: int = 15, colors: int = 96) -> None:
    """Makes this page's GIFs light: call it once, in the page's hidden setup cell.

    From then on ``show_gif`` defaults to ``frames`` frames at ``fps`` (2 seconds;
    a sketch that animates with real time should ``kiln.set_frame_rate(fps)``),
    quantises every frame to one shared palette of ``colors`` colours, and writes
    the GIF to ``media/<page>-<n>.gif`` next to the page (the n-th GIF of the page),
    which Quarto copies with the site. Commit those files with the page's freeze.
    """
    _gifs.update(frames=frames, fps=fps, colors=colors, page=page, count=0)


def _encode_gif(images: list, fps: int, colors: int | None) -> bytes:
    """GIF bytes for ``images`` (RGB), with one shared palette when ``colors`` is set."""
    buf = io.BytesIO()
    options = {"save_all": True, "duration": 1000 // fps, "loop": 0}
    if colors:
        # One palette for the whole animation, from a few frames stacked together:
        # stable colours between frames, which compress far better than per-frame ones.
        sample = images[:: max(1, len(images) // 8)]
        sheet = PILImage.new("RGB", (images[0].width, images[0].height * len(sample)))
        for i, image in enumerate(sample):
            sheet.paste(image, (0, i * image.height))
        palette = sheet.quantize(colors, method=PILImage.Quantize.MEDIANCUT)
        # No dithering: dither noise defeats the GIF's compression.
        images = [im.quantize(palette=palette, dither=PILImage.Dither.NONE) for im in images]
        options["optimize"] = True
    images[0].save(buf, format="GIF", append_images=images[1:], **options)
    return buf.getvalue()


def show_gif(
    app_or_draw_fn,
    frames: int | None = None,
    size: tuple[int, int] = (400, 300),
    fps: int | None = None,
    events=(),
    width: int | None = None,
) -> None:
    """Renders ``frames`` frames of an App and displays them as an animated GIF.

    ``frames`` and ``fps`` default to 60 at 30 fps, or to ``compact_gifs``'s settings.
    ``width`` scales the GIF down to that many pixels across (full-window noise is the
    heaviest content for a GIF). The GIF is inlined into the page unless the page called
    ``compact_gifs``; it is also inlined if its file can't be written.
    """
    frames = _gifs["frames"] if frames is None else frames
    fps = _gifs["fps"] if fps is None else fps
    pixels: list[np.ndarray] = []
    render_frames(
        _as_app(app_or_draw_fn), frames=frames, size=size, on_frame=pixels.append, events=events
    )
    images = [PILImage.fromarray(f, "RGBA").convert("RGB") for f in pixels]
    if width is not None and width < images[0].width:
        height = round(images[0].height * width / images[0].width)
        images = [im.resize((width, height), PILImage.Resampling.LANCZOS) for im in images]
    data = _encode_gif(images, fps, _gifs["colors"])
    shown = images[0].width
    if _gifs["page"] is not None:
        _gifs["count"] += 1
        name = f"media/{_gifs['page']}-{_gifs['count']}.gif"
        try:
            # The kernel runs in the page's folder; Quarto says so too.
            path = Path(os.environ.get("QUARTO_DOCUMENT_PATH", ".")) / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)
        except OSError:
            pass  # fall back to inlining it
        else:
            display(HTML(f'<img src="{name}" width="{shown}" alt="animation" loading="lazy">'))
            return
    # Jupyter has no image/gif output type (Quarto drops it), so embed it in an HTML <img>.
    encoded = base64.b64encode(data).decode()
    display(HTML(f'<img src="data:image/gif;base64,{encoded}" width="{shown}" alt="animation">'))
