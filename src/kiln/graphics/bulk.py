"""Bulk drawing: many shapes per call from numpy arrays, no per-shape Python loop.

Each function checks its arguments once, builds the whole (n, 20) float32 block
of SDF records with numpy (the layout is in ``renderer.py``) and appends it to
the current segment with one call, so n shapes cost a few vectorised operations
instead of n Python calls. Fill, stroke, colour, rect mode, blend mode and the
current matrix are read once, exactly as the single-shape functions read them.
With a stroke colour set, a filled shape's stroke record follows its fill
record, as the single-shape functions append them. That second record per
shape makes a stroked bulk call build about 4x slower than an unstroked one.
``images`` builds textured-quad records instead (the TEX layout in ``renderer.py``).
"""

import sys
import warnings
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from kiln import _state
from kiln.graphics._style import RectMode
from kiln.graphics.image import Image
from kiln.graphics.renderer import (
    _INV255,
    BEND,
    FLOATS_PER_INSTANCE,
    KIND_CIRCLE,
    KIND_ELLIPSE,
    KIND_LINE,
    KIND_RECT,
    STROKE_FILL,
    TEX,
)
from kiln.graphics.texture import Texture

# The bends, by name, and the kind number the shader reads.
_BENDS = {"wave": 1.0, "pulse": 2.0, "flap": 3.0}
_BEND_NAMES = ", ".join(f'"{name}"' for name in _BENDS)

# Column slots of the record (see the table in renderer.py).
_MATRIX = slice(0, 6)
_G = slice(6, 14)
_COLOR = slice(14, 18)
_KIND = 18
_STROKE = 19


def _points(name: str, value, n: int | None = None) -> np.ndarray:
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2 or (n is not None and a.shape[0] != n):
        want = f"({n}, 2)" if n is not None else "(n, 2)"
        raise ValueError(f"{name} must have shape {want}, got {a.shape}")
    return a


def _per_shape(name: str, value, n: int, allow_pairs: bool) -> np.ndarray:
    """Returns ``value`` as (n, 2) (pairs) or (n, 1) columns.

    A scalar or a (1, 1) array is one value for every shape, (n,) or (n, 1) one
    value per shape; with ``allow_pairs``, (1, 2) is one (w, h) for every shape
    and (n, 2) one (w, h) per shape. A 1-D pair (2,) is refused when pairs are
    allowed: with two shapes it could mean either.
    """
    if value is None:
        raise ValueError(f"{name} must be a number or an array, got None")
    a = np.asarray(value, dtype=np.float64)
    if a.ndim == 0:
        return np.full((n, 1), a)
    if allow_pairs and a.shape == (2,):
        raise ValueError(
            f"{name} of shape (2,) is ambiguous: pass [[a, b]] (shape (1, 2)) for one "
            f"pair for every shape, or shape ({n}, 1) for one {name} value per shape"
        )
    if a.ndim == 1 and a.shape[0] == n:
        return a[:, None]
    if a.ndim == 2 and a.shape[0] in (n, 1) and a.shape[1] in ((1, 2) if allow_pairs else (1,)):
        return np.broadcast_to(a, (n, a.shape[1]))
    shapes = (
        "a number, (n,), (n, 1), (1, 2) or (n, 2)" if allow_pairs else "a number, (n,) or (n, 1)"
    )
    raise ValueError(f"{name} must be {shapes} with n={n}, got shape {a.shape}")


def _colors(color, n: int, default: tuple | None) -> np.ndarray:
    """Returns the colours as (1 or n, 4) floats in [0, 1]."""
    if color is None:
        return np.asarray(default, dtype=np.float64)[None, :]
    a = np.asarray(tuple(color) if not isinstance(color, np.ndarray) else color, dtype=np.float64)
    if a.ndim == 1 and a.shape[0] in (3, 4):
        a = a[None, :]
    elif not (a.ndim == 2 and a.shape[1] in (3, 4) and a.shape[0] in (n, 1)):
        raise ValueError(
            f"color must be None, a colour, or an array of shape ({n}, 3) or ({n}, 4), "
            f"got shape {a.shape}"
        )
    if a.shape[1] == 3:
        a = np.concatenate([a, np.full((a.shape[0], 1), 255.0)], axis=1)
    return a * _INV255


def _block(n: int, kind: float, stroke: float, color: np.ndarray) -> np.ndarray:
    # One template row broadcast into the block is ~2x faster than zero-filling
    # and then writing each constant column with a strided store.
    row = np.zeros(FLOATS_PER_INSTANCE, dtype=np.float32)
    row[_MATRIX] = _state.renderer.matrix
    row[_KIND] = kind
    row[_STROKE] = stroke
    if len(color) == 1:
        row[_COLOR] = color[0]
    block = np.empty((n, FLOATS_PER_INSTANCE), dtype=np.float32)
    block[:] = row
    if len(color) != 1:
        block[:, _COLOR] = color
    return block


def _stroke() -> float:
    s = _state.renderer.style
    return STROKE_FILL if s._fill_rgba is not None else s.stroke_width


def _current() -> tuple | None:
    """The colour of a shape given none: its fill, or its outline under ``fill(None)``.

    None when there is neither: a call given no colour draws nothing.
    """
    s = _state.renderer.style
    return s._fill_rgba if s._fill_rgba is not None else s._stroke_rgba


def _append(block: np.ndarray) -> None:
    """Appends fill or outline records, each filled one followed by its stroke if one is set."""
    r = _state.renderer
    s = r.style
    if s._fill_rgba is not None and s._stroke_rgba is not None:
        pairs = np.empty((len(block), 2, FLOATS_PER_INSTANCE), dtype=np.float32)
        pairs[:, 0] = block
        pairs[:, 1] = block
        pairs[:, 1, _COLOR] = s._stroke_rgba
        pairs[:, 1, _STROKE] = s.stroke_width
        block = pairs.reshape(-1, FLOATS_PER_INSTANCE)
    r.append_records(block)


def circles(xy: ArrayLike, radius: ArrayLike, color: ArrayLike | None = None) -> None:
    """Draws many circles in one call.

    The result is identical to calling ``circle`` for each row, in order,
    but is built with numpy and is far faster beyond a few thousand shapes.
    Fill, stroke, stroke width, blend mode and the current matrix apply
    as for ``circle``.

    With a stroke colour set, each filled shape adds a second record, so the
    call builds about 4x slower than without a stroke.

    Args:
        xy: Centres, an array of shape (n, 2).
        radius: One radius for all circles, or an array of shape (n,) or
            (n, 1) with one radius per circle.
        color: None for the current colour, one colour (a ``kiln.Color`` or
            tuple of 0-255 channels), or an array of shape (n, 3) or (n, 4)
            with one colour per circle, 0-255 like ``fill``. It is the
            fill colour, or the outline's under ``fill(None)`` (in place of the
            stroke colour); a stroke colour outlines filled circles. With
            neither a fill nor a stroke, explicit colours draw outlines at the
            stroke width, and None draws nothing.

    Raises:
        ValueError: If an argument has the wrong shape or is None.
    """
    xy = _points("xy", xy)
    n = len(xy)
    rad = _per_shape("radius", radius, n, allow_pairs=False)
    current = _current()
    if current is None and color is None:
        return
    col = _colors(color, n, current)
    block = _block(n, KIND_CIRCLE, _stroke(), col)
    block[:, 6:8] = xy
    block[:, 8] = rad[:, 0]
    _append(block)


def ellipses(xy: ArrayLike, radii: ArrayLike, color: ArrayLike | None = None) -> None:
    """Draws many ellipses in one call.

    Identical to calling ``ellipse`` for each row, in order. Ellipses are
    always centred on their point, whatever the rect mode.

    With a stroke colour set, each filled shape adds a second record, so the
    call builds about 4x slower than without a stroke.

    Args:
        xy: Centres, an array of shape (n, 2).
        radii: The radii, as ``ellipse`` takes them: one number for circles, an
            array of shape (n,) or (n, 1) for one radius per shape, (n, 2) for
            (rx, ry) per shape, or ``[[rx, ry]]`` (shape (1, 2)) for one (rx, ry)
            for every shape. A bare pair ``(rx, ry)`` raises ValueError, because
            with two shapes it could also mean one radius each.
        color: None for the current colour, one colour, or an array of shape
            (n, 3) or (n, 4), 0-255: the fill colour, or the outline's under
            ``fill(None)``, as for ``circles`` (with neither a fill nor a
            stroke, explicit colours still draw).

    Raises:
        ValueError: If an argument has the wrong shape or is None.
    """
    xy = _points("xy", xy)
    n = len(xy)
    half = _per_shape("radii", radii, n, allow_pairs=True)
    current = _current()
    if current is None and color is None:
        return
    col = _colors(color, n, current)
    block = _block(n, KIND_ELLIPSE, _stroke(), col)
    block[:, 6:8] = xy
    block[:, 8:10] = half  # a single column broadcasts to rx and ry
    _append(block)


def rects(xy: ArrayLike, size: ArrayLike, color: ArrayLike | None = None) -> None:
    """Draws many rectangles in one call.

    Identical to calling ``rect`` for each row, in order. ``xy`` is
    each top-left corner, or each centre after ``rect_mode(RectMode.CENTER)``.

    With a stroke colour set, each filled shape adds a second record, so the
    call builds about 4x slower than without a stroke.

    Args:
        xy: Corners or centres, an array of shape (n, 2).
        size: Width and height: one number for squares, an array of shape (n,)
            or (n, 1) for one side per square, (n, 2) for (w, h) per rectangle,
            or ``[[w, h]]`` (shape (1, 2)) for one (w, h) for every rectangle.
            A bare pair ``(w, h)`` raises ValueError, because with two shapes
            it could also mean one side each.
        color: None for the current colour, one colour, or an array of shape
            (n, 3) or (n, 4), 0-255: the fill colour, or the outline's under
            ``fill(None)``, as for ``circles`` (with neither a fill nor a
            stroke, explicit colours still draw).

    Raises:
        ValueError: If an argument has the wrong shape or is None.
    """
    xy = _points("xy", xy)
    n = len(xy)
    wh = _per_shape("size", size, n, allow_pairs=True)
    half = wh * 0.5
    r = _state.renderer
    current = _current()
    if current is None and color is None:
        return
    col = _colors(color, n, current)
    block = _block(n, KIND_RECT, _stroke(), col)
    block[:, 6:8] = xy if r.style.rect_mode == RectMode.CENTER else xy + half
    block[:, 8:10] = half
    _append(block)


def lines(p1: ArrayLike, p2: ArrayLike, color: ArrayLike | None = None) -> None:
    """Draws many line segments in one call.

    Identical to calling ``line`` for each pair, in order: always stroked
    with the stroke width, with flat ends. To draw an array of segments of shape
    (n, 2, 2), pass ``segments[:, 0]`` and ``segments[:, 1]``.

    Inside ``with camera:`` the points are 3D, arrays of shape (n, 3) in the world (moved
    by the current 3D transform), and the segments are unlit, depth-tested and anti-aliased,
    ``stroke(width=)`` points wide on screen whatever their distance (see ``line``), all in
    one draw call.

    Args:
        p1: Start points, an array of shape (n, 2), or (n, 3) inside ``with camera:``.
        p2: End points, of the same shape as ``p1``.
        color: None for the current line colour (the stroke colour, else the
            fill colour, as for ``line``; with neither, nothing is drawn), one
            colour, or an array of shape (n, 3) or (n, 4), 0-255. Explicit
            colours always draw, at the stroke width.

    Raises:
        ValueError: If an argument has the wrong shape or is None.
        RuntimeError: ``p1`` has shape (n, 3) outside ``with camera:``.
    """
    r = _state.renderer
    if r._scene is not None:
        lines3d(p1, p2, color)
        return
    try:
        p1 = _points("p1", p1)
    except ValueError:
        if np.shape(p1)[-1:] == (3,):
            raise RuntimeError(
                "(n, 3) points draw 3D lines inside `with camera:`; outside it lines take "
                "(n, 2) points"
            ) from None
        raise
    n = len(p1)
    p2 = _points("p2", p2, n)
    current = r.style._stroke_rgba or r.style._fill_rgba
    if current is None and color is None:
        return
    col = _colors(color, n, current)
    block = _block(n, KIND_LINE, r.style.stroke_width, col)
    block[:, 6:8] = p1
    block[:, 8:10] = p2
    r.append_records(block)


# --- 3D (inside ``with camera:``) ------------------------------------------------------
# The scene records are 20 floats like the SDF ones, but laid out for scene.vert (a 4x4 model
# matrix, then the RGBA) or scene_line.vert (see ``line_records``).


def _points3(name: str, value, n: int | None = None) -> np.ndarray:
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3 or (n is not None and a.shape[0] != n):
        want = f"({n}, 3)" if n is not None else "(n, 3)"
        raise ValueError(f"{name} must have shape {want}, got {a.shape}")
    return a


def _sizes3(name: str, value, n: int) -> np.ndarray:
    """Returns ``value`` as (n, 3) sizes: a number, (n,), (n, 1), (1, 3) or (n, 3)."""
    a = np.asarray(value, dtype=np.float64)
    if a.ndim == 0:
        return np.full((n, 3), a)
    if a.shape == (3,):
        raise ValueError(
            f"{name} of shape (3,) is ambiguous: pass [[w, h, d]] (shape (1, 3)) for one "
            f"size for every box, or shape ({n},) for one side per box"
        )
    if a.ndim == 1 and a.shape[0] == n:
        return np.broadcast_to(a[:, None], (n, 3))
    if a.ndim == 2 and a.shape[0] in (n, 1) and a.shape[1] in (1, 3):
        return np.broadcast_to(a, (n, 3))
    raise ValueError(
        f"{name} must be a number, (n,), (n, 1), (1, 3) or (n, 3) with n={n}, got shape {a.shape}"
    )


def _axes(turn, n: int) -> np.ndarray:
    """The turned x, y and z axes of n quaternions ``(w, x, y, z)``: (n, 3, 3), a row an axis."""
    q = np.asarray(turn, dtype=np.float64)
    if q.shape not in ((4,), (1, 4), (n, 4)):
        raise ValueError(
            f"turn must be one quaternion (w, x, y, z) or ({n}, 4) of them, got shape {q.shape}"
        )
    length = np.sqrt((q * q).sum(-1, keepdims=True))
    if not (np.isfinite(length).all() and length.all()):
        raise ValueError("turn holds a quaternion that is all zeros or not finite")
    w, x, y, z = np.broadcast_to(q / length, (n, 4)).T
    axes = np.empty((n, 3, 3))
    axes[:, 0] = np.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), 1)
    axes[:, 1] = np.stack((2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)), 1)
    axes[:, 2] = np.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), 1)
    return axes


def scene_records(xyz: np.ndarray, sizes: np.ndarray, turn, color) -> np.ndarray:
    """The (n, 20) records of n copies in the current 3D matrix: model matrices, then colours.

    Copy i is scaled by ``sizes[i]``, turned by ``turn[i]`` and centred at ``xyz[i]``.

    Args:
        xyz: Centres, (n, 3).
        sizes: Extents along x, y and z, (n, 3).
        turn: As for ``_axes``, or None for no turn.
        color: What fits (n, 4): straight RGBA floats.
    """
    n = len(xyz)
    columns = np.array(_state.renderer.matrix3d, dtype=np.float64).reshape(4, 4)
    out = np.empty((n, 20), dtype=np.float32)
    axes = None if turn is None else _axes(turn, n) @ columns[:3]
    for i in range(3):  # columns[i] is column i
        out[:, 4 * i : 4 * i + 4] = sizes[:, i : i + 1] * (
            columns[i] if axes is None else axes[:, i]
        )
    out[:, 12:16] = xyz @ columns[:3] + columns[3]
    out[:, 16:20] = color
    return out


def scene_instances(kind: int, xyz: np.ndarray, sizes: np.ndarray, color, turn=None) -> None:
    """Adds one instance of the primitive ``kind`` per row to the open ``with camera:`` block.

    Instance i is the unit shape scaled by ``sizes[i]`` (the world extents), centred at
    ``xyz[i]`` and moved by the current 3D matrix, exactly the model matrix of
    ``translate(*xyz[i]); scale(*sizes[i])`` then one single-shape call. A bound texture
    (``with texture:``) covers every instance, times the colour (the tint by default).

    Args:
        kind: A ``primitives3d`` kind.
        xyz: Centres, (n, 3).
        sizes: Extents along x, y and z, (n, 3).
        color: As for the bulk 2D forms: None, one colour or (n, 3) / (n, 4) of 0-255.
        turn: Each one's turn round its centre, after its size (see ``_axes``), or None.
    """
    r = _state.renderer
    n = len(xyz)
    tex = r.bound_texture
    if tex is not None and (tex._slot is None or tex._renderer is not r):
        tex = None
    default = r.style._fill_rgba if tex is None else r.style._tint_rgba
    if n == 0 or (default is None and color is None):
        return
    r.scene_draw_block(kind, scene_records(xyz, sizes, turn, _colors(color, n, default)), tex)


def lines3d(p1: ArrayLike, p2: ArrayLike, color: ArrayLike | None) -> None:
    """``lines`` inside ``with camera:``: (n, 3) end points, in the world."""
    r = _state.renderer
    p1 = _points3("p1", p1)
    n = len(p1)
    p2 = _points3("p2", p2, n)
    current = r.style._stroke_rgba or r.style._fill_rgba
    if n == 0 or (current is None and color is None):
        return
    r.scene_line_block(line_records(p1, p2, r.style.stroke_width, _colors(color, n, current)))


def line3d(coords: tuple) -> None:
    """``line`` with ``coords`` (x1, y1, z1, x2, y2, z2) inside a camera; raises elsewhere.

    Raises:
        RuntimeError: Outside ``with camera:`` (``line`` got more than four numbers).
        ValueError: Inside it, ``coords`` has other than six numbers.
    """
    r = _state.renderer
    if r._scene is None:
        raise RuntimeError(
            f"line takes 4 numbers (x1, y1, x2, y2) outside `with camera:`, got {len(coords)}; "
            "the 6-number form draws 3D lines inside it"
        )
    if len(coords) != 6:
        raise ValueError(
            f"inside `with camera:` line takes 6 numbers: x1, y1, z1, x2, y2, z2, got {len(coords)}"
        )
    s = r.style
    c = s._stroke_rgba or s._fill_rgba
    if c is None:
        return
    pair = np.array(coords, dtype=np.float64).reshape(2, 3)
    r.scene_line_block(line_records(pair[:1], pair[1:], s.stroke_width, np.array([c])))


def line_records(p1: np.ndarray, p2: np.ndarray, width: float, col: np.ndarray) -> np.ndarray:
    """Returns the (n, 20) scene line records of the segments p1 to p2 (n, 3 each), in the world.

    Both end points are moved by the current 3D matrix. A record holds p1 and the width in
    points, p2, and the straight RGBA colour in its last four floats (scene_line.vert).
    """
    columns = np.array(_state.renderer.matrix3d, dtype=np.float64).reshape(4, 4)
    n = len(p1)
    out = np.zeros((n, 20), dtype=np.float32)
    out[:, 0:3] = p1 @ columns[:3, :3] + columns[3, :3]
    out[:, 3] = width
    out[:, 4:7] = p2 @ columns[:3, :3] + columns[3, :3]
    out[:, 16:20] = col
    return out


def images(
    image: Image | Texture,
    xy: ArrayLike,
    size: ArrayLike | None = None,
    angle: ArrayLike | None = None,
    color: ArrayLike | None = None,
    bend: str | None = None,
    phase: ArrayLike | None = None,
    amp: ArrayLike | None = None,
) -> None:
    """Draws one image many times in one call, each copy centred, sized, turned and tinted.

    Identical to ``with transform(): translate(x, y); rotate(a); tint(c);
    image.draw(-w / 2, -h / 2, w, h)`` for each row, in order, under the current
    matrix and blend mode, but built with numpy into one draw segment (and leaving the
    current ``tint`` as it was). Unlike that loop, ``rect_mode`` and the texture's
    ``anchor`` play no part: ``xy`` is always the centre (``rects`` honours ``rect_mode``;
    ``images`` always centres).

    Args:
        image: A loaded ``kiln.Image`` or an allocated ``kiln.Texture`` (for an Fbo,
            pass ``fbo.texture``).
        xy: Centres, an array of shape (n, 2). Each image turns about its centre.
        size: None for the image's own size. One width, or an array of shape (n,)
            or (n, 1) with one width per image (always widths, also when n is 2): the
            height follows the image's aspect. An array of shape (n, 2) gives
            (width, height) per image, or ``[[w, h]]`` (shape (1, 2)) one (w, h) for
            every image; a 1-D array of another length raises ValueError. A negative
            width mirrors the image left to right, as for ``Image.draw``, and a derived
            height stays positive (``-w`` is ``(-w, +h)``).
        angle: None for upright, one angle, or an array of shape (n,) or (n, 1),
            in radians, clockwise on screen (y points down), like ``rotate``.
        color: None for the current ``tint``, one colour, or an array of shape
            (n, 3) or (n, 4), 0-255, tinting each image like ``tint``.
        bend: None (the default) draws the images as above, flat. ``"wave"``,
            ``"pulse"`` or ``"flap"`` draws each one on a grid bent by that motion,
            still in one draw (see below).
        phase: With ``bend``, where each image is in its cycle: one angle in radians
            or an array of shape (n,) or (n, 1); None is 0. Or an ``agents.Rhythm`` of a
            population of n agents, whose phase (in cycles) is read now, at the drawn
            time, and turned into radians: the clock a ``Voices`` bound to the same
            rhythm plays by, so the picture follows what is heard. Its rate is the
            sketch's to set, per agent (``pop["beat_rate"] = 0.12 * speed``). For a subset of
            a population (one figure of a mixed flock), pass
            ``math.tau * rhythm.phase()[mask]``: a rhythm reads one time per frame, so every
            subset is read at the same clock.
        amp: With ``bend``, how far each image is bent, one number or an array of shape
            (n,) or (n, 1), from 0 (straight, exactly the flat image) to 1; values
            outside that are clipped. None is 0.5.

    **Bends.** Adapted from the motion of the meshes of the dreamfauna project, in the
    image's own frame, in units of its length (its drawn width): x along the body with the
    head at the +x end of the drawn image, y across. An image whose drawing faces left is
    mirrored with a negative width (``size=-w``), which puts its head at +x; the bend
    follows the head, not the picture. There is no pivot: bends are about the centre
    and the long axis. As ``phase`` grows the motion runs forward: a wave from the head
    to the tail, a pulse from the centre out. Phases are wrapped to a turn before they
    are drawn, so a clock that runs for days stays exact.

    - ``"wave"``: a wave travels from the head to the tail, ``sin(phase + 3.1 x)``, the
      head almost still. At ``amp`` 1 the tail's tip moves sideways by 0.235 of the
      length (0.03 at the head end, rising to 0.08 mid-body and 0.235 at the tail),
      and a little along the body (0.022 at the tail).
    - ``"pulse"``: a top-view pulse, the whole figure contracting toward its centre and
      relaxing, like a medusa seen from above. The scale at a distance r from the centre
      (in lengths) is ``1 - 0.25 amp (0.5 + 0.5 sin(phase - 2 r))``: at ``amp`` 1 the
      deepest contraction is a quarter of the distance, the figure is never drawn larger
      than its image, and the rim lags: a point half a length out is a radian behind the
      centre.
    - ``"flap"``: the two halves, either side of the long axis, hinge toward it by up to
      0.50 rad (0.76 at the tips) and open again, the tips lagging the roots by 0.42
      rad, with a small second harmonic; the body moves along its axis by 0.009 length.
      It shows on wide figures and little on long thin ones, whose halves are close to
      the axis.

    Each image is drawn on a grid of 24 x 12 cells, enough that the bend is smooth to
    well under a pixel at 500 pixels long. The edge coverage, tint, matrix, blend mode
    and pixel ratio are those of a flat image. A bent call does not run under a
    material (``Shader``). A bent call and a flat call of the same image are two draws,
    so group them: a sketch that alternates them draws once per switch.

    Raises:
        ValueError: If an argument has the wrong shape or is None where a value is needed;
            if ``bend`` is not None, ``"wave"``, ``"pulse"`` or ``"flap"``; if ``phase``
            or ``amp`` is given without ``bend``; or if ``bend`` is given under a material.
        TypeError: If ``image`` is not an Image or Texture.
        RuntimeError: No sketch is running, or the image was made in a window that has closed.
    """
    r = _state.renderer
    if bend is None:
        if phase is not None or amp is not None:
            raise ValueError('images(): phase and amp need bend="wave", "pulse" or "flap"')
    elif bend not in _BENDS:
        raise ValueError(f"images(): bend must be None, {_BEND_NAMES}, got {bend!r}")
    elif r.current_shader is not None:
        raise ValueError("images(): bend does not run under a material (Shader)")
    if not isinstance(image, Image | Texture):  # without KILN_TYPECHECK
        raise TypeError(
            f"images() draws a kiln.Image or Texture, got {type(image).__name__} "
            "(for an Fbo, pass fbo.texture)"
        )
    if isinstance(image, Image):
        texture = image._texture
        if texture._renderer is not r:  # the first draw in this window
            if image._pixels is None:
                warnings.warn(
                    "images(): the image is not loaded; call load() first",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return
            image._upload()
    else:
        texture = image
        if texture._renderer is not r:
            if texture._slot is None and r is not _state.NOT_RUNNING:
                warnings.warn(
                    f"images(): the {texture._noun} is not allocated; call "
                    f"{texture._allocate} first",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                texture._unusable("draw", r)
            return
    xy = _points("xy", xy)
    n = len(xy)
    if size is None:
        wh = np.broadcast_to(np.array([[texture.width, texture.height]], dtype=np.float64), (n, 2))
    else:
        widths = np.asarray(size, dtype=np.float64)
        if widths.ndim == 1:  # always one width per image, even for two images
            if widths.shape[0] != n:
                raise ValueError(
                    f"size of shape {widths.shape} must have one width per image (n={n}); "
                    "pass [[w, h]] (shape (1, 2)) for one (w, h) for every image"
                )
            size = widths[:, None]
        wh = _per_shape("size", size, n, allow_pairs=True)
        if wh.shape[1] == 1:  # a width: the height keeps the image's aspect, upright
            wh = np.concatenate([wh, np.abs(wh) * (texture.height / texture.width)], axis=1)
    if angle is None:
        c, s = 1.0, 0.0
    else:
        a = _per_shape("angle", angle, n, allow_pairs=False)[:, 0]
        c, s = np.cos(a), np.sin(a)
    col = _colors(color, n, r.style._tint_rgba)
    if bend is not None:
        # A Rhythm is the agents module's: found through sys.modules, so that drawing without
        # one never imports kiln.agents (and a Rhythm can only exist once it has been).
        rhythm_class = getattr(sys.modules.get("kiln.agents.rhythm"), "Rhythm", ())
        if (
            type(phase).__name__ == "Rhythm"
            and type(phase).__module__ == "kiln.agents.rhythm"
            and not isinstance(phase, rhythm_class)
        ):
            raise TypeError(
                "images(): phase is a Rhythm of another kiln.agents.rhythm module (reloaded?); "
                "make the Rhythm again"
            )
        if isinstance(phase, rhythm_class):
            rhythm: Any = phase
            if len(rhythm.pop) != n:
                raise ValueError(
                    f"images(): phase is a Rhythm of {len(rhythm.pop)} agents but there are "
                    f"{n} images; draw one image per agent"
                )
            phase = rhythm.phase() * (2 * np.pi)  # cycles, at the drawn time, to radians
        turn = _per_shape("phase", 0.0 if phase is None else phase, n, allow_pairs=False)[:, 0]
        strength = _per_shape("amp", 0.5 if amp is None else amp, n, allow_pairs=False)[:, 0]
    if n == 0:
        return

    # Each row's matrix is current @ translate(x, y) @ rotate(a).
    m00, m01, m10, m11, tx, ty = r.matrix
    block = np.empty((n, FLOATS_PER_INSTANCE), dtype=np.float32)
    block[:, 0] = m00 * c + m01 * s
    block[:, 1] = -m00 * s + m01 * c
    block[:, 2] = m10 * c + m11 * s
    block[:, 3] = -m10 * s + m11 * c
    block[:, 4] = m00 * xy[:, 0] + m01 * xy[:, 1] + tx
    block[:, 5] = m10 * xy[:, 0] + m11 * xy[:, 1] + ty
    block[:, 6:8] = wh * -0.5
    block[:, 8:10] = wh * 0.5
    block[:, 10:14] = texture._uv
    block[:, 14:18] = col
    block[:, 18:20] = texture._uv_max
    if bend is None:
        if r.open_batch != TEX or r.open_texture is not texture:
            r.open_segment(TEX, texture)
        r.instances.frombytes(block.data.cast("B"))
        return
    # A bent sprite is its record and a parameter record (see "Bent images" in renderer.py).
    records = np.zeros((n, 2, FLOATS_PER_INSTANCE), dtype=np.float32)
    records[:, 0] = block
    records[:, 1, 0] = np.mod(turn, 2 * np.pi)  # a float32 would lose a large phase
    records[:, 1, 1] = np.clip(strength, 0.0, 1.0)
    records[:, 1, 2] = _BENDS[bend]
    if r.open_batch != BEND or r.open_texture is not texture:
        r.open_segment(BEND, texture)
    r.instances.frombytes(records.data.cast("B"))
