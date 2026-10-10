"""TrueTypeFont: anti-aliased text from a TrueType or OpenType font, like oF's ofTrueTypeFont.

Pillow's FreeType rasterizer draws each glyph once, as a coverage mask, into
one atlas ``Texture`` per pixel ratio: white RGB with the coverage in alpha
(straight alpha), so the current colour tints it like any texture. A string
is then a run of TEX records (see ``renderer.py``, "Textured quads") that
``draw_string`` appends in one go, so any number of strings of one font,
drawn in a row, are one draw call. A string's layout is kept per atlas, so
text drawn every frame (labels) costs only the copying of its records.

Metrics (advances, kerning, ascent, descent, ink boxes) come from the font at
its size in points, so layout is the same at every pixel ratio; only the
glyph bitmaps are rasterized at ``size * pixel_ratio``. They are drawn at
``_SUPERSAMPLE`` times that and averaged down: the coverage of the true
outline, without FreeType's hinting (which Pillow can't turn off, and which
stretches small glyphs by up to two pixels), so the ink matches the outline
and the shapes are the same at every ratio, as on macOS. On an untransformed
matrix (a translation only) glyph origins snap to whole device pixels, so the
bitmaps land texel for pixel and stay crisp at 1x and 2x.
"""

import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image as _PILImage
from PIL import ImageDraw as _PILImageDraw
from PIL import ImageFont as _PILImageFont

from kiln import _state
from kiln.graphics.renderer import TEX
from kiln.graphics.texture import Texture

_FONT_DIR = Path(__file__).parent / "fonts"
# The bundled fonts by name (Inter, SIL Open Font License 1.1; see fonts/OFL.txt).
BUNDLED_FONTS = {
    "Inter": "Inter-Regular.ttf",
    "Inter Medium": "Inter-Medium.ttf",
    "Inter SemiBold": "Inter-SemiBold.ttf",
}
# The characters every atlas holds: printable ASCII plus a few symbols for
# labels and readouts (no-break space, degree, middle dot, times, en and em
# dashes, bullet, ellipsis, minus). Anything else draws as "?".
CHARSET = "".join(chr(c) for c in range(32, 127)) + "\u00a0°·×–—•…−"
_TAB_SPACES = 4  # a tab advances by 4 spaces, as oF's TAB_WIDTH
_PAD = 1  # transparent texels around each glyph, so filtering never bleeds a neighbour
# Ink boxes and vertical metrics are read at this many times the size, for
# 1/16-point precision (Pillow reports them in whole pixels).
_FINE = 16
# Glyph bitmaps are rasterized at this many times their size and averaged
# down, so hinting moves an edge by at most 1/4 pixel.
_SUPERSAMPLE = 4
# Laid-out strings kept per atlas, so labels drawn every frame skip the layout.
_RUNS = 1024


class Rectangle(NamedTuple):
    """An axis-aligned rectangle: top-left corner and size. Equivalent to ofRectangle.

    A plain named tuple, so ``x, y, w, h = rect`` works; oF's methods
    (``inside``, ``intersects``, ...) are not there yet.

    Attributes:
        x: Left edge.
        y: Top edge.
        width: Width.
        height: Height.
    """

    x: float
    y: float
    width: float
    height: float


def _glyph(font, ch: str, scale: int):
    """Rasterizes ``ch`` with Pillow and averages ``scale`` x ``scale`` blocks of pixels.

    Args:
        font: A Pillow FreeTypeFont, ``scale`` times the wanted size.
        ch: The character.
        scale: The supersampling factor; 1 for none.

    Returns:
        ``(left, top, coverage)``: a uint8 array cropped to the ink, and its
        top-left corner in output pixels relative to the pen on the baseline;
        or None for a character with no ink.
    """
    left, top, right, bottom = font.getbbox(ch, anchor="ls")
    if right <= left or bottom <= top:
        return None
    x0, y0 = left // scale, top // scale  # whole output pixels, so blocks align
    w, h = -(-right // scale) - x0, -(-bottom // scale) - y0
    image = _PILImage.new("L", (w * scale, h * scale), 0)
    _PILImageDraw.Draw(image).text((-x0 * scale, -y0 * scale), ch, fill=255, font=font, anchor="ls")
    pixels = np.asarray(image)
    if scale > 1:
        blocks = pixels.reshape(h, scale, w, scale).astype(np.float32)
        pixels = np.rint(blocks.mean(axis=(1, 3))).astype(np.uint8)
    rows = np.flatnonzero(pixels.any(axis=1))
    cols = np.flatnonzero(pixels.any(axis=0))
    if not len(rows):
        return None
    pixels = pixels[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    return x0 + int(cols[0]), y0 + int(rows[0]), pixels


def _font_path(font: str | Path) -> Path:
    """Returns the file of a bundled font name, or ``font`` as a path."""
    name = BUNDLED_FONTS.get(str(font))
    if name is not None:
        return _FONT_DIR / name
    path = Path(font).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"TrueTypeFont: no font file {str(font)!r}; give a path to a .ttf or .otf file, "
            f"or a bundled font: {', '.join(repr(n) for n in BUNDLED_FONTS)}"
        )
    return path


class _Atlas:
    """One font's glyphs rasterized at one pixel ratio, in one Texture.

    Attributes:
        texture: The atlas, white with coverage in alpha.
        ratio: The pixel ratio it was rasterized at.
        quads: Per character, ``(x0, y0, x1, y1, u0, v0, u1, v1)``: the
            bitmap's corners in points relative to the pen on the baseline
            (whole device pixels), and its texture coordinates. Characters
            with no ink (space) are missing.
        runs: Laid-out strings, by ``(text, snapped, line_height)``: per glyph,
            the 8 floats of its record after the matrix, relative to the
            string's origin. Most text (labels) is drawn every frame unchanged.
    """

    __slots__ = ("texture", "ratio", "quads", "runs")

    def __init__(self, texture: Texture, ratio: float, quads: dict) -> None:
        self.texture = texture
        self.ratio = ratio
        self.quads = quads
        self.runs = {}


class TrueTypeFont:
    """A TrueType or OpenType font at one size, for anti-aliased text. Equivalent to ofTrueTypeFont.

    ``TrueTypeFont("Inter", 14)`` loads the bundled Inter at 14 points; the
    names ``"Inter"``, ``"Inter Medium"`` and ``"Inter SemiBold"`` are bundled,
    and any other string is a path to a ``.ttf`` or ``.otf`` file. Loading
    reads the font's metrics only, so a font can be made anywhere, even before
    the App runs (oF loads in ``setup``); its glyphs are rasterized the first
    time it draws in a window, at that window's pixel ratio, and again if the
    ratio changes (a window moved to a Retina screen, or drawing into an Fbo,
    whose pixels are points).

    Text is drawn in the current colour and follows the current matrix. On an
    untransformed matrix (translations only) each glyph lands on whole device
    pixels, crisp at 1x and 2x; rotated or scaled, it is filtered smoothly.
    All the glyphs of one font share one texture, so any number of strings of
    the same font drawn in a row cost one draw call.

    The font holds printable ASCII plus ``° · × – — • … −`` and the no-break
    space (Inter has them all; another font may draw a box for a symbol it
    lacks); other characters draw as ``?``. Pairs are kerned as Pillow's
    layout kerns them (with libraqm, the font's ``kern`` feature).

    Args:
        font: A bundled font name or a font file path.
        size: Size in points (the em size), greater than 0.

    Attributes:
        path: The font file.
        size: The size in points (read-only; equivalent to ofTrueTypeFont::getSize).
        line_height: The distance between baselines in points, at first the
            font's ascent plus descent; set it to space lines differently
            (equivalent to ofTrueTypeFont::getLineHeight and setLineHeight).
        ascender_height: How far the font rises above the baseline, in points
            (read-only; equivalent to ofTrueTypeFont::getAscenderHeight).
        descender_height: How far it goes below, negative as in oF (read-only;
            equivalent to ofTrueTypeFont::getDescenderHeight).

    Raises:
        FileNotFoundError: ``font`` is neither a bundled name nor a file.
        ValueError: ``size`` is not a positive finite number.
        OSError: Pillow can't read the file as a font.
    """

    def __init__(self, font: str | Path = "Inter", size: float = 14.0) -> None:
        size = float(size)
        if not 0.0 < size < math.inf:
            raise ValueError(f"TrueTypeFont size must be a positive finite number, got {size!r}")
        self.path = _font_path(font)
        self._size = size
        self._metric = _PILImageFont.truetype(str(self.path), size)
        fine = _PILImageFont.truetype(str(self.path), size * _FINE)
        ascent, descent = fine.getmetrics()
        self._ascender = ascent / _FINE
        self._descender = -descent / _FINE
        self._line_height = (ascent + descent) / _FINE
        getlength = self._metric.getlength
        self._advances = {ch: getlength(ch) for ch in CHARSET}
        self._tab = _TAB_SPACES * self._advances[" "]
        # Ink boxes in points relative to the pen on the baseline, for the
        # bounds; measured on first use (about 0.1 s), from this fine font.
        self._fine = fine
        self._ink = None
        # Kerning by pair, filled on first use (a pair costs one layout, about 30 us,
        # so all 9,000 ASCII pairs up front would take a third of a second). The
        # single characters are there as 0, so a line's first glyph (pair
        # ``"" + ch``) needs no special case.
        self._kerning = dict.fromkeys(CHARSET, 0.0)
        self._atlases = {}

    # --- metrics --------------------------------------------------------------

    @property
    def size(self) -> float:
        """The size in points (the em size). Equivalent to ofTrueTypeFont::getSize."""
        return self._size

    @property
    def ascender_height(self) -> float:
        """How far the font rises above the baseline, in points.

        Equivalent to ofTrueTypeFont::getAscenderHeight.
        """
        return self._ascender

    @property
    def descender_height(self) -> float:
        """How far the font goes below the baseline, in points: negative, as in oF.

        Equivalent to ofTrueTypeFont::getDescenderHeight.
        """
        return self._descender

    @property
    def line_height(self) -> float:
        """The distance between baselines, in points; set it to space lines differently.

        Equivalent to ofTrueTypeFont::getLineHeight and setLineHeight. It
        starts as the font's ascent plus descent.
        """
        return self._line_height

    @line_height.setter
    def line_height(self, value: float) -> None:
        self._line_height = float(value)

    def _kern(self, pair: str) -> float:
        """Returns (and keeps) the kerning of two characters of the charset, in points."""
        a, b = pair
        k = self._metric.getlength(pair) - self._advances[a] - self._advances[b]
        self._kerning[pair] = k
        return k

    def _lines(self, text: str):
        """Yields each line as a list of ``(character, pen x)`` and the line's advance width."""
        advances, kerning = self._advances, self._kerning
        pen, prev, glyphs = 0.0, "", []
        for ch in text:
            a = advances.get(ch)
            if a is None:
                if ch == "\n":
                    yield glyphs, pen
                    pen, prev, glyphs = 0.0, "", []
                    continue
                if ch == "\t":
                    pen += self._tab
                    prev = ""
                    continue
                if ch < " ":
                    continue
                ch = "?"
                a = advances["?"]
            k = kerning.get(prev + ch)
            pen += self._kern(prev + ch) if k is None else k
            glyphs.append((ch, pen))
            pen += a
            prev = ch
        yield glyphs, pen

    def string_width(self, text: object) -> float:
        """Returns how far ``text`` advances, in points. Equivalent to ofTrueTypeFont::stringWidth.

        The sum of the glyph advances and kerning, which is where the next
        character would go (Pillow's ``getlength``), not the ink's width;
        for several lines, the widest. Use it to right-align or centre text.

        Args:
            text: The text, or any object to show with ``str()``.

        Returns:
            The width in points.
        """
        if text.__class__ is not str:
            text = str(text)
        return max(width for _, width in self._lines(text))

    def string_bounding_box(self, text: object, x: float, y: float) -> Rectangle:
        """Returns the box around the ink of ``text`` drawn at (x, y).

        Equivalent to ofTrueTypeFont::getStringBoundingBox.

        The box hugs the glyph outlines (to 1/16 point), as if drawn with
        ``draw_string(text, x, y)`` on an untransformed matrix: y is the
        baseline, so the box's top is above it. It is the same at every pixel
        ratio; the drawn ink may reach a device pixel past it, for the
        anti-aliased edge and the snap to whole pixels. Text with no ink
        (spaces, or nothing) gives an empty box at (x, y).

        Args:
            text: The text, or any object to show with ``str()``.
            x: Left of the pen, as for ``draw_string``.
            y: Baseline of the first line.

        Returns:
            A ``Rectangle`` in points.
        """
        if text.__class__ is not str:
            text = str(text)
        ink = self._ink
        if ink is None:
            ink = self._ink = {}
            for ch in CHARSET:
                glyph = _glyph(self._fine, ch, 1)
                if glyph is not None:
                    gl, gt, pixels = glyph
                    h, w = pixels.shape
                    ink[ch] = (gl / _FINE, gt / _FINE, (gl + w) / _FINE, (gt + h) / _FINE)
        left = top = math.inf
        right = bottom = -math.inf
        base = y
        for glyphs, _ in self._lines(text):
            for ch, pen in glyphs:
                box = ink.get(ch)
                if box is not None:
                    left = min(left, x + pen + box[0])
                    top = min(top, base + box[1])
                    right = max(right, x + pen + box[2])
                    bottom = max(bottom, base + box[3])
            base += self._line_height
        if left == math.inf:
            return Rectangle(float(x), float(y), 0.0, 0.0)
        return Rectangle(left, top, right - left, bottom - top)

    # --- drawing --------------------------------------------------------------

    def _rasterize(self, ratio: float) -> _Atlas:
        """Draws every glyph at ``size * ratio`` pixels into a new atlas texture."""
        font = _PILImageFont.truetype(str(self.path), self._size * ratio * _SUPERSAMPLE)
        glyphs = {}
        for ch in CHARSET:
            glyph = _glyph(font, ch, _SUPERSAMPLE)
            if glyph is not None:
                glyphs[ch] = glyph
        # Shelf packing, tallest first, into a square-ish atlas.
        cells = sorted(glyphs, key=lambda c: -glyphs[c][2].shape[0])
        pad = 2 * _PAD
        area = sum((g[2].shape[0] + pad) * (g[2].shape[1] + pad) for g in glyphs.values())
        width = max(
            math.ceil(math.sqrt(area) * 1.15), max(g[2].shape[1] for g in glyphs.values()) + pad
        )
        places, cx, cy, row = {}, 0, 0, 0
        for ch in cells:
            h, w = glyphs[ch][2].shape
            if cx + w + pad > width:
                cx, cy, row = 0, cy + row, 0
            places[ch] = (cx + _PAD, cy + _PAD)
            cx += w + pad
            row = max(row, h + pad)
        height = cy + row
        # White everywhere, coverage in alpha: filtering never darkens an edge.
        pixels = np.full((height, width, 4), 255, np.uint8)
        pixels[..., 3] = 0
        for ch, (px, py) in places.items():
            h, w = glyphs[ch][2].shape
            pixels[py : py + h, px : px + w, 3] = glyphs[ch][2]
        texture = Texture()
        texture.load_data(pixels)
        u0, v0, u1, v1 = texture._uv
        ku, kv = (u1 - u0) / width, (v1 - v0) / height
        inv = 1.0 / ratio
        quads = {}
        for ch, (px, py) in places.items():
            left, top, coverage = glyphs[ch]
            h, w = coverage.shape
            quads[ch] = (
                left * inv,
                top * inv,
                (left + w) * inv,
                (top + h) * inv,
                u0 + px * ku,
                v0 + py * kv,
                u0 + (px + w) * ku,
                v0 + (py + h) * kv,
            )
        return _Atlas(texture, ratio, quads)

    def _run(self, text: str, atlas: _Atlas, snap: bool) -> list:
        """Lays ``text`` out with ``atlas``'s glyphs, relative to the origin (see ``_Atlas.runs``).

        Snapped, each glyph's offset from the origin is whole device pixels.
        """
        quads, ratio = atlas.quads, atlas.ratio
        inv = 1.0 / ratio
        run = []
        for line, (glyphs, _) in enumerate(self._lines(text)):
            dy = line * self._line_height
            if snap:
                dy = math.floor(dy * ratio + 0.5) * inv
            for ch, pen in glyphs:
                q = quads.get(ch)
                if q is not None:
                    dx = math.floor(pen * ratio + 0.5) * inv if snap else pen
                    run.append((dx + q[0], dy + q[1], dx + q[2], dy + q[3], *q[4:]))
        if len(atlas.runs) >= _RUNS:
            atlas.runs.clear()  # changing text (a counter) mustn't grow it forever
        atlas.runs[text, snap, self._line_height] = run
        return run

    def draw_string(self, text: object, x: float, y: float) -> None:
        """Draws text in the current colour. Equivalent to ofTrueTypeFont::drawString.

        (x, y) is the pen position on the baseline of the first line, and the
        current matrix applies, as for every shape. ``"\\n"`` starts a new
        line ``line_height`` below, at x; ``"\\t"`` advances by four spaces,
        as in oF. Other control characters are skipped, and characters
        the font doesn't hold draw as ``?``. Anything that is not a ``str`` is
        converted with ``str()``.

        On an untransformed matrix (translations only) every glyph lands on
        whole device pixels, so text is crisp at any position; rotated or
        scaled it is smooth. Strings of one font drawn in a row are one draw
        call, so draw all the text of a font together.

        Args:
            text: The text, or any object to show with ``str()``.
            x: Left of the pen.
            y: Baseline of the first line.

        Raises:
            RuntimeError: No App is running.
        """
        if text.__class__ is not str:
            text = str(text)
        r = _state.renderer
        ratio = 1.0 if r.current_target is not None else r.pixel_size[0] / r.size[0]
        atlas = self._atlases.get(ratio)
        if atlas is None or not atlas.texture.is_allocated():
            atlas = self._atlases[ratio] = self._rasterize(ratio)
        texture = atlas.texture
        if r.open_batch != TEX or r.open_texture is not texture:
            r.open_segment(TEX, texture)
        m00, m01, m10, m11, tx, ty = r.matrix
        snap = m00 == 1.0 and m01 == 0.0 and m10 == 0.0 and m11 == 1.0
        run = atlas.runs.get((text, snap, self._line_height))
        if run is None:
            run = self._run(text, atlas, snap)
        if snap:
            # The origin on whole device pixels, then every glyph is (see _run):
            # moving text by a fraction of a pixel moves all of it or none of
            # it, so it stays crisp and its letter spacing never jitters.
            x = math.floor((tx + x) * ratio + 0.5) / ratio - tx
            y = math.floor((ty + y) * ratio + 0.5) / ratio - ty
        # The origin goes into the matrix's translation, so a laid-out glyph's
        # record is three ready-made pieces: no arithmetic per glyph.
        head = (m00, m01, m10, m11, tx + m00 * x + m01 * y, ty + m10 * x + m11 * y)
        tail = r.style._rgba + texture._uv_max  # the tint, then the clamp
        buf = []
        add = buf.extend  # three extends per glyph beat building one 20-tuple
        for glyph in run:
            add(head)
            add(glyph)
            add(tail)
        r.instances.fromlist(buf)  # several times faster than extend(list)


__all__ = ["BUNDLED_FONTS", "CHARSET", "Rectangle", "TrueTypeFont"]
