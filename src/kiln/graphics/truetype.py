"""TrueTypeFont: anti-aliased text from a TrueType or OpenType font, like oF's ofTrueTypeFont.

Pillow's FreeType rasterizer draws each glyph once per pixel ratio, as a
coverage mask. Every font's glyphs, whatever the file, size or weight, go
into one shared atlas per window and pixel ratio (``_SharedAtlas``): white
RGB with the coverage in alpha (straight alpha), so the current colour tints
it like any texture. A string is then a run of TEX records (see
``renderer.py``, "Textured quads") that ``draw_string`` appends in one go,
so all the text drawn in a row, in any number of fonts, is one draw call. A
string's layout is kept per font and atlas, so text drawn every frame
(labels) costs only the copying of its records.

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
from PIL import features as _pil_features

from kiln import _state
from kiln.graphics.renderer import _MAX_TEXTURE_SIDE, TEX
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
# Laid-out strings kept per font and atlas, so labels drawn every frame skip
# the layout; cleared past this many strings or this many glyphs in all.
_RUNS = 1024
_RUN_GLYPHS = 65536
# A shared atlas page starts this many texels a side and doubles a side at a
# time when full, up to GL 4.1's guaranteed texture size (Apple's too).
_PAGE_START = 512
_MAX_SIDE = _MAX_TEXTURE_SIDE
# Pages in one atlas before it starts over (a sketch making fonts of ever new sizes).
_PAGES = 4
# Pixel ratios are rounded to 1/64 (a fractional scale changes with the window's
# width), and at most this many are kept per font and per window, oldest dropped.
_RATIO_STEP = 64
_RATIOS = 3
# Kerning is measured without ligatures or contextual alternates, which
# draw_string can't draw (it places one glyph per character). They need libraqm;
# Pillow's basic layout applies neither (nor kerning).
_NO_LIGATURES = ["-liga", "-calt"] if _pil_features.check_feature("raqm") else None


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


def _skyline_put(sky: list, width: int, height: int, w: int, h: int):
    """Places a ``w`` x ``h`` cell on a skyline: as low as it goes, then leftmost.

    Args:
        sky: The packed area's top edge, left to right, as ``[x, y, width]``
            segments that cover the page's width; updated in place.
        width: The page's width in texels.
        height: The page's height in texels.
        w: The cell's width.
        h: The cell's height.

    Returns:
        The cell's top-left ``(x, y)``, or None if it doesn't fit.
    """
    best = None
    n = len(sky)
    for i in range(n):
        x = sky[i][0]
        end = x + w
        if end > width:
            break
        y, j = 0, i
        while j < n and sky[j][0] < end:  # the segments under the cell
            if sky[j][1] > y:
                y = sky[j][1]
            j += 1
        if y + h <= height and (best is None or y < best[1]):
            best = (x, y, i)
    if best is None:
        return None
    x, y, i = best
    end = x + w
    while i < len(sky) and sky[i][0] < end:
        right = sky[i][0] + sky[i][2]
        if right <= end:
            del sky[i]
        else:
            sky[i][0], sky[i][2] = end, right - end
            break
    sky.insert(i, [x, y + h, w])
    k = 0
    while k + 1 < len(sky):  # neighbours at one height become one segment
        if sky[k][1] == sky[k + 1][1]:
            sky[k][2] += sky.pop(k + 1)[2]
        else:
            k += 1
    return x, y


def _blank(width: int, height: int) -> np.ndarray:
    """Returns transparent white RGBA pixels: filtering an edge never darkens it."""
    pixels = np.full((height, width, 4), 255, np.uint8)
    pixels[..., 3] = 0
    return pixels


class _Page:
    """One texture of a shared atlas, packed with a skyline.

    Glyphs are only ever added into free space, never moved or overwritten,
    so draws already recorded this frame keep sampling what they sampled.
    When it is full the page grows: a bigger texture with the old pixels in
    its corner, so glyphs keep their texel positions and only their texture
    coordinates change (``gen``). The old texture is not written again, and
    the frame's draws that use it keep it alive until they are rendered.

    Attributes:
        texture: The pixels, white with coverage in alpha; None until the
            first glyphs are packed, and again once the page is dropped.
        width: Width in texels, a power of two (so its pooled image is
            exactly the page, and the texture coordinates span it).
        height: Height in texels, likewise.
        skyline: The packed area's top edge (see ``_skyline_put``).
        gen: Counts the page's growths; -1 once it is dropped.
    """

    __slots__ = ("texture", "width", "height", "skyline", "gen")

    def __init__(self) -> None:
        side = min(_PAGE_START, _MAX_SIDE)
        self.texture = None
        self.width = self.height = side
        self.skyline = [[0, 0, side]]
        self.gen = 0

    def fit(self, cells: list):
        """Packs cells, growing the page (up to ``_MAX_SIDE`` a side) if they don't fit.

        Args:
            cells: ``(w, h)`` sizes in texels, tallest first.

        Returns:
            Each cell's ``(x, y)``, or None (and the page unchanged) if they
            don't fit even at the largest size.
        """
        width, height = self.width, self.height
        while True:
            sky = [segment[:] for segment in self.skyline]
            if width > self.width:
                sky.append([self.width, 0, width - self.width])
            spots = []
            for w, h in cells:
                spot = _skyline_put(sky, width, height, w, h)
                if spot is None:
                    break
                spots.append(spot)
            else:
                break
            if width >= _MAX_SIDE and height >= _MAX_SIDE:
                return None
            if width <= height and width < _MAX_SIDE:
                width *= 2
            else:
                height *= 2
        self.skyline = sky
        if self.texture is None:
            self.width, self.height = width, height
            self.texture = Texture()
            self.texture.load_data(_blank(width, height))
        elif (width, height) != (self.width, self.height):
            # A new texture rather than a reallocation: draws already
            # recorded this frame still sample the old one, unchanged.
            old = self.texture.read_to_pixels()
            pixels = _blank(width, height)
            pixels[: old.shape[0], : old.shape[1]] = old
            texture = Texture()
            texture.load_data(pixels)
            self.texture = texture
            self.width, self.height = width, height
            self.gen += 1
        return spots

    def write(self, x: int, y: int, coverage: np.ndarray) -> None:
        """Writes a glyph's coverage at texel (x, y), into space no glyph used."""
        h, w = coverage.shape
        block = np.full((h, w, 4), 255, np.uint8)
        block[..., 3] = coverage
        self.texture._slot.image.write(block, size=(w, h), offset=(x, y))


class _SharedAtlas:
    """The glyphs of every TrueTypeFont drawn in one window at one pixel ratio.

    Fonts of every file, size and weight pack into one page, so all the text
    of a frame, drawn in a row, is one TEX segment. A font that doesn't fit
    grows the page, up to ``_MAX_SIDE`` texels a side; past that it starts
    another page, and text from two pages is two segments. After ``_PAGES``
    pages the atlas starts over, and each font packs itself again on its next
    draw. The renderer keeps one per ratio (``Renderer2D.font_atlases``).

    Attributes:
        pages: Its pages; one, unless a page reached ``_MAX_SIDE``.
        fonts: By ``(font file, size)``: ``(page, places)``, where ``places``
            maps a character to ``(left, top, w, h, x, y)`` in device pixels:
            its bitmap's corner relative to the pen on the baseline, its size,
            and its texel position in the page.
    """

    __slots__ = ("pages", "fonts")

    def __init__(self) -> None:
        self.pages = []
        self.fonts = {}

    def add(self, key: tuple, glyphs: dict):
        """Packs a font's glyphs (see ``TrueTypeFont._rasterize``) into one page.

        Returns:
            ``(page, places)`` as kept in ``fonts``, or None if the glyphs
            don't fit in a page of the largest size.
        """
        chars = sorted(glyphs, key=lambda c: glyphs[c][2].shape, reverse=True)
        pad = 2 * _PAD
        cells = [(glyphs[c][2].shape[1] + pad, glyphs[c][2].shape[0] + pad) for c in chars]
        for page in self.pages:
            spots = page.fit(cells)
            if spots is not None:
                break
        else:
            page = _Page()
            spots = page.fit(cells)
            if spots is None:
                return None
            if len(self.pages) >= _PAGES:
                self.drop()
            self.pages.append(page)
        places = {}
        for ch, (x, y) in zip(chars, spots, strict=True):
            left, top, coverage = glyphs[ch]
            page.write(x + _PAD, y + _PAD, coverage)
            h, w = coverage.shape
            places[ch] = (left, top, w, h, x + _PAD, y + _PAD)
        placed = self.fonts[key] = (page, places)
        return placed

    def drop(self) -> None:
        """Empties the atlas; fonts notice (``gen`` is -1) and pack themselves again."""
        for page in self.pages:
            page.gen = -1
            page.texture = None  # freed once the frame's draws that use it are rendered
        self.pages.clear()
        self.fonts.clear()


class _Glyphs:
    """One font's glyphs in a shared atlas at one pixel ratio: what ``draw_string`` reads.

    Attributes:
        renderer: The renderer (window) of the atlas.
        page: The atlas page that holds them.
        gen: ``page.gen`` when ``quads`` were computed; when it differs, the
            page grew or was dropped, and these are stale.
        ratio: The pixel ratio.
        places: Per character, as in ``_SharedAtlas.fonts``.
        quads: Per character, ``(x0, y0, x1, y1, u0, v0, u1, v1)``: the
            bitmap's corners in points relative to the pen on the baseline
            (whole device pixels), and its texture coordinates. Characters
            with no ink (space) are missing.
        runs: Laid-out strings, by ``(text, snapped, line_height)``: per glyph,
            the 8 floats of its record after the matrix, relative to the
            string's origin. Most text (labels) is drawn every frame unchanged.
        run_glyphs: How many glyphs ``runs`` holds, to bound it by size too.
    """

    __slots__ = ("renderer", "page", "gen", "ratio", "places", "quads", "runs", "run_glyphs")

    def __init__(self, renderer, page: _Page, ratio: float, places: dict) -> None:
        self.renderer = renderer
        self.page = page
        self.gen = page.gen
        self.ratio = ratio
        self.places = places
        u0, v0, u1, v1 = page.texture._uv
        ku, kv = (u1 - u0) / page.width, (v1 - v0) / page.height
        inv = 1.0 / ratio
        self.quads = {
            ch: (
                left * inv,
                top * inv,
                (left + w) * inv,
                (top + h) * inv,
                u0 + x * ku,
                v0 + y * kv,
                u0 + (x + w) * ku,
                v0 + (y + h) * kv,
            )
            for ch, (left, top, w, h, x, y) in places.items()
        }
        self.runs = {}
        self.run_glyphs = 0

    @property
    def texture(self) -> Texture:
        return self.page.texture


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
    All fonts share one glyph atlas per window and pixel ratio, so any text
    drawn in a row, in any fonts, sizes and weights, costs one draw call.
    Unlike a ``Texture``, a font is not tied to a window: it rasterizes its
    glyphs again in each new window (a texture made in a closed window
    raises instead).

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
        # Fonts of one file and size share their glyphs in a window's atlas.
        self._key = (str(self.path.resolve()), size)
        # This font's glyphs by pixel ratio: rasterized (``_rasterize``) and as
        # placed in the current window's atlas (``_Glyphs``); _RATIOS of each.
        self._rasters = {}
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

        Raises:
            ValueError: Set to a value that is not a positive finite number.
        """
        return self._line_height

    @line_height.setter
    def line_height(self, value: float) -> None:
        value = float(value)
        if not 0.0 < value < math.inf:
            raise ValueError(f"line_height must be a positive finite number, got {value!r}")
        self._line_height = value

    def _kern(self, pair: str) -> float:
        """Returns (and keeps) the kerning of two characters of the charset, in points."""
        a, b = pair
        length = self._metric.getlength(pair, features=_NO_LIGATURES)
        k = length - self._advances[a] - self._advances[b]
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

    def _rasterize(self, ratio: float) -> dict:
        """Draws every glyph at ``size * ratio`` pixels.

        Returns:
            Per character with ink, ``(left, top, coverage)`` (see ``_glyph``).

        Raises:
            ValueError: The font has no ink for any character of the charset.
        """
        font = _PILImageFont.truetype(str(self.path), self._size * ratio * _SUPERSAMPLE)
        glyphs = {}
        for ch in CHARSET:
            glyph = _glyph(font, ch, _SUPERSAMPLE)
            if glyph is not None:
                glyphs[ch] = glyph
        if not glyphs:
            raise ValueError(
                f"TrueTypeFont: {self.path.name} draws nothing for printable ASCII "
                "(a blank or symbol-only font?)"
            )
        return glyphs

    def _glyphs(self, r, ratio: float) -> _Glyphs:
        """Returns this font's glyphs in renderer ``r``'s atlas at ``ratio``, packing them first.

        The glyphs come from another font of the same file and size already
        in the atlas, or from this font's rasterization at ``ratio`` (kept,
        so a new window only packs them), or are rasterized now.

        Raises:
            ValueError: The glyphs don't fit in the largest atlas page.
        """
        atlases = r.font_atlases
        atlas = atlases.get(ratio)
        if atlas is None:
            if len(atlases) >= _RATIOS:
                atlases.pop(next(iter(atlases))).drop()
            atlas = atlases[ratio] = _SharedAtlas()
        placed = atlas.fonts.get(self._key)
        if placed is None:
            rasters = self._rasters.pop(ratio, None)
            if rasters is None:
                rasters = self._rasterize(ratio)
                if len(self._rasters) >= _RATIOS:
                    del self._rasters[next(iter(self._rasters))]
            self._rasters[ratio] = rasters
            placed = atlas.add(self._key, rasters)
            if placed is None:
                raise ValueError(
                    f"TrueTypeFont: {self._size:g} pt at pixel ratio {ratio:g} needs more than "
                    f"one {_MAX_SIDE}x{_MAX_SIDE} texture; use a smaller size and kiln.scale()"
                )
        glyphs = _Glyphs(r, placed[0], ratio, placed[1])
        if self._atlases.pop(ratio, None) is None and len(self._atlases) >= _RATIOS:
            del self._atlases[next(iter(self._atlases))]
        self._atlases[ratio] = glyphs
        return glyphs

    def _run(self, text: str, glyphs: _Glyphs, snap: bool) -> list:
        """Lays ``text`` out with ``glyphs``, relative to the origin (see ``_Glyphs.runs``).

        Snapped, each glyph's offset from the origin is whole device pixels.
        """
        quads, ratio = glyphs.quads, glyphs.ratio
        inv = 1.0 / ratio
        run = []
        for line, (chars, _) in enumerate(self._lines(text)):
            dy = line * self._line_height
            if snap:
                dy = math.floor(dy * ratio + 0.5) * inv
            for ch, pen in chars:
                q = quads.get(ch)
                if q is not None:
                    dx = math.floor(pen * ratio + 0.5) * inv if snap else pen
                    run.append((dx + q[0], dy + q[1], dx + q[2], dy + q[3], *q[4:]))
        if len(glyphs.runs) >= _RUNS or glyphs.run_glyphs >= _RUN_GLYPHS:
            glyphs.runs.clear()  # changing text (a counter, a log) mustn't grow it forever
            glyphs.run_glyphs = 0
        glyphs.runs[text, snap, self._line_height] = run
        glyphs.run_glyphs += len(run)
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
        scaled it is smooth. Text drawn in a row is one draw call, whatever
        its fonts, so draw text together rather than between shapes.

        Args:
            text: The text, or any object to show with ``str()``.
            x: Left of the pen.
            y: Baseline of the first line.

        Raises:
            RuntimeError: No App is running.
            ValueError: The font draws nothing (a blank font), or its glyphs at
                this size need more than the largest texture.
        """
        if text.__class__ is not str:
            text = str(text)
        r = _state.renderer
        if r.current_target is not None:
            ratio = 1.0  # an Fbo's pixels are points
        else:
            ratio = (round(r.pixel_size[0] * _RATIO_STEP / r.size[0]) or 1) / _RATIO_STEP
        glyphs = self._atlases.get(ratio)
        if glyphs is None or glyphs.renderer is not r or glyphs.gen != glyphs.page.gen:
            glyphs = self._glyphs(r, ratio)  # a new ratio or window, or the atlas page grew
        texture = glyphs.page.texture
        if r.open_batch != TEX or r.open_texture is not texture:
            r.open_segment(TEX, texture)
        m00, m01, m10, m11, tx, ty = r.matrix
        snap = m00 == 1.0 and m01 == 0.0 and m10 == 0.0 and m11 == 1.0
        run = glyphs.runs.get((text, snap, self._line_height))
        if run is None:
            run = self._run(text, glyphs, snap)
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
