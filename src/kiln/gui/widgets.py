"""The controls a Gui panel lays out: each draws its shapes, then its text, and takes input.

A panel draws in passes, all its shapes and then all its text, never control by
control, so the whole panel is one SDF segment and one text segment (every
TrueTypeFont shares one glyph atlas). A control therefore splits its drawing in
two: ``draw_shapes`` and ``draw_text``.
"""

import math

from kiln import _state
from kiln.graphics import draw_rect_rounded, set_color
from kiln.gui import theme
from kiln.gui.parameter import Parameter


def ease(current: float, target: float) -> float:
    """Moves ``current`` toward ``target`` (0 or 1) by one frame of a ``theme.FADE`` fade.

    Timed by Kiln's frame clock (the last frame's duration), never the wall clock.
    """
    step = min(_state.last_frame_time, 0.1) / theme.FADE
    if current < target:
        return min(target, current + step)
    return max(target, current - step)


def rounded(x: float, y: float, w: float, h: float, r: float, rgba) -> None:
    """A filled rounded rectangle in ``rgba``; nothing when fully transparent."""
    if rgba[3] > 0:
        set_color(rgba)
        draw_rect_rounded(x, y, w, h, r)


def lerp(pair: tuple[float, float], t: float) -> float:
    return pair[0] + (pair[1] - pair[0]) * t


class Fonts:
    """The panel's three fonts, made once and shared by every panel, with their cap heights."""

    def __init__(self) -> None:
        from kiln.graphics.truetype import TrueTypeFont

        self.title = TrueTypeFont(*theme.TITLE_FONT)
        self.label = TrueTypeFont(*theme.LABEL_FONT)
        self.value = TrueTypeFont(*theme.VALUE_FONT)
        # Half the cap height: a baseline at row centre + this centres capitals in the row.
        self.half_cap = {
            font: -font.string_bounding_box("H", 0, 0).y / 2
            for font in (self.title, self.label, self.value)
        }

    def draw(self, font, text: str, x: float, cy: float, rgba) -> None:
        """Draws ``text`` from ``x``, centred on ``cy``, snapped to whole points."""
        set_color(rgba)
        font.draw_string(text, round(x), round(cy + self.half_cap[font]))


def _format(value: float, lo: float, hi: float, integer: bool, fmt: str | None = None) -> str:
    if fmt is not None:
        return fmt.format(value)
    if integer:
        return f"{value:,}"
    # Two decimals of the range, at least one: 0-5 shows 1.60, 0.001-0.02 shows 0.0060,
    # 10-300 shows 140.0.
    decimals = max(1, min(6, 2 - math.floor(math.log10(hi - lo))))
    return f"{value:.{decimals}f}"


class Slider:
    """A full-row slider: the name on the left, the value on the right, an edge marker.

    At rest the part up to the value has a neutral fill ending in a thin accent
    marker, which fades out wherever it would pass under the name or the value.
    While dragged it fills with the accent and the marker turns white, fading out
    the same way, so no marker is ever drawn behind the text: the fill's edge shows
    the value there.

    Click jumps to the pointer, drag follows it, Shift drags ``theme.FINE`` as
    far, and a double-click resets the value to its default. A double-click is
    timed by Kiln's frame clock (the frame start), so scripted input is
    deterministic.

    Widget protocol (what a panel calls): ``height`` and ``rect``; input
    ``press(x, y, shift)``, ``drag(x, y, shift)``, ``release(x, y)`` (the
    gesture's button went up there) and ``cancel()`` (the gesture ends without a
    release: the panel was hidden); drawing ``draw_shapes(fonts, accent, hot)``
    then ``draw_text(fonts)``.
    """

    height = theme.ROW

    def __init__(self, param: Parameter, fmt: str | None = None) -> None:
        self.param = param
        self.fmt = fmt
        self.integer = isinstance(param.default, int)
        self.rect = (0.0, 0.0, 0.0, 0.0)
        self.hover = 0.0  # eased 0..1
        self.pressed = 0.0  # eased 0..1
        self.dragging = False
        # While dragging: value = anchor fraction + (x - anchor x) / width * scale.
        self._anchor = (0.0, 0.0, False)  # (x, fraction, shift)
        self._last_x = 0.0
        self._last_click = (-math.inf, 0.0, 0.0)  # (time, x, y)
        self._value_text = ""
        self._value_width = 0.0
        self._name_width: float | None = None  # measured on the first draw

    # --- value <-> position ---------------------------------------------------------------

    def fraction(self) -> float:
        p = self.param
        return min(1.0, max(0.0, (p.value - p.min) / (p.max - p.min)))

    def _set_fraction(self, f: float) -> None:
        p = self.param
        p.value = p.min + min(1.0, max(0.0, f)) * (p.max - p.min)

    # --- input ----------------------------------------------------------------------------

    def press(self, x: float, y: float, shift: bool) -> None:
        now = _state.frame_start
        t, cx, cy = self._last_click
        slop = theme.DOUBLE_CLICK_SLOP
        if now - t < theme.DOUBLE_CLICK and abs(x - cx) <= slop and abs(y - cy) <= slop:
            self.param.reset()
            self._last_click = (-math.inf, 0.0, 0.0)  # a third click starts afresh
            return
        self._last_click = (now, x, y)
        rx, _, rw, _ = self.rect
        self._set_fraction((x - rx) / rw)
        self._anchor = (x, self.fraction(), shift)
        self._last_x = x
        self.dragging = True

    def drag(self, x: float, y: float, shift: bool) -> None:
        if not self.dragging:
            return
        ax, af, ashift = self._anchor
        if shift != ashift:
            # Shift pressed or let go mid-drag: carry on from the last position, at the new speed.
            ax, af = self._last_x, self.fraction()
            self._anchor = (ax, af, shift)
        scale = theme.FINE if shift else 1.0
        self._set_fraction(af + (x - ax) / self.rect[2] * scale)
        self._last_x = x

    def release(self, x: float, y: float) -> None:
        self.dragging = False

    def cancel(self) -> None:
        self.dragging = False

    # --- drawing --------------------------------------------------------------------------

    def _text_clearance(self, fonts: Fonts, left: float, right: float) -> float:
        """1 when [left, right] is clear of the name and the value, 0 under them."""
        x, _, w, _ = self.rect
        inset = theme.TEXT_INSET
        name_end = x + inset + self._name_width
        value_start = x + w - inset - self._value_width
        gap = min(
            max(x + inset - right, left - name_end),
            max(value_start - right, left - (x + w - inset)),
        )
        return min(1.0, max(0.0, gap / theme.MARKER_CLEARANCE))

    def draw_shapes(self, fonts: Fonts, accent: tuple, hot: bool) -> None:
        p = self.param
        if self._name_width is None:
            self._name_width = fonts.label.string_width(p.name)
        text = _format(p.value, p.min, p.max, self.integer, self.fmt)
        if text != self._value_text:
            self._value_text = text
            self._value_width = fonts.value.string_width(text)
        self.hover = ease(self.hover, 1.0 if hot or self.dragging else 0.0)
        self.pressed = ease(self.pressed, 1.0 if self.dragging else 0.0)
        hover, pressed = self.hover, self.pressed
        x, y, w, h = self.rect
        r = theme.ROW_RADIUS
        rounded(x, y, w, h, r, (255, 255, 255, lerp(theme.ROW_ALPHA, hover)))
        fill = max(theme.FILL_MIN, w * self.fraction())
        rounded(x, y, fill, h, r, (255, 255, 255, lerp(theme.TRACK_ALPHA, hover) * (1 - pressed)))
        rounded(x, y, fill, h, r, (*accent, 255 * pressed))
        edge = x + fill
        mw, mh, my = theme.MARKER_WIDTH, h - 2 * theme.MARKER_INSET, y + theme.MARKER_INSET
        clear = self._text_clearance(fonts, edge - mw, edge)
        if clear > 0:
            rounded(edge - mw, my, mw, mh, mw / 2, (*accent, 255 * (1 - pressed) * clear))
        if pressed > 0:
            # The white marker hides where it would overlap the name or the value.
            dw = theme.MARKER_WIDTH_DRAG
            clear = self._text_clearance(fonts, edge - mw, edge - mw + dw)
            white = (*theme.DRAG_MARKER[:3], theme.DRAG_MARKER[3] * pressed * clear)
            rounded(edge - mw, my, dw, mh, dw / 2, white)

    def draw_text(self, fonts: Fonts) -> None:
        x, y, w, h = self.rect
        cy = y + h / 2
        inset = theme.TEXT_INSET
        fonts.draw(fonts.label, self.param.name, x + inset, cy, theme.LABEL_INK)
        value_x = x + w - inset - self._value_width
        fonts.draw(fonts.value, self._value_text, value_x, cy, theme.VALUE_INK)
