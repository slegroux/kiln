"""The controls a Gui panel lays out: each draws its shapes, then its text, and takes input.

A panel draws in passes, all its shapes and then all its text, never control by
control, so the whole panel is one SDF segment and one text segment (every
TrueTypeFont shares one glyph atlas). A control therefore splits its drawing in
two: ``draw_shapes`` and ``draw_text``.
"""

import colorsys
import math
from collections import deque

import numpy as np

from kiln import _state
from kiln.color import Color
from kiln.graphics import (
    draw_circle,
    draw_line,
    draw_lines,
    draw_rect_rounded,
    draw_rectangle,
    fill,
    no_fill,
    set_color,
    set_line_width,
)
from kiln.graphics.mesh import Mesh
from kiln.gui import theme
from kiln.gui.parameter import Parameter


def ease(current: float, target: float, duration: float = theme.FADE) -> float:
    """Moves ``current`` toward ``target`` (0 or 1) by one frame of a ``duration`` fade.

    Timed by Kiln's frame clock (the last frame's duration), never the wall clock.
    """
    step = min(_state.last_frame_time, 0.1) / duration
    if current < target:
        return min(target, current + step)
    return max(target, current - step)


def rounded(x: float, y: float, w: float, h: float, r: float, rgba) -> None:
    """A filled rounded rectangle in ``rgba``; nothing when fully transparent."""
    if rgba[3] > 0:
        set_color(rgba)
        draw_rect_rounded(x, y, w, h, r)


def chevron(cx: float, cy: float, down: bool, alpha: float) -> None:
    """A thin chevron centred on (cx, cy), pointing down when ``down``, else right."""
    set_color(255, 255, 255, alpha)
    set_line_width(1.5)
    if down:
        draw_line(cx - 4, cy - 2, cx, cy + 2)
        draw_line(cx, cy + 2, cx + 4, cy - 2)
    else:
        draw_line(cx - 2, cy - 4, cx + 2, cy)
        draw_line(cx + 2, cy, cx - 2, cy + 4)


def lerp(pair: tuple[float, float], t: float) -> float:
    return pair[0] + (pair[1] - pair[0]) * t


class Fonts:
    """The panel's four fonts, made once and shared by every panel, with their cap heights."""

    def __init__(self) -> None:
        from kiln.graphics.truetype import TrueTypeFont

        self.title = TrueTypeFont(*theme.TITLE_FONT)
        self.label = TrueTypeFont(*theme.LABEL_FONT)
        self.value = TrueTypeFont(*theme.VALUE_FONT)
        self.caption = TrueTypeFont(*theme.CAPTION_FONT)
        # Half the cap height: a baseline at row centre + this centres capitals in the row.
        self.half_cap = {
            font: -font.string_bounding_box("H", 0, 0).y / 2
            for font in (self.title, self.label, self.value, self.caption)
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


class Widget:
    """What every control is: a row the panel lays out, hit-tests, draws and feeds input.

    Widget protocol (what a panel calls): ``height`` and ``rect`` (set by the
    panel's layout); input ``press(x, y, shift)``, ``drag(x, y, shift)``,
    ``release(x, y)`` (the gesture's button went up there) and ``cancel()`` (the
    gesture ends without a release: the panel was hidden); drawing
    ``draw_shapes(fonts, accent, hot)`` then ``draw_text(fonts)``. ``hot`` is true
    while the pointer is on the widget. A widget that is read-only or has nothing
    to do with a press needs no input methods.

    Optional hooks, each with a default that does nothing:

    - ``cursor_at(x, y)``: the cursor over (x, y) of the row; the class's ``cursor``
      unless a part of the row wants another (a knob, a handle).
    - ``scroll(x, y, dx, dy) -> bool``: a scroll over the row; True if it used it.
      The panel swallows a scroll over it either way.
    - ``key(event) -> bool``: a key press while the widget has the keyboard focus
      (``gui._layer.focus = widget``); True consumes it, and its release too. Esc
      and Tab come here first, so a focused widget can keep them.
    - ``blur()``: the focus went elsewhere (a press off the widget, the panel hidden).
    - ``parameters()``: the Parameters the widget edits (presets save them by path).
    - ``draw_gradients()`` then ``draw_marks(accent)``: two more passes, after every
      widget's ``draw_shapes`` and before any text, for what a gradient mesh needs
      under it and above it (a colour picker's field, then its handles). A panel
      with no such widget draws no segment for them.

    Every widget takes an optional ``tip``, the tooltip the layer shows after
    ``theme.TIP_DELAY`` of hover (one per row). ``cursor`` is the cursor shown over
    it: ``"hand"`` for a click, ``"resize"`` for a horizontal drag, None for the
    arrow. ``gui`` is the Gui it is on and ``folder`` the Folder it sits in (None at
    the top level), both set when the panel adds it; ``hidden`` is true while
    that folder, or any outside it, is collapsed: a hidden widget is not laid out,
    drawn or hit-tested, and its ``rect`` is stale.
    """

    height = theme.ROW
    cursor: str | None = None
    saved = True  # whether presets hold its Parameters; False for a read-only row

    def __init__(self, tip: str | None = None) -> None:
        self.tip = tip or None
        self.rect = (0.0, 0.0, 0.0, 0.0)
        self.hover = 0.0  # eased 0..1
        self.gui = None
        self.folder: Folder | None = None

    @property
    def hidden(self) -> bool:
        folder = self.folder
        while folder is not None:
            if folder.collapsed:
                return True
            folder = folder.folder
        return False

    def contains(self, x: float, y: float) -> bool:
        rx, ry, rw, rh = self.rect
        return rx <= x <= rx + rw and ry <= y <= ry + rh

    def parameters(self) -> tuple[Parameter, ...]:
        param = getattr(self, "param", None)
        return () if param is None else (param,)

    def cursor_at(self, x: float, y: float) -> str | None:
        return self.cursor

    def press(self, x: float, y: float, shift: bool) -> None:
        pass

    def drag(self, x: float, y: float, shift: bool) -> None:
        pass

    def release(self, x: float, y: float) -> None:
        pass

    def cancel(self) -> None:
        pass

    def scroll(self, x: float, y: float, dx: float, dy: float) -> bool:
        return False

    def key(self, event) -> bool:
        return False

    def blur(self) -> None:
        pass

    def draw_shapes(self, fonts: Fonts, accent: tuple, hot: bool) -> None:
        pass

    def draw_gradients(self) -> None:
        pass

    def draw_marks(self, accent: tuple) -> None:
        pass

    def draw_text(self, fonts: Fonts) -> None:
        pass


class Popup:
    """Something drawn above every panel while open, such as a dropdown's list.

    Open one with ``gui._layer.open_popup(popup)``; only one is open at a time.
    While it is open the layer hit-tests it before every panel: a press on it
    (``contains``) goes to ``press`` and the moves and release that follow to
    ``drag`` and ``release``, as a panel's would; a scroll on it goes to
    ``scroll``; a key press goes to ``key`` first, and Esc closes it if ``key``
    did not take it. A press anywhere else closes it and goes nowhere: not to a
    panel, not to the App. Hover beneath it is off, tooltips are hidden, and it
    is drawn after every panel (``draw_shapes`` then ``draw_text``, two segments,
    budgeted as ``theme.POPUP_SEGMENTS``).

    ``gui._layer.close_popup()`` closes it, from the popup itself (an option was
    picked) or anywhere else; the layer then calls ``close()``. Hiding or
    removing the panel of its ``widget`` closes it too.

    Args:
        widget: The widget that opened it, or None.
    """

    cursor: str | None = None

    def __init__(self, widget: Widget | None = None) -> None:
        self.widget = widget

    def contains(self, x: float, y: float) -> bool:
        return False

    def cursor_at(self, x: float, y: float) -> str | None:
        return self.cursor

    def press(self, x: float, y: float, shift: bool) -> None:
        pass

    def drag(self, x: float, y: float, shift: bool) -> None:
        pass

    def release(self, x: float, y: float) -> None:
        pass

    def cancel(self) -> None:
        pass

    def scroll(self, x: float, y: float, dx: float, dy: float) -> bool:
        return False

    def key(self, event) -> bool:
        return False

    def close(self) -> None:
        pass

    def draw_shapes(self, fonts: Fonts) -> None:
        pass

    def draw_text(self, fonts: Fonts) -> None:
        pass


class Slider(Widget):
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
    """

    cursor = "resize"

    def __init__(self, param: Parameter, fmt: str | None = None, tip: str | None = None) -> None:
        super().__init__(tip)
        self.param = param
        self.fmt = fmt
        self.integer = isinstance(param.default, int)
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


class Toggle(Widget):
    """A pill switch: the name on the left, the pill on the right.

    A press flips the Parameter (a bool). The knob travels over
    ``theme.TOGGLE_FADE``, timed by the frame clock, and the pill fills with the
    accent as it goes. A toggle that was not drawn last frame (its first draw, or its
    folder or panel folded or hidden) shows its state at once rather than easing from a
    stale one.
    """

    cursor = "hand"

    def __init__(self, param: Parameter, tip: str | None = None) -> None:
        super().__init__(tip)
        self.param = param
        self.knob = float(param.value)  # eased 0 (off) .. 1 (on)
        self._drawn: int | None = None  # the frame it was last drawn

    def press(self, x: float, y: float, shift: bool) -> None:
        self.param.value = not self.param.value

    def draw_shapes(self, fonts: Fonts, accent: tuple, hot: bool) -> None:
        self.hover = ease(self.hover, 1.0 if hot else 0.0)
        frame, target = _state.frame_num, float(self.param.value)
        if self._drawn is None or frame - self._drawn > 1:
            self.knob = target
        self._drawn = frame
        self.knob = k = ease(self.knob, target, theme.TOGGLE_FADE)
        x, y, w, h = self.rect
        rounded(x, y, w, h, theme.ROW_RADIUS, (255, 255, 255, lerp(theme.ROW_ALPHA, self.hover)))
        pw, ph = theme.PILL
        px, py = x + w - pw - theme.PILL_INSET, y + (h - ph) / 2
        rounded(px, py, pw, ph, ph / 2, (255, 255, 255, theme.PILL_OFF_ALPHA * (1 - k)))
        rounded(px, py, pw, ph, ph / 2, (*accent, theme.PILL_ON_ALPHA * k))
        edge = (ph - 2 * theme.KNOB_RADIUS) / 2 + theme.KNOB_RADIUS
        set_color(255, 255, 255, lerp(theme.KNOB_ALPHA, k))
        draw_circle(px + edge + (pw - 2 * edge) * k, py + ph / 2, theme.KNOB_RADIUS)

    def draw_text(self, fonts: Fonts) -> None:
        x, y, _, h = self.rect
        fonts.draw(fonts.label, self.param.name, x + theme.TEXT_INSET, y + h / 2, theme.LABEL_INK)


class Button(Widget):
    """A full-row button that calls ``on_click`` once when released inside it.

    The fill turns the accent colour while it is pressed; moving off it and
    releasing there cancels the click.
    """

    height = theme.BUTTON
    cursor = "hand"

    def __init__(self, name: str, on_click, tip: str | None = None) -> None:
        super().__init__(tip)
        self.name = name
        self.on_click = on_click
        self.down = False  # pressed, and not yet released or cancelled
        self.pressed = 0.0  # eased 0..1: down with the pointer on the button
        self._inside = False
        self._name_width: float | None = None

    def press(self, x: float, y: float, shift: bool) -> None:
        self.down = self._inside = True

    def drag(self, x: float, y: float, shift: bool) -> None:
        self._inside = self.contains(x, y)

    def release(self, x: float, y: float) -> None:
        fire = self.down and self.contains(x, y)
        self.down = self._inside = False
        if fire:
            self.on_click()

    def cancel(self) -> None:
        self.down = self._inside = False

    def draw_shapes(self, fonts: Fonts, accent: tuple, hot: bool) -> None:
        if self._name_width is None:
            self._name_width = fonts.title.string_width(self.name)
        self.hover = ease(self.hover, 1.0 if hot else 0.0)
        self.pressed = ease(self.pressed, 1.0 if self.down and self._inside else 0.0)
        x, y, w, h = self.rect
        r = theme.BUTTON_RADIUS
        rounded(x, y, w, h, r, (255, 255, 255, lerp(theme.BUTTON_ALPHA, self.hover)))
        rounded(x, y, w, h, r, (*accent, theme.BUTTON_PRESSED * self.pressed))

    def draw_text(self, fonts: Fonts) -> None:
        x, y, w, h = self.rect
        fonts.draw(
            fonts.title, self.name, x + (w - self._name_width) / 2, y + h / 2, theme.BUTTON_INK
        )


class Label(Widget):
    """A read-only row: the name on the left, the value on the right, both dim.

    The value is its Parameter's text, and may change every frame; the width the
    right alignment needs is measured again only when the text changes.
    """

    height = theme.LABEL_ROW
    saved = False

    def __init__(self, param: Parameter, tip: str | None = None) -> None:
        super().__init__(tip)
        self.param = param
        self._text = ""
        self._width = 0.0

    def draw_shapes(self, fonts: Fonts, accent: tuple, hot: bool) -> None:
        text = self.param.value
        if text != self._text:
            self._text = text
            self._width = fonts.value.string_width(text)

    def draw_text(self, fonts: Fonts) -> None:
        x, y, w, h = self.rect
        cy = y + h / 2
        inset = theme.TEXT_INSET
        fonts.draw(fonts.value, self.param.name, x + inset, cy, theme.READOUT_NAME_INK)
        fonts.draw(
            fonts.value, self._text, x + w - inset - self._width, cy, theme.READOUT_VALUE_INK
        )


class Folder(Widget):
    """A caption row with a chevron; a press folds or unfolds the widgets made inside it."""

    height = theme.FOLDER
    cursor = "hand"

    def __init__(self, name: str, collapsed: bool = False, tip: str | None = None) -> None:
        super().__init__(tip)
        self.name = name  # as given: the folder part of its Parameters' paths
        self.caption = name.upper()
        self.collapsed = collapsed

    def press(self, x: float, y: float, shift: bool) -> None:
        self.collapsed = not self.collapsed

    def draw_shapes(self, fonts: Fonts, accent: tuple, hot: bool) -> None:
        self.hover = ease(self.hover, 1.0 if hot else 0.0)
        x, y, _, h = self.rect
        alpha = lerp(theme.FOLDER_CHEVRON_ALPHA, self.hover)
        chevron(x + theme.FOLDER_CHEVRON_X, y + h / 2, not self.collapsed, alpha)

    def draw_text(self, fonts: Fonts) -> None:
        x, y, _, h = self.rect
        ink = (255, 255, 255, lerp(theme.CAPTION_ALPHA, self.hover))
        fonts.draw(fonts.caption, self.caption, x + theme.FOLDER_TEXT_X, y + h / 2, ink)


class Graph(Widget):
    """A read-only monitor: the name and current value on the left, a line of recent values.

    Calls ``fn()`` once per frame it is drawn and keeps the last
    ``theme.GRAPH_HISTORY`` values, clamped to [lo, hi]. The line is one
    ``draw_lines`` call, whatever its length. It takes no input.
    """

    height = theme.GRAPH_ROW
    saved = False

    def __init__(self, name: str, fn, lo: float, hi: float, tip: str | None = None) -> None:
        super().__init__(tip)
        self.name, self.fn, self.lo, self.hi = name, fn, lo, hi
        self.history: deque[float] = deque(maxlen=theme.GRAPH_HISTORY)
        self.current = 0.0  # fn() as last read, unclamped
        self._text = ""
        self._drawn: int | None = None  # the frame it last read fn()

    def draw_shapes(self, fonts: Fonts, accent: tuple, hot: bool) -> None:
        if self._drawn != _state.frame_num:  # a second draw in one frame must not double-read
            self._drawn = _state.frame_num
            self.current = value = float(self.fn())
            self.history.append(min(self.hi, max(self.lo, value)) if value == value else self.lo)
            self._text = _format(self.current, self.lo, self.hi, False)
        x, y, w, h = self.rect
        rounded(x, y, w, h, theme.ROW_RADIUS, (255, 255, 255, theme.ROW_ALPHA[0]))
        gx = x + theme.MONITOR_X
        gy, gw, gh = y + theme.GRAPH_INSET, w - theme.MONITOR_X - theme.GRAPH_INSET, h
        gh -= 2 * theme.GRAPH_INSET
        rounded(gx, gy, gw, gh, theme.ROW_RADIUS, (255, 255, 255, theme.MONITOR_WELL_ALPHA))
        n = len(self.history)
        if n < 2:
            return
        values = np.fromiter(self.history, float, n)
        fraction = (values - self.lo) / (self.hi - self.lo)
        pad = theme.GRAPH_PAD
        # The newest value sits at the right edge; the line grows in from there.
        spacing = (gw - 2 * pad) / (theme.GRAPH_HISTORY - 1)
        px = gx + gw - pad - np.arange(n - 1, -1, -1) * spacing
        py = gy + gh - pad - fraction * (gh - 2 * pad)
        points = np.column_stack([px, py])
        set_line_width(theme.GRAPH_LINE)
        draw_lines(points[:-1], points[1:], (*accent, 255))

    def draw_text(self, fonts: Fonts) -> None:
        x, y, _, h = self.rect
        fonts.draw(fonts.label, self.name, x + theme.TEXT_INSET, y + h / 2 - 8, theme.LABEL_INK)
        fonts.draw(fonts.value, self._text, x + theme.TEXT_INSET, y + h / 2 + 9, theme.VALUE_INK)


class Meter(Widget):
    """A read-only monitor: the name on the left, a row of segments lit up to the level.

    The level is ``fn()`` clamped to [0, 1], read once per frame it is drawn.
    A peak marker jumps to a higher level, stays ``theme.METER_HOLD`` seconds,
    then falls at ``theme.METER_FALL`` per second, on the frame clock.
    """

    saved = False

    def __init__(self, name: str, fn, tip: str | None = None) -> None:
        super().__init__(tip)
        self.name, self.fn = name, fn
        self.level = 0.0
        self.peak = 0.0
        self._hold = 0.0  # seconds of hold left on the peak
        self._drawn: int | None = None

    def draw_shapes(self, fonts: Fonts, accent: tuple, hot: bool) -> None:
        if self._drawn != _state.frame_num:
            self._drawn = _state.frame_num
            value = float(self.fn())
            self.level = min(1.0, max(0.0, value)) if value == value else 0.0
            dt = min(_state.last_frame_time, 0.1)
            if self.level >= self.peak:
                self.peak, self._hold = self.level, theme.METER_HOLD
            elif self._hold > 0:
                self._hold -= dt
            else:
                self.peak = max(self.level, self.peak - theme.METER_FALL * dt)
        x, y, w, h = self.rect
        rounded(x, y, w, h, theme.ROW_RADIUS, (255, 255, 255, theme.ROW_ALPHA[0]))
        mx, n = x + theme.MONITOR_X, theme.METER_SEGMENTS
        mw = w - theme.MONITOR_X - theme.GRAPH_INSET
        step = mw / n
        for i in range(n):
            t = (i + 0.5) / n
            ink = theme.METER_COLORS[0 if t < 0.6 else 1 if t < 0.85 else 2]
            rounded(
                mx + i * step + 1,
                y + theme.METER_INSET,
                step - 2,
                h - 2 * theme.METER_INSET,
                1.5,
                (*ink, theme.METER_LIT if t <= self.level else theme.METER_UNLIT),
            )
        rounded(
            mx + self.peak * (mw - 2),
            y + theme.METER_INSET - 2,
            2,
            h - 2 * theme.METER_INSET + 4,
            1,
            theme.METER_PEAK,
        )

    def draw_text(self, fonts: Fonts) -> None:
        x, y, _, h = self.rect
        fonts.draw(fonts.label, self.name, x + theme.TEXT_INSET, y + h / 2, theme.LABEL_INK)


class ColorPicker(Widget):
    """A swatch row that opens into an HSV square, a hue bar and an alpha bar.

    The row shows the name, the colour as ``#RRGGBB`` and a swatch; a press on it
    opens or closes the picker below it (the row grows, and the panel with it).
    In the square, saturation grows to the right and value upwards, so its corners
    are white, the pure hue, and black; the bars set the hue and the alpha. A drag
    that starts on a part stays on it, and clamps at its edges. The Parameter holds
    a ``kiln.Color``; the picker remembers its own hue, so a grey or a black does
    not forget it, and follows the Parameter when the sketch sets it.

    The gradients are one small mesh of per-vertex colours (18 triangles), drawn
    between the shapes and the handles: with the picker open the panel costs
    two more segments, and none when it is closed.
    """

    cursor = "hand"
    SQUARE = 96  # the square's height
    BAR = 10  # a bar's height
    SPACE = 8  # between the square and the bars
    EDGE = 4  # the row to the square, and the last bar to the row's end
    HUE_STOPS = (
        (255, 0, 0),
        (255, 255, 0),
        (0, 255, 0),
        (0, 255, 255),
        (0, 0, 255),
        (255, 0, 255),
        (255, 0, 0),
    )

    def __init__(self, param: Parameter, tip: str | None = None) -> None:
        super().__init__(tip)
        self.param = param
        self.open = False
        self.part: str | None = None  # "square", "hue" or "alpha" while one is dragged
        self.h = self.s = self.v = 0.0
        self.a = 1.0
        self._seen: Color | None = (
            None  # the colour this picker last read from or wrote to the Parameter
        )
        self._mesh = Mesh()
        self._mesh_key = None
        self._hex = ""
        self._hex_width = 0.0
        self._name_width: float | None = None
        self._sync()

    @property
    def height(self) -> float:
        if not self.open:
            return theme.ROW
        return theme.ROW + 2 * self.EDGE + self.SQUARE + 2 * self.SPACE + 2 * self.BAR

    # --- colour <-> the Parameter -----------------------------------------------------------

    def _sync(self) -> None:
        """Takes the Parameter's colour when something else set it; greys keep their hue."""
        value = self.param.value
        if self._seen is not None and value == self._seen:
            return
        self._seen = Color(*value)
        r, g, b, a = value
        h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
        if v > 0:
            self.s = s
            if s > 0:
                self.h = h
        self.v, self.a = v, a / 255

    def _write(self) -> None:
        r, g, b = colorsys.hsv_to_rgb(self.h, self.s, self.v)
        self.param.value = Color(r * 255, g * 255, b * 255, self.a * 255)
        self._seen = Color(*self.param.value)

    def _parts(self) -> tuple[tuple, tuple, tuple]:
        """The square, the hue bar and the alpha bar as (x, y, w, h)."""
        x, y, w, _ = self.rect
        square = (x, y + theme.ROW + self.EDGE, w, self.SQUARE)
        hue = (x, square[1] + self.SQUARE + self.SPACE, w, self.BAR)
        alpha = (x, hue[1] + self.BAR + self.SPACE, w, self.BAR)
        return square, hue, alpha

    def _part_at(self, y: float) -> str | None:
        """The part a press at ``y`` belongs to (a few points of slop around each)."""
        found = None
        for name, (_, py, _, ph) in zip(("square", "hue", "alpha"), self._parts(), strict=True):
            if py - self.EDGE <= y <= py + ph + self.EDGE:
                found = name
        return found

    # --- input ------------------------------------------------------------------------------

    def press(self, x: float, y: float, shift: bool) -> None:
        if y < self.rect[1] + theme.ROW:
            self.open = not self.open
            self.part = None
            return
        self.part = self._part_at(y) if self.open else None
        self.drag(x, y, shift)

    def drag(self, x: float, y: float, shift: bool) -> None:
        if self.part is None:
            return
        self._sync()
        square, hue, alpha = self._parts()
        if self.part == "square":
            self.s = min(1.0, max(0.0, (x - square[0]) / square[2]))
            self.v = 1 - min(1.0, max(0.0, (y - square[1]) / square[3]))
        elif self.part == "hue":
            self.h = min(0.999, max(0.0, (x - hue[0]) / hue[2]))
        else:
            self.a = min(1.0, max(0.0, (x - alpha[0]) / alpha[2]))
        self._write()

    def release(self, x: float, y: float) -> None:
        self.part = None

    def cancel(self) -> None:
        self.part = None

    def cursor_at(self, x: float, y: float) -> str | None:
        if not self.open or y < self.rect[1] + theme.ROW:
            return "hand"
        return "hand" if self._part_at(y) in (None, "square") else "resize"

    # --- drawing ----------------------------------------------------------------------------

    def draw_shapes(self, fonts: Fonts, accent: tuple, hot: bool) -> None:
        self._sync()
        if self._name_width is None:
            self._name_width = fonts.label.string_width(self.param.name)
        r, g, b, _ = self.param.value
        text = f"#{round(r):02X}{round(g):02X}{round(b):02X}"
        if text != self._hex:
            self._hex = text
            self._hex_width = fonts.value.string_width(text)
        self.hover = ease(self.hover, 1.0 if hot or self.part else 0.0)
        x, y, w, _ = self.rect
        rounded(
            x, y, w, theme.ROW, theme.ROW_RADIUS, (255, 255, 255, lerp(theme.ROW_ALPHA, self.hover))
        )
        sx, sy = x + w - 28, y + (theme.ROW - 14) / 2
        r, g, b, a = self.param.value
        rounded(sx, sy, 20, 14, 4, (r, g, b, a))
        no_fill()
        set_line_width(1)
        rounded(sx, sy, 20, 14, 4, (255, 255, 255, 60))
        fill()
        if self.open:
            _, _, alpha = self._parts()
            # A checkerboard under the alpha bar, so a see-through colour shows as such.
            set_color(40, 40, 40)
            draw_rectangle(*alpha)
            set_color(70, 70, 70)
            cells = int(alpha[2] // 5)
            for i in range(cells):
                draw_rectangle(alpha[0] + i * 5, alpha[1] + (i % 2) * 5, 5, 5)

    def draw_gradients(self) -> None:
        if not self.open:
            return
        key = (self.rect, round(self.h, 4), tuple(self.param.value[:3]))
        if key != self._mesh_key:
            self._mesh_key = key
            self._build_mesh()
        set_color(255, 255, 255)
        self._mesh.draw()

    def _build_mesh(self) -> None:
        """Quads in window points, 255-scale colours: the field, then the hue and alpha bars."""
        (sx, sy, sw, sh), (hx, hy, hw, hh), (ax, ay, aw, ah) = self._parts()
        quads = []  # (x0, y0, x1, y1, top-left, top-right, bottom-right, bottom-left)
        hue = tuple(c * 255 for c in colorsys.hsv_to_rgb(self.h, 1, 1))
        white, clear, black = (255, 255, 255, 255), (0, 0, 0, 0), (0, 0, 0, 255)
        pure = (*hue, 255)
        # White to the pure hue across, then black fading in downwards: v * (white to hue) exactly.
        quads.append((sx, sy, sx + sw, sy + sh, white, pure, pure, white))
        quads.append((sx, sy, sx + sw, sy + sh, clear, clear, black, black))
        stops = self.HUE_STOPS
        for i in range(6):
            x0, x1 = hx + hw * i / 6, hx + hw * (i + 1) / 6
            left, right = (*stops[i], 255), (*stops[i + 1], 255)
            quads.append((x0, hy, x1, hy + hh, left, right, right, left))
        r, g, b = self.param.value[:3]
        quads.append(
            (ax, ay, ax + aw, ay + ah, (r, g, b, 0), (r, g, b, 255), (r, g, b, 255), (r, g, b, 0))
        )
        vertices, colors = [], []
        for x0, y0, x1, y1, tl, tr, br, bl in quads:
            for point, color in (
                ((x0, y0), tl),
                ((x1, y0), tr),
                ((x1, y1), br),
                ((x0, y0), tl),
                ((x1, y1), br),
                ((x0, y1), bl),
            ):
                vertices.append(point)
                colors.append(color)
        self._mesh.set_vertices(np.array(vertices, np.float32))
        self._mesh.set_colors(np.array(colors, np.float32))

    def draw_marks(self, accent: tuple) -> None:
        if not self.open:
            return
        square, hue, alpha = self._parts()
        kx, ky = square[0] + self.s * square[2], square[1] + (1 - self.v) * square[3]
        no_fill()
        set_line_width(2.5)
        set_color(0, 0, 0, 90)
        draw_circle(kx, ky, 7.5)
        set_line_width(2)
        set_color(255, 255, 255, 250)
        draw_circle(kx, ky, 6.5)
        fill()
        for (_, by, _, _), (bx0, _, bw, _), t in ((hue, hue, self.h), (alpha, alpha, self.a)):
            bx = bx0 + t * bw
            rounded(bx - 3.5, by - 3.5, 7, self.BAR + 7, 3, (0, 0, 0, 90))
            rounded(bx - 2.5, by - 2.5, 5, self.BAR + 5, 2.5, (255, 255, 255, 250))

    def draw_text(self, fonts: Fonts) -> None:
        x, y, w, _ = self.rect
        cy = y + theme.ROW / 2
        fonts.draw(fonts.label, self.param.name, x + theme.TEXT_INSET, cy, theme.LABEL_INK)
        fonts.draw(fonts.value, self._hex, x + w - 36 - self._hex_width, cy, theme.VALUE_INK)


def _decimals(lo: float, hi: float) -> int:
    """The decimals a number in [lo, hi] shows: two of the range, at least one (as a slider's)."""
    return max(1, min(6, 2 - math.floor(math.log10(hi - lo))))


def is_double_click(widget: Widget, x: float, y: float) -> bool:
    """True when this press (x, y) is the second of a double-click on ``widget``.

    Timed by the frame clock, like the slider's; a third click starts afresh. The
    widget keeps its last click in ``_last_click`` (``(time, x, y)``).
    """
    now = _state.frame_start
    t, cx, cy = widget._last_click
    slop = theme.DOUBLE_CLICK_SLOP
    if now - t < theme.DOUBLE_CLICK and abs(x - cx) <= slop and abs(y - cy) <= slop:
        widget._last_click = (-math.inf, 0.0, 0.0)
        return True
    widget._last_click = (now, x, y)
    return False


class XYPad(Widget):
    """A square pad for a pair of numbers: the name and the two values on the left.

    The handle sits where the value is, with a crosshair through the pad's centre.
    Click jumps the handle to the pointer, drag follows it (and clamps at the pad's
    edges), Shift drags ``theme.FINE`` as far, and a double-click resets both
    numbers. ``y`` grows downward, as window coordinates do: the pad's top left is
    (min, min) and its bottom right (max, max).
    """

    height = 110
    LABEL_W = 74  # row edge to the pad
    INSET = 8  # the pad's edge to the handle's extreme position

    def __init__(self, param: Parameter, tip: str | None = None) -> None:
        super().__init__(tip)
        self.param = param
        self.dragging = False
        self._anchor = (0.0, 0.0, 0.0, 0.0, False)  # (pointer x, y, fraction x, y, shift)
        self._last = (0.0, 0.0)
        self._last_click = (-math.inf, 0.0, 0.0)
        self._text = ("", "")

    def _pad(self) -> tuple[float, float, float, float]:
        x, y, w, h = self.rect
        return x + self.LABEL_W, y, w - self.LABEL_W, h

    def _span(self) -> tuple[float, float, float, float]:
        """The area the handle travels: the pad less the inset, as (x, y, w, h)."""
        px, py, pw, ph = self._pad()
        i = self.INSET
        return px + i, py + i, pw - 2 * i, ph - 2 * i

    def fractions(self) -> tuple[float, float]:
        p = self.param
        span = p.max - p.min
        return tuple(min(1.0, max(0.0, (v - p.min) / span)) for v in p.value)

    def _set_fractions(self, fx: float, fy: float) -> None:
        p = self.param
        span = p.max - p.min
        self.param.value = tuple(p.min + min(1.0, max(0.0, f)) * span for f in (fx, fy))

    def contains_pad(self, x: float, y: float) -> bool:
        px, py, pw, ph = self._pad()
        return px <= x <= px + pw and py <= y <= py + ph

    def cursor_at(self, x: float, y: float) -> str | None:
        return "hand" if self.contains_pad(x, y) else None

    def press(self, x: float, y: float, shift: bool) -> None:
        if not self.contains_pad(x, y):
            return
        if is_double_click(self, x, y):
            self.param.reset()
            return
        sx, sy, sw, sh = self._span()
        self._set_fractions((x - sx) / sw, (y - sy) / sh)
        self._anchor = (x, y, *self.fractions(), shift)
        self._last = (x, y)
        self.dragging = True

    def drag(self, x: float, y: float, shift: bool) -> None:
        if not self.dragging:
            return
        ax, ay, fx, fy, ashift = self._anchor
        if shift != ashift:
            # Shift pressed or let go mid-drag: carry on from the last position, at the new speed.
            ax, ay = self._last
            fx, fy = self.fractions()
            self._anchor = (ax, ay, fx, fy, shift)
        scale = theme.FINE if shift else 1.0
        _, _, sw, sh = self._span()
        self._set_fractions(fx + (x - ax) / sw * scale, fy + (y - ay) / sh * scale)
        self._last = (x, y)

    def release(self, x: float, y: float) -> None:
        self.dragging = False

    def cancel(self) -> None:
        self.dragging = False

    def draw_shapes(self, fonts: Fonts, accent: tuple, hot: bool) -> None:
        p = self.param
        decimals = _decimals(p.min, p.max)
        self._text = tuple(f"{v:+.{decimals}f}" for v in p.value)
        self.hover = ease(self.hover, 1.0 if hot or self.dragging else 0.0)
        px, py, pw, ph = self._pad()
        rounded(
            px, py, pw, ph, theme.ROW_RADIUS, (255, 255, 255, lerp(theme.ROW_ALPHA, self.hover))
        )
        set_color(255, 255, 255, 22)
        draw_rectangle(px + pw / 2, py + 6, 1, ph - 12)
        draw_rectangle(px + 6, py + ph / 2, pw - 12, 1)
        sx, sy, sw, sh = self._span()
        fx, fy = self.fractions()
        kx, ky = sx + fx * sw, sy + fy * sh
        set_color(*accent, 60)
        draw_circle(kx, ky, 12)
        set_color(*accent, 255)
        draw_circle(kx, ky, 6)
        set_color(255, 255, 255, 255)
        draw_circle(kx, ky, 2.5)

    def draw_text(self, fonts: Fonts) -> None:
        x, y, _, _ = self.rect
        inset = theme.TEXT_INSET
        fonts.draw(fonts.label, self.param.name, x + inset, y + 14, theme.LABEL_INK)
        for i, text in enumerate(self._text):
            fonts.draw(fonts.value, text, x + inset, y + 36 + i * 15, theme.READOUT_VALUE_INK)


class RangeSlider(Widget):
    """A track with two handles for a (low, high) pair: the name left, "low-high" right.

    A press grabs the nearer handle (when both are at one point, the one on the side
    of the press) and moves it to the pointer; a drag follows, and the handles never
    cross. Shift drags ``theme.FINE`` as far, and a double-click resets both.
    """

    cursor = "resize"
    LABEL_W = 74  # row edge to the track
    VALUE_W = 64  # the track's end to the row's, for the values
    GRAB = 8  # how near a handle the pointer is "on" it, for the cursor

    def __init__(self, param: Parameter, fmt: str | None = None, tip: str | None = None) -> None:
        super().__init__(tip)
        self.param = param
        self.fmt = fmt
        self.which: int | None = None  # 0 (low) or 1 (high) while a handle is held
        self._anchor = (0.0, 0.0, False)  # (pointer x, the handle's value, shift)
        self._last_x = 0.0
        self._last_click = (-math.inf, 0.0, 0.0)
        self._text = ""
        self._text_width = 0.0

    def _track(self) -> tuple[float, float]:
        x, _, w, _ = self.rect
        return x + self.LABEL_W, w - self.LABEL_W - self.VALUE_W

    def _x_of(self, value: float) -> float:
        tx, tw = self._track()
        return tx + (value - self.param.min) / (self.param.max - self.param.min) * tw

    def _value_at(self, x: float) -> float:
        p = self.param
        tx, tw = self._track()
        return p.min + min(1.0, max(0.0, (x - tx) / tw)) * (p.max - p.min)

    def _nearest(self, x: float) -> int:
        lo, hi = self.param.value
        flo, fhi = self._x_of(lo), self._x_of(hi)
        if flo == fhi:
            return 0 if x < flo else 1
        return 0 if abs(x - flo) <= abs(x - fhi) else 1

    def _move(self, which: int, value: float) -> None:
        lo, hi = self.param.value
        self.param.value = (min(value, hi), hi) if which == 0 else (lo, max(value, lo))

    def cursor_at(self, x: float, y: float) -> str | None:
        near = any(abs(x - self._x_of(v)) <= self.GRAB for v in self.param.value)
        return "hand" if near else "resize"

    def press(self, x: float, y: float, shift: bool) -> None:
        if is_double_click(self, x, y):
            self.param.reset()
            return
        self.which = self._nearest(x)
        self._move(self.which, self._value_at(x))
        self._anchor = (x, self.param.value[self.which], shift)
        self._last_x = x

    def drag(self, x: float, y: float, shift: bool) -> None:
        if self.which is None:
            return
        ax, av, ashift = self._anchor
        if shift != ashift:
            ax, av = self._last_x, self.param.value[self.which]
            self._anchor = (ax, av, shift)
        scale = theme.FINE if shift else 1.0
        p = self.param
        tw = self._track()[1]
        v = av + (x - ax) / tw * (p.max - p.min) * scale
        self._move(self.which, min(p.max, max(p.min, v)))
        self._last_x = x

    def release(self, x: float, y: float) -> None:
        self.which = None

    def cancel(self) -> None:
        self.which = None

    def draw_shapes(self, fonts: Fonts, accent: tuple, hot: bool) -> None:
        p = self.param
        lo, hi = p.value
        dec = _decimals(p.min, p.max)
        text = (
            f"{self.fmt.format(lo)}-{self.fmt.format(hi)}"
            if self.fmt
            else f"{lo:.{dec}f}-{hi:.{dec}f}"
        )
        if text != self._text:
            self._text = text
            self._text_width = fonts.value.string_width(text)
        self.hover = ease(self.hover, 1.0 if hot or self.which is not None else 0.0)
        x, y, w, h = self.rect
        rounded(x, y, w, h, theme.ROW_RADIUS, (255, 255, 255, lerp(theme.ROW_ALPHA, self.hover)))
        tx, tw = self._track()
        cy = y + h / 2
        rounded(tx, cy - 2, tw, 4, 2, (255, 255, 255, 40))
        flo, fhi = self._x_of(lo), self._x_of(hi)
        rounded(flo, cy - 2, fhi - flo, 4, 2, (*accent, 255))
        for i, fx in enumerate((flo, fhi)):
            set_color(0, 0, 0, 90)
            draw_circle(fx, cy + 1, 7)
            set_color(255, 255, 255, 250)
            draw_circle(fx, cy, 6 if self.which != i else 7)

    def draw_text(self, fonts: Fonts) -> None:
        x, y, w, h = self.rect
        cy = y + h / 2
        inset = theme.TEXT_INSET
        fonts.draw(fonts.label, self.param.name, x + inset, cy, theme.LABEL_INK)
        fonts.draw(fonts.value, self._text, x + w - inset - self._text_width, cy, theme.VALUE_INK)


class Knobs(Widget):
    """A row of rotary controls, one per Parameter: an arc, a pointer and a name below.

    Each knob sweeps 270 degrees from bottom left to bottom right. Drag vertically:
    ``DRAG`` points up moves a knob across its whole range (down moves it back),
    Shift drags ``theme.FINE`` as far, and a double-click resets the knob. The
    scroll wheel over a knob nudges it by ``SCROLL`` of its range per notch. A press
    takes the knob nearest across the row; the others are left alone. While a knob
    is held its name shows its value.
    """

    height = 70
    DRAG = 150  # points of vertical drag for the whole range
    SCROLL = 0.02  # of the range per scroll unit
    FACE = 17  # the knob's face radius
    ARC = 19  # the arc's radius
    CENTRE_Y = 26  # row top to the knobs' centres
    STEPS = 24  # segments in a full arc
    START, SWEEP = math.radians(135), math.radians(270)

    def __init__(self, params: list[Parameter], tip: str | None = None) -> None:
        super().__init__(tip)
        self.params = params
        self.which: int | None = None  # the knob held
        self._f = 0.0  # its fraction, kept here so an int knob doesn't round small drags away
        self.hovers = [0.0] * len(params)
        self._last_y = 0.0
        self._last_click = (-math.inf, 0.0, 0.0)
        self._widths: dict[str, float] = {}
        self._texts = [""] * len(params)

    def parameters(self) -> tuple[Parameter, ...]:
        return tuple(self.params)

    # --- geometry and values ----------------------------------------------------------------

    def _centre(self, i: int) -> tuple[float, float]:
        x, y, w, _ = self.rect
        column = w / len(self.params)
        return x + column * (i + 0.5), y + self.CENTRE_Y

    def _nearest(self, x: float) -> int:
        return min(range(len(self.params)), key=lambda i: abs(self._centre(i)[0] - x))

    def fraction(self, i: int) -> float:
        p = self.params[i]
        return min(1.0, max(0.0, (p.value - p.min) / (p.max - p.min)))

    def _set_fraction(self, i: int, f: float) -> float:
        p = self.params[i]
        f = min(1.0, max(0.0, f))
        p.value = p.min + f * (p.max - p.min)
        return f

    def _on_knob(self, x: float, y: float) -> int | None:
        for i in range(len(self.params)):
            cx, cy = self._centre(i)
            if math.hypot(x - cx, y - cy) <= self.ARC + 5:
                return i
        return None

    def cursor_at(self, x: float, y: float) -> str | None:
        return None if self._on_knob(x, y) is None else "hand"

    # --- input ------------------------------------------------------------------------------

    def press(self, x: float, y: float, shift: bool) -> None:
        self.which = self._nearest(x)
        if is_double_click(self, x, y):
            self.params[self.which].reset()
            self.which = None
            return
        self._last_y = y
        self._f = self.fraction(self.which)

    def drag(self, x: float, y: float, shift: bool) -> None:
        if self.which is None:
            return
        scale = theme.FINE if shift else 1.0
        self._f = self._set_fraction(self.which, self._f + (self._last_y - y) / self.DRAG * scale)
        self._last_y = y

    def release(self, x: float, y: float) -> None:
        self.which = None

    def cancel(self) -> None:
        self.which = None

    def scroll(self, x: float, y: float, dx: float, dy: float) -> bool:
        i = self._nearest(x)
        p = self.params[i]
        step = dy * self.SCROLL * (p.max - p.min)
        if isinstance(p.default, int):  # a notch moves a whole step at least
            step = math.copysign(max(1, abs(round(step))), dy) if dy else 0
        p.value = p.value + step
        return True

    # --- drawing ----------------------------------------------------------------------------

    def _arc(self, cx: float, cy: float, f: float) -> tuple[np.ndarray, np.ndarray]:
        """Segment ends of the arc from the start to fraction ``f`` of the sweep."""
        n = max(1, math.ceil(f * self.STEPS))
        t = self.START + self.SWEEP * np.minimum(f, np.arange(n + 1) / self.STEPS)
        pts = np.stack([cx + np.cos(t) * self.ARC, cy + np.sin(t) * self.ARC], 1)
        return pts[:-1], pts[1:]

    def draw_shapes(self, fonts: Fonts, accent: tuple, hot: bool) -> None:
        under = self._nearest(self.gui._layer.window.mouse_x) if hot else None
        for i, p in enumerate(self.params):
            target = 1.0 if under == i or self.which == i else 0.0
            self.hovers[i] = hover = ease(self.hovers[i], target)
            cx, cy = self._centre(i)
            f = self.fraction(i)
            set_color(255, 255, 255, lerp((16, 26), hover))
            draw_circle(cx, cy, self.FACE)
            set_line_width(2.5)
            starts, ends = self._arc(cx, cy, 1.0)
            draw_lines(starts, ends, (255, 255, 255, 40))
            if f > 0.005:
                starts, ends = self._arc(cx, cy, f)
                draw_lines(starts, ends, (*accent, 255))
            angle = self.START + self.SWEEP * f
            set_line_width(2)
            set_color(255, 255, 255, 230)
            c, s = math.cos(angle), math.sin(angle)
            draw_line(cx + c * 6, cy + s * 6, cx + c * 13, cy + s * 13)
            decimals = _decimals(p.min, p.max)
            held = self.which == i
            self._texts[i] = (
                (f"{p.value:,}" if isinstance(p.default, int) else f"{p.value:.{decimals}f}")
                if held
                else p.name
            )
            if self._texts[i] not in self._widths:
                self._widths[self._texts[i]] = fonts.value.string_width(self._texts[i])

    def draw_text(self, fonts: Fonts) -> None:
        for i, text in enumerate(self._texts):
            cx, cy = self._centre(i)
            ink = theme.VALUE_INK if self.which == i else theme.READOUT_VALUE_INK
            fonts.draw(fonts.value, text, cx - self._widths[text] / 2, cy + 32, ink)
