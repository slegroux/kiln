"""The controls a Gui panel lays out: each draws its shapes, then its text, and takes input.

A panel draws in passes, all its shapes and then all its text, never control by
control, so the whole panel is one SDF segment and one text segment (every
TrueTypeFont shares one glyph atlas). A control therefore splits its drawing in
two: ``draw_shapes`` and ``draw_text``.
"""

import math
from collections import deque

import numpy as np

from kiln import _state
from kiln.graphics import (
    draw_circle,
    draw_line,
    draw_lines,
    draw_rect_rounded,
    set_color,
    set_line_width,
)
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
