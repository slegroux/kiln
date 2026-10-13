# pyright: reportOptionalMemberAccess=false, reportOptionalSubscript=false
# pyright: reportOptionalIterable=false, reportOptionalOperand=false
# Typing debt: a widget's gui, and a popup's widget, are None until a panel adds them;
# the code reads them only once they are set.
"""The controls a Gui panel lays out: each draws its shapes, then its text, and takes input.

A panel draws in passes, all its shapes and then all its text, never control by
control, so the whole panel is one SDF segment and one text segment (every
Font shares one glyph atlas). A control therefore splits its drawing in
two: ``draw_shapes`` and ``draw_text``.
"""

import colorsys
import math
import numbers
from collections import deque
from typing import TYPE_CHECKING, cast

import numpy as np

from kiln import _state
from kiln.color import Color
from kiln.events import Key
from kiln.graphics import circle, fill, line, lines, rect, rects, stroke, style, tint
from kiln.graphics import text as _text
from kiln.graphics.mesh import Mesh
from kiln.graphics.renderer import FLOATS_PER_INSTANCE, KIND_RECT_ROUNDED, STROKE_FILL
from kiln.gui import theme
from kiln.gui.parameter import GridParameter, Parameter

if TYPE_CHECKING:
    from kiln.gui.panel import Gui

# A key typed with one of these held is a shortcut, not text.
_COMMAND_MODIFIERS = Key.CONTROL | Key.ALT | Key.SUPER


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
        fill(rgba)
        rect(x, y, w, h, radius=r)


def outline(x: float, y: float, w: float, h: float, r: float, rgba, width: float) -> None:
    """A rounded rectangle's outline in ``rgba``, ``width`` points wide; the style is kept."""
    with style(fill=None, stroke=rgba, stroke_width=width):
        rect(x, y, w, h, radius=r)


def chevron(cx: float, cy: float, down: bool, alpha: float) -> None:
    """A thin chevron centred on (cx, cy), pointing down when ``down``, else right."""
    fill(255, 255, 255, alpha)
    stroke(width=1.5)
    if down:
        line(cx - 4, cy - 2, cx, cy + 2)
        line(cx, cy + 2, cx + 4, cy - 2)
    else:
        line(cx - 2, cy - 4, cx + 2, cy)
        line(cx + 2, cy, cx - 2, cy + 4)


def lerp(pair: tuple[float, float], t: float) -> float:
    return pair[0] + (pair[1] - pair[0]) * t


class Fonts:
    """The panel's four fonts, made once and shared by every panel, with their cap heights."""

    def __init__(self) -> None:
        from kiln.graphics.truetype import Font

        self.title = Font(*theme.TITLE_FONT)
        self.label = Font(*theme.LABEL_FONT)
        self.value = Font(*theme.VALUE_FONT)
        self.caption = Font(*theme.CAPTION_FONT)
        # Half the cap height: a baseline at row centre + this centres capitals in the row.
        self.half_cap = {
            font: -font.text_bounds("H", 0, 0).y / 2
            for font in (self.title, self.label, self.value, self.caption)
        }

    def draw(self, font, s: str, x: float, cy: float, rgba) -> None:
        """Draws ``s`` from ``x``, centred on ``cy``, snapped to whole points."""
        fill(rgba)
        _text(s, round(x), round(cy + self.half_cap[font]), font=font)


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
    - ``key_up(event)``: the release of a key the focus took.
    - ``blur()``: the focus went elsewhere (a press off the widget, the panel hidden).
    - ``parameters()``: the Parameters the widget edits (presets save them by path).
    - ``draw_gradients()`` then ``draw_marks(accent)``: two more passes, after every
      widget's ``draw_shapes`` and before any text, for what a gradient mesh needs
      under it and above it (a colour picker's field, then its handles). A panel
      with no such widget draws no segment for them.

    Every widget takes an optional ``tip``, the tooltip the layer shows after
    ``theme.TIP_DELAY`` of hover (one per row). ``cursor`` is the cursor shown over
    it: ``"hand"`` for a click, ``"resize"`` for a horizontal drag, ``"vresize"`` for a
    vertical one, ``"crosshair"``, ``"ibeam"``, or None for the arrow.
    ``gui`` is the Gui it is on and ``folder`` the Folder it sits in (None at
    the top level), both set when the panel adds it; ``hidden`` is true while
    that folder, or any outside it, is collapsed: a hidden widget is not laid out,
    drawn or hit-tested, and its ``rect`` is stale.
    """

    height = theme.ROW
    cursor: str | None = None
    saved = True  # whether presets hold its Parameters; False for a read-only row
    gui: "Gui | None"
    # (time, x, y) of the last press, on the widgets that take a double-click.
    _last_click: tuple[float, float, float]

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

    def key_up(self, event) -> None:
        pass

    def blur(self) -> None:
        pass

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
        pass

    def draw_gradients(self) -> None:
        pass

    def draw_marks(self, accent: tuple[float, float, float]) -> None:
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
        lo, hi = _bounds(self.param)
        return min(1.0, max(0.0, (self.param.value - lo) / (hi - lo)))

    def _set_fraction(self, f: float) -> None:
        lo, hi = _bounds(self.param)
        self.param.value = lo + min(1.0, max(0.0, f)) * (hi - lo)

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
        name_end = x + inset + (self._name_width or 0.0)  # measured by the first draw
        value_start = x + w - inset - self._value_width
        gap = min(
            max(x + inset - right, left - name_end),
            max(value_start - right, left - (x + w - inset)),
        )
        return min(1.0, max(0.0, gap / theme.MARKER_CLEARANCE))

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
        p = self.param
        if self._name_width is None:
            self._name_width = fonts.label.text_width(p.name)
        text = _format(p.value, *_bounds(p), self.integer, self.fmt)
        if text != self._value_text:
            self._value_text = text
            self._value_width = fonts.value.text_width(text)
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

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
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
        fill(255, 255, 255, lerp(theme.KNOB_ALPHA, k))
        circle(px + edge + (pw - 2 * edge) * k, py + ph / 2, theme.KNOB_RADIUS)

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

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
        if self._name_width is None:
            self._name_width = fonts.title.text_width(self.name)
        self.hover = ease(self.hover, 1.0 if hot else 0.0)
        self.pressed = ease(self.pressed, 1.0 if self.down and self._inside else 0.0)
        x, y, w, h = self.rect
        r = theme.BUTTON_RADIUS
        rounded(x, y, w, h, r, (255, 255, 255, lerp(theme.BUTTON_ALPHA, self.hover)))
        rounded(x, y, w, h, r, (*accent, theme.BUTTON_PRESSED * self.pressed))

    def draw_text(self, fonts: Fonts) -> None:
        x, y, w, h = self.rect
        name_width = self._name_width or 0.0  # measured by draw_shapes
        fonts.draw(fonts.title, self.name, x + (w - name_width) / 2, y + h / 2, theme.BUTTON_INK)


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

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
        text = self.param.value
        if text != self._text:
            self._text = text
            self._width = fonts.value.text_width(text)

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

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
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
    ``lines`` call, whatever its length. It takes no input.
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

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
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
        stroke(width=theme.GRAPH_LINE)
        lines(points[:-1], points[1:], (*accent, 255))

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

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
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


def _clean(values, lo: float, hi: float) -> np.ndarray:
    """``values`` as a float vector with NaN and infinity read as 0, clamped to [lo, hi]."""
    array = np.nan_to_num(np.asarray(values, float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(array, lo, hi)


class Spectrum(Widget):
    """A read-only display: the name on the left, one bar per band of ``fn()``, peak caps above.

    ``fn()`` returns magnitudes in [0, 1], read once per frame the row is drawn
    (see ``Gui.spectrum``). With as many bars as values they are drawn as given;
    ``log`` only shapes how a longer input is reduced to fewer bars. The bars are
    one ``rects`` call and the caps one more. A cap jumps to a higher bar,
    stays ``theme.SPECTRUM_HOLD`` seconds, then falls at ``theme.SPECTRUM_FALL``
    per second, on the frame clock.
    """

    height = theme.DISPLAY_ROW
    saved = False

    def __init__(self, name: str, fn, bands: int | None, log: bool, tip: str | None = None) -> None:
        super().__init__(tip)
        self.name, self.fn, self.bands, self.log = name, fn, bands, log
        self.levels = np.zeros(0)  # the bars as last read, in [0, 1]
        self.peaks = np.zeros(0)
        self._hold = np.zeros(0)  # seconds of hold left on each cap
        self._drawn: int | None = None
        self._edges: tuple | None = None  # (input length, bars) -> the groups, cached

    def _group(self, values: np.ndarray) -> np.ndarray:
        """Resamples ``values`` to the bar count: the largest value of each bar's group."""
        n, bars = len(values), self.bands or len(values)
        if bars == n:
            return values  # as many bars as values: drawn as given, whatever ``log`` says
        if self._edges is None or self._edges[0] != (n, bars):
            t = np.linspace(0.0, 1.0, bars + 1)
            edges = np.geomspace(1.0, n + 1.0, bars + 1) - 1.0 if self.log else t * n
            start = np.minimum(np.floor(edges[:-1]).astype(int), n - 1)
            stop = np.minimum(np.maximum(np.ceil(edges[1:]).astype(int), start + 1), n)
            self._edges = ((n, bars), np.column_stack([start, stop]).ravel())
        padded = np.append(values, 0.0)  # reduceat needs an index n for the last group's end
        return np.maximum.reduceat(padded, self._edges[1])[::2]

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
        if self._drawn != _state.frame_num:
            self._drawn = _state.frame_num
            values = _clean(self.fn(), 0.0, 1.0)
            self.levels = self._group(values) if len(values) else values
            if len(self.peaks) != len(self.levels):
                self.peaks, self._hold = (
                    self.levels.copy(),
                    np.full(len(self.levels), theme.SPECTRUM_HOLD),
                )
            else:
                dt = min(_state.last_frame_time, 0.1)
                rising = self.levels >= self.peaks
                falling = ~rising & (self._hold <= 0)
                self._hold = np.where(rising, theme.SPECTRUM_HOLD, self._hold - dt * ~rising)
                self.peaks = np.where(
                    rising,
                    self.levels,
                    np.where(
                        falling,
                        np.maximum(self.levels, self.peaks - theme.SPECTRUM_FALL * dt),
                        self.peaks,
                    ),
                )
        x, y, w, h = self.rect
        rounded(x, y, w, h, theme.ROW_RADIUS, (255, 255, 255, theme.ROW_ALPHA[0]))
        gx, gy = x + theme.MONITOR_X, y + theme.GRAPH_INSET
        gw, gh = w - theme.MONITOR_X - theme.GRAPH_INSET, h - 2 * theme.GRAPH_INSET
        rounded(gx, gy, gw, gh, theme.ROW_RADIUS, (255, 255, 255, theme.MONITOR_WELL_ALPHA))
        n = len(self.levels)
        if n == 0:
            return
        pad = theme.GRAPH_PAD
        inner_w, inner_h = gw - 2 * pad, gh - 2 * pad
        step = inner_w / n
        left = gx + pad + np.arange(n) * step
        bottom = gy + gh - pad
        bar_w = max(step - theme.SPECTRUM_GAP, 1.0)
        heights = self.levels * inner_h
        rects(
            np.column_stack([left, bottom - heights]),
            np.column_stack([np.full(n, bar_w), heights]),
            (*accent, 235),
        )
        caps = np.maximum(self.peaks * inner_h, 0.0)
        rects(
            np.column_stack([left, bottom - caps - theme.SPECTRUM_PEAK]),
            np.column_stack([np.full(n, bar_w), np.full(n, float(theme.SPECTRUM_PEAK))]),
            theme.METER_PEAK,
        )

    def draw_text(self, fonts: Fonts) -> None:
        x, y, _, h = self.rect
        fonts.draw(fonts.label, self.name, x + theme.TEXT_INSET, y + h / 2, theme.LABEL_INK)


class Scope(Widget):
    """A read-only display: the name on the left, the waveform of ``fn()`` in a well.

    ``fn()`` returns samples in [-1, 1], read once per frame the row is drawn.
    The line is one ``lines`` call whatever its length, spread across the
    well's width over a faint centre line.
    """

    height = theme.DISPLAY_ROW
    saved = False

    def __init__(self, name: str, fn, tip: str | None = None) -> None:
        super().__init__(tip)
        self.name, self.fn = name, fn
        self.samples = np.zeros(0)  # fn() as last read, clamped to [-1, 1]
        self._drawn: int | None = None

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
        if self._drawn != _state.frame_num:
            self._drawn = _state.frame_num
            self.samples = _clean(self.fn(), -1.0, 1.0)
        x, y, w, h = self.rect
        rounded(x, y, w, h, theme.ROW_RADIUS, (255, 255, 255, theme.ROW_ALPHA[0]))
        gx, gy = x + theme.MONITOR_X, y + theme.GRAPH_INSET
        gw, gh = w - theme.MONITOR_X - theme.GRAPH_INSET, h - 2 * theme.GRAPH_INSET
        rounded(gx, gy, gw, gh, theme.ROW_RADIUS, (255, 255, 255, theme.MONITOR_WELL_ALPHA))
        pad = theme.GRAPH_PAD
        mid = gy + gh / 2
        fill(255, 255, 255, 40)
        rect(gx + pad, mid - 0.5, gw - 2 * pad, 1)
        n = len(self.samples)
        if n < 2:
            return
        px = gx + pad + np.linspace(0.0, gw - 2 * pad, n)
        py = mid - self.samples * (gh / 2 - pad)
        points = np.column_stack([px, py])
        stroke(width=theme.SCOPE_LINE)
        lines(points[:-1], points[1:], (*accent, 255))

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

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
        self._sync()
        if self._name_width is None:
            self._name_width = fonts.label.text_width(self.param.name)
        r, g, b, _ = self.param.value
        text = f"#{round(r):02X}{round(g):02X}{round(b):02X}"
        if text != self._hex:
            self._hex = text
            self._hex_width = fonts.value.text_width(text)
        self.hover = ease(self.hover, 1.0 if hot or self.part else 0.0)
        x, y, w, _ = self.rect
        rounded(
            x, y, w, theme.ROW, theme.ROW_RADIUS, (255, 255, 255, lerp(theme.ROW_ALPHA, self.hover))
        )
        sx, sy = x + w - 28, y + (theme.ROW - 14) / 2
        r, g, b, a = self.param.value
        rounded(sx, sy, 20, 14, 4, (r, g, b, a))
        outline(sx, sy, 20, 14, 4, (255, 255, 255, 60), 1)
        if self.open:
            _, _, alpha = self._parts()
            # A checkerboard under the alpha bar, so a see-through colour shows as such.
            fill(40, 40, 40)
            rect(*alpha)
            fill(70, 70, 70)
            cells = int(alpha[2] // 5)
            for i in range(cells):
                rect(alpha[0] + i * 5, alpha[1] + (i % 2) * 5, 5, 5)

    def draw_gradients(self) -> None:
        if not self.open:
            return
        key = (self.rect, round(self.h, 4), tuple(self.param.value[:3]))
        if key != self._mesh_key:
            self._mesh_key = key
            self._build_mesh()
        tint(255, 255, 255)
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
        self._mesh.vertices = np.array(vertices, np.float32)
        self._mesh.colors = np.array(colors, np.float32)

    def draw_marks(self, accent: tuple[float, float, float]) -> None:
        if not self.open:
            return
        square, hue, alpha = self._parts()
        kx, ky = square[0] + self.s * square[2], square[1] + (1 - self.v) * square[3]
        fill(None)
        stroke(width=2.5)
        stroke(0, 0, 0, 90)
        circle(kx, ky, 7.5)
        stroke(width=2)
        stroke(255, 255, 255, 250)
        circle(kx, ky, 6.5)
        fill(255, 255, 255, 250)
        stroke(None)
        for (_, by, _, _), (bx0, _, bw, _), t in ((hue, hue, self.h), (alpha, alpha, self.a)):
            bx = bx0 + t * bw
            rounded(bx - 3.5, by - 3.5, 7, self.BAR + 7, 3, (0, 0, 0, 90))
            rounded(bx - 2.5, by - 2.5, 5, self.BAR + 5, 2.5, (255, 255, 255, 250))

    def draw_text(self, fonts: Fonts) -> None:
        x, y, w, _ = self.rect
        cy = y + theme.ROW / 2
        fonts.draw(fonts.label, self.param.name, x + theme.TEXT_INSET, cy, theme.LABEL_INK)
        fonts.draw(fonts.value, self._hex, x + w - 36 - self._hex_width, cy, theme.VALUE_INK)


def _bounds(p: Parameter) -> tuple[float, float]:
    """A slider's, knob's, pad's or range's (min, max): their Parameters always have both."""
    return cast(float, p.min), cast(float, p.max)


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
        lo, hi = _bounds(self.param)
        x, y = (min(1.0, max(0.0, (v - lo) / (hi - lo))) for v in self.param.value)
        return x, y

    def _set_fractions(self, fx: float, fy: float) -> None:
        lo, hi = _bounds(self.param)
        self.param.value = tuple(lo + min(1.0, max(0.0, f)) * (hi - lo) for f in (fx, fy))

    def contains_pad(self, x: float, y: float) -> bool:
        px, py, pw, ph = self._pad()
        return px <= x <= px + pw and py <= y <= py + ph

    def cursor_at(self, x: float, y: float) -> str | None:
        return "crosshair" if self.contains_pad(x, y) else None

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

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
        p = self.param
        decimals = _decimals(*_bounds(p))
        self._text = tuple(f"{v:+.{decimals}f}" for v in p.value)
        self.hover = ease(self.hover, 1.0 if hot or self.dragging else 0.0)
        px, py, pw, ph = self._pad()
        rounded(
            px, py, pw, ph, theme.ROW_RADIUS, (255, 255, 255, lerp(theme.ROW_ALPHA, self.hover))
        )
        fill(255, 255, 255, 22)
        rect(px + pw / 2, py + 6, 1, ph - 12)
        rect(px + 6, py + ph / 2, pw - 12, 1)
        sx, sy, sw, sh = self._span()
        fx, fy = self.fractions()
        kx, ky = sx + fx * sw, sy + fy * sh
        fill(*accent, 60)
        circle(kx, ky, 12)
        fill(*accent, 255)
        circle(kx, ky, 6)
        fill(255, 255, 255, 255)
        circle(kx, ky, 2.5)

    def draw_text(self, fonts: Fonts) -> None:
        x, y, _, _ = self.rect
        inset = theme.TEXT_INSET
        fonts.draw(fonts.label, self.param.name, x + inset, y + 14, theme.LABEL_INK)
        for i, text in enumerate(self._text):
            fonts.draw(fonts.value, text, x + inset, y + 36 + i * 15, theme.READOUT_VALUE_INK)


class RangeSlider(Widget):
    """A track with two handles for a (low, high) pair: the name left, "low to high" right.

    A press grabs the nearer handle (when both are at one point, the one on the side
    of the press) and moves it to the pointer; a drag follows, and the handles never
    cross. Shift drags ``theme.FINE`` as far, and a double-click resets both.
    """

    cursor = "resize"
    LABEL_W = 74  # row edge to the track
    VALUE_W = 64  # the least room from the track's end to the row's, for the values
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
        self._widest = 0.0
        self._value_w = float(self.VALUE_W)  # grows to the widest text, once it is measured

    def _format(self, lo: float, hi: float) -> str:
        if self.fmt:
            return f"{self.fmt.format(lo)} to {self.fmt.format(hi)}"
        dec = _decimals(*_bounds(self.param))
        return f"{lo:.{dec}f} to {hi:.{dec}f}"

    def _track(self) -> tuple[float, float]:
        x, _, w, _ = self.rect
        if not self._widest:
            # The track is sized for the widest text the range can show, so it never moves
            # while a handle is dragged and the text never runs under it.
            lo, hi = _bounds(self.param)
            ends = ((lo, hi), (hi, hi), (lo, lo))
            fonts = self.gui._layer.fonts
            self._widest = max(fonts.value.text_width(self._format(a, b)) for a, b in ends)
            self._value_w = max(float(self.VALUE_W), self._widest + 2 * theme.TEXT_INSET)
        return x + self.LABEL_W, w - self.LABEL_W - self._value_w

    def _x_of(self, value: float) -> float:
        tx, tw = self._track()
        lo, hi = _bounds(self.param)
        return tx + (value - lo) / (hi - lo) * tw

    def _value_at(self, x: float) -> float:
        lo, hi = _bounds(self.param)
        tx, tw = self._track()
        return lo + min(1.0, max(0.0, (x - tx) / tw)) * (hi - lo)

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
        lo, hi = _bounds(self.param)
        tw = self._track()[1]
        v = av + (x - ax) / tw * (hi - lo) * scale
        self._move(self.which, min(hi, max(lo, v)))
        self._last_x = x

    def release(self, x: float, y: float) -> None:
        self.which = None

    def cancel(self) -> None:
        self.which = None

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
        p = self.param
        lo, hi = p.value
        self._track()  # measures the widest text, once
        text = self._format(lo, hi)
        if text != self._text:
            self._text = text
            self._text_width = fonts.value.text_width(text)
        self.hover = ease(self.hover, 1.0 if hot or self.which is not None else 0.0)
        x, y, w, h = self.rect
        rounded(x, y, w, h, theme.ROW_RADIUS, (255, 255, 255, lerp(theme.ROW_ALPHA, self.hover)))
        tx, tw = self._track()
        cy = y + h / 2
        rounded(tx, cy - 2, tw, 4, 2, (255, 255, 255, 40))
        flo, fhi = self._x_of(lo), self._x_of(hi)
        rounded(flo, cy - 2, fhi - flo, 4, 2, (*accent, 255))
        for i, fx in enumerate((flo, fhi)):
            fill(0, 0, 0, 90)
            circle(fx, cy + 1, 7)
            fill(255, 255, 255, 250)
            circle(fx, cy, 6 if self.which != i else 7)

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
    WIDTH_CACHE = 64  # most value texts whose width is remembered
    START, SWEEP = math.radians(135), math.radians(270)

    def __init__(self, params: list[Parameter], tip: str | None = None) -> None:
        super().__init__(tip)
        self.params = params
        self.which: int | None = None  # the knob held
        self._f = 0.0  # its fraction, kept here so an int knob doesn't round small drags away
        self.hovers = [0.0] * len(params)
        self._last_y = 0.0
        self._last_click = (-math.inf, 0.0, 0.0)
        self._widths: dict[str, float] = {}  # text -> width, cleared past WIDTH_CACHE entries
        self._notches = 0.0  # an int knob's scroll, kept until it adds up to a whole step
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
        lo, hi = _bounds(p)
        return min(1.0, max(0.0, (p.value - lo) / (hi - lo)))

    def _set_fraction(self, i: int, f: float) -> float:
        p = self.params[i]
        f = min(1.0, max(0.0, f))
        lo, hi = _bounds(p)
        p.value = lo + f * (hi - lo)
        return f

    def _on_knob(self, x: float, y: float) -> int | None:
        for i in range(len(self.params)):
            cx, cy = self._centre(i)
            if math.hypot(x - cx, y - cy) <= self.ARC + 5:
                return i
        return None

    def cursor_at(self, x: float, y: float) -> str | None:
        return None if self._on_knob(x, y) is None else "vresize"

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
        lo, hi = _bounds(p)
        step = dy * self.SCROLL * (hi - lo)
        if isinstance(p.default, int):  # small scrolls add up until they make a whole step
            if self._notches * step < 0:
                self._notches = 0.0  # the wheel turned back
            self._notches += step
            step, self._notches = math.modf(self._notches)[::-1]
        p.value = p.value + step
        return True

    # --- drawing ----------------------------------------------------------------------------

    def _arc(self, cx: float, cy: float, f: float) -> tuple[np.ndarray, np.ndarray]:
        """Segment ends of the arc from the start to fraction ``f`` of the sweep."""
        n = max(1, math.ceil(f * self.STEPS))
        t = self.START + self.SWEEP * np.minimum(f, np.arange(n + 1) / self.STEPS)
        pts = np.stack([cx + np.cos(t) * self.ARC, cy + np.sin(t) * self.ARC], 1)
        return pts[:-1], pts[1:]

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
        under = self._nearest(self.gui._layer.window.mouse_x) if hot else None
        for i, p in enumerate(self.params):
            target = 1.0 if under == i or self.which == i else 0.0
            self.hovers[i] = hover = ease(self.hovers[i], target)
            cx, cy = self._centre(i)
            f = self.fraction(i)
            fill(255, 255, 255, lerp((16, 26), hover))
            circle(cx, cy, self.FACE)
            stroke(width=2.5)
            starts, ends = self._arc(cx, cy, 1.0)
            lines(starts, ends, (255, 255, 255, 40))
            if f > 0.005:
                starts, ends = self._arc(cx, cy, f)
                lines(starts, ends, (*accent, 255))
            angle = self.START + self.SWEEP * f
            stroke(width=2)
            fill(255, 255, 255, 230)
            c, s = math.cos(angle), math.sin(angle)
            line(cx + c * 6, cy + s * 6, cx + c * 13, cy + s * 13)
            decimals = _decimals(*_bounds(p))
            held = self.which == i
            self._texts[i] = (
                (f"{p.value:,}" if isinstance(p.default, int) else f"{p.value:.{decimals}f}")
                if held
                else p.name
            )
            if self._texts[i] not in self._widths:
                if len(self._widths) >= self.WIDTH_CACHE:
                    self._widths.clear()
                self._widths[self._texts[i]] = fonts.value.text_width(self._texts[i])

    def draw_text(self, fonts: Fonts) -> None:
        for i, text in enumerate(self._texts):
            cx, cy = self._centre(i)
            ink = theme.VALUE_INK if self.which == i else theme.READOUT_VALUE_INK
            fonts.draw(fonts.value, text, cx - self._widths[text] / 2, cy + 32, ink)


def _fit(font, text: str, width: float) -> str:
    """``text``, cut short with "..." if it is wider than ``width`` in ``font``."""
    if font.text_width(text) <= width:
        return text
    while text and font.text_width(text + "...") > width:
        text = text[:-1]
    return text + "..."


class _Field(Widget):
    """A row with its name on the left and a box (the control) on the rest of it.

    The box starts ``theme.FIELD_X`` from the row's left edge, or further right
    when the name needs the room, so names line up across a panel.
    """

    def __init__(self, param: Parameter, tip: str | None = None) -> None:
        super().__init__(tip)
        self.param = param
        self._name_width: float | None = None

    @staticmethod
    def field_offset(name_width: float) -> float:
        """The row's left edge to the box, for a name ``name_width`` wide."""
        return max(theme.FIELD_X, theme.TEXT_INSET + name_width + theme.FIELD_GAP)

    def _field(self) -> tuple[float, float, float, float]:
        """The box: (x, y, w, h), the row right of the name column."""
        if self._name_width is None:
            self._name_width = self.gui._layer.fonts.label.text_width(self.param.name)
        x, y, w, h = self.rect
        fx = x + self.field_offset(self._name_width)
        return fx, y, x + w - fx, h

    def _box(self, alpha: float) -> None:
        fx, y, fw, h = self._field()
        rounded(fx, y, fw, h, theme.ROW_RADIUS, (255, 255, 255, alpha))

    def draw_text(self, fonts: Fonts) -> None:
        x, y, _, h = self.rect
        fonts.draw(fonts.label, self.param.name, x + theme.TEXT_INSET, y + h / 2, theme.LABEL_INK)


class Segmented(_Field):
    """A choice shown whole: one segment per option, the chosen one under a sliding highlight.

    A press on a segment chooses its option. The highlight slides to it over
    ``theme.SEGMENT_SLIDE`` (frame clock), from wherever it is, so a quick
    second click turns it around smoothly. A choice changed while the row was
    not drawn (folded away) shows at once.
    """

    cursor = "hand"

    def __init__(self, param: Parameter, options: tuple[str, ...], tip: str | None = None) -> None:
        super().__init__(param, tip)
        self.options = options
        index = float(options.index(param.value))
        self._from = self._to = index  # the slide: from one option's place to another's
        self._t = 1.0  # eased 0..1 along it
        self._drawn: int | None = None  # the frame it was last drawn
        self._widths: tuple[float, ...] = ()  # the options' text widths, measured once

    @classmethod
    def fits(cls, name: str, options: tuple[str, ...], fonts: Fonts, width: float) -> bool:
        """Whether ``options`` show as segments on a row ``width`` wide: few, and short enough."""
        if len(options) > theme.SEGMENTS_MAX:
            return False
        room = width - cls.field_offset(fonts.label.text_width(name))
        segment = room / len(options) - 2 * theme.SEGMENT_TEXT_PAD
        return all(fonts.value.text_width(option) <= segment for option in options)

    def _segment_at(self, x: float) -> int | None:
        fx, _, fw, _ = self._field()
        if x < fx:
            return None
        return min(len(self.options) - 1, int((x - fx) / (fw / len(self.options))))

    def cursor_at(self, x: float, y: float) -> str | None:
        return None if self._segment_at(x) is None else "hand"

    def press(self, x: float, y: float, shift: bool) -> None:
        index = self._segment_at(x)
        if index is not None:
            self.param.value = self.options[index]

    def _place(self) -> float:
        """The highlight's place, in options (0 is the first), smoothstepped along the slide."""
        t = self._t
        return self._from + (self._to - self._from) * t * t * (3 - 2 * t)

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
        if not self._widths:
            self._widths = tuple(fonts.value.text_width(option) for option in self.options)
        self.hover = ease(self.hover, 1.0 if hot else 0.0)
        index, frame = float(self.options.index(self.param.value)), _state.frame_num
        if self._drawn is not None and frame - self._drawn > 1:
            self._from = self._to = index
            self._t = 1.0
        self._drawn = frame
        if index != self._to:
            self._from, self._to, self._t = self._place(), index, 0.0
        self._t = ease(self._t, 1.0, theme.SEGMENT_SLIDE)
        self._box(lerp(theme.FIELD_ALPHA, self.hover))
        fx, y, fw, h = self._field()
        sw, inset = fw / len(self.options), theme.SEGMENT_INSET
        rounded(
            fx + self._place() * sw + inset,
            y + inset,
            sw - 2 * inset,
            h - 2 * inset,
            theme.ROW_RADIUS - inset,
            (*accent, theme.SEGMENT_FILL),
        )

    def draw_text(self, fonts: Fonts) -> None:
        super().draw_text(fonts)
        fx, y, fw, h = self._field()
        sw = fw / len(self.options)
        window = self.gui._layer.window
        hovered = self._segment_at(window.mouse_x) if self.hover > 0 else None
        chosen = self.options.index(self.param.value)
        rest, hover, chose = theme.SEGMENT_INK
        for i, (option, width) in enumerate(zip(self.options, self._widths, strict=True)):
            alpha = chose if i == chosen else hover if i == hovered else rest
            fonts.draw(
                fonts.value,
                option,
                fx + (i + 0.5) * sw - width / 2,
                y + h / 2,
                (255, 255, 255, alpha),
            )


class Dropdown(_Field):
    """A choice shown as its current option in a box; a press opens the list of every option.

    The list is a ``Popup``: drawn above every panel, the option under the
    pointer highlighted in the accent colour, the chosen one marked. A click on
    an option chooses it and closes the list; a press anywhere else, or Esc,
    closes it and changes nothing. The list opens below the box, or above it
    when the window has no room below.
    """

    cursor = "hand"

    def __init__(self, param: Parameter, options: tuple[str, ...], tip: str | None = None) -> None:
        super().__init__(param, tip)
        self.options = options
        self.list: OptionList | None = None  # the open list
        self._shown = ("", -1.0, "")  # (value, box width, the text that fits)

    def cursor_at(self, x: float, y: float) -> str | None:
        return "hand" if x >= self._field()[0] else None

    def press(self, x: float, y: float, shift: bool) -> None:
        if x >= self._field()[0]:
            self.list = OptionList(self)
            self.gui._layer.open_popup(self.list)

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
        self.hover = ease(self.hover, 1.0 if hot or self.list is not None else 0.0)
        self._box(lerp(theme.FIELD_ALPHA, self.hover))
        fx, y, fw, h = self._field()
        chevron(
            fx + fw - theme.TEXT_INSET - 4, y + h / 2, True, lerp(theme.CHEVRON_ALPHA, self.hover)
        )
        value, room = self.param.value, fw - 2 * theme.FIELD_TEXT_X - 2 * theme.TEXT_INSET
        if self._shown[:2] != (value, room):
            self._shown = (value, room, _fit(fonts.value, value, room))

    def draw_text(self, fonts: Fonts) -> None:
        super().draw_text(fonts)
        fx, y, _, h = self._field()
        fonts.draw(fonts.value, self._shown[2], fx + theme.FIELD_TEXT_X, y + h / 2, theme.LABEL_INK)


class OptionList(Popup):
    """A dropdown's open list of options, drawn above every panel."""

    cursor = "hand"
    widget: "Dropdown"

    def __init__(self, widget: Dropdown) -> None:
        super().__init__(widget)
        self._texts: tuple[str, ...] = ()  # the options cut to the list's width
        self._width = -1.0

    def rect(self) -> tuple[float, float, float, float]:
        """The list: under the dropdown's box, or over it when the window has no room below."""
        widget = self.widget
        fx, y, fw, h = widget._field()
        lh = len(widget.options) * theme.LIST_ITEM + 2 * theme.LIST_PAD
        below = y + h + theme.LIST_GAP
        screen_h = widget.gui._layer.window.renderer.size[1]
        above = y - theme.LIST_GAP - lh
        if below + lh > screen_h - theme.TIP_MARGIN and above >= theme.TIP_MARGIN:
            return fx, above, fw, lh
        return fx, below, fw, lh

    def option_at(self, x: float, y: float) -> int | None:
        """The index of the option under (x, y), or None."""
        lx, ly, lw, lh = self.rect()
        if not lx <= x <= lx + lw:
            return None
        i = math.floor((y - ly - theme.LIST_PAD) / theme.LIST_ITEM)
        return i if 0 <= i < len(self.widget.options) else None

    def contains(self, x: float, y: float) -> bool:
        lx, ly, lw, lh = self.rect()
        return lx <= x <= lx + lw and ly <= y <= ly + lh

    def release(self, x: float, y: float) -> None:
        index = self.option_at(x, y)
        if index is not None:
            widget = self.widget
            widget.param.value = widget.options[index]
            widget.gui._layer.close_popup()

    def close(self) -> None:
        self.widget.list = None

    def _hovered(self) -> int | None:
        layer = self.widget.gui._layer
        if layer._outside:
            return None
        return self.option_at(layer.window.mouse_x, layer.window.mouse_y)

    def draw_shapes(self, fonts: Fonts) -> None:
        widget = self.widget
        lx, ly, lw, lh = self.rect()
        r = theme.LIST_RADIUS
        for grow, drop, alpha in theme.LIST_SHADOW:
            rounded(
                lx - grow,
                ly - grow + drop,
                lw + 2 * grow,
                lh + 2 * grow,
                r + grow,
                (0, 0, 0, alpha),
            )
        rounded(lx, ly, lw, lh, r, theme.LIST_FILL)
        hovered, chosen = self._hovered(), widget.options.index(widget.param.value)
        pad, item = theme.LIST_PAD, theme.LIST_ITEM
        for i in dict.fromkeys((chosen, hovered)):  # the hover's on top
            if i is not None:
                fill = (*widget.gui.accent, theme.LIST_HOVER) if i == hovered else theme.LIST_CHOSEN
                rounded(
                    lx + pad, ly + pad + i * item, lw - 2 * pad, item, theme.ROW_RADIUS - 1, fill
                )
        if lw != self._width:
            room = lw - 2 * pad - 2 * theme.FIELD_TEXT_X
            self._width = lw
            self._texts = tuple(_fit(fonts.value, option, room) for option in widget.options)

    def draw_text(self, fonts: Fonts) -> None:
        widget = self.widget
        lx, ly, _, _ = self.rect()
        chosen = widget.options.index(widget.param.value)
        rest, chose = theme.LIST_INK
        x = lx + theme.LIST_PAD + theme.FIELD_TEXT_X
        for i, text in enumerate(self._texts):
            cy = ly + theme.LIST_PAD + (i + 0.5) * theme.LIST_ITEM
            fonts.draw(fonts.value, text, x, cy, (255, 255, 255, chose if i == chosen else rest))


class TextField(_Field):
    """A single-line text box: click it to type, Return, Esc or Tab to finish.

    A press focuses it (``gui._layer.focus``) and puts the caret at the nearest
    character. While focused it takes every key, so none reaches the App, Esc
    does not quit and Tab does not hide the panels: printable ASCII types at the
    caret, Backspace and Delete delete, Left, Right, Home and End move the
    caret, and Return, Esc or Tab end the editing. A held key repeats. The
    Parameter changes as you type. The caret blinks on the frame clock and
    shows steadily for a moment after every key. Text wider than the box
    scrolls to keep the caret in view.
    """

    cursor = "ibeam"

    def __init__(self, param: Parameter, tip: str | None = None) -> None:
        super().__init__(param, tip)
        self.caret = len(param.value)  # the caret's index in the text
        self._since = 0.0  # frame clock of the last key or press: the blink starts there
        self._start = 0  # the first character shown
        self._key = None  # what the shown text was worked out from
        self._shown = ("", 0.0)  # the text shown, and the caret's x from the text's left

    @property
    def focused(self) -> bool:
        return self.gui is not None and self.gui._layer.focus is self

    def press(self, x: float, y: float, shift: bool) -> None:
        layer = self.gui._layer
        font, text = layer.fonts.value, self.param.value
        start = min(self._start, len(text)) if self.focused else 0  # where the shown text starts
        layer.focus = self
        left = self._field()[0] + theme.FIELD_TEXT_X
        best, best_gap = start, math.inf
        for i in range(start, len(text) + 1):
            gap = abs(left + font.text_width(text[start:i]) - x)
            if gap < best_gap:
                best, best_gap = i, gap
        self.caret = best
        self._since = _state.frame_start

    def key(self, event) -> bool:
        code, text = event.key, self.param.value
        caret = min(self.caret, len(text))
        if code in (Key.RETURN, Key.ESCAPE, Key.TAB):
            self.gui._layer.focus = None
        elif code == Key.BACKSPACE and caret > 0:
            text, caret = text[: caret - 1] + text[caret:], caret - 1
        elif code == Key.DELETE:
            text = text[:caret] + text[caret + 1 :]
        elif code == Key.LEFT:
            caret = max(0, caret - 1)
        elif code == Key.RIGHT:
            caret = min(len(text), caret + 1)
        elif code == Key.HOME:
            caret = 0
        elif code == Key.END:
            caret = len(text)
        elif 32 <= code <= 126 and not event.modifiers & _COMMAND_MODIFIERS:
            text, caret = text[:caret] + chr(code) + text[caret:], caret + 1
        self.caret = caret
        self.param.value = text
        self._since = _state.frame_start
        return True  # every key, typed or not: nothing reaches the App while editing

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
        focused = self.focused
        self.hover = ease(self.hover, 1.0 if hot or focused else 0.0)
        fx, y, fw, h = self._field()
        if focused:
            self._box(theme.FIELD_FOCUS_ALPHA)
            inset = theme.FIELD_OUTLINE / 2
            outline(
                fx + inset,
                y + inset,
                fw - 2 * inset,
                h - 2 * inset,
                theme.ROW_RADIUS,
                (*accent, 255),
                theme.FIELD_OUTLINE,
            )
        else:
            self._box(lerp(theme.FIELD_ALPHA, self.hover))
        text = self.param.value
        caret = min(self.caret, len(text)) if focused else 0
        room = fw - 2 * theme.FIELD_TEXT_X
        key = (text, caret, room)
        if key != self._key:
            self._key = key
            self._shown = self._window(fonts.value, text, caret, room)
        if focused and int((_state.frame_start - self._since) / theme.CARET_BLINK) % 2 == 0:
            cw, cy = theme.CARET
            fill(theme.CARET_INK)
            rect(fx + theme.FIELD_TEXT_X + self._shown[1], y + cy, cw, h - 2 * cy)

    def _window(self, font, text: str, caret: int, room: float) -> tuple[str, float]:
        """The part of ``text`` that fits ``room`` with the caret in it, and the caret's x."""
        start = min(self._start, caret)
        while start < caret and font.text_width(text[start:caret]) > room:
            start += 1
        while start > 0 and font.text_width(text[start - 1 :]) <= room:
            start -= 1  # room to spare on the right: show more on the left
        end = len(text)
        while end > caret and font.text_width(text[start:end]) > room:
            end -= 1
        self._start = start
        return text[start:end], font.text_width(text[start:caret])

    def draw_text(self, fonts: Fonts) -> None:
        super().draw_text(fonts)
        fx, y, _, h = self._field()
        fonts.draw(fonts.value, self._shown[0], fx + theme.FIELD_TEXT_X, y + h / 2, theme.LABEL_INK)


class StepGrid(Widget):
    """A grid of steps: a row per track with its name on the left, a cell per step.

    A cell is off, a hit or an accent. A click toggles off and hit (a hit or an accent goes
    off), Shift-click sets an accent (an accent goes off), and a drag paints the value the
    press set over the cells it crosses, along or across rows. A double-click on a track's name
    clears the row. A bar line marks every four steps, and the Parameter's ``playhead``
    lights a column. All the cells are one bulk draw.
    """

    cursor = None

    def __init__(self, param: GridParameter, tip: str | None = None) -> None:
        super().__init__(tip)
        self.param = param
        self.height = theme.STEPS_PITCH * len(param.tracks) + 2 * theme.STEPS_PAD
        self.painting: int | None = None  # the value the press set, while the button is down
        self._last = (0.0, 0.0)
        self._last_click = (-math.inf, 0.0, 0.0)
        self._names: dict[str, str] = {}

    # --- geometry ---------------------------------------------------------------------------

    def _cells(self) -> tuple[float, float, float]:
        """The cells' left edge, their top edge and one step's width."""
        x, y, w, _ = self.rect
        steps = self.param.steps
        return (
            x + theme.STEPS_LABEL_W,
            y + theme.STEPS_PAD,
            (w - theme.STEPS_LABEL_W - theme.GRAPH_INSET) / steps,
        )

    def _cell_at(self, x: float, y: float) -> tuple[int, int] | None:
        """The (track, step) under (x, y), or None off the cells."""
        left, top, pitch = self._cells()
        row, col = math.floor((y - top) / theme.STEPS_PITCH), math.floor((x - left) / pitch)
        if 0 <= row < len(self.param.tracks) and 0 <= col < self.param.steps:
            return row, col
        return None

    def cursor_at(self, x: float, y: float) -> str | None:
        return "hand" if self._cell_at(x, y) is not None else None

    # --- input ------------------------------------------------------------------------------

    def _paint(self, cells) -> None:
        """Sets ``cells`` to the painted value, in one change."""
        grid = [list(row) for row in self.param.value]
        for row, col in cells:
            grid[row][col] = self.painting
        self.param.value = grid

    def press(self, x: float, y: float, shift: bool) -> None:
        cell = self._cell_at(x, y)
        if cell is None:
            left, top, _ = self._cells()
            row = math.floor((y - top) / theme.STEPS_PITCH)
            if x < left and 0 <= row < len(self.param.tracks) and is_double_click(self, x, y):
                self.param.patterns[row] = "." * self.param.steps
            return
        row, col = cell
        current = self.param.value[row][col]
        self.painting = (0 if current == 2 else 2) if shift else (0 if current else 1)
        self._last = (x, y)
        self._paint([cell])

    def drag(self, x: float, y: float, shift: bool) -> None:
        if self.painting is None:
            return
        left, top, pitch = self._cells()
        (x0, y0), self._last = self._last, (x, y)
        n = max(1, math.ceil(max(abs(x - x0) / pitch, abs(y - y0) / theme.STEPS_PITCH) * 2))
        crossed = []
        for i in range(1, n + 1):
            cell = self._cell_at(x0 + (x - x0) * i / n, y0 + (y - y0) * i / n)
            if cell is not None and cell not in crossed:
                crossed.append(cell)
        if crossed:
            self._paint(crossed)

    def release(self, x: float, y: float) -> None:
        self.painting = None

    def cancel(self) -> None:
        self.painting = None

    # --- drawing ----------------------------------------------------------------------------

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
        x, y, w, h = self.rect
        p = self.param
        rounded(x, y, w, h, theme.ROW_RADIUS, (255, 255, 255, theme.ROW_ALPHA[0]))
        left, top, pitch = self._cells()
        rows, steps = len(p.tracks), p.steps
        side = min(pitch, theme.STEPS_PITCH) - 2
        # Bar lines every four steps, between the cells.
        bars = np.arange(4, steps, 4)
        if len(bars):
            fill(255, 255, 255, theme.STEPS_BAR)
            lines = np.stack([left + bars * pitch - 0.5, np.full(len(bars), top + 1)], 1)
            rects(lines, [[1, rows * theme.STEPS_PITCH - 2]])
        # Every cell in one block of rounded-rectangle records.
        grid = np.asarray(p.value, dtype=np.intp).reshape(-1)
        light = tuple(min(255, c + 90) for c in accent)
        palette = np.array(
            [
                (255, 255, 255, theme.STEPS_OFF),
                (*accent, theme.STEPS_HIT),
                (*light, 255),
            ],
            dtype=np.float32,
        )
        n = rows * steps
        block = np.zeros((n, FLOATS_PER_INSTANCE), dtype=np.float32)
        block[:, 0:6] = _state.renderer.matrix
        r, c = np.divmod(np.arange(n), steps)
        block[:, 6] = left + (c + 0.5) * pitch
        block[:, 7] = top + (r + 0.5) * theme.STEPS_PITCH
        block[:, 8:10] = side / 2
        block[:, 10:14] = theme.STEPS_CELL_RADIUS
        block[:, 14:18] = palette[grid] / 255
        block[:, 18] = KIND_RECT_ROUNDED
        block[:, 19] = STROKE_FILL
        _state.renderer.append_records(block)
        if p.playhead is not None and 0 <= p.playhead < steps:
            fill(255, 255, 255, theme.STEPS_PLAYHEAD)
            rect(
                left + p.playhead * pitch,
                top,
                pitch,
                rows * theme.STEPS_PITCH,
                radius=theme.STEPS_CELL_RADIUS,
            )

    def draw_text(self, fonts: Fonts) -> None:
        x, y, _, _ = self.rect
        _, top, _ = self._cells()
        room = theme.STEPS_LABEL_W - theme.TEXT_INSET - 4
        for i, name in enumerate(self.param.tracks):
            if name not in self._names:
                self._names[name] = _fit(fonts.label, name, room)
            cy = top + (i + 0.5) * theme.STEPS_PITCH
            fonts.draw(
                fonts.label, self._names[name], x + theme.TEXT_INSET, cy, theme.READOUT_VALUE_INK
            )


_NOTE_NAMES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_BLACK = frozenset((1, 3, 6, 8, 10))
# The computer-keyboard row, as semitones above the strip's C: A W S E D F T G Y H U J K.
_TYPED = {char: semitone for semitone, char in enumerate("awsedftgyhujk")}


def note_number(note) -> int:
    """A MIDI note number from a note name (``"C4"`` is 60, ``"F#2"``, ``"Bb3"``) or a number.

    Raises:
        ValueError: The name is not a note, or the number is outside 0-127.
        TypeError: ``note`` is neither a string nor an integer.
    """
    if isinstance(note, str):
        name = note.strip()
        pitch = _NOTE_NAMES.get(name[:1].upper())
        accidental = name[1:2] if name[1:2] in ("#", "b") else ""
        octave = name[1 + len(accidental) :]
        try:
            number = int(octave)
        except ValueError:
            number = None
        if pitch is None or number is None:
            raise ValueError(f"{note!r} is not a note name like 'C4' or 'F#2'")
        value = 12 * (number + 1) + pitch + {"#": 1, "b": -1, "": 0}[accidental]
    elif isinstance(note, numbers.Integral) and not isinstance(note, bool):
        value = int(note)
    else:
        raise TypeError(f"a note is a name like 'C4' or a MIDI number, got {note!r}")
    if not 0 <= value <= 127:
        raise ValueError(f"note {note!r} is {value}, outside the MIDI range 0-127")
    return value


def _velocity(t: float) -> float:
    """A velocity in (0, 1] from how far down a key or pad the press was (0 top, 1 bottom)."""
    lo, extra = theme.VELOCITY
    return lo + extra * min(1.0, max(0.0, t))


class _Notes(Widget):
    """What the keyboard and the pads share: callbacks, and the notes held.

    A callback may raise: the note is released in the widget's state first.
    """

    cursor = "hand"
    saved = False

    def __init__(self, name: str, on_note, on_release, tip: str | None) -> None:
        super().__init__(tip)
        self.name = name
        self.on_note, self.on_release = on_note, on_release

    def _on(self, note: int, velocity: float) -> None:
        if self.on_note is not None:
            self.on_note(note, velocity)

    def _off(self, note: int) -> None:
        if self.on_release is not None:
            self.on_release(note)


class Keyboard(_Notes):
    """A piano strip: white and black keys from ``low`` for ``octaves`` octaves.

    A press plays the key under the pointer, with a velocity from how far down the
    key it landed; dragging to another key releases the old note and plays the new
    one; a release anywhere, the panel hiding or the window losing focus releases
    it. While focused (a click focuses it), the computer keyboard plays too:
    A W S E D F T G Y H U J K are the keys from the C at or below the strip's
    lowest key up to the next, and Z and X move that octave down and up. Esc or Tab end the focus.
    """

    height = theme.KEYBOARD_ROW

    def __init__(self, name, low: int, octaves: int, on_note, on_release, tip=None) -> None:
        super().__init__(name, on_note, on_release, tip)
        self.low, self.octaves = low, octaves
        self.notes = range(low, low + 12 * octaves)
        # (note, black, left, width) in white-key units.
        keys, whites = [], 0
        black_w = theme.KEY_BLACK[0]
        for note in self.notes:
            if note % 12 in _BLACK:
                keys.append((note, True, whites - black_w / 2, black_w))
            else:
                keys.append((note, False, whites, 1.0))
                whites += 1
        self.whites = max(whites, 1)
        self._keys = [(n, b, min(max(left, 0.0), self.whites - w), w) for n, b, left, w in keys]
        self.mouse: int | None = None  # the note the pointer holds
        self.typed: dict[int, int | None] = {}  # key code -> its note (None: Z, X or out of range)
        self.octave = 0  # the computer keyboard's octave shift

    @property
    def focused(self) -> bool:
        return self.gui is not None and self.gui._layer.focus is self

    @property
    def held(self) -> set[int]:
        """The notes sounding now: the pointer's and the computer keys'."""
        held = {note for note in self.typed.values() if note is not None}
        if self.mouse is not None:
            held.add(self.mouse)
        return held

    def _hit(self, x: float, y: float):
        """The (note, velocity) under (x, y), or None off the strip."""
        rx, ry, rw, rh = self.rect
        if not (rx <= x <= rx + rw and ry <= y <= ry + rh):
            return None
        u, v = (x - rx) / rw * self.whites, (y - ry) / rh
        black_h = theme.KEY_BLACK[1]
        if v <= black_h:
            for note, black, left, width in self._keys:
                if black and left <= u <= left + width:
                    return note, _velocity(v / black_h)
        whites = [k for k in self._keys if not k[1]]
        if not whites:
            return None
        note = whites[min(int(u), len(whites) - 1)][0]
        return note, _velocity(v)

    def _play(self, hit) -> None:
        self.mouse = None if hit is None else hit[0]
        if hit is not None:
            self._on(*hit)

    def _stop_mouse(self) -> None:
        note, self.mouse = self.mouse, None
        if note is not None:
            self._off(note)

    def press(self, x: float, y: float, shift: bool) -> None:
        self.gui._layer.focus = self
        self._play(self._hit(x, y))

    def drag(self, x: float, y: float, shift: bool) -> None:
        hit = self._hit(x, y)
        if (hit and hit[0]) != self.mouse:
            self._stop_mouse()
            self._play(hit)

    def release(self, x: float, y: float) -> None:
        self._stop_mouse()

    def cancel(self) -> None:
        self._stop_mouse()

    def blur(self) -> None:
        typed, self.typed = self.typed, {}
        try:
            self._stop_mouse()
        finally:
            for note in typed.values():
                if note is not None:
                    self._off(note)

    def key(self, event) -> bool:
        code = event.key
        if code in (Key.ESCAPE, Key.TAB):
            self.gui._layer.focus = None
            return True
        if event.modifiers & _COMMAND_MODIFIERS or not 32 <= code <= 126:
            return False
        char = chr(code).lower()
        if char not in _TYPED and char not in "zx":
            return False
        if code in self.typed:
            return True  # a held key repeating: it plays once
        if char in "zx":
            self.octave = max(-5, min(5, self.octave + (1 if char == "x" else -1)))
            self.typed[code] = None
            return True
        note = self.low - self.low % 12 + 12 * self.octave + _TYPED[char]
        self.typed[code] = note if 0 <= note <= 127 else None
        if self.typed[code] is not None:
            self._on(note, theme.TYPED_VELOCITY)
        return True

    def key_up(self, event) -> None:
        note = self.typed.pop(event.key, None)
        if note is not None:
            self._off(note)

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
        x, y, w, h = self.rect
        unit = w / self.whites
        held = self.held
        lit = (*accent, 255)
        white = [(k[0], x + k[2] * unit, unit - theme.KEY_GAP) for k in self._keys if not k[1]]
        black = [(k[0], x + k[2] * unit, k[3] * unit) for k in self._keys if k[1]]
        for keys, top, height, rest in (
            (white, y, h, theme.KEY_WHITE),
            (black, y, h * theme.KEY_BLACK[1], theme.KEY_BLACK_FILL),
        ):
            if keys:
                xy = np.array([(kx, top) for _, kx, _ in keys])
                size = np.array([(kw, height) for _, _, kw in keys])
                colors = np.array([lit if n in held else rest for n, _, _ in keys], float)
                rects(xy, size, colors)
        if self.focused:
            inset = theme.KEY_RING / 2
            outline(
                x + inset,
                y + inset,
                w - 2 * inset,
                h - 2 * inset,
                2,
                (*accent, 255),
                theme.KEY_RING,
            )


class Pads(_Notes):
    """A grid of square pads: pad ``i`` (row by row from the top left) plays ``base + i``.

    A press plays it, with a velocity from how far down the pad it landed; it is
    lit until the button is released, wherever the pointer is by then.
    """

    def __init__(self, name, rows, cols, base, on_note, on_release, width, tip=None) -> None:
        super().__init__(name, on_note, on_release, tip)
        self.rows, self.cols, self.base = rows, cols, base
        gap = theme.PAD_GAP
        self.height = rows * (width - gap * (cols - 1)) / cols + gap * (rows - 1)
        self.held: int | None = None  # the pad's index

    def _cell(self) -> float:
        return (self.rect[2] - theme.PAD_GAP * (self.cols - 1)) / self.cols

    def _hit(self, x: float, y: float):
        rx, ry, _, _ = self.rect
        cell, gap = self._cell(), theme.PAD_GAP
        col, dx = divmod(x - rx, cell + gap)
        row, dy = divmod(y - ry, cell + gap)
        if not (0 <= col < self.cols and 0 <= row < self.rows) or dx > cell or dy > cell:
            return None
        return int(row) * self.cols + int(col), _velocity(dy / cell)

    def press(self, x: float, y: float, shift: bool) -> None:
        hit = self._hit(x, y)
        if hit is not None:
            self.held = hit[0]
            self._on(self.base + hit[0], hit[1])

    def release(self, x: float, y: float) -> None:
        self.cancel()

    def cancel(self) -> None:
        index, self.held = self.held, None
        if index is not None:
            self._off(self.base + index)

    def draw_shapes(self, fonts: Fonts, accent: tuple[float, float, float], hot: bool) -> None:
        x, y, _, _ = self.rect
        cell, gap = self._cell(), theme.PAD_GAP
        n = self.rows * self.cols
        r, c = np.divmod(np.arange(n), self.cols)
        palette = np.array(
            [(255, 255, 255, theme.PAD_FILL), (*accent, theme.PAD_LIT)], dtype=np.float32
        )
        lit = (np.arange(n) == self.held).astype(np.intp)
        block = np.zeros((n, FLOATS_PER_INSTANCE), dtype=np.float32)
        block[:, 0:6] = _state.renderer.matrix
        block[:, 6] = x + c * (cell + gap) + cell / 2
        block[:, 7] = y + r * (cell + gap) + cell / 2
        block[:, 8:10] = cell / 2
        block[:, 10:14] = theme.PAD_RADIUS
        block[:, 14:18] = palette[lit] / 255
        block[:, 18] = KIND_RECT_ROUNDED
        block[:, 19] = STROKE_FILL
        _state.renderer.append_records(block)
