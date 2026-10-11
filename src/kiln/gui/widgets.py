"""The controls a Gui panel lays out: each draws its shapes, then its text, and takes input.

A panel draws in passes, all its shapes and then all its text, never control by
control, so the whole panel is one SDF segment and one text segment (every
TrueTypeFont shares one glyph atlas). A control therefore splits its drawing in
two: ``draw_shapes`` and ``draw_text``.
"""

import math

from kiln import _state
from kiln.events import Key
from kiln.graphics import (
    draw_circle,
    draw_line,
    draw_rect_rounded,
    draw_rectangle,
    fill,
    no_fill,
    set_color,
    set_line_width,
)
from kiln.gui import theme
from kiln.gui.parameter import Parameter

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
    accent as it goes. A toggle that was not drawn last frame (its folder or
    panel folded, or hidden) shows its state at once rather than easing from a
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
        if self._drawn is not None and frame - self._drawn > 1:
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


def _fit(font, text: str, width: float) -> str:
    """``text``, cut short with "..." if it is wider than ``width`` in ``font``."""
    if font.string_width(text) <= width:
        return text
    while text and font.string_width(text + "...") > width:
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
            self._name_width = self.gui._layer.fonts.label.string_width(self.param.name)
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
        room = width - cls.field_offset(fonts.label.string_width(name))
        segment = room / len(options) - 2 * theme.SEGMENT_TEXT_PAD
        return all(fonts.value.string_width(option) <= segment for option in options)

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

    def draw_shapes(self, fonts: Fonts, accent: tuple, hot: bool) -> None:
        if not self._widths:
            self._widths = tuple(fonts.value.string_width(option) for option in self.options)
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

    def draw_shapes(self, fonts: Fonts, accent: tuple, hot: bool) -> None:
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
            gap = abs(left + font.string_width(text[start:i]) - x)
            if gap < best_gap:
                best, best_gap = i, gap
        self.caret = best
        self._since = _state.frame_start

    def key(self, event) -> bool:
        code, text = event.key, self.param.value
        caret = min(self.caret, len(text))
        if code in (Key.RETURN, Key.ESC, Key.TAB):
            self.gui._layer.focus = None
        elif code == Key.BACKSPACE and caret > 0:
            text, caret = text[: caret - 1] + text[caret:], caret - 1
        elif code == Key.DEL:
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

    def draw_shapes(self, fonts: Fonts, accent: tuple, hot: bool) -> None:
        focused = self.focused
        self.hover = ease(self.hover, 1.0 if hot or focused else 0.0)
        fx, y, fw, h = self._field()
        if focused:
            self._box(theme.FIELD_FOCUS_ALPHA)
            no_fill()
            set_line_width(theme.FIELD_OUTLINE)
            inset = theme.FIELD_OUTLINE / 2
            rounded(
                fx + inset,
                y + inset,
                fw - 2 * inset,
                h - 2 * inset,
                theme.ROW_RADIUS,
                (*accent, 255),
            )
            fill()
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
            set_color(theme.CARET_INK)
            draw_rectangle(fx + theme.FIELD_TEXT_X + self._shown[1], y + cy, cw, h - 2 * cy)

    def _window(self, font, text: str, caret: int, room: float) -> tuple[str, float]:
        """The part of ``text`` that fits ``room`` with the caret in it, and the caret's x."""
        start = min(self._start, caret)
        while start < caret and font.string_width(text[start:caret]) > room:
            start += 1
        while start > 0 and font.string_width(text[start - 1 :]) <= room:
            start -= 1  # room to spare on the right: show more on the left
        end = len(text)
        while end > caret and font.string_width(text[start:end]) > room:
            end -= 1
        self._start = start
        return text[start:end], font.string_width(text[start:caret])

    def draw_text(self, fonts: Fonts) -> None:
        super().draw_text(fonts)
        fx, y, _, h = self._field()
        fonts.draw(fonts.value, self._shown[0], fx + theme.FIELD_TEXT_X, y + h / 2, theme.LABEL_INK)
