"""Faceplate: a hardware panel drawn by Kiln, with faders and buttons bound to Parameters.

A ``Faceplate`` is a black panel of hardware-replica controls, drawn on top of the
sketch and fed input before the App, exactly like a ``kiln.Gui`` panel: it registers
with the window's ``GuiLayer``, so the layer's rules (capture, topmost first, Tab,
tooltips, cursors) are the same for both.

Positions and sizes are in *panel units*: a widget's position is measured on the
panel at scale 1, and the plate draws it at ``(plate.x + px * scale, plate.y + py *
scale)``. Faders and buttons are placed by their centre (what a photo measures),
section bars by their top-left corner.

Each control edits a ``Parameter`` and draws from its value every frame, so a change
from anywhere else (MIDI, a preset, the sketch) moves the handle or lights the LED.

- ``Fader``: a vertical slot with a 0-10 scale on both sides. Drag up or down from
  anywhere on it (it never jumps to the pointer, as a real fader can't), hold Shift
  to drag ``theme.FINE`` as far, double-click to reset, scroll to nudge.
- ``Button``: a round button with a column of LEDs. ``"toggle"`` flips a bool and
  lights its LED while True; ``"cycle"`` steps a choice (or an int) to its next
  value on each press, wrapping, and lights that value's LED; ``"momentary"`` holds
  a bool True while pressed.
- ``Section``: a coloured bar with a caps title and the thin frame lines that box
  the section below it.

The plate draws its shapes, then its text, as a Gui panel does: one SDF segment
and one text segment.
"""

import math
from collections.abc import Sequence

import numpy as np

from kiln import _state
from kiln.events import Key, MouseButton
from kiln.graphics import apply_matrix, circle, fill, lines, rect, stroke, style, transform
from kiln.graphics import text as _text
from kiln.gui import theme
from kiln.gui.parameter import Parameter
from kiln.gui.widgets import Fonts, Widget, _bounds, is_double_click

# --- the look (panel units at scale 1, colours 0-255) --------------------------------------
PANEL = (30, 31, 35, 255)
INK = (240, 240, 236, 255)  # labels, scales and frame lines
RED = (226, 52, 40)  # a Juno section bar
BLUE = (74, 120, 186)  # a SoundForce section bar (the bottom-row control sections)
BAR = 34  # a section bar's height
FRAME_GAP = 8  # the bar's bottom to the top of its frame lines
FRAME_LINE = 2.0
SLANT = 0.2  # the oblique of the panel's lettering: x shifts this much per unit up

TITLE_FONT = ("Inter SemiBold", 24)
LABEL_FONT = ("Inter SemiBold", 15)
SCALE_FONT = ("Inter SemiBold", 9)

TRAVEL = 114  # a fader's 0 to 10 tick, centre to centre
SCALE_HALF = 23  # a fader's centre to the outer end of its ticks: neighbours' scales meet
SLOT = (6, TRAVEL + 14)  # the slot's width and height
SLOT_FILL = (6, 6, 7, 255)
SLOT_EDGE = (70, 70, 74, 255)
TICK = 1.2
HANDLE = (13, 24)  # the cap's width and height
HANDLE_FILL = (12, 12, 13, 255)
HANDLE_EDGE = (88, 88, 92, 255)
HANDLE_LIT = (60, 60, 64, 255)  # the cap's edge while dragged
SCROLL = 0.02  # of a fader's range per scroll unit

BUTTON_RADIUS = 13
BUTTON_FILL = (64, 65, 68, 255)
BUTTON_DOWN = (44, 45, 48, 255)
BUTTON_RING = (14, 14, 15, 255)
LED_RADIUS = 4.5
LED_PITCH = 19  # between two LEDs of a column
LED_ABOVE = 30  # a button's centre to the lowest LED of a column above it
LED_OFF = (112, 116, 108, 255)
LED_ON = (255, 70, 46, 255)
LED_GLOW = (255, 70, 46, 70)
LED_LABEL_X = 11  # an LED's centre to its label
DIM = 0.35  # a greyed-out control's LEDs and handle, of their alpha

KINDS = ("toggle", "cycle", "momentary")


def _caps(s: str) -> str:
    """Panel lettering: upper case, ASCII only."""
    return s.upper().encode("ascii", "replace").decode("ascii")


class Control(Widget):
    """What a faceplate holds: a ``widgets.Widget`` placed, hit-tested and drawn by the plate.

    Input is the Widget protocol (``press``/``drag``/``release``/``cancel``/``scroll``,
    ``cursor_at``, ``tip``), in window points. ``pos`` is the position in panel units,
    ``plate`` the Faceplate it is on, and ``box()`` the hit rectangle in window points.
    The plate draws every control's ``shapes()``, then every control's ``lettering()``.
    """

    def __init__(self, tip: str | None = None) -> None:
        super().__init__(tip)
        self.pos = (0.0, 0.0)
        self.plate: Faceplate | None = None
        self.disabled = False  # greyed out: a feature Kiln lacks (it still follows its Parameter)

    def _at(self, dx: float = 0.0, dy: float = 0.0) -> tuple[float, float]:
        """The window point ``(dx, dy)`` panel units from ``pos``."""
        plate = self.plate
        assert plate is not None  # placed: the plate draws and feeds only its own
        s = plate.scale
        return plate.x + (self.pos[0] + dx) * s, plate.y + (self.pos[1] + dy) * s

    def box(self) -> tuple[float, float, float, float]:
        return (0.0, 0.0, 0.0, 0.0)

    def contains(self, x: float, y: float) -> bool:
        bx, by, bw, bh = self.box()
        return bx <= x <= bx + bw and by <= y <= by + bh

    def shapes(self) -> None:
        pass

    def lettering(self) -> None:
        pass


class Fader(Control):
    """A vertical fader: a slot, a black cap, and a white 0-10 scale on both sides.

    Its position is the centre of its travel. The bottom is the Parameter's ``min``,
    the top its ``max``. ``marks`` are the three numerals at the bottom, middle and
    top of the scale (``("-1", "0", "+1")`` for a tune fader).

    Args:
        param: A number Parameter with a min and a max.
        label: The caption above the scale ("" for none).
        marks: The bottom, middle and top numerals.
        tip: A tooltip.
    """

    cursor = "vresize"

    def __init__(
        self,
        param: Parameter,
        label: str = "",
        marks: Sequence[str] = ("0", "5", "10"),
        tip: str | None = None,
    ) -> None:
        if param.min is None or param.max is None or param.kind not in ("float", "int"):
            raise ValueError(f"Fader {param.name!r} needs a number Parameter with a min and max")
        super().__init__(tip)
        self.param = param
        self.label = _caps(label)
        self.marks = tuple(_caps(m) for m in marks)
        if len(self.marks) != 3:
            raise ValueError("a Fader's marks are three numerals: bottom, middle, top")
        # The sides that print numerals: a group of faders prints outside only.
        self.sides: tuple[int, ...] = (-1, 1)
        self.dragging = False
        self._anchor = (0.0, 0.0, False)  # (y, fraction, shift) the drag measures from
        self._last_y = 0.0
        self._f = 0.0  # the drag's own fraction: an int fader keeps the in-between
        self._notches = 0.0

    def fraction(self) -> float:
        lo, hi = _bounds(self.param)
        return min(1.0, max(0.0, (self.param.value - lo) / (hi - lo)))

    def _set_fraction(self, f: float) -> None:
        lo, hi = _bounds(self.param)
        self._f = min(1.0, max(0.0, f))
        self.param.value = lo + self._f * (hi - lo)

    def handle_y(self) -> float:
        """The cap's centre, in window points: the bottom tick at ``min``, the top at ``max``."""
        return self._at(0, TRAVEL / 2 - self.fraction() * TRAVEL)[1]

    def box(self) -> tuple[float, float, float, float]:
        s = self.plate.scale if self.plate is not None else 1.0
        x, y = self._at(-SCALE_HALF, -TRAVEL / 2 - HANDLE[1] / 2)
        return x, y, 2 * SCALE_HALF * s, (TRAVEL + HANDLE[1]) * s

    # --- input ------------------------------------------------------------------------------

    def press(self, x: float, y: float, shift: bool) -> None:
        if is_double_click(self, x, y):
            self.param.reset()
            return
        self._f = self.fraction()
        self._anchor = (y, self._f, shift)
        self._last_y = y
        self.dragging = True

    def drag(self, x: float, y: float, shift: bool) -> None:
        if not self.dragging:
            return
        ay, af, ashift = self._anchor
        if shift != ashift:  # Shift went down or up mid-drag: carry on at the new speed
            ay, af = self._last_y, self._f
            self._anchor = (ay, af, shift)
        assert self.plate is not None
        span = TRAVEL * self.plate.scale
        self._set_fraction(af + (ay - y) / span * (theme.FINE if shift else 1.0))
        self._last_y = y

    def release(self, x: float, y: float) -> None:
        self.dragging = False

    def cancel(self) -> None:
        self.dragging = False

    def scroll(self, x: float, y: float, dx: float, dy: float) -> bool:
        p = self.param
        lo, hi = _bounds(p)
        step = dy * SCROLL * (hi - lo)
        if p.kind == "int":  # small scrolls add up until they make a whole step
            if self._notches * step < 0:
                self._notches = 0.0
            self._notches += step
            step, self._notches = math.modf(self._notches)[::-1]
        p.value = p.value + step
        return True

    # --- drawing ----------------------------------------------------------------------------

    def shapes(self) -> None:
        assert self.plate is not None
        s = self.plate.scale
        cx, cy = self._at()
        ys = cy + (TRAVEL / 2 - np.arange(11) * TRAVEL / 10) * s
        inner, outer = (SLOT[0] / 2 + 3) * s, SCALE_HALF * s
        p1 = np.concatenate(
            [np.stack([np.full(11, cx - outer), ys], 1), np.stack([np.full(11, cx + inner), ys], 1)]
        )
        p2 = np.concatenate(
            [np.stack([np.full(11, cx - inner), ys], 1), np.stack([np.full(11, cx + outer), ys], 1)]
        )
        with style(fill=None, stroke=INK, stroke_width=TICK * s):
            lines(p1, p2)
        sw, sh = SLOT[0] * s, SLOT[1] * s
        fill(SLOT_EDGE)
        rect(cx - sw / 2 - s, cy - sh / 2 - s, sw + 2 * s, sh + 2 * s, radius=sw / 2 + s)
        fill(SLOT_FILL)
        rect(cx - sw / 2, cy - sh / 2, sw, sh, radius=sw / 2)
        hw, hh = HANDLE[0] * s, HANDLE[1] * s
        hy = self.handle_y()
        dim = DIM if self.disabled else 1.0
        edge = HANDLE_LIT if self.dragging else HANDLE_EDGE
        fill(*edge[:3], edge[3] * dim)
        rect(cx - hw / 2 - s, hy - hh / 2 - s, hw + 2 * s, hh + 2 * s, radius=3 * s)
        fill(HANDLE_FILL)
        rect(cx - hw / 2, hy - hh / 2, hw, hh, radius=2.5 * s)
        fill(*INK[:3], INK[3] * dim)
        rect(cx - hw / 2 + 2 * s, hy - 0.75 * s, hw - 4 * s, 1.5 * s)
        for dx in (-2.0, 2.0):  # the grip marks at the cap's foot
            rect(cx + (dx - 0.6) * s, hy + hh / 2 - 6 * s, 1.2 * s, 4 * s)

    def lettering(self) -> None:
        plate = self.plate
        assert plate is not None
        font = plate._font(*SCALE_FONT)
        for i, mark in enumerate(self.marks):
            dy = TRAVEL / 2 - i * TRAVEL / 2 - 6
            for side in self.sides:
                x, y = self._at(side * (SCALE_HALF - 1), dy)
                plate._text(font, mark, x, y, INK, align=-side)
        if self.label:
            x, y = self._at(0, -TRAVEL / 2 - 30)
            plate._text(plate._font(*LABEL_FONT), self.label, x, y, INK, align=0, slant=True)


class Button(Control):
    """A round dark-grey button with a column of LEDs, each with an optional label.

    Its position is the button's centre. The LEDs stack downward from ``leds_at``, the
    top LED's offset from the centre in panel units; by default the column sits just
    above the button (a little to the left when it has labels, which go to the right).

    Args:
        param: A bool Parameter (toggle, momentary), or a choice or int Parameter (cycle).
        kind: ``"toggle"``, ``"cycle"`` or ``"momentary"``.
        leds: How many LEDs (0-5). Default: one for a toggle or momentary, one per value for
            a cycle.
        labels: The LEDs' labels, top first (default: a cycle's options; none otherwise).
        label: A caption above the column ("" for none).
        leds_at: The top LED's offset from the button's centre, in panel units.
        pitch: The LEDs' spacing, in panel units.
        tip: A tooltip.

    Raises:
        ValueError: An unknown kind, a Parameter that kind can't step, or more than 5 LEDs.
    """

    cursor = "hand"

    def __init__(
        self,
        param: Parameter,
        kind: str = "toggle",
        *,
        leds: int | None = None,
        labels: Sequence[str] = (),
        label: str = "",
        leds_at: tuple[float, float] | None = None,
        pitch: float = LED_PITCH,
        tip: str | None = None,
    ) -> None:
        if kind not in KINDS:
            raise ValueError(f"Button kind must be one of {', '.join(KINDS)}, got {kind!r}")
        if kind == "cycle":
            if param.options is None and param.kind != "int":
                raise ValueError(f"a cycle Button steps a choice or int Parameter: {param.name!r}")
            if param.kind == "int" and (param.min is None or param.max is None):
                raise ValueError("a cycle Button's int Parameter needs a min and max")
        elif param.kind != "bool":
            raise ValueError(f"a {kind} Button edits a bool Parameter: {param.name!r}")
        super().__init__(tip)
        self.param = param
        self.kind = kind
        self.values = self._values()
        if leds is None:
            leds = len(self.values) if kind == "cycle" else 1
        if not 0 <= leds <= 5:
            raise ValueError(f"a Button has 0 to 5 LEDs, got {leds}")
        self.leds = leds
        if not labels and kind == "cycle" and param.options is not None:
            labels = param.options
        self.labels = tuple(_caps(t) for t in labels)[:leds]
        self.label = _caps(label)
        if leds_at is None:
            dx = -8.0 if self.labels else 0.0
            leds_at = (dx, -(LED_ABOVE + LED_PITCH * (leds - 1)))
        self.leds_at = leds_at
        self.pitch = float(pitch)
        self.down = False

    def _values(self) -> tuple:
        p = self.param
        if self.kind != "cycle":
            return (True,)
        if p.options is not None:
            return p.options
        lo, hi = _bounds(p)
        return tuple(range(int(lo), int(hi) + 1))

    def lit(self) -> list[bool]:
        """Which LEDs are lit, top first, from the Parameter's value."""
        value = self.param.value
        if self.kind != "cycle":
            return [bool(value)] * self.leds
        return [i < len(self.values) and self.values[i] == value for i in range(self.leds)]

    def box(self) -> tuple[float, float, float, float]:
        s = self.plate.scale if self.plate is not None else 1.0
        r = BUTTON_RADIUS + 2
        x, y = self._at(-r, -r)
        return x, y, 2 * r * s, 2 * r * s

    def contains(self, x: float, y: float) -> bool:
        cx, cy = self._at()
        s = self.plate.scale if self.plate is not None else 1.0
        return math.hypot(x - cx, y - cy) <= (BUTTON_RADIUS + 2) * s

    # --- input ------------------------------------------------------------------------------

    def press(self, x: float, y: float, shift: bool) -> None:
        self.down = True
        p = self.param
        if self.kind == "toggle":
            p.value = not p.value
        elif self.kind == "momentary":
            p.value = True
        else:
            values = self.values
            i = values.index(p.value) if p.value in values else -1
            p.value = values[(i + 1) % len(values)]

    def release(self, x: float, y: float) -> None:
        self.cancel()

    def cancel(self) -> None:
        self.down = False
        if self.kind == "momentary":
            self.param.value = False

    # --- drawing ----------------------------------------------------------------------------

    def _led(self, i: int) -> tuple[float, float]:
        return self._at(self.leds_at[0], self.leds_at[1] + i * self.pitch)

    def shapes(self) -> None:
        assert self.plate is not None
        s = self.plate.scale
        stroke(None)
        for i, on in enumerate(self.lit()):
            _led(*self._led(i), s, on, self.disabled)
        cx, cy = self._at()
        fill(BUTTON_RING)
        circle(cx, cy + s, (BUTTON_RADIUS + 1.5) * s)
        fill(BUTTON_DOWN if self.down else BUTTON_FILL)
        circle(cx, cy, BUTTON_RADIUS * s)

    def lettering(self) -> None:
        plate = self.plate
        assert plate is not None
        font = plate._font(*LABEL_FONT)
        for i, label in enumerate(self.labels):
            x, y = self._led(i)
            plate._text(font, label, x + LED_LABEL_X * plate.scale, y, INK, align=1, slant=True)
        if self.label:
            x, y = self._at(0, self.leds_at[1] - 24 if self.leds else -BUTTON_RADIUS - 24)
            plate._text(font, self.label, x, y, INK, align=0, slant=True)


def _led(x: float, y: float, s: float, on: bool, disabled: bool) -> None:
    """An LED at (x, y), lit or not; a greyed-out one is dim either way."""
    dim = DIM if disabled else 1.0
    if on and not disabled:
        fill(LED_GLOW)
        circle(x, y, (LED_RADIUS + 3) * s)
    rgba = LED_ON if on else LED_OFF
    fill(*rgba[:3], rgba[3] * dim)
    circle(x, y, LED_RADIUS * s)


class Lamp(Control):
    """A status LED with no button, lit while its bool Parameter is True. Placed by its centre."""

    def __init__(self, param: Parameter, tip: str | None = None) -> None:
        super().__init__(tip)
        self.param = param

    def box(self) -> tuple[float, float, float, float]:
        s = self.plate.scale if self.plate is not None else 1.0
        x, y = self._at(-LED_RADIUS, -LED_RADIUS)
        return x, y, 2 * LED_RADIUS * s, 2 * LED_RADIUS * s

    def shapes(self) -> None:
        assert self.plate is not None
        _led(*self._at(), self.plate.scale, bool(self.param.value), self.disabled)


class Print(Control):
    """Lettering printed on the panel, centred on its position (or starting or ending there).

    Args:
        text: The text (ASCII; upper case unless ``caps`` is False).
        size: The font size, in panel units.
        align: 1 starts at the position, 0 centres on it, -1 ends there.
        face: A bundled Gui typeface.
        slant: Whether it leans, as the panel's italic lettering does.
        color: Its colour.
        caps: Whether it is set in capitals.
    """

    def __init__(
        self,
        text: str,
        size: float = LABEL_FONT[1],
        align: int = 0,
        face: str = LABEL_FONT[0],
        slant: bool = True,
        color: Sequence[float] = INK,
        caps: bool = True,
    ) -> None:
        super().__init__(None)
        self.text = _caps(text) if caps else text.encode("ascii", "replace").decode("ascii")
        self.size, self.align, self.face = float(size), int(align), face
        self.slant, self.color = slant, tuple(color)

    def contains(self, x: float, y: float) -> bool:
        return False

    def lettering(self) -> None:
        plate = self.plate
        assert plate is not None
        x, y = self._at()
        font = plate._font(self.face, self.size)
        plate._text(font, self.text, x, y, self.color, align=self.align, slant=self.slant)


class Section(Control):
    """A section's coloured bar with its caps title, and the thin white lines that box it.

    Its position is the bar's top-left corner. The frame lines run down both sides
    from just below the bar for ``frame`` panel units; ``bottom`` draws a line along
    the frame's foot in that colour (the panel's red rule under the bottom row).

    Args:
        title: The bar's title.
        width: The bar's width, in panel units.
        frame: How far the frame lines reach below the bar (0: no frame).
        color: The bar's colour, (r, g, b): ``RED`` (Juno) or ``BLUE`` (SoundForce).
        ink: The title's colour.
        bottom: The colour of a line along the frame's foot, or None.
    """

    def __init__(
        self,
        title: str,
        width: float,
        frame: float = 0.0,
        color: Sequence[float] = RED,
        ink: Sequence[float] = INK,
        bottom: Sequence[float] | None = None,
    ) -> None:
        super().__init__(None)
        self.title = _caps(title)
        self.width = float(width)
        self.frame = float(frame)
        self.color = tuple(color)
        self.ink = tuple(ink)
        self.bottom = None if bottom is None else tuple(bottom)

    def contains(self, x: float, y: float) -> bool:
        return False  # print on the panel: nothing to press

    def shapes(self) -> None:
        assert self.plate is not None
        s = self.plate.scale
        x, y = self._at()
        w = self.width * s
        stroke(None)
        fill(self.color)
        rect(x, y, w, BAR * s)
        if self.frame > 0:
            top, foot = y + (BAR + FRAME_GAP) * s, y + (BAR + self.frame) * s
            lw = FRAME_LINE * s
            fill(INK)
            rect(x, top, lw, foot - top)
            rect(x + w - lw, top, lw, foot - top)
            if self.bottom is not None:
                fill(self.bottom)
                rect(x, foot - lw, w, 2 * lw)

    def lettering(self) -> None:
        plate = self.plate
        assert plate is not None
        x, y = self._at(self.width / 2, BAR / 2)
        plate._text(plate._font(*TITLE_FONT), self.title, x, y, self.ink, align=0, slant=True)


class Faceplate:
    """A black hardware panel at (x, y), holding faders, buttons and section bars.

    Make it in ``setup``, then ``add`` controls at positions in panel units::

        def setup(self):
            self.plate = kiln.gui.faceplate.Faceplate(20, 20, scale=1.5, width=400, height=240)
            self.cutoff = kiln.Parameter("cutoff", 0.5, 0.0, 1.0)
            self.plate.add(Fader(self.cutoff, "FREQ"), 60, 140)

    It is drawn after ``App.draw`` and takes input before the App, as a ``kiln.Gui``
    panel does, with the same layer rules: a press anywhere on the plate is the plate's,
    with its drag and release; Tab shows or hides it with the Gui panels.

    Args:
        x: The plate's left edge, in window points.
        y: The plate's top edge, in window points.
        scale: Window points per panel unit.
        width: The plate's width, in panel units.
        height: The plate's height, in panel units.

    Raises:
        RuntimeError: No App is running.
    """

    def __init__(
        self, x: float = 0, y: float = 0, scale: float = 1.0, width: float = 600, height=400
    ) -> None:
        if _state.window is None:
            raise RuntimeError("a Faceplate needs a running App: make it in App.setup")
        self.x, self.y, self.scale = float(x), float(y), float(scale)
        self.width, self.height = float(width), float(height)
        self._rows: list[Control] = []  # the controls, in drawing order ("rows": the layer's word)
        self._active: Control | None = None  # the control pressed, until the release
        self._visible = True
        self._fonts: dict = {}  # (face, size, scale) -> (Font, half cap height)
        # The part drawn black, (left, top, width, height) in panel units: the whole plate.
        self.extent = (0.0, 0.0, self.width, self.height)
        self._layer = _state.window.gui_layer
        self._layer.add(self)

    def add(self, control: Control, x: float, y: float) -> Control:
        """Puts ``control`` on the plate at (x, y) panel units; returns it."""
        control.pos = (float(x), float(y))
        control.plate = self
        self._rows.append(control)
        return control

    @property
    def controls(self) -> list[Control]:
        """The controls on the plate, in the order they were added (and are drawn)."""
        return list(self._rows)

    @property
    def visible(self) -> bool:
        """Whether the plate is drawn and takes input. Hiding it mid-drag ends the drag."""
        return self._visible

    @visible.setter
    def visible(self, value: bool) -> None:
        self._visible = bool(value)
        if not self._visible:
            self._layer.release_panel(self)

    def remove(self) -> None:
        """Takes the plate off the window. Its Parameters keep working. Again does nothing."""
        self._layer.remove(self)

    # --- the layer's panel protocol ----------------------------------------------------------

    def _contains(self, x: float, y: float) -> bool:
        s = self.scale
        left, top, w, h = self.extent
        x0, y0 = self.x + left * s, self.y + top * s
        return self._visible and x0 <= x <= x0 + w * s and y0 <= y <= y0 + h * s

    def _row_at(self, x: float, y: float) -> Control | None:
        for control in reversed(self._rows):
            if control.contains(x, y):
                return control
        return None

    def _cursor_at(self, x: float, y: float) -> str | None:
        if not self._contains(x, y):
            return None
        control = self._row_at(x, y)
        return None if control is None else control.cursor_at(x, y)

    def _press(self, x: float, y: float, button: int, modifiers: int) -> None:
        if button != MouseButton.LEFT:
            return
        control = self._row_at(x, y)
        if control is not None:
            self._active = control  # first: a press that raises still gets its release
            control.press(x, y, bool(modifiers & Key.SHIFT))

    def _drag(self, x: float, y: float, modifiers: int) -> None:
        if self._active is not None:
            self._active.drag(x, y, bool(modifiers & Key.SHIFT))

    def _release(self, x: float, y: float) -> None:
        active, self._active = self._active, None
        if active is not None:
            active.release(x, y)

    def _scroll(self, x: float, y: float, dx: float, dy: float) -> None:
        control = self._row_at(x, y)
        if control is not None:
            control.scroll(x, y, dx, dy)

    def _cancel(self) -> None:
        if self._active is not None:
            self._active.cancel()
        self._active = None

    # --- drawing -----------------------------------------------------------------------------

    def _font(self, face: str, size: float):
        """The Gui's typeface ``face`` at ``size`` panel units, with its half cap height."""
        key = (face, size, self.scale)
        entry = self._fonts.get(key)
        if entry is None:
            from kiln.graphics.truetype import Font

            font = Font(face, size * self.scale)
            entry = self._fonts[key] = (font, -font.text_bounds("H", 0, 0).y / 2)
        return entry

    def _text(self, entry, s: str, x: float, cy: float, rgba, align: int = 1, slant=False):
        """Draws ``s`` centred on ``cy``: from ``x`` (align 1), centred (0) or ending there (-1).

        ``slant`` leans it by ``SLANT``, the panel's oblique lettering.
        """
        font, half_cap = entry
        width = font.text_width(s)
        left = x - width * (1 - align) / 2
        base = cy + half_cap
        fill(rgba)
        if not slant:
            _text(s, round(left), round(base), font=font)
            return
        with transform():
            # Shear about the baseline: x moves right by SLANT per point above it.
            apply_matrix([[1, -SLANT, SLANT * base], [0, 1, 0]])
            _text(s, left, base, font=font)

    def _draw(self, fonts: Fonts, hot: bool) -> None:
        """Draws the plate (the layer calls it inside the overlay, after App.draw)."""
        if not self._visible:
            return
        s = self.scale
        stroke(None)
        fill(PANEL)
        left, top, w, h = self.extent
        rect(self.x + left * s, self.y + top * s, w * s, h * s)
        for control in self._rows:
            control.shapes()
        stroke(None)
        for control in self._rows:
            control.lettering()


__all__ = ["BLUE", "RED", "Button", "Control", "Faceplate", "Fader", "Lamp", "Print", "Section"]
