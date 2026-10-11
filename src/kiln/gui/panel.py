"""Gui: a control panel that Kiln draws on top of the sketch and feeds with input first."""

from collections.abc import Iterable

from kiln import _state
from kiln.events import Key, MouseButton
from kiln.graphics import (
    draw_circle,
    draw_line,
    draw_rectangle,
    fill,
    no_fill,
    set_color,
    set_line_width,
)
from kiln.gui import theme
from kiln.gui.parameter import Parameter
from kiln.gui.widgets import Fonts, Slider, ease, lerp, rounded


class Gui:
    """A panel of controls drawn by Kiln on top of the sketch. Equivalent to ofxPanel.

    Make it in ``setup`` and add controls; each control returns the
    ``Parameter`` it edits, so the sketch reads it like a number (``param.value`` sets it)::

        def setup(self):
            self.gui = kiln.Gui("Circle")
            self.radius = self.gui.slider("radius", 80.0, 10.0, 200.0)

        def draw(self):
            kiln.draw_circle(320, 240, self.radius)

    Unlike ofxPanel, there is no ``draw`` call: every panel is drawn after
    ``App.draw``, on top, on the window (even if an Fbo was left begun), with
    its own transform and style, which are put back afterwards. The panels are
    drawn on a copy of the frame, never into the sketch's canvas, so a sketch
    that keeps its frames (``set_background_auto(False)``, trails) keeps its art
    under them. A sketch with no Gui renders exactly as before.

    The panels are a tool, not part of the art: ``save_screen``,
    ``Image.grab_screen`` and ``kiln.testing.render_frames`` return the sketch
    without them (``render_frames(..., with_gui=True)`` keeps them, for docs).

    Input reaches the panels before the App. A press on a visible panel is
    theirs, along with the drags and the release that follow it, so
    ``mouse_pressed``, ``mouse_dragged`` and ``mouse_released`` never see it;
    a press elsewhere goes to the App as usual. A scroll over a panel is the
    panel's too. Mouse moves always reach ``mouse_moved``. A click raises the
    panel above the others. Tab on its own shows or hides every panel, and
    still reaches ``key_pressed``.

    Drag the header to move the panel (it stays inside the window, even after a
    resize) and click the chevron to collapse it. Sliders: click to jump, drag
    to adjust, hold Shift to drag a tenth as far, double-click to reset.

    Args:
        title: The header's text.
        x: The panel's left edge, in window points.
        y: The panel's top edge, in window points.
        width: The panel's width, in points.

    Raises:
        RuntimeError: No App is running: make panels in ``setup`` (or later).

    Attributes:
        title: The header's text.
        x: The panel's left edge, in window points. Dragging the header changes it.
        y: The panel's top edge, in window points.
        width: The panel's width, in points.
        collapsed: Whether only the header shows. The chevron toggles it.
    """

    title: str = "Controls"
    x: float = 16.0
    y: float = 16.0
    width: float = 260.0
    collapsed: bool = False

    def __init__(
        self, title: str = "Controls", x: float = 16, y: float = 16, width: float = 260
    ) -> None:
        if _state.window is None:
            raise RuntimeError(
                "kiln.Gui needs a running App: make it in App.setup, inside kiln.run() "
                "or kiln.testing.render_frames()."
            )
        self.title = title
        self.x = float(x)
        self.y = float(y)
        self.width = float(width)
        self._visible = True
        self.collapsed = False
        self.accent = theme.ACCENT
        self._rows: list[Slider] = []
        self._grab: tuple[float, float] | None = None  # pointer offset while the header is dragged
        self._active: Slider | None = None  # the control pressed, until the release
        self._chevron = 0.0  # eased hover of the chevron
        self._layer = _state.window.gui_layer
        self._layer.add(self)

    @property
    def visible(self) -> bool:
        """Whether the panel is drawn and takes input. Kiln-specific (ofxGui has no hide).

        Tab toggles it on every panel. Hiding a panel mid-drag ends the drag.
        """
        return self._visible

    @visible.setter
    def visible(self, value: bool) -> None:
        self._visible = bool(value)
        if not self._visible:
            self._cancel()

    def remove(self) -> None:
        """Takes the panel off the window: it is no longer drawn and takes no input.

        Equivalent to destroying an ofxPanel (~ofxPanel). Its Parameters
        keep working. Removing it again does nothing.
        """
        self._layer.remove(self)

    @property
    def accent(self) -> tuple[float, float, float]:
        """The accent colour, (r, g, b) in 0-255. Kiln-specific (ofxGui has no theme).

        Set it to a ``kiln.Color`` or any (r, g, b[, a]) of 0-255 channels; alpha
        is ignored. Ember orange (#FF7A45) by default.
        """
        return self._accent

    @accent.setter
    def accent(self, color: Iterable[float]) -> None:
        r, g, b, *_ = color
        self._accent = (float(r), float(g), float(b))

    def slider(
        self, name: str, value: float, min: float, max: float, *, format: str | None = None
    ) -> Parameter:
        """Adds a slider row and returns its Parameter. Equivalent to ofxPanel::add(ofxSlider).

        The slider is an int slider when ``value``, ``min`` and ``max`` are all
        ints (it only ever yields ints), and a float slider otherwise.

        The value shown on the row is automatic: an int slider shows whole
        numbers with thousands separators, and a float slider shows about three
        significant digits of its range (0 to 5 shows ``1.60``, 10 to 300 shows
        ``140.0``). Pass ``format`` to choose the text yourself.

        Args:
            name: The name shown on the row.
            value: The starting value, also the default a double-click restores.
            min: The value at the left end.
            max: The value at the right end.
            format: A ``str.format`` pattern for the displayed value, such as
                ``'{:.2f}'``, ``'{:.0%}'`` or ``'{:,} px'``. It applies to int
                and float sliders alike. None (the default) is the automatic rule.

        Returns:
            The Parameter the slider edits.

        Raises:
            ValueError: ``min`` is not less than ``max``, ``value`` is outside them,
                or ``format`` is not a ``str.format`` pattern for one number.
            TypeError: A bound or the value is not a number, or ``format`` is not a str.
        """
        param = Parameter(name, value, min, max)
        if not param.min < param.max:
            raise ValueError(f"slider {name!r}: min {min} must be less than max {max}")
        if format is not None:
            if not isinstance(format, str):
                raise TypeError(f"slider {name!r}: format must be a str, got {format!r}")
            try:
                format.format(param.value)
            except (ValueError, IndexError, KeyError) as error:
                raise ValueError(f"slider {name!r}: bad format {format!r}: {error}") from error
        self._rows.append(Slider(param, format))
        return param

    # --- layout -----------------------------------------------------------------------------

    @property
    def height(self) -> float:
        """The panel's height in points: the header, plus the rows unless collapsed.

        Equivalent to ofxPanel::getHeight.
        """
        if self.collapsed or not self._rows:
            return theme.HEADER
        rows = sum(row.height for row in self._rows) + theme.GAP * (len(self._rows) - 1)
        return theme.HEADER + 2 * theme.PAD + rows

    def _layout(self) -> None:
        # Keep the header in the window, after a resize too.
        width, height = _state.renderer.size
        self.x = max(0.0, min(self.x, width - self.width))
        self.y = max(0.0, min(self.y, height - theme.HEADER))
        y = self.y + theme.HEADER + theme.PAD
        x, w = self.x + theme.PAD, self.width - 2 * theme.PAD
        for row in self._rows:
            row.rect = (x, y, w, row.height)
            y += row.height + theme.GAP

    def _contains(self, x: float, y: float) -> bool:
        return (
            self.visible
            and self.x <= x <= self.x + self.width
            and self.y <= y <= self.y + self.height
        )

    def _on_chevron(self, x: float, y: float) -> bool:
        return (
            self._contains(x, y)
            and y < self.y + theme.HEADER
            and x > self.x + self.width - theme.CHEVRON_ZONE
        )

    def _row_at(self, x: float, y: float) -> Slider | None:
        if self.collapsed:
            return None
        for row in self._rows:
            rx, ry, rw, rh = row.rect
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                return row
        return None

    # --- input (called by the window, before the App) -----------------------------------------

    def _press(self, x: float, y: float, button: int, modifiers: int) -> None:
        """A press on the panel (the layer hit-tested it). Only LEFT works the controls."""
        if button != MouseButton.LEFT:
            return
        if y < self.y + theme.HEADER:
            if self._on_chevron(x, y):
                self.collapsed = not self.collapsed
            else:
                self._grab = (x - self.x, y - self.y)
            return
        self._layout()
        row = self._row_at(x, y)
        if row is not None:
            row.press(x, y, bool(modifiers & Key.SHIFT))
            self._active = row

    def _drag(self, x: float, y: float, modifiers: int) -> None:
        if self._grab is not None:
            width, height = _state.renderer.size
            gx, gy = self._grab
            self.x = max(0.0, min(x - gx, width - self.width))
            self.y = max(0.0, min(y - gy, height - theme.HEADER))
        elif self._active is not None:
            self._active.drag(x, y, bool(modifiers & Key.SHIFT))

    def _release(self, x: float, y: float) -> None:
        """The gesture's button went up at (x, y)."""
        if self._active is not None:
            self._active.release(x, y)
        self._grab = self._active = None

    def _cancel(self) -> None:
        """Ends the gesture without a release (the panel was hidden or removed)."""
        if self._active is not None:
            self._active.cancel()
        self._grab = self._active = None

    # --- drawing (called by the window, after App.draw, inside the overlay) ----------------------

    def _draw(self, fonts: Fonts, hot: bool) -> None:
        """Draws the panel; ``hot``: it is the one the pointer is on (or held by), for hover."""
        if not self._visible:
            return
        self._layout()
        window = self._layer.window
        mx, my = window.mouse_x, window.mouse_y
        hovered = self._row_at(mx, my) if hot and self._grab is None else None
        if self._active is not None:
            hovered = self._active
        self._chevron = ease(self._chevron, 1.0 if hot and self._on_chevron(mx, my) else 0.0)

        # Pass 1: every shape (one SDF segment).
        x, y, w, h = self.x, self.y, self.width, self.height
        radius = theme.PANEL_RADIUS
        for grow, drop, alpha in theme.SHADOW:
            rounded(
                x - grow,
                y - grow + drop,
                w + 2 * grow,
                h + 2 * grow,
                radius + grow,
                (0, 0, 0, alpha),
            )
        rounded(x, y, w, h, radius, theme.PANEL_FILL)
        no_fill()
        set_line_width(1)
        rounded(x + 0.5, y + 0.5, w - 1, h - 1, radius - 0.5, theme.HAIRLINE)
        fill()
        set_color(theme.GRIP)
        for i in range(3):
            for j in range(2):
                draw_circle(x + theme.GRIP_X + j * 4, y + theme.GRIP_Y + i * 4, 1.1)
        self._draw_chevron(x + w - theme.CHEVRON_INSET, y + theme.HEADER / 2)
        if not self.collapsed and self._rows:
            set_color(theme.DIVIDER)
            draw_rectangle(x + 1, y + theme.HEADER - 1, w - 2, 1)
            for row in self._rows:
                row.draw_shapes(fonts, self._accent, row is hovered)

        # Pass 2: every string (one text segment: all fonts share one atlas).
        fonts.draw(
            fonts.title, self.title, x + theme.TITLE_X, y + theme.HEADER / 2, theme.TITLE_INK
        )
        if not self.collapsed:
            for row in self._rows:
                row.draw_text(fonts)

    def _draw_chevron(self, cx: float, cy: float) -> None:
        set_color(255, 255, 255, lerp(theme.CHEVRON_ALPHA, self._chevron))
        set_line_width(1.5)
        if self.collapsed:  # pointing right
            draw_line(cx - 2, cy - 4, cx + 2, cy)
            draw_line(cx + 2, cy, cx - 2, cy + 4)
        else:  # pointing down
            draw_line(cx - 4, cy - 2, cx, cy + 2)
            draw_line(cx, cy + 2, cx + 4, cy - 2)
