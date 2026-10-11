"""GuiLayer: a window's Gui panels, and the input and drawing rules they share.

Kiln-specific, no oF equivalent. The window owns one layer and offers it every
input event before anything else sees it, through five hooks that each return
True when the layer consumed the event:

- ``press(x, y, button, modifiers)``, ``move(x, y, modifiers)`` and
  ``release(x, y, button)``: mouse buttons and the pointer. A consumed move
  still updates ``mouse_x``/``mouse_y``; only the App's handler is skipped.
- ``scroll(x, y, scroll_x, scroll_y)``.
- ``key(code, pressed, modifiers)``: before the window's Esc-quits check, so a
  focused control can keep Esc and Tab for itself.

and draws the panels after the frame with ``draw()``. The rules:

- **Topmost first.** ``panels`` is the z-order, the last on top. A press goes to
  the topmost visible panel under the pointer, which is raised to the top.
  Hover shows only on the topmost panel under the pointer.
- **First press.** Only a press with no other button held can land on a panel,
  so a drag the App began stays the App's, even over a panel.
- **Capture.** The panel that took a press holds the pointer until every button
  is up: the moves, presses and releases in between are its own, and never reach
  the App. Its gesture (a slider drag, a header drag) follows the button that
  started it and ends on that button's release; other buttons are ignored.
  Hiding or removing the panel ends the gesture; the buttons still held stay
  swallowed (no panel, and not the App, gets them) until every one is up.
- **Scroll.** A scroll over a visible panel, or while a panel holds the pointer,
  is the panel's.
- **Cursor.** A pointing hand over a clickable control and a horizontal-resize
  arrow over a slider (GLFW standard cursors), and the arrow elsewhere. It is set
  only when that choice changes, never every frame, so a cursor the sketch sets
  itself stays until the pointer enters a control. While a panel holds the pointer
  the cursor is its pressed control's.
- **Tooltips.** After ``theme.TIP_DELAY`` (frame clock) with the pointer still on
  a control that has a ``tip``, the tip shows next to the pointer, on top of every
  panel. It hides while any button is down (a drag) and while ``popup`` is set.
- **Tab** alone (no Shift, Control, Alt or Super) shows or hides every panel: if
  any is visible it hides them all, otherwise it shows them all. The App still
  gets the key.

Later items hook in here rather than in the window: an open popup (item 10) is
hit-tested before every panel in ``press``/``move``/``scroll`` and drawn after
every panel in ``draw``; a focused text field (item 14) makes ``key`` return
True, which keeps the key from the App and from Esc-quits.

Segment budget: a panel adds at most ``theme.SEGMENT_BUDGET`` segments to the
frame with every popup closed; an open popup, which is transient, may add up to
``theme.POPUP_SEGMENTS`` more.
"""

import glfw

from kiln import _state
from kiln.events import Key
from kiln.gui import theme
from kiln.gui.widgets import Fonts, rounded

_CURSORS = {"hand": glfw.HAND_CURSOR, "resize": glfw.HRESIZE_CURSOR}

# A modifier held with Tab makes it an ordinary key: no panel toggling.
_TAB_MODIFIERS = Key.SHIFT | Key.CONTROL | Key.ALT | Key.SUPER


class GuiLayer:
    """The Gui panels of one window, fed input before the App and drawn after it.

    Kiln-specific, no oF equivalent. Made by the window; see the module docstring
    for its hooks and rules.

    Args:
        window: The GlfwWindow it belongs to.

    Attributes:
        panels: The registered panels, bottom first (the last is on top).
        fonts: The panels' fonts, loaded when the first panel registers.
    """

    def __init__(self, window) -> None:
        self.window = window
        self.panels = []
        self.fonts: Fonts | None = None
        self._captured = None  # the panel holding the pointer, until every button is up
        self._button = None  # the button of the captured panel's gesture, until its release
        self._orphan = False  # buttons held after the captured panel went: swallowed until up
        self.popup = None  # the open popup (item 10): hides tooltips, takes input first
        self._cursor: str | None = None  # the cursor kind this layer last set (None: not ours)
        self._cursors: dict[str, object] = {}  # GLFW standard cursors, made when first used
        self._tip_widget = None  # the widget under the pointer, and since when (frame clock)
        self._tip_since = 0.0
        self.tip_shown: str | None = None  # the tooltip drawn last frame
        self.tip_rect: tuple[float, float, float, float] | None = None  # ... and where

    # --- panels -----------------------------------------------------------------------------

    def add(self, gui) -> None:
        """Registers ``gui`` on top of the others, loading the fonts with the first one."""
        if self.fonts is None:
            self.fonts = Fonts()
        self.panels.append(gui)

    def remove(self, gui) -> None:
        """Unregisters ``gui``; the last one to go releases the presentation image."""
        if gui not in self.panels:
            return
        self.release_panel(gui)
        self.panels.remove(gui)
        if not self.panels:
            self.window.renderer.release_overlay()
        self._update_cursor(self.window.mouse_x, self.window.mouse_y)

    def release_panel(self, gui) -> None:
        """Ends ``gui``'s gesture, because it was hidden or removed, and drops its capture.

        The buttons still held stay swallowed until every one is up.
        """
        if self._captured is gui:
            gui._cancel()
            self._captured = self._button = None
            self._orphan = bool(self.window.buttons_down)
        else:
            gui._cancel()
        self._update_cursor(self.window.mouse_x, self.window.mouse_y)

    def cancel(self) -> None:
        """Ends any gesture and forgets the capture (a new run of the window)."""
        if self._captured is not None:
            self._captured._cancel()
        self._captured = self._button = None
        self._orphan = False
        self._set_cursor(None)

    def close(self) -> None:
        """Destroys the cursors (the window is closing)."""
        self._cursor = None
        for cursor in self._cursors.values():
            glfw.destroy_cursor(cursor)
        self._cursors.clear()

    # --- cursor -----------------------------------------------------------------------------

    def _set_cursor(self, kind: str | None) -> None:
        """Shows the ``kind`` cursor ("hand", "resize" or None for the arrow) if it changed."""
        if kind == self._cursor:
            return
        self._cursor = kind
        handle = self.window._handle
        if handle is None:
            return
        if kind is None:
            glfw.set_cursor(handle, None)
            return
        cursor = self._cursors.get(kind)
        if cursor is None:
            cursor = self._cursors[kind] = glfw.create_standard_cursor(_CURSORS[kind])
        glfw.set_cursor(handle, cursor)

    def _update_cursor(self, x: float, y: float) -> None:
        """Picks the cursor for the pointer at (x, y) from the panels under it."""
        gui = self._captured
        if gui is not None:
            kind = None if gui._active is None else gui._active.cursor
        elif self._orphan or self.window.buttons_down:
            kind = None  # the App's drag, or a swallowed one
        else:
            gui = self._panel_at(x, y)
            kind = None if gui is None else gui._cursor_at(x, y)
        self._set_cursor(kind)

    def _panel_at(self, x: float, y: float):
        """The topmost visible panel under (x, y), or None."""
        for gui in reversed(self.panels):
            if gui._contains(x, y):
                return gui
        return None

    # --- input hooks: True means consumed ----------------------------------------------------

    def press(self, x: float, y: float, button: int, modifiers: int) -> bool:
        """A button went down at (x, y), already in ``window.buttons_down``."""
        if self._captured is not None or self._orphan:
            return True  # another button while a panel holds the pointer: ignored
        if len(self.window.buttons_down) != 1 or not self.panels:
            return False  # only a first press can land on a panel
        gui = self._panel_at(x, y)
        if gui is None:
            return False
        gui._press(x, y, button, modifiers)
        self._captured, self._button = gui, button
        if gui is not self.panels[-1]:  # raise on click
            self.panels.remove(gui)
            self.panels.append(gui)
        self._update_cursor(x, y)
        return True

    def move(self, x: float, y: float, modifiers: int) -> bool:
        """The pointer moved to (x, y)."""
        self._update_cursor(x, y)
        if self._orphan:
            return True
        gui = self._captured
        if gui is None:
            return False
        if self._button is not None:
            gui._drag(x, y, modifiers)
        return True

    def release(self, x: float, y: float, button: int) -> bool:
        """A button went up at (x, y), already out of ``window.buttons_down``."""
        gui = self._captured
        if gui is None and not self._orphan:
            return False
        if gui is not None and button == self._button:
            gui._release(x, y)
            self._button = None
        if not self.window.buttons_down:
            self._captured = None
            self._orphan = False
        self._update_cursor(x, y)
        return True

    def scroll(self, x: float, y: float, scroll_x: float, scroll_y: float) -> bool:
        """A scroll with the pointer at (x, y)."""
        if self._captured is not None or self._orphan:
            return True
        return bool(self.panels) and self._panel_at(x, y) is not None

    def key(self, code: int, pressed: bool, modifiers: int) -> bool:
        """A key went down or up. Tab alone toggles the panels; no key is consumed yet."""
        panels = self.panels
        if pressed and code == Key.TAB and panels and not modifiers & _TAB_MODIFIERS:
            show = not any(gui.visible for gui in panels)
            for gui in panels:
                gui.visible = show
            self._update_cursor(self.window.mouse_x, self.window.mouse_y)
        return False

    # --- drawing -------------------------------------------------------------------------------

    def draw(self) -> None:
        """Draws the visible panels over the frame (the renderer's overlay, after ``end_frame``)."""
        panels = self.panels
        if not any(gui.visible for gui in panels):
            self._tip_widget = self.tip_shown = self.tip_rect = None
            return
        window = self.window
        if self._captured is not None:
            hot = self._captured
        elif self._orphan or window.buttons_down:
            hot = None  # the App's drag: no hover anywhere
        else:
            hot = self._panel_at(window.mouse_x, window.mouse_y)
        renderer = window.renderer
        renderer.begin_overlay()
        try:
            for gui in panels:
                gui._draw(self.fonts, gui is hot)
            self._draw_tip(hot)
        finally:
            renderer.end_overlay()

    def _draw_tip(self, hot) -> None:
        """Shows the tip of the control under the pointer once it has rested on it."""
        window = self.window
        widget = None
        if hot is not None and self._captured is None and self.popup is None:
            widget = hot._row_at(window.mouse_x, window.mouse_y)
            if widget is not None and not widget.tip:
                widget = None
        if widget is not self._tip_widget:
            self._tip_widget, self._tip_since = widget, _state.frame_start
        self.tip_shown = self.tip_rect = None
        if widget is None or _state.frame_start - self._tip_since < theme.TIP_DELAY:
            return
        text = widget.tip
        self.tip_shown = text
        value_font = self.fonts.value
        width = value_font.string_width(text) + 2 * theme.TIP_PAD
        height = theme.TIP_HEIGHT
        screen_w, screen_h = window.renderer.size
        margin = theme.TIP_MARGIN
        x = max(margin, min(window.mouse_x + theme.TIP_OFFSET[0], screen_w - width - margin))
        y = window.mouse_y + theme.TIP_OFFSET[1]
        if y + height > screen_h - margin:  # no room below the pointer: flip above it
            y = window.mouse_y - theme.TIP_OFFSET[0] - height
        y = max(margin, y)
        self.tip_rect = (x, y, width, height)
        rounded(x, y + 2, width, height, theme.TIP_RADIUS, theme.TIP_SHADOW)
        rounded(x, y, width, height, theme.TIP_RADIUS, theme.TIP_FILL)
        self.fonts.draw(value_font, text, x + theme.TIP_PAD, y + height / 2, theme.TIP_INK)
