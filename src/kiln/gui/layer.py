# pyright: reportOptionalMemberAccess=false, reportOptionalSubscript=false
# pyright: reportOptionalIterable=false, reportOptionalOperand=false
# Typing debt: the layer's fonts are None until the first panel draws;
# the code reads them only once they are set.
"""GuiLayer: a window's Gui panels, and the input and drawing rules they share.

The window owns one layer and offers it every
input event before anything else sees it, through five hooks that each return
True when the layer consumed the event:

- ``press(x, y, button, modifiers)``, ``move(x, y, modifiers)`` and
  ``release(x, y, button)``: mouse buttons and the pointer. A consumed move
  still updates ``mouse_x``/``mouse_y``; only the App's handler is skipped.
- ``scroll(x, y, scroll_x, scroll_y)``.
- ``key(event, pressed)``: before the window's Esc-quits check, so a
  focused control can keep Esc and Tab for itself.
- ``repeat(event)``: a held key repeated (never consumed: the App never sees
  repeats, with or without a Gui).
- ``leave()``: the pointer left the window (never consumed).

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
  is the panel's; over a row, the row's ``scroll`` hears of it first.
- **Cursor.** A pointing hand over a clickable control, a horizontal-resize
  arrow over a slider, a vertical-resize arrow over a knob and a crosshair over an
  XY pad (GLFW standard cursors), and the arrow elsewhere: whatever
  the control's ``cursor_at`` says. It is checked every frame (a panel can move
  under a still pointer) but set only when that choice changes, so a cursor the
  sketch sets itself stays until the pointer enters a control. While a panel
  holds the pointer the cursor is its pressed control's.
- **Tooltips.** After ``theme.TIP_DELAY`` (frame clock) with the pointer still on
  a control that has a ``tip``, the tip shows next to the pointer, on top of every
  panel. It hides while any button is down (a drag), while ``popup`` is set and
  once the pointer leaves the window, as hover does.
- **Popup.** ``open_popup`` shows one popup (a ``widgets.Popup``) above every
  panel. It is hit-tested before every panel for presses, moves and scrolls,
  drawn after them (before the tooltip), and closed by a press anywhere off it,
  a press that goes nowhere else; Esc closes it too. While it is open it takes
  every key but Tab (and their releases), so the sketch's ``key_pressed`` hears none.
- **Focus.** ``focus`` is the widget that gets key presses first (a text field
  being edited), or None. A key it takes never reaches Tab, Esc-quits or the App,
  and neither does that key's release; while it is held, its repeats go to the
  focus too (a held Backspace keeps deleting). A press anywhere but on it, or
  hiding its panel, ends the focus (its ``blur`` is called).
- **Esc and pickers.** With no popup or focus, Esc closes every open colour picker
  and goes no further; with none open it quits as ever.
- **Tab** alone (no Shift, Control, Alt or Super) shows or hides every panel: if
  any is visible it hides them all, otherwise it shows them all. The App still
  gets the key.

Segment budget: a panel adds at most ``theme.SEGMENT_BUDGET`` segments to the
frame with every popup closed; an open popup, which is transient, may add up to
``theme.POPUP_SEGMENTS`` more.
"""

from typing import Any

import glfw

from kiln import _state
from kiln.events import Key, KeyEvent, MouseButton
from kiln.gui import theme
from kiln.gui.widgets import ColorPicker, Fonts, Popup, rounded

_CURSORS = {
    "hand": glfw.HAND_CURSOR,
    "resize": glfw.HRESIZE_CURSOR,
    "vresize": glfw.VRESIZE_CURSOR,
    "crosshair": glfw.CROSSHAIR_CURSOR,
    "ibeam": glfw.IBEAM_CURSOR,
}

# A modifier held with Tab makes it an ordinary key: no panel toggling.
_TAB_MODIFIERS = Key.SHIFT | Key.CONTROL | Key.ALT | Key.SUPER


class GuiLayer:
    """The Gui panels of one window, fed input before the App and drawn after it.

    Made by the window; see the module docstring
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
        self._popup: Popup | None = None
        self._focus = None  # the widget that gets key presses first
        self._keys_taken: set[int] = set()  # keys the popup or the focus took: their releases too
        self._outside = False  # the pointer left the window: no hover, no tooltip
        self._moved = False  # a move came this run: the pointer's place is known
        self._cursor: str | None = None  # the cursor kind this layer last set (None: not ours)
        self._cursors: dict[str, Any] = {}  # GLFW standard cursors, made when first used
        self._tip_widget = None  # the widget under the pointer, and since when (frame clock)
        self._tip_since = 0.0
        self.tip_shown: str | None = None  # the tooltip drawn last frame
        self.tip_rect: tuple[float, float, float, float] | None = None  # ... and where
        self._tip_text, self._tip_width = "", 0.0  # the last tip measured

    @property
    def holds_pointer(self) -> bool:
        """True while a panel holds the pointer's gesture (or swallows its buttons until up)."""
        return self._captured is not None or self._orphan

    @property
    def keys_taken(self) -> set[int]:
        """The keys a focused field or an open popup took, held until their release."""
        return self._keys_taken

    @property
    def popup(self) -> Popup | None:
        """The open popup, or None. ``open_popup`` and ``close_popup`` change it."""
        return self._popup

    def open_popup(self, popup: Popup) -> None:
        """Shows ``popup`` above every panel, closing the one already open."""
        self.close_popup()
        self._popup = popup
        self._update_cursor(self.window.mouse_x, self.window.mouse_y)

    def close_popup(self) -> None:
        """Closes the open popup, if any, ending its gesture, then calls its ``close``."""
        popup = self._popup
        if popup is None:
            return
        self._popup = None
        if self._captured is popup:
            self._captured = self._button = None
            self._orphan = bool(self.window.buttons_down)
            popup.cancel()
        popup.close()
        self._update_cursor(self.window.mouse_x, self.window.mouse_y)

    @property
    def focus(self):
        """The widget that gets key presses before anything else, or None.

        Setting another (or None) calls the old one's ``blur``.
        """
        return self._focus

    @focus.setter
    def focus(self, widget) -> None:
        old = self._focus
        if widget is old:
            return
        self._focus = widget
        if old is not None:
            old.blur()

    # --- panels -----------------------------------------------------------------------------

    def add(self, gui) -> None:
        """Registers ``gui`` on top of the others, loading the fonts with the first one."""
        if self.fonts is None:
            self.fonts = Fonts()
        self.panels.append(gui)

    def remove(self, gui) -> None:
        """Unregisters ``gui``; the last one to go releases the presentation image."""
        if not any(panel is gui for panel in self.panels):
            return
        self.release_panel(gui)
        self.panels = [panel for panel in self.panels if panel is not gui]
        if not self.panels:
            self.window.renderer.release_overlay()
        self._update_cursor(self.window.mouse_x, self.window.mouse_y)

    def release_panel(self, gui) -> None:
        """Ends ``gui``'s gesture, because it was hidden or removed, and drops its capture.

        The buttons still held stay swallowed until every one is up. Its popup
        closes and its widget loses the focus.
        """
        popup = self._popup
        if popup is not None and getattr(popup.widget, "gui", None) is gui:
            self.close_popup()
        if self._focus is not None and self._focus.gui is gui:
            self.focus = None
        if self._captured is gui:
            gui._cancel()
            self._captured = self._button = None
            self._orphan = bool(self.window.buttons_down)
        else:
            gui._cancel()
        self._update_cursor(self.window.mouse_x, self.window.mouse_y)

    def cancel(self) -> None:
        """Ends any gesture, popup and focus, and forgets the capture (a new run of the window)."""
        self.close_popup()
        self.focus = None
        if self._captured is not None:
            # A Gui: close_popup (above) has already let go of a captured Popup.
            self._captured._cancel()  # pyright: ignore[reportAttributeAccessIssue]
        self._captured = self._button = None
        self._orphan = self._outside = self._moved = False
        self._keys_taken.clear()
        self._tip_widget = self.tip_shown = self.tip_rect = None
        self._set_cursor(None)

    def close(self) -> None:
        """Destroys the cursors (the window is closing)."""
        self._cursor = None
        for cursor in self._cursors.values():
            glfw.destroy_cursor(cursor)
        self._cursors.clear()

    # --- cursor -----------------------------------------------------------------------------

    def _set_cursor(self, kind: str | None) -> None:
        """Shows the ``kind`` cursor ("hand", "resize", "vresize", "crosshair", "ibeam"; None:
        the arrow) if it changed."""
        if kind == self._cursor:
            return
        self._cursor = kind
        handle = self.window._handle
        if handle is None:
            return
        if kind is None:
            # A NULL cursor is GLFW's arrow; the stub takes only a cursor pointer.
            glfw.set_cursor(handle, None)  # pyright: ignore[reportArgumentType]
            return
        cursor = self._cursors.get(kind)
        if cursor is None:
            cursor = self._cursors[kind] = glfw.create_standard_cursor(_CURSORS[kind])
        glfw.set_cursor(handle, cursor)

    def _update_cursor(self, x: float, y: float) -> None:
        """Picks the cursor for the pointer at (x, y) from the panels under it."""
        target = self._captured
        if isinstance(target, Popup):
            kind = target.cursor_at(x, y)
        elif target is not None:
            kind = None if target._active is None else target._active.cursor_at(x, y)
        elif self._orphan or self.window.buttons_down:
            kind = None  # the App's drag, or a swallowed one
        elif self._popup is not None and self._popup.contains(x, y):
            kind = self._popup.cursor_at(x, y)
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
        popup = self._popup
        if popup is not None:
            if not popup.contains(x, y):
                self.focus = None
                self.close_popup()
                self._orphan = True  # the press that closed it goes nowhere, nor its release
                return True
            self._captured, self._button = popup, button
            try:
                if button == MouseButton.LEFT:
                    popup.press(x, y, bool(modifiers & Key.SHIFT))
            finally:
                self._update_cursor(x, y)
            return True
        gui = self._panel_at(x, y)
        focus = self._focus
        if focus is not None and (gui is not focus.gui or gui._row_at(x, y) is not focus):
            self.focus = None
        if gui is None:
            return False
        self._captured, self._button = gui, button  # first: a press that raises is still captured
        if gui is not self.panels[-1]:  # raise on click
            self.panels = [panel for panel in self.panels if panel is not gui] + [gui]
        try:
            gui._press(x, y, button, modifiers)
        finally:
            self._update_cursor(x, y)
        return True

    def move(self, x: float, y: float, modifiers: int) -> bool:
        """The pointer moved to (x, y)."""
        self._outside, self._moved = False, True
        self._update_cursor(x, y)
        if self._orphan:
            return True
        target = self._captured
        if target is None:
            return False
        if self._button is not None:
            if isinstance(target, Popup):
                target.drag(x, y, bool(modifiers & Key.SHIFT))
            else:
                target._drag(x, y, modifiers)
        return True

    def release(self, x: float, y: float, button: int) -> bool:
        """A button went up at (x, y), already out of ``window.buttons_down``.

        The gesture ends before its control hears of the release, so a callback
        that raises leaves nothing captured.
        """
        target = self._captured
        if target is None and not self._orphan:
            return False
        ends = target is not None and button == self._button
        if ends:
            self._button = None
        if not self.window.buttons_down:
            self._captured = None
            self._orphan = False
        try:
            if ends:
                if isinstance(target, Popup):
                    target.release(x, y)
                else:
                    target._release(x, y)
        finally:
            self._update_cursor(x, y)
        return True

    def scroll(self, x: float, y: float, scroll_x: float, scroll_y: float) -> bool:
        """A scroll with the pointer at (x, y): the popup's or the row's under it, if any."""
        if self._captured is not None or self._orphan:
            return True
        popup = self._popup
        if popup is not None and popup.contains(x, y):
            popup.scroll(x, y, scroll_x, scroll_y)
            return True
        gui = self._panel_at(x, y)
        if gui is None:
            return False
        gui._scroll(x, y, scroll_x, scroll_y)
        return True

    def key(self, event: KeyEvent, pressed: bool) -> bool:
        """A key went down or up. The popup, then the focus, may take it; Tab alone toggles."""
        code = event.key
        if not pressed:
            if code in self._keys_taken:
                self._keys_taken.discard(code)
                if self._focus is not None:
                    self._focus.key_up(event)
                return True  # the release of a key the popup or the focus took
            return False
        if self._offer_key(event):
            self._keys_taken.add(code)
            return True
        panels = self.panels
        if code == Key.TAB and panels and not event.modifiers & _TAB_MODIFIERS:
            show = not any(gui.visible for gui in panels)
            for gui in panels:
                gui.visible = show
            self._update_cursor(self.window.mouse_x, self.window.mouse_y)
        return False

    def _offer_key(self, event: KeyEvent) -> bool:
        """Offers a key press to the open popup, then to the focus, then Esc to open pickers.

        An open popup takes every key but Tab (Esc closes it). Esc with a colour picker open
        closes the pickers and goes no further, so it never quits, even with ``escape_quits``
        True; with nothing open it is the App's.
        """
        popup = self._popup
        if popup is not None:
            if popup.key(event):
                return True
            if event.key == Key.ESCAPE:
                self.close_popup()
                return True
            return event.key != Key.TAB
        focus = self._focus
        if focus is None:
            if event.key != Key.ESCAPE:
                return False
            pickers = [
                row
                for gui in self.panels
                if gui.visible
                for row in gui._rows
                if isinstance(row, ColorPicker) and row.open and not row.hidden
            ]
            for picker in pickers:
                picker.open = False
                picker.part = None
            return bool(pickers)
        if focus.hidden or not focus.gui.visible:
            self.focus = None
            return False
        return focus.key(event)

    def repeat(self, event: KeyEvent) -> None:
        """A held key repeated: the focus hears it if it took the key's press, nobody else does."""
        focus = self._focus
        if event.key in self._keys_taken and focus is not None:
            if not focus.hidden and focus.gui.visible:
                focus.key(event)

    def leave(self) -> None:
        """The pointer left the window: hover and the tooltip go until it moves again."""
        self._outside = True

    # --- drawing -------------------------------------------------------------------------------

    def draw(self) -> None:
        """Draws the visible panels over the frame (the renderer's overlay, after ``end_frame``)."""
        panels = self.panels
        popup = self._popup
        fonts = self.fonts  # loaded with the first panel, so None only while there is none
        if fonts is None or (popup is None and not any(gui.visible for gui in panels)):
            self._tip_widget = self.tip_shown = self.tip_rect = None
            return
        window = self.window
        mx, my = window.mouse_x, window.mouse_y
        if self._moved and not self._outside:
            self._update_cursor(mx, my)  # the panel may have moved under a still pointer
        target = self._captured
        if target is not None:
            hot = None if isinstance(target, Popup) else target
        elif self._orphan or window.buttons_down or self._outside:
            hot = None  # the App's drag, or no pointer: no hover anywhere
        elif popup is not None and popup.contains(mx, my):
            hot = None  # the popup covers the panels
        else:
            hot = self._panel_at(mx, my)
        renderer = window.renderer
        renderer.begin_overlay()
        try:
            for gui in panels:
                gui._draw(fonts, gui is hot)
            if popup is not None:
                popup.draw_shapes(fonts)
                popup.draw_text(fonts)
            self._draw_tip(hot)
        finally:
            renderer.end_overlay()

    def _draw_tip(self, hot) -> None:
        """Shows the tip of the control under the pointer once it has rested on it."""
        window = self.window
        widget = None
        if hot is not None and self._captured is None and self._popup is None:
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
        if text != self._tip_text:
            self._tip_text, self._tip_width = text, value_font.text_width(text)
        width = self._tip_width + 2 * theme.TIP_PAD
        height = theme.TIP_HEIGHT
        screen_w, screen_h = window.renderer.size
        margin = theme.TIP_MARGIN
        x = max(margin, min(window.mouse_x + theme.TIP_OFFSET[0], screen_w - width - margin))
        y = window.mouse_y + theme.TIP_OFFSET[1]
        if y + height > screen_h - margin:  # no room below the pointer: flip above it
            y = window.mouse_y - theme.TIP_OFFSET[1] - height
        y = max(margin, y)
        self.tip_rect = (x, y, width, height)
        rounded(x, y + 2, width, height, theme.TIP_RADIUS, theme.TIP_SHADOW)
        rounded(x, y, width, height, theme.TIP_RADIUS, theme.TIP_FILL)
        self.fonts.draw(value_font, text, x + theme.TIP_PAD, y + height / 2, theme.TIP_INK)
