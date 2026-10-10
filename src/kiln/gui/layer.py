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
  Hiding the panel ends the gesture, and the capture lasts until the buttons are up.
- **Scroll.** A scroll over a visible panel, or while a panel holds the pointer,
  is the panel's.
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

from kiln.events import Key
from kiln.gui.widgets import Fonts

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
        if self._captured is gui:
            gui._cancel()
            self._button = None  # the buttons still held stay swallowed, by nobody
        self.panels.remove(gui)
        if not self.panels:
            self.window.renderer.release_overlay()

    def cancel(self) -> None:
        """Ends any gesture and forgets the capture (a new run of the window)."""
        if self._captured is not None:
            self._captured._cancel()
        self._captured = self._button = None

    def _panel_at(self, x: float, y: float):
        """The topmost visible panel under (x, y), or None."""
        for gui in reversed(self.panels):
            if gui._contains(x, y):
                return gui
        return None

    # --- input hooks: True means consumed ----------------------------------------------------

    def press(self, x: float, y: float, button: int, modifiers: int) -> bool:
        """A button went down at (x, y), already in ``window.buttons_down``."""
        if self._captured is not None:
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
        return True

    def move(self, x: float, y: float, modifiers: int) -> bool:
        """The pointer moved to (x, y)."""
        gui = self._captured
        if gui is None:
            return False
        if self._button is not None:
            gui._drag(x, y, modifiers)
        return True

    def release(self, x: float, y: float, button: int) -> bool:
        """A button went up at (x, y), already out of ``window.buttons_down``."""
        gui = self._captured
        if gui is None:
            return False
        if button == self._button:
            gui._release(x, y)
            self._button = None
        if not self.window.buttons_down:
            self._captured = None
        return True

    def scroll(self, x: float, y: float, scroll_x: float, scroll_y: float) -> bool:
        """A scroll with the pointer at (x, y)."""
        if self._captured is not None:
            return True
        return bool(self.panels) and self._panel_at(x, y) is not None

    def key(self, code: int, pressed: bool, modifiers: int) -> bool:
        """A key went down or up. Tab alone toggles the panels; no key is consumed yet."""
        panels = self.panels
        if pressed and code == Key.TAB and panels and not modifiers & _TAB_MODIFIERS:
            show = not any(gui.visible for gui in panels)
            for gui in panels:
                gui.visible = show
        return False

    # --- drawing -------------------------------------------------------------------------------

    def draw(self) -> None:
        """Draws the visible panels over the frame (the renderer's overlay, after ``end_frame``)."""
        panels = self.panels
        if not any(gui.visible for gui in panels):
            return
        window = self.window
        if self._captured is not None:
            hot = self._captured
        elif window.buttons_down:
            hot = None  # the App's drag: no hover anywhere
        else:
            hot = self._panel_at(window.mouse_x, window.mouse_y)
        renderer = window.renderer
        renderer.begin_overlay()
        try:
            for gui in panels:
                gui._draw(self.fonts, gui is hot)
        finally:
            renderer.end_overlay()
