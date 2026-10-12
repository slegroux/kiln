"""The App base class and the run() entry point."""

import sys
from typing import TYPE_CHECKING

from kiln import utils
from kiln._window import GlfwWindow
from kiln.color import ColorLike
from kiln.events import DropInfo, KeyEvent, MouseEvent

# App attributes that moved onto the live objects in 0.2.0
_MOVED = {"mouse_x": "kiln.mouse.x", "mouse_y": "kiln.mouse.y"}


class App:
    """Base class for a Kiln sketch. Equivalent to ofBaseApp.

    Subclass it and override the lifecycle methods (``setup``, ``update``,
    ``draw``, ``exit``) and any event callbacks you need, then pass an instance
    to ``kiln.run``. Every method is a no-op by default. The mouse position is
    ``kiln.mouse.x`` and ``kiln.mouse.y`` (oF's ofBaseApp::mouseX and mouseY).
    """

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        # A renamed hook would silently never be called: fail at class creation instead.
        if "drag_event" in vars(cls):  # rename_api: keep
            raise TypeError("drag_event was renamed to files_dropped in 0.2.0")  # rename_api: keep

    if not TYPE_CHECKING:  # hidden from type checkers, so they still flag a misspelt attribute

        def __getattr__(self, name: str):
            # Only called when the normal lookup fails: a sketch's own ``self.mouse_x`` still works.
            moved = _MOVED.get(name)
            if moved:
                raise AttributeError(f"App.{name} was removed in 0.2.0: read {moved}")
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def setup(self) -> None:
        """Called once, after the window opens. Equivalent to ofBaseApp::setup."""

    def update(self) -> None:
        """Called every frame before draw. Equivalent to ofBaseApp::update."""

    def draw(self) -> None:
        """Called every frame to draw. Equivalent to ofBaseApp::draw."""

    def exit(self) -> None:
        """Called once when the app stops, however it stops. Equivalent to ofBaseApp::exit.

        It also runs when setup, update or draw raises, and on Ctrl-C.
        """

    def key_pressed(self, key: int) -> None:
        """Called when a key is pressed. Equivalent to ofBaseApp::keyPressed.

        Args:
            key: The key code.
        """

    def key_pressed_event(self, event: KeyEvent) -> None:
        """Called with the full record of a key press.

        Equivalent to ofBaseApp::keyPressed(ofKeyEventArgs&).

        Override it to see modifiers and scancodes. The default calls ``key_pressed(event.key)``.

        Args:
            event: The key event.
        """
        self.key_pressed(event.key)

    def key_released_event(self, event: KeyEvent) -> None:
        """Called with the full record of a key release.

        Equivalent to ofBaseApp::keyReleased(ofKeyEventArgs&).

        The default calls ``key_released(event.key)``.

        Args:
            event: The key event.
        """
        self.key_released(event.key)

    def key_released(self, key: int) -> None:
        """Called when a key is released. Equivalent to ofBaseApp::keyReleased.

        Args:
            key: The key code.
        """

    def mouse_moved(self, x: float, y: float) -> None:
        """Called when the mouse moves with no button held. Equivalent to ofBaseApp::mouseMoved.

        Args:
            x: Mouse x in window points.
            y: Mouse y in window points.
        """

    def mouse_dragged(self, x: float, y: float, button: int) -> None:
        """Called when the mouse moves with a button held. Equivalent to ofBaseApp::mouseDragged.

        Args:
            x: Mouse x in window points.
            y: Mouse y in window points.
            button: The button held.
        """

    def mouse_pressed(self, x: float, y: float, button: int) -> None:
        """Called when a mouse button is pressed. Equivalent to ofBaseApp::mousePressed.

        Args:
            x: Mouse x in window points.
            y: Mouse y in window points.
            button: The button pressed.
        """

    def mouse_released(self, x: float, y: float, button: int) -> None:
        """Called when a mouse button is released. Equivalent to ofBaseApp::mouseReleased.

        Args:
            x: Mouse x in window points.
            y: Mouse y in window points.
            button: The button released.
        """

    def mouse_scrolled(self, x: float, y: float, scroll_x: float, scroll_y: float) -> None:
        """Called on scroll-wheel or trackpad scroll. Equivalent to ofBaseApp::mouseScrolled.

        Args:
            x: Mouse x in window points.
            y: Mouse y in window points.
            scroll_x: Horizontal scroll amount.
            scroll_y: Vertical scroll amount.
        """

    def mouse_moved_event(self, event: MouseEvent) -> None:
        """Called with the full record of a mouse move.

        Equivalent to ofBaseApp::mouseMoved(ofMouseEventArgs&).

        The default calls ``mouse_moved(event.x, event.y)``.

        Args:
            event: The mouse event.
        """
        self.mouse_moved(event.x, event.y)

    def mouse_dragged_event(self, event: MouseEvent) -> None:
        """Called with the full record of a drag.

        Equivalent to ofBaseApp::mouseDragged(ofMouseEventArgs&).

        The default calls ``mouse_dragged(event.x, event.y, event.button)``.

        Args:
            event: The mouse event.
        """
        self.mouse_dragged(event.x, event.y, event.button)

    def mouse_pressed_event(self, event: MouseEvent) -> None:
        """Called with the full record of a press.

        Equivalent to ofBaseApp::mousePressed(ofMouseEventArgs&).

        The default calls ``mouse_pressed(event.x, event.y, event.button)``.

        Args:
            event: The mouse event.
        """
        self.mouse_pressed(event.x, event.y, event.button)

    def mouse_released_event(self, event: MouseEvent) -> None:
        """Called with the full record of a release.

        Equivalent to ofBaseApp::mouseReleased(ofMouseEventArgs&).

        The default calls ``mouse_released(event.x, event.y, event.button)``.

        Args:
            event: The mouse event.
        """
        self.mouse_released(event.x, event.y, event.button)

    def mouse_scrolled_event(self, event: MouseEvent) -> None:
        """Called with the full record of a scroll.

        Equivalent to ofBaseApp::mouseScrolled(ofMouseEventArgs&).

        The default calls ``mouse_scrolled(event.x, event.y, event.scroll_x, event.scroll_y)``.

        Args:
            event: The mouse event.
        """
        self.mouse_scrolled(event.x, event.y, event.scroll_x, event.scroll_y)

    def mouse_entered(self, x: float, y: float) -> None:
        """Called when the mouse enters the window. Equivalent to ofBaseApp::mouseEntered.

        Args:
            x: Mouse x in window points.
            y: Mouse y in window points.
        """

    def mouse_exited(self, x: float, y: float) -> None:
        """Called when the mouse leaves the window. Equivalent to ofBaseApp::mouseExited.

        Args:
            x: Mouse x in window points.
            y: Mouse y in window points.
        """

    def window_resized(self, w: int, h: int) -> None:
        """Called after the window is resized. Equivalent to ofBaseApp::windowResized.

        Args:
            w: New window width in points.
            h: New window height in points.
        """

    def files_dropped(self, info: DropInfo) -> None:
        """Called when files are dropped on the window. Equivalent to ofBaseApp::dragEvent.

        Args:
            info: The dropped file paths and drop position.
        """


def start_values(
    fps: float | None,
    background: ColorLike | None,
    auto_clear: bool,
    exit_on_escape: bool | None,
) -> None:
    """Sets the starting values ``run``'s keywords give, once the window is open.

    ``kiln.testing.render_frames`` shares it. Called after the window opens, so a run that
    fails to open one (no OpenGL) leaves the clock and window settings as they were.
    """
    if fps is not None:
        utils.clock.target_fps = fps
    if exit_on_escape is not None:
        utils.window.exit_on_escape = exit_on_escape
    if background is not None:
        utils.window.background = background
    utils.window.auto_clear = auto_clear


def run(
    app: App,
    width: int = 1024,
    height: int = 768,
    *,
    title: str = "kiln",
    fullscreen: bool = False,
    vsync: bool = True,
    fps: float | None = None,
    frames: int | None = None,
    background: ColorLike | None = None,
    auto_clear: bool = True,
    exit_on_escape: bool | None = None,
) -> None:
    """Opens a window and runs ``app`` until the window closes.

    Equivalent to ofSetupOpenGL followed by ofRunApp. Pressing ESC closes the
    window, as in openFrameworks. ``app.exit()`` runs when the loop ends,
    including on an exception or Ctrl-C, and the window is always closed.
    Ctrl-C then prints one line to stderr and ``run`` returns, with no
    traceback; any other exception propagates.

    Args:
        app: The sketch to run.
        width: Window width in points (logical pixels).
        height: Window height in points (logical pixels).
        title: Window title.
        fullscreen: Open fullscreen on the primary monitor.
        vsync: Synchronise buffer swaps with the display refresh.
        fps: The target frame rate, ``kiln.clock.target_fps``; 0 means no
            limit. ``None`` keeps the current target (none unless set before).
        frames: Stop after this many frames (Kiln-specific; handy for scripts,
            demos and smoke tests). ``None`` runs until the window closes.
        background: The colour of the automatic clear, ``kiln.window.background``
            (any colour ``fill`` takes); ``None`` keeps the default, gray 60.
        auto_clear: Whether each frame starts with a clear to the background,
            ``kiln.window.auto_clear``.
        exit_on_escape: Whether ESC closes the window, ``kiln.window.exit_on_escape``;
            ``None`` keeps the current setting (on unless set before).

    Each keyword (``frames`` aside) is the starting value of the ``kiln.window``
    or ``kiln.clock`` property of the same name, ``fps`` that of
    ``kiln.clock.target_fps``; ``setup`` and later code change them through
    those properties: ``kiln.window.title = "..."``.

    Raises:
        RuntimeError: No OpenGL 4.1 core context is available (no GUI session).
    """
    window = GlfwWindow(width, height, title=title, fullscreen=fullscreen, vsync=vsync)
    try:
        start_values(fps, background, auto_clear, exit_on_escape)
        window.loop(app, frames=frames)
    except KeyboardInterrupt:
        # app.exit() has run; a traceback would only point into the frame loop.
        print("kiln: interrupted (Ctrl-C), window closed.", file=sys.stderr)
    finally:
        window.close()
