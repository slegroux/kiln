"""The App base class and the run() entry point."""

from kiln.window import GlfwWindow


class App:
    """Base class for a Kiln sketch. Equivalent to ofBaseApp.

    Subclass it and override the lifecycle methods (``setup``, ``update``,
    ``draw``, ``exit``) and any event callbacks you need, then pass an instance
    to ``kiln.run``. Every method is a no-op by default.

    Attributes:
        mouse_x: Current mouse x in window coordinates. Equivalent to ofBaseApp::mouseX.
        mouse_y: Current mouse y in window coordinates. Equivalent to ofBaseApp::mouseY.
    """

    mouse_x: float = 0.0
    mouse_y: float = 0.0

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

    def drag_event(self, info: object) -> None:
        """Called when files are dropped on the window. Equivalent to ofBaseApp::dragEvent.

        Args:
            info: The dropped files and drop position.
        """


def run(
    app: App,
    width: int = 1024,
    height: int = 768,
    *,
    title: str = "kiln",
    fullscreen: bool = False,
    vsync: bool = True,
) -> None:
    """Opens a window and runs ``app`` until the window closes.

    Equivalent to ofSetupOpenGL followed by ofRunApp. Pressing ESC closes the
    window, as in openFrameworks. ``app.exit()`` runs when the loop ends,
    including on an exception or Ctrl-C, and the window is always closed.

    Args:
        app: The sketch to run.
        width: Window width in points (logical pixels).
        height: Window height in points (logical pixels).
        title: Window title.
        fullscreen: Open fullscreen on the primary monitor.
        vsync: Synchronise buffer swaps with the display refresh.

    Raises:
        RuntimeError: No OpenGL 4.1 core context is available (no GUI session).
    """
    window = GlfwWindow(width, height, title=title, fullscreen=fullscreen, vsync=vsync)
    try:
        window.loop(app)
    finally:
        window.close()
