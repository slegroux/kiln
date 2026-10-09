"""GLFW window: OpenGL context, frame loop and window callbacks."""

import glfw
import zengl

from kiln import _state
from kiln.graphics.renderer import Renderer2D

# Open GlfwWindows. GLFW is initialised by the first and terminated after the
# last, so closing one window never tears GLFW down under another.
_glfw_users = 0

_NO_GL_HINT = (
    "Kiln needs an OpenGL 4.1 core context, which on macOS needs a logged-in "
    "GUI session (an ssh session or a locked screen without one cannot open a "
    "window, hidden or not)."
)


def _acquire_glfw() -> None:
    global _glfw_users
    if _glfw_users == 0 and not glfw.init():
        raise RuntimeError(f"glfw.init() failed. {_NO_GL_HINT}")
    _glfw_users += 1


def _release_glfw() -> None:
    global _glfw_users
    _glfw_users -= 1
    if _glfw_users == 0:
        glfw.terminate()


class GlfwWindow:
    """An OpenGL 4.1 core window driving an App. Equivalent to ofAppGLFWWindow.

    Logical coordinates are window points; the renderer draws at framebuffer
    pixels, so a Retina display gets twice the resolution with the same
    coordinates.

    Kiln renders one window at a time: zengl keeps one live context per
    process, so opening a window marks the zengl context of any window opened
    before it as lost, and that older window can no longer run a loop. GLFW
    itself is reference-counted, so closing a window never terminates GLFW
    under another one that is still open.

    Args:
        width: Window width in points.
        height: Window height in points.
        title: Window title.
        visible: Show the window. Hidden windows are used for tests.
        fullscreen: Open fullscreen on the primary monitor.
        vsync: Synchronise buffer swaps with the display refresh.
        pixel_ratio: Render at ``pixel_ratio`` pixels per point regardless of the
            display. None follows the framebuffer (Retina-aware).

    Raises:
        RuntimeError: GLFW or an OpenGL 4.1 core context is unavailable.

    Attributes:
        escape_quits: When True, ESC closes the window. Equivalent to ofSetEscapeQuitsApp.
        renderer: The window's Renderer2D.
        ctx: The window's zengl context.
    """

    def __init__(
        self,
        width: int,
        height: int,
        *,
        title: str = "kiln",
        visible: bool = True,
        fullscreen: bool = False,
        vsync: bool = True,
        pixel_ratio: float | None = None,
    ) -> None:
        self._handle = None
        _acquire_glfw()
        try:
            glfw.default_window_hints()
            glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
            glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)
            glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
            glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
            glfw.window_hint(glfw.VISIBLE, visible)
            if pixel_ratio is not None:
                # A fixed ratio makes the framebuffer independent of the display.
                glfw.window_hint(glfw.COCOA_RETINA_FRAMEBUFFER, False)
            monitor = None
            if fullscreen:
                monitor = glfw.get_primary_monitor()
                width, height = glfw.get_video_mode(monitor).size
            self._handle = glfw.create_window(width, height, title, monitor, None)
            if not self._handle:
                self._handle = None
                raise RuntimeError(f"glfw.create_window() failed. {_NO_GL_HINT}")
            glfw.make_context_current(self._handle)
            glfw.swap_interval(1 if vsync else 0)
            # zengl.init() loads GL for the current GL context and creates a
            # fresh zengl Context for this window; the previous window's zengl
            # Context, if any, is marked lost.
            zengl.init()
            self.ctx = zengl.context()
            self.escape_quits = True
            self._pixel_ratio = pixel_ratio
            self._resized = False
            self.renderer = Renderer2D(self.ctx, self.size, self._target_size())
        except BaseException:
            if self._handle is not None:
                glfw.destroy_window(self._handle)
                self._handle = None
            _release_glfw()
            raise
        glfw.set_key_callback(self._handle, self._on_key)
        glfw.set_window_size_callback(self._handle, self._on_resize)
        glfw.set_framebuffer_size_callback(self._handle, self._on_resize)
        _state.window = self
        _state.renderer = self.renderer

    @property
    def size(self) -> tuple[int, int]:
        """The window size in points."""
        return glfw.get_window_size(self._handle)

    @property
    def framebuffer_size(self) -> tuple[int, int]:
        """The window's framebuffer size in pixels."""
        return glfw.get_framebuffer_size(self._handle)

    def _target_size(self) -> tuple[int, int]:
        if self._pixel_ratio is None:
            return self.framebuffer_size
        w, h = self.size
        return round(w * self._pixel_ratio), round(h * self._pixel_ratio)

    def _on_key(self, handle, key: int, scancode: int, action: int, mods: int) -> None:
        if key == glfw.KEY_ESCAPE and action == glfw.PRESS and self.escape_quits:
            glfw.set_window_should_close(handle, True)

    def _on_resize(self, handle, width: int, height: int) -> None:
        self._resized = True

    def should_close(self) -> bool:
        """Returns True once the window has been asked to close."""
        return glfw.window_should_close(self._handle)

    def set_should_close(self) -> None:
        """Asks the frame loop to stop after the current frame."""
        glfw.set_window_should_close(self._handle, True)

    def loop(self, app, frames: int | None = None, on_frame=None) -> None:
        """Runs ``app``: setup, then update and draw each frame, then exit.

        ``app.exit()`` runs however the loop ends: the window closing, the
        frame count being reached, an exception or Ctrl-C. While the window is
        minimised (a zero-sized framebuffer) frames are skipped, not counted.

        Args:
            app: The App to drive.
            frames: Stop after this many frames. None runs until the window closes.
            on_frame: Called after each frame is drawn with that frame's pixels,
                an (h, w, 4) uint8 array, top row first. None skips the readback.

        Raises:
            RuntimeError: A newer window replaced this window's zengl context.
        """
        if self.ctx.lost:
            raise RuntimeError(
                "This window's zengl context was replaced by a window opened after it; "
                "Kiln renders one window at a time."
            )
        glfw.make_context_current(self._handle)
        _state.window = self
        _state.renderer = self.renderer
        _state.app = app
        renderer = self.renderer
        ctx = self.ctx
        try:
            _state.start_run()
            app.setup()
            count = 0
            while frames is None or count < frames:
                glfw.poll_events()
                if glfw.window_should_close(self._handle):
                    break
                framebuffer_size = self.framebuffer_size
                if min(framebuffer_size) <= 0:
                    glfw.wait_events_timeout(0.05)
                    continue
                if self._resized:
                    self._resized = False
                    renderer.resize(self.size, self._target_size())
                app.update()
                ctx.new_frame()
                renderer.begin_frame()
                app.draw()
                renderer.end_frame()
                if on_frame is not None:
                    on_frame(renderer.read_pixels())
                renderer.present(framebuffer_size)
                ctx.end_frame()
                glfw.swap_buffers(self._handle)
                _state.finish_frame()
                count += 1
        finally:
            app.exit()

    def close(self) -> None:
        """Releases GL resources and destroys the window.

        Every zengl object is released while its GL context still exists, so
        no zengl object outlives the context it was created in. A context
        already marked lost by a newer window is skipped: destroying the window
        destroys its GL context and everything in it.
        """
        if self._handle is None:
            return
        if not self.ctx.lost:
            self.ctx.release("all")
        glfw.destroy_window(self._handle)
        self._handle = None
        _release_glfw()
        if _state.window is self:
            _state.reset()
