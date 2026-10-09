"""GLFW window: OpenGL context, frame loop and window callbacks."""

import glfw
import zengl

from kiln import _state
from kiln.graphics.renderer import Renderer2D


class GlfwWindow:
    """An OpenGL 4.1 core window driving an App. Equivalent to ofAppGLFWWindow.

    Logical coordinates are window points; the renderer draws at framebuffer
    pixels, so a Retina display gets twice the resolution with the same
    coordinates.

    Args:
        width: Window width in points.
        height: Window height in points.
        title: Window title.
        visible: Show the window. Hidden windows are used for tests.
        fullscreen: Open fullscreen on the primary monitor.
        vsync: Synchronise buffer swaps with the display refresh.
        pixel_ratio: Render at ``pixel_ratio`` pixels per point regardless of the
            display. None follows the framebuffer (Retina-aware).

    Attributes:
        escape_quits: When True, ESC closes the window. Equivalent to ofSetEscapeQuitsApp.
        renderer: The window's Renderer2D.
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
        if not glfw.init():
            raise RuntimeError("glfw.init() failed")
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
            glfw.terminate()
            raise RuntimeError("glfw.create_window() failed: OpenGL 4.1 core is required")
        glfw.make_context_current(self._handle)
        glfw.swap_interval(1 if vsync else 0)
        zengl.init()
        self.ctx = zengl.context()
        self.escape_quits = True
        self._pixel_ratio = pixel_ratio
        self._resized = False
        self.renderer = Renderer2D(self.ctx, self.size, self._target_size())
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

    def loop(self, app, frames: int | None = None) -> None:
        """Runs ``app``: setup, then update and draw each frame, then exit.

        Args:
            app: The App to drive.
            frames: Stop after this many frames. None runs until the window closes.
        """
        _state.app = app
        renderer = self.renderer
        ctx = self.ctx
        app.setup()
        count = 0
        while frames is None or count < frames:
            glfw.poll_events()
            if glfw.window_should_close(self._handle):
                break
            if self._resized:
                self._resized = False
                renderer.resize(self.size, self._target_size())
            app.update()
            ctx.new_frame()
            renderer.begin_frame()
            app.draw()
            renderer.end_frame()
            renderer.present(self.framebuffer_size)
            ctx.end_frame()
            glfw.swap_buffers(self._handle)
            count += 1
        app.exit()

    def close(self) -> None:
        """Releases GL resources and destroys the window."""
        if self._handle is None:
            return
        self.ctx.release("all")
        glfw.destroy_window(self._handle)
        self._handle = None
        glfw.terminate()
        _state.reset()
