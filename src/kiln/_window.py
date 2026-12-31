"""GLFW window: OpenGL context, frame loop and window callbacks."""

import atexit
import ctypes
import ctypes.util
import functools
import operator
import os
import sys
import threading
import time
from typing import Any

import glfw
import zengl

from kiln import _state
from kiln._reload import Edits
from kiln._unattended import Awake, Errors
from kiln.events import (
    _GLFW_MODS,
    MODIFIER_KEYS,
    DropInfo,
    Key,
    KeyEvent,
    MouseButton,
    MouseEvent,
    glfw_to_key,
    glfw_to_modifiers,
)
from kiln.graphics.renderer import Renderer2D
from kiln.gui.layer import GuiLayer

# GLFW is initialised once per process, by the first GlfwWindow, and terminated
# at interpreter exit. Re-initialising it after glfw.terminate() can hang on
# macOS: glfwInit runs [NSApp run] until the app-launched event arrives, and on
# a re-init that event sometimes never comes (seen as a test run blocked in
# _glfwInitCocoa at 0% CPU after ~100 windows).
_glfw_ready = False

# How long the loop sleeps between event checks while the window is minimised.
_MINIMISED_WAIT = 0.05
# Seconds a frame that failed to draw takes, with keep_running: 60 tries a second.
_FAILED_WAIT = 1 / 60

_NO_GL_HINT = (
    "Kiln needs an OpenGL 4.1 core context, which on macOS needs a logged-in "
    "GUI session (an ssh session or a locked screen without one cannot open a "
    "window, hidden or not)."
)

# `import kiln` works anywhere (the GL-free tests run on Linux); opening a window
# is where a platform without Kiln's OpenGL 4.1 setup fails, before glfw is touched.
_PLATFORM_MESSAGE = (
    "Kiln runs on macOS (Apple Silicon) only for now; this is {platform}. "
    "It needs an OpenGL 4.1 core context to open a window."
)


def _platform() -> str:
    """sys.platform, read at call time. A direct `sys.platform != "darwin"` check lets a
    type checker running on Linux mark the rest of the caller unreachable."""
    return sys.platform


def _require_main_thread() -> None:
    """Raises RuntimeError off the main thread: GLFW aborts the whole process there."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError(
            "a Kiln window opens only on the main thread (GLFW aborts the process "
            "anywhere else). In a notebook or a server, draw with kiln.show(...) or "
            "kiln.launch(...), which run the sketch in a worker process."
        )


def _acquire_glfw(background: bool = False) -> None:
    """Initialises GLFW once per process.

    With ``background`` (the first window is hidden, as in tests, docs renders
    and ``render_frames``), the process stays a background app on macOS: no
    menu bar, no Dock icon, and it never takes keyboard focus from the
    terminal or editor. A later visible window turns it back into a regular
    app (see ``_set_activation_policy``).
    """
    global _glfw_ready
    if _glfw_ready:
        return
    if background:
        glfw.init_hint(glfw.COCOA_MENUBAR, False)
    if not glfw.init():
        raise RuntimeError(f"glfw.init() failed. {_NO_GL_HINT}")
    _glfw_ready = True
    atexit.register(glfw.terminate)
    if background:
        _set_activation_policy(_POLICY_ACCESSORY)


# NSApplicationActivationPolicy values.
_POLICY_REGULAR = 0
_POLICY_ACCESSORY = 1
_activation_policy = None


def _set_activation_policy(policy: int) -> None:
    """Sets the macOS app activation policy through the Objective-C runtime.

    Accessory apps have no Dock icon or menu bar and are never activated, so
    hidden windows can't steal focus. No-op off macOS or if the runtime is
    unavailable.
    """
    global _activation_policy
    if sys.platform != "darwin" or policy == _activation_policy:
        return
    try:
        # find_library("objc") is never None on macOS; LoadLibrary(None) would open the
        # process itself, which links objc anyway. The stub takes only a str.
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))  # pyright: ignore[reportArgumentType]
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        send = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
        if send is None:
            return
        get = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(send)
        set_policy = ctypes.CFUNCTYPE(
            ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long
        )(send)
        app = get(objc.objc_getClass(b"NSApplication"), objc.sel_registerName(b"sharedApplication"))
        if app and set_policy(app, objc.sel_registerName(b"setActivationPolicy:"), policy):
            _activation_policy = policy
    except (OSError, AttributeError, TypeError):
        pass


# GLFW numbers right as 1 and middle as 2; MouseButton numbers them the other way round.
_GLFW_BUTTONS: dict[int, MouseButton] = {
    glfw.MOUSE_BUTTON_LEFT: MouseButton.LEFT,
    glfw.MOUSE_BUTTON_MIDDLE: MouseButton.MIDDLE,
    glfw.MOUSE_BUTTON_RIGHT: MouseButton.RIGHT,
}


_GLFW_BUTTON_OF: dict[int, int] = {of: glfw_button for glfw_button, of in _GLFW_BUTTONS.items()}


class GlfwWindow:
    """An OpenGL 4.1 core window driving an App.

    Logical coordinates are window points; the renderer draws at framebuffer
    pixels, so a Retina display gets twice the resolution with the same
    coordinates.

    Kiln renders one window at a time: zengl keeps one live context per
    process, so opening a window marks the zengl context of any window opened
    before it as lost, and that older window can no longer run a loop. GLFW
    is initialised once per process and terminated at exit, so closing a
    window never terminates GLFW under another one that is still open.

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
        RuntimeError: Not running on macOS, or GLFW or an OpenGL 4.1 core context is
            unavailable.

    Attributes:
        renderer: The window's Renderer2D.
        ctx: The window's zengl context.
        gui_layer: The window's kiln.Gui panels (``kiln.gui.layer.GuiLayer``). It
            sees every mouse, scroll and key event first; one it consumes stops there.
    """

    # The GLFW window pointer while the window is open, None before and after. Every glfw
    # call that takes it runs on an open window; glfw's stubs take a non-None pointer.
    _handle: Any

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
        _require_main_thread()
        if (platform := _platform()) != "darwin":
            raise RuntimeError(_PLATFORM_MESSAGE.format(platform=platform))
        # Background windows never take focus: hidden ones always, and visible
        # ones too when KILN_BACKGROUND=1 (set by the test suite; handy for
        # scripted runs of examples and benchmarks).
        background = not visible or os.environ.get("KILN_BACKGROUND") == "1"
        _acquire_glfw(background=background)
        if not background and _activation_policy == _POLICY_ACCESSORY:
            _set_activation_policy(_POLICY_REGULAR)
        try:
            glfw.default_window_hints()
            glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
            glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)
            glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
            glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
            glfw.window_hint(glfw.VISIBLE, visible)
            if not visible:
                # A title bar makes the OS clamp the height to the display; a hidden window
                # (tests, docs renders) must keep the size it was asked for on any display.
                glfw.window_hint(glfw.DECORATED, False)
            if background:
                glfw.window_hint(glfw.FOCUSED, False)
                glfw.window_hint(glfw.FOCUS_ON_SHOW, False)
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
            self.vsync = vsync
            self.title = title  # GLFW reads a title back only from 3.4
            # zengl.init() loads GL for the current GL context and creates a
            # fresh zengl Context for this window; the previous window's zengl
            # Context, if any, is marked lost.
            zengl.init()
            self.ctx = zengl.context()
            self._pixel_ratio = pixel_ratio
            # Set by the size callbacks; the loop applies the latest size once,
            # at the start of the next frame, however many events came in.
            self._resized = False
            self.app = None
            self.mouse_x, self.mouse_y = glfw.get_cursor_pos(self._handle)
            self.previous_mouse_x, self.previous_mouse_y = self.mouse_x, self.mouse_y
            # Held mouse buttons in press order; held keys as Kiln key codes.
            self.buttons_down: list[int] = []
            self.keys_down: set[int] = set()
            # The modifiers held, as Key bits, from the latest key or button event.
            self.modifiers = 0
            self._key_for_glfw: dict[int, int] = {}
            self.gui_layer = GuiLayer(self)
            self.renderer = Renderer2D(self.ctx, self.size, self._target_size())
        except BaseException:
            if self._handle is not None:
                glfw.destroy_window(self._handle)
                self._handle = None
            raise
        glfw.set_input_mode(self._handle, glfw.LOCK_KEY_MODS, True)
        glfw.set_key_callback(self._handle, self._on_key)
        glfw.set_cursor_pos_callback(self._handle, self._on_cursor_pos)
        glfw.set_mouse_button_callback(self._handle, self._on_mouse_button)
        glfw.set_scroll_callback(self._handle, self._on_scroll)
        glfw.set_cursor_enter_callback(self._handle, self._on_cursor_enter)
        glfw.set_window_focus_callback(self._handle, self._on_focus)
        # glfw's stub types the callback as (window, int, str); pyGLFW calls it with
        # (window, paths), the list of dropped paths.
        glfw.set_drop_callback(self._handle, self._on_drop)  # pyright: ignore[reportArgumentType]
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
        if action == glfw.REPEAT:
            # Only a focused Gui field hears repeats (a held Backspace); the sketch never does.
            code = self._key_for_glfw.get(key)
            if code is not None:
                self.gui_layer.repeat(KeyEvent(code, key, scancode, glfw_to_modifiers(mods)))
            return
        pressed = action == glfw.PRESS
        if pressed:
            code = glfw_to_key(key, scancode, mods)
            if code is None:
                return
            self._key_for_glfw[key] = code
        else:
            # Release the code the press produced, whatever shift is doing now.
            code = self._key_for_glfw.pop(key, None)
            if code is None:
                return
        modifiers = glfw_to_modifiers(mods)
        self.dispatch_key(code, pressed, KeyEvent(code, key, scancode, modifiers))

    def dispatch_key(self, code: int, pressed: bool, event: KeyEvent) -> None:
        """Updates held keys and modifiers, then offers the key to the Gui layer, then the sketch.

        A side-specific modifier key (``Key.LEFT_SHIFT``...) also holds its
        generic code (``Key.SHIFT``...) while either side is down,
        so ``Key.SHIFT in kiln.keys`` works. The sketch gets one
        callback, with the side-specific code, not a second one with the
        generic code. Real and simulated keys both come here. In order:
        the held keys update; the Gui layer sees the key (Tab alone shows or
        hides the panels), and a key it consumes stops there; Esc closes the
        window when ``kiln.window.exit_on_escape``; then the sketch gets the key.
        """
        keys = self.keys_down
        generic = MODIFIER_KEYS.get(code)
        if pressed:
            keys.add(code)
            if generic is not None:
                keys.add(generic)
        else:
            keys.discard(code)
            if generic is not None and not any(
                MODIFIER_KEYS[k] == generic for k in keys if k in MODIFIER_KEYS
            ):
                keys.discard(generic)
        self.modifiers = event.modifiers
        if self.gui_layer.key(event, pressed):
            return
        if pressed and code == Key.ESCAPE and _state.escape_quits:
            glfw.set_window_should_close(self._handle, True)
        if self.app is not None:
            if pressed:
                self.app.key_pressed_event(event)
            else:
                self.app.key_released_event(event)

    def _on_cursor_pos(self, handle, x: float, y: float) -> None:
        self.previous_mouse_x, self.previous_mouse_y = self.mouse_x, self.mouse_y
        self.mouse_x, self.mouse_y = x, y
        app = self.app
        if app is None:
            return
        if self.gui_layer.move(x, y, self.modifiers):
            return  # a drag that started on a Gui panel is the panel's
        if self.buttons_down:
            event = MouseEvent(x, y, self.buttons_down[-1], modifiers=self.modifiers)
            if _state.mouse_hooks:
                _state.run_mouse_hooks(event, x - self.previous_mouse_x, y - self.previous_mouse_y)
            app.mouse_dragged_event(event)
        else:
            app.mouse_moved_event(MouseEvent(x, y, modifiers=self.modifiers))

    def _on_mouse_button(self, handle, glfw_button: int, action: int, mods: int) -> None:
        button = _GLFW_BUTTONS.get(glfw_button)
        if button is None:
            return
        x, y = self.mouse_x, self.mouse_y
        self.modifiers = glfw_to_modifiers(mods)
        event = MouseEvent(x, y, button, modifiers=self.modifiers)
        if action == glfw.PRESS:
            self.buttons_down.append(button)
            if self.gui_layer.press(x, y, button, self.modifiers):
                return
            if self.app is not None:
                self.app.mouse_pressed_event(event)
        else:
            if button in self.buttons_down:
                self.buttons_down.remove(button)
            if self.gui_layer.release(x, y, button):
                return
            if self.app is not None:
                self.app.mouse_released_event(event)

    def _on_scroll(self, handle, dx: float, dy: float) -> None:
        if self.app is not None:
            if self.gui_layer.scroll(self.mouse_x, self.mouse_y, dx, dy):
                return
            event = MouseEvent(self.mouse_x, self.mouse_y, -1, dx, dy, self.modifiers)
            if _state.mouse_hooks:
                _state.run_mouse_hooks(event, 0.0, 0.0)
            self.app.mouse_scrolled_event(event)

    def _on_focus(self, handle, focused: int) -> None:
        # Losing the window ends every gesture, held note and focus: their releases may never come.
        if not focused:
            self.gui_layer.cancel()

    def _on_cursor_enter(self, handle, entered: int) -> None:
        if not entered:
            self.gui_layer.leave()
        if self.app is None:
            return
        if entered:
            self.app.mouse_entered(self.mouse_x, self.mouse_y)
        else:
            self.app.mouse_exited(self.mouse_x, self.mouse_y)

    def _on_drop(self, handle, paths: list[str]) -> None:
        if self.app is not None:
            self.app.files_dropped(DropInfo(list(paths), (self.mouse_x, self.mouse_y)))

    def _on_resize(self, handle, width: int, height: int) -> None:
        self._resized = True

    # Simulated input: the same path as the GLFW callbacks, minus the GLFW types.
    # kiln.testing.render_frames(events=...) drives these.

    def simulate_mouse_move(self, x: float, y: float) -> None:
        self._on_cursor_pos(self._handle, x, y)

    def _held_glfw_mods(self) -> int:
        # The GLFW bits of the modifiers held, from the simulated key state.
        held = 0
        for glfw_bit, kiln_bit in _GLFW_MODS:
            if kiln_bit in self.keys_down:
                held |= glfw_bit
        return held

    def simulate_mouse_press(self, button: int = MouseButton.LEFT) -> None:
        mods = self._held_glfw_mods()
        self._on_mouse_button(self._handle, _GLFW_BUTTON_OF[button], glfw.PRESS, mods)

    def simulate_mouse_release(self, button: int = MouseButton.LEFT) -> None:
        mods = self._held_glfw_mods()
        self._on_mouse_button(self._handle, _GLFW_BUTTON_OF[button], glfw.RELEASE, mods)

    def simulate_scroll(self, scroll_x: float, scroll_y: float) -> None:
        self._on_scroll(self._handle, scroll_x, scroll_y)

    def simulate_mouse_enter(self) -> None:
        self._on_cursor_enter(self._handle, 1)

    def simulate_mouse_exit(self) -> None:
        self._on_cursor_enter(self._handle, 0)

    def _simulated_key_event(self, key: int, pressed: bool) -> KeyEvent:
        # Modifiers as GLFW reports them: held after this event, so a modifier
        # key's own bit is set on its press and cleared on its release.
        held = {MODIFIER_KEYS[k] for k in self.keys_down if k in MODIFIER_KEYS and k != key}
        if pressed and key in MODIFIER_KEYS:
            held.add(MODIFIER_KEYS[key])
        return KeyEvent(key, modifiers=functools.reduce(operator.or_, held, 0))

    def simulate_key_press(self, key: int) -> None:
        key = int(key)
        self.dispatch_key(key, True, self._simulated_key_event(key, True))

    def simulate_key_release(self, key: int) -> None:
        key = int(key)
        self.dispatch_key(key, False, self._simulated_key_event(key, False))

    def simulate_drop(self, files: list[str]) -> None:
        self._on_drop(self._handle, files)

    def should_close(self) -> bool:
        """Returns True once the window has been asked to close."""
        return bool(glfw.window_should_close(self._handle))

    def set_should_close(self) -> None:
        """Asks the frame loop to stop after the current frame."""
        glfw.set_window_should_close(self._handle, True)

    def loop(
        self,
        app,
        frames: int | None = None,
        on_frame=None,
        events=None,
        with_gui: bool = False,
        mouse: tuple[float, float] | None = None,
        draw: bool = True,
        undrawn: int = 0,
        pause_minimised: bool = True,
        keep_running: bool = False,
        reload: bool = False,
    ) -> None:
        """Runs ``app``: setup, then update and draw each frame, then exit.

        ``app.exit()`` runs however the loop ends: the window closing, the
        frame count being reached, an exception or Ctrl-C. While the window is
        minimised (iconified, or with a zero-sized framebuffer) the loop waits
        for events in short sleeps: no update or draw runs and no frame is
        counted, and the frame clock restarts when the window comes back.

        The default frame rate is unlimited and vsync (on by
        default) is the only throttle; ``clock.target_fps`` sets a target.

        Args:
            app: The sketch to drive.
            frames: Stop after this many frames. None runs until the window closes.
            on_frame: Called after each frame is drawn with that frame's pixels,
                an (h, w, 4) uint8 array, top row first. None skips the readback.
            events: Simulated input, a dict of frame number to a list of
                ``(name, args)`` fired before that frame's update. See
                ``kiln.testing.render_frames``.
            with_gui: Give ``on_frame`` the frames as shown, Gui panels
                included; False gives the sketch's art without them.
            mouse: Where the mouse starts, in points; None reads the real cursor.
                Scripted runs pass a point outside the window, so where the real
                pointer happens to rest never changes what they draw.
            draw: False runs no ``app.draw`` and no Gui, and shows nothing; ``on_frame``
                is then called with no pixels. See ``kiln.testing.run_frames``.
            undrawn: How many frames, from the first, run as with ``draw=False``. See
                ``kiln.film``.
            pause_minimised: False draws on while the window is iconified, so a run of a
                set length ends whatever is done to its window.
            keep_running: An error after ``setup`` is printed and the loop goes on, and the
                display stays awake. See ``kiln.run``.
            reload: Take up edits to the sketch's files; an error after ``setup`` is printed
                and the loop goes on. See ``kiln.run``.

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
        self.app = app
        renderer = self.renderer
        ctx = self.ctx
        errors = Errors() if keep_running or reload else None
        edits = Edits(app, errors) if reload else None
        awake = Awake()

        def attempt(where: str, call, *args) -> bool:
            # Whether ``call`` went well. An error propagates, or is told with ``keep_running``
            # or ``reload``, where it may also undo the edit on trial.
            if errors is None:
                call(*args)
                return True
            try:
                call(*args)
            except Exception as error:
                if edits is None or not edits.refuse(error):
                    errors.report(error, where)
                return False
            return True

        try:
            if keep_running:
                awake.start()
            _state.start_run()
            _state.start_frame_loop()
            # Seed the mouse from the real cursor, so it is right before any move event,
            # or from ``mouse`` for a scripted run.
            if mouse is None:
                self.mouse_x, self.mouse_y = glfw.get_cursor_pos(self._handle)
            else:
                self.mouse_x, self.mouse_y = mouse
            self.previous_mouse_x, self.previous_mouse_y = self.mouse_x, self.mouse_y
            self.gui_layer.cancel()
            app.setup()
            _state.end_setup()
            _state.restart_frame_clock()
            count = 0
            minimised = False
            while frames is None or count < frames:
                # poll_events raises what a callback raised.
                attempt("an input callback", glfw.poll_events)
                if glfw.window_should_close(self._handle):
                    break
                if _state.inbox:
                    # kiln.call_soon: after the input callbacks (run in poll_events), before
                    # the scripted events and update
                    attempt("a queued call or a message", _state.drain_inbox)
                framebuffer_size = self.framebuffer_size
                # GLFW on macOS keeps the framebuffer size of a minimised
                # window, so the iconified attribute is the test that works there.
                if min(framebuffer_size) <= 0 or (
                    pause_minimised and glfw.get_window_attrib(self._handle, glfw.ICONIFIED)
                ):
                    attempt("an input callback", glfw.wait_events_timeout, _MINIMISED_WAIT)
                    minimised = True
                    _state.run_frame_hooks()  # sound keeps time, unseen
                    continue
                if minimised:
                    minimised = False
                    _state.restart_frame_clock()
                if self._resized:
                    self._resized = False
                    before = renderer.size
                    renderer.resize(self.size, self._target_size())  # a no-op if nothing changed
                    if renderer.size != before:
                        attempt("window_resized", app.window_resized, *renderer.size)
                if events:
                    for name, args in events.get(count, ()):
                        attempt("an input callback", getattr(self, "simulate_" + name), *args)
                if edits is not None and edits.look():
                    _state.restart_frame_clock()  # the time it took is no frame's
                attempt("update", app.update)
                _state.run_frame_hooks()
                if draw and count >= undrawn:
                    ctx.new_frame()
                    if attempt("draw", self._draw_frame, app):
                        if edits is not None:
                            edits.accept()
                        if on_frame is not None:
                            on_frame(renderer.read_pixels(overlay=with_gui))
                        renderer.present(framebuffer_size)
                        ctx.end_frame()
                        glfw.swap_buffers(self._handle)
                    else:  # the last good frame stays on screen
                        renderer.drop_frame()
                        ctx.end_frame()
                        time.sleep(_FAILED_WAIT)  # no swap, so nothing else paces the loop
                elif on_frame is not None:
                    on_frame()
                _state.finish_frame()
                count += 1
        finally:
            awake.stop()
            _state.end_frame_loop()
            app.exit()

    def _draw_frame(self, app) -> None:
        self.renderer.begin_frame()
        app.draw()
        self.renderer.end_frame()
        if self.gui_layer.panels:
            self.gui_layer.draw()  # on a copy of the frame (see Renderer2D, "Overlay")

    def close(self) -> None:
        """Releases GL resources and destroys the window.

        Every zengl object is released while its GL context still exists, so
        no zengl object outlives the context it was created in. A context
        already marked lost by a newer window is skipped: destroying the window
        destroys its GL context and everything in it.
        """
        if self._handle is None:
            return
        self.gui_layer.close()
        if not self.ctx.lost:
            self.ctx.release("all")
        glfw.destroy_window(self._handle)
        self._handle = None
        if _state.window is self:
            _state.reset()
