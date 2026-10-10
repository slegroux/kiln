"""Time, frame-rate and window functions, named after openFrameworks' ofAppRunner and ofUtils.

They read and write the process-wide state in ``kiln._state``, so call them
from ``setup``, ``update`` or ``draw`` while an App is running. ``set_frame_rate``
may also be called before ``kiln.run``.
"""

import time

import glfw

from kiln import _state

# Windowed position and size remembered while fullscreen: (x, y, w, h).
_windowed_rect: tuple[int, int, int, int] | None = None


def _window():
    if _state.window is None:
        raise RuntimeError(
            "This Kiln function needs a running App: call it from App.setup, "
            "App.update or App.draw, inside kiln.run() or kiln.testing.render_frames()."
        )
    return _state.window


def get_elapsed_time() -> float:
    """Returns the seconds since the App started running. Equivalent to ofGetElapsedTimef.

    Returns:
        Elapsed seconds, as a float.
    """
    return time.perf_counter() - _state.start_time


def get_elapsed_time_millis() -> int:
    """Returns the milliseconds since the App started running. Equivalent to ofGetElapsedTimeMillis.

    Returns:
        Elapsed milliseconds.
    """
    return int((time.perf_counter() - _state.start_time) * 1000)


def reset_elapsed_time_counter() -> None:
    """Restarts the elapsed-time clock at zero. Equivalent to ofResetElapsedTimeCounter."""
    _state.start_time = time.perf_counter()


def get_frame_num() -> int:
    """Returns the number of frames drawn so far. Equivalent to ofGetFrameNum.

    It is 0 during ``setup`` and during the first ``update`` and ``draw``, and
    grows by one after every frame.

    Returns:
        The frame count.
    """
    return _state.frame_num


def get_frame_rate() -> float:
    """Returns the measured frame rate, smoothed over recent frames. Equivalent to ofGetFrameRate.

    Returns:
        Frames per second, or 0.0 before the first frame completes.
    """
    return _state.frame_rate


def set_frame_rate(fps: float) -> None:
    """Sets the target frame rate, enforced by the frame loop. Equivalent to ofSetFrameRate.

    With vertical sync on, the display refresh can still be the slower limit.
    As in oF, there is no target until this is called: vsync (on by default)
    is the only throttle, so a sketch with vsync off, or whose window is
    hidden behind others, runs as fast as it can.

    Args:
        fps: Target frames per second. 0 or less removes the limit.
    """
    _state.target_fps = max(float(fps), 0.0)
    _state.next_deadline = 0.0


def get_last_frame_time() -> float:
    """Returns how long the last frame took, in seconds. Equivalent to ofGetLastFrameTime.

    Returns:
        Seconds between the last two frame ends, 0.0 before the first frame completes.
    """
    return _state.last_frame_time


def get_width() -> int:
    """Returns the window width in points. Equivalent to ofGetWidth.

    Returns:
        Width in points.

    Raises:
        RuntimeError: No App is running.
    """
    return _window().size[0]


def get_height() -> int:
    """Returns the window height in points. Equivalent to ofGetHeight.

    Returns:
        Height in points.

    Raises:
        RuntimeError: No App is running.
    """
    return _window().size[1]


def get_window_size() -> tuple[int, int]:
    """Returns the window size in points. Equivalent to ofGetWindowSize.

    Returns:
        (width, height) in points.

    Raises:
        RuntimeError: No App is running.
    """
    return _window().size


def set_window_title(title: str) -> None:
    """Sets the window title. Equivalent to ofSetWindowTitle.

    Args:
        title: The new title.

    Raises:
        RuntimeError: No App is running.
    """
    glfw.set_window_title(_window()._handle, title)


def set_fullscreen(fullscreen: bool) -> None:
    """Switches between fullscreen and a window. Equivalent to ofSetFullscreen.

    Leaving fullscreen restores the previous window position and size.

    Args:
        fullscreen: True for fullscreen, False for windowed.

    Raises:
        RuntimeError: No App is running.
    """
    global _windowed_rect
    handle = _window()._handle
    is_fullscreen = glfw.get_window_monitor(handle) is not None
    if fullscreen and not is_fullscreen:
        _windowed_rect = (*glfw.get_window_pos(handle), *glfw.get_window_size(handle))
        monitor = glfw.get_primary_monitor()
        mode = glfw.get_video_mode(monitor)
        glfw.set_window_monitor(handle, monitor, 0, 0, *mode.size, mode.refresh_rate)
    elif not fullscreen and is_fullscreen:
        x, y, w, h = _windowed_rect or (100, 100, 1024, 768)
        glfw.set_window_monitor(handle, None, x, y, w, h, 0)


def toggle_fullscreen() -> None:
    """Switches fullscreen on if it is off and off if it is on. Equivalent to ofToggleFullscreen.

    Raises:
        RuntimeError: No App is running.
    """
    set_fullscreen(glfw.get_window_monitor(_window()._handle) is None)


def set_vertical_sync(sync: bool) -> None:
    """Turns vertical sync on or off. Equivalent to ofSetVerticalSync.

    Args:
        sync: True to wait for the display refresh on every buffer swap.

    Raises:
        RuntimeError: No App is running.
    """
    glfw.make_context_current(_window()._handle)
    glfw.swap_interval(1 if sync else 0)


def exit() -> None:
    """Asks the App to stop after the current frame. Equivalent to ofExit.

    The frame in progress finishes, then the loop ends and ``App.exit`` runs as
    usual. This shadows the builtin ``exit`` only inside the kiln namespace.

    Raises:
        RuntimeError: No App is running.
    """
    _window().set_should_close()
