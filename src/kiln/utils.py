"""Time, frame-rate and window functions, named after openFrameworks' ofAppRunner and ofUtils.

They read and write the process-wide state in ``kiln._state``, so call them
from ``setup``, ``update`` or ``draw`` while an App is running. ``set_frame_rate``
may also be called before ``kiln.run``.
"""

import math
import time
from collections.abc import Callable, Iterator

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


def call_soon(fn: Callable[..., object], *args: object) -> None:
    """Queues ``fn(*args)`` to run on the main thread, at the start of the next frame.

    This is the way for another thread (a network listener, a worker, a
    model) to touch the sketch: it is safe to call from any thread, and ``fn``
    always runs on the main thread, so it may change the App's state and call
    Kiln functions without a lock.

    The frame loop runs the queue right after it polls the window's events,
    before the frame's scripted and input events and before ``update``, so the
    order in a frame is: calls from other threads, input events, ``update``,
    ``draw``. Calls run in the order they were queued (the order each thread
    queued them in, when several threads queue at once). A call queued by a
    call that is running waits for the next frame, so a call that re-queues
    itself cannot hold a frame up. An exception in a call propagates out of the
    frame loop as one in ``update`` does, and ends the run. An empty queue
    costs the loop one truth test per frame.

    Calls still queued when the App ends are dropped. Calls queued before
    ``kiln.run`` starts run in the first frame.

    Args:
        fn: The callable to run.
        *args: Positional arguments for ``fn``.
    """
    _state.inbox.append((fn, args))


class FixedSteps:
    """The fixed steps due in one frame, from ``kiln.fixed_steps``.

    Iterating gives ``dt`` once per step due, and it can be iterated again.

    Attributes:
        rate: Steps per second.
        dt: The length of every step, ``1 / rate`` seconds.
        count: Steps due this frame, from 0 to ``max_steps``.
        dropped: Steps this frame was behind by beyond ``max_steps``, which
            were skipped.
    """

    def __init__(self, rate: float, count: int, dropped: int) -> None:
        self.rate = rate
        self.dt = 1.0 / rate
        self.count = count
        self.dropped = dropped

    def __iter__(self) -> Iterator[float]:
        return iter([self.dt] * self.count)

    def __len__(self) -> int:
        return self.count

    def __repr__(self) -> str:
        return f"FixedSteps(rate={self.rate}, count={self.count}, dropped={self.dropped})"


class _FixedClock:
    """One ``fixed_steps`` accumulator: the elapsed time it started at and the steps taken."""

    def __init__(self, start: float) -> None:
        self.start = start
        self.last = start  # the elapsed time at the latest call
        self.taken = 0  # steps yielded or dropped since ``start``
        self.frame = -1
        self.result: FixedSteps | None = None


def fixed_steps(rate: float = 60, max_steps: int = 4) -> FixedSteps:
    """Returns the fixed simulation steps due this frame, each ``1 / rate`` seconds long.

    A simulation that advances by the frame's own duration behaves differently
    at 30, 60 and 144 frames per second. Step it by a fixed ``dt`` instead, as
    many times as time has passed for:

        def update(self):
            for dt in kiln.fixed_steps(rate=60):
                self.world.step(dt)

    At 144 fps most frames have no step due and some have one; at 30 fps every
    frame has two. Over a second there are ``rate`` steps either way. The
    steps are counted on Kiln's clock (``kiln.get_elapsed_time``), so a run on a
    pinned clock, as the docs use, is deterministic.

    Each ``rate`` has its own accumulator, which keeps the time that does not
    make a whole step for the next frame. The steps due are worked out once per
    ``rate`` and frame: calling ``fixed_steps(60)`` twice in a frame (in
    ``update`` and again in ``draw``) gives the same steps both times, and does
    not advance the clock; the second call's ``max_steps`` is ignored. The
    accumulator starts at the first call after ``setup`` ends, so time spent in
    ``setup`` does not count (a call made in ``setup`` is forgotten) and that
    first call has no steps due. It resets when an App starts running.

    At most ``max_steps`` steps run in a frame. When a frame is late by more
    than that (a stall, a breakpoint), the excess steps are dropped, not run
    later: the simulation slows down rather than spiralling into ever longer
    frames. The number dropped is ``dropped`` on the result, for an overlay or a
    warning.

    Args:
        rate: Steps per second, above 0.
        max_steps: Most steps to give in one frame, at least 1.

    Returns:
        A FixedSteps to iterate for ``dt``, with ``count`` and ``dropped``.

    Raises:
        ValueError: ``rate`` is not above 0, or ``max_steps`` is below 1.
    """
    if not rate > 0:
        raise ValueError(f"fixed_steps needs a rate above 0, got {rate!r}")
    if max_steps < 1:
        raise ValueError(f"fixed_steps needs max_steps of at least 1, got {max_steps!r}")
    now = get_elapsed_time()
    clock = _state.fixed_clocks.get(rate)
    if clock is None:
        clock = _state.fixed_clocks[rate] = _FixedClock(now)
    elif clock.frame == _state.frame_num and clock.result is not None:
        return clock.result
    if now < clock.last:  # reset_elapsed_time_counter set the clock back: start over
        clock.start, clock.taken = now, 0
    clock.last = now
    # The epsilon keeps a step that falls exactly on a frame from being lost to rounding.
    due = max(math.floor((now - clock.start) * rate + 1e-9) - clock.taken, 0)
    count = min(due, max_steps)
    clock.taken += due
    clock.frame = _state.frame_num
    clock.result = FixedSteps(rate, count, due - count)
    return clock.result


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
