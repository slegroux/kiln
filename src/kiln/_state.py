"""Process-wide state shared by the window, the renderer and the drawing functions.

Kiln mirrors openFrameworks' global-function style: ``kiln.draw_circle`` and
friends find the current renderer here instead of taking it as an argument.
The window sets these attributes when it opens and resets them when it closes.
"""

import time


class _NotRunning:
    """Placeholder renderer that explains why drawing outside an App fails."""

    def __getattr__(self, name: str):
        raise RuntimeError(
            "Kiln drawing functions need a running App: call them from App.setup, "
            "App.update or App.draw, inside kiln.run() or kiln.testing.render_frames()."
        )


NOT_RUNNING = _NotRunning()

# The current Renderer2D, or NOT_RUNNING when no window is open.
renderer = NOT_RUNNING
# The current GlfwWindow, or None.
window = None
# The App being run, or None.
app = None

# Timing, read by kiln.utils. perf_counter timestamps, in seconds.
start_time = time.perf_counter()
frame_start = start_time
frame_num = 0
frame_rate = 0.0
last_frame_time = 0.0
# Target frames per second enforced by the frame limiter; 0 means unlimited.
target_fps = 0.0
# Absolute perf_counter time the current frame should end by; 0 means "anchor
# it at the next frame end". Set back to 0 whenever target_fps changes.
next_deadline = 0.0
# Whether ESC closes the window; kept here so it can be set before the window exists.
escape_quits = True
# Called with no arguments every frame, after App.update and before App.draw, on the
# main thread, and on every pass of the loop while the window is minimised (the sound
# Sequencer schedules its next notes here).
frame_hooks: list = []
# Called with no arguments when a run ends (``reset``, as the window closes): the sound
# Sequencer stops there, so nothing a sketch started outlives it.
reset_hooks: list = []


def start_run() -> None:
    """Zeroes the clock and the frame counters when a window starts running an App."""
    global start_time, frame_start, frame_num, frame_rate, last_frame_time, next_deadline
    start_time = frame_start = time.perf_counter()
    frame_num = 0
    frame_rate = 0.0
    last_frame_time = 0.0
    next_deadline = 0.0


def restart_frame_clock() -> None:
    """Starts timing the next frame from now.

    Called after ``setup`` and after a minimised stretch, so neither is counted
    as part of a frame's duration. ``start_time`` is left alone.
    """
    global frame_start, next_deadline
    frame_start = time.perf_counter()
    next_deadline = 0.0


def finish_frame() -> None:
    """Ends a frame: sleeps to hold ``target_fps``, then updates the frame counters."""
    global frame_start, frame_num, frame_rate, last_frame_time, next_deadline
    now = time.perf_counter()
    if target_fps > 0:
        period = 1.0 / target_fps
        if next_deadline == 0.0:
            next_deadline = frame_start + period
        remaining = next_deadline - now
        if remaining > 0:
            time.sleep(remaining)
            now = time.perf_counter()
        # An absolute deadline, so a late wake-up shortens the next sleep
        # instead of slowing every later frame. After a stall of more than a
        # period, start over rather than racing to catch up.
        next_deadline += period
        if now > next_deadline:
            next_deadline = now + period
    last_frame_time = now - frame_start
    frame_start = now
    frame_num += 1
    if last_frame_time > 0:
        instant = 1.0 / last_frame_time
        # Exponential smoothing, as oF does, so the reading doesn't jitter.
        frame_rate = instant if frame_rate == 0.0 else 0.9 * frame_rate + 0.1 * instant


def reset() -> None:
    """Forgets the current window, renderer and app."""
    global renderer, window, app, target_fps, next_deadline, escape_quits
    for hook in tuple(reset_hooks):
        hook()
    renderer = NOT_RUNNING
    window = None
    app = None
    target_fps = 0.0
    next_deadline = 0.0
    escape_quits = True
