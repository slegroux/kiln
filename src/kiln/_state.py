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


def start_run() -> None:
    """Zeroes the clock and the frame counters when a window starts running an App."""
    global start_time, frame_start, frame_num, frame_rate, last_frame_time
    start_time = frame_start = time.perf_counter()
    frame_num = 0
    frame_rate = 0.0
    last_frame_time = 0.0


def finish_frame() -> None:
    """Ends a frame: sleeps to hold ``target_fps``, then updates the frame counters."""
    global frame_start, frame_num, frame_rate, last_frame_time
    if target_fps > 0:
        remaining = frame_start + 1.0 / target_fps - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
    now = time.perf_counter()
    last_frame_time = now - frame_start
    frame_start = now
    frame_num += 1
    if last_frame_time > 0:
        instant = 1.0 / last_frame_time
        # Exponential smoothing, as oF does, so the reading doesn't jitter.
        frame_rate = instant if frame_rate == 0.0 else 0.9 * frame_rate + 0.1 * instant


def reset() -> None:
    """Forgets the current window, renderer and app."""
    global renderer, window, app, target_fps
    renderer = NOT_RUNNING
    window = None
    app = None
    target_fps = 0.0
