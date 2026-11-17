"""Process-wide state shared by the window, the renderer and the drawing functions.

Kiln draws through module-level functions: ``kiln.circle`` and
friends find the current renderer here instead of taking it as an argument.
The window sets these attributes when it opens and resets them when it closes.
"""

import os
import sys
import time
import warnings
from collections import deque
from typing import TYPE_CHECKING, NoReturn, cast

if TYPE_CHECKING:
    from kiln._window import GlfwWindow
    from kiln.app import App
    from kiln.graphics.renderer import Renderer2D


class _NotRunning:
    """Placeholder renderer that explains why drawing outside a sketch fails."""

    def __getattr__(self, name: str) -> NoReturn:
        raise RuntimeError(
            "Kiln drawing functions need a running App: call them from App.setup, "
            "App.update or App.draw, inside kiln.run() or kiln.testing.render_frames()."
        )


NOT_RUNNING = _NotRunning()

# Declared for type checkers only: the annotations name classes that import this module,
# and a runtime annotation would have beartype check NOT_RUNNING against Renderer2D.
if TYPE_CHECKING:
    renderer: Renderer2D
    window: GlfwWindow | None
    app: App | None
# The current Renderer2D, or NOT_RUNNING when no window is open. NOT_RUNNING stands in for
# a renderer (hence the cast), and any use of it raises the error above.
renderer = cast("Renderer2D", NOT_RUNNING)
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
# The pinned frames per second inside ``kiln.testing.pinned_clock``, or None: a Video then
# waits for the exact frame instead of showing the newest one decoded.
clock_pinned: float | None = None
# Counts the Apps a window has started running, so per-frame state can tell runs apart
# (frame numbers start again at 0 in each).
run_id = 0
# Target frames per second enforced by the frame limiter; 0 means unlimited.
target_fps = 0.0
# Absolute perf_counter time the current frame should end by; 0 means "anchor
# it at the next frame end". Set back to 0 whenever target_fps changes.
next_deadline = 0.0
# Calls queued by kiln.call_soon, as (fn, args), drained by the frame loop. A deque's
# append and popleft are atomic, so any thread can append without a lock.
inbox: deque = deque()
# kiln.clock.fixed_steps accumulators, one per rate; emptied when a sketch starts running.
fixed_clocks: dict = {}
# Whether ESC closes the window; kept here so it can be set before the window exists.
escape_quits = True
# Called with no arguments every frame, after App.update and before App.draw, on the
# main thread, and on every pass of the loop while the window is minimised (the sound
# Sequencer schedules its next notes here). A hook that raises a plain Exception is
# warned about once and removed from this list, so it cannot fail every frame; the
# frame loop carries on (KeyboardInterrupt and SystemExit still propagate).
frame_hooks: list = []
# Called with no arguments after the body of every fixed step (``kiln.clock.fixed_steps``),
# while ``step_time`` still reads that step's time, and never outside a step: a hook
# registered here acts at the step's time, not the frame's. A hook that raises is
# warned about once and removed, as a frame hook is.
step_hooks: list = []
# The time of the fixed step whose body is running, on Kiln's clock; None outside a step.
step_time: float | None = None
# Called with no arguments when a run ends (``reset``, as the window closes): the sound
# Sequencer stops there, so nothing a sketch started outlives it. A hook that raises is
# warned about and the rest still run, so one failure never leaves the next run stale.
# They run in order of their ``_reset_order`` attribute (default 1, ties in the order
# added): the sound hooks release notes (0), then stop sequencers (1), then clear the
# master (2), so notes are released while the effects they ring through still stand.
reset_hooks: list = []
# Called as ``hook(event, dx, dy)`` for a mouse drag (``dx`` and ``dy``: how far it moved, in
# points) or a scroll, on the main thread, right before the sketch sees it, and only when the
# Gui layer did not take it. A 3D ``Camera`` with ``orbit`` on lives here; a hook that raises
# propagates like a raising ``App.mouse_dragged``.
mouse_hooks: list = []


def _hook_name(hook) -> str:
    return getattr(hook, "__qualname__", None) or repr(hook)


# Kiln's own modules and beartype's call wrappers, which a warning should point past
_INSIDE = (os.path.dirname(__file__) + os.sep, "<@beartype")


def _run_hooks(hooks: list, kind: str, *, skip_kiln_frames: bool) -> None:
    """Runs ``hooks``; one that raises is warned about once under ``kind`` and dropped.

    With ``skip_kiln_frames`` the warning points at the first caller frame outside Kiln,
    counted, as type checking wraps every call into Kiln in a frame of its own.
    """
    for hook in tuple(hooks):
        try:
            hook()
        except Exception as error:
            if hook in hooks:
                hooks.remove(hook)
            level = 3  # the caller of run_frame_hooks / run_step_hooks
            if skip_kiln_frames:
                frame = sys._getframe(2)
                while frame is not None and frame.f_code.co_filename.startswith(_INSIDE):
                    level, frame = level + 1, frame.f_back
            warnings.warn(
                f"{kind} hook {_hook_name(hook)} raised {error!r} and was removed",
                RuntimeWarning,
                stacklevel=level,
            )


def run_frame_hooks() -> None:
    """Runs ``frame_hooks``; one that raises is warned about once and dropped.

    It first clears ``step_time``, which a step loop left unfinished (an iterator held
    part way) would otherwise leave set past ``App.update``.
    """
    global step_time
    step_time = None
    _run_hooks(frame_hooks, "frame", skip_kiln_frames=False)


def run_mouse_hooks(event, dx: float, dy: float) -> None:
    """Calls every ``mouse_hooks`` hook with a drag or scroll the Gui layer left alone."""
    for hook in tuple(mouse_hooks):
        hook(event, dx, dy)


def run_step_hooks() -> None:
    """Runs ``step_hooks``; one that raises is warned about once and dropped."""
    _run_hooks(step_hooks, "step", skip_kiln_frames=True)


def run_reset_hooks() -> None:
    """Runs ``reset_hooks``; one that raises is warned about, and the rest still run."""
    for hook in sorted(reset_hooks, key=lambda hook: getattr(hook, "_reset_order", 1)):
        try:
            hook()
        except Exception as error:
            warnings.warn(
                f"reset hook {_hook_name(hook)} raised {error!r}",
                RuntimeWarning,
                stacklevel=2,
            )


def start_run() -> None:
    """Zeroes the clock and the frame counters when a window starts running an App."""
    global start_time, frame_start, frame_num, frame_rate, last_frame_time, next_deadline
    start_time = frame_start = time.perf_counter()
    frame_num = 0
    frame_rate = 0.0
    last_frame_time = 0.0
    next_deadline = 0.0


def drain_inbox() -> None:
    """Runs the calls queued by ``kiln.call_soon``, in order, on the calling thread.

    Only the calls queued when the drain starts run; a call queued by one of
    them waits for the next drain. An exception propagates and leaves the rest
    queued.
    """
    for _ in range(len(inbox)):
        fn, args = inbox.popleft()
        fn(*args)


def start_frame_loop() -> None:
    """Forgets the ``kiln.clock.fixed_steps`` accumulators when a window starts running a
    sketch, and counts the run in ``run_id``."""
    global run_id
    run_id += 1
    fixed_clocks.clear()


def end_setup() -> None:
    """Forgets the ``kiln.clock.fixed_steps`` accumulators when ``setup`` ends.

    Setup and the first frame both have frame number 0, so a call made in
    setup would otherwise stand in for the first frame's, and the time setup
    took would arrive as steps.
    """
    fixed_clocks.clear()


def end_frame_loop() -> None:
    """Drops the calls still queued when a sketch ends, so they don't run in the next one."""
    inbox.clear()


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
        # Exponential smoothing, so the reading doesn't jitter.
        frame_rate = instant if frame_rate == 0.0 else 0.9 * frame_rate + 0.1 * instant


def reset() -> None:
    """Forgets the current window, renderer and app, and zeroes the frame counters."""
    global renderer, window, app, target_fps, next_deadline, escape_quits
    global frame_num, frame_rate, last_frame_time
    run_reset_hooks()
    renderer = cast("Renderer2D", NOT_RUNNING)
    window = None
    app = None
    frame_num = 0
    frame_rate = 0.0
    last_frame_time = 0.0
    target_fps = 0.0
    next_deadline = 0.0
    escape_quits = True
