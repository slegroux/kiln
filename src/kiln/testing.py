"""Helpers for testing sketches: render a sketch offscreen and read the pixels."""

import math
import numbers
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from kiln import _state, utils
from kiln._window import GlfwWindow, _require_main_thread
from kiln.app import App, check_sketch, start_values
from kiln.color import ColorLike
from kiln.events import MouseButton


@dataclass(frozen=True)
class MouseMove:
    """Scripted mouse move for ``render_frames(events=...)``.

    Args:
        x: Mouse x in window points.
        y: Mouse y in window points.

    See also: ``render_frames``, ``MousePress``, ``MouseRelease``.
    """

    x: float
    y: float

    def _steps(self) -> list[tuple[str, tuple]]:
        return [("mouse_move", (self.x, self.y))]


@dataclass(frozen=True)
class MousePress:
    """Scripted mouse press for ``render_frames(events=...)``.

    Args:
        button: A MouseButton.
        x: Move the mouse here first. None presses at the current position.
        y: Move the mouse here first. None presses at the current position.

    See also: ``render_frames``, ``MouseRelease``, ``MouseMove``.
    """

    button: int = MouseButton.LEFT
    x: float | None = None
    y: float | None = None

    def _steps(self) -> list[tuple[str, tuple]]:
        return _at(self.x, self.y) + [("mouse_press", (self.button,))]


@dataclass(frozen=True)
class MouseRelease:
    """Scripted mouse release for ``render_frames(events=...)``.

    Args:
        button: A MouseButton.
        x: Move the mouse here first. None releases at the current position.
        y: Move the mouse here first. None releases at the current position.

    See also: ``render_frames``, ``MousePress``, ``MouseMove``.
    """

    button: int = MouseButton.LEFT
    x: float | None = None
    y: float | None = None

    def _steps(self) -> list[tuple[str, tuple]]:
        return _at(self.x, self.y) + [("mouse_release", (self.button,))]


@dataclass(frozen=True)
class MouseScroll:
    """Scripted scroll for ``render_frames(events=...)``.

    Args:
        scroll_x: Horizontal scroll amount.
        scroll_y: Vertical scroll amount.

    See also: ``render_frames``, ``MouseMove``, ``kiln.mouse``.
    """

    scroll_x: float
    scroll_y: float

    def _steps(self) -> list[tuple[str, tuple]]:
        return [("scroll", (self.scroll_x, self.scroll_y))]


@dataclass(frozen=True)
class MouseEnter:
    """Scripted cursor entering the window.

    See also: ``render_frames``, ``MouseExit``, ``MouseMove``.
    """

    def _steps(self) -> list[tuple[str, tuple]]:
        return [("mouse_enter", ())]


@dataclass(frozen=True)
class MouseExit:
    """Scripted cursor leaving the window.

    See also: ``render_frames``, ``MouseEnter``, ``MouseMove``.
    """

    def _steps(self) -> list[tuple[str, tuple]]:
        return [("mouse_exit", ())]


@dataclass(frozen=True)
class KeyPress:
    """Scripted key press for ``render_frames(events=...)``.

    Args:
        key: A Key member or a character code such as ``ord("a")``.

    See also: ``render_frames``, ``KeyRelease``, ``Key``.
    """

    key: int

    def _steps(self) -> list[tuple[str, tuple]]:
        return [("key_press", (self.key,))]


@dataclass(frozen=True)
class KeyRelease:
    """Scripted key release for ``render_frames(events=...)``.

    Args:
        key: A Key member or a character code such as ``ord("a")``.

    See also: ``render_frames``, ``KeyPress``, ``Key``.
    """

    key: int

    def _steps(self) -> list[tuple[str, tuple]]:
        return [("key_release", (self.key,))]


@dataclass(frozen=True)
class Drop:
    """Scripted file drop for ``render_frames(events=...)``.

    Args:
        files: Paths of the dropped files.

    See also: ``render_frames``, ``DropInfo``, ``Image``.
    """

    files: list[str] = field(default_factory=list)

    def _steps(self) -> list[tuple[str, tuple]]:
        return [("drop", (list(self.files),))]


def _at(x: float | None, y: float | None) -> list[tuple[str, tuple]]:
    if x is None and y is None:
        return []
    if x is None or y is None:
        raise ValueError("give both x and y, or neither")
    return [("mouse_move", (x, y))]


def _steps(event) -> list[tuple[str, tuple]]:
    """Turns one typed event into ``(name, args)`` steps, raising ValueError if it is bad."""
    if not hasattr(event, "_steps"):
        raise ValueError(
            f"an event is a typed event such as MouseMove(x, y) or KeyPress(key), not {event!r} "
            "(the (frame, name, *args) tuples were removed in 0.2.0)"
        )
    return event._steps()


def _schedule(events: Sequence[tuple[int, object]], frames: int) -> dict[int, list]:
    """The scripted ``events`` by frame, as ``GlfwWindow.loop`` takes them, each one checked."""
    schedule: dict[int, list] = {}
    for pair in events:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(
                f"bad simulated event {pair!r}: give (frame, event) pairs such as "
                "(0, MouseMove(x, y)); the (frame, name, *args) tuples were removed in 0.2.0"
            )
        frame, event = pair
        if not 0 <= frame < frames:
            raise ValueError(f"simulated event {pair!r} is outside {frames} frames")
        try:
            steps = _steps(event)
        except (ValueError, TypeError) as error:
            raise ValueError(f"bad simulated event {pair!r}: {error}") from None
        schedule.setdefault(frame, []).extend(steps)
    return schedule


def drain_calls() -> None:
    """Runs the calls queued by ``kiln.call_soon``, in order, on the calling thread.

    A running sketch runs them at the start of every frame. A simulation stepped without a
    window (a test, a headless run) calls this instead, between its steps, so that the
    writes other threads made with ``Population.write`` land::

        pop.write(ids, goal=targets)  # from any thread
        kiln.testing.drain_calls()  # on the simulation's thread: the goals land
        for _ in range(60):
            step(pop, 1 / 60)

    Only the calls queued when it starts run; a call queued by one of them waits for the
    next drain. An exception propagates and leaves the later calls queued.
    """
    _state.drain_inbox()


@contextmanager
def pinned_clock(fps: float) -> Iterator[None]:
    """Runs Kiln's clock off the frame number: frame n starts at ``n / fps`` seconds.

    For deterministic tests and renders: a run's
    timing depends only on how many frames have passed, never on the machine's
    speed or load, so the same sketch gives the same pixels and the same state
    every time::

        with kiln.testing.pinned_clock(60):
            first = render_frames(MyApp(), frames=30)
        with kiln.testing.pinned_clock(60):
            second = render_frames(MyApp(), frames=30)
        assert (first == second).all()

    Inside the block, for a sketch that starts running there, every frame lasts
    exactly ``1 / fps`` seconds: ``kiln.clock.time`` (and so ``Material.time``, a shader's
    ``kiln_time``) reads ``n / fps`` during frame n, ``clock.dt`` reads
    ``1 / fps`` from the first frame on, ``clock.fps`` reads ``fps``, and
    ``clock.fixed_steps(rate)`` gives exactly ``rate`` steps per second of pinned time
    (``fps / rate`` frames). Frames are not paced: ``clock.target_fps`` waits for
    nothing, so a long pinned run takes only as long as its drawing. A ``kiln.Video``
    waits for the exact frame of its time, where live it would show the newest decoded.

    Only a sketch started inside the block is pinned, and the clock moves only
    when a frame ends. On exit, including on an exception, Kiln's clock and
    its frame counters are as they were before the block. Blocks nest: the
    innermost ``fps`` applies, and leaving it brings back the outer one. The
    block pins the process, not one thread or one sketch; it is not safe to enter
    from two threads at once.

    Args:
        fps: Pinned frames per second, a finite number above 0.

    Raises:
        ValueError: ``fps`` is not a finite number above 0.
    """
    if not isinstance(fps, numbers.Real) or not (math.isfinite(fps) and fps > 0):
        raise ValueError(f"pinned_clock needs a finite fps above 0, got {fps!r}")
    rate = float(fps)

    def start_run():
        _state.start_time = _state.frame_start = 0.0
        _state.frame_num = 0
        _state.frame_rate = rate
        _state.last_frame_time = 0.0

    def restart_frame_clock():
        _state.frame_start = _state.frame_num / rate

    def finish_frame():
        _state.frame_num += 1
        _state.frame_start = _state.frame_num / rate
        _state.last_frame_time = 1.0 / rate
        _state.frame_rate = rate

    clock = SimpleNamespace(perf_counter=lambda: _state.frame_num / rate)
    patches = [
        (_state, "start_run", start_run),
        (_state, "restart_frame_clock", restart_frame_clock),
        (_state, "finish_frame", finish_frame),
        (utils, "time", clock),
        (_state, "clock_pinned", rate),
    ]
    counters = ("start_time", "frame_start", "frame_num", "frame_rate", "last_frame_time")
    saved = [(owner, name, getattr(owner, name)) for owner, name, _ in patches]
    saved += [(_state, name, getattr(_state, name)) for name in counters]
    try:
        for owner, name, value in patches:
            setattr(owner, name, value)
        yield
    finally:
        for owner, name, value in reversed(saved):
            setattr(owner, name, value)


def render_frames(
    app: App,
    frames: int = 1,
    size: tuple[int, int] = (256, 256),
    *,
    pixel_ratio: float = 1.0,
    on_frame: Callable[[np.ndarray], None] | None = None,
    events: Sequence[tuple[int, object]] = (),
    with_gui: bool = False,
    fps: float | None = None,
    background: ColorLike | None = None,
    auto_clear: bool = True,
    exit_on_escape: bool | None = None,
) -> np.ndarray:
    """Runs ``app`` for ``frames`` frames in a hidden window and returns the last frame.

    The app's full lifecycle runs: setup, then update and draw per frame, then
    exit. Input can be scripted with ``events``, so tests and docs can drive
    mouse and keyboard handlers. To keep every frame, for an animation, pass ``on_frame``:

        frames = []
        render_frames(MyApp(), frames=60, on_frame=frames.append)

    The frames are the sketch's art: ``kiln.Gui`` panels are a tool, not part
    of it, so they are left out, as ``save_screen`` leaves them out. Pass
    ``with_gui=True`` to get the frames as shown on screen, panels included
    (for pictures of a panel, as in the GUI tutorial).

    Four environment switches keep test runs to themselves; set them in your
    ``conftest.py`` (``os.environ.setdefault(...)``):

    - ``KILN_BACKGROUND=1``: visible windows too (``kiln.run`` in a test or a
      script) open as a background app, so a run never takes focus from your
      terminal or editor. ``render_frames``'s own windows are hidden already.
    - ``KILN_AUDIO=offline``: instruments never open the audio device.
    - ``KILN_CAMERA=none``: ``kiln.Webcam`` sees no camera, so none opens.
    - ``KILN_MIDI_BACKEND=fake``: ``kiln.midi`` lists a few fake ports and opens
      no real one.

    Args:
        app: The sketch to run.
        frames: Number of frames to render, at least 1.
        size: Window size in points, (width, height).
        pixel_ratio: Pixels per point of the render target; 2 emulates Retina.
        on_frame: Called after each frame with that frame's pixels, in the same
            format as the return value.
        events: Scripted input, a sequence of ``(frame, event)`` pairs where
            ``event`` is a typed event (``MouseMove(x, y)``,
            ``MousePress(button, x=None, y=None)``, ``MouseRelease``,
            ``MouseScroll(scroll_x, scroll_y)``, ``MouseEnter()``, ``MouseExit()``,
            ``KeyPress(key)``, ``KeyRelease(key)``,
            ``Drop(files)``). Each fires through the same dispatch as real
            input, right before that frame's ``update`` (frames count from 0).
            The events are checked before the window opens.
        with_gui: Include the Gui panels in the returned frame and in the
            frames given to ``on_frame``, as they were shown.
        fps: The starting ``kiln.clock.target_fps``, as ``kiln.run`` takes it.
        background: The starting ``kiln.window.background``, as ``kiln.run`` takes it.
        auto_clear: The starting ``kiln.window.auto_clear``, as ``kiln.run`` takes it.
        exit_on_escape: The starting ``kiln.window.exit_on_escape``, as ``kiln.run`` takes it.

    Returns:
        The final frame as an (h, w, 4) uint8 RGBA array, top row first, where
        h and w are ``size`` scaled by ``pixel_ratio``.

    Raises:
        TypeError: ``app`` is not a sketch: its class, say, without the ``()``.
        ValueError: ``frames`` is less than 1, or an event names an unknown
            event, has the wrong arguments, or a frame outside ``range(frames)``.
        RuntimeError: Called off the main thread (use ``kiln.show``), or no OpenGL 4.1
            context is available (no GUI session).
    """
    check_sketch(app, "render_frames")
    _require_main_thread()
    if frames < 1:
        raise ValueError(f"render_frames needs at least 1 frame, got {frames}")
    schedule = _schedule(events, frames)
    window = GlfwWindow(
        size[0], size[1], title="kiln-test", visible=False, vsync=False, pixel_ratio=pixel_ratio
    )
    try:
        start_values(fps, background, auto_clear, exit_on_escape)
        # The mouse starts outside the window, so a run never depends on where the real
        # pointer rests (it could otherwise hover a panel and open a tooltip).
        window.loop(
            app,
            frames=frames,
            on_frame=on_frame,
            events=schedule,
            with_gui=with_gui,
            mouse=(-1.0, -1.0),
        )
        return window.renderer.read_pixels(overlay=with_gui)
    finally:
        window.close()


def run_frames(
    app: App,
    frames: int = 1,
    size: tuple[int, int] = (256, 256),
    *,
    on_frame: Callable[[], None] | None = None,
    events: Sequence[tuple[int, object]] = (),
) -> None:
    """Runs ``app`` for ``frames`` frames without drawing: for its sound, or its state.

    ``render_frames`` with the picture left out: setup, then each frame its input, its
    ``update`` and whatever Kiln runs every frame (a ``Sequencer`` sends its notes), then
    exit. ``draw`` never runs and no pixels are read, which is often most of a run's time.
    To keep a piece's sound, on a pinned clock so that it is the same every time::

        sound = []
        with kiln.testing.pinned_clock(60), kiln.sound.offline.rendering():
            run_frames(
                MyApp(),
                frames=600,
                on_frame=lambda: sound.append(kiln.sound.offline.render(1 / 60)),
            )

    What a sketch works out in ``draw`` does not happen here, so keep sound and movement in
    ``update``. ``setup`` can make shaders, images and Gui panels as usual: a hidden window
    is still opened for them, so this needs a machine that can open one.

    Args:
        app: The sketch to run.
        frames: Number of frames to run, at least 1.
        size: Window size in points, (width, height).
        on_frame: Called after each frame's ``update``, with nothing.
        events: Scripted input, as ``render_frames`` takes it.

    Raises:
        TypeError: ``app`` is not a sketch: its class, say, without the ``()``.
        ValueError: ``frames`` is less than 1, or a bad event, as for ``render_frames``.
        RuntimeError: Called off the main thread, or no OpenGL 4.1 context is available
            (no GUI session).

    See also: ``render_frames``, ``pinned_clock``, ``kiln.sound.offline.render``.
    """
    check_sketch(app, "run_frames")
    _require_main_thread()
    if frames < 1:
        raise ValueError(f"run_frames needs at least 1 frame, got {frames}")
    schedule = _schedule(events, frames)
    window = GlfwWindow(
        size[0], size[1], title="kiln-test", visible=False, vsync=False, pixel_ratio=1.0
    )
    try:
        start_values(None, None, True, None)
        window.loop(
            app, frames=frames, on_frame=on_frame, events=schedule, mouse=(-1.0, -1.0), draw=False
        )
    finally:
        window.close()


__all__ = [
    "Drop",
    "KeyPress",
    "KeyRelease",
    "MouseEnter",
    "MouseExit",
    "MouseMove",
    "MousePress",
    "MouseRelease",
    "MouseScroll",
    "drain_calls",
    "pinned_clock",
    "render_frames",
    "run_frames",
]
