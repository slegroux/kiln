"""The live clock and window: ``kiln.clock`` and ``kiln.window``, plus ``call_soon`` and ``exit``.

The objects read and write the process-wide state in ``kiln._state``. ``kiln.clock``
reads defaults before ``kiln.run``; ``kiln.window``'s properties need a running sketch.
"""

import math
import time
from collections.abc import Callable, Iterable, Iterator
from typing import Final

import glfw

from kiln import _state
from kiln.color import Color, ColorLike

# Windowed position and size remembered while fullscreen: (x, y, w, h).
_windowed_rect: tuple[int, int, int, int] | None = None


def _forget_windowed_rect() -> None:
    """Forgets the remembered rect when a run ends, so the next run's own is not the last's."""
    global _windowed_rect
    _windowed_rect = None


def _window(what: str = "kiln.window"):
    if _state.window is None:
        raise RuntimeError(
            f"{what} needs a running App: use it in App.setup, App.update or App.draw, "
            "inside kiln.run() or kiln.testing.render_frames()."
        )
    return _state.window


def call_soon(fn: Callable[..., object], *args: object) -> None:
    """Queues ``fn(*args)`` to run on the main thread, at the start of the next frame.

    This is the way for another thread (a network listener, a worker, a
    model) to touch the sketch: it is safe to call from any thread, and ``fn``
    always runs on the main thread, so it may change the sketch's state and call
    Kiln functions without a lock.

    The frame loop runs the queue right after it polls the window's events (the
    mouse and keyboard callbacks run inside that poll, so real input has already
    arrived), before the frame's scripted events and before ``update``, so the
    order in a frame is: input callbacks, calls from other threads, scripted
    events, ``update``, ``draw``. Calls run in the order they were queued (the order each thread
    queued them in, when several threads queue at once). A call queued by a
    call that is running waits for the next frame, so a call that re-queues
    itself cannot hold a frame up. An exception in a call propagates out of the
    frame loop as one in ``update`` does, and ends the run. An empty queue
    costs the loop one truth test per frame.

    Calls still queued when the sketch ends are dropped. Calls queued before
    ``kiln.run`` starts run in the first frame.

    Args:
        fn: The callable to run.
        *args: Positional arguments for ``fn``.
    """
    _state.inbox.append((fn, args))


class FixedSteps:
    """The fixed steps due in one frame, from ``kiln.clock.fixed_steps``.

    Iterating gives ``dt`` once per step due, and it can be iterated again. While a
    step's body runs, ``kiln.clock.step_time`` is that step's time; after the body,
    and also when a loop leaves it early (``break``), Kiln's internal step hooks run,
    so code that depends on a step's time can act at it. Another pass over the same
    frame's steps gives the same steps and step times but runs no step's hooks twice.

    Attributes:
        rate: Steps per second.
        dt: The length of every step, ``1 / rate`` seconds.
        count: Steps due this frame, from 0 to ``max_steps``.
        dropped: Steps this frame was behind by beyond ``max_steps``, which
            were skipped.
    """

    def __init__(
        self, rate: float, count: int, dropped: int, *, _start: float = 0.0, _taken: int = 0
    ) -> None:
        self.rate = rate
        self.dt = 1.0 / rate
        self.count = count
        self.dropped = dropped
        self._start = _start  # the accumulator's start, and the steps it had before these
        self._taken = _taken
        self._hooked = 0  # the steps whose hooks have run, so a second pass runs none again

    def __iter__(self) -> Iterator[float]:
        outer = _state.step_time  # a step of another rate, if this loop runs inside one
        i = -1
        try:
            for i in range(self.count):
                _state.step_time = self._start + (self._taken + i) * self.dt
                yield self.dt
                self._run_hooks(i)
        except GeneratorExit:  # the loop left early, after this step's body
            self._run_hooks(i)
            raise
        finally:
            _state.step_time = outer

    def _run_hooks(self, i: int) -> None:
        """Runs the step hooks after step ``i``'s body, unless an earlier pass already did."""
        if i >= self._hooked:
            self._hooked = i + 1
            if _state.step_hooks:
                _state.run_step_hooks()

    def __len__(self) -> int:
        return self.count

    def __repr__(self) -> str:
        return f"FixedSteps(rate={self.rate}, count={self.count}, dropped={self.dropped})"


class _FixedClock:
    """One ``clock.fixed_steps`` accumulator: the elapsed time it started at and the steps taken."""

    def __init__(self, start: float) -> None:
        self.start = start
        self.last = start  # the elapsed time at the latest call
        self.taken = 0  # steps yielded or dropped since ``start``
        self.frame = -1
        self.result: FixedSteps | None = None


class Clock:
    """Kiln's clock, live: ``kiln.clock.time``, ``kiln.clock.frame``. Times are in seconds.

    Before ``kiln.run`` it reads the time since ``import kiln``
    and frame 0; a run starts it again at 0.

    See also: ``App.update``, ``kiln.testing.pinned_clock``, ``Master.time``.
    """

    @property
    def time(self) -> float:
        """The seconds since the sketch started running."""
        return time.perf_counter() - _state.start_time

    @property
    def frame(self) -> int:
        """The number of frames drawn so far.

        It is 0 during ``setup`` and during the first ``update`` and ``draw``, and
        grows by one after every frame.
        """
        return _state.frame_num

    @property
    def fps(self) -> float:
        """The measured frame rate, smoothed over recent frames; 0.0 before the first frame ends."""
        return _state.frame_rate

    @property
    def dt(self) -> float:
        """How long the last frame took, in seconds; 0.0 before the first frame ends."""
        return _state.last_frame_time

    @property
    def target_fps(self) -> float:
        """The target frame rate the frame loop holds; 0 means no limit (the default).

        With vertical sync on, the display refresh can still be the slower limit.
        With no target, vsync (on by default) is the only throttle, so a sketch
        with vsync off, or whose window is hidden behind others, runs as fast as
        it can. It may be set before ``kiln.run``; a value of 0 or less removes the limit.
        """
        return _state.target_fps

    @target_fps.setter
    def target_fps(self, fps: float) -> None:
        fps = float(fps)
        if math.isnan(fps):
            raise ValueError("clock.target_fps cannot be NaN")
        _state.target_fps = max(fps, 0.0)
        _state.next_deadline = 0.0

    @property
    def step_time(self) -> float | None:
        """The time of the fixed step running now, in seconds on ``time``'s clock.

        Inside ``for dt in kiln.clock.fixed_steps(rate):`` it is the step's start,
        ``first call + steps taken * dt``, the same at any frame rate; outside a step it
        is None. Code that must act at the step's time, not the frame's, reads it.
        """
        return _state.step_time

    def reset(self) -> None:
        """Restarts ``time`` at zero."""
        _state.start_time = time.perf_counter()

    def fixed_steps(self, rate: float = 60, max_steps: int = 4) -> FixedSteps:
        """Returns the fixed simulation steps due this frame, each ``1 / rate`` seconds long.

        A simulation that advances by the frame's own duration behaves differently
        at 30, 60 and 144 frames per second. Step it by a fixed ``dt`` instead, as
        many times as time has passed for:

            def update(self):
                for dt in kiln.clock.fixed_steps(rate=60):
                    self.world.step(dt)

        At 144 fps most frames have no step due and some have one; at 30 fps every
        frame has two. Over a second there are ``rate`` steps either way. The
        steps are counted on Kiln's clock (``kiln.clock.time``), so a run on a
        pinned clock, as the docs use, is deterministic.

        Each ``rate`` has its own accumulator, which keeps the time that does not
        make a whole step for the next frame. The steps due are worked out once per
        ``rate`` and frame: calling ``clock.fixed_steps(60)`` twice in a frame (in
        ``update`` and again in ``draw``) gives the same steps both times, and does
        not advance the clock; the second call's ``max_steps`` is ignored. The
        accumulator starts at the first call after ``setup`` ends, so time spent in
        ``setup`` does not count (a call made in ``setup`` is forgotten) and that
        first call has no steps due. It resets when a sketch starts running.

        At most ``max_steps`` steps run in a frame. When a frame is late by more
        than that (a stall, a breakpoint), the excess steps are dropped, not run
        later: the simulation slows down rather than spiralling into ever longer
        frames. The number dropped is ``dropped`` on the result, for an overlay or a
        warning.

        While a step's body runs, ``kiln.clock.step_time`` is that step's time: the
        first call's time plus ``dt`` for every step taken before it, so step k has
        the same time at any frame rate. Outside a step it is None. After each step's
        body (or a ``break`` out of it), Kiln's step hooks run, once per step: a
        second pass over the same frame's steps runs none of them again.

        Args:
            rate: Steps per second, above 0.
            max_steps: Most steps to give in one frame, at least 1.

        Returns:
            A FixedSteps to iterate for ``dt``, with ``count`` and ``dropped``.

        Raises:
            ValueError: ``rate`` is not above 0, or ``max_steps`` is below 1.
        """
        if not rate > 0:
            raise ValueError(f"clock.fixed_steps needs a rate above 0, got {rate!r}")
        if max_steps < 1:
            raise ValueError(f"clock.fixed_steps needs max_steps of at least 1, got {max_steps!r}")
        now = time.perf_counter() - _state.start_time
        clock = _state.fixed_clocks.get(rate)
        if clock is None:
            clock = _state.fixed_clocks[rate] = _FixedClock(now)
        elif clock.frame == _state.frame_num and clock.result is not None:
            return clock.result
        if now < clock.last:  # clock.reset() set the clock back: start over
            clock.start, clock.taken = now, 0
        clock.last = now
        # The epsilon keeps a step that falls exactly on a frame from being lost to rounding.
        due = max(math.floor((now - clock.start) * rate + 1e-9) - clock.taken, 0)
        count = min(due, max_steps)
        clock.result = FixedSteps(rate, count, due - count, _start=clock.start, _taken=clock.taken)
        clock.taken += due
        clock.frame = _state.frame_num
        return clock.result

    def __repr__(self) -> str:
        return f"<kiln.clock time={self.time:.3f} frame={self.frame} fps={self.fps:.1f}>"


class Window:
    """The window, live: ``kiln.window.width``, ``kiln.window.title = "..."``.

    Its properties need a running sketch and raise RuntimeError before ``kiln.run``,
    except ``exit_on_escape``, which may be set before.

    See also: ``App``, ``kiln.clock``, ``save_screen``.
    """

    @property
    def width(self) -> int:
        """The window width in points."""
        return _window().size[0]

    @property
    def height(self) -> int:
        """The window height in points."""
        return _window().size[1]

    @property
    def size(self) -> tuple[int, int]:
        """The window size ``(width, height)`` in points."""
        return _window().size

    @property
    def pixel_size(self) -> tuple[int, int]:
        """The window size ``(width, height)`` in pixels: twice ``size`` on a Retina display.

        To cover the window with an ``Fbo`` that isn't blurred on Retina, allocate it at
        ``pixel_size`` and draw it at ``size``: ``fbo.draw(0, 0, *kiln.window.size)``.
        Under ``kiln.testing.render_frames(pixel_ratio=...)`` it follows the ratio given.
        """
        return _window("kiln.window.pixel_size")._target_size()

    @property
    def title(self) -> str:
        """The window title."""
        return _window().title

    @title.setter
    def title(self, title: str) -> None:
        window = _window()
        glfw.set_window_title(window._handle, str(title))
        window.title = str(title)  # kept: reading the title back needs GLFW 3.4

    @property
    def fullscreen(self) -> bool:
        """Fullscreen on the primary monitor (True) or a window (False).

        Leaving fullscreen restores the previous window position and size.
        """
        return bool(glfw.get_window_monitor(_window()._handle))  # a NULL pointer is falsy

    @fullscreen.setter
    def fullscreen(self, fullscreen: bool) -> None:
        global _windowed_rect
        handle = _window()._handle
        is_fullscreen = bool(glfw.get_window_monitor(handle))
        if fullscreen and not is_fullscreen:
            _windowed_rect = (*glfw.get_window_pos(handle), *glfw.get_window_size(handle))
            if _forget_windowed_rect not in _state.reset_hooks:
                _state.reset_hooks.append(_forget_windowed_rect)
            monitor = glfw.get_primary_monitor()
            mode = glfw.get_video_mode(monitor)
            glfw.set_window_monitor(handle, monitor, 0, 0, *mode.size, mode.refresh_rate)
        elif not fullscreen and is_fullscreen:
            x, y, w, h = _windowed_rect or (100, 100, 1024, 768)
            # No monitor is GLFW's windowed mode; the stub takes only a monitor pointer.
            glfw.set_window_monitor(handle, None, x, y, w, h, 0)  # pyright: ignore[reportArgumentType]

    @property
    def cursor(self) -> bool:
        """Whether the mouse pointer shows over the window (it does by default).

        Off, the pointer is hidden while it is over the window, and the mouse still
        works: ``kiln.mouse`` and the callbacks go on. Gui panels need it to be usable.
        """
        return glfw.get_input_mode(_window()._handle, glfw.CURSOR) != glfw.CURSOR_HIDDEN

    @cursor.setter
    def cursor(self, shows: bool) -> None:
        mode = glfw.CURSOR_NORMAL if shows else glfw.CURSOR_HIDDEN
        glfw.set_input_mode(_window()._handle, glfw.CURSOR, mode)

    @property
    def vsync(self) -> bool:
        """Whether every buffer swap waits for the display refresh."""
        return _window().vsync

    @vsync.setter
    def vsync(self, sync: bool) -> None:
        window = _window()
        glfw.make_context_current(window._handle)
        glfw.swap_interval(1 if sync else 0)
        window.vsync = bool(sync)

    @property
    def background(self) -> Color:
        """The colour of the automatic clear, a ``Color`` (default gray 60).

        Setting it erases nothing: the colour applies from the next frame's
        automatic clear. It takes the colour forms ``background`` takes: a gray
        level, ``(gray, alpha)``, ``(r, g, b[, a])``, a ``Color``, or a colour
        string (``"#rrggbb[aa]"`` or a name such as ``"tomato"``), channels 0-255.
        """
        return Color(*(c * 255.0 for c in _window().renderer.bg_color))

    @background.setter
    def background(self, color: ColorLike) -> None:
        from kiln.graphics import _rgba

        if isinstance(color, str):
            rgba = _rgba(color, None, None, None)
        else:
            channels = tuple(color) if isinstance(color, Iterable) else (color,)
            if not 1 <= len(channels) <= 4:
                raise TypeError(
                    "window.background takes a gray, (gray, alpha), (r, g, b[, a]), a Color "
                    f"or a colour string, not {len(channels)} channels"
                )
            if len(channels) <= 2:  # gray or (gray, alpha)
                # pyright keeps the empty tuple that the check above has already ruled out.
                gray = channels[0]  # pyright: ignore[reportGeneralTypeIssues]
                rgba = _rgba(gray, None, None, channels[1] if len(channels) == 2 else 255)
            else:
                rgba = _rgba(channels, None, None, 255)
        _window().renderer.set_background_color(rgba)

    @property
    def auto_clear(self) -> bool:
        """Whether each frame starts with a clear to ``background`` (on by default).

        Off, the previous frame stays and new drawing accumulates on it, which is
        how trails are made: draw a translucent rectangle each frame instead of
        clearing. ``kiln.background`` and ``kiln.clear`` still erase when you call them.
        Drawing done in ``setup`` or ``update`` is rendered at the start of the
        next frame, before ``draw``: with the clear off it stays on screen, and
        with it on the clear covers it.
        """
        return _window().renderer.background_auto

    @auto_clear.setter
    def auto_clear(self, auto: bool) -> None:
        _window().renderer.background_auto = bool(auto)

    @property
    def exit_on_escape(self) -> bool:
        """Whether ESC closes the window (it does by default). It may be set before ``kiln.run``.

        Off, ESC goes to ``key_pressed`` only.
        """
        return _state.escape_quits

    @exit_on_escape.setter
    def exit_on_escape(self, quits: bool) -> None:
        _state.escape_quits = bool(quits)

    @property
    def fx(self) -> list:
        """The post effects of the finished frame, in order (a copy: assign a list to change them).

        Empty by default, and then they cost nothing:

            kiln.window.fx = [kiln.Trails(0.9), kiln.Bloom()]

        Each effect reads the frame the one before it left, so the order in the list is the
        order applied: here the tails are made first and the glow follows them. ``[kiln.Bloom(),
        kiln.Trails(0.9)]`` instead keeps each head crisp. The same effect object can be in
        this list and in the lists of Fbos, each with its own history.

        A ``Shader`` in the list is an effect of your own: its ``shade`` gives each pixel of
        the frame its new colour. ``m.color`` is the frame's pixel, and a ``uniform sampler2D
        frame;`` reads the frame anywhere else, so an effect can shift, blur or bend it:

            split = kiln.Shader('''
                uniform sampler2D frame;
                uniform float shift;
                vec4 shade(Material m) {
                    float red = texture(frame, m.uv + vec2(shift, 0.0)).r;
                    return vec4(red, m.color.gba);
                }
            ''')
            split["shift"] = 0.01
            kiln.window.fx = [split, kiln.Bloom()]

        Its other uniforms are yours to set, at any time. It runs every frame. Return
        ``m.color.a`` as the alpha: to darken, scale the colour alone, since a lower alpha
        makes the frame itself see-through.

        The Gui's panels draw after the effects and are not processed. ``save_screen``,
        ``read_pixels`` and the frames ``render_frames`` returns have the effects applied;
        ``Image.grab_screen`` reads the frame without them. The canvas keeps its own pixels,
        so with ``auto_clear`` off each frame draws on the last one's art, not on its glow.

        Raises:
            TypeError: The value is not a list of effects.
            ValueError: An effect appears twice in the list.
            ShaderError: A Shader in the list doesn't compile.
            RuntimeError: A Shader in the list has no material loaded, or is a raw program.
        """
        return _window("kiln.window.fx").renderer.fx

    @fx.setter
    def fx(self, effects: object) -> None:
        from kiln.graphics.post import check_effects

        _window("kiln.window.fx").renderer.set_fx(check_effects(effects))

    def __repr__(self) -> str:
        if _state.window is None:
            return "<kiln.window (no App running)>"
        return f"<kiln.window size={self.size}>"


clock: Final[Clock] = Clock()
"""The clock, a ``Clock``: ``kiln.clock.time``, ``kiln.clock.fixed_steps()``."""
window: Final[Window] = Window()
"""The window, a ``Window``: ``kiln.window.width``, ``kiln.window.title``."""


def exit() -> None:
    """Asks the sketch to stop after the current frame.

    The frame in progress finishes, then the loop ends and ``App.exit`` runs as
    usual. This shadows the builtin ``exit`` only inside the kiln namespace.

    Raises:
        RuntimeError: No sketch is running.
    """
    _window("kiln.exit()").set_should_close()
