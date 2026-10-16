"""kiln.call_soon (the main-thread inbox) and kiln.clock.fixed_steps (the fixed simulation step)."""

import threading
import time
from types import SimpleNamespace

import glfw
import pytest

import kiln
from kiln import _state, utils
from kiln._window import GlfwWindow
from kiln.testing import MouseMove, render_frames


def pin_clock(monkeypatch, at):
    """Runs Kiln's clock off the frame number: frame n starts at ``at(n)`` seconds."""

    def start_run():
        _state.start_time = _state.frame_start = 0.0
        _state.frame_num = 0
        _state.frame_rate = 60.0
        _state.last_frame_time = 0.0

    def finish_frame():
        _state.frame_num += 1

    for name in ("start_time", "frame_start", "frame_num", "frame_rate", "last_frame_time"):
        monkeypatch.setattr(_state, name, getattr(_state, name))  # restored afterwards
    monkeypatch.setattr(_state, "start_run", start_run)
    monkeypatch.setattr(_state, "restart_frame_clock", lambda: None)
    monkeypatch.setattr(_state, "finish_frame", finish_frame)
    monkeypatch.setattr(utils, "time", SimpleNamespace(perf_counter=lambda: at(_state.frame_num)))


class Recorder(kiln.App):
    """Logs ("update", frame) each update, after running ``script[frame]`` if there is one."""

    def __init__(self, log, script=None):
        self.log = log
        self.script = script or {}

    def update(self):
        self.log.append(("update", kiln.clock.frame))
        if kiln.clock.frame in self.script:
            self.script[kiln.clock.frame]()

    def draw(self):
        kiln.background(0)


def post_from_threads(log, threads=4, calls=25):
    """Queues ``calls`` log entries from each of ``threads`` threads, and waits for them."""

    def post(tid):
        for i in range(calls):
            kiln.call_soon(log.append, ("call", tid, i))

    workers = [threading.Thread(target=post, args=(tid,)) for tid in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()


@pytest.mark.gpu
def test_calls_from_four_threads_land_before_the_next_update_in_per_thread_order():
    log = []
    app = Recorder(log, {0: lambda: post_from_threads(log)})
    render_frames(app, frames=3)
    # Frame 0 queues the calls during update; they run at the top of frame 1.
    assert log[0] == ("update", 0)
    assert log[1 + 100] == ("update", 1)
    calls = [entry for entry in log if entry[0] == "call"]
    assert len(calls) == 100
    assert {entry[1] for entry in calls} == {0, 1, 2, 3}
    for tid in range(4):
        assert [entry[2] for entry in calls if entry[1] == tid] == list(range(25))
    assert log[1 : 1 + 100] == calls


@pytest.mark.gpu
def test_calls_queued_before_the_run_land_before_the_first_update():
    log = []
    post_from_threads(log, calls=5)
    render_frames(Recorder(log), frames=1)
    assert [entry[0] for entry in log] == ["call"] * 20 + ["update"]


@pytest.mark.gpu
def test_calls_run_in_fifo_order_with_their_arguments():
    log = []
    kiln.call_soon(log.append, "a")
    kiln.call_soon(lambda x, y: log.append(x + y), "b", "c")
    kiln.call_soon(log.append, "d")
    render_frames(Recorder(log), frames=1)
    assert log == ["a", "bc", "d", ("update", 0)]


@pytest.mark.gpu
def test_a_call_queued_by_a_call_lands_next_frame():
    log = []

    def outer():
        log.append("outer")
        kiln.call_soon(log.append, "inner")
        kiln.call_soon(again)

    def again():  # re-queues itself: must not hold a frame up
        log.append("again")
        assert log.count("again") <= 10, "drained a call queued while draining"
        kiln.call_soon(again)

    app = Recorder(log, {0: lambda: kiln.call_soon(outer)})
    render_frames(app, frames=4)
    assert log == [
        ("update", 0),
        "outer",  # frame 1
        ("update", 1),
        "inner",  # frame 2
        "again",
        ("update", 2),
        "again",  # frame 3
        ("update", 3),
    ]


@pytest.mark.gpu
def test_an_exception_in_a_call_propagates_and_the_app_exits():
    exited = []

    class Failing(Recorder):
        def exit(self):
            exited.append(True)

    def boom():
        raise ZeroDivisionError("from a queued call")

    log = []
    kiln.call_soon(boom)
    kiln.call_soon(log.append, "after")
    with pytest.raises(ZeroDivisionError, match="from a queued call"):
        render_frames(Failing(log), frames=2)
    assert exited == [True]
    assert log == []  # no update ran
    # The next run starts clean: calls left queued by the failed run are gone.
    render_frames(Recorder(log), frames=1)
    assert log == [("update", 0)]


@pytest.mark.gpu
def test_an_empty_inbox_changes_nothing():
    log = []
    render_frames(Recorder(log), frames=3)
    assert log == [("update", 0), ("update", 1), ("update", 2)]
    assert not _state.inbox


class StepRecorder(kiln.App):
    """Calls ``kiln.clock.fixed_steps`` once per update and records what it gave."""

    def __init__(self, rate=60, max_steps=4, twice=False, from_frame=0):
        self.rate, self.max_steps, self.twice, self.from_frame = rate, max_steps, twice, from_frame
        self.frames = []  # (count, dropped, [dt, ...]) per frame
        self.second = []

    def update(self):
        if kiln.clock.frame < self.from_frame:
            return
        steps = kiln.clock.fixed_steps(self.rate, self.max_steps)
        self.frames.append((steps.count, steps.dropped, list(steps)))
        if self.twice:
            again = kiln.clock.fixed_steps(self.rate, self.max_steps)
            self.second.append((again.count, again.dropped, list(again)))

    def draw(self):
        kiln.background(0)


@pytest.mark.gpu
@pytest.mark.parametrize("fps", [30, 60, 144])
def test_fixed_steps_gives_rate_steps_per_second_at_any_frame_rate(monkeypatch, fps):
    pin_clock(monkeypatch, lambda n: n / fps)
    app = StepRecorder(rate=60)
    render_frames(app, frames=fps + 1)  # frames 0..fps cover one pinned second
    total = sum(count for count, _, _ in app.frames)
    assert abs(total - 60) <= 1
    assert max(count for count, _, _ in app.frames) <= 4
    assert all(dropped == 0 for _, dropped, _ in app.frames)
    assert all(dt == 1 / 60 for _, _, dts in app.frames for dt in dts)


@pytest.mark.gpu
def test_fixed_steps_is_exact_when_the_frame_rate_is_a_multiple_of_the_rate(monkeypatch):
    pin_clock(monkeypatch, lambda n: n / 30)
    app = StepRecorder(rate=60)
    render_frames(app, frames=31)
    assert [count for count, _, _ in app.frames] == [0] + [2] * 30


@pytest.mark.gpu
def test_fixed_steps_never_gives_more_than_max_steps_and_reports_the_dropped(monkeypatch):
    # Frames 0-9 run at 60 fps; frame 10 arrives half a second late.
    pin_clock(monkeypatch, lambda n: n / 60 + (0.5 if n >= 10 else 0.0))
    app = StepRecorder(rate=60)
    render_frames(app, frames=14)
    counts = [count for count, _, _ in app.frames]
    dropped = [dropped for _, dropped, _ in app.frames]
    assert max(counts) == 4
    assert counts[10] == 4
    assert dropped[10] == 30 + 1 - 4  # half a second is 30 steps, plus the frame's own
    assert sum(dropped) == dropped[10]
    assert counts[11:] == [1, 1, 1]  # back to normal: the dropped steps are not repaid


@pytest.mark.gpu
def test_fixed_steps_honours_a_smaller_cap(monkeypatch):
    pin_clock(monkeypatch, lambda n: n / 30)
    app = StepRecorder(rate=60, max_steps=1)
    render_frames(app, frames=4)
    assert [(count, dropped) for count, dropped, _ in app.frames] == [
        (0, 0),
        (1, 1),
        (1, 1),
        (1, 1),
    ]


@pytest.mark.gpu
def test_fixed_steps_called_twice_in_a_frame_gives_the_same_steps(monkeypatch):
    pin_clock(monkeypatch, lambda n: n / 30)
    app = StepRecorder(rate=60, twice=True)
    render_frames(app, frames=10)
    assert app.second == app.frames
    assert sum(count for count, _, _ in app.frames) == 18  # not doubled


@pytest.mark.gpu
def test_fixed_steps_keeps_one_accumulator_per_rate(monkeypatch):
    pin_clock(monkeypatch, lambda n: n / 30)
    totals = {}

    class Rates(kiln.App):
        def update(self):
            for rate in (10, 60):
                totals[rate] = totals.get(rate, 0) + kiln.clock.fixed_steps(rate).count

        def draw(self):
            kiln.background(0)

    render_frames(Rates(), frames=31)
    assert totals == {10: 10, 60: 60}


@pytest.mark.gpu
def test_fixed_steps_starts_when_first_called_and_resets_with_each_run(monkeypatch):
    pin_clock(monkeypatch, lambda n: n / 60)
    first = StepRecorder(rate=60)
    render_frames(first, frames=4)
    assert [count for count, _, _ in first.frames] == [0, 1, 1, 1]
    # Called first at frame 3 of a new run: nothing is due, and frame 3's result
    # from the run before is not served again.
    second = StepRecorder(rate=60, from_frame=3)
    render_frames(second, frames=4)
    assert [count for count, _, _ in second.frames] == [0]


def test_fixed_steps_rejects_a_bad_rate_or_cap():
    with pytest.raises(ValueError, match="rate"):
        kiln.clock.fixed_steps(0)
    with pytest.raises(ValueError, match="rate"):
        kiln.clock.fixed_steps(-1)
    with pytest.raises(ValueError, match="max_steps"):
        kiln.clock.fixed_steps(60, max_steps=0)


@pytest.mark.gpu
@pytest.mark.parametrize("via_call_soon", [False, True])
def test_fixed_steps_survives_the_clock_being_reset(monkeypatch, via_call_soon):
    pin_clock(monkeypatch, lambda n: n / 60)
    # The pinned clock's reset: elapsed time becomes 0 again, as the showcase's r key does.
    offset = [0.0]
    monkeypatch.setattr(
        utils, "time", SimpleNamespace(perf_counter=lambda: _state.frame_num / 60 - offset[0])
    )

    def reset():
        offset[0] = _state.frame_num / 60

    class Resetting(StepRecorder):
        def update(self):
            if kiln.clock.frame == 30:
                if via_call_soon:
                    kiln.call_soon(reset)  # runs at the top of frame 31
                else:
                    reset()
            super().update()

    app = Resetting(rate=60)
    render_frames(app, frames=121)
    assert all(count >= 0 and dropped >= 0 for count, dropped, _ in app.frames)
    assert all(len(dts) == count for count, _, dts in app.frames)
    # A second of steps at 60 fps, after the reset frame, is 60 again.
    resumed = app.frames[32:92]
    assert abs(sum(count for count, _, _ in resumed) - 60) <= 1


@pytest.mark.gpu
def test_calls_run_before_scripted_input_events_and_update():
    log = []

    class Listening(Recorder):
        def mouse_moved(self, x, y):
            self.log.append("event")

    kiln.call_soon(log.append, "call")
    render_frames(Listening(log), frames=1, events=[(0, MouseMove(5, 5))])
    assert log == ["call", "event", ("update", 0)]


@pytest.mark.gpu
def test_calls_run_while_the_window_is_minimised():
    log = []
    waits = []
    real_wait = glfw.wait_events_timeout
    window = GlfwWindow(40, 30, visible=False, vsync=False)
    try:
        glfw.iconify_window(window._handle)
        deadline = time.perf_counter() + 5.0
        while not glfw.get_window_attrib(window._handle, glfw.ICONIFIED):
            assert time.perf_counter() < deadline, "the window never iconified"
            real_wait(0.05)

        def wait(timeout):
            waits.append(list(log))
            if len(waits) == 1:
                kiln.call_soon(log.append, "call")  # as another thread would
            if len(waits) == 3:
                glfw.restore_window(window._handle)
            real_wait(timeout)

        glfw.wait_events_timeout = wait
        window.loop(Recorder(log), frames=1)
    finally:
        glfw.wait_events_timeout = real_wait
        window.close()
    # The call ran during the minimised stretch, with no update yet.
    assert waits[0] == [] and waits[1] == ["call"]
    assert log == ["call", ("update", 0)]


@pytest.mark.gpu
def test_fixed_steps_epsilon_keeps_steps_that_fall_on_a_frame(monkeypatch):
    # 100 steps a second at 60 fps: frame n is due exactly n * 100 // 60 steps by then,
    # but n / 60 * 100 is a hair under the whole number for some n.
    pin_clock(monkeypatch, lambda n: n / 60)
    app = StepRecorder(rate=100)
    render_frames(app, frames=181)
    taken = 0
    for frame, (count, _, _) in enumerate(app.frames):
        taken += count
        assert taken == frame * 100 // 60, frame


@pytest.mark.gpu
def test_fixed_steps_called_in_setup_does_not_stand_in_for_frame_zero(monkeypatch):
    base = [0.0]
    pin_clock(monkeypatch, lambda n: base[0] + n / 60)

    class SlowSetup(StepRecorder):
        def setup(self):
            kiln.clock.fixed_steps(60)
            base[0] = 0.5  # setup took half a second

    app = SlowSetup(rate=60)
    render_frames(app, frames=3)
    # Setup's time does not count, and frame 1 is not handed the half second.
    assert [(count, dropped) for count, dropped, _ in app.frames] == [(0, 0), (1, 0), (1, 0)]


@pytest.fixture
def stepping(monkeypatch):
    """A pinned 30 fps clock started at 0, fresh accumulators, and no step hooks."""
    from kiln.testing import pinned_clock

    monkeypatch.setattr(_state, "fixed_clocks", {})
    monkeypatch.setattr(_state, "step_hooks", [])
    with pinned_clock(30):
        _state.start_time = 0.0

        def frame(n):
            _state.frame_num = n
            return kiln.clock.fixed_steps(60)

        yield frame


def test_step_time_is_each_steps_time_while_its_body_runs_and_none_outside(stepping):
    seen, hooked = [], []
    _state.step_hooks.append(lambda: hooked.append(kiln.clock.step_time))
    assert kiln.clock.step_time is None
    for n in range(4):
        for _ in stepping(n):
            seen.append(kiln.clock.step_time)
        assert kiln.clock.step_time is None
    assert seen == [0 / 60, 1 / 60, 2 / 60, 3 / 60, 4 / 60, 5 / 60]  # 2 steps a frame from frame 1
    assert [kiln.clock.step_time for _ in stepping(3)] == seen[-2:]  # the same steps again
    assert hooked == seen  # after every body, once: the second pass runs none again


def test_a_step_hook_never_runs_outside_a_step(stepping):
    calls = []
    _state.step_hooks.append(lambda: calls.append(kiln.clock.step_time))
    stepping(0)  # no step due
    _state.run_frame_hooks()
    stepping(1)  # two steps due, never iterated
    assert calls == []
    for _ in stepping(2):
        assert calls == [] or calls == [2 / 60]  # a hook runs after its step's body
    assert calls == [2 / 60, 3 / 60] and None not in calls


def test_a_step_loop_left_early_or_nested_puts_the_step_time_back(stepping):
    hooked = []
    _state.step_hooks.append(lambda: hooked.append(kiln.clock.step_time))
    stepping(0)
    kiln.clock.fixed_steps(120)
    steps = stepping(1)
    for _ in steps:
        break
    assert kiln.clock.step_time is None
    assert hooked == [0.0]  # the step left by break still ran its hooks, at its time
    hooked.clear()
    inner = []
    for _ in steps:
        outer = kiln.clock.step_time
        for _ in kiln.clock.fixed_steps(120):  # another rate, inside a step of the first
            inner.append(kiln.clock.step_time)
        assert kiln.clock.step_time == outer
    assert inner == [0 / 120, 1 / 120, 2 / 120, 3 / 120] * 2  # the same frame's steps twice
    assert kiln.clock.step_time is None
    assert hooked == [0 / 120, 1 / 120, 2 / 120, 3 / 120, 1 / 60]  # inner first; none twice


def test_a_step_iterator_held_part_way_is_cleared_by_the_frame_loop(stepping):
    stepping(0)
    held = iter(stepping(1))
    next(held)
    assert kiln.clock.step_time == 0.0  # the step's body, as far as Kiln can tell
    _state.run_frame_hooks()  # after App.update
    assert kiln.clock.step_time is None
    del held


def test_a_step_hook_that_raises_is_warned_about_and_removed(stepping):
    def boom():
        raise ValueError("boom")

    _state.step_hooks.append(boom)
    stepping(0)
    with pytest.warns(RuntimeWarning, match="step hook .*boom.* was removed") as caught:
        for _ in stepping(1):
            pass
    assert boom not in _state.step_hooks
    assert caught[0].filename == __file__  # the warning points at the step loop


@pytest.mark.gpu
def test_fixed_steps_in_the_setup_of_the_next_run_starts_fresh():
    # A one-frame run ends with its frame-0 result still stored. The next run's frame 0 is
    # also frame 0, so setup must not be handed that result back.
    seen = []

    class Update(kiln.App):
        def update(self):
            seen.append(kiln.clock.fixed_steps(60))

    class Setup(kiln.App):
        def setup(self):
            seen.append(kiln.clock.fixed_steps(60))

    render_frames(Update(), frames=1)
    render_frames(Setup(), frames=1)
    left_over, fresh = seen
    assert fresh is not left_over
    assert (fresh.rate, fresh.count) == (60, 0)


def test_a_step_hook_runs_for_the_step_a_break_leaves(stepping):
    hooked = []
    _state.step_hooks.append(lambda: hooked.append(kiln.clock.step_time))
    stepping(0)
    for _ in stepping(1):
        break
    assert hooked == [0 / 60]
