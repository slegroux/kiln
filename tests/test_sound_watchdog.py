"""The device-loss watchdog, driven tick by tick against a fake PortAudio (no device, CI).

``_engine._tick(now)`` is one look of the watchdog thread; the tests call it with chosen
times instead of waiting, and the fake stands in for the ctypes library. The last tests
stop streams whose PortAudio stop hangs, fails, or has to be aborted.
"""

import subprocess
import sys
import textwrap
import threading
import time
import types
import warnings

import numpy as np
import pytest

from kiln.sound import _engine, _shared
from kiln.sound._shared import H_CALLS
from kiln.sound.effects import master
from kiln.sound.offline import render
from kiln.sound.stream import OFFLINE_ENV, SoundStream, _ensure_output

SETTINGS = (48000, 256, 2, 0)


class FakePortAudio:
    """The PortAudio calls the engine makes, with devices and failures to order."""

    def __init__(self):
        self.devices = ["Fake Out"]
        self.init_failures = 0
        self.initialised = True
        self.active: dict[int, bool] = {}
        self.opened = 0
        self.calls: list[str] = []

    def Pa_Initialize(self):  # noqa: N802 (PortAudio's C names)
        self.calls.append("init")
        if self.init_failures:
            self.init_failures -= 1
            return -10000
        self.initialised = True
        return 0

    def Pa_Terminate(self):  # noqa: N802 (PortAudio's C names)
        self.calls.append("terminate")
        self.initialised = False
        return 0

    def Pa_GetErrorText(self, err):  # noqa: N802 (PortAudio's C names)
        return b"fake failure"

    def Pa_GetDeviceCount(self):  # noqa: N802 (PortAudio's C names)
        return len(self.devices)

    def Pa_GetDefaultOutputDevice(self):  # noqa: N802 (PortAudio's C names)
        return 0 if self.devices else -1

    def Pa_GetDeviceInfo(self, index):  # noqa: N802 (PortAudio's C names)
        info = types.SimpleNamespace(
            name=self.devices[index].encode(),
            max_output_channels=2,
            max_input_channels=0,
            default_low_output_latency=0.01,
            default_low_input_latency=0.01,
        )
        return types.SimpleNamespace(contents=info)

    def Pa_OpenStream(self, stream, *args):  # noqa: N802 (PortAudio's C names)
        if not self.initialised:
            return -10000
        self.opened += 1
        stream._obj.value = self.opened
        return 0

    def Pa_StartStream(self, stream):  # noqa: N802 (PortAudio's C names)
        self.active[stream.value] = True
        return 0

    def Pa_StopStream(self, stream):  # noqa: N802 (PortAudio's C names)
        self.active[stream.value] = False
        return 0

    def Pa_AbortStream(self, stream):  # noqa: N802 (PortAudio's C names)
        self.calls.append("abort")
        self.active[stream.value] = False
        return 0

    def Pa_CloseStream(self, stream):  # noqa: N802 (PortAudio's C names)
        self.active.pop(stream.value, None)
        return 0

    def Pa_IsStreamActive(self, stream):  # noqa: N802 (PortAudio's C names)
        return 1 if self.active.get(stream.value) else 0

    def Pa_IsStreamStopped(self, stream):  # noqa: N802 (PortAudio's C names)
        return 0 if self.active.get(stream.value) else 1

    def Pa_GetStreamTime(self, stream):  # noqa: N802 (PortAudio's C names)
        return 0.0

    def lose_device(self):
        """The stream stops calling back, as when its device goes away."""
        for stream in self.active:
            self.active[stream] = False


@pytest.fixture
def fake(monkeypatch):
    _engine.close()  # no real stream while the fake stands in
    pa = FakePortAudio()
    monkeypatch.setattr(_engine, "_pa", pa)
    monkeypatch.setattr(_engine, "_pa_ready", True)
    monkeypatch.setattr(_engine, "_start_watchdog", lambda: None)  # the test is the watchdog
    monkeypatch.setattr(_engine, "_stuck", [])  # streams a test gives up stay in the test
    calls = _shared.block[H_CALLS]
    yield pa
    _engine.close()
    _shared.block[H_CALLS] = calls


@pytest.fixture
def lost(fake):
    """A stream whose device is gone, after a reopen that failed once (PortAudio didn't start)."""
    _engine.open_stream(*SETTINGS, None)
    fake.lose_device()
    fake.init_failures = 1
    with pytest.warns(RuntimeWarning) as caught:
        _engine._tick(100.0)
    assert [str(w.message).split(" (")[0].split(";")[0] for w in caught] == [
        "audio device 'Fake Out' stopped",
        "could not reopen the audio stream",
    ]
    assert not _engine.is_open() and not _engine._pa_ready
    return fake


def test_a_failed_reinitialisation_is_retried_with_backoff(lost):
    assert _engine.is_running()  # still wanted
    _engine._tick(100.5)  # within the back-off: no retry
    assert lost.calls.count("init") == 1
    _engine._tick(101.1)
    assert _engine.is_open() and lost.initialised
    assert lost.calls.count("terminate") == 1  # not terminated twice


def test_the_backoff_doubles_up_to_its_cap(fake):
    _engine.open_stream(*SETTINGS, None)
    fake.lose_device()
    fake.init_failures = 100
    now, retries = 100.0, []
    with pytest.warns(RuntimeWarning):
        for _ in range(400):
            before = fake.calls.count("init")
            _engine._tick(now)
            if fake.calls.count("init") > before:
                retries.append(now)
            now += 0.25
    gaps = [round(b - a, 2) for a, b in zip(retries, retries[1:], strict=False)]
    assert gaps[:5] == [1.0, 2.0, 4.0, 8.0, 10.0] and set(gaps[4:]) == {10.0}


class FakeQuit:
    """The watchdog's quit event: records each wait, and quits after ``looks`` of them."""

    def __init__(self, looks: int):
        self.looks = looks
        self.waits: list[float] = []

    def wait(self, timeout: float) -> bool:
        self.waits.append(timeout)
        return len(self.waits) > self.looks


def test_monitoring_errors_are_warned_once_and_backed_off(monkeypatch):
    # The first five looks raise (a PortAudio call failing), the next two succeed.
    looks = []

    def tick(now):
        looks.append(now)
        if len(looks) <= 5:
            raise RuntimeError("PortAudio blew up")

    quit_event = FakeQuit(looks=7)
    monkeypatch.setattr(_engine, "_tick", tick)
    monkeypatch.setattr(_engine, "_quit", quit_event)
    with pytest.warns(RuntimeWarning, match="watchdog could not check") as caught:
        _engine._watch()  # returns when the fake quits: it survived every error
    assert len(caught) == 1  # once per run of failures, not every look
    assert len(looks) == 7
    w, lost = _engine.WATCH_S, _engine.LOST_S
    # Backed off after each failure (1, 2, 4, 8 s, capped), then every WATCH_S again.
    assert quit_event.waits == [w, lost, 2 * lost, 4 * lost, 8 * lost, 10.0, w, w]


def test_the_real_watchdog_thread_reopens_a_lost_stream(monkeypatch):
    # No stand-in for the thread: open_stream starts it, it takes the engine lock, sees
    # the lost device, reopens, and stops when asked.
    _engine.close()
    pa = FakePortAudio()
    monkeypatch.setattr(_engine, "_pa", pa)
    monkeypatch.setattr(_engine, "_pa_ready", True)
    monkeypatch.setattr(_engine, "WATCH_S", 0.01)
    monkeypatch.setattr(_engine, "_watchdog", None)
    monkeypatch.setattr(_engine, "_quit", threading.Event())
    calls = _shared.block[H_CALLS]
    thread = None
    try:
        with pytest.warns(RuntimeWarning, match="stopped"):
            _engine.open_stream(*SETTINGS, None)
            thread = _engine._watchdog
            assert thread is not None and thread.is_alive()
            pa.lose_device()
            deadline = time.monotonic() + 5.0
            while pa.opened < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert pa.opened == 2 and _engine.is_open()
        _engine.close()
        time.sleep(0.05)  # a few more looks: nothing is reopened after close()
    finally:
        _engine._quit.set()
        if thread is not None:
            thread.join(timeout=2)
        _engine.close()
        _shared.block[H_CALLS] = calls
    assert not thread.is_alive()
    assert pa.opened == 2


def test_close_during_a_reopen_stops_it_for_good(lost):
    _engine.close()
    assert not _engine.is_running()
    _engine._tick(200.0)
    assert not _engine.is_open() and lost.opened == 1


def test_start_during_a_reopen_keeps_it_going(lost):
    _engine.start()
    assert _engine.is_running()
    _engine._tick(200.0)
    assert _engine.is_open()


def test_a_failed_start_in_open_closes_the_stream_and_keeps_no_state(fake):
    closed = []
    fake.Pa_StartStream = lambda stream: -9999
    fake.Pa_CloseStream = lambda stream: closed.append(stream.value) or 0
    with pytest.raises(RuntimeError, match="Pa_StartStream failed"):
        _engine.open_stream(*SETTINGS, None)
    assert closed == [1]
    assert _engine._stream is None and _engine._stream_block is None
    assert not _engine.is_open() and not _engine.is_running()
    assert _engine._settings is None and not _engine._wanted


def test_a_failed_open_leaves_nothing_to_reopen(lost):
    with pytest.raises(ValueError, match="no audio device matching"):
        _engine.open_stream(*SETTINGS, "no such device")
    assert not _engine.is_running() and _engine._settings is None
    _engine._tick(200.0)
    assert not _engine.is_open()


def test_a_stream_that_renders_nothing_is_reopened(fake):
    _engine.open_stream(*SETTINGS, None)
    block = _shared.block
    _engine._tick(10.0)
    _engine._tick(12.0)  # no first buffer yet, but within START_GRACE_S
    assert fake.opened == 1
    with pytest.warns(RuntimeWarning, match="stopped"):
        _engine._tick(13.1)  # still nothing after the grace: lost
    assert fake.opened == 2
    block[H_CALLS] = 5.0  # buffers come in ...
    _engine._tick(20.0)
    _engine._tick(20.5)
    assert fake.opened == 2
    with pytest.warns(RuntimeWarning, match="stopped"):
        _engine._tick(21.1)  # ... then stop for LOST_S
    assert fake.opened == 3
    assert "abort" in fake.calls  # it was still running: aborted


def test_a_vanished_device_falls_back_to_the_default(fake):
    _engine.open_stream(*SETTINGS, "Fake Out")
    fake.lose_device()
    fake.devices = ["Speakers"]
    with pytest.warns(RuntimeWarning, match="stopped"):
        _engine._tick(100.0)
    assert _engine.is_open() and _engine.device_name() == "Speakers"
    assert "abort" not in fake.calls  # a stream that already stopped is not aborted


class HangingPortAudio(FakePortAudio):
    """A PortAudio whose stop (and, if asked, abort) blocks until ``release`` is set.

    ``abort_releases``: an abort ends the pending stop, as CoreAudio's does. Either way
    the abort itself returns at once unless ``abort_hangs``.
    """

    def __init__(self, abort_releases=False, abort_hangs=False, stop_error=0):
        super().__init__()
        self.release = threading.Event()
        self.abort_releases = abort_releases
        self.abort_hangs = abort_hangs
        self.stop_error = stop_error
        self.stop_hangs = True

    def Pa_StopStream(self, stream):  # noqa: N802 (PortAudio's C names)
        self.calls.append("stop")
        if self.stop_error:
            return self.stop_error
        if self.stop_hangs:
            self.release.wait(30.0)
        return super().Pa_StopStream(stream)

    def Pa_AbortStream(self, stream):  # noqa: N802 (PortAudio's C names)
        if self.abort_releases:
            self.release.set()
        if self.abort_hangs:
            self.calls.append("abort")
            self.release.wait(30.0)
            return 0
        return super().Pa_AbortStream(stream)

    def Pa_CloseStream(self, stream):  # noqa: N802 (PortAudio's C names)
        self.calls.append("close")
        return super().Pa_CloseStream(stream)


@pytest.fixture
def hanging(fake, monkeypatch):
    """Streams on a HangingPortAudio, with stops given 0.2 s and aborts 0.2 s more."""
    pa = HangingPortAudio()
    monkeypatch.setattr(_engine, "_pa", pa)
    monkeypatch.setattr(_engine, "STOP_S", 0.2)
    monkeypatch.setattr(_engine, "ABORT_S", 0.2)
    yield pa
    pa.release.set()  # let any stop still pending finish, so its thread ends


def stop_in_background():
    """Calls ``_engine.stop()`` on a thread; returns the thread and what it raised or warned."""
    outcome: dict = {}

    def run():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                _engine.stop()
            except Exception as error:  # reported to the test
                outcome["error"] = error
        outcome["warnings"] = [str(w.message) for w in caught]

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, outcome


def test_a_stop_that_hangs_never_holds_the_engine_lock(hanging, monkeypatch):
    monkeypatch.setattr(_engine, "_ABORT_DURING_STOP", False)
    _engine.open_stream(*SETTINGS, None)
    volume = master.volume
    started = time.monotonic()
    thread, outcome = stop_in_background()
    try:
        while "stop" not in hanging.calls:
            time.sleep(0.005)
        # PortAudio is stuck in the stop: the watchdog and the volume carry on meanwhile.
        assert _engine._lock.acquire(timeout=0.1)
        _engine._lock.release()
        _engine._tick(100.0)  # one look of the watchdog: the stream is unwanted, nothing to do
        master.volume = 0.5
        assert master.volume == 0.5
        thread.join(5.0)
    finally:
        master.volume = volume
    assert not thread.is_alive() and time.monotonic() - started < 1.0
    assert "error" not in outcome
    assert outcome["warnings"] == ["the audio stream on 'Fake Out' did not stop; leaving it open"]
    # Given up: no longer the engine's, never closed (its stop may still be running).
    assert not _engine.is_open() and len(_engine._stuck) == 1
    assert "abort" not in hanging.calls and "close" not in hanging.calls


def give_up(hanging, monkeypatch):
    """Opens a stream and stops it; the stop hangs (no abort follows) and is given up."""
    monkeypatch.setattr(_engine, "_ABORT_DURING_STOP", False)
    _engine.open_stream(*SETTINGS, None)
    with pytest.warns(RuntimeWarning, match="did not stop"):
        _engine.stop()
    assert not _engine.is_open() and len(_engine._stuck) == 1


def let_the_stop_return(hanging):
    hanging.release.set()
    for _, _, calls in _engine._stuck:
        for call in calls:
            call.join(5.0)


def test_a_given_up_stop_still_running_keeps_the_engine_busy(hanging, monkeypatch):
    give_up(hanging, monkeypatch)
    # Its callback may still mix on the block: nothing else may use the sound.
    assert _engine.is_running()
    with pytest.raises(RuntimeError, match="device is running"):
        render(0.01)
    with pytest.raises(RuntimeError, match="still stopping"):
        _engine.open_stream(*SETTINGS, None)
    _engine._tick(100.0)
    _engine.close()
    _engine._initialise()  # PortAudio isn't terminated (closing its streams) under the stop
    assert "close" not in hanging.calls and "terminate" not in hanging.calls
    assert hanging.opened == 1


def test_a_given_up_stream_is_closed_once_its_stop_returns(hanging, monkeypatch):
    give_up(hanging, monkeypatch)
    let_the_stop_return(hanging)
    assert not _engine.is_running()
    _engine._tick(100.0)  # the watchdog reaps it
    assert hanging.calls[-1] == "close" and not _engine._stuck
    _engine._initialise()  # and PortAudio can be re-initialised again
    assert hanging.calls[-2:] == ["terminate", "init"]


def test_start_after_a_give_up_reopens_once_the_stop_returns(hanging, monkeypatch):
    give_up(hanging, monkeypatch)
    _engine.start()
    _engine._tick(100.0)
    assert hanging.opened == 1  # not while the old stream may still call back
    let_the_stop_return(hanging)
    _engine._tick(100.25)
    assert hanging.opened == 2 and _engine.is_open() and _engine.is_running()
    assert "close" in hanging.calls and not _engine._stuck


def test_open_stream_after_a_give_up_opens_once_the_stop_returns(hanging, monkeypatch):
    give_up(hanging, monkeypatch)
    let_the_stop_return(hanging)
    _engine.open_stream(*SETTINGS, None)  # reaps the old stream first
    assert hanging.opened == 2 and _engine.is_open() and not _engine._stuck


def test_a_stop_interrupted_while_waiting_is_given_up(hanging, monkeypatch):
    monkeypatch.setattr(_engine, "_ABORT_DURING_STOP", False)
    _engine.open_stream(*SETTINGS, None)

    def interrupted(self, timeout=None):
        raise KeyboardInterrupt

    with monkeypatch.context() as patched:
        patched.setattr(_engine._Call, "join", interrupted)
        with pytest.raises(KeyboardInterrupt):
            _engine.stop()
    # The stop thread is running: the stream is given up, not left marked running.
    assert not _engine.is_open() and len(_engine._stuck) == 1 and _engine.is_running()


def test_a_stop_that_never_started_leaves_the_stream_playing(hanging, monkeypatch):
    _engine.open_stream(*SETTINGS, None)

    def no_thread(self):
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as patched:
        patched.setattr(_engine._Call, "start", no_thread)
        with pytest.raises(RuntimeError, match="can't start new thread"):
            _engine.stop()
    assert _engine.is_open() and _engine._running and not _engine._stuck
    hanging.stop_hangs = False
    _engine.close()
    assert hanging.calls[-2:] == ["stop", "close"]


def test_helper_threads_are_named_by_role(hanging, monkeypatch):
    monkeypatch.setattr(_engine, "_ABORT_DURING_STOP", True)
    hanging.abort_hangs = True
    _engine.open_stream(*SETTINGS, None)
    with pytest.warns(RuntimeWarning, match="did not stop"):
        _engine.stop()
    ((_, _, calls),) = _engine._stuck
    assert [call.name for call in calls] == ["kiln-audio-stop", "kiln-audio-abort"]


def test_a_stop_that_hangs_is_aborted_where_that_is_safe(hanging, monkeypatch):
    monkeypatch.setattr(_engine, "_ABORT_DURING_STOP", True)
    hanging.abort_releases = True  # as with CoreAudio: the abort ends the stop
    _engine.open_stream(*SETTINGS, None)
    started = time.monotonic()
    _engine.stop()
    assert 0.2 <= time.monotonic() - started < 1.0
    assert "abort" in hanging.calls and not _engine._stuck
    assert _engine.is_open() and not _engine.is_running()
    _engine.close()
    assert hanging.calls[-1] == "close" and not _engine.is_open()


def test_a_stop_whose_abort_hangs_too_is_given_up(hanging, monkeypatch):
    monkeypatch.setattr(_engine, "_ABORT_DURING_STOP", True)
    hanging.abort_hangs = True
    _engine.open_stream(*SETTINGS, None)
    started = time.monotonic()
    with pytest.warns(RuntimeWarning, match="did not stop"):
        _engine.close()
    assert time.monotonic() - started < 1.0
    assert "abort" in hanging.calls and "close" not in hanging.calls
    assert not _engine.is_open() and len(_engine._stuck) == 1


def test_terminate_aborts_and_returns_within_a_bound(hanging, monkeypatch):
    monkeypatch.setattr(_engine, "_watchdog", None)
    monkeypatch.setattr(_engine, "_quit", threading.Event())
    _engine.open_stream(*SETTINGS, None)
    _engine._terminate()
    assert "stop" not in hanging.calls  # aborted: nothing is left to drain
    assert hanging.calls[-3:] == ["abort", "close", "terminate"]
    assert _engine._pa is None and not _engine.is_open()


def test_terminate_gives_up_an_abort_that_hangs(hanging, monkeypatch):
    monkeypatch.setattr(_engine, "_watchdog", None)
    monkeypatch.setattr(_engine, "_quit", threading.Event())
    hanging.abort_hangs = True
    _engine.open_stream(*SETTINGS, None)
    started = time.monotonic()
    _engine._terminate()
    assert time.monotonic() - started < 1.0
    assert "close" not in hanging.calls and "terminate" not in hanging.calls
    assert _engine._pa is None and len(_engine._stuck) == 1


def test_a_failed_stop_still_clears_running_and_closes(hanging):
    hanging.stop_error = -9999
    _engine.open_stream(*SETTINGS, None)
    with pytest.raises(RuntimeError, match="Pa_StopStream failed"):
        _engine.stop()
    assert not _engine.is_running() and _engine.is_open()
    _engine.start()
    with pytest.raises(RuntimeError, match="Pa_StopStream failed"):
        _engine.close()
    assert hanging.calls[-2:] == ["stop", "close"]
    assert not _engine.is_open() and not _engine.is_running()


def test_stopping_a_stream_that_ended_itself_is_not_an_error(hanging):
    hanging.stop_error = _engine._PA_STREAM_IS_STOPPED  # the callback returned paAbort
    _engine.open_stream(*SETTINGS, None)
    _engine.close()
    assert hanging.calls[-2:] == ["stop", "close"] and not _engine.is_open()


# --- A reopen stuck in PortAudio, and what the main thread does meanwhile ---------------


def finishes_within(function, seconds: float) -> bool:
    """Runs ``function`` on a daemon thread; True if it returned (or raised) in ``seconds``."""
    thread = threading.Thread(target=lambda: _quietly(function), daemon=True)
    thread.start()
    thread.join(seconds)
    return not thread.is_alive()


def _quietly(function) -> None:
    try:
        function()
    except RuntimeError:  # "no stream is open": the reopen has the stream
        pass


class StuckAbortPortAudio(FakePortAudio):
    """A PortAudio whose streams never stop by themselves, and whose abort blocks."""

    def __init__(self):
        super().__init__()
        self.release = threading.Event()
        self.aborting = threading.Event()

    def Pa_IsStreamStopped(self, stream):  # noqa: N802 (PortAudio's C names)
        return 0  # still running: the watchdog aborts it first

    def Pa_AbortStream(self, stream):  # noqa: N802 (PortAudio's C names)
        self.aborting.set()
        self.release.wait(30.0)  # CoreAudio's stop that never returns
        return super().Pa_AbortStream(stream)


def test_a_reopen_stuck_in_its_abort_never_holds_the_engine(fake, monkeypatch):
    pa = StuckAbortPortAudio()
    monkeypatch.setattr(_engine, "_pa", pa)
    monkeypatch.setattr(_engine, "STOP_S", 0.2)
    monkeypatch.setattr(_engine, "ABORT_S", 0.2)
    _engine.open_stream(*SETTINGS, None)
    pa.lose_device()
    watchdog = threading.Thread(target=_engine._tick, args=(100.0,), daemon=True)
    watchdog.start()
    try:
        assert pa.aborting.wait(5.0)
        assert finishes_within(SoundStream().stop, _engine.STOP_S + _engine.ABORT_S + 0.5)
        assert finishes_within(_engine.stream_time, 0.5)
        watchdog.join(5.0)
        # Given up: no longer the engine's, never closed while its abort may still run.
        assert not watchdog.is_alive() and not _engine.is_open()
        assert len(_engine._stuck) == 1 and _engine._busy()
    finally:
        pa.release.set()
        watchdog.join(5.0)
        for _, _, calls in _engine._stuck:
            for call in calls:
                call.join(5.0)
    _engine._tick(200.0)  # the abort returned: the stream is closed, and nothing reopens
    assert not _engine._stuck and not pa.active and pa.opened == 1


class SlowInitPortAudio(FakePortAudio):
    """A PortAudio whose initialisation blocks until ``release`` is set."""

    def __init__(self):
        super().__init__()
        self.release = threading.Event()
        self.initialising = threading.Event()

    def Pa_Initialize(self):  # noqa: N802 (PortAudio's C names)
        self.initialising.set()
        self.release.wait(30.0)  # 50 to 200 ms in life, held here
        return super().Pa_Initialize()


def test_an_instrument_made_during_a_reopen_keeps_the_users_stream(fake, monkeypatch):
    pa = SlowInitPortAudio()
    monkeypatch.setattr(_engine, "_pa", pa)
    monkeypatch.delenv(OFFLINE_ENV, raising=False)  # the fake stands in for the device
    _engine.open_stream(96000, 128, 2, 0, "Fake Out")
    pa.lose_device()
    watchdog = threading.Thread(target=_engine._tick, args=(100.0,), daemon=True)
    made = threading.Thread(target=_ensure_output, daemon=True)  # what Synth() does
    try:
        with pytest.warns(RuntimeWarning, match="reopening"):
            watchdog.start()
            assert pa.initialising.wait(5.0)
            made.start()
            made.join(1.0)
            pa.release.set()
            watchdog.join(5.0)
            made.join(5.0)
        assert not watchdog.is_alive() and not made.is_alive()
        assert _engine._settings == (96000, 128, 2, 0, "Fake Out")
        assert _engine.is_open() and pa.opened == 2  # reopened once, nothing else opened
    finally:
        pa.release.set()
        _engine.close()
        _shared.apply_settings(48000, 256, 2, 0)


def drained():
    """Closes the stream and renders offline until the queue is empty, a few tries at most."""
    _engine.close()
    block = _shared.block
    for _ in range(40):
        if block[_shared.H_EV_READ] == block[_shared.H_EV_WRITE]:
            return True
        render(0.1)  # EVENT_BUDGET events a buffer
    return False


def fill(synth):
    """Queues notes until the queue is full; the next ``note_on`` finds it so."""
    block = _shared.block
    for _ in range(_shared.EVENT_CAP - int(block[_shared.H_EV_WRITE] - block[_shared.H_EV_READ])):
        synth.note_on(220.0)


def test_a_full_queue_while_the_stream_reopens_drops_the_note_instead_of_blocking(lost):
    import kiln

    synth = kiln.Synth()
    block = _shared.block
    fill(synth)  # nothing drains: the device is gone
    dropped = block[_shared.H_QUEUE_DROPPED]
    with pytest.warns(RuntimeWarning, match="audio thread is .* behind") as caught:
        begun = time.perf_counter()
        synth.note_on(220.0)  # the 4097th
        took = time.perf_counter() - begun
        synth.note_on(220.0)
        synth.note_on(220.0)
    assert took < 0.1  # it waited up to a second, then raised, before
    assert len(caught) == 1  # one warning for the outage, not one per note
    assert block[_shared.H_QUEUE_DROPPED] - dropped == 3
    assert drained()


def fill_with_settings(synth):
    """Fills the queue with control changes, which cost the renderer nothing to drain."""
    block = _shared.block
    control, _ = synth._checked_control("volume", 0.5)
    for _ in range(_shared.EVENT_CAP - int(block[_shared.H_EV_WRITE] - block[_shared.H_EV_READ])):
        synth._push(_shared.EV_CONTROL, float(control.index), 0.5, 0.0)


def test_each_outage_warns_once_at_the_callers_line_under_the_default_filter(lost):
    import kiln

    synth = kiln.Synth()
    shown = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")  # once per source location, as a user's run has it
        for outage in range(2):
            if outage:  # the stream is back, then lost again
                _engine.open_stream(*SETTINGS, None)
            fill_with_settings(synth)
            synth.note_on(220.0)
            synth.note_on(220.0)  # the same outage: no second warning
            shown.append(len(caught))
            assert drained()
    assert shown == [1, 2]
    assert {w.filename for w in caught} == {__file__}  # this line, not a Kiln module's


def test_releasing_a_dropped_note_by_its_id_leaves_the_other_held_notes_sounding(lost):
    import numpy as np

    import kiln

    synth = kiln.Synth()
    block = _shared.block
    held = synth._note_on_at(0.0, 330.0, 1.0)
    assert held > 0.0
    control, _ = synth._checked_control("volume", 0.5)
    room = _shared.EVENT_CAP - int(block[_shared.H_EV_WRITE] - block[_shared.H_EV_READ])
    for _ in range(room):  # filled with settings, so that only the 330 Hz note sounds
        synth._push(_shared.EV_CONTROL, float(control.index), 0.5, 0.0)
    with pytest.warns(RuntimeWarning, match="behind"):
        dropped = synth._note_on_at(0.0, 220.0, 1.0)
    assert dropped not in (0.0, held)
    assert drained()  # the device is back: the 330 Hz note sounds
    voices = block[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(_shared.MAX_VOICES, -1)

    def gated():
        mine = (voices[:, _shared.V_ACTIVE] == 1.0) & (voices[:, _shared.V_GEN] == synth._gen)
        return np.flatnonzero(mine & (voices[:, _shared.V_GATE] > 0.0)).size

    assert gated() == 1
    before = block[_shared.H_EV_WRITE]
    synth._note_off_at(0.0, None, dropped)  # what a MIDI input's close does with its held ids
    assert block[_shared.H_EV_WRITE] == before  # it queued nothing: the note never sounded
    render(0.05)
    assert gated() == 1
    synth.note_off()
    render(0.05)


def test_the_streams_stats_count_an_underflow_the_callback_was_told_of(fake):
    import ctypes

    _engine.open_stream(*SETTINGS, None)
    stats = SoundStream().stats
    assert stats.underruns == 0  # a stream's own count: zero when it opens
    samples = np.zeros(1, dtype=np.float32)
    times = np.zeros(3, dtype=np.float64)
    floats, doubles = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)
    for flags in (_engine._PA_OUTPUT_UNDERFLOW, 0):  # PortAudio's flag, then a clean buffer
        _engine._callback.ctypes(
            samples.ctypes.data_as(floats),
            samples.ctypes.data_as(floats),
            0,
            times.ctypes.data_as(doubles),
            flags,
            _shared.block.ctypes.data_as(doubles),
        )
    after = SoundStream().stats
    assert after.underruns == 1
    assert after.buffers == stats.buffers + 2
    assert (after.steals, after.queue_dropped) == (stats.steals, stats.queue_dropped)
    with pytest.raises(AttributeError):
        after.underruns = 0  # a frozen snapshot, not the live counter


def test_a_stuck_stream_never_frees_the_shared_block_at_exit():
    # A stream given up in its stop may call back into the block while the interpreter
    # clears the modules; a weakref kept in a parked thread's frame sees it freed.
    code = textwrap.dedent(
        """
        import os, threading, weakref
        from kiln.sound import _shared

        def park(ref):
            threading.Event().wait()

        ref = weakref.ref(_shared.block, lambda r, write=os.write: write(2, b"FREED\\n"))
        threading.Thread(target=park, args=(ref,), daemon=True).start()
        """
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=120)
    assert done.returncode == 0, done.stderr.decode()
    assert b"FREED" not in done.stderr


# --- A device with fewer output channels than asked (AirPods in hands-free mode) --------


class MonoPortAudio(FakePortAudio):
    """One output channel; asking for more fails as PortAudio does."""

    def Pa_GetDeviceInfo(self, index):  # noqa: N802 (PortAudio's C names)
        info = super().Pa_GetDeviceInfo(index)
        info.contents.max_output_channels = 1
        return info

    def Pa_OpenStream(self, stream, inp, out, *args):  # noqa: N802 (PortAudio's C names)
        self.calls.append(f"open {out._obj.channel_count}")
        if out._obj.channel_count > 1:
            return _engine._PA_INVALID_CHANNEL_COUNT
        return super().Pa_OpenStream(stream, inp, out, *args)


def test_a_mono_device_opens_in_mono_and_plays_the_mid(monkeypatch, capsys):
    import numpy as np

    import kiln
    from kiln.sound._kernel import mix

    _engine.close()
    pa = MonoPortAudio()
    monkeypatch.setattr(_engine, "_pa", pa)
    monkeypatch.setattr(_engine, "_pa_ready", True)
    monkeypatch.setattr(_engine, "_start_watchdog", lambda: None)
    monkeypatch.setattr(_engine, "_stuck", [])
    synth = kiln.Synth()
    try:
        _engine.open_stream(*SETTINGS, None)
        assert pa.calls == ["open 2", "open 1"]
        assert _engine.is_open() and _shared.block[_shared.H_OUT_CH] == 1.0
        notice = capsys.readouterr().out.strip().splitlines()
        assert notice == ["kiln: 'Fake Out' has 1 output channel(s); playing the mix in mono"]
        _engine.close()
        # The callback's mix on the mono layout: (L + R) / 2 of the stereo one.
        synth.pan = 0.6  # left and right differ
        synth.note_on(220.0)
        mono = _shared.block.copy()
        stereo = _shared.block.copy()
        stereo[_shared.H_OUT_CH] = 2.0
        empty = np.zeros(0, dtype=np.float32)
        out1 = np.zeros(256, dtype=np.float32)
        out2 = np.zeros(512, dtype=np.float32)
        assert mix(mono, out1, empty, 256, 0.0, 0.0) and mix(stereo, out2, empty, 256, 0.0, 0.0)
        left, right = out2[0::2].astype(np.float64), out2[1::2].astype(np.float64)
        assert np.abs(left - right).max() > 1e-3 and np.abs(out1).max() > 1e-3
        assert np.abs(out1 - 0.5 * (left + right)).max() < 1e-7
    finally:
        synth.note_off()
        _engine.close()
        _shared.apply_settings(48000, 256, 2, 0)


@pytest.mark.parametrize(
    ("err", "asked", "device_max", "retry"),
    [
        (_engine._PA_INVALID_CHANNEL_COUNT, 2, 1, 1),  # a mono device
        (_engine._PA_INVALID_CHANNEL_COUNT, 2, 0, 1),  # one that reports none: at least 1
        (_engine._PA_INVALID_CHANNEL_COUNT, 8, 2, 2),
        (_engine._PA_INVALID_CHANNEL_COUNT, 2, 2, 0),  # not the output's fault: no retry
        (-10000, 2, 1, 0),  # another error
        (0, 2, 1, 0),  # opened
    ],
)
def test_only_too_many_output_channels_retries_with_the_devices_own(err, asked, device_max, retry):
    assert _engine._fallback_channels(err, asked, device_max) == retry


def test_a_failed_retry_keeps_the_channels_asked_for(monkeypatch):
    class Refusing(MonoPortAudio):
        def Pa_OpenStream(self, stream, inp, out, *args):  # noqa: N802 (PortAudio's C names)
            self.calls.append(f"open {out._obj.channel_count}")
            return _engine._PA_INVALID_CHANNEL_COUNT

    _engine.close()
    pa = Refusing()
    monkeypatch.setattr(_engine, "_pa", pa)
    monkeypatch.setattr(_engine, "_pa_ready", True)
    monkeypatch.setattr(_engine, "_start_watchdog", lambda: None)
    monkeypatch.setattr(_engine, "_stuck", [])
    try:
        with pytest.raises(RuntimeError, match="Pa_OpenStream"):
            _engine.open_stream(*SETTINGS, None)
        assert pa.calls == ["open 2", "open 1"]
        assert not _engine.is_open() and _shared.block[_shared.H_OUT_CH] == 2.0
    finally:
        _engine.close()
        _shared.apply_settings(48000, 256, 2, 0)
