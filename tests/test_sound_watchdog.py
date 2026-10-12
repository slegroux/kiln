"""The device-loss watchdog, driven tick by tick against a fake PortAudio (no device, CI).

``_engine._tick(now)`` is one look of the watchdog thread; the tests call it with chosen
times instead of waiting, and the fake stands in for the ctypes library.
"""

import threading
import time
import types

import pytest

from kiln.sound import _engine, _shared
from kiln.sound._shared import H_CALLS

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
    assert "abort" not in fake.calls  # a stream that already stopped is not aborted (L13)
