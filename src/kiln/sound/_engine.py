# pyright: reportOptionalMemberAccess=false, reportOptionalSubscript=false
# Typing debt: the PortAudio library and stream are None until the engine opens;
# the code reads them only once they are set.
"""The real-time engine: PortAudio, called through ctypes, with a compiled callback.

The callback is a Numba ``@cfunc`` whose address goes straight to
``Pa_OpenStream``, so the audio thread never takes the GIL: a busy ``draw()``
cannot make it miss a buffer. It wraps PortAudio's pointers in arrays and
calls ``_kernel.mix`` on the shared block. PortAudio itself is the library
bundled in the sounddevice wheel (``_sounddevice_data``), or on Linux, where
sounddevice bundles none, the system's libportaudio. The sounddevice module
is never imported, so only one copy of PortAudio is ever initialised.

There is one stream per process. ``open`` replaces any stream already open.
Importing this module compiles the callback (from Numba's on-disk cache when
it is warm). Before opening, ``open_stream`` runs the compiled callback once
on a copy of the block and refuses a callback built for another layout (see
``H_LAYOUT`` in ``_shared``).

Device loss: PortAudio never says that a device went away (headphones pulled,
a Bluetooth speaker switched off); the stream just stops calling back. A
watchdog thread on the Python side checks the kernel's buffer count every
``WATCH_S``. When a running stream has rendered nothing for ``LOST_S``, or
PortAudio reports it inactive, the watchdog closes it, re-initialises PortAudio
(its device list is a snapshot taken at initialisation) and opens the same
settings again, on the default device if the one asked for is gone. A failed
reopen is retried with a back-off (1 s doubling to 10 s); the watchdog survives
any error. ``close`` (or ``stop``) means the user wants no stream, so nothing is
reopened after it. The shared block lives on, so instruments and held notes carry
on where they were. The audio thread itself is never touched.

Stopping never hangs the engine. ``Pa_StopStream`` is a blocking C call that once
took 15 minutes on a loaded machine, so it runs on a thread of its own, outside
``_lock`` (see ``_halt``): the watchdog and the main thread carry on meanwhile. A
stop still running after ``STOP_S`` is aborted where the host API allows it, and a
stream that still hasn't stopped after ``ABORT_S`` more is given up, with a warning.
A given-up stream is never closed while its stop runs, and PortAudio is not
terminated meanwhile. Its callback may still mix on the shared block, so the engine
counts as running (``is_running``) and opens no other stream until the stop
returns; then the watchdog closes it (``_reap_stuck``).
"""

import atexit
import ctypes
import sys
import threading
import time
import warnings

import numpy as np
from numba import cfunc, types
from numba.np.numpy_support import carray

from kiln.sound import _portaudio as _portaudio_lib
from kiln.sound import _shared
from kiln.sound._kernel import mix
from kiln.sound._portaudio import StreamParameters as _StreamParameters
from kiln.sound._portaudio import check as _check
from kiln.sound._shared import (
    BLOCK_LEN,
    H_CALLS,
    H_IN_CH,
    H_LAYOUT,
    H_OUT_CH,
    H_UNDERFLOWS,
    LAYOUT_ID,
)

WATCH_S = 0.25  # how often the watchdog looks at the stream
LOST_S = 1.0  # a running stream that renders nothing for this long has lost its device
START_GRACE_S = 3.0  # a stream gets this long for its first buffer (Bluetooth starts slowly)
MAX_BACKOFF_S = 10.0  # failed reopens are retried after LOST_S, doubling up to this
ABORT_S = 1.0  # an abort gets this long before the stream is given up

_PA_FLOAT32 = 0x1
_PA_CLIP_OFF = 0x1
_PA_OUTPUT_UNDERFLOW = 0x4
_PA_ABORT = 2
_PA_INVALID_CHANNEL_COUNT = -9998  # paInvalidChannelCount: more channels than the device has
_PA_STREAM_IS_STOPPED = -9983  # paStreamIsStopped: the callback ended the stream itself
# Pa_AbortStream on a stream whose Pa_StopStream is still running, from another thread.
# PortAudio's API isn't thread-safe; it is harmless with CoreAudio only, where both run
# the same AudioOutputUnitStop and wait. ALSA would join the callback thread twice and
# WASAPI close its handles twice, both undefined behaviour. Elsewhere the stop is given up.
_ABORT_DURING_STOP = sys.platform == "darwin"
# A stop gets this long before the stream is aborted, or, where no abort can follow, given
# up: longer then, so that a slow stop isn't given up (its device list frozen until it ends).
STOP_S = 1.0 if _ABORT_DURING_STOP else 4.0

_SIG = types.int32(
    types.CPointer(types.float32),  # input
    types.CPointer(types.float32),  # output
    types.uint64,  # frameCount
    types.CPointer(types.float64),  # PaStreamCallbackTimeInfo: adc, current, dac
    types.uint64,  # statusFlags
    types.CPointer(types.float64),  # userData: the shared block
)


@cfunc(_SIG, nopython=True, cache=True)  # pyright: ignore[reportCallIssue]  (numba's stub)
def _callback(inp, out, frames, time_info, flags, user):
    block = carray(user, (BLOCK_LEN,))
    if block[H_LAYOUT] != LAYOUT_ID:
        return _PA_ABORT  # built for another layout: touch nothing (open_stream checks first)
    times = carray(time_info, (3,))
    n = int(frames)
    o = carray(out, (n * int(block[H_OUT_CH]),))
    # PortAudio may pass a NULL input pointer: then the kernel sees an empty input.
    n_in = n * int(block[H_IN_CH])
    if carray(inp, (1,)).ctypes.data == 0:
        n_in = 0
    i = carray(inp, (n_in,))
    if flags & _PA_OUTPUT_UNDERFLOW:
        block[H_UNDERFLOWS] += 1.0
    if not mix(block, o, i, n, times[1], times[2]):
        return _PA_ABORT
    return 0  # paContinue


def _check_compiled() -> None:
    """Raises RuntimeError unless the compiled callback matches the block's layout stamp.

    Runs the callback for zero frames on a copy of the block, so nothing is played or changed.
    """
    probe = _shared.block.copy()
    samples = np.zeros(1, dtype=np.float32)
    times = np.zeros(3, dtype=np.float64)
    floats = ctypes.POINTER(ctypes.c_float)
    doubles = ctypes.POINTER(ctypes.c_double)
    status = _callback.ctypes(
        samples.ctypes.data_as(floats),
        samples.ctypes.data_as(floats),
        0,
        times.ctypes.data_as(doubles),
        0,
        probe.ctypes.data_as(doubles),
    )
    if status != 0:
        raise RuntimeError(_shared.STALE_MESSAGE)


_pa = None
_pa_ready = False  # PortAudio is initialised (a failed re-initialisation leaves it not)
_stream = None  # ctypes.c_void_p while a stream is open
_stream_block = None  # the exact array PortAudio was handed, kept alive while the stream is open
_running = False
_settings: tuple | None = None  # the last open_stream arguments, reopened after a device loss
_wanted = False  # the stream should be running: the watchdog reopens it if it stops by itself
_device_name = ""
device_losses = 0  # streams reopened by the watchdog since import
_lock = threading.RLock()  # the main thread and the watchdog; never the audio thread
# Serialises opening, starting, stopping, closing and the watchdog's reopen (which takes it
# without waiting, see _recover). A stop holds it, but not _lock, while PortAudio stops the
# stream: nobody starts, closes or stops the stream under it, and nobody waits longer than
# STOP_S + ABORT_S. Every change to _settings holds it.
_op_lock = threading.RLock()
# Given-up streams: (stream, block, the _Call threads still on it). Closed once those end;
# meanwhile the engine is busy and PortAudio is never terminated.
_stuck: list = []
_watchdog = None
_quit = threading.Event()
# Watchdog state, touched under _lock: the buffer count last seen and when it changed,
# and when to retry a failed reopen.
_seen_calls = -1.0
_seen_at = 0.0
_retry_at = 0.0
_backoff = LOST_S
_failing = False  # a reopen failed: warned once, quiet until one succeeds


def _portaudio():
    """The initialised PortAudio library, loaded once (on a thread, if preloaded)."""
    global _pa, _pa_ready
    if _pa is None:
        _pa = _portaudio_lib.take()
        _pa_ready = True
        atexit.register(_terminate)
    return _pa


def _find_device(pa, device, output: bool) -> int:
    """Resolves ``device`` (None, an index, or part of a name) to a PortAudio index."""
    if device is None:
        index = pa.Pa_GetDefaultOutputDevice() if output else pa.Pa_GetDefaultInputDevice()
        if index < 0:
            raise RuntimeError(f"no default {'output' if output else 'input'} audio device")
        return index
    count = pa.Pa_GetDeviceCount()
    if isinstance(device, int):
        if not 0 <= device < count:
            raise ValueError(f"no audio device {device}; there are {count}")
        return device
    names = []
    for index in range(count):
        info = pa.Pa_GetDeviceInfo(index).contents
        name = info.name.decode(errors="replace")
        names.append(name)
        channels = info.max_output_channels if output else info.max_input_channels
        if device.lower() in name.lower() and channels > 0:
            return index
    raise ValueError(f"no audio device matching {device!r}; devices: {names}")


def _params(pa, index: int, channels: int, output: bool) -> _StreamParameters:
    info = pa.Pa_GetDeviceInfo(index).contents
    latency = info.default_low_output_latency if output else info.default_low_input_latency
    return _StreamParameters(index, channels, _PA_FLOAT32, latency, None)


def open_stream(
    sample_rate: int,
    buffer_size: int,
    output_channels: int,
    input_channels: int,
    device,
) -> None:
    """Opens and starts the stream, replacing any stream already open.

    The watchdog keeps it open only once it has opened: a failure leaves no stream and
    nothing to reopen.
    """
    _shared.check_settings(sample_rate, buffer_size, output_channels, input_channels)
    _check_compiled()
    global _settings, _wanted
    with _op_lock:
        close()  # outside _lock: a stop waits on PortAudio
        with _lock:
            _reap_stuck()
            if _busy():
                raise RuntimeError(
                    "the last audio stream is still stopping (PortAudio is stuck);"
                    " no other stream can open on the sound until it has"
                )
            pa = _portaudio()
            if not _pa_ready:  # the watchdog's last re-initialisation failed
                _initialise()
            _open(pa, sample_rate, buffer_size, output_channels, input_channels, device)
            _settings = (sample_rate, buffer_size, output_channels, input_channels, device)
            _wanted = True
            _watch_reset(time.monotonic())
            _start_watchdog()


def _open(pa, sample_rate, buffer_size, output_channels, input_channels, device) -> None:
    out_index = _find_device(pa, device, True)
    out_params = _params(pa, out_index, output_channels, True)
    in_params = None
    if input_channels > 0:
        in_params = _params(pa, _find_device(pa, device, False), input_channels, False)
    block = _shared.block
    block[H_UNDERFLOWS] = 0.0
    stream = ctypes.c_void_p()

    def attempt(channels: int) -> int:
        out_params.channel_count = channels
        _shared.apply_settings(sample_rate, buffer_size, channels, input_channels)
        return pa.Pa_OpenStream(
            ctypes.byref(stream),
            ctypes.byref(in_params) if in_params else None,
            ctypes.byref(out_params),
            float(sample_rate),
            buffer_size,
            _PA_CLIP_OFF,
            ctypes.c_void_p(_callback.address),
            ctypes.c_void_p(block.ctypes.data),
        )

    err = attempt(output_channels)
    info = pa.Pa_GetDeviceInfo(out_index).contents
    name = info.name.decode(errors="replace")
    channels = _fallback_channels(err, output_channels, info.max_output_channels)
    if channels:
        # A device with fewer channels (AirPods in hands-free mode have 1): a mono one
        # gets the mix's mid, (L + R) / 2 (the kernel's _output).
        err = attempt(channels)
        if err >= 0:
            print(f"kiln: {name!r} has {channels} output channel(s); playing the mix in mono")
        else:  # nothing opened: the header keeps the count asked for
            _shared.apply_settings(sample_rate, buffer_size, output_channels, input_channels)
    _check(pa, err, "Pa_OpenStream")
    # Started before the module takes it: a failed start leaves no handle behind.
    try:
        block[H_CALLS] = 0.0  # the stream-clock count restarts, as in _start
        _check(pa, pa.Pa_StartStream(stream), "Pa_StartStream")
    except BaseException:
        pa.Pa_CloseStream(stream)  # errors ignored: the start's error is the one raised
        raise
    global _stream, _stream_block, _device_name, _running
    _stream = stream
    _stream_block = block
    _device_name = name
    _running = True


def _fallback_channels(err: int, asked: int, device_max: int) -> int:
    """The output channels to retry with after ``Pa_OpenStream`` returned ``err``, or 0.

    Only an invalid channel count on a device with fewer channels than ``asked`` retries,
    with the device's own count (at least 1).
    """
    channels = max(1, device_max)
    if err != _PA_INVALID_CHANNEL_COUNT or channels >= asked:
        return 0
    return channels


def _start() -> None:
    global _running
    if _stream is not None and not _running:
        # The next buffer restarts the stream-clock count, so buffers rendered offline
        # while the stream was stopped never count as lost or extra.
        _stream_block[H_CALLS] = 0.0
        _check(_pa, _pa.Pa_StartStream(_stream), "Pa_StartStream")
        _running = True


def start() -> None:
    """Starts (or resumes) the stream; one being reopened after a device loss stays wanted."""
    global _wanted
    with _op_lock, _lock:
        _reap_stuck()
        _start()  # after a give-up there is no stream: the watchdog reopens one when it can
        _wanted = _settings is not None
        _watch_reset(time.monotonic())


def stop() -> None:
    """Stops the stream after the buffers already queued have played; it can start again.

    Never hangs: see ``_halt``. A stream that won't stop is given up, with a warning; once
    its stop returns, ``start`` (through the watchdog) opens a new one. A failed stop
    still leaves the stream marked stopped, and raises.
    """
    global _running, _wanted, _stream, _stream_block
    with _op_lock:
        with _lock:  # the snapshot; the stop itself runs without the lock
            _wanted = False
            stream = _stream if _running else None
        if stream is None:
            return
        calls: list[_Call] = []
        err = None
        try:
            err = _halt(stream, True, calls)
        finally:
            with _lock:
                if calls:  # else the stop never started: the stream plays on
                    _running = False
                if calls and err is None:  # not returned, or interrupted: may still be stopping
                    _stuck.append((stream, _stream_block, calls))
                    _stream = None
                    _stream_block = None
        if err is None:
            warnings.warn(
                f"the audio stream on {_device_name!r} did not stop; leaving it open",
                RuntimeWarning,
                stacklevel=2,
            )
        elif err != _PA_STREAM_IS_STOPPED:
            _check(_pa, err, "Pa_StopStream")


def close() -> None:
    """Stops and closes the stream, if one is open; the watchdog then reopens nothing.

    The close is attempted even when the stop fails (that error is raised after it).
    """
    global _stream, _stream_block, _settings, _wanted
    with _op_lock:
        with _lock:
            _wanted = False
            _settings = None
        try:
            stop()
        finally:
            with _lock:
                stream, _stream, _stream_block = _stream, None, None  # None if given up
            if stream is not None:  # stopped: nothing runs under the close
                _check(_pa, _pa.Pa_CloseStream(stream), "Pa_CloseStream")


class _Call(threading.Thread):
    """A PortAudio call on a daemon thread of its own, so the caller can stop waiting."""

    def __init__(self, function, stream, role: str):
        super().__init__(name=f"kiln-audio-{role}", daemon=True)
        self.function = function
        self.stream = stream
        self.result: int | None = None  # None while running, or if the call raised
        self.error: BaseException | None = None
        self.start()

    def run(self) -> None:
        try:
            self.result = self.function(self.stream)
        except BaseException as error:  # kept for the caller, which re-raises it
            self.error = error


def _halt(stream, drain: bool, calls: list) -> int | None:
    """Stops ``stream``, after its queued buffers (``drain``) or at once; never for ever.

    Called without ``_lock``. The stop runs on a thread and gets ``STOP_S``; then, where
    PortAudio allows it (``_ABORT_DURING_STOP``), the stream is aborted, and the stop and
    the abort get ``ABORT_S`` more. Each thread started goes in ``calls``, so a caller
    interrupted here (Ctrl-C in a join) still knows a stop may be running.

    Returns PortAudio's result, or None while either call is still running: the stream
    may still be stopping, so it must not be closed. Raises what the stop raised.
    """
    stopping = _Call(_pa.Pa_StopStream if drain else _pa.Pa_AbortStream, stream, "stop")
    calls.append(stopping)
    stopping.join(STOP_S)
    if drain and stopping.is_alive() and _ABORT_DURING_STOP:
        deadline = time.monotonic() + ABORT_S
        aborting = _Call(_pa.Pa_AbortStream, stream, "abort")
        calls.append(aborting)
        aborting.join(ABORT_S)
        stopping.join(max(0.0, deadline - time.monotonic()))
        if aborting.is_alive():
            return None
    if stopping.is_alive():
        return None
    if stopping.error is not None:
        raise stopping.error
    return stopping.result


def _busy() -> bool:
    """True while a given-up stream's stop (or abort) still runs: it may still call back."""
    # A snapshot: the watchdog's _reap_stuck may remove entries while this iterates.
    return any(call.is_alive() for _, _, calls in tuple(_stuck) for call in calls)


def _reap_stuck() -> None:
    """Closes the given-up streams whose stop has returned at last (under ``_lock``)."""
    if _pa is None:  # terminated at exit
        return
    for entry in list(_stuck):
        stream, _, calls = entry
        if not any(call.is_alive() for call in calls):
            _stuck.remove(entry)
            _pa.Pa_CloseStream(stream)  # errors ignored: it is no longer the engine's


def device_name() -> str:
    """The name of the output device the stream plays on ("" before one opens)."""
    return _device_name


def _start_watchdog() -> None:
    global _watchdog
    if _watchdog is None or not _watchdog.is_alive():
        _quit.clear()
        _watchdog = threading.Thread(target=_watch, name="kiln-audio-watchdog", daemon=True)
        _watchdog.start()


def _watch() -> None:
    """Reopens the stream when its device goes away (see the module docstring).

    The watchdog outlives any error. ``_tick`` reports a failed reopen itself; an error
    in its monitoring (a PortAudio call that raises) is warned about once per run of
    failures, and the watchdog looks again after a back-off: ``LOST_S`` doubling up to
    ``MAX_BACKOFF_S``, back to every ``WATCH_S`` once a look succeeds.
    """
    delay = WATCH_S
    failing = False
    while not _quit.wait(delay):
        try:
            _tick(time.monotonic())
        except Exception as error:
            if not failing:
                failing = True
                warnings.warn(
                    f"the audio watchdog could not check the stream ({error!r});"
                    " it will keep trying, less often",
                    RuntimeWarning,
                    stacklevel=1,
                )
            delay = min(max(2.0 * delay, LOST_S), MAX_BACKOFF_S)
            continue
        failing = False
        delay = WATCH_S


def _watch_reset(now: float) -> None:
    global _seen_calls, _seen_at, _retry_at, _backoff, _failing
    _seen_calls, _seen_at, _retry_at, _backoff, _failing = -1.0, now, 0.0, LOST_S, False


def _tick(now: float) -> None:
    """One look at the stream, every ``WATCH_S``: reopens it if it stopped by itself.

    A running stream is lost when it has rendered nothing for ``LOST_S`` (``START_GRACE_S``
    before its first buffer), or PortAudio says it is inactive. A failed reopen is retried
    after a back-off that doubles up to ``MAX_BACKOFF_S``, with one warning per outage.
    """
    global _seen_calls, _seen_at, _retry_at, _backoff, _failing
    with _lock:
        _reap_stuck()
        if not _wanted or _settings is None:
            _watch_reset(now)
            return
        if _stream is not None and _running:
            calls = _stream_block[H_CALLS]
            if calls != _seen_calls:
                _seen_calls, _seen_at = calls, now
            limit = LOST_S if calls > 0 else START_GRACE_S
            if now - _seen_at < limit and _pa.Pa_IsStreamActive(_stream) == 1:
                return
        elif now < _retry_at or _busy():  # busy: no second stream on the block
            return
    try:
        reopened = _recover()  # outside _lock: an abort may hang in PortAudio
    except Exception as error:
        with _lock:
            _retry_at = now + _backoff
            _backoff = min(2.0 * _backoff, MAX_BACKOFF_S)
            if not _failing:
                _failing = True
                warnings.warn(
                    f"could not reopen the audio stream ({error}); retrying",
                    RuntimeWarning,
                    stacklevel=1,
                )
        return
    if reopened:
        with _lock:
            _watch_reset(now)


def _initialise() -> None:
    """Re-initialises PortAudio, refreshing its device list (a snapshot from Pa_Initialize)."""
    global _pa_ready
    if _pa_ready and _stuck:
        return  # terminating would close a stream under its stop (reaped by now if it ended)
    if _pa_ready:
        _pa.Pa_Terminate()
        _pa_ready = False
    _check(_pa, _pa.Pa_Initialize(), "Pa_Initialize")
    _pa_ready = True


def _recover() -> bool:
    """Closes a stream whose device is gone and opens the same settings again.

    Holds ``_op_lock``, taken without waiting: while the main thread opens, starts, stops
    or closes the stream, the watchdog looks again next time. The stream is detached under
    ``_lock`` and aborted outside it through ``_halt``, as ``stop`` does, so an abort stuck
    in PortAudio never holds the lock. An abort that doesn't return is given up to
    ``_stuck``, and the reopen waits until it has (``_tick`` skips a busy engine).

    Returns True once the stream is open again. Raises whatever stops the reopen; the
    watchdog retries later.
    """
    global _stream, _stream_block, _running, device_losses
    if not _op_lock.acquire(blocking=False):
        return False
    try:
        with _lock:
            if not _wanted or _settings is None or _busy():  # changed since _tick looked
                return False
            stream, block, stopped = _stream, _stream_block, True
            if stream is not None:
                device_losses += 1
                warnings.warn(
                    f"audio device {_device_name!r} stopped; reopening the stream",
                    RuntimeWarning,
                    stacklevel=1,
                )
                stopped = _pa.Pa_IsStreamStopped(stream) == 1
                _stream = None
                _stream_block = None
                _running = False
        if stream is not None:
            calls: list[_Call] = []
            # Aborting a stopped stream only logs noise; the abort's errors are ignored
            # (the device may already be gone).
            if not stopped and _halt(stream, False, calls) is None:
                with _lock:
                    _stuck.append((stream, block, calls))
                return False
            _pa.Pa_CloseStream(stream)
        with _lock:
            if not _wanted or _settings is None:
                return False
            _initialise()
            sample_rate, buffer_size, output_channels, input_channels, device = _settings
            try:
                _open(_pa, sample_rate, buffer_size, output_channels, input_channels, device)
            except (RuntimeError, ValueError):
                if device is None:
                    raise
                # The device asked for is gone: play on the default one rather than not at all.
                _open(_pa, sample_rate, buffer_size, output_channels, input_channels, None)
        return True
    finally:
        _op_lock.release()


def is_open() -> bool:
    """True while a stream is open (running or stopped)."""
    return _stream is not None


def is_running() -> bool:
    """True while the stream is running, or should be and is being reopened after a device loss.

    Also while a stream given up in its stop may still be calling back: the sound is not
    the caller's alone (offline rendering, freeing effects) until that stop returns.
    """
    return _running or (_wanted and _settings is not None) or _busy()


def stream_time(wait: bool = True) -> float | None:
    """The stream clock, in seconds, on the same clock as the callback's times.

    Never read during a reopen, which closes the stream under it. With ``wait=False``
    it returns None instead of waiting for a reopen to finish (up to about 2 s).
    """
    if not _lock.acquire(blocking=wait):
        return None
    try:
        if _stream is None:
            raise RuntimeError("no stream is open")
        return _pa.Pa_GetStreamTime(_stream)
    finally:
        _lock.release()


def _terminate() -> None:
    # Runs at exit, before the shared block can be freed under a running callback.
    # PortAudio's error codes are ignored: the process is ending. Every wait is bounded
    # (the watchdog, the locks, the abort, which is given up after STOP_S); Pa_CloseStream
    # and Pa_Terminate themselves are not. A lock that doesn't come (a stop or a reopen
    # stuck in PortAudio) leaves everything as it is: touching the stream then could close
    # it under that call.
    global _pa, _pa_ready, _stream, _stream_block, _running, _settings, _wanted
    _quit.set()
    if _watchdog is not None:
        _watchdog.join(timeout=2 * WATCH_S + 1.0)
    if not _op_lock.acquire(timeout=STOP_S + ABORT_S + 1.0):
        return
    try:
        if _pa is None or not _lock.acquire(timeout=STOP_S + ABORT_S + 1.0):
            return
        try:
            _reap_stuck()
            stream, block, running = _stream, _stream_block, _running
            _stream = _stream_block = _settings = None
            _running = _wanted = False
        finally:
            _lock.release()
        if stream is not None:
            calls: list[_Call] = []
            if running and _halt(stream, False, calls) is None:
                _stuck.append((stream, block, calls))
            else:
                _pa.Pa_CloseStream(stream)
        if _pa_ready and not _stuck:
            _pa.Pa_Terminate()
        _pa = None
        _pa_ready = False
    finally:
        _op_lock.release()
