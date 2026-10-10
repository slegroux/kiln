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
"""

import atexit
import ctypes
import ctypes.util
import importlib.util
import os

import numpy as np
from numba import carray, cfunc, types

from kiln.sound import _shared
from kiln.sound._kernel import mix
from kiln.sound._shared import (
    BLOCK_LEN,
    H_BUFFER,
    H_CALLS,
    H_IN_CH,
    H_LAYOUT,
    H_OUT_CH,
    H_SR,
    H_UNDERFLOWS,
    LAYOUT_ID,
    MAX_FRAMES,
)

_PA_FLOAT32 = 0x1
_PA_CLIP_OFF = 0x1
_PA_OUTPUT_UNDERFLOW = 0x4
_PA_ABORT = 2

_SIG = types.int32(
    types.CPointer(types.float32),  # input
    types.CPointer(types.float32),  # output
    types.uint64,  # frameCount
    types.CPointer(types.float64),  # PaStreamCallbackTimeInfo: adc, current, dac
    types.uint64,  # statusFlags
    types.CPointer(types.float64),  # userData: the shared block
)


@cfunc(_SIG, nopython=True, cache=True)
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


class _DeviceInfo(ctypes.Structure):
    _fields_ = [
        ("struct_version", ctypes.c_int),
        ("name", ctypes.c_char_p),
        ("host_api", ctypes.c_int),
        ("max_input_channels", ctypes.c_int),
        ("max_output_channels", ctypes.c_int),
        ("default_low_input_latency", ctypes.c_double),
        ("default_low_output_latency", ctypes.c_double),
        ("default_high_input_latency", ctypes.c_double),
        ("default_high_output_latency", ctypes.c_double),
        ("default_sample_rate", ctypes.c_double),
    ]


class _StreamParameters(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_int),
        ("channel_count", ctypes.c_int),
        ("sample_format", ctypes.c_ulong),
        ("suggested_latency", ctypes.c_double),
        ("host_api_specific_stream_info", ctypes.c_void_p),
    ]


_pa = None
_stream = None  # ctypes.c_void_p while a stream is open
_running = False


def _portaudio():
    """Loads and initialises the PortAudio bundled with sounddevice, once."""
    global _pa
    if _pa is not None:
        return _pa
    try:
        import _sounddevice_data
    except ImportError as error:
        if importlib.util.find_spec("sounddevice") is None:
            raise ImportError(_shared.EXTRA_MESSAGE) from error
        # sounddevice bundles PortAudio only on macOS and Windows; elsewhere it uses the system's.
        path = ctypes.util.find_library("portaudio")
        if path is None:
            raise RuntimeError(
                "Kiln's real-time audio needs the PortAudio library (libportaudio), which "
                "sounddevice does not bundle on Linux: install it (Debian and Ubuntu: "
                "sudo apt install libportaudio2), or set KILN_AUDIO=offline to render offline"
            ) from error
    else:
        folder = os.path.join(os.path.dirname(_sounddevice_data.__file__), "portaudio-binaries")
        names = [f for f in os.listdir(folder) if f.endswith(".dylib")]
        if not names:
            raise RuntimeError(f"no PortAudio library in {folder}; real-time audio is macOS-only")
        path = os.path.join(folder, names[0])
    pa = ctypes.CDLL(path)
    pa.Pa_GetErrorText.restype = ctypes.c_char_p
    pa.Pa_GetErrorText.argtypes = [ctypes.c_int]
    pa.Pa_GetDeviceCount.restype = ctypes.c_int
    pa.Pa_GetDefaultOutputDevice.restype = ctypes.c_int
    pa.Pa_GetDefaultInputDevice.restype = ctypes.c_int
    pa.Pa_GetDeviceInfo.restype = ctypes.POINTER(_DeviceInfo)
    pa.Pa_GetDeviceInfo.argtypes = [ctypes.c_int]
    pa.Pa_OpenStream.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(_StreamParameters),
        ctypes.POINTER(_StreamParameters),
        ctypes.c_double,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    for name in ("Pa_StartStream", "Pa_StopStream", "Pa_CloseStream", "Pa_GetStreamTime"):
        getattr(pa, name).argtypes = [ctypes.c_void_p]
    pa.Pa_GetStreamTime.restype = ctypes.c_double
    _check(pa, pa.Pa_Initialize(), "Pa_Initialize")
    _pa = pa
    atexit.register(_terminate)
    return pa


def _check(pa, err: int, what: str) -> None:
    if err < 0:
        raise RuntimeError(f"{what} failed: {pa.Pa_GetErrorText(err).decode()} ({err})")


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
    """Opens and starts the stream, replacing any stream already open."""
    if not 1 <= buffer_size <= MAX_FRAMES:
        raise ValueError(f"buffer_size must be in 1..{MAX_FRAMES}, got {buffer_size}")
    if output_channels < 1 or input_channels < 0:
        raise ValueError("need at least 1 output channel and 0 or more input channels")
    _check_compiled()
    pa = _portaudio()
    close()
    out_params = _params(pa, _find_device(pa, device, True), output_channels, True)
    in_params = None
    if input_channels > 0:
        in_params = _params(pa, _find_device(pa, device, False), input_channels, False)
    block = _shared.block
    block[H_SR] = sample_rate
    block[H_BUFFER] = buffer_size
    block[H_OUT_CH] = output_channels
    block[H_IN_CH] = input_channels
    block[H_CALLS] = 0.0  # the next buffer restarts the stream-clock count
    block[H_UNDERFLOWS] = 0.0
    stream = ctypes.c_void_p()
    err = pa.Pa_OpenStream(
        ctypes.byref(stream),
        ctypes.byref(in_params) if in_params else None,
        ctypes.byref(out_params),
        float(sample_rate),
        buffer_size,
        _PA_CLIP_OFF,
        ctypes.c_void_p(_callback.address),
        ctypes.c_void_p(block.ctypes.data),
    )
    _check(pa, err, "Pa_OpenStream")
    global _stream
    _stream = stream
    start()


def start() -> None:
    """Starts (or resumes) the open stream."""
    global _running
    if _stream is not None and not _running:
        _check(_pa, _pa.Pa_StartStream(_stream), "Pa_StartStream")
        _running = True


def stop() -> None:
    """Stops the stream after the buffers already queued have played; it can start again."""
    global _running
    if _stream is not None and _running:
        _check(_pa, _pa.Pa_StopStream(_stream), "Pa_StopStream")
        _running = False


def close() -> None:
    """Stops and closes the stream, if one is open."""
    global _stream
    if _stream is not None:
        stop()
        _check(_pa, _pa.Pa_CloseStream(_stream), "Pa_CloseStream")
        _stream = None


def is_open() -> bool:
    """True while a stream is open (running or stopped)."""
    return _stream is not None


def is_running() -> bool:
    """True while the stream is running."""
    return _running


def stream_time() -> float:
    """The stream clock, in seconds, on the same clock as the callback's times."""
    if _stream is None:
        raise RuntimeError("no stream is open")
    return _pa.Pa_GetStreamTime(_stream)


def _terminate() -> None:
    # Runs at exit, before the shared block can be freed under a running callback.
    global _pa
    if _pa is not None:
        close()
        _pa.Pa_Terminate()
        _pa = None
