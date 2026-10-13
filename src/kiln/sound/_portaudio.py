"""PortAudio through ctypes, without Numba: loading, initialising, and its structs.

Kept apart from ``_engine`` (which compiles the callback with Numba) so that an
instrument about to open the device can start PortAudio on a thread first:
``Pa_Initialize`` is a ctypes call, which releases the GIL, so it runs while the
main thread imports Numba and loads the compiled kernel (``preload``/``take``).
"""

import ctypes
import ctypes.util
import importlib.util
import os
import threading

from kiln.sound import _shared

_preload = None  # the thread started by preload(), until take() collects it
_result: list = []  # what the thread produced: [library] or [exception]
_lock = threading.Lock()  # one preload at a time: PortAudio's initialisation is not thread-safe


class DeviceInfo(ctypes.Structure):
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


class StreamParameters(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_int),
        ("channel_count", ctypes.c_int),
        ("sample_format", ctypes.c_ulong),
        ("suggested_latency", ctypes.c_double),
        ("host_api_specific_stream_info", ctypes.c_void_p),
    ]


def check(pa, err: int, what: str) -> None:
    if err < 0:
        raise RuntimeError(f"{what} failed: {pa.Pa_GetErrorText(err).decode()} ({err})")


def load():
    """Loads and initialises PortAudio: the copy bundled with sounddevice, else the system's."""
    # Looked up rather than imported: the package only exists where sounddevice bundles PortAudio.
    bundled = importlib.util.find_spec("_sounddevice_data")
    if bundled is None or bundled.origin is None:
        if importlib.util.find_spec("sounddevice") is None:
            raise ImportError(_shared.EXTRA_MESSAGE)
        # sounddevice bundles PortAudio only on macOS and Windows; elsewhere it uses the system's.
        path = ctypes.util.find_library("portaudio")
        if path is None:
            raise RuntimeError(
                "Kiln's real-time audio needs the PortAudio library (libportaudio), which "
                "sounddevice does not bundle on Linux: install it (Debian and Ubuntu: "
                "sudo apt install libportaudio2), or set KILN_AUDIO=offline to render offline"
            )
    else:
        folder = os.path.join(os.path.dirname(bundled.origin), "portaudio-binaries")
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
    pa.Pa_GetDeviceInfo.restype = ctypes.POINTER(DeviceInfo)
    pa.Pa_GetDeviceInfo.argtypes = [ctypes.c_int]
    pa.Pa_OpenStream.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(StreamParameters),
        ctypes.POINTER(StreamParameters),
        ctypes.c_double,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    for name in (
        "Pa_IsStreamStopped",
        "Pa_StartStream",
        "Pa_StopStream",
        "Pa_AbortStream",
        "Pa_CloseStream",
        "Pa_GetStreamTime",
        "Pa_IsStreamActive",
    ):
        getattr(pa, name).argtypes = [ctypes.c_void_p]
    pa.Pa_GetStreamTime.restype = ctypes.c_double
    check(pa, pa.Pa_Initialize(), "Pa_Initialize")
    return pa


def preload() -> None:
    """Starts loading and initialising PortAudio on a thread; ``take`` collects it."""
    global _preload
    with _lock:
        if _preload is None:
            _preload = threading.Thread(
                target=_load_into_result, name="kiln-portaudio", daemon=True
            )
            _preload.start()


def _load_into_result() -> None:
    try:
        _result.append(load())
    except Exception as error:  # re-raised by take(), on the thread that needs the library
        _result.append(error)


def take():
    """Returns the initialised library: the preloaded one, or one loaded now."""
    global _preload
    with _lock:
        thread, _preload = _preload, None
    if thread is None:
        return load()
    thread.join()
    result = _result.pop()
    if isinstance(result, Exception):
        raise result
    return result
