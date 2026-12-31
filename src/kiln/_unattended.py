"""What ``kiln.run(keep_running=True)`` adds: errors reported and outlived, a screen kept awake."""

import ctypes
import sys
import traceback

_NAMED_MAX = 1000  # the different errors remembered: past that they are no longer printed


class Errors:
    """Prints each different error once, with its traceback, and counts them all."""

    def __init__(self) -> None:
        self.count = 0
        self._seen: set = set()

    def forget(self) -> None:
        """Prints every error again, the first time it comes back: the code has changed."""
        self._seen.clear()

    def report(self, error: Exception, where: str) -> None:
        """Prints ``error``, raised in ``where``, unless one from the same line was printed."""
        self.count += 1
        last = error.__traceback__
        while last is not None and last.tb_next is not None:
            last = last.tb_next
        line = last and (last.tb_frame.f_code.co_filename, last.tb_lineno)
        key = (type(error), line)
        if key in self._seen or len(self._seen) >= _NAMED_MAX:
            return
        self._seen.add(key)
        traceback.print_exception(error)
        print(
            f"kiln: {where} failed; the sketch goes on (an error is printed once, "
            "however often it comes back).",
            file=sys.stderr,
            flush=True,
        )


class Awake:
    """Keeps the display from sleeping, from ``start`` to ``stop``. Does nothing off macOS."""

    def __init__(self) -> None:
        self._iokit = None
        self._id = ctypes.c_uint32(0)

    def start(self) -> None:
        if sys.platform != "darwin" or self._iokit is not None:
            return
        try:
            iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
            core = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        except OSError:
            return
        text = core.CFStringCreateWithCString
        text.restype = ctypes.c_void_p
        text.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        core.CFRelease.argtypes = [ctypes.c_void_p]
        create = iokit.IOPMAssertionCreateWithName
        create.restype = ctypes.c_int
        create.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        iokit.IOPMAssertionRelease.argtypes = [ctypes.c_uint32]
        utf8, on = 0x08000100, 255
        kind = text(None, b"PreventUserIdleDisplaySleep", utf8)
        name = text(None, b"A Kiln sketch is running", utf8)
        try:
            if create(kind, on, name, ctypes.byref(self._id)) == 0:
                self._iokit = iokit
        finally:
            core.CFRelease(kind)
            core.CFRelease(name)

    def stop(self) -> None:
        iokit, self._iokit = self._iokit, None
        if iokit is not None:
            iokit.IOPMAssertionRelease(self._id)
