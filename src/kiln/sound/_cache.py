"""Numba cache hygiene: forget the compiled sound code whenever kiln.sound's sources change.

Numba keys a cached function on the timestamp of the file that defines it, and
nothing else: an edit to ``_shared.py`` or ``_kernel.py`` leaves the cached
``_engine._callback`` running the old kernel with the old offsets. So, before
anything compiles, ``clear_stale`` compares the build stamp (``LAYOUT_ID``, a
hash of every source file in ``kiln.sound``) and Numba's version with a stamp
file in the cache folder, and deletes the package's cached code when they
differ. The layout stamp in the block stays the backstop when the cache folder
cannot be written.
"""

from pathlib import Path

import numba

from kiln.sound._shared import LAYOUT_ID

STAMP_NAME = "kiln_sound.stamp"


def _cache_folder() -> Path:
    """Numba's cache folder for this package (Numba picks one per source folder).

    Uses a private Numba API, imported here so that a release which moves it
    only disables the cleanup instead of breaking ``import kiln.sound``.
    """
    from numba.core.caching import FunctionCache

    return Path(FunctionCache(clear_stale).cache_path)


def clear_stale() -> None:
    """Deletes kiln.sound's cached compiled code if it was built from other sources."""
    try:
        folder = _cache_folder()
        stamp = folder / STAMP_NAME
        current = f"{LAYOUT_ID:.0f} numba {numba.__version__}"
        if stamp.is_file() and stamp.read_text() == current:
            return
        for path in folder.glob("*.nb[ic]"):
            path.unlink(missing_ok=True)
        folder.mkdir(parents=True, exist_ok=True)
        stamp.write_text(current)
    except Exception:  # noqa: BLE001 - best effort; the stamp in the block is the guarantee
        pass  # read-only cache or a changed Numba internal: the stamp still refuses stale code
