"""Numba cache hygiene: forget the compiled sound code whenever its sources change.

Numba keys a cached function on the timestamp of the file that defines it, and
nothing else: an edit to ``_shared.py`` or ``_kernel.py`` leaves the cached
``_engine._callback`` running the old kernel with the old offsets. So, before
anything compiles, ``clear_stale`` compares the build stamp (``LAYOUT_ID``, a
hash of the sources the compiled code depends on) and Numba's version with a stamp
file in the cache folder, and deletes the package's cached code when they
differ. The layout stamp in the block stays the backstop when the cache folder
cannot be written.

Numba keeps one cache folder per source folder, so ``kiln.sound.dsp`` (and any
later subpackage) has its own. All of them are cleared together: a unit in
``dsp/lfo.py`` inlines ``dsp/osc.py``'s, and an edit to ``osc.py`` alone would
otherwise leave the cached ``lfo`` running the old ``osc`` code.
"""

import os
import sys
import types
from pathlib import Path

import numba

from kiln.sound._shared import LAYOUT_ID

STAMP_NAME = "kiln_sound.stamp"


def _probe() -> None:
    """A function whose source file is swapped to ask Numba where a folder's cache lives."""


def _cache_folders() -> list[Path]:
    """Numba's cache folders for kiln.sound and every subpackage, the package's own first.

    Numba picks one cache folder per source folder (beside it, or under
    ``NUMBA_CACHE_DIR``). This asks Numba's own locator, through a private Numba
    API imported here so that a release which moves it only disables the
    cleanup instead of breaking ``import kiln.sound``.
    """
    from numba.core.caching import FunctionCache

    root = Path(__file__).resolve().parent
    sources = sorted({path.parent for path in root.rglob("*.py")}, key=lambda d: (d != root, d))
    folders = []
    for source in sources:
        any_file = next(iter(sorted(source.glob("*.py"))))
        code = _probe.__code__.replace(co_filename=str(any_file))
        probe = types.FunctionType(code, {}, "_probe")
        folders.append(Path(FunctionCache(probe).cache_path))
    return folders


def clear_stale() -> None:
    """Deletes kiln.sound's cached compiled code if it was built from other sources.

    Prints one line to stderr when it does (and the cache is writable), so the wait
    for the compile that follows is not silent; a warm start, and ``KILN_AUDIO=offline``,
    print nothing.
    """
    try:
        folders = _cache_folders()
        stamp = folders[0] / STAMP_NAME
        current = f"{LAYOUT_ID:.0f} numba {numba.__version__}"
        if stamp.is_file() and stamp.read_text() == current:
            return
        for folder in folders:
            for path in folder.glob("*.nb[ic]"):
                path.unlink(missing_ok=True)
        folders[0].mkdir(parents=True, exist_ok=True)
        stamp.write_text(current)
        # Nothing was cached for these sources: the first sound compiles for a while. Not
        # offline (tests, docs renders, CI): there is no one waiting, and a docs cell would
        # freeze the line into the page.
        if os.environ.get("KILN_AUDIO", "").lower() != "offline":
            print(
                "kiln: compiling the sound engine (about 20 s; once after each change to its code)",
                file=sys.stderr,
            )
    except Exception:  # noqa: BLE001 - best effort; the stamp in the block is the guarantee
        pass  # read-only cache or a changed Numba internal: the stamp still refuses stale code
