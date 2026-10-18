"""The lock that makes Kiln's parallel numba kernels take turns."""

import threading

# numba's threads on macOS (workqueue) abort the process if two Python threads run
# parallel kernels at once, so Kiln runs one at a time: ``Agent.run`` on all cores, a
# wrapping current's stream function and a large Fluid's advection each hold it.
# Reentrant: a debug (plain Python) Agent step runs while ``run`` holds it, and may step
# a Fluid itself; its launches stay one after another on that thread, which numba allows.
_ALL_CORES = threading.RLock()
