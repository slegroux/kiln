"""``dsp.fx.flanger`` for the function table (``a``, ``b`` are the param and state records)."""

from numba import cfunc
from numba.np.numpy_support import carray

from kiln.sound._shared import FX_FLANGER
from kiln.sound.dsp import fx
from kiln.sound.fxc import OPTIONS, SIGNATURE


@cfunc(SIGNATURE, **OPTIONS)
def function(ptr, length, p, s, bl, br, n, sr):
    """Runs one chunk of the effect at records ``p``/``s`` on the bus at ``bl``/``br``."""
    st = carray(ptr, (length,))
    if fx.begin(st, length, p, s, n, sr, FX_FLANGER):
        fx.flanger(st, p, s, bl, br, n, sr)
        fx.finish(st, s, p, n, sr)
