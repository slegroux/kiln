"""``dsp.fx.limiter`` for the function table (``a`` is the limiter record, ``b`` its memory)."""

from numba import cfunc
from numba.np.numpy_support import carray

from kiln.sound._shared import LIM_LEN, LIM_W
from kiln.sound.dsp import fx
from kiln.sound.fxc import OPTIONS, SIGNATURE


@cfunc(SIGNATURE, **OPTIONS)
def function(ptr, length, s, mem, bl, br, n, sr):
    """Limits one chunk of the master bus at ``bl``/``br`` in place."""
    if s < 0 or s + LIM_W > length or mem < 0 or mem + 5 * LIM_LEN > length:
        return
    fx.limiter(carray(ptr, (length,)), s, mem, bl, br, n, sr)
