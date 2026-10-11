"""The compiled entry points of the function table (``_fntable``), one module each.

Each module holds one Numba ``@cfunc`` with the table's C signature (``SIGNATURE``),
cached on its own. The limiter's compiles with the kernel; an effect's compiles (or
loads from the cache) only when the first effect of its type is created, so a sketch
without effects never pays for them.
"""

from numba import types

# void(double* block, int64 length, int64 a, int64 b, int64 left, int64 right, int64 n,
# double sample_rate): the one signature of the function table (``_shared``, ``FN_*``).
SIGNATURE = types.void(
    types.CPointer(types.float64),
    types.int64,
    types.int64,
    types.int64,
    types.int64,
    types.int64,
    types.int64,
    types.float64,
)
OPTIONS = {"cache": True, "error_model": "numpy"}
