"""The compiled entry points of the function table (``_fntable``), one module each.

One module per table entry (see ``_fntable``): a Numba ``@cfunc`` with the table's C
signature (``SIGNATURE``), cached on its own.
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
