"""The memory fence compiles in nopython code and orders a publish."""

import numpy as np
from numba import cfunc, njit, types

from kiln.sound._atomics import fence, publish


def test_fence_compiles_in_njit_and_emits_a_fence():
    @njit
    def f(a):
        a[0] = 1.0
        fence()
        a[1] = 2.0

    a = np.zeros(2)
    f(a)
    assert a.tolist() == [1.0, 2.0]
    ir = next(iter(f.inspect_llvm().values()))
    assert "fence seq_cst" in ir


def test_fence_compiles_in_cfunc():
    @cfunc(types.void(types.CPointer(types.float64)))
    def g(p):
        p[0] = 3.0
        fence()

    a = np.zeros(1)
    g.ctypes(a.ctypes.data_as(g.ctypes.argtypes[0]))
    assert a[0] == 3.0


def test_publish_writes_value():
    block = np.zeros(4)
    publish(block, 2, 7.0)
    assert block.tolist() == [0.0, 0.0, 7.0, 0.0]
