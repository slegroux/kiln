"""The kernel's function table: compiled functions ``mix`` calls through a pointer.

Each effect, the limiter and the agents' bank and crowd voices is a Numba ``@cfunc``
compiled and cached in its own module (``kiln.sound.fxc``). Its address goes into the
block's function table (``_shared``, ``FN_*``) on the main thread: the limiter's when
this module is imported, before any buffer is rendered, and every other built-in entry
(the effects, the bank and the crowd) when the first instrument is created, so that a
click or ``setup()`` never waits for a compile. ``mix`` calls it with ``call``: an
``inttoptr`` and an indirect call.
Because the address is read from the block at run time, nothing about it is baked
into ``mix``, so ``mix`` still caches, and the effects are compiled apart from ``mix``
(inside it they add ~10 s to its cold compile). Calling a cfunc object, or a ctypes
pointer, from ``mix`` would bake the address in as a constant instead.

The same table is ready for user voices: a ``@kiln.voice`` compiled as a cfunc can be
registered at ``FN_USER + j`` and called the same way, with no recompile of ``mix``.
"""

import importlib
from typing import TYPE_CHECKING, Any

from llvmlite import ir
from numba import types
from numba.extending import intrinsic

from kiln.sound import _shared

# (The stale-cache check runs when kiln.sound._atomics is imported: every fxc module
# imports dsp.fx, which imports it, before anything compiles.)

# The module of each entry, under kiln.sound.fxc.
MODULES = {
    _shared.FN_LIMITER: "limiter",
    _shared.FX_DELAY: "delay",
    _shared.FX_REVERB: "reverb",
    _shared.FX_CHORUS: "chorus",
    _shared.FX_FLANGER: "flanger",
    _shared.FX_PHASER: "phaser",
    _shared.FX_DRIVE: "drive",
    _shared.FX_BITCRUSH: "bitcrush",
    _shared.FN_BANK: "bank",
    _shared.FN_CROWD: "crowd",
}


if TYPE_CHECKING:

    def call(address: int, st, a: int, b: int, left: int, right: int, n: int, sr: float) -> None:
        """Calls the C function at ``address``; ``@intrinsic`` adds the typing context."""

else:

    @intrinsic
    def call(typingctx, address, st, a, b, left, right, n, sr):
        """Calls the C function at ``address`` with the table's signature, from ``@njit`` code.

        ``void(double* st, int64 len(st), int64 a, int64 b, int64 left, int64 right, int64 n,
        double sr)``. ``address`` must be a function of exactly that signature (an entry of
        the function table); 0 must be checked by the caller.
        """
        if not (isinstance(st, types.Array) and st.dtype == types.float64 and st.ndim == 1):
            return None  # typing fails: the table's functions take the float64 block
        if st.layout != "C":
            return None
        i64 = types.int64
        sig = types.void(i64, st, i64, i64, i64, i64, i64, types.float64)

        def codegen(context, builder, signature, args):
            addr, array, *rest = args
            ary = context.make_array(signature.args[1])(context, builder, array)
            i64t = ir.IntType(64)
            fnty = ir.FunctionType(
                ir.VoidType(),
                [ir.DoubleType().as_pointer(), i64t, i64t, i64t, i64t, i64t, i64t, ir.DoubleType()],
            )
            fn = builder.inttoptr(addr, fnty.as_pointer())
            length = builder.extract_value(ary.shape, 0)
            builder.call(fn, [ary.data, length, *rest])
            return context.get_dummy_value()

        return sig, codegen


if TYPE_CHECKING:

    def float32_at(address: int) -> Any:
        """A float32 pointer to ``address``; ``@intrinsic`` adds the typing context."""

else:

    @intrinsic
    def float32_at(typingctx, address):
        """A ``float32*`` to ``address`` (an integer), from ``@njit`` code.

        The kernel reads the sample pool, which lives outside the block, through it:
        ``carray(float32_at(block[H_POOL]), (length,))`` is a view, with nothing allocated.
        The address is read at run time, so nothing about it is baked into ``mix``.
        """
        if not isinstance(address, types.Integer):
            return None
        sig = types.CPointer(types.float32)(address)

        def codegen(context, builder, signature, args):
            return builder.inttoptr(args[0], ir.FloatType().as_pointer())

        return sig, codegen


def function(entry: int):
    """The compiled function of table ``entry`` (compiled or loaded from the cache now)."""
    return importlib.import_module(f"kiln.sound.fxc.{MODULES[entry]}").function


def install(entry: int) -> None:
    """Writes table ``entry``'s function address into the shared block.

    The kernel only calls functions that exist: an entry is installed before anything
    that uses it (see ``install_builtin``, which every instrument calls), and the
    limiter's when this module loads.
    """
    _shared.block[_shared.FN_OFF + entry] = float(function(entry).address)


_builtin_installed = False


def install_builtin() -> None:
    """Installs every built-in entry, once: compiles it, or loads it from the cache.

    Called when an instrument is created, which already pays for loading the engine, so
    the effects', the bank's and the crowd's compiles are not left for the first
    ``Effect()`` or ``Voices`` inside a click or ``setup()``. About 20 ms when cached.
    """
    global _builtin_installed
    if not _builtin_installed:
        for entry in MODULES:
            install(entry)
        _builtin_installed = True


install(_shared.FN_LIMITER)
