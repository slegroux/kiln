"""Memory fences for the lock-free paths between Python and the audio thread.

ARM64 is weakly ordered: a store can become visible to another core before an
earlier store it is meant to guard. Every single-producer, single-consumer
handoff therefore publishes in two steps, with a fence between them:

    writer: write the payload; fence(); write the index or counter
    reader: read the index or counter; fence(); read the payload

``fence`` compiles to one LLVM ``fence seq_cst`` (``dmb ish`` on ARM64). It is
an ``@njit``-callable intrinsic, so the kernel calls it in nopython mode and
Python reaches it only through ``@njit`` helpers (``publish``), never through
raw NumPy writes.
"""

from typing import TYPE_CHECKING

from numba import njit, types
from numba.extending import intrinsic

from kiln.sound import _cache

# The lowest module that compiles: whichever sound module loads first, stale cache entries
# go before anything compiles, or a fresh entry would be deleted with them (and recompiled
# on the next run).
_cache.clear_stale()


if TYPE_CHECKING:

    def fence() -> None:
        """Full memory fence; ``@intrinsic`` takes the typing context, its callers don't."""

else:

    @intrinsic
    def fence(typingctx):
        """Full memory fence, callable from ``@njit`` and ``@cfunc`` code.

        Returns:
            Nothing; orders every load and store before it against every one after it.
        """
        sig = types.void()

        def codegen(context, builder, signature, args):
            builder.fence("seq_cst")
            return context.get_dummy_value()

        return sig, codegen


@njit(cache=True, nogil=True)
def publish(block, index, value):
    """Store ``value`` at ``block[index]`` after a fence, from Python.

    The writer's payload stores (made before this call) become visible before
    the published value, so a reader that sees ``value`` also sees the payload.

    Args:
        block: The shared float64 block.
        index: The slot of the counter or index being published.
        value: Its new value.
    """
    fence()
    block[index] = value
