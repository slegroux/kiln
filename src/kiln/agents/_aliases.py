"""numba's search for what may alias a function's arguments, run until it finds them all.

numba deletes a store into an array as dead when the array is not used afterwards and,
as far as its alias search knows, aliases none of the function's arguments
(``numba.core.ir_utils.remove_dead_block``). The search (``find_potential_aliases``)
reads the blocks once, in the order of the IR's dict, and marks ``b = a`` as an argument's
alias only if ``a`` is one already. Inlining an overload after typing splits a block and
puts its tail last in that dict, so a copy can be read before the copy it copies: in a step
that reads ``food.gradient(self.pos)`` and then calls ``self.normal(...)``, the draw's
``draws = <the step's draws>`` landed in the moved tail, the inlined ``take``'s
``draws = <normal's draws>`` in a block read before it, and the dead-code pass that follows
the overloads' inlining (``InlineOverloads``) deleted ``take``'s ``draws[row] = draw + 1``:
the next draw took the same number. A take's ``ask`` lost its last store the same way.

Any inlined function that stores into an argument through a copy of a copy can meet it,
whatever the step, so the fix is in the search, not in the functions: ``install`` makes
numba run its own search again, with the aliases found so far, until no more are found.
That only ever finds more aliases, so it keeps stores numba would keep anyway and deletes
none it kept. More aliases can also make numba's parfor fusion reorder fewer statements, so
a kernel on all cores may fuse less: a cost in speed, never in results. It is installed
where numba's dead-code pass and its parfor fusion look the search up (``ir_utils``,
``parfors.parfor``), by ``_cell``, which every compiled step and agents kernel imports: at
Kiln's first compile in a process (the first ``run``, ``agents.sniff`` or ``Field.step``
with a flow). It then holds for every function numba compiles in that process, Kiln's or
not; one compiled before it, or loaded from numba's cache (whose key doesn't know the
patch), is as stock numba made it. Kiln's kernels that inline ``_cell`` (compiled steps,
``_sniff``, ``_advect``) carry this file's source in their cache keys (``_cell.keyed``,
``_compile.fingerprint``), so an edit here compiles them again.
"""

from __future__ import annotations

import inspect

import numba.parfors.parfor
from numba.core import ir_utils

# numba's own; the module loaded again (importlib.reload) finds the patch, which keeps it
_FOUND = getattr(ir_utils.find_potential_aliases, "numbas", ir_utils.find_potential_aliases)
# what the fix calls it with; a numba that changed it is refused at import, not run unfixed
_PARAMETERS = ["blocks", "args", "typemap", "func_ir", "alias_map", "arg_aliases"]


def find_potential_aliases(blocks, args, typemap, func_ir, alias_map=None, arg_aliases=None):
    """numba's ``find_potential_aliases``, again until its argument aliases stop growing."""
    while True:
        before = -1 if arg_aliases is None else len(arg_aliases)
        alias_map, arg_aliases = _FOUND(blocks, args, typemap, func_ir, alias_map, arg_aliases)
        if len(arg_aliases) == before:
            return alias_map, arg_aliases


find_potential_aliases.numbas = _FOUND  # pyright: ignore[reportFunctionMemberAccess]


def install() -> None:
    """Puts ``find_potential_aliases`` where numba's passes look it up; again is the same."""
    if list(inspect.signature(_FOUND).parameters) != _PARAMETERS:
        raise RuntimeError(
            f"Kiln works with numba 0.68, and numba {numba.__version__} is installed: Kiln "
            "corrects a part of numba (its alias search) that changed in this version, and "
            "compiled steps could lose values without it. Install numba 0.68, as "
            "pip install 'numba>=0.68,<0.69'"
        )
    ir_utils.find_potential_aliases = find_potential_aliases
    numba.parfors.parfor.find_potential_aliases = find_potential_aliases  # pyright: ignore[reportPrivateImportUsage]
