"""The steering functions for one agent, compiled: what ``agents.seek(self, ...)`` runs in a step.

Inside an ``Agent``'s ``step``, a call such as ``agents.seek(self, target, max_speed)`` is
rewritten into a call of the function of the same name here, with the agent's row and the
arrays it reads in front of the user's arguments. Each one does the maths of the array
function in ``kiln.agents.steer`` for that one row, in the same order, and gives the force
as a tuple ``(fx, fy)``: a tuple costs nothing to make, where an array per call would be
allocated and freed for every agent, three times slower in a flock.

Each is a plain Python function, which a step with ``debug=True`` calls as it is. A
compiled step calls its twin (``compiled``): the same code as an ``@numba.njit`` function
that numba inlines where it is called, so a step that calls several costs what the same
lines written out would. They write nothing but their own locals, so they run on all cores.

``wander`` takes the agent's next random draw (``_rng``): the run's key, its id and its
count of draws, and pushes with both of the draw's normal numbers. ``sniff`` takes the
same, and draws only for its coin, when the centre is the weakest of its three samples.

``separate``, ``align``, ``cohere`` and ``primordial`` read the agent's neighbour lists: ``start``,
``nbr`` and ``dist`` as ``_compile.neighbour_lists`` makes them, the neighbours' fields as
they were when ``run`` began (``old_pos``, ``old_vel``), and ``reach``, the radius of the
last ``pop.sense``, beyond which the lists know no neighbours.

``sample`` and ``gradient`` are ``food.sample(point)`` and ``food.gradient(point)`` on a
``Field`` passed to ``run``, which reaches them as ``run`` passes it: ``(values, cell
width, cell height, wraps)``. They read the grid as ``_cell`` does, the code ``agents.sniff``
runs too. ``sniff`` and ``blocked`` take a ``Field`` that way too, and give, as
``primordial`` does, the agent's new velocity rather than a force. ``deposit`` is
``trail.deposit(point, amount)``: it writes nothing but the agent's own row of the records
``run`` passes as the tuple's fifth item (``LAID``), which ``run`` adds to the field after the loop.
``ask`` is the first half of ``food.take(point, amount)``: it records the agent's point and
ask in its row of the tuple's sixth item (``ASKED``), where the step stops. ``keep`` then writes the
agent's locals that the rest of its step reads into its column of the store ``run`` passes,
each with a number that says its type (``KINDS``), from which ``run`` reads them back for
the second half, given the agent's grant (``_compile.loads``).

This module imports numba, so only the compile path imports it.
"""

from __future__ import annotations

import math
import types
from collections.abc import Callable

import numba
import numpy as np
from numba.core.errors import TypingError
from numba.extending import overload, register_jitable

from kiln.agents import _cell, _checks, _rng
from kiln.agents._rewrite import ASKED, LAID
from kiln.agents._rng import gauss, random, take

_NO_MASK = np.zeros(0, np.bool_)
_KERNELS: list[Callable] = []  # every function below made with _kernel, for compiled()
_TWINS: dict[bool, dict[Callable, Callable]] = {False: {}, True: {}}


def _kernel(function):
    """``function`` as it is, kept for ``compiled`` to make its twin."""
    _KERNELS.append(function)
    return function


def compiled(function: Callable, typed: bool = False) -> Callable:
    """What a compiled step calls for ``function``: its twin, or ``function`` itself.

    A twin is the function's code as an ``@numba.njit(inline="always")`` function whose
    globals name the other twins, for the steering functions here and the draws of
    ``_rng``. numba splices a twin into the step that calls it before it types the step,
    as it splices the step into the loop, so the step is typed once, with all it calls,
    and compiles as the step does: an index out of range raises, x / 0 is inf. (Inlined
    after typing, through ``register_jitable``, every call was typed on its own and every
    function also compiled on its own: a flock's first run took three times as long.)
    numba doesn't prune a spliced ``if x is None:``, so what may be None goes through an
    overload that picks by type (``_limit``, ``_mask``). In the draws' twins, ``units``
    is Philox's rounds for numba's integers, called (``_rng._units_u64``). The twins read
    ``_one``'s and ``_rng``'s globals as they are at the first compile in a process: a
    module attribute set later reaches debug mode, not a compiled step.

    Spliced in, a twin's lines are typed as the step's own, and numba's error for a wrong
    argument names only the twin's line in this file, not the step's. With ``typed``, the
    twin is inlined after typing instead (``register_jitable``), as before the twins:
    numba then types each call on its own and names the step's line, so a compile that
    stopped inside a twin is typed again this way to find the line (``_compile.retyped``).

    Args:
        function: A steering function or helper of this module, a draw of ``_rng``
            (``gauss``, ``take``, ``random``, ``normal``), or anything else.
        typed: Whether the twin is inlined after typing, to find an error's line.

    Returns:
        Its twin; anything else as it is.
    """
    twins = _TWINS[typed]
    if not twins:  # all at once, so a thread that finds any finds them all
        mine, rngs, made = dict(globals()), dict(vars(_rng)), {}
        rngs["units"] = numba.njit(_rng._units_u64)
        draws = (_rng.gauss, _rng.take, _rng.random, _rng.normal)
        # one register_jitable per function: it takes inline out of the options it is given
        make = (
            (lambda f: register_jitable(inline="always")(f))
            if typed
            else numba.njit(inline="always")
        )
        for plain in (*draws, *_KERNELS):
            space = rngs if plain in draws else mine
            code = types.FunctionType(plain.__code__, space, plain.__name__, plain.__defaults__)
            # the globals are read when numba splices the twin in: the later twins too
            space[plain.__name__] = made[plain] = make(code)
        mine["gauss"], mine["take"] = made[_rng.gauss], made[_rng.take]
        mine["random"] = made[_rng.random]
        twins.update(made)
    return twins.get(function, function)


@register_jitable  # called, not inlined: a raise in the agents' loop keeps it off all cores
def _refuse(message):
    """Raises ``ValueError(message)``: an argument out of its range."""
    raise ValueError(message)


def _each(value, k):
    """``value[k]`` for an array, ``value`` itself for one number: one radius, or one each."""
    return value if np.ndim(value) == 0 else value[k]


@overload(_each, inline="always")
def _each_compiled(value, k):
    if isinstance(value, numba.types.Array):
        return lambda value, k: value[k]
    return lambda value, k: value


def _count(value, arrays_only=False):
    """How many values an array holds; -1 for one number. With ``arrays_only``, -2 for a
    tuple or a list, which a compiled step can't read as numbers to deposit or take."""
    if arrays_only and np.ndim(value) != 0 and not isinstance(value, np.ndarray):
        return -2
    return -1 if np.ndim(value) == 0 else len(value)


@overload(_count, inline="always")
def _count_compiled(value, arrays_only=False):
    if isinstance(value, numba.types.Array):
        return lambda value, arrays_only=False: len(value)
    return lambda value, arrays_only=False: -1


def _limit(value):
    """A limit, inf for None: no limit."""
    return math.inf if value is None else value


@overload(_limit, inline="always")
def _limit_compiled(value):
    if isinstance(value, numba.types.NoneType):
        return lambda value: math.inf
    return lambda value: value


def _mask(mask):
    """The mask, or an empty one for None: no mask."""
    return _NO_MASK if mask is None else mask


@overload(_mask, inline="always")
def _mask_compiled(mask):
    if isinstance(mask, numba.types.NoneType):
        return lambda mask: _NO_MASK
    return lambda mask: mask


def _masked(mask):
    """Whether there is a mask: None is none."""
    return mask is not None


@overload(_masked, inline="always")
def _masked_compiled(mask):
    if isinstance(mask, numba.types.NoneType):
        return lambda mask: False
    return lambda mask: True


@_kernel
def _towards(ox, oy, speed):
    """The velocity of length ``speed`` along ``(ox, oy)``; zero if it is zero."""
    length = math.sqrt(ox * ox + oy * oy)
    k = speed / (length if length > 0 else math.inf)
    return ox * k, oy * k


@_kernel
def _point(p):
    """A point's two numbers, from a tuple or an array of 2."""
    if len(p) != 2:
        _refuse("a point inside a step is two numbers, (x, y)")
    # float64, as the array functions read it (numba's float() keeps a float32 a float32)
    return np.float64(p[0]), np.float64(p[1])


@_kernel
def _speed(max_speed):
    if not max_speed >= 0:  # also NaN
        _refuse("max_speed must be 0 or more")
    return max_speed


@_kernel
def _lead(ox, oy, speed, max_lead):
    """How long the agent takes to cover ``(ox, oy)`` at ``speed``, at most ``max_lead``."""
    limit = _limit(max_lead)
    if not limit >= 0:
        _refuse("max_lead must be 0 or more, or None")
    lead = math.sqrt(ox * ox + oy * oy) / (speed if speed > 0 else math.inf)
    return np.minimum(lead, limit)  # inf, for None, changes nothing


@_kernel
def _radius(radius, reach):
    """A neighbour radius, checked against the last ``pop.sense``'s."""
    if not radius > 0:
        _refuse("the radius must be above 0")
    if radius > reach:
        _refuse("the radius reaches beyond the last pop.sense(radius); sense at least that far")
    return radius


@_kernel
def seek(i, pos, vel, target, max_speed):
    tx, ty = _point(target)
    dx, dy = _towards(tx - pos[i, 0], ty - pos[i, 1], _speed(max_speed))
    return dx - vel[i, 0], dy - vel[i, 1]


@_kernel
def arrive(i, pos, vel, target, max_speed, slow_radius):
    if not slow_radius > 0:
        _refuse("slow_radius must be above 0")
    tx, ty = _point(target)
    ox, oy = tx - pos[i, 0], ty - pos[i, 1]
    share = math.sqrt(ox * ox + oy * oy) / slow_radius
    speed = _speed(max_speed) * np.minimum(share, 1.0)
    dx, dy = _towards(ox, oy, speed)
    return dx - vel[i, 0], dy - vel[i, 1]


@_kernel
def flee(i, pos, vel, threat, max_speed, radius=math.inf):
    tx, ty = _point(threat)
    ox, oy = pos[i, 0] - tx, pos[i, 1] - ty
    dx, dy = _towards(ox, oy, _speed(max_speed))
    if ox * ox + oy * oy >= radius * radius:
        return 0.0, 0.0
    return dx - vel[i, 0], dy - vel[i, 1]


@_kernel
def pursue(i, pos, vel, target, target_vel, max_speed, max_lead=math.inf):
    speed = _speed(max_speed)
    tx, ty = _point(target)
    tvx, tvy = _point(target_vel)
    t = _lead(tx - pos[i, 0], ty - pos[i, 1], speed, max_lead)
    px, py = tx + tvx * t, ty + tvy * t
    dx, dy = _towards(px - pos[i, 0], py - pos[i, 1], speed)
    return dx - vel[i, 0], dy - vel[i, 1]


@_kernel
def evade(i, pos, vel, threat, threat_vel, max_speed, radius=math.inf, max_lead=math.inf):
    speed = _speed(max_speed)
    tx, ty = _point(threat)
    tvx, tvy = _point(threat_vel)
    ox, oy = tx - pos[i, 0], ty - pos[i, 1]
    t = _lead(ox, oy, speed, max_lead)
    px, py = tx + tvx * t, ty + tvy * t
    dx, dy = _towards(pos[i, 0] - px, pos[i, 1] - py, speed)
    if ox * ox + oy * oy >= radius * radius:
        return 0.0, 0.0
    return dx - vel[i, 0], dy - vel[i, 1]


@_kernel
def wander(i, vel, key, ident, draws, row, strength, dt=1 / 60):
    if not 0 <= dt < math.inf:  # also NaN
        _refuse("dt must be 0 or more and finite")
    px, py = gauss(key, ident, take(draws, row))  # the agent's draw, as self.normal() takes it
    vx, vy = vel[i, 0], vel[i, 1]
    speed = math.sqrt(vx * vx + vy * vy)
    hx, hy = vx / (speed if speed > 0 else math.inf), vy / (speed if speed > 0 else math.inf)
    along = px * hx + py * hy
    k = strength * (math.sqrt((1 / 60) / dt) if dt > 0 else 0.0)  # steer._wander_scale
    return (px - along * hx) * k, (py - along * hy) * k


@_kernel
def separate(i, pos, old_pos, start, nbr, dist, reach, radius):
    return _separate(i, pos, old_pos, start, nbr, dist, reach, radius, _NO_MASK, False)


@_kernel
def separate_masked(i, pos, old_pos, start, nbr, dist, reach, radius, mask):
    # None, as the array function takes it, is no mask. Two calls, not one giving a
    # tuple: inlined into the all-cores loop, numba unpacked that tuple wrongly.
    return _separate(i, pos, old_pos, start, nbr, dist, reach, radius, _mask(mask), _masked(mask))


@_kernel
def _separate(i, pos, old_pos, start, nbr, dist, reach, radius, mask, masked):
    radius = _radius(radius, reach)
    sx = sy = 0.0
    if masked:
        if len(mask) != len(pos):
            _refuse("mask must be a boolean array with one value per agent")
        if not mask[i]:
            return sx, sy
    for k in range(start[i], start[i + 1]):
        d = dist[k]
        if d >= radius:
            continue
        j = nbr[k]
        if masked and not mask[j]:  # a pair pushes only when both are in the mask
            continue
        scale = (radius - d) / (d if d > 0 else math.inf)
        sx += (pos[i, 0] - old_pos[j, 0]) * scale
        sy += (pos[i, 1] - old_pos[j, 1]) * scale
    return sx, sy


@_kernel
def _mean(i, own, old, start, nbr, dist, reach, radius):
    """The mean of ``old`` over the neighbours closer than ``radius``, less ``own``."""
    radius = _radius(radius, reach)
    sx = sy = 0.0
    count = 0
    for k in range(start[i], start[i + 1]):
        if dist[k] < radius:
            j = nbr[k]
            sx += old[j, 0]
            sy += old[j, 1]
            count += 1
    if count == 0:
        return 0.0, 0.0
    return sx / count - own[i, 0], sy / count - own[i, 1]


@_kernel
def align(i, vel, old_vel, start, nbr, dist, reach, radius):
    return _mean(i, vel, old_vel, start, nbr, dist, reach, radius)


@_kernel
def cohere(i, pos, old_pos, start, nbr, dist, reach, radius):
    return _mean(i, pos, old_pos, start, nbr, dist, reach, radius)


@_kernel
def _flow_at(flow, x, y):
    """The flow at ``(x, y)``, bilinear between cell centres, as ``FlowField.sample`` reads it."""
    vectors, cw, ch, wrap = flow  # a FlowField, as run() passes it
    if not (math.isfinite(x) and math.isfinite(y)):
        _refuse("positions must be finite to find their cells")
    nx, ny = vectors.shape[0], vectors.shape[1]
    u, v = x / cw - 0.5, y / ch - 0.5
    if wrap:
        fu, fv = math.floor(u), math.floor(v)
        fx, fy = u - fu, v - fv
        i0, j0 = int(fu) % nx, int(fv) % ny
        i1, j1 = (i0 + 1) % nx, (j0 + 1) % ny
    else:
        u = np.minimum(np.maximum(u, 0.0), nx - 1.0)
        v = np.minimum(np.maximum(v, 0.0), ny - 1.0)
        fu = np.minimum(np.maximum(math.floor(u), 0.0), max(nx - 2, 0) * 1.0)
        fv = np.minimum(np.maximum(math.floor(v), 0.0), max(ny - 2, 0) * 1.0)
        fx, fy = u - fu, v - fv
        i0, j0 = int(fu), int(fv)
        i1, j1 = min(i0 + 1, nx - 1), min(j0 + 1, ny - 1)
    w00, w10 = (1 - fx) * (1 - fy), fx * (1 - fy)
    w01, w11 = (1 - fx) * fy, fx * fy
    ax = vectors[i0, j0, 0] * w00 + vectors[i1, j0, 0] * w10
    ax = ax + vectors[i0, j1, 0] * w01 + vectors[i1, j1, 0] * w11
    ay = vectors[i0, j0, 1] * w00 + vectors[i1, j0, 1] * w10
    ay = ay + vectors[i0, j1, 1] * w01 + vectors[i1, j1, 1] * w11
    return ax, ay


@_kernel
def follow(i, pos, vel, flow, max_speed):
    speed = _speed(max_speed)
    ax, ay = _flow_at(flow, pos[i, 0], pos[i, 1])
    k = speed / np.maximum(math.sqrt(ax * ax + ay * ay), 1.0)
    return ax * k - vel[i, 0], ay * k - vel[i, 1]


@_kernel
def drift(i, pos, flow):
    return _flow_at(flow, pos[i, 0], pos[i, 1])


@_kernel
def _found(point):
    """A point's two numbers, refused unless finite: a cell is found for it."""
    x, y = _point(point)
    if not (math.isfinite(x) and math.isfinite(y)):
        _refuse("positions must be finite to find their cells")
    return x, y


@_kernel
def sample(field, point):
    # a Field, as run() passes it; one the step deposits into holds its records last
    values, cw, ch, wrap = field[0], field[1], field[2], field[3]
    x, y = _found(point)
    return _cell.sampled(values, x, y, (cw, ch), wrap)


@_kernel
def gradient(field, point):
    values, cw, ch, wrap = field[0], field[1], field[2], field[3]
    x, y = _found(point)
    return _cell.sloped(values, x, y, (cw, ch), wrap)


@_kernel
def deposit(field, point, amount, row, site):
    """Records the agent's deposit in its ``row`` of the ``site``'s records: the point, then
    the amount for each channel. Nothing is added to the field here: ``run`` adds every
    record after the loop (``Field._splat``)."""
    values, records = field[0], field[LAID]
    x, y = _found(point)
    channels = _cell.channels(values)
    count = _count(amount, True)
    if count != -1 and count != channels:
        _refuse("a deposit's amount is one number, or an array of one per channel")
    records[site, row, 0] = x
    records[site, row, 1] = y
    for k in range(channels):
        a = np.float64(_each(amount, k))
        if not (math.isfinite(a) and a >= 0):
            _refuse("amounts to deposit must be finite and 0 or more")
        records[site, row, 2 + k] = a


@_kernel
def ask(field, point, amount, row):
    """Records the agent's take in its ``row`` of the take's records: the point, the amount
    asked for each channel, then 1, for reached. Nothing is taken here: ``run`` shares the
    cells out between every agent's ask as ``Field.take`` does, once all of them have asked,
    and hands each its grant for the rest of its step."""
    values, records = field[0], field[ASKED]
    x, y = _found(point)
    channels = _cell.channels(values)
    count = _count(amount, True)
    if count != -1 and count != channels:
        _refuse("a take's amount is one number, or an array of one per channel")
    records[row, 0] = x
    records[row, 1] = y
    for k in range(channels):
        a = np.float64(_each(amount, k))
        if not (math.isfinite(a) and a >= 0):
            _refuse("amounts to take must be finite and 0 or more")
        records[row, 2 + k] = a
    records[row, 2 + channels] = 1.0


# What a local carried across a take may hold, each kept as a number in the store: its id
# here is its index plus one. A tuple of up to SLOTS - 1 of them is kept too.
KINDS = ("float64", "float32", "bool", "int8", "int16", "int32", "int64")
KINDS += ("uint8", "uint16", "uint32", "uint64")
SLOTS = 5  # a carried local's rows in the store: its kind, then its numbers


def keep(store, row, j, value, name):
    """Keeps the agent's local ``value``, the ``j``-th of those the rest of its step reads,
    for that rest. In debug mode ``store`` is a list, and its ``row`` is the tuple of them
    kept so far, refusing what a compiled step can't keep; in the replay that finds an
    error's line, nothing is kept (no second half runs after it)."""
    if isinstance(store, list):
        parts = value if isinstance(value, tuple) else (value,)
        kinds = [
            np.asarray(p).dtype.name for p in parts if isinstance(p, (bool, int, float, np.generic))
        ]
        if len(kinds) != len(parts) or not set(kinds) <= {*KINDS} or not 0 < len(parts) < SLOTS:
            raise TypeError(_unkept(name, _held(value)))
        store[row] = (*(store[row] if j else ()), value)


def _held(value) -> str:
    """What a local holds, said for ``keep``'s refusal."""
    if value is None:
        return "holds None"
    if isinstance(value, np.ndarray):
        return "holds an array"
    return f"holds a {type(value).__name__}"


def _unkept(name, held: str) -> str:
    return (
        f"{name} is read after the take, and {held}: a local carried across a take is a "
        f"number, True or False, or a tuple of up to {SLOTS - 1} of them; work it out again "
        "after the take, or keep it in a field of the class"
    )


@overload(keep, inline="always", prefer_literal=True)
def _keep_compiled(store, row, j, value, name):
    """Writes ``value`` into the agent's column of ``store`` (an int64 array and its float64
    view): at row ``SLOTS * j``, its kind, then its numbers. A kind says a tuple's length in
    its lowest 4 bits (0 for a number), then each number's id in ``KINDS``, 4 bits each."""

    def kind_of(ty) -> int:  # its id in KINDS, or 0 if it can't be kept
        text = str(numba.types.unliteral(ty))
        return KINDS.index(text) + 1 if text in KINDS else 0

    tuple_ = isinstance(value, numba.types.BaseTuple)
    parts = list(getattr(value, "types", ())) if tuple_ else [value]
    ids = [kind_of(p) for p in parts]
    if 0 in ids or len(parts) > SLOTS - 1 or (tuple_ and not parts):
        local = getattr(name, "literal_value", "a local")
        held = f"holds {value}"
        if isinstance(value, numba.types.Optional):
            held = "may be None"
        elif isinstance(value, numba.types.NoneType):
            held = "holds None"
        elif isinstance(value, numba.types.Array):
            held = "holds an array"
        raise TypingError(f"{_checks.MARK}{_unkept(local, held)}")
    code = len(parts) if tuple_ else 0
    for e, kind in enumerate(ids):
        code |= kind << (4 + 4 * e)
    lines = [
        "def impl(store, row, j, value, name):",
        "    bits, floats = store[0], store[1]",
        f"    base = {SLOTS} * j",
        f"    bits[base, row] = {code}",
    ]
    for e, kind in enumerate(ids):
        one = f"value[{e}]" if tuple_ else "value"
        if KINDS[kind - 1].startswith("float"):
            lines.append(f"    floats[base + {1 + e}, row] = np.float64({one})")
        else:
            lines.append(f"    bits[base + {1 + e}, row] = np.int64({one})")
    space: dict = {"np": np}
    exec("\n".join(lines), space)
    return space["impl"]


@_kernel
def _channel(values, channel):
    """The channel, as a whole number; refuses one the field doesn't have, or a fraction."""
    if not 0 <= channel < _cell.channels(values) or channel != math.floor(channel):
        _refuse("channel must be a whole number from 0 to the field's channels less one")
    return int(channel)


@_kernel
def sniff(i, pos, vel, key, ident, draws, row, field, angle, reach, turn, channel=0):
    values, cw, ch, wrap = field[0], field[1], field[2], field[3]
    if not (math.isfinite(angle) and angle >= 0):
        _refuse("angle must be finite and 0 or more")
    if not (math.isfinite(reach) and reach > 0):
        _refuse("reach must be finite and above 0")
    if not (math.isfinite(turn) and turn >= 0):
        _refuse("turn must be finite and 0 or more")
    k = _channel(values, channel)
    x, y = _found(pos[i])
    vx, vy = vel[i, 0], vel[i, 1]
    ca, sa = math.cos(angle), math.sin(angle)
    side = _cell.turn(values, k, x, y, vx, vy, reach, ca, sa, (cw, ch), wrap)
    if side == _cell.TIE:  # the centre is the weakest: the agent's own coin
        side = 1.0 if random(key, ident, draws, row) < 0.5 else -1.0
    if side == 0.0:
        return vx, vy
    ct, s = math.cos(turn), side * math.sin(turn)
    return vx * ct - vy * s, vx * s + vy * ct


@_kernel
def _solid(values, channel, below, i, j, wrap):
    """Whether cell ``(i, j)`` is a wall; with ``wrap`` False, the outside is wall."""
    nx, ny = values.shape[0], values.shape[1]
    if wrap:
        return _cell.value(values, i % nx, j % ny, channel) < below
    if i < 0 or i >= nx or j < 0 or j >= ny:
        return True
    return _cell.value(values, i, j, channel) < below


@_kernel
def blocked(i, pos, vel, walls, dt, below=0.5, channel=0):
    values, cw, ch, wrap = walls[0], walls[1], walls[2], walls[3]
    if not (math.isfinite(dt) and dt >= 0):
        _refuse("dt must be 0 or more and finite")
    if not (math.isfinite(below) and below > 0):
        _refuse("below must be finite and above 0")
    k = _channel(values, channel)
    x, y = _found(pos[i])
    vx, vy = vel[i, 0], vel[i, 1]
    # The cell it is in and the one it would reach; the move without y ends in (i1, j0),
    # the move without x in (i0, j1).
    i0, j0 = math.floor(x / cw), math.floor(y / ch)
    i1, j1 = math.floor((x + vx * dt) / cw), math.floor((y + vy * dt) / ch)
    start = _solid(values, k, below, i0, j0, wrap)
    end = _solid(values, k, below, i1, j1, wrap)
    hit = end and not start
    if not hit and i1 != i0 and j1 != j0 and not start:  # two walls that meet at a corner
        hit = _solid(values, k, below, i1, j0, wrap) and _solid(values, k, below, i0, j1, wrap)
    if not hit:
        return vx, vy
    keep_x = not _solid(values, k, below, i1, j0, wrap)
    keep_y = not _solid(values, k, below, i0, j1, wrap)
    take_x = keep_x and (not keep_y or abs(vx) >= abs(vy))  # keeping x drops y; on a tie it wins
    take_y = keep_y and not take_x
    return (vx if take_x else 0.0), (vy if take_y else 0.0)


@_kernel
def primordial(i, pos, vel, old_pos, start, nbr, dist, reach, radius, alpha, beta):
    radius = _radius(radius, reach)
    if not (math.isfinite(alpha) and math.isfinite(beta)):
        _refuse("alpha and beta must be finite")
    x, y, vx, vy = pos[i, 0], pos[i, 1], vel[i, 0], vel[i, 1]
    count = left = right = 0
    for k in range(start[i], start[i + 1]):
        if dist[k] < radius:
            j = nbr[k]
            # Which side of its heading the neighbour lies: with y down, right if above 0.
            side = vx * (old_pos[j, 1] - y) - vy * (old_pos[j, 0] - x)
            count += 1
            if side > 0:
                right += 1
            elif side < 0:
                left += 1
    away = 1.0 if left > right else -1.0 if left < right else 0.0
    angle = alpha + beta * count * away
    c, s = math.cos(angle), math.sin(angle)
    return vx * c - vy * s, vx * s + vy * c


@_kernel
def _vertex(path, k):
    """A path's point ``k`` as float64, as the array function reads the path."""
    return np.float64(path[k, 0]), np.float64(path[k, 1])


@_kernel
def follow_path(i, pos, vel, path, radius, max_speed, closed=False, look_ahead=0.25):
    m = path.shape[0]
    if path.ndim != 2 or m < 2 or path.shape[1] != 2:
        _refuse("path must be an (m, 2) array with m >= 2")
    if not radius > 0:
        _refuse("radius must be above 0")
    speed = _speed(max_speed)
    fx, fy = pos[i, 0] + vel[i, 0] * look_ahead, pos[i, 1] + vel[i, 1] * look_ahead
    best, best_d2, best_t = -1, math.inf, 0.0
    for s in range(m if closed else m - 1):
        sx, sy = _vertex(path, s)
        ex, ey = _vertex(path, (s + 1) % m)
        gx, gy = ex - sx, ey - sy
        length2 = gx * gx + gy * gy
        rx, ry = fx - sx, fy - sy
        along = rx * gx + ry * gy
        t = np.minimum(np.maximum(along / (length2 if length2 > 0 else math.inf), 0.0), 1.0)
        d2 = (rx - t * gx) ** 2 + (ry - t * gy) ** 2
        if best < 0 or d2 < best_d2:  # the first of the nearest, as argmin
            best, best_d2, best_t = s, d2, t
    bx, by = _vertex(path, best)
    ex, ey = _vertex(path, (best + 1) % m)
    gx, gy = ex - bx, ey - by
    nearest_x, nearest_y = bx + best_t * gx, by + best_t * gy
    hx, hy = _towards(gx, gy, 1.0)
    dx, dy = hx * speed, hy * speed
    if best_d2 >= radius * radius:  # straying: back toward the path, a radius further on
        aim_x = nearest_x + hx * radius - pos[i, 0]
        aim_y = nearest_y + hy * radius - pos[i, 1]
        dx, dy = _towards(aim_x, aim_y, speed)
    return dx - vel[i, 0], dy - vel[i, 1]


@_kernel
def _wall(p, v, lo, hi, margin, speed):
    """``contain`` along one axis: the velocity change away from a near wall."""
    if margin > 0:
        push_lo = np.minimum(np.maximum(1 - (p - lo) / margin, 0.0), 1.0)
        push_hi = np.minimum(np.maximum(1 - (hi - p) / margin, 0.0), 1.0)
    else:
        push_lo = 1.0 if p < lo else 0.0
        push_hi = 1.0 if p > hi else 0.0
    desired = np.maximum(v, speed * push_lo) if push_lo > 0 else v
    desired = np.minimum(desired, -speed * push_hi) if push_hi > 0 else desired
    return desired - v


@_kernel
def contain(i, pos, vel, bounds, margin, max_speed):
    low, high = bounds
    x0, y0 = _point(low)
    x1, y1 = _point(high)
    finite = math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)
    if not (finite and x0 < x1 and y0 < y1):
        _refuse("bounds must be finite, the lowest corner below the highest")
    if not 0 <= margin <= min(x1 - x0, y1 - y0) / 2:
        _refuse("margin must be 0 or more and at most half the box")
    speed = _speed(max_speed)
    fx = _wall(pos[i, 0], vel[i, 0], x0, x1, margin, speed)
    fy = _wall(pos[i, 1], vel[i, 1], y0, y1, margin, speed)
    return fx, fy


@_kernel
def avoid(i, pos, vel, centers, radii, look_ahead=1.0):
    if centers.ndim != 2 or centers.shape[1] != 2:
        _refuse("centers must be a (k, 2) array")
    count = _count(radii)
    if count >= 0 and count != centers.shape[0]:
        _refuse("radii must be one number, or one per obstacle")
    px, py, vx, vy = pos[i, 0], pos[i, 1], vel[i, 0], vel[i, 1]
    speed = math.sqrt(vx * vx + vy * vy)
    hx, hy = vx / (speed if speed > 0 else math.inf), vy / (speed if speed > 0 else math.inf)
    reach = speed * look_ahead
    which, first_of = -1, math.inf
    for k in range(centers.shape[0]):
        r = np.float64(_each(radii, k))  # float64, as the array function reads them
        if r < 0:
            _refuse("radii must be 0 or more")
        rx, ry = np.float64(centers[k, 0]) - px, np.float64(centers[k, 1]) - py
        along = rx * hx + ry * hy
        d2 = rx**2 + ry**2
        r2 = r**2
        side2 = d2 - along**2
        entry = along - math.sqrt(np.maximum(r2 - side2, 0))
        inside = d2 < r2
        ahead = side2 < r2 and along > 0 and entry < reach
        if (ahead or inside) and speed > 0:
            first = math.sqrt(d2) - r if inside else entry
            if which < 0 or first < first_of:  # the first of the nearest, as argmin
                which, first_of = k, first
    if which < 0:
        return 0.0, 0.0
    r = np.float64(_each(radii, which))
    tx, ty = np.float64(centers[which, 0]) - px, np.float64(centers[which, 1]) - py
    d = math.sqrt(tx * tx + ty * ty)
    if d > 0:
        ux, uy = tx / d, ty / d
    else:  # at an obstacle's very centre, out is the way the agent is heading
        ux, uy = -hx, -hy
    along = hx * ux + hy * uy
    sx, sy = hx - along * ux, hy - along * uy
    if sx * sx + sy * sy < 1e-18:  # head on: any direction square to the obstacle's
        ax, ay = (1.0, 0.0) if abs(ux) <= abs(uy) else (0.0, 1.0)
        along = ax * ux + ay * uy
        sx, sy = ax - along * ux, ay - along * uy
    sx, sy = _towards(sx, sy, 1.0)
    if d <= r:  # inside: straight out
        return -ux * speed - vx, -uy * speed - vy
    angle = math.asin(np.minimum(r / d, 1.0))
    c, s = math.cos(angle), math.sin(angle)
    return (c * ux + s * sx) * speed - vx, (c * uy + s * sy) * speed - vy
