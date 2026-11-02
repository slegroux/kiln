"""A population of agents kept as arrays, one row per agent.

``Population`` holds every agent's position, velocity, stable id and kind, plus the
fields a sketch gives it, as numpy arrays of one row per agent. Behaviour works on whole
arrays at once (``pop.vel += force * dt``), so thousands of agents cost about as much as a
few.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from kiln import utils
from kiln.agents._range import check_dt, refuse_out_of_range
from kiln.agents.senses import Senses

_BUILT_IN = ("pos", "vel", "kind")


def _read_only(a: np.ndarray) -> np.ndarray:
    """A read-only view of ``a``, which is locked too, so the view can't be unlocked."""
    a.flags.writeable = False
    return a.view()


class Population:
    """Agents kept as arrays: positions, velocities, ids, kinds and the sketch's own fields.

    Every per-agent value is a numpy array whose first axis is the agent, so ``pop.pos[i]``
    is agent ``i``'s position and ``pop.battery[idx]`` the batteries of the agents ``idx``::

        pop = agents.Population(500, kinds=("prey", "predator"), intent=("goal",),
                                goal=np.full((500, 2), np.nan), battery=np.ones(500))
        pop.pos[:] = rng.uniform(0, 800, (500, 2))
        pop.kind[:50] = pop.kinds.index("predator")

    Assigning a whole field (``pop.home = pop.pos``) stores a copy, cast to the field's
    dtype, so the field never shares memory with the array it came from: moving the
    agents later leaves their homes where they were.

    Agents are spawned at the end and killed anywhere: ``kill`` closes the gaps, keeping
    the survivors in order, so an agent's index can change. Its ``id`` never does, and an
    id is never given to another agent, so code outside the frame loop refers to agents by
    id and turns ids into indices with ``index_of``. An agent class's tree keeps each
    agent's state in a field, so it follows kill and spawn by itself.

    Intent fields, declared with ``intent=``, are the ones set from outside the
    simulation (a mind, a network message) through ``write``, which is safe to call from
    any thread. The simulation reads them and leaves them alone: it keeps its own
    decisions in ordinary fields.

    Units are the sketch's own: positions in world units (window points, say), velocities
    in world units per second, times in seconds.

    Args:
        n: The number of agents to start with.
        dim: The number of dimensions.
        kinds: The names of the kinds of agent; ``pop.kind`` holds an index into them.
        intent: The names of the intent fields. A field that is not given a starting
            value is an (n,) float array of NaN, for "no intent yet".
        **fields: Starting values, each with a first axis of ``n`` and any shape and
            dtype after it (a scalar fills an (n,) array). ``pos`` and ``vel`` default to
            zeros of shape (n, dim). ``kind`` defaults to the first kind; it takes kind
            indices, a kind name for all agents, or a name per agent. ``add_field``
            adds a field later.

    Attributes:
        pos: (n, dim) float64 positions.
        vel: (n, dim) float64 velocities.
        id: (n,) int64 stable ids, read-only, in increasing order.
        kind: (n,) int64 kind of each agent, an index into ``kinds``.
        kinds: The kind names, a tuple.
        intent: The intent field names, a tuple.
        dim: The number of dimensions.
        senses: What the agents perceived at the last ``sense``, or None before the first
            and after a spawn or kill.

    Raises:
        ValueError: If a field has the wrong length or a reserved name, ``kinds`` is
            empty or repeats a name, or ``n`` or ``dim`` is out of range.

    See also: ``Agent``, ``Field``, ``Messages``.
    """

    # The built-in fields, and the per-agent shapes of every field. A sketch's own fields
    # are set at run time, so type checkers read any other attribute as an array.
    pos: np.ndarray
    vel: np.ndarray
    kind: np.ndarray
    _shapes: dict[str, tuple[int, ...]]

    if TYPE_CHECKING:

        def __getattr__(self, name: str) -> np.ndarray: ...

    def __init__(
        self,
        n: int,
        dim: int = 2,
        kinds: Sequence[str] = ("agent",),
        intent: Sequence[str] = (),
        **fields: ArrayLike,
    ):
        n, dim = int(n), int(dim)
        if n < 0:
            raise ValueError(f"a population needs n >= 0, got {n}")
        if dim < 1:
            raise ValueError(f"a population needs dim >= 1, got {dim}")
        kinds = tuple(str(k) for k in ([kinds] if isinstance(kinds, str) else kinds))
        if not kinds or len(set(kinds)) != len(kinds):
            raise ValueError(f"kinds must be one or more distinct names, got {kinds}")
        intent = tuple([intent] if isinstance(intent, str) else intent)
        if len(set(intent)) != len(intent):
            raise ValueError(f"intent names a field twice: {intent}")
        object.__setattr__(self, "_shapes", {})
        self._dtypes: dict[str, np.dtype] = {}
        self.kinds = kinds
        self.intent = intent
        self.dim = dim
        self.senses: Senses | None = None
        self._version = 0  # bumped by spawn and kill, which make senses stale
        self._id = _read_only(np.arange(n, dtype=np.int64))
        self._next_id = n
        self._written = {name: np.full(n, -np.inf) for name in intent}
        for name in (*fields, *intent):
            self._check_name(name)
        for name in intent:
            if name in _BUILT_IN:
                raise ValueError(f"{name!r} is the simulation's own state, not an intent field")

        pos = fields.pop("pos", np.zeros((n, dim)))
        vel = fields.pop("vel", np.zeros((n, dim)))
        kind = self._kinds_of(fields.pop("kind", 0), n)
        for name in intent:
            fields.setdefault(name, np.full(n, np.nan))
        columns = {"pos": np.array(pos, np.float64), "vel": np.array(vel, np.float64)}
        columns["kind"] = kind
        for name, value in fields.items():
            value = np.array(value)
            columns[name] = np.full(n, value) if value.ndim == 0 else value
        for name, value in columns.items():
            if value.ndim == 0 or len(value) != n:
                raise ValueError(
                    f"{name} needs a first axis of {n} agents, got shape {value.shape}"
                )
            if name in ("pos", "vel") and value.shape != (n, dim):
                raise ValueError(f"{name} needs shape ({n}, {dim}), got {value.shape}")
            self._shapes[name] = value.shape[1:]
            self._dtypes[name] = value.dtype
            object.__setattr__(self, name, value)

    def _check_name(self, name: str) -> None:
        if name == "id":
            raise ValueError("ids are given by the population; they can't be set")
        if not name.isidentifier() or name.startswith("_"):
            raise ValueError(f"a field name must be an identifier not starting with _: {name!r}")
        taken = name in ("kinds", "intent", "dim", "senses") or hasattr(type(self), name)
        if taken and name not in _BUILT_IN:
            raise ValueError(f"{name!r} is a Population attribute, not free for a field")

    def add_field(self, name: str, value: ArrayLike) -> None:
        """Adds a field after the population was made, as if it had been given to it then.

        Parts that keep their own per-agent state use it (a ``Genome`` adds ``genome``),
        and so can a sketch that grows a field later::

            pop.add_field("age", np.zeros(len(pop)))

        From then on the field is like any other: ``spawn`` and ``kill`` grow and shrink
        it with the agents. The array is taken as it is, through ``np.asarray``, without
        a copy, so ``value`` itself becomes the field until the next ``spawn`` or
        ``kill`` replaces it with a new array.

        Args:
            name: The field's name: an identifier not starting with ``_``, and not
                already a field or another attribute of the population.
            value: The values, with a first axis of ``len(pop)`` and any shape and dtype
                after it; a scalar fills an (n,) array.

        Raises:
            ValueError: If the name is reserved or taken, or ``value`` does not have one
                row per agent.
        """
        self._check_name(name)
        if name in self._shapes:
            raise ValueError(f"the population already has a field {name!r}")
        if name in self.__dict__:
            raise ValueError(f"pop.{name} is already an attribute that is not a field")
        value = np.asarray(value)
        if value.ndim == 0:
            value = np.full(len(self), value)
        if len(value) != len(self):
            raise ValueError(f"{name} needs a first axis of {len(self)} agents, got {value.shape}")
        self._shapes[name] = value.shape[1:]
        self._dtypes[name] = value.dtype
        object.__setattr__(self, name, value)

    def has_field(self, name: str) -> bool:
        """Whether ``name`` is a field: ``pos``, ``vel``, ``kind`` or one the sketch added.

        Fields are the per-agent arrays that ``spawn`` and ``kill`` keep in step with the
        agents. A plain attribute set on the population is not one.
        """
        return name in self._shapes

    def _kinds_of(self, kind, k: int) -> np.ndarray:
        """Kind indices for ``k`` agents, from indices, one name or a name per agent."""
        value = np.asarray(kind)
        if value.dtype.kind in "US":
            names = np.broadcast_to(value, (k,))
            unknown = sorted(set(names.tolist()) - set(self.kinds))
            if unknown:
                raise ValueError(f"{unknown} are not kinds of this population {list(self.kinds)}")
            index = {name: i for i, name in enumerate(self.kinds)}
            return np.array([index[name] for name in names.tolist()], np.int64)
        if value.dtype.kind not in "iu":
            raise ValueError(f"kind takes kind names or indices, not {value.dtype} values")
        out = np.array(np.broadcast_to(value, (k,)), np.int64)
        if k and (out.min() < 0 or out.max() >= len(self.kinds)):
            raise ValueError(f"kind indices must be in 0..{len(self.kinds) - 1}")
        return out

    def _cast(self, name: str, value) -> np.ndarray:
        """``value`` as an array of the field's dtype, cast within its kind of number."""
        value = np.asarray(value)
        dtype = self._dtypes[name]
        # Only assignment through the Population is checked: in-place numpy assignment
        # (``pop.x[:] = ...``) is numpy's own and is not.
        fits = np.can_cast(value.dtype, dtype, "same_kind") or (
            value.dtype.kind in "iu" and dtype.kind in "iu"  # pop.patch[...] = 9 into uint8
        )
        if value.dtype != dtype and not fits:
            raise ValueError(f"{name} holds {dtype} values and cannot hold {value.dtype} ones")
        refuse_out_of_range(name, value, dtype)
        return value.astype(dtype, copy=False)

    def __setattr__(self, name: str, value) -> None:
        shapes = self._shapes
        if name in shapes:
            value = self._cast(name, value).copy()  # never another array's memory
            if value.shape != (len(self), *shapes[name]):
                raise ValueError(
                    f"pop.{name} needs shape {(len(self), *shapes[name])}, got {value.shape}; "
                    f"to set every agent's value, assign into it: pop.{name}[:] = ..."
                )
            if (
                name == "kind"
                and len(value)
                and not 0 <= value.min() <= value.max() < len(self.kinds)
            ):
                raise ValueError(f"kind indices must be in 0..{len(self.kinds) - 1}")
        object.__setattr__(self, name, value)

    @property
    def id(self) -> np.ndarray:
        """(n,) int64 stable ids, read-only: an agent keeps its id until it dies."""
        return self._id

    def __len__(self) -> int:
        return len(self._id)

    def __repr__(self) -> str:
        fields = [name for name in self._shapes if name not in _BUILT_IN and name[0] != "_"]
        return (
            f"<Population of {len(self)} in {self.dim}D, kinds {list(self.kinds)}, "
            f"fields {fields}, intent {list(self.intent)}>"
        )

    def sense(self, radius: float, *, fov: float | None = None) -> Senses:
        """Finds every agent's neighbours within ``radius`` and keeps them in ``pop.senses``.

        Call it once per simulation step, before anything that reads neighbours: tree
        conditions read ``pop.senses``, and ``separate``, ``align`` and ``cohere`` reuse
        its neighbours for any radius up to this one instead of searching again. The
        search is in plain space: neighbours don't wrap around the edges of a world
        whose positions do.

        Args:
            radius: The perception radius in world units, above 0.
            fov: The field of view: the width in radians of a cone around each agent's
                heading (its velocity), outside which neighbours are not seen. None, the
                default, sees all around. See ``Senses``.

        Returns:
            The new ``Senses``, also stored in ``pop.senses``.

        Raises:
            ValueError: If ``radius`` is not above 0, ``fov`` is not above 0 and at most
                ``2 * pi``, or a position is not finite.
        """
        self.senses = Senses(self, radius, fov=fov)
        return self.senses

    def spawn(self, k: int, kind: ArrayLike | None = None, **values: ArrayLike) -> np.ndarray:
        """Adds ``k`` agents at the end, with new ids.

        Fields not given start at zero (False for booleans, "" for strings), and intent
        fields at NaN (float) or zero, with no write yet (``intent_age`` is inf).

        Args:
            k: How many agents to add.
            kind: Their kind, a name (or an index into ``kinds``), or one per agent; the
                first kind when omitted.
            **values: Starting values of any fields, each one value for all the new agents
                or one per agent: ``pop.spawn(3, pos=(0, 0))`` or ``pos=rng.uniform(0, 9,
                (3, 2))``.

        Returns:
            The new agents' indices, ``len(pop) - k`` to ``len(pop) - 1``.

        Raises:
            ValueError: If ``k`` is negative, ``kind`` is unknown, ``values`` names a field
                the population does not have, or a value can't be cast to its field's dtype.
        """
        k = int(k)
        if k < 0:
            raise ValueError(f"spawn needs k >= 0, got {k}")
        unknown = [name for name in values if name not in self._shapes]
        if unknown:
            raise ValueError(
                f"spawn got {unknown}, which are not fields of this population: "
                f"{[name for name in self._shapes if name != 'kind' and name[0] != '_']}"
            )
        old = len(self)
        new = {"kind": self._kinds_of(self.kinds[0] if kind is None else kind, k)}
        for name, shape in self._shapes.items():
            if name == "kind":
                continue
            dtype = self._dtypes[name]
            block = np.zeros((k, *shape), dtype)  # 0, False or "" for the unvalued
            if name in values:
                block[...] = self._cast(name, values[name])
            elif name in self.intent and dtype.kind == "f":
                block[...] = np.nan
            new[name] = block
        if k == 0:
            return np.arange(old, old)
        for name, block in new.items():
            self.__dict__[name] = np.concatenate([self.__dict__[name], block])
        fresh = np.arange(self._next_id, self._next_id + k, dtype=np.int64)
        self._id = _read_only(np.concatenate([self._id, fresh]))
        self._next_id += k
        for name in self.intent:
            self._written[name] = np.concatenate([self._written[name], np.full(k, -np.inf)])
        self._changed()
        return np.arange(old, old + k)

    def kill(self, mask: ArrayLike) -> None:
        """Removes agents and closes the gaps, keeping the survivors in order.

        Their ids are not given out again. Kill between runs of an agent class, never
        from inside its step or leaves: mark the agents in a field there and kill them
        after the run. A class's tree keeps the survivors' state, and drops the dead
        agents' without calling any ``halt`` hook.

        Args:
            mask: A boolean array of ``len(pop)``, True for the agents to remove, or an
                array of their indices (integers, so an int array of 0s and 1s is indices).

        Raises:
            ValueError: If ``mask`` is boolean but not of ``len(pop)``, or neither boolean
                nor integer.
            IndexError: If an index is negative or not below ``len(pop)``.
        """
        mask = np.asarray(mask)
        if mask.dtype == bool:
            if mask.shape != (len(self),):
                raise ValueError(f"kill needs a boolean mask of shape ({len(self)},)")
            keep = ~mask
        elif mask.size == 0:
            return
        elif mask.dtype.kind not in "iu":
            raise ValueError(f"kill takes a boolean mask or integer indices, not {mask.dtype}")
        else:
            if mask.min() < 0 or mask.max() >= len(self):
                raise IndexError(f"kill indices must be 0 to {len(self) - 1}")
            keep = np.ones(len(self), bool)
            keep[mask] = False
        if keep.all():
            return
        for name in self._shapes:
            self.__dict__[name] = self.__dict__[name][keep]
        self._id = _read_only(self._id[keep])
        for name in self.intent:
            self._written[name] = self._written[name][keep]
        self._changed()

    def _changed(self) -> None:
        self._version += 1
        self.senses = None

    def index_of(self, ids: ArrayLike) -> np.ndarray:
        """Turns stable ids into the agents' current indices.

        Args:
            ids: One id or an array of ids.

        Returns:
            An int64 array of the shape of ``ids``: each agent's index, or -1 for an id
            whose agent has died (or never existed).
        """
        ids = np.asarray(ids, np.int64)
        if len(self) == 0:
            return np.full(ids.shape, -1, np.int64)
        at = np.minimum(np.searchsorted(self._id, ids), len(self) - 1)
        return np.where(self._id[at] == ids, at, -1).astype(np.int64)

    def write(self, ids: ArrayLike, **intent: ArrayLike) -> None:
        """Sets intent fields of some agents, from any thread, at the start of the next frame.

        The values are checked and copied now, on the calling thread, and land on the
        main thread at the start of the next frame (through ``kiln.call_soon``), before
        ``update``: a simulation step never sees half a write. Agents that die before the
        write lands are skipped. Each landing records the time, on Kiln's clock, for
        ``intent_age``::

            # goal is an (n, 2) intent field. In a thread that listens to a model:
            pop.write([17, 42], goal=[[100, 80], [300, 220]])

        Args:
            ids: The agents' stable ids (``pop.id``), one or an array.
            **intent: New values of intent fields, each one value for all the agents or
                one per agent. They are cast to the field's dtype within their kind of
                number (an int into a float field, not a float into an int field).

        Raises:
            ValueError: If a name is not an intent field of the population, no field is
                given, or a value does not fit the field's shape or dtype.
        """
        if not intent:
            raise ValueError("write needs at least one intent field, such as goal=...")
        for name in intent:
            if name not in self.intent:
                state = " (it is simulation state)" if name in self._shapes else ""
                raise ValueError(
                    f"{name!r} is not an intent field{state}; write sets only the intent "
                    f"fields declared with Population(intent=...): {list(self.intent)}"
                )
        ids = np.array(ids, np.int64, ndmin=1)
        if ids.ndim != 1:
            raise ValueError(f"ids must be one id or a 1-D array, got shape {ids.shape}")
        values = {}
        for name, value in intent.items():
            shape = (len(ids), *self._shapes[name])
            value = self._cast(name, value)
            try:
                values[name] = np.array(np.broadcast_to(value, shape))
            except ValueError:
                raise ValueError(
                    f"{name}: a value of shape {np.shape(value)} does not fit {len(ids)} "
                    f"agents of shape {self._shapes[name]}"
                ) from None
        utils.call_soon(self._land, ids, values)

    def _land(self, ids: np.ndarray, values: dict[str, np.ndarray]) -> None:
        """Applies a ``write`` on the main thread, skipping the agents that have died."""
        at = self.index_of(ids)
        alive = at >= 0
        if not alive.any():
            return
        at = at[alive]
        now = utils.clock.time
        for name, value in values.items():
            self.__dict__[name][at] = value[alive]
            self._written[name][at] = now

    def intent_age(self, field: str) -> np.ndarray:
        """Seconds since each agent's last ``write`` of an intent field, on Kiln's clock.

        A tree can fall back to its own behaviour when an agent's intent is stale; in an
        agent class's leaf, ``self.intent_age("goal_x")`` reads one agent's::

            fresh = pop.intent_age("goal_x") < 2.0

        Args:
            field: An intent field.

        Returns:
            An (n,) float array: seconds since the write landed, inf if it never did.

        Raises:
            ValueError: If ``field`` is not an intent field.
        """
        if field not in self.intent:
            raise ValueError(f"{field!r} is not an intent field: {list(self.intent)}")
        return np.maximum(utils.clock.time - self._written[field], 0.0)

    def step(self, dt: float, max_speed: ArrayLike) -> None:
        """Moves every agent along its velocity for ``dt`` seconds, capping its speed first.

        A velocity faster than ``max_speed`` is scaled down to it, keeping its direction;
        then ``pos += vel * dt``. Both arrays change in place.

        Args:
            dt: The step length in seconds, usually from ``kiln.clock.fixed_steps``; 0 or
                more, and finite.
            max_speed: The speed limit in world units per second: one for all agents, or
                an (n,) array (predators faster than prey). ``math.inf`` for none, never
                NaN.

        Raises:
            ValueError: If ``dt`` is negative or not finite, or a ``max_speed`` is
                negative or NaN.
        """
        check_dt(dt)
        vel = self.vel
        speed = np.sqrt(np.einsum("ij,ij->i", vel, vel))
        limit = np.asarray(max_speed, np.float64)
        if not (limit >= 0).all():  # also rejects NaN
            raise ValueError(f"max_speed must be 0 or more, got {max_speed!r}")
        over = speed > limit
        if over.any():
            vel *= np.where(over, limit / np.where(over, speed, 1.0), 1.0)[:, None]
        self.pos += vel * dt
