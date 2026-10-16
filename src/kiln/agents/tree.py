"""A behaviour tree that ticks every agent of a population at once.

A tree is built from two composites, ``Sequence`` and ``Selector``, and leaves made
with ``@leaf`` and ``@condition``. ``Tree(pop, root)`` gives every agent of ``pop`` its
own copy of the tree's state, and ``Tree.tick`` runs them all in one pass: each node is
called once per tick with the indices of the agents that reach it, never once per agent.

A leaf is a function ``fn(pop, idx)``. ``idx`` holds the indices of the agents that reach
the leaf this tick (an ascending int array, never empty), so ``pop.battery[idx]`` reads
their batteries and ``pop.vel[idx] = ...`` steers them. It returns one ``Status`` per
agent in ``idx``, or one ``Status`` for all of them. A condition returns booleans
instead: True is SUCCESS and False is FAILURE.

Ticking follows py_trees 2.x, which the tests use as the reference (500 random trees,
every agent's root status, every leaf call and every halt identical, tick for tick):

* A ``Sequence`` ticks its children in order while they succeed, and stops at the
  first child that fails or is running, taking its status. A ``Selector`` stops at the
  first child that succeeds or is running, and fails when they all fail.
* Memory. A composite with ``memory=True`` that was RUNNING resumes at its running
  child, skipping the children before it. Without memory it starts again from child 0
  every tick: a ``Sequence`` re-checks its guards, a ``Selector`` re-checks its higher
  priorities.
* Halt. When an agent leaves a branch it was RUNNING in, because a higher-priority child
  of a ``Selector`` took over or an earlier child of a ``Sequence`` failed or ran, the
  branch is halted for that agent: every composite on its running path forgets its
  running child, so it starts from child 0 next time, and the running leaf's ``halt``
  hook is called. Only composites without memory preempt; a composite with memory runs
  its running child to completion unless something above it preempts.

Where Kiln deliberately differs from py_trees:

* ``halt`` is called only on the leaf that was RUNNING. py_trees also calls
  ``terminate(INVALID)`` on nodes that had already finished, and ``terminate`` with
  SUCCESS or FAILURE when a leaf finishes. A finished leaf has nothing left to clean up,
  and a leaf knows it finished from the status it just returned.
* There is no INVALID status and no ``initialise`` hook: Kiln keeps only what changes the
  next tick, which is each composite's running child per agent.
* Agents removed by ``Population.kill`` are dropped without halting them; their arrays
  are gone.

A tree follows its population's stable ids (``pop.id``): at each tick it compares them
with the ids it saw last, keeps the survivors' state in their new places and starts
newcomers from scratch, so ``kill`` and ``spawn`` need no call into the tree.

The same nodes build the tree of an ``agents.Agent`` class, whose leaves are its methods
written for one agent (``def fly_home(self, dt)``), compiled: ``Agent.run`` ticks it for
every agent with the semantics above, then the class's ``step``, if it has one, and the
class's population keeps each agent's running children (see ``Agent``).
"""

from __future__ import annotations

import enum
from collections.abc import Callable, Sized
from typing import Any, cast

import numpy as np

from kiln.agents.population import Population

_LEAF, _SEQUENCE, _SELECTOR = 0, 1, 2
_NO_CHILD = -1  # a composite's running child for an agent it is not RUNNING for
_MAX_CHILDREN = 127  # running children are stored as int8


def _node_name(name: object, default: str) -> str:
    """The name a node shows in ``Tree.nodes`` and the overlay: ``default`` if none is given."""
    if name is None:
        return default
    if not isinstance(name, str):
        raise TypeError(f"a node name must be a str, not {name!r}")
    if not name:
        raise ValueError("a node name must not be empty")
    return name


def _indices(n: int) -> np.ndarray:
    """All agent indices, read-only, so a root leaf cannot change the tree's copy."""
    idx = np.arange(n)
    idx.flags.writeable = False
    return idx


class Status(enum.IntEnum):
    """The result of ticking a node for one agent.

    Status arrays compare with the members directly: ``tree.tick() == agents.RUNNING``.
    ``agents.SUCCESS``, ``agents.FAILURE`` and ``agents.RUNNING`` are its members.
    """

    FAILURE = 0
    SUCCESS = 1
    RUNNING = 2


FAILURE = Status.FAILURE
"""What a leaf of an agent class returns when it failed: ``return agents.FAILURE``."""
SUCCESS = Status.SUCCESS
"""What a leaf of an agent class returns when it is done: ``return agents.SUCCESS``."""
RUNNING = Status.RUNNING
"""What a leaf of an agent class returns while it is still at work: ``return agents.RUNNING``."""


class _Node:
    """A node of a tree. Nodes describe behaviour only; ``Tree`` holds all the state."""

    name: str


class _Leaf(_Node):
    def __init__(
        self,
        fn: Callable[[Any, np.ndarray], Any],
        halt: Callable[[Any, np.ndarray], None] | None,
        is_condition: bool,
        name: str | None = None,
        kind: str | None = None,
    ):
        if not callable(fn):
            raise TypeError(f"a leaf needs a function, not {fn!r}")
        if halt is not None and not callable(halt):
            raise TypeError(f"halt must be a function, not {halt!r}")
        self.fn = fn
        self.halt = halt
        self.is_condition = is_condition
        self.kind = kind  # the kind an is_kind condition tests, checked by Tree
        self.owner: str | None = None  # the agent class whose tree it is in, if any
        self.name = _node_name(name, getattr(fn, "__name__", "leaf"))

    def __repr__(self) -> str:
        return f"<{'condition' if self.is_condition else 'leaf'} {self.name}>"


class _Composite(_Node):
    _kind = _SEQUENCE

    def __init__(self, *children: _Node, memory: bool = False, name: str | None = None):
        for child in children:
            if not isinstance(child, _Node):
                raise TypeError(
                    f"{type(self).__name__} children must be tree nodes, not {child!r}; "
                    "decorate functions with @agents.leaf or @agents.condition"
                )
        if len(children) > _MAX_CHILDREN:
            raise ValueError(f"a composite takes at most {_MAX_CHILDREN} children")
        self.children = tuple(children)
        self.memory = bool(memory)
        self.name = _node_name(name, type(self).__name__)

    def __repr__(self) -> str:
        return f"<{self.name} memory={self.memory} of {len(self.children)}>"


class Sequence(_Composite):
    """Ticks its children in order while they succeed.

    For each agent it stops at the first child that returns FAILURE or RUNNING and takes
    that status; it returns SUCCESS when every child succeeds (an empty ``Sequence``
    succeeds). Guards go first: ``Sequence(battery_low, fly_home)``.

    In an ``agents.Agent`` class it is written the same way, as the class's ``tree`` or a
    part of it, its children the class's leaves: ``tree = agents.Sequence(low, fly_home)``.

    Args:
        *children: The child nodes, in order.
        memory: When True, an agent the sequence was RUNNING for resumes at its running
            child on the next tick, skipping the children before it: use it for a chain
            of steps (fly home, land, charge). When False, every tick starts again at
            the first child, so the guards are re-checked and a failing guard halts
            the running step.
        name: The name the overlay and ``Tree.nodes`` show for this node, instead of
            ``"Sequence"``. Set it here: changing ``.name`` after the node is in a ``Tree``
            has no effect, as the tree takes its names when it is built.

    Raises:
        TypeError: If a child is not a tree node, or ``name`` is not a str.
        ValueError: If there are more than 127 children, or ``name`` is empty.
    """


class Selector(_Composite):
    """Tries its children in priority order until one succeeds or runs.

    For each agent it stops at the first child that returns SUCCESS or RUNNING and takes
    that status; it returns FAILURE when every child fails (an empty ``Selector`` fails).
    The first child is the highest priority. In an ``agents.Agent`` class it is written the
    same way, its children the class's leaves and composites.

    Args:
        *children: The child nodes, highest priority first.
        memory: When True, an agent the selector was RUNNING for resumes at its running
            child, without re-checking the higher priorities. When False, the higher
            priorities are re-checked every tick, and one that succeeds or runs halts
            the lower child the agent was running.
        name: The name the overlay and ``Tree.nodes`` show for this node, instead of
            ``"Selector"``. Set it here: changing ``.name`` after the node is in a
            ``Tree`` has no effect, as the tree takes its names when it is built.

    Raises:
        TypeError: If a child is not a tree node, or ``name`` is not a str.
        ValueError: If there are more than 127 children, or ``name`` is empty.
    """

    _kind = _SELECTOR


def leaf(
    fn: Callable[[Any, np.ndarray], Any] | None = None,
    *,
    halt: Callable[[Any, np.ndarray], None] | None = None,
    name: str | None = None,
) -> _Leaf | Callable[[Callable[[Any, np.ndarray], Any]], _Leaf]:
    """Makes a tree leaf from a function that acts on many agents at once.

    The function is called as ``fn(pop, idx)`` with the indices of the agents that reach
    the leaf this tick, and returns a ``Status`` per agent in ``idx`` (an array of
    ``len(idx)``) or a single ``Status`` for all of them::

        @agents.leaf
        def fly_home(pop, idx):
            pop.target[idx] = pop.home[idx]
            arrived = np.linalg.norm(pop.pos[idx] - pop.home[idx], axis=1) < 1
            return np.where(arrived, agents.SUCCESS, agents.RUNNING)

    Use it bare, or with a ``halt`` hook. The hook is called as ``halt(pop, idx)`` with
    the agents that were RUNNING this leaf when a higher-priority branch took them away,
    so the leaf can undo what it started::

        def stop_charging(pop, idx):
            pop.charging[idx] = False

        @agents.leaf(halt=stop_charging)
        def charge(pop, idx):
            pop.charging[idx] = True
            pop.battery[idx] += 0.01
            return np.where(pop.battery[idx] >= 1, agents.SUCCESS, agents.RUNNING)

    The hook runs after the branch that took over has ticked those agents, so it should
    reset the leaf's own bookkeeping (``pop.charging`` above), never fields that other
    leaves write (such as ``pop.vel``): it would overwrite what the new branch just did.
    A leaf placed at two positions in a tree can be called for an agent at one position
    and halted for the same agent at the other within one tick.

    In an ``agents.Agent`` class, a leaf is a method written for one agent, as a ``step``
    is, compiled; it returns ``agents.SUCCESS``, ``agents.FAILURE`` or ``agents.RUNNING``
    on every path, and its halt hook is a method of the class written above it::

        class Drone(agents.Agent):
            battery: float = 1.0
            charging: bool = False

            def stop_charging(self, dt):
                self.charging = False

            @agents.leaf(halt=stop_charging)
            def charge(self, dt):
                self.charging = True
                self.battery += 0.1 * dt
                return agents.SUCCESS if self.battery >= 1.0 else agents.RUNNING

    A leaf, a condition and a halt hook take ``self`` and then ``run``'s arguments, in the
    same order, each as many of the first ones as it needs.

    Args:
        fn: The leaf function. ``fn(pop, idx)`` returns Status values, or ints 0 to 2;
            a class's leaf returns ``agents.SUCCESS``, ``agents.FAILURE`` or
            ``agents.RUNNING``. A test that returns booleans is a ``condition``.
        halt: Optional function called with the agents whose run of this leaf was cut off;
            in a class, a method of the class called for the one agent.
        name: The name the overlay and ``Tree.nodes`` show, instead of the function's
            name: ``@agents.leaf(name="go home")``. Set it here: changing ``.name`` after
            the leaf is in a ``Tree`` has no effect.

    Returns:
        A tree node, or a decorator when ``fn`` is omitted.

    Raises:
        TypeError: If ``fn`` or ``halt`` is not callable, or ``name`` is not a str.
        ValueError: If ``name`` is empty.
    """
    if fn is None:
        return lambda f: _Leaf(f, halt, is_condition=False, name=name)
    return _Leaf(fn, halt, is_condition=False, name=name)


def condition(
    fn: Callable[[Any, np.ndarray], Any] | None = None, *, name: str | None = None
) -> _Leaf | Callable[[Callable[[Any, np.ndarray], Any]], _Leaf]:
    """Makes a tree leaf from a test on many agents at once.

    The function is called as ``fn(pop, idx)`` and returns one boolean (or 0 or 1) per
    agent in ``idx``: True gives SUCCESS and False gives FAILURE. A condition is never
    RUNNING, and any other value raises ValueError at the tick::

        @agents.condition
        def battery_low(pop, idx):
            return pop.battery[idx] < 0.2

    Use it bare, or with a ``name`` for the overlay: ``@agents.condition(name="low?")``.

    In an ``agents.Agent`` class, a condition is a method written for one agent that
    returns True or False::

        @agents.condition
        def low(self):
            return self.battery < 0.2

    Args:
        fn: The test function.
        name: The name the overlay and ``Tree.nodes`` show, instead of the function's
            name. Set it here: changing ``.name`` after the condition is in a ``Tree``
            has no effect.

    Returns:
        A tree node, or a decorator when ``fn`` is omitted.

    Raises:
        TypeError: If ``fn`` is not callable, or ``name`` is not a str.
        ValueError: If ``name`` is empty.
    """
    if fn is None:
        return lambda f: _Leaf(f, None, is_condition=True, name=name)
    return _Leaf(fn, None, is_condition=True, name=name)


def is_kind(kind: str, *, name: str | None = None) -> _Leaf:
    """Returns a condition that succeeds for the agents of one kind.

    It compares ``pop.kind`` (an index into ``pop.kinds``) with the index of ``kind``.
    Put it first in a branch to give a kind its own behaviour::

        agents.Selector(
            agents.Sequence(agents.is_kind("predator"), hunt),
            graze,
        )

    It works the same in an ``agents.Agent`` class's tree, against ``self.kind``; the
    class names its kinds with ``kinds = ("prey", "predator")``.

    Args:
        kind: One of the population's kinds. ``Tree`` checks it against ``pop.kinds``
            when it is built.
        name: The name the overlay and ``Tree.nodes`` show, instead of
            ``"is_kind('predator')"``.

    Returns:
        A condition node.

    Raises:
        TypeError: If ``name`` is not a str.
        ValueError: If ``name`` is empty.
    """

    def fn(pop, idx):
        return pop.kind[idx] == list(pop.kinds).index(kind)

    return _Leaf(
        fn, None, is_condition=True, name=_node_name(name, f"is_kind({kind!r})"), kind=kind
    )


class Tree:
    """A behaviour tree that every agent of a population runs, ticked all at once.

    Each agent has its own state in the tree (which child each composite is running for
    it), so agents in different branches, or at different steps of the same
    ``Sequence``, tick together. The same nodes may appear more than once in a tree, and
    in several trees.

    The tree follows the population's stable ids (``pop.id``) from tick to tick: agents
    killed since the last tick are dropped, the survivors keep their state although their
    indices moved, and spawned agents start at the top of the tree. Killed agents get no
    ``halt`` hook call, so a leaf that holds per-agent resources must release them when
    its agents die.

    If a leaf raises during ``tick``, the tick stops part-way and the tree's per-agent
    state (running children and ``counts``) is undefined: build a new ``Tree`` before
    ticking again.

    Args:
        pop: The agents, an ``agents.Population``. The tree reads ``len(pop)`` and
            ``pop.id`` and hands ``pop`` to every leaf. Any object with ``len()`` will do
            for a population that never changes size.
        root: The root node.

    Attributes:
        pop: The population the tree ticks.
        root: The root node.

    Raises:
        TypeError: If ``root`` is not a tree node.
        ValueError: If an ``is_kind`` names a kind the population does not have.
    """

    def __init__(self, pop: Population | Sized, root: _Node):
        if not isinstance(root, _Node):
            raise TypeError(
                f"the root must be a tree node, not {root!r}; "
                "decorate functions with @agents.leaf or @agents.condition"
            )
        self.pop: Any = pop  # a Population, or a sized stand-in that reads as one (see Args)
        self.root = root
        self._kind: list[int] = []
        self._memory: list[bool] = []
        self._children: list[tuple[int, ...]] = []
        self._leaf: list[_Leaf | None] = []
        self._layout: list[tuple[int, str]] = []
        self._compile(root, 0)
        self._n = len(pop)
        self._cur = np.full((len(self._kind), self._n), _NO_CHILD, np.int8)
        self._all = _indices(self._n)
        self._counts = np.zeros((len(self._kind), 3), np.int64)
        # The population's ids as last seen: the array itself, for a quick identity check
        # (Population replaces its read-only id array whenever it changes), and a copy.
        self._seen = getattr(pop, "id", None)
        self._ids = None if self._seen is None else np.array(self._seen)

    def _compile(self, node: _Node, depth: int) -> int:
        """Numbers the nodes in pre-order and returns this node's number."""
        k = len(self._kind)
        self._layout.append((depth, node.name))
        if isinstance(node, _Leaf):
            if node.owner is not None:
                raise TypeError(
                    f"{node.name} is a leaf of {node.owner}, written for one agent: "
                    f"{node.owner}.run ticks its tree; a Tree takes leaves written as fn(pop, idx)"
                )
            self._kind.append(_LEAF)
            self._memory.append(False)
            self._children.append(())
            self._leaf.append(node)
            if node.kind is not None and node.kind not in list(self.pop.kinds):
                raise ValueError(
                    f"{node.name}: {node.kind!r} is not one of the population's kinds "
                    f"{list(self.pop.kinds)}"
                )
            return k
        assert isinstance(node, _Composite)  # a node is a leaf or a composite
        self._kind.append(node._kind)
        self._memory.append(node.memory)
        self._children.append(())
        self._leaf.append(None)
        self._children[k] = tuple(self._compile(c, depth + 1) for c in node.children)
        return k

    @property
    def nodes(self) -> tuple[tuple[int, str], ...]:
        """The nodes in pre-order (root first) as ``(depth, name)`` pairs; the root is depth 0."""
        return tuple(self._layout)

    @property
    def counts(self) -> np.ndarray:
        """How many agents each node returned FAILURE, SUCCESS and RUNNING for last tick.

        An array of shape ``(len(nodes), 3)``, one row per node in the order of
        ``nodes``, its columns indexed by ``Status``. A node no agent reached has zeros.
        """
        view = self._counts.view()
        view.flags.writeable = False
        return view

    def draw(self, x: float, y: float) -> None:
        """Draws the tree on screen: each node with how many agents it returned what for.

        A panel in the look of ``kiln.Gui``, with its top left corner at ``(x, y)``. It has
        one row per node, indented by depth, with the node's name, a bar and the counts of
        the agents it returned SUCCESS, RUNNING and FAILURE for at the last tick (a dot
        for none). Call it from ``draw``, after the scene. It leaves the colour, blend
        mode, line width and transform as they were.

        Args:
            x: Left edge of the panel, in the current coordinates.
            y: Top edge of the panel.

        Raises:
            RuntimeError: If no App is running.
        """
        from kiln.agents import overlay

        overlay.draw(self.nodes, [kind == _LEAF for kind in self._kind], self.counts, x, y)

    def tick(self) -> np.ndarray:
        """Ticks the tree once for every agent.

        Agents that a higher-priority branch takes away from a running branch are
        halted (see the module notes), so their leaves' ``halt`` hooks run during the
        tick.

        Returns:
            The root's status per agent, an int8 array of ``len(pop)`` (``Status`` values).

        Raises:
            RuntimeError: If a population without ids (``pop.id``) changed size, or a
                population reordered its agents.
            ValueError: If a leaf returns the wrong number of statuses or a value that
                is not a ``Status``, or a condition returns anything but booleans.
        """
        if self._ids is not None:
            ids = self.pop.id
            if ids is not self._seen:
                self._follow(ids)
        elif len(self.pop) != self._n:
            raise RuntimeError(
                f"the population has {len(self.pop)} agents but the tree has {self._n}: a "
                "population can change size under a tree only if it has stable ids, as "
                "agents.Population does"
            )
        self._counts[:] = 0
        if self._n == 0:
            return np.empty(0, np.int8)
        return self._tick(0, self._all)

    def _follow(self, ids: np.ndarray) -> None:
        """Catches up with the population's ids: drops the dead, starts the newcomers."""
        ids = np.asarray(ids)
        assert self._ids is not None  # followed only once the population has ids
        if not np.array_equal(ids, self._ids):
            keep = np.isin(self._ids, ids)
            survivors = self._ids[keep]
            if not np.array_equal(ids[: len(survivors)], survivors):
                raise RuntimeError(
                    "the population's agents changed order; a tree follows agents through "
                    "kill (which keeps the survivors in order) and spawn (which appends)"
                )
            if len(survivors) < self._n:
                self._remap(keep)
            if len(ids) > self._n:
                self._grow(len(ids) - self._n)
            self._ids = ids.copy()
        self._seen = self.pop.id

    def _remap(self, keep: np.ndarray) -> None:
        """Keeps the state of the agents where ``keep`` is True, closing the gaps."""
        self._cur = np.ascontiguousarray(self._cur[:, keep])
        self._n = self._cur.shape[1]
        self._all = _indices(self._n)

    def _grow(self, k: int) -> None:
        """Adds ``k`` agents at the end, each starting at the top of the tree."""
        fresh = np.full((len(self._kind), k), _NO_CHILD, np.int8)
        self._cur = np.concatenate([self._cur, fresh], axis=1)
        self._n += k
        self._all = _indices(self._n)

    def _tick(self, k: int, idx: np.ndarray) -> np.ndarray:
        """Ticks node ``k`` for the agents ``idx`` and returns their statuses."""
        if self._kind[k] == _LEAF:
            out = self._call(cast(_Leaf, self._leaf[k]), idx)  # a leaf's entry is set
        else:
            out = self._tick_composite(k, idx)
        self._counts[k] += np.bincount(out, minlength=3)
        return out

    def _call(self, node: _Leaf, idx: np.ndarray) -> np.ndarray:
        out = np.asarray(node.fn(self.pop, idx))
        if out.ndim == 0:
            out = np.full(len(idx), out)
        if out.shape != idx.shape:
            raise ValueError(
                f"leaf {node.name} returned shape {out.shape} for {len(idx)} agents; "
                "return one status per agent in idx"
            )
        if node.is_condition:
            if out.dtype.kind != "b" and (
                out.dtype.kind not in "iu" or out.min() < 0 or out.max() > 1
            ):
                raise ValueError(
                    f"condition {node.name} must return booleans (or 0 and 1), not {out.dtype} "
                    "values; a condition is never RUNNING"
                )
            return out.astype(np.int8)
        if out.dtype.kind not in "iu" or out.min() < Status.FAILURE or out.max() > Status.RUNNING:
            hint = "; for a test, use @agents.condition" if out.dtype.kind == "b" else ""
            raise ValueError(
                f"leaf {node.name} must return Status values (0, 1 or 2), not {out.dtype}{hint}"
            )
        return out.astype(np.int8, copy=False)

    def _tick_composite(self, k: int, idx: np.ndarray) -> np.ndarray:
        children = self._children[k]
        go_on = Status.SUCCESS if self._kind[k] == _SEQUENCE else Status.FAILURE
        memory = self._memory[k]
        cur = self._cur[k]
        running = cur[idx]  # each agent's running child, or -1
        out = np.full(len(idx), go_on, np.int8)  # what an agent gets past the last child
        decided_by = np.full(len(idx), _NO_CHILD, np.int8)
        pending = np.ones(len(idx), bool)
        left = len(idx)
        for i, child in enumerate(children):
            # With memory, an agent RUNNING child r joins at child r; -1 joins at child 0.
            pos = np.flatnonzero(pending & (running <= i) if memory else pending)
            if pos.size == 0:
                continue
            status = self._tick(child, idx[pos])
            stop = status != go_on
            if stop.any():
                done = pos[stop]
                out[done] = status[stop]
                decided_by[done] = i
                pending[done] = False
                left -= done.size
                # Agents that were RUNNING a later child leave it: halt that branch.
                cut = done[running[done] > i]
                if cut.size:
                    self._halt_children(k, running[cut], idx[cut])
                if left == 0:
                    break
        cur[idx] = np.where(out == Status.RUNNING, decided_by, _NO_CHILD)
        return out

    def _halt_children(self, k: int, which: np.ndarray, idx: np.ndarray) -> None:
        """Halts child ``which[j]`` of node ``k`` for agent ``idx[j]``."""
        children = self._children[k]
        for j in np.unique(which):
            if j != _NO_CHILD:
                self._halt(children[j], idx[which == j])

    def _halt(self, k: int, idx: np.ndarray) -> None:
        """Halts node ``k``, which the agents ``idx`` were RUNNING, and its running path."""
        node = self._leaf[k]
        if node is not None:
            if node.halt is not None:
                node.halt(self.pop, idx)
            return
        cur = self._cur[k]
        which = cur[idx]
        cur[idx] = _NO_CHILD
        self._halt_children(k, which, idx)
