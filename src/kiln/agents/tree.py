"""The nodes of an agent class's behaviour tree, and what its leaves return.

A class's ``tree`` is built from two composites, ``Sequence`` and ``Selector``, over the
class's own methods marked ``@leaf`` and ``@condition``, each written for one agent as a
``step`` is::

    class Drone(agents.Agent):
        battery: float = 1.0

        @agents.condition
        def low(self):
            return self.battery < 0.2

        @agents.leaf
        def fly_home(self, dt):
            self.pos[0] -= self.pos[0] * dt
            return agents.SUCCESS if abs(self.pos[0]) < 1.0 else agents.RUNNING

        @agents.leaf
        def patrol(self, dt):
            self.battery -= 0.1 * dt
            return agents.RUNNING

        tree = agents.Selector(agents.Sequence(low, fly_home, memory=True), patrol)

``Drone.run(pop, dt)`` ticks the tree for every agent, compiled, and returns each agent's
root status; ``Drone.tree_view(pop)`` shows how many agents each node returned what for
(see ``Agent``). A leaf returns ``SUCCESS``, ``FAILURE`` or ``RUNNING`` on every path, and
a condition True (SUCCESS) or False (FAILURE).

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
* Agents removed by ``Population.kill`` are dropped without halting them; their rows
  are gone.

Each agent's running children are kept in its population, so ``spawn`` starts a newcomer
at the top of the tree and ``kill`` keeps the survivors where they were.
"""

from __future__ import annotations

import enum
import functools
import inspect
from collections.abc import Callable
from typing import Any

_SEQUENCE, _SELECTOR = 1, 2
_MAX_CHILDREN = 127  # running children are stored as int8


def _node_name(name: object, default: str) -> str:
    """The name a node shows in a tree view's ``nodes`` and its panel: ``default`` if none."""
    if name is None:
        return default
    if not isinstance(name, str):
        raise TypeError(f"a node name must be a str, not {name!r}")
    if not name:
        raise ValueError("a node name must not be empty")
    return name


def _in_class_body(fn: Callable[..., Any]) -> bool:
    """Whether ``fn`` is a function written in a class body (its qualname says so)."""
    owner = getattr(fn, "__qualname__", "").split(".")[-2:-1]
    return bool(owner) and owner[0] != "<locals>"


def _wrapped(fn: Callable[..., Any]) -> Callable[..., Any] | None:
    """The one class-body function a wrapper made without ``functools.wraps`` closes over."""
    cells = []
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            cells.append(cell.cell_contents)
        except ValueError:  # an empty cell
            continue
    inner = [c for c in cells if inspect.isfunction(c) and _in_class_body(c)]
    return inner[0] if len(inner) == 1 else None


def written_in_class_body(fn: Callable[..., Any], what: str, example: str | None = None) -> None:
    """Refuses a step, leaf, condition or halt hook that isn't written in a class body.

    Each is a method written in an ``agents.Agent`` class's body (or inherited from a class
    that wrote it there): a function written elsewhere and assigned in the class
    (``step = move``, ``halt=fn``, ``agents.leaf(go)``), a class made with ``type(...)``,
    a ``functools.partial`` or a callable object is refused, with what to write.

    Args:
        fn: The function.
        what: What it is, in a message's words: ``"step"``, ``"leaf"``, ``"condition"``
            or ``"halt hook"``.
        example: How to write it, ``"def step(self, ...): ..."``; by default its own name.

    Raises:
        TypeError: If ``fn`` isn't a function written in a class body, or is a leaf or a
            condition taking ``(pop, idx)``.
    """
    target = inspect.unwrap(fn)
    part = getattr(target, "func", None) if isinstance(target, functools.partial) else None
    if part is not None:  # a functools.partial: name the function it holds
        target = inspect.unwrap(part)
    name = getattr(target, "__name__", None)
    if not isinstance(name, str) or not name.isidentifier():
        name = None
    example = example or f"def {name or 'go'}(self): ..."
    if part is not None or not inspect.isfunction(target):
        got = f"a functools.partial of {name}" if part is not None and name else None
        got = got or f"a {type(fn).__name__} object"
        raise TypeError(
            f"a {what} is a function written in an agents.Agent class's body, as {example}, "
            f"not {got}"
        )
    subject = target.__name__  # a function's own name: "<lambda>" for a lambda
    params = list(inspect.signature(target).parameters)
    if what in ("leaf", "condition") and params[:2] == ["pop", "idx"]:
        raise TypeError(
            f"{subject}(pop, idx) is a {what} for the whole population, as the array agents.Tree "
            f"took, which Kiln no longer has: a {what} is a method of an agents.Agent class, "
            f"written for one agent, as {example}; the class sets tree = agents.Selector(...) "
            "and Cls.run(pop) ticks it"
        )
    if _in_class_body(fn):
        return
    inner = _wrapped(target)
    if inner is not None:
        raise TypeError(
            f"{subject} wraps {inner.__name__} without functools.wraps, so the {what} isn't "
            f"written in a class body: give the decorator functools.wraps, or write "
            f"{inner.__name__} without it"
        )
    raise TypeError(
        f"{subject} is written outside a class: a {what} is a method of an "
        f"agents.Agent class, written in its body, as {example}"
    )


class Status(enum.IntEnum):
    """The result of ticking a node for one agent.

    ``Agent.run`` returns one per agent for a class with a tree, as int8 values, which
    compare with the members directly: ``Drone.run(pop, dt) == agents.RUNNING``.
    ``agents.SUCCESS``, ``agents.FAILURE`` and ``agents.RUNNING`` are its members.

    See also: ``Sequence``, ``Selector``, ``leaf``.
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
    """A node of a tree. Nodes describe behaviour only; each agent's state is its population's."""

    name: str


Node = _Node  # the name the composites' signatures show for a child: a composite or a leaf


class _Leaf(_Node):
    def __init__(
        self,
        fn: Callable[..., Any] | None,
        halt: Callable[..., Any] | None,
        is_condition: bool,
        name: str | None = None,
        kind: str | None = None,
    ):
        if kind is None and not callable(fn):
            raise TypeError(f"a leaf needs a function, not {fn!r}")
        if halt is not None and not callable(halt):
            raise TypeError(f"halt must be a function, not {halt!r}")
        self.fn = fn
        self.halt = halt
        self.is_condition = is_condition
        self.kind = kind  # the kind an is_kind condition tests
        self.name = _node_name(name, getattr(fn, "__name__", "leaf"))
        if fn is not None:
            written_in_class_body(fn, "condition" if is_condition else "leaf")
        if halt is not None:
            hook = getattr(inspect.unwrap(halt), "__name__", "undo")
            example = f"def {hook if hook.isidentifier() else 'undo'}(self): ..., above the leaf"
            written_in_class_body(halt, "halt hook", example)

    def __repr__(self) -> str:
        return f"<{'condition' if self.is_condition else 'leaf'} {self.name}>"


class _Composite(_Node):
    _kind = _SEQUENCE

    def __init__(self, *children: Node, memory: bool = False, name: str | None = None):
        for child in children:
            if not isinstance(child, _Node):
                raise TypeError(
                    f"{type(self).__name__} children must be tree nodes, not {child!r}; "
                    "decorate the class's methods with @agents.leaf or @agents.condition"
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
    succeeds). Guards go first. It is written in an ``agents.Agent`` class, as the class's
    ``tree`` or a part of it, its children the class's leaves and composites:
    ``tree = agents.Sequence(low, fly_home)``.

    Args:
        *children: The child nodes, in order: a ``Sequence``, a ``Selector`` or a leaf
            (a method decorated with ``@agents.leaf`` or ``@agents.condition``).
        memory: When True, an agent the sequence was RUNNING for resumes at its running
            child on the next tick, skipping the children before it: use it for a chain
            of steps (fly home, land, charge). When False, every tick starts again at
            the first child, so the guards are re-checked and a failing guard halts
            the running step.
        name: The name a tree view's ``nodes`` and panel show for this node, instead of
            ``"Sequence"``. Set it here: changing ``.name`` after the class is made has
            no effect, as the class takes its names when it is made.

    Raises:
        TypeError: If a child is not a tree node, or ``name`` is not a str.
        ValueError: If there are more than 127 children, or ``name`` is empty.

    See also: ``Selector``, ``leaf``, ``TreeView``.
    """


class Selector(_Composite):
    """Tries its children in priority order until one succeeds or runs.

    For each agent it stops at the first child that returns SUCCESS or RUNNING and takes
    that status; it returns FAILURE when every child fails (an empty ``Selector`` fails).
    The first child is the highest priority. It is written in an ``agents.Agent`` class,
    its children the class's leaves and composites.

    Args:
        *children: The child nodes, highest priority first: a ``Sequence``, a ``Selector``
            or a leaf (a method decorated with ``@agents.leaf`` or ``@agents.condition``).
        memory: When True, an agent the selector was RUNNING for resumes at its running
            child, without re-checking the higher priorities. When False, the higher
            priorities are re-checked every tick, and one that succeeds or runs halts
            the lower child the agent was running.
        name: The name a tree view's ``nodes`` and panel show for this node, instead of
            ``"Selector"``. Set it here: changing ``.name`` after the class is made has
            no effect, as the class takes its names when it is made.

    Raises:
        TypeError: If a child is not a tree node, or ``name`` is not a str.
        ValueError: If there are more than 127 children, or ``name`` is empty.

    See also: ``Sequence``, ``condition``, ``TreeView``.
    """

    _kind = _SELECTOR


def leaf(
    fn: Callable[..., Any] | None = None,
    *,
    halt: Callable[..., Any] | None = None,
    name: str | None = None,
) -> _Leaf | Callable[[Callable[..., Any]], _Leaf]:
    """Makes a tree leaf of a method of an ``agents.Agent`` class, written for one agent.

    A leaf is written as a ``step`` is, compiled with it, and returns ``agents.SUCCESS``,
    ``agents.FAILURE`` or ``agents.RUNNING`` on every path. Use it bare, or with a
    ``halt`` hook: a method of the class written above the leaf, called for an agent that
    was RUNNING this leaf when a higher-priority branch took it away, so the leaf can undo
    what it started::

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

    The hook runs after the branch that took over has ticked the agent, so it should
    reset the leaf's own bookkeeping (``self.charging`` above), never fields that other
    leaves write (such as ``self.vel``): it would overwrite what the new branch just did.
    A leaf placed at two positions in a tree can be called for an agent at one position
    and halted for the same agent at the other within one tick.

    A leaf, a condition and a halt hook take ``self`` and then ``run``'s arguments, in the
    same order, each as many of the first ones as it needs.

    Args:
        fn: The method, ``def charge(self, ...)``, written in the class's body.
        halt: Optional method of the class, called for the one agent whose run of this
            leaf was cut off.
        name: The name a tree view's ``nodes`` and panel show, instead of the method's
            name: ``@agents.leaf(name="go home")``. Set it here: changing ``.name`` after
            the class is made has no effect.

    Returns:
        A tree node, or a decorator when ``fn`` is omitted.

    Raises:
        TypeError: If ``fn`` or ``halt`` is not callable, ``fn`` is not written in a class
            body or takes ``(pop, idx)``, or ``name`` is not a str.
        ValueError: If ``name`` is empty.
    """
    if fn is None:
        return lambda f: _Leaf(f, halt, is_condition=False, name=name)
    return _Leaf(fn, halt, is_condition=False, name=name)


def condition(
    fn: Callable[..., Any] | None = None, *, name: str | None = None
) -> _Leaf | Callable[[Callable[..., Any]], _Leaf]:
    """Makes a tree leaf of a test, a method of an ``agents.Agent`` class for one agent.

    It returns True or False on every path: True gives SUCCESS and False gives FAILURE. A
    condition is never RUNNING, and has no halt hook::

        @agents.condition
        def low(self):
            return self.battery < 0.2

    Use it bare, or with a ``name`` for the tree view: ``@agents.condition(name="low?")``.

    Args:
        fn: The method, ``def low(self, ...)``, written in the class's body.
        name: The name a tree view's ``nodes`` and panel show, instead of the method's
            name. Set it here: changing ``.name`` after the class is made has no effect.

    Returns:
        A tree node, or a decorator when ``fn`` is omitted.

    Raises:
        TypeError: If ``fn`` is not callable, is not written in a class body or takes
            ``(pop, idx)``, or ``name`` is not a str.
        ValueError: If ``name`` is empty.
    """
    if fn is None:
        return lambda f: _Leaf(f, None, is_condition=True, name=name)
    return _Leaf(fn, None, is_condition=True, name=name)


def is_kind(kind: str, *, name: str | None = None) -> _Leaf:
    """Returns a condition that succeeds for the agents of one kind.

    It compares the agent's ``self.kind`` (an index into ``pop.kinds``) with the index of
    ``kind``. Put it first in a branch to give a kind its own behaviour::

        class Animal(agents.Agent):
            kinds = ("prey", "predator")
            ...
            tree = agents.Selector(
                agents.Sequence(agents.is_kind("predator"), hunt),
                graze,
            )

    Args:
        kind: One of the class's ``kinds``, checked when the class is made, and one of the
            population's, checked at each ``run``.
        name: The name a tree view's ``nodes`` and panel show, instead of
            ``"is_kind('predator')"``.

    Returns:
        A condition node.

    Raises:
        TypeError: If ``name`` is not a str.
        ValueError: If ``name`` is empty.
    """
    return _Leaf(
        None, None, is_condition=True, name=_node_name(name, f"is_kind({kind!r})"), kind=kind
    )
