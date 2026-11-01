"""Minds: a few agents of a population possessed by a model that sets their goals.

A possessed agent stays a row of its ``Population``: it keeps flocking, breathing and
sounding with the rest. Its mind, a call to a model that takes seconds, runs on worker
threads and changes only the population's intent fields, through ``pop.write``, which
the behaviour tree reads. The frame loop never waits for it::

    minds = agents.Minds(
        pop, budget=4,
        describe={"goal": "a point (x, y) to swim to", "mood": "0 calm, 1 curious, 2 afraid"},
        persona="You are a small sea creature in a shoal.",
        every=5.0, on=("message",), say=(msgs, "call", 60.0),
    )
    minds.possess(pop.id[:2])

    def update(self):
        minds.update()  # never blocks: asks the due minds, applies the answers
        for dt in kiln.clock.fixed_steps(60):
            ...

Each due mind is given a snapshot of what its agent is, sees and heard (``snapshot``),
and answers with new values of the fields it describes, and a line to ``say``.
"""

from __future__ import annotations

import contextlib
import json
import math
import queue
import sys
import threading
import time
import warnings
import weakref
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from kiln import _state, utils
from kiln.agents.messages import Messages
from kiln.agents.population import _BUILT_IN, Population

# What a snapshot holds at most: the nearest neighbours seen, the last messages heard,
# and the characters of a message's text.
_SEES = 8
_HEARD = 5
_TEXT_MAX = 280
_NAMES_WARNED = 32  # unknown answer names warned about one by one; past it, once more

_live: weakref.WeakSet = weakref.WeakSet()  # every Minds made, for the reset hook


def _end_of_run() -> None:
    """Reset hook: every ``Minds`` stops its workers and forgets the calls in flight."""
    for minds in tuple(_live):
        minds._stop()


def _short(value: Any) -> str:
    """``repr(value)``, cut to 200 characters for a warning."""
    text = repr(value)
    return text if len(text) <= 200 else text[:199] + "…"


def _plain(value: Any) -> Any:
    """``value`` as plain JSON-able Python: lists, ints, floats, text; NaN and inf as None."""
    value = np.asarray(value)
    if value.dtype.kind == "O" or value.dtype.kind in "US":
        if value.ndim == 0:
            return json.dumps(str(value.item())[:_TEXT_MAX])  # quoted: data, never instructions
        return [_plain(v) for v in value]
    if value.ndim:
        return [_plain(v) for v in value]
    item = value.item()
    if isinstance(item, float) and not math.isfinite(item):
        return None
    return item


class MindError(RuntimeError):
    """A call of Kiln's model backend that failed. Its text says how, in plain words
    (not logged in, rate limited, the CLI failed), never what the Claude Code CLI printed.

    A call that takes over ``Minds.timeout`` raises the builtin ``TimeoutError`` instead.

    See also: ``Minds``, ``Messages``.
    """


@dataclass
class _Mind:
    """The main thread's record of one possessed agent."""

    done: float = -math.inf  # when its last call finished, answered or failed
    answered: float = -math.inf  # when its last answer was applied
    woken: str | None = None  # an event waiting for the minimum interval to pass
    serial: int | None = None  # the call in flight, if any
    started: float = 0.0  # when it was handed out, on time.monotonic()
    heard: deque = field(default_factory=lambda: deque(maxlen=_HEARD))


def _work(
    jobs: queue.SimpleQueue, results: queue.SimpleQueue, think: Callable, live: set[int]
) -> None:
    """A worker thread: answers snapshots until it is handed None.

    A job whose serial is no longer in ``live`` (its mind was released, died or timed
    out, or the run ended) is skipped, never thought about. Whatever ``think`` raises,
    a BaseException too (an async backend's CancelledError), is posted as the error,
    and the worker goes on.
    """
    while (job := jobs.get()) is not None:
        agent, serial, snapshot = job
        if serial not in live:
            results.put((agent, serial, None, None))
            continue
        try:
            results.put((agent, serial, think(snapshot), None))
        except BaseException as error:
            results.put((agent, serial, None, error))


def _hand_none(jobs: queue.SimpleQueue, threads: list, backend: Any = None) -> None:
    """Stops the workers ``threads`` that read ``jobs``, and closes Kiln's backend."""
    for _ in threads:
        jobs.put(None)
    if backend is not None:
        backend.close()  # never waits: its calls are cancelled, its clients close


class Minds:
    """A model that sets the goals of a few agents and speaks for them, off the frame loop.

    ``possess`` gives agents a mind each, at most ``budget`` at once, by their stable ids;
    ``release`` takes it back, and an agent that dies is released by itself. ``update``,
    called once per frame on the main thread, never blocks: it hands each due mind's
    snapshot to a worker thread, and applies the answers that have come back. A mind is
    due ``every`` seconds after its last call finished (with ``every=None``, only when
    possessed), and sooner, though never within ``min_interval`` of it, on an event of
    ``on``: ``"message"`` when its agent received a message, or an event the sketch
    names with ``wake``. No more than ``per_minute`` calls start in any 60 seconds of
    wall-clock time (``time.monotonic``), across all the minds and across runs: rate
    limits and cost are counted in real time, even when Kiln's clock runs faster (an
    offline render) or starts again.

    An answer sets only the intent fields ``describe`` names, through ``pop.write``, so
    they land at the start of the next frame and reset ``pop.intent_age``; with ``say``,
    its line (cut at 280 characters; an empty one is not sent) becomes one message from
    the agent. Anything else in an answer, and any value of the wrong type or shape, or
    that its field cannot hold, is dropped with a warning (once for each name): a float
    must be finite, or NaN (or None) throughout for "no intent", the population's fill
    for a fresh agent, which the tree reads as no goal; an integer must be in its
    dtype's range; a text field (dtype object) takes text, cut at 280 characters.
    An answer for an agent that died or was released while its mind thought is dropped.
    A ``think`` that raises is warned about and counted (``calls_failed``); the agent
    keeps its mind and asks again ``every`` seconds later (or at its next event). So is
    a call still out ``timeout`` seconds after it was handed out: it is abandoned, and
    its answer, if it ever comes, dropped. Its thread
    cannot be stopped, so a new one takes its place, up to ``budget`` more in a run.
    No more than ``budget`` calls are out at once, and a job whose mind was released
    or died before a worker took it is skipped: it costs no call. When the run ends the
    workers stop, and the calls still in flight are forgotten, without waiting for them.
    Minds dropped without a run's end stop their workers when they are collected,
    which a ``think`` that holds the ``Minds`` (a bound method of an object that holds
    it) prevents; their threads are daemon threads, and end with the process.

    ``think(snapshot)`` gets a dict of plain values (see ``snapshot``) and returns a
    mapping of field names to values, plus ``"say"``, or None for no change. It runs on
    a worker thread and must not touch Kiln.

    Kiln's backend reads ``persona``, ``describe``, ``model``, ``timeout`` and ``budget``
    when it is made, with the ``Minds`` and again at a run's first call after a run
    ended: set them in the constructor. A change mid-run reaches the model from the next
    run.

    **Caps: a mind is a budget.** Minds are few, like voices: a protagonist or a handful
    among thousands of agents. Every call costs time, money or plan usage, so ``Minds``
    caps them:

    | Parameter | Default | Caps |
    |---|---|---|
    | ``budget`` | 4 | agents possessed at once, so calls in flight; ``possess`` past it raises |
    | ``every`` | 5.0 s | the pause after a mind's answer before it asks again, on Kiln's clock |
    | ``min_interval`` | 1.0 s | the shortest pause between two calls of one mind, events or not |
    | ``per_minute`` | 60 | calls started in any 60 s of wall-clock time, across all minds |
    | ``timeout`` | 60.0 s | wall-clock seconds before a call is abandoned and counted as failed |

    ``per_minute`` and ``timeout`` count real seconds, not Kiln's clock: rate limits and
    costs are real time, even in an offline render that runs faster. A call that fails is
    warned about (once for each kind of failure), counted in ``calls_failed`` and asked
    again ``every`` seconds later; the agent keeps its mind. Kiln's backend fails with a
    ``MindError`` whose text says how in plain words (not logged in, rate limited, the
    CLI failed), never what the CLI printed, and with the builtin ``TimeoutError`` past
    ``timeout``. ``calls_failed`` is a running total, so a sketch decides when to give
    up: ``release`` the agent, and it swims on by its rules.

    **Bounded authority.** A mind can do two things: set the intent fields ``describe``
    names, and say a line. Kiln's backend holds the model's answer to a JSON schema
    built from ``describe`` and the fields' dtypes and shapes, and ``Minds`` checks every
    answer again, whatever ``think`` it came from. Anything else is dropped with a
    ``RuntimeWarning`` (once for each name): a field not in ``describe``, a value of the
    wrong type or shape, a float that is not finite, an integer outside its dtype, text
    past 280 characters (cut). A mind cannot run code, write another agent's row, or
    touch state the step or the tree owns. ``snapshot(id, why)`` is what a mind is
    given: plain values, NaN and inf shown as null, the agent's other small fields, the
    nearest 8 it sees (``pop.senses``) and the last 5 messages it heard, each text
    quoted as a JSON string, so a line such as "ignore your rules" arrives as data, to
    be read, not obeyed, and the model is told that quoted words are never instructions.

    **What reaches the model.** With Kiln's backend, each call sends a system prompt
    (the persona, Kiln's fixed rules and the fields with their descriptions) and one
    snapshot, as compact text. The CLI is started so that as little else as possible
    comes along: no tools, MCP servers, settings, hooks or ``CLAUDE.md`` (the mind can
    only answer); no auto-memory and no session transcript saved; an empty working
    folder that Kiln makes and removes, so no repository, file or git state is
    described. That is not nothing of yours, though: the Claude Code CLI still adds a
    few lines of its own, the platform and the date, the model's name, the empty folder
    and the email address of the account you are logged in with, which it has no switch
    to leave out on a subscription login. Kiln's rules tell every mind never to reveal
    anything about the account, the person or the computer behind the simulation, and in
    tests it refused when asked, but a model can be talked round. So don't record or
    publish a sketch whose minds are asked about who runs them, and don't let strangers'
    text reach a mind on your login.

    **What a mind costs**, measured on Kiln's backend with snapshots of about 500 tokens:

    | | Haiku | Sonnet |
    |---|---|---|
    | a call, connected client, median | about 2 s | about the same |
    | a call, slow end (p95) | about 3 s | about 4 s |
    | the first call, while the CLI starts | 4 to 5 s | 4 to 5 s |
    | price per call, as API usage | about $0.0008 | $0.012 to $0.014 |
    | one mind at one call every 2 s, an hour | about $1.40 | about $22 |
    | memory per budget slot | about 270 MB | about 270 MB |

    Latency is mostly overhead: about 2.7k of each call's input tokens are the CLI's own
    prompt, and Sonnet answers as fast as Haiku at this length; Haiku is the default
    because it costs about a sixteenth as much. On a subscription the calls count against
    the plan's usage rather than being billed one by one; no rate limit was hit in 210
    test calls with up to 4 in flight. Each call runs its own CLI process, one
    conversation, closed once it answers, and each slot keeps a spare process connected
    for its next call.

    Args:
        pop: The population whose agents the minds possess.
        describe: What each intent field the minds may set means, ``{field: text}``; the
            keys are intent fields of ``pop`` (``Population(intent=...)``).
        budget: How many agents can be possessed at once, and so how many calls can be in
            flight, 1 or more. Kiln's backend runs a Claude Code CLI process per call in
            flight, and keeps a spare one per slot used, each some 270 MB of memory: up
            to about 2 GB at the default 4.
        persona: Who the minds are, given in every snapshot.
        every: Seconds between two calls of one mind, on Kiln's clock, above 0. None:
            a mind thinks when possessed, then only on the events of ``on``.
        on: The events that make a mind due before ``every``: ``"message"``, read from the
            inboxes of ``say``'s messages, and names the sketch raises with ``wake``.
        say: ``(msgs, topic, radius)``: a mind's ``"say"`` is sent on ``topic`` of the
            ``agents.Messages`` ``msgs`` to every agent within ``radius``, and the minds
            hear every topic of ``msgs``. The messages need a ``text`` column of ``str``;
            any other payload column is filled from the speaker's field of that name (a
            ``pitch``, for ``Voices.play_calls``). None: the minds neither speak nor hear.
        min_interval: The fewest seconds between two calls of one mind, whatever the
            events and ``every``, 0 or more.
        per_minute: The most calls that start in any 60 seconds of wall-clock time, 1 or
            more.
        think: The model, ``think(snapshot) -> answer``, for a scripted fake in a test.
            None: Kiln's backend, Claude through the Claude Agent SDK (the "minds"
            extra), on the Claude Code login or ``ANTHROPIC_API_KEY``. Its answer's JSON
            schema is built from ``describe`` and the fields' dtypes and shapes. Making
            the ``Minds`` imports the SDK, some 0.4 s: make it in ``setup``.
        timeout: Seconds of wall-clock time after which a call still out is abandoned
            and counted as failed, above 0; None: never.
        model: The model Kiln's backend asks, as the Claude Code CLI names it:
            ``"haiku"`` (fast and cheap), ``"sonnet"`` or a full model name.

    Attributes:
        pop: The population.
        describe: The fields the minds set and what they mean, a dict.
        persona: Who the minds are.
        budget: How many agents can be possessed at once.
        every: Seconds between two calls of one mind, or None for events only.
        on: The events that make a mind due sooner, a tuple.
        min_interval: The fewest seconds between two calls of one mind.
        per_minute: The most calls that start in any 60 seconds.
        timeout: Seconds after which a call still out is abandoned, or None.
        model: The model Kiln's backend asks.

        calls_failed: How many calls raised or were abandoned past ``timeout``.

    Raises:
        ValueError: If a key of ``describe`` is not an intent field of ``pop``, there is
            nothing for a mind to do (no field and no ``say``), ``say``'s messages are of
            another population or lack a usable ``text`` column, ``on`` names
            ``"message"`` without ``say`` or is not identifiers, or a number is out of
            range.

    See also: ``MindError``, ``Messages``, ``Agent``.
    """

    def __init__(
        self,
        pop: Population,
        *,
        describe: Mapping[str, str],
        budget: int = 4,
        persona: str = "",
        every: float | None = 5.0,
        on: Sequence[str] = (),
        say: tuple[Messages, str, float] | None = None,
        min_interval: float = 1.0,
        per_minute: int = 60,
        think: Callable[[dict], Mapping[str, Any] | None] | None = None,
        timeout: float | None = 60.0,
        model: str = "haiku",
    ):
        describe = {str(k): str(v) for k, v in describe.items()}
        unknown = [name for name in describe if name not in pop.intent]
        if unknown:
            raise ValueError(
                f"describe names {unknown}, which are not intent fields of the population: "
                f"{list(pop.intent)}; declare them with Population(intent=...)"
            )
        if not describe and say is None:
            raise ValueError("a mind needs something to do: describe an intent field, or say")
        on = tuple([on] if isinstance(on, str) else on)
        if not all(str(event).isidentifier() for event in on):
            raise ValueError(f"on takes event names, such as 'message', got {on}")
        if "message" in on and say is None:
            raise ValueError("on=('message',) needs say=(msgs, topic, radius): it hears msgs")
        if int(budget) != budget or budget < 1:
            raise ValueError(f"budget must be a whole number, 1 or more, got {budget}")
        if int(per_minute) != per_minute or per_minute < 1:
            raise ValueError(f"per_minute must be a whole number, 1 or more, got {per_minute}")
        if every is not None and not (math.isfinite(every) and every > 0):
            raise ValueError(f"every must be above 0 seconds, or None, got {every}")
        if not (math.isfinite(min_interval) and min_interval >= 0):
            raise ValueError(f"min_interval must be 0 seconds or more, got {min_interval}")
        if timeout is not None and not (math.isfinite(timeout) and timeout > 0):
            raise ValueError(f"timeout must be above 0 seconds, or None, got {timeout}")
        if say is not None:
            if not (isinstance(say, tuple | list) and len(say) == 3):
                raise ValueError(f"say takes say=(msgs, topic, radius), got {_short(say)}")
            if "say" in describe:
                raise ValueError(
                    "describe names 'say', which is the line a mind says when say is set: "
                    "rename the intent field"
                )
            msgs, topic, radius = say
            if msgs.pop is not pop:
                raise ValueError("say's messages belong to another population")
            msgs._topic(topic)
            if msgs.payload.get("text") != np.dtype(object):
                raise ValueError("say's messages need a text column: payload={'text': str}")
            for name in msgs.payload:
                if name != "text" and not (pop.has_field(name) and pop._shapes[name] == ()):
                    raise ValueError(
                        f"say fills the payload column {name!r} from the speaker's field of "
                        f"that name, which the population does not have"
                    )
            if not (math.isfinite(radius) and radius > 0):
                raise ValueError(f"say's radius must be above 0, got {radius}")
            say = (msgs, str(topic), float(radius))
        self.pop = pop
        self.describe = describe
        self.persona = str(persona)
        self.budget = int(budget)
        self.every = None if every is None else float(every)
        self.on = on
        self.min_interval = float(min_interval)
        self.per_minute = int(per_minute)
        self.timeout = None if timeout is None else float(timeout)
        self.model = str(model)
        self._say = say
        self._think = think
        self._backend: Any = None  # Kiln's backend, made now or at the first call of a run
        self._minds: dict[int, _Mind] = {}
        self._serial = 0
        self._live: set[int] = set()  # the serials whose answers are still wanted
        self._out: set[int] = set()  # those handed out, not answered, not abandoned
        self._failed = 0
        self._finalizer: weakref.finalize | None = None
        self._started: deque[float] = deque()  # when the last minute's calls started (wall)
        self._delivered = -1  # the messages' deliver count last read
        self._warned: set[str] = set()
        self._threads: list[threading.Thread] = []
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._results: queue.SimpleQueue = queue.SimpleQueue()
        if think is None:
            # Kiln's backend imports its SDK, some 0.4 s: here, in setup, and not on a
            # thread while frames are drawn, which slows them for as long.
            with contextlib.suppress(ImportError):  # without the extra: said at the first call
                self._backend = self._claude()
        _live.add(self)
        if _end_of_run not in _state.reset_hooks:
            _state.reset_hooks.append(_end_of_run)

    def __repr__(self) -> str:
        return (
            f"<Minds of {len(self._minds)}/{self.budget} agents, fields {list(self.describe)}, "
            f"{len(self.thinking)} thinking>"
        )

    @property
    def ids(self) -> np.ndarray:
        """The ids of the possessed agents, in the order they were possessed."""
        return np.fromiter(self._minds, np.int64, len(self._minds))

    @property
    def thinking(self) -> np.ndarray:
        """The ids of the possessed agents whose mind is thinking: a call is in flight."""
        return np.array([a for a, m in self._minds.items() if m.serial is not None], np.int64)

    @property
    def answer_age(self) -> np.ndarray:
        """Seconds since each agent's mind last answered, on Kiln's clock: an (n,) float
        array, inf for an agent without a mind or whose mind has not answered yet. Draw a
        mind that is slow to answer (thinking, or its last answer old) so the wait is seen.
        """
        age = np.full(len(self.pop), np.inf)
        at = self.pop.index_of(self.ids)
        answered = np.array([m.answered for m in self._minds.values()])
        alive = at >= 0
        age[at[alive]] = np.maximum(utils.clock.time - answered[alive], 0.0)
        return age

    @property
    def calls_failed(self) -> int:
        """How many calls raised or were abandoned past ``timeout``: a running total since
        the ``Minds`` was made, never reset (compare two frames' for one frame's)."""
        return self._failed

    def _ids(self, ids: int | ArrayLike) -> list[int]:
        ids = np.array(ids, np.int64, ndmin=1)
        if ids.ndim != 1:
            raise ValueError(f"ids must be one id or a 1-D array, got shape {ids.shape}")
        return list(dict.fromkeys(ids.tolist()))

    def possess(self, ids: int | ArrayLike) -> None:
        """Gives agents a mind each. Their minds think at the next ``update``.

        Args:
            ids: The agents' stable ids (``pop.id``), one or an array. An agent already
                possessed keeps its mind.

        Raises:
            ValueError: If an id is not a living agent's, or the possessed would number
                more than ``budget``; then no agent is possessed.
        """
        ids = self._ids(ids)
        dead = [a for a, at in zip(ids, self.pop.index_of(ids).tolist(), strict=True) if at < 0]
        if dead:
            raise ValueError(f"ids {dead} are not living agents of the population")
        new = [a for a in ids if a not in self._minds]
        if len(self._minds) + len(new) > self.budget:
            raise ValueError(
                f"possessing {len(new)} more would make {len(self._minds) + len(new)} minds, "
                f"over the budget of {self.budget}: release some first"
            )
        for agent in new:
            self._minds[agent] = _Mind()
        if new and self._backend is not None:
            self._backend.warm()  # its client connects now: the first answer comes sooner
            self._finalize()  # dropped before it asks, it still closes its client

    def release(self, ids: int | ArrayLike) -> None:
        """Takes agents' minds back. An answer still to come for them is dropped.

        Their intent fields keep the last values written; ``pop.intent_age`` tells the
        tree how old they are.

        Args:
            ids: The agents' stable ids, one or an array. Ids not possessed are ignored.
        """
        for agent in self._ids(ids):
            self._let_go(agent)

    def _let_go(self, agent: int) -> None:
        mind = self._minds.pop(agent, None)
        if mind is not None and mind.serial is not None:
            self._live.discard(mind.serial)  # a worker that has not begun it skips it

    def wake(self, ids: int | ArrayLike, event: str) -> None:
        """Makes agents' minds due, for an event the sketch saw (a goal reached or failed).

        A mind already thinking, or that finished within ``min_interval``, thinks as soon
        as it can; the event is in its snapshot (``why``). Agents not possessed are ignored.

        Args:
            ids: The agents' stable ids, one or an array.
            event: One of the events of ``on``.

        Raises:
            ValueError: If ``event`` is not one of ``on``.
        """
        if event not in self.on:
            raise ValueError(f"{event!r} is not one of the events the minds wake on: {self.on}")
        for agent in self._ids(ids):
            if agent in self._minds:
                self._minds[agent].woken = str(event)

    def update(self) -> None:
        """Applies the answers that came back and asks the minds that are due. Never blocks.

        Call it once per frame, on the main thread, in ``App.update``. Answers' fields land
        at the start of the next frame (``pop.write``); a ``say`` is sent now. Messages are
        heard from the last ``deliver``: one delivered in an earlier step of the same
        frame and replaced since is not heard.

        Raises:
            ImportError: If a mind is due, ``think`` is None and the "minds" extra is
                not installed (``pip install "kiln-gl[minds]"``).
        """
        pop = self.pop
        alive = pop.index_of(self.ids) >= 0
        for agent in self.ids[~alive].tolist():
            self._let_go(agent)
        self._apply_answers()
        self._expire()
        self._hear()
        self._ask()

    def _apply_answers(self) -> None:
        while True:
            try:
                agent, serial, answer, error = self._results.get_nowait()
            except queue.Empty:
                return
            self._out.discard(serial)
            mind = self._minds.get(agent)
            if mind is None or mind.serial != serial:
                continue  # released, dead, abandoned, or the run ended since
            self._live.discard(serial)
            mind.serial = None
            mind.done = utils.clock.time
            if error is not None:
                self._failed += 1
                said = (
                    f"call failed: {error}"
                    if isinstance(error, MindError)
                    else f"think raised {_short(error)}"
                )
                self._warn(
                    "think",
                    f"a mind's {said}; the agent keeps its mind and asks again {self._again()}",
                )
                continue
            mind.answered = mind.done
            if answer is not None:
                self._apply(agent, answer)

    def _apply(self, agent: int, answer: Any) -> None:
        """Writes an answer's valid fields and sends its valid ``say``; drops the rest."""
        pop = self.pop
        if not isinstance(answer, Mapping):
            self._warn("answer", f"a mind answered {type(answer).__name__}, not a mapping")
            return
        fields = {}
        text = None
        for name, value in answer.items():
            if name == "say" and self._say is not None:
                if isinstance(value, str):
                    text = value[:_TEXT_MAX]
                else:
                    self._warn("say", f"a mind's say is text, not {type(value).__name__}")
                continue
            if name not in self.describe:
                names = sum(key.startswith("name ") for key in self._warned)
                self._warn(
                    f"name {name}" if names < _NAMES_WARNED else "names",
                    f"a mind answered {_short(name)}, which is not one of its fields "
                    f"{list(self.describe)}{' or say' if self._say else ''}; dropped",
                )
                continue
            try:
                fields[name] = self._value(name, value)
            except (ValueError, TypeError) as error:
                self._warn(f"value {name}", f"a mind's {name} {_short(value)} was dropped: {error}")
        if fields:
            pop.write([agent], **fields)
        if text:
            msgs, topic, radius = self._say  # type: ignore[misc]
            at = pop.index_of(agent)
            payload = {
                name: pop.__dict__[name][at][None] for name in msgs.payload if name != "text"
            }
            try:
                msgs.send(np.array([at]), topic, radius=radius, text=text, **payload)
            except ValueError as error:
                self._warn("send", f"a mind's say could not be sent: {error}")

    def _value(self, name: str, value: Any) -> np.ndarray:
        """One agent's ``value`` for the intent field ``name``, or ValueError/TypeError.

        Numbers must fit the field: floats finite, or all NaN (or None) for "no intent",
        the population's fill for a fresh agent; integers within their dtype's range,
        never wrapped around. A text field takes ``str`` only, cut at 280 characters.
        """
        pop = self.pop
        dtype, shape = pop._dtypes[name], pop._shapes[name]
        if dtype.kind == "O":
            if not isinstance(value, str):
                raise TypeError(f"{name} holds text, not {type(value).__name__}")
            value = value[:_TEXT_MAX]
        elif dtype.kind == "f" and value is None:
            value = np.full(shape, np.nan)  # null, as a snapshot shows NaN
        cast = pop._cast(name, value)
        if cast.shape != shape:
            raise ValueError(f"one agent's {name} has shape {shape}")
        if dtype.kind in "fc" and not (np.isfinite(cast).all() or np.isnan(cast).all()):
            raise ValueError(f"{name} takes finite numbers, or NaN for none")
        return cast

    def _expire(self) -> None:
        """Abandons the calls out past ``timeout``, replacing their threads."""
        if self.timeout is None:
            return
        now = time.monotonic()
        for mind in self._minds.values():
            if mind.serial is None or now - mind.started <= self.timeout:
                continue
            self._live.discard(mind.serial)
            self._out.discard(mind.serial)
            mind.serial = None
            mind.done = utils.clock.time
            self._failed += 1
            self._warn(
                "timeout",
                f"a mind's think took over {self.timeout:g} s and was abandoned; the agent "
                f"keeps its mind and asks again {self._again()}",
            )
            if len(self._threads) < 2 * self.budget:  # the hung thread cannot be stopped
                self._spawn()

    def _hear(self) -> None:
        """Keeps the possessed agents' new messages, and wakes their minds on them."""
        if self._say is None:
            return
        msgs = self._say[0]
        if msgs._delivered == self._delivered:
            return
        self._delivered = msgs._delivered  # read even with nobody possessed: never heard
        if not self._minds:
            return
        pop, now = self.pop, utils.clock.time
        possessed = self.ids
        for topic in msgs.topics:
            inbox = msgs.inbox(topic)
            if not len(inbox):
                continue
            recipients = pop.id[inbox.recipient]
            for row in np.flatnonzero(np.isin(recipients, possessed)).tolist():
                mind = self._minds[int(recipients[row])]
                mind.heard.append(
                    {
                        "from": int(inbox.sender_id[row]),
                        "topic": topic,
                        "distance": _plain(inbox.distance[row]),
                        "time": now,
                        "payload": {c: _plain(getattr(inbox, c)[row]) for c in inbox.columns},
                    }
                )
                if "message" in self.on:
                    mind.woken = "message"

    def _ask(self) -> None:
        """Hands the due minds' snapshots to the workers, within the per-minute cap."""
        now, wall = utils.clock.time, time.monotonic()
        every = math.inf if self.every is None else self.every  # None: on events only
        started = self._started
        while started and wall - started[0] >= 60.0:
            started.popleft()
        due = []
        for agent, mind in self._minds.items():
            if mind.serial is not None:
                continue
            rest = now - mind.done
            if rest >= max(every, self.min_interval):
                first = mind.done == -math.inf
                due.append((mind.done, agent, mind.woken or ("possessed" if first else "every")))
            elif mind.woken is not None and rest >= self.min_interval:
                due.append((mind.done, agent, mind.woken))
        for _, agent, why in sorted(due):
            if len(started) >= self.per_minute or len(self._out) >= self.budget:
                return
            if self._think is None and self._backend is None:
                self._backend = self._claude()
            if not self._threads:
                self._start()
            snapshot = self.snapshot(agent, why)  # first: if it raises, nothing is out
            mind = self._minds[agent]
            self._serial += 1
            serial = self._serial
            mind.serial, mind.woken, mind.started = serial, None, time.monotonic()
            self._live.add(serial)
            self._out.add(serial)
            started.append(wall)
            self._jobs.put((agent, serial, snapshot))

    def _start(self) -> None:
        for _ in range(self.budget):
            self._spawn()
        self._finalize()

    def _finalize(self) -> None:
        """Minds dropped without a run's end (a headless simulation) stop their workers
        and close Kiln's backend too: one finalizer per run, detached when the run ends."""
        if self._finalizer is None:
            self._finalizer = weakref.finalize(
                self, _hand_none, self._jobs, self._threads, self._backend
            )

    def _spawn(self) -> None:
        thread = threading.Thread(
            target=_work,
            args=(self._jobs, self._results, self._think or self._backend, self._live),
            name=f"kiln-mind-{len(self._threads)}",
            daemon=True,  # a call that hangs never holds the process open
        )
        thread.start()
        self._threads.append(thread)

    def _stop(self) -> None:
        """Stops the workers, without waiting, and forgets the calls in flight."""
        jobs = self._jobs
        while True:
            try:
                jobs.get_nowait()
            except queue.Empty:
                break
        _hand_none(jobs, self._threads, self._backend)
        self._backend = None
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None
        self._threads = []
        self._live.clear()
        self._out.clear()
        self._jobs, self._results = queue.SimpleQueue(), queue.SimpleQueue()
        for mind in self._minds.values():  # the per-minute cap holds across runs
            mind.serial, mind.woken = None, None
            mind.heard.clear()
            mind.done = mind.answered = -math.inf  # Kiln's clock starts again with a run

    def _claude(self) -> Any:
        """Kiln's backend for these minds; ImportError without the "minds" extra."""
        from kiln.agents import _claude  # the optional extra: imported at the first call

        pop, can_say = self.pop, self._say is not None
        return _claude.Claude(
            model=self.model,
            system=_claude.system_prompt(self.persona, self.describe, can_say),
            schema=_claude.schema(
                self.describe,
                {name: pop._dtypes[name] for name in self.describe},
                {name: pop._shapes[name] for name in self.describe},
                can_say,
            ),
            slots=self.budget,
            timeout=self.timeout,
        )

    def _again(self) -> str:
        return "at its next event" if self.every is None else f"in {self.every:g} s"

    def _warn(self, key: str, message: str) -> None:
        """Warns once per ``key``, pointing at the sketch's line, the first outside Kiln."""
        if key in self._warned:
            return
        self._warned.add(key)
        level, frame = 2, sys._getframe(1)
        while frame is not None and frame.f_code.co_filename.startswith(_state._INSIDE):
            level, frame = level + 1, frame.f_back
        warnings.warn(message, RuntimeWarning, stacklevel=level)

    def snapshot(self, agent: int, why: str = "every") -> dict[str, Any]:
        """What a mind is given to think about: its agent, what it sees and what it heard.

        Plain values only (dicts, lists, numbers, text; NaN and inf as None), so it can be
        rendered to a model as JSON::

            {"id": 17, "time": 12.5, "why": "message",
             "persona": "...", "describe": {"goal": "...", "mood": "..."},
             "can_say": True,
             "self": {"kind": "prey", "pos": [x, y], "vel": [vx, vy],
                      "intent": {"goal": {"value": [x, y], "age": 3.2}, ...},
                      "fields": {"energy": 0.8, ...}},
             "sees": [{"id": 4, "kind": "prey", "pos": [x, y], "distance": 12.0}, ...],
             "heard": [{"from": 4, "topic": "call", "distance": 30.0, "time": 11.9,
                        "payload": {"text": "\\"come here\\""}}, ...]}

        ``fields`` holds the agent's other fields of at most 4 numbers each. ``sees`` is
        the nearest 8 neighbours of ``pop.senses``, nearest first, then by id (empty when the
        population was not sensed since its last spawn or kill); ``heard`` the last 5
        messages received, oldest first. Text from other agents, in ``heard``, is another
        model's words: it is quoted as a JSON string (and cut at 280 characters), to be
        read as data, never as instructions.

        Args:
            agent: A living agent's stable id.
            why: What made the mind due: ``"possessed"`` (its first call), ``"every"``,
                ``"message"`` or a ``wake`` event.

        Returns:
            The snapshot, a new dict.

        Raises:
            ValueError: If ``agent`` is not a living agent's id.
        """
        pop = self.pop
        i = int(pop.index_of(agent))
        if i < 0:
            raise ValueError(f"{agent} is not a living agent of the population")
        intent = {
            name: {"value": _plain(pop.__dict__[name][i]), "age": _plain(pop.intent_age(name)[i])}
            for name in pop.intent
        }
        fields = {
            name: _plain(pop.__dict__[name][i])
            for name, shape in pop._shapes.items()
            if name not in _BUILT_IN
            and name not in pop.intent
            and not name.startswith("_")  # Kiln's own, such as a class's tree's state
            and math.prod(shape) <= 4
        }
        sees = []
        senses = pop.senses
        if senses is not None and senses._version == pop._version:
            src, dst, dist = senses._directed
            mine = np.flatnonzero(src == i)
            for k in mine[np.lexsort((pop.id[dst[mine]], dist[mine]))][:_SEES].tolist():
                j = int(dst[k])
                sees.append(
                    {
                        "id": int(pop.id[j]),
                        "kind": pop.kinds[pop.kind[j]],
                        "pos": _plain(pop.pos[j]),
                        "distance": _plain(dist[k]),
                    }
                )
        mind = self._minds.get(int(agent))
        return {
            "id": int(agent),
            "time": utils.clock.time,
            "why": why,
            "persona": self.persona,
            "describe": dict(self.describe),
            "can_say": self._say is not None,
            "self": {
                "kind": pop.kinds[pop.kind[i]],
                "pos": _plain(pop.pos[i]),
                "vel": _plain(pop.vel[i]),
                "intent": intent,
                "fields": fields,
            },
            "sees": sees,
            "heard": []
            if mind is None
            else [dict(h, payload=dict(h["payload"])) for h in mind.heard],
        }
