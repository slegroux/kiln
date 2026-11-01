"""Messages: discrete events that agents send to each other, delivered a step later.

``Messages`` carries what happens at a moment (a call, an alarm, a few words), where a
``Field`` carries what is there all the time (a scent). Agents send to the agents within
a radius, or to agents by id, and each recipient finds the message in its inbox on the
next step::

    msgs = agents.Messages(pop, topics=("call", "alarm"), payload={"pitch": float})

    for dt in kiln.clock.fixed_steps(60):
        pop.sense(40.0)
        msgs.deliver()                       # last step's sends become the inboxes
        alarmed = msgs.count("alarm") > 0    # (n,): how many each agent received
        ...
        msgs.send(scared, "alarm", radius=30.0, pitch=pitch[scared])
        pop.step(dt, max_speed)

Sending only queues the message. ``deliver`` runs once per simulation step and turns the
queued sends into inboxes, replacing the last step's: a message sent in step k is in the
inbox during step k + 1, whatever the frame rate. The distance of a radius send is the
one between the agents at ``deliver``, found from ``pop.senses`` when it covers the
radius and by a search of its own when it does not: sense at the largest message radius.
"""

from __future__ import annotations

import math
import threading
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from kiln.agents._range import refuse_out_of_range
from kiln.agents.population import Population
from kiln.agents.senses import neighbour_pairs

_RESERVED = ("recipient", "sender_id", "distance", "columns")


class Inbox:
    """The messages of one topic that agents received at the last ``deliver``.

    One row per message, in the order of ``recipient`` and then ``sender_id``. A
    payload column is an attribute under its own name, next to the three below.

    Attributes:
        recipient: (m,) int64 index of the agent that received each message, in the
            population as it is now.
        sender_id: (m,) int64 stable id of the agent that sent it.
        distance: (m,) float64 distance between the two agents at ``deliver`` (a sender
            that has died is measured from where it stood at ``send``); for a send to
            ids, the distance between sender and recipient.

    See also: ``Messages``, ``Agent``, ``Population``.
    """

    def __init__(
        self,
        recipient: np.ndarray,
        sender_id: np.ndarray,
        distance: np.ndarray,
        **payload: np.ndarray,
    ):
        self.recipient = recipient
        self.sender_id = sender_id
        self.distance = distance
        self._columns = tuple(payload)
        for name, column in payload.items():
            setattr(self, name, column)

    @property
    def columns(self) -> tuple[str, ...]:
        """The names of the payload columns."""
        return self._columns

    def __len__(self) -> int:
        return len(self.recipient)

    def __repr__(self) -> str:
        return f"<Inbox of {len(self)} messages, columns {list(self._columns)}>"


def _around(
    pos: np.ndarray, origins: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The agents closer than ``radius`` to each point: ``(point, agent, distance)``.

    For the few senders that died after ``send``; in chunks, so the work is bounded.
    """
    found: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    step = max(1, 1_000_000 // max(len(pos), 1))
    for start in range(0, len(origins), step):
        gap = origins[start : start + step, None, :] - pos[None, :, :]
        d = np.sqrt((gap * gap).sum(axis=2))
        r, a = np.nonzero(d < radius)
        found.append((r + start, a, d[r, a]))
    return tuple(np.concatenate(part) for part in zip(*found, strict=True))  # type: ignore[return-value]


def _dtype_of(spec: Any) -> np.dtype:
    """The dtype of a payload column: ``float``, ``int``, ``bool``, ``object`` or numpy's."""
    if spec is str:
        return np.dtype(object)  # any length of text
    return np.dtype(spec)


class Messages:
    """Messages between the agents of a population, in topics, with payload columns.

    Each message has a topic, a sender and a recipient, and carries one value per payload
    column. ``send``, ``deliver``, ``count`` and ``inbox`` run on the main thread (from
    another thread, go through ``kiln.call_soon``). ``send`` queues messages, ``deliver``
    turns the queued sends into inboxes once per simulation step, and ``count`` and
    ``inbox`` read them. An agent that has died by ``deliver`` does not receive, but what
    it sent still arrives (a death cry): measured from where it stood at ``send``. One
    that dies after ``deliver`` is dropped from what ``count`` and ``inbox`` return. A
    sender is always named by its id, which is never given to another agent.

    A radius beyond the sensed one makes ``deliver`` search for neighbours itself, at
    every call (2,000 agents at radius 100: 16 ms against 0.3 ms from the senses), so
    sense at the largest message radius. The first such ``deliver`` warns, once per
    ``Messages``.

    Args:
        pop: The population whose agents send and receive.
        topics: The topics, one or more distinct names.
        payload: The payload columns, as ``{name: dtype}``: ``float``, ``int``, ``bool``,
            any numpy dtype, or ``object`` (or ``str``) for values of any kind, such as
            text. None for messages that carry nothing but a topic and a sender.

    Attributes:
        pop: The population.

    Raises:
        ValueError: If ``topics`` is empty or repeats a name, or a payload column is
            named ``recipient``, ``sender_id``, ``distance`` or ``columns``, is not an
            identifier, or has a dtype numpy cannot make.

    See also: ``Inbox``, ``Agent``, ``Minds``.
    """

    def __init__(
        self,
        pop: Population,
        topics: Sequence[str],
        payload: Mapping[str, Any] | None = None,
    ):
        topics = tuple(str(t) for t in ([topics] if isinstance(topics, str) else topics))
        if not topics or len(set(topics)) != len(topics):
            raise ValueError(f"topics must be one or more distinct names, got {topics}")
        columns = {}
        for name, spec in (payload or {}).items():
            if not str(name).isidentifier() or name in _RESERVED or str(name).startswith("_"):
                raise ValueError(
                    f"{name!r} cannot be a payload column: use an identifier other than "
                    f"{', '.join(_RESERVED)}"
                )
            try:
                columns[str(name)] = _dtype_of(spec)
            except TypeError as error:
                raise ValueError(f"payload column {name!r} has no dtype: {spec!r}") from error
        self.pop = pop
        self._topics = topics
        self._columns = columns
        self._pending: list[dict[str, Any]] = []
        self._boxes = {t: self._empty_box() for t in topics}
        self._delivered = 0  # bumped by deliver: the readings below are cached against it
        self._cache: dict[tuple, Any] = {}
        self._warned = False
        self._players: dict[str, Any] = {}  # topic -> weakref to the Voices that plays it

    def __repr__(self) -> str:
        return (
            f"<Messages {list(self._topics)} columns {list(self._columns)}, "
            f"{len(self._pending)} queued>"
        )

    @property
    def topics(self) -> tuple[str, ...]:
        """The topics, a tuple."""
        return self._topics

    @property
    def payload(self) -> dict[str, np.dtype]:
        """The payload columns and their dtypes, ``{name: dtype}`` (a copy)."""
        return dict(self._columns)

    def _empty_box(self) -> dict[str, np.ndarray]:
        box = {
            "recipient_id": np.empty(0, np.int64),
            "sender_id": np.empty(0, np.int64),
            "distance": np.empty(0, np.float64),
        }
        box.update({name: np.empty(0, dtype) for name, dtype in self._columns.items()})
        return box

    @staticmethod
    def _main_thread(what: str) -> None:
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError(f"{what} runs on the main thread; call it through kiln.call_soon")

    def _topic(self, topic: str) -> str:
        if topic not in self._boxes:
            raise ValueError(f"{topic!r} is not a topic of these messages: {list(self._topics)}")
        return topic

    def _senders(self, mask: ArrayLike) -> np.ndarray:
        """The sending agents' indices, from a boolean mask or integer indices."""
        pop = self.pop
        mask = np.asarray(mask)
        if mask.dtype == bool:
            if mask.shape != (len(pop),):
                raise ValueError(f"send needs a boolean mask of shape ({len(pop)},)")
            return np.flatnonzero(mask)
        if mask.size == 0:
            return np.empty(0, np.int64)
        if mask.dtype.kind not in "iu" or mask.ndim != 1:
            raise ValueError(f"send takes a boolean mask or integer indices, not {mask.dtype}")
        if mask.min() < 0 or mask.max() >= len(pop):
            raise IndexError(f"send indices must be 0 to {len(pop) - 1}")
        if len(np.unique(mask)) != len(mask):
            raise ValueError("send got an agent twice: send once per agent and call")
        return mask.astype(np.int64)

    def _column(self, name: str, value: Any, k: int) -> np.ndarray:
        """``value`` as a payload column of ``k`` rows: one value for all, or one per sender.

        A list, or a 1-D array, of length ``k`` is one value per sender. Anything else is
        one value for all: a scalar, text, a dict, a tuple (a point, say) or a list of
        another length.
        """
        dtype = self._columns[name]
        per_sender = (
            isinstance(value, list) or (isinstance(value, np.ndarray) and value.ndim == 1)
        ) and len(value) == k
        if dtype.kind == "O":  # text, dicts, anything
            out = np.empty(k, object)
            for row in range(k):
                out[row] = value[row] if per_sender else value
            return out
        if isinstance(value, tuple):
            raise ValueError(
                f"payload {name!r} got a tuple, which is one value: use a list or an array "
                f"for one per sender"
            )
        array = np.asarray(value)
        fits = np.can_cast(array.dtype, dtype, "same_kind") or (
            array.dtype.kind in "iu" and dtype.kind in "iu"
        )
        if not fits:
            raise ValueError(f"payload {name!r} holds {dtype} values and cannot hold {array.dtype}")
        refuse_out_of_range(f"payload {name!r}", array, dtype)
        if array.ndim == 0:
            return np.full(k, array, dtype)
        if array.shape != (k,):
            raise ValueError(
                f"payload {name!r} needs one value or one per sender ({k}), got {array.shape}"
            )
        return array.astype(dtype)

    def send(
        self,
        mask: ArrayLike,
        topic: str,
        *,
        radius: float | None = None,
        to: int | ArrayLike | None = None,
        **payload: Any,
    ) -> None:
        """Queues a message from each of some agents, for ``deliver`` to deliver.

        Give exactly one of ``radius`` and ``to``. With ``radius``, each sender's message
        goes to every other agent closer than that when ``deliver`` runs. With ``to``,
        it goes to the agent with that id, whatever the distance. A recipient that has
        died by ``deliver`` does not get it; a sender that has died still delivers it
        (a death cry), from where it stood at ``send``. On a topic an ``agents.Voices``
        plays (``Voices.play_calls``), each sender's message is also one note, heard at
        the next ``Voices.update``. Call it on the main thread; from another thread, use
        ``kiln.call_soon``.

        Args:
            mask: The senders: a boolean mask of ``len(pop)`` or their indices.
            topic: One of the topics.
            radius: How far the message carries, in world units, above 0.
            to: The recipients' ids: one id for every sender, or one per sender.
            **payload: A value for every payload column. A list, or a 1-D array, of
                one value per sender gives each sender its own; anything else (a scalar,
                text, a dict, a tuple) is one value for all the senders, so a tuple
                such as a point is never spread across them. A list of another length
                is one value for all too.

        Raises:
            RuntimeError: If called off the main thread.
            ValueError: If the topic is unknown, not exactly one of ``radius`` and ``to``
                is given, the radius is not above 0, the ``to`` is of the wrong shape,
                the payload columns are not the messages' own or hold the wrong values, or
                on a topic a ``Voices`` plays, a sender's pitch or pan is not finite (then
                nothing is sent).
            IndexError: If a sender index is out of range.
        """
        self._main_thread("send")
        self._topic(topic)
        if (radius is None) == (to is None):
            raise ValueError("send needs exactly one of radius and to")
        if radius is not None and not (math.isfinite(radius) and radius > 0):
            raise ValueError(f"radius must be above 0, got {radius!r}")
        wrong = sorted(set(payload) ^ set(self._columns))
        if wrong:
            raise ValueError(
                f"send needs a value for each payload column {list(self._columns)}; "
                f"mismatch: {wrong}"
            )
        senders = self._senders(mask)
        k = len(senders)
        targets = None
        if to is not None:
            targets = np.asarray(to)
            if targets.dtype.kind not in "iu" or targets.ndim > 1:
                raise ValueError("to takes agent ids: one, or one per sender")
            if targets.ndim == 0:
                targets = np.full(k, targets, np.int64)
            elif targets.shape != (k,):
                raise ValueError(f"to needs one id or one per sender ({k}), got {targets.shape}")
            targets = targets.astype(np.int64)
        columns = {name: self._column(name, value, k) for name, value in payload.items()}
        player = self._players.get(topic)
        voices = None if player is None else player()
        if k and voices is not None:  # heard: Voices.play_calls; it raises before the queue
            voices._called(senders, columns)
        if k:
            self._pending.append(
                {
                    "topic": topic,
                    "sender_id": self.pop.id[senders].copy(),
                    "sender_pos": self.pop.pos[senders].copy(),  # for a sender that dies
                    "radius": None if radius is None else float(radius),
                    "to": targets,
                    "columns": columns,
                }
            )

    def deliver(self) -> None:
        """Turns the sends queued since the last call into inboxes, replacing the last ones.

        Call it once per simulation step, after ``pop.sense`` and before the agents
        read their inboxes. A radius send reuses the pairs of ``pop.senses`` when its
        radius is within the sensed one, so the neighbour search does not run again;
        past it, the first call warns and every call searches. A sender that has died
        since ``send`` still delivers, measured from where it stood at ``send``.

        Raises:
            RuntimeError: If called off the main thread.
        """
        self._main_thread("deliver")
        pop = self.pop
        parts: dict[str, list[dict[str, np.ndarray]]] = {t: [] for t in self._topics}
        pairs: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for send in self._pending:
            sender = pop.index_of(send["sender_id"])
            alive = sender >= 0
            if send["radius"] is not None:
                radius = send["radius"]
                if not self._warned and pop.senses is not None and radius > pop.senses.radius:
                    self._warned = True
                    warnings.warn(
                        f"a message radius of {radius} is past the sensed radius "
                        f"{pop.senses.radius}, so deliver searches for neighbours on every call: "
                        f"sense at the largest message radius",
                        stacklevel=2,
                    )
                if radius not in pairs:
                    i, j, d = neighbour_pairs(pop, radius)
                    pairs[radius] = (np.concatenate([i, j]), np.concatenate([j, i]), np.tile(d, 2))
                src, dst, dist = pairs[radius]
                row_of = np.full(len(pop), -1, np.int64)
                row_of[sender[alive]] = np.flatnonzero(alive)
                rows = row_of[src]
                hit = np.flatnonzero(rows >= 0)
                rows, recipient, distance = rows[hit], dst[hit], dist[hit]
                if not alive.all():  # the dead still send, from where they stood
                    gone = np.flatnonzero(~alive)
                    r, recipient_of, d = _around(pop.pos, send["sender_pos"][gone], radius)
                    rows = np.concatenate([rows, gone[r]])
                    recipient = np.concatenate([recipient, recipient_of])
                    distance = np.concatenate([distance, d])
            else:
                target = pop.index_of(send["to"])
                rows = np.flatnonzero(target >= 0)
                recipient = target[rows]
                origin = send["sender_pos"][rows].copy()
                here = alive[rows]
                origin[here] = pop.pos[sender[rows][here]]
                gap = origin - pop.pos[recipient]
                distance = np.sqrt((gap * gap).sum(axis=1))
            part = {
                "recipient_id": pop.id[recipient],
                "sender_id": send["sender_id"][rows],
                "distance": np.asarray(distance, np.float64),
            }
            part.update({name: column[rows] for name, column in send["columns"].items()})
            parts[send["topic"]].append(part)
        boxes = {}
        for topic, found in parts.items():
            if not found:
                boxes[topic] = self._empty_box()
                continue
            box = {key: np.concatenate([p[key] for p in found]) for key in found[0]}
            order = np.lexsort((box["sender_id"], box["recipient_id"]))  # stable: send order
            boxes[topic] = {key: column[order] for key, column in box.items()}
        self._boxes = boxes
        self._pending = []
        self._delivered += 1
        self._cache.clear()

    def _alive(self, topic: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """The topic's delivered messages whose recipients are still here, and their indices."""
        key = ("alive", topic, self.pop._version)
        if key not in self._cache:
            box = self._boxes[self._topic(topic)]
            index = self.pop.index_of(box["recipient_id"])
            keep = np.flatnonzero(index >= 0)
            self._cache[key] = ({name: column[keep] for name, column in box.items()}, index[keep])
        return self._cache[key]

    def count(self, topic: str) -> np.ndarray:
        """Returns how many messages of a topic each agent received at the last ``deliver``.

        Args:
            topic: One of the topics.

        Returns:
            An ``(n,)`` int64 array, one per agent as the population is now.

        Raises:
            RuntimeError: If called off the main thread.
            ValueError: If the topic is unknown.
        """
        self._main_thread("count")
        _, index = self._alive(topic)
        return np.bincount(index, minlength=len(self.pop)).astype(np.int64)

    def inbox(self, topic: str) -> Inbox:
        """Returns the messages of a topic that agents received at the last ``deliver``.

        Args:
            topic: One of the topics.

        Returns:
            An ``Inbox`` with a row per message, ordered by recipient and then sender.

        Raises:
            RuntimeError: If called off the main thread.
            ValueError: If the topic is unknown.
        """
        self._main_thread("inbox")
        box, index = self._alive(topic)
        payload = {name: box[name] for name in self._columns}
        return Inbox(index, box["sender_id"], box["distance"], **payload)
