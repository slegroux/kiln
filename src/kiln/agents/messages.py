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
radius and by a search of its own when it does not.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from kiln.agents.population import Population
from kiln.agents.senses import neighbour_pairs

_RESERVED = ("recipient", "sender_id", "distance")


class Inbox:
    """The messages of one topic that agents received at the last ``deliver``.

    One row per message, in the order of ``recipient`` and then ``sender_id``. A
    payload column is an attribute under its own name, next to the three below.

    Attributes:
        recipient: (m,) int64 index of the agent that received each message, in the
            population as it is now.
        sender_id: (m,) int64 stable id of the agent that sent it.
        distance: (m,) float64 distance between the two agents at ``deliver``; for a
            send to ids, the distance between sender and recipient.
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


def _dtype_of(spec: Any) -> np.dtype:
    """The dtype of a payload column: ``float``, ``int``, ``bool``, ``object`` or numpy's."""
    if spec is str:
        return np.dtype(object)  # any length of text
    return np.dtype(spec)


class Messages:
    """Messages between the agents of a population, in topics, with payload columns.

    Each message has a topic, a sender and a recipient, and carries one value per payload
    column. ``send`` queues messages (on the main thread: from another thread, call it
    through ``kiln.call_soon``), ``deliver`` turns the queued sends into inboxes once per
    simulation step, and ``count`` and ``inbox`` read them. An agent that has died by
    ``deliver`` neither sends nor receives, and one that dies after it is dropped from
    what ``count`` and ``inbox`` return; a sender is always named by its id, which is
    never given to another agent.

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
            named ``recipient``, ``sender_id`` or ``distance``, is not an identifier, or
            has a dtype numpy cannot make.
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
        """``value`` as a payload column of ``k`` rows: one value for all, or one per sender."""
        dtype = self._columns[name]
        if dtype.kind == "O":  # text, dicts, anything: a list or array per sender, or one for all
            out = np.empty(k, object)
            if isinstance(value, np.ndarray | list | tuple) and len(value) == k:
                out[:] = list(value)
            else:
                out[:] = [value] * k
            return out
        array = np.asarray(value)
        fits = np.can_cast(array.dtype, dtype, "same_kind") or (
            array.dtype.kind in "iu" and dtype.kind in "iu"
        )
        if not fits:
            raise ValueError(f"payload {name!r} holds {dtype} values and cannot hold {array.dtype}")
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
        to: ArrayLike | None = None,
        **payload: Any,
    ) -> None:
        """Queues a message from each of some agents, for ``deliver`` to deliver.

        Give exactly one of ``radius`` and ``to``. With ``radius``, each sender's message
        goes to every other agent closer than that when ``deliver`` runs. With ``to``,
        it goes to the agent with that id, whatever the distance. A sender or recipient
        that has died by ``deliver`` drops its messages. Call it on the main thread; from
        another thread, use ``kiln.call_soon``.

        Args:
            mask: The senders: a boolean mask of ``len(pop)`` or their indices.
            topic: One of the topics.
            radius: How far the message carries, in world units, above 0.
            to: The recipients' ids: one id for every sender, or one per sender.
            **payload: A value for every payload column, each one value for all the
                senders or one per sender.

        Raises:
            RuntimeError: If called off the main thread.
            ValueError: If the topic is unknown, not exactly one of ``radius`` and ``to``
                is given, the radius is not above 0, the ``to`` is of the wrong shape, or
                the payload columns are not the messages' own or hold the wrong values.
            IndexError: If a sender index is out of range.
        """
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("send runs on the main thread; call it through kiln.call_soon")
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
        if k:
            self._pending.append(
                {
                    "topic": topic,
                    "sender_id": self.pop.id[senders].copy(),
                    "radius": None if radius is None else float(radius),
                    "to": targets,
                    "columns": columns,
                }
            )

    def deliver(self) -> None:
        """Turns the sends queued since the last call into inboxes, replacing the last ones.

        Call it once per simulation step, after ``pop.sense`` and before the agents
        read their inboxes. A radius send reuses the pairs of ``pop.senses`` when its
        radius is within the sensed one, so the neighbour search does not run again.
        """
        pop = self.pop
        parts: dict[str, list[dict[str, np.ndarray]]] = {t: [] for t in self._topics}
        pairs: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for send in self._pending:
            sender = pop.index_of(send["sender_id"])
            alive = sender >= 0
            if send["radius"] is not None:
                radius = send["radius"]
                if radius not in pairs:
                    i, j, d = neighbour_pairs(pop, radius)
                    pairs[radius] = (np.concatenate([i, j]), np.concatenate([j, i]), np.tile(d, 2))
                src, dst, dist = pairs[radius]
                row_of = np.full(len(pop), -1, np.int64)
                row_of[sender[alive]] = np.flatnonzero(alive)
                rows = row_of[src]
                hit = np.flatnonzero(rows >= 0)
                rows, recipient, distance = rows[hit], dst[hit], dist[hit]
            else:
                target = pop.index_of(send["to"])
                rows = np.flatnonzero(alive & (target >= 0))
                recipient = target[rows]
                gap = pop.pos[sender[rows]] - pop.pos[recipient]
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
            ValueError: If the topic is unknown.
        """
        _, index = self._alive(topic)
        return np.bincount(index, minlength=len(self.pop)).astype(np.int64)

    def inbox(self, topic: str) -> Inbox:
        """Returns the messages of a topic that agents received at the last ``deliver``.

        Args:
            topic: One of the topics.

        Returns:
            An ``Inbox`` with a row per message, ordered by recipient and then sender.

        Raises:
            ValueError: If the topic is unknown.
        """
        box, index = self._alive(topic)
        payload = {name: box[name] for name in self._columns}
        return Inbox(index, box["sender_id"], box["distance"], **payload)
