"""OSC in and out: ``kiln.OscReceiver``, ``kiln.OscSender`` and the messages they carry.

OSC is how music software (Ableton Live through Max for Live, SuperCollider, Max, TouchOSC)
talks to a sketch over UDP. A receiver listens on a port and a sketch reads what arrived, on
the main thread, in the order it was sent::

    class Sketch(kiln.App):
        def setup(self):
            self.osc = kiln.OscReceiver(7400)
            self.level = 0.0

        def update(self):
            for message in self.osc:
                if message.address == "/level":
                    self.level = message.args[0]

        def draw(self):
            kiln.circle(200, 200, 20 + 100 * self.level)

A sender is one line, ``kiln.OscSender("127.0.0.1", 7400).send_message("/level", 0.5)``.

Nothing loads a third-party library: the codec is in this module. A message carries ints,
floats (32-bit), strings and blobs (``bytes``); a bundle carries messages and bundles, and
a receiver hands the messages of a bundle on in order, as if they had arrived one by one.
Addresses match exactly, there is no pattern matching, and only UDP is used.

A receiver's thread decodes each packet and queues its messages; ``kiln.call_soon`` lands
them in the receiver's mailbox at the start of the frame, with the other calls from other
threads, after the window's own mouse and keyboard callbacks and before scripted events and
``update``. No message arrives while ``update`` or ``draw`` runs. A flood cannot stall a
frame: a frame lands at most ``osc.DRAIN`` messages per receiver, and a receiver holds at
most ``2 * osc.MAILBOX`` waiting (see ``OscReceiver``); past that it drops the oldest and
counts them in ``dropped``. A packet that is not valid OSC is dropped and counted in
``malformed``; it never raises. Only the argument types ``i``, ``f``, ``s`` and ``b`` are
read: a packet with any other type tag, or with no type tag string, is dropped whole. Receivers
and senders close when the sketch ends.
"""

import socket
import struct
import threading
import time
import warnings
from collections import deque
from numbers import Integral, Real

from kiln import _state
from kiln.utils import call_soon

__all__ = [
    "IMMEDIATELY",
    "OscBundle",
    "OscMessage",
    "OscReceiver",
    "OscSender",
    "decode",
    "encode",
]

# The most messages one receiver keeps waiting, on each side of the main thread's turn: those
# its thread has decoded and those landed in its mailbox. The oldest are dropped past it.
MAILBOX = 4096
# The most messages one receiver lands per frame; a backlog lands over the next frames.
DRAIN = 1024
# How deep bundles nest in a packet, both ways.
MAX_DEPTH = 16
# The timetag of a bundle meant to run at once: the OSC "immediately" value.
IMMEDIATELY = 1

_POLL = 0.02  # seconds a receiver's thread waits for a packet before it checks for close
_RECV_BUFFER = 1 << 22  # the socket's receive buffer: room for a burst between two reads
_MAX_PACKET = 65507  # the largest UDP payload
_BUNDLE = b"#bundle\x00"
_INT = struct.Struct(">i")
_FLOAT = struct.Struct(">f")
_TIMETAG = struct.Struct(">Q")


class OscMessage:
    """One OSC message: an address and its arguments.

    ``OscMessage("/kiln/meter", 3, 0.5)`` builds one to send in a bundle, and a receiver
    hands them out. Arguments are ``int`` (32-bit), ``float`` (a received float is the
    32-bit value), ``str`` or ``bytes``; they are checked when the message is encoded.
    Messages compare equal when their addresses and arguments do.

    Attributes:
        address: The address, a string starting with ``/``.
        args: The arguments, a tuple.

    See also: ``OscReceiver``, ``OscSender``, ``OscBundle``.
    """

    __slots__ = ("address", "args")

    def __init__(self, address: str, *args: Real | str | bytes | bytearray | memoryview) -> None:
        self.address = address
        self.args = args

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OscMessage):
            return NotImplemented
        return self.address == other.address and self.args == other.args

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"OscMessage({', '.join(repr(a) for a in (self.address, *self.args))})"


class OscBundle:
    """A group of messages, and bundles, sent together.

    A bundle is encoded as one packet. A receiver takes its messages apart, in order, and does
    not wait for the timetag.

    Attributes:
        elements: The messages and bundles in it, a tuple, in order.
        timetag: The 64-bit OSC timetag, seconds since 1900 in the top 32 bits and the
            fraction in the bottom 32. ``osc.IMMEDIATELY`` (1) is the default.

    See also: ``OscSender.send_bundle``, ``OscMessage``.
    """

    __slots__ = ("elements", "timetag")

    def __init__(self, *elements: "OscMessage | OscBundle", timetag: int = IMMEDIATELY) -> None:
        self.elements = elements
        self.timetag = timetag

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OscBundle):
            return NotImplemented
        return self.timetag == other.timetag and self.elements == other.elements

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"OscBundle({', '.join(repr(e) for e in self.elements)}, timetag={self.timetag})"


def _string(text: str) -> bytes:
    raw = text.encode("utf-8")
    if b"\x00" in raw:
        raise ValueError(f"an OSC string cannot hold a NUL character: {text!r}")
    return raw + b"\x00" * (4 - len(raw) % 4)


def _encode_message(message: OscMessage) -> bytes:
    address = message.address
    if not isinstance(address, str) or not address.startswith("/"):
        raise ValueError(f"an OSC address is a string starting with '/', got {address!r}")
    tags = ","
    parts = []
    for arg in message.args:
        if isinstance(arg, bool):
            raise TypeError(f"an OSC argument is an int, float, str or bytes, not {arg!r}")
        if isinstance(arg, Integral):
            if not -(2**31) <= arg < 2**31:
                raise ValueError(f"an OSC int is 32 bits, got {arg!r}")
            tags += "i"
            parts.append(_INT.pack(int(arg)))
        elif isinstance(arg, Real):
            try:
                parts.append(_FLOAT.pack(float(arg)))
            except OverflowError:
                raise ValueError(f"{arg!r} does not fit an OSC float (32 bits)") from None
            tags += "f"
        elif isinstance(arg, str):
            tags += "s"
            parts.append(_string(arg))
        elif isinstance(arg, bytes | bytearray | memoryview):
            raw = bytes(arg)
            tags += "b"
            parts.append(_INT.pack(len(raw)) + raw + b"\x00" * (-len(raw) % 4))
        else:
            raise TypeError(f"an OSC argument is an int, float, str or bytes, not {arg!r}")
    return _string(address) + _string(tags) + b"".join(parts)


def _encode(packet: "OscMessage | OscBundle", depth: int) -> bytes:
    if isinstance(packet, OscMessage):
        return _encode_message(packet)
    if not isinstance(packet, OscBundle):
        raise TypeError(f"an OSC packet is an OscMessage or an OscBundle, not {packet!r}")
    if depth >= MAX_DEPTH:
        raise ValueError(f"bundles nest at most {MAX_DEPTH} deep")
    timetag = packet.timetag
    if not (isinstance(timetag, Integral) and 0 <= timetag < 2**64):
        raise ValueError(f"a timetag is a 64-bit unsigned int, got {timetag!r}")
    parts = [_BUNDLE, _TIMETAG.pack(int(timetag))]
    for element in packet.elements:
        body = _encode(element, depth + 1)
        parts.append(_INT.pack(len(body)))
        parts.append(body)
    return b"".join(parts)


def encode(packet: "OscMessage | OscBundle") -> bytes:
    """Returns the OSC 1.0 bytes of a message or a bundle.

    Args:
        packet: The ``OscMessage`` or ``OscBundle`` to encode.

    Returns:
        The packet, big-endian and padded to 4 bytes as OSC says: ``decode(encode(p)) == p``
        for any packet whose floats are 32-bit values.

    Raises:
        ValueError: The address does not start with ``/``, an int does not fit 32 bits, a
            float does not fit 32 bits, a string holds a NUL, a timetag is not a 64-bit
            unsigned int, or bundles nest deeper than 16.
        TypeError: An argument is not an int, float, str or bytes (a ``bool`` is not), or the
            packet is not an ``OscMessage`` or an ``OscBundle``.
    """
    return _encode(packet, 0)


def _read_string(data: bytes, pos: int) -> tuple[str, int]:
    stop = data.find(b"\x00", pos)
    if stop < 0:
        raise ValueError("a string has no end")
    after = pos + ((stop - pos) // 4 + 1) * 4
    if after > len(data) or data[stop:after].count(0) != after - stop:
        raise ValueError("a string is not padded to 4 bytes")
    try:
        return data[pos:stop].decode("utf-8"), after
    except UnicodeDecodeError:
        raise ValueError("a string is not UTF-8") from None


def _decode_message(data: bytes) -> OscMessage:
    address, pos = _read_string(data, 0)
    if not address.startswith("/"):
        raise ValueError(f"an address starts with '/', got {address!r}")
    if pos >= len(data):
        raise ValueError("a message has no type tags")
    tags, pos = _read_string(data, pos)
    if not tags.startswith(","):
        raise ValueError("a message's type tags start with ','")
    tags = tags[1:]
    if not tags.strip("if"):  # numbers only: one unpack (struct keeps its own small cache)
        if pos + 4 * len(tags) != len(data):  # checked first: nothing is compiled for a lie
            raise ValueError("a message's arguments do not fit its type tags")
        return OscMessage(address, *struct.unpack_from(">" + tags, data, pos))
    args: list = []
    for tag in tags:
        if tag == "i" or tag == "f":
            if pos + 4 > len(data):
                raise ValueError("a message ends inside an argument")
            args.append((_INT if tag == "i" else _FLOAT).unpack_from(data, pos)[0])
            pos += 4
        elif tag == "s":
            text, pos = _read_string(data, pos)
            args.append(text)
        elif tag == "b":
            if pos + 4 > len(data):
                raise ValueError("a message ends inside a blob")
            size = _INT.unpack_from(data, pos)[0]
            pos += 4
            after = pos + size + (-size % 4)
            if size < 0 or after > len(data):
                raise ValueError("a blob runs past the message")
            args.append(data[pos : pos + size])
            pos = after
        else:
            raise ValueError(f"unsupported OSC type tag {tag!r}")
    if pos != len(data):
        raise ValueError("a message has bytes past its last argument")
    return OscMessage(address, *args)


def _decode(data: bytes, depth: int) -> "OscMessage | OscBundle":
    if len(data) < 4 or len(data) % 4:
        raise ValueError("a packet is a whole number of 4-byte words")
    if data[:1] == b"/":
        return _decode_message(data)
    if not data.startswith(_BUNDLE):
        raise ValueError("a packet starts with '/' or '#bundle'")
    if depth >= MAX_DEPTH:
        raise ValueError(f"bundles nest at most {MAX_DEPTH} deep")
    if len(data) < 16:
        raise ValueError("a bundle has no timetag")
    timetag = _TIMETAG.unpack_from(data, 8)[0]
    pos = 16
    elements: list = []
    while pos < len(data):
        if pos + 4 > len(data):
            raise ValueError("a bundle ends inside an element's size")
        size = _INT.unpack_from(data, pos)[0]
        pos += 4
        if size <= 0 or size % 4 or pos + size > len(data):
            raise ValueError("a bundle element's size is wrong")
        elements.append(_decode(data[pos : pos + size], depth + 1))
        pos += size
    return OscBundle(*elements, timetag=timetag)


def decode(data: "bytes | bytearray | memoryview") -> "OscMessage | OscBundle":
    """Returns the message or bundle a packet's bytes hold.

    Args:
        data: One OSC 1.0 packet. Arguments of type ``i``, ``f``, ``s`` and ``b`` are read.

    Returns:
        An ``OscMessage``, or an ``OscBundle`` for a packet that starts with ``#bundle``.

    Raises:
        ValueError: The packet is not valid OSC (a size, a padding, a type tag or an address
            is wrong, a string is not UTF-8, bundles nest deeper than 16), or it holds a type
            tag other than ``i``, ``f``, ``s`` and ``b``.
    """
    return _decode(bytes(data), 0)


def _flatten(packet: "OscMessage | OscBundle", out: list) -> list:
    if isinstance(packet, OscMessage):
        out.append(packet)
    else:
        for element in packet.elements:
            _flatten(element, out)
    return out


# The open receivers and senders, closed when a sketch ends.
_open: set = set()


def _close_all() -> None:
    """Closes every open receiver and sender; runs when a sketch ends."""
    failed = []
    ports = tuple(_open)
    for port in ports:  # every receiver's thread is told first, so the joins overlap
        if isinstance(port, OscReceiver):
            port._closed = True
    for port in ports:
        try:
            port.close()
        except Exception as error:  # the next ones still close; warned below
            failed.append(f"{port!r} ({error!r})")
    if failed:
        warnings.warn(
            f"could not close OSC port(s) at the end of the run: {', '.join(failed)}",
            RuntimeWarning,
            stacklevel=2,
        )


def _register(port: "OscReceiver | OscSender") -> None:
    _open.add(port)
    if _close_all not in _state.reset_hooks:
        _state.reset_hooks.append(_close_all)


class OscReceiver:
    """Listens for OSC on a UDP port and keeps the messages waiting for the sketch.

    Opening binds the port and starts listening at once. Messages wait in the mailbox, which
    changes only at the start of a frame (after the window's mouse and keyboard callbacks,
    before scripted events and ``update``), so a sketch reads them in ``update`` and sees the
    same ones all through the frame::

        osc = kiln.OscReceiver(7400)
        ...
        for message in osc:                     # in update: everything waiting, oldest first
            print(message.address, message.args)

    The receiver closes when the sketch ends, or with ``close()``, or at the end of a ``with``
    block. Listening on ``"127.0.0.1"`` (the default) takes messages from programs on this
    computer only. To take them from other computers listen on ``"0.0.0.0"``: macOS then asks
    once whether the app may accept incoming network connections, and a firewall may block
    the port.

    Messages need a running sketch (or ``kiln.testing.drain_calls()`` in a test) to reach
    the mailbox. A frame lands at most ``kiln.osc.DRAIN`` (1024) messages, so a flood costs
    the sketch a bounded amount of time per frame. Up to ``kiln.osc.MAILBOX`` (4096) decoded
    messages wait for a frame and up to 4096 more wait in the mailbox for the sketch to read
    them, so a receiver holds at most 8192; past either limit the oldest are dropped and
    counted in ``dropped``, and the latest messages win. At the usual rates (about 16 messages
    a frame) nothing waits. Under a flood that stays above 1024 messages a frame, messages
    arrive some frames late: a full queue of 4096 takes four frames to land.

    Only the argument types ``i``, ``f``, ``s`` and ``b`` are read. A packet with any other
    type tag (``T``, ``F``, ``N``, ``d``, ``h`` ...), or with no type tag string, is dropped
    whole, a bundle with it, and counted in ``malformed``.

    Attributes:
        port: The port it listens on (the real one when 0 was asked for).
        host: The address it listens on.
        dropped: How many messages were dropped for want of room.
        malformed: How many packets were dropped for not being valid OSC.
        received: How many messages arrived, including those dropped.
        closed: Whether it is closed.

    See also: ``OscSender``, ``OscMessage``.
    """

    def __init__(self, port: int, host: str = "127.0.0.1") -> None:
        """Binds ``port`` on ``host`` and starts listening.

        Args:
            port: The UDP port. 0 takes any free one, which ``port`` then reports.
            host: The address to listen on: ``"127.0.0.1"`` for this computer only,
                ``"0.0.0.0"`` for every network.

        Raises:
            OSError: The port is in use or cannot be bound.
        """
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, _RECV_BUFFER)
            except OSError:  # the system keeps its own size
                pass
            sock.bind((host, port))
        except OSError as error:
            sock.close()
            raise OSError(
                error.errno, f"cannot listen for OSC on {host}:{port}: {error.strerror}"
            ) from error
        except BaseException:  # an invalid port or host: not an OSError, still a socket to free
            sock.close()
            raise
        sock.settimeout(_POLL)
        self._socket = sock
        self._host = host
        self._port = sock.getsockname()[1]
        self._closed = False  # told to stop (set first by the end of a run)
        self._released = False  # close() has run
        self._incoming: deque = deque()  # decoded, waiting for the main thread's turn
        self._mailbox: deque = deque()  # landed: what the sketch reads
        self._pending = False  # one landing is queued in call_soon
        self._dropped_in = 0  # written by the receiver's thread only
        self._dropped_out = 0  # written on the main thread (the landing, and close())
        self._malformed = 0
        self._received = 0
        _register(self)
        self._thread = threading.Thread(target=self._listen, name="kiln-osc", daemon=True)
        self._thread.start()

    @property
    def port(self) -> int:
        return self._port

    @property
    def host(self) -> str:
        return self._host

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def dropped(self) -> int:
        return self._dropped_in + self._dropped_out

    @property
    def malformed(self) -> int:
        return self._malformed

    @property
    def received(self) -> int:
        return self._received

    def _listen(self) -> None:
        # The receiver's thread: read, decode, queue; nothing else.
        sock = self._socket
        buffer = bytearray(_MAX_PACKET)
        view = memoryview(buffer)
        while not self._closed:
            try:
                size = sock.recv_into(buffer)
            except TimeoutError:
                continue
            except OSError:
                if self._closed:  # closed under it
                    return
                time.sleep(0.05)  # an error of the network's: keep listening
                continue
            try:
                messages = _flatten(_decode(bytes(view[:size]), 0), [])
            except Exception:  # not OSC; whatever it was, the thread goes on
                self._malformed += 1
                continue
            for message in messages:
                self._post(message)

    def _post(self, message: OscMessage) -> None:
        self._received += 1
        incoming = self._incoming
        if len(incoming) >= MAILBOX:
            try:
                incoming.popleft()
                self._dropped_in += 1
            except IndexError:  # the main thread emptied it meanwhile
                pass
        incoming.append(message)
        if not self._pending:
            self._pending = True
            call_soon(self._land)

    def _land(self) -> None:
        # The main thread, from the frame's call_soon queue: at most DRAIN messages move.
        self._pending = False  # first: a message posted from here on queues another landing
        if self._closed:
            return
        incoming, mailbox = self._incoming, self._mailbox
        for _ in range(min(len(incoming), DRAIN)):
            try:
                message = incoming.popleft()
            except IndexError:  # the thread dropped the oldest meanwhile
                break
            if len(mailbox) >= MAILBOX:
                mailbox.popleft()
                self._dropped_out += 1
            mailbox.append(message)
        if incoming and not self._pending:  # the rest lands next frame
            self._pending = True
            call_soon(self._land)

    def has_waiting_messages(self) -> bool:
        """Returns whether the mailbox holds a message."""
        return bool(self._mailbox)

    def get_next_message(self) -> OscMessage | None:
        """Takes the oldest message out of the mailbox.

        Returns:
            The message, or ``None`` when none is waiting.
        """
        try:
            return self._mailbox.popleft()
        except IndexError:
            return None

    def __iter__(self) -> "OscReceiver":
        return self

    def __next__(self) -> OscMessage:
        """Takes the oldest message, so ``for message in receiver`` reads all that wait."""
        try:
            return self._mailbox.popleft()
        except IndexError:
            raise StopIteration from None

    def close(self) -> None:
        """Stops listening and frees the port; messages not yet read are dropped.

        The dropped messages are counted in ``dropped``. Closing twice does nothing.
        """
        if self._released:
            return
        self._released = True
        self._closed = True
        _open.discard(self)
        try:
            if threading.current_thread() is not self._thread and self._thread.is_alive():
                self._thread.join(1.0)
        finally:  # the socket is freed and the waiting messages counted whatever the join did
            self._socket.close()
            self._dropped_out += len(self._incoming) + len(self._mailbox)
            self._incoming.clear()
            self._mailbox.clear()

    def __enter__(self) -> "OscReceiver":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"OscReceiver({self.port}, {self.host!r}{', closed' if self._closed else ''})"


class OscSender:
    """Sends OSC over UDP to one host and port.

    ::

        out = kiln.OscSender("127.0.0.1", 7400)
        out.send_message("/level", 0.5)
        out.send_message("/note", 60, 0.8, "piano")

    UDP has no connection: a message to a port nobody listens on is lost without an error. The
    sender closes when the sketch ends, or with ``close()``, or at the end of a ``with`` block.
    Sending to another computer may make macOS ask whether the app may use the network.

    Attributes:
        host: The address it sends to.
        port: The port it sends to.
        closed: Whether it is closed.

    See also: ``OscReceiver``, ``OscMessage``, ``OscBundle``.
    """

    def __init__(self, host: str, port: int) -> None:
        """Opens a socket that sends to ``host`` and ``port``.

        Args:
            host: A host name or an IPv4 address, such as ``"127.0.0.1"`` or ``"192.168.1.20"``.
            port: The UDP port to send to.

        Raises:
            OSError: The host name does not resolve.
        """
        self._address = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_DGRAM)[0][4]
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._host = host
        self._port = port
        self._closed = False
        _register(self)

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def closed(self) -> bool:
        return self._closed

    def send_message(
        self, address: str, *args: Real | str | bytes | bytearray | memoryview
    ) -> None:
        """Sends one message.

        Args:
            address: The OSC address, starting with ``/``.
            *args: The arguments: ints (32-bit), floats (sent as 32-bit), strings and
                ``bytes``.

        Raises:
            ValueError: The address, an int, a float or a string cannot be encoded, or the
                message is larger than one UDP packet (65,507 bytes).
            TypeError: An argument is of another type (a ``bool`` is not an int here).
            OSError: The network refused the packet. On macOS a datagram of more than 9,216
                bytes is refused, so keep messages under that.
            RuntimeError: The sender is closed.
        """
        self._send(_encode_message(OscMessage(address, *args)))

    def send_bundle(self, bundle: OscBundle) -> None:
        """Sends a bundle, its messages together in one packet.

        Args:
            bundle: The ``OscBundle`` to send, which may hold other bundles.

        Raises:
            ValueError: The bundle cannot be encoded or is larger than one UDP packet.
            TypeError: An argument is not an int, float, str or bytes.
            OSError: The network refused the packet. On macOS a datagram of more than 9,216
                bytes is refused, so keep bundles under that.
            RuntimeError: The sender is closed.
        """
        if not isinstance(bundle, OscBundle):
            raise TypeError(f"send_bundle takes an OscBundle, not {bundle!r}")
        self._send(_encode(bundle, 0))

    def _send(self, packet: bytes) -> None:
        if self._closed:
            raise RuntimeError("this OscSender is closed")
        if len(packet) > _MAX_PACKET:
            raise ValueError(
                f"an OSC packet is at most {_MAX_PACKET} bytes, this one {len(packet)}"
            )
        self._socket.sendto(packet, self._address)

    def close(self) -> None:
        """Releases the socket. Closing twice does nothing."""
        if self._closed:
            return
        self._closed = True
        _open.discard(self)
        self._socket.close()

    def __enter__(self) -> "OscSender":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"OscSender({self.host!r}, {self.port}{', closed' if self._closed else ''})"
