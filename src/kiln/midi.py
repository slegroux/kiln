"""MIDI in: ``kiln.midi.inputs()``, ``kiln.MidiInput`` and the messages it receives.

Open a controller by name and read it two ways: ``App.midi_received(message)`` is called
for every message, on the main thread, before ``update``; and the input's live state
(``input.cc[n]``, ``input.notes``, ``input.bend``) always holds the latest values::

    class Sketch(kiln.App):
        def setup(self):
            self.keys = kiln.MidiInput("SFC-60")

        def midi_received(self, message):
            if message.type == "note_on":
                print(message.note, message.value)

        def draw(self):
            kiln.circle(200, 200, 20 + 100 * self.keys.cc[16])

MIDI needs the ``midi`` extra, ``pip install "kiln-gl[midi]"``. ``import kiln`` does not
load it: it loads when a port is listed or opened.

Values are 0 to 1 (a pitch bend is -1 to 1) and channels are 1 to 16. The backend's
callback thread only parses the bytes and queues the message with ``kiln.call_soon``; no
other Kiln state is touched off the main thread. An open input is closed when the App ends.
"""

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Protocol, runtime_checkable

from kiln import _state
from kiln.utils import call_soon

__all__ = ["MidiInput", "MidiMessage", "MidiOutput", "inputs", "outputs"]

_INSTALL_HINT = 'MIDI needs the midi extra: pip install "kiln-gl[midi]"'

# Data bytes a channel message takes, by status high nibble.
_CHANNEL_DATA = {0x80: 2, 0x90: 2, 0xA0: 2, 0xB0: 2, 0xC0: 1, 0xD0: 1, 0xE0: 2}
_CHANNEL_TYPE = {
    0x80: "note_off",
    0x90: "note_on",
    0xA0: "poly_aftertouch",
    0xB0: "control_change",
    0xC0: "program_change",
    0xD0: "aftertouch",
    0xE0: "pitch_bend",
}
_REALTIME_TYPE = {0xF8: "clock", 0xFA: "start", 0xFB: "continue", 0xFC: "stop"}


@dataclass(frozen=True, slots=True)
class MidiMessage:
    """One MIDI message, as ``App.midi_received`` gets it.

    Fields that do not apply to a type are ``None``.

    Attributes:
        type: ``"note_on"``, ``"note_off"``, ``"control_change"``, ``"pitch_bend"``,
            ``"aftertouch"`` (channel pressure), ``"poly_aftertouch"``, ``"program_change"``,
            ``"clock"``, ``"start"``, ``"stop"``, ``"continue"``, ``"song_position"`` or
            ``"sysex"``. A note-on with velocity 0 is a ``"note_off"``.
        channel: The channel, 1 to 16; ``None`` for clock, transport, song position
            and sysex.
        value: The velocity, controller value, pressure or program number as 0 to 1
            (the byte over 127); a pitch bend as -1 to 1; a song position as 0 to 1 over
            its 14 bits. ``None`` for clock, transport and sysex.
        note: The note number, 0 to 127, for note and poly aftertouch messages.
        control: The controller number, 0 to 127, for ``"control_change"``.
        program: The program number, 0 to 127, for ``"program_change"``.
        position: The song position in MIDI beats (sixteenth notes) for ``"song_position"``.
        raw: The whole message's bytes, status byte included even when the sender left it
            out (running status). A sysex message starts with 0xF0 and ends with 0xF7.
        time: When the message arrived, in seconds on ``kiln.clock.time``'s timeline.
    """

    type: str
    raw: bytes
    time: float
    channel: int | None = None
    value: float | None = None
    note: int | None = None
    control: int | None = None
    program: int | None = None
    position: int | None = None


class _Parser:
    """Turns a stream of MIDI bytes into messages, across calls.

    It keeps running status (a data byte after a complete channel message starts the next
    message of the same status), accepts real-time bytes anywhere, even inside another
    message, and collects sysex across calls until its 0xF7. Bytes it cannot place are
    dropped. Only one thread feeds it, the backend's callback.
    """

    def __init__(self) -> None:
        self._status = 0  # the running status (0 for none)
        self._data: list[int] = []
        self._sysex: bytearray | None = None

    def feed(self, data: "bytes | list[int]", when: float) -> list[MidiMessage]:
        """Returns the messages completed by ``data``, which arrived at ``when``."""
        out: list[MidiMessage] = []
        for b in data:
            if b >= 0xF8:  # real-time: interleaves with anything, changes no state
                kind = _REALTIME_TYPE.get(b)
                if kind:
                    out.append(MidiMessage(kind, bytes((b,)), when))
            elif b == 0xF0:
                self._sysex = bytearray((b,))
                self._status = 0
                self._data = []
            elif b == 0xF7:
                if self._sysex is not None:
                    self._sysex.append(b)
                    out.append(MidiMessage("sysex", bytes(self._sysex), when))
                    self._sysex = None
                self._status = 0
                self._data = []
            elif b >= 0x80:  # a status byte ends a sysex that was not closed
                self._sysex = None
                self._data = []
                self._status = b
                if b in (0xF4, 0xF5, 0xF6):  # undefined, and tune request: no data, ignored
                    self._status = 0
            elif self._sysex is not None:
                self._sysex.append(b)
            elif self._status:
                self._data.append(b)
                if len(self._data) == self._need():
                    message = self._complete(when)
                    if message is not None:
                        out.append(message)
                    self._data = []
                    if self._status >= 0xF0:  # system common has no running status
                        self._status = 0
        return out

    def _need(self) -> int:
        status = self._status
        if status >= 0xF0:
            return {0xF1: 1, 0xF2: 2, 0xF3: 1}.get(status, 99)
        return _CHANNEL_DATA[status & 0xF0]

    def _complete(self, when: float) -> MidiMessage | None:
        status, d = self._status, self._data
        raw = bytes((status, *d))
        if status == 0xF2:
            position = d[0] | (d[1] << 7)
            return MidiMessage(
                "song_position", raw, when, value=position / 16383, position=position
            )
        if status >= 0xF0:
            return None  # MTC quarter frame, song select
        kind = _CHANNEL_TYPE[status & 0xF0]
        channel = (status & 0x0F) + 1
        if kind == "pitch_bend":
            bend = (d[0] | (d[1] << 7)) - 8192
            value = bend / 8192 if bend < 0 else bend / 8191
            return MidiMessage(kind, raw, when, channel=channel, value=value)
        if kind == "note_on" and d[1] == 0:
            kind = "note_off"
        if kind in ("note_on", "note_off", "poly_aftertouch"):
            return MidiMessage(kind, raw, when, channel=channel, note=d[0], value=d[1] / 127)
        if kind == "control_change":
            return MidiMessage(kind, raw, when, channel=channel, control=d[0], value=d[1] / 127)
        if kind == "program_change":
            return MidiMessage(kind, raw, when, channel=channel, program=d[0], value=d[0] / 127)
        return MidiMessage(kind, raw, when, channel=channel, value=d[0] / 127)  # aftertouch


@runtime_checkable
class _Port(Protocol):
    def close(self) -> None: ...


@runtime_checkable
class _Backend(Protocol):
    """What ``kiln.midi`` needs of a MIDI library; python-rtmidi, or a fake in tests."""

    def input_names(self) -> list[str]: ...

    def output_names(self) -> list[str]: ...

    def open_input(self, index: int, callback: Callable[[bytes | list[int]], None]) -> _Port:
        """Opens input ``index`` of ``input_names()``; calls ``callback(bytes)`` per delivery."""
        ...

    def open_output(self, index: int) -> "_OutPort":
        """Opens output ``index`` of ``output_names()``."""
        ...

    def open_virtual_output(self, name: str) -> "_OutPort":
        """Creates an output port called ``name`` that other programs see as an input."""
        ...


@runtime_checkable
class _OutPort(Protocol):
    def send(self, data: bytes) -> None: ...

    def close(self) -> None: ...


class _RtMidiPort:
    def __init__(self, midi_in) -> None:
        self._midi_in = midi_in

    def close(self) -> None:
        midi_in, self._midi_in = self._midi_in, None
        if midi_in is not None:
            midi_in.cancel_callback()
            midi_in.close_port()
            del midi_in


class _RtMidiBackend:
    def __init__(self) -> None:
        try:
            import rtmidi
        except ImportError as error:
            raise ImportError(_INSTALL_HINT) from error
        self._rtmidi: Any = rtmidi

    def input_names(self) -> list[str]:
        midi_in = self._rtmidi.MidiIn()
        try:
            return list(midi_in.get_ports())
        finally:
            del midi_in

    def output_names(self) -> list[str]:
        midi_out = self._rtmidi.MidiOut()
        try:
            return list(midi_out.get_ports())
        finally:
            del midi_out

    def open_input(self, index: int, callback: Callable[[bytes | list[int]], None]) -> _Port:
        midi_in = self._rtmidi.MidiIn()
        midi_in.ignore_types(sysex=False, timing=False, active_sense=True)
        midi_in.open_port(index)
        midi_in.set_callback(lambda event, _data: callback(event[0]))
        return _RtMidiPort(midi_in)

    def open_output(self, index: int) -> _OutPort:
        midi_out = self._rtmidi.MidiOut()
        midi_out.open_port(index)
        return _RtMidiOutPort(midi_out)

    def open_virtual_output(self, name: str) -> _OutPort:
        midi_out = self._rtmidi.MidiOut()
        midi_out.open_virtual_port(name)
        return _RtMidiOutPort(midi_out)


class _RtMidiOutPort:
    def __init__(self, midi_out) -> None:
        self._midi_out = midi_out

    def send(self, data: bytes) -> None:
        if self._midi_out is not None:
            self._midi_out.send_message(data)

    def close(self) -> None:
        midi_out, self._midi_out = self._midi_out, None
        if midi_out is not None:
            midi_out.close_port()
            del midi_out


# The backend in use; None until the first port is listed or opened. Tests put a fake here.
_backend: _Backend | None = None
# The open inputs, outputs and clocks, closed when an App ends.
_open: set = set()

# Messages waiting for the main thread, oldest first, as (input, message): one queue for every
# input, so they arrive in the order they came in. One drain at a time sits in the call_soon
# queue (``_pending``), so with no App running to drain it nothing grows: past ``MAILBOX``
# waiting messages the oldest is dropped, and counted in ``dropped``.
MAILBOX = 1024
_mailbox: deque = deque()
_pending = False
dropped = 0


def _get_backend() -> _Backend:
    global _backend
    if _backend is None:
        _backend = _RtMidiBackend()
    return _backend


def _close_all() -> None:
    """Closes every open input, output and clock; runs when an App ends."""
    global _pending
    for port in tuple(_open):
        port.close()
    _mailbox.clear()
    _pending = False  # the App's end drops the queued drain with the other calls


def _post(midi_input: "MidiInput", message: MidiMessage) -> None:
    """Queues ``message`` for the main thread (the backend's thread)."""
    global _pending, dropped
    if len(_mailbox) >= MAILBOX:
        try:
            _mailbox.popleft()
            dropped += 1
        except IndexError:  # the main thread emptied it meanwhile
            pass
    _mailbox.append((midi_input, message))
    if not _pending:
        _pending = True
        call_soon(_drain)


def _drain() -> None:
    """Delivers the waiting messages, in order (the main thread, from call_soon)."""
    global _pending
    _pending = False  # first: a message posted from here on queues another drain
    for _ in range(len(_mailbox)):
        try:
            midi_input, message = _mailbox.popleft()
        except IndexError:  # the backend's thread dropped the oldest meanwhile
            break
        midi_input._deliver(message)


def _raise(error: BaseException) -> None:
    raise error


def inputs() -> list[str]:
    """Returns the names of the MIDI inputs on this computer.

    Returns:
        The port names, such as ``["SFC-60", "IAC Driver Bus 1"]``, in the system's order.

    Raises:
        ImportError: The ``midi`` extra is not installed (``pip install "kiln-gl[midi]"``).
    """
    return list(_get_backend().input_names())


def outputs() -> list[str]:
    """Returns the names of the MIDI outputs on this computer.

    Returns:
        The port names, such as ``["IAC Driver Bus 1"]``, in the system's order.

    Raises:
        ImportError: The ``midi`` extra is not installed (``pip install "kiln-gl[midi]"``).
    """
    return list(_get_backend().output_names())


def _resolve(name: str, names: list[str], kind: str) -> int:
    """Returns the index in ``names`` of the port ``name`` means, or raises ValueError."""
    listing = ", ".join(repr(n) for n in names) if names else "none found"
    for match in (
        [i for i, n in enumerate(names) if n == name],
        [i for i, n in enumerate(names) if n.lower() == name.lower()],
        [i for i, n in enumerate(names) if name.lower() in n.lower()],
    ):
        if len(match) == 1:
            return match[0]
        if len(match) > 1:
            found = ", ".join(repr(names[i]) for i in match)
            raise ValueError(
                f"MIDI {kind} name {name!r} matches more than one port ({found}): "
                "give more of the name"
            )
    raise ValueError(f"no MIDI {kind} matches {name!r}; the {kind}s are: {listing}")


class MidiInput:
    """A MIDI input port: its messages, and its live state.

    Opening starts listening at once. Each message reaches ``App.midi_received`` on the main
    thread, in the order it arrived and before ``update``, and also updates the live state
    just before: ``cc``, ``notes`` and ``bend`` (any channel). The input closes when the App
    ends, or with ``close()``, or at the end of a ``with`` block.

    Messages need a running App (or ``kiln.testing.drain_calls()`` in a test) to be
    delivered on the main thread. Until then they wait, up to ``kiln.midi.MAILBOX``
    (1024) of them across every input; past that the oldest are dropped and counted in
    ``kiln.midi.dropped``.

    Attributes:
        name: The full name of the port that opened.
        cc: The latest value of every controller, 0 to 1, indexed by controller number:
            ``input.cc[74]``. A controller that has not moved reads 0.
        notes: The notes held now, as ``{note: velocity}`` with velocity 0 to 1.
        bend: The latest pitch bend, -1 to 1 (0 at rest).
        closed: Whether the port is closed.
    """

    def __init__(self, name: str) -> None:
        """Opens the input called ``name``.

        Args:
            name: The port's name, or part of it (case does not matter) when only one
                port has it, as ``"SFC"`` for ``"SFC-60"`` with no other SFC connected.

        Raises:
            ValueError: No port matches, or more than one does. The message lists the ports.
            ImportError: The ``midi`` extra is not installed (``pip install "kiln-gl[midi]"``).
        """
        backend = _get_backend()
        names = list(backend.input_names())
        index = _resolve(name, names, "input")
        self.name = names[index]
        self.cc: list[float] = [0.0] * 128
        self.notes: dict[int, float] = {}
        self.bend = 0.0
        self.closed = False
        self._parser = _Parser()
        # Listeners by owner, called with each message: on the backend's thread (Synth.play,
        # MidiClock) or on the main thread just before midi_received (Synth.map). Each dict
        # is replaced, never changed, so the backend's thread can read one without a lock.
        self._on_thread: dict = {}
        self._on_main: dict = {}
        _open.add(self)
        if _close_all not in _state.reset_hooks:
            _state.reset_hooks.append(_close_all)
        try:
            self._port = backend.open_input(index, self._on_bytes)
        except BaseException:
            _open.discard(self)
            raise

    def _listen(self, key: object, listener: Callable[[MidiMessage], None], thread: bool) -> None:
        """Calls ``listener(message)`` for every message, replacing ``key``'s earlier one.

        With ``thread`` it runs on the backend's thread, as each message is parsed: it must be
        quick and touch nothing but the engine's event queue (whose pushes keep the GIL) and
        its owner's own fields; an exception it raises is raised again on the main thread at
        the next frame. Without, it runs on the main thread just before ``midi_received``.
        """
        hooks = dict(self._on_thread if thread else self._on_main)
        hooks[key] = listener
        if thread:
            self._on_thread = hooks
        else:
            self._on_main = hooks

    def _on_bytes(self, data: "bytes | list[int]") -> None:
        # The backend's thread: parse, run the thread's listeners, queue; nothing else.
        if self.closed:
            return
        when = time.perf_counter() - _state.start_time
        for message in self._parser.feed(data, when):
            for listener in self._on_thread.values():
                try:
                    listener(message)
                except Exception as error:  # surfaces on the main thread, as update's would
                    call_soon(_raise, error)
            _post(self, message)

    def _deliver(self, message: MidiMessage) -> None:
        # The main thread, from the frame's call_soon queue.
        if self.closed:
            return
        kind, value, note, control = message.type, message.value, message.note, message.control
        if kind == "control_change" and control is not None and value is not None:
            self.cc[control] = value
            if control in (120, 123):  # all sound off, all notes off
                self.notes.clear()
        elif kind == "note_on" and note is not None and value is not None:
            self.notes[note] = value
        elif kind == "note_off" and note is not None:
            self.notes.pop(note, None)
        elif kind == "pitch_bend" and value is not None:
            self.bend = value
        for listener in self._on_main.values():
            listener(message)
        app = _state.app
        if app is not None:
            app.midi_received(message)

    def close(self) -> None:
        """Stops listening and releases the port; messages not yet delivered are dropped.

        Closing twice does nothing.
        """
        if self.closed:
            return
        self.closed = True
        _open.discard(self)
        self._on_thread, self._on_main = {}, {}  # lets go of the synths it played and mapped
        self._port.close()

    def __enter__(self) -> "MidiInput":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"MidiInput({self.name!r}{', closed' if self.closed else ''})"


def _channel(channel: int) -> int:
    if not (isinstance(channel, Integral) and 1 <= channel <= 16):
        raise ValueError(f"channel is 1 to 16, got {channel!r}")
    return int(channel) - 1


def _number(value: int, what: str) -> int:
    if not (isinstance(value, Integral) and 0 <= value <= 127):
        raise ValueError(f"{what} is 0 to 127, got {value!r}")
    return int(value)


def _byte(value: float) -> int:
    """0 to 1 (clamped) as 0 to 127."""
    return round(min(max(float(value), 0.0), 1.0) * 127)


class MidiOutput:
    """A MIDI output port: send notes, controllers, pitch bend and program changes.

    Open a port by name (``kiln.midi.outputs()`` lists them), or make a virtual one that
    other programs (Ableton Live, another sketch) see as a MIDI input::

        out = kiln.MidiOutput("IAC Driver Bus 1")   # or kiln.MidiOutput.virtual("Kiln")
        out.note_on(60, 0.8)
        out.control_change(74, 0.5)
        out.note_off(60)

    Values are 0 to 1 (a pitch bend is -1 to 1), as ``MidiMessage`` reads them, and channels
    are 1 to 16 (1 by default). Each call sends at once, from any thread: a worker or a
    clock can send while the main thread does. The output closes when the App ends, or with
    ``close()``, or at the end of a ``with`` block.

    Attributes:
        name: The port's name.
        closed: Whether the port is closed.
    """

    def __init__(self, name: str) -> None:
        """Opens the output called ``name``.

        Args:
            name: The port's name, or part of it (case does not matter) when only one
                port has it.

        Raises:
            ValueError: No port matches, or more than one does. The message lists the ports.
            ImportError: The ``midi`` extra is not installed (``pip install "kiln-gl[midi]"``).
        """
        backend = _get_backend()
        names = list(backend.output_names())
        index = _resolve(name, names, "output")
        self._open(names[index], lambda: backend.open_output(index))

    @classmethod
    def virtual(cls, name: str) -> "MidiOutput":
        """Makes a new output port called ``name``, which other programs list as an input.

        It exists until it closes. (macOS and Linux; Windows has no virtual ports.)

        Args:
            name: The name other programs see, such as ``"Kiln"``.

        Raises:
            ImportError: The ``midi`` extra is not installed (``pip install "kiln-gl[midi]"``).
        """
        backend = _get_backend()
        output = cls.__new__(cls)
        output._open(name, lambda: backend.open_virtual_output(name))
        return output

    def _open(self, name: str, opener: Callable[[], _OutPort]) -> None:
        self.name = name
        self.closed = False
        self._lock = threading.Lock()  # one message at a time, whole, from any thread
        self._port = opener()
        _open.add(self)
        if _close_all not in _state.reset_hooks:
            _state.reset_hooks.append(_close_all)

    def _send(self, data: bytes) -> None:
        with self._lock:
            if self.closed:
                raise RuntimeError(f"MIDI output {self.name!r} is closed")
            self._port.send(data)

    def note_on(self, note: int, velocity: float = 1.0, channel: int = 1) -> None:
        """Starts a note.

        Args:
            note: The note number, 0 to 127 (60 is middle C).
            velocity: 0 to 1 (clamped). A velocity that rounds to 0 is a note-off, by MIDI's rule.
            channel: 1 to 16.

        Raises:
            ValueError: ``note`` is not 0 to 127, or ``channel`` not 1 to 16.
        """
        self._send(bytes((0x90 | _channel(channel), _number(note, "note"), _byte(velocity))))

    def note_off(self, note: int, velocity: float = 0.0, channel: int = 1) -> None:
        """Ends a note.

        Args:
            note: The note number, 0 to 127.
            velocity: Release velocity, 0 to 1 (clamped); most instruments ignore it.
            channel: 1 to 16.

        Raises:
            ValueError: ``note`` is not 0 to 127, or ``channel`` not 1 to 16.
        """
        self._send(bytes((0x80 | _channel(channel), _number(note, "note"), _byte(velocity))))

    def control_change(self, control: int, value: float, channel: int = 1) -> None:
        """Moves a controller: a knob, a fader, the mod wheel (1), a sustain pedal (64).

        Args:
            control: The controller number, 0 to 127.
            value: 0 to 1 (clamped).
            channel: 1 to 16.

        Raises:
            ValueError: ``control`` is not 0 to 127, or ``channel`` not 1 to 16.
        """
        data = (0xB0 | _channel(channel), _number(control, "control"), _byte(value))
        self._send(bytes(data))

    def pitch_bend(self, value: float, channel: int = 1) -> None:
        """Bends the pitch: -1 (all the way down) to 1 (up), 0 at rest; clamped.

        Args:
            value: -1 to 1, sent with MIDI's 14 bits.
            channel: 1 to 16.

        Raises:
            ValueError: ``channel`` is not 1 to 16.
        """
        value = min(max(float(value), -1.0), 1.0)
        bend = 8192 + round(value * (8192 if value < 0 else 8191))
        self._send(bytes((0xE0 | _channel(channel), bend & 0x7F, bend >> 7)))

    def program_change(self, program: int, channel: int = 1) -> None:
        """Picks a sound (a patch) on the instrument listening.

        Args:
            program: The program number, 0 to 127 (an instrument showing 1 to 128 shows
                ``program + 1``).
            channel: 1 to 16.

        Raises:
            ValueError: ``program`` is not 0 to 127, or ``channel`` not 1 to 16.
        """
        self._send(bytes((0xC0 | _channel(channel), _number(program, "program"))))

    def all_notes_off(self, channel: int | None = None) -> None:
        """Ends every note: sends all notes off (controller 123) on a channel, or on all 16.

        Args:
            channel: 1 to 16; None (the default) sends it on every channel.

        Raises:
            ValueError: ``channel`` is not 1 to 16 or None.
        """
        channels = range(16) if channel is None else (_channel(channel),)
        for c in channels:
            self._send(bytes((0xB0 | c, 123, 0)))

    def close(self) -> None:
        """Releases the port (a virtual one disappears). Closing twice does nothing."""
        with self._lock:
            if self.closed:
                return
            self.closed = True
        _open.discard(self)
        self._port.close()

    def __enter__(self) -> "MidiOutput":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"MidiOutput({self.name!r}{', closed' if self.closed else ''})"
