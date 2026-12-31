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
callback thread parses the bytes and queues each message for the main thread. Off the main
thread it also pushes the notes of a ``Synth`` it plays (``Synth.play``: the engine's event
queue, whose pushes keep the GIL) and writes that synth's pitch bend, and it keeps a following
``MidiClock``'s count; nothing else in Kiln is touched there. A leading ``MidiClock`` sends
from a thread of its own. Inputs, outputs and clocks close when the sketch ends.
"""

import os
import sys
import threading
import time
import warnings
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Protocol, runtime_checkable

from kiln import _state
from kiln.utils import call_soon

__all__ = ["MidiClock", "MidiInput", "MidiMessage", "MidiOutput", "inputs", "outputs"]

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

    See also: ``MidiInput``, ``MidiOutput``, ``Synth``.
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


# The longest sysex message kept, its 0xF0 and 0xF7 included: large enough for real dumps. A
# longer one is dropped whole, counted in ``kiln.midi.sysex_dropped``, and parsing resumes at
# the next status byte.
SYSEX_MAX = 1 << 20
sysex_dropped = 0
_dropped_lock = threading.Lock()


class _Parser:
    """Turns a stream of MIDI bytes into messages, across calls.

    It keeps running status (a data byte after a complete channel message starts the next
    message of the same status), accepts real-time bytes anywhere, even inside another
    message, and collects sysex across calls until its 0xF7. Bytes it cannot place are
    dropped, and so is a sysex message past ``SYSEX_MAX`` bytes. Only one thread feeds it, the
    backend's callback.
    """

    def __init__(self) -> None:
        self._status = 0  # the running status (0 for none)
        self._data: list[int] = []
        self._sysex: bytearray | None = None

    def feed(self, data: "bytes | list[int]", when: float) -> list[MidiMessage]:
        """Returns the messages completed by ``data``, which arrived at ``when``."""
        global sysex_dropped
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
                if len(self._sysex) >= SYSEX_MAX - 1:  # no room left for its 0xF7
                    with _dropped_lock:
                        sysex_dropped += 1
                    self._sysex = None  # the rest of its data is dropped up to the next status
                else:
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


# The backend in use; None until the first port is listed or opened. Tests put a fake here
# (``kiln._midi_fake.install``), or ``KILN_MIDI_BACKEND=fake`` picks one with a few ports.
_backend: _Backend | None = None
# The open inputs, outputs and clocks, closed when a sketch ends.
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
        if os.environ.get("KILN_MIDI_BACKEND") == "fake":
            from kiln._midi_fake import FakeBackend

            _backend = FakeBackend()
        else:
            _backend = _RtMidiBackend()
    return _backend


def _close_all() -> None:
    """Closes every open input, output and clock; runs when a sketch ends.

    One whose close raises doesn't keep the others open: they are all closed, then one
    warning names those that failed.
    """
    global _pending
    failed = []
    try:
        for port in tuple(_open):
            try:
                port.close()
            except Exception as error:  # the next ports still close; warned below
                failed.append(f"{port!r} ({error!r})")
        if failed:
            warnings.warn(
                f"could not close MIDI port(s) at the end of the run: {', '.join(failed)}",
                RuntimeWarning,
                stacklevel=2,
            )
    finally:
        if _watch in _state.frame_hooks:
            _state.frame_hooks.remove(_watch)
        _mailbox.clear()
        _pending = False  # the sketch's end drops the queued drain with the other calls


# Before the instruments release their notes (instrument._release_all, order 0): a note an
# input played in between would otherwise never be released.
_close_all._reset_order = -1  # type: ignore[attr-defined]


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
    try:
        for _ in range(len(_mailbox)):
            try:
                midi_input, message = _mailbox.popleft()
            except IndexError:  # the backend's thread dropped the oldest meanwhile
                break
            midi_input._deliver(message)
    finally:  # a midi_received that raised leaves the rest for the next frame
        if _mailbox and not _pending:
            _pending = True
            call_soon(_drain)


# Seconds between two looks at which ports are there, while one is open by name. A look takes
# about 0.15 ms for the inputs and as much for the outputs.
LOOK_EVERY = 0.25
_looked = 0.0


def _watch() -> None:
    """Opens again the ports that went away and came back: a frame hook, on the main thread.

    An unplugged device's port stays open in the backend but never works again, even once
    the device is back under the same name.
    """
    global _looked
    now = time.perf_counter()
    if now - _looked < LOOK_EVERY:
        return
    _looked = now
    backend = _get_backend()
    for kind, names_now in ((MidiInput, backend.input_names), (MidiOutput, backend.output_names)):
        ports = [p for p in tuple(_open) if isinstance(p, kind) and p._opener is not None]
        if not ports:
            continue
        try:
            names = list(names_now())
        except Exception:  # the system is busy with the change: the next look asks again
            continue
        for port in ports:
            here = port.name in names
            if not here and not port._away:
                port._away = True
                port._went_away()
                _tell(f"{port!r} went away; Kiln opens it again when it comes back")
            elif here and port._away:
                try:
                    port._open_again(names.index(port.name))
                except Exception:  # listed but not ready yet: the next look tries again
                    continue
                port._away = False
                _tell(f"{port!r} is back")


def _tell(line: str) -> None:
    print(f"kiln: {line}", file=sys.stderr, flush=True)


def _watched(port: "MidiInput | MidiOutput") -> None:
    """Takes ``port`` in among the open ones, looked after while a sketch runs."""
    _open.add(port)
    if _close_all not in _state.reset_hooks:
        _state.reset_hooks.append(_close_all)
    if _watch not in _state.frame_hooks:
        _state.frame_hooks.append(_watch)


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
    just before: ``cc``, ``notes`` and ``bend`` (any channel). The input closes when the sketch
    ends, or with ``close()``, or at the end of a ``with`` block.

    Messages need a running sketch (or ``kiln.testing.drain_calls()`` in a test) to be
    delivered on the main thread. Until then they wait, up to ``kiln.midi.MAILBOX``
    (1024) of them across every input; past that the oldest are dropped and counted in
    ``kiln.midi.dropped``.

    A device unplugged while a sketch runs is heard again once it is back, with a line in
    the terminal for each. When it goes, the notes it held get a ``"note_off"`` and a held
    sustain pedal (controller 64) a 0, so nothing sounds on.

    Attributes:
        name: The full name of the port that opened.
        cc: The latest value of every controller, 0 to 1, indexed by controller number:
            ``input.cc[74]``. A controller that has not moved reads 0.
        notes: The pitches held now, as ``{note: velocity}`` with velocity 0 to 1, over every
            channel: a pitch is held while any channel holds it, and its velocity is the
            loudest of those channels' (the input tracks each channel's notes apart, so a
            note-off or all notes off on one channel leaves another channel's note held).
        bend: The latest pitch bend, -1 to 1 (0 at rest).
        closed: Whether the port is closed.

    A latching controller such as the SoundForce SFC-60 keeps each switch's state itself
    and sends its new position as a CC value on every press, spread over 0 to 127 (so
    0 to 1 in ``cc``):

    | Switch | Values sent |
    |---|---|
    | Two-way | 0, 127 |
    | Three-way | 0, 63, 127 |
    | LFO SHAPE (five-way) | 0, 31, 63, 94, 127 |

    The top LED is 127 and the bottom one 0, except on LFO SHAPE, where SINE is 0. A
    toggle is on above the middle, and a momentary button acts once, on the first value
    above 0 after a 0. ``SynthPanel.map`` reads the SFC-60's buttons this way.

    See also: ``MidiMessage``, ``Synth``, ``midi.inputs``.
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
        self._held: dict[tuple[int, int], float] = {}  # (channel, note) -> velocity
        self.bend = 0.0
        self.closed = False
        self._parser = _Parser()
        # Listeners by owner, called with each message: on the backend's thread (Synth.play,
        # MidiClock) or on the main thread just before midi_received (Synth.map). Each dict
        # is replaced, never changed, so the backend's thread can read one without a lock.
        self._on_thread: dict = {}
        self._on_main: dict = {}
        self._on_close: dict = {}  # by owner: called on the main thread once the port closed
        self._away = False  # unplugged; see _watch
        self._opener = backend.open_input
        self._pedals: set[int] = set()  # the channels whose sustain pedal is down
        _watched(self)
        try:
            self._port = backend.open_input(index, self._on_bytes)
        except BaseException:
            _open.discard(self)
            raise

    def _went_away(self) -> None:
        # The port is dead, so its thread is silent and the parser is free to use here.
        self._port.close()
        self._parser = _Parser()
        for channel, note in tuple(self._held):
            self._on_bytes(bytes((0x80 | (channel - 1), note, 0)))
        for channel in tuple(self._pedals):
            self._on_bytes(bytes((0xB0 | (channel - 1), 64, 0)))

    def _open_again(self, index: int) -> None:
        self._parser = _Parser()
        self._port = self._opener(index, self._on_bytes)

    def _listen(
        self,
        key: object,
        listener: Callable[[MidiMessage], None],
        thread: bool,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        """Calls ``listener(message)`` for every message, replacing ``key``'s earlier one.

        ``on_close()``, if given, runs on the main thread when the input closes (after the
        port, so no listener runs any more): an owner lets go there (releases its notes).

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
        if on_close is not None:
            self._on_close = {**self._on_close, key: on_close}

    def _unlisten(self, key: object) -> None:
        """Stops ``key``'s listeners, on either thread, and drops its ``on_close``."""
        self._on_thread = {k: f for k, f in self._on_thread.items() if k != key}
        self._on_main = {k: f for k, f in self._on_main.items() if k != key}
        self._on_close = {k: f for k, f in self._on_close.items() if k != key}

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
        channel = message.channel or 0
        if kind == "control_change" and control is not None and value is not None:
            self.cc[control] = value
            if control == 64:
                (self._pedals.add if value > 0 else self._pedals.discard)(channel)
            if control in (120, 123):  # all sound off, all notes off: that channel's
                self._held = {k: v for k, v in self._held.items() if k[0] != channel}
                self._publish_notes()
        elif kind == "note_on" and note is not None and value is not None:
            self._held[channel, note] = value
            self._publish_notes()
        elif kind == "note_off" and note is not None:
            self._held.pop((channel, note), None)
            self._publish_notes()
        elif kind == "pitch_bend" and value is not None:
            self.bend = value
        for listener in self._on_main.values():
            listener(message)
        app = _state.app
        if app is not None:
            app.midi_received(message)

    def _publish_notes(self) -> None:
        # ``notes`` is changed in place: the pitch-only view of ``_held``, loudest wins.
        view: dict[int, float] = {}
        for (_, note), velocity in self._held.items():
            if velocity > view.get(note, -1.0):
                view[note] = velocity
        self.notes.clear()
        self.notes.update(view)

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
        on_close, self._on_close = self._on_close, {}
        for detach in on_close.values():
            detach()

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
    clock can send while the main thread does. The output closes when the sketch ends, or with
    ``close()``, or at the end of a ``with`` block. A device unplugged while a sketch runs
    misses what is sent meanwhile, and gets the messages again once it is back.

    Attributes:
        name: The port's name.
        closed: Whether the port is closed.

    See also: ``MidiClock``, ``MidiMessage``, ``midi.outputs``.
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
        self._opener = backend.open_output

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
        self._away = False  # unplugged; see _watch
        self._opener: Callable[[int], _OutPort] | None = None  # None: virtual, never unplugged
        self._lock = threading.Lock()  # one message at a time, whole, from any thread
        self._port = opener()
        _watched(self)

    def _went_away(self) -> None:
        pass  # what is sent meanwhile goes nowhere

    def _open_again(self, index: int) -> None:
        assert self._opener is not None
        port = self._opener(index)
        with self._lock:
            old, self._port = self._port, port
        old.close()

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


TICKS_PER_BEAT = 24  # MIDI clock: 24 pulses per quarter note
_WINDOW = 48  # ticks a following clock fits its tempo to: two beats
_SPIN_S = 0.002  # a leading clock yields in a loop, not sleeping, for the last 2 ms to a pulse
# (or the last fifth of a pulse, at a fast tempo)


class MidiClock:
    """MIDI clock, 24 pulses a beat: lead other gear from Kiln, or follow theirs.

    Given an output, Kiln leads: a timer thread of its own (not the frame loop) sends a
    clock pulse every 1/24 of a beat at ``bpm``, steady whatever the frame rate, and
    ``start()``, ``stop()``, ``resume()`` and ``seek()`` send the transport::

        out = kiln.MidiOutput("IAC Driver Bus 1")
        clock = kiln.MidiClock(out, bpm=122)    # Ableton, set to follow, locks to it
        clock.start()

    Given an input, Kiln follows: the tempo is fitted to the last two beats of pulses
    (a little jitter averages out), and the transport follows the input's start, stop,
    continue and song position messages::

        clock = kiln.MidiClock(kiln.MidiInput("IAC"))
        ...
        kiln.circle(200, 200, 100 * (1 - clock.phase))   # a pulse on every beat

    The pulses run from creation (as a hardware clock's do, so a follower knows the tempo
    before it starts); ``beat`` counts only while playing. A leading clock's pulses are
    as steady as its thread gets the interpreter: long Python work on the main thread
    holds it up to the interpreter's switch interval (``sys.getswitchinterval()``, 5 ms).
    The clock stops when the sketch ends, or with ``close()``.

    Attributes:
        bpm: The tempo, beats per minute. A leading clock's is set, 20 to 999 (a change
            takes effect at the next pulse); a following clock's is measured, 0 until
            it has seen three pulses.
        leading: True for a clock Kiln leads (made from an output), False for one it follows.
        closed: Whether the clock has stopped for good.

    See also: ``MidiOutput``, ``Sequencer``, ``Master.time``.
    """

    def __init__(self, port: "MidiOutput | MidiInput", bpm: float = 120.0) -> None:
        """Leads ``port`` (a ``MidiOutput``) at ``bpm``, or follows it (a ``MidiInput``).

        Args:
            port: A ``MidiOutput`` to lead, or a ``MidiInput`` to follow.
            bpm: A leading clock's tempo, 20 to 999 (a following clock measures its own).

        Raises:
            TypeError: ``port`` is neither.
            ValueError: ``bpm`` is out of range.
        """
        self.closed = False
        # (ticks since start, the time of that tick, seconds per tick, playing, how far into
        # the next pulse the beat held when it stopped): replaced whole by the thread that
        # keeps the clock, read whole by the main thread.
        self._snap: tuple[int, float, float, bool, float] = (-1, 0.0, 0.0, False, 0.0)
        self._port = port
        if isinstance(port, MidiOutput):
            self.leading = True
            self._bpm = 0.0
            self.bpm = bpm
            self._commands: deque = deque()  # transport bytes the thread sends before a pulse
            self._closing = threading.Event()
            self._thread = threading.Thread(target=self._lead, name="kiln-midi-clock", daemon=True)
            self._thread.start()
        elif isinstance(port, MidiInput):
            self.leading = False
            self._bpm = 0.0
            self._times: deque = deque(maxlen=_WINDOW)
            port._listen(self, self._follow, thread=True)
        else:
            raise TypeError(f"MidiClock leads a MidiOutput or follows a MidiInput, got {port!r}")
        _open.add(self)
        if _close_all not in _state.reset_hooks:
            _state.reset_hooks.append(_close_all)

    @property
    def bpm(self) -> float:
        """The tempo, beats per minute (set for a leading clock, measured when following)."""
        return self._bpm

    @bpm.setter
    def bpm(self, value: float) -> None:
        if not self.leading:
            raise AttributeError("a following MidiClock's bpm is measured from its input")
        value = float(value)
        if not 20.0 <= value <= 999.0:
            raise ValueError(f"bpm must be from 20 to 999, got {value}")
        self._bpm = value

    @property
    def playing(self) -> bool:
        """True between a start (or a continue) and a stop."""
        return self._snap[3]

    @property
    def beat(self) -> float:
        """Beats since the start, 0.0 on its first pulse; it holds still while stopped.

        Between pulses it moves on smoothly, at the tempo; it never runs more than a pulse
        ahead of the last one.
        """
        ticks, at, period, playing, fraction = self._snap
        if ticks < 0:
            return 0.0
        if playing:
            fraction = _fraction(time.perf_counter() - _state.start_time, at, period)
        return (ticks + fraction) / TICKS_PER_BEAT

    @property
    def phase(self) -> float:
        """How far through the current beat the music is, 0 (on the beat) to below 1."""
        return self.beat % 1.0

    def start(self) -> None:
        """Sends start: the music plays from its beginning, beat 0 on the next pulse.

        Raises:
            RuntimeError: A following clock (its transport comes from its input).
        """
        self._command(b"\xfa")

    def stop(self) -> None:
        """Sends stop at the next pulse; ``beat`` holds where the music stopped.

        Raises:
            RuntimeError: A following clock (its transport comes from its input).
        """
        self._command(b"\xfc")

    def resume(self) -> None:
        """Sends continue: the music plays on from where it stopped (or from ``seek``).

        Raises:
            RuntimeError: A following clock (its transport comes from its input).
        """
        self._command(b"\xfb")

    def seek(self, beat: float) -> None:
        """Sends a song position: ``resume()`` then plays from ``beat``.

        MIDI positions are sixteenth notes, so ``beat`` is rounded to a quarter of a beat.
        Send it while stopped: most gear ignores a position while playing.

        Args:
            beat: The beat to play on from, 0 or more (at most 4095.75).

        Raises:
            RuntimeError: A following clock (its transport comes from its input).
            ValueError: ``beat`` is out of range.
        """
        beat = float(beat)
        if not 0.0 <= beat <= 4095.75:
            raise ValueError(f"beat must be from 0 to 4095.75, got {beat}")
        sixteenths = round(beat * 4)
        self._command(bytes((0xF2, sixteenths & 0x7F, sixteenths >> 7)))

    def _command(self, data: bytes) -> None:
        if not self.leading:
            raise RuntimeError("a following MidiClock's transport comes from its input")
        if self.closed:
            raise RuntimeError("the MidiClock is closed")
        self._commands.append(data)

    def _transport(self, kind: str, now: float, data: bytes) -> None:
        """Moves the clock's state for a transport message at ``now`` (either thread's own)."""
        ticks, at, period, playing, fraction = self._snap
        if kind == "start":
            self._snap = (-1, at, period, True, 0.0)
        elif kind == "stop":
            if playing:  # the beat holds where it was, not at the last pulse
                fraction = _fraction(now, at, period)
            self._snap = (ticks, at, period, False, fraction)
        elif kind == "continue":  # on from where it held
            self._snap = (ticks, now - fraction * period, period, True, fraction)
        else:  # a song position, in sixteenths: the next pulse lands on it
            position = data[1] | (data[2] << 7)
            self._snap = (position * TICKS_PER_BEAT // 4 - 1, at, period, playing, 1.0)

    def _lead(self) -> None:
        # The clock's own thread: a pulse at anchor + n * period, never drifting.
        out = self._port
        assert isinstance(out, MidiOutput)
        try:
            self._pulse(out)
        except Exception as error:
            self.closed = True
            _open.discard(self)
            if not out.closed:  # an output closed under it (the sketch ended) is a quiet end
                call_soon(_raise, error)

    def _pulse(self, out: "MidiOutput") -> None:
        clock = time.perf_counter
        period = 60.0 / (self._bpm * TICKS_PER_BEAT)
        anchor = clock()
        n = 0
        kinds = {0xFA: "start", 0xFC: "stop", 0xFB: "continue", 0xF2: "song_position"}
        while True:
            due = anchor + n * period
            # macOS lets a sleep overshoot by about a fifth of its length, so sleep half
            # the time left, again and again, then yield in a loop for the last 2 ms.
            spin = min(_SPIN_S, 0.2 * period)
            while (left := due - clock()) > spin:
                if self._closing.is_set():
                    return
                time.sleep(left * 0.5)
            while due - clock() > 0.0:
                time.sleep(0.0)  # lets other threads (and the GIL) go meanwhile
            if self._closing.is_set():
                return
            while self._commands:
                data = self._commands.popleft()
                out._send(data)
                self._transport(kinds[data[0]], clock() - _state.start_time, data)
            out._send(b"\xf8")
            sent = clock()
            ticks, _, _, playing, fraction = self._snap
            self._snap = (
                ticks + 1 if playing else ticks,
                sent - _state.start_time,
                period,
                playing,
                fraction,
            )
            n += 1
            wanted = 60.0 / (self._bpm * TICKS_PER_BEAT)
            if wanted != period or sent - due > 1.0:  # a new tempo, or a stall: re-anchor
                anchor, n, period = (due if wanted != period else sent), 1, wanted

    def _follow(self, message: MidiMessage) -> None:
        # The input's thread: pulses fit the tempo; transport moves the count.
        kind = message.type
        if kind == "clock":
            ticks, at, period, playing, fraction = self._snap
            times = self._times
            if times and message.time - times[-1] > max(4.0 * period, 1.0):
                times.clear()  # the pulses stopped a while: a new run
            times.append(message.time)
            n = len(times)
            if n >= 3:  # least squares: the slope of time against pulse number
                mean_t = sum(times) / n
                mean_i = (n - 1) / 2
                num = sum((i - mean_i) * (t - mean_t) for i, t in enumerate(times))
                period = num / (n * (n * n - 1) / 12)
                self._bpm = 60.0 / (period * TICKS_PER_BEAT) if period > 0.0 else 0.0
            if playing:
                self._snap = (ticks + 1, message.time, period, playing, fraction)
            else:
                self._snap = (ticks, at, period, playing, fraction)
        elif kind in ("start", "stop", "continue", "song_position"):
            self._transport(kind, message.time, message.raw)

    def close(self) -> None:
        """Stops the clock for good: a leading clock's thread ends (no stop is sent).

        Closing twice does nothing.
        """
        if self.closed:
            return
        self.closed = True
        _open.discard(self)
        if self.leading:
            self._closing.set()
            if threading.current_thread() is not self._thread:
                self._thread.join(timeout=1.0)
        else:
            port = self._port
            assert isinstance(port, MidiInput)
            port._on_thread = {k: f for k, f in port._on_thread.items() if k is not self}

    def __repr__(self) -> str:
        role = "leading" if self.leading else "following"
        return f"MidiClock({role} {self._port.name!r}, bpm={self._bpm:.1f})"


def _fraction(now: float, at: float, period: float) -> float:
    """How far from the pulse at ``at`` toward the next one ``now`` is, 0 to 1."""
    return min(max((now - at) / period, 0.0), 1.0) if period > 0.0 else 0.0
