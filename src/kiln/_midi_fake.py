"""A MIDI backend with no hardware, for the tests, the docs and the examples.

It stands in for python-rtmidi: ports by name, and ``inject`` feeds bytes into an input as
RtMidi's callback thread would. ``KILN_MIDI_BACKEND=fake`` makes ``kiln.midi`` use one with
a few ports; ``install`` does the same from Python and returns the backend, so a script can
play the controller (``fake.inject([0x90, 60, 100])``) and read what was sent
(``fake.out_ports[0].sent``).
"""

from collections.abc import Callable

DEFAULT_INPUTS = ("Fake Keys", "Fake Pads")
DEFAULT_OUTPUTS = ("Fake Out",)


class FakePort:
    def __init__(self, backend, index: int, callback: Callable | None) -> None:
        self.backend, self.index, self.callback = backend, index, callback
        self.closed = False

    def close(self) -> None:
        self.closed = True
        self.callback = None


class FakeOutPort:
    def __init__(self, name: str) -> None:
        self.name, self.sent, self.closed = name, [], False

    def send(self, data) -> None:
        assert not self.closed
        self.sent.append(bytes(data))

    def close(self) -> None:
        self.closed = True


class FakeBackend:
    """python-rtmidi's role: ports by name, and a callback fed from another thread."""

    def __init__(self, inputs=DEFAULT_INPUTS, outputs=DEFAULT_OUTPUTS) -> None:
        self._inputs, self._outputs = list(inputs), list(outputs)
        self.ports: list[FakePort] = []
        self.out_ports: list[FakeOutPort] = []

    def input_names(self) -> list[str]:
        return list(self._inputs)

    def output_names(self) -> list[str]:
        return list(self._outputs)

    def open_input(self, index: int, callback) -> FakePort:
        port = FakePort(self, index, callback)
        self.ports.append(port)
        return port

    def open_output(self, index: int) -> FakeOutPort:
        port = FakeOutPort(self._outputs[index])
        self.out_ports.append(port)
        return port

    def open_virtual_output(self, name: str) -> FakeOutPort:
        port = FakeOutPort(name)
        self.out_ports.append(port)
        return port

    def inject(self, data, index: int = 0) -> None:
        """Delivers ``data`` as the backend's thread would; dropped once the port closed."""
        callback = self.ports[index].callback
        if callback is not None:
            callback(data)


def install(inputs=DEFAULT_INPUTS, outputs=DEFAULT_OUTPUTS) -> FakeBackend:
    """Makes a fake backend the one ``kiln.midi`` uses, and returns it."""
    from kiln import midi

    backend = FakeBackend(inputs, outputs)
    midi._backend = backend
    return backend
