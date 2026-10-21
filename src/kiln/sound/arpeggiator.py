"""An arpeggiator: plays the held keys one at a time, up, down or up and down, on a tempo.

It schedules its notes from the main thread on the stream clock, as ``Sequencer`` does:
up to ``LOOKAHEAD_S`` ahead, once per frame live and once per buffer offline, so the
timing doesn't follow the frames.

    arp = Arpeggiator(synth, bpm=120, mode="up", octaves=2)
    arp.on = True
    arp.note_on(60)      # a key held: it plays C4, C5, C4, C5...
    arp.note_off(60)
"""

import threading

from kiln import _state
from kiln.sound import _shared, sequencer
from kiln.sound._shared import H_BUFFER, H_SR

MODES = ("up", "up_down", "down")
STEPS_PER_BEAT = 4  # a note every sixteenth


class Arpeggiator:
    """Plays an instrument's held keys in turn, over 1 to 3 octaves, at ``bpm``.

    Args:
        instrument: What it plays (a ``kiln.Synth``).
        bpm: Tempo, beats per minute, above 0; it plays four notes a beat.
        mode: "up", "up_down" or "down".
        octaves: How many octaves the held keys repeat over, 1 to 3.
        hold: Keep playing the keys after they are released, until a new key is pressed
            with none held.
        gate: Each note's length, a fraction of its step, above 0 to 1.
    """

    def __init__(
        self,
        instrument,
        bpm: float = 120.0,
        mode: str = "up",
        octaves: int = 1,
        hold: bool = False,
        gate: float = 0.5,
    ) -> None:
        self.instrument = instrument
        self.bpm = bpm
        self.mode = mode
        self.octaves = octaves
        self.gate = gate
        self._lock = threading.Lock()  # keys arrive on a MIDI input's thread too
        self._down: dict[int, float] = {}  # the keys pressed now: {note: velocity}
        self._notes: dict[int, float] = {}  # the keys it plays
        self._hold = bool(hold)
        self._on = False
        self._grid = 0.0  # the sample the next step starts on
        self._index = 0

    @property
    def bpm(self) -> float:
        """Tempo, beats per minute; four notes a beat."""
        return self._bpm

    @bpm.setter
    def bpm(self, value: float) -> None:
        value = float(value)
        if not value > 0.0:
            raise ValueError(f"bpm must be above 0, got {value}")
        self._bpm = value

    @property
    def gate(self) -> float:
        """Each note's length, a fraction of its step, above 0 to 1."""
        return self._gate

    @gate.setter
    def gate(self, value: float) -> None:
        self._gate = sequencer._check_gate(value)

    @property
    def mode(self) -> str:
        """The order: "up", "up_down" or "down"."""
        return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        if value not in MODES:
            raise ValueError(f"mode is one of {MODES}, got {value!r}")
        self._mode = value

    @property
    def octaves(self) -> int:
        """How many octaves the held keys repeat over, 1 to 3."""
        return self._octaves

    @octaves.setter
    def octaves(self, value: int) -> None:
        if value not in (1, 2, 3):
            raise ValueError(f"octaves is 1, 2 or 3, got {value!r}")
        self._octaves = int(value)

    @property
    def hold(self) -> bool:
        """Keep playing released keys. Turning it off drops the keys no longer pressed."""
        return self._hold

    @hold.setter
    def hold(self, value: bool) -> None:
        with self._lock:
            self._hold = bool(value)
            if not self._hold:
                self._notes = dict(self._down)

    @property
    def on(self) -> bool:
        """Playing. Turning it on starts on the next step; off stops and forgets the keys."""
        return self._on

    @on.setter
    def on(self, value: bool) -> None:
        value = bool(value)
        if value == self._on:
            return
        self._on = value
        if value:
            now = self._now()
            ahead = sequencer.LOOKAHEAD_S * _shared.block[H_SR] if sequencer._live() else 0.0
            self._grid = float(round(now + ahead))
            self._index = 0
            sequencer._running.add(self)  # pyright: ignore[reportArgumentType]  (ticked as one)
            if sequencer._tick_all not in _state.frame_hooks:
                _state.frame_hooks.append(sequencer._tick_all)
            if sequencer._stop_all not in _state.reset_hooks:
                _state.reset_hooks.append(sequencer._stop_all)
            self._tick(now)
        else:
            sequencer._running.discard(self)  # pyright: ignore[reportArgumentType]
            with self._lock:  # off: it forgets the keys, so it never plays one nobody holds
                self._down = {}
                self._notes = {}

    def stop(self) -> None:
        """Turns it off (``on = False``): a run has ended."""
        self.on = False

    def note_on(self, note: int, velocity: float = 1.0) -> None:
        """A key pressed: MIDI note ``note``. With ``hold``, the first one after none were
        held starts a new set of keys."""
        with self._lock:
            if self._hold and not self._down:
                self._notes = {}
            self._down[int(note)] = float(velocity)
            self._notes[int(note)] = float(velocity)

    def note_off(self, note: int) -> None:
        """A key released: without ``hold``, it stops playing it."""
        with self._lock:
            self._down.pop(int(note), None)
            if not self._hold:
                self._notes.pop(int(note), None)

    def order(self) -> list[tuple[int, float]]:
        """The (note, velocity) pairs one pass plays, in order."""
        with self._lock:
            keys = sorted(self._notes.items())
        up = [(n + 12 * o, v) for o in range(self._octaves) for n, v in keys]
        if self._mode == "down":
            return up[::-1]
        if self._mode == "up_down" and len(up) > 2:
            return up + up[-2:0:-1]
        return up

    def _now(self) -> float:
        from kiln.sound._events import sample_time

        return sample_time(_shared.block)

    def _tick(self, now: float) -> None:
        """Schedules every step that starts before ``now + LOOKAHEAD_S``."""
        if not self._on:
            return
        sr = _shared.block[H_SR]
        horizon = now + sequencer.LOOKAHEAD_S * sr
        margin = _shared.block[H_BUFFER] if sequencer._live() else 0.0
        length = sr * 60.0 / (self._bpm * STEPS_PER_BEAT)
        while self._grid < horizon:
            on = round(self._grid)
            self._grid += length
            notes = self.order()
            if not notes:
                self._index = 0
                continue
            note, velocity = notes[self._index % len(notes)]
            self._index += 1
            if on < now + margin:  # its time has passed (the main thread stalled): skip it
                continue
            freq = sequencer.note_to_freq(note)
            started = self.instrument._note_on_at(on, freq, velocity)
            off = max(round(on + self.gate * length), on + 1)
            self.instrument._note_off_at(off, freq, started)
