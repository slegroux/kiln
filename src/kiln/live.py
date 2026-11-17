"""A running Ableton Live Set as a sketch reads it: ``kiln.live.Set`` and ``kiln.live.Track``.

A small device on each Live track sends three kinds of OSC message, and a ``Set`` listens
and keeps what a sketch wants to know about every track: its name and colour, how loud it
is, where in the spectrum, and when it hits::

    class Sketch(kiln.App):
        def setup(self):
            self.live = kiln.live.Set(7400)

        def update(self):
            self.live.update(kiln.dt)
            for track in self.live.tracks:
                if track.present:
                    print(track.name, track.level, track.onset)

The device sends at about 60 Hz (the values are 0 to 1, colours too)::

    /kiln/track  <track:int> <name:str> <r:float> <g:float> <b:float>   on load, change, each 1 s
    /kiln/meter  <track:int> <level:float> <b0 .. b7:float>             60 Hz; 8 bands, low to high
    /kiln/beat   <beat:float> <tempo:float> <playing:int>               from one device

An address that is none of these, and a message whose arguments do not fit (the wrong count
or types, a track below 0 or above ``live.MAX_TRACK``, a NaN or infinite value, a ``playing``
that is not 0 or 1, a tempo outside 0 to 1000) is ignored and counted in ``Set.ignored``;
nothing raises. A value in a meter or a colour outside 0 to 1 is clamped. A float argument
may arrive as an int, since some senders write 1 for 1.0.

**The packets are the clock.** Everything computed from the meters (smoothing, onsets, the
fall of a pulse) advances by packets, each standing for ``1 / live.PACKET_RATE`` of a second,
whichever frame it lands in: a frame may see none, one or several. A run of packets gives
the same tracks, to the last bit, however its packets are spread over frames, and a
recorded stream replays exactly. The device must therefore send at ``PACKET_RATE`` (60 Hz),
or the time constants below stretch with it. The frame's ``dt`` is used for one thing only:
a track that has sent no meter for ``live.STALL`` seconds of ``dt`` fades out, and one that
has sent none for ``live.PRESENT_TIMEOUT`` seconds is no longer ``present``. Nothing in this
module reads a clock.

The constants, in seconds unless said otherwise (not options; a recorded stream is replayed
with the same ones it was played with):

- ``PACKET_RATE`` 60: meters per second, per track.
- ``LEVEL_ATTACK`` 0.02 and ``LEVEL_RELEASE`` 0.15: the time constants of ``level`` and
  ``bands`` when they rise and when they fall. A step reaches 90 % in 2.3 times the constant:
  46 ms up and 345 ms down.
- ``ONSET_DECAY`` 0.12: the time constant of ``onset``'s fall, so a hit has fallen to 10 %
  after 276 ms.
- ``ONSET_REFRACTORY`` 0.085: the quiet after a hit (5 packets), in which none is detected.
- ``FLUX_MIN`` 0.25, ``FLUX_K`` 4, ``FLUX_RING`` 0.15 and ``FLUX_FULL`` 1: see the onsets,
  below.
- ``STALL`` 0.25 and ``PRESENT_TIMEOUT`` 2, in seconds of ``dt``.
- ``MAX_TRACK`` 255: the highest track index.

**Onsets.** Kiln finds them from the 8 bands; the device sends no flag. For each packet the
flux is the sum, over the bands, of how far a band is above the larger of its two previous
values (so a steady tone, noise and a tremolo give none, and a hit gives its whole rise).
The flux of this packet and the last, taken together, is a hit when it passes an adaptive
threshold, the larger of ``FLUX_MIN`` and ``FLUX_K`` times the median of that flux over the
last second (the median, so that hits, which are rare, do not raise it, while a noisy floor
or a wash of sound does), and when no hit was found in the last ``ONSET_REFRACTORY``.
``onset`` then jumps to the flux (at most 1: ``FLUX_FULL`` is a full hit) unless it is
higher already, follows the flux up while it keeps rising through the quiet, and falls from
there. After a hit the threshold also starts at that hit's flux and falls to its normal
value with a time constant of ``FLUX_RING``, so the swell of a ringing tail is not a second
hit. The limits: soft attacks spread over several packets are found at their first packet
and read weak, a tail that swells back faster than about 8 times a second by a third of
its level is counted again, and dense material (a wash of cymbals) raises the median until
only strong hits pass.
"""

import math
from bisect import bisect_left, insort
from collections import deque

import numpy as np

from kiln.osc import OscMessage, OscReceiver

__all__ = ["Set", "Track"]

PACKET_RATE = 60.0
LEVEL_ATTACK = 0.02
LEVEL_RELEASE = 0.15
ONSET_DECAY = 0.12
ONSET_REFRACTORY = 0.085
FLUX_MIN = 0.25
FLUX_K = 4.0
FLUX_RING = 0.15
FLUX_FULL = 1.0
STALL = 0.25
PRESENT_TIMEOUT = 2.0
MAX_TRACK = 255

_BANDS = 8
_FLUX_WINDOW = 60  # packets (a second) the threshold looks back over
_CENTROID_FLOOR = 0.01  # bands summing to less than this are silence
_NAME_LENGTH = 64
_MAX_TEMPO = 1000.0
_NEUTRAL = (0.6, 0.6, 0.6)

# Per packet: the share of the way a smoothed value goes to a new one, and the factors the
# onset and the statistics keep.
_ATTACK = 1.0 - math.exp(-1.0 / (PACKET_RATE * LEVEL_ATTACK))
_RELEASE = 1.0 - math.exp(-1.0 / (PACKET_RATE * LEVEL_RELEASE))
_ONSET_KEEP = math.exp(-1.0 / (PACKET_RATE * ONSET_DECAY))
_HOLD = round(ONSET_REFRACTORY * PACKET_RATE)
_RING_KEEP = math.exp(-1.0 / (PACKET_RATE * FLUX_RING))
_WEIGHTS = np.arange(_BANDS) / (_BANDS - 1)


class Track:
    """One track of the Live Set, as its device last described it. A ``Set`` builds these.

    A ``Track`` exists once its device has sent anything, and stays: a track that goes quiet
    is the same object when it returns. Its values are read-only, and ``bands`` is updated in
    place (copy it to keep a value).

    Attributes:
        index: The track's number, as the device sends it (0 for the first).
        name: The track's name in Live; ``"track 3"`` until the device sends one.
        color: The track's colour as an ``(r, g, b)`` tuple of 0 to 1; a neutral grey until
            the device sends one.
        level: The loudness, 0 to 1, smoothed: it rises with a time constant of 20 ms and
            falls with 150 ms (90 % of a step in 46 ms up, 345 ms down).
        bands: The 8 frequency bands, low to high, 0 to 1, smoothed like ``level``: a
            read-only ``numpy`` array of 8 floats.
        onset: 0 to 1: a hit found in the bands makes it jump to the hit's strength, and it
            falls from there with a time constant of 120 ms, so a sketch can sense a pulse.
            A hit is found when the bands rise by more than the track's recent flux and a
            fall from the last hit allow: soft attacks read weak, a dense mix has only its
            strongest hits found, and none is found within 85 ms of another.
        centroid: 0 to 1: where the energy sits in the bands, 0 for the lowest and 1 for the
            highest, weighted by the smoothed bands; 0 when the track is silent.
        present: ``False`` when no meter arrived for 2 s (of the ``dt`` given to
            ``Set.update``), ``True`` again at the next meter.

    See also: ``Set``.
    """

    __slots__ = (
        "_index", "_name", "_color", "_level", "_sb", "_bands", "_view", "_onset", "_present",
        "_got", "_quiet", "_seeded", "_p1", "_p2", "_flux", "_recent", "_sorted", "_ring", "_hold",
        "_hits",
    )  # fmt: skip

    def __init__(self, index: int) -> None:
        self._index = index
        self._name = f"track {index}"
        self._color = _NEUTRAL
        self._present = True
        self._got = False  # a meter arrived since the last update
        self._quiet = 0.0  # seconds of dt since the last meter
        self._bands = np.zeros(_BANDS)
        self._view = self._bands.view()
        self._view.flags.writeable = False
        self._hits = 0  # onsets found, for the tests
        self._reset()

    def _reset(self) -> None:
        # Back to silence; the next meter starts the analysis afresh.
        self._level = 0.0
        self._sb = [0.0] * _BANDS
        self._bands[:] = 0.0
        self._onset = 0.0
        self._seeded = False
        self._p1 = self._p2 = self._sb
        self._flux = 0.0  # the last packet's flux
        self._recent: deque = deque([0.0] * _FLUX_WINDOW)  # the last second's two-packet flux
        self._sorted = [0.0] * _FLUX_WINDOW  # the same, in order
        self._ring = 0.0  # the threshold a hit leaves behind, falling
        self._hold = 0  # packets left in the quiet after a hit

    @property
    def index(self) -> int:
        return self._index

    @property
    def name(self) -> str:
        return self._name

    @property
    def color(self) -> tuple[float, float, float]:
        return self._color

    @property
    def level(self) -> float:
        return self._level

    @property
    def bands(self) -> np.ndarray:
        return self._view

    @property
    def onset(self) -> float:
        return self._onset

    @property
    def centroid(self) -> float:
        total = float(self._bands.sum())
        if total < _CENTROID_FLOOR:
            return 0.0
        return float(_WEIGHTS @ self._bands) / total

    @property
    def present(self) -> bool:
        return self._present

    def _meter(self, v: list[float]) -> None:
        # One packet: v is the level then the 8 bands, all clamped to 0..1.
        self._got = True
        if not self._present:  # back after a silence: a fresh start
            self._present = True
            self._reset()
        bands = v[1:]
        if not self._seeded:  # the first packet is what the track is, not a rise
            self._seeded = True
            self._level = v[0]
            self._sb = list(bands)
            self._p1 = self._p2 = bands
            self._bands[:] = bands
            return
        level = self._level
        self._level = level + (v[0] - level) * (_ATTACK if v[0] > level else _RELEASE)
        sb, p1, p2 = self._sb, self._p1, self._p2
        flux = 0.0
        for i in range(_BANDS):
            x = bands[i]
            s = sb[i]
            sb[i] = s + (x - s) * (_ATTACK if x > s else _RELEASE)
            a = p1[i]
            b = p2[i]
            rise = x - (a if a > b else b)
            if rise > 0.0:
                flux += rise
        self._bands[:] = sb
        self._p2 = p1
        self._p1 = bands
        window = flux + self._flux
        self._flux = flux
        ordered = self._sorted
        threshold = FLUX_K * ordered[_FLUX_WINDOW // 2]  # the median
        if threshold < FLUX_MIN:
            threshold = FLUX_MIN
        ring = self._ring * _RING_KEEP
        if threshold < ring:
            threshold = ring
        del ordered[bisect_left(ordered, self._recent.popleft())]
        insort(ordered, window)
        self._recent.append(window)
        onset = self._onset * _ONSET_KEEP
        strength = window / FLUX_FULL
        if strength > 1.0:
            strength = 1.0
        if self._hold:  # the quiet after a hit: none is found, but a rise still going counts
            self._hold -= 1
            if strength > onset:
                onset = strength
        elif window > threshold:
            if strength > onset:
                onset = strength
            self._hold = _HOLD
            ring = window
            self._hits += 1
        self._ring = ring
        self._onset = onset

    def _fade(self, dt: float) -> None:
        # No meter for a while: level, bands and onset fall at the release rate.
        keep = math.exp(-dt / LEVEL_RELEASE)
        self._level *= keep
        self._sb = [s * keep for s in self._sb]
        self._bands[:] = self._sb
        self._onset *= keep


def _unit(values) -> list[float] | None:
    """The numbers clamped to 0..1, or None when one is not a finite int or float."""
    out = []
    for x in values:
        if not isinstance(x, int | float) or isinstance(x, bool) or not math.isfinite(x):
            return None
        out.append(0.0 if x < 0.0 else 1.0 if x > 1.0 else float(x))
    return out


def _is_index(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= MAX_TRACK


class Set:
    """Listens for a Live Set's devices over OSC and keeps the state of every track.

    ::

        live = kiln.live.Set(7400)
        ...
        live.update(kiln.dt)            # in update, once a frame
        for track in live.tracks:       # in track order
            ...

    ``update`` takes the messages that arrived since the last frame, in the order they were
    sent, and advances the tracks (see the module's notes on time: packets are the clock, and
    ``dt`` only fades out and retires tracks that stopped sending). The messages arrive
    through a ``kiln.OscReceiver``: a running sketch, or ``kiln.testing.drain_calls()`` in a
    test, lands them. The set closes when the sketch ends, or with ``close()``, or at the end
    of a ``with`` block.

    Attributes:
        tracks: A list of the ``Track`` that have sent anything, sorted by index; a new list
            each time, the ``Track`` objects stay the same.
        tempo: The tempo in beats per minute from ``/kiln/beat``; 120 until one arrives.
        beat: The song position in beats from ``/kiln/beat``; 0 until one arrives.
        playing: Whether Live is playing, from ``/kiln/beat``; ``False`` until one arrives.
        ignored: How many messages were ignored: an unknown address, or arguments that did
            not fit.
        port: The port it listens on (the real one when 0 was asked for).
        closed: Whether it is closed.

    See also: ``Track``, ``OscReceiver``.
    """

    def __init__(self, port: int = 7400, host: str = "127.0.0.1") -> None:
        """Binds ``port`` on ``host`` and starts listening.

        Args:
            port: The UDP port the devices send to. 0 takes any free one, which ``port`` then
                reports.
            host: The address to listen on: ``"127.0.0.1"`` for this computer only,
                ``"0.0.0.0"`` for every network.

        Raises:
            OSError: The port is in use or cannot be bound.
        """
        self._osc = OscReceiver(port, host)
        self._tracks: dict[int, Track] = {}
        self._order: list[Track] = []
        self._tempo = 120.0
        self._beat = 0.0
        self._playing = False
        self._ignored = 0

    @property
    def tracks(self) -> list[Track]:
        return list(self._order)

    @property
    def tempo(self) -> float:
        return self._tempo

    @property
    def beat(self) -> float:
        return self._beat

    @property
    def playing(self) -> bool:
        return self._playing

    @property
    def ignored(self) -> int:
        return self._ignored

    @property
    def port(self) -> int:
        return self._osc.port

    @property
    def closed(self) -> bool:
        return self._osc.closed

    def update(self, dt: float) -> None:
        """Takes the waiting messages and advances every track. Call it once per frame.

        Args:
            dt: The frame's duration in seconds, ``kiln.dt``.

        Raises:
            ValueError: ``dt`` is negative, NaN or infinite.
        """
        if not (0.0 <= dt < math.inf):
            raise ValueError(f"dt is a duration in seconds, got {dt!r}")
        for message in self._osc:
            self._apply(message)
        for track in self._order:
            if track._got:
                track._got = False
                track._quiet = 0.0
            elif track._present:
                track._quiet += dt
                if track._quiet >= PRESENT_TIMEOUT:
                    track._present = False
                    track._reset()
                elif track._quiet > STALL:
                    track._fade(dt)

    def _apply(self, message: OscMessage) -> None:
        # One message in: the socket's path, and the tests' and replays' path.
        address = message.address
        args = message.args
        if address == "/kiln/meter":
            ok = self._meter(args)
        elif address == "/kiln/track":
            ok = self._track_info(args)
        elif address == "/kiln/beat":
            ok = self._beat_info(args)
        else:
            ok = False
        if not ok:
            self._ignored += 1

    def _track(self, index: int) -> Track:
        track = self._tracks.get(index)
        if track is None:
            track = self._tracks[index] = Track(index)
            self._order = sorted(self._tracks.values(), key=lambda t: t._index)
        return track

    def _meter(self, args: tuple) -> bool:
        if len(args) != 2 + _BANDS or not _is_index(args[0]):
            return False
        values = _unit(args[1:])
        if values is None:
            return False
        self._track(args[0])._meter(values)
        return True

    def _track_info(self, args: tuple) -> bool:
        if len(args) != 5 or not _is_index(args[0]) or not isinstance(args[1], str):
            return False
        color = _unit(args[2:])
        if color is None:
            return False
        track = self._track(args[0])
        track._name = args[1][:_NAME_LENGTH]
        track._color = (color[0], color[1], color[2])
        return True

    def _beat_info(self, args: tuple) -> bool:
        if len(args) != 3:
            return False
        beat, tempo, playing = args
        for x in (beat, tempo):
            if not isinstance(x, int | float) or isinstance(x, bool) or not math.isfinite(x):
                return False
        if not 0.0 < tempo <= _MAX_TEMPO:
            return False
        if not isinstance(playing, int) or isinstance(playing, bool) or playing not in (0, 1):
            return False
        self._beat = float(beat)
        self._tempo = float(tempo)
        self._playing = bool(playing)
        return True

    def close(self) -> None:
        """Stops listening and frees the port. Closing twice does nothing."""
        self._osc.close()

    def __enter__(self) -> "Set":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Set({self.port}, {self._osc.host!r}{', closed' if self.closed else ''})"
