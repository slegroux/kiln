"""A running Ableton Live Set as a sketch reads it: ``kiln.live.Set`` and ``kiln.live.Track``.

A small device on each Live track sends OSC messages, and a ``Set`` listens and keeps what a
sketch wants to know about every track: its name and colour, how loud it is, where in the
spectrum, and when it hits::

    class Sketch(kiln.App):
        def setup(self):
            self.live = kiln.live.Set(7400)

        def update(self):
            self.live.update(kiln.clock.dt)
            for track in self.live.tracks:
                if track.present:
                    print(track.name, track.level, track.onset)

The device sends 62.5 packets a second (the values are 0 to 1, colours too)::

    /kiln/track  <track:int> <name:str> <r:float> <g:float> <b:float>   on load, change, each 1 s
    /kiln/meter  <track:int> <level:float> <b0 .. b23:float>            62.5 Hz; 24 bands, low-high
    /kiln/beat   <beat:float> <tempo:float> <playing:int>               from one device
    /kiln/note   <track:int> <pitch:int> <velocity:int>                 a note-on on a MIDI track
    /kiln/scene  <index:int> <name:str>                                 a scene launched
    /kiln/queued <index:int> <beats:float>                              a scene about to start

The 24 bands are log-spaced (about 40 Hz to 16 kHz; Kiln does not need the edges), each the
linear amplitude, 0 to 1, in units where a full-scale tone at a band's centre reads 1 (the
Kiln Tap device calibrates its per-band gains in Live for this). **Each value is the peak
over the packet interval**: the largest the band reached since the last packet, so that an
attack falling between two packets is not lost. That is the device's job, and Kiln's onset
detection relies on it.

**Notes.** A MIDI track's notes are better triggers than anything found in its audio, so a
track that sends ``/kiln/note`` gets its ``onset`` from them: each note-on (pitch 0 to 127,
velocity 1 to 127; a velocity of 0 is a note-off and is ignored, and so is a message that does
not fit) makes ``onset`` jump to 1 and fall as a band-derived one does, and sets the track's
``pitch`` and ``velocity``. From its first note on, a track no longer finds onsets in its
bands, until it is no longer the same track: when it leaves (no meter for 2 s) or ``/kiln/track``
gives its index another name, it finds onsets in its bands again until a note arrives (a track
that merely stops sending notes stays as it is). A track that never sends a note keeps
band-derived onsets exactly as before. A note carries no duration and there is no
note-off, so ``onset`` is the pulse of the attack and ``level`` (from the meter) is how long it
sounds. Several notes can arrive in one frame (a chord, sixteenths at a low frame rate):
``Track.notes`` holds every one of the last ``update``, in order, so none is lost between
frames, and says which pitch each had (``hits``, below, is the way to react to them)::

    for track in self.live.tracks:
        for note in track.notes:            # empty on most frames
            spawn(track, note.pitch, note.velocity)

**Hits.** To react to a hit on any track, loop over ``track.hits``: one strength, 0 to 1, for
each hit the last ``update`` took, in order, for a track whose hits are found in its bands and
for one that sends notes (there each note-on is a hit, of the note's velocity), so none is lost
between frames, however many fall in one and whatever the frame rate::

    for track in self.live.tracks:
        for strength in track.hits:         # empty on most frames
            spawn(track, strength)

``track.notes`` adds the pitch on a track that sends notes. ``onset`` is a decaying pulse to
draw with, never a trigger: a hit found in the bands makes it jump to the hit's strength only
unless it is higher already, and in a note's own frame it reads between about 0.77 and 1.0
(meter packets that arrive after the note in the same ``update`` decay it), so a threshold on
it, or a test for a jump, misses hits and counts others twice.

``Set.scene``, ``Set.scene_name`` and ``Set.scene_changed`` give the scene last launched
(``/kiln/scene``: the Set's scene row, and its name): ``scene_changed`` is true for the
``update`` that took a launch, even one of the scene already playing (a relaunch), and false
after the next. Every device with a clip in that row sends the message, up to a few tenths of a
second apart in a large Set: the same scene again within ``SCENE_TOGETHER`` (0.5 s) of the last
such message is the same launch, not a change. ``/kiln/meta`` from other tools' recordings is
ignored and counted.

**A scene on its way.** When the user clicks a scene, Live waits for the launch quantization
(usually the next bar line) before its clips start, and the device sends ``/kiln/queued`` then:
the scene's index and the quarter notes until it starts (0 when Live is stopped or does not
quantize; an int is accepted). ``Set.queued`` is that index, ``None`` when no scene is on its
way, and ``Set.queued_in`` the seconds until it starts, ``beats * 60 / tempo`` at the moment the
message was taken, falling with each ``update(dt)`` and never below 0 (a tempo change after is
ignored). Every device with a clip in that row sends the message, a few milliseconds apart: a
message for the index already queued does not restart the countdown, so the first one's time
stands, while another index replaces it and starts its own. ``Set.queued_changed`` is true for
the ``update`` in which ``queued`` took a new index (not on repeats or on clearing, and never
with ``queued`` ``None``). ``queued`` clears, with ``queued_in`` back to 0.0, in the ``update``
that takes a ``/kiln/scene`` message (the queued scene started, or another was launched), and by
itself ``QUEUED_LOST`` (2 s) after the countdown reached 0 with no scene message (the launch
was cancelled or lost).

**Rehearsal: record and replay.** ``Set.record(path)`` writes what a running Set receives to a
file, and ``Set.replay(path)`` is a Set that plays such a file back as if Live were sending it,
with no socket and no thread, so a sketch can be developed without Ableton::

    self.live = kiln.live.Set.replay("rehearsal.jsonl")      # instead of kiln.live.Set(7400)

The file is text, one JSON array per line, ``[seconds, "/kiln/address", [args]]``::

    [12.3167, "/kiln/meter", [3, 0.2, 0.0, 0.0012, ... 24 bands]]

``seconds`` is the sum of the ``dt`` given to ``update`` when the message was taken, to 4 decimals
(a message that arrived within a frame is stamped with that frame's end). Floats are written as the
shortest text that reads back as the same 32-bit value, and read back as 32-bit values, which is
what the network delivers, so a replay stepped with the same ``dt`` as the recording gives the same
tracks, to the last bit, as long as no two frames are less than 0.1 ms apart (times are kept to 4
decimals, so two such frames replay as one). Every message goes through the path the network's do:
an address the Set does not know (such as ``/kiln/meta`` from other tools' recordings) is ignored
and counted, a recorded unknown or malformed message is counted again in the replay. An argument
that is not an int, float or string (a blob) is written as ``null`` and read back as an empty blob;
the Set ignores a message with one either way.

``update(dt)`` of a replaying Set adds ``dt`` to the time and delivers, in file order, every
message whose time is not after it (to 4 decimals), so a message's effects appear in the first
``update`` whose time reaches it, and a run that steps ``update`` with a fixed ``dt`` is the
same every time. At the end of the file the Set goes quiet, as it does when Live stops: no
more messages come, the tracks fade and are no longer ``present`` 2 s later. A line that is
not a ``[seconds, address, args]`` array, or whose time goes backwards, raises ``ValueError``
from the ``update`` that reads it.

An address that is none of these, and a message whose arguments do not fit (the wrong count
or types, a meter that is not 24 bands, a track below 0 or above ``live.MAX_TRACK``, a NaN
or infinite value (or values too large to add up), a ``playing`` that is not 0 or 1, a tempo
outside 0 to 1000) is ignored and counted in ``Set.ignored``; nothing raises. A value in a
meter or a colour outside 0 to 1 is clamped. A float argument may arrive as an int, since
some senders write 1 for 1.0.

**The packets are the clock.** Everything computed from the meters (smoothing, onsets, the
fall of a pulse) advances by packets, each standing for ``1 / live.PACKET_RATE`` of a second,
whichever frame it lands in: a frame may see none, one or several. A run of packets gives
the same tracks, to the last bit, however its packets are spread over frames, and a
recorded stream replays exactly. The device must therefore send at ``PACKET_RATE`` (62.5 Hz,
one packet every 16 ms), or the time constants below stretch with it. The frame's ``dt`` is
used for one thing only: a track that has sent no meter for ``live.STALL`` seconds of ``dt``
fades out, and one that has sent none for ``live.PRESENT_TIMEOUT`` seconds is no longer
``present``. Nothing in this module reads a clock.

The constants, in seconds unless said otherwise (not options; a recorded stream is replayed
with the same ones it was played with):

- ``NBANDS`` 24: the bands in a meter.
- ``PACKET_RATE`` 62.5: meters per second, per track. The times below are in seconds and
  become packets at this rate (``FLUX_MEAN`` is 47 packets, ``ONSET_REFRACTORY`` 5).
- ``LEVEL_ATTACK`` 0.02 and ``LEVEL_RELEASE`` 0.15: the time constants of ``level`` and
  ``bands`` when they rise and when they fall. A step reaches 90 % in 2.3 times the constant:
  46 ms up and 345 ms down.
- ``ONSET_DECAY`` 0.12: the time constant of ``onset``'s fall, so a hit has fallen to 10 %
  after 276 ms.
- ``ONSET_REFRACTORY`` 0.085: the quiet after a hit (5 packets), in which none is found.
- ``GAMMA`` 100 and ``NOISE_FLOOR`` 0.01: a band ``x`` counts as ``log(1 + GAMMA * x)``, minus
  the value of the floor, and not below 0. The floor, 0.01, is -40 dB; ``GAMMA`` is chosen
  so that the log spans those 40 dB (a band at the floor is 0.69, at full scale 4.6).
- ``FLUX_MEAN`` 0.75, ``FLUX_DELTA`` 1.5 and ``FLUX_FULL`` 12: see the onsets, below.
- ``STALL`` 0.25 and ``PRESENT_TIMEOUT`` 2, in seconds of ``dt``.
- ``MAX_TRACK`` 255: the highest track index.
- ``SCENE_TOGETHER`` 0.5, in seconds of ``dt``: see the scenes, above.

**Onsets.** Kiln finds them from the bands; the device sends no flag. The recipe is the
log-filtered spectral flux of Boeck, Krebs and Schedl (2012), with the max filter of
SuperFlux (Boeck and Widmer, 2013). Each packet's bands are compressed to
``log(1 + GAMMA * band)`` less the noise floor. The flux is the sum, over the bands, of how
far a band is above the *largest* of the previous packet's three bands around it (itself and
its two neighbours), and not below zero. A rise in a band of a pad, from a tremolo or from a
vibrato that moves energy to the next band, is then no flux, while a hit, which rises in
every band at once, keeps its whole rise. A hit is a flux above ``FLUX_DELTA`` more than its
mean over the last ``FLUX_MEAN`` seconds and no smaller than the fluxes of the three packets
before it (a local maximum, so that a crescendo that is linear in amplitude, whose flux stays
high for many packets, is one hit and not several), when none was found in the last
``ONSET_REFRACTORY`` (5 packets: a hit 5 packets after another is lost, one 6 packets, 96 ms,
after is found). The hit's strength is the flux divided by ``FLUX_FULL`` (at most 1): the entry
``Track.hits`` gets for it. ``onset`` jumps to it unless it is higher already, follows the flux
up while it keeps rising through the quiet, and falls from there. The local-maximum test
also counts the packets of the quiet: a hit that comes within three packets of a larger one that
the quiet lost is lost too, so in a burst of three hits (a small one, a loud one 3 to 5 packets
later, a third a few packets after that) the effective quiet stretches from 5 packets to up
to 8, about 128 ms.

The log makes the decision largely independent of level: in the tests the same pattern 10 dB
or 20 dB quieter gives the same hits, with a flux 0.66 and 0.35 times as large (the strength
of a hit follows its loudness in dB, not its amplitude). It holds only down to about 20 dB
above the noise floor, in the band units above (a full-scale tone at a band's centre reads
1): the floor is absolute, so a quiet track near it stops finding hits (a kick 30 dB down is
lost, hi-hats half found), and there is no automatic gain control yet. A broadband noise
above -40 dB in every band, with nothing playing, makes false hits. Soft attacks are found
at their first packet and read weak; a tremolo or a vibrato of a moderate depth gives none
(the max filter is what stops the vibrato), but a tremolo that dips to 30 % of its level and
back is found; and in a dense mix only a hit that rises well above the rest is found. A fast
swell that is linear in dB (a riser, a reverse cymbal) can still give a few hits, one every
6 packets until the mean catches up: 3 over 0.25 s whatever its depth, 4 or 5 for 40 dB over
0.5 s, and 1 or none for a shallower or a slower one. A hit within 5 packets (80 ms) of
another is lost, and so is one on the very first packet after a track returns (that packet
only starts the analysis afresh). The strength of a soft attack also varies with where it
falls in a packet.
"""

import json
import math
import os
from collections import deque
from typing import Any, NamedTuple

import numpy as np

from kiln import _state
from kiln.osc import OscMessage, OscReceiver

__all__ = ["Note", "Set", "Track"]

NBANDS = 24
PACKET_RATE = 62.5
LEVEL_ATTACK = 0.02
LEVEL_RELEASE = 0.15
ONSET_DECAY = 0.12
ONSET_REFRACTORY = 0.085
GAMMA = 100.0
NOISE_FLOOR = 0.01
FLUX_MEAN = 0.75
FLUX_DELTA = 1.5
FLUX_FULL = 12.0
STALL = 0.25
PRESENT_TIMEOUT = 2.0
MAX_TRACK = 255
MAX_SCENE = 2**31 - 1  # an OSC int
SCENE_TOGETHER = 0.5  # seconds within which a scene's messages, one per device, are one launch
QUEUED_LOST = 2.0  # seconds a queued scene may stay past its start before it is given up

_MEAN_PACKETS = round(FLUX_MEAN * PACKET_RATE)  # packets the threshold's mean looks back over
_CENTROID_FLOOR = 0.01  # bands summing to less than this are silence
_NAME_LENGTH = 64
_MAX_TEMPO = 1000.0
_NEUTRAL = (0.6, 0.6, 0.6)
_NUMBERS = {int, float}  # the types an OSC number arrives as (a bool or a str is not one)
_LOG_FLOOR = math.log1p(GAMMA * NOISE_FLOOR)

# Per packet: the share of the way a smoothed value goes to a new one, and the factor the
# onset keeps.
_ATTACK = 1.0 - math.exp(-1.0 / (PACKET_RATE * LEVEL_ATTACK))
_RELEASE = 1.0 - math.exp(-1.0 / (PACKET_RATE * LEVEL_RELEASE))
_ONSET_KEEP = math.exp(-1.0 / (PACKET_RATE * ONSET_DECAY))
_HOLD = round(ONSET_REFRACTORY * PACKET_RATE)
_WEIGHTS = np.arange(NBANDS) / (NBANDS - 1)


class Note(NamedTuple):
    """A note-on, as ``Track.notes`` lists it.

    Attributes:
        pitch: The MIDI pitch, 0 to 127 (60 is middle C).
        velocity: The strike velocity, 1/127 to 1.
    """

    pitch: int
    velocity: float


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
        bands: The 24 frequency bands, low to high, 0 to 1 (linear amplitude), smoothed like
            ``level``: a read-only ``numpy`` array of 24 floats.
        onset: 0 to 1: a hit found in the bands makes it jump to the hit's strength, and it
            falls from there with a time constant of 120 ms, so a sketch can sense a pulse.
            A hit is found when the log-compressed bands rise by more than the track's recent
            flux and ``live.FLUX_DELTA`` allow, at any level: soft attacks read weak, a dense
            mix has only its strongest hits found, and none is found within 5 packets (80 ms)
            of another. For a track that sends notes, a note makes it jump to 1 and it falls
            the same way, and no hit is found in its bands (see the module's notes). Draw with
            ``onset``; to react to a hit, loop over ``hits``: ``onset`` does not show every
            hit (it jumps only when a hit is stronger than what is left of the last one, and in
            a note's own frame it reads between about 0.77 and 1.0 because meter packets
            arriving after the note in the same update decay it), so a threshold on it or a
            test for a jump misses hits and counts others twice, at a rate that depends on the
            frame rate.
        pitch: The MIDI pitch (0 to 127) of the track's last note; ``None`` until it sends one.
            A track with a ``pitch`` finds its onsets in its notes, not in its bands. A track
            index is only a position in Live, so a track that leaves or is renamed (another
            track now holds the index) loses its ``pitch``, ``velocity`` and note mode, and
            finds hits in its bands again until a note arrives.
        velocity: The last note's velocity, 1/127 to 1; 0 until the track sends a note.
        hits: A tuple of floats, one for each hit the track had in the last ``Set.update``, in
            order, each the hit's strength, 0 to 1; empty when there were none. To react to a
            hit on any track, loop over this. For a track whose hits are found in its bands the
            strength is the one ``onset`` jumps to at that hit (see the module's notes on
            onsets), and two hits in one update are both here. For a track that sends notes
            there is one for each note-on, equal to the note's velocity, so ``len(hits) ==
            len(notes)``. It is a new tuple each update and nothing is carried over: a track
            that goes quiet and returns starts with none.
        notes: A tuple of the ``Note`` the track sent in the last ``Set.update``, in order;
            empty when there were none. It adds the pitch to ``hits`` on a track that sends
            notes (one note for each entry of ``hits``, in the same order). To react to a hit,
            loop over ``hits``; ``onset`` is a pulse to draw with, not a trigger.
        centroid: 0 to 1: where the energy sits along the bands, 0 for the lowest and 1 for
            the highest, weighted by the smoothed bands; 0 when the track is silent.
        present: ``False`` until the track's first meter, and again when no meter arrived for
            2 s (of the ``dt`` given to ``Set.update``); ``True`` at the next meter. A track
            known only from ``/kiln/track`` is listed in ``Set.tracks`` and not present.

    See also: ``Set``.
    """

    __slots__ = (
        "_index", "_name", "_color", "_level", "_bands", "_view", "_onset", "_present",
        "_metered", "_silent_for", "_seeded", "_prev", "_pad", "_fluxes", "_flux_sum", "_hold",
        "_hits", "_f1", "_f2", "_f3", "_from_notes", "_pitch", "_velocity", "_notes", "_new_notes",
        "_last_hits", "_new_hits", "_named",
    )  # fmt: skip

    def __init__(self, index: int) -> None:
        self._index = index
        self._name = f"track {index}"
        self._color = _NEUTRAL
        self._present = False  # until its first meter
        self._metered = False  # a meter arrived since the last update
        self._silent_for = 0.0  # seconds of dt since the last meter
        self._bands = np.zeros(NBANDS)
        self._view = self._bands.view()
        self._view.flags.writeable = False
        self._prev = np.zeros(NBANDS)  # the last packet's log bands, max-filtered over 3 bands
        self._pad = np.zeros(NBANDS + 2)  # the log bands between two zeros, for that filter
        self._hits = 0  # onsets found, for the tests
        self._last_hits: tuple[float, ...] = ()  # the last update's hits
        self._new_hits: tuple[float, ...] = ()  # the next update's: found, not yet published
        self._from_notes = False  # a note arrived: onsets come from notes until the track changes
        self._named = False  # /kiln/track gave a name
        self._pitch: int | None = None
        self._velocity = 0.0
        self._notes: tuple[Note, ...] = ()  # the last update's
        self._new_notes: tuple[Note, ...] = ()  # the next update's: taken, not yet published
        self._reset()

    def _reset(self) -> None:
        # Back to silence; the next meter starts the analysis afresh.
        self._level = 0.0
        self._bands[:] = 0.0
        self._onset = 0.0
        self._seeded = False
        self._f1 = self._f2 = self._f3 = 0.0  # the fluxes of the last three packets, newest first
        self._fluxes: deque = deque([0.0] * _MEAN_PACKETS)  # the last flux values
        self._flux_sum = 0.0  # and their sum
        self._hold = 0  # packets left in the quiet after a hit
        self._end_notes()  # (a track that left may be another when it returns)

    def _end_notes(self) -> None:
        # Not the same track any more: its bands find onsets again, until a note arrives.
        self._from_notes = False
        self._pitch = None
        self._velocity = 0.0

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
    def pitch(self) -> int | None:
        return self._pitch

    @property
    def velocity(self) -> float:
        return self._velocity

    @property
    def notes(self) -> tuple[Note, ...]:
        return self._notes

    @property
    def hits(self) -> tuple[float, ...]:
        return self._last_hits

    @property
    def centroid(self) -> float:
        total = float(self._bands.sum())
        if total < _CENTROID_FLOOR:
            return 0.0
        return float(_WEIGHTS @ self._bands) / total

    @property
    def present(self) -> bool:
        return self._present

    def _remember(self, log: np.ndarray) -> None:
        # The log bands, max-filtered over each band and its two neighbours, for the next packet.
        pad = self._pad
        pad[1:-1] = log
        np.maximum(pad[:-2], pad[1:-1], out=self._prev)
        np.maximum(self._prev, pad[2:], out=self._prev)

    def _meter(self, packet: np.ndarray) -> None:
        # One packet: the level then the bands, clamped to 0..1.
        self._metered = True
        self._present = True  # (a track that left was reset then, so this is a fresh start)
        x = packet[1:]
        log = np.log1p(x * GAMMA)  # compressed, with the noise floor taken out
        log -= _LOG_FLOOR
        np.maximum(log, 0.0, out=log)
        if not self._seeded:  # the first packet is what the track is, not a rise
            self._seeded = True
            self._level = float(packet[0])
            self._bands[:] = x
            self._remember(log)
            return
        level = self._level
        new = float(packet[0])
        self._level = level + (new - level) * (_ATTACK if new > level else _RELEASE)
        bands = self._bands
        step = x - bands
        bands += np.maximum(step * _ATTACK, step * _RELEASE)
        if self._from_notes:  # onsets come from notes: the bands only decay the pulse
            self._remember(log)
            self._onset *= _ONSET_KEEP
            return
        rise = log - self._prev
        np.maximum(rise, 0.0, out=rise)
        flux = float(rise.sum())
        self._remember(log)
        self._flux_sum += flux - self._fluxes.popleft()
        self._fluxes.append(flux)
        threshold = self._flux_sum / _MEAN_PACKETS + FLUX_DELTA
        onset = self._onset * _ONSET_KEEP
        strength = min(flux / FLUX_FULL, 1.0)
        if self._hold:  # the quiet after a hit: none is found, but a rise still going counts
            self._hold -= 1
            if strength > onset:
                onset = strength
        elif flux > threshold and flux >= self._f1 and flux >= self._f2 and flux >= self._f3:
            if strength > onset:
                onset = strength
            self._hold = _HOLD
            self._hits += 1
            self._new_hits += (strength,)
        self._f3 = self._f2
        self._f2 = self._f1
        self._f1 = flux
        self._onset = onset

    def _note(self, pitch: int, velocity: int) -> None:
        # One note-on: a full pulse, the pitch and velocity, and bands no longer find onsets.
        note = Note(pitch, velocity / 127.0)
        self._from_notes = True
        self._pitch = pitch
        self._velocity = note.velocity
        self._new_notes += (note,)
        self._onset = 1.0

    def _end_frame(self, dt: float) -> None:
        # The frame's messages are all in: publish what they brought, then age the track by dt.
        self._notes = self._new_notes
        self._new_notes = ()
        # A noted track's hits are its notes (the band hits found before its first note go).
        if self._from_notes:
            self._last_hits = tuple(n.velocity for n in self._notes)
        else:
            self._last_hits = self._new_hits
        self._new_hits = ()
        if self._metered:
            self._metered = False
            self._silent_for = 0.0
        elif self._present:
            self._silent_for += dt
            if self._silent_for >= PRESENT_TIMEOUT:
                self._present = False
                self._reset()
            elif self._silent_for > STALL:
                self._fade(dt)
        else:  # a note can pulse a track no meter reaches: let it fall
            self._onset *= math.exp(-dt / ONSET_DECAY)

    def _describe(self, name: str, color: tuple[float, float, float]) -> None:
        # What /kiln/track says. A new name on a named index is another track in Live.
        if self._named and name != self._name:
            self._end_notes()
        self._name = name
        self._named = True
        self._color = color

    def _fade(self, dt: float) -> None:
        # No meter for a while: level, bands and onset fall at the release rate.
        keep = math.exp(-dt / LEVEL_RELEASE)
        self._level *= keep
        self._bands *= keep
        self._onset *= keep


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_finite(x) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)


def _is_index(x) -> bool:
    return _is_int(x) and 0 <= x <= MAX_TRACK


def _is_scene(x) -> bool:
    return _is_int(x) and 0 <= x <= MAX_SCENE


def _clamp01(values) -> list[float] | None:
    """The numbers clamped to 0..1, or None when one is not a finite int or float."""
    if not all(map(_is_finite, values)):
        return None
    return [min(max(float(x), 0.0), 1.0) for x in values]


# The Sets with a file open, closed when a sketch ends.
_open: set = set()


def _close_all() -> None:
    """Closes every Set that has a recording or a replay open; runs when a sketch ends."""
    for live in tuple(_open):
        live.close()


def _register(live: "Set") -> None:
    _open.add(live)
    if _close_all not in _state.reset_hooks:
        _state.reset_hooks.append(_close_all)


def _json_arg(x) -> str:
    # One argument as JSON: a float as its shortest 32-bit text, a blob (or any other type) as null.
    if isinstance(x, float):
        return str(np.float32(x)) if math.isfinite(x) else json.dumps(x)
    if _is_int(x) or isinstance(x, str):
        return json.dumps(x)
    return "null"


def _osc_arg(
    x,
) -> Any:  # an OSC argument: int, float, str or bytes (pyright does not take float as Real)
    # A replayed argument as the network would give it: a float is its 32-bit value, an int or a
    # string as it is, anything else (the null a blob was written as) an empty blob.
    if type(x) is float:
        return float(np.float32(x))
    return x if _is_int(x) or isinstance(x, str) else b""


# The address of each message the Set understands, and the method that handles it.
_HANDLERS = {
    "/kiln/meter": "_on_meter",
    "/kiln/track": "_on_track",
    "/kiln/beat": "_on_beat",
    "/kiln/note": "_on_note",
    "/kiln/scene": "_on_scene",
    "/kiln/queued": "_on_queued",
}


class Set:
    """Listens for a Live Set's devices over OSC and keeps the state of every track.

    ::

        live = kiln.live.Set(7400)
        ...
        live.update(kiln.clock.dt)            # in update, once a frame
        for track in live.tracks:       # in track order
            ...

    ``update`` takes the messages that arrived since the last frame, in the order they were
    sent, and advances the tracks (see the module's notes on time: packets are the clock, and
    ``dt`` only fades out and retires tracks that stopped sending). The messages arrive
    through a ``kiln.OscReceiver``: a running sketch, or ``kiln.testing.drain_calls()`` in a
    test, lands them. The set closes when the sketch ends, or with ``close()``, or at the end
    of a ``with`` block.

    ``record(path)`` writes the messages the set receives to a file and ``Set.replay(path)``
    plays such a file as if Live were sending it (see the module's notes on rehearsal).

    Attributes:
        tracks: A list of the ``Track`` that have sent anything, sorted by index; a new list
            each time, the ``Track`` objects stay the same.
        tempo: The tempo in beats per minute from ``/kiln/beat``; 120 until one arrives.
        beat: The song position in beats from ``/kiln/beat``; 0 until one arrives.
        playing: Whether Live is playing, from ``/kiln/beat``; ``False`` until one arrives.
        scene: The index of the scene last launched, from ``/kiln/scene``; ``None`` until one
            arrives. When two scene messages arrive in one ``update``, only the last is kept.
        scene_name: That scene's name; ``""`` until one arrives.
        scene_changed: ``True`` if the last ``update`` took a scene message (even for the scene
            already playing), ``False`` otherwise.
        queued: The index of the scene on its way, from ``/kiln/queued``; ``None`` when no scene
            is queued. It clears when a ``/kiln/scene`` message is taken, or ``QUEUED_LOST``
            seconds after the countdown reached 0 without one.
        queued_in: Seconds until that scene starts: ``beats * 60 / tempo`` when its first message
            was taken, falling with each ``update`` and never below 0; 0.0 when none is queued.
        queued_changed: ``True`` if the last ``update`` took a ``/kiln/queued`` message for a new
            index (not a repeat of the queued one, and not when it cleared), ``False`` otherwise.
        ignored: How many messages were ignored: an unknown address, or arguments that did
            not fit.
        port: The port it listens on (the real one when 0 was asked for); ``None`` for a
            replay, which has no socket.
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
        self._start(OscReceiver(port, host))

    def _start(self, osc: OscReceiver | None) -> None:
        # The state of a new Set: osc is its socket, or None for a replay.
        self._osc = osc
        self._time = 0.0  # seconds of dt taken by update
        self._closed = False
        self._file = None  # the replayed file, open
        self._path = ""
        self._line = 0  # lines read from it
        self._due = None  # the replayed message waiting for its time: (seconds, message)
        self._last = 0.0  # the time of the last message read
        self._recording = None  # the recording's file, open
        self._tracks: dict[int, Track] = {}
        self._order: list[Track] = []
        self._tempo = 120.0
        self._beat = 0.0
        self._playing = False
        self._scene: int | None = None
        self._scene_name = ""
        self._scene_changed = False
        self._scene_fresh = False  # a scene message was taken and not yet published
        self._scene_time = -math.inf  # when the last scene message was taken
        self._queued: int | None = None
        self._queued_left = 0.0  # seconds to the queued scene's start; below 0 once it is due
        self._queued_changed = False
        self._queued_fresh = False  # a new queued index was taken and not yet published
        self._ignored = 0

    @classmethod
    def replay(cls, path: str | os.PathLike) -> "Set":
        """A Set that plays a recorded file back as if Live were sending it.

        There is no socket and no thread: ``update(dt)`` delivers, on the main thread and in
        file order, every message whose time has come, and the Set then goes quiet at the end
        of the file, as when Live stops. See the module's notes on rehearsal for the format.

        Args:
            path: A file written by ``record``, or by another tool in the same format: one
                ``[seconds, "/kiln/address", [args]]`` JSON array per line, in time order.

        Returns:
            A Set with no socket, whose ``port`` is ``None``; close it with ``close()`` or
            a ``with`` block.

        Raises:
            OSError: The file cannot be opened.
        """
        live = cls.__new__(cls)
        live._start(None)
        live._file = open(path, encoding="utf-8")  # noqa: SIM115 (kept open, closed by close())
        live._path = os.fspath(path)
        _register(live)
        return live

    def record(self, path: str | os.PathLike) -> None:
        """Starts writing what the set receives to a file, one line a message, as it arrives.

        The file is replaced if it exists, written as ``update`` takes the messages (a frame's
        worth is flushed at the end of each), and closed by ``close()`` or when the sketch
        ends. ``Set.replay`` plays it back.

        Args:
            path: The file to write.

        Raises:
            RuntimeError: The set is closed, already recording, or a replay (recording one
                onto its own file would erase it).
            OSError: The file cannot be opened.
        """
        if self.closed:
            raise RuntimeError("the set is closed: make a new Set to record")
        if self._file is not None:
            raise RuntimeError(
                "a replayed set does not record (it would erase its own file): "
                "call record on the live Set"
            )
        if self._recording is not None:
            raise RuntimeError("the set is already recording: close() it to start another file")
        self._recording = open(path, "w", encoding="utf-8")  # noqa: SIM115 (closed by close())
        _register(self)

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
    def scene(self) -> int | None:
        return self._scene

    @property
    def scene_name(self) -> str:
        return self._scene_name

    @property
    def scene_changed(self) -> bool:
        return self._scene_changed

    @property
    def queued(self) -> int | None:
        return self._queued

    @property
    def queued_in(self) -> float:
        return max(self._queued_left, 0.0) if self._queued is not None else 0.0

    @property
    def queued_changed(self) -> bool:
        return self._queued_changed

    @property
    def ignored(self) -> int:
        return self._ignored

    @property
    def port(self) -> int | None:
        return None if self._osc is None else self._osc.port

    @property
    def closed(self) -> bool:
        return self._closed if self._osc is None else self._osc.closed

    def update(self, dt: float) -> None:
        """Takes the waiting messages and advances every track. Call it once per frame.

        A replaying set takes the file's messages that are due instead: all those stamped
        no later than the time ``dt`` brings it to.

        Args:
            dt: The frame's duration in seconds, ``kiln.clock.dt``.

        Raises:
            ValueError: ``dt`` is negative, NaN or infinite; or a replayed file has a line
                that is not a ``[seconds, address, args]`` array, or goes back in time.
        """
        if not (0.0 <= dt < math.inf):
            raise ValueError(f"dt is a duration in seconds (pass kiln.clock.dt), got {dt!r}")
        self._time += dt
        now = round(self._time, 4)
        recording = self._recording
        if self._osc is not None:
            messages = self._osc
        else:
            messages = self._due_messages(now) if self._file is not None else ()
        for message in messages:
            if recording is not None:
                recording.write(self._record_line(now, message))
            self._apply(message)
        if recording is not None:
            recording.flush()
        self._scene_changed = self._scene_fresh  # what this update took, and nothing older
        self._scene_fresh = False
        if self._queued is not None and not self._queued_fresh:  # a new one starts at its full time
            self._queued_left -= dt
            if self._queued_left <= -QUEUED_LOST:
                self._queued = None
        self._queued_changed = self._queued_fresh
        self._queued_fresh = False
        for track in self._order:
            track._end_frame(dt)

    @staticmethod
    def _record_line(now: float, message: OscMessage) -> str:
        args = ",".join(map(_json_arg, message.args))
        return f"[{now!r},{json.dumps(message.address)},[{args}]]\n"

    def _due_messages(self, now: float):
        # The replayed messages whose time is not after now, in file order.
        while True:
            if self._due is None:
                self._due = self._next_message()
                if self._due is None:
                    return
            seconds, message = self._due
            if seconds > now:
                return
            self._due = None
            yield message

    def _next_message(self) -> tuple[float, OscMessage] | None:
        # The next message of the replayed file, or None at its end.
        file = self._file
        if file is None:  # a closed set has no file: nothing more to read
            return None
        while True:
            line = file.readline()
            if not line:
                return None
            self._line += 1
            if line.strip():
                break
        where = f"{self._path}, line {self._line}"
        bad_line = f'{where}: not a JSON array [seconds, "/kiln/address", [args]]'
        try:
            seconds, address, args = json.loads(line)
        except (ValueError, TypeError):
            raise ValueError(bad_line) from None
        if not _is_finite(seconds) or not isinstance(address, str) or not isinstance(args, list):
            raise ValueError(bad_line)
        if seconds < self._last:
            raise ValueError(
                f"{where}: time {seconds} is before the line above's {self._last}; "
                "put the lines in time order"
            )
        self._last = seconds
        with np.errstate(over="ignore"):  # a float too large for 32 bits becomes infinite
            return seconds, OscMessage(address, *map(_osc_arg, args))

    def _apply(self, message: OscMessage) -> None:
        # One message in, from the socket or a replayed file: handled by its address, and
        # counted in ignored when it is not one the Set knows or does not fit.
        name = _HANDLERS.get(message.address)
        handler = getattr(self, name) if name else None
        try:
            ok = handler is not None and handler(message.args)
        except OverflowError:  # an int too large for a float (OSC ints are 32 bits; JSON's are not)
            ok = False
        if not ok:
            self._ignored += 1

    def _track_for(self, index: int) -> Track:
        track = self._tracks.get(index)
        if track is None:
            track = self._tracks[index] = Track(index)
            self._order = sorted(self._tracks.values(), key=lambda t: t._index)
        return track

    def _on_meter(self, args: tuple) -> bool:
        if len(args) != 2 + NBANDS or not _is_index(args[0]):
            return False
        values = args[1:]
        if not set(map(type, values)) <= _NUMBERS:
            return False
        if not math.isfinite(sum(values)):  # a NaN, an infinity, or values too large to add up
            return False
        packet = np.clip(np.array(values, dtype=np.float64), 0.0, 1.0)
        self._track_for(args[0])._meter(packet)
        return True

    def _on_track(self, args: tuple) -> bool:
        if len(args) != 5 or not _is_index(args[0]) or not isinstance(args[1], str):
            return False
        color = _clamp01(args[2:])
        if color is None:
            return False
        self._track_for(args[0])._describe(args[1][:_NAME_LENGTH], (color[0], color[1], color[2]))
        return True

    def _on_note(self, args: tuple) -> bool:
        if len(args) != 3 or not _is_index(args[0]):
            return False
        pitch, velocity = args[1:]
        if not all(_is_int(x) and 0 <= x <= 127 for x in (pitch, velocity)):
            return False
        if velocity == 0:  # a note-on with no velocity is a note-off
            return False
        self._track_for(args[0])._note(pitch, velocity)
        return True

    def _on_scene(self, args: tuple) -> bool:
        if len(args) != 2:
            return False
        index, name = args
        if not _is_scene(index) or not isinstance(name, str):
            return False
        together = self._time - self._scene_time < SCENE_TOGETHER
        self._scene_time = self._time
        if index == self._scene and together:  # the same launch, from another device
            if self._queued == index:  # as that device's own message just before said
                self._queued = None
                self._queued_fresh = False
            return True
        self._scene = index
        self._scene_name = name[:_NAME_LENGTH]
        self._scene_fresh = True
        self._queued = None  # it started, or another was launched
        self._queued_fresh = False
        return True

    def _on_queued(self, args: tuple) -> bool:
        if len(args) != 2:
            return False
        index, beats = args
        if not _is_scene(index) or not _is_finite(beats) or beats < 0.0:
            return False
        left = beats * 60.0 / self._tempo  # an int too large for a float raises: ignored
        if not math.isfinite(left):
            return False
        if index != self._queued:  # a repeat from another device keeps the first one's time
            self._queued = index
            self._queued_left = left
            self._queued_fresh = True
        return True

    def _on_beat(self, args: tuple) -> bool:
        if len(args) != 3:
            return False
        beat, tempo, playing = args
        if not (_is_finite(beat) and _is_finite(tempo) and 0.0 < tempo <= _MAX_TEMPO):
            return False
        if not (_is_int(playing) and playing in (0, 1)):
            return False
        self._beat = float(beat)
        self._tempo = float(tempo)
        self._playing = bool(playing)
        return True

    def close(self) -> None:
        """Stops listening and frees the port; a recording and a replayed file are closed.

        Closing twice does nothing.
        """
        if self._osc is not None:
            self._osc.close()
        self._closed = True
        _open.discard(self)
        file, recording = self._file, self._recording
        self._file = self._recording = None  # a closed set takes nothing and writes nothing
        if file is not None:
            file.close()
        if recording is not None:
            recording.close()

    def __enter__(self) -> "Set":
        """Returns the Set, which ``close()`` closes when the ``with`` block ends."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Closes the Set."""
        self.close()

    def __repr__(self) -> str:
        """The Set as it was made: ``Set(port, host)`` or ``Set.replay(path)``."""
        closed = ", closed" if self.closed else ""
        if self._osc is None:
            return f"Set.replay({self._path!r}{closed})"
        return f"Set({self.port}, {self._osc.host!r}{closed})"
