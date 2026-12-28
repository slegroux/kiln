"""Reactors: a Live track turned into the movement of something drawn, one line per mapping.

A reactor reads a ``kiln.live.Track`` once a frame and returns a level, 0 to 1, to draw
with::

    class Sketch(kiln.App):
        def setup(self):
            self.live = kiln.live.Set(7400)
            self.lamp = kiln.react.Pulse(fall=0.25)

        def update(self):
            self.live.update(kiln.clock.dt)
            self.glow = self.lamp.update(self.live.tracks[0], kiln.clock.dt)

There are five, one for each way a track is usually shown:

- ``Pulse``: a hit lights it, then it falls (a lamp on a kick).
- ``Step``: each hit moves the light to the next of a row (a chase on a hi-hat).
- ``Slot``: a note's pitch picks one of a row (the keys of a melody).
- ``Follow``: the track's loudness, against the loudest it has been (a glow on a drone).
- ``Hold``: the notes of a chord stay lit while it sounds (a pad).

Every reactor has the same ``update(track, dt)``. It takes ``None`` for a track that is not
there (the Set has not heard of it yet), and then falls back to rest, so a sketch needs no
test of its own.

**Notes for when, audio for how.** On a track that sends notes, a reactor takes each hit's
time and velocity from the note, exact to the frame; on any other it takes the hits found in
the track's audio. ``brightness`` is the one rule for how bright a hit is.
"""

from __future__ import annotations

import math
import numbers

from kiln.live import Track

__all__ = ["Follow", "Hold", "Pulse", "Slot", "Step", "brightness"]

#: The floor a note's brightness rises from: the softest note (velocity 1 of 127) reads 0.37.
SOFTEST = 0.35
#: The exponent a note's velocity is raised to, below 1 so that soft notes are lifted.
VELOCITY_CURVE = 0.7
#: The brightness of the weakest hit found in a track's audio.
WEAKEST = 0.7
#: A falling level under this reads 0, so a sketch can skip drawing what is out.
OUT = 0.001
#: Seconds a track's learned peak takes to fall to 37 % when the track plays quieter.
PEAK_FALL = 45.0
#: The learned peak is never under this level, so a track that hardly sounds does not read full.
PEAK_FLOOR = 0.05
#: A track sounds while its level is above this share of its learned peak.
SOUNDING = 0.02
#: Seconds: notes this close to the first of a chord belong to it; a later note starts the next.
CHORD = 0.1
#: Seconds a held chord waits for its track to sound before it is let go.
SILENT = 1.0


def _seconds(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} is a time in seconds, got {value!r}")
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} is a time in seconds above 0, got {value!r}")
    return float(value)


def _count(n: int) -> int:
    if isinstance(n, bool) or not isinstance(n, numbers.Integral):
        raise TypeError(f"n is how many levels the reactor returns, a whole number, got {n!r}")
    if n < 1:
        raise ValueError(f"n is how many levels the reactor returns, 1 or more, got {n!r}")
    return int(n)


def _fall(levels: list[float], dt: float, tau: float) -> None:
    # Ages every level by dt, in place; one that is nearly out is out.
    k = math.exp(-dt / tau)
    for i, level in enumerate(levels):
        level *= k
        levels[i] = level if level >= OUT else 0.0


class _Range:
    # The pitches a track has played, as n slots: the lowest heard is slot 0, each semitone a
    # slot of its own while lowest and highest are under n semitones apart, then the range is
    # shared out. `see` every pitch of a frame before placing any, so a chord's notes are
    # placed in one range whatever order they arrived in.
    def __init__(self, n: int) -> None:
        self.n = n
        self.low: float | None = None
        self.high = 0.0

    def see(self, pitch: float) -> None:
        if self.low is None:
            self.low = self.high = pitch
        self.low, self.high = min(self.low, pitch), max(self.high, pitch)

    def slot(self, pitch: float) -> int:
        if self.low is None:  # nothing seen yet
            return 0
        span = max(self.high - self.low + 1.0, float(self.n))
        return min(int((pitch - self.low) * self.n / span), self.n - 1)


class _Peak:
    # A track's level against the loudest it has been: 0 (silent) to 1 (as loud as it gets).
    def __init__(self) -> None:
        self.peak = PEAK_FLOOR

    def share(self, level: float, dt: float) -> float:
        self.peak = max(level, PEAK_FLOOR, self.peak * math.exp(-dt / PEAK_FALL))
        return min(max(level / self.peak, 0.0), 1.0)


def _step(dt: float) -> float:
    if isinstance(dt, bool) or not isinstance(dt, numbers.Real):
        raise TypeError(f"dt is a duration in seconds (pass kiln.clock.dt), got {dt!r}")
    if not (math.isfinite(dt) and dt >= 0):
        raise ValueError(f"dt is a duration in seconds (pass kiln.clock.dt), got {dt!r}")
    return float(dt)


def brightness(track: Track | None, strength: float) -> float:
    """How bright a hit of ``track`` lights what it plays, 0 to 1.

    On a track that sends notes the strength is the note's velocity, and the brightness is
    ``0.35 + 0.65 * velocity ** 0.7``: the softest note reads 0.37, dim and never out, velocity 0.5
    reads 0.75 and full velocity 1. On any other track the strength is that of a hit found
    in the audio, which says less about how hard it was played, so the brightness stays
    high: ``0.7 + 0.3 * strength``.

    Args:
        track: The track the hit came from; ``None`` is read as a track without notes.
        strength: One entry of ``track.hits``, 0 to 1 (values outside are clamped).

    Returns:
        The brightness, 0.37 to 1 for a note and 0.7 to 1 for a hit found in the audio.

    See also: ``Pulse``.
    """
    s = min(max(float(strength), 0.0), 1.0)
    if track is not None and track.pitch is not None:
        return SOFTEST + (1.0 - SOFTEST) * s**VELOCITY_CURVE
    return WEAKEST + (1.0 - WEAKEST) * s


class Pulse:
    """A hit lights it, then it falls: a lamp on a kick, a window on a tom.

    At a hit the level jumps to the hit's ``brightness``, and from there it falls with the
    time constant ``fall``: after ``fall`` seconds 37 % is left, after three times that 5 %.
    Several hits in one frame light it once, as bright as the strongest. A hit while it is
    still lit sets the level to the new hit's brightness, so a soft note after a hard one
    shows as softer.

    Args:
        fall: Seconds the level takes to fall to 37 % (0.25 suits a drum; 1 or more reads
            as a glow).

    Attributes:
        level: The level ``update`` last returned, 0 to 1.
        struck: The hits the last ``update`` took (0 on most frames).

    Raises:
        TypeError: ``fall`` is not a number.
        ValueError: ``fall`` is not above 0.

    See also: ``brightness``.
    """

    def __init__(self, fall: float = 0.25) -> None:
        self.fall = _seconds("fall", fall)
        self.level = 0.0
        self.struck = 0

    def update(self, track: Track | None, dt: float) -> float:
        """Takes the track's hits of this frame and ages the level by ``dt``.

        Args:
            track: The track to follow, after its ``Set.update``; ``None`` for no track.
            dt: Seconds since the last call (``kiln.clock.dt``).

        Returns:
            The level, 0 to 1.

        Raises:
            TypeError: ``dt`` is not a number.
            ValueError: ``dt`` is negative, NaN or infinite.
        """
        dt = _step(dt)
        hits = track.hits if track is not None else ()
        self.struck = len(hits)
        if hits:
            self.level = brightness(track, max(hits))
        else:
            self.level *= math.exp(-dt / self.fall)
            if self.level < OUT:
                self.level = 0.0
        return self.level


class Step:
    """Each hit moves the light to the next of ``n``: a chase along a row on a hi-hat.

    The first hit lights level 0, the next level 1 and puts 0 out, and so on, back to 0
    after the last. The lit one is at the hit's ``brightness`` and falls with the time
    constant ``fall``. After ``rest`` seconds without a hit the next one starts at level 0
    again, so a pattern that pauses always starts from the same place. Several hits in one
    frame step once each.

    Args:
        n: How many levels, 1 or more.
        fall: Seconds the lit level takes to fall to 37 %.
        rest: Seconds without a hit after which the next hit lights level 0.

    Attributes:
        levels: The tuple ``update`` last returned.
        index: Which level the last hit lit; ``None`` before the first hit.
        struck: The hits the last ``update`` took.

    Raises:
        TypeError: ``n`` is not a whole number, or ``fall`` or ``rest`` not a number.
        ValueError: ``n`` is under 1, or ``fall`` or ``rest`` is not above 0.

    See also: ``Pulse``, ``Slot``.
    """

    def __init__(self, n: int, fall: float = 0.33, rest: float = 1.5) -> None:
        self.n = _count(n)
        self.fall = _seconds("fall", fall)
        self.rest = _seconds("rest", rest)
        self._levels = [0.0] * self.n
        self._quiet = 0.0  # seconds since the last hit
        self.index: int | None = None
        self.struck = 0
        self.levels: tuple[float, ...] = tuple(self._levels)

    def update(self, track: Track | None, dt: float) -> tuple[float, ...]:
        """Takes the track's hits of this frame and ages the levels by ``dt``.

        Args:
            track: The track to follow, after its ``Set.update``; ``None`` for no track.
            dt: Seconds since the last call (``kiln.clock.dt``).

        Returns:
            ``n`` levels, 0 to 1; at most one is above 0.

        Raises:
            TypeError: ``dt`` is not a number.
            ValueError: ``dt`` is negative, NaN or infinite.
        """
        dt = _step(dt)
        hits = track.hits if track is not None else ()
        self.struck = len(hits)
        self._quiet += dt
        if hits:
            if self.index is None or self._quiet >= self.rest:
                self.index = len(hits) - 1
            else:
                self.index += len(hits)
            self.index %= self.n
            self._levels = [0.0] * self.n
            self._levels[self.index] = brightness(track, hits[-1])
            self._quiet = 0.0
        else:
            _fall(self._levels, dt, self.fall)
        self.levels = tuple(self._levels)
        return self.levels


class Slot:
    """A note's pitch picks one of ``n``: the keys a melody plays, low to high.

    The lowest pitch the track has played lights level 0. While its lowest and highest pitch
    are less than ``n`` semitones apart each semitone has a level of its own; once they are
    further apart, the range from the lowest to the highest is shared out over the ``n``
    levels, so a pitch may move to a lower level when a higher note is first heard. Each
    note sets its level to the note's ``brightness`` (a chord lights several; of two notes
    on one level in a frame the brighter counts), and a lit level falls with the time
    constant ``fall``.

    On a track that sends no notes there is no pitch, so each hit found in the audio picks
    its level by how bright the sound is: the track's ``centroid`` at the hit, read as a
    pitch from 0 (all bass) to 127 (all treble), and placed the same way. The range is
    learned afresh when the track starts sending notes, and when it stops being that track
    (it leaves or is renamed in Live), so one track's range never places another's notes.

    Args:
        n: How many levels, 1 or more.
        fall: Seconds a lit level takes to fall to 37 %.

    Attributes:
        levels: The tuple ``update`` last returned.
        struck: The hits the last ``update`` took.

    Raises:
        TypeError: ``n`` is not a whole number, or ``fall`` not a number.
        ValueError: ``n`` is under 1, or ``fall`` is not above 0.

    See also: ``Hold``, ``Step``.
    """

    def __init__(self, n: int, fall: float = 0.3) -> None:
        self.n = _count(n)
        self.fall = _seconds("fall", fall)
        self._range = _Range(self.n)
        self._noted = False  # the range is of pitches (else of the audio's brightness)
        self._levels = [0.0] * self.n
        self.struck = 0
        self.levels: tuple[float, ...] = tuple(self._levels)

    def update(self, track: Track | None, dt: float) -> tuple[float, ...]:
        """Takes the track's notes of this frame and ages the levels by ``dt``.

        Args:
            track: The track to follow, after its ``Set.update``; ``None`` for no track.
            dt: Seconds since the last call (``kiln.clock.dt``).

        Returns:
            ``n`` levels, 0 to 1, the lowest pitch first.

        Raises:
            TypeError: ``dt`` is not a number.
            ValueError: ``dt`` is negative, NaN or infinite.
        """
        dt = _step(dt)
        _fall(self._levels, dt, self.fall)
        noted = track is not None and track.pitch is not None
        if noted != self._noted:  # its first note, or no longer that track: a range of its own
            self._noted = noted
            self._range = _Range(self.n)
        hits = track.hits if track is not None else ()
        self.struck = len(hits)
        if track is None:
            pass
        elif noted and track.notes:
            for note in track.notes:
                self._range.see(float(note.pitch))
            lit: dict[int, float] = {}
            for note in track.notes:
                i = self._range.slot(float(note.pitch))
                lit[i] = max(lit.get(i, 0.0), brightness(track, note.velocity))
            for i, level in lit.items():
                self._levels[i] = level
        elif hits and not noted:
            sound = 127.0 * track.centroid
            self._range.see(sound)
            self._levels[self._range.slot(sound)] = brightness(track, max(hits))
        self.levels = tuple(self._levels)
        return self.levels


class Follow:
    """The track's loudness, against the loudest it has been: a glow on a drone or a pad.

    Levels through the device are small and differ from track to track, so the reactor
    learns each track's peak: 1 is as loud as this track gets, whether that is a level of
    0.1 or 0.8. The peak rises to a louder level at once and comes down slowly (to 37 % in
    45 s), so a quiet passage reads as quiet; it is never under 0.05, so a track that hardly
    sounds does not read as full. The result moves toward that share with the time constant
    ``ease``, up and down, which takes the flicker out of it.

    Args:
        ease: Seconds the result takes to cover 63 % of the way to the track's loudness
            (0.1 follows a bass note's swell; 1 or more gives a slow tide).

    Attributes:
        level: The level ``update`` last returned, 0 to 1.

    Raises:
        TypeError: ``ease`` is not a number.
        ValueError: ``ease`` is not above 0.

    See also: ``Pulse``.
    """

    def __init__(self, ease: float = 0.1) -> None:
        self.ease = _seconds("ease", ease)
        self._peak = _Peak()
        self.level = 0.0

    def update(self, track: Track | None, dt: float) -> float:
        """Reads the track's level and moves toward it for ``dt``.

        Args:
            track: The track to follow, after its ``Set.update``; ``None`` for no track,
                which reads as silence.
            dt: Seconds since the last call (``kiln.clock.dt``).

        Returns:
            The level, 0 to 1.

        Raises:
            TypeError: ``dt`` is not a number.
            ValueError: ``dt`` is negative, NaN or infinite.
        """
        dt = _step(dt)
        target = self._peak.share(track.level, dt) if track is not None else 0.0
        self.level += (target - self.level) * (1.0 - math.exp(-dt / self.ease))
        if target < OUT and self.level < OUT:  # (a track's level falls away without reaching 0)
            self.level = 0.0
        return self.level


class Hold:
    """The notes of a chord stay lit while the track sounds, then let go: a pad.

    Each note lights the level of its pitch, placed as ``Slot`` places it (the lowest pitch
    heard on level 0), at the note's ``brightness``, and the level stays there for as long
    as the track sounds: a note carries no end, so the chord is held until the track's level
    drops under 2 % of the loudest it has been lately (a peak that comes down to 37 % in
    45 s). Then, or when the next chord starts, the levels that are no longer played fall
    with the time constant ``release``. Notes within 0.1 s of a chord's first note are part
    of it; a later note starts the next chord. The track's sound may come up a little after
    its notes, so a chord is held for 0.1 s at least, and for up to 1 s while no sound has
    been heard from it yet; a chord that stays silent that long is let go.

    A track that sends no notes holds nothing: use ``Follow`` for its loudness.

    Args:
        n: How many levels, 1 or more.
        release: Seconds a level takes to fall to 37 % once its note is over.

    Attributes:
        levels: The tuple ``update`` last returned.
        held: The pitches of the chord being held, lowest first (empty when none is).
        struck: The notes the last ``update`` took.

    Raises:
        TypeError: ``n`` is not a whole number, or ``release`` not a number.
        ValueError: ``n`` is under 1, or ``release`` is not above 0.

    See also: ``Slot``, ``Follow``.
    """

    def __init__(self, n: int, release: float = 1.4) -> None:
        self.n = _count(n)
        self.release = _seconds("release", release)
        self._range = _Range(self.n)
        self._peak = _Peak()
        self._levels = [0.0] * self.n
        self._chord: dict[int, float] = {}  # each held pitch to its brightness
        self._since = math.inf  # seconds since the chord's first note
        self._heard = False  # the track has sounded since the chord began
        self._noted = False  # the track sends notes, and the range is its own
        self.struck = 0
        self.held: tuple[int, ...] = ()
        self.levels: tuple[float, ...] = tuple(self._levels)

    def update(self, track: Track | None, dt: float) -> tuple[float, ...]:
        """Takes the track's notes of this frame, and holds or releases the levels for ``dt``.

        Args:
            track: The track to follow, after its ``Set.update``; ``None`` for no track.
            dt: Seconds since the last call (``kiln.clock.dt``).

        Returns:
            ``n`` levels, 0 to 1, the lowest pitch first.

        Raises:
            TypeError: ``dt`` is not a number.
            ValueError: ``dt`` is negative, NaN or infinite.
        """
        dt = _step(dt)
        self._since += dt
        noted = track is not None and track.pitch is not None
        if noted != self._noted:  # its first note, or no longer that track: start afresh
            self._noted = noted
            self._range, self._peak, self._chord = _Range(self.n), _Peak(), {}
        notes = track.notes if track is not None and noted else ()
        self.struck = len(notes)
        if notes and self._since > CHORD:
            self._chord, self._since, self._heard = {}, 0.0, False
        for note in notes:
            self._range.see(float(note.pitch))
            struck = brightness(track, note.velocity)
            self._chord[note.pitch] = max(self._chord.get(note.pitch, 0.0), struck)
        sounding = self._peak.share(track.level, dt) > SOUNDING if track is not None else False
        self._heard = self._heard or sounding
        # Let go once the sound that came has gone, or when none came at all.
        waited = self._since > (CHORD if self._heard else SILENT)
        if self._chord and waited and not sounding:
            self._chord = {}
        _fall(self._levels, dt, self.release)
        lit: dict[int, float] = {}
        for pitch, struck in self._chord.items():
            i = self._range.slot(float(pitch))
            lit[i] = max(lit.get(i, 0.0), struck)
        for i, level in lit.items():
            self._levels[i] = level
        self.held = tuple(sorted(self._chord))
        self.levels = tuple(self._levels)
        return self.levels
