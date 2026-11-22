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

__all__ = ["Pulse", "brightness"]

#: The brightness of the softest note (velocity 1 of 127): dim, never out.
SOFTEST = 0.35
#: The exponent a note's velocity is raised to, below 1 so that soft notes are lifted.
VELOCITY_CURVE = 0.7
#: The brightness of the weakest hit found in a track's audio.
WEAKEST = 0.7
#: A falling level under this reads 0, so a sketch can skip drawing what is out.
OUT = 0.001


def _seconds(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} is a time in seconds, got {value!r}")
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} is a time in seconds above 0, got {value!r}")
    return float(value)


def _step(dt: float) -> float:
    if isinstance(dt, bool) or not isinstance(dt, numbers.Real):
        raise TypeError(f"dt is a duration in seconds (pass kiln.clock.dt), got {dt!r}")
    if not (math.isfinite(dt) and dt >= 0):
        raise ValueError(f"dt is a duration in seconds (pass kiln.clock.dt), got {dt!r}")
    return float(dt)


def brightness(track: Track | None, strength: float) -> float:
    """How bright a hit of ``track`` lights what it plays, 0 to 1.

    On a track that sends notes the strength is the note's velocity, and the brightness is
    ``0.35 + 0.65 * velocity ** 0.7``: the softest note is dim and never out, velocity 0.5
    reads 0.75 and full velocity 1. On any other track the strength is that of a hit found
    in the audio, which says less about how hard it was played, so the brightness stays
    high: ``0.7 + 0.3 * strength``.

    Args:
        track: The track the hit came from; ``None`` is read as a track without notes.
        strength: One entry of ``track.hits``, 0 to 1 (values outside are clamped).

    Returns:
        The brightness, 0.35 to 1 for a note and 0.7 to 1 for a hit found in the audio.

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
