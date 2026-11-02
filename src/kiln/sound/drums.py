"""Drums: one instrument per drum, after the Roland TR-808 and TR-909.

Each class is an ``Instrument`` you ``hit``. The sound is synthesised, not
sampled, the way the analog drum machines make it (``kiln.sound.dsp.drums`` has
the recipes and their sources: Gordon Reid's *Synth Secrets*, and Werner, Abel and
Smith's TR-808 models).
"""

from kiln.sound import _shared
from kiln.sound._shared import (
    D_CHOKE,
    D_CLICK,
    D_DECAY,
    D_DRIVE,
    D_DROP,
    D_DROP_TIME,
    D_SNAPPY,
    D_TONE,
    D_TUNE,
    KIND_CLAP,
    KIND_COWBELL,
    KIND_CYMBAL,
    KIND_HIHAT,
    KIND_KICK,
    KIND_RIMSHOT,
    KIND_SNARE,
    KIND_TOM,
    P_CTRL,
)
from kiln.sound.instrument import Instrument, _Control


def _tune(default: float, low: float, high: float, doc: str) -> _Control:
    return _Control(P_CTRL + D_TUNE, default, low, high, doc)


def _decay(default: float, low: float, high: float) -> _Control:
    return _Control(P_CTRL + D_DECAY, default, low, high, "Decay to -60 dB, seconds.")


def _tone(default: float, doc: str) -> _Control:
    return _Control(P_CTRL + D_TONE, default, 0.0, 1.0, doc)


class _Drum(Instrument):
    """What every drum shares: ``hit``, one-shot voices, and a polyphony of 1."""

    _CHOKE = 0  # choke group; 0 is none
    tune: _Control  # each drum's pitch control
    _ONE_SHOT = True  # the Sequencer sends no note_off

    def __init__(self, polyphony: int = 1) -> None:
        super().__init__(polyphony)
        _shared.block[_shared.param(self._slot, P_CTRL + D_CHOKE)] = self._CHOKE

    def hit(self, velocity: float = 1.0) -> None:
        """Strikes the drum. The same as ``note_on(self.tune, velocity)``.

        A drum machine's trigger; ``note_on(freq, velocity)`` plays the
        drum at another pitch, as a tom melody would. A hit rings out on its own:
        ``note_off`` does nothing to it. Velocity is the accent: a harder hit is
        louder and brighter.

        Args:
            velocity: How hard, 0 to 1 (clamped).
        """
        self.note_on(self.tune, velocity)


class Kick(_Drum):
    """A bass drum: a pinged resonator with a falling pitch, a click and optional drive.

    The TR-808 bass drum as Werner, Abel and Smith model it (DAFx 2014): an impulse
    rings a resonator whose pitch falls from ``tune * drop`` to ``tune`` over
    ``drop_time``, with the trigger's click through a tone low-pass. A deep, fast
    drop with ``drive`` is the TR-909's punch; a long ``decay`` with little drop is
    the 808's boom (Reid, *Synth Secrets* 34).

        kick = kiln.Kick()
        kick.decay = 1.2        # a long, booming tail
        kick.hit()

    Args:
        polyphony: Hits that ring at once (default 1: a new hit chokes the last).

    Attributes:
        tune: Pitch the drop lands on, Hz, 20 to 200 (default 50).
        decay: Time for the body to fall 60 dB, seconds, 0.05 to 4 (default 0.5).
        drop: Starting pitch as a multiple of ``tune``, 1 to 8 (default 3).
        drop_time: How long the pitch takes to land on ``tune``, seconds, 0 to 0.5
            (default 0.06).
        click: Level of the attack click, 0 to 1 (default 0.3).
        tone: Brightness of the click, 0 to 1 (default 0.5).
        drive: Saturation, 0 to 1 (default 0): the 909's punch.
        volume: Output level, 0 to 1 (default 0.5).

    See also: ``Snare``, ``HiHat``, ``Sequencer``.
    """

    _KIND = KIND_KICK

    tune = _tune(50.0, 20.0, 200.0, "Pitch the drop lands on, Hz.")
    decay = _decay(0.5, 0.05, 4.0)
    drop = _Control(P_CTRL + D_DROP, 3.0, 1.0, 8.0, "Starting pitch, times tune.")
    drop_time = _Control(P_CTRL + D_DROP_TIME, 0.06, 0.0, 0.5, "Pitch drop time, seconds.")
    click = _Control(P_CTRL + D_CLICK, 0.3, 0.0, 1.0, "Attack click level.")
    tone = _tone(0.5, "Click brightness.")
    drive = _Control(P_CTRL + D_DRIVE, 0.0, 0.0, 1.0, "Saturation.")


class Snare(_Drum):
    """A snare drum: two pinged membrane modes and high-passed noise for the wires.

    The TR-808 snare (Reid, *Synth Secrets* 35): two resonators, at ``tune``
    and about 1.83 times it, give the drum's body, and high-passed white noise
    gives the snappy wires, which ring a little longer.

    Args:
        polyphony: Hits that ring at once (default 1).

    Attributes:
        tune: The lower membrane mode, Hz, 80 to 400 (default 180).
        decay: Time for the body to fall 60 dB, seconds, 0.05 to 1 (default 0.2); the
            wires take 1.5 times as long.
        tone: Brightness: the upper mode's level and the wires' high-pass, 0 to 1
            (default 0.5).
        snappy: Level of the wires, 0 to 1 (default 0.6).
        volume: Output level, 0 to 1 (default 0.5).

    See also: ``Kick``, ``Clap``, ``Sequencer``.
    """

    _KIND = KIND_SNARE

    tune = _tune(180.0, 80.0, 400.0, "Lower membrane mode, Hz.")
    decay = _decay(0.2, 0.05, 1.0)
    tone = _tone(0.5, "Brightness.")
    snappy = _Control(P_CTRL + D_SNAPPY, 0.6, 0.0, 1.0, "Level of the snare wires.")


class Clap(_Drum):
    """A hand clap: band-passed noise that strikes four times, about 10 ms apart.

    The TR-808 clap (Reid, *Synth Secrets* 36): several hands never clap at once,
    so the noise's envelope restarts three times, about 10 ms apart, and the last
    strike rings out as the room.

    Args:
        polyphony: Hits that ring at once (default 1).

    Attributes:
        tune: Centre of the noise band, Hz, 400 to 4000 (default 1100).
        decay: Time for the tail to fall 60 dB, seconds, 0.05 to 2 (default 0.3).
        tone: How much bright, unfiltered noise is mixed in, 0 to 1 (default 0.3).
        volume: Output level, 0 to 1 (default 0.5).

    See also: ``Snare``, ``Rimshot``, ``Sequencer``.
    """

    _KIND = KIND_CLAP

    tune = _tune(1100.0, 400.0, 4000.0, "Centre of the noise band, Hz.")
    decay = _decay(0.3, 0.05, 2.0)
    tone = _tone(0.3, "Bright noise.")


class HiHat(_Drum):
    """A hi-hat: the TR-808's six inharmonic square waves, band-passed and high-passed.

    Six square waves at the 808's metallic frequencies (205.3 to 800 Hz, scaled
    by ``tune``) through a band-pass near 9 kHz and a high-pass (Werner, Abel and
    Smith, ICMC 2014; Reid, *Synth Secrets* 37). A closed hat is short and an
    open one rings; every hi-hat is in one choke group, so a closed hat cuts a
    ringing open one short, as on the machine.

        closed = kiln.HiHat()
        opened = kiln.HiHat(open=True)
        opened.hit()
        closed.hit()            # chokes the open hat

    Args:
        open: An open hat (rings, default decay 0.5 s) or a closed one (0.07 s).
        polyphony: Hits that ring at once (default 1).

    Attributes:
        tune: The lowest square's frequency, Hz, 100 to 600 (default 205.3).
        decay: Time to fall 60 dB, seconds, 0.02 to 3 (default 0.07, or 0.5 when open).
        tone: Brightness: moves the band, 0 to 1 (default 0.5).
        open: Whether it is an open hat (read-only).
        volume: Output level, 0 to 1 (default 0.5).

    See also: ``Kick``, ``Cymbal``, ``Sequencer``.
    """

    _KIND = KIND_HIHAT
    _CHOKE = 1

    tune = _tune(205.3, 100.0, 600.0, "Lowest square of the metallic bank, Hz.")
    decay = _decay(0.07, 0.02, 3.0)
    tone = _tone(0.5, "Brightness.")

    def __init__(self, open: bool = False, polyphony: int = 1) -> None:  # noqa: A002
        super().__init__(polyphony)
        self._open = bool(open)
        if self._open:
            self.decay = 0.5

    @property
    def open(self) -> bool:
        """Whether this is an open hat."""
        return self._open


class Tom(_Drum):
    """A tom: a pinged resonator with a small pitch drop, a click and a little noise.

    The TR-808 toms (Reid, *Synth Secrets* 34): the kick's recipe, higher and
    shorter, with some noise for the skin. Toms are made to be played at pitches:
    ``note_on(freq)`` plays a hit at ``freq``.

    Args:
        polyphony: Hits that ring at once (default 1).

    Attributes:
        tune: Pitch the drop lands on, Hz, 40 to 500 (default 110).
        decay: Time to fall 60 dB, seconds, 0.05 to 2 (default 0.35).
        drop: Starting pitch as a multiple of ``tune``, 1 to 4 (default 1.4).
        drop_time: How long the pitch takes to land, seconds, 0 to 0.5 (default 0.12).
        tone: Level of the noise, 0 to 1 (default 0.3).
        click: Level of the attack click, 0 to 1 (default 0.2).
        volume: Output level, 0 to 1 (default 0.5).

    See also: ``Kick``, ``Snare``, ``Sequencer``.
    """

    _KIND = KIND_TOM

    tune = _tune(110.0, 40.0, 500.0, "Pitch the drop lands on, Hz.")
    decay = _decay(0.35, 0.05, 2.0)
    drop = _Control(P_CTRL + D_DROP, 1.4, 1.0, 4.0, "Starting pitch, times tune.")
    drop_time = _Control(P_CTRL + D_DROP_TIME, 0.12, 0.0, 0.5, "Pitch drop time, seconds.")
    tone = _tone(0.3, "Noise level.")
    click = _Control(P_CTRL + D_CLICK, 0.2, 0.0, 1.0, "Attack click level.")


class Rimshot(_Drum):
    """A rimshot: two short pinged resonators, a click, a high-pass and drive.

    After the TR-808 rim shot (Reid, *Synth Secrets* 35): a hard, woody knock.

    Args:
        polyphony: Hits that ring at once (default 1).

    Attributes:
        tune: The lower resonator, Hz, 200 to 1500 (default 480); the upper one is 3.6
            times it.
        decay: Time to fall 60 dB, seconds, 0.01 to 0.3 (default 0.04).
        tone: Level of the upper resonator, 0 to 1 (default 0.5).
        drive: Saturation, 0 to 1 (default 0.4).
        volume: Output level, 0 to 1 (default 0.5).

    See also: ``Snare``, ``Clap``, ``Sequencer``.
    """

    _KIND = KIND_RIMSHOT

    tune = _tune(480.0, 200.0, 1500.0, "Lower resonator, Hz.")
    decay = _decay(0.04, 0.01, 0.3)
    tone = _tone(0.5, "Upper resonator level.")
    drive = _Control(P_CTRL + D_DRIVE, 0.4, 0.0, 1.0, "Saturation.")


class Cowbell(_Drum):
    """A cowbell: two square waves a fifth-ish apart, band-passed, struck and ringing.

    The TR-808 cowbell (Reid, *Synth Secrets* 37): squares at 540 and 800 Hz through
    a band-pass, with a sharp strike that falls to a longer ring.

    Args:
        polyphony: Hits that ring at once (default 1).

    Attributes:
        tune: The lower square, Hz, 200 to 1500 (default 540).
        decay: Time for the ring to fall 60 dB, seconds, 0.05 to 2 (default 0.3).
        tone: Brightness: moves the band up, 0 to 1 (default 0.5).
        volume: Output level, 0 to 1 (default 0.5).

    See also: ``HiHat``, ``Rimshot``, ``Sequencer``.
    """

    _KIND = KIND_COWBELL

    tune = _tune(540.0, 200.0, 1500.0, "Lower square, Hz.")
    decay = _decay(0.3, 0.05, 2.0)
    tone = _tone(0.5, "Brightness.")


class Cymbal(_Drum):
    """A cymbal: the 808 metallic bank in two bands, the low one dying first.

    Werner, Abel and Smith's TR-808 cymbal (ICMC 2014): the hi-hat's six
    squares, split into a band near 3.5 kHz with a short envelope and one near
    8.5 kHz that shimmers for the whole ``decay``.

    Args:
        polyphony: Hits that ring at once (default 1).

    Attributes:
        tune: The lowest square's frequency, Hz, 100 to 600 (default 205.3).
        decay: Time for the shimmer to fall 60 dB, seconds, 0.2 to 6 (default 1.6).
        tone: How much of the high band, 0 to 1 (default 0.6).
        volume: Output level, 0 to 1 (default 0.5).

    See also: ``HiHat``, ``Snare``, ``Sequencer``.
    """

    _KIND = KIND_CYMBAL

    tune = _tune(205.3, 100.0, 600.0, "Lowest square of the metallic bank, Hz.")
    decay = _decay(1.6, 0.2, 6.0)
    tone = _tone(0.6, "High band share.")
