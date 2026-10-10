"""Kiln sound: instruments played from Python, rendered in compiled code.

Needs the optional "sound" extra (``pip install "kiln-gl[sound]"``). Importing
this package loads neither Numba nor PortAudio; the first instrument, the first
``SoundStream.setup`` or the first ``offline.render`` does.
"""

from kiln.sound import offline
from kiln.sound.effects import (
    Bitcrush,
    Chorus,
    Delay,
    Drive,
    Effect,
    Flanger,
    Limiter,
    Master,
    Phaser,
    Reverb,
    master,
)
from kiln.sound.instrument import Instrument, Synth
from kiln.sound.stream import SoundStream

__all__ = [
    "Bitcrush",
    "Chorus",
    "Delay",
    "Drive",
    "Effect",
    "Flanger",
    "Instrument",
    "Limiter",
    "Master",
    "Phaser",
    "Reverb",
    "SoundStream",
    "Synth",
    "master",
    "offline",
]
