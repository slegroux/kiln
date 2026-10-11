"""Kiln sound: instruments played from Python, rendered in compiled code.

Needs the optional "sound" extra (``pip install "kiln-gl[sound]"``). Importing
this package loads neither Numba nor PortAudio; the first instrument, the first
``SoundStream.setup`` or the first ``offline.render`` does.
"""

from kiln.sound import offline
from kiln.sound.drums import Clap, Cowbell, Cymbal, HiHat, Kick, Rimshot, Snare, Tom
from kiln.sound.instrument import Instrument, Synth
from kiln.sound.sequencer import Sequencer
from kiln.sound.stream import SoundStream

__all__ = [
    "Clap",
    "Cowbell",
    "Cymbal",
    "HiHat",
    "Instrument",
    "Kick",
    "Rimshot",
    "Sequencer",
    "Snare",
    "SoundStream",
    "Synth",
    "Tom",
    "offline",
]
