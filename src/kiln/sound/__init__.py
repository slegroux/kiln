"""Kiln sound: instruments played from Python, rendered in compiled code.

Needs the optional "sound" extra (``pip install "kiln-gl[sound]"``). Importing
this package loads neither Numba nor PortAudio; the first instrument, the first
``SoundStream.open`` or the first ``offline.render`` does.
"""

from kiln.sound import offline
from kiln.sound.drums import Clap, Cowbell, Cymbal, HiHat, Kick, Rimshot, Snare, Tom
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
    mic,
)
from kiln.sound.instrument import Instrument, Pluck, Sfx, Synth
from kiln.sound.player import Sample
from kiln.sound.presets import PRESETS
from kiln.sound.sequencer import Hit, Sequencer, note_to_freq
from kiln.sound.stream import SoundStream

__all__ = [
    "PRESETS",
    "Bitcrush",
    "Chorus",
    "Clap",
    "Cowbell",
    "Cymbal",
    "Delay",
    "Drive",
    "Effect",
    "Flanger",
    "HiHat",
    "Hit",
    "Instrument",
    "Kick",
    "Limiter",
    "Master",
    "Phaser",
    "Pluck",
    "Reverb",
    "Rimshot",
    "Sample",
    "Sequencer",
    "Sfx",
    "Snare",
    "SoundStream",
    "Synth",
    "Tom",
    "master",
    "mic",
    "note_to_freq",
    "offline",
]
