"""Sound files: load a WAV or FLAC once, then play it as often as you like."""

import math
from pathlib import Path

import numpy as np

from kiln.sound import _shared
from kiln.sound._shared import (
    EV_NOTE_OFF,
    H_EV_READ,
    H_SR,
    KIND_SAMPLE,
    MAX_VOICES,
    P_CTRL,
    PARAM_OFF,
    SM_CHANNELS,
    SM_FRAMES,
    SM_LOOP,
    SM_OFFSET,
    SM_PAIR,
    SM_PAIR_GEN,
    SM_PAN,
    SM_RATE,
    SM_SPEED,
    SOUNDING_PER_INSTRUMENT,
    V_ACTIVE,
    V_GATE,
    V_GEN,
    V_INSTR,
    VOICE_OFF,
    VOICE_W,
)
from kiln.sound.instrument import Instrument, _Control

# The resampler's half-width, in input frames at the output's band: a Kaiser-windowed sinc.
_TAPS = 16
_KAISER_BETA = 8.6  # about -90 dB of stopband
_CHUNK = 8192  # output frames resampled at once (bounds the temporary arrays)


class _Voices(Instrument):
    """A Sample's instrument: one voice per ``play``. Not public.

    A stereo Sample has two, panned hard left and right; the first plays the notes and
    sends its right channel to the second's bus (``SM_PAIR``).
    """

    _KIND = KIND_SAMPLE

    speed = _Control(P_CTRL + SM_SPEED, 1.0, 1.0 / 16.0, 16.0, "Playback speed.")
    balance = _Control(P_CTRL + SM_PAN, 0.0, -1.0, 1.0, "A stereo file's balance.")
    loop = _Control(P_CTRL + SM_LOOP, 0.0, 0.0, 1.0, "1: wrap at the end.")


class Sample:
    """A sound file in memory, played from Python while compiled code makes the sound.

    ``Sample.load`` reads a WAV or FLAC file (any format the ``soundfile`` package reads)
    into Kiln's sample pool, once. Each ``play()`` then starts the file from its
    beginning, and plays overlap: hit a drum sample on every beat, however long it rings.

        kick = kiln.Sample.load("kick.wav")
        kick.play()

        pad = kiln.Sample.load("pad.flac", loop=True)
        pad.volume = 0.5
        pad.speed = 0.8        # slower and lower
        pad.pan = -0.3         # a little to the left
        pad.play()
        pad.stop()             # every play of it fades out within 5 ms

    Volume, speed and pan glide over about 5 ms, so changing them every frame never
    clicks, and they apply to the plays already sounding. At volume 1, speed 1 and the
    centre, a play is the file sample for sample. A sample plays for as long as the
    object exists: when the last reference goes, its sound stops.

    Loading converts the file to 32-bit floats at the stream's sample rate, so playing
    it costs a few operations per sample. The pool holds 32 MB (about 87 seconds of
    stereo at 48 kHz) for every Sample together; it is set aside by the first load.
    Up to 16 plays of one Sample sound at once: one more fades the oldest out.

    Attributes:
        volume: Output level, 0 to 1 (default 1: as recorded).
        speed: Playback speed, 1/16 to 16 (default 1). 2 plays an octave up in half
            the time, 0.5 an octave down in twice the time.
        pan: Stereo position, -1 (left) to 1 (right), default 0 (centre). A stereo
            file keeps its own stereo image at the centre; pan turns one channel down
            as it moves the other way (equal power).
        loop: Whether a play starts over at the end of the file instead of stopping
            (default False). Changing it applies to the plays already sounding.
    """

    def __init__(self) -> None:
        raise TypeError('load a sound file with kiln.Sample.load("file.wav")')

    @classmethod
    def load(cls, path: str | Path, loop: bool = False) -> "Sample":
        """Reads a sound file into memory, ready to play.

        Creating the first Sample starts the sound engine, as the first instrument does.

        Args:
            path: A WAV or FLAC file (or another format the ``soundfile`` package reads),
                mono or stereo, at any sample rate.
            loop: Whether each play starts over at the end of the file (see ``loop``).

        Returns:
            The Sample, silent until ``play()``.

        Raises:
            FileNotFoundError: There is no file at ``path``.
            ValueError: The file has more than two channels or no frames, or it does
                not fit in the free part of the sample pool (the message gives the sizes).
            ImportError: The "sound" extra is not installed.
        """
        sample = cls.__new__(cls)
        sample._load(Path(path), loop)
        return sample

    def _load(self, path: Path, loop: bool) -> None:
        self._run = None  # (offset, length) in the pool, once it holds the file
        _shared.require_sound_extra()
        try:
            import soundfile
        except ImportError as error:
            raise ImportError(_shared.EXTRA_MESSAGE) from error
        if not path.is_file():
            raise FileNotFoundError(f"no sound file at {path}")
        audio, file_rate = soundfile.read(str(path), dtype="float32", always_2d=True)
        frames, channels = audio.shape
        if channels > 2 or frames == 0:
            raise ValueError(
                f"{path.name} has {channels} channels and {frames} frames: Kiln plays"
                " mono and stereo files with at least one frame"
            )
        self._duration = frames / file_rate
        self._voices = _Voices(polyphony=SOUNDING_PER_INSTRUMENT)  # opens the stream
        rate = float(_shared.block[H_SR])
        audio = _resample(audio, float(file_rate), rate)
        frames = len(audio)
        length = frames * channels
        offset = _shared.alloc_sample(length, path.name)
        assert _shared.pool is not None  # alloc_sample made it
        _shared.pool[offset : offset + length] = audio.reshape(-1)
        self._run = (offset, length)
        self._right = None
        voices = self._voices
        slot = voices._slot
        block = _shared.block
        for index, value in (
            (SM_OFFSET, offset),
            (SM_FRAMES, frames),
            (SM_CHANNELS, channels),
            (SM_RATE, rate),
        ):
            block[_shared.param(slot, P_CTRL + index)] = value
        if channels == 2:
            self._right = _Voices(polyphony=1)  # takes the right channel; never plays
            voices.pan, self._right.pan = -1.0, 1.0
            block[_shared.param(slot, P_CTRL + SM_PAIR)] = self._right._slot
            block[_shared.param(slot, P_CTRL + SM_PAIR_GEN)] = self._right._gen
        voices.volume = 1.0
        voices.loop = float(bool(loop))
        self._pan = 0.0
        self._last_play = 0.0  # event ids (queue index + 1) of the latest play and stop
        self._last_stop = 0.0

    def play(self) -> None:
        """Plays the file from its start, over any plays still sounding."""
        self._last_play = self._voices._note_on_at(0.0, 440.0, 1.0)

    def stop(self) -> None:
        """Stops every play of this Sample; each fades out within 5 ms."""
        self._last_stop = self._voices._push(EV_NOTE_OFF, 0.0, 0.0, 0.0)

    @property
    def playing(self) -> bool:
        """True while a play of this Sample sounds (from ``play()`` until its end or ``stop()``)."""
        if self._last_stop > self._last_play:
            return False
        if _shared.block[H_EV_READ] < self._last_play:
            return True  # the audio thread has not started it yet
        slot, gen = self._voices._slot, self._voices._gen
        block = _shared.block
        voices = block[VOICE_OFF:PARAM_OFF].reshape(MAX_VOICES, VOICE_W)
        mine = (
            (voices[:, V_ACTIVE] != 0.0)
            & (voices[:, V_GATE] > 0.0)
            & (voices[:, V_INSTR] == slot)
            & (voices[:, V_GEN] == gen)
        )
        return bool(mine.any())

    @property
    def duration(self) -> float:
        """The file's length, seconds (at speed 1)."""
        return self._duration

    @property
    def volume(self) -> float:
        """Output level, 0 to 1 (default 1: as recorded)."""
        return self._voices.volume

    @volume.setter
    def volume(self, value: float) -> None:
        self._voices.volume = value

    @property
    def speed(self) -> float:
        """Playback speed, 1/16 to 16 (default 1); 2 is an octave up, in half the time."""
        return self._voices.speed

    @speed.setter
    def speed(self, value: float) -> None:
        self._voices.speed = value

    @property
    def pan(self) -> float:
        """Stereo position, -1 (left) to 1 (right), default 0 (centre)."""
        return self._pan

    @pan.setter
    def pan(self, value: float) -> None:
        value = _shared.clamped(value, -1.0, 1.0, "pan")
        if self._right is None:
            self._voices.pan = value  # a mono file pans on its bus
        else:
            self._voices.balance = value
        self._pan = value

    @property
    def loop(self) -> bool:
        """Whether each play starts over at the end of the file."""
        return self._voices.loop != 0.0

    @loop.setter
    def loop(self, value: bool) -> None:
        self._voices.loop = float(bool(value))

    def __del__(self) -> None:
        run = getattr(self, "_run", None)
        if run is not None and _shared is not None:  # None at interpreter exit
            self._run = None
            _shared.release_sample(*run)


def _resample(audio: np.ndarray, source: float, target: float) -> np.ndarray:
    """``audio`` (frames, channels) from ``source`` Hz to ``target`` Hz, as float32.

    A Kaiser-windowed sinc at the lower of the two rates' bands (so a rate going down
    filters out what the new rate cannot hold), done once at load. The length becomes
    ``round(frames * target / source)``.
    """
    if source == target:
        return audio
    frames, channels = audio.shape
    out_frames = max(1, int(round(frames * target / source)))
    step = source / target  # input frames per output frame
    band = min(1.0, target / source)  # the passband, as a fraction of the input's Nyquist
    half = int(math.ceil(_TAPS / band))
    taps = np.arange(-half + 1, half + 1)
    out = np.empty((out_frames, channels), dtype=np.float32)
    norm = np.i0(_KAISER_BETA)
    for start in range(0, out_frames, _CHUNK):
        t = np.arange(start, min(start + _CHUNK, out_frames)) * step
        index = np.floor(t).astype(np.int64)[:, None] + taps
        distance = t[:, None] - index
        edge = np.clip(1.0 - (distance / half) ** 2, 0.0, 1.0)
        weight = band * np.sinc(band * distance) * np.i0(_KAISER_BETA * np.sqrt(edge)) / norm
        weight[(index < 0) | (index >= frames)] = 0.0
        frames_read = audio[np.clip(index, 0, frames - 1)]  # (chunk, taps, channels)
        out[start : start + len(t)] = np.einsum("ij,ijc->ic", weight, frames_read)
    return out
