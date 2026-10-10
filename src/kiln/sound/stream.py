"""SoundStream: the audio device settings, and the stream that starts by itself."""

import os
import sys

from kiln.sound import _shared

# KILN_AUDIO=offline keeps Kiln from ever opening the audio device: tests and the
# docs render with kiln.sound.offline.render instead.
OFFLINE_ENV = "KILN_AUDIO"

_device: int | str | None = None  # what the last setup asked for


def _offline() -> bool:
    return os.environ.get(OFFLINE_ENV, "").lower() == "offline"


def _loaded_engine():
    """The engine module if a stream was ever opened, else None (and nothing is compiled)."""
    return sys.modules.get("kiln.sound._engine")


def _preload_output() -> None:
    """Starts PortAudio on a thread when an instrument is about to open the device.

    ``Pa_Initialize`` takes 50 to 200 ms (more for Bluetooth devices) and releases
    the GIL, so it overlaps importing Numba and loading the compiled kernel.
    """
    if _offline():
        return
    engine = _loaded_engine()
    if engine is None or engine._pa is None:
        from kiln.sound import _portaudio

        _portaudio.preload()


def _ensure_output() -> None:
    """Opens the default stream when an instrument first needs one.

    Does nothing when a stream is already open (even a stopped one), and nothing
    under ``KILN_AUDIO=offline``.
    """
    if _offline():
        return
    from kiln.sound import _engine

    if not _engine.is_open():
        _engine.open_stream(
            _shared.DEFAULT_SAMPLE_RATE,
            _shared.DEFAULT_BUFFER_SIZE,
            _shared.DEFAULT_OUTPUT_CHANNELS,
            0,
            None,
        )


def set_sound_volume(volume: float) -> None:
    """Sets the master volume of the sound sent to the speakers. Equivalent to ofSoundSetVolume.

    The volume is clamped to 0 (mute) to 1 (full) and applies to every instrument. The
    analysis is taken before it, so muting does not blank ``get_spectrum``,
    ``get_level`` or ``get_waveform``: a sketch can be drawn from sound nobody hears.

    Args:
        volume: 0 to 1.

    Raises:
        ImportError: The "sound" extra is not installed.
    """
    _shared.require_sound_extra()
    from kiln.sound._atomics import publish

    publish(_shared.block, _shared.H_OUT_GAIN, min(max(float(volume), 0.0), 1.0))


def get_sound_volume() -> float:
    """Returns the master volume, 0 to 1. Equivalent to ofSoundGetVolume.

    Returns:
        The volume last set with ``set_sound_volume`` (1.0 at the start).
    """
    return float(_shared.block[_shared.H_OUT_GAIN])


class SoundStream:
    """The audio device stream. Equivalent to ofSoundStream with ofSoundStreamSettings.

    Optional: the first instrument opens the default device with the default
    settings on its own. Call ``setup`` to choose other settings or another
    device. Kiln has one stream: ``setup`` replaces the one already open, and
    every ``SoundStream`` object reports its settings. After ``close``, existing
    instruments are silent until ``setup`` (or a new instrument) opens it again.

    If the device goes away while playing (headphones pulled, a Bluetooth speaker
    switched off), Kiln reopens the stream on its own within about a second, on
    the default device if the one chosen is gone.

    There is no ``audioOut`` callback: sound comes from instruments, which run in
    compiled code on the audio thread, so a busy ``draw()`` never interrupts it.

    Under ``KILN_AUDIO=offline`` nothing opens the device: ``setup`` only
    records the settings, and ``kiln.sound.offline.render`` renders the sound
    into an array with them.

        stream = kiln.SoundStream()
        stream.setup(sample_rate=48000, buffer_size=256)

    Attributes:
        sample_rate: Samples per second, per channel.
        buffer_size: Frames per buffer; smaller is lower latency and more work.
        output_channels: Output channels; every channel gets the same mix.
        input_channels: Input channels (the first one is recorded for analysis).
        device: The device asked for: None (the default), an index, or part of a name.
    """

    @property
    def sample_rate(self) -> int:
        return int(_shared.block[_shared.H_SR])

    @property
    def buffer_size(self) -> int:
        return int(_shared.block[_shared.H_BUFFER])

    @property
    def output_channels(self) -> int:
        return int(_shared.block[_shared.H_OUT_CH])

    @property
    def input_channels(self) -> int:
        return int(_shared.block[_shared.H_IN_CH])

    @property
    def device(self) -> int | str | None:
        return _device

    def setup(
        self,
        sample_rate: int = 48000,
        buffer_size: int = 256,
        output_channels: int = 2,
        input_channels: int = 0,
        device: int | str | None = None,
    ) -> None:
        """Opens the audio device and starts the stream. Equivalent to ofSoundStream::setup.

        Args:
            sample_rate: Samples per second, per channel.
            buffer_size: Frames per buffer, 1 to 4096. 256 frames at 48 kHz is 5.3 ms.
            output_channels: Output channels, at least 1.
            input_channels: Input channels; 0 opens no input.
            device: None for the default device, a PortAudio device index, or part of
                a device name (case-insensitive).

        Raises:
            ImportError: The "sound" extra is not installed.
            ValueError: A setting is out of range, or no device matches ``device``.
            RuntimeError: PortAudio could not open the stream.
        """
        _shared.require_sound_extra()
        settings = (int(sample_rate), int(buffer_size), int(output_channels), int(input_channels))
        if _offline():
            _shared.check_settings(*settings[1:])
            block = _shared.block
            block[_shared.H_SR], block[_shared.H_BUFFER] = settings[0], settings[1]
            block[_shared.H_OUT_CH], block[_shared.H_IN_CH] = settings[2], settings[3]
        else:
            from kiln.sound import _engine

            _engine.open_stream(*settings, device)
        global _device
        _device = device

    def start(self) -> None:
        """Starts the stream again after ``stop``. Equivalent to ofSoundStream::start."""
        engine = _loaded_engine()
        if engine is not None:
            engine.start()

    def stop(self) -> None:
        """Pauses the stream; ``start`` resumes it. Equivalent to ofSoundStream::stop."""
        engine = _loaded_engine()
        if engine is not None:
            engine.stop()

    def close(self) -> None:
        """Stops and closes the stream. Equivalent to ofSoundStream::close.

        The next instrument created opens the default stream again.
        """
        engine = _loaded_engine()
        if engine is not None:
            engine.close()
