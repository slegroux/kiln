"""SoundStream: the audio device settings, and the stream that starts by itself."""

import os
import sys
from dataclasses import dataclass

from kiln.sound import _shared

# KILN_AUDIO=offline keeps Kiln from ever opening the audio device: tests and the
# docs render with kiln.sound.offline.render instead.
OFFLINE_ENV = "KILN_AUDIO"

_device: int | str | None = None  # what the last open asked for


@dataclass(frozen=True)
class StreamStats:
    """What the audio thread has counted, as of ``SoundStream.stats``.

    ``underruns`` and ``buffers`` start again at 0 whenever the stream opens (a device
    reopened after a loss too) or starts; the other three count since Kiln was imported.

    Attributes:
        underruns: Buffers PortAudio reported late. macOS reports none: compare
            ``buffers`` with the time that passed instead.
        steals: Held notes released, or voices reused, to make room for a new note.
        budget_fades: Voices faded out to keep the sounding voices within the budget.
        queue_dropped: Notes dropped because the queue was full while the audio thread
            was behind, such as a device being reopened.
        buffers: Buffers rendered.
    """

    underruns: int
    steals: int
    budget_fades: int
    queue_dropped: int
    buffers: int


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

    Only while no stream was asked for (none opened since the last ``close``): a stream
    that is stopped, given up in its stop, or being reopened after a device loss keeps
    its settings. Nothing under ``KILN_AUDIO=offline``.
    """
    if _offline():
        return
    from kiln.sound import _engine

    if _engine._settings is not None:  # the common case, decided without waiting
        return
    with _engine._op_lock:  # every change to the settings holds it
        if _engine._settings is None:
            _engine.open_stream(
                _shared.DEFAULT_SAMPLE_RATE,
                _shared.DEFAULT_BUFFER_SIZE,
                _shared.DEFAULT_OUTPUT_CHANNELS,
                0,
                None,
            )


class SoundStream:
    """The audio device stream.

    Optional: the first instrument opens the default device with the default
    settings on its own. Call ``open`` to choose other settings or another
    device. Kiln has one stream: ``open`` replaces the one already open, and
    every ``SoundStream`` object reports its settings. After ``close``, existing
    instruments are silent until ``open`` (or a new instrument) opens it again.

    If the device goes away while playing (headphones pulled, a Bluetooth speaker
    switched off), Kiln reopens the stream on its own within about a second, on
    the default device if the one chosen is gone.

    There is no Python audio callback: sound comes from instruments, which run in
    compiled code on the audio thread, so a busy ``draw()`` never interrupts it.

    Under ``KILN_AUDIO=offline`` nothing opens the device: ``open`` only
    records the settings, and ``kiln.sound.offline.render`` renders the sound
    into an array with them.

        stream = kiln.SoundStream()
        stream.open(sample_rate=48000, buffer_size=256)

    Attributes:
        sample_rate: Samples per second, per channel.
        buffer_size: Frames per buffer; smaller is lower latency and more work.
        output_channels: Output channels; the mix's left and right go to channels 0 and 1,
            and any further channels are silent. On a mono device, 1: the mix's (L + R) / 2.
        input_channels: Input channels (the first one is recorded for analysis).
        device: The device asked for: None (the default), an index, or part of a name.
        stats: The audio thread's counters (``StreamStats``): underruns, steals, budget
            fades, dropped notes and buffers rendered.

    See also: ``Instrument``, ``Master``, ``kiln.mic``.
    """

    @property
    def sample_rate(self) -> int:
        """Samples per second, per channel."""
        return int(_shared.block[_shared.H_SR])

    @property
    def buffer_size(self) -> int:
        """Frames per buffer; smaller is lower latency and more work."""
        return int(_shared.block[_shared.H_BUFFER])

    @property
    def output_channels(self) -> int:
        """Output channels; the mix's left and right go to channels 0 and 1, and any further
        channels are silent. On a mono device, 1: the mix's (L + R) / 2."""
        return int(_shared.block[_shared.H_OUT_CH])

    @property
    def input_channels(self) -> int:
        """Input channels (the first one is recorded for analysis)."""
        return int(_shared.block[_shared.H_IN_CH])

    @property
    def device(self) -> int | str | None:
        """The device asked for: None (the default), an index, or part of a name."""
        return _device

    @property
    def stats(self) -> StreamStats:
        block = _shared.block
        return StreamStats(
            underruns=int(block[_shared.H_UNDERFLOWS]),
            steals=int(block[_shared.H_STEALS]),
            budget_fades=int(block[_shared.H_BUDGET_FADES]),
            queue_dropped=int(block[_shared.H_QUEUE_DROPPED]),
            buffers=int(block[_shared.H_CALLS]),
        )

    def open(
        self,
        sample_rate: int = 48000,
        buffer_size: int = 256,
        output_channels: int = 2,
        input_channels: int = 0,
        device: int | str | None = None,
    ) -> None:
        """Opens the audio device and starts the stream.

        Args:
            sample_rate: Samples per second, per channel.
            buffer_size: Frames per buffer, 1 to 4096. 256 frames at 48 kHz is 5.3 ms.
            output_channels: Output channels, at least 1. A device with fewer opens with
                its own count instead (one notice line); a mono one plays (L + R) / 2.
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
            _shared.check_settings(*settings)
            _shared.apply_settings(*settings)
        else:
            from kiln.sound import _engine

            _engine.open_stream(*settings, device)
        global _device
        _device = device

    def start(self) -> None:
        """Starts the stream again after ``stop``."""
        engine = _loaded_engine()
        if engine is not None:
            engine.start()

    def stop(self) -> None:
        """Pauses the stream; ``start`` resumes it."""
        engine = _loaded_engine()
        if engine is not None:
            engine.stop()

    def close(self) -> None:
        """Stops and closes the stream.

        The next instrument created opens the default stream again.
        """
        engine = _loaded_engine()
        if engine is not None:
            engine.close()
