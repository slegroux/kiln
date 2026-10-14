"""Offline rendering: the real-time kernel, run from Python with no audio device."""

import sys
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np

from kiln.sound import _shared, effects
from kiln.sound._shared import H_BUFFER, H_FRAMES, H_IN_CH, H_OUT_CH, H_SR


def render(seconds: float) -> np.ndarray:
    """Renders the next ``seconds`` of sound from every instrument, without a device.

    Runs the same compiled kernel as the audio
    device, buffer by buffer at the stream's buffer size, so the result is what
    the speaker would play. Time moves on with each call: play a note, render,
    change a control, render again. A running ``Sequencer`` plays along, scheduled
    before every buffer. Used by the tests and the docs, where
    ``KILN_AUDIO=offline`` keeps instruments from opening the device.

        synth = kiln.Synth()
        synth.note_on(220)
        audio = kiln.sound.offline.render(1.0)   # (48000, 2) float32

    Args:
        seconds: How much sound to render.

    Returns:
        A ``(frames, channels)`` float32 array, with the stream's sample rate
        and output channels (48000 Hz and 2 unless ``SoundStream.open`` chose
        others).

    Raises:
        ImportError: The "sound" extra is not installed.
        RuntimeError: A device stream is running; it would render at the same time.
            Or the compiled kernel is stale: it was built for other sources.
    """
    _shared.require_sound_extra()
    engine = sys.modules.get("kiln.sound._engine")
    if engine is not None and engine.is_running():
        raise RuntimeError(
            "the audio device is running; close it (SoundStream.close) before rendering offline"
        )
    from kiln.sound._kernel import mix

    block = _shared.block
    sr = block[H_SR]
    buffer = int(block[H_BUFFER])
    channels = int(block[H_OUT_CH])
    in_channels = int(block[H_IN_CH])
    total = int(round(seconds * sr))
    out = np.zeros((total, channels), dtype=np.float32)
    flat = out.reshape(-1)
    silence = np.zeros(buffer * in_channels, dtype=np.float32)
    sequencer = sys.modules.get("kiln.sound.sequencer")
    for start in range(0, total, buffer):
        n = min(buffer, total - start)
        if sequencer is not None:
            sequencer._tick_all()  # what the frame loop does live, once per buffer here
        now = block[H_FRAMES] / sr
        if not mix(block, flat[start * channels : (start + n) * channels], silence, n, now, now):
            raise RuntimeError(_shared.STALE_MESSAGE)
    return out


@contextmanager
def rendering() -> Iterator[None]:
    """Marks an offline render in progress for the length of a ``with`` block.

    Inside it, sound counts as in use, as it does while the audio device plays: a
    ``kiln.agents.Rhythm`` follows the heard clock (``kiln.master.time``), so a drawing
    and its sound read one rule at one time. Wrap a frame loop that renders its sound
    with ``render`` frame by frame (the docs' recordings do)::

        with kiln.testing.pinned_clock(60), kiln.sound.offline.rendering():
            render_frames(app, frames=240, on_frame=lambda _: clip.append(render(1 / 60)))

    Outside one, rendering does not change the clock rhythms follow: a render made once
    and then left idle must not stop them. Blocks nest.
    """
    effects._offline_renders += 1
    try:
        yield
    finally:
        effects._offline_renders -= 1
