"""Offline rendering: the real-time kernel, run from Python with no audio device."""

import gc
import sys
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np

from kiln.sound import _shared, effects
from kiln.sound._shared import (
    BLOCK_LEN,
    CHAIN_OFF,
    EVENT_OFF,
    FN_OFF,
    FX_MEM_OFF,
    FXS_OFF,
    H_BUFFER,
    H_CTRL_LOGN,
    H_EV_READ,
    H_EV_WRITE,
    H_FRAMES,
    H_IN_CH,
    H_NEXT_ROW,
    H_NOTES_ON,
    H_OUT_CH,
    H_RING_POS,
    H_SCHED_N,
    H_SR,
    LIM_C,
    LIM_MEM_OFF,
    LIM_OFF,
    LIM_REDUCTION,
    LIM_W,
    PARAM_OFF,
    RING_OFF,
    SCHED_OFF,
    SCRATCH_OFF,
    VOICE_MEM_OFF,
    VOICE_OFF,
)


def render(seconds: float) -> np.ndarray:
    """Renders the next ``seconds`` of sound from every instrument, without a device.

    Runs the same compiled kernel as the audio device, buffer by buffer at the
    stream's buffer size, so the result is what the speaker would play. Time moves
    on with each call: play a note, render, change a control, render again. A
    running ``Sequencer`` plays along, scheduled before every buffer. Used by the
    tests and the docs, where ``KILN_AUDIO=offline`` keeps instruments from
    opening the device.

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
    if _shared.engine_running():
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


def reset() -> None:
    """Puts the sound back to silence at time 0, so the next ``render`` starts afresh.

    Call it before a render that must not depend on what was played before it: the same
    notes then give the same sound, sample for sample, every time::

        kiln.sound.offline.reset()
        synth.note_on(220)
        audio = kiln.sound.offline.render(1.0)

    Every note stops, echoes and reverbs forget their tails, and a playing ``Sequencer``
    stops (``start()`` plays it again). Your instruments, effects and their settings stay.
    Start notes after it, not before: a note already playing stops too.

    Raises:
        RuntimeError: The audio device is running; this is for renders without one.

    See also: ``render``, ``rendering``.
    """
    _reset()


def _reset(collect: bool = True) -> None:
    """``reset``, with a say in the garbage collection. Every voice stops and
    every pending note is dropped; effects and the limiter forget their tails; the
    sample clock, the note counter and the analysis ring restart at 0. Instruments,
    effects and their settings stay, so they can play on. Call it before a cell's
    first engine call. A ``Sequencer`` is stopped (its notes released first); one
    started again afterwards runs on the new clock. An effect fading out of its fx list
    leaves it at once. The ``heard()`` hits a ``Sequencer`` has not yet returned are dropped.

    Everything a render hears is as just imported. Not reset: ``H_CALLS``, the stats
    counters (steals, budget fades, admit waits, underflows), ``H_CTRL_SEQ`` and
    ``H_CTRL_SEEN``, and the bus rows; so an instrument kept across a reset glides on from
    its old pan.

    Args:
        collect: Run ``gc.collect()`` first, which frees the instruments and effects that
            reference cycles keep alive (costly: it grows with the heap). Pass ``False``
            when no instrument or effect holds a slot, so a collection could release nothing.

    Raises:
        RuntimeError: A device stream is running; the audio thread owns the block.
    """
    if _shared.engine_running():
        raise RuntimeError(
            "the audio device is running; close it (SoundStream.close) before resetting"
        )
    # Deliberate: collecting first frees the instruments and effects that reference cycles
    # keep alive, so their voices and slots are released before the block is zeroed.
    if collect:
        gc.collect()
    # Their tails are zeroed below: an effect fading out of its list leaves it now, rather
    # than fade on a clock the reset rewinds (it would hold its slot until then).
    effects._cut_fading()
    _shared.reclaim_effects()
    sequencer = sys.modules.get("kiln.sound.sequencer")
    if sequencer is not None:
        sequencer._stop_all()  # before the queue is dropped: it releases its notes
    block = _shared.block
    block[VOICE_OFF:PARAM_OFF] = 0.0
    block[VOICE_MEM_OFF:BLOCK_LEN] = 0.0
    block[H_EV_READ] = block[H_EV_WRITE]
    block[H_SCHED_N] = 0.0
    block[EVENT_OFF:RING_OFF] = 0.0
    block[SCHED_OFF:SCRATCH_OFF] = 0.0
    block[FXS_OFF:CHAIN_OFF] = 0.0  # each effect starts again from its targets
    block[FX_MEM_OFF:VOICE_MEM_OFF] = 0.0
    block[LIM_OFF + LIM_C : LIM_OFF + LIM_W] = 0.0  # its settings, before LIM_C, are kept
    block[LIM_OFF + LIM_REDUCTION] = 1.0
    block[LIM_MEM_OFF:FN_OFF] = 0.0
    block[H_FRAMES] = block[H_NOTES_ON] = block[H_RING_POS] = block[H_NEXT_ROW] = 0.0
    _shared.reclaim_samples()  # no voice reads a run now, and the clock restarted at 0
    block[RING_OFF:SCHED_OFF] = 0.0  # the analysis ring, then the control log
    block[H_CTRL_LOGN] = 0.0  # no stream runs, so nothing reads or writes the log
    analysis = sys.modules.get("kiln.sound.analysis")
    if analysis is not None:
        analysis._reset()
