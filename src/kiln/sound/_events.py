"""The producer side of the event queue: Python pushes notes, the audio thread drains them.

The queue's layout and protocol are in ``_shared``'s docstring; the consumer is
``_kernel._drain_events``. ``push_event`` is ``@njit`` so its fences are real
LLVM fences (``_atomics.fence``), not NumPy writes that ARM64 may reorder. It
keeps the GIL on purpose: Python threads then push one at a time, so the queue
always has a single producer.
"""

from numba import njit

from kiln.sound._atomics import fence
from kiln.sound._shared import EVENT_CAP, EVENT_OFF, EVENT_W, H_EV_READ, H_EV_WRITE, H_FRAMES


@njit(cache=True)
def push_event(block, instrument, kind, a, b, at):
    """Appends one event record; returns its id, or 0.0 (writing nothing) when the queue is full.

    The id is the record's queue index + 1, which is never 0.

    Args:
        block: The shared float64 block.
        instrument: ``slot + MAX_INSTR * gen`` of the instrument the event is for.
        kind: ``EV_NOTE_ON`` or ``EV_NOTE_OFF``.
        a: The event's first value (the frequency).
        b: The event's second value (the velocity).
        at: The sample to fire on (see ``sample_time``); 0 is the next buffer.
    """
    w = block[H_EV_WRITE]
    r = block[H_EV_READ]
    fence()  # the reader finished reading a row before it published the read index
    if w - r >= EVENT_CAP:
        return 0.0
    e = EVENT_OFF + int(w % EVENT_CAP) * EVENT_W
    block[e] = instrument
    block[e + 1] = kind
    block[e + 2] = a
    block[e + 3] = b
    block[e + 4] = at
    fence()  # the record is visible before the index that announces it
    block[H_EV_WRITE] = w + 1.0
    return w + 1.0


@njit(cache=True, nogil=True)
def sample_time(block):
    """The stream's sample clock: frames the kernel has rendered, at the last buffer's end.

    A sequencer schedules ahead of it: ``at = sample_time(block) + lookahead``.
    """
    t = block[H_FRAMES]
    fence()  # what the kernel wrote before publishing the clock is visible after this
    return t
