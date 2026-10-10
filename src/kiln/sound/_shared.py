"""The memory the main thread and the audio thread share.

Everything the audio thread touches lives in one preallocated float64 block,
``block``, created when this module is imported. The audio callback gets its
address once, when the stream opens, and never allocates, locks or takes the
GIL. Python writes targets into the block; the kernel (``_kernel.mix``) reads
them at each buffer and writes its own state and the analysis data back. This
module imports only numpy, so it is safe to import without the sound extra.

Layout
------

Offsets are in float64 slots, and every one is a compile-time constant in the
kernel:

    | Region        | Shape              | Written by | Holds                                |
    |---------------|--------------------|------------|--------------------------------------|
    | header        | [HEADER_LEN]       | both       | settings, clocks, counters (H_*)     |
    | voice table   | [MAX_VOICES, 128]  | audio      | one record per sounding voice (V_*)  |
    | param block   | [MAX_INSTR, 64]    | Python     | one record per instrument (P_*)      |
    | event queue   | [EVENT_CAP, 4]     | Python     | reserved for item 2, unused for now  |
    | analysis ring | [2, RING_LEN]      | audio      | output and input, latest samples     |
    | control log   | [CTRL_LOG_LEN, 4]  | audio      | when the audio thread saw a control  |
    | scratch       | [MAX_FRAMES]       | audio      | the mix bus of the current buffer    |

Voice records (``VOICE_W`` = 128 slots):

    [kind active instrument freq velocity gate age | 121 state slots, per kind]

- ``kind``: one of the ``KIND_*`` values below; it selects the DSP in ``_kernel``.
- ``active``: 1 while the voice sounds. The kernel clears it when the release
  has decayed, and the voice is skipped from then on.
- ``instrument``: the param-block row the voice reads its controls from.
- ``freq``, ``velocity``, ``gate``: the note. ``gate`` is 1 while held.
- ``age``: samples since the note started (item 2 steals the oldest voice).
- State slots belong to the kind; each kind's ``_kernel`` docstring lists them.

Param records (``PARAM_W`` = 64 slots), the targets Python writes:

    [active kind volume pan | freq velocity gate note_seq note_seen | ... | controls from P_CTRL]

- ``active``: 1 while the ``Instrument`` object exists; 0 silences its voices.
- ``kind``: the kind its notes start with.
- ``volume``, ``pan``: glided like every control (``pan`` is reserved).
- ``freq`` .. ``note_seen``: item 1's monophonic note, "latest write wins".
  ``note_seq`` changes on every ``note_on``/``note_off`` (a value of the
  global ``H_CTRL_SEQ`` counter, so it never repeats); the kernel copies it to
  ``note_seen`` when it has applied it. Item 2 moves notes to the event queue
  and leaves these slots unused.
- Named controls from ``P_CTRL`` on: control ``k`` of an instrument class
  lives at ``P_CTRL + k``. Each voice glides its own copy over ``GLIDE_S``.

Item 1 is monophonic: instrument slot ``i`` plays voice row ``i``. Item 2
replaces that fixed mapping with allocation from the event queue; the records
keep their shape.

The analysis ring keeps the mix (clipped, before the device gain) in row 0 and
the first input channel in row 1. ``H_RING_POS`` counts every sample ever
written; sample ``t`` sits at column ``t % RING_LEN``, and the counter is
written after the samples.

The control log records, for each buffer that saw a new ``H_CTRL_SEQ``,
``(seq, stream time, DAC time, H_FRAMES)``: it measures control-to-audio
latency against the stream clock.

The last header slot, ``H_LAYOUT``, holds ``LAYOUT_ID``: a stamp of this
build, hashed from every layout constant and from the source of every module
in ``kiln.sound``. The kernel compiles the stamp in as a constant and renders
silence when the block's stamp differs, so a kernel loaded from a stale Numba
cache (Numba checks only the timestamp of the file that defines a function,
and freezes the constants it imports) can never read or write the block with
old offsets. ``offline.render`` and opening the stream raise instead, and
``_cache`` deletes the package's Numba cache whenever the stamp changes.
"""

import hashlib
from pathlib import Path

import numpy as np

# Header slots.
H_SR = 0  # sample rate, Hz
H_BUFFER = 1  # frames per buffer (offline renders use it too)
H_OUT_CH = 2  # output channels, interleaved
H_IN_CH = 3  # input channels, interleaved
H_OUT_GAIN = 4  # device output gain; tests set 0 to run silently. The ring is before it.
H_CALLS = 5  # buffers rendered, counted in the kernel
H_T0 = 6  # stream time of the first buffer
H_TLAST = 7  # stream time of the latest buffer
H_FRAMES = 8  # frames rendered (the sample clock)
H_UNDERFLOWS = 9  # PortAudio output underflow flags (macOS reports none; count H_CALLS)
H_RING_POS = 10  # samples written to the analysis ring, ever
H_EV_WRITE = 11  # event queue write index (item 2)
H_EV_READ = 12  # event queue read index (item 2)
H_CTRL_SEQ = 13  # bumped by Python on every control or note write
H_CTRL_SEEN = 14  # the last H_CTRL_SEQ the kernel saw
H_CTRL_LOGN = 15  # entries written to the control log, ever
HEADER_LEN = 64

# Voice table.
MAX_VOICES = 256
VOICE_W = 128
V_KIND = 0
V_ACTIVE = 1
V_INSTR = 2
V_FREQ = 3
V_VELOCITY = 4
V_GATE = 5
V_AGE = 6
V_STATE = 7

# Param block.
MAX_INSTR = 64
PARAM_W = 64
P_ACTIVE = 0
P_KIND = 1
P_VOLUME = 2
P_PAN = 3
P_FREQ = 4
P_VELOCITY = 5
P_GATE = 6
P_NOTE_SEQ = 7
P_NOTE_SEEN = 8
P_CTRL = 16
MAX_CONTROLS = PARAM_W - P_CTRL

# Event queue (item 2): (instrument, type, a, b) records.
EVENT_CAP = 4096
EVENT_W = 4

# Analysis ring.
RING_LEN = 8192

# Control log.
CTRL_LOG_LEN = 1024
CTRL_LOG_W = 4

# The largest buffer the kernel mixes in one pass; longer buffers are mixed in chunks.
MAX_FRAMES = 4096

VOICE_OFF = HEADER_LEN
PARAM_OFF = VOICE_OFF + MAX_VOICES * VOICE_W
EVENT_OFF = PARAM_OFF + MAX_INSTR * PARAM_W
RING_OFF = EVENT_OFF + EVENT_CAP * EVENT_W
CTRL_LOG_OFF = RING_OFF + 2 * RING_LEN
SCRATCH_OFF = CTRL_LOG_OFF + CTRL_LOG_LEN * CTRL_LOG_W
BLOCK_LEN = SCRATCH_OFF + MAX_FRAMES

# Voice kinds, pre-assigned so parallel slices never collide (table in _kernel).
KIND_SAW = 0
KIND_ANALOG = 1
KIND_PLUCK = 2
KIND_SFX = 3
KIND_USER = 16

# The analog kind's controls (Synth), at P_CTRL + A_*; the table is in _kernel.
A_CUTOFF = 0
A_RESONANCE = 1
A_FILTER_TYPE = 2
A_KEYTRACK = 3
A_DRIVE = 4
A_OSC1_WAVE = 5
A_OSC2_WAVE = 6
A_DETUNE = 7
A_PULSE_WIDTH = 8
A_DRIFT = 9
A_OSC1_LEVEL = 10
A_OSC2_LEVEL = 11
A_SUB_LEVEL = 12
A_NOISE_LEVEL = 13
A_NOISE_COLOR = 14
A_ATTACK = 15
A_DECAY = 16
A_SUSTAIN = 17
A_RELEASE = 18
A_FILTER_ATTACK = 19
A_FILTER_DECAY = 20
A_FILTER_SUSTAIN = 21
A_FILTER_RELEASE = 22
A_FILTER_ENV_AMOUNT = 23
A_PITCH_ENV_AMOUNT = 24
A_LFO_RATE = 25
A_LFO_SHAPE = 26
A_LFO_TO_PITCH = 27
A_LFO_TO_CUTOFF = 28
A_LFO_TO_PWM = 29
A_GLIDE = 30

# Control glide time constant, seconds.
GLIDE_S = 0.005

DEFAULT_SAMPLE_RATE = 48000
DEFAULT_BUFFER_SIZE = 256
DEFAULT_OUTPUT_CHANNELS = 2

# The build stamp. The last header slot never moves, so a kernel built for any layout
# reads its stamp from the same place.
H_LAYOUT = 63  # pinned: the stamp's slot must never move
assert H_LAYOUT == HEADER_LEN - 1, "H_LAYOUT must stay the last header slot"


def _layout_id() -> float:
    """Hashes every constant above and the sources of kiln.sound into a float64-exact stamp."""
    digest = hashlib.sha256()
    constants = sorted(
        (name, value)
        for name, value in globals().items()
        if name.isupper() and isinstance(value, int | float)
    )
    digest.update(repr(constants).encode())
    folder = Path(__file__).parent
    for path in sorted(folder.rglob("*.py")):
        digest.update(path.relative_to(folder).as_posix().encode())
        digest.update(path.read_bytes())
    return float(int.from_bytes(digest.digest()[:6], "big"))  # 48 bits: exact in float64


LAYOUT_ID = _layout_id()

STALE_MESSAGE = (
    "Kiln's compiled sound kernel does not match its sources (a stale Numba cache). "
    "Delete the cache and run again: "
    f"find {Path(__file__).parent} -name '*.nb[ic]' -delete "
    "(or the same files under NUMBA_CACHE_DIR, if you set it)"
)

block = np.zeros(BLOCK_LEN, dtype=np.float64)
block[H_SR] = DEFAULT_SAMPLE_RATE
block[H_BUFFER] = DEFAULT_BUFFER_SIZE
block[H_OUT_CH] = DEFAULT_OUTPUT_CHANNELS
block[H_OUT_GAIN] = 1.0
block[H_LAYOUT] = LAYOUT_ID

_free_slots = list(range(MAX_INSTR - 1, -1, -1))

EXTRA_MESSAGE = (
    'Kiln sound needs the optional "sound" extra: pip install "kiln-gl[sound]" '
    '(uv: uv add "kiln-gl[sound]")'
)


def require_sound_extra() -> None:
    """Raises ImportError, naming the install line, when numba is missing."""
    try:
        import numba  # noqa: F401
    except ImportError as error:
        raise ImportError(EXTRA_MESSAGE) from error


def param(slot: int, index: int) -> int:
    """Returns the block offset of slot ``index`` in instrument ``slot``'s param record."""
    return PARAM_OFF + slot * PARAM_W + index


def publish() -> float:
    """Bumps the control sequence counter and returns its new value.

    Called after every control or note write; the kernel logs when it first sees each value.
    """
    seq = block[H_CTRL_SEQ] + 1.0
    block[H_CTRL_SEQ] = seq
    return seq


def alloc_slot() -> int:
    """Takes a free param-block row. Raises RuntimeError when all are in use."""
    if not _free_slots:
        raise RuntimeError(f"too many instruments: Kiln plays at most {MAX_INSTR} at once")
    return _free_slots.pop()


def free_slot(slot: int) -> None:
    """Silences instrument ``slot`` and returns its row to the free list."""
    block[param(slot, P_ACTIVE)] = 0.0
    block[param(slot, P_GATE)] = 0.0
    publish()
    _free_slots.append(slot)
