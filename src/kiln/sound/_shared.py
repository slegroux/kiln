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
    | event queue   | [EVENT_CAP, 5]     | Python     | notes, in order (EV_*), never dropped |
    | analysis ring | [2, RING_LEN]      | audio      | output and input, latest samples     |
    | control log   | [CTRL_LOG_LEN, 4]  | audio      | when the audio thread saw a control  |
    | schedule      | [SCHED_CAP, 6]     | audio      | events waiting for their sample time |
    | scratch       | [MAX_FRAMES]       | audio      | the mix bus of the current buffer    |

Voice records (``VOICE_W`` = 128 slots):

    [kind active instrument freq velocity gate age gen | 120 state slots, per kind]

- ``kind``: one of the ``KIND_*`` values below; it selects the DSP in ``_kernel``.
- ``active``: 1 while the voice sounds. The kernel clears it when the release
  has decayed, and the voice is skipped from then on.
- ``instrument``: the param-block row the voice reads its controls from.
- ``freq``, ``velocity``, ``gate``: the note. ``gate`` is 1 while held.
- ``age``: samples since the note started, minus a fraction of a sample that
  orders the notes started in the same buffer (``AGE_STEP``); the oldest voice
  is the one stolen. A voice under half a sample old has not sounded yet.
- ``gen``: the generation of the instrument that started it (``P_GEN``). A voice
  whose instrument slot has been reused by another instrument stops at once.
- State slots belong to the kind; each kind's ``_kernel`` docstring lists them.

Param records (``PARAM_W`` = 64 slots), the targets Python writes:

    [active kind volume pan | 4..8 unused | 12 polyphony, 13 gen | controls from P_CTRL]

- ``active``: 1 while the ``Instrument`` object exists; 0 releases its voices.
- ``kind``: the kind its notes start with.
- ``volume``, ``pan``: glided like every control (``pan`` is reserved).
- ``freq`` .. ``note_seen``: item 1's monophonic note slots, now unused: notes
  travel through the event queue. Kept so the offsets of later slots hold.
- ``polyphony``: how many notes the instrument holds at once (1 is mono legato).
- ``gen``: a number Python never reuses, written when an instrument takes the
  slot. Events and voices carry it, so nothing of a dropped instrument reaches
  the next owner of its slot. The param record has no slot the audio thread
  writes: Python owns all of it.
- Named controls from ``P_CTRL`` on: control ``k`` of an instrument class
  lives at ``P_CTRL + k``. Each voice glides its own copy over ``GLIDE_S``.

Event records (``EVENT_W`` = 5 slots), a single-producer, single-consumer ring:

    [instrument type a b at]

- ``instrument``: ``slot + MAX_INSTR * gen``, so a stale event is recognised.
- ``type``: ``EV_NOTE_ON`` (``a`` = freq, ``b`` = velocity) or ``EV_NOTE_OFF``
  (``a`` = freq, 0 for every held note).
- ``at``: the sample (on the ``H_FRAMES`` clock) the event fires on. 0, or a
  time already past, fires at the start of the next buffer. A later time fires
  on exactly that sample: the kernel moves the event to the schedule and splits
  the buffer there.
- ``H_EV_WRITE`` and ``H_EV_READ`` count events ever written and read; event
  ``t`` sits in row ``t % EVENT_CAP``. Python writes the record, fences, then
  bumps ``H_EV_WRITE`` (``_events.push_event``); the kernel reads
  ``H_EV_WRITE``, fences, reads the records, fences, then bumps ``H_EV_READ``.
  A full queue makes Python wait for the audio thread, never drop.
- Rows between ``H_EV_READ`` and ``H_EV_WRITE`` belong to the kernel, which may
  mark them: type 0 when handled, a negated type once seen due (with ``at``
  then set to the sample it was first due on). ``H_EV_READ`` only passes rows
  marked handled, so the kernel can read past events that must wait.

Every event has a key, ``(at, seq)`` with ``seq`` its index in the queue, and
due events apply in key order, from the schedule and the queue alike. The
kernel drains at every buffer and at every event sample inside it, and
allocates voices (``_kernel._drain_events``):

- A future event moves to the schedule, however many events wait ahead of it
  in the queue, so one instrument's backlog never delays another's timed notes.
- An event that would release, steal or retune a note that has not sounded yet
  waits for the next buffer, so every note is heard, even a ``note_on`` and
  ``note_off`` in the same ``update()``. Only that instrument waits: its later
  due events wait behind it, in order, and every other instrument keeps its own
  samples. A chain of same-sample ``note_on``/``note_off`` pairs on one
  instrument therefore plays one pair per buffer.
- At most ``_kernel.EVENT_BUDGET`` queue events and ``_kernel.SCHED_BUDGET``
  scheduled events apply per buffer; the rest wait for the next buffers, in
  order. Moving an event to the schedule costs nothing. A spent queue budget
  holds back queue events and the later events of their instruments; every
  other instrument's timed events keep their samples.

Schedule records (``SCHED_W`` = 6 slots), owned by the audio thread: an event
record plus ``seq``. ``H_SCHED_N`` rows are in use, unordered. When the
schedule is full, the queue stops at the next future event until rows free up.

``H_FRAMES`` is the sample clock: frames rendered, ever. The kernel publishes it
after a fence at the end of each buffer; ``_events.sample_time`` reads it.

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
H_EV_WRITE = 11  # events ever written to the queue (Python, after a fence)
H_EV_READ = 12  # events ever read from the queue (audio thread, after a fence)
H_CTRL_SEQ = 13  # bumped by Python on every control or note write
H_CTRL_SEEN = 14  # the last H_CTRL_SEQ the kernel saw
H_CTRL_LOGN = 15  # entries written to the control log, ever
H_NOTES_ON = 24  # notes started (a voice, or a legato retune), counted in the kernel
H_STEALS = 25  # held notes released, or voices reused, to make room for a new note
H_SCHED_N = 26  # rows in use in the schedule (audio thread)
H_BUDGET_FADES = 40  # voices the sounding-voice budget faded out (_kernel._budget, _admit)
H_ADMIT_WAITS = 41  # new notes that waited a buffer for the budget's admission limit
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
V_GEN = 7
V_STATE = 8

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
P_POLYPHONY = 12
P_GEN = 13
P_CTRL = 16
MAX_CONTROLS = PARAM_W - P_CTRL

# Event queue: (instrument, type, a, b) records.
EVENT_CAP = 4096
EVENT_W = 5
EV_NOTE_ON = 1
EV_NOTE_OFF = 2
AGE_STEP = 1e-4  # orders the notes started in one buffer (at most 4096 * 1e-4 < 0.5 sample)
DEFAULT_POLYPHONY = 8
# The sounding-voice budget (_kernel._budget): at most SOUNDING_PER_INSTRUMENT voices
# sound per instrument (polyphony is clamped to it), and at most SOUNDING_MAX analog
# voices' worth in all (a drum hit costs a fraction of one: dsp.drums.COST).
SOUNDING_PER_INSTRUMENT = 16
SOUNDING_MAX = 24

# Schedule: timed events, until their sample comes.
SCHED_CAP = 1024
SCHED_W = 6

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
SCHED_OFF = CTRL_LOG_OFF + CTRL_LOG_LEN * CTRL_LOG_W
SCRATCH_OFF = SCHED_OFF + SCHED_CAP * SCHED_W
BLOCK_LEN = SCRATCH_OFF + MAX_FRAMES

# Voice kinds, pre-assigned so parallel slices never collide (table in _kernel).
KIND_SAW = 0
KIND_ANALOG = 1
KIND_PLUCK = 2
KIND_SFX = 3
KIND_KICK = 4  # the drums (item 12), KIND_KICK to KIND_CYMBAL; dsp.drums renders them
KIND_SNARE = 5
KIND_CLAP = 6
KIND_HIHAT = 7
KIND_TOM = 8
KIND_RIMSHOT = 9
KIND_COWBELL = 10
KIND_CYMBAL = 11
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

# The drum kinds' controls (kiln.sound.drums), at P_CTRL + D_*. Each drum class
# exposes the ones it uses; the kernel reads them all at each hit.
D_TUNE = 0
D_DECAY = 1
D_TONE = 2
D_SNAPPY = 3
D_CLICK = 4
D_DRIVE = 5
D_DROP = 6
D_DROP_TIME = 7
D_CHOKE = 8  # choke group: a hit fades the other instruments' hits in its group (0: none)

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

_free_slots = list(range(MAX_INSTR))  # first in, first out: a slot is reused as late as possible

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


def check_settings(
    sample_rate: int, buffer_size: int, output_channels: int, input_channels: int
) -> None:
    """Raises ValueError for stream settings the kernel cannot run."""
    if not sample_rate > 0:
        raise ValueError(f"sample_rate must be above 0, got {sample_rate}")
    if not 1 <= buffer_size <= MAX_FRAMES:
        raise ValueError(f"buffer_size must be in 1..{MAX_FRAMES}, got {buffer_size}")
    if output_channels < 1 or input_channels < 0:
        raise ValueError("need at least 1 output channel and 0 or more input channels")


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
    """Takes a free param-block row. Raises RuntimeError when all are in use.

    The longest-free row whose voices have all finished, so a dropped instrument's notes
    fade out undisturbed; if every free row still sounds, the longest-free one.
    """
    if not _free_slots:
        raise RuntimeError(f"too many instruments: Kiln plays at most {MAX_INSTR} at once")
    voices = block[VOICE_OFF:PARAM_OFF].reshape(MAX_VOICES, VOICE_W)
    sounding = set(voices[voices[:, V_ACTIVE] != 0.0, V_INSTR].astype(int).tolist())
    for i, slot in enumerate(_free_slots):
        if slot not in sounding:
            return _free_slots.pop(i)
    return _free_slots.pop(0)


def free_slot(slot: int) -> None:
    """Releases instrument ``slot``'s notes and returns its row to the free list."""
    block[param(slot, P_ACTIVE)] = 0.0
    publish()
    _free_slots.append(slot)
