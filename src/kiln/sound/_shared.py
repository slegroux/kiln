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
    | voice table   | [MAX_VOICES, 136]  | audio      | one record per sounding voice (V_*)  |
    | param block   | [MAX_INSTR, 96]    | Python     | one record per instrument (P_*)      |
    | event queue   | [EVENT_CAP, 5]     | Python     | notes, in order (EV_*), never dropped |
    | analysis ring | [2, RING_LEN]      | audio      | output and input, latest samples     |
    | control log   | [CTRL_LOG_LEN, 4]  | audio      | when the audio thread saw a control  |
    | schedule      | [SCHED_CAP, 6]     | audio      | events waiting for their sample time |
    | scratch       | [MAX_FRAMES]       | audio      | the voice being rendered (mono)      |
    | right scratch | [MAX_FRAMES]       | audio      | a bank voice's right channel         |
    | effect params | [FX_SLOTS, 24]     | Python     | one record per Effect (FXP_*)        |
    | effect state  | [FX_SLOTS, 128]    | audio      | glided params, filters (FXS_*)       |
    | chains        | [MAX_INSTR+1, 35]  | Python     | each bus's effects, a seqlock        |
    | chain copy    | [CHAIN_SLOTS]      | audio      | the chain being run, read whole      |
    | bus state     | [MAX_INSTR+1, 4]   | audio      | used, owner, glided pan (B_*)        |
    | buses         | [MAX_INSTR+4, MAX_FRAMES] | audio | instruments (mono), work L/R, master L/R |
    | limiter       | [LIM_W]            | both       | settings (Python), state (audio)     |
    | limiter memory| [5, LIM_LEN]       | audio      | lookahead delay L/R, min deque, box  |
    | functions     | [FN_SLOTS]         | Python     | addresses the kernel calls (FN_*)    |
    | bank          | [BANK_LEN]         | Python     | the agents' partials, a seqlock      |
    | bank copy     | [BANK_COPY_LEN]    | audio      | the bank as last read whole, twice   |
    | effect memory | [FX_MEM_LEN]       | audio      | delay lines and reverb tanks         |
    | voice memory  | [MAX_VOICES, 4096] | audio      | each voice's own line (sfx)   |
    | free LFOs     | [MAX_INSTR, 4]     | audio      | each instrument's free LFO (LF_*)    |

One region lives outside the block: the sample pool (``kiln.Sample``), below.

Ownership: the regions from "effect params" through "limiter memory", and "effect
memory", belong to the effects (the stereo buses and the master limiter: ``dsp.fx``,
``effects`` and the bus section of ``_kernel.mix``); the function table to the compiled
entry points (``_fntable``, ``fxc``); the agents' bank is written by Python
(``kiln.agents.Voices``) and copied by the kernel's ``_bank``; "voice memory" to the voices.
"Written by" says which thread writes each.

Voice records (``VOICE_W`` = 136 slots):

    [kind active instrument freq velocity gate age gen | 127 state slots, per kind | note]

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
- ``note``: the note the voice plays: its ``note_on``'s queue index plus 1, set when
  it starts and when a legato note retunes it. A release naming a note
  (``EV_NOTE_OFF``'s ``b``) releases that note only, never a later one at its pitch.

Param records (``PARAM_W`` = 96 slots), the targets Python writes:

    [active kind volume pan | 4..11 unused | 12 polyphony, 13 gen | 14..15 unused |
     controls from P_CTRL]

- ``active``: 1 while the ``Instrument`` object exists; 0 releases its voices.
- ``kind``: the kind its notes start with.
- ``volume``, ``pan``: glided like every control (``pan`` is ``P_PAN``: the kernel pans the
  instrument's bus with it).
- Slots 4..11 and 14..15 are unused (notes travel through the event queue); they stay
  reserved so the later slots keep their offsets.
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
  (``a`` = freq, 0 for every held note; ``b`` = the note it releases, 0 for any),
  ``EV_CONTROL`` (``a`` = the control's index in the param record, ``b`` = its new
  value; voices then glide to it), or
  ``EV_RULE`` (``a`` = the rhythm's rate, ``b`` = its phase at sample 0: one event,
  so a rule's two numbers always apply together).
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

Buses and effects
-----------------

Each voice renders into scratch and is added to its instrument's mono bus
(``_kernel``). Per chunk, each instrument bus is panned to stereo (equal power,
unity at the centre: ``sqrt(2) cos`` and ``sqrt(2) sin`` of ``(pan + 1) pi / 4``),
run through its effect chain in the work buses and added to the master bus. The
master runs its own chain, then the always-on lookahead limiter
(``dsp.fx.limiter``), then goes to the output.

Effect param records (``FXP_W`` = 24 slots), written by Python (``effects``):

    [type gen memory memory_len | 4..7 unused | FX_PARAMS targets from FXP_PARAM]

- ``type``: one of ``FX_*``; ``FX_NONE`` marks a free slot, which is skipped.
- ``gen``: a number Python never reuses, published last (after a fence). On a
  new ``gen`` the audio thread clears the effect's state and memory and starts
  its glides at the targets, so a reused slot never sounds like the old effect.
- ``memory``, ``memory_len``: the effect's lines in the effect memory region, from
  Python's first-fit allocator (``alloc_effect``).
- the targets: what the attributes write; per type, the ``DL_*``, ``RV_*``, ...
  index tables below.

Effect state records (``FXS_W`` = 128 slots), audio: ``[gen seen | glided params
from FXS_CUR | this chunk's end values from FXS_END | private state from FXS_PRIV]``.

Chain rows (``CHAIN_W`` = 35 slots), one per instrument slot plus the master's
(row ``MASTER``), written by Python: ``[version | count, CHAIN_SLOTS effect slots |
count, CHAIN_SLOTS effect slots]``, a seqlock. The version only grows; half
``version & 1`` is the published chain. Python fills the other half, then publishes
``version + 1`` after a fence. The kernel (``_kernel._chain``) reads the version,
fences, copies the count and the slots into its chain scratch row, fences, and
reads the version again: a different version means Python wrote twice meanwhile
(into the half being copied), so it copies again, at most ``CHAIN_RETRIES`` times
(then the bus runs dry for one chunk). An empty or invalid entry is -1, skipped.
A chain holds the instrument's fx list plus the effects still fading out of it:
Python merges the old list and the new one in order, and each effect's presence
(``FXP_PRESENCE``) fades it in or out over ``FX_FADE_S``, so changing effects never
clicks.

Bus state rows (``BUS_W`` = 4), audio: ``[used, gen seen, glided pan]``.

Limiter record (``LIM_W`` = 16): ceiling (dBFS), release and lookahead (seconds)
and the master gain (dB, ``LIM_PRE``) are written by Python; the rest (``LIM_C`` on)
is the audio thread's.

The function table (``FN_SLOTS`` float64 slots, each the address of a compiled C
function, exact in float64) is written by Python once, when ``_fntable`` is imported,
before any buffer is rendered. ``mix`` calls through it with ``_fntable.call``
(``inttoptr`` and a call), so each function compiles and caches in its own module
instead of inside ``mix`` (the effects kept ``mix``'s cold compile 10 s longer). The
address is read at run time, never baked into ``mix``, so ``mix`` caches too. Every
entry has one C signature, ``void(double* block, int64 length, int64 a, int64 b,
int64 left, int64 right, int64 n, double sample_rate)``:

- ``FN_LIMITER`` (0): ``fxc.limiter`` with ``(block, ., LIM_OFF, LIM_MEM_OFF, master L, R, ...)``;
  0 in the table falls back to a hard clip at the ceiling.
- ``FX_*`` (1 to 7): each effect (``fxc.<name>``), ``(block, ., param record, state record,
  bus L, R, ...)``.
- ``FN_BANK`` (8), ``FN_CROWD`` (9): the agents' bank of partials and their crowd
  (``fxc.bank``, ``fxc.crowd``), ``(block, ., voice record, its chunk's first sample,
  scratch, right scratch, ...)``. 10 to 15 are free.
- ``FN_USER`` + j (16 to 31): reserved for ``@kiln.voice`` kinds
  (``KIND_USER + j``), so a new voice is compiled on its own and swapped in by writing
  its address, with no recompile of ``mix``. Its arguments are for the user voices to define
  within the same C signature (for example the voice row and the scratch offset).

The bank and the crowd
---------------------

``kiln.agents.Voices`` hears the agents ranked below its foreground as a bank of
partials, one per agent, and everyone else as a crowd: statistics only.

The bank table (``BANK_LEN`` slots) is ``[version | count, BANK_MAX rows of BANK_W |
count, rows]``, a seqlock as the chain rows are: Python fills the half the version does
not publish (``bank_rows``, then ``publish_bank``) and publishes ``version + 1`` after a
fence. At each chunk the kernel (``_kernel._bank``) copies the published half, when the
version moved, into the copy it is not playing (``BANK_COPY_LEN`` slots: ``[version
copied, copy in use | count, rows | count, rows]``), and checks the version again: a
change means Python wrote meanwhile, so it copies again, at most ``BANK_RETRIES`` times,
and otherwise plays on from the copy it has. So no voice ever reads a torn row, and a
failed read costs nothing but a chunk's delay. A row (``BK_*``) is one agent's partial:
its pitch, its level and pan, and its rhythm's rule as two segments, the one in force and
the next with the sample it starts on (the analog rhythm's rule: a rate and the phase at
sample 0). Each ``Voices`` takes its own run of rows (``alloc_bank``).

A bank voice (``KIND_BANK``) plays a run of rows (``BANK_FIRST``, ``BANK_ROWS``) and a
crowd voice (``KIND_CROWD``) the statistics its instrument's controls hold (``CROWD_*``,
written by Python). Both keep ``AG_*`` slots of state: their note's gain (fading in and
out over ``AG_FADE_S``), whether the budget is fading them, and the bank's rows sounding.
The per-row math is in ``fxc.bank`` and ``fxc.crowd``; the kernel side (copy, pair bus,
budget) in ``_kernel``.

The sample pool
---------------

``kiln.Sample`` keeps its sound files in the sample pool: ``SAMPLE_POOL_LEN`` float32
samples (32 MB, about 87 s of stereo at 48 kHz), a second array allocated on the first
``Sample.load``, so a sketch that never loads a file pays nothing. It is never freed or
moved once made: Python publishes its address in ``H_POOL`` (after its length in
``H_POOL_LEN`` and a fence), and the kernel reads it through a float32 view of that
address (``_fntable.float32_at``); 0 means no pool yet, and a sample voice then stops.
Each loaded file takes a run of the pool (first fit, ``alloc_sample``), its frames
interleaved, converted to float32 and resampled once to the stream's rate. A dropped
``Sample``'s run is reused only once no voice reads it: no sample voice still holds it,
and, while a stream runs, ``SAMPLE_RELEASE_S`` and ``RECLAIM_BUFFERS`` buffers of the
sample clock have passed (a stream stuck busy never moves its clock, so nothing is freed).

A ``Sample`` is an instrument (``KIND_SAMPLE``) whose controls (``SM_*``) say where its
frames are and how to play them, and a stereo file's right channel goes to its pair
instrument (``SM_PAIR``, see ``_kernel``). Each ``play`` is a note whose voice copies the
run's place at its start (``SV_*``); the reading and its interpolation are in ``_kernel``.

The analysis ring keeps the output (after the limiter, before the device gain;
the mid ``(L + R) / 2``) in row 0 and
the first input channel in row 1. ``H_RING_POS`` counts every sample ever
written; sample ``t`` sits at column ``t % RING_LEN``, and the counter is
written after the samples.

The control log records, for each buffer that saw a new ``H_CTRL_SEQ``,
``(seq, stream time, DAC time, H_FRAMES)``: it measures control-to-audio
latency against the stream clock.

The last header slot, ``H_LAYOUT``, holds ``LAYOUT_ID``: a stamp of this
build, hashed from every layout constant and from the source of every module
the compiled code depends on. The kernel compiles the stamp in as a constant and renders
silence when the block's stamp differs, so a kernel loaded from a stale Numba
cache (Numba checks only the timestamp of the file that defines a function,
and freezes the constants it imports) can never read or write the block with
old offsets. ``offline.render`` and opening the stream raise instead, and
``_cache`` deletes the package's Numba cache whenever the stamp changes.
"""

import ast
import ctypes
import hashlib
import math
import sys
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
H_NEXT_ROW = 27  # where the next voice-row search starts, with tolerance on (audio thread)
H_BUDGET_FADES = 40  # voices the sounding-voice budget faded out (_kernel._budget, _admit)
H_ADMIT_WAITS = 41  # new notes that waited a buffer for the budget's admission limit
H_POOL = 42  # the sample pool's address, published last (0: no pool yet)
H_POOL_LEN = 43  # its length, float32 samples
HEADER_LEN = 64

# Voice table.
MAX_VOICES = 256
VOICE_W = 136
V_KIND = 0
V_ACTIVE = 1
V_INSTR = 2
V_FREQ = 3
V_VELOCITY = 4
V_GATE = 5
V_AGE = 6
V_GEN = 7
V_STATE = 8
V_NOTE = VOICE_W - 1  # the note the voice plays: its note_on's queue index + 1

# Param block.
MAX_INSTR = 64
PARAM_W = 96  # P_CTRL header slots, then 80 control slots
P_ACTIVE = 0
P_KIND = 1
P_VOLUME = 2
P_PAN = 3
P_POLYPHONY = 12
P_GEN = 13
P_CTRL = 16

# Event queue: (instrument, type, a, b) records.
EVENT_CAP = 4096
EVENT_W = 5
EV_NOTE_ON = 1
EV_NOTE_OFF = 2
EV_CONTROL = 3  # a named control takes a value on its sample (a = its index, b = the value)
EV_RULE = 4  # the analog rhythm's rule on its sample (a = A_RHYTHM_RATE, b = A_RHYTHM_PHASE)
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

# Voice memory: a delay line per voice row, too long for the voice record (sfx's
# phaser comb). A power of two, so indices wrap with a mask.
VOICE_MEM_LEN = 4096
# An instrument's free-running LFO (Synth lfo_mode "free"), at LFO_OFF + slot * LF_W:
# written by the audio thread only, advanced to each chunk its voices render.
LF_W = 4
LF_PHASE = 0  # cycles, before the chunk's first sample
LF_HELD = 1  # the sample-and-hold value
LF_RNG = 2  # its xorshift32 state (0: not seeded yet)
LF_AT = 3  # the H_FRAMES sample LF_PHASE belongs to

# Effects: slots, chains, buses, the master limiter, effect memory.
FX_SLOTS = 64  # effects alive at once
FX_PARAMS = 16
FXP_W = 24
FXP_TYPE = 0
FXP_GEN = 1
FXP_MEM = 2
FXP_MEM_LEN = 3
FXP_PRESENCE = 4  # 1 while the effect is in a chain, 0 to fade it out (Python's target)
FXP_PARAM = 8
FXS_W = 128
FXS_GEN = 0
FXS_CUR = 1
FXS_END = FXS_CUR + FX_PARAMS
FXS_PRIV = FXS_END + FX_PARAMS
FXS_PRESENCE = FXS_W - 1  # the presence ramp (0 to 1, linear over FX_FADE_S), audio-owned
FX_FADE_S = 0.02  # an effect fades in or out over this long when its chain changes
FX_NONE = 0
FX_DELAY = 1
FX_REVERB = 2
FX_CHORUS = 3
FX_FLANGER = 4
FX_PHASER = 5
FX_DRIVE = 6
FX_BITCRUSH = 7
# Param indices, per type (from FXP_PARAM; FXS_CUR and FXS_END use the same order).
DL_TIME, DL_FEEDBACK, DL_TONE, DL_PING_PONG, DL_MIX = 0, 1, 2, 3, 4
RV_SIZE, RV_DECAY, RV_DAMPING, RV_MIX = 0, 1, 2, 3
CH_RATE, CH_DEPTH, CH_MIX, CH_MODE = 0, 1, 2, 3  # mode: 0 free, 1 I, 2 II, 3 I+II
FL_RATE, FL_DEPTH, FL_FEEDBACK, FL_MIX = 0, 1, 2, 3
PH_RATE, PH_DEPTH, PH_FEEDBACK, PH_MIX = 0, 1, 2, 3
DR_DRIVE, DR_MIX = 0, 1
BC_BITS, BC_RATE, BC_MIX = 0, 1, 2
# Effect memory per type, in float64 slots.
DELAY_LINE = 2**17  # per channel: 2.7 s at 48 kHz
REVERB_LINES = (512, 512, 2048, 1024, 4096, 16384, 8192, 16384, 4096, 16384, 16384, 16384)
REVERB_MEMORY = sum(REVERB_LINES)  # Dattorro's plate up to 96 kHz
CHORUS_LINE = 2048
FLANGER_LINE = 2048
FX_MEMORY = {
    FX_DELAY: 2 * DELAY_LINE,
    FX_REVERB: REVERB_MEMORY,
    FX_CHORUS: CHORUS_LINE,
    FX_FLANGER: 2 * FLANGER_LINE,
    FX_PHASER: 0,
    FX_DRIVE: 0,
    FX_BITCRUSH: 0,
}
FX_MEM_LEN = 2**23  # 64 MB: about 32 delays, or 80 reverbs
MAX_CHAIN = 8  # effects in one fx list
CHAIN_SLOTS = 16  # entries in a chain row: an fx list plus the effects still fading out of it
CHAIN_W = 1 + 2 * (1 + CHAIN_SLOTS)  # [version | count, slots | count, slots]
CHAIN_RETRIES = 4  # the kernel's attempts at a consistent read of a chain
CHAIN_ROWS = MAX_INSTR + 1
MASTER = MAX_INSTR  # the master bus's chain row
BUS_W = 4
B_USED = 0
B_GEN = 1
B_PAN = 2
B_SIDE = 3  # 1 when a voice added to the side bus this chunk (unison spread)
# The master limiter: settings written by Python, then the audio thread's state.
LIM_W = 16
LIM_CEILING = 0  # dBFS
LIM_RELEASE = 1  # seconds
LIM_LOOKAHEAD = 2  # seconds (also the latency it adds)
LIM_PRE = 3  # pre-limiter gain, dB (master gain)
LIM_C = 4  # glided ceiling, linear
LIM_N = 5  # lookahead in samples + 1 (0: not started)
LIM_T = 6  # samples processed
LIM_HEAD = 7  # sliding-minimum deque
LIM_TAIL = 8
LIM_GAIN = 9  # release-smoothed gain
LIM_REDUCTION = 10  # the lowest gain since Python last read it (metering)
LIM_AVERAGE = 11  # the slow average gain the release returns to (program-dependent)
LIM_OVER = 12  # samples the lookahead and hold window has needed reduction, in a row
LIM_PRE_C = 13  # glided pre-limiter gain, linear (0: not started)
LIM_LEN = 8192  # lookahead plus hold, up to 192 kHz
LIM_MAX_S = 0.005
PRE_GAIN_MAX_DB = 24.0  # the master gain's range, +/-
LIMITER_CEILING_DB = -1.0
LIMITER_RELEASE_S = 0.1
LIMITER_LOOKAHEAD_S = 0.002

# The function table: addresses of compiled functions the kernel calls through a pointer
# (``_fntable``), so they compile and cache on their own instead of inside ``mix``.
FN_SLOTS = 32
FN_LIMITER = 0  # the master limiter
# 1 .. 7: the effects, at their FX_* type
FN_BANK = 8  # the agents' bank of partials (KIND_BANK, fxc.bank)
FN_CROWD = 9  # the agents' crowd (KIND_CROWD, fxc.crowd)
FN_USER = 16  # 16 .. 31: reserved for user voices (KIND_USER + j at FN_USER + j)

# The agents' bank (layout and protocol above): a table of rows, one partial each.
BANK_MAX = 1024  # rows in the table, for every Voices together
BANK_W = 12
BK_FREQ = 0  # the partial's pitch, Hz
BK_LEVEL = 1  # its amplitude (0: it fades out, and the row can then pass to another agent)
BK_LEFT = 2  # its pan's equal-power gains: cos and sin of (pan + 1) pi / 4
BK_RIGHT = 3
BK_RATE = 4  # the rhythm's segment in force: its rate, cycles per second
BK_PHASE = 5  # and its phase at sample 0, cycles (A_RHYTHM_PHASE's meaning)
BK_SWITCH = 6  # the sample the next segment starts on (inf: there is none)
BK_NEXT_RATE = 7  # the next segment's rate
BK_NEXT_PHASE = 8  # and its phase at sample 0
BK_DEPTH = 9  # how far the wave moves the partial's gain (A_RHYTHM_DEPTH_AMP's meaning)
BK_BRIGHT = 10  # how far it brightens it: from a sine at the wave's bottom to this much
# of two overtones at its top (0: none). 11 is free.
BANK_HALF = 1 + BANK_MAX * BANK_W  # [count | rows]
BANK_LEN = 1 + 2 * BANK_HALF  # [version | half 0 | half 1]
BANK_COPY_LEN = 2 + 2 * BANK_HALF  # [version copied, copy in use | copy 0 | copy 1]
BANK_RETRIES = 4  # the kernel's attempts at a whole read of the bank, per chunk
BANK_STATE = 4  # slots per row in a bank voice's memory: phase, left and right amplitude, pitch
assert BANK_MAX * BANK_STATE <= VOICE_MEM_LEN
BANK_GLIDE_S = 0.02  # a row's amplitude and pitch glide over this (time constant)
# A bank instrument's controls, at P_CTRL + BANK_*: what its voice plays.
BANK_FIRST = 0  # its first row
BANK_ROWS = 1  # how many rows from there
BANK_WAVE = 2  # the rhythm's wave (A_RHYTHM_WAVE's numbering)
BANK_PAIR = 3  # the instrument slot whose bus takes the right channel
BANK_PAIR_GEN = 4  # that instrument's generation (P_GEN), so a reused slot is never fed
# The agents' crowd: a crowd instrument's controls, at P_CTRL + CROWD_*, its statistics.
CROWD_COUNT = 0  # how many agents it is
CROWD_PITCH = 1  # their mean pitch, Hz (geometric)
CROWD_SPREAD = 2  # how widely their pitches spread, octaves (a standard deviation)
CROWD_LEVEL = 3  # one agent's loudness (RMS): the crowd sounds at sqrt(count) times it
CROWD_LOUDNESS = 4  # the rhythm's mean gain over them (1: steady)
CROWD_GLIDE_S = 0.05  # the statistics glide over this (time constant): they move per frame
# The bank and crowd voices' state, from V_STATE.
AG_GAIN = 0  # the note's gain, 0 to 1
AG_FADING = 1  # 1 once the voice budget fades the voice out
AG_ROWS = 2  # rows that sounded in its last chunk (the bank's): what it costs
AG_PRIV = 3  # from here, the kind's own
AG_FADE_S = 0.05  # the note fades in from its start and out from its release over this
# What they cost against SOUNDING_MAX, in analog voices, measured in the real kernel
# (bench/agents_av.py --part kinds, 2026-10-14, two runs): a row of the bank 0.79 to
# 0.81 us a 256-frame buffer with its rule on its loudness and brightness, 1/93 to 1/101
# of an analog voice (74 to 81 us); the crowd 0.032 to 0.035 of one. Rounded up.
BANK_ROW_COST = 1.0 / 80.0
CROWD_COST = 0.04

VOICE_OFF = HEADER_LEN
PARAM_OFF = VOICE_OFF + MAX_VOICES * VOICE_W
EVENT_OFF = PARAM_OFF + MAX_INSTR * PARAM_W
RING_OFF = EVENT_OFF + EVENT_CAP * EVENT_W
CTRL_LOG_OFF = RING_OFF + 2 * RING_LEN
SCHED_OFF = CTRL_LOG_OFF + CTRL_LOG_LEN * CTRL_LOG_W
SCRATCH_OFF = SCHED_OFF + SCHED_CAP * SCHED_W
SCRATCH_R_OFF = SCRATCH_OFF + MAX_FRAMES
FXP_OFF = SCRATCH_R_OFF + MAX_FRAMES
FXS_OFF = FXP_OFF + FX_SLOTS * FXP_W
CHAIN_OFF = FXS_OFF + FX_SLOTS * FXS_W
CHAIN_COPY_OFF = CHAIN_OFF + CHAIN_ROWS * CHAIN_W  # [CHAIN_SLOTS]: the kernel's copy of a chain
BUS_OFF = CHAIN_COPY_OFF + CHAIN_SLOTS
BUSES_OFF = BUS_OFF + CHAIN_ROWS * BUS_W  # MAX_INSTR mono instrument buses
SIDES_OFF = BUSES_OFF + MAX_INSTR * MAX_FRAMES  # their side (L - R) / 2, for spread voices
WORK_L = SIDES_OFF + MAX_INSTR * MAX_FRAMES
WORK_R = WORK_L + MAX_FRAMES
MASTER_L = WORK_R + MAX_FRAMES
MASTER_R = MASTER_L + MAX_FRAMES
LIM_OFF = MASTER_R + MAX_FRAMES
LIM_MEM_OFF = LIM_OFF + LIM_W
FN_OFF = LIM_MEM_OFF + 5 * LIM_LEN
BANK_OFF = FN_OFF + FN_SLOTS
BANK_COPY_OFF = BANK_OFF + BANK_LEN
FX_MEM_OFF = BANK_COPY_OFF + BANK_COPY_LEN
VOICE_MEM_OFF = FX_MEM_OFF + FX_MEM_LEN  # voice k's line is row k (VOICE_MEM_LEN slots)
LFO_OFF = VOICE_MEM_OFF + MAX_VOICES * VOICE_MEM_LEN  # instrument k's free LFO is row k
BLOCK_LEN = LFO_OFF + MAX_INSTR * LF_W

# Voice kinds, pre-assigned so kinds added independently never collide (table in _kernel).
# 0: free. No voice has it, and the kernel deactivates any kind it has no branch for.
KIND_ANALOG = 1
KIND_SAMPLE = 2  # a sound file (kiln.Sample), from the sample pool
KIND_SFX = 3
KIND_KICK = 4  # the drums, KIND_KICK to KIND_CYMBAL; dsp.drums renders them
KIND_SNARE = 5
KIND_CLAP = 6
KIND_HIHAT = 7
KIND_TOM = 8
KIND_RIMSHOT = 9
KIND_COWBELL = 10
KIND_CYMBAL = 11
KIND_BANK = 12  # the agents' bank of partials (kiln.agents.Voices, bank=)
KIND_CROWD = 13  # the agents' crowd (kiln.agents.Voices, crowd=)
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

# kiln.Pluck's own controls, stored beside the analog kind's and unused by the kernel
# (it writes the analog controls they stand for; ``Pluck`` documents the mapping).
A_PLUCK_DECAY = 31
A_PLUCK_BRIGHTNESS = 32

# The analog kind's rhythm (kiln.agents.Voices binds an agents.Rhythm to it): one rule of
# time, evaluated per sample on the sample clock, that moves the voice's loudness and its
# cutoff. Not Synth attributes: Voices writes them through timed events, and a new Synth
# starts with them at 0 (no rhythm). The rule at sample s is the phase
#   phase(s) = A_RHYTHM_PHASE + A_RHYTHM_RATE * s / sample rate
# (cycles), through the wave A_RHYTHM_WAVE (agents.Wave's order: sine, triangle, saw,
# square) as w in [-1, 1]; the voice's gain is max(1 + depth_amp * w, 0) and its cutoff
# moves by depth_cutoff * w octaves. A re-anchor is one EV_RULE event on its sample,
# carrying the rate and the phase at sample 0, which the kernel applies before it renders
# that sample. Being one event it never tears: the schedule applies at most SCHED_BUDGET
# (_kernel) events per buffer, and an anchor past the budget waits for the next buffer
# whole, where three events (rate, phase, anchor sample) could split across it and pair a
# new rate with an old anchor for a buffer. The bank's rows carry the same rule.
A_RHYTHM_RATE = 33  # cycles per second, 0 or more
A_RHYTHM_DEPTH_AMP = 34  # how far the wave moves the gain (gliding over GLIDE_S); 0: none
A_RHYTHM_DEPTH_CUTOFF = 35  # how far it moves the cutoff, octaves (gliding); 0: none
A_RHYTHM_PHASE = 36  # the phase the rule has at sample 0 of the H_FRAMES clock, cycles
A_RHYTHM_WAVE = 37  # 0 sine, 1 triangle, 2 saw, 3 square

# The analog kind's classic-synth controls (Synth), after the rhythm's. Every default is
# off or neutral: a patch that leaves them alone renders as before they existed.
A_OSC3_WAVE = 38  # a waveform number, as A_OSC1_WAVE (dsp.osc: a shape, or MIX + bitmask)
A_OSC3_LEVEL = 39  # 0: osc3 off, and it costs nothing
A_OSC3_DETUNE = 40  # cents above osc1 (tracking), or around OSC3_FREE_HZ (not tracking)
A_OSC3_TRACK = 41  # 1: osc3 follows the note; 0: it runs at OSC3_FREE_HZ (_kernel)
A_OSC1_OCTAVE = 42  # whole octaves, -2 to 2 (the footage switches: 0 is 8')
A_OSC2_OCTAVE = 43
A_OSC3_OCTAVE = 44
# Sync and the cross- and poly-modulation routes (_kernel: at the oscillators' 8x rate).
A_SYNC = 45  # 1: osc1 restarts at each of osc2's cycles (osc2 is the master)
A_OSC2_TO_OSC1 = 46  # osc2's wave to osc1's pitch, semitones at full swing (exponential FM)
A_OSC2_TO_PWM = 47  # osc2's wave to osc1's pulse width, -0.45 to 0.45
A_OSC2_TO_CUTOFF = 48  # osc2's wave to the cutoff, octaves at full swing
A_FILTER_ENV_TO_OSC1 = 49  # the filter envelope to osc1's pitch, semitones at its peak
A_FILTER_ENV_TO_PWM = 50  # the filter envelope to osc1's pulse width, at its peak
A_OSC3_TO_PITCH = 51  # osc3's wave to osc1's and osc2's pitch, semitones at full swing
A_OSC3_TO_CUTOFF = 52  # osc3's wave to the cutoff, octaves at full swing
# Unison and tolerances (_kernel._note_on expands a note into its unison copies).
A_UNISON = 53  # copies of each note, 1 to UNISON_MAX (heavy patches: UNISON_HEAVY_MAX)
A_UNISON_DETUNE = 54  # cents from the lowest copy to the highest
A_UNISON_SPREAD = 55  # stereo spread of the copies, 0 to 1
A_TOLERANCE = 56  # voice-to-voice variation, 0 to 1, drawn at each note's start
# The filter section's extras.
A_HIGHPASS = 57  # the pre-filter high-pass's cutoff, Hz; 0: off (Synth's None)
A_AMP_SOURCE = 58  # what drives the VCA: 0 the amp ADSR, 1 the filter ADSR, 2 the gate
UNISON_MAX = 8
UNISON_HEAVY_MAX = 4  # with osc3, sync or cross-modulation on

# The analog kind's pitch bend, semitones (glided): Synth.play writes it from a MIDI input's
# pitch-bend messages. Not a Synth attribute; a new Synth starts at 0. It sits past every
# classic-synth control (slots 38 to 58), so those keep their places.
A_BEND = 59
# The Juno's LFO: lfo_mode 0 ("key") restarts each voice's own LFO at its note-on;
# 1 ("free") makes every voice read its instrument's one free-running LFO (LFO_OFF).
# lfo_delay fades each voice's LFO depth in over that many seconds after its note-on.
A_LFO_MODE = 60
A_LFO_DELAY = 61
# osc1_model: 0 "vco" (free-running, drifting), 1 "dco" (the Juno-60's DCO: _kernel).
A_OSC1_MODEL = 62
# env_model: 0 "analog" (dsp.env's ratios), 1 "juno" (the Juno-60's IR3R01 RC envelope).
A_ENV_MODEL = 63
assert A_ENV_MODEL < PARAM_W - P_CTRL  # 64 of the 80 control slots

# The sfx kind's controls (kiln.Sfx), at P_CTRL + SFX_*: sfxr's parameter set, in seconds,
# Hz and octaves (dsp.sfxr documents each one). The kernel reads them all at each hit.
SFX_WAVE = 0
SFX_ATTACK = 1
SFX_SUSTAIN = 2
SFX_PUNCH = 3
SFX_DECAY = 4
SFX_TUNE = 5
SFX_MIN_FREQ = 6
SFX_SLIDE = 7
SFX_DELTA_SLIDE = 8
SFX_VIBRATO_DEPTH = 9
SFX_VIBRATO_RATE = 10
SFX_ARP = 11
SFX_ARP_TIME = 12
SFX_PULSE_WIDTH = 13
SFX_PULSE_WIDTH_SWEEP = 14
SFX_REPEAT = 15
SFX_PHASER_DELAY = 16
SFX_PHASER_SWEEP = 17
SFX_CUTOFF = 18
SFX_CUTOFF_SWEEP = 19
SFX_RESONANCE = 20
SFX_HP_CUTOFF = 21
SFX_HP_SWEEP = 22

# The sample pool (kiln.Sample; layout and protocol above).
SAMPLE_POOL_LEN = 2**23  # float32 samples: 32 MB, about 87 s of stereo at 48 kHz
SAMPLE_RELEASE_S = 0.005  # a stopped voice fades out over this (raised cosine)
# The sample kind's controls (kiln.Sample), at P_CTRL + SM_*.
SM_OFFSET = 0  # its first float32 sample in the pool
SM_FRAMES = 1  # its frames
SM_CHANNELS = 2  # 1 or 2, interleaved
SM_RATE = 3  # the rate it was resampled to at load, Hz
SM_SPEED = 4  # playback speed (2: an octave up, half as long), glided
SM_PAN = 5  # a stereo file's balance, -1 to 1, glided (a mono one pans on its bus, P_PAN)
SM_LOOP = 6  # 1: wrap at the end
SM_PAIR = 7  # the instrument slot whose bus takes the right channel (a stereo file)
SM_PAIR_GEN = 8  # that instrument's generation (P_GEN), so a reused slot is never fed
# A sample voice's state, from V_STATE.
SV_POS = 0  # position in the file, frames
SV_GAIN = 1  # glided volume
SV_PAN = 2  # glided balance (stereo)
SV_SPEED = 3  # glided speed
SV_RELEASE = 4  # 0, or 1 + samples into the release (gate 0: a stop, a steal, a drop)
SV_OFFSET = 5  # the run it plays, copied at its start: first sample, frames, channels, rate
SV_FRAMES = 6
SV_CHANNELS = 7
SV_RATE = 8
SV_LEN = 9  # the state's length (a sample voice's row uses SV_LEN slots from V_STATE)

# Control glide time constant, seconds.
GLIDE_S = 0.005

DEFAULT_SAMPLE_RATE = 48000
DEFAULT_BUFFER_SIZE = 256
DEFAULT_OUTPUT_CHANNELS = 2

# The build stamp. The last header slot never moves, so a kernel built for any layout
# reads its stamp from the same place.
H_LAYOUT = 63  # pinned: the stamp's slot must never move
assert H_LAYOUT == HEADER_LEN - 1, "H_LAYOUT must stay the last header slot"


_JIT_DECORATORS = frozenset({"njit", "jit", "cfunc", "intrinsic", "vectorize", "guvectorize"})


def _scan(tree: ast.AST, package: str) -> tuple[set[str], bool]:
    """The kiln modules a parsed source imports, at any depth, and whether it compiles code.

    Walks statements only (imports and decorated functions are statements, and
    skipping the expressions halves the cost of the walk). A lazy import inside a
    function counts as an import.
    """
    found: set[str] = set()
    jit = False
    todo = [tree]
    while todo:
        node = todo.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Import):
                found.update(alias.name for alias in child.names)
            elif isinstance(child, ast.ImportFrom):
                base = child.module or ""
                if child.level:  # a relative import: climb from the importing package
                    parts = package.split(".")
                    parts = parts[: len(parts) - child.level + 1]
                    base = ".".join([*parts, *([child.module] if child.module else [])])
                found.add(base)
                found.update(f"{base}.{alias.name}" for alias in child.names)
            elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                for decorator in child.decorator_list:
                    target = decorator.func if isinstance(decorator, ast.Call) else decorator
                    name = (
                        target.attr
                        if isinstance(target, ast.Attribute)
                        else getattr(target, "id", "")
                    )
                    jit = jit or name in _JIT_DECORATORS
                todo.append(child)
            elif isinstance(child, ast.stmt | ast.excepthandler | ast.match_case):
                todo.append(child)
    return {name for name in found if name.startswith("kiln.")}, jit


def _compiled_sources(folder: Path) -> list[Path]:
    """The source files that compiled code depends on, found from the sources themselves.

    Compiled code is every module with a function under ``@njit``, ``@cfunc``,
    ``@intrinsic`` or the like; what it depends on is those modules and every kiln
    module they import, transitively (a constant imported into compiled code is
    frozen into it, as the stamp's note above says). Nothing is listed by hand, so a
    new compiled module, or a new import in one, is hashed the day it is written.
    The two re-exporting ``__init__`` files, ``kiln`` and ``kiln.sound``, are the
    only imports left out: they hold no compiled code and import everything.
    """
    root = folder.parent.parent  # the folder that holds the ``kiln`` package
    skipped = {"kiln", "kiln.sound"}

    def module_file(name: str) -> Path | None:
        base = root.joinpath(*name.split("."))
        for candidate in (base.with_suffix(".py"), base / "__init__.py"):
            if candidate.is_file():
                return candidate
        return None

    def package_of(path: Path) -> str:
        parts = path.relative_to(root).with_suffix("").parts
        return ".".join(parts if path.name == "__init__.py" else parts[:-1])

    scans = {}  # parsed on demand: a file that names no decorator is read only if reached

    def scan(path: Path) -> tuple[set[str], bool]:
        if path not in scans:
            scans[path] = _scan(ast.parse(path.read_bytes()), package_of(path))
        return scans[path]

    todo = [folder / "_shared.py"]  # holds every layout constant
    for path in sorted(folder.rglob("*.py")):
        source = path.read_bytes()
        if any(word.encode() in source for word in _JIT_DECORATORS) and scan(path)[1]:
            todo.append(path)
    seen = set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for name in scan(path)[0] - skipped:
            target = module_file(name)
            if target is not None and target not in seen:
                todo.append(target)
    return sorted(seen)


def _layout_id(folder: Path | None = None) -> float:
    """Hashes every constant above and the sources compiled code depends on into a stamp.

    A stamp of 48 bits, exact in float64. An edit to anything else in kiln.sound (a
    preset, a docstring, the sequencer) leaves it, and the Numba cache, alone.
    """
    digest = hashlib.sha256()
    constants = sorted(
        (name, value)
        for name, value in globals().items()
        if name.isupper() and isinstance(value, int | float)
    )
    digest.update(repr(constants).encode())
    folder = folder or Path(__file__).parent
    for path in _compiled_sources(folder):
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

# Every page is touched now, at import, so the audio thread never takes a page fault on
# first use (76 MB; effect memory is the bulk of it, voice memory 8 MB).
block = np.empty(BLOCK_LEN, dtype=np.float64)
block.fill(0.0)
block[H_SR] = DEFAULT_SAMPLE_RATE
block[H_BUFFER] = DEFAULT_BUFFER_SIZE
block[H_OUT_CH] = DEFAULT_OUTPUT_CHANNELS
block[H_OUT_GAIN] = 1.0
block[H_LAYOUT] = LAYOUT_ID
block[LIM_OFF + LIM_CEILING] = LIMITER_CEILING_DB
block[LIM_OFF + LIM_RELEASE] = LIMITER_RELEASE_S
block[LIM_OFF + LIM_LOOKAHEAD] = LIMITER_LOOKAHEAD_S
block[LIM_OFF + LIM_REDUCTION] = 1.0
# One reference no module owns, never dropped: a stream given up in its stop (#46), or one
# left running at exit, may call back into the block while the interpreter clears the
# modules (here and the engine's _stream_block and _stuck).
ctypes.pythonapi.Py_IncRef(ctypes.py_object(block))

_free_slots = list(range(MAX_INSTR))  # first in, first out: a slot is reused as late as possible
_free_effects = list(range(FX_SLOTS))
_free_memory = [(0, FX_MEM_LEN)]  # (offset, length) in the effect memory, sorted, merged


def slot_in_use() -> bool:
    """Whether an instrument or effect holds a slot (so a collection could release it)."""
    return len(_free_slots) < MAX_INSTR or len(_free_effects) < FX_SLOTS


# The sample pool: None until the first Sample.load, then kept for ever (its address is in
# the header). Its free runs, and the runs of dropped Samples: (offset, length, H_FRAMES).
pool: np.ndarray | None = None
_free_pool = [(0, SAMPLE_POOL_LEN)]
_pending_samples: list = []
# Effects dropped but not yet reusable: (slot, offset, memory, H_FRAMES when dropped).
_pending_effects: list = []
RECLAIM_BUFFERS = 2  # a dropped effect's slot and memory wait this many buffers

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


def apply_settings(
    sample_rate: int, buffer_size: int, output_channels: int, input_channels: int
) -> None:
    """Writes a stream's settings into the block header, for the kernel and the Sequencer."""
    block[H_SR] = sample_rate
    block[H_BUFFER] = buffer_size
    block[H_OUT_CH] = output_channels
    block[H_IN_CH] = input_channels


def engine_running() -> bool:
    """Whether a device stream is running; False when none was ever opened (nothing loaded)."""
    engine = sys.modules.get("kiln.sound._engine")
    return engine is not None and engine.is_running()


def clamped(value, low: float, high: float, name: str) -> float:
    """``value`` as a float clamped to ``[low, high]``; a ValueError naming ``name`` for NaN."""
    value = float(value)
    if math.isnan(value):
        raise ValueError(f"{name} cannot be NaN")
    return min(max(value, low), high)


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


def publish() -> None:
    """Bumps the control sequence counter.

    Called after every control or note write; the kernel logs when it first sees each value.
    """
    block[H_CTRL_SEQ] += 1.0


class SlotsExhausted(RuntimeError):  # noqa: N818
    """Every param-block row is in use."""


def alloc_slot() -> int:
    """Takes a free param-block row. Raises SlotsExhausted (a RuntimeError) when all are in use.

    The longest-free row whose voices have all finished, so a dropped instrument's notes
    fade out undisturbed; if every free row still sounds, the longest-free one.
    """
    if not _free_slots:
        raise SlotsExhausted(f"too many instruments: Kiln plays at most {MAX_INSTR} at once")
    voices = block[VOICE_OFF:PARAM_OFF].reshape(MAX_VOICES, VOICE_W)
    sounding = set(voices[voices[:, V_ACTIVE] != 0.0, V_INSTR].astype(int).tolist())
    i = next((i for i, slot in enumerate(_free_slots) if slot not in sounding), 0)
    slot = _free_slots.pop(i)
    block[LFO_OFF + slot * LF_W : LFO_OFF + (slot + 1) * LF_W] = 0.0  # a fresh free LFO
    return slot


def free_slot(slot: int) -> None:
    """Releases instrument ``slot``'s notes and returns its row to the free list."""
    block[param(slot, P_ACTIVE)] = 0.0
    publish()
    _free_slots.append(slot)


def limiter_latency() -> int:
    """Samples the master limiter delays the output by: its lookahead (``dsp.fx.limiter``)."""
    lookahead = min(max(float(block[LIM_OFF + LIM_LOOKAHEAD]), 0.0), LIM_MAX_S)
    return min(int(round(lookahead * block[H_SR])), LIM_LEN - 2)


def chain(row: int) -> int:
    """Returns the block offset of chain row ``row`` (an instrument slot, or ``MASTER``)."""
    return CHAIN_OFF + row * CHAIN_W


def alloc_effect(memory: int) -> tuple[int, int]:
    """Takes a free effect slot and ``memory`` slots of effect memory (first fit).

    Dropped effects come back first (``reclaim_effects``). Returns:
        (slot, block offset of the memory).

    Raises:
        RuntimeError: Every effect slot, or the effect memory, is in use.
    """
    reclaim_effects()
    if not _free_effects:
        raise RuntimeError(f"too many effects: Kiln runs at most {FX_SLOTS} at once")
    offset = _take(_free_memory, memory)
    if offset is not None:
        return _free_effects.pop(0), FX_MEM_OFF + offset
    raise RuntimeError("out of effect memory: drop some effects (delays and reverbs take the most)")


def release_effect(slot: int, offset: int, memory: int) -> None:
    """Queues a dropped effect's slot and memory for reuse. Safe in ``__del__``.

    It only appends to a list: the garbage collector may call it in the middle of
    an allocation. The audio thread may still be in the buffer that used the effect,
    so ``reclaim_effects`` frees it ``RECLAIM_BUFFERS`` buffers later.
    """
    _pending_effects.append((slot, offset, memory, block[H_FRAMES]))


def reclaim_effects() -> None:
    """Frees the dropped effects the audio thread is done with (all, when no stream runs)."""
    running = engine_running()
    wait = RECLAIM_BUFFERS * block[H_BUFFER]
    for _ in range(len(_pending_effects)):  # appends during the loop wait for the next call
        slot, offset, memory, dropped = _pending_effects[0]
        if running and block[H_FRAMES] - dropped < wait:
            break
        _pending_effects.pop(0)
        _free_effect(slot, offset, memory)


def _free_effect(slot: int, offset: int, memory: int) -> None:
    """Marks effect ``slot`` free (the kernel skips it) and gives its memory back."""
    block[FXP_OFF + slot * FXP_W + FXP_TYPE] = FX_NONE
    _free_effects.append(slot)
    if memory:
        _give_back(_free_memory, offset - FX_MEM_OFF, memory)


def _take(free: list, size: int) -> int | None:
    """Takes ``size`` from the first run of the free list ``free`` that is long enough.

    Returns the run's first offset, or ``None`` when no run fits (``free`` is unchanged).
    """
    for i, (offset, length) in enumerate(free):
        if length >= size:
            if length == size:
                del free[i]
            else:
                free[i] = (offset + size, length - size)
            return offset
    return None


def _merge_runs(free: list) -> None:
    """Sorts the free list ``free`` and merges the runs that touch."""
    free.sort()
    merged = [free[0]]
    for start, size in free[1:]:
        last_start, last_size = merged[-1]
        if last_start + last_size == start:
            merged[-1] = (last_start, last_size + size)
        else:
            merged.append((start, size))
    free[:] = merged


def _give_back(free: list, offset: int, length: int) -> None:
    """Adds the run ``(offset, length)`` to the free list ``free``, kept sorted and merged."""
    free.append((offset, length))
    _merge_runs(free)


def alloc_sample(length: int, name: str = "the file") -> int:
    """Takes ``length`` float32 samples of the sample pool (first fit); returns the offset.

    The pool is allocated by the first call that fits, so nothing is spent before a
    file is loaded. Dropped Samples come back first (``reclaim_samples``).

    Args:
        length: Float32 samples needed (frames times channels).
        name: What needs them, for the error message.

    Raises:
        ValueError: The pool has no free run that long; the message gives the sizes.
    """
    reclaim_samples()
    offset = _take(_free_pool, length)
    if offset is not None:
        _make_pool()
        return offset
    free = sum(size for _, size in _free_pool)
    megabytes = 4 / 2**20  # float32 samples to MB
    where = "" if free < length else ", but not in one piece"
    raise ValueError(
        f"{name} needs {length * megabytes:.1f} MB of the sample pool, which has"
        f" {free * megabytes:.1f} MB of {SAMPLE_POOL_LEN * megabytes:.0f} MB free{where}:"
        " drop some Samples, or load a shorter file"
    )


def _make_pool() -> None:
    """Allocates the sample pool once, touching every page, and publishes its address."""
    global pool
    if pool is not None:
        return
    from kiln.sound._atomics import publish

    pool = np.empty(SAMPLE_POOL_LEN, dtype=np.float32)
    pool.fill(0.0)  # every page now, so the audio thread never takes a page fault on it
    block[H_POOL_LEN] = SAMPLE_POOL_LEN
    # One reference no module owns, never dropped, as the block has: the callback reads
    # the pool by its address.
    ctypes.pythonapi.Py_IncRef(ctypes.py_object(pool))
    publish(block, H_POOL, float(pool.ctypes.data))  # 48-bit addresses: exact in float64


def release_sample(offset: int, length: int) -> None:
    """Queues a dropped Sample's run of the pool for reuse. Safe in ``__del__``.

    It only appends to a list, as ``release_effect`` does; ``reclaim_samples`` frees it
    once no voice reads it.
    """
    _pending_samples.append((offset, length, block[H_FRAMES]))


def reclaim_samples() -> None:
    """Frees the dropped Samples' runs that no voice reads any more.

    A run is free once no sample voice holds it and, while a stream runs (or is stuck
    busy), its voices' release and ``RECLAIM_BUFFERS`` buffers have passed on the sample
    clock.
    """
    if not _pending_samples:
        return
    running = engine_running()
    wait = SAMPLE_RELEASE_S * block[H_SR] + RECLAIM_BUFFERS * block[H_BUFFER]
    voices = block[VOICE_OFF:PARAM_OFF].reshape(MAX_VOICES, VOICE_W)
    playing = (voices[:, V_ACTIVE] != 0.0) & (voices[:, V_KIND] == KIND_SAMPLE)
    held = set(voices[playing, V_STATE + SV_OFFSET].astype(int).tolist())
    for _ in range(len(_pending_samples)):  # appends during the loop wait for the next call
        offset, length, dropped = _pending_samples.pop(0)
        if offset in held or (running and block[H_FRAMES] - dropped < wait):
            _pending_samples.append((offset, length, dropped))
        else:
            _give_back(_free_pool, offset, length)


# The bank's rows as Python last wrote them (publish_bank copies them into the free half),
# and the runs of rows no Voices holds: (first row, rows), sorted and merged.
bank_rows = np.zeros((BANK_MAX, BANK_W))
_free_bank = [(0, BANK_MAX)]
# Runs given back, not yet merged: (first row, rows, the sample clock then). free_bank only
# appends; a run stays out of _free_bank (held, so still published) while it fades out.
_dropped_bank: list = []


def alloc_bank(rows: int) -> int:
    """Takes a run of ``rows`` free rows of the bank table (first fit); returns its first row.

    Raises:
        RuntimeError: No free run is that long, even with the runs still fading out.
    """
    for fading in (False, True):  # a run still fading, only when nothing else fits
        _merge_bank(fading)
        first = _take(_free_bank, rows)
        if first is not None:
            return first
    free = sum(length for _, length in _free_bank)
    raise RuntimeError(
        f"the bank has {free} free rows of {BANK_MAX}, none {rows} in a row: drop a Voices"
        " (or give it a smaller bank)"
    )


def free_bank(first: int, rows: int) -> None:
    """Gives a run of rows back, silent from the next publication. Safe in a finalizer.

    It only zeroes the rows' levels and appends to a list: the garbage collector may call
    it in the middle of an allocation. The rows keep their pitch, pan and rule, so a bank
    still fading out when another ``Voices`` publishes fades at its own pitch (a new owner's
    rows start silent, at their own). The rows stay published until the bank voice's fade
    (``AG_FADE_S``) is over on the sample clock, then are merged back at the next
    ``alloc_bank`` or ``publish_bank``.
    """
    bank_rows[first : first + rows, BK_LEVEL] = 0.0
    _dropped_bank.append((first, rows, block[H_FRAMES]))


def _merge_bank(fading: bool = False) -> None:
    """Merges the dropped runs whose fade is over (all of them, if ``fading``) into
    ``_free_bank``. A run waits ``AG_FADE_S`` and ``RECLAIM_BUFFERS`` buffers (the audio
    thread may start the fade a buffer late) of the sample clock after it was dropped."""
    wait = AG_FADE_S * block[H_SR] + RECLAIM_BUFFERS * block[H_BUFFER]
    for _ in range(len(_dropped_bank)):  # appends during the loop wait for the next call
        first, rows, dropped = _dropped_bank.pop(0)
        if fading or not 0.0 <= block[H_FRAMES] - dropped < wait:
            _free_bank.append((first, rows))
        else:
            _dropped_bank.append((first, rows, dropped))
    if _free_bank:
        _merge_runs(_free_bank)


def publish_bank() -> None:
    """Publishes ``bank_rows`` through the seqlock: the free half, then the version.

    Only the rows up to the last one a Voices holds (or a dropped one still fading out)
    are copied. Main thread only.
    """
    from kiln.sound._atomics import publish

    _merge_bank()
    last = _free_bank[-1] if _free_bank else (BANK_MAX, 0)
    count = last[0] if last[0] + last[1] == BANK_MAX else BANK_MAX
    version = block[BANK_OFF]
    # A fence first (republishing the same version), so the writes below cannot become
    # visible before the last publication.
    publish(block, BANK_OFF, version)
    half = BANK_OFF + 1 + ((int(version) + 1) & 1) * BANK_HALF
    block[half + 1 : half + 1 + count * BANK_W] = bank_rows[:count].ravel()
    block[half] = count
    publish(block, BANK_OFF, version + 1.0)
