"""mix(): the one compiled kernel that renders every buffer, live or offline.

The real-time callback (``_engine``) and the offline renderer (``offline``)
both call ``mix`` with the shared block (``_shared.block``), so what a test
hears offline is what the speaker plays. ``mix`` runs on the audio thread: it
never allocates, locks or touches Python objects.

Per buffer it:

1. counts the buffer against the stream clock (``H_CALLS``, ``H_T0``,
   ``H_TLAST``) and logs a new control sequence number, if any;
2. stops the voices of dropped instruments (``_reap``);
3. in chunks that end on the sample of the next scheduled event: applies the
   events due, allocating and stealing voices (``_drain_events``, protocol in
   ``_shared``), then runs every active voice by its ``kind`` into the scratch
   mix bus;
4. clips the bus to +-1 (NaN to 0), writes it to every output channel times the device
   gain, and copies the bus and the first input channel into the analysis ring.

Voice kinds
-----------

Every kind's ``KIND_*`` value is pre-assigned in ``_shared``, so slices that add kinds
in parallel never collide:

    | Kind       | Value | Slice  | DSP                                                  |
    |------------|-------|--------|------------------------------------------------------|
    | saw        | 0     | item 1 | 4 detuned naive saws -> 2 one-pole lowpasses -> gate |
    | analog     | 1     | item 3 | the classic analog voice (reserved)                  |
    | pluck      | 2     | item 5 | Karplus-Strong (reserved)                            |
    | sfx        | 3     | item 5 | sfxr (reserved)                                      |
    | user       | 16+   | item 4 | ``@kiln.voice`` kinds (reserved)                     |

Implementing a kind means a ``_start_<kind>`` (initial state when a voice
starts from silence), a ``_render_<kind>`` (adds ``n`` samples to the bus and
clears ``V_ACTIVE`` when it has decayed) and a branch in both dispatches.

State slots per kind, from ``V_STATE`` (the single source of truth):

    | Kind | 0..3        | 4   | 5   | 6   | 7    | 8      | 9      |
    |------|-------------|-----|-----|-----|------|--------|--------|
    | saw  | saw phases  | lp1 | lp2 | env | freq | cutoff | volume |

``freq``, ``cutoff`` and ``volume`` here are the voice's glided copies of its
targets. The saw kind's controls (``P_CTRL + k``): 0 ``cutoff`` in Hz.

The saw kind is the engine probe's voice: four naive sawtooths detuned by
-0.6, -0.2, +0.2 and +0.6 percent, through two cascaded one-pole lowpasses at
the cutoff, times a gate envelope (5 ms attack, 30 ms release time constants).
Pitch, cutoff and volume glide with a 5 ms time constant (``GLIDE_S``). It
aliases (the saws are naive); item 3 replaces it with band-limited units.
"""

import math

from numba import njit

from kiln.sound import _cache
from kiln.sound._atomics import fence
from kiln.sound._shared import (
    AGE_STEP,
    CTRL_LOG_LEN,
    CTRL_LOG_OFF,
    CTRL_LOG_W,
    EV_NOTE_OFF,
    EV_NOTE_ON,
    EVENT_CAP,
    EVENT_OFF,
    EVENT_W,
    GLIDE_S,
    H_CALLS,
    H_CTRL_LOGN,
    H_CTRL_SEEN,
    H_CTRL_SEQ,
    H_EV_READ,
    H_EV_WRITE,
    H_FRAMES,
    H_IN_CH,
    H_LAYOUT,
    H_NOTES_ON,
    H_OUT_CH,
    H_OUT_GAIN,
    H_RING_POS,
    H_SCHED_N,
    H_SR,
    H_STEALS,
    H_T0,
    H_TLAST,
    KIND_SAW,
    LAYOUT_ID,
    MAX_FRAMES,
    MAX_INSTR,
    MAX_VOICES,
    P_ACTIVE,
    P_CTRL,
    P_GEN,
    P_KIND,
    P_POLYPHONY,
    P_VOLUME,
    PARAM_OFF,
    PARAM_W,
    RING_LEN,
    RING_OFF,
    SCHED_CAP,
    SCHED_OFF,
    SCHED_W,
    SCRATCH_OFF,
    V_ACTIVE,
    V_AGE,
    V_FREQ,
    V_GATE,
    V_GEN,
    V_INSTR,
    V_KIND,
    V_STATE,
    V_VELOCITY,
    VOICE_OFF,
    VOICE_W,
)

# Events handled per buffer at most: a burst beyond it spills into the next buffers
# instead of overrunning this one (about 0.2 ms of drain work in the worst case).
EVENT_BUDGET = 256
DEFER_SEQ = 2.0**52  # deferred events get seq numbers below every queue index
NOTE_MATCH = 2.0 ** (0.25 / 12.0) - 1.0  # note_off(freq) matches within a quarter semitone

# Saw kind.
SAW_DETUNE = 0.004  # ratio step between the four saws
SAW_ATTACK_S = 0.005
SAW_RELEASE_S = 0.030
SAW_SILENT = 1e-6  # envelope level (-120 dB) below which a released voice stops
# State slots.
S_PHASE = 0
S_LP1 = 4
S_LP2 = 5
S_ENV = 6
S_FREQ = 7
S_CUT = 8
S_VOL = 9
CTRL_CUTOFF = 0

_JIT = {"cache": True, "nogil": True, "error_model": "numpy"}

_cache.clear_stale()  # before anything below compiles or loads from the cache


@njit(**_JIT)
def _settle(x, target):
    """Snaps glide ``x`` to ``target`` within 1e-9, so a glide to 0 never goes subnormal."""
    return target if abs(target - x) <= 1e-9 * max(1.0, abs(target)) else x


@njit(**_JIT)
def _start_saw(block, v, p):
    s = v + V_STATE
    block[s + S_PHASE] = 0.0
    block[s + S_PHASE + 1] = 0.37
    block[s + S_PHASE + 2] = 0.61
    block[s + S_PHASE + 3] = 0.83
    block[s + S_LP1] = 0.0
    block[s + S_LP2] = 0.0
    block[s + S_ENV] = 0.0
    block[s + S_FREQ] = block[v + V_FREQ]
    block[s + S_CUT] = block[p + P_CTRL + CTRL_CUTOFF]
    block[s + S_VOL] = block[p + P_VOLUME]


@njit(**_JIT)
def _render_saw(block, v, n, sr, k_glide):
    p = PARAM_OFF + int(block[v + V_INSTR]) * PARAM_W
    s = v + V_STATE
    freq_t = block[v + V_FREQ]
    gate = block[v + V_GATE]
    velocity = block[v + V_VELOCITY]
    cut_t = block[p + P_CTRL + CTRL_CUTOFF]
    vol_t = block[p + P_VOLUME]
    k_attack = 1.0 - math.exp(-1.0 / (SAW_ATTACK_S * sr))
    k_release = 1.0 - math.exp(-1.0 / (SAW_RELEASE_S * sr))
    w = 2.0 * math.pi / sr
    cut_max = 0.45 * sr
    p0 = block[s + S_PHASE]
    p1 = block[s + S_PHASE + 1]
    p2 = block[s + S_PHASE + 2]
    p3 = block[s + S_PHASE + 3]
    lp1 = block[s + S_LP1]
    lp2 = block[s + S_LP2]
    env = block[s + S_ENV]
    f = block[s + S_FREQ]
    c = block[s + S_CUT]
    vol = block[s + S_VOL]
    for j in range(n):
        f += k_glide * (freq_t - f)
        c += k_glide * (cut_t - c)
        vol += k_glide * (vol_t - vol)
        env += (k_attack if gate > env else k_release) * (gate - env)
        inc = f / sr
        p0 += inc * (1.0 - 1.5 * SAW_DETUNE)
        p1 += inc * (1.0 - 0.5 * SAW_DETUNE)
        p2 += inc * (1.0 + 0.5 * SAW_DETUNE)
        p3 += inc * (1.0 + 1.5 * SAW_DETUNE)
        p0 -= math.floor(p0)
        p1 -= math.floor(p1)
        p2 -= math.floor(p2)
        p3 -= math.floor(p3)
        x = 0.5 * (p0 + p1 + p2 + p3) - 1.0  # the mean of four saws in [-1, 1)
        a = 1.0 - math.exp(-w * min(max(c, 10.0), cut_max))
        lp1 += a * (x - lp1)
        lp2 += a * (lp1 - lp2)
        block[SCRATCH_OFF + j] += lp2 * env * velocity * vol
    block[s + S_PHASE] = p0
    block[s + S_PHASE + 1] = p1
    block[s + S_PHASE + 2] = p2
    block[s + S_PHASE + 3] = p3
    block[s + S_LP1] = lp1
    block[s + S_LP2] = lp2
    block[s + S_ENV] = env
    block[s + S_FREQ] = f
    block[s + S_CUT] = c
    block[s + S_VOL] = _settle(vol, vol_t)
    if gate == 0.0 and env < SAW_SILENT:
        block[v + V_ACTIVE] = 0.0


@njit(**_JIT)
def _start(block, v, p):
    """Initialises voice ``v``'s state for its kind (a voice starting from silence)."""
    kind = int(block[v + V_KIND])
    if kind == KIND_SAW:
        _start_saw(block, v, p)


@njit(**_JIT)
def _reap(block):
    """Stops the voices of instruments that are gone.

    A voice whose instrument slot now belongs to another instrument (``V_GEN`` is
    not the slot's ``P_GEN``) stops at once: its state means nothing to the new
    owner's kind. A voice whose instrument was dropped (``P_ACTIVE`` is 0) is
    released, and fades out like any note.
    """
    for k in range(MAX_VOICES):
        v = VOICE_OFF + k * VOICE_W
        if block[v + V_ACTIVE] != 0.0:
            p = PARAM_OFF + int(block[v + V_INSTR]) * PARAM_W
            if block[v + V_GEN] != block[p + P_GEN]:
                block[v + V_ACTIVE] = 0.0
            elif block[p + P_ACTIVE] == 0.0:
                block[v + V_GATE] = 0.0


@njit(**_JIT)
def _fresh(block, v):
    """True while voice ``v``'s note has not rendered a sample yet (see ``AGE_STEP``)."""
    return block[v + V_AGE] < 0.5


@njit(**_JIT)
def _held(block, slot, gen, newest):
    """Returns (count, voice) of instrument ``slot``'s held notes; voice is the oldest or newest.

    The voice is -1 when nothing is held.
    """
    count = 0
    found = -1
    best = 0.0
    for k in range(MAX_VOICES):
        v = VOICE_OFF + k * VOICE_W
        if (
            block[v + V_ACTIVE] != 0.0
            and block[v + V_GATE] > 0.0
            and int(block[v + V_INSTR]) == slot
            and block[v + V_GEN] == gen
        ):
            count += 1
            age = block[v + V_AGE]
            if found < 0 or (age < best if newest else age > best):
                found = v
                best = age
    return count, found


@njit(**_JIT)
def _free_voice(block):
    """Returns a voice row for a new note, or -1 when every candidate has not sounded yet.

    An idle row if there is one; otherwise the table is full and the oldest voice
    is reused, a released one before a held one.
    """
    victim = -1
    victim_released = False
    victim_age = 0.0
    for k in range(MAX_VOICES):
        v = VOICE_OFF + k * VOICE_W
        if block[v + V_ACTIVE] == 0.0:
            return v
        if _fresh(block, v):
            continue
        released = block[v + V_GATE] == 0.0
        age = block[v + V_AGE]
        if (
            victim < 0
            or (released and not victim_released)
            or (released == victim_released and age > victim_age)
        ):
            victim = v
            victim_released = released
            victim_age = age
    if victim >= 0:
        block[H_STEALS] += 1.0
    return victim


@njit(**_JIT)
def _note_on(block, slot, p, freq, velocity, started):
    """Plays a note on instrument ``slot``. Returns False to wait for the next buffer.

    Polyphony ``n`` holds at most ``n`` notes: a note beyond that releases the
    instrument's oldest held note (voice stealing). Polyphony 1 is mono legato: a
    note while one is held retunes that voice, which glides to the new pitch and
    keeps its envelope and velocity; with nothing held, the note starts fresh.
    """
    gen = block[p + P_GEN]
    poly = max(1, int(block[p + P_POLYPHONY]))
    age = -started * AGE_STEP
    keep = 1 if poly == 1 else poly - 1  # held notes that may stay beside this one
    while True:
        count, oldest = _held(block, slot, gen, False)
        if count <= keep:
            break
        if _fresh(block, oldest):
            return False
        block[oldest + V_GATE] = 0.0
        block[H_STEALS] += 1.0
    if poly == 1:
        count, v = _held(block, slot, gen, True)
        if v >= 0:
            if _fresh(block, v):
                return False
            block[v + V_FREQ] = freq
            block[v + V_AGE] = age
            block[H_NOTES_ON] += 1.0
            return True
    v = _free_voice(block)
    if v < 0:
        return False
    block[v + V_KIND] = block[p + P_KIND]
    block[v + V_ACTIVE] = 1.0
    block[v + V_INSTR] = slot
    block[v + V_GEN] = gen
    block[v + V_FREQ] = freq
    block[v + V_VELOCITY] = velocity
    block[v + V_GATE] = 1.0
    block[v + V_AGE] = age
    _start(block, v, p)
    block[H_NOTES_ON] += 1.0
    return True


@njit(**_JIT)
def _note_off(block, slot, gen, freq):
    """Releases instrument ``slot``'s held notes at ``freq``, within a quarter semitone (all if 0).

    Returns False, releasing nothing, while one of them has not sounded yet.
    """
    for apply in range(2):  # first check that every match has sounded, then release
        for j in range(MAX_VOICES):
            v = VOICE_OFF + j * VOICE_W
            if (
                block[v + V_ACTIVE] != 0.0
                and block[v + V_GATE] > 0.0
                and int(block[v + V_INSTR]) == slot
                and block[v + V_GEN] == gen
                and (freq == 0.0 or abs(block[v + V_FREQ] - freq) <= NOTE_MATCH * freq)
            ):
                if not apply and _fresh(block, v):
                    return False
                if apply:
                    block[v + V_GATE] = 0.0
    return True


@njit(**_JIT)
def _apply(block, e, started):
    """Applies the event record at offset ``e``: 0 means wait, 1 applied, 2 a note started.

    The events of a dropped instrument (its slot's generation moved on, or it is
    inactive) are applied as nothing.
    """
    instrument = block[e]
    kind = int(block[e + 1])
    slot = int(instrument % MAX_INSTR)
    gen = (instrument - slot) / MAX_INSTR
    p = PARAM_OFF + slot * PARAM_W
    if block[p + P_GEN] != gen or block[p + P_ACTIVE] == 0.0:
        return 1
    if kind == EV_NOTE_ON:
        return 2 if _note_on(block, slot, p, block[e + 2], block[e + 3], started) else 0
    if kind == EV_NOTE_OFF:
        return 1 if _note_off(block, slot, gen, block[e + 2]) else 0
    return 1


@njit(**_JIT)
def _defer(block, row, end, defers):
    """Moves schedule ``row`` to the next buffer's first sample (``end``), behind earlier deferrals.

    Deferred events take negative ``seq`` numbers in the order they were deferred, so on
    that sample they keep their order and fire before events scheduled there normally.
    """
    block[row + 4] = end
    block[row + 5] = defers - DEFER_SEQ
    return defers + 1


@njit(**_JIT)
def _drain_events(block, clock, end, waiting, defers, budget):
    """Applies the events due at sample ``clock``, in order.

    First the scheduled events now due, earliest ``(at, seq)`` first; then the queue,
    where an event for a later sample moves to the schedule and the rest apply at once.

    An event that must wait for a note that has not sounded yet (``_apply`` returns 0)
    moves to the schedule at ``end``, the next buffer's first sample, and its instrument's
    bit is set in ``waiting``: that instrument's later events in this buffer follow it
    there, in order. Every other instrument keeps playing on its own samples.

    ``budget`` caps the events handled in one buffer (``EVENT_BUDGET``); past it, and when
    a waiting event finds the schedule full, the rest stay queued for the next buffer
    (``blocked``). The queue's consumer side (protocol in ``_shared``): read the write
    index, fence, read the records, fence, publish the read index.

    Returns:
        (next due time or infinity, waiting, defers, budget, blocked)
    """
    started = 0
    while budget > 0:
        best = -1
        n = int(block[H_SCHED_N])
        for i in range(n):
            e = SCHED_OFF + i * SCHED_W
            if block[e + 4] <= clock and (
                best < 0
                or block[e + 4] < block[best + 4]
                or (block[e + 4] == block[best + 4] and block[e + 5] < block[best + 5])
            ):
                best = e
        if best < 0:
            break
        budget -= 1
        slot = int(block[best] % MAX_INSTR)
        if (waiting >> slot) & 1:
            defers = _defer(block, best, end, defers)
            continue
        result = _apply(block, best, started)
        if result == 0:
            waiting |= 1 << slot
            defers = _defer(block, best, end, defers)
            continue
        started += result - 1
        last = SCHED_OFF + (n - 1) * SCHED_W  # remove: the last row takes its place
        for k in range(SCHED_W):
            block[best + k] = block[last + k]
        block[H_SCHED_N] = n - 1

    blocked = budget <= 0
    w = block[H_EV_WRITE]
    fence()
    r = block[H_EV_READ]
    while r < w and not blocked:
        e = EVENT_OFF + int(r % EVENT_CAP) * EVENT_W
        slot = int(block[e] % MAX_INSTR)
        result = 1
        if block[e + 4] <= clock and not (waiting >> slot) & 1:
            result = _apply(block, e, started)
            started += max(result - 1, 0)
        if block[e + 4] > clock or (waiting >> slot) & 1 or result == 0:
            n = int(block[H_SCHED_N])
            if n == SCHED_CAP:
                blocked = True  # the schedule is full: the event waits in the queue
                break
            row = SCHED_OFF + n * SCHED_W
            for k in range(EVENT_W):
                block[row + k] = block[e + k]
            block[row + 5] = r
            block[H_SCHED_N] = n + 1
            if block[row + 4] <= clock:  # due now, but its instrument waits
                waiting |= 1 << slot
                defers = _defer(block, row, end, defers)
        r += 1.0
        budget -= 1
        blocked = budget <= 0
    fence()
    block[H_EV_READ] = r

    next_at = math.inf
    for i in range(int(block[H_SCHED_N])):
        next_at = min(next_at, block[SCHED_OFF + i * SCHED_W + 4])
    return next_at, waiting, defers, budget, blocked


@njit(**_JIT)
def mix(block, out, inp, frames, now, dac):
    """Renders ``frames`` frames into ``out`` (interleaved float32), from the shared block.

    Args:
        block: The shared float64 block (``_shared.block``).
        out: ``frames * H_OUT_CH`` float32 samples to fill.
        inp: ``frames * H_IN_CH`` float32 input samples (empty when there is no input).
        frames: Frames in this buffer.
        now: Stream time of this buffer, seconds (PortAudio's currentTime).
        dac: When this buffer reaches the speaker, seconds (outputBufferDacTime).

    Returns:
        True; False, with ``out`` silent and the block untouched, when the block's
        ``H_LAYOUT`` stamp is not the one this kernel was compiled with (a stale cache).
    """
    if block[H_LAYOUT] != LAYOUT_ID:
        for j in range(out.shape[0]):
            out[j] = 0.0
        return False
    calls = block[H_CALLS]
    if calls == 0.0:
        block[H_T0] = now
    block[H_CALLS] = calls + 1.0
    block[H_TLAST] = now
    seq = block[H_CTRL_SEQ]
    if seq != block[H_CTRL_SEEN]:
        block[H_CTRL_SEEN] = seq
        e = CTRL_LOG_OFF + (int(block[H_CTRL_LOGN]) % CTRL_LOG_LEN) * CTRL_LOG_W
        block[e] = seq
        block[e + 1] = now
        block[e + 2] = dac
        block[e + 3] = block[H_FRAMES]
        block[H_CTRL_LOGN] += 1.0

    _reap(block)

    sr = block[H_SR]
    out_ch = int(block[H_OUT_CH])
    in_ch = int(block[H_IN_CH])
    gain = block[H_OUT_GAIN]
    k_glide = 1.0 - math.exp(-1.0 / (GLIDE_S * sr))
    clock = block[H_FRAMES]
    waiting = 0  # instruments whose events wait for the next buffer (one bit per slot)
    defers = 0
    budget = EVENT_BUDGET
    blocked = False
    done = 0
    while done < frames:
        n = min(MAX_FRAMES, frames - done)
        if not blocked:
            # Events fire on their sample: the chunk ends where the next one is due.
            next_at, waiting, defers, budget, blocked = _drain_events(
                block, clock + done, clock + frames, waiting, defers, budget
            )
            if not blocked and next_at < clock + done + n:
                n = max(1, int(math.ceil(next_at - clock - done)))
        for j in range(n):
            block[SCRATCH_OFF + j] = 0.0
        for k in range(MAX_VOICES):
            v = VOICE_OFF + k * VOICE_W
            if block[v + V_ACTIVE] != 0.0:
                kind = int(block[v + V_KIND])
                if kind == KIND_SAW:
                    _render_saw(block, v, n, sr, k_glide)
                block[v + V_AGE] += n
        pos = int(block[H_RING_POS])
        for j in range(n):
            y = block[SCRATCH_OFF + j]
            y = min(max(y, -1.0), 1.0) if y == y else 0.0  # NaN -> 0
            o = (done + j) * out_ch
            for c in range(out_ch):
                out[o + c] = y * gain
            r = (pos + j) % RING_LEN
            block[RING_OFF + r] = y
            has_input = in_ch > 0 and inp.shape[0] >= frames * in_ch
            block[RING_OFF + RING_LEN + r] = inp[(done + j) * in_ch] if has_input else 0.0
        fence()  # the samples become visible before the counter that announces them
        block[H_RING_POS] = pos + n
        done += n
    fence()  # everything this buffer wrote is visible before the clock that announces it
    block[H_FRAMES] = clock + frames
    return True
