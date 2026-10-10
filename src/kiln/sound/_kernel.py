"""mix(): the one compiled kernel that renders every buffer, live or offline.

The real-time callback (``_engine``) and the offline renderer (``offline``)
both call ``mix`` with the shared block (``_shared.block``), so what a test
hears offline is what the speaker plays. ``mix`` runs on the audio thread: it
never allocates, locks or touches Python objects.

Per buffer it:

1. counts the buffer against the stream clock (``H_CALLS``, ``H_T0``,
   ``H_TLAST``) and logs a new control sequence number, if any;
2. applies the notes from the param block (item 1, monophonic: instrument
   ``i`` plays voice row ``i``; item 2 drains the event queue here instead);
3. runs every active voice by its ``kind`` into the scratch mix bus;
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
    CTRL_LOG_LEN,
    CTRL_LOG_OFF,
    CTRL_LOG_W,
    GLIDE_S,
    H_CALLS,
    H_CTRL_LOGN,
    H_CTRL_SEEN,
    H_CTRL_SEQ,
    H_FRAMES,
    H_IN_CH,
    H_LAYOUT,
    H_OUT_CH,
    H_OUT_GAIN,
    H_RING_POS,
    H_SR,
    H_T0,
    H_TLAST,
    KIND_SAW,
    LAYOUT_ID,
    MAX_FRAMES,
    MAX_INSTR,
    MAX_VOICES,
    P_ACTIVE,
    P_CTRL,
    P_FREQ,
    P_GATE,
    P_KIND,
    P_NOTE_SEEN,
    P_NOTE_SEQ,
    P_VELOCITY,
    P_VOLUME,
    PARAM_OFF,
    PARAM_W,
    RING_LEN,
    RING_OFF,
    SCRATCH_OFF,
    V_ACTIVE,
    V_AGE,
    V_FREQ,
    V_GATE,
    V_INSTR,
    V_KIND,
    V_STATE,
    V_VELOCITY,
    VOICE_OFF,
    VOICE_W,
)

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
def _sync_notes(block):
    """Item 1: copies each instrument's monophonic note into its own voice row."""
    for i in range(MAX_INSTR):
        p = PARAM_OFF + i * PARAM_W
        v = VOICE_OFF + i * VOICE_W
        if block[p + P_ACTIVE] == 0.0:
            block[v + V_ACTIVE] = 0.0
            continue
        seq = block[p + P_NOTE_SEQ]
        new_note = seq != block[p + P_NOTE_SEEN]
        block[p + P_NOTE_SEEN] = seq
        was_held = block[v + V_GATE] > 0.0
        gate = block[p + P_GATE]
        block[v + V_INSTR] = i
        block[v + V_FREQ] = block[p + P_FREQ]
        block[v + V_VELOCITY] = block[p + P_VELOCITY]
        block[v + V_GATE] = gate
        if gate > 0.0:
            if block[v + V_ACTIVE] == 0.0:
                block[v + V_KIND] = block[p + P_KIND]
                block[v + V_ACTIVE] = 1.0
                block[v + V_AGE] = 0.0
                _start(block, v, p)
            elif new_note and not was_held:
                # A new note during the release starts at its own pitch (no glide from
                # the old one) and re-attacks from the current level.
                block[v + V_AGE] = 0.0
                if int(block[v + V_KIND]) == KIND_SAW:
                    block[v + V_STATE + S_FREQ] = block[v + V_FREQ]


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

    _sync_notes(block)

    sr = block[H_SR]
    out_ch = int(block[H_OUT_CH])
    in_ch = int(block[H_IN_CH])
    gain = block[H_OUT_GAIN]
    k_glide = 1.0 - math.exp(-1.0 / (GLIDE_S * sr))
    done = 0
    while done < frames:
        n = min(MAX_FRAMES, frames - done)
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
    block[H_FRAMES] += frames
    return True
