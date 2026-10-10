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
    | saw        | 0     | item 1 | retired by item 3; the value stays reserved          |
    | analog     | 1     | item 3 | the classic analog voice (``Synth``), below          |
    | pluck      | 2     | item 5 | Karplus-Strong (reserved)                            |
    | sfx        | 3     | item 5 | sfxr (reserved)                                      |
    | user       | 16+   | item 4 | ``@kiln.voice`` kinds (reserved)                     |

Implementing a kind means a ``_start_<kind>`` (initial state when a voice
starts from silence), a ``_render_<kind>`` (adds ``n`` samples to the bus and
clears ``V_ACTIVE`` when it has decayed) and a branch in both dispatches.

The analog kind
---------------

A virtual-analog subtractive voice, built from ``kiln.sound.dsp``::

    osc1 --+
    osc2 --+-> mixer -> /2 -> drive -> filter -> VCA -> /2 -> DC block -> out
    sub ---+                           (SVF LP/BP/HP or ladder; cutoff from
    noise -+                            keytrack, filter envelope and LFO)
    |-- 4x --|------------ 2x ------------------|-- stream rate --|

- Oscillators: PolyBLEP saw and pulse (PWM), PolyBLAMP triangle, sine; osc2
  ``detune`` cents above osc1; a square sub-oscillator an octave below osc1;
  white or pink noise. Each oscillator drifts on its own within ``drift`` cents,
  and none goes above ``0.45 * sr`` (so two oscillators pushed past the audio
  band meet there instead of beating through the saturating filter).
- The oscillators run at four times the sample rate, the drive, filter and VCA
  at twice, and two polyphase half-bands (``halfband_down``) bring it back:
  the oscillators' residual aliases and the harmonics of the saturating
  stages stay above the audio band.
- Drive scales the filter input from 0.5 (``drive`` 0, already warm) up by
  30 dB (``drive`` 1), into a ``tanh``: the ladder's in-loop saturation, or for
  the SVF a waveshaper at its input, run at 4x. The output gives back half of
  that gain in dB, so drive adds harmonics and loudness, but not 30 dB.
- The VCA multiplies by the amp envelope. It is linear up to ``VCA_KNEE`` and
  above it bends softly (``tanh``) toward ``VCA_LEVEL``, so a loud resonant
  peak rounds off in the voice instead of hard-clipping the master, while
  normal levels stay clean. Velocity and volume scale the result.
- Envelopes (exponential RC ADSRs) and the LFO run at the stream rate. The
  filter envelope also drives ``pitch_env_amount``.
- Pitch glides in octaves with time constant ``max(glide, GLIDE_S)``; a note
  that starts from silence, or retriggers with ``glide`` 0, starts at its pitch.
- Continuous controls glide per voice over ``GLIDE_S``; waveforms, the filter
  type and the envelope and LFO settings apply at the next buffer.

Controls, at ``P_CTRL + A_*`` (``_shared``; ``Synth`` documents units and ranges):

    0 cutoff, 1 resonance, 2 filter_type, 3 keytrack, 4 drive, 5 osc1_wave,
    6 osc2_wave, 7 detune, 8 pulse_width, 9 drift, 10 osc1_level, 11 osc2_level,
    12 sub_level, 13 noise_level, 14 noise_color, 15 attack, 16 decay, 17 sustain, 18 release,
    19 filter_attack, 20 filter_decay, 21 filter_sustain, 22 filter_release,
    23 filter_env_amount,
    24 pitch_env_amount, 25 lfo_rate, 26 lfo_shape, 27 lfo_to_pitch,
    28 lfo_to_cutoff, 29 lfo_to_pwm, 30 glide

State slots, from ``V_STATE`` (60 of the 121):

    | Slots  | Holds                                                             |
    |--------|-------------------------------------------------------------------|
    | 0      | ``S_FREQ``: glided pitch, Hz                                      |
    | 1      | gate seen at the last buffer (note-on and note-off edges)         |
    | 2      | xorshift32 noise state (noise, drift, sample-and-hold)            |
    | 3..5   | osc1, osc2 and sub phases, cycles                                 |
    | 6, 7   | osc1 and osc2 drift wander                                        |
    | 8..14  | pink-noise filter                                                 |
    | 15..18 | filter: SVF integrators (15, 16) or the ladder's four stages      |
    | 19     | filter type the state belongs to (a change clears 15..18)         |
    | 20..27 | 2x-to-1x half-band decimator allpasses                            |
    | 28, 29 | DC blocker                                                        |
    | 30..32 | amp envelope level, stage and release target                      |
    | 33..35 | filter envelope level, stage and release target                   |
    | 36, 37 | LFO phase and sample-and-hold value                               |
    | 38..53 | glided controls: cutoff (log2 Hz), resonance, drive, volume,      |
    |        | pulse_width, osc1/osc2/sub/noise levels, detune,                  |
    |        | filter_env_amount, pitch_env_amount, lfo_to_pitch, lfo_to_cutoff, |
    |        | lfo_to_pwm, keytrack                                              |
    | 54..59 | 4x-to-2x half-band decimator allpasses                            |

The voice stops (``V_ACTIVE`` 0) when its amp envelope has released to 0.
"""

import math

from numba import njit

from kiln.sound import _cache
from kiln.sound._atomics import fence
from kiln.sound._shared import (
    A_ATTACK,
    A_CUTOFF,
    A_DECAY,
    A_DETUNE,
    A_DRIFT,
    A_DRIVE,
    A_FILTER_ATTACK,
    A_FILTER_DECAY,
    A_FILTER_ENV_AMOUNT,
    A_FILTER_RELEASE,
    A_FILTER_SUSTAIN,
    A_FILTER_TYPE,
    A_GLIDE,
    A_KEYTRACK,
    A_LFO_RATE,
    A_LFO_SHAPE,
    A_LFO_TO_CUTOFF,
    A_LFO_TO_PITCH,
    A_LFO_TO_PWM,
    A_NOISE_COLOR,
    A_NOISE_LEVEL,
    A_OSC1_LEVEL,
    A_OSC1_WAVE,
    A_OSC2_LEVEL,
    A_OSC2_WAVE,
    A_PITCH_ENV_AMOUNT,
    A_PULSE_WIDTH,
    A_RELEASE,
    A_RESONANCE,
    A_SUB_LEVEL,
    A_SUSTAIN,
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
    KIND_ANALOG,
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
from kiln.sound.dsp import env, lfo, osc
from kiln.sound.dsp import filter as flt

_JIT = {"cache": True, "nogil": True, "error_model": "numpy"}

# Analog kind: state slots from V_STATE (the table in the docstring).
S_FREQ = 0
S_GATE = 1
S_RNG = 2
S_PH1 = 3
S_PH2 = 4
S_PHSUB = 5
S_DRIFT1 = 6
S_DRIFT2 = 7
S_PINK = 8
S_FILT = 15
S_FTYPE = 19
S_DEC = 20
S_DC = 28
S_AMP = 30
S_FENV = 33
S_LFO = 36
S_SMOOTH = 38
S_VOL = S_SMOOTH + 3  # the glided volume
S_UP = 54  # the 4x-to-2x decimator
S_END = 60
# The glided controls, in slot order from S_SMOOTH (S_SMOOTH + 3 is the volume).
SMOOTHED = (
    A_CUTOFF,
    A_RESONANCE,
    A_DRIVE,
    -1,
    A_PULSE_WIDTH,
    A_OSC1_LEVEL,
    A_OSC2_LEVEL,
    A_SUB_LEVEL,
    A_NOISE_LEVEL,
    A_DETUNE,
    A_FILTER_ENV_AMOUNT,
    A_PITCH_ENV_AMOUNT,
    A_LFO_TO_PITCH,
    A_LFO_TO_CUTOFF,
    A_LFO_TO_PWM,
    A_KEYTRACK,
)
LADDER = 3  # filter_type 3; 0 to 2 are the SVF outputs (dsp.filter.LOWPASS ...)
DRIVE_BASE = 0.5  # filter input gain at drive 0
DRIVE_DB = 30.0  # extra input gain at drive 1
LOG2_C4 = math.log2(261.6255653005986)  # keytracking pivot: middle C keeps the cutoff
DC_HZ = 10.0
VCA_KNEE = 1.0  # the VCA is linear up to here,
VCA_LEVEL = 1.8  # and saturates softly toward here
_cache.clear_stale()  # before anything below compiles or loads from the cache


@njit(**_JIT)
def _settle(x, target):
    """Snaps glide ``x`` to ``target`` within 1e-9, so a glide to 0 never goes subnormal."""
    return target if abs(target - x) <= 1e-9 * max(1.0, abs(target)) else x


@njit(**_JIT)
def _vca(x):
    """The VCA's soft ceiling: linear up to ``VCA_KNEE``, then a ``tanh`` knee to ``VCA_LEVEL``."""
    a = abs(x)
    if a <= VCA_KNEE:
        return x
    room = VCA_LEVEL - VCA_KNEE
    return math.copysign(VCA_KNEE + room * math.tanh((a - VCA_KNEE) / room), x)


@njit(**_JIT)
def _target(block, p, control):
    """The value voice smoothing aims at for a ``SMOOTHED`` entry (cutoff in log2 Hz)."""
    if control < 0:
        return block[p + P_VOLUME]
    value = block[p + P_CTRL + control]
    if control == A_CUTOFF:
        return math.log2(max(value, 1.0))
    return value


@njit(**_JIT)
def _start_analog(block, v, p):
    s = v + V_STATE
    for i in range(S_END):
        block[s + i] = 0.0
    block[s + S_FREQ] = block[v + V_FREQ]
    osc.seed(block, s + S_RNG, block[H_FRAMES] * 977.0 + v)
    # Free-running analog oscillators: each note starts at a random phase.
    block[s + S_PH1] = 0.5 + 0.5 * osc.white(block, s + S_RNG)
    block[s + S_PH2] = 0.5 + 0.5 * osc.white(block, s + S_RNG)
    block[s + S_PHSUB] = 0.5 * block[s + S_PH1]
    # Start each drift somewhere in its range, so voices spread from the first note.
    a, scale = osc.drift_coefs(block[H_SR])
    for i in range(2):
        w = osc.white(block, s + S_RNG) + osc.white(block, s + S_RNG) + osc.white(block, s + S_RNG)
        block[s + S_DRIFT1 + i] = w / scale
    block[s + S_FTYPE] = block[p + P_CTRL + A_FILTER_TYPE]
    block[s + S_LFO + 1] = osc.white(block, s + S_RNG)
    for i in range(len(SMOOTHED)):
        block[s + S_SMOOTH + i] = _target(block, p, SMOOTHED[i])


@njit(**_JIT)
def _render_analog(block, v, n, sr, k_glide):
    p = PARAM_OFF + int(block[v + V_INSTR]) * PARAM_W
    c = p + P_CTRL
    s = v + V_STATE
    sr2 = 2.0 * sr
    sr4 = 4.0 * sr
    osc_max = 0.45 * sr  # oscillators stop below Nyquist: nothing ultrasonic to beat
    gate = block[v + V_GATE]
    velocity = block[v + V_VELOCITY]
    t_logf = math.log2(max(block[v + V_FREQ], 1e-3))
    wave1 = int(block[c + A_OSC1_WAVE])
    wave2 = int(block[c + A_OSC2_WAVE])
    ftype = int(block[c + A_FILTER_TYPE])
    pink = block[c + A_NOISE_COLOR] > 0.5
    glide_s = block[c + A_GLIDE]
    k_port = env.glide_coef(max(glide_s, GLIDE_S), sr)
    a_c = env.rc_coef(block[c + A_ATTACK], sr, env.ATTACK_RATIO)
    d_c = env.rc_coef(block[c + A_DECAY], sr, env.DECAY_RATIO)
    sus = block[c + A_SUSTAIN]
    r_c = env.rc_coef(block[c + A_RELEASE], sr, env.RELEASE_RATIO)
    fa_c = env.rc_coef(block[c + A_FILTER_ATTACK], sr, env.ATTACK_RATIO)
    fd_c = env.rc_coef(block[c + A_FILTER_DECAY], sr, env.DECAY_RATIO)
    fsus = block[c + A_FILTER_SUSTAIN]
    fr_c = env.rc_coef(block[c + A_FILTER_RELEASE], sr, env.RELEASE_RATIO)
    lfo_inc = block[c + A_LFO_RATE] / sr
    lfo_shape = int(block[c + A_LFO_SHAPE])
    drift_c = block[c + A_DRIFT] / 1200.0
    drift_a, drift_scale = osc.drift_coefs(sr)
    dc_pole = math.exp(-2.0 * math.pi * DC_HZ / sr)
    cut_max = math.log2(0.45 * sr2)
    drive_in = math.log(10.0) * DRIVE_DB / 20.0
    s_frq = s + S_FREQ

    logf = math.log2(max(block[s_frq], 1e-3))
    prev_gate = block[s + S_GATE]
    if gate > 0.0 and prev_gate == 0.0:
        env.adsr_gate(block, s + S_AMP, True)
        env.adsr_gate(block, s + S_FENV, True)
        block[s + S_LFO] = 0.0
        if glide_s <= 0.0:
            logf = t_logf
    elif gate == 0.0 and prev_gate > 0.0:
        env.adsr_gate(block, s + S_AMP, False)
        env.adsr_gate(block, s + S_FENV, False)
    block[s + S_GATE] = gate
    if ftype != int(block[s + S_FTYPE]):
        for i in range(4):
            block[s + S_FILT + i] = 0.0
        block[s + S_FTYPE] = ftype

    sm = s + S_SMOOTH
    t_cut = _target(block, p, A_CUTOFF)
    t_res = block[c + A_RESONANCE]
    t_drive = block[c + A_DRIVE]
    t_vol = block[p + P_VOLUME]
    t_pw = block[c + A_PULSE_WIDTH]
    t_l1 = block[c + A_OSC1_LEVEL]
    t_l2 = block[c + A_OSC2_LEVEL]
    t_ls = block[c + A_SUB_LEVEL]
    t_ln = block[c + A_NOISE_LEVEL]
    t_det = block[c + A_DETUNE]
    t_fea = block[c + A_FILTER_ENV_AMOUNT]
    t_pea = block[c + A_PITCH_ENV_AMOUNT]
    t_lp = block[c + A_LFO_TO_PITCH]
    t_lc = block[c + A_LFO_TO_CUTOFF]
    t_lw = block[c + A_LFO_TO_PWM]
    t_kt = block[c + A_KEYTRACK]
    cut = block[sm]
    res = block[sm + 1]
    drive = block[sm + 2]
    vol = block[sm + 3]
    pw = block[sm + 4]
    l1 = block[sm + 5]
    l2 = block[sm + 6]
    ls = block[sm + 7]
    ln = block[sm + 8]
    det = block[sm + 9]
    fea = block[sm + 10]
    pea = block[sm + 11]
    lp = block[sm + 12]
    lc = block[sm + 13]
    lw = block[sm + 14]
    kt = block[sm + 15]
    ph1 = block[s + S_PH1]
    ph2 = block[s + S_PH2]
    phs = block[s + S_PHSUB]
    k = k_glide
    for j in range(n):
        cut += k * (t_cut - cut)
        res += k * (t_res - res)
        drive += k * (t_drive - drive)
        vol += k * (t_vol - vol)
        pw += k * (t_pw - pw)
        l1 += k * (t_l1 - l1)
        l2 += k * (t_l2 - l2)
        ls += k * (t_ls - ls)
        ln += k * (t_ln - ln)
        det += k * (t_det - det)
        fea += k * (t_fea - fea)
        pea += k * (t_pea - pea)
        lp += k * (t_lp - lp)
        lc += k * (t_lc - lc)
        lw += k * (t_lw - lw)
        kt += k * (t_kt - kt)
        logf += k_port * (t_logf - logf)

        amp = env.adsr(block, s + S_AMP, a_c, d_c, sus, r_c)
        fenv = env.adsr(block, s + S_FENV, fa_c, fd_c, fsus, fr_c)
        mod = lfo.lfo(block, s + S_LFO, lfo_inc, lfo_shape, s + S_RNG)
        d1 = osc.drift(block, s + S_DRIFT1, osc.white(block, s + S_RNG), drift_a, drift_scale)
        d2 = osc.drift(block, s + S_DRIFT2, osc.white(block, s + S_RNG), drift_a, drift_scale)
        noise = osc.white(block, s + S_RNG)
        if pink:
            noise = osc.pink(block, s + S_PINK, noise)

        pitch = logf + (pea * fenv + lp * mod) / 12.0
        dt1 = min(2.0 ** (pitch + drift_c * d1), osc_max) / sr4
        dt2 = min(2.0 ** (pitch + det / 1200.0 + drift_c * d2), osc_max) / sr4
        dts = 0.5 * dt1
        width = min(max(pw + lw * mod, 0.02), 0.98)
        fc = cut + fea * fenv + lc * mod + kt * (pitch - LOG2_C4)
        g = flt.prewarp(2.0 ** min(max(fc, 3.3), cut_max), sr2)
        gain_in = DRIVE_BASE * math.exp(drive_in * drive)
        gain_out = 1.0 / (DRIVE_BASE * math.exp(0.5 * drive_in * drive))

        y0 = 0.0
        y1 = 0.0
        for h in range(2):
            x0 = 0.0
            x1 = 0.0
            for q in range(2):
                x = (
                    l1 * osc.wave(wave1, ph1, dt1, width)
                    + l2 * osc.wave(wave2, ph2, dt2, width)
                    + ls * osc.pulse(phs, dts, 0.5)
                    + ln * noise
                )
                ph1 += dt1
                if ph1 >= 1.0:
                    ph1 -= 1.0
                ph2 += dt2
                if ph2 >= 1.0:
                    ph2 -= 1.0
                phs += dts
                if phs >= 1.0:
                    phs -= 1.0
                if ftype != LADDER:
                    x = math.tanh(gain_in * x)  # the SVF's drive: a waveshaper, at 4x
                if q == 0:
                    x0 = x
                else:
                    x1 = x
            x = flt.halfband_down(
                block, s + S_UP, x0, x1, flt.HALFBAND_4X_EVEN, flt.HALFBAND_4X_ODD
            )
            if ftype == LADDER:
                # The ladder's drive is its own in-loop saturation.
                y = flt.ladder(block, s + S_FILT, gain_in * x, g, flt.LADDER_K_MAX * res)
            else:
                y = flt.svf(block, s + S_FILT, x, g, flt.svf_damping(res), ftype)
            y = _vca(y * gain_out * amp)
            if h == 0:
                y0 = y
            else:
                y1 = y
        y = flt.halfband_down(block, s + S_DEC, y0, y1, flt.HALFBAND_EVEN, flt.HALFBAND_ODD)
        y = flt.dc_block(block, s + S_DC, y, dc_pole)
        block[SCRATCH_OFF + j] += y * velocity * vol

    block[s_frq] = 2.0**logf
    block[s + S_PH1] = ph1
    block[s + S_PH2] = ph2
    block[s + S_PHSUB] = phs
    block[sm] = cut
    block[sm + 1] = res
    block[sm + 2] = drive
    block[sm + 3] = vol
    block[sm + 4] = pw
    block[sm + 5] = l1
    block[sm + 6] = l2
    block[sm + 7] = ls
    block[sm + 8] = ln
    block[sm + 9] = det
    block[sm + 10] = fea
    block[sm + 11] = pea
    block[sm + 12] = lp
    block[sm + 13] = lc
    block[sm + 14] = lw
    block[sm + 15] = kt
    # Snap settled glides to their targets and decayed filter state to 0: no denormals.
    for i in range(len(SMOOTHED)):
        t = _target(block, p, SMOOTHED[i])
        block[sm + i] = _settle(block[sm + i], t)
    flt.flush(block, s + S_DRIFT1, 2)
    flt.flush(block, s + S_PINK, 7)
    flt.flush(block, s + S_FILT, 4)
    flt.flush(block, s + S_DEC, len(flt.HALFBAND))
    flt.flush(block, s + S_UP, len(flt.HALFBAND_4X))
    flt.flush(block, s + S_DC, 2)
    if gate == 0.0 and block[s + S_AMP + 1] == env.IDLE:
        block[v + V_ACTIVE] = 0.0


@njit(**_JIT)
def _start(block, v, p):
    """Initialises voice ``v``'s state for its kind (a voice starting from silence)."""
    kind = int(block[v + V_KIND])
    if kind == KIND_ANALOG:
        _start_analog(block, v, p)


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
                if kind == KIND_ANALOG:
                    _render_analog(block, v, n, sr, k_glide)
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
