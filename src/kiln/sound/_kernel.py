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
    osc2 --+-> mixer -> drive -> [8x:4x] -> filter -> VCA -> [4x:2x] -> [2x:1x] -> DC block
    sub ---+                               (SVF LP/BP/HP or ladder; cutoff from
    noise -+                                keytrack, filter envelope and LFO)
    |------- 8x -------|           |------ 4x ------|                 |-- stream rate --|

``[8x:4x]`` and the others are half-band decimators (``flt.halfband_down``).

- Oscillators: PolyBLEP saw and pulse (PWM), PolyBLAMP triangle, sine; osc2
  ``detune`` cents above osc1; a square sub-oscillator an octave below osc1;
  white or pink noise. Each oscillator drifts on its own within ``drift`` cents,
  and none goes above ``0.45 * sr`` (so two oscillators pushed past the audio
  band meet there instead of beating through the saturating filter).
- The oscillators and the drive run at eight times the sample rate (their
  corrections spread over four samples), the filter and the VCA at four, and
  three polyphase half-bands bring it back: the oscillators' residual aliases
  and the harmonics of the saturating stages stay above the audio band.
- Drive is a ``tanh`` waveshaper with antiderivative anti-aliasing
  (``tanh_adaa``) on the mixer's output, from a gain of 0.5 (``drive`` 0,
  already warm) up by 30 dB (``drive`` 1). The output gives back half of that
  gain in dB, so drive adds harmonics and loudness, but not 30 dB. The ladder
  then sees the driven signal at half level (``LADDER_OUT``), so its own
  in-loop ``tanh`` stays gentle until the resonance builds up; it has no ADAA,
  whose half-sample delay would detune the resonance.
- ``VOICE_GAIN`` sets the headroom: a default note at volume 1 peaks near
  -14 dBFS, so a four-note chord at volume 1 stays under the master clip.
- The VCA multiplies by the amp envelope. It is linear up to ``VCA_KNEE`` and
  above it bends softly (``knee_adaa``) toward ``VCA_LEVEL``, so a loud
  resonant peak rounds off in the voice instead of hard-clipping the master,
  while normal levels stay exact. Velocity (glided, so a retrigger at another
  velocity never clicks) and volume scale the result.
- A noise floor of ``NOISE_FLOOR`` (about -80 dB) at the filter input is the
  hiss every analog circuit has; it lets the ladder sing at resonance 1 with
  no oscillators.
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

State slots, from ``V_STATE`` (74 of the 121):

    | Slots  | Holds                                                             |
    |--------|-------------------------------------------------------------------|
    | 0      | ``S_FREQ``: glided pitch, Hz                                      |
    | 1      | gate seen at the last buffer (note-on and note-off edges)         |
    | 2      | xorshift32 noise state (noise, drift, sample-and-hold)            |
    | 3..5   | osc1, osc2 and sub phases, cycles                                 |
    | 6, 7   | osc1 and osc2 drift wander                                        |
    | 8..14  | pink-noise filter                                                 |
    | 15..20 | filter: SVF integrators (15, 16) or the ladder's stages (15..18)  |
    | 21     | filter type the state belongs to (a change clears 15..20)         |
    | 22..29 | 2x-to-1x half-band decimator allpasses                            |
    | 30..35 | 4x-to-2x half-band decimator allpasses (after the VCA)            |
    | 36..41 | 8x-to-4x half-band decimator allpasses (after the drive)          |
    | 42, 43 | drive waveshaper ADAA: previous input and its antiderivative      |
    | 44, 45 | VCA ceiling ADAA: previous input and its antiderivative           |
    | 46, 47 | DC blocker                                                        |
    | 48..50 | amp envelope level, stage and release target                      |
    | 51..53 | filter envelope level, stage and release target                   |
    | 54, 55 | LFO phase and sample-and-hold value                               |
    | 56     | glided velocity                                                   |
    | 57     | pulse width at the previous stream sample (ramped across 8x)      |
    | 58..73 | glided controls: cutoff (log2 Hz), resonance, drive, volume,      |
    |        | pulse_width, osc1/osc2/sub/noise levels, detune,                  |
    |        | filter_env_amount, pitch_env_amount, lfo_to_pitch, lfo_to_cutoff, |
    |        | lfo_to_pwm, keytrack                                              |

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
S_FILT = 15  # 6 slots: the ladder's 4 stages, or the SVF's 2 integrators
S_FTYPE = 21
S_DEC = 22  # 2x to 1x half-band (8 slots)
S_UP = 30  # 4x to 2x half-band, after the VCA (6 slots)
S_UP8 = 36  # 8x to 4x half-band (6 slots)
S_SHAPE = 42  # drive waveshaper ADAA (2 slots)
S_VCA = 44  # VCA ceiling ADAA (2 slots)
S_DC = 46
S_AMP = 48
S_FENV = 51
S_LFO = 54
S_VEL = 56  # glided velocity
S_WIDTH = 57  # pulse width at the previous stream sample
S_SMOOTH = 58
S_VOL = S_SMOOTH + 3  # the glided volume
S_END = 74
FILTER_SLOTS = 6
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
OVERSAMPLE = 8  # oscillators and drive; the filters and VCA run at 4x
DRIVE_BASE = 0.5  # drive gain at drive 0
DRIVE_DB = 30.0  # extra drive gain at drive 1
NOISE_FLOOR = 1e-4  # analog hiss at the filter input, about -80 dB: starts self-oscillation
VOICE_GAIN = 0.16  # headroom: a default note at volume 1 peaks near -14 dBFS
VCA_KNEE = 0.5  # the VCA is linear up to here (after VOICE_GAIN),
VCA_LEVEL = 0.9  # and bends softly toward here
LOG2_C4 = math.log2(261.6255653005986)  # keytracking pivot: middle C keeps the cutoff
DC_HZ = 10.0
LADDER_OUT = 2.0  # the ladder sees its input at half level, so its in-loop tanh stays gentle
_cache.clear_stale()  # before anything below compiles or loads from the cache


@njit(**_JIT)
def _settle(x, target):
    """Snaps glide ``x`` to ``target`` within 1e-9, so a glide to 0 never goes subnormal."""
    return target if abs(target - x) <= 1e-9 * max(1.0, abs(target)) else x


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
    block[s + S_VEL] = block[v + V_VELOCITY]
    block[s + S_WIDTH] = block[p + P_CTRL + A_PULSE_WIDTH]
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
    sr8 = OVERSAMPLE * sr
    osc_max = 0.45 * sr  # oscillators stop below Nyquist: nothing ultrasonic to beat
    gate = block[v + V_GATE]
    t_vel = block[v + V_VELOCITY]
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
        for i in range(FILTER_SLOTS):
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
    vel = block[s + S_VEL]
    width0 = block[s + S_WIDTH]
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
        vel += k * (t_vel - vel)
        logf += k_port * (t_logf - logf)

        amp = env.adsr(block, s + S_AMP, a_c, d_c, sus, r_c)
        fenv = env.adsr(block, s + S_FENV, fa_c, fd_c, fsus, fr_c)
        mod = lfo.lfo(block, s + S_LFO, lfo_inc, lfo_shape, s + S_RNG)
        d1 = osc.drift(block, s + S_DRIFT1, osc.white(block, s + S_RNG), drift_a, drift_scale)
        d2 = osc.drift(block, s + S_DRIFT2, osc.white(block, s + S_RNG), drift_a, drift_scale)
        hiss = osc.white(block, s + S_RNG)
        noise = osc.pink(block, s + S_PINK, hiss) if pink else hiss

        pitch = logf + (pea * fenv + lp * mod) / 12.0
        dt1 = min(2.0 ** (pitch + drift_c * d1), osc_max) / sr8
        dt2 = min(2.0 ** (pitch + det / 1200.0 + drift_c * d2), osc_max) / sr8
        dts = 0.5 * dt1
        width = min(max(pw + lw * mod, 0.02), 0.98)
        step = (width - width0) / OVERSAMPLE  # ramp the width across the sub-samples
        fc = cut + fea * fenv + lc * mod + kt * (pitch - LOG2_C4)
        g = flt.prewarp(2.0 ** min(max(fc, 3.3), cut_max), sr4)
        gain_in = DRIVE_BASE * math.exp(drive_in * drive)
        gain_out = VOICE_GAIN / (DRIVE_BASE * math.exp(0.5 * drive_in * drive))

        y0 = 0.0
        y1 = 0.0
        y2 = 0.0
        for h in range(4):  # 4x: the filter and the VCA
            x0 = 0.0
            for r in range(2):  # 8x: the oscillators and the drive
                width0 += step
                # The corrections span four 8x samples (as wide as at 4x): smoother
                # edges into the drive, with the same alias rejection.
                x = l1 * osc.wave(wave1, ph1, 2.0 * dt1, width0) + ln * noise
                if l2 != 0.0:
                    x += l2 * osc.wave(wave2, ph2, 2.0 * dt2, width0)
                if ls != 0.0:
                    x += ls * osc.pulse(phs, 2.0 * dts, 0.5)
                ph1 += dt1
                if ph1 >= 1.0:
                    ph1 -= 1.0
                ph2 += dt2
                if ph2 >= 1.0:
                    ph2 -= 1.0
                phs += dts
                if phs >= 1.0:
                    phs -= 1.0
                x = flt.tanh_adaa(block, s + S_SHAPE, gain_in * x)  # the drive
                if r == 0:
                    x0 = x
            x = flt.halfband_down(
                block, s + S_UP8, x0, x, flt.HALFBAND_4X_EVEN, flt.HALFBAND_4X_ODD
            )
            x += NOISE_FLOOR * hiss
            if ftype == LADDER:
                y = LADDER_OUT * flt.ladder(
                    block, s + S_FILT, x / LADDER_OUT, g, flt.LADDER_K_MAX * res
                )
            else:
                y = flt.svf(block, s + S_FILT, x, g, flt.svf_damping(res), ftype)
            y = flt.knee_adaa(block, s + S_VCA, y * gain_out * amp, VCA_KNEE, VCA_LEVEL)
            if h == 0:
                y0 = y
            elif h == 1:
                y0 = flt.halfband_down(
                    block, s + S_UP, y0, y, flt.HALFBAND_4X_EVEN, flt.HALFBAND_4X_ODD
                )
            elif h == 2:
                y1 = y
            else:
                y2 = flt.halfband_down(
                    block, s + S_UP, y1, y, flt.HALFBAND_4X_EVEN, flt.HALFBAND_4X_ODD
                )
        width0 = width
        y = flt.halfband_down(block, s + S_DEC, y0, y2, flt.HALFBAND_EVEN, flt.HALFBAND_ODD)
        y = flt.dc_block(block, s + S_DC, y, dc_pole)
        block[SCRATCH_OFF + j] += y * vel * vol

    block[s_frq] = 2.0**logf
    block[s + S_PH1] = ph1
    block[s + S_PH2] = ph2
    block[s + S_PHSUB] = phs
    block[s + S_VEL] = _settle(vel, t_vel)
    block[s + S_WIDTH] = width0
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
    # Snap settled glides to their targets and decayed state to 0: no denormals.
    for i in range(len(SMOOTHED)):
        t = _target(block, p, SMOOTHED[i])
        block[sm + i] = _settle(block[sm + i], t)
    flt.flush(block, s + S_DRIFT1, 2)
    flt.flush(block, s + S_PINK, 7)
    flt.flush(block, s + S_FILT, FILTER_SLOTS)
    flt.flush(block, s + S_DEC, S_SHAPE - S_DEC)  # the three half-bands
    flt.flush(block, s + S_DC, 2)
    flt.flush(block, s + S_AMP, 1)
    flt.flush(block, s + S_FENV, 1)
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
