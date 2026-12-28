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
   ``_shared``), copies the agents' bank table if Python published a new one
   (``_bank``), keeps the sounding voices within budget (``_budget`` and
   ``_note_on``: ``SOUNDING_PER_INSTRUMENT`` each, ``SOUNDING_MAX`` analog voices'
   worth in all; the quietest released voice, else the oldest held one, fades out, and new
   voices past ``SOUNDING_MAX + ADMIT_SLACK`` wait a buffer; an analog voice weighs
   ``_analog_weight``, and a unison note's copies start and fade as one), then runs every
   active voice by its ``kind`` into scratch and adds it to its instrument's bus
   (NaN to 0);
4. pans each instrument bus to stereo, runs its effects (``synth.fx``), sums the
   buses into the master, runs the master's effects (``kiln.master.fx``) and the
   always-on lookahead limiter (``dsp.fx.limiter``), writes left and right times
   the device gain, and copies the mid and the first input channel into the
   analysis ring (``_buses``, ``_output``; layout in ``_shared``).

Voice kinds
-----------

Every kind's ``KIND_*`` value is pre-assigned in ``_shared``, so kinds added independently
never collide:

    | Kind       | Value | DSP                                                  |
    |------------|-------|------------------------------------------------------|
    | (free)     | 0     | no voice has it                                      |
    | analog     | 1     | the classic analog voice (``Synth``), below          |
    | sample     | 2     | a sound file (``Sample``), from the sample pool, below |
    | sfx        | 3     | sfxr one-shots (``Sfx``): ``dsp.sfxr``, below        |
    | drums      | 4..11 | kick, snare, clap, hihat, tom, rimshot, cowbell,     |
    |            |       | cymbal: one-shots from ``dsp.drums``, below          |
    | bank       | 12    | the agents' bank of partials: ``fxc.bank``, below    |
    | crowd      | 13    | the agents' crowd: ``fxc.crowd``, below              |
    | user       | 16+   | ``@kiln.voice`` kinds (reserved)                     |

Implementing a kind means a ``_start_<kind>`` (initial state when a voice
starts from silence), a ``_render_<kind>`` (adds ``n`` samples to the bus and
clears ``V_ACTIVE`` when it has decayed) and a branch in both dispatches. A voice of a
kind with no branch (a corrupt value, a free or reserved one) is deactivated by the render
dispatch, so it cannot stay active and silent for ever.

The analog kind
---------------

A virtual-analog subtractive voice, built from ``kiln.sound.dsp``::

    osc1 --+
    osc2 --+
    osc3 --+-> mixer -> drive -> [8x:4x] -> HPF -> filter -> VCA -> [4x:2x] -> [2x:1x] -> DC
    sub ---+                       (SVF LP/BP/HP/notch, ladder or OTA lp24; cutoff from
    noise -+                        keytrack, filter envelope and LFO)
    |------- 8x -------|           |------ 4x ------|                 |-- stream rate --|

``[8x:4x]`` and the others are half-band decimators (``flt.halfband_down``).

- Oscillators: PolyBLEP saw, reverse_saw and pulse (PWM), PolyBLAMP triangle, the
  tri_saw (both corrections), sine, or a mix of them (``osc.mixed``: equal power); osc2
  ``detune`` cents above osc1; osc3 ``A_OSC3_DETUNE`` cents above osc1, or, not
  tracking the note, around ``OSC3_FREE_HZ``; each up to two octaves up or down
  (``A_OSC*_OCTAVE``); a square sub-oscillator an octave below osc1 (its octave
  included); white or pink noise. Each oscillator drifts on its own within ``drift``
  cents, and none goes above ``0.45 * sr`` (so two oscillators pushed past the audio
  band meet there instead of beating through the saturating filter). Osc3 at level 0
  (the default) is skipped whole: no phase, drift or wave is computed for it, unless it
  modulates.
- Sync and modulation (``A_SYNC`` .. ``A_OSC3_TO_CUTOFF``), all at the 8x rate inside
  the oscillator loop. Hard sync restarts osc1 whenever osc2 starts a cycle, at the
  sub-sample instant osc2 crosses 1; ``osc.sync_reset`` band-limits the restart with
  PolyBLEP and PolyBLAMP residuals two 8x samples either side of it, so osc1 plays two
  8x samples late (osc1 alone, only while ``sync`` is on). Osc2's wave bends osc1's
  pitch, osc3's both oscillators' pitch, exponentially (``_exp2`` per 8x sample); osc2
  also moves osc1's pulse width, and osc2 and osc3 the cutoff (their mean over each 4x
  step, so the filter's coefficient is worked out per 4x sample). The filter envelope
  moves osc1's pitch (per stream sample) and pulse width. A modulator runs even at
  level 0 in the mixer. With sync off and every depth at 0 (glided and target) the
  voice takes the unmodulated loop, unchanged, so existing patches render bit-exact.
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
- Filters (``filter_type``): the SVF's four outputs (``flt.svf``, 12 dB), the ladder
  (24 dB, saturating at its input), ``lp24``, a generic OTA cascade in the manner of the
  Prophet-5 (``flt.ota_lowpass``: the ladder's linear response, clean at the input, its
  resonance limited in the feedback; it self-oscillates above resonance 0.95, as the
  ladder does); and ``ir3109``, the Juno-60's VCF (``flt.ir3109``: four saturating
  OTA stages and the BA662 resonance, unity passband at every resonance, singing above
  0.89). Before the filter, an optional one-pole high-pass (``A_HIGHPASS``, the
  Juno's HPF, at 4x). Its cutoff glides like the filter's; turning it on or off
  crossfades between the dry and high-passed signal over ``GLIDE_S``, and once off it
  is skipped whole and costs nothing.
- The VCA's envelope (``A_AMP_SOURCE``): the amp ADSR; the filter ADSR (its rates and
  sustain run the amp envelope, so the two move together, as the Juno's shared
  envelope); or the gate, which opens and closes over ``GATE_S`` (organ-style, no click).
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
- Every note starts a fresh voice at its own pitch. With ``polyphony=1`` a
  note while another is held retunes that voice instead (legato), and its pitch
  glides there in octaves with time constant ``max(glide, GLIDE_S)``.
- Continuous controls glide per voice over ``GLIDE_S``; waveforms, the filter
  type and the envelope and LFO settings apply at the next buffer.
- The rhythm (``A_RHYTHM_*``, which ``kiln.agents.Voices`` writes; rule in ``_shared``)
  is evaluated per sample at its sample of the clock (``H_FRAMES`` + j): its wave
  multiplies the voice's output by ``max(1 + depth_amp * w, 0)``, after every filter, so
  the loudness follows the rule with no delay, and adds ``depth_cutoff * w`` octaves to
  the cutoff. The two depths glide like the other controls; the phase is exact at the
  start of each chunk and steps by ``rate / sr`` per sample within it. Saw and square
  jump twice a cycle: there the wave crosses over a raised cosine, ``RHYTHM_EDGE_S``
  either side of the edge (symmetric, so the rule keeps its timing), as the kernel's
  fades do, so the loudness never clicks.
  With both depths 0 (a new instrument) the rule costs nothing. A held voice plays its
  instrument's rule; a released one keeps the rule it last played (state slots 89..93).
  So when a ``Voices`` slot passes to another agent, whose rule comes with its note, the
  old note's release tail plays on as it was instead of jumping to the new rule.

The bank and crowd kinds
------------------------

``kiln.agents.Voices`` plays them (protocol and layout in ``_shared``). Each is called
through the function table (``FN_BANK``, ``FN_CROWD``), so it compiles in its own module
(``fxc.bank``, ``fxc.crowd``), and its voice is one note held for as long as the
``Voices`` lives. At every chunk ``_bank`` copies the bank table whole when Python has
published a new one (the read side of its seqlock), and a bank voice renders its rows from
that copy into scratch and the right scratch, which ``_render_agents`` adds to the pair
instrument's bus. The budget counts a bank voice at ``BANK_ROW_COST`` per row that sounded
in its last chunk (before its first, per row its instrument holds) and a crowd at
``CROWD_COST``. Both are its victims of last resort: it
fades them only when nothing else is left to fade, so a bank a Voices sized within the
budget never goes out for a music note.

The sample kind
---------------

A ``Sample``'s voice plays its file from the sample pool (layout and protocol in
``_shared``), which it reads through a float32 view of the pool's address
(``_fntable.float32_at``); a voice whose run is not inside the pool, or with no pool yet,
stops. Each output sample reads the four frames around its position and interpolates
(cubic Hermite, exact on a frame), so speed 1 plays the file sample for sample. The
position steps by ``speed * rate / sr``: the file's rate is the stream's at load, so the
pitch stays right if the stream reopens at another rate. Volume, speed and a stereo file's
balance glide over ``GLIDE_S`` from where the voice starts; at the end of the file the
voice stops, or wraps when its Sample loops (reading across the seam). A release (``stop``,
a steal, the budget or a dropped Sample) fades it out over ``SAMPLE_RELEASE_S``, a raised
cosine. A mono file goes to its instrument's bus, panned there as any instrument; a stereo
one writes its left channel there and its right to the pair instrument's
(``SM_PAIR``), the two panned hard left and right, each scaled by the balance's
equal-power gain over ``sqrt(2)`` (which the hard pan gives back), so at the centre
each channel plays as recorded. It costs ``SAMPLE_COST`` of an analog voice.

The drum kinds
--------------

Each drum kind is one of ``dsp.drums``' models (``kind - KIND_KICK``), with its
state from ``V_STATE`` (``drums.SLOTS`` slots) and its controls at ``P_CTRL + D_*``,
read once at the hit. A drum voice starts with its gate at 0: it is a one-shot that
``note_off`` cannot find, and it stops on its own below ``SILENT``. Its instrument's
``polyphony`` is how many hits ring at once (1 by default, as on an 808): one more
fades the oldest out over ``CHOKE_S``, as does a hit on another instrument in the same
choke group (``D_CHOKE``: the closed hi-hat chokes the open one). Drums take a
cheaper path than the analog voice (the stream rate; only the square-wave banks run
faster, at four times it), and the budget counts each drum voice at its measured share of an analog
voice (``drums.COST``, 0.05 to 0.5), so a whole kit costs about 1.4 voices.

The sfx kind
------------

It keeps ``dsp.drums``' state header (fade, level, gain, volume), so the budget fades
and weighs it as it does drums, and has a delay line in its voice's row of voice
memory (``_memory``): the phaser comb. ``Pluck`` has no kind of its own: it is the
analog kind with a fixed patch (see ``instrument.Pluck``), costing an analog voice.

- **Sfx** (``dsp.sfxr``): a one-shot like a drum (gate 0, never waits, its own
  ``polyphony`` hits at once, no choke group), reading its parameters at
  ``P_CTRL + SFX_*`` once, at the hit; ``Sfx`` writes them through the event queue,
  so each hit gets the parameters queued before it. Counted at ``sfxr.COST``.

Controls, at ``P_CTRL + A_*`` (``_shared``; ``Synth`` documents units and ranges):

    0 cutoff, 1 resonance, 2 filter_type, 3 keytrack, 4 drive, 5 osc1_wave,
    6 osc2_wave, 7 detune, 8 pulse_width, 9 drift, 10 osc1_level, 11 osc2_level,
    12 sub_level, 13 noise_level, 14 noise_color, 15 attack, 16 decay, 17 sustain, 18 release,
    19 filter_attack, 20 filter_decay, 21 filter_sustain, 22 filter_release,
    23 filter_env_amount,
    24 pitch_env_amount, 25 lfo_rate, 26 lfo_shape, 27 lfo_to_pitch,
    28 lfo_to_cutoff, 29 lfo_to_pwm, 30 glide, then Pluck's own 31 and 32, and the
    rhythm: 33 rate, 34 depth_amp, 35 depth_cutoff, 36 phase at sample 0, 37 wave,
    38 osc3_wave, 39 osc3_level, 40 osc3_detune, 41 osc3_track, 42 osc1_octave,
    43 osc2_octave, 44 osc3_octave, 45 sync, 46 osc2_to_osc1, 47 osc2_to_pwm,
    48 osc2_to_cutoff, 49 filter_env_to_osc1, 50 filter_env_to_pwm, 51 osc3_to_pitch,
    52 osc3_to_cutoff, 53 unison, 54 unison_detune, 55 unison_spread, 56 tolerance,
    57 highpass (0: off), 58 amp_source, 59 the pitch bend (semitones; ``Synth.play``
    writes it), 60 lfo_mode (0 key, 1 free), 61 lfo_delay (seconds), 62 osc1_model
    (0 vco, 1 dco) and 63 env_model (0 analog, 1 juno)

State slots, from ``V_STATE`` (126 of the 127):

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
    | 74..83 | this buffer's coefficients: glide, the six ADSR rates, drift, DC  |
    | 84     | the ``H_CALLS`` they were computed in                             |
    | 85     | 0, or 1 + samples into the voice budget's fade-out                |
    | 86     | that fade's length, samples (``FADE_S`` or ``FADE_RELEASED_S``)   |
    | 87, 88 | the rhythm's glided depths: loudness, cutoff (octaves)            |
    | 89..93 | the rhythm's controls the voice plays (rate to wave)              |
    | 94     | osc3 phase, cycles                                                |
    | 95     | osc3 drift wander                                                 |
    | 96     | osc3's own xorshift32 state (its start phase and drift), so osc3  |
    |        | never moves slot 2's sequence: patches without it sound as before |
    | 97, 98 | osc3's glided level and detune                                    |
    | 99..105| the modulation depths, glided (``MODS`` order: osc2 to osc1, PWM  |
    |        | and cutoff; filter env to osc1 and PWM; osc3 to pitch and cutoff) |
    |106..109| sync: osc1's two delayed 8x samples, then the reset's corrections |
    |        | still owed to the next two                                        |
    | 110    | whether the last chunk synced (off to on restarts 106..109)       |
    |111..114| unison: group size, copy number, place in the group, glided pan   |
    |115..117| tolerance offsets: pitch, cutoff, envelope times                  |
    | 118    | the pre-filter high-pass's integrator                             |
    | 119    | glided pitch bend, semitones                                      |
    | 120    | the high-pass's glided cutoff, log2 Hz                            |
    | 121    | its crossfade, 0 (dry) to 1 (high-passed)                         |
    | 122    | the tail-out: samples left (0: none)                              |
    | 123    | the output's last sample; in the tail-out, the step it ramps by   |
    | 124    | the LFO delay's fade-in, 0 at the note-on to 1                    |
    | 125    | the free LFO's xorshift32 state, copied from the instrument's     |

The voice stops (``V_ACTIVE`` 0) when its release is below ``SILENT`` (-90 dBFS at
full scale), or when the budget's fade has ended. If its output is not silent then (a
low note's DC blocker still holds a tail after a short release), it first ramps that
last value down to 0 over ``TAIL_S`` without rendering, so the stop never clicks.
"""

import math

from numba import njit
from numba.np.numpy_support import carray

from kiln.sound._atomics import fence  # first: importing it clears a stale Numba cache
from kiln.sound._fntable import call, float32_at
from kiln.sound._shared import (
    A_AMP_SOURCE,
    A_ATTACK,
    A_BEND,
    A_CUTOFF,
    A_DECAY,
    A_DETUNE,
    A_DRIFT,
    A_DRIVE,
    A_ENV_MODEL,
    A_FILTER_ATTACK,
    A_FILTER_DECAY,
    A_FILTER_ENV_AMOUNT,
    A_FILTER_ENV_TO_OSC1,
    A_FILTER_ENV_TO_PWM,
    A_FILTER_RELEASE,
    A_FILTER_SUSTAIN,
    A_FILTER_TYPE,
    A_GLIDE,
    A_HIGHPASS,
    A_KEYTRACK,
    A_LFO_DELAY,
    A_LFO_MODE,
    A_LFO_RATE,
    A_LFO_SHAPE,
    A_LFO_TO_CUTOFF,
    A_LFO_TO_PITCH,
    A_LFO_TO_PWM,
    A_NOISE_COLOR,
    A_NOISE_LEVEL,
    A_OSC1_LEVEL,
    A_OSC1_MODEL,
    A_OSC1_OCTAVE,
    A_OSC1_WAVE,
    A_OSC2_LEVEL,
    A_OSC2_OCTAVE,
    A_OSC2_TO_CUTOFF,
    A_OSC2_TO_OSC1,
    A_OSC2_TO_PWM,
    A_OSC2_WAVE,
    A_OSC3_DETUNE,
    A_OSC3_LEVEL,
    A_OSC3_OCTAVE,
    A_OSC3_TO_CUTOFF,
    A_OSC3_TO_PITCH,
    A_OSC3_TRACK,
    A_OSC3_WAVE,
    A_PITCH_ENV_AMOUNT,
    A_PULSE_WIDTH,
    A_RELEASE,
    A_RESONANCE,
    A_RHYTHM_DEPTH_AMP,
    A_RHYTHM_DEPTH_CUTOFF,
    A_RHYTHM_PHASE,
    A_RHYTHM_RATE,
    A_RHYTHM_WAVE,
    A_SUB_LEVEL,
    A_SUSTAIN,
    A_SYNC,
    A_TOLERANCE,
    A_UNISON,
    A_UNISON_DETUNE,
    A_UNISON_SPREAD,
    AG_FADING,
    AG_PRIV,
    AG_ROWS,
    AGE_STEP,
    B_GEN,
    B_PAN,
    B_SIDE,
    B_USED,
    BANK_COPY_OFF,
    BANK_HALF,
    BANK_MAX,
    BANK_OFF,
    BANK_PAIR,
    BANK_PAIR_GEN,
    BANK_RETRIES,
    BANK_ROW_COST,
    BANK_ROWS,
    BANK_STATE,
    BANK_W,
    BUS_OFF,
    BUS_W,
    BUSES_OFF,
    CHAIN_COPY_OFF,
    CHAIN_OFF,
    CHAIN_RETRIES,
    CHAIN_SLOTS,
    CHAIN_W,
    CROWD_COST,
    CTRL_LOG_LEN,
    CTRL_LOG_OFF,
    CTRL_LOG_W,
    D_CHOKE,
    D_CLICK,
    D_DECAY,
    D_DRIVE,
    D_DROP,
    D_DROP_TIME,
    D_SNAPPY,
    D_TONE,
    EV_CONTROL,
    EV_NOTE_OFF,
    EV_NOTE_ON,
    EV_RULE,
    EVENT_CAP,
    EVENT_OFF,
    EVENT_W,
    FN_BANK,
    FN_LIMITER,
    FN_OFF,
    FN_USER,
    FX_SLOTS,
    FXP_OFF,
    FXP_TYPE,
    FXP_W,
    FXS_OFF,
    FXS_W,
    GLIDE_S,
    H_ADMIT_WAITS,
    H_BUDGET_FADES,
    H_CALLS,
    H_CTRL_LOGN,
    H_CTRL_SEEN,
    H_CTRL_SEQ,
    H_EV_READ,
    H_EV_WRITE,
    H_FRAMES,
    H_IN_CH,
    H_LAYOUT,
    H_NEXT_ROW,
    H_NOTES_ON,
    H_OUT_CH,
    H_OUT_GAIN,
    H_POOL,
    H_POOL_LEN,
    H_RING_POS,
    H_SCHED_N,
    H_SR,
    H_STEALS,
    H_T0,
    H_TLAST,
    KIND_ANALOG,
    KIND_BANK,
    KIND_CROWD,
    KIND_CYMBAL,
    KIND_KICK,
    KIND_SAMPLE,
    KIND_SFX,
    LAYOUT_ID,
    LF_AT,
    LF_HELD,
    LF_PHASE,
    LF_RNG,
    LF_W,
    LFO_OFF,
    LIM_MEM_OFF,
    LIM_OFF,
    MASTER,
    MASTER_L,
    MASTER_R,
    MAX_FRAMES,
    MAX_INSTR,
    MAX_VOICES,
    P_ACTIVE,
    P_CTRL,
    P_GEN,
    P_KIND,
    P_PAN,
    P_POLYPHONY,
    P_VOLUME,
    PARAM_OFF,
    PARAM_W,
    RING_LEN,
    RING_OFF,
    SAMPLE_RELEASE_S,
    SCHED_CAP,
    SCHED_OFF,
    SCHED_W,
    SCRATCH_OFF,
    SCRATCH_R_OFF,
    SIDES_OFF,
    SM_LOOP,
    SM_OFFSET,
    SM_PAIR,
    SM_PAIR_GEN,
    SM_PAN,
    SM_SPEED,
    SOUNDING_MAX,
    SOUNDING_PER_INSTRUMENT,
    SV_CHANNELS,
    SV_FRAMES,
    SV_GAIN,
    SV_LEN,
    SV_OFFSET,
    SV_PAN,
    SV_POS,
    SV_RATE,
    SV_RELEASE,
    SV_SPEED,
    UNISON_HEAVY_MAX,
    UNISON_MAX,
    V_ACTIVE,
    V_AGE,
    V_FREQ,
    V_GATE,
    V_GEN,
    V_INSTR,
    V_KIND,
    V_NOTE,
    V_STATE,
    V_VELOCITY,
    VOICE_MEM_LEN,
    VOICE_MEM_OFF,
    VOICE_OFF,
    VOICE_W,
    WORK_L,
    WORK_R,
)
from kiln.sound.dsp import drums, env, lfo, osc, sfxr
from kiln.sound.dsp import filter as flt

# Events applied per buffer at most, from the queue and from the schedule: a burst beyond
# them spills into the next buffers instead of overrunning this one (a fraction of a
# millisecond of drain work in the worst case). Moving an event to the schedule is free.
EVENT_BUDGET = 256
SCHED_BUDGET = 256
NOTE_MATCH = 2.0 ** (0.25 / 12.0) - 1.0  # note_off(freq) matches within a quarter semitone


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
S_COEF = 74  # coefficients computed once per buffer (10 slots)
S_COEF_CALL = 84  # the H_CALLS they were computed in
S_FADE = 85  # 0, or 1 + samples into the voice budget's fade
S_FADE_N = 86  # that fade's length, samples
S_RHYTHM = 87  # the rhythm's glided depths (2 slots): loudness, cutoff
S_RULE = 89  # the rhythm's controls the voice plays (5 slots, from A_RHYTHM_RATE on)
S_PH3 = 94
S_DRIFT3 = 95
S_RNG3 = 96  # osc3's own random numbers: slot 2's sequence stays as without osc3
S_L3 = 97  # osc3's glided level
S_DET3 = 98  # and detune (outside SMOOTHED, so the slots before keep their places)
S_MOD = 99  # the modulation depths, glided (7 slots, in MODS order)
S_SYNC = 106  # hard sync: osc1's two delayed samples and two corrections to come
S_SYNC_ON = 110  # 1 if the voice's last chunk was synced
S_UNI_N = 111  # the voice's unison group: its size (0 or 1: alone),
S_UNI_IDX = 112  # its copy number (0 leads the group),
S_UNI_POS = 113  # and its place in it, -1 to 1 (its share of the detune and the spread)
S_PAN = 114  # its glided stereo position (unison_spread * S_UNI_POS)
S_TOL = 115  # tolerance offsets: pitch (octaves), cutoff (octaves), envelope times (log2)
S_HPF = 118  # the pre-filter high-pass's integrator
S_BEND = 119  # the glided pitch bend, semitones (past every classic-synth slot)
S_HPG = 120  # the high-pass's glided cutoff, log2 Hz
S_HPMIX = 121  # and its crossfade: 0 dry (off), 1 high-passed
S_TAIL = 122  # the tail-out after the stop: samples left
S_LAST = 123  # the voice's last output sample; in the tail-out, the step it ramps by
S_LFO_IN = 124  # the LFO delay's fade-in, 0 to 1
S_LFO_RNG = 125  # in free mode, the instrument LFO's random numbers (sample-and-hold)
S_END = 126
FILTER_SLOTS = 6
# Every analog state slot fits in the voice record: a larger S_END would overwrite the
# next voice (Numba has no bounds checks).
assert V_STATE + S_END <= V_NOTE, (V_STATE, S_END, V_NOTE)
# The voice generators are seeded from a row's address at the record's old width (128):
# that keeps every existing patch's drift bit-identical to main and to the goldens,
# whatever VOICE_W grows to.
SEED_STRIDE = 128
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
# The modulation depths, in slot order from S_MOD. Each glides like SMOOTHED; at 0 (with
# sync off) the voice takes the unmodulated path, which renders as before they existed.
MODS = (
    A_OSC2_TO_OSC1,
    A_OSC2_TO_PWM,
    A_OSC2_TO_CUTOFF,
    A_FILTER_ENV_TO_OSC1,
    A_FILTER_ENV_TO_PWM,
    A_OSC3_TO_PITCH,
    A_OSC3_TO_CUTOFF,
)
LADDER = 3  # filter_type 3; 0 to 2 and 4 are the SVF outputs (dsp.filter.LOWPASS ...)
LP24 = 5  # filter_type 5: the OTA cascade (dsp.filter.ota_lowpass)
IR3109 = 6  # filter_type 6: the Juno-60's VCF (dsp.filter.ir3109)
# osc1_model "dco", the Juno-60's DCO (Thea Flowers, "The design of the Juno DCO",
# blog.thea.codes): an integrator ramp reset by a divider of a master clock, so no drift;
# on the Juno-6/60 the ramp falls (0 to -12 V), so osc1 is inverted, which also puts its
# pulse (a comparator on the ramp) high while the falling ramp is above the threshold.
# The sub is a flip-flop toggled at the ramp's resets: the voice's sub already runs at
# half osc1's phase, edges on its resets. ESTIMATES (not found for the Juno-60; from the
# KR-106 docs' calibration, juno-60-numbers.md section 1): the pulse width runs from a
# square (0.5) to DCO_PW_MAX, and the sub sits DCO_SUB (+2.5 dB) over a full saw.
DCO_PW_MIN = 0.5
DCO_PW_MAX = 0.95  # estimate
DCO_SUB = 1.33  # estimate: KR-106 mixes the sub at 0.67 against the saw's 0.5
# amp_source: what drives the VCA.
AMP_FILTER = 1  # the filter ADSR (the Juno's shared envelope)
AMP_GATE = 2  # the gate, opening and closing over GATE_S (organ-style)
GATE_S = 0.005
OVERSAMPLE = 8  # oscillators and drive; the filters and VCA run at 4x
DRIVE_BASE = 0.5  # drive gain at drive 0
DRIVE_DB = 30.0  # extra drive gain at drive 1
NOISE_FLOOR = 1e-4  # analog hiss at the filter input, about -80 dB: starts self-oscillation
VOICE_GAIN = 0.16  # headroom: a default note at volume 1 peaks near -14 dBFS
VCA_KNEE = 0.5  # the VCA is linear up to here (after VOICE_GAIN),
VCA_LEVEL = 0.9  # and bends softly toward here
LOG2_C4 = math.log2(261.6255653005986)  # keytracking pivot: middle C keeps the cutoff
# Osc3 with osc3_track off ignores the note, its glide and every pitch modulation, as the
# Minimoog's oscillator 3 with keyboard control off: it runs at OSC3_FREE_HZ times
# 2 ** (octave + detune / 1200), 0.25 to 16 Hz over the octave and detune ranges (with
# drift), a low rate for a slow wobble now and a modulation source later.
OSC3_FREE_HZ = 2.0
LOG2_OSC3_FREE = math.log2(OSC3_FREE_HZ)
# _exp2's Taylor coefficients.
LN2 = math.log(2.0)
C3 = 1.0 / 6.0
C4 = 1.0 / 24.0
C5 = 1.0 / 120.0
C6 = 1.0 / 720.0
C7 = 1.0 / 5040.0
DC_HZ = 10.0
# Sounding-voice budget (SOUNDING_MAX, SOUNDING_PER_INSTRUMENT in _shared). One analog
# voice costs about 1/60 of an M3 Pro core (measured 56-74 voices per core on a quiet
# machine, fewer under load), so 24 voices take about 40% of the audio thread's time,
# leaving room for the voices that are fading out, the rest of the mix, a busy machine
# and slower ones. Beyond the budget the quietest released voice fades out over
# FADE_RELEASED_S (a tail already decaying: the short fade keeps fading voices cheap
# when a fast run of notes steals one every note), else the oldest held one over
# FADE_S; both raised cosines, which keep even a loud held note's fade free of
# clicks. A new voice is admitted while the voices sounding, fresh ones
# included, stay within SOUNDING_MAX + ADMIT_SLACK; past that it waits one buffer, so a
# burst of notes across many instruments cannot overrun a buffer.
FADE_S = 0.005
FADE_RELEASED_S = 0.002
ADMIT_SLACK = 8
# A released voice stops once it is this quiet, at full scale (-90 dBFS): the last
# quarter of an exponential release is inaudible, but would still cost a voice.
SILENT = 10.0 ** (-90.0 / 20.0)
CHOKE_S = 0.003  # a choked drum hit fades out over this (raised cosine)
# A stopping analog voice whose output is still above SILENT ramps it to 0 over this.
TAIL_S = 0.002
assert V_STATE + drums.SLOTS <= V_NOTE, (V_STATE, drums.SLOTS, V_NOTE)
assert V_STATE + sfxr.SLOTS <= V_NOTE, (V_STATE, sfxr.SLOTS, V_NOTE)
# The bank and crowd voices clear AG_PRIV + 16 slots from V_STATE (_start_agents).
assert V_STATE + AG_PRIV + 16 <= V_NOTE, (V_STATE, AG_PRIV, V_NOTE)
assert sfxr.PHASER_LEN + 1 <= VOICE_MEM_LEN
LADDER_OUT = 2.0  # the ladder sees its input at half level, so its in-loop tanh stays gentle
# The rhythm's saw and square cross their edges over a raised cosine this long either side.
RHYTHM_EDGE_S = 0.001
assert V_STATE + SV_LEN <= V_NOTE, (V_STATE, SV_LEN, V_NOTE)
# A sample voice's cost against the budget, in analog voices, measured offline (2026-10-15,
# M3 Pro, 16 looping stereo plays): 5.3 us a 256-frame buffer at speed 1, 8.4 us at 1.3
# (interpolating), against 83 us for an analog voice. Rounded up.
SAMPLE_COST = 0.1
# What an analog voice's patch adds to its cost against the budget (1.0 plain), from
# µs per voice per 256-frame buffer measured offline (2026-10-18, M3 Pro, load 5 to 6,
# min of 12 rounds): plain 84.5, osc3 on 94.1 (1.11), sync 94.2 (1.12), sync with
# cross-mod 111.4 (1.32), a full Poly-Mod patch 139.9 (1.66). Rounded up.
W_OSC3 = 0.15  # osc3 sounding or modulating
W_MODDED = 0.15  # the modulated 8x loop: sync, or any audio-rate route
W_FM = 0.2  # exponential FM: osc2_to_osc1, osc3_to_pitch
# filter_type "lp24": 98.4 against the ladder's 89.1 (1.10; 2026-10-18, load 7 to 8, min
# of 10 rounds). The notch, highpass and amp_source cost nothing measurable (within 1%).
W_LP24 = 0.1
# filter_type "ir3109": 131.8 against the ladder's 85.2 and lp24's 95.5 (1.55; 2026-10-19,
# load 5 to 7, min of 10 rounds, 8 notes at resonance 0.5): five tanh and two loop solves.
W_IR3109 = 0.55
W_ROUTES = 0.32  # pulse-width and cutoff routes (per-sample widths, a cutoff per 4x sample)
# Tolerance at 1: each voice row's fixed offsets reach these (uniform, either way).
TOL_CENTS = 10.0
TOL_CUTOFF_OCT = 0.25
TOL_ENV_OCT = 0.32  # envelope times x0.8 to x1.25
SAMPLE_SPEED_MIN = 1.0 / 16.0  # four octaves down,
SAMPLE_SPEED_MAX = 16.0  # and four up
HALF_POWER = 1.0 / math.sqrt(2.0)  # a stereo file's channel before its hard-panned bus


@njit(**_JIT)
def _exp2(x):
    """``2 ** x`` for the per-sample exponential FM: inline arithmetic, ``x`` clamped to +-16.

    ``(2 ** (x / 8)) ** 8``: the 7th-order Taylor series of ``exp(x ln 2 / 8)``, squared
    three times. A call to ``pow`` there would cost the loop around it its registers;
    this costs ten multiply-adds. The routes reach about 11 octaves at their extremes (a
    mix's peaks above 1 at full depth). Relative error under 2e-6 up to ``|x|`` 6 (0.003
    cents), 2e-5 at 8 (0.03 cents), 3e-4 at 11 (0.6 cents) and 1e-2 at the clamp, 16
    (16 cents, where osc1 is already pinned at 0.45 sr upward or near 0 Hz downward).
    Past 16 the series would stop rising: the clamp keeps it monotonic.
    """
    x = min(max(x, -16.0), 16.0)
    f = x * (LN2 / 8.0)
    p = 1.0 + f * (1.0 + f * (0.5 + f * (C3 + f * (C4 + f * (C5 + f * (C6 + f * C7))))))
    p = p * p
    p = p * p
    return p * p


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
    osc.seed(block, s + S_RNG, block[H_FRAMES] * 977.0 + _seed_address(v))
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
    block[s + S_RHYTHM] = block[p + P_CTRL + A_RHYTHM_DEPTH_AMP]
    block[s + S_BEND] = block[p + P_CTRL + A_BEND]  # a note struck while bent starts bent
    block[s + S_RHYTHM + 1] = block[p + P_CTRL + A_RHYTHM_DEPTH_CUTOFF]
    # Osc3 draws from its own generator, seeded apart from slot 2's.
    osc.seed(block, s + S_RNG3, block[H_FRAMES] * 1013.0 + _seed_address(v) + 7919.0)
    block[s + S_PH3] = 0.5 + 0.5 * osc.white(block, s + S_RNG3)
    w = osc.white(block, s + S_RNG3) + osc.white(block, s + S_RNG3) + osc.white(block, s + S_RNG3)
    block[s + S_DRIFT3] = w / scale
    block[s + S_L3] = block[p + P_CTRL + A_OSC3_LEVEL]
    block[s + S_DET3] = block[p + P_CTRL + A_OSC3_DETUNE]
    for i in range(len(MODS)):
        block[s + S_MOD + i] = block[p + P_CTRL + MODS[i]]
    hp = block[p + P_CTRL + A_HIGHPASS]
    if hp > 0.0:  # a note struck with the high-pass on starts high-passed, at its cutoff
        block[s + S_HPG] = math.log2(hp)
        block[s + S_HPMIX] = 1.0


@njit(**_JIT)
def _free_lfo(block, slot, inc, shape, t0):
    """Brings instrument ``slot``'s free LFO to sample ``t0``; returns its record's offset.

    Its voices each run a copy of it through the chunk from there, in step: the same
    phase, increment and random numbers give every voice the same value at each sample.
    Between chunks (and while no note plays) it moves on in one step, by the samples
    since, drawing a new sample-and-hold value if it wrapped, as the voices' copies did.
    """
    lf = LFO_OFF + slot * LF_W
    if block[lf + LF_RNG] == 0.0:  # its first use: seeded from its slot, the same every run
        osc.seed(block, lf + LF_RNG, slot * 7919.0 + 104729.0)
        block[lf + LF_HELD] = osc.white(block, lf + LF_RNG)
        block[lf + LF_AT] = t0
    elapsed = t0 - block[lf + LF_AT]
    if elapsed != 0.0:
        phase = block[lf + LF_PHASE] + inc * elapsed
        if phase >= 1.0 or phase < 0.0:
            phase -= math.floor(phase)
            if shape == lfo.SAMPLE_HOLD:
                block[lf + LF_HELD] = osc.white(block, lf + LF_RNG)
        block[lf + LF_PHASE] = phase
        block[lf + LF_AT] = t0
    return lf


@njit(**_JIT)
def _rhythm_wave(wave, phase, edge):
    """The rhythm's wave at ``phase`` (cycles, in [0, 1)), -1 to 1, as ``agents.Wave`` has it.

    ``edge`` (cycles) is the half-width of the raised-cosine crossing at the saw's and the
    square's jumps; 0 keeps them sharp.
    """
    if wave == 0:
        return math.sin(2.0 * math.pi * phase)
    if wave == 1:
        x = phase - 0.25
        x -= math.floor(x)
        return 4.0 * abs(x - 0.5) - 1.0
    d = phase - 0.5
    if wave == 2:
        if abs(d) < edge:  # down over a raised cosine, from the ramp's value at each end
            return (1.0 - 2.0 * edge) * math.cos(0.5 * math.pi * (d / edge + 1.0))
        x = phase + 0.5
        return 2.0 * (x - math.floor(x)) - 1.0
    if abs(d) < edge:
        return math.cos(0.5 * math.pi * (d / edge + 1.0))
    d = phase if phase < 0.5 else phase - 1.0
    if abs(d) < edge:  # up, -1 to 1
        return -math.cos(0.5 * math.pi * (d / edge + 1.0))
    return 1.0 if phase < 0.5 else -1.0


@njit(**_JIT)
def _offset_log2(block, v, c):
    """Voice ``v``'s pitch offset, octaves: its unison copy's share of ``unison_detune``
    (live) plus its tolerance (drawn at its start). 0.0 for a voice alone."""
    s = v + V_STATE
    det = block[s + S_UNI_POS] * 0.5 * block[c + A_UNISON_DETUNE] / 1200.0
    return det + block[s + S_TOL]


@njit(**_JIT)
def _tail_out(block, v, start, n):
    """Ramps a stopped voice's last output to 0 from sample ``start``; frees it at 0."""
    s = v + V_STATE
    left = block[s + S_TAIL]
    step = block[s + S_LAST]
    for j in range(start, n):
        if left <= 0.0:
            break
        left -= 1.0
        block[SCRATCH_OFF + j] += step * left
    block[s + S_TAIL] = left
    if left <= 0.0:
        block[v + V_ACTIVE] = 0.0


@njit(**_JIT)
def _render_analog(block, v, n, sr, k_glide, t0):
    s = v + V_STATE
    if block[s + S_TAIL] > 0.0:  # stopped, ramping its last output down
        _tail_out(block, v, 0, n)
        return
    p = PARAM_OFF + int(block[v + V_INSTR]) * PARAM_W
    c = p + P_CTRL
    sr2 = 2.0 * sr
    sr4 = 4.0 * sr
    sr8 = OVERSAMPLE * sr
    osc_max = 0.45 * sr  # oscillators stop below Nyquist: nothing ultrasonic to beat
    gate = block[v + V_GATE]
    t_vel = block[v + V_VELOCITY]
    # Unison copies and tolerances: offsets of 0 (a voice alone, tolerance 0) add nothing.
    t_logf = math.log2(max(block[v + V_FREQ], 1e-3)) + _offset_log2(block, v, c)
    tol_cut = block[s + S_TOL + 1]
    wave1 = int(block[c + A_OSC1_WAVE])
    wave2 = int(block[c + A_OSC2_WAVE])
    wave3 = int(block[c + A_OSC3_WAVE])
    oct1 = block[c + A_OSC1_OCTAVE]  # 0.0 adds exactly nothing: old patches stay bit-exact
    oct2 = block[c + A_OSC2_OCTAVE]
    oct3 = block[c + A_OSC3_OCTAVE]
    track3 = block[c + A_OSC3_TRACK] > 0.5
    ftype = int(block[c + A_FILTER_TYPE])
    pink = block[c + A_NOISE_COLOR] > 0.5
    glide_s = block[c + A_GLIDE]
    sus = block[c + A_SUSTAIN]
    fsus = block[c + A_FILTER_SUSTAIN]
    lfo_inc = block[c + A_LFO_RATE] / sr
    lfo_shape = int(block[c + A_LFO_SHAPE])
    lfo_rng = s + S_RNG
    lfo_delay = block[c + A_LFO_DELAY]
    lfo_in = block[s + S_LFO_IN]
    lfo_in_step = 1.0 / (lfo_delay * sr) if lfo_delay > 0.0 else 0.0
    drift_c = block[c + A_DRIFT] / 1200.0
    dco = block[c + A_OSC1_MODEL] > 0.5
    if dco:
        drift_c = 0.0  # a divided master clock: no drift
    # env_model "juno": the Juno-60's RC envelope (dsp.env.JUNO_*), on both ADSRs.
    e_ar = env.ATTACK_RATIO
    e_dr = env.DECAY_RATIO
    e_rr = env.RELEASE_RATIO
    if block[c + A_ENV_MODEL] > 0.5:
        e_ar = env.JUNO_ATTACK_RATIO
        e_dr = env.JUNO_DR_RATIO
        e_rr = env.JUNO_DR_RATIO
    # Events split a buffer into chunks; the transcendental coefficients are worked out
    # on the voice's first chunk of each buffer and reused for the rest.
    cf = s + S_COEF
    if block[s + S_COEF_CALL] != block[H_CALLS]:
        block[s + S_COEF_CALL] = block[H_CALLS]
        block[cf] = env.glide_coef(max(glide_s, GLIDE_S), sr)
        et = 2.0 ** block[s + S_TOL + 2]  # the tolerance's envelope times (1.0: exact)
        block[cf + 1] = env.rc_coef(block[c + A_ATTACK] * et, sr, e_ar)
        block[cf + 2] = env.rc_coef(block[c + A_DECAY] * et, sr, e_dr)
        block[cf + 3] = env.rc_coef(block[c + A_RELEASE] * et, sr, e_rr)
        block[cf + 4] = env.rc_coef(block[c + A_FILTER_ATTACK] * et, sr, e_ar)
        block[cf + 5] = env.rc_coef(block[c + A_FILTER_DECAY] * et, sr, e_dr)
        block[cf + 6] = env.rc_coef(block[c + A_FILTER_RELEASE] * et, sr, e_rr)
        drift_a, drift_scale = osc.drift_coefs(sr)
        block[cf + 7] = drift_a
        block[cf + 8] = drift_scale
        block[cf + 9] = math.exp(-2.0 * math.pi * DC_HZ / sr)
    k_port = block[cf]
    a_c = block[cf + 1]
    d_c = block[cf + 2]
    r_c = block[cf + 3]
    fade = block[s + S_FADE]  # 0, or 1 + samples into the budget's fade-out
    fade_n = block[s + S_FADE_N]
    stopped = False
    fa_c = block[cf + 4]
    fd_c = block[cf + 5]
    fr_c = block[cf + 6]
    amp_source = int(block[c + A_AMP_SOURCE])
    if amp_source == AMP_FILTER:  # the amp follows the filter ADSR, exactly
        a_c = fa_c
        d_c = fd_c
        sus = fsus
        r_c = fr_c
    a_ar = e_ar  # the amp ADSR's ratios
    a_dr = e_dr
    a_rr = e_rr
    if amp_source == AMP_GATE:  # on and off, with no click
        a_ar = env.ATTACK_RATIO
        a_dr = env.DECAY_RATIO
        a_rr = env.RELEASE_RATIO
        a_c = env.rc_coef(GATE_S, sr, env.ATTACK_RATIO)
        d_c = a_c
        sus = 1.0
        r_c = env.rc_coef(GATE_S, sr, env.RELEASE_RATIO)
    # The high-pass: its cutoff glides in log2 Hz, and on and off crossfade over GLIDE_S;
    # fully off (0, and faded out) skips it whole. Settled and on, it runs exactly as fixed.
    hp_hz = block[c + A_HIGHPASS]
    hp_mix = block[s + S_HPMIX]
    hpg = block[s + S_HPG]
    t_mix = 0.0
    t_hpg = hpg  # turned off: it fades out at the cutoff it had
    if hp_hz > 0.0:
        t_mix = 1.0
        t_hpg = math.log2(hp_hz)
        if hp_mix == 0.0:
            hpg = t_hpg  # coming on: nothing to glide from
    use_hp = hp_hz > 0.0 or hp_mix > 0.0
    hp_glide = hpg != t_hpg
    hp_fade = hp_mix != t_mix
    hp_step = 1.0 / (GLIDE_S * sr) if t_mix > 0.0 else -1.0 / (GLIDE_S * sr)
    g_hp = 0.0
    if not use_hp:
        block[s + S_HPF] = 0.0  # nothing stale when it comes on
    elif not hp_glide:
        g_hp = flt.prewarp(hp_hz if hp_hz > 0.0 else 2.0**hpg, sr4)
    drift_a = block[cf + 7]
    drift_scale = block[cf + 8]
    dc_pole = block[cf + 9]
    cut_max = math.log2(0.45 * sr2)
    drive_in = math.log(10.0) * DRIVE_DB / 20.0
    s_frq = s + S_FREQ
    # The rhythm: the phase at this chunk's first sample, t0, exact; then a step a sample.
    # A held voice plays its instrument's rule; a released one keeps the rule it last
    # played, so the tail of a slot's old note never takes on the next note's rule.
    rule = s + S_RULE - A_RHYTHM_RATE  # rule + A_RHYTHM_* is the voice's copy of the control
    if gate > 0.0:
        for i in range(A_RHYTHM_RATE, A_RHYTHM_WAVE + 1):
            block[rule + i] = block[c + i]
    t_rda = block[rule + A_RHYTHM_DEPTH_AMP]
    t_rdc = block[rule + A_RHYTHM_DEPTH_CUTOFF]
    rda = block[s + S_RHYTHM]
    rdc = block[s + S_RHYTHM + 1]
    rhythm = t_rda != 0.0 or t_rdc != 0.0 or rda != 0.0 or rdc != 0.0
    r_rate = max(block[rule + A_RHYTHM_RATE], 0.0)
    r_wave = int(block[rule + A_RHYTHM_WAVE])
    r_inc = r_rate / sr
    r_edge = min(r_rate * RHYTHM_EDGE_S, 0.25)
    r_ph = block[rule + A_RHYTHM_PHASE] + r_rate * t0 / sr
    r_ph -= math.floor(r_ph)

    logf = math.log2(max(block[s_frq], 1e-3))
    prev_gate = block[s + S_GATE]
    if gate > 0.0 and prev_gate == 0.0:
        env.adsr_gate(block, s + S_AMP, True)
        env.adsr_gate(block, s + S_FENV, True)
        block[s + S_LFO] = 0.0
        lfo_in = 0.0
        if glide_s <= 0.0:
            logf = t_logf
    elif gate == 0.0 and prev_gate > 0.0:
        env.adsr_gate(block, s + S_AMP, False, a_rr)
        env.adsr_gate(block, s + S_FENV, False, e_rr)
    block[s + S_GATE] = gate
    if block[c + A_LFO_MODE] > 0.5:  # free: a copy of the instrument's one LFO, in step
        lf = _free_lfo(block, int(block[v + V_INSTR]), lfo_inc, lfo_shape, t0)
        block[s + S_LFO] = block[lf + LF_PHASE]
        block[s + S_LFO + 1] = block[lf + LF_HELD]
        block[s + S_LFO_RNG] = block[lf + LF_RNG]
        lfo_rng = s + S_LFO_RNG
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
    if dco:
        t_l1 = -t_l1  # the falling ramp, its comparator pulse high above the threshold
        t_ls *= DCO_SUB
        t_pw = min(max(t_pw, DCO_PW_MIN), DCO_PW_MAX)
    t_ln = block[c + A_NOISE_LEVEL]
    t_det = block[c + A_DETUNE]
    t_fea = block[c + A_FILTER_ENV_AMOUNT]
    t_pea = block[c + A_PITCH_ENV_AMOUNT]
    t_lp = block[c + A_LFO_TO_PITCH]
    t_lc = block[c + A_LFO_TO_CUTOFF]
    t_lw = block[c + A_LFO_TO_PWM]
    t_kt = block[c + A_KEYTRACK]
    t_bend = block[c + A_BEND]
    t_l3 = block[c + A_OSC3_LEVEL]
    t_det3 = block[c + A_OSC3_DETUNE]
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
    bend = block[s + S_BEND]
    vel = block[s + S_VEL]
    width0 = block[s + S_WIDTH]
    ph1 = block[s + S_PH1]
    ph2 = block[s + S_PH2]
    phs = block[s + S_PHSUB]
    ph3 = block[s + S_PH3]
    l3 = block[s + S_L3]
    det3 = block[s + S_DET3]
    # Sync and modulation: with sync off and every depth (glided and target) at 0 the
    # voice takes the unmodulated path below, untouched, so old patches stay bit-exact.
    sync = block[c + A_SYNC] > 0.5
    md = s + S_MOD
    m21 = block[md]
    m2w = block[md + 1]
    m2c = block[md + 2]
    me1 = block[md + 3]
    mew = block[md + 4]
    m3p = block[md + 5]
    m3c = block[md + 6]
    t21 = block[c + A_OSC2_TO_OSC1]
    t2w = block[c + A_OSC2_TO_PWM]
    t2c = block[c + A_OSC2_TO_CUTOFF]
    te1 = block[c + A_FILTER_ENV_TO_OSC1]
    tew = block[c + A_FILTER_ENV_TO_PWM]
    t3p = block[c + A_OSC3_TO_PITCH]
    t3c = block[c + A_OSC3_TO_CUTOFF]
    from2 = m21 != 0.0 or t21 != 0.0 or m2w != 0.0 or t2w != 0.0 or m2c != 0.0 or t2c != 0.0
    from3 = m3p != 0.0 or t3p != 0.0 or m3c != 0.0 or t3c != 0.0
    fm1 = m21 != 0.0 or t21 != 0.0 or m3p != 0.0 or t3p != 0.0  # osc1's pitch, per 8x sample
    fm2 = m3p != 0.0 or t3p != 0.0  # osc2's
    cmod = m2c != 0.0 or t2c != 0.0 or m3c != 0.0 or t3c != 0.0  # the cutoff, per 4x sample
    pwmod = m2w != 0.0 or t2w != 0.0 or mew != 0.0 or tew != 0.0  # osc1's pulse width
    envp = me1 != 0.0 or te1 != 0.0  # the filter envelope to osc1's pitch: per stream sample
    modded = sync or from2 or from3 or mew != 0.0 or tew != 0.0
    glide_mods = modded or envp
    use2 = from2  # osc2's wave is a modulator: computed even at level 0
    dt_max = osc_max / sr8
    sy = s + S_SYNC
    ya = block[sy]  # osc1's output two 8x samples ago (sync delays it by two),
    yb = block[sy + 1]  # one ago,
    yc1 = block[sy + 2]  # and the reset corrections still to add to the next two
    yc2 = block[sy + 3]
    prime = sync and block[s + S_SYNC_ON] == 0.0  # sync just came on: nothing in the line
    if prime:
        yc1 = 0.0
        yc2 = 0.0
    use3 = l3 != 0.0 or t_l3 != 0.0 or from3  # osc3 off (and no modulator): skipped whole
    if not use3:
        det3 = t_det3  # nothing to glide from when it comes on
    dt3 = 0.0
    k = k_glide
    last = block[s + S_LAST]  # the voice's output at its last sample
    end = n  # the sample it stopped at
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
        bend += k * (t_bend - bend)
        vel += k * (t_vel - vel)
        logf += k_port * (t_logf - logf)
        if hp_glide:
            hpg += k * (t_hpg - hpg)
            g_hp = flt.prewarp(2.0**hpg, sr4)
        if hp_fade:
            hp_mix = min(max(hp_mix + hp_step, 0.0), 1.0)
        if glide_mods:
            m21 += k * (t21 - m21)
            m2w += k * (t2w - m2w)
            m2c += k * (t2c - m2c)
            me1 += k * (te1 - me1)
            mew += k * (tew - mew)
            m3p += k * (t3p - m3p)
            m3c += k * (t3c - m3c)
        r_gain = 1.0
        r_cut = 0.0
        if rhythm:
            rda += k * (t_rda - rda)
            rdc += k * (t_rdc - rdc)
            w = _rhythm_wave(r_wave, r_ph, r_edge)
            r_gain = max(1.0 + rda * w, 0.0)
            r_cut = rdc * w
            r_ph += r_inc
            if r_ph >= 1.0:
                r_ph -= 1.0

        amp = env.adsr(block, s + S_AMP, a_c, d_c, sus, r_c, a_ar, a_dr)
        if amp * vel * vol * VOICE_GAIN < SILENT and (
            gate == 0.0 or (sus == 0.0 and block[s + S_AMP + 1] == env.SUSTAIN)
        ):
            stopped = True  # released (or decayed with no sustain) to inaudible: it adds nothing
            end = j
            break
        fade_gain = 1.0
        if fade != 0.0:
            x = (fade - 1.0) / fade_n
            if x >= 1.0:
                stopped = True
                end = j
                break
            fade_gain = 0.5 + 0.5 * math.cos(math.pi * x)  # raised cosine: no click
            fade += 1.0
        fenv = env.adsr(block, s + S_FENV, fa_c, fd_c, fsus, fr_c, e_ar, e_dr)
        mod = lfo.lfo(block, s + S_LFO, lfo_inc, lfo_shape, lfo_rng)
        if lfo_in_step != 0.0:  # the delay: the depth fades in after the note-on
            lfo_in = min(lfo_in + lfo_in_step, 1.0)
            mod *= lfo_in
        d1 = osc.drift(block, s + S_DRIFT1, osc.white(block, s + S_RNG), drift_a, drift_scale)
        d2 = osc.drift(block, s + S_DRIFT2, osc.white(block, s + S_RNG), drift_a, drift_scale)
        hiss = osc.white(block, s + S_RNG)
        noise = osc.pink(block, s + S_PINK, hiss) if pink else hiss

        pitch = logf + (pea * fenv + lp * mod + bend) / 12.0
        p1 = pitch + oct1 + drift_c * d1
        if envp:
            p1 += me1 * fenv / 12.0  # Poly-Mod: the filter envelope to osc1's pitch
        dt1 = min(2.0**p1, osc_max) / sr8
        dt2 = min(2.0 ** (pitch + oct2 + det / 1200.0 + drift_c * d2), osc_max) / sr8
        if use3:
            l3 += k * (t_l3 - l3)
            det3 += k * (t_det3 - det3)
            w3 = osc.white(block, s + S_RNG3)
            d3 = osc.drift(block, s + S_DRIFT3, w3, drift_a, drift_scale)
            base3 = pitch if track3 else LOG2_OSC3_FREE
            dt3 = min(2.0 ** (base3 + oct3 + det3 / 1200.0 + drift_c * d3), osc_max) / sr8
        dts = 0.5 * dt1
        width = min(max(pw + lw * mod, 0.02), 0.98)
        step = (width - width0) / OVERSAMPLE  # ramp the width across the sub-samples
        fc = cut + r_cut + fea * fenv + lc * mod + kt * (pitch - LOG2_C4) + tol_cut
        g = 0.0
        if not cmod:  # with cutoff modulation the loop works it out per 4x sample
            g = flt.prewarp(2.0 ** min(max(fc, 3.3), cut_max), sr4)
        gain_in = DRIVE_BASE * math.exp(drive_in * drive)
        gain_out = VOICE_GAIN / (DRIVE_BASE * math.exp(0.5 * drive_in * drive))

        y0 = 0.0
        y1 = 0.0
        y2 = 0.0
        pwm1 = mew * fenv  # Poly-Mod: the filter envelope to osc1's pulse width
        for h in range(4):  # 4x: the filter and the VCA
            x0 = 0.0
            gh = g
            if modded:  # sync and the audio-rate routes, at 8x
                cm = 0.0
                for r in range(2):
                    width0 += step
                    v2 = 0.0
                    if l2 != 0.0 or use2:
                        if wave2 < osc.MIX:
                            v2 = osc.wave(wave2, ph2, 2.0 * dt2, width0)
                        else:
                            v2 = osc.mixed(wave2 - osc.MIX, ph2, 2.0 * dt2, width0)
                    v3 = 0.0
                    if use3:
                        if wave3 < osc.MIX:
                            v3 = osc.wave(wave3, ph3, 2.0 * dt3, width0)
                        else:
                            v3 = osc.mixed(wave3 - osc.MIX, ph3, 2.0 * dt3, width0)
                    # Exponential FM, as an analog expo converter: osc3 moves both
                    # oscillators' pitch, osc2 moves osc1's.
                    e3 = m3p * v3 / 12.0
                    da = dt2
                    if fm2:
                        da = min(dt2 * _exp2(e3), dt_max)
                    db = dt1
                    if fm1:
                        db = min(dt1 * _exp2(m21 * v2 / 12.0 + e3), dt_max)
                    w1 = width0
                    if pwmod:
                        w1 = min(max(width0 + pwm1 + m2w * v2, 0.02), 0.98)
                    if wave1 < osc.MIX:
                        v1 = osc.wave(wave1, ph1, 2.0 * db, w1)
                    else:
                        v1 = osc.mixed(wave1 - osc.MIX, ph1, 2.0 * db, w1)
                    reset = False
                    if sync:
                        # Osc1 plays two 8x samples late, so a reset can still correct
                        # the two samples before it as well as the two after
                        # (osc.sync_reset: PolyBLEP and PolyBLAMP, centred on it).
                        if prime:  # start the delay line at osc1's own value, no jump
                            ya = v1
                            yb = v1
                            prime = False
                        v1 += yc1
                        yc1 = yc2
                        yc2 = 0.0
                        if ph2 + da >= 1.0:  # osc2 starts a cycle before the next sample
                            tau = (1.0 - ph2) / da  # how far into this sample, (0, 1]
                            at = ph1 + tau * db  # osc1's phase at the reset
                            if at >= 1.0:  # osc1 began a cycle of its own first
                                at -= 1.0
                            cb, cv, c1, c2 = osc.sync_reset(wave1, at, tau, db, w1)
                            yb += cb
                            v1 += cv
                            yc1 += c1
                            yc2 += c2
                            ph1 = (1.0 - tau) * db  # restarted, then (1 - tau) of a step
                            reset = True
                        o1 = ya
                        ya = yb
                        yb = v1
                    else:
                        o1 = v1
                    x = l1 * o1 + ln * noise
                    if l2 != 0.0:
                        x += l2 * v2
                    if use3:
                        x += l3 * v3
                        ph3 += dt3
                        if ph3 >= 1.0:
                            ph3 -= 1.0
                    if ls != 0.0:
                        x += ls * osc.pulse(phs, db, 0.5)  # the sub follows osc1's FM
                    if cmod:
                        cm += m2c * v2 + m3c * v3
                    if not reset:
                        ph1 += db
                        if ph1 >= 1.0:
                            ph1 -= 1.0
                    ph2 += da
                    if ph2 >= 1.0:
                        ph2 -= 1.0
                    phs += 0.5 * db
                    if phs >= 1.0:
                        phs -= 1.0
                    x = flt.tanh_adaa(block, s + S_SHAPE, gain_in * x)  # the drive
                    if r == 0:
                        x0 = x
                if cmod:  # the cutoff follows osc2 and osc3 at 4x (their mean over 8x)
                    fm = min(max(fc + 0.5 * cm, 3.3), cut_max)
                    gh = flt.prewarp(2.0**fm, sr4)
            else:
                for r in range(2):  # 8x: the oscillators and the drive
                    width0 += step
                    # The corrections span four 8x samples (as wide as at 4x): smoother
                    # edges into the drive, with the same alias rejection.
                    if wave1 < osc.MIX:
                        x = l1 * osc.wave(wave1, ph1, 2.0 * dt1, width0) + ln * noise
                    else:
                        x = l1 * osc.mixed(wave1 - osc.MIX, ph1, 2.0 * dt1, width0) + ln * noise
                    if l2 != 0.0:
                        if wave2 < osc.MIX:
                            x += l2 * osc.wave(wave2, ph2, 2.0 * dt2, width0)
                        else:
                            x += l2 * osc.mixed(wave2 - osc.MIX, ph2, 2.0 * dt2, width0)
                    if use3:
                        if wave3 < osc.MIX:
                            x += l3 * osc.wave(wave3, ph3, 2.0 * dt3, width0)
                        else:
                            x += l3 * osc.mixed(wave3 - osc.MIX, ph3, 2.0 * dt3, width0)
                        ph3 += dt3
                        if ph3 >= 1.0:
                            ph3 -= 1.0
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
            if use_hp:
                if hp_mix == 1.0:
                    x = flt.highpass(block, s + S_HPF, x, g_hp)
                else:  # crossfading on or off
                    x += hp_mix * (flt.highpass(block, s + S_HPF, x, g_hp) - x)
            x += NOISE_FLOOR * hiss
            if ftype == LADDER:
                y = LADDER_OUT * flt.ladder(
                    block, s + S_FILT, x / LADDER_OUT, gh, flt.LADDER_K_MAX * res
                )
            elif ftype == LP24:
                y = flt.ota_lowpass(block, s + S_FILT, x, gh, flt.LADDER_K_MAX * res)
            elif ftype == IR3109:
                y = flt.ir3109(block, s + S_FILT, x, gh, flt.IR3109_K_MAX * res)
            else:
                y = flt.svf(block, s + S_FILT, x, gh, flt.svf_damping(res), ftype)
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
        last = y * vel * vol * fade_gain * r_gain
        block[SCRATCH_OFF + j] += last

    block[s_frq] = 2.0**logf
    block[s + S_FADE] = fade
    block[s + S_PH1] = ph1
    block[s + S_PH2] = ph2
    block[s + S_PHSUB] = phs
    block[s + S_PH3] = ph3
    block[s + S_L3] = _settle(l3, t_l3)
    block[s + S_DET3] = _settle(det3, t_det3)
    block[md] = _settle(m21, t21)
    block[md + 1] = _settle(m2w, t2w)
    block[md + 2] = _settle(m2c, t2c)
    block[md + 3] = _settle(me1, te1)
    block[md + 4] = _settle(mew, tew)
    block[md + 5] = _settle(m3p, t3p)
    block[md + 6] = _settle(m3c, t3c)
    block[sy] = ya
    block[sy + 1] = yb
    block[sy + 2] = yc1
    block[sy + 3] = yc2
    if not sync:  # no reset corrections outlive sync
        block[sy + 2] = 0.0
        block[sy + 3] = 0.0
    block[s + S_SYNC_ON] = 1.0 if sync else 0.0
    block[s + S_VEL] = _settle(vel, t_vel)
    block[s + S_BEND] = _settle(bend, t_bend)
    block[s + S_HPG] = _settle(hpg, t_hpg)
    block[s + S_HPMIX] = hp_mix
    block[s + S_LAST] = last
    block[s + S_RHYTHM] = _settle(rda, t_rda)
    block[s + S_RHYTHM + 1] = _settle(rdc, t_rdc)
    block[s + S_WIDTH] = width0
    block[s + S_LFO_IN] = lfo_in if lfo_in_step != 0.0 else 1.0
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
    flt.flush(block, s + S_DRIFT3, 1)
    flt.flush(block, s + S_PINK, 7)
    flt.flush(block, s + S_FILT, FILTER_SLOTS)
    flt.flush(block, s + S_HPF, 1)
    flt.flush(block, s + S_DEC, S_SHAPE - S_DEC)  # the three half-bands
    flt.flush(block, s + S_DC, 2)
    flt.flush(block, s + S_AMP, 1)
    flt.flush(block, s + S_FENV, 1)
    if stopped or (gate == 0.0 and block[s + S_AMP + 1] == env.IDLE):
        if abs(last) > SILENT:  # still sounding: ramp it out rather than cut it
            tail = math.ceil(TAIL_S * sr)
            block[s + S_TAIL] = tail
            block[s + S_LAST] = last / tail
            block[v + V_GATE] = 0.0  # no longer held: a legato note starts afresh
            _tail_out(block, v, end, n)
        else:
            block[v + V_ACTIVE] = 0.0


@njit(**_JIT)
def _is_drum(kind):
    return KIND_KICK <= kind <= KIND_CYMBAL


@njit(**_JIT)
def _one_shot(kind):
    """Kinds that play through once, from their gate at 0: drums and sfx."""
    return _is_drum(kind) or kind == KIND_SFX


@njit(**_JIT)
def _has_header(kind):
    """Kinds whose state starts with ``dsp.drums``' header (fade, level, gain, volume)."""
    return _is_drum(kind) or kind == KIND_SFX


@njit(**_JIT)
def _seed_address(v):
    """Voice ``v``'s address as the seeds know it: ``VOICE_OFF + row * SEED_STRIDE``."""
    return VOICE_OFF + ((v - VOICE_OFF) // VOICE_W) * SEED_STRIDE


@njit(**_JIT)
def _memory(v):
    """Block offset of voice ``v``'s row of voice memory."""
    return VOICE_MEM_OFF + ((v - VOICE_OFF) // VOICE_W) * VOICE_MEM_LEN


@njit(**_JIT)
def _start_drum(block, v, p):
    c = p + P_CTRL
    seed = block[H_FRAMES] * 977.0 + v + block[H_NOTES_ON] * 7919.0
    drums.start(
        block,
        v + V_STATE,
        int(block[v + V_KIND]) - KIND_KICK,
        block[H_SR],
        seed,
        block[H_FRAMES],
        block[v + V_FREQ],
        block[v + V_VELOCITY],
        block[c + D_DECAY],
        block[c + D_TONE],
        block[c + D_SNAPPY],
        block[c + D_CLICK],
        block[c + D_DRIVE],
        block[c + D_DROP],
        block[c + D_DROP_TIME],
        block[p + P_VOLUME],
    )


@njit(**_JIT)
def _start_agents(block, v):
    """A bank or crowd voice from silence: its state at 0, a bank's rows at spread phases."""
    s = v + V_STATE
    for i in range(AG_PRIV + 16):
        block[s + i] = 0.0
    if int(block[v + V_KIND]) == KIND_CROWD:
        osc.seed(block, s + AG_PRIV, block[H_FRAMES] * 977.0 + _seed_address(v))
    else:
        m = _memory(v)
        for r in range(BANK_MAX):  # phase, amplitudes, pitch: no row starts in phase
            block[m + r * BANK_STATE] = (r * 0.6180339887498949) % 1.0
            for i in range(1, BANK_STATE):
                block[m + r * BANK_STATE + i] = 0.0


@njit(**_JIT)
def _start_sample(block, v, p):
    """A sample voice at the start of its file, at its Sample's settings (no glide in)."""
    s = v + V_STATE
    c = p + P_CTRL
    block[s + SV_POS] = 0.0
    block[s + SV_GAIN] = min(max(block[p + P_VOLUME], 0.0), 1.0)
    block[s + SV_PAN] = min(max(block[c + SM_PAN], -1.0), 1.0)
    block[s + SV_SPEED] = min(max(block[c + SM_SPEED], SAMPLE_SPEED_MIN), SAMPLE_SPEED_MAX)
    block[s + SV_RELEASE] = 0.0
    for i in range(4):  # offset, frames, channels, rate: SM_OFFSET.. to SV_OFFSET..
        block[s + SV_OFFSET + i] = block[c + SM_OFFSET + i]


@njit(**_JIT)
def _sample_tap(pool, offset, frames, channels, channel, i, loop):
    """Frame ``i``'s sample on ``channel``: wrapped when looping, else 0 outside the file."""
    if loop:
        i %= frames
    elif i < 0 or i >= frames:
        return 0.0
    return pool[offset + i * channels + channel]


@njit(**_JIT)
def _sample_at(pool, offset, frames, channels, channel, i, f, loop):
    """The file at frame ``i + f`` on ``channel``: cubic Hermite through frames ``i - 1`` to
    ``i + 2``, and frame ``i`` itself when ``f`` is 0."""
    y1 = _sample_tap(pool, offset, frames, channels, channel, i, loop)
    if f == 0.0:
        return y1
    y0 = _sample_tap(pool, offset, frames, channels, channel, i - 1, loop)
    y2 = _sample_tap(pool, offset, frames, channels, channel, i + 1, loop)
    y3 = _sample_tap(pool, offset, frames, channels, channel, i + 2, loop)
    c1 = 0.5 * (y2 - y0)
    c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3
    c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2)
    return ((c3 * f + c2) * f + c1) * f + y1


@njit(**_JIT)
def _render_sample(block, v, n, sr):
    """Adds ``n`` samples of a sample voice to scratch (and its right channel to its pair's bus).

    Stops the voice at the end of its file (unless looping), at the end of its release,
    or at once when its run is not inside the pool: it never reads outside the pool.
    """
    s = v + V_STATE
    p = PARAM_OFF + int(block[v + V_INSTR]) * PARAM_W
    c = p + P_CTRL
    address = int(block[H_POOL])
    size = int(block[H_POOL_LEN])
    offset = int(block[s + SV_OFFSET])
    frames = int(block[s + SV_FRAMES])
    channels = int(block[s + SV_CHANNELS])
    rate = block[s + SV_RATE]
    if (
        address == 0
        or size < 1
        or frames < 1
        or channels < 1
        or channels > 2
        or offset < 0
        or offset > size
        or frames > (size - offset) // channels  # no sum that could overflow
        or not rate > 0.0
    ):
        block[v + V_ACTIVE] = 0.0
        return
    pool = carray(float32_at(address), (size,))
    k = math.exp(-n / (GLIDE_S * sr))
    target = min(max(block[p + P_VOLUME], 0.0), 1.0)
    gain0 = block[s + SV_GAIN]
    gain1 = _settle(target + (gain0 - target) * k, target)
    target = min(max(block[c + SM_SPEED], SAMPLE_SPEED_MIN), SAMPLE_SPEED_MAX)
    speed0 = block[s + SV_SPEED]
    speed1 = _settle(target + (speed0 - target) * k, target)
    target = min(max(block[c + SM_PAN], -1.0), 1.0)
    pan0 = block[s + SV_PAN]
    pan1 = _settle(target + (pan0 - target) * k, target)
    l0, r0 = _pan(pan0)
    l1, r1 = _pan(pan1)
    velocity = block[v + V_VELOCITY]  # 1 from ``Sample.play``
    loop = block[c + SM_LOOP] != 0.0
    stereo = channels == 2
    if stereo:
        for j in range(n):
            block[SCRATCH_R_OFF + j] = 0.0
    release = block[s + SV_RELEASE]
    if release == 0.0 and block[v + V_GATE] == 0.0:
        release = 1.0
    release_n = max(SAMPLE_RELEASE_S * sr, 1.0)
    scale = rate / sr
    pos = block[s + SV_POS]
    if not (0.0 <= pos < 9e15):  # NaN, infinite or negative: corrupt, and it would never end
        block[v + V_ACTIVE] = 0.0
        return
    for j in range(n):
        if pos >= frames:
            if not loop:
                block[v + V_ACTIVE] = 0.0
                break
            pos %= frames
        if release > release_n:
            block[v + V_ACTIVE] = 0.0
            break
        t = (j + 1.0) / n
        gain = (gain0 + (gain1 - gain0) * t) * velocity
        if release > 0.0:
            gain *= 0.5 + 0.5 * math.cos(math.pi * (release - 1.0) / release_n)
            release += 1.0
        i = int(pos)
        f = pos - i
        left = _sample_at(pool, offset, frames, channels, 0, i, f, loop)
        if stereo:
            right = _sample_at(pool, offset, frames, channels, 1, i, f, loop)
            g = gain * HALF_POWER
            block[SCRATCH_OFF + j] += left * g * (l0 + (l1 - l0) * t)
            block[SCRATCH_R_OFF + j] += right * g * (r0 + (r1 - r0) * t)
        else:
            block[SCRATCH_OFF + j] += left * gain
        pos += (speed0 + (speed1 - speed0) * t) * scale
    block[s + SV_POS] = pos
    block[s + SV_GAIN] = gain1
    block[s + SV_SPEED] = speed1
    block[s + SV_PAN] = pan1
    block[s + SV_RELEASE] = release
    if stereo:
        pair = int(block[c + SM_PAIR])
        q = PARAM_OFF + pair * PARAM_W
        if 0 <= pair < MAX_INSTR and block[q + P_GEN] == block[c + SM_PAIR_GEN]:
            _bus_add(block, pair, SCRATCH_R_OFF, n)


@njit(**_JIT)
def _start(block, v, p):
    """Initialises voice ``v``'s state for its kind (a voice starting from silence)."""
    kind = int(block[v + V_KIND])
    if kind == KIND_ANALOG:
        _start_analog(block, v, p)
    elif _is_drum(kind):
        _start_drum(block, v, p)
    elif kind == KIND_BANK or kind == KIND_CROWD:
        _start_agents(block, v)
    elif kind == KIND_SAMPLE:
        _start_sample(block, v, p)
    elif kind == KIND_SFX:
        sfxr.start(
            block,
            v + V_STATE,
            _memory(v),
            p + P_CTRL,
            block[H_SR],
            block[v + V_FREQ],
            block[v + V_VELOCITY],
            block[p + P_VOLUME],
        )


@njit(**_JIT)
def _fade(block, v):
    """Fades voice ``v`` out (the voice budget's way to stop it): over ``FADE_S`` while
    it is held, ``FADE_RELEASED_S`` once released."""
    seconds = FADE_S if block[v + V_GATE] > 0.0 else FADE_RELEASED_S
    samples = max(seconds * block[H_SR], 1.0)
    block[v + V_GATE] = 0.0
    kind = int(block[v + V_KIND])
    if kind == KIND_ANALOG:
        if block[v + V_STATE + S_FADE] == 0.0:
            block[v + V_STATE + S_FADE] = 1.0
            block[v + V_STATE + S_FADE_N] = samples
    elif _has_header(kind):
        drums.fade(block, v + V_STATE, samples)
    elif kind == KIND_BANK or kind == KIND_CROWD:
        block[v + V_STATE + AG_FADING] = 1.0  # released: it fades out over AG_FADE_S
    elif kind == KIND_SAMPLE:
        pass  # released: it fades out over SAMPLE_RELEASE_S
    else:
        block[v + V_ACTIVE] = 0.0  # a kind without a fade stops
    block[H_BUDGET_FADES] += 1.0


@njit(**_JIT)
def _fading(block, v):
    kind = int(block[v + V_KIND])
    if kind == KIND_ANALOG:
        return block[v + V_STATE + S_FADE] != 0.0
    if kind == KIND_BANK or kind == KIND_CROWD:
        return block[v + V_STATE + AG_FADING] != 0.0
    if kind == KIND_SAMPLE:
        return block[v + V_GATE] == 0.0  # released: gone within SAMPLE_RELEASE_S
    return _has_header(kind) and drums.fading(block, v + V_STATE)


@njit(**_JIT)
def _kind_cost(kind):
    """What a new voice of ``kind`` costs against the budget, in analog voices.

    A bank is admitted at 0, so it never waits for music notes (it goes last); from then
    on it costs what ``_cost`` says.
    """
    if _is_drum(kind):
        return drums.COST[kind - KIND_KICK]
    if kind == KIND_SFX:
        return sfxr.COST
    if kind == KIND_BANK:
        return 0.0
    if kind == KIND_CROWD:
        return CROWD_COST
    if kind == KIND_SAMPLE:
        return SAMPLE_COST
    return 1.0


@njit(**_JIT)
def _analog_weight(block, p):
    """What one analog voice of the instrument at param row ``p`` costs, in plain voices."""
    c = p + P_CTRL
    osc3 = (
        block[c + A_OSC3_LEVEL] != 0.0
        or block[c + A_OSC3_TO_PITCH] != 0.0
        or block[c + A_OSC3_TO_CUTOFF] != 0.0
    )
    fm = block[c + A_OSC2_TO_OSC1] != 0.0 or block[c + A_OSC3_TO_PITCH] != 0.0
    routes = (
        block[c + A_OSC2_TO_PWM] != 0.0
        or block[c + A_OSC2_TO_CUTOFF] != 0.0
        or block[c + A_FILTER_ENV_TO_PWM] != 0.0
        or block[c + A_OSC3_TO_CUTOFF] != 0.0
    )
    w = 1.0
    if osc3:
        w += W_OSC3
    if block[c + A_SYNC] > 0.5 or fm or routes:
        w += W_MODDED
    if fm:
        w += W_FM
    if routes:
        w += W_ROUTES
    ftype = int(block[c + A_FILTER_TYPE])
    if ftype == LP24:
        w += W_LP24
    elif ftype == IR3109:
        w += W_IR3109
    return w


@njit(**_JIT)
def _unison(block, p):
    """The copies a new note of the analog instrument at ``p`` plays: ``unison``, 1 to
    ``UNISON_MAX``, and at most ``UNISON_HEAVY_MAX`` with osc3, sync or cross-mod on."""
    c = p + P_CTRL
    n = min(max(int(block[c + A_UNISON]), 1), UNISON_MAX)
    heavy = (
        block[c + A_OSC3_LEVEL] != 0.0
        or block[c + A_OSC3_TO_PITCH] != 0.0
        or block[c + A_OSC3_TO_CUTOFF] != 0.0
        or block[c + A_SYNC] > 0.5
        or block[c + A_OSC2_TO_OSC1] != 0.0
    )
    return min(n, UNISON_HEAVY_MAX) if heavy else n


@njit(**_JIT)
def _card(k, i):
    """Voice row ``k``'s fixed random number ``i``, -1 to 1 (an integer hash: the same on
    every run and machine), as a polysynth's voice card has its own tolerances."""
    h = (k * 747796405 + i * 289133645 + 12345) & 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x45D9F3B) & 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x45D9F3B) & 0xFFFFFFFF
    h ^= h >> 16
    return h / 2147483647.5 - 1.0


@njit(**_JIT)
def _grouped(block, v):
    """True if voice ``v`` is one copy of a unison group (an analog voice of 2 or more)."""
    return int(block[v + V_KIND]) == KIND_ANALOG and block[v + V_STATE + S_UNI_N] > 1.0


@njit(**_JIT)
def _leads(block, v):
    """True if voice ``v`` stands for its note: a voice alone, or its group's copy 0."""
    return int(block[v + V_KIND]) != KIND_ANALOG or block[v + V_STATE + S_UNI_IDX] == 0.0


@njit(**_JIT)
def _same_note(block, v, u):
    """True if active voice ``u`` plays the same note as ``v`` (its unison group)."""
    return (
        block[u + V_ACTIVE] != 0.0
        and block[u + V_INSTR] == block[v + V_INSTR]
        and block[u + V_GEN] == block[v + V_GEN]
        and block[u + V_NOTE] == block[v + V_NOTE]
    )


@njit(**_JIT)
def _fade_note(block, v):
    """Fades voice ``v`` out, with every copy of its unison group; returns the cost freed."""
    if not _grouped(block, v):
        cost = _cost(block, v)
        _fade(block, v)
        return cost
    freed = 0.0
    note = v
    for k in range(MAX_VOICES):
        u = VOICE_OFF + k * VOICE_W
        if _same_note(block, note, u) and not _fading(block, u):
            freed += _cost(block, u)
            _fade(block, u)
    return freed


@njit(**_JIT)
def _release_note(block, v):
    """Releases voice ``v`` with every copy of its unison group."""
    if not _grouped(block, v):
        block[v + V_GATE] = 0.0
        return
    for k in range(MAX_VOICES):
        u = VOICE_OFF + k * VOICE_W
        if _same_note(block, v, u):
            block[u + V_GATE] = 0.0


@njit(**_JIT)
def _cost(block, v):
    """What voice ``v`` costs against the budget now, in analog voices.

    A bank costs the rows that sounded in its last chunk; before its first, every row its
    instrument holds, so the notes admitted beside a starting bank count it.
    """
    kind = int(block[v + V_KIND])
    if kind == KIND_BANK:
        if _fresh(block, v):
            p = PARAM_OFF + int(block[v + V_INSTR]) * PARAM_W + P_CTRL
            return min(max(block[p + BANK_ROWS], 0.0), BANK_MAX) * BANK_ROW_COST
        return block[v + V_STATE + AG_ROWS] * BANK_ROW_COST
    if kind == KIND_ANALOG:
        return _analog_weight(block, PARAM_OFF + int(block[v + V_INSTR]) * PARAM_W)
    return _kind_cost(kind)


@njit(**_JIT)
def _loudness(block, v):
    """How loud voice ``v`` is now at the output (full scale 1), on one scale for every kind."""
    kind = int(block[v + V_KIND])
    if kind == KIND_ANALOG:
        s = v + V_STATE
        return block[s + S_AMP] * block[s + S_VEL] * block[s + S_VOL] * VOICE_GAIN
    if _has_header(kind):
        return drums.loudness(block, v + V_STATE)
    return block[v + V_VELOCITY]


@njit(**_JIT)
def _victim(block, slot, need):
    """The voice to fade: of instrument ``slot`` (all when -1), a released one, else the
    oldest held one, else a bank or a crowd; -1 when there is none (fresh and fading voices
    are never taken).

    Among released voices, one whose cost frees at least ``need`` (in analog voices)
    comes first, so a cheap drum tail is not cut to make room for a synth voice; then
    the quietest at the output.
    """
    best = -1
    best_rank = 0
    best_key = 0.0
    for k in range(MAX_VOICES):
        v = VOICE_OFF + k * VOICE_W
        if block[v + V_ACTIVE] == 0.0 or _fading(block, v) or _fresh(block, v):
            continue
        if slot >= 0 and int(block[v + V_INSTR]) != slot:
            continue
        kind = int(block[v + V_KIND])
        if kind == KIND_BANK or kind == KIND_CROWD:
            rank = -1  # the last resort: a Voices sized them within the budget
            key = -block[v + V_AGE]
        elif block[v + V_GATE] == 0.0:
            rank = 2 if _cost(block, v) >= need else 1
            key = _loudness(block, v)
        else:
            rank = 0
            key = -block[v + V_AGE]
        if best < 0 or rank > best_rank or (rank == best_rank and key < best_key):
            best = v
            best_rank = rank
            best_key = key
    return best


@njit(**_JIT)
def _sounding_cost(block):
    """The budget cost of every active voice that is not fading out, fresh ones included."""
    total = 0.0
    for k in range(MAX_VOICES):
        v = VOICE_OFF + k * VOICE_W
        if block[v + V_ACTIVE] != 0.0 and not _fading(block, v):
            total += _cost(block, v)
    return total


@njit(**_JIT)
def _budget(block):
    """Keeps the sounding voices within ``SOUNDING_MAX`` analog voices' cost.

    Less than one voice of overflow is let be: drum hits cost fractions of a voice, and
    a kick on top of 24 held notes should not cost a held note. One pass over the
    table, then one ``_victim`` scan per voice faded. The per-instrument cap is kept
    when a voice starts (``_note_on``): it is the only way an instrument gains voices.
    """
    total = _sounding_cost(block)
    while total >= SOUNDING_MAX + 1.0:
        v = _victim(block, -1, total - SOUNDING_MAX - 1.0)
        if v < 0:
            break  # only fresh voices are over: they become victims next buffer
        total -= _fade_note(block, v)  # a unison group fades whole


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
            and _leads(block, v)  # a unison group is one note
        ):
            count += 1
            age = block[v + V_AGE]
            if found < 0 or (age < best if newest else age > best):
                found = v
                best = age
    return count, found


@njit(**_JIT)
def _free_voice(block, rotate):
    """Returns a voice row for a new note, or -1 when every candidate has not sounded yet.

    An idle row if there is one; otherwise the table is full and the oldest voice
    is reused, a released one before a held one. With ``rotate`` (tolerance on) the idle
    rows are handed out in turn, the search starting after the last row taken
    (``H_NEXT_ROW``), so repeated notes get different voice cards; without it, the first
    idle row, as before.
    """
    if rotate:
        start = int(block[H_NEXT_ROW]) % MAX_VOICES
        for j in range(MAX_VOICES):
            k = (start + j) % MAX_VOICES
            v = VOICE_OFF + k * VOICE_W
            if block[v + V_ACTIVE] == 0.0:
                block[H_NEXT_ROW] = (k + 1) % MAX_VOICES
                return v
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
def _choke(block, slot, p, gen, poly):
    """Makes way for a one-shot (a drum hit, a sound effect) on instrument ``slot``: never waits.

    Fades out, over ``CHOKE_S``, the hits of other instruments in its choke group and
    its own oldest hits beyond ``poly``, even one that started on this very sample: it
    is heard as the start of the new hit, which then lands on time.
    """
    group = block[p + P_CTRL + D_CHOKE] if _is_drum(int(block[p + P_KIND])) else 0.0
    samples = CHOKE_S * block[H_SR]
    if group > 0.0:
        for k in range(MAX_VOICES):
            v = VOICE_OFF + k * VOICE_W
            if block[v + V_ACTIVE] == 0.0 or not _is_drum(int(block[v + V_KIND])):
                continue
            instr = int(block[v + V_INSTR])
            q = PARAM_OFF + instr * PARAM_W
            if (
                instr != slot
                and block[q + P_CTRL + D_CHOKE] == group
                and block[v + V_GEN] == block[q + P_GEN]
                and not _fading(block, v)
            ):
                drums.fade(block, v + V_STATE, samples)
    while True:
        own = 0
        oldest = -1
        for k in range(MAX_VOICES):
            v = VOICE_OFF + k * VOICE_W
            if (
                block[v + V_ACTIVE] != 0.0
                and int(block[v + V_INSTR]) == slot
                and block[v + V_GEN] == gen
                and not _fading(block, v)
            ):
                own += 1
                if oldest < 0 or block[v + V_AGE] > block[oldest + V_AGE]:
                    oldest = v
        if own < poly:
            return
        drums.fade(block, oldest + V_STATE, samples)


@njit(**_JIT)
def _note_on(block, slot, p, freq, velocity, started, note):
    """Plays a note on instrument ``slot``. Returns False to wait for the next buffer.

    ``note`` names the note (its event's queue index plus 1), for a release of it alone.

    Polyphony ``n`` holds at most ``n`` notes: a note beyond that releases the
    instrument's oldest held note (voice stealing), which then rings out its release.
    For an analog instrument ``n`` is lowered to fit ``SOUNDING_PER_INSTRUMENT`` (at
    most ``floor(SOUNDING_PER_INSTRUMENT / cost)`` notes, a note's cost counting its
    unison copies), so held notes never have to be faded to make room; a unison group's
    release tail does not count against that cap (the global budget still trims it).
    Polyphony 1 is mono legato: a note while one is held retunes that voice, which
    glides to the new pitch and keeps its envelope and velocity; with nothing held, the
    note starts fresh.

    Check, then act: every reason to wait is found before anything changes, so a note
    that waits has released, faded or choked nothing. A note waits while a note it
    would release has not sounded, while its instrument's ``SOUNDING_PER_INSTRUMENT``
    voices are all fresh, or while the voices sounding (fresh ones included) would pass
    ``SOUNDING_MAX + ADMIT_SLACK``. A drum hit never waits: it costs a fraction of a
    voice, and it must land on its sample (see ``_choke``).
    """
    gen = block[p + P_GEN]
    poly = max(1, int(block[p + P_POLYPHONY]))
    age = -started * AGE_STEP
    kind = int(block[p + P_KIND])
    drum = _one_shot(kind)  # drums and sfx: one-shots that never wait
    copies = 1  # unison: the analog voices this note starts, one group, budgeted whole
    cost = _kind_cost(kind)  # what the note costs
    if kind == KIND_ANALOG:
        copies = _unison(block, p)
        cost = copies * _analog_weight(block, p)
        poly = min(poly, max(1, int(SOUNDING_PER_INSTRUMENT / cost + 1e-9)))
    # 1. Check: one pass, changing nothing.
    total = 0.0  # cost of the voices sounding and not fading, fresh ones included
    own = 0.0  # cost of this instrument's voices sounding and not fading (a voice each,
    # for kinds other than analog)
    own_ready = 0.0  # ... of those that have sounded
    held = 0  # this instrument's held notes (a unison group is one)
    held_ready = 0  # ... of which have sounded
    newest = -1  # its newest held note
    rows = 0  # rows a new voice can take: idle, or reusable (not fresh)
    for k in range(MAX_VOICES):
        v = VOICE_OFF + k * VOICE_W
        if block[v + V_ACTIVE] == 0.0 or not _fresh(block, v):
            rows += 1
        if block[v + V_ACTIVE] == 0.0 or _fading(block, v):
            continue
        c = _cost(block, v)
        total += c
        if int(block[v + V_INSTR]) != slot:
            continue
        mine = c if kind == KIND_ANALOG else 1.0  # other kinds: a voice each, as before
        if block[v + V_GATE] == 0.0 and _grouped(block, v):
            mine = 0.0  # a unison tail rings on: the global budget trims it
        own += mine
        ready = not _fresh(block, v)
        if ready:
            own_ready += mine
        if block[v + V_GATE] > 0.0 and block[v + V_GEN] == gen:
            if _leads(block, v):
                held += 1
                if ready:
                    held_ready += 1
            if newest < 0 or block[v + V_AGE] < block[newest + V_AGE]:
                newest = v
    steal = 0
    need = 0.0  # cost to fade from this instrument to fit SOUNDING_PER_INSTRUMENT
    if not drum:
        if poly == 1 and newest >= 0 and kind == KIND_ANALOG:  # legato: retune the held note
            if _fresh(block, newest):
                return False
            old = block[newest + V_NOTE]
            for k in range(MAX_VOICES):  # every copy of its unison group
                u = VOICE_OFF + k * VOICE_W
                if (
                    block[u + V_ACTIVE] != 0.0
                    and block[u + V_GATE] > 0.0
                    and int(block[u + V_INSTR]) == slot
                    and block[u + V_GEN] == gen
                    and block[u + V_NOTE] == old
                ):
                    block[u + V_FREQ] = freq
                    block[u + V_AGE] = age
                    block[u + V_NOTE] = note
            block[H_NOTES_ON] += 1.0
            return True
        keep = poly - 1  # held notes that may stay beside this one
        steal = max(held - keep, 0)
        if held_ready < steal:
            return False  # a note to release has not sounded yet
        need = own + (cost if kind == KIND_ANALOG else 1.0) - SOUNDING_PER_INSTRUMENT
        if need > 1e-9 and own_ready < need - 1e-9:
            return False  # not enough of its voices have sounded to make room
        if copies > 1:  # the notes it steals become unison tails, which do not count
            need -= steal * cost
        freed = max(need, 0.0)  # in cost: analog voices are counted by cost already
        if kind != KIND_ANALOG:
            freed *= _kind_cost(kind)
        # A note waits while a burst has the voices past the admission limit. One that only
        # a whole unison group passes is let in while the budget holds (_budget then makes
        # room), so a large group is never starved.
        if (
            total - freed + cost > SOUNDING_MAX + ADMIT_SLACK
            and total - freed >= SOUNDING_MAX + 1.0
        ):
            block[H_ADMIT_WAITS] += 1.0
            return False
    if rows < copies:
        return False  # the whole table is fresh notes
    # 2. Act.
    if drum:
        _choke(block, slot, p, gen, poly)
    else:
        for _ in range(steal):
            count, oldest = _held(block, slot, gen, False)
            _release_note(block, oldest)
            block[H_STEALS] += 1.0
        if steal > 0 and kind == KIND_ANALOG:  # what is left to make room for, exactly
            own = 0.0
            for k in range(MAX_VOICES):
                u = VOICE_OFF + k * VOICE_W
                if (
                    block[u + V_ACTIVE] != 0.0
                    and int(block[u + V_INSTR]) == slot
                    and not _fading(block, u)
                    and not (block[u + V_GATE] == 0.0 and _grouped(block, u))
                ):
                    own += _cost(block, u)
            need = own + cost - SOUNDING_PER_INSTRUMENT
        freed = 0.0
        while freed < need - 1e-9:
            victim = _victim(block, slot, 0.0)
            if victim < 0:
                break
            f = _fade_note(block, victim)  # (a unison tail is never needed here)
            freed += f if kind == KIND_ANALOG else 1.0
    c = p + P_CTRL
    rotate = kind == KIND_ANALOG and block[c + A_TOLERANCE] > 0.0
    for i in range(copies):
        v = _free_voice(block, rotate)
        block[v + V_KIND] = block[p + P_KIND]
        block[v + V_ACTIVE] = 1.0
        block[v + V_INSTR] = slot
        block[v + V_GEN] = gen
        block[v + V_FREQ] = freq
        block[v + V_VELOCITY] = velocity
        block[v + V_GATE] = 0.0 if drum else 1.0  # a one-shot: nothing to release
        block[v + V_AGE] = age
        _start(block, v, p)
        block[v + V_NOTE] = note
        if kind == KIND_ANALOG:
            _start_copy(block, v, c, i, copies)
    block[H_NOTES_ON] += 1.0
    return True


@njit(**_JIT)
def _start_copy(block, v, c, i, copies):
    """Sets analog voice ``v`` up as copy ``i`` of ``copies`` (its detune and pan share)
    and draws its tolerances; a voice alone at tolerance 0 keeps every offset at 0."""
    s = v + V_STATE
    tol = min(max(block[c + A_TOLERANCE], 0.0), 1.0)
    if tol > 0.0:
        k = (v - VOICE_OFF) // VOICE_W
        block[s + S_TOL] = tol * _card(k, 0) * TOL_CENTS / 1200.0
        block[s + S_TOL + 1] = tol * _card(k, 1) * TOL_CUTOFF_OCT
        block[s + S_TOL + 2] = tol * _card(k, 2) * TOL_ENV_OCT
    if copies > 1:
        pos = 2.0 * i / (copies - 1.0) - 1.0
        block[s + S_UNI_N] = copies
        block[s + S_UNI_IDX] = i
        block[s + S_UNI_POS] = pos
        block[s + S_PAN] = min(max(pos * block[c + A_UNISON_SPREAD], -1.0), 1.0)
    offset = _offset_log2(block, v, c)
    if offset != 0.0:  # a glide starts from the copy's own pitch
        block[s + S_FREQ] = block[v + V_FREQ] * 2.0**offset


@njit(**_JIT)
def _note_off(block, slot, gen, freq, note):
    """Releases instrument ``slot``'s held notes at ``freq``, within a quarter semitone (all if 0).

    A ``note`` other than 0 releases that note only (``V_NOTE``): a later note at the
    same pitch, which took over the instrument, keeps playing.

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
                and (note == 0.0 or block[v + V_NOTE] == note)
            ):
                if not apply and _fresh(block, v):
                    return False
                if apply:
                    block[v + V_GATE] = 0.0
    return True


@njit(**_JIT)
def _apply(block, e, started, seq):
    """Applies the event record at offset ``e``, index ``seq`` in the queue: 0 means wait,
    1 applied, 2 a note started.

    The events of a dropped instrument (its slot's generation moved on, or it is
    inactive) are applied as nothing. A queue row already seen has its type negated.
    """
    instrument = block[e]
    kind = int(abs(block[e + 1]))
    slot = int(instrument % MAX_INSTR)
    gen = (instrument - slot) / MAX_INSTR
    p = PARAM_OFF + slot * PARAM_W
    if block[p + P_GEN] != gen or block[p + P_ACTIVE] == 0.0:
        return 1
    if kind == EV_NOTE_ON:
        note = seq + 1.0
        return 2 if _note_on(block, slot, p, block[e + 2], block[e + 3], started, note) else 0
    if kind == EV_NOTE_OFF:
        return 1 if _note_off(block, slot, gen, block[e + 2], block[e + 3]) else 0
    if kind == EV_CONTROL:
        index = int(block[e + 2])
        # The named controls: volume, pan, and the kind's own; never the gen or active words.
        if index == P_VOLUME or index == P_PAN or P_CTRL <= index < PARAM_W:
            block[p + index] = block[e + 3]
        return 1
    if kind == EV_RULE:  # both numbers of the rule, together: it never tears
        block[p + P_CTRL + A_RHYTHM_RATE] = block[e + 2]
        block[p + P_CTRL + A_RHYTHM_PHASE] = block[e + 3]
        return 1
    return 1


@njit(**_JIT)
def _due(block, clock, waiting):
    """The schedule row due first at ``clock``, by ``(at, seq)``, of an instrument not
    waiting; -1 when there is none."""
    best = -1
    for i in range(int(block[H_SCHED_N])):
        e = SCHED_OFF + i * SCHED_W
        at = block[e + 4]
        if at > clock or (waiting >> int(block[e] % MAX_INSTR)) & 1:
            continue
        if (
            best < 0
            or at < block[best + 4]
            or (at == block[best + 4] and block[e + 5] < block[best + 5])
        ):
            best = e
    return best


@njit(**_JIT)
def _drain_events(block, clock, waiting, scan, budget, sched_budget):
    """Applies the events due at sample ``clock``, in order; returns where the chunk may end.

    Every event has a key ``(at, seq)``: its sample, and its index in the queue. A queue
    event is due when its ``at`` is not after ``clock``; the first time the kernel sees it
    due, its ``at`` becomes ``clock`` (and its type is negated, "seen"). Due events from
    the schedule and the queue apply merged in key order, so an instrument's events keep
    the order they were due in, whichever store holds them.

    A future queue event moves to the schedule for free (until the schedule is full;
    then the queue stops there for this chunk). The queue is scanned past events that
    cannot apply yet, which stay where they are, so one instrument's backlog never hides
    another's timed events. Applied and moved rows are marked done (type 0); the read
    index advances over the done rows at the head of the queue.

    An event waits for the next buffer, and its instrument's bit is set in ``waiting``
    (every later due event of that instrument then waits too, keeping its order), when:

    - it would release, steal or retune a note that has not sounded yet (``_apply``
      returns 0);
    - or its store's budget for this buffer is spent: ``budget`` queue events and
      ``sched_budget`` scheduled ones (``EVENT_BUDGET``, ``SCHED_BUDGET``). Moving an
      event to the schedule costs nothing. A spent queue budget holds back queue events,
      and the later events of their instruments (they keep their order); every other
      instrument's timed events fire, and split the buffer, on time.

    Args:
        block: The shared float64 block.
        clock: The sample the next chunk starts on.
        waiting: One bit per instrument slot that waits for the next buffer.
        scan: Where the previous drain in this buffer stopped scanning the queue (-1 at the
            buffer's start); every row before it is done or waits.
        budget: Queue events that may still apply in this buffer.
        sched_budget: Scheduled events that may still apply in this buffer.

    Returns:
        (the next future scheduled sample or infinity, waiting, scan, budget, sched_budget)
    """
    started = 0
    w = block[H_EV_WRITE]
    fence()
    r = block[H_EV_READ]
    i = max(scan, r)
    best = _due(block, clock, waiting)
    queue_open = True
    while True:
        q = -1  # the next queue row that may apply now
        while queue_open and i < w:
            e = EVENT_OFF + int(i % EVENT_CAP) * EVENT_W
            kind = block[e + 1]
            if kind == 0.0:
                i += 1.0
                continue
            if kind > 0.0 and block[e + 4] > clock:  # a future event: to the schedule
                n = int(block[H_SCHED_N])
                if n == SCHED_CAP:
                    queue_open = False  # it waits in the queue, and so does the rest
                    break
                row = SCHED_OFF + n * SCHED_W
                for k in range(EVENT_W):
                    block[row + k] = block[e + k]
                block[row + 5] = i
                block[H_SCHED_N] = n + 1
                block[e + 1] = 0.0
                i += 1.0
                continue
            if kind > 0.0:  # seen due for the first time: its key is now
                block[e + 4] = clock
                block[e + 1] = -kind
            if (waiting >> int(block[e] % MAX_INSTR)) & 1:
                i += 1.0  # it stays queued, behind its instrument's waiting event
                continue
            q = e
            break
        if q < 0 and best < 0:
            break
        if q >= 0 and (
            best < 0
            or block[q + 4] < block[best + 4]
            or (block[q + 4] == block[best + 4] and i < block[best + 5])
        ):
            slot = int(block[q] % MAX_INSTR)
            result = 0
            if budget > 0:
                budget -= 1
                result = _apply(block, q, started, i)
            if result == 0:
                waiting |= 1 << slot
                if best >= 0 and int(block[best] % MAX_INSTR) == slot:
                    best = _due(block, clock, waiting)
            else:
                started += result - 1
                block[q + 1] = 0.0
            i += 1.0
        else:
            slot = int(block[best] % MAX_INSTR)
            result = 0
            if sched_budget > 0:
                sched_budget -= 1
                result = _apply(block, best, started, block[best + 5])
            if result == 0:
                waiting |= 1 << slot
            else:
                started += result - 1
                n = int(block[H_SCHED_N])
                last = SCHED_OFF + (n - 1) * SCHED_W  # remove: the last row takes its place
                for k in range(SCHED_W):
                    block[best + k] = block[last + k]
                block[H_SCHED_N] = n - 1
            best = _due(block, clock, waiting)

    while r < i and block[EVENT_OFF + int(r % EVENT_CAP) * EVENT_W + 1] == 0.0:
        r += 1.0
    fence()  # done reading (and marking) the rows before handing them back
    block[H_EV_READ] = r

    next_at = math.inf  # where the chunk ends: a later event that can fire in this buffer
    for k in range(int(block[H_SCHED_N])):
        e = SCHED_OFF + k * SCHED_W
        if block[e + 4] > clock and not (waiting >> int(block[e] % MAX_INSTR)) & 1:
            next_at = min(next_at, block[e + 4])
    return next_at, waiting, i, budget, sched_budget


# --- buses, effects and the master limiter ---------------------------------


@njit(**_JIT)
def _voice_begin(block, n):
    """Clears scratch for the next voice, which adds its ``n`` samples there."""
    for j in range(n):
        block[SCRATCH_OFF + j] = 0.0


@njit(**_JIT)
def _voice_end(block, v, n):
    """Adds the voice in scratch to its instrument's mono bus (NaN and infinity become 0).

    A unison copy is panned by its share of ``unison_spread``: its mid goes to the bus, its
    side to the instrument's side bus.
    """
    if _grouped(block, v):
        _bus_add_spread(block, v, n)
    else:
        _bus_add(block, int(block[v + V_INSTR]), SCRATCH_OFF, n)


@njit(**_JIT)
def _bus_add_spread(block, v, n):
    """Adds unison copy ``v`` in scratch to its instrument's bus and side bus, equal-power
    panned to its place (gliding over ``GLIDE_S``; NaN and infinity become 0)."""
    slot = int(block[v + V_INSTR])
    s = v + V_STATE
    c = PARAM_OFF + slot * PARAM_W + P_CTRL
    target = min(max(block[s + S_UNI_POS] * block[c + A_UNISON_SPREAD], -1.0), 1.0)
    start = block[s + S_PAN]
    end = target + (start - target) * math.exp(-n / (GLIDE_S * block[H_SR]))
    if abs(end - target) <= 1e-9:
        end = target
    block[s + S_PAN] = end
    l0, r0 = _pan(start)
    l1, r1 = _pan(end)
    dl = (l1 - l0) / n
    dr = (r1 - r0) / n
    b = BUS_OFF + slot * BUS_W
    bus = BUSES_OFF + slot * MAX_FRAMES
    side = SIDES_OFF + slot * MAX_FRAMES
    if block[b + B_USED] == 0.0:
        block[b + B_USED] = 1.0
        for j in range(n):
            block[bus + j] = 0.0
    if block[b + B_SIDE] == 0.0:
        block[b + B_SIDE] = 1.0
        for j in range(n):
            block[side + j] = 0.0
    for j in range(n):
        y = block[SCRATCH_OFF + j]
        if y - y != 0.0:
            y = 0.0
        gl = l0 + dl * (j + 1.0)
        gr = r0 + dr * (j + 1.0)
        block[bus + j] += 0.5 * (gl + gr) * y
        block[side + j] += 0.5 * (gl - gr) * y


@njit(**_JIT)
def _bus_add(block, slot, source, n):
    """Adds ``n`` samples at ``source`` to instrument ``slot``'s mono bus (NaN, inf to 0)."""
    used = BUS_OFF + slot * BUS_W + B_USED
    bus = BUSES_OFF + slot * MAX_FRAMES
    if block[used] == 0.0:
        block[used] = 1.0
        for j in range(n):
            y = block[source + j]
            block[bus + j] = y if y - y == 0.0 else 0.0
    else:
        for j in range(n):
            y = block[source + j]
            block[bus + j] += y if y - y == 0.0 else 0.0


@njit(**_JIT)
def _bank(block):
    """Copies the bank table whole, when Python has published a new one.

    The read side of its seqlock (protocol in ``_shared``): the version, a fence, the
    published half into the copy not in use, a fence, the same version again, and only
    then is that copy the one in use. A different version means Python wrote meanwhile:
    it copies again, at most ``BANK_RETRIES`` times, and otherwise the voices play on from
    the copy they have, until the next chunk.
    """
    c = BANK_COPY_OFF
    if block[BANK_OFF] == block[c]:
        return
    for _ in range(BANK_RETRIES):
        version = block[BANK_OFF]
        fence()  # the half was written before the version that publishes it
        half = BANK_OFF + 1 + (int(version) & 1) * BANK_HALF
        spare = 1 - int(block[c + 1])
        copy = c + 2 + spare * BANK_HALF
        count = min(max(int(block[half]), 0), BANK_MAX)
        block[copy] = count
        for i in range(count * BANK_W):
            block[copy + 1 + i] = block[half + 1 + i]
        fence()  # the copy is done before the version is checked again
        if block[BANK_OFF] == version:
            block[c + 1] = spare
            block[c] = version
            return


@njit(**_JIT)
def _render_agents(block, v, n, sr, t0):
    """Renders a bank or crowd voice through the function table, feeding a bank's right
    channel to its pair instrument's bus while that slot is still the pair's (its
    generation), dropped or not: a dropped Voices' bank fades out on both channels, and a
    new owner of the slot gets none of it.
    """
    kind = int(block[v + V_KIND])
    address = int(block[FN_OFF + FN_BANK + kind - KIND_BANK])
    if address == 0:
        block[v + V_ACTIVE] = 0.0  # never installed: nothing can render it
        return
    for j in range(n):
        block[SCRATCH_R_OFF + j] = 0.0
    call(address, block, v, int(t0), SCRATCH_OFF, SCRATCH_R_OFF, n, sr)
    if kind == KIND_BANK:
        p = PARAM_OFF + int(block[v + V_INSTR]) * PARAM_W + P_CTRL
        pair = int(block[p + BANK_PAIR])
        q = PARAM_OFF + pair * PARAM_W
        if 0 <= pair < MAX_INSTR and block[q + P_GEN] == block[p + BANK_PAIR_GEN]:
            _bus_add(block, pair, SCRATCH_R_OFF, n)


@njit(**_JIT)
def _pan(pan):
    """Equal-power gains (left, right) for ``pan`` in -1..1, unity at the centre."""
    if pan == 0.0:
        return 1.0, 1.0
    angle = (min(max(pan, -1.0), 1.0) + 1.0) * 0.25 * math.pi
    return math.sqrt(2.0) * math.cos(angle), math.sqrt(2.0) * math.sin(angle)


@njit(**_JIT)
def _chain(block, row):
    """Copies chain ``row`` into the chain scratch row, whole; returns its length.

    The read side of the seqlock (protocol in ``_shared``): version, fence, copy,
    fence, the same version again, or retry. 0 when Python kept swapping it.
    """
    c = CHAIN_OFF + row * CHAIN_W
    for _ in range(CHAIN_RETRIES):
        version = block[c]
        fence()  # the half was written before the version that publishes it
        base = c + 1 + (int(version) & 1) * (1 + CHAIN_SLOTS)
        count = min(max(int(block[base]), 0), CHAIN_SLOTS)
        for i in range(count):
            block[CHAIN_COPY_OFF + i] = block[base + 1 + i]
        fence()  # the copy is done before the version is checked again
        if block[c] == version:
            return count
    return 0


@njit(**_JIT)
def _run_chain(block, row, left, right, n, sr):
    """Runs chain ``row``'s effects in order on the stereo bus at ``left``/``right``.

    Each effect is called through the function table (``_fntable``), by its type.
    """
    count = _chain(block, row)
    for i in range(count):
        e = int(block[CHAIN_COPY_OFF + i])
        if e < 0 or e >= FX_SLOTS:
            continue
        p = FXP_OFF + e * FXP_W
        kind = int(block[p + FXP_TYPE])
        if kind < 1 or kind >= FN_USER:
            continue
        address = int(block[FN_OFF + kind])
        if address != 0:
            call(address, block, p, FXS_OFF + e * FXS_W, left, right, n, sr)


@njit(**_JIT)
def _buses(block, n, sr):
    """Pans each instrument bus to stereo, runs its chain, sums the master and runs its chain.

    An instrument with effects is processed even when none of its voices sound, so
    its echoes and reverb tail ring on. Pan glides over ``GLIDE_S``.
    """
    for j in range(n):
        block[MASTER_L + j] = 0.0
        block[MASTER_R + j] = 0.0
    k = math.exp(-n / (GLIDE_S * sr))
    for slot in range(MAX_INSTR):
        b = BUS_OFF + slot * BUS_W
        used = block[b + B_USED] != 0.0
        c = CHAIN_OFF + slot * CHAIN_W
        count = int(block[c + 1 + (int(block[c]) & 1) * (1 + CHAIN_SLOTS)])  # a hint
        if not used and count <= 0:
            continue
        bus = BUSES_OFF + slot * MAX_FRAMES
        if not used:
            for j in range(n):
                block[bus + j] = 0.0
        block[b + B_USED] = 0.0
        sides = SIDES_OFF + slot * MAX_FRAMES
        spread = block[b + B_SIDE] != 0.0  # unison copies panned apart: left and right differ
        block[b + B_SIDE] = 0.0
        p = PARAM_OFF + slot * PARAM_W
        target = min(max(block[p + P_PAN], -1.0), 1.0)
        if block[b + B_GEN] != block[p + P_GEN]:  # a new instrument in this slot
            block[b + B_GEN] = block[p + P_GEN]
            block[b + B_PAN] = target
        start = block[b + B_PAN]
        end = target + (start - target) * k
        if abs(end - target) <= 1e-9:
            end = target
        block[b + B_PAN] = end
        l0, r0 = _pan(start)
        l1, r1 = _pan(end)
        dl = (l1 - l0) / n
        dr = (r1 - r0) / n
        if spread:
            for j in range(n):
                y = block[bus + j]
                d = block[sides + j]
                block[WORK_L + j] = (y + d) * (l0 + dl * (j + 1.0))
                block[WORK_R + j] = (y - d) * (r0 + dr * (j + 1.0))
            if count > 0:
                _run_chain(block, slot, WORK_L, WORK_R, n, sr)
            for j in range(n):
                block[MASTER_L + j] += block[WORK_L + j]
                block[MASTER_R + j] += block[WORK_R + j]
        elif count <= 0:
            for j in range(n):
                y = block[bus + j]
                block[MASTER_L + j] += y * (l0 + dl * (j + 1.0))
                block[MASTER_R + j] += y * (r0 + dr * (j + 1.0))
        else:
            for j in range(n):
                y = block[bus + j]
                block[WORK_L + j] = y * (l0 + dl * (j + 1.0))
                block[WORK_R + j] = y * (r0 + dr * (j + 1.0))
            _run_chain(block, slot, WORK_L, WORK_R, n, sr)
            for j in range(n):
                block[MASTER_L + j] += block[WORK_L + j]
                block[MASTER_R + j] += block[WORK_R + j]
    _run_chain(block, MASTER, MASTER_L, MASTER_R, n, sr)


@njit(**_JIT)
def _output(block, out, inp, done, n, frames, out_ch, in_ch, gain, sr):
    """Limits the master bus, writes it to ``out`` and to the analysis ring.

    Left and right go to the first two channels (any others are silent; a mono
    device gets the mid). The ring keeps the mid and the first input channel.
    """
    address = int(block[FN_OFF + FN_LIMITER])
    if address != 0:
        call(address, block, LIM_OFF, LIM_MEM_OFF, MASTER_L, MASTER_R, n, sr)
    else:  # no limiter loaded (never in practice): never let a sample past full scale
        for j in range(n):
            for b in (MASTER_L, MASTER_R):
                y = block[b + j]
                block[b + j] = min(max(y, -1.0), 1.0) if y == y else 0.0
    pos = int(block[H_RING_POS])
    has_input = in_ch > 0 and inp.shape[0] >= frames * in_ch
    for j in range(n):
        left = block[MASTER_L + j]
        right = block[MASTER_R + j]
        mid = 0.5 * (left + right)
        o = (done + j) * out_ch
        if out_ch == 1:
            out[o] = mid * gain
        else:
            out[o] = left * gain
            out[o + 1] = right * gain
            for c in range(2, out_ch):
                out[o + c] = 0.0
        r = (pos + j) % RING_LEN
        block[RING_OFF + r] = mid
        block[RING_OFF + RING_LEN + r] = inp[(done + j) * in_ch] if has_input else 0.0
    fence()  # the samples become visible before the counter that announces them
    block[H_RING_POS] = pos + n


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
    scan = -1.0
    budget = EVENT_BUDGET
    sched_budget = SCHED_BUDGET
    done = 0
    while done < frames:
        n = min(MAX_FRAMES, frames - done)
        # Events fire on their sample: the chunk ends where the next one is due.
        next_at, waiting, scan, budget, sched_budget = _drain_events(
            block, clock + done, waiting, scan, budget, sched_budget
        )
        if next_at < clock + done + n:
            n = max(1, int(math.ceil(next_at - clock - done)))
        _bank(block)
        _budget(block)
        for k in range(MAX_VOICES):
            v = VOICE_OFF + k * VOICE_W
            if block[v + V_ACTIVE] != 0.0:
                _voice_begin(block, n)
                kind = int(block[v + V_KIND])
                if kind == KIND_ANALOG:
                    _render_analog(block, v, n, sr, k_glide, clock + done)
                elif _is_drum(kind):
                    p = PARAM_OFF + int(block[v + V_INSTR]) * PARAM_W
                    level = drums.render(
                        block, v + V_STATE, SCRATCH_OFF, n, block[p + P_VOLUME], k_glide
                    )
                    if level < SILENT:
                        block[v + V_ACTIVE] = 0.0
                elif kind == KIND_SFX:
                    p = PARAM_OFF + int(block[v + V_INSTR]) * PARAM_W
                    level = sfxr.render(
                        block,
                        v + V_STATE,
                        _memory(v),
                        SCRATCH_OFF,
                        n,
                        sr,
                        block[p + P_VOLUME],
                        k_glide,
                    )
                    if level < SILENT:
                        block[v + V_ACTIVE] = 0.0
                elif kind == KIND_BANK or kind == KIND_CROWD:
                    _render_agents(block, v, n, sr, clock + done)
                elif kind == KIND_SAMPLE:
                    _render_sample(block, v, n, sr)
                else:  # no renderer for this kind: stop the voice rather than leak it
                    # (KIND_USER 16..31 included: a new kind needs its branch before this else)
                    block[v + V_ACTIVE] = 0.0
                block[v + V_AGE] += n
                _voice_end(block, v, n)
        _buses(block, n, sr)
        _output(block, out, inp, done, n, frames, out_ch, in_ch, gain, sr)
        done += n
    fence()  # everything this buffer wrote is visible before the clock that announces it
    block[H_FRAMES] = clock + frames
    return True
