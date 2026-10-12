"""Retro game sound effects: DrPetter's sfxr, band-limited.

sfxr (Tomas Pettersson, 2007, MIT licence; the credit is in Kiln's ``NOTICE``) makes
a sound effect from about twenty numbers: a waveform, a three-stage envelope with a
punch, a pitch that slides and accelerates, vibrato, one arpeggio step, a sweeping
pulse width, a repeat, a sweeping comb ("phaser"), and a resonant low-pass and a
high-pass that sweep. Its preset generators (``generate``) roll those numbers for a
coin, a jump, a laser, ... from a few rules each.

This port keeps sfxr's sound model and its generators, number for number, and
changes how the sound is made:

- The parameters are in seconds, Hz and octaves instead of sfxr's 0-to-1 slider
  values (``from_sfxr`` converts, with sfxr's own formulas), so they mean the same
  at every sample rate.
- The oscillators are band-limited: PolyBLEP square and saw (``osc``) at four times
  the sample rate, with their corrections spread over four samples, brought back
  through two half-band decimators (``filter.halfband_down``), as the drums' metal
  bank is. sfxr's naive oscillators, eight times supersampled, alias audibly at
  high pitches; these stay below -50 dB.
- The low-pass is Zavalishin's TPT state-variable filter (``filter.svf_linear``),
  tuned to sfxr's resonator (the same cutoff, Q and sweep); the high-pass is a
  one-pole at sfxr's corner.
- The pitch, the filters and the comb change smoothly, every sample, in octaves or
  samples per second, where sfxr steps them at 44.1 kHz.
- Its "random" preset keeps the whole sound within 2 seconds (sfxr's can last 7).

A sound is a one-shot: it plays its envelope through and stops. Its state, from
``o``, is the header the drums use (``dsp.drums``: ``RNG`` .. ``VOL``) and then the
slots from ``X``; the comb's line is in the voice's row of voice memory.
"""

import math
import random

from numba import njit

from kiln.sound.dsp import drums, osc
from kiln.sound.dsp import filter as flt
from kiln.sound.dsp.delay import delay_l

_JIT = {"cache": True, "nogil": True, "error_model": "numpy"}

# Waveforms, in the order of Sfx.wave's choices (sfxr's wave_type).
SQUARE = 0
SAW = 1
SINE = 2
NOISE = 3
WAVES = ("square", "saw", "sine", "noise")

# The parameters, in the order of _shared's SFX_* control indices: (name, default,
# low, high). The defaults are sfxr's ResetParams.
PARAMS = (
    ("wave", 0.0, 0.0, 3.0),
    ("attack", 0.0, 0.0, 5.0),
    ("sustain", 0.204, 0.0, 5.0),
    ("punch", 0.0, 0.0, 1.0),
    ("decay", 0.363, 0.0, 5.0),
    ("tune", 321.0, 20.0, 12000.0),
    ("min_freq", 0.0, 0.0, 12000.0),
    ("slide", 0.0, -700.0, 700.0),
    ("delta_slide", 0.0, -3000.0, 3000.0),
    ("vibrato_depth", 0.0, 0.0, 12.0),
    ("vibrato_rate", 0.0, 0.0, 100.0),
    ("arp", 1.0, 0.05, 20.0),
    ("arp_time", 0.0, 0.0, 1.0),
    ("pulse_width", 0.5, 0.0, 0.5),
    ("pulse_width_sweep", 0.0, -3.0, 3.0),
    ("repeat", 0.0, 0.0, 1.0),
    ("phaser_delay", 0.0, 0.0, 2.9),
    ("phaser_sweep", 0.0, -125.0, 125.0),
    ("cutoff", 20000.0, 10.0, 20000.0),
    ("cutoff_sweep", 0.0, -30.0, 30.0),
    ("resonance", 0.0, 0.0, 1.0),
    ("hp_cutoff", 0.0, 0.0, 6000.0),
    ("hp_sweep", 0.0, -20.0, 20.0),
)
NAMES = tuple(name for name, *_ in PARAMS)
(
    P_WAVE,
    P_ATTACK,
    P_SUSTAIN,
    P_PUNCH,
    P_DECAY,
    P_TUNE,
    P_MIN_FREQ,
    P_SLIDE,
    P_DELTA_SLIDE,
    P_VIBRATO_DEPTH,
    P_VIBRATO_RATE,
    P_ARP,
    P_ARP_TIME,
    P_PULSE_WIDTH,
    P_PULSE_WIDTH_SWEEP,
    P_REPEAT,
    P_PHASER_DELAY,
    P_PHASER_SWEEP,
    P_CUTOFF,
    P_CUTOFF_SWEEP,
    P_RESONANCE,
    P_HP_CUTOFF,
    P_HP_SWEEP,
) = range(len(PARAMS))

# sfxr's clocks: 44.1 kHz ticks, each eight oscillator samples.
TICK = 44100.0
SUPER = 8.0 * TICK
LP_OFF = 20000.0  # a cutoff at or above this is no low-pass (sfxr's lpf_freq of 1)
LP_MAX = math.sqrt(0.1) * SUPER / (2.0 * math.pi)  # sfxr's resonator tops out here, 17.8 kHz
HP_MIN = 1e-5 * SUPER / (2.0 * math.pi)  # sfxr's high-pass never goes below 0.56 Hz
HP_MAX = 0.1 * SUPER / (2.0 * math.pi)
FLOOR_HZ = 3528.0 * 0.001  # sfxr's lowest pitch (freq_limit 0)
PHASER_LEN = 1024  # the comb's line, samples: 2.9 ms up to 352 kHz
STOP_S = 0.002  # a sound whose pitch falls to min_freq fades out over this
SFX_GAIN = 0.2  # a square at full envelope and volume 1 peaks near -7 dBFS (noise -2)
# What a sound costs the audio thread, as a share of one analog Synth voice (measured,
# with a margin: tests/test_sound_pluck_sfx.py checks it).
COST = 0.15

# State slots, from o + X.
X = drums.X
S_WAVE = X
S_STAGE = X + 1
S_T = X + 2  # samples into the stage
S_LEN = X + 3  # the three stage lengths (3)
S_PUNCH = X + 6
S_LOGF = X + 7  # pitch, log2 Hz
S_LOGF0 = X + 8
S_RATE = X + 9  # slide, octaves per sample
S_RATE0 = X + 10
S_ACCEL = X + 11  # delta slide, octaves per sample per sample
S_LOGF_MIN = X + 12
S_STOP = X + 13  # 1: reaching the floor stops the sound
S_VIB_PH = X + 14
S_VIB_INC = X + 15
S_VIB_DEPTH = X + 16  # octaves
S_ARP_T = X + 17
S_ARP_LEN = X + 18  # samples; 0: none
S_ARP_OCT = X + 19
S_ARP_DONE = X + 20
S_WIDTH = X + 21
S_WIDTH0 = X + 22
S_WIDTH_RATE = X + 23  # per sample
S_REP_T = X + 24
S_REP_LEN = X + 25  # samples; 0: none
S_PHASE = X + 26
S_NOISE_PH = X + 27
S_NOISE = X + 28
S_LP_ON = X + 29
S_LP_LOG = X + 30  # log2 Hz
S_LP_RATE = X + 31  # octaves per sample
S_LP_D = X + 32  # sfxr's resonator damping, fixed at the start
S_LP = X + 33  # SVF (2)
S_HP_LOG = X + 35
S_HP_RATE = X + 36
S_HP_X = X + 37  # previous input
S_HP_Y = X + 38
S_HP_POLE = X + 39
S_PH_DELAY = X + 40  # samples
S_PH_RATE = X + 41  # samples per sample
S_DEC4 = X + 42  # half-band 4x to 2x (6)
S_DEC = X + 48  # half-band 2x to 1x (8)
SLOTS = X + 56


@njit(**_JIT)
def start(st, o, m, c, sr, freq, velocity, volume):
    """Starts a sound: reads its parameters once, at the hit.

    Args:
        st, o: State (``SLOTS`` slots).
        m: The comb's line in voice memory (``PHASER_LEN + 1`` slots).
        c: Offset of the parameters in ``st`` (the instrument's controls), in
            ``PARAMS`` order.
        sr: Sample rate, Hz.
        freq: The starting pitch, Hz. The sound plays transposed by ``freq / tune``:
            its slide floor moves with it, its filters do not.
        velocity: 0 to 1: level.
        volume: The instrument's volume now.
    """
    for i in range(SLOTS):
        st[o + i] = 0.0
    for i in range(PHASER_LEN + 1):
        st[m + i] = 0.0
    # The noise is seeded from the parameters: the same sound sounds the same every time.
    h = 0.0
    for i in range(len(PARAMS)):
        h = (h * 31.0 + st[c + i] * 1000.003) % 4294967291.0
    osc.seed(st, o + drums.RNG, h + freq * 7.0)
    for _ in range(8):
        osc.white(st, o + drums.RNG)
    v = min(max(velocity, 0.0), 1.0)
    st[o + drums.GAIN] = v * SFX_GAIN
    st[o + drums.VOL] = volume
    st[o + drums.LEVEL] = 1.0
    st[o + S_WAVE] = min(max(int(st[c + P_WAVE]), 0), 3)
    st[o + S_LEN] = max(st[c + P_ATTACK], 0.0) * sr
    st[o + S_LEN + 1] = max(st[c + P_SUSTAIN], 0.0) * sr
    st[o + S_LEN + 2] = max(st[c + P_DECAY], 0.0) * sr
    st[o + S_PUNCH] = st[c + P_PUNCH]
    ratio = freq / max(st[c + P_TUNE], 1.0)
    logf = math.log2(max(freq, FLOOR_HZ))
    st[o + S_LOGF] = logf
    st[o + S_LOGF0] = logf
    st[o + S_RATE] = st[c + P_SLIDE] / sr
    st[o + S_RATE0] = st[c + P_SLIDE] / sr
    st[o + S_ACCEL] = st[c + P_DELTA_SLIDE] / (sr * sr)
    floor = st[c + P_MIN_FREQ]
    st[o + S_STOP] = 1.0 if floor > 0.0 else 0.0
    st[o + S_LOGF_MIN] = math.log2(max(floor, FLOOR_HZ) * ratio)
    st[o + S_VIB_INC] = 2.0 * math.pi * st[c + P_VIBRATO_RATE] / sr
    st[o + S_VIB_DEPTH] = st[c + P_VIBRATO_DEPTH] / 12.0
    arp = st[c + P_ARP]
    if arp != 1.0 and arp > 0.0 and st[c + P_ARP_TIME] > 0.0:
        st[o + S_ARP_LEN] = max(st[c + P_ARP_TIME] * sr, 1.0)
        st[o + S_ARP_OCT] = math.log2(arp)
    width = min(max(st[c + P_PULSE_WIDTH], 0.0), 0.5)
    st[o + S_WIDTH] = width
    st[o + S_WIDTH0] = width
    st[o + S_WIDTH_RATE] = st[c + P_PULSE_WIDTH_SWEEP] / sr
    if st[c + P_REPEAT] > 0.0:
        st[o + S_REP_LEN] = max(st[c + P_REPEAT] * sr, 1.0)
    cutoff = st[c + P_CUTOFF]
    if cutoff < LP_OFF:
        st[o + S_LP_ON] = 1.0
        fc = min(max(cutoff, 1.0), LP_MAX)
        st[o + S_LP_LOG] = math.log2(fc)
        st[o + S_LP_RATE] = st[c + P_CUTOFF_SWEEP] / sr
        w = (2.0 * math.pi * fc / SUPER) ** 2  # sfxr's fltw
        res = min(max(st[c + P_RESONANCE], 0.0), 1.0)
        st[o + S_LP_D] = min(5.0 / (1.0 + 20.0 * res * res) * (0.01 + w), 0.8)
    st[o + S_HP_LOG] = math.log2(min(max(st[c + P_HP_CUTOFF], HP_MIN), HP_MAX))
    st[o + S_HP_RATE] = st[c + P_HP_SWEEP] / sr
    st[o + S_HP_POLE] = math.exp(-2.0 * math.pi * 2.0 ** st[o + S_HP_LOG] / sr)
    st[o + S_PH_DELAY] = st[c + P_PHASER_DELAY] * 1e-3 * sr
    st[o + S_PH_RATE] = st[c + P_PHASER_SWEEP] * 1e-3


@njit(**_JIT)
def _envelope(st, o):
    """Steps the envelope one sample; returns its level (-1 once it has ended)."""
    stage = int(st[o + S_STAGE])
    if stage >= 3:
        return -1.0
    t = st[o + S_T] + 1.0
    if t > st[o + S_LEN + stage]:  # as sfxr: the next stage starts from 0
        t = 0.0
        stage += 1
    st[o + S_STAGE] = stage
    st[o + S_T] = t
    if stage >= 3:
        return -1.0
    length = max(st[o + S_LEN + stage], 1.0)
    if stage == 0:
        return t / length
    if stage == 1:
        return 1.0 + (1.0 - t / length) * 2.0 * st[o + S_PUNCH]
    return 1.0 - t / length


@njit(**_JIT)
def _wave(st, o, wave, t, dt, width):
    """One oscillator sample at 4x: band-limited square (sfxr's at half level) or saw."""
    if wave == SQUARE:
        return 0.5 * osc.pulse(t, 2.0 * dt, width)
    if wave == SAW:
        return -osc.saw(t, 2.0 * dt)  # sfxr's saw falls
    if wave == SINE:
        return osc.sine(t)
    return st[o + S_NOISE]


@njit(**_JIT)
def render(st, o, m, bus, n, sr, vol_target, k):
    """Adds ``n`` samples of the sound to ``st[bus:]``; returns how loud it still is.

    Args:
        st, o: State.
        m: The comb's line, as given to ``start``.
        bus: Offset of the mix bus in ``st``.
        n: Samples.
        sr: Sample rate, Hz.
        vol_target: The instrument's volume; the voice glides to it with coefficient ``k``.
        k: The control glide coefficient.

    Returns:
        The envelope times the gain and volume (full scale 1); 0 once the envelope or
        a fade-out has ended.
    """
    wave = int(st[o + S_WAVE])
    lp_on = st[o + S_LP_ON] != 0.0
    hp_fixed = st[o + S_HP_RATE] == 0.0
    nyquist_log = math.log2(0.45 * sr)
    env = 0.0
    for j in range(n):
        env = _envelope(st, o)
        if env < 0.0:
            st[o + drums.LEVEL] = 0.0
            return 0.0
        # Repeat: the pitch, the slide, the pulse width and the arpeggio start over.
        if st[o + S_REP_LEN] > 0.0:
            st[o + S_REP_T] += 1.0
            if st[o + S_REP_T] >= st[o + S_REP_LEN]:
                st[o + S_REP_T] = 0.0
                st[o + S_LOGF] = st[o + S_LOGF0]
                st[o + S_RATE] = st[o + S_RATE0]
                st[o + S_WIDTH] = st[o + S_WIDTH0]
                st[o + S_ARP_T] = 0.0
                st[o + S_ARP_DONE] = 0.0
        if st[o + S_ARP_LEN] > 0.0 and st[o + S_ARP_DONE] == 0.0:
            st[o + S_ARP_T] += 1.0
            if st[o + S_ARP_T] >= st[o + S_ARP_LEN]:
                st[o + S_LOGF] += st[o + S_ARP_OCT]
                st[o + S_ARP_DONE] = 1.0
        st[o + S_RATE] += st[o + S_ACCEL]
        logf = st[o + S_LOGF] + st[o + S_RATE]
        if logf < st[o + S_LOGF_MIN]:
            logf = st[o + S_LOGF_MIN]
            if st[o + S_STOP] != 0.0:
                drums.fade(st, o, STOP_S * sr)
        st[o + S_LOGF] = logf
        if st[o + S_VIB_DEPTH] > 0.0:
            st[o + S_VIB_PH] += st[o + S_VIB_INC]
            logf += st[o + S_VIB_DEPTH] * math.sin(st[o + S_VIB_PH])
        dt = 2.0 ** min(logf, nyquist_log) / (4.0 * sr)
        width = min(max(st[o + S_WIDTH] + st[o + S_WIDTH_RATE], 0.0), 0.5)
        st[o + S_WIDTH] = width
        # Four oscillator samples, down to one.
        t = st[o + S_PHASE]
        x2 = 0.0
        y2 = 0.0
        for h in range(2):
            a = 0.0
            b = 0.0
            for q in range(2):
                if wave == NOISE:
                    ph = st[o + S_NOISE_PH] + 32.0 * dt
                    if ph >= 1.0:
                        ph -= math.floor(ph)
                        st[o + S_NOISE] = osc.white(st, o + drums.RNG)
                    st[o + S_NOISE_PH] = ph
                y = _wave(st, o, wave, t, dt, width)
                t += dt
                if t >= 1.0:
                    t -= 1.0
                if q == 0:
                    a = y
                else:
                    b = y
            y = flt.halfband_down(st, o + S_DEC4, a, b, flt.HALFBAND_4X_EVEN, flt.HALFBAND_4X_ODD)
            if h == 0:
                x2 = y
            else:
                y2 = y
        st[o + S_PHASE] = t
        y = flt.halfband_down(st, o + S_DEC, x2, y2, flt.HALFBAND_EVEN, flt.HALFBAND_ODD)
        # sfxr's filters: a resonant low-pass, then a high-pass, both sweeping.
        if lp_on:
            lp_log = min(st[o + S_LP_LOG] + st[o + S_LP_RATE], math.log2(LP_MAX))
            st[o + S_LP_LOG] = lp_log
            fc = 2.0**lp_log
            damping = max(st[o + S_LP_D] * SUPER / (4.0 * math.pi * fc), 0.02)
            y = flt.svf_linear(st, o + S_LP, y, flt.prewarp(fc, sr), damping, flt.LOWPASS)
        if not hp_fixed:
            hp_log = st[o + S_HP_LOG] + st[o + S_HP_RATE]
            hp_log = min(max(hp_log, math.log2(HP_MIN)), math.log2(HP_MAX))
            st[o + S_HP_LOG] = hp_log
            st[o + S_HP_POLE] = math.exp(-2.0 * math.pi * 2.0**hp_log / sr)
        hp = st[o + S_HP_POLE] * (st[o + S_HP_Y] + y - st[o + S_HP_X])
        st[o + S_HP_X] = y
        st[o + S_HP_Y] = hp
        # sfxr's phaser: the signal plus itself a sweeping 0 to 2.9 ms later.
        delay = abs(st[o + S_PH_DELAY])
        st[o + S_PH_DELAY] += st[o + S_PH_RATE]
        y = hp + delay_l(st, m, PHASER_LEN, hp, min(delay, 0.0029 * sr))
        st[bus + j] += drums._out(st, o, y * env, vol_target, k)
    st[o + drums.LEVEL] = max(env, 0.0)
    flt.flush(st, o + S_LP, 2)
    flt.flush(st, o + S_DEC4, 6)
    flt.flush(st, o + S_DEC, 8)
    flt.flush(st, o + S_HP_X, 2)
    if drums.fading(st, o) and st[o + drums.FADE] - 1.0 >= st[o + drums.FADE_N]:
        return 0.0
    return st[o + drums.LEVEL] * st[o + drums.GAIN] * max(st[o + drums.VOL], vol_target)


# --- sfxr's preset generators (main.cpp, PlaySample's buttons), in Python ----------------

PRESETS = ("coin", "laser", "explosion", "powerup", "hit", "jump", "blip", "random")


def generate(preset: str, seed: int | None = None) -> dict[str, float]:
    """Rolls a sound from one of sfxr's generators.

    The rules are sfxr's own (its "Pickup/Coin", "Laser/Shoot", ... buttons, and
    "Randomize"), with the same random draws: ``rnd(n)`` a whole number from 0 to
    ``n``, ``frnd(r)`` one of 10,001 steps from 0 to ``r``. The same seed always rolls
    the same sound.

    Args:
        preset: One of ``PRESETS``.
        seed: Any integer, or None for a different sound every time.

    Returns:
        The parameters (``NAMES``), in seconds, Hz and octaves (``from_sfxr``).

    Raises:
        ValueError: An unknown preset.
    """
    if preset not in PRESETS:
        raise ValueError(f"preset is one of {', '.join(PRESETS)}; got {preset!r}")
    rng = random.Random(seed)

    def rnd(n: int) -> int:
        return rng.randint(0, n)

    def frnd(r: float) -> float:
        return rng.randint(0, 10000) / 10000.0 * r

    p = _reset()
    if preset == "coin":
        p["base_freq"] = 0.4 + frnd(0.5)
        p["env_attack"] = 0.0
        p["env_sustain"] = frnd(0.1)
        p["env_decay"] = 0.1 + frnd(0.4)
        p["env_punch"] = 0.3 + frnd(0.3)
        if rnd(1):
            p["arp_speed"] = 0.5 + frnd(0.2)
            p["arp_mod"] = 0.2 + frnd(0.4)
    elif preset == "laser":
        p["wave_type"] = rnd(2)
        if p["wave_type"] == 2 and rnd(1):
            p["wave_type"] = rnd(1)
        p["base_freq"] = 0.5 + frnd(0.5)
        p["freq_limit"] = max(p["base_freq"] - 0.2 - frnd(0.6), 0.2)
        p["freq_ramp"] = -0.15 - frnd(0.2)
        if rnd(2) == 0:
            p["base_freq"] = 0.3 + frnd(0.6)
            p["freq_limit"] = frnd(0.1)
            p["freq_ramp"] = -0.35 - frnd(0.3)
        if rnd(1):
            p["duty"] = frnd(0.5)
            p["duty_ramp"] = frnd(0.2)
        else:
            p["duty"] = 0.4 + frnd(0.5)
            p["duty_ramp"] = -frnd(0.7)
        p["env_attack"] = 0.0
        p["env_sustain"] = 0.1 + frnd(0.2)
        p["env_decay"] = frnd(0.4)
        if rnd(1):
            p["env_punch"] = frnd(0.3)
        if rnd(2) == 0:
            p["pha_offset"] = frnd(0.2)
            p["pha_ramp"] = -frnd(0.2)
        if rnd(1):
            p["hpf_freq"] = frnd(0.3)
    elif preset == "explosion":
        p["wave_type"] = 3
        if rnd(1):
            p["base_freq"] = 0.1 + frnd(0.4)
            p["freq_ramp"] = -0.1 + frnd(0.4)
        else:
            p["base_freq"] = 0.2 + frnd(0.7)
            p["freq_ramp"] = -0.2 - frnd(0.2)
        p["base_freq"] *= p["base_freq"]
        if rnd(4) == 0:
            p["freq_ramp"] = 0.0
        if rnd(2) == 0:
            p["repeat_speed"] = 0.3 + frnd(0.5)
        p["env_attack"] = 0.0
        p["env_sustain"] = 0.1 + frnd(0.3)
        p["env_decay"] = frnd(0.5)
        if rnd(1) == 0:
            p["pha_offset"] = -0.3 + frnd(0.9)
            p["pha_ramp"] = -frnd(0.3)
        p["env_punch"] = 0.2 + frnd(0.6)
        if rnd(1):
            p["vib_strength"] = frnd(0.7)
            p["vib_speed"] = frnd(0.6)
        if rnd(2) == 0:
            p["arp_speed"] = 0.6 + frnd(0.3)
            p["arp_mod"] = 0.8 - frnd(1.6)
    elif preset == "powerup":
        if rnd(1):
            p["wave_type"] = 1
        else:
            p["duty"] = frnd(0.6)
        if rnd(1):
            p["base_freq"] = 0.2 + frnd(0.3)
            p["freq_ramp"] = 0.1 + frnd(0.4)
            p["repeat_speed"] = 0.4 + frnd(0.4)
        else:
            p["base_freq"] = 0.2 + frnd(0.3)
            p["freq_ramp"] = 0.05 + frnd(0.2)
            if rnd(1):
                p["vib_strength"] = frnd(0.7)
                p["vib_speed"] = frnd(0.6)
        p["env_attack"] = 0.0
        p["env_sustain"] = frnd(0.4)
        p["env_decay"] = 0.1 + frnd(0.4)
    elif preset == "hit":
        p["wave_type"] = rnd(2)
        if p["wave_type"] == 2:
            p["wave_type"] = 3
        if p["wave_type"] == 0:
            p["duty"] = frnd(0.6)
        p["base_freq"] = 0.2 + frnd(0.6)
        p["freq_ramp"] = -0.3 - frnd(0.4)
        p["env_attack"] = 0.0
        p["env_sustain"] = frnd(0.1)
        p["env_decay"] = 0.1 + frnd(0.2)
        if rnd(1):
            p["hpf_freq"] = frnd(0.3)
    elif preset == "jump":
        p["wave_type"] = 0
        p["duty"] = frnd(0.6)
        p["base_freq"] = 0.3 + frnd(0.3)
        p["freq_ramp"] = 0.1 + frnd(0.2)
        p["env_attack"] = 0.0
        p["env_sustain"] = 0.1 + frnd(0.3)
        p["env_decay"] = 0.1 + frnd(0.2)
        if rnd(1):
            p["hpf_freq"] = frnd(0.3)
        if rnd(1):
            p["lpf_freq"] = 1.0 - frnd(0.6)
    elif preset == "blip":
        p["wave_type"] = rnd(1)
        if p["wave_type"] == 0:
            p["duty"] = frnd(0.6)
        p["base_freq"] = 0.2 + frnd(0.4)
        p["env_attack"] = 0.0
        p["env_sustain"] = 0.1 + frnd(0.1)
        p["env_decay"] = frnd(0.2)
        p["hpf_freq"] = 0.1
    else:
        _randomize(p, rnd, frnd)
    return from_sfxr(p)


def _reset() -> dict[str, float]:
    """sfxr's ResetParams: its slider values for a plain beep."""
    return {
        "wave_type": 0,
        "base_freq": 0.3,
        "freq_limit": 0.0,
        "freq_ramp": 0.0,
        "freq_dramp": 0.0,
        "duty": 0.0,
        "duty_ramp": 0.0,
        "vib_strength": 0.0,
        "vib_speed": 0.0,
        "env_attack": 0.0,
        "env_sustain": 0.3,
        "env_decay": 0.4,
        "env_punch": 0.0,
        "lpf_resonance": 0.0,
        "lpf_freq": 1.0,
        "lpf_ramp": 0.0,
        "hpf_freq": 0.0,
        "hpf_ramp": 0.0,
        "pha_offset": 0.0,
        "pha_ramp": 0.0,
        "repeat_speed": 0.0,
        "arp_speed": 0.0,
        "arp_mod": 0.0,
    }


RANDOM_MAX_S = 1.8  # "random" scales its envelope to fit in this long


def _randomize(p: dict, rnd, frnd) -> None:
    """sfxr's Randomize, then its envelope scaled to end within ``RANDOM_MAX_S``."""
    p["base_freq"] = (frnd(2.0) - 1.0) ** 2
    if rnd(1):
        p["base_freq"] = (frnd(2.0) - 1.0) ** 3 + 0.5
    p["freq_limit"] = 0.0
    p["freq_ramp"] = (frnd(2.0) - 1.0) ** 5
    if p["base_freq"] > 0.7 and p["freq_ramp"] > 0.2:
        p["freq_ramp"] = -p["freq_ramp"]
    if p["base_freq"] < 0.2 and p["freq_ramp"] < -0.05:
        p["freq_ramp"] = -p["freq_ramp"]
    p["freq_dramp"] = (frnd(2.0) - 1.0) ** 3
    p["duty"] = frnd(2.0) - 1.0
    p["duty_ramp"] = (frnd(2.0) - 1.0) ** 3
    p["vib_strength"] = (frnd(2.0) - 1.0) ** 3
    p["vib_speed"] = frnd(2.0) - 1.0
    frnd(2.0)  # sfxr's vib_delay, which it never uses: drawn so the rest follow
    p["env_attack"] = (frnd(2.0) - 1.0) ** 3
    p["env_sustain"] = (frnd(2.0) - 1.0) ** 2
    p["env_decay"] = frnd(2.0) - 1.0
    p["env_punch"] = frnd(0.8) ** 2
    if p["env_attack"] + p["env_sustain"] + p["env_decay"] < 0.2:
        p["env_sustain"] += 0.2 + frnd(0.3)
        p["env_decay"] += 0.2 + frnd(0.3)
    p["lpf_resonance"] = frnd(2.0) - 1.0
    p["lpf_freq"] = 1.0 - frnd(1.0) ** 3
    p["lpf_ramp"] = (frnd(2.0) - 1.0) ** 3
    if p["lpf_freq"] < 0.1 and p["lpf_ramp"] < -0.05:
        p["lpf_ramp"] = -p["lpf_ramp"]
    p["hpf_freq"] = frnd(1.0) ** 5
    p["hpf_ramp"] = (frnd(2.0) - 1.0) ** 5
    p["pha_offset"] = (frnd(2.0) - 1.0) ** 3
    p["pha_ramp"] = (frnd(2.0) - 1.0) ** 3
    p["repeat_speed"] = frnd(2.0) - 1.0
    p["arp_speed"] = frnd(2.0) - 1.0
    p["arp_mod"] = frnd(2.0) - 1.0
    p["wave_type"] = rnd(3)  # sfxr's Randomize keeps the wave; here it is rolled too
    lengths = sum(p[key] ** 2 for key in ("env_attack", "env_sustain", "env_decay"))
    total = lengths * 100000.0 / TICK
    if total > RANDOM_MAX_S:
        scale = math.sqrt(RANDOM_MAX_S / total)
        for key in ("env_attack", "env_sustain", "env_decay"):
            p[key] *= scale


def from_sfxr(p: dict) -> dict[str, float]:
    """Converts sfxr's slider values to Kiln's parameters, with sfxr's formulas.

    sfxr counts in 44.1 kHz ticks and periods of eight-times-supersampled samples;
    these are its formulas (``ResetSample`` and ``SynthSample``) solved for seconds,
    Hz and octaves.

    Args:
        p: sfxr's values, by its names (``base_freq``, ``env_attack``, ...).

    Returns:
        The parameters, by ``NAMES``, each within its range.
    """

    def hz(value: float) -> float:  # sfxr's period of 100 / (v^2 + 0.001) supersamples
        return SUPER / (100.0 / (value * value + 0.001))

    out = {name: default for name, default, *_ in PARAMS}
    out["wave"] = float(int(p["wave_type"]))
    for key, name in (("env_attack", "attack"), ("env_sustain", "sustain"), ("env_decay", "decay")):
        out[name] = p[key] ** 2 * 100000.0 / TICK
    out["punch"] = p["env_punch"]
    out["tune"] = hz(p["base_freq"])
    out["min_freq"] = hz(p["freq_limit"]) if p["freq_limit"] > 0.0 else 0.0
    fslide = 1.0 - p["freq_ramp"] ** 3 * 0.01
    out["slide"] = -math.log2(fslide) * TICK  # the period shrinks by fslide per tick
    out["delta_slide"] = p["freq_dramp"] ** 3 * 1e-6 / (fslide * math.log(2.0)) * TICK**2
    out["vibrato_depth"] = 12.0 * math.log2(1.0 + 0.5 * abs(p["vib_strength"]))
    out["vibrato_rate"] = p["vib_speed"] ** 2 * 0.01 * TICK / (2.0 * math.pi)
    mod = p["arp_mod"]
    factor = 1.0 - mod * mod * 0.9 if mod >= 0.0 else 1.0 + mod * mod * 10.0
    out["arp"] = 1.0 / factor  # the period is multiplied by factor
    out["arp_time"] = ((1.0 - p["arp_speed"]) ** 2 * 20000.0 + 32.0) / TICK
    if p["arp_speed"] == 1.0:
        out["arp"] = 1.0
    out["pulse_width"] = 0.5 - p["duty"] * 0.5
    out["pulse_width_sweep"] = -p["duty_ramp"] * 0.00005 * TICK
    out["repeat"] = ((1.0 - p["repeat_speed"]) ** 2 * 20000.0 + 32.0) / TICK
    if p["repeat_speed"] == 0.0:
        out["repeat"] = 0.0
    offset = p["pha_offset"] ** 2 * 1020.0 * (1.0 if p["pha_offset"] >= 0.0 else -1.0)
    sweep = p["pha_ramp"] ** 2 * (1.0 if p["pha_ramp"] >= 0.0 else -1.0)  # per tick
    if offset < 0.0:  # sfxr's comb delay is |offset + sweep t|
        offset, sweep = -offset, -sweep
    out["phaser_delay"] = offset / SUPER * 1000.0
    out["phaser_sweep"] = sweep * TICK / SUPER * 1000.0
    if p["lpf_freq"] != 1.0:
        w = max(p["lpf_freq"], 0.0) ** 3 * 0.1
        out["cutoff"] = math.sqrt(w) * SUPER / (2.0 * math.pi)
        out["cutoff_sweep"] = 0.5 * math.log2(max(1.0 + p["lpf_ramp"] * 0.0001, 1e-9)) * SUPER
    out["resonance"] = abs(p["lpf_resonance"])
    out["hp_cutoff"] = p["hpf_freq"] ** 2 * 0.1 * SUPER / (2.0 * math.pi)
    out["hp_sweep"] = math.log2(max(1.0 + p["hpf_ramp"] * 0.0003, 1e-9)) * TICK
    for name, _, low, high in PARAMS:
        out[name] = min(max(float(out[name]), low), high)
    return out
