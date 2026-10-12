"""Drum voices: the analog drum-machine recipes of the Roland TR-808 and TR-909.

Each drum is built the way the circuits are, from a few cheap parts, and runs at
the stream rate (only the square-wave banks run faster, for their aliases):

- **Pinged resonators.** A struck membrane is a resonant filter hit by a short
  impulse: it rings at its frequency and dies away exponentially (Gordon Reid,
  "Synth Secrets" parts 34 to 36, Sound On Sound, 2002). ``ping`` is that
  resonator, a complex one-pole (a rotating phasor) whose pitch can change
  every sample without changing its level. The kick follows Werner, Abel and
  Smith's physically informed model of the 808 bass drum ("A Physically-Informed,
  Circuit-Bendable, Digital Model of the Roland TR-808 Bass Drum Circuit", DAFx
  2014): an impulse-excited resonator whose pitch falls as the excitation dies,
  with the trigger's click and a tone low-pass. The 909 adds a deep, fast pitch
  sweep and drive, which ``drop``, ``drop_time`` and ``drive`` cover.
- **An exponential pitch drop**, landing on the drum's pitch at ``drop_time``.
- **The 808 metallic bank**: six square waves at inharmonic frequencies (205.3,
  304.4, 369.6, 522.7, 540 and 800 Hz), band-passed and then high-passed, for the
  hi-hats and the cymbal (Werner, Abel and Smith, "The TR-808 Cymbal: a
  Physically-Informed, Circuit-Bendable, Digital Model", ICMC 2014; Reid, "Synth
  Secrets" part 37). The squares are PolyBLEP (``osc.pulse``, its corrections
  spread over four samples) at four times the sample rate, the bands at twice it,
  each step down a ``filter.halfband_down``: audible aliases stay below -50 dB.
- **Noise** through the TPT state-variable filter (``filter.svf_linear``): high-passed
  for the snare's snappy wires, band-passed for the clap.
- **Clap retriggers**: the 808 hand clap is band-passed noise whose envelope
  restarts three times about 10 ms apart, then rings out (Reid, part 36).

Every hit varies a little, as an analog drum does: its pitch by about 5 cents,
its decay by 3% and its level by 0.2 dB, and each gets its own noise. The metallic
bank's pitch stays put, but its six oscillators run free between hits, as on the
808, so no two hats or cymbals start alike. Velocity is the drum machine's accent:
a harder hit is louder *and* brighter (more click, a higher band, more drive).

A drum voice is a one-shot: it ignores ``note_off`` and stops on its own once it
is inaudible. Its state, from ``o``, is a common header (``RNG`` .. ``MODEL``)
and then the model's own slots (``X`` on, at most ``SLOTS`` in all). ``start``
reads the controls once, at the hit; ``render`` adds ``n`` samples to the bus.
"""

import math

from numba import njit

from kiln.sound.dsp import filter as flt
from kiln.sound.dsp import osc

_JIT = {"cache": True, "nogil": True, "error_model": "numpy"}

# Models, in the order of _shared's KIND_KICK .. KIND_CYMBAL.
KICK = 0
SNARE = 1
CLAP = 2
HIHAT = 3
TOM = 4
RIMSHOT = 5
COWBELL = 6
CYMBAL = 7

# The common header.
RNG = 0  # xorshift32 noise state
FADE = 1  # 0, or 1 + samples into a fade-out (a choke, or the voice budget)
FADE_N = 2  # that fade's length, samples
LEVEL = 3  # the loudest part's envelope now, 0 to 1 (for the budget and the early stop)
GAIN = 4  # the hit's gain: velocity, variation and the model's makeup gain
VOL = 5  # the glided volume
MODEL = 6
X = 8  # the model's slots start here
SLOTS = X + 44

# The 808 metallic bank's frequencies over its lowest one (205.3 Hz).
METAL = (1.0, 304.4 / 205.3, 369.6 / 205.3, 522.7 / 205.3, 540.0 / 205.3, 800.0 / 205.3)
COWBELL_RATIO = 800.0 / 540.0  # the 808 cowbell's two squares
SNARE_RATIO = 330.0 / 180.0  # the snare's second membrane mode (Synth Secrets, part 35)
RIM_RATIO = 3.6  # the rimshot's second resonator
DROP_SHAPE = 0.2  # pitch drop: an exponential aimed 20% past the end, so it lands on time
CLAP_SPACING = 0.010  # seconds between the clap's retriggers
CLAP_BURSTS = 3  # retriggers before the tail
CLAP_BURST_S = 0.0025  # each retrigger's decay time constant
CLICK_S = 0.0015  # the kick's click decay time constant
# What a hit costs the audio thread, as a share of one analog Synth voice (measured,
# with a margin: tests/test_sound_drums.py checks it). The metallic bank's 24 squares
# per sample make the hats and the cymbal the dearest. The voice budget counts drum
# voices at this weight.
COST = (0.05, 0.06, 0.06, 0.45, 0.05, 0.1, 0.12, 0.5)
# Makeup gains, so that a hit at velocity 1 and volume 1 peaks near: kick -6 dBFS,
# tom -7, snare and clap -8, rimshot and cowbell -9, hi-hat -12, cymbal -14.
MAKEUP = (0.45, 0.18, 1.27, 2.05, 0.42, 0.73, 0.47, 1.02)


@njit(**_JIT)
def t60(seconds, sr):
    """The per-sample factor of an exponential that falls 60 dB in ``seconds``."""
    return 10.0 ** (-3.0 / max(seconds * sr, 1.0))


@njit(**_JIT)
def ping(st, o, x, c, s, r):
    """One sample of a pinged resonator: ``z = r e^(i w) z + x``. Two slots.

    A complex one-pole, the impulse-excited resonant filter of a struck drum.
    ``c, s = cos(w), sin(w)`` for ``w = 2 pi f / sr``, and ``r`` the decay per sample
    (``t60``). An impulse of 1 rings as ``r**n sin(n w)``: a sine at ``f``, starting
    at 0 (no click), of amplitude 1. The phasor only rotates, so ``w`` may change
    every sample (a pitch sweep) without changing the level.

    Returns:
        The imaginary part (the sine-phase output).
    """
    zr = st[o]
    zi = st[o + 1]
    st[o] = r * (c * zr - s * zi) + x
    st[o + 1] = r * (s * zr + c * zi)
    return st[o + 1]


@njit(**_JIT)
def metal(st, o, dts, n):
    """The sum of ``n`` PolyBLEP squares, divided by ``n``. ``n`` slots (their phases).

    The 808's metallic source: square waves at inharmonic frequencies. ``dts`` holds
    each one's phase increment per sample, at the rate this runs at.
    """
    y = 0.0
    for k in range(n):
        t = st[o + k]
        dt = st[dts + k]
        w = 2.0 * dt  # corrections over four samples: fewer aliases
        # osc.pulse(t, w, 0.5), with the corrections only near the two edges (cheaper).
        if t < 0.5:
            y += 1.0
            if t < w:
                y += 2.0 * osc.poly_blep(t, w)
            elif t > 0.5 - w:
                y -= 2.0 * osc.poly_blep(t + 0.5, w)
        else:
            y -= 1.0
            if t > 1.0 - w:
                y += 2.0 * osc.poly_blep(t, w)
            elif t < 0.5 + w:
                y -= 2.0 * osc.poly_blep(t - 0.5, w)
        t += dt
        if t >= 1.0:
            t -= 1.0
        st[o + k] = t
    return y / n


@njit(**_JIT)
def _vary(st, o, amount):
    """``1 + amount * w`` for a fresh white-noise sample ``w``: per-hit variation."""
    return 1.0 + amount * osc.white(st, o + RNG)


@njit(**_JIT)
def _mode(st, o, freq, decay, sr):
    """Sets a pinged resonator's ``cos``, ``sin`` and decay at ``st[o:o + 3]``."""
    w = 2.0 * math.pi * min(freq, 0.45 * sr) / sr
    st[o] = math.cos(w)
    st[o + 1] = math.sin(w)
    st[o + 2] = t60(decay, sr)


@njit(**_JIT)
def _bp_gain(damping):
    """Normalises the SVF band-pass (peak gain ``Q = 1 / (2 R)``) to 1 at its centre."""
    return 2.0 * damping


@njit(**_JIT)
def start(
    st,
    o,
    model,
    sr,
    seed,
    clock,
    freq,
    velocity,
    decay,
    tone,
    snappy,
    click,
    drive,
    drop,
    drop_time,
    volume,
):
    """Starts a hit: clears the state and works out everything the hit needs.

    Args:
        st, o: State (``SLOTS`` slots).
        model: ``KICK`` .. ``CYMBAL``.
        sr: Sample rate, Hz.
        seed: Any integer; a new one per hit.
        clock: The stream's sample clock at the hit (``H_FRAMES``): the metallic
            oscillators run free, so their phases at a hit follow from it.
        freq: The drum's pitch, Hz (its ``tune``, or the pitch given to ``note_on``).
        velocity: 0 to 1: level and accent.
        decay, tone, snappy, click, drive, drop, drop_time: The drum's controls, as
            the classes in ``kiln.sound.drums`` document them.
        volume: The instrument's volume now.
    """
    for i in range(SLOTS):
        st[o + i] = 0.0
    osc.seed(st, o + RNG, seed)
    for _ in range(8):  # xorshift's first outputs from nearby seeds are alike: skip them
        osc.white(st, o + RNG)
    v = min(max(velocity, 0.0), 1.0)
    st[o + MODEL] = model
    st[o + VOL] = volume
    st[o + LEVEL] = 1.0
    st[o + GAIN] = v * MAKEUP[model] * _vary(st, o, 0.023)  # +-0.2 dB
    f = freq * _vary(st, o, 0.003)  # +-5 cents
    if model == HIHAT or model == CYMBAL:
        # Not the metal: a detuned bank shifts the phases of its high harmonics, which
        # alone swings a short hat's level by 2 dB.
        f = freq
    dec = decay * _vary(st, o, 0.03)
    accent = 2.0 ** (0.5 * (v - 1.0))  # bands move up to half an octave with velocity
    x = o + X
    if model == KICK or model == TOM:
        _start_ping_drum(st, x, sr, f, v, dec, tone, click, drive, drop, drop_time, model == TOM)
    elif model == SNARE:
        _start_snare(st, x, sr, f, v, dec, tone, snappy)
    elif model == CLAP:
        _start_clap(st, o, x, sr, f * accent, dec, tone)
    elif model == HIHAT or model == CYMBAL:
        _start_metal(st, x, sr, clock, f, dec, tone, accent, model == CYMBAL)
    elif model == RIMSHOT:
        _start_rimshot(st, x, sr, f, v, dec, tone, drive)
    elif model == COWBELL:
        _start_cowbell(st, o, x, sr, f, dec, tone, accent)


@njit(**_JIT)
def fade(st, o, samples):
    """Fades the hit out over ``samples`` (raised cosine): a choke, or the voice budget."""
    if st[o + FADE] == 0.0:
        st[o + FADE] = 1.0
        st[o + FADE_N] = max(samples, 1.0)


@njit(**_JIT)
def fading(st, o):
    return st[o + FADE] != 0.0


@njit(**_JIT)
def loudness(st, o):
    """How loud the hit is now at the output: envelope, gain and volume (full scale 1)."""
    return st[o + LEVEL] * st[o + GAIN] * st[o + VOL]


@njit(**_JIT)
def _out(st, o, y, vol_target, k):
    """The common output stage for one sample: gain, glided volume, fade-out."""
    vol = st[o + VOL] + k * (vol_target - st[o + VOL])
    st[o + VOL] = vol
    g = st[o + GAIN] * vol
    f = st[o + FADE]
    if f != 0.0:
        x = (f - 1.0) / st[o + FADE_N]
        if x >= 1.0:
            return 0.0
        g *= 0.5 + 0.5 * math.cos(math.pi * x)
        st[o + FADE] = f + 1.0
    return y * g


@njit(**_JIT)
def render(st, o, bus, n, vol_target, k):
    """Adds ``n`` samples of the hit to ``st[bus:]``; returns how loud it still is.

    Args:
        st, o: State.
        bus: Offset of the mix bus in ``st``.
        n: Samples.
        vol_target: The instrument's volume; the voice glides to it with coefficient ``k``.
        k: The control glide coefficient.

    Returns:
        The hit's amplitude now, full scale (its parts' envelopes summed: within a few
        dB of its peak level), 0 once a fade-out has ended. The voice stops when this
        falls below -90 dBFS.
    """
    model = int(st[o + MODEL])
    x = o + X
    if model == KICK or model == TOM:
        _render_ping_drum(st, o, x, bus, n, vol_target, k)
    elif model == SNARE:
        _render_snare(st, o, x, bus, n, vol_target, k)
    elif model == CLAP:
        _render_clap(st, o, x, bus, n, vol_target, k)
    elif model == HIHAT or model == CYMBAL:
        _render_metal(st, o, x, bus, n, vol_target, k, model == CYMBAL)
    elif model == RIMSHOT:
        _render_rimshot(st, o, x, bus, n, vol_target, k)
    elif model == COWBELL:
        _render_cowbell(st, o, x, bus, n, vol_target, k)
    if st[o + FADE] != 0.0 and st[o + FADE] - 1.0 >= st[o + FADE_N]:
        return 0.0
    return st[o + LEVEL] * st[o + GAIN] * max(st[o + VOL], vol_target)


# Kick and tom: one pinged resonator with a pitch drop, a click and (tom) some noise.
K_Z = 0  # resonator (2)
K_Q = 2  # pitch-drop progress, 1 down to 0
K_QD = 3  # its factor per sample
K_F = 4  # pitch, Hz
K_DROP = 5  # drop - 1
K_R = 6  # resonator decay per sample
K_ENV = 7  # resonator envelope
K_CLICK = 8  # click envelope
K_CLICK_D = 9
K_CLICK_AMT = 10
K_CLICK_LP = 11  # click low-pass state
K_CLICK_POLE = 12
K_DRIVE = 13  # drive gain (0: off)
K_SHAPE = 14  # tanh ADAA (2)
K_NOISE_AMT = 16
K_NOISE = 17  # noise envelope
K_NOISE_D = 18
K_NOISE_LP = 19
K_W = 20  # 2 pi / sr


@njit(**_JIT)
def _start_ping_drum(st, x, sr, f, v, decay, tone, click, drive, drop, drop_time, tom):
    st[x + K_Z] = 1.0  # the impulse
    st[x + K_Q] = 1.0
    if drop_time > 0.0:
        st[x + K_QD] = (DROP_SHAPE / (1.0 + DROP_SHAPE)) ** (1.0 / (drop_time * sr))
    st[x + K_F] = f
    # Accent: a harder hit sweeps from higher (the full drop at velocity 1).
    st[x + K_DROP] = (max(drop, 1.0) - 1.0) * (0.5 + 0.5 * v) if drop_time > 0.0 else 0.0
    st[x + K_R] = t60(decay, sr)
    st[x + K_ENV] = 1.0
    st[x + K_CLICK] = 1.0
    st[x + K_CLICK_D] = math.exp(-1.0 / (CLICK_S * sr))
    st[x + K_CLICK_AMT] = 1.5 * click * v  # accent: more click
    cut = 800.0 * 2.0 ** (4.0 * tone)  # 800 Hz to 12.8 kHz
    st[x + K_CLICK_POLE] = math.exp(-2.0 * math.pi * min(cut, 0.45 * sr) / sr)
    st[x + K_DRIVE] = 1.0 + 6.0 * drive * (0.5 + 0.5 * v) if drive > 0.0 else 0.0
    if tom:
        st[x + K_NOISE_AMT] = 0.25 * tone
        st[x + K_NOISE] = 1.0
        st[x + K_NOISE_D] = t60(0.4 * decay, sr)
    st[x + K_W] = 2.0 * math.pi / sr


@njit(**_JIT)
def _render_ping_drum(st, o, x, bus, n, vol_target, k):
    rho = DROP_SHAPE
    q = st[x + K_Q]
    qd = st[x + K_QD]
    f0 = st[x + K_F]
    drop = st[x + K_DROP]
    r = st[x + K_R]
    env = st[x + K_ENV]
    cl = st[x + K_CLICK]
    cld = st[x + K_CLICK_D]
    cla = st[x + K_CLICK_AMT]
    pole = st[x + K_CLICK_POLE]
    g = st[x + K_DRIVE]
    na = st[x + K_NOISE_AMT]
    ne = st[x + K_NOISE]
    nd = st[x + K_NOISE_D]
    w0 = st[x + K_W]
    for j in range(n):
        e = (1.0 + rho) * q - rho
        if e > 0.0:
            q *= qd
        else:
            e = 0.0
        w = w0 * f0 * (1.0 + drop * e)
        y = ping(st, x + K_Z, 0.0, math.cos(w), math.sin(w), r)
        env *= r
        if cla != 0.0 and cl > 1e-6:
            hit = cl * (0.5 + osc.white(st, o + RNG))  # the trigger pulse, rough-edged
            st[x + K_CLICK_LP] = (1.0 - pole) * hit + pole * st[x + K_CLICK_LP]
            y += cla * st[x + K_CLICK_LP]
            cl *= cld
        if na != 0.0:
            st[x + K_NOISE_LP] = 0.7 * st[x + K_NOISE_LP] + 0.3 * osc.white(st, o + RNG)
            y += na * ne * st[x + K_NOISE_LP]
            ne *= nd
        if g != 0.0:
            y = flt.tanh_adaa(st, x + K_SHAPE, g * y) / math.sqrt(g)
        st[bus + j] += _out(st, o, y, vol_target, k)
    st[x + K_Q] = q
    st[x + K_ENV] = env
    st[x + K_CLICK] = cl
    st[x + K_NOISE] = ne
    st[o + LEVEL] = env + ne * na
    flt.flush(st, x + K_Z, 2)
    flt.flush(st, x + K_CLICK_LP, 1)


# Snare: two pinged membrane modes and high-passed noise (the snappy wires).
S_Z1 = 0
S_Z2 = 2
S_C1 = 4
S_S1 = 5
S_R1 = 6
S_C2 = 7
S_S2 = 8
S_R2 = 9
S_ENV1 = 10
S_ENV2 = 11
S_AMP2 = 12
S_NOISE = 13
S_NOISE_D = 14
S_NOISE_AMT = 15
S_HP = 16  # SVF (2)
S_G = 18
S_DAMP = 19


@njit(**_JIT)
def _start_snare(st, x, sr, f, v, decay, tone, snappy):
    _mode(st, x + S_C1, f, decay, sr)
    _mode(st, x + S_C2, f * SNARE_RATIO, 0.7 * decay, sr)
    st[x + S_Z1] = 1.0
    st[x + S_Z2] = 1.0
    st[x + S_ENV1] = 1.0
    st[x + S_ENV2] = 1.0
    st[x + S_AMP2] = 0.3 + 0.5 * tone
    st[x + S_NOISE] = 1.0
    st[x + S_NOISE_D] = t60(max(1.5 * decay, 0.05), sr)
    st[x + S_NOISE_AMT] = 1.2 * snappy * (0.35 + 0.65 * v)  # accent: more wires
    st[x + S_G] = flt.prewarp(1200.0 * 2.0 ** (2.0 * tone), sr)  # 1.2 to 4.8 kHz
    st[x + S_DAMP] = flt.svf_damping(0.2)


@njit(**_JIT)
def _render_snare(st, o, x, bus, n, vol_target, k):
    e1 = st[x + S_ENV1]
    e2 = st[x + S_ENV2]
    r1 = st[x + S_R1]
    r2 = st[x + S_R2]
    a2 = st[x + S_AMP2]
    ne = st[x + S_NOISE]
    nd = st[x + S_NOISE_D]
    na = st[x + S_NOISE_AMT]
    g = st[x + S_G]
    damp = st[x + S_DAMP]
    for j in range(n):
        y = ping(st, x + S_Z1, 0.0, st[x + S_C1], st[x + S_S1], r1)
        y += a2 * ping(st, x + S_Z2, 0.0, st[x + S_C2], st[x + S_S2], r2)
        hiss = flt.svf_linear(st, x + S_HP, osc.white(st, o + RNG), g, damp, flt.HIGHPASS)
        y += na * ne * hiss
        e1 *= r1
        e2 *= r2
        ne *= nd
        st[bus + j] += _out(st, o, y, vol_target, k)
    st[x + S_ENV1] = e1
    st[x + S_ENV2] = e2
    st[x + S_NOISE] = ne
    st[o + LEVEL] = e1 + a2 * e2 + na * ne
    flt.flush(st, x + S_Z1, 4)
    flt.flush(st, x + S_HP, 2)


# Clap: band-passed noise, retriggered CLAP_BURSTS times, then a tail.
C_BP = 0  # SVF (2)
C_ENV = 2
C_BURST_D = 3
C_TAIL_D = 4
C_SPACING = 5  # samples between retriggers
C_T = 6  # samples since the hit
C_G = 7
C_DAMP = 8
C_TONE = 9
C_HP = 10  # one-pole state for the bright part


@njit(**_JIT)
def _start_clap(st, o, x, sr, f, decay, tone):
    st[x + C_ENV] = 1.0
    st[x + C_BURST_D] = math.exp(-1.0 / (CLAP_BURST_S * sr))
    st[x + C_TAIL_D] = t60(decay, sr)
    st[x + C_SPACING] = round(CLAP_SPACING * _vary(st, o, 0.04) * sr)  # 9.6 to 10.4 ms
    st[x + C_G] = flt.prewarp(f, sr)
    st[x + C_DAMP] = 0.3  # Q about 1.7
    st[x + C_TONE] = 0.15 * tone


@njit(**_JIT)
def _render_clap(st, o, x, bus, n, vol_target, k):
    env = st[x + C_ENV]
    t = st[x + C_T]
    sp = st[x + C_SPACING]
    g = st[x + C_G]
    damp = st[x + C_DAMP]
    bright = st[x + C_TONE]
    norm = _bp_gain(damp)
    for j in range(n):
        if t > 0.0 and t <= CLAP_BURSTS * sp and t % sp == 0.0:
            env = 1.0  # a retrigger; the last one starts the tail
        w = osc.white(st, o + RNG)
        y = norm * flt.svf_linear(st, x + C_BP, w, g, damp, flt.BANDPASS)
        hp = w - st[x + C_HP]
        st[x + C_HP] = w
        y = (y + bright * 0.5 * hp) * env
        env *= st[x + C_BURST_D] if t < CLAP_BURSTS * sp else st[x + C_TAIL_D]
        t += 1.0
        st[bus + j] += _out(st, o, y, vol_target, k)
    st[x + C_ENV] = env
    st[x + C_T] = t
    st[o + LEVEL] = 1.0 if t <= CLAP_BURSTS * sp else env
    flt.flush(st, x + C_BP, 2)


# Hi-hat and cymbal: the six-square bank at 4x, decimated to 2x, band-passed and enveloped,
# decimated again, high-passed.
M_PH = 0  # phases (6)
M_DT = 6  # phase increments at 4x (6)
M_BP = 12  # SVF (2): the hat's band, the cymbal's low band
M_BP2 = 14  # SVF (2): the cymbal's high band
M_DEC = 16  # half-band 2x to 1x (8)
M_ENV = 24  # envelope of the band at M_BP
M_ENV2 = 25  # envelope of the band at M_BP2
M_D = 26  # their factors per 2x sample
M_D2 = 27
M_G = 28  # band-pass gains at 2x
M_G2 = 29
M_DAMP = 30
M_HP = 31  # SVF (2) at 1x
M_HP_G = 33
M_MIX = 34  # the cymbal's high-band share
M_DEC4 = 35  # half-band 4x to 2x (6), after the bank


@njit(**_JIT)
def _start_metal(st, x, sr, clock, f, decay, tone, accent, cymbal):
    sr2 = 2.0 * sr
    for i in range(6):
        fi = min(f * METAL[i], 0.2 * sr2)
        # Free-running oscillators, as on the 808: each one's phase at the hit is where
        # it has got to on the stream clock, so no two hits start the bank alike.
        t = fi * clock / sr + 0.618034 * i
        st[x + M_PH + i] = t - math.floor(t)
        st[x + M_DT + i] = fi / (2.0 * sr2)  # at 4x
    st[x + M_ENV] = 1.0
    st[x + M_ENV2] = 1.0
    st[x + M_DAMP] = 0.5  # Q 1
    bright = 2.0 ** (tone - 0.5)
    if cymbal:
        st[x + M_D] = t60(0.35 * decay, sr2)  # the low band dies first
        st[x + M_D2] = t60(decay, sr2)
        st[x + M_G] = flt.prewarp(3500.0 * bright * accent, sr2)
        st[x + M_G2] = flt.prewarp(8500.0 * bright * accent, sr2)
        st[x + M_HP_G] = flt.prewarp(2500.0 * bright, sr)
        st[x + M_MIX] = 0.3 + 0.6 * tone
    else:
        st[x + M_D] = t60(decay, sr2)
        st[x + M_G] = flt.prewarp(9000.0 * bright * accent, sr2)
        st[x + M_HP_G] = flt.prewarp(7000.0 * bright, sr)


@njit(**_JIT)
def _render_metal(st, o, x, bus, n, vol_target, k, cymbal):
    damp = st[x + M_DAMP]
    norm = _bp_gain(damp)
    env = st[x + M_ENV]
    env2 = st[x + M_ENV2]
    d = st[x + M_D]
    d2 = st[x + M_D2]
    g = st[x + M_G]
    g2 = st[x + M_G2]
    mix = st[x + M_MIX]
    hp_damp = flt.svf_damping(0.0)
    for j in range(n):
        y0 = 0.0
        y1 = 0.0
        for h in range(2):
            a = metal(st, x + M_PH, x + M_DT, 6)
            b = metal(st, x + M_PH, x + M_DT, 6)
            m = flt.halfband_down(st, x + M_DEC4, a, b, flt.HALFBAND_4X_EVEN, flt.HALFBAND_4X_ODD)
            y = norm * env * flt.svf_linear(st, x + M_BP, m, g, damp, flt.BANDPASS)
            env *= d
            if cymbal:
                y *= 1.0 - mix
                y += mix * norm * env2 * flt.svf_linear(st, x + M_BP2, m, g2, damp, flt.BANDPASS)
                env2 *= d2
            if h == 0:
                y0 = y
            else:
                y1 = y
        y = flt.halfband_down(st, x + M_DEC, y0, y1, flt.HALFBAND_EVEN, flt.HALFBAND_ODD)
        y = flt.svf_linear(st, x + M_HP, y, st[x + M_HP_G], hp_damp, flt.HIGHPASS)
        st[bus + j] += _out(st, o, y, vol_target, k)
    st[x + M_ENV] = env
    st[x + M_ENV2] = env2
    st[o + LEVEL] = env * (1.0 - mix) + env2 * mix if cymbal else env
    flt.flush(st, x + M_BP, 4)
    flt.flush(st, x + M_DEC, 8)
    flt.flush(st, x + M_HP, 2)
    flt.flush(st, x + M_DEC4, 6)


# Rimshot: two short pinged resonators, a click of noise, a high-pass and drive.
R_Z1 = 0
R_Z2 = 2
R_C1 = 4
R_S1 = 5
R_R1 = 6
R_C2 = 7
R_S2 = 8
R_R2 = 9
R_ENV = 10
R_CLICK = 11
R_HP = 12  # SVF (2)
R_HP_G = 14
R_DRIVE = 15
R_SHAPE = 16  # tanh ADAA (2)
R_AMP2 = 18


@njit(**_JIT)
def _start_rimshot(st, x, sr, f, v, decay, tone, drive):
    _mode(st, x + R_C1, f, decay, sr)
    _mode(st, x + R_C2, f * RIM_RATIO, 0.6 * decay, sr)
    st[x + R_Z1] = 1.0
    st[x + R_Z2] = 1.0
    st[x + R_ENV] = 1.0
    st[x + R_CLICK] = v  # accent: a harder click
    st[x + R_HP_G] = flt.prewarp(250.0, sr)
    st[x + R_DRIVE] = 1.0 + 8.0 * drive * (0.3 + 0.7 * v)  # accent: harder drive
    st[x + R_AMP2] = (0.4 + 0.6 * tone) * (0.4 + 0.6 * v)  # accent: more of the crack


@njit(**_JIT)
def _render_rimshot(st, o, x, bus, n, vol_target, k):
    r1 = st[x + R_R1]
    r2 = st[x + R_R2]
    env = st[x + R_ENV]
    cl = st[x + R_CLICK]
    g = st[x + R_DRIVE]
    a2 = st[x + R_AMP2]
    norm = 1.0 / math.sqrt(g)
    cl_amt = 0.8
    hp_damp = flt.svf_damping(0.0)
    for j in range(n):
        y = ping(st, x + R_Z1, 0.0, st[x + R_C1], st[x + R_S1], r1)
        y += a2 * ping(st, x + R_Z2, 0.0, st[x + R_C2], st[x + R_S2], r2)
        y += cl_amt * cl * osc.white(st, o + RNG)
        cl *= 0.9
        env *= r1
        y = flt.svf_linear(st, x + R_HP, y, st[x + R_HP_G], hp_damp, flt.HIGHPASS)
        y = norm * flt.tanh_adaa(st, x + R_SHAPE, g * y)
        st[bus + j] += _out(st, o, y, vol_target, k)
    st[x + R_ENV] = env
    st[x + R_CLICK] = cl
    st[o + LEVEL] = env
    flt.flush(st, x + R_Z1, 4)
    flt.flush(st, x + R_HP, 2)


# Cowbell: two squares at 2x, band-passed, a two-stage envelope, decimated.
B_PH = 0  # phases (2)
B_DT = 2  # increments at 2x (2)
B_BP = 4  # SVF (2)
B_DEC = 6  # half-band (8)
B_FAST = 14  # the short strike
B_SLOW = 15  # the ring
B_FAST_D = 16
B_SLOW_D = 17
B_G = 18
B_DAMP = 19


@njit(**_JIT)
def _start_cowbell(st, o, x, sr, f, decay, tone, accent):
    sr2 = 2.0 * sr
    st[x + B_PH] = 0.5 + 0.5 * osc.white(st, o + RNG)
    st[x + B_PH + 1] = 0.5 + 0.5 * osc.white(st, o + RNG)
    st[x + B_DT] = min(f, 0.2 * sr2) / sr2
    st[x + B_DT + 1] = min(f * COWBELL_RATIO, 0.2 * sr2) / sr2
    st[x + B_FAST] = 1.0
    st[x + B_SLOW] = 1.0
    st[x + B_FAST_D] = t60(0.06, sr2)
    st[x + B_SLOW_D] = t60(decay, sr2)
    st[x + B_G] = flt.prewarp(f * 2.0 ** (1.0 + tone) * accent, sr2)
    st[x + B_DAMP] = 0.4


@njit(**_JIT)
def _render_cowbell(st, o, x, bus, n, vol_target, k):
    fast = st[x + B_FAST]
    slow = st[x + B_SLOW]
    fd = st[x + B_FAST_D]
    sd = st[x + B_SLOW_D]
    g = st[x + B_G]
    damp = st[x + B_DAMP]
    norm = _bp_gain(damp)
    for j in range(n):
        y0 = 0.0
        y1 = 0.0
        for h in range(2):
            m = metal(st, x + B_PH, x + B_DT, 2)
            y = (
                norm
                * (0.6 * fast + 0.4 * slow)
                * flt.svf_linear(st, x + B_BP, m, g, damp, flt.BANDPASS)
            )
            fast *= fd
            slow *= sd
            if h == 0:
                y0 = y
            else:
                y1 = y
        y = flt.halfband_down(st, x + B_DEC, y0, y1, flt.HALFBAND_EVEN, flt.HALFBAND_ODD)
        st[bus + j] += _out(st, o, y, vol_target, k)
    st[x + B_FAST] = fast
    st[x + B_SLOW] = slow
    st[o + LEVEL] = 0.6 * fast + 0.4 * slow
    flt.flush(st, x + B_BP, 2)
    flt.flush(st, x + B_DEC, 8)
