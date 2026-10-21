"""Sound matching: offline renders of a Synth patch, and a loss between two sounds.

Private for now (not exported from ``kiln.sound``). ``render`` plays one note of a
settings dict through the real-time kernel offline (``kiln.sound.offline.render``), with
no audio device; ``Renderer`` does the same for many settings dicts in a row, keeping one
Synth. ``loss`` compares two sounds by what is heard, not by their waveforms: a
multi-resolution log-mel spectrogram distance plus a loudness-envelope term, so two
renders that differ only in phase (a free-running oscillator's start, noise) or in gain
score low. ``features`` and ``distance`` split it, for a target compared many times.

    audio = render({"cutoff": 800.0, "chorus": "I"}, 48, 2.0, gate=1.5, model="sfc60")
    distance = loss(audio, target, 48000)
"""

from collections.abc import Iterable
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from kiln.sound import _shared, offline
from kiln.sound._shared import B_GEN, BUS_OFF, BUS_W, H_BUFFER, H_FRAMES, H_SR

# The STFT sizes of the loss and the mel bands at each: few bands at a short FFT, whose
# low bins are too coarse for many.
RESOLUTIONS = ((256, 32), (1024, 64), (4096, 128))
# Every resolution's mel power is averaged over this many samples (a moving average of
# frames) before its log: a window shorter than a pitch period sees the waveform's phase,
# and two renders differing only in phase must score low. Measured on sfc60 saws (C2-C4):
# the seed-to-seed floor falls 2-5x, a 1-semitone cutoff move stays as visible.
POOL_SPAN = 2048
# The loudness envelope's frame, samples, Hann-weighted (about 500 samples wide in
# effect): short, so attacks of tens of ms show (the pooled spectra smear anything under
# ``POOL_SPAN``). Measured on sfc60 C3 renders (2026-10-19): a flat 512-sample frame sees
# the pitch period (seed-to-seed 0.11); this one 0.006, attacks as visible.
ENVELOPE_FRAME = 1024
# The envelope term is the smaller, and attacks live in a few of its frames: weighted up
# so a 40 ms attack against 5 ms scores over the seed-to-seed floor.
LOUDNESS_WEIGHT = 4.0
# The range below each sound's peak that counts, dB (per resolution, so the FFT size's
# window energy cancels): quieter is the floor, so a release tail fading into it, or the
# noise floor, does not dominate the distance.
TOP_DB = 80.0
# The loudness envelope's range, dB. Each frame's difference is weighted by the louder
# sound's amplitude there: a release tail is heard for its first few tens of dB, and a
# log tail followed down evenly weighs a release far over everything else (0.15 s
# against 0.2 s scored 0.19, a 5 ms against 80 ms attack 0.05; weighted, 0.04 and 0.07).
ENVELOPE_DB = 40.0
_TINY = 1e-30


def _model_pins(model: str | None) -> dict:
    """The pins of a SynthPanel model (a faceplate replica of a Juno takes the Juno's)."""
    if model is None:
        return {}
    from kiln.gui import faceplate_layouts, synth_layouts

    if model in faceplate_layouts.FACEPLATES:
        return dict(synth_layouts.JUNO["pins"])
    if model not in synth_layouts.LAYOUTS:
        known = ", ".join(map(repr, [*synth_layouts.LAYOUTS, *faceplate_layouts.FACEPLATES]))
        raise ValueError(f"model is one of {known}; got {model!r}")
    return dict(synth_layouts.LAYOUTS[model].get("pins", {}))


class Renderer:
    """One Synth, rendered offline note by note: many settings dicts without rebuilding it.

    The Synth is made once, with a model's pins applied; each ``render`` restores those
    base settings, applies its own, and plays one note from silence at sample 0. Two
    renders with the same arguments are bit-identical. Only one Renderer (or other
    instrument) should sound at a time: the offline engine mixes every live instrument.

    Args:
        model: A ``SynthPanel`` model whose pins to apply ("sfc60", "juno", ...), or None
            for a Synth at its defaults.
        sr: The sample rate expected, Hz; the offline engine's (48000 unless a stream
            chose another).

    Raises:
        ValueError: An unknown model, or ``sr`` is not the engine's sample rate.
    """

    def __init__(self, model: str | None = None, sr: int = 48000) -> None:
        import kiln
        from kiln.gui import synth_layouts

        engine_sr = int(_shared.block[H_SR])
        if int(sr) != engine_sr:
            raise ValueError(f"the offline engine runs at {engine_sr} Hz; got sr={sr}")
        self.sr = engine_sr
        offline._reset(collect=True)
        self.synth = kiln.Synth()
        for name, value in _model_pins(model).items():
            setattr(self.synth, name, value)
        self._controls = self.synth._controls()
        start = _shared.param(self.synth._slot, 0)
        self._row = slice(start, start + _shared.PARAM_W)
        self._base = _shared.block[self._row].copy()  # pins applied: what each render starts from
        self._choruses = {
            mode: kiln.Chorus(**kwargs) for mode, kwargs in synth_layouts.CHORUS.items()
        }

    def render(
        self, settings: dict, note: int, seconds: float, *, gate: float, seed: int = 0
    ) -> np.ndarray:
        """One note of ``settings``, held ``gate`` seconds, as ``(frames, channels)`` float32.

        Args:
            settings: ``{control: value}`` for the Synth's controls (as ``control_change``
                takes them), plus ``"polyphony"`` and ``"chorus"`` ("off", "I", "II" or
                "I+II": the Juno-60's modes). Controls not given keep the base settings.
            note: MIDI note number (69 is A4, 440 Hz).
            seconds: Length of the render, release included.
            gate: How long the note is held, seconds (at most ``seconds``).
            seed: Picks the random numbers (oscillator start phases, drift, noise): the
                same seed is the same sound.

        Raises:
            ValueError: An unknown setting or chorus mode.
        """
        block = _shared.block
        offline._reset(collect=False)
        block[self._row] = self._base
        # The bus's pan glides toward its target from where the last render left it:
        # mark the slot new, so the first buffer snaps to this render's pan.
        block[BUS_OFF + self.synth._slot * BUS_W + B_GEN] = -1.0
        chorus = "off"
        for name, value in settings.items():
            if name == "chorus":
                chorus = value
            elif name in ("note", "f0"):  # ``analyse``'s pitch: the ``note`` argument has it
                continue
            elif name == "polyphony":
                self.synth.polyphony = value
            elif name in self._controls:
                self.synth.control_change(name, value)
            else:
                raise ValueError(f"unknown setting {name!r}")
        if chorus == "off":
            self.synth.fx = []
        elif chorus in self._choruses:
            self.synth.fx = [self._choruses[chorus]]
        else:
            raise ValueError(f"chorus is 'off' or one of {sorted(self._choruses)}; got {chorus!r}")
        # The voices seed their generators from the sample clock at note-on: start it at
        # a whole number of buffers per seed, as if that much silence had been rendered.
        block[H_FRAMES] = float(seed) * block[H_BUFFER]
        gate = min(max(float(gate), 0.0), float(seconds))
        self.synth.note_on(440.0 * 2.0 ** ((note - 69) / 12.0))
        head = offline.render(gate)
        self.synth.note_off()
        tail = offline.render(float(seconds) - gate)
        return np.concatenate([head, tail])

    def render_many(
        self, settings: Iterable[dict], note: int, seconds: float, *, gate: float, seed: int = 0
    ) -> np.ndarray:
        """``render`` for each settings dict: a ``(count, frames, channels)`` float32 array."""
        return np.stack([self.render(s, note, seconds, gate=gate, seed=seed) for s in settings])


def render(
    settings: dict,
    note: int,
    seconds: float,
    *,
    gate: float,
    sr: int = 48000,
    seed: int = 0,
    model: str | None = None,
) -> np.ndarray:
    """One note of a Synth patch, rendered offline: ``(frames, channels)`` float32.

    Builds a Synth (with ``model``'s pins, e.g. "sfc60"), applies ``settings``, plays
    MIDI ``note`` held for ``gate`` seconds and renders ``seconds`` in all. For many
    renders, keep a ``Renderer``. See ``Renderer.render`` for the arguments.
    """
    return Renderer(model, sr).render(settings, note, seconds, gate=gate, seed=seed)


# --- The loss ---------------------------------------------------------------------------


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


@lru_cache(maxsize=16)
def _mel_bank(n_fft: int, n_mels: int, sr: int) -> np.ndarray:
    """``(n_mels, n_fft // 2 + 1)`` triangular mel filters, 20 Hz to Nyquist, unit area."""
    edges_mel = np.linspace(_hz_to_mel(20.0), _hz_to_mel(sr / 2.0), n_mels + 2)
    edges = 700.0 * (10.0 ** (edges_mel / 2595.0) - 1.0)
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    low, mid, high = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rise = (bins - low) / (mid - low)
    fall = (high - bins) / (high - mid)
    bank = np.maximum(0.0, np.minimum(rise, fall))
    area = bank.sum(axis=1, keepdims=True)
    return bank / np.where(area > 0.0, area, 1.0)


def _frames(x: np.ndarray, size: int, hop: int) -> np.ndarray:
    """``(frames, size)`` windows of 1-D ``x``, zero-padded so every sample is in one."""
    n = max(len(x), size)
    count = 1 + -(-(n - size) // hop)
    padded = np.zeros((count - 1) * hop + size)
    padded[: len(x)] = x
    return np.lib.stride_tricks.sliding_window_view(padded, size)[::hop]


def _log_mel(x: np.ndarray, n_fft: int, n_mels: int, sr: int) -> np.ndarray:
    frames = _frames(x, n_fft, n_fft // 4) * np.hanning(n_fft)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    mel = power @ _mel_bank(n_fft, n_mels, sr).T
    pool = min(max(1, POOL_SPAN // (n_fft // 4)), len(mel))
    if pool > 1:  # a moving average over ``pool`` frames
        sums = np.cumsum(np.vstack([np.zeros((1, n_mels)), mel]), axis=0)
        mel = (sums[pool:] - sums[:-pool]) / pool
    return np.log10(mel + _TINY)


@lru_cache(maxsize=4)
def _hann(n: int) -> np.ndarray:
    w = np.hanning(n)
    return w / w.sum()


def _log_rms(x: np.ndarray) -> np.ndarray:
    frames = _frames(x, ENVELOPE_FRAME, ENVELOPE_FRAME // 4)
    return np.log10(frames**2 @ _hann(ENVELOPE_FRAME) + _TINY)


def _channels(x: np.ndarray) -> np.ndarray:
    """``x`` as ``(channels, frames)`` float64."""
    x = np.asarray(x, dtype=np.float64)
    return (x[:, None] if x.ndim == 1 else x).T


class Features(NamedTuple):
    """What ``distance`` compares, from ``features``: logs (base 10) of power, per channel,
    each relative to its own peak (0 at the peak, unclamped)."""

    spectra: tuple[np.ndarray, ...]  # per resolution: (channels, frames, mels)
    loudness: np.ndarray  # (channels, frames): ENVELOPE_FRAME-sample frames


def features(x: np.ndarray, sr: int) -> Features:
    """The features of a sound ``(frames,)`` or ``(frames, channels)`` for ``distance``.

    For a fit, compute the target's once and compare every candidate's against them.
    """
    chans = _channels(x)

    def peak_relative(v: np.ndarray) -> np.ndarray:
        return v - v.max()

    spectra = tuple(
        peak_relative(np.stack([_log_mel(c, size, mels, sr) for c in chans]))
        for size, mels in RESOLUTIONS
    )
    return Features(spectra, peak_relative(np.stack([_log_rms(c) for c in chans])))


def _align(a: np.ndarray, b: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """``a`` and ``b`` broadcast over channels and padded with ``floor`` along frames."""
    n = max(a.shape[1], b.shape[1])

    def pad(v: np.ndarray) -> np.ndarray:
        width = [(0, 0)] * v.ndim
        width[1] = (0, n - v.shape[1])
        return np.pad(v, width, constant_values=floor)

    pa, pb = np.broadcast_arrays(pad(a), pad(b))
    return pa, pb


def distance(fa: Features, fb: Features) -> float:
    """How different two sounds are to the ear, from their ``features``: 0 for the same.

    The overall gain is fitted first (the median, over the frames both sounds have
    within ``ENVELOPE_DB`` of their peaks, of their loudness difference, removed from
    ``fb``), so a quieter copy scores as the same sound. Then: the mean absolute
    difference of the pooled log-mel spectra at each FFT size (averaged), floored
    ``TOP_DB`` under the peak, plus ``LOUDNESS_WEIGHT`` times that of the loudness
    envelopes, floored ``ENVELOPE_DB`` under the peak and weighted per frame by the
    louder sound's amplitude. Logs are base 10 (1.0 is 10 dB).
    The shorter sound is padded with silence; mono against stereo compares the mono with
    each channel.
    """
    env_floor = -ENVELOPE_DB / 10.0
    la, lb = _align(fa.loudness, fb.loudness, -np.inf)
    both = (la > env_floor) & (lb > env_floor)
    gain = float(np.median(la[both] - lb[both])) if both.any() else 0.0
    floor = -TOP_DB / 10.0
    spectral = np.mean(
        [
            np.mean(np.abs(np.maximum(sa, floor) - np.maximum(sb + gain, floor)))
            for sa, sb in (_align(a, b, floor) for a, b in zip(fa.spectra, fb.spectra, strict=True))
        ]
    )
    ea, eb = np.maximum(la, env_floor), np.maximum(lb + gain, env_floor)
    weight = 10.0 ** (0.5 * np.maximum(ea, eb))  # the louder one's amplitude
    loudness = np.sum(weight * np.abs(ea - eb)) / np.sum(weight)
    return float(spectral) + LOUDNESS_WEIGHT * float(loudness)


def loss(a: np.ndarray, b: np.ndarray, sr: int) -> float:
    """How different two sounds are to the ear: ``distance(features(a), features(b))``.

    Phase-insensitive (spectra pooled over ``POOL_SPAN`` samples) and gain-insensitive
    (each sound against its own peak, then an overall gain fitted); see ``distance``.

    Args:
        a: A sound, ``(frames,)`` or ``(frames, channels)``.
        b: Another, the same way.
        sr: Their sample rate, Hz.
    """
    return distance(features(a, sr), features(b, sr))


# --- The analysis: a first guess of the settings from one held note ----------------------

_ENV_HOP = 0.001  # the loudness envelope's step, s
# Constants measured on the sfc60 model (renders of known settings, 2026-10-19): the
# envelope's own times against what the loudness curve shows. The Juno envelope is
# exponential: its time ``T`` is when the level has fallen to 1 % (release), has come to
# within a half of its target after ``0.233 T`` (decay: on the 50 ms loudness, whose
# smoothing hides a chorus's swing; the median of 8 patches, 2026-10-19) or has reached
# 90 % after ``0.76 T`` (attack).
_ATTACK_90 = 0.76
_DECAY_HALF = 0.233
_RELEASE_50_TO_1PC = 0.83
_CHORUS_RATES = {"I": 0.5, "II": 0.8, "I+II": 8.0}


def _mono(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(mono, left, right)`` of a ``(frames,)`` or ``(frames, channels)`` sound, float64."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    left, right = x[:, 0], x[:, -1]
    return 0.5 * (left + right), left, right


def _peak_envelope(x: np.ndarray, sr: int, window: float) -> np.ndarray:
    """Rolling max of ``|x|`` over ``window`` seconds, sampled every ``_ENV_HOP`` s."""
    hop = max(1, int(_ENV_HOP * sr))
    blocks = np.abs(x[: len(x) // hop * hop]).reshape(-1, hop).max(axis=1)
    span = max(1, int(round(window / _ENV_HOP)))
    padded = np.concatenate([blocks, np.zeros(span - 1)])
    return np.lib.stride_tricks.sliding_window_view(padded, span).max(axis=1)


def _peak_envelope_fine(x: np.ndarray, span: int) -> np.ndarray:
    """Per-sample rolling max of ``|x|`` over the ``span`` samples ending at each."""
    padded = np.concatenate([np.zeros(span - 1), np.abs(x)])
    return np.lib.stride_tricks.sliding_window_view(padded, span).max(axis=1)


def _rms_envelope(left: np.ndarray, right: np.ndarray, sr: int, window: float) -> np.ndarray:
    """RMS over ``window`` seconds of both channels together, every ``_ENV_HOP`` s.

    Energy summed over the channels is steadier than the mono sum, which a chorus makes
    beat.
    """
    hop = max(1, int(_ENV_HOP * sr))
    power = 0.5 * (left**2 + right**2)
    blocks = power[: len(power) // hop * hop].reshape(-1, hop).mean(axis=1)
    if len(blocks) == 0:  # shorter than one step: no envelope
        return blocks
    span = max(1, int(round(window / _ENV_HOP)))
    csum = np.concatenate([[0.0], np.cumsum(blocks)])
    padded = np.concatenate([csum, np.full(span, csum[-1])])
    ahead = np.sqrt(
        np.maximum((padded[span : span + len(blocks)] - padded[: len(blocks)]) / span, 0)
    )
    shift = span // 2  # centre the window on each step
    return np.concatenate([np.full(shift, ahead[0]), ahead[: len(ahead) - shift]])


def _period(x: np.ndarray, sr: int, low: float = 30.0, high: float = 2000.0) -> float:
    """The fundamental frequency of ``x`` in Hz: YIN's cumulative-mean-normalised difference.

    The first lag whose normalised difference is below 0.15 and a local minimum (the
    absolute-threshold step of YIN), else the global minimum; refined by a parabola.
    """
    n = min(len(x), int(0.25 * sr))
    seg = x[len(x) // 2 - n // 2 :][:n] if len(x) > n else x
    lags = int(sr / low)
    size = len(seg) - lags
    if size < lags:
        raise ValueError("the recording is too short for a pitch")
    fft = 1 << (2 * len(seg) - 1).bit_length()
    acf = np.fft.irfft(np.conj(np.fft.rfft(seg[:size], fft)) * np.fft.rfft(seg, fft), fft)
    acf = acf[: lags + 1]
    energy = np.concatenate([[0.0], np.cumsum(seg**2)])
    # d(tau) = sum_{j<size} (x_j - x_{j+tau})^2
    first = energy[size]
    d = first + (energy[np.arange(lags + 1) + size] - energy[np.arange(lags + 1)]) - 2 * acf
    d[0] = 0.0
    cmnd = np.ones(lags + 1)
    run = np.cumsum(d[1:])
    cmnd[1:] = d[1:] * np.arange(1, lags + 1) / np.maximum(run, 1e-30)
    lo = max(2, int(sr / high))
    tau = 0
    for t in range(lo, lags):
        if cmnd[t] < 0.15:
            while t + 1 < lags and cmnd[t + 1] < cmnd[t]:
                t += 1
            tau = t
            break
    if tau == 0:
        tau = lo + int(np.argmin(cmnd[lo:lags]))
    if 1 <= tau < lags:
        a, b, c = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
        denom = a - 2 * b + c
        if denom > 0:
            tau = tau + float(np.clip(0.5 * (a - c) / denom, -1.0, 1.0))
    return sr / tau


def _harmonics(x: np.ndarray, sr: int, f: float, count: int) -> tuple[np.ndarray, float]:
    """Amplitudes of harmonics 1..count of ``f`` in ``x``, and ``f`` refined from them.

    A Hann-windowed, zero-padded FFT; each harmonic is the peak within +-1.5 % of ``k f``
    (a chorus or drift moves the partials a little). The refined fundamental is the
    amplitude-weighted mean of ``peak_k / k`` over the first six harmonics.
    """
    fft = 1 << (len(x) * 4 - 1).bit_length()
    mag = np.abs(np.fft.rfft(x * np.hanning(len(x)), fft)) * 2.0 / np.sum(np.hanning(len(x)))
    hz = sr / fft
    amps = np.zeros(count)
    freqs = np.zeros(count)
    for k in range(1, count + 1):
        centre = k * f
        if centre * 1.015 >= sr / 2:
            break
        lo, hi = int(centre * 0.985 / hz), int(centre * 1.015 / hz) + 1
        i = lo + int(np.argmax(mag[lo:hi]))
        amps[k - 1], freqs[k - 1] = mag[i], i * hz
    w = amps[:6]
    refined = float(np.sum(w * freqs[:6] / np.arange(1, 7)) / max(np.sum(w), 1e-30))
    return amps, refined


def _filter_gain(freq: np.ndarray, cutoff: float) -> np.ndarray:
    """A 4-pole low-pass's magnitude: ``(1 + (f / cutoff)^2)^-2``."""
    return (1.0 + (freq / cutoff) ** 2) ** -2


def _wave_columns(k: np.ndarray, width: float, octave_down: bool) -> np.ndarray:
    """Harmonic magnitudes (rows ``k``) of a saw, a pulse of duty ``width`` and, if
    ``octave_down``, a square one octave below, for unit-height waves: ``(len(k), 3)``.

    With ``octave_down``, ``k`` counts harmonics of the sub, so the saw and the pulse sit
    on the even ones (harmonic ``k / 2`` of themselves) and the sub on the odd ones.
    """
    kk = np.where(octave_down, k / 2.0, k) if octave_down else k.astype(float)
    mask = (k % 2 == 0) if octave_down else np.ones(len(k), bool)
    saw = np.where(mask, 2.0 / (np.pi * kk), 0.0)
    pulse = np.where(mask, 4.0 / (np.pi * kk) * np.abs(np.sin(np.pi * kk * width)), 0.0)
    sub = np.where(k % 2 == 1, 4.0 / (np.pi * k), 0.0) if octave_down else np.zeros(len(k))
    return np.stack([saw, pulse, sub], axis=1)


def _nnls3(cols: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Non-negative least squares for at most three columns: the best of all subsets."""
    best, best_err = np.zeros(cols.shape[1]), float(np.sum(y**2))
    for mask in range(1, 1 << cols.shape[1]):
        idx = [i for i in range(cols.shape[1]) if mask >> i & 1]
        if not cols[:, idx].any(axis=0).all():
            continue
        sol = np.linalg.lstsq(cols[:, idx], y, rcond=None)[0]
        if (sol < 0).any():
            continue
        err = float(np.sum((cols[:, idx] @ sol - y) ** 2))
        if err < best_err:
            best, best_err = np.zeros(cols.shape[1]), err
            best[idx] = sol
    return best


def _fit_waveform(amps: np.ndarray, base: float, octaves: tuple = (False, True)) -> dict:
    """Fit harmonic amplitudes to ``filter x (saw, pulse of width d, sub)`` by a grid.

    Searches the cutoff (log grid), the pulse width (0.5-0.95: the sfc60's DCO folds
    narrower ones onto it), and whether the lowest harmonic is a sub (then ``base`` is
    the sub's frequency); non-negative least squares gives the saw, pulse and sub
    heights, and the grid point with the smallest log-amplitude error wins.
    """
    k = np.arange(1, len(amps) + 1)
    use = amps > amps.max() * 1e-3
    target = np.log(amps[use] + 1e-9)
    best: dict = {"error": np.inf}
    for octave_down in octaves:
        for cutoff in np.geomspace(100.0, 20000.0, 48):
            gain = _filter_gain(k * base, cutoff)[use]
            for width in (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
                cols = _wave_columns(k, width, octave_down)[use] * gain[:, None]
                coef = _nnls3(cols, amps[use])
                model = cols @ coef
                error = float(np.mean((target - np.log(model + 1e-9)) ** 2))
                if error < best["error"]:
                    best = {
                        "error": error,
                        "sub_octave": octave_down,
                        "cutoff": float(cutoff),
                        "width": width,
                        "saw": coef[0],
                        "pulse": coef[1],
                        "sub": coef[2],
                    }
    return best


def _chorus_mode(left: np.ndarray, right: np.ndarray, sr: int) -> str:
    """Off, I, II or I+II from how the two channels drift apart.

    Without a chorus the channels are the same (correlation 1). With one, the delay of
    each channel sweeps at the chorus's rate, so the correlation of short windows of left
    and right rises and falls at that rate: 0.5 Hz (I), 0.8 Hz (II) or 8 Hz (I+II, which
    also leaves the channels correlated, its depth being shallow).
    """
    if np.corrcoef(left, right)[0, 1] > 0.9995 and np.max(np.abs(left - right)) < 1e-3 * max(
        np.max(np.abs(left)), 1e-12
    ):
        return "off"
    win, hop = int(0.05 * sr), int(0.01 * sr)
    starts = np.arange(0, len(left) - win, hop)
    corr = np.array(
        [np.corrcoef(left[s : s + win], right[s : s + win])[0, 1] for s in starts], dtype=float
    )
    corr = np.nan_to_num(corr)
    series = (corr - corr.mean()) * np.hanning(len(corr))
    fft = 1 << (len(series) * 16 - 1).bit_length()
    spec = np.abs(np.fft.rfft(series, fft))
    freq = np.fft.rfftfreq(fft, hop / sr)
    slow = (freq > 0.25) & (freq < 3.0)
    fast = (freq > 5.0) & (freq < 12.0)
    if spec[fast].max() > 2.0 * spec[slow].max():
        return "I+II"
    rate = float(freq[slow][np.argmax(spec[slow])])
    return "I" if abs(rate - 0.5) < abs(rate - 0.8) else "II"


def _time_to(env: np.ndarray, start: int, level: float, below: bool) -> float:
    """Seconds from ``start`` until ``env`` first goes below (or above) ``level``."""
    after = env[start:] < level if below else env[start:] > level
    return (int(np.argmax(after)) if after.any() else len(after)) * _ENV_HOP


def analyse(
    audio: np.ndarray,
    sr: int,
    refine: bool = True,
    renderer: Renderer | None = None,
    polish: int = 150,
    *,
    note: float | None = None,
) -> dict:
    """A first guess of the sfc60 settings from a recording of one held note.

    The estimators, each simple and rough (the search of ``match`` refines them):

    - **Loudness**: the peak envelope (rolling max of ``|x|``, 1 ms steps). The gate-off
      is the sharpest drop in the envelope's slope in dB after its peak. Sustain is the
      level before the gate-off over the peak; attack the time to 90 % of the peak, decay
      the time to halfway to the sustain level, release the time to fall to 1 % after the
      gate-off, each scaled by the sfc60 envelope's measured constants.
    - **Pitch**: YIN (cumulative-mean-normalised difference) on the sustained part, then
      refined from the harmonics' peaks; ``note`` is the nearest MIDI note. A given
      ``note`` replaces this: its pitch is taken as is, so there is no octave to settle,
      and only whether a sub sounds under it is decided.
    - **Waveform, sub, cutoff**: the sustained part's harmonic amplitudes are fitted by
      ``filter x (saw, pulse of width d, sub)`` on a grid over the cutoff and d, with
      non-negative heights. The saw/pulse share gives ``osc1_wave``; ``pulse_width`` is
      the best d (0.5 to 0.95: the sfc60's DCO folds narrower widths onto it); a good fit
      with the lowest partial an octave down means a sub.
    - **Chorus**: ``_chorus_mode``.
    - **Filter-env amount, resonance, noise**: no signal estimate; 0, read by ``refine``.

    With ``refine``, analysis by synthesis then settles what the signal leaves ambiguous
    (``_refine``), rendering candidates and keeping the nearest to the recording, in
    stages: the octave and sub; the chorus; the waveform family with the cutoff; the
    attack (against the onset); the decay (against the decay segment's shape); the
    sustain; a joint polish by ``cmaes`` (``polish`` > 0); the decay again; last the
    filter-env amount, resonance and noise. See ``_refine``.

    Args:
        audio: One held note, ``(frames,)`` or ``(frames, 2)``.
        sr: Sample rate, Hz.
        refine: Refine by rendering candidates; False is the signal estimate alone.
        renderer: The ``Renderer`` (sfc60) for the candidates; None builds one, which
            resets the offline engine (see ``Renderer``).
        polish: The polish's evaluations (renders) per wave family; 0 skips it.
        note: The note played (MIDI), when known (a calibration, a labelled sample):
            its pitch is used for f0 and the octave is not searched; None detects it.

    Returns:
        ``{control: value}`` for ``match.render`` (the sfc60 controls and ``"chorus"``),
        plus ``"note"`` (MIDI, float) and ``"f0"`` (Hz): ``render`` ignores them in
        its settings and takes the pitch from its ``note`` argument (``round(guess["note"])``).
    """
    mono, left, right = _mono(audio)
    coarse = _rms_envelope(left, right, sr, 0.05)
    peak_i = int(np.argmax(coarse))
    peak = float(coarse[peak_i])
    if peak <= 1e-6:
        raise ValueError("the recording is silent")

    # The plateau is the commonest level after the peak; the release is dated from where
    # the level halves, the 50 % to 1 % time telling how long the release is.
    after = coarse[peak_i:]
    reference = float(np.median(after[after > 0.2 * peak]))
    off_i = peak_i + int(np.nonzero(after >= 0.5 * reference)[0][-1])

    sus_lo = peak_i + (off_i - peak_i) // 2
    sus_hi = max(sus_lo + 1, off_i - 100)
    sustain_level = float(np.median(coarse[sus_lo:sus_hi]))
    sustain = min(1.0, sustain_level / peak)

    # Pitch and the sustained spectrum.
    a, b = int(sus_lo * _ENV_HOP * sr), int(sus_hi * _ENV_HOP * sr)
    seg = mono[a : min(b, a + int(1.0 * sr))]
    # A near-percussive note (a short or quiet sustain) leaves too little to pitch: read
    # it from the loudest stretch, as long as _period needs, after the attack peak.
    need = 3 * int(sr / 30.0)  # _period's shortest recording at its lowest pitch, 30 Hz
    if len(seg) < need or sustain_level < 0.05 * peak:
        start = int(peak_i * _ENV_HOP * sr)
        energy = np.concatenate([[0.0], np.cumsum(mono[start:] ** 2)])
        if len(energy) > need:
            a = start + int(np.argmax(energy[need:] - energy[:-need]))
            b = a + need
            seg = mono[a:b]
    if note is None:
        base = _period(seg, sr)
        count = int(min(40, 0.45 * sr / base))
        amps, base = _harmonics(seg, sr, base, count)
        fit = _fit_waveform(amps, base)
        f0 = base * (2.0 if fit["sub_octave"] else 1.0)
        # The two octave readings: the lowest partial the note, or a sub under it.
        hyps = [(base, False, _fit_waveform(amps, base, (False,)))]
        hyps.append((2.0 * base, True, _fit_waveform(amps, base, (True,))))
    else:
        # The pitch is known: one reading, with and without a sub (its partials at f0 / 2).
        f0 = 440.0 * 2.0 ** ((note - 69.0) / 12.0)
        top, _ = _harmonics(seg, sr, f0, int(min(40, 0.45 * sr / f0)))
        low, _ = _harmonics(seg, sr, f0 / 2.0, int(min(40, 0.45 * sr / (f0 / 2.0))))
        hyps = [(f0, False, _fit_waveform(top, f0, (False,)))]
        hyps.append((f0, True, _fit_waveform(low, f0 / 2.0, (True,))))
        fit = min((h[2] for h in hyps), key=lambda f: f["error"])

    # Envelope times, from a finer envelope (one period of the pitch).
    fine = _rms_envelope(left, right, sr, max(0.004, 2.0 / f0))
    onset = int(np.argmax(fine > 0.02 * peak))
    attack_peak = int(np.argmax(fine > 0.9 * peak))
    attack = max(0.0005, (attack_peak - onset) * _ENV_HOP) / _ATTACK_90
    target = sustain_level + 0.5 * (peak - sustain_level)
    decay = _time_to(coarse, peak_i, target, True) / _DECAY_HALF if sustain < 0.9 else 0.2
    release = _time_to(fine, off_i, 0.01 * reference, True) / _RELEASE_50_TO_1PC

    saw, pulse = fit["saw"], fit["pulse"]
    share = pulse / max(saw + pulse, 1e-12)
    wave = "saw" if share < 0.15 else "pulse" if share > 0.85 else "pulse+saw"
    settings = {
        "osc1_wave": wave,
        "pulse_width": fit["width"] if wave != "saw" else 0.5,
        "sub_level": float(min(1.0, fit["sub"] / 1.0)) if fit["sub_octave"] else 0.0,
        "cutoff": fit["cutoff"],
        "resonance": 0.0,
        "filter_env_amount": 0.0,
        "amp_source": "filter",
        "filter_attack": attack,
        "filter_decay": decay,
        "filter_sustain": sustain,
        "filter_release": release,
        "noise_level": 0.0,
        "chorus": _chorus_mode(left[a:b], right[a:b], sr) if b - a > sr // 2 else "off",
        "note": 69.0 + 12.0 * np.log2(f0 / 440.0) if note is None else float(note),
        "f0": f0,
    }
    if not refine:
        return settings
    if renderer is None:
        renderer = Renderer("sfc60", sr)
    seconds = len(mono) / sr
    # The gate-off: the level halves 0.15 T into an exponential release reaching 1 % at T.
    # Not before the peak: a note let go in its attack peaks at the gate-off (a long
    # release misread on a near-percussive note put it at 0, before the peak).
    gate = min(seconds, max(peak_i * _ENV_HOP, off_i * _ENV_HOP - 0.15 * release))
    return _refine(settings, audio, sr, renderer, seconds, gate, hyps, peak_i * _ENV_HOP, polish)


_WORKER_RENDERER: Renderer | None = None


def _worker_init(sr: int) -> None:
    """A pool worker's own sfc60 ``Renderer``: the offline engine is per process."""
    global _WORKER_RENDERER
    _WORKER_RENDERER = Renderer("sfc60", sr)


def _worker_analyse(audio: np.ndarray, sr: int, kw: dict, catch: bool) -> dict | Exception:
    if not catch:
        return analyse(audio, sr, renderer=_WORKER_RENDERER, **kw)
    try:
        return analyse(audio, sr, renderer=_WORKER_RENDERER, **kw)
    except Exception as e:  # returned in place of the result (``return_exceptions``)
        return e


def analyse_many(
    recordings,
    sr: int,
    *,
    workers: int | None = None,
    return_exceptions: bool = False,
    notes=None,
    **kw,
) -> list:
    """``analyse`` of each recording, in a pool of processes; the same results, in order.

    Each worker (a spawned process) builds its own ``Renderer`` once, so each result is
    bit-identical to a serial ``analyse(audio, sr, renderer=..., **kw)``. The parent
    renders one note first: that compiles (or loads) the numba kernel and writes its
    cache before any worker starts, because ``_cache.clear_stale`` deletes cache files
    with no lock, and workers racing on a cold cache would delete each other's.

    Args:
        recordings: Held notes, each as ``analyse`` takes it.
        sr: Sample rate, Hz.
        workers: Processes; None is one per recording, at most the CPU count.
        return_exceptions: False raises the first recording's exception that ``analyse``
            raises; True puts each exception in that recording's place in the list (so
            one bad recording does not lose the others' results).
        notes: Each recording's ``note`` for ``analyse`` (MIDI, or None to detect it),
            in order; None detects every one.
        **kw: ``analyse``'s other arguments (``refine``, ``polish``), not ``renderer``.
    """
    import multiprocessing
    import os
    from concurrent.futures import ProcessPoolExecutor

    recordings = list(recordings)
    if not recordings:
        return []
    if notes is not None and len(notes) != len(recordings):
        raise ValueError("notes needs one entry per recording")
    if workers is None:
        workers = min(len(recordings), os.cpu_count() or 1)
    Renderer("sfc60", sr).render({}, 60, 0.05, gate=0.02)  # warm the kernel's cache
    with ProcessPoolExecutor(
        max_workers=max(1, min(workers, len(recordings))),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_worker_init,
        initargs=(sr,),
    ) as pool:
        return list(
            pool.map(
                _worker_analyse,
                recordings,
                [sr] * len(recordings),
                [kw] * len(recordings) if notes is None else [dict(kw, note=n) for n in notes],
                [return_exceptions] * len(recordings),
            )
        )


def _golden(f, lo: float, hi: float, n: int) -> float:
    """The ``x`` in ``[lo, hi]`` minimising ``f`` found by ``n`` golden-section evaluations."""
    g = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(n - 2):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return c if fc < fd else d


def cmaes(
    f,
    x0,
    sigma0: float,
    bounds,
    budget: int,
    seed: int = 0,
    log=None,
) -> tuple[np.ndarray, float, int]:
    """Minimise ``f`` over a box by CMA-ES: Hansen's (mu/mu_w, lambda) form with rank-one
    and rank-mu updates and cumulative step-size adaptation (arXiv:1604.00772, fig. 6).

    The search runs in ``[0, 1]^n``: each parameter is mapped linearly (or by its log,
    where ``log`` is true) from ``bounds``, and a sample outside the unit box is reflected
    back into it, so ``f`` only ever sees values within the bounds.

    Args:
        f: ``f(x) -> float`` with ``x`` a parameter vector in the original units.
        x0: The start, within ``bounds``.
        sigma0: The initial step, as a fraction of the (transformed) unit box.
        bounds: ``(n, 2)`` lower and upper bounds.
        budget: The most evaluations of ``f``.
        seed: The sampler's seed: one seed, one result.
        log: ``(n,)`` booleans: search those parameters on a log scale (bounds > 0).

    Returns:
        ``(best x, f(best x), evaluations)``.
    """
    box = np.asarray(bounds, float)
    n = len(box)
    lo, hi = box[:, 0], box[:, 1]
    lg = np.zeros(n, bool) if log is None else np.asarray(log, bool)
    tlo = np.where(lg, np.log(np.where(lg, lo, 1.0)), lo)
    thi = np.where(lg, np.log(np.where(lg, hi, 1.0)), hi)

    def to_unit(x: np.ndarray) -> np.ndarray:
        t = np.where(lg, np.log(np.where(lg, np.maximum(x, 1e-300), 1.0)), x)
        return np.clip((t - tlo) / (thi - tlo), 0.0, 1.0)

    def from_unit(u: np.ndarray) -> np.ndarray:
        t = tlo + u * (thi - tlo)
        return np.clip(np.where(lg, np.exp(t), t), lo, hi)

    def reflect(u: np.ndarray) -> np.ndarray:
        u = np.mod(u, 2.0)
        return np.where(u > 1.0, 2.0 - u, u)

    rng = np.random.default_rng(seed)
    lam = 4 + int(3 * np.log(n))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1.0 / float(np.sum(w**2))
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0.0, float(np.sqrt((mueff - 1) / (n + 1))) - 1) + cs
    chin = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))

    m = to_unit(np.asarray(x0, float))
    sigma = float(sigma0)
    pc, ps = np.zeros(n), np.zeros(n)
    b, d, c = np.eye(n), np.ones(n), np.eye(n)
    best_x = from_unit(m)
    best_f = float(f(best_x))
    evals, gen = 1, 0
    while evals + lam <= budget:
        z = rng.standard_normal((lam, n))
        u = reflect(m + sigma * (z * d) @ b.T)
        fx = np.array([float(f(from_unit(ui))) for ui in u])
        evals += lam
        order = np.argsort(fx)
        if fx[order[0]] < best_f:
            best_f, best_x = float(fx[order[0]]), from_unit(u[order[0]])
        y = (u[order[:mu]] - m) / sigma
        yw = w @ y
        m = m + sigma * yw
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (b @ ((b.T @ yw) / d))
        gen += 1
        hsig = float(
            np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * gen)) / chin < 1.4 + 2 / (n + 1)
        )
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * yw
        c = (
            (1 - c1 - cmu) * c
            + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * c)
            + cmu * (y.T * w) @ y
        )
        sigma = min(1.0, sigma * float(np.exp((cs / damps) * (np.linalg.norm(ps) / chin - 1))))
        c = (c + c.T) / 2
        eig, b = np.linalg.eigh(c)
        d = np.sqrt(np.maximum(eig, 1e-20))
        if sigma * d.max() < 1e-12:
            break
    return best_x, best_f, evals


def _refine(
    guess: dict,
    audio: np.ndarray,
    sr: int,
    renderer: Renderer,
    seconds: float,
    gate: float,
    hyps: list,
    peak_t: float,
    polish: int,
) -> dict:
    """``analyse``'s analysis by synthesis: ``guess`` with its ambiguous calls settled by
    rendering candidates and keeping the nearest to ``audio`` by ``distance``.

    ``hyps`` are ``(f0, sub below, waveform fit)`` for each octave reading of the pitch
    (with a given note, the one pitch with and without a sub).
    The stages, in turn (each scored by ``distance`` over a span unless noted):

    1. The pitch and sub: each reading, the sub at a few levels (a sub under the lower
       reading included). Then the chorus mode, over 2.5 s.
    2. The waveform family with the cutoff: a ``_golden`` search of the cutoff for each of
       saw, pulse and pulse+saw (at width 0.5 and the fit's), the two nearest compared
       again over the whole sound.
    3. The attack, by ``_golden`` against the onset's fine peak envelope alone.
    4. The decay, by ``_golden`` against the decay segment's shape (1 at the peak, 0 at the
       plateau); then the sustain, twice, over the plateau.
    5. With ``polish`` > 0: ``cmaes`` over cutoff, decay, sustain, sub level (with a sub)
       and pulse width (pulse families, from the best of a cutoff by width grid), for the
       two nearest families, scored by distance plus the onset and decay-shape costs;
       pulse+saw kept over pulse only when nearer by 20 %. Then the decay again (stage 4).
    6. The filter-env amount (the sustain's cutoff held), resonance and noise: one
       ``_golden`` search each, from 0, kept only when nearer than 0.
    """
    best = dict(guess)
    cache: dict = {}
    targets: dict = {}

    def cost(settings: dict, dur: float = seconds) -> float:
        """``distance`` over the first ``dur`` s: each stage renders only what it needs."""
        dur = min(seconds, round(dur, 2))
        key = (dur, tuple(sorted((k, str(v)) for k, v in settings.items())))
        if key not in cache:
            if dur not in targets:
                targets[dur] = features(audio[: int(dur * sr)], sr)
            x = renderer.render(settings, round(settings["note"]), dur, gate=min(gate, dur))
            cache[key] = distance(targets[dur], features(x, sr))
        return cache[key]

    # The attack's peak (a chorus's swing can put the loudest point later), then enough
    # of the sustain for the spectrum.
    peak_t = min(peak_t, 1.5 * guess["filter_attack"] + 0.02)
    short = peak_t + 1.0

    def pick(candidates: list[dict], dur: float = short) -> None:
        best.update(min(candidates, key=lambda c: cost(dict(best, **c), dur)))

    def pitch(f0: float) -> dict:
        return {"f0": f0, "note": 69.0 + 12.0 * np.log2(f0 / 440.0)}

    candidates = []
    for f0, below, fit in hyps:
        levels = (0.35, 0.7, 1.0) if below else (0.0, 0.35, 0.7, 1.0)
        for level in levels:
            candidates.append(dict(pitch(f0), sub_level=level, cutoff=fit["cutoff"]))
    pick(candidates)
    pick([{"chorus": mode} for mode in ("off", "I", "II", "I+II")], 2.5)

    def search(key: str, lo: float, hi: float, log: bool, n: int = 8, f=None, dur=short) -> None:
        f = f or (lambda v: cost(dict(best, **{key: v}), dur))
        here = best[key]
        if log:
            v = float(np.exp(_golden(lambda u: f(float(np.exp(u))), np.log(lo), np.log(hi), n)))
        else:
            v = _golden(f, lo, hi, n)
        if f(v) < f(here):
            best[key] = v

    # The reading picked (by its pitch; with a given note, both share it, by its cutoff).
    fit = min(hyps, key=lambda h: (abs(h[0] - best["f0"]), abs(h[2]["cutoff"] - best["cutoff"])))[2]
    width = fit["width"] if fit["pulse"] > 0.0 else 0.5
    waves = [{"osc1_wave": "saw", "pulse_width": 0.5}]
    for w in sorted({0.5, width}):
        waves += [{"osc1_wave": "pulse", "pulse_width": w}]
        waves += [{"osc1_wave": "pulse+saw", "pulse_width": w}]
    # A brighter wave under a lower cutoff can sound alike: the family and the cutoff
    # together, a golden search of the cutoff for each family.
    c = best["cutoff"]
    pairs = []
    for w in waves:
        trial = dict(best, **w)

        def f(v: float, trial=trial) -> float:
            return cost(dict(trial, cutoff=v), short)

        lo, hi = max(30.0, c / 3.0), min(20000.0, c * 3.0)
        v = float(np.exp(_golden(lambda u, f=f: f(float(np.exp(u))), np.log(lo), np.log(hi), 7)))
        pairs.append((f(v), dict(w, cutoff=v)))
    # The two nearest pairs again over the whole sound: the short span can confuse them.
    pairs.sort(key=lambda p: p[0])
    best.update(min((p[1] for p in pairs[:2]), key=lambda w: cost(dict(best, **w))))

    # The attack against the onset alone: the whole-sound distance barely sees a few ms.
    period = max(1, int(sr / best["f0"]))
    span = min(len(audio), int((0.02 + 3.0 * best["filter_attack"]) * sr))

    def onset(x: np.ndarray) -> np.ndarray:
        env = _peak_envelope_fine(_mono(x)[0][:span], period)
        return np.log10(np.maximum(env / max(env.max(), 1e-12), 1e-3))

    head = onset(audio)
    attacks: dict = {}

    def attack_cost(v: float) -> float:
        if v not in attacks:
            settings = dict(best, filter_attack=v)
            x = renderer.render(settings, round(settings["note"]), span / sr, gate=span / sr)
            attacks[v] = float(np.mean(np.abs(onset(x) - head)))
        return attacks[v]

    a = best["filter_attack"]
    search("filter_attack", 0.0005, a * 2.0, True, 10, attack_cost)

    s = best["filter_sustain"]
    d = best["filter_decay"]

    # The decay against the decay segment alone (peak to plateau), its shape scaled to
    # 1 at the peak and 0 at the plateau: a 10 % drop is as plain as a 70 % one.
    lo, hi = (0.02, 1.2) if best["filter_sustain"] > 0.8 else (d / 4.0, d * 4.0)
    end = min(gate, peak_t + 1.2 * hi + 0.1)
    window = max(0.004, 2.0 / best["f0"])

    # The target's peak (its envelope frame), where every shape starts.
    _, left, right = _mono(audio[: int(end * sr)])
    rise = _rms_envelope(left, right, sr, window)
    # A gate-off read at the peak (a near-percussive note) leaves no decay segment: the
    # decay then stays as read, and its shape scores nothing.
    decaying = len(rise) > 0
    top = (
        int(np.argmax(rise[: int((1.5 * best["filter_attack"] + 0.02) / _ENV_HOP) + 1]))
        if decaying
        else 0
    )

    def shape(x: np.ndarray) -> np.ndarray:
        _, lch, rch = _mono(x[: int(end * sr)])
        env = _rms_envelope(lch, rch, sr, window)
        e = env[top:]
        tail = float(np.mean(e[-max(1, len(e) // 10) :]))
        return (e - tail) / max(float(e[0]) - tail, 1e-12)

    goal = shape(audio) if decaying else np.zeros(0)
    decays: dict = {}

    def decay_cost(v: float) -> float:
        if v not in decays:
            settings = dict(best, filter_decay=v)
            x = renderer.render(settings, round(settings["note"]), end, gate=end)
            e = shape(x)
            n = min(len(e), len(goal))
            decays[v] = float(np.mean(np.abs(e[:n] - goal[:n])))
        return decays[v]

    if decaying:
        search("filter_decay", lo, hi, True, 10, decay_cost)
    plateau = min(gate, peak_t + 1.2 * best["filter_decay"] + 0.5)
    search("filter_sustain", max(0.0, s - 0.25), min(1.0, s + 0.25), False, dur=plateau)
    s = best["filter_sustain"]
    search("filter_sustain", max(0.0, s - 0.1), min(1.0, s + 0.1), False, 6, dur=plateau)
    if polish <= 0:
        return best

    # The joint polish: CMA-ES over the continuous dials from the refined guess, for the
    # two nearest wave families, scored by one render of the gate and the release (not
    # the whole recording): its distance, plus the onset and decay-segment costs drawn
    # from the same render's prefix (renders are deterministic).
    dur = min(seconds, gate + 1.5 * best["filter_release"] + 0.05)
    whole = features(audio[: int(dur * sr)], sr)
    # The attack and release stay as refined: with them among the dials the polish
    # traded a 2 ms attack for 6 ms (3.2x) and a 0.2 s release for 0.15 s (patch 4).
    dials = [
        ("cutoff", best["cutoff"] / 2.0, best["cutoff"] * 2.0, True),
        ("filter_decay", lo, hi, True),
        ("filter_sustain", 0.0, 1.0, False),
    ]
    if best["sub_level"] > 0.0:
        dials.append(("sub_level", 0.05, 1.0, False))
    families = []
    for _, w in pairs:
        if w["osc1_wave"] not in {fam["osc1_wave"] for fam in families}:
            families.append(w)
    results = []
    for fam in families[:2]:
        start = dict(best, **fam)
        keys = dials + ([("pulse_width", 0.5, 0.95, False)] if fam["osc1_wave"] != "saw" else [])
        names = [k[0] for k in keys]
        box = np.array([[k[1], k[2]] for k in keys])
        start["cutoff"] = float(np.clip(start["cutoff"], box[0, 0], box[0, 1]))
        x0 = np.clip([start[k] for k in names], box[:, 0], box[:, 1])

        def score(x: np.ndarray, start=start, names=names) -> float:
            settings = dict(start, **dict(zip(names, map(float, x), strict=True)))
            y = renderer.render(settings, round(settings["note"]), dur, gate=gate)
            e, o = shape(y), onset(y)
            n = min(len(e), len(goal))
            m = min(len(o), len(head))  # a long attack's onset span can outlast ``dur``
            return (
                distance(whole, features(y, sr))
                + float(np.mean(np.abs(o[:m] - head[:m])))
                + (float(np.mean(np.abs(e[:n] - goal[:n]))) if decaying else 0.0)
            )

        if "pulse_width" in names:
            # The pulse width trades against the cutoff, and from the refine's width the
            # search stays in the wrong basin (patch 8: from 0.95 it ended at 0.95 and
            # 770 Hz, scoring 0.159, against 0.085 at the true 0.6 and 1 kHz): start from
            # the best of a grid over the two.
            grid = []
            for c in x0[0] * np.array([0.8, 1.15, 1.6]):
                for w in (0.5, 0.6, 0.7, 0.8, 0.95):
                    grid.append(np.clip([c, *x0[1:-1], w], box[:, 0], box[:, 1]))
            x0 = min(grid, key=score)
        x, fx, _ = cmaes(score, x0, 0.15, box, polish, log=[k[3] for k in keys])
        results.append((fx, dict(start, **dict(zip(names, map(float, x), strict=True))), score, x))
    # The decay against its segment again, from the polished point: the polish trades
    # decay against sustain and pulse width (patch 2, a 0.3 s decay at sustain 0.7, ended
    # at 0.76 s), and the segment's shape, scaled 1 at the peak to 0 at the plateau, does not.
    # Pulse+saw is a pulse with a saw added: it is kept over the plain pulse only when
    # clearly nearer (by 20 %), not by the polish's scatter. Measured: patch 2 (a pulse)
    # scored 0.528 as pulse+saw against 0.569 as pulse (ratio 0.93); patch 8 (a pulse+saw)
    # 0.092 against 0.191 (0.48). The pulse then takes the pulse+saw's dials if they score
    # lower as a pulse (patch 2: its own polish ended at 1425 Hz, the pulse+saw's at 1850).
    fx, chosen, _, x = min(results, key=lambda p: p[0])
    plain = [r for r in results if r[1]["osc1_wave"] == "pulse"]
    if chosen["osc1_wave"] == "pulse+saw" and plain and fx > 0.8 * plain[0][0]:
        p_fx, p_chosen, p_score, _ = plain[0]
        names = [k for k in chosen if k in p_chosen and chosen[k] != p_chosen[k]]
        moved = dict(p_chosen, **{k: chosen[k] for k in names if k != "osc1_wave"})
        if p_score(x) < p_fx:
            p_chosen = moved
        chosen = p_chosen
    best.update(chosen)
    decays.clear()
    if decaying:
        search("filter_decay", lo, hi, True, 10, decay_cost)
    # The filter-env amount (octaves), the resonance and the noise: a short 1-D search
    # each from the polished point, the 0 they start at kept unless the search's best is
    # nearer. Cheaper than three more polish dials (each widens every family's CMA-ES).
    # The env amount trades against the cutoff: the sustain's cutoff (what the polish
    # fitted) is held, the base cutoff lowered by the octaves the envelope adds there.
    c, s = best["cutoff"], best["filter_sustain"]

    def env_cut(v: float) -> dict:
        return {"filter_env_amount": v, "cutoff": max(30.0, c * 2.0 ** (-v * s))}

    search("filter_env_amount", 0.05, 4.0, True, 8, lambda v: cost(dict(best, **env_cut(v)), short))
    best.update(env_cut(best["filter_env_amount"]))
    search("resonance", 0.02, 0.95, False, 8)
    search("noise_level", 0.003, 1.0, True, 8)
    return best
