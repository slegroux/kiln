"""Sound matching: offline renders of a Synth patch, and a loss between two sounds.

Private for now (not exported from ``kiln.sound``). ``render`` plays one note of a
settings dict through the real-time kernel offline (``kiln.sound.offline.render``), with
no audio device; ``Renderer`` does the same for many settings dicts in a row, keeping one
Synth. ``loss`` compares two sounds by what is heard, not by their waveforms: a
multi-resolution log-mel spectrogram distance plus a loudness-envelope term, so two
renders that differ only in phase (a free-running oscillator's start, noise) score low.

    audio = render({"cutoff": 800.0, "chorus": "I"}, 48, 2.0, gate=1.5, model="sfc60")
    distance = loss(audio, target, 48000)
"""

from collections.abc import Iterable
from functools import lru_cache

import numpy as np

from kiln.sound import _shared, offline
from kiln.sound._shared import H_BUFFER, H_FRAMES, H_SR

# The STFT sizes of the loss and the mel bands at each: few bands at a short FFT, whose
# low bins are too coarse for many.
RESOLUTIONS = ((256, 32), (1024, 64), (4096, 128))
# Every resolution's mel power is averaged over this many samples (a moving average of
# frames) before its log: a window shorter than a pitch period sees the waveform's phase,
# and two renders differing only in phase must score low. Measured on sfc60 saws (C2-C4):
# the seed-to-seed floor falls 2-5x, a 1-semitone cutoff move stays as visible.
POOL_SPAN = 2048
LOUDNESS_FRAME = 2048
LOUDNESS_WEIGHT = 1.0
# Floors under the logs: -80 dB of power, so near-silence (a release tail, the noise
# floor) does not dominate the distance.
_POWER_FLOOR = 1e-8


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
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2 / n_fft
    mel = power @ _mel_bank(n_fft, n_mels, sr).T
    pool = min(max(1, POOL_SPAN // (n_fft // 4)), len(mel))
    if pool > 1:  # a moving average over ``pool`` frames
        sums = np.cumsum(np.vstack([np.zeros((1, n_mels)), mel]), axis=0)
        mel = (sums[pool:] - sums[:-pool]) / pool
    return np.log10(mel + _POWER_FLOOR)


def _log_rms(x: np.ndarray) -> np.ndarray:
    frames = _frames(x, LOUDNESS_FRAME, LOUDNESS_FRAME // 4)
    return np.log10(np.mean(frames**2, axis=1) + _POWER_FLOOR)


def _channels(x: np.ndarray, n: int) -> np.ndarray:
    """``x`` as ``(channels, n)`` float64, padded with silence or trimmed to ``n`` samples."""
    x = np.asarray(x, dtype=np.float64)
    x = x[:, None] if x.ndim == 1 else x
    out = np.zeros((x.shape[1], n))
    m = min(n, x.shape[0])
    out[:, :m] = x[:m].T
    return out


def loss(a: np.ndarray, b: np.ndarray, sr: int) -> float:
    """How different two sounds are to the ear: 0 for the same, larger for more different.

    Phase-insensitive: the mean absolute difference of log-mel power spectrograms at FFT
    sizes 256, 1024 and 4096 (averaged; power averaged over ``POOL_SPAN`` samples before
    the log), plus ``LOUDNESS_WEIGHT`` times the mean absolute difference of the log RMS
    per ``LOUDNESS_FRAME``-sample frame. Logs are base 10 (1.0 is 10 dB).

    Args:
        a: A sound, ``(frames,)`` or ``(frames, channels)``.
        b: Another, the same way. The shorter is padded with silence to the longer's
            length. Stereo is compared channel by channel; mono against stereo compares
            the mono with each channel.
        sr: Their sample rate, Hz.
    """
    n = max(len(a), len(b))
    xa, xb = _channels(a, n), _channels(b, n)
    if xa.shape[0] != xb.shape[0]:  # mono against stereo: the mono with each channel
        xa, xb = np.broadcast_arrays(xa, xb)
    total = 0.0
    for ca, cb in zip(xa, xb, strict=True):
        spectral = np.mean(
            [
                np.mean(np.abs(_log_mel(ca, size, mels, sr) - _log_mel(cb, size, mels, sr)))
                for size, mels in RESOLUTIONS
            ]
        )
        loudness = np.mean(np.abs(_log_rms(ca) - _log_rms(cb)))
        total += float(spectral) + LOUDNESS_WEIGHT * float(loudness)
    return total / xa.shape[0]


# --- The analysis: a first guess of the settings from one held note ----------------------

_ENV_HOP = 0.001  # the loudness envelope's step, s
# Constants measured on the sfc60 model (renders of known settings, 2026-10-19): the
# envelope's own times against what the loudness curve shows. The Juno envelope is
# exponential: its time ``T`` is when the level has fallen to 1 % (release), has come to
# within a half of its target after ``0.16 T`` (decay) or has reached 90 % after ``0.76 T``
# (attack).
_ATTACK_90 = 0.76
_DECAY_HALF = 0.16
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


def _rms_envelope(left: np.ndarray, right: np.ndarray, sr: int, window: float) -> np.ndarray:
    """RMS over ``window`` seconds of both channels together, every ``_ENV_HOP`` s.

    Energy summed over the channels is steadier than the mono sum, which a chorus makes
    beat.
    """
    hop = max(1, int(_ENV_HOP * sr))
    power = 0.5 * (left**2 + right**2)
    blocks = power[: len(power) // hop * hop].reshape(-1, hop).mean(axis=1)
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


def _fit_waveform(amps: np.ndarray, base: float) -> dict:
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
    for octave_down in (False, True):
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


def analyse(audio: np.ndarray, sr: int) -> dict:
    """A first guess of the sfc60 settings from a recording of one held note.

    The estimators, each simple and rough (the search of ``match`` refines them):

    - **Loudness**: the peak envelope (rolling max of ``|x|``, 1 ms steps). The gate-off
      is the sharpest drop in the envelope's slope in dB after its peak. Sustain is the
      level before the gate-off over the peak; attack the time to 90 % of the peak, decay
      the time to halfway to the sustain level, release the time to fall to 1 % after the
      gate-off, each scaled by the sfc60 envelope's measured constants.
    - **Pitch**: YIN (cumulative-mean-normalised difference) on the sustained part, then
      refined from the harmonics' peaks; ``note`` is the nearest MIDI note.
    - **Waveform, sub, cutoff**: the sustained part's harmonic amplitudes are fitted by
      ``filter x (saw, pulse of width d, sub)`` on a grid over the cutoff and d, with
      non-negative heights. The saw/pulse share gives ``osc1_wave``; ``pulse_width`` is
      the best d (0.5 to 0.95: the sfc60's DCO folds narrower widths onto it); a good fit
      with the lowest partial an octave down means a sub.
    - **Filter envelope**: the cutoff fitted again at the attack's peak; the octaves it
      moved by between peak and sustain, over the envelope's span, is the amount.
    - **Resonance**: the peak near the fitted cutoff over the fit there.
    - **Chorus**: ``_chorus_mode``. **Noise**: the floor between the harmonics, over the
      harmonics' level.

    Args:
        audio: One held note, ``(frames,)`` or ``(frames, 2)``.
        sr: Sample rate, Hz.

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
    base = _period(seg, sr)
    count = int(min(40, 0.45 * sr / base))
    amps, base = _harmonics(seg, sr, base, count)
    fit = _fit_waveform(amps, base)
    f0 = base * (2.0 if fit["sub_octave"] else 1.0)
    note = 69.0 + 12.0 * np.log2(f0 / 440.0)

    # Envelope times, from a finer envelope (one period of the pitch).
    fine = _rms_envelope(left, right, sr, max(0.004, 2.0 / f0))
    onset = int(np.argmax(fine > 0.02 * peak))
    attack_peak = int(np.argmax(fine > 0.9 * peak))
    attack = max(0.0005, (attack_peak - onset) * _ENV_HOP) / _ATTACK_90
    target = sustain_level + 0.5 * (peak - sustain_level)
    decay = _time_to(fine, peak_i, target, True) / _DECAY_HALF if sustain < 0.9 else 0.2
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
        "note": note,
        "f0": f0,
    }
    return settings
