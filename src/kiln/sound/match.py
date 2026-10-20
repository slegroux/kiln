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
