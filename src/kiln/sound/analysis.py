"""Reading the sound back to drive visuals: the private ``_spectrum``, ``_level`` and ``_waveform``.

Sketches call them as ``kiln.master.spectrum()`` (the mix) and ``kiln.mic.spectrum()``
(the microphone), the one public way. The audio thread copies every buffer it plays (and
the first microphone channel, when the stream has an input) into the analysis ring in
``_shared``. These readings run on the main thread, usually in ``draw()``: they read the
newest samples from the ring, analyse them with NumPy and return numbers between 0 and 1.
They never touch the audio thread, so a slow ``draw()`` cannot make the sound stutter.

Reading is lock-free. The writer stores the samples, runs a fence, then bumps
``H_RING_POS`` (the number of samples ever written). The reader reads
``H_RING_POS``, runs a fence, then copies the samples before it, so it never
sees a counter ahead of its samples. What it reads is at most one audio buffer
(5.3 ms at the defaults) old, plus the time since the last call.

Spectrum and level smooth their results: a rise shows at once, and a fall decays
with a time constant of ``RELEASE_S`` (0.12 s), so bars fall back instead of
flickering. Call them once per frame.
"""

import math

import numpy as np

from kiln.sound._shared import (
    H_RING_POS,
    H_SR,
    MAX_FRAMES,
    RING_LEN,
    RING_OFF,
    block,
    require_sound_extra,
)

require_sound_extra()

from numba import njit  # noqa: E402

from kiln.sound._atomics import fence  # noqa: E402

# The FFT looks at the newest FFT_SIZE samples: 42.7 ms at 48 kHz, 23 Hz per bin.
FFT_SIZE = 2048
# The level is the RMS of the newest LEVEL_SIZE samples: 21 ms at 48 kHz.
LEVEL_SIZE = 1024
# Band edges run from LOW_HZ to HIGH_HZ (or 0.45 of the sample rate, if lower).
LOW_HZ = 40.0
HIGH_HZ = 16000.0
# A band value of 0 is FLOOR_DB or quieter, and 1 is full scale (0 dB).
FLOOR_DB = -80.0
# A falling value decays by 1/e every RELEASE_S seconds.
RELEASE_S = 0.12

# waveform reads 2 * n samples, and the audio thread may be writing one chunk of up to
# MAX_FRAMES samples ahead of the counter, so a read must leave that chunk alone.
MAX_WAVEFORM = (RING_LEN - MAX_FRAMES) // 2

SOURCES = ("output", "input")

_window = np.hanning(FFT_SIZE)
_window_sum = float(_window.sum())
_state = {}  # per source and band count: (smoothed values, ring position of the last call)
_layout = {}  # (bands, sample_rate) -> band layout


@njit(cache=True, nogil=True)
def _read_ring(block, row, out):
    """Copies the newest ``len(out)`` samples of ring ``row`` into ``out``, oldest first.

    Returns the write counter it read: the sample after ``out[-1]`` is number
    ``pos``. Reads the counter, fences, then reads the samples, which pairs with
    the fence before the counter store in ``_kernel.mix``; it then checks the counter again
    and reads once more if the writer lapped the samples it was copying.
    """
    n = out.shape[0]
    base = RING_OFF + row * RING_LEN
    while True:
        pos = int(block[H_RING_POS])
        fence()
        for j in range(n):
            out[j] = block[base + (pos - n + j) % RING_LEN]
        fence()
        # If the writer got within a chunk of the oldest sample we copied while we were
        # copying (this thread was descheduled for most of a ring), the copy may be torn:
        # read it again.
        if int(block[H_RING_POS]) - (pos - n) <= RING_LEN - MAX_FRAMES:
            return pos


def _latest(source: str, n: int) -> tuple[np.ndarray, int]:
    """Returns the newest ``n`` samples of ``source`` and the ring's write counter.

    Samples older than the first one ever written read as 0.
    """
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, not {source!r}")
    out = np.zeros(n)
    pos = _read_ring(block, SOURCES.index(source), out)
    return out, pos


def _band_edges(n_bands: int, sample_rate: float) -> np.ndarray:
    """Returns the ``n_bands + 1`` band edges in Hz, log-spaced from 40 Hz to 16 kHz.

    Edge ``i`` is ``LOW_HZ * (high / LOW_HZ) ** (i / n_bands)``, where ``high`` is
    ``HIGH_HZ`` or 0.45 of the sample rate if that is lower, so every edge moves with it.
    """
    high = min(HIGH_HZ, 0.45 * sample_rate)
    return LOW_HZ * (high / LOW_HZ) ** (np.arange(n_bands + 1) / n_bands)


def _band_layout(n_bands: int, sample_rate: float):
    key = (n_bands, sample_rate)
    if key not in _layout:
        edges = _band_edges(n_bands, sample_rate)
        bin_hz = sample_rate / FFT_SIZE
        first = np.ceil(edges[:-1] / bin_hz).astype(int)  # first bin inside the band
        last = np.ceil(edges[1:] / bin_hz).astype(int)  # one past the last bin inside
        has_bins = last > first
        top = FFT_SIZE // 2
        starts = np.clip(first, 0, top - 1)
        pairs = np.empty(2 * n_bands, dtype=int)  # [start, stop) of each band, interleaved
        pairs[0::2] = starts
        pairs[1::2] = np.minimum(np.maximum(last, starts + 1), top)
        centres = np.sqrt(edges[:-1] * edges[1:])
        _layout[key] = (has_bins, pairs, centres, np.arange(top + 1) * bin_hz)
    return _layout[key]


def _release(key, values: np.ndarray, pos: int, sample_rate: float) -> np.ndarray:
    """Smooths ``values``: rises at once, falls with time constant ``RELEASE_S``."""
    previous = _state.get(key)
    if previous is not None and previous[0].shape == values.shape and pos >= previous[1]:
        decay = math.exp(-(pos - previous[1]) / sample_rate / RELEASE_S)
        values = np.maximum(values, previous[0] * decay)
    _state[key] = (values, pos)
    return values


def _spectrum(bands: int = 128, source: str = "output") -> np.ndarray:
    """``Master.spectrum`` and ``Mic.spectrum``: their docstring has the measurement.

    ``source`` is ``"output"`` (the sound Kiln plays) or ``"input"`` (the first microphone
    channel, all 0 without ``SoundStream.open(input_channels=1)``).
    """
    if isinstance(bands, bool) or not isinstance(bands, (int, np.integer)):
        raise ValueError(f"bands must be an int, not {bands!r}")
    if not 1 <= bands <= 1024:
        raise ValueError(f"bands must be 1 to 1024, not {bands}")
    samples, pos = _latest(source, FFT_SIZE)
    sample_rate = float(block[H_SR])
    magnitude = np.abs(np.fft.rfft(samples * _window)) * (2.0 / _window_sum)
    has_bins, pairs, centres, freqs = _band_layout(bands, sample_rate)
    peak = np.maximum.reduceat(magnitude, pairs)[0::2]
    at_centre = np.interp(centres, freqs, magnitude)
    loudest = np.where(has_bins, np.maximum(peak, at_centre), at_centre)
    db = 20.0 * np.log10(np.maximum(loudest, 1e-12))
    values = np.clip((db - FLOOR_DB) / -FLOOR_DB, 0.0, 1.0)
    return _release(("spectrum", source, bands), values, pos, sample_rate).copy()


def _level(source: str = "output") -> float:
    """``Master.level`` and ``Mic.level``; ``source`` is ``"output"`` or ``"input"``."""
    samples, pos = _latest(source, LEVEL_SIZE)
    rms = np.array([math.sqrt(float(np.mean(samples * samples)))])
    sample_rate = float(block[H_SR])
    return float(_release(("level", source), rms, pos, sample_rate)[0])


def _waveform(n: int = 512, source: str = "output") -> np.ndarray:
    """``Master.waveform`` and ``Mic.waveform``; ``source`` is ``"output"`` or ``"input"``."""
    if not 2 <= n <= MAX_WAVEFORM:
        raise ValueError(f"n must be 2 to {MAX_WAVEFORM}, not {n}")
    samples, _ = _latest(source, 2 * n)
    centred = samples - samples.mean()  # a DC offset must not hide the zero crossings
    rising = np.flatnonzero((centred[: n - 1] < 0.0) & (centred[1:n] >= 0.0))
    start = int(rising[0]) + 1 if len(rising) else n
    return samples[start : start + n].copy()


def _reset() -> None:
    """Forgets the smoothing state (tests start each reading from silence)."""
    _state.clear()
