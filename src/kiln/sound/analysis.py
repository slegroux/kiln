"""Reading the sound back: ``get_spectrum`` and ``get_level``, to drive visuals.

The audio thread copies every buffer it plays (and the first microphone channel,
when the stream has an input) into the analysis ring in ``_shared``. These
functions run on the main thread, usually in ``draw()``: they read the newest
samples from the ring, analyse them with NumPy and return numbers between 0 and
1. They never touch the audio thread, so a slow ``draw()`` cannot make the
sound stutter.

Reading is lock-free. The writer stores the samples, runs a fence, then bumps
``H_RING_POS`` (the number of samples ever written). The reader reads
``H_RING_POS``, runs a fence, then copies the samples before it, so it never
sees a counter ahead of its samples. What it reads is at most one audio buffer
(5.3 ms at the defaults) old, plus the time since the last call.

Both functions smooth their results: a rise shows at once, and a fall decays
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

# get_waveform reads 2 * n samples, and the audio thread may be writing one chunk of up to
# MAX_FRAMES samples ahead of the counter, so a read must leave that chunk alone.
MAX_WAVEFORM = (RING_LEN - MAX_FRAMES) // 2

SOURCES = ("output", "input")

_window = np.hanning(FFT_SIZE)
_window_sum = float(_window.sum())
_state = {}  # per source and band count: (smoothed values, ring position of the last call)
_layout = {}  # (n_bands, sample_rate) -> band layout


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

    Edge ``i`` is ``LOW_HZ * (HIGH_HZ / LOW_HZ) ** (i / n_bands)``. The top
    edge is capped at 0.45 of the sample rate.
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


def get_spectrum(n_bands: int = 128, source: str = "output") -> np.ndarray:
    """Returns the loudness of ``n_bands`` pitch bands of the sound, each from 0 to 1.

    Equivalent to ofSoundGetSpectrum, but returns ready-to-draw log bands in decibels, not raw
    linear FFT bins. Call it in ``draw()`` and size circles or
    bars by the values:

        bands = kiln.get_spectrum(32)
        for i, level in enumerate(bands):
            kiln.draw_rectangle(i * 20, 400, 16, -level * 300)

    How it is measured:

    - **Samples:** the newest 2048 (42.7 ms at 48 kHz) of the mix, or of the
      first microphone channel, taken from the analysis ring, at most one
      audio buffer old.
    - **Window and FFT:** a Hann window, then a real FFT. Each bin is scaled so a
      full-scale sine reads 0 dB, whatever the window.
    - **Bands:** log-spaced, so each band is the same musical interval wide:
      edge ``i`` is ``40 * (16000 / 40) ** (i / n_bands)`` Hz (40 Hz to 16 kHz;
      128 bands are a fifth of a semitone each). A band takes the loudest
      bin inside it; a band narrower than one bin (the lowest ones) reads the
      spectrum at its centre instead, so low bands move smoothly.
    - **Scaling:** decibels from -80 dB (0.0) to 0 dB (1.0), linear in dB, so
      quiet detail shows and a sine at -6 dBFS reads 0.93.
    - **Smoothing:** a rise shows at once and a fall decays by 1/e every
      0.12 s. Call it once per frame, as the smoothing runs by the sound's clock,
      not by calls.

    The detuned voices of a ``Synth`` beat, so single harmonics shimmer a little.

    Args:
        n_bands: How many bands to return, 1 to 1024.
        source: ``"output"`` for the sound Kiln plays, or ``"input"`` for the
            microphone (the stream needs ``SoundStream.setup(input_channels=1)``;
            without one, the spectrum is all 0).

    Returns:
        A float64 array of ``n_bands`` values from 0 to 1, lowest pitch first.

    Raises:
        ImportError: The "sound" extra is not installed.
        ValueError: ``n_bands`` is out of range, or ``source`` is not
            ``"output"`` or ``"input"``.
    """
    if isinstance(n_bands, bool) or not isinstance(n_bands, (int, np.integer)):
        raise ValueError(f"n_bands must be an int, not {n_bands!r}")
    if not 1 <= n_bands <= 1024:
        raise ValueError(f"n_bands must be 1 to 1024, not {n_bands}")
    samples, pos = _latest(source, FFT_SIZE)
    sample_rate = float(block[H_SR])
    magnitude = np.abs(np.fft.rfft(samples * _window)) * (2.0 / _window_sum)
    has_bins, pairs, centres, freqs = _band_layout(n_bands, sample_rate)
    peak = np.maximum.reduceat(magnitude, pairs)[0::2]
    at_centre = np.interp(centres, freqs, magnitude)
    loudest = np.where(has_bins, np.maximum(peak, at_centre), at_centre)
    db = 20.0 * np.log10(np.maximum(loudest, 1e-12))
    values = np.clip((db - FLOOR_DB) / -FLOOR_DB, 0.0, 1.0)
    return _release(("spectrum", source, n_bands), values, pos, sample_rate).copy()


def get_level(source: str = "output") -> float:
    """Returns how loud the sound is right now, from 0 to 1.

    Kiln-specific, no oF equivalent (oF code computes the RMS of its own buffer).
    The level is the RMS (root mean square) of the newest 1024 samples (21 ms
    at 48 kHz), so a sine of peak 0.5 (-6 dBFS) reads 0.354 and a full-scale
    square wave reads 1.0. It is linear in amplitude, not decibels: quiet
    sounds read small, which suits sizes and brightness. A fall decays by 1/e
    every 0.12 s and a rise shows at once.

    The 21 ms window is shorter than the beating of a ``Synth``'s detuned voices,
    so its level moves by about 15% around its mean.

    Args:
        source: ``"output"`` for the sound Kiln plays, or ``"input"`` for the
            microphone (needs ``SoundStream.setup(input_channels=1)``).

    Returns:
        The level, from 0 to 1.

    Raises:
        ImportError: The "sound" extra is not installed.
        ValueError: ``source`` is not ``"output"`` or ``"input"``.
    """
    samples, pos = _latest(source, LEVEL_SIZE)
    rms = np.array([math.sqrt(float(np.mean(samples * samples)))])
    sample_rate = float(block[H_SR])
    return float(_release(("level", source), rms, pos, sample_rate)[0])


def get_waveform(n: int = 512, source: str = "output") -> np.ndarray:
    """Returns ``n`` of the newest samples of the sound, for drawing an oscilloscope line.

    Kiln-specific, no oF equivalent (in oF you keep the buffer of ``audioOut``).
    The samples run from -1 to 1, oldest first, and are not smoothed. To keep a
    steady picture, the line starts at the first rising zero crossing (the wave
    going from below zero to above it) within the newest ``2 * n`` samples, as an
    oscilloscope's trigger does; a sound with no crossing (silence) returns
    the newest ``n`` samples as they are. At 48 kHz, 512 samples are 10.7 ms:
    two cycles of a 190 Hz note.

        wave = kiln.get_waveform(256)
        points = np.column_stack([np.linspace(0, 1024, 256), 384 - 200 * wave])

    Args:
        n: How many samples to return, 2 to 2048.
        source: ``"output"`` for the sound Kiln plays, or ``"input"`` for the
            microphone (needs ``SoundStream.setup(input_channels=1)``).

    Returns:
        A float64 array of ``n`` samples.

    Raises:
        ImportError: The "sound" extra is not installed.
        ValueError: ``n`` is out of range, or ``source`` is not ``"output"`` or ``"input"``.
    """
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
