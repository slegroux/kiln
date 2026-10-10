"""The real-time engine on the audio device, silent (device gain 0), under a busy main thread.

Buffers are counted against the stream clock, because macOS PortAudio reports no
underflow flags even when buffers are lost. Run with the venv's Python directly
(``.venv/bin/python -m pytest tests/test_sound_realtime.py -q -m audio``): two probe
runs hung when launched through ``uv run`` piped into ``tail``.
"""

import time

import numpy as np
import pytest

import kiln
from kiln.sound import _engine, _shared
from kiln.sound._shared import (
    CTRL_LOG_LEN,
    CTRL_LOG_OFF,
    CTRL_LOG_W,
    H_CALLS,
    H_CTRL_LOGN,
    H_CTRL_SEQ,
    H_OUT_GAIN,
    H_RING_POS,
    H_SR,
    H_T0,
    H_TLAST,
)
from kiln.sound.offline import render

pytestmark = [pytest.mark.audio, pytest.mark.slow]

BUFFER = 256
FPS = 60
BUSY_S = 0.012  # draw(): 12 ms of Python holding the GIL, every frame
DURATION_S = 10.0


@pytest.fixture
def stream():
    block = _shared.block
    block[H_OUT_GAIN] = 0.0  # silent: the user may be working nearby
    stream = kiln.SoundStream()
    stream.setup(sample_rate=48000, buffer_size=BUFFER)
    yield stream
    stream.close()
    block[H_OUT_GAIN] = 1.0


def busy(seconds: float) -> float:
    """Pure Python that holds the GIL, like an immediate-mode draw()."""
    end = time.perf_counter() + seconds
    acc = 0.0
    while time.perf_counter() < end:
        for i in range(2000):
            acc += i * 0.5
    return acc


def test_no_lost_buffers_under_busy_python_and_control_latency(stream):
    block = _shared.block
    synth = kiln.Synth()
    synth.note_on(220)
    time.sleep(0.2)

    writes = {}  # control sequence number -> stream time just before the write
    start = time.perf_counter()
    frame = 0
    while (t := time.perf_counter() - start) < DURATION_S:
        busy(BUSY_S)
        before = _engine.stream_time()
        synth.cutoff = 200.0 * 40.0 ** ((t % 2.0) / 2.0)  # a sweep, every frame
        writes[block[H_CTRL_SEQ]] = before
        frame += 1
        time.sleep(max(0.0, frame / FPS - (time.perf_counter() - start)))
    fps = frame / (time.perf_counter() - start)
    time.sleep(0.05)

    calls = block[H_CALLS]
    span = block[H_TLAST] - block[H_T0]
    expected = span * block[H_SR] / BUFFER + 1
    lost = expected - calls

    n = int(min(block[H_CTRL_LOGN], CTRL_LOG_LEN))
    log = block[CTRL_LOG_OFF : CTRL_LOG_OFF + CTRL_LOG_LEN * CTRL_LOG_W].reshape(-1, CTRL_LOG_W)
    latency = np.array([(now - writes[seq]) * 1e3 for seq, now, _, _ in log[:n] if seq in writes])
    to_dac = np.array([(dac - writes[seq]) * 1e3 for seq, _, dac, _ in log[:n] if seq in writes])
    print(
        f"\nbuffers: {calls:.0f} rendered, {expected:.1f} expected from the stream clock"
        f" ({span:.2f} s), lost {lost:.1f}; main loop {fps:.1f} fps with {BUSY_S * 1e3:.0f} ms"
        f" busy Python per frame\ncontrol -> audio thread: {len(latency)} writes seen,"
        f" median {np.median(latency):.2f} ms, p99 {np.percentile(latency, 99):.2f} ms,"
        f" max {latency.max():.2f} ms\ncontrol -> speaker (DAC time): median"
        f" {np.median(to_dac):.2f} ms, p99 {np.percentile(to_dac, 99):.2f} ms"
    )
    assert span > DURATION_S
    assert abs(lost) < 1.0
    assert len(latency) > 0.9 * len(writes)
    # A write waits at most for the buffer being rendered plus the next; allow for jitter.
    assert np.percentile(latency, 99) < 25.0
    # The note was rendered into the analysis ring all along.
    assert block[H_RING_POS] >= calls * BUFFER


def test_offline_render_refuses_while_the_device_runs(stream):
    with pytest.raises(RuntimeError, match="device is running"):
        render(0.1)
    stream.stop()
    assert render(0.01).shape == (480, 2)
    stream.start()
