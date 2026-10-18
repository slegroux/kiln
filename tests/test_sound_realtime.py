"""The real-time engine on the audio device, silent (device gain 0), under a busy main thread.

Buffers are counted against the stream clock, because macOS PortAudio reports no
underflow flags even when buffers are lost. Run with the venv's Python directly
(``.venv/bin/python -m pytest tests/test_sound_realtime.py -q -m audio``): two probe
runs hung when launched through ``uv run`` piped into ``tail``.
"""

import time
import warnings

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
    H_EV_READ,
    H_EV_WRITE,
    H_NOTES_ON,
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
def device(monkeypatch):
    """The device may open (conftest keeps it closed); silent: the user may be working nearby."""
    monkeypatch.delenv("KILN_AUDIO", raising=False)
    kiln.master.volume = 0.0
    yield _shared.block
    kiln.SoundStream().close()
    kiln.master.fx = []
    kiln.master.volume = 1.0


@pytest.fixture
def stream(device):
    stream = kiln.SoundStream()
    stream.open(sample_rate=48000, buffer_size=BUFFER)
    return stream


def wait_for_buffers(count: float, timeout: float = 2.0) -> None:
    """Waits until the kernel has rendered ``count`` buffers since the stream (re)started."""
    end = time.perf_counter() + timeout
    while _shared.block[H_CALLS] < count:
        assert time.perf_counter() < end, "the stream stopped rendering"
        time.sleep(0.0005)


def busy(seconds: float) -> float:
    """Pure Python that holds the GIL, like an immediate-mode draw()."""
    end = time.perf_counter() + seconds
    acc = 0.0
    while time.perf_counter() < end:
        for i in range(2000):
            acc += i * 0.5
    return acc


def test_no_lost_buffers_under_busy_python_and_control_latency(stream):
    """10 s on the device with a chord, a reverb and a ping-pong delay on the master, an fx
    list swapped every frame (crossfades and the chain seqlock against a live stream), a
    cutoff sweep every frame and 12 ms of busy Python per 60 fps frame."""
    block = _shared.block
    synth = kiln.Synth()
    kiln.master.fx = [reverb := kiln.Reverb(size=0.9, decay=4.0), kiln.Delay(ping_pong=True)]
    synths = [synth, kiln.Synth(), kiln.Synth()]
    chorus = [kiln.Chorus() for _ in synths]
    drives = [kiln.Drive(drive=0.3) for _ in synths]
    for s, effect, f in zip(synths, chorus, (220.0, 277.18, 329.63), strict=True):
        s.fx = [effect]
        s.note_on(f)
    time.sleep(0.2)
    ring_start, calls_start = block[H_RING_POS], block[H_CALLS]

    writes = {}  # control sequence number -> stream time just before the write
    start = time.perf_counter()
    frame = 0
    while (t := time.perf_counter() - start) < DURATION_S:
        busy(BUSY_S)
        before = _engine.stream_time()
        synth.cutoff = 200.0 * 40.0 ** ((t % 2.0) / 2.0)  # a sweep, every frame
        reverb.mix = 0.2 + 0.1 * np.sin(t)  # an effect parameter, every frame
        k = frame % 3  # and an fx list swapped every frame
        synths[k].fx = [chorus[k]] if frame % 2 else [chorus[k], drives[k]]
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
    assert block[H_RING_POS] - ring_start >= (calls - calls_start - 1) * BUFFER


def test_10000_note_ons_in_bursts_of_10_per_buffer_all_sound_on_the_device(stream):
    block = _shared.block
    synth = kiln.Synth(polyphony=16)
    scale = [110.0 * 2 ** (k / 12) for k in range(24)]
    wait_for_buffers(1)
    notes_before = block[H_NOTES_ON]
    previous: list[float] = []
    for burst in range(1000):
        calls = block[H_CALLS]
        for freq in previous:
            synth.note_off(freq)
        previous = [scale[(burst + k) % 24] for k in range(10)]
        for freq in previous:
            synth.note_on(freq)
        wait_for_buffers(calls + 1)  # the next burst goes to the next buffer
    wait_for_buffers(block[H_CALLS] + 2)
    span = block[H_TLAST] - block[H_T0]
    lost = span * block[H_SR] / BUFFER + 1 - block[H_CALLS]
    notes = block[H_NOTES_ON] - notes_before
    print(f"\n{notes:.0f} of 10000 notes started in the kernel; lost buffers {lost:.1f}")
    # The event path's contract: no note lost. 10 notes a buffer (1,875 a second) is far
    # beyond music, so lost buffers are reported, not gated; the kernel's CPU headroom is
    # gated offline (test_sound_events) and lost buffers under a realistic burst below.
    assert notes == 10_000
    assert block[H_EV_READ] == block[H_EV_WRITE]


def test_a_dense_sequencer_groove_on_the_device_starts_every_note(stream, monkeypatch):
    """4 instruments in 16ths at 140 BPM with 4-note chords on the beats, for 15 s.

    Every note the sequencer schedules starts (counted in the kernel). Lost buffers are
    gated only when the machine is not overloaded (1-minute load below the core count);
    otherwise the result is reported as inconclusive.
    """
    import os

    from _overload import inconclusive_if_overloaded

    from kiln import _state

    monkeypatch.setattr(_state, "app", object())  # as in a sketch: start() has no warning
    block = _shared.block

    def voice(decay, release=0.03, polyphony=4):
        synth = kiln.Synth(polyphony=polyphony)
        synth.decay, synth.sustain, synth.release, synth.volume = decay, 0.0, release, 0.1
        return synth

    kick, hat, bass = voice(0.2), voice(0.03), voice(0.1, polyphony=1)
    chord = [voice(0.3, release=0.05, polyphony=2) for _ in range(4)]
    pushed = []
    for synth in (kick, hat, bass, *chord):
        play = synth._note_on_at

        def counted(at, freq, velocity, play=play):
            pushed.append(at)
            play(at, freq, velocity)

        synth._note_on_at = counted
    seq = kiln.Sequencer(bpm=140)
    seq.pattern(kick, "x...x...x...x...")
    seq.pattern(hat, "xxxxxxxxxxxxxxxX")
    seq.notes(bass, ["A1", "A1", "A2", "A1", "C2", "A1", "G1", "A1"] * 2)
    for synth, note in zip(chord, ("A3", "C4", "E4", "G4"), strict=True):
        seq.pattern(synth, "x...x...x...x...", note=note)
    wait_for_buffers(1)
    notes_before = block[H_NOTES_ON]
    seq.start()
    start = time.perf_counter()
    frame = 0
    while time.perf_counter() - start < 15.0:
        for hook in tuple(_state.frame_hooks):  # what kiln's frame loop calls every frame
            hook()
        busy(BUSY_S)
        frame += 1
        time.sleep(max(0.0, frame / FPS - (time.perf_counter() - start)))
    seq.stop()
    time.sleep(0.4)
    span = block[H_TLAST] - block[H_T0]
    lost = span * block[H_SR] / BUFFER + 1 - block[H_CALLS]
    notes = block[H_NOTES_ON] - notes_before
    load, cores = os.getloadavg()[0], os.cpu_count()
    print(
        f"\n{notes:.0f} of {len(pushed)} scheduled notes started; skipped steps {seq._skipped};"
        f" lost buffers {lost:.1f} at load {load:.1f} on {cores} cores"
    )
    assert len(pushed) >= 450 and notes == len(pushed)  # 140 steps: 455 notes in 15 s
    if abs(lost) >= 1.0:
        inconclusive_if_overloaded(f"lost buffers {lost:.1f}")
    assert abs(lost) < 1.0


def test_first_instrument_opens_the_default_device_and_setup_replaces_it(device):
    block = device
    _engine.close()
    synth = kiln.Synth()  # the path every sketch takes: no setup
    assert _engine.is_open() and _engine.is_running()
    synth.note_on(220)
    wait_for_buffers(20)
    kiln.SoundStream().open(buffer_size=512)  # while the note is held
    assert kiln.SoundStream().buffer_size == 512
    ring, calls = block[H_RING_POS], block[H_CALLS]
    wait_for_buffers(calls + 10)
    # H_CALLS counts a buffer when it starts and the ring when it ends: one may be in flight.
    assert block[H_RING_POS] - ring >= (block[H_CALLS] - calls - 1) * 512
    recent = block[_shared.RING_OFF : _shared.RING_OFF + _shared.RING_LEN]
    assert np.abs(recent).max() > 0.05  # the voice kept sounding


def test_a_lost_device_is_reopened(stream):
    block = _shared.block
    synth = kiln.Synth()
    synth.note_on(220)
    wait_for_buffers(10)
    losses = _engine.device_losses
    start = time.perf_counter()
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        # Stop the stream behind the engine's back, as a vanished device does (holding
        # the engine's lock, so the watchdog can't be closing it at the same moment).
        with _engine._lock:
            _engine._pa.Pa_AbortStream(_engine._stream)
        while _engine.device_losses == losses:
            assert time.perf_counter() - start < 3.0, "the watchdog never noticed"
            time.sleep(0.01)
        wait_for_buffers(10)
    took = time.perf_counter() - start
    print(f"\ndevice loss noticed and the stream reopened in {took:.2f} s")
    assert _engine.is_running()
    synth.note_on(330)  # notes still reach the audio thread
    wait_for_buffers(block[H_CALLS] + 2)
    assert block[H_EV_READ] == block[H_EV_WRITE]


def test_offline_render_refuses_while_the_device_runs(stream):
    with pytest.raises(RuntimeError, match="device is running"):
        render(0.1)
    stream.stop()
    assert render(0.01).shape == (480, 2)
    stream.start()
