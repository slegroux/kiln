"""Benchmark Kiln's real-time audio: lost buffers and latency under a busy draw(), and start time.

Three measurements, all on the default output device at gain 0 (silent):

1. Start time: a fresh Python process, from ``import kiln`` to the first non-zero
   sample the audio thread renders. Cold is an empty Numba cache (a temporary
   ``NUMBA_CACHE_DIR``, so the project's cache is untouched); warm is the median
   of seven runs on that filled cache.
2. Lost buffers: a real Kiln window draws 10k ``draw_circle`` per frame at a
   60 fps target for ``--seconds`` while a Synth plays notes and its cutoff moves
   every frame. Buffers rendered by the kernel are counted against the stream
   clock, because macOS PortAudio reports no underflows even when it loses them.
   Each frame samples the deficit, ``buffers expected from the clock - buffers
   rendered``. A lost buffer is a step of +1 in it. Two other things move it and
   are not losses: timestamp jitter (noise) and the device's crystal running a
   few tens of ppm off the host clock that stream time follows (a steady ramp,
   about 0.7 buffer a minute measured on a USB interface). So the gate counts
   steps: the medians of half-second windows, minus the run's typical drift per
   window, rising by more than half a buffer.
3. Control -> audio latency: for every control or note write, the stream time
   just before it against the stream time of the first buffer that saw it (the
   kernel's control log).

    KILN_BACKGROUND=1 .venv/bin/python bench/bench_sound.py [--seconds S] [--json F] [--check]

--check exits 1 if a plan gate fails: 0 lost buffers, control -> audio p99 at most
11 ms, warm start at most 0.5 s. Run it on a quiet machine: the header prints the
load average, and the result records whether draw() held 60 fps.
"""

import argparse
import collections
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

import kiln
from kiln.window import GlfwWindow

GATE_LOST = 0.0
GATE_P99_MS = 11.0
GATE_WARM_S = 0.5
WARM_RUNS = 7  # start time is noisy on a busy machine: the median of several fresh processes
SIZE = (800, 600)
BUFFER = 256
CIRCLES = 10_000
FPS = 60
LOAD_WARN = 2.0

START_CODE = """
import time
t0 = time.perf_counter()
import numpy as np
import kiln
from kiln.sound import _shared
synth = kiln.Synth()  # what a sketch does first; nothing sounds before note_on
kiln.set_sound_volume(0.0)
synth.note_on(220)
ring = _shared.block[_shared.RING_OFF : _shared.RING_OFF + _shared.RING_LEN]
while not ring.any():
    time.sleep(0.0005)
print(time.perf_counter() - t0)
"""


def start_time(cache_dir: str) -> float:
    """Seconds from ``import kiln`` to the first sound, in a fresh process."""
    env = dict(os.environ, NUMBA_CACHE_DIR=cache_dir)
    env.pop("KILN_AUDIO", None)
    out = subprocess.run(
        [sys.executable, "-c", START_CODE], env=env, check=True, capture_output=True, text=True
    )
    return float(out.stdout.split()[-1])


class Load(kiln.App):
    """10k draw_circle per frame, with a synth played and modulated from update()."""

    def __init__(self, seconds: float):
        from kiln.sound import _engine, _shared

        self.engine, self.shared, self.seconds = _engine, _shared, seconds
        rng = np.random.default_rng(0)
        self.points = rng.uniform(0, SIZE, (CIRCLES, 2)).tolist()
        self.radii = rng.uniform(1, 4, CIRCLES).tolist()
        self.writes = collections.deque()  # (sequence number, stream time just before the write)
        self.latency_ms = []
        self.log_read = 0
        self.frame_starts = []
        self.deficit = []  # buffers expected from the stream clock minus buffers rendered

    def setup(self):
        kiln.set_frame_rate(FPS)
        self.synth = kiln.Synth()
        self.start = time.perf_counter()

    def write(self, action):
        before = self.engine.stream_time()
        action()
        self.writes.append((self.shared.block[self.shared.H_CTRL_SEQ], before))

    def collect(self):
        """Matches the control log's new entries with the writes, before the log wraps.

        A buffer logs the latest sequence number it saw, so it also saw every write
        numbered up to it.
        """
        s, block = self.shared, self.shared.block
        written = int(block[s.H_CTRL_LOGN])
        for i in range(max(self.log_read, written - s.CTRL_LOG_LEN), written):
            e = s.CTRL_LOG_OFF + (i % s.CTRL_LOG_LEN) * s.CTRL_LOG_W
            while self.writes and self.writes[0][0] <= block[e]:
                _, sent = self.writes.popleft()
                self.latency_ms.append((block[e + 1] - sent) * 1e3)
        self.log_read = written

    def update(self):
        t = time.perf_counter() - self.start
        if t >= self.seconds:
            kiln.exit()
        frame = kiln.get_frame_num()
        self.write(lambda: setattr(self.synth, "cutoff", 200.0 * 40.0 ** ((t % 2.0) / 2.0)))
        if frame % 15 == 0:
            self.write(lambda: self.synth.note_on(220.0 * 2 ** ((frame // 15) % 12 / 12)))
        elif frame % 15 == 10:
            self.write(lambda: self.synth.note_off())
        self.collect()
        block, s = self.shared.block, self.shared
        if block[s.H_CALLS] > 0:
            expected = (block[s.H_TLAST] - block[s.H_T0]) * block[s.H_SR] / BUFFER + 1
            self.deficit.append(expected - block[s.H_CALLS])

    def draw(self):
        self.frame_starts.append(time.perf_counter())
        kiln.background(10, 10, 20)
        kiln.set_color(255, 160, 60)
        for (x, y), r in zip(self.points, self.radii, strict=True):
            kiln.draw_circle(x, y, r)


def run_load(seconds: float) -> dict:
    from kiln.sound import _engine, _shared

    block = _shared.block
    kiln.set_sound_volume(0.0)
    kiln.SoundStream().setup(sample_rate=48000, buffer_size=BUFFER)
    app = Load(seconds)
    window = GlfwWindow(*SIZE, title="bench: sound under 10k draw_circle", vsync=False)
    try:
        window.loop(app)
    finally:
        window.close()
    time.sleep(0.05)
    app.collect()
    calls = block[_shared.H_CALLS]
    span = block[_shared.H_TLAST] - block[_shared.H_T0]
    expected = span * block[_shared.H_SR] / BUFFER + 1
    device = _engine.device_name()
    losses = _engine.device_losses
    kiln.SoundStream().close()
    frames = np.diff(app.frame_starts) * 1e3
    deficit = np.array(app.deficit)
    window = FPS // 2
    medians = np.median(deficit[: len(deficit) // window * window].reshape(-1, window), axis=1)
    jumps = np.diff(medians)
    drift = float(np.median(jumps))
    steps = jumps - drift
    lost = float(np.round(steps[steps > 0.5]).sum())
    drift_ppm = drift / (window / FPS) * BUFFER / block[_shared.H_SR] * 1e6
    latency = np.array(app.latency_ms)
    return {
        "device": device,
        "device_losses": losses,
        "seconds": float(span),
        "buffers": float(calls),
        "expected_buffers": float(expected),
        "lost_buffers_raw": expected - calls,
        "lost_buffers": lost,
        "clock_drift_ppm": float(drift_ppm),
        "deficit": [float(d) for d in app.deficit],
        "fps": (len(app.frame_starts) - 1) / (app.frame_starts[-1] - app.frame_starts[0]),
        "frame_median_ms": float(np.median(frames)),
        "frame_p90_ms": float(np.percentile(frames, 90)),
        "writes": len(latency),
        "unmatched_writes": len(app.writes),
        "latency_median_ms": float(np.median(latency)),
        "latency_p99_ms": float(np.percentile(latency, 99)),
        "latency_max_ms": float(latency.max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seconds", type=float, default=60.0, help="length of the load run")
    parser.add_argument("--json", metavar="FILE", help="also write the results here")
    parser.add_argument("--check", action="store_true", help="exit 1 if a gate fails")
    args = parser.parse_args()
    os.environ.pop("KILN_AUDIO", None)

    load = os.getloadavg()
    print(f"Kiln sound benchmark: {BUFFER}-frame buffers at 48 kHz, device gain 0")
    print(f"load average: {load[0]:.2f} {load[1]:.2f} {load[2]:.2f}  (cpus: {os.cpu_count()})")
    if load[0] > LOAD_WARN:
        print(f"WARNING: load average above {LOAD_WARN}: timings are inflated.")

    with tempfile.TemporaryDirectory(prefix="kiln-numba-") as cache_dir:
        cold = start_time(cache_dir)
        warm = statistics.median(start_time(cache_dir) for _ in range(WARM_RUNS))
    print(f"\nstart (import kiln -> first sound): cold {cold:.2f} s, warm {warm:.2f} s")

    r = run_load(args.seconds)
    r.update(cold_start_s=cold, warm_start_s=warm, load_average=load)
    print(f"device: {r['device']} (device losses during the run: {r['device_losses']})")
    print(
        f"draw: {CIRCLES} draw_circle per frame, {r['fps']:.1f} fps (target {FPS}),"
        f" frame median {r['frame_median_ms']:.1f} ms, p90 {r['frame_p90_ms']:.1f} ms"
    )
    print(
        f"buffers: {r['buffers']:.0f} rendered, {r['expected_buffers']:.1f} expected from the"
        f" stream clock over {r['seconds']:.1f} s ({r['lost_buffers_raw']:.2f} short);"
        f" lost {r['lost_buffers']:.0f}, device clock drift {r['clock_drift_ppm']:.0f} ppm"
    )
    print(
        f"control -> audio: {r['writes']} writes, median {r['latency_median_ms']:.2f} ms,"
        f" p99 {r['latency_p99_ms']:.2f} ms, max {r['latency_max_ms']:.2f} ms"
        f" ({r['unmatched_writes']} unmatched)"
    )

    gates = {
        f"lost buffers = {GATE_LOST:.0f}": bool(abs(r["lost_buffers"]) < 0.5),
        f"control -> audio p99 <= {GATE_P99_MS} ms": bool(r["latency_p99_ms"] <= GATE_P99_MS),
        f"warm start <= {GATE_WARM_S} s": bool(warm <= GATE_WARM_S),
    }
    print()
    for name, ok in gates.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if r["fps"] < FPS - 1:
        print(f"note: draw() did not hold {FPS} fps; the machine is too loaded for a clean run")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({**r, "gates": gates}, f, indent=2)
    if args.check and not all(gates.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
