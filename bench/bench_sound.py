"""Benchmark Kiln's real-time audio: lost buffers and latency under a busy draw(), and start time.

Three measurements, all on the default output device at gain 0 (silent):

1. Start time: a fresh Python process, from ``import kiln`` to the first non-zero
   sample the audio thread renders. Cold is an empty Numba cache (a temporary
   ``NUMBA_CACHE_DIR``, so the project's cache is untouched). Warm is the
   *minimum* of seven runs on that filled cache: load only ever adds time, so the
   minimum is the closest to Kiln's own cost. Each warm run must load everything
   from the cache (``NUMBA_DEBUG_CACHE`` reports no compilation). The device's own
   share (``Pa_Initialize``, and opening the stream to its first buffer) is
   reported apart: a Bluetooth device alone can take a second or two.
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
   window, rising by more than half a buffer. It also checks the end points: the
   whole run's deficit minus its drift must stay under half a buffer, which covers
   the edges the windows miss (the first half-window and the last partial one).
3. Control -> audio latency: for every control or note write, the stream time
   just before it against the stream time of the first buffer that saw it (the
   kernel's control log).
4. Kernel headroom, offline in a fresh process (no device): the kernel's CPU time per
   buffer (``time.thread_time``) at the worst cases the voice budget allows, tracked
   here rather than in the tests: ``SOUNDING_MAX`` (24) held voices, fastest of 60
   buffers, and a burst of 10 note_ons and 10 note_offs every buffer (1,000 buffers,
   median). Each must stay within half a buffer.

    KILN_BACKGROUND=1 .venv/bin/python bench/bench_sound.py [--seconds S] [--json F] [--check]

--check exits 1 if a plan gate fails: 0 lost buffers, control -> audio p99 at most
11 ms, warm start at most 0.5 s, kernel headroom. When the only failures are the
timing-sensitive ones (warm start, kernel headroom) and the load average is above
``LOAD_INCONCLUSIVE``, it exits 2 instead: inconclusive, run it again on a quieter
machine. The header prints the load average, and the result
records whether draw() held 60 fps.
"""

import argparse
import collections
import json
import os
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
WARM_RUNS = 7  # fresh processes; the gate takes the fastest
LOAD_INCONCLUSIVE = 6.0  # above this load average a slow warm start proves nothing
SIZE = (800, 600)
BUFFER = 256
CIRCLES = 10_000
FPS = 60
LOAD_WARN = 2.0

START_CODE = """
import json, time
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
total = time.perf_counter() - t0
# The device's share of it, measured again after the timing above: reopening the stream.
t = time.perf_counter()
kiln.SoundStream().setup()
while _shared.block[_shared.H_CALLS] < 1:
    time.sleep(0.0005)
print(json.dumps({"total": total, "open": time.perf_counter() - t}))
"""

HEADROOM_CODE = """
import json, os, time
os.environ["KILN_AUDIO"] = "offline"
import numpy as np
import kiln
from kiln.sound import _shared
from kiln.sound._kernel import SOUNDING_MAX, mix
block = _shared.block
out, silence = np.zeros(512, np.float32), np.zeros(0, np.float32)

def cpu(n):
    times = []
    for _ in range(n):
        now = block[_shared.H_FRAMES] / 48000
        t = time.thread_time()
        mix(block, out, silence, 256, now, now)
        times.append(time.thread_time() - t)
    return np.array(times)

synths = []
for k in range(SOUNDING_MAX):
    if k % 8 == 0:
        synths.append(kiln.Synth(polyphony=8))
        synths[-1].volume = 0.01
    synths[-1].note_on(110.0 * 2 ** (k / 12))
cpu(8)
held = cpu(60)
for synth in synths:
    synth.note_off()
del synths
kiln.sound.offline.render(1.0)
synth = kiln.Synth(polyphony=16)
synth.volume = 0.01
scale = [110.0 * 2 ** (k / 12) for k in range(24)]
previous, burst = [], []
for b in range(1000):
    for freq in previous:
        synth.note_off(freq)
    previous = [scale[(b + k) % 24] for k in range(10)]
    for freq in previous:
        synth.note_on(freq)
    burst.append(cpu(1)[0])
print(json.dumps({"voices": SOUNDING_MAX, "held_fastest": float(held.min()),
                  "held_median": float(np.median(held)), "burst_median": float(np.median(burst)),
                  "burst_p99": float(np.percentile(burst, 99))}))
"""


def kernel_headroom() -> dict:
    """The kernel's CPU time per buffer at the voice budget's worst cases, offline."""
    env = dict(os.environ, KILN_AUDIO="offline")
    out = subprocess.run(
        [sys.executable, "-c", HEADROOM_CODE], env=env, check=True, capture_output=True, text=True
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


INIT_CODE = """
import time
from kiln.sound import _portaudio
t = time.perf_counter()
_portaudio.load()
print(time.perf_counter() - t)
"""


def start_time(cache_dir: str) -> dict:
    """Seconds from ``import kiln`` to the first sound, in a fresh process, and its parts.

    ``compiled`` is True when Numba compiled anything instead of loading it from the cache.
    """
    env = dict(os.environ, NUMBA_CACHE_DIR=cache_dir, NUMBA_DEBUG_CACHE="1")
    env.pop("KILN_AUDIO", None)
    out = subprocess.run(
        [sys.executable, "-c", START_CODE], env=env, check=True, capture_output=True, text=True
    )
    result = json.loads(out.stdout.strip().splitlines()[-1])
    result["compiled"] = "data saved to" in out.stdout
    return result


def init_time() -> float:
    """Seconds ``Pa_Initialize`` takes in a fresh process (the device list is built then)."""
    out = subprocess.run(
        [sys.executable, "-c", INIT_CODE], check=True, capture_output=True, text=True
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
    # End to end, net of the drift: catches a step at either edge, where windows can't.
    residual = float(deficit[-1] - deficit[0] - drift / window * (len(deficit) - 1))
    latency = np.array(app.latency_ms)
    return {
        "device": device,
        "device_losses": losses,
        "seconds": float(span),
        "buffers": float(calls),
        "expected_buffers": float(expected),
        "lost_buffers_raw": expected - calls,
        "lost_buffers": lost,
        "end_to_end_residual": residual,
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
        runs = [start_time(cache_dir) for _ in range(WARM_RUNS)]
    warm = min(run["total"] for run in runs)
    cache_hit = not any(run["compiled"] for run in runs)
    init = min(init_time() for _ in range(3))
    opening = min(run["open"] for run in runs)
    print(
        f"\nstart (import kiln -> first sound): cold {cold['total']:.2f} s, warm {warm:.2f} s"
        f" (fastest of {WARM_RUNS}; all {sorted(round(r['total'], 2) for r in runs)}),"
        f" cache {'hit' if cache_hit else 'MISS'}"
    )
    print(
        f"  the device's share: Pa_Initialize {init * 1e3:.0f} ms, open to first buffer"
        f" {opening * 1e3:.0f} ms"
    )

    head = kernel_headroom()
    buffer_s = BUFFER / 48000
    print(
        f"kernel CPU per {BUFFER}-frame buffer ({buffer_s * 1e3:.2f} ms), offline:"
        f" {head['voices']} held voices fastest {head['held_fastest'] * 1e3:.2f} ms"
        f" ({head['held_fastest'] / buffer_s:.0%}), median {head['held_median'] * 1e3:.2f} ms;"
        f" 10 notes per buffer median {head['burst_median'] * 1e3:.2f} ms"
        f" ({head['burst_median'] / buffer_s:.0%}), p99 {head['burst_p99'] * 1e3:.2f} ms"
    )

    r = run_load(args.seconds)
    r.update(
        cold_start_s=cold["total"],
        warm_start_s=warm,
        warm_runs_s=[run["total"] for run in runs],
        warm_cache_hit=cache_hit,
        device_init_s=init,
        device_open_s=opening,
        load_average=load,
        kernel_headroom=head,
    )
    print(f"device: {r['device']} (device losses during the run: {r['device_losses']})")
    print(
        f"draw: {CIRCLES} draw_circle per frame, {r['fps']:.1f} fps (target {FPS}),"
        f" frame median {r['frame_median_ms']:.1f} ms, p90 {r['frame_p90_ms']:.1f} ms"
    )
    print(
        f"buffers: {r['buffers']:.0f} rendered, {r['expected_buffers']:.1f} expected from the"
        f" stream clock over {r['seconds']:.1f} s ({r['lost_buffers_raw']:.2f} short);"
        f" lost {r['lost_buffers']:.0f} (end to end net of drift {r['end_to_end_residual']:+.2f}),"
        f" device clock drift {r['clock_drift_ppm']:.0f} ppm"
    )
    print(
        f"control -> audio: {r['writes']} writes, median {r['latency_median_ms']:.2f} ms,"
        f" p99 {r['latency_p99_ms']:.2f} ms, max {r['latency_max_ms']:.2f} ms"
        f" ({r['unmatched_writes']} unmatched)"
    )

    gates = {
        f"lost buffers = {GATE_LOST:.0f}": bool(
            r["lost_buffers"] == 0 and abs(r["end_to_end_residual"]) < 0.5
        ),
        f"control -> audio p99 <= {GATE_P99_MS} ms": bool(r["latency_p99_ms"] <= GATE_P99_MS),
        "warm start loads every kernel from the cache": cache_hit,
        f"warm start <= {GATE_WARM_S} s": bool(warm <= GATE_WARM_S),
        f"kernel: {head['voices']} voices, fastest buffer <= 50%": bool(
            head["held_fastest"] <= 0.5 * buffer_s
        ),
        "kernel: 10 notes per buffer, median buffer <= 50%": bool(
            head["burst_median"] <= 0.5 * buffer_s
        ),
    }
    failed = [name for name, ok in gates.items() if not ok]
    timing = {f"warm start <= {GATE_WARM_S} s", *(name for name in gates if "kernel" in name)}
    inconclusive = bool(failed) and set(failed) <= timing and load[0] > LOAD_INCONCLUSIVE
    print()
    for name, ok in gates.items():
        verdict = "PASS" if ok else ("INCONCLUSIVE" if inconclusive else "FAIL")
        print(f"{verdict}  {name}")
    if inconclusive:
        print(f"load average {load[0]:.1f} > {LOAD_INCONCLUSIVE}: run again on a quieter machine")
    if r["fps"] < FPS - 1:
        print(f"note: draw() did not hold {FPS} fps; the machine is too loaded for a clean run")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({**r, "gates": gates, "inconclusive": inconclusive}, f, indent=2)
    if args.check and failed:
        sys.exit(2 if inconclusive else 1)


if __name__ == "__main__":
    main()
