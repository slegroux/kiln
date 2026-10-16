"""Benchmark agents that are seen and heard: what a bank of partials, slot voices and a crowd cost.

    uv run python bench/agents_av.py --probe [--seconds 30] [--wait-load 600] [--report FILE]
    uv run python bench/agents_av.py --check [--seconds 60]

The probe settles the three costs the multimodal-agents plan left unmeasured, and writes
them to a report (``~/.omc/reports/2026-10-10-kiln-multimodal-agents/probe-<date>.md``):

1. The cost of one bank partial. A scratch Numba ``@cfunc`` with the function table's
   signature (``kiln.sound.fxc``) renders N sine partials per buffer into a stereo bus,
   called through the table's indirect call (``_fntable.call``) as ``mix`` calls the
   effects. Each partial has a phase, an increment, a linear amplitude ramp across the
   buffer and a pan. Two kinds: ``sine`` (``math.sin``) and ``table`` (a 2048-point
   wavetable, linear interpolation). It reports the CPU per buffer (``time.thread_time``)
   for 64 to 4,096 partials, the slope in microseconds per partial per 256-frame buffer,
   and how many partials fit in 25% of one core.
2. The overhead of slot instruments: the real kernel (``mix``, offline, no device)
   holding 8 and 16 voices as that many single-voice ``Synth`` instruments, against one
   8-voice and one 16-voice ``Synth``. CPU per buffer for each, held and with the
   controls of every instrument moved once per 60 Hz frame, plus the Python cost of one
   control write.
3. The whole loop at 2,000 agents with the sound running, on the audio device at gain 0:
   per frame ``pop.sense``, a small class tree, steering, ``pop.step``, ``agents.Voices.update``
   (8 slots to the agents nearest a listener, the next 256 as bank partials, everyone else
   the crowd, all breathing by one ``Rhythm``), and ``kiln.circles`` sized by the rhythm.
   Over ``--seconds`` it reports the frame work (update to the end of draw) as median, p95
   and max, the frame period, and the lost buffers, counted as ``bench_sound`` counts them.
   The frame work is the CPU side only: it stops at the end of ``draw``, before the GPU
   renders and the frame is presented, so it excludes the GPU and present time.

The header and the report carry the load average and a load gauge, ``bench/agents.py``'s
tree tick (0.08 ms when the machine is quiet), measured before every part: timings run high
above LOAD_QUIET, and ``--wait-load S`` waits up to S seconds for the 1-minute load to drop
below it before starting.

--check is the plan's acceptance, so far: it runs the loop for ``--seconds`` (60) and
exits 1 unless the frame work's p95 is at most FRAME_GATE_MS with 0 lost buffers (2 when
the machine is too loaded to tell), and unless the phase error between a breathing
agent's drawing and its sound is at most PHASE_GATE_MS. The phase is measured offline
(``part_phase``, ``tests/test_agents_rhythm.py`` runs the same cases): one agent, its
``Rhythm`` bound to a plain sine ``Synth`` by ``agents.Voices``, rendered frame by frame
as the docs record a sketch, with rate changes at chosen frames, on consecutive frames
and inside fixed steps, at 30, 60 and 144 fps. The envelope (demodulated at the
carrier, averaged without delay over two of its periods) is set against the drawn value
two ways: the times both cross their middle, and frame by frame, the least phase error
the gap between the two values implies at the rate in force there. The limiter's
lookahead is taken off the sound's times; the drawing should lead the sound by
``display_latency`` (a frame drawn is seen that much later), so a frame is set against
the sound made for the time it is drawn at. Two cases hear the agent as a partial of the
bank instead.

``--part kinds`` (and the probe) measures what the bank and the crowd cost in the real
kernel, against one analog voice: the costs ``kiln.sound._shared`` charges the budget.

The loop part plays on the audio device (silently: master gain 0) and opens a window, so it
is a bench, not a test: nothing in the test suite or CI runs it.
"""

import argparse
import collections
import datetime
import importlib.util
import json
import math
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

from kiln import agents

SAMPLE_RATE = 48000
BUFFER = 256
BUFFER_S = BUFFER / SAMPLE_RATE
BANK_SIZES = (64, 128, 256, 512, 1024, 2048, 4096)
BANK_SHARE = 0.25  # the share of one core the bank may take
SLOT_CONFIGS = ("0", "8x1", "1x8", "16x1", "1x16")  # instruments x voices each
FRAME_HZ = 60
AGENTS = 2000
VOICES = 8
BANK = 256  # the loop's bank rows (Voices' default); everyone else is the crowd
WORLD = (1280.0, 800.0)
SIGHT = 32.0
SPACE = 18.0
CRUISE = 130.0
MAX_SPEED = 200.0
FRAME_GATE_MS = 1000.0 / FRAME_HZ
LOAD_QUIET = 3.0  # the 1-minute load below which the probe counts the machine as quiet
LOAD_INCONCLUSIVE = 6.0
GAUGE_QUIET_MS = 0.08  # bench/agents.py's tree tick on a quiet machine (load below 2)
REPORT_DIR = pathlib.Path("~/.omc/reports/2026-10-10-kiln-multimodal-agents").expanduser()
HERE = pathlib.Path(__file__).resolve().parent


# --- the machine ---------------------------------------------------------------------------


def uptime() -> str:
    out = subprocess.run(["uptime"], capture_output=True, text=True, check=False)
    return out.stdout.strip()


def gauge_ms() -> float:
    """``bench/agents.py``'s tree tick (median ms): about 0.08 on a quiet machine."""
    spec = importlib.util.spec_from_file_location("bench_agents", HERE / "agents.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return min(module.bench_tree(150)[0] for _ in range(3))


def wait_for_quiet(seconds: float) -> None:
    """Waits up to ``seconds`` for the 1-minute load average to fall below LOAD_QUIET."""
    deadline = time.monotonic() + seconds
    while os.getloadavg()[0] >= LOAD_QUIET and time.monotonic() < deadline:
        print(f"load {os.getloadavg()[0]:.2f} >= {LOAD_QUIET}: waiting", flush=True)
        time.sleep(30)


def run_part(*args: str) -> dict:
    """Runs one part of the probe in a fresh process and returns its JSON result.

    A fresh process gives each part its own sound state (instruments, voices, stream) and
    keeps a failure in one from taking the rest down. The part prints its JSON last.
    """
    env = dict(os.environ, KILN_BACKGROUND="1")
    cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), "--part", *args]
    out = subprocess.run(cmd, env=env, check=False, capture_output=True, text=True)
    if out.returncode:
        print(f"part {' '.join(args)} failed ({out.returncode}):\n{out.stderr}", file=sys.stderr)
        raise subprocess.CalledProcessError(out.returncode, cmd, out.stdout, out.stderr)
    return json.loads(out.stdout.strip().splitlines()[-1])


# --- 1. the bank partial -------------------------------------------------------------------


def bank_functions():
    """Compiles the scratch bank cfuncs and the driver that calls them like ``mix`` does.

    The cfuncs take the function table's signature. ``a`` is the partial count, ``b`` the
    offset of the wavetable (``table`` only), ``left`` and ``right`` the offsets of the two
    bus rows in the block ``st``. Partial ``k`` keeps its state at ``st[k + c * field]``:
    phase, increment, amplitude, target amplitude, left gain, right gain (``c`` partials).
    """
    from numba import cfunc, njit
    from numba.np.numpy_support import carray

    from kiln.sound import _fntable
    from kiln.sound.fxc import OPTIONS, SIGNATURE

    options = {**OPTIONS, "cache": False}  # scratch: nothing to keep in the project's cache
    two_pi = 2.0 * math.pi
    table_size = 2048

    @cfunc(SIGNATURE, **options)
    def sine(ptr, length, c, b, left, right, n, sr):
        st = carray(ptr, (length,))
        for k in range(c):
            phase, inc = st[k], st[c + k]
            amp, target = st[2 * c + k], st[3 * c + k]
            ramp = (target - amp) / n
            gl, gr = st[4 * c + k], st[5 * c + k]
            for j in range(n):
                s = math.sin(phase) * amp
                st[left + j] += s * gl
                st[right + j] += s * gr
                phase += inc
                if phase >= two_pi:
                    phase -= two_pi
                amp += ramp
            st[k] = phase
            st[2 * c + k] = target

    @cfunc(SIGNATURE, **options)
    def table(ptr, length, c, b, left, right, n, sr):
        st = carray(ptr, (length,))
        for k in range(c):
            phase, inc = st[k], st[c + k]  # in cycles
            amp, target = st[2 * c + k], st[3 * c + k]
            ramp = (target - amp) / n
            gl, gr = st[4 * c + k], st[5 * c + k]
            for j in range(n):
                x = phase * table_size
                i = int(x)
                y0 = st[b + i]
                s = (y0 + (st[b + i + 1] - y0) * (x - i)) * amp
                st[left + j] += s * gl
                st[right + j] += s * gr
                phase += inc
                if phase >= 1.0:
                    phase -= 1.0
                amp += ramp
            st[k] = phase
            st[2 * c + k] = target

    @njit
    def run(address, st, c, b, left, right, n, sr, buffers):
        for _ in range(buffers):
            st[left : left + n] = 0.0
            st[right : right + n] = 0.0
            _fntable.call(address, st, c, b, left, right, n, sr)

    return {"sine": sine, "table": table}, run, table_size


def bank_state(kind: str, count: int, table_size: int, rng) -> tuple[np.ndarray, int, int, int]:
    """The block for ``count`` partials: ``(st, b, left, right)``; 80 to 3,600 Hz, random pans."""
    freq = rng.uniform(80.0, 3600.0, count)
    inc = freq / SAMPLE_RATE * (1.0 if kind == "table" else 2.0 * math.pi)
    pan = rng.uniform(0.0, 1.0, count)
    amp = rng.uniform(0.0, 1.0 / count, count)  # a mix that does not clip
    b = 6 * count
    left = b + table_size + 1
    right = left + BUFFER
    st = np.zeros(right + BUFFER)
    st[0:count] = rng.uniform(0.0, 1.0 if kind == "table" else 2.0 * math.pi, count)
    st[count : 2 * count] = inc
    st[2 * count : 3 * count] = amp
    st[3 * count : 4 * count] = amp * rng.uniform(0.5, 1.0, count)
    st[4 * count : 5 * count] = np.cos(pan * math.pi / 2)
    st[5 * count : 6 * count] = np.sin(pan * math.pi / 2)
    st[b : b + table_size + 1] = np.sin(np.linspace(0.0, 2.0 * math.pi, table_size + 1))
    return st, b, left, right


def part_bank() -> dict:
    os.environ["KILN_AUDIO"] = "offline"
    functions, run, table_size = bank_functions()
    rng = np.random.default_rng(0)
    result = {"buffer": BUFFER, "sample_rate": SAMPLE_RATE, "kinds": {}}
    for kind, fn in functions.items():
        rows = []
        for count in BANK_SIZES:
            st, b, left, right = bank_state(kind, count, table_size, rng)
            run(fn.address, st, count, b, left, right, BUFFER, float(SAMPLE_RATE), 4)  # compile
            per_buffer = []
            for _ in range(25):
                t = time.thread_time()
                run(fn.address, st, count, b, left, right, BUFFER, float(SAMPLE_RATE), 40)
                per_buffer.append((time.thread_time() - t) / 40)
            assert np.isfinite(st[left : left + BUFFER]).all()
            rows.append(
                {
                    "partials": count,
                    "median_s": float(np.median(per_buffer)),
                    "fastest_s": float(np.min(per_buffer)),
                }
            )
        counts = np.array([r["partials"] for r in rows], dtype=float)
        for key in ("median_s", "fastest_s"):
            slope, intercept = np.polyfit(counts, [r[key] for r in rows], 1)
            result["kinds"].setdefault(kind, {"rows": rows})[key[:-2] + "_fit"] = {
                "slope_s": float(slope),
                "intercept_s": float(intercept),
            }
    return result


# --- 2. slot instruments -------------------------------------------------------------------


def part_slots(config: str) -> dict:
    """The kernel's CPU per buffer for ``config`` ("8x1": 8 instruments of 1 voice), offline."""
    os.environ["KILN_AUDIO"] = "offline"
    import kiln
    from kiln.sound import _shared
    from kiln.sound._kernel import mix

    block = _shared.block
    out, silence = np.zeros(BUFFER * 2, np.float32), np.zeros(0, np.float32)
    count, polyphony = (0, 1) if config == "0" else (int(p) for p in config.split("x"))
    synths = []
    for _ in range(count):
        synth = kiln.Synth(polyphony=polyphony)
        synth.volume = 0.01
        synths.append(synth)
    note = 0
    for synth in synths:
        for _ in range(polyphony):
            synth.note_on(110.0 * 2 ** (note / 12))
            note += 1

    def cpu(buffers, writes=False):
        times = []
        for b in range(buffers):
            if writes and b % 3 == 0:  # a 60 Hz frame is about 3 buffers of 256 at 48 kHz
                for i, synth in enumerate(synths):
                    synth.cutoff = 400.0 + 40.0 * ((b + i) % 50)
                    synth.volume = 0.01 + 0.0001 * ((b + i) % 20)
                    synth.pan = ((b + i) % 20) / 10.0 - 1.0
            now = block[_shared.H_FRAMES] / SAMPLE_RATE
            t = time.thread_time()
            mix(block, out, silence, BUFFER, now, now)
            times.append(time.thread_time() - t)
        return np.array(times)

    cpu(40)
    held = cpu(400)
    moving = cpu(400, writes=True)
    write_us = None
    if synths:
        t = time.perf_counter()
        for i in range(2000):
            synths[i % count].cutoff = 400.0 + i % 50
        write_us = (time.perf_counter() - t) / 2000 * 1e6
    for synth in synths:
        synth.note_off()
    return {
        "config": config,
        "voices": count * polyphony,
        "instruments": count,
        "held_median_s": float(np.median(held)),
        "held_fastest_s": float(held.min()),
        "held_p95_s": float(np.percentile(held, 95)),
        "moving_median_s": float(np.median(moving)),
        "moving_fastest_s": float(moving.min()),
        "control_write_us": write_us,
    }


# --- 2b. the bank and the crowd in the real kernel ----------------------------------------

KIND_ROWS = (64, 256, 512, 1024)  # bank sizes measured


def part_kinds() -> dict:
    """What the bank and the crowd cost in the real kernel (``mix``, offline, no device).

    The kernel's CPU per buffer (``thread_time`` around ``mix``, median of 300) for: no
    voice; 8 held single-voice ``Synth`` notes (the analog voice, the budget's unit); a
    ``Voices`` bank of each size in ``KIND_ROWS`` (no foreground, no crowd), every
    partial breathing by a ``Rhythm`` bound to its loudness and its brightness (the
    dearest case), its table published once per 60 Hz frame (3 buffers); and the crowd
    alone. Also ``Voices.update``'s own time at 2,000 agents with 8 slots, a bank of 256
    and the crowd. A partial's cost against the budget is its slope over the bank sizes
    divided by one analog voice's CPU.
    """
    os.environ["KILN_AUDIO"] = "offline"
    import kiln
    from kiln import _state, agents
    from kiln.sound import _shared, offline
    from kiln.sound._kernel import mix
    from kiln.testing import pinned_clock

    block = _shared.block
    out, silence = np.zeros(BUFFER * 2, np.float32), np.zeros(0, np.float32)
    rng = np.random.default_rng(6)

    def cpu(buffers=300, frame=None):
        times = []
        for b in range(buffers):
            if frame is not None and b % 3 == 0:
                frame(b // 3)
            now = block[_shared.H_FRAMES] / SAMPLE_RATE
            t = time.thread_time()
            mix(block, out, silence, BUFFER, now, now)
            times.append(time.thread_time() - t)
        return float(np.median(times))

    result = {"buffer": BUFFER, "sample_rate": SAMPLE_RATE}
    cpu(40)
    result["idle_s"] = cpu()
    synths = [kiln.Synth(polyphony=1) for _ in range(8)]
    for k, synth in enumerate(synths):
        synth.volume = 0.01
        synth.note_on(110.0 * 2 ** (k / 12))
    cpu(40)
    result["analog_s"] = (cpu() - result["idle_s"]) / len(synths)  # one voice
    for synth in synths:
        synth.note_off()
    del synths
    offline.render(1.0)

    def breathing(n):
        pop = agents.Population(n, rate=rng.uniform(0.2, 0.6, n), pitch=rng.uniform(110, 880, n))
        pop.add_field("pan", rng.uniform(-1, 1, n))
        return pop, agents.Rhythm(pop, rate="rate", depth=0.3, rng=rng)

    with pinned_clock(60), offline.rendering():
        result["bank_s"] = {}
        for rows in KIND_ROWS:
            pop, breath = breathing(rows)
            voices = agents.Voices(pop, foreground=0, bank=rows, crowd=False)
            voices.bind(amp=breath, cutoff=(breath, 400.0, 2400.0), pitch="pitch", pan="pan")

            def frame(k, voices=voices):
                _state.start_time, _state.frame_num = 0.0, k
                voices.update()
                _state.run_frame_hooks()

            cpu(60, frame)  # every row faded in
            result["bank_s"][rows] = cpu(frame=frame) - result["idle_s"]
            voices = frame = None
            offline.render(0.3)
        pop, breath = breathing(AGENTS)
        crowd = agents.Voices(pop, foreground=0, bank=0)
        crowd.bind(amp=breath, pitch="pitch", pan="pan")

        def frame(k, voices=crowd):
            _state.start_time, _state.frame_num = 0.0, k
            voices.update()
            _state.run_frame_hooks()

        cpu(60, frame)
        result["crowd_s"] = cpu(frame=frame) - result["idle_s"]
        crowd = frame = None
        offline.render(0.3)
        voices = agents.Voices(pop, voice=plain_sine, foreground=VOICES, bank=256)
        voices.bind(amp=breath, cutoff=(breath, 400.0, 2400.0), pitch="pitch", pan="pan")
        update = []
        for k in range(200):
            _state.start_time, _state.frame_num = 0.0, k
            salience = -np.abs(pop.id - (k * 7) % AGENTS).astype(float)
            t = time.perf_counter()
            voices.update(salience)
            update.append(time.perf_counter() - t)
            _state.run_frame_hooks()
            offline.render(1 / 60)
        result["update_s"] = float(np.median(update[20:]))
        for synth in voices.instruments:
            synth.note_off()
        offline.render(0.3)
    sizes = np.array(KIND_ROWS, dtype=float)
    slope, intercept = np.polyfit(sizes, [result["bank_s"][r] for r in KIND_ROWS], 1)
    result["row_s"] = float(slope)
    result["bank_intercept_s"] = float(intercept)
    result["row_cost"] = float(slope / result["analog_s"])  # in analog voices
    result["crowd_cost"] = result["crowd_s"] / result["analog_s"]
    return result


# --- 3. the whole loop ---------------------------------------------------------------------


def lost_buffers(deficit: list[float]) -> tuple[float, float]:
    """``(lost, end-to-end residual)`` from the buffer deficit per frame, as bench_sound does.

    The deficit is the buffers expected from the stream clock minus the buffers rendered. A
    lost buffer is a step of +1 in the medians of half-second windows, net of the device
    clock's steady drift; the residual is the whole run's change net of that drift.
    """
    window = FRAME_HZ // 2
    d = np.array(deficit)
    medians = np.median(d[: len(d) // window * window].reshape(-1, window), axis=1)
    jumps = np.diff(medians)
    drift = float(np.median(jumps))
    steps = jumps - drift
    lost = float(np.round(steps[steps > 0.5]).sum())
    residual = float(d[-1] - d[0] - drift / window * (len(d) - 1))
    return lost, residual


def sounding(voices) -> tuple[int, int, int, int]:
    """What the kernel sounds for ``voices`` now: its held slot notes, their release tails,
    the bank's rows sounding in its last chunk, and the agents in the crowd."""
    from kiln.sound import _shared

    block = _shared.block
    table = block[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(_shared.MAX_VOICES, -1)
    active = table[:, _shared.V_ACTIVE] != 0.0
    slots = np.isin(table[:, _shared.V_INSTR], [i._slot for i in voices.instruments])
    gate = table[:, _shared.V_GATE] > 0.0
    bank = active & (table[:, _shared.V_KIND] == _shared.KIND_BANK) & gate
    rows = int(table[bank, _shared.V_STATE + _shared.AG_ROWS].sum())
    crowd = 0
    if voices._crowd is not None:
        crowd = int(block[_shared.param(voices._crowd._slot, _shared.P_CTRL)])
    return int((active & slots & gate).sum()), int((active & slots & ~gate).sum()), rows, crowd


class Mood(agents.Agent):
    """Scatters when crowded, flocks otherwise: the tree sets ``mode``, steering reads it."""

    mode: int = 0

    @agents.condition
    def crowded(self):
        count = 0
        for _ in self.neighbours:
            count += 1
        return count > 12

    @agents.leaf
    def scatter(self):
        self.mode = 1
        return agents.RUNNING

    @agents.leaf
    def flock(self):
        self.mode = 0
        return agents.RUNNING

    tree = agents.Selector(agents.Sequence(crowded, scatter), flock)


def part_loop(seconds: float) -> dict:
    import kiln
    from kiln._window import GlfwWindow
    from kiln.sound import _shared

    block = _shared.block
    w, h = WORLD

    class Loop(kiln.App):
        def setup(self):
            kiln.clock.target_fps = FRAME_HZ
            self.rng = np.random.default_rng(1987)
            heading = self.rng.uniform(0, 2 * np.pi, AGENTS)
            self.pop = Mood.population(
                AGENTS,
                pos=self.rng.uniform((0.2 * w, 0.2 * h), (0.8 * w, 0.8 * h), (AGENTS, 2)),
                vel=np.column_stack([np.cos(heading), np.sin(heading)]) * CRUISE,
            )
            self.pop.sense(SIGHT)
            Mood.run(self.pop)  # compiled (or loaded from the cache) here, not in a frame
            self.pop.add_field("rate", self.rng.uniform(0.2, 0.6, AGENTS))
            self.pop.add_field("pitch", 110.0 * 2 ** self.rng.uniform(0, 3, AGENTS))
            self.pop.add_field("pan", np.zeros(AGENTS))
            self.breath = agents.Rhythm(self.pop, rate="rate", depth=0.3, rng=self.rng)
            self.listener = np.array([w / 2, h / 2])
            self.voices = agents.Voices(self.pop, foreground=VOICES, bank=BANK, margin=8.0)
            self.voices.bind(
                amp=self.breath, cutoff=(self.breath, 400.0, 2400.0), pitch="pitch", pan="pan"
            )
            self.counts = []  # per frame: held voices, release tails, bank rows sounding, crowd
            self.steps = 0
            self.start = time.perf_counter()
            self.cpu0 = time.process_time()
            self.timing = collections.defaultdict(list)
            self.work, self.starts, self.deficit = [], [], []
            self.u0 = 0.0

        def tick(self, name, t0):
            t1 = time.perf_counter()
            self.timing[name].append((t1 - t0) * 1e3)
            return t1

        def step(self, dt):
            pop = self.pop
            t = time.perf_counter()
            pop.sense(SIGHT)
            t = self.tick("sense", t)
            Mood.run(pop)
            t = self.tick("tree", t)
            apart = 3.0 * agents.separate(pop, SPACE)
            together = apart + 1.2 * agents.align(pop, SIGHT) + 0.12 * agents.cohere(pop, SIGHT)
            force = np.where((pop.mode == 1)[:, None], apart, together)
            force += agents.wander(pop, 120.0, self.rng)
            speed = np.linalg.norm(pop.vel, axis=1, keepdims=True)
            force += (pop.vel * (CRUISE / np.maximum(speed, 1e-9)) - pop.vel) * 0.8
            centre = np.array([w, h]) / 2
            out = np.linalg.norm((pop.pos - centre) / centre, axis=1)
            turn = np.clip((out - 0.8) / 0.2, 0, 1) ** 2 * 3.0
            force += turn[:, None] * agents.seek(pop, centre, CRUISE)
            t = self.tick("steer", t)
            pop.vel += force * dt
            pop.step(dt, MAX_SPEED)
            self.tick("step", t)
            self.steps += 1

        def hear(self):
            """``Voices.update``: 8 slots to the agents nearest the listener, the next 256 as
            bank partials, everyone else the crowd; then what the kernel sounds."""
            t = time.perf_counter()
            pop = self.pop
            pop.pan[:] = np.clip((pop.pos[:, 0] - w / 2) / (w / 2), -1.0, 1.0)
            self.voices.update(salience=-np.linalg.norm(pop.pos - self.listener, axis=1))
            self.tick("voices", t)
            self.counts.append(sounding(self.voices))

        def update(self):
            self.u0 = time.perf_counter()
            if self.u0 - self.start >= seconds:
                kiln.exit()
            for dt in kiln.clock.fixed_steps(FRAME_HZ):
                self.step(dt)
            self.hear()
            if block[_shared.H_CALLS] > 0:
                expected = (block[_shared.H_TLAST] - block[_shared.H_T0]) * SAMPLE_RATE / BUFFER + 1
                self.deficit.append(expected - block[_shared.H_CALLS])

        def draw(self):
            t = time.perf_counter()
            self.starts.append(t)
            pop = self.pop
            breath = 1.0 + self.breath.value()
            crowd = 0.0 if pop.senses is None else pop.senses.count / 24.0
            heat = np.clip(crowd, 0.0, 1.0) * np.ones(len(pop))
            color = np.column_stack(
                [60 + 195 * heat, 90 + 100 * heat, 220 - 160 * heat, 200 * heat + 55]
            )
            kiln.background(10, 10, 20)
            kiln.circles(pop.pos, 2.0 * breath, color)
            end = self.tick("draw", t)
            self.work.append((end - self.u0) * 1e3)

    kiln.master.volume = 0.0
    kiln.SoundStream().open(sample_rate=SAMPLE_RATE, buffer_size=BUFFER)
    app = Loop()
    window = GlfwWindow(int(w), int(h), title="bench: agents seen and heard", vsync=False)
    try:
        window.loop(app)
    finally:
        window.close()
    time.sleep(0.05)
    wall = time.perf_counter() - app.start
    cpu = time.process_time() - app.cpu0
    calls = block[_shared.H_CALLS]
    span = block[_shared.H_TLAST] - block[_shared.H_T0]
    expected = span * SAMPLE_RATE / BUFFER + 1
    kiln.SoundStream().close()
    lost, residual = lost_buffers(app.deficit)
    work = np.array(app.work[10:])  # past the first frames' warm-up
    period = np.diff(app.starts)[10:] * 1e3

    def stats(a):
        return {
            "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)),
            "max": float(a.max()),
        }

    counts = np.array(app.counts[FRAME_HZ:])  # past the first second's start
    return {
        "agents": AGENTS,
        "voices": VOICES,
        "bank": BANK,
        "sounding": {
            name: {"median": float(np.median(c)), "max": float(c.max()), "min": float(c.min())}
            for name, c in zip(("held", "tails", "partials", "crowd"), counts.T, strict=True)
        },
        "frames": len(work),
        "seconds": float(wall),
        "work_ms": stats(work),
        "period_ms": stats(period),
        "fps": float(1e3 / np.mean(period)),
        "late_frames": int((period > 1.5 * FRAME_GATE_MS).sum()),
        "parts_ms": {k: float(np.median(v[10:])) for k, v in app.timing.items()},
        "process_cpu_share": float(cpu / wall),
        "buffers": float(calls),
        "expected_buffers": float(expected),
        "lost_buffers_raw": float(expected - calls),
        "lost_buffers": lost,
        "end_to_end_residual": residual,
    }


# --- 4. seen and heard: the phase error -------------------------------------------------

PHASE_GATE_MS = 2.0
CARRIER_HZ = 1000.0  # the breathing voice's pitch: its envelope is demodulated there
# Each case: fps, seconds, the rate changes (frame -> rate, or fixed step -> rate), keywords.
PHASE_CASES = {
    "60 fps, 30 s, 3 rate changes": (60, 30.0, {433: 2.0, 905: 0.7, 1344: 1.6}, {}),
    "60 fps, 30 s, changes on consecutive frames": (
        60,
        30.0,
        {600: 2.2, 601: 0.6, 602: 1.4, 1200: 0.9, 1201: 2.5},
        {},
    ),
    "144 fps, 15 s, changes on 6 consecutive frames": (
        144,
        15.0,
        {1440 + i: rate for i, rate in enumerate([2.2, 0.4, 1.9, 0.6, 2.5, 1.2])},
        {},
    ),
    "60 fps, 12 s, lookahead 5 ms, display latency 30 ms": (
        60,
        12.0,
        {300: 2.0, 301: 0.8},
        {"lookahead": 0.005, "latency": 0.03},
    ),
    "30 fps, 10 s, changes in fixed steps": (
        30,
        10.0,
        {300: 2.0, 301: 0.8, 450: 1.5},
        {"steps": True},
    ),
    "144 fps, 10 s, changes in fixed steps": (
        144,
        10.0,
        {300: 2.0, 301: 0.8, 450: 1.5},
        {"steps": True},
    ),
    "bank partial, 60 fps, 30 s, 3 rate changes": (
        60,
        30.0,
        {433: 2.0, 905: 0.7, 1344: 1.6},
        {"tier": "bank"},
    ),
    "bank partial, 144 fps, 15 s, changes on 6 consecutive frames": (
        144,
        15.0,
        {1440 + i: rate for i, rate in enumerate([2.2, 0.4, 1.9, 0.6, 2.5, 1.2])},
        {"tier": "bank"},
    ),
}


def plain_sine():
    """A Synth reduced to one sine: the envelope of its note is its gain, the rule."""
    import kiln

    synth = kiln.Synth()
    synth.osc1_wave, synth.osc2_level, synth.drift, synth.drive = "sine", 0.0, 0.0, 0.0
    synth.filter_type, synth.cutoff, synth.attack, synth.release = "lp", 20000.0, 0.0, 0.01
    return synth


def breathing_run(
    fps, seconds, changes, *, steps=False, lookahead=None, latency=0.0, tier="foreground"
):
    """One breathing agent, drawn and heard offline, frame by frame as record_visual does.

    A frame loop of its own: ``App.update`` changes the rates (at the frames in
    ``changes``, or with ``steps`` inside the fixed steps of those numbers) and calls
    ``voices.update``; the frame hooks run; ``App.draw`` reads ``breath.value()``; then
    1/fps of sound is rendered, inside ``offline.rendering``. Needs ``KILN_AUDIO=offline``.
    The agent is heard in the foreground, as a plain sine voice, or with ``tier="bank"``
    as a partial of the bank (a sine too).

    Returns the audio (mono), the sample clock at its first sample, the sample rate, the
    limiter's latency in samples, and the drawing: ``(heard time, value, rate in force)``
    per frame.
    """
    import kiln
    from kiln import _state, agents
    from kiln.agents import rhythm
    from kiln.sound import _shared, offline
    from kiln.testing import pinned_clock

    pop = agents.Population(1, rate=1.0, pitch=CARRIER_HZ)
    breath = agents.Rhythm(pop, rate="rate", depth=0.5)

    audio, drawn = [], []
    if lookahead is not None:
        kiln.master.limiter.lookahead = lookahead
    kiln.master.display_latency = latency
    try:
        with pinned_clock(fps), offline.rendering():
            if tier == "bank":
                voices = agents.Voices(pop, foreground=0, bank=1, crowd=False)
            else:
                voices = agents.Voices(pop, voice=plain_sine, foreground=1, crowd=False)
            voices.bind(amp=breath, pitch="pitch")
            start = float(_shared.block[_shared.H_FRAMES])
            for frame in range(int(seconds * fps)):
                _state.start_time, _state.frame_num = 0.0, frame  # the pinned clock's frame
                if steps:  # App.update: the rates change inside fixed steps
                    for _ in kiln.clock.fixed_steps(60):
                        k = round(kiln.clock.step_time * 60)
                        if k in changes:
                            pop.rate[:] = changes[k]
                elif frame in changes:
                    pop.rate[:] = changes[frame]
                voices.update()
                _state.run_frame_hooks()
                now = breath._now()  # App.draw, and the rate in force there
                drawn.append((now, float(breath.value()[0]), breath._segment_at(0, now)[2]))
                audio.append(offline.render(1 / fps)[:, 0])
            for synth in voices.instruments:
                synth.note_off()
        compensation = _shared.limiter_latency()
    finally:
        kiln.master.limiter.lookahead = 0.002
        kiln.master.display_latency = 0.0
        # A run's end, as Kiln's reset hooks have it: the clocks it latched go, so the next
        # run does not start on this one's pair of clocks.
        rhythm._end_of_run()
    sr = float(_shared.block[_shared.H_SR])
    return np.concatenate(audio).astype(np.float64), start, sr, compensation, np.array(drawn)


def zero_crossings(t, y):
    """The times ``y`` crosses 0 (linearly between samples) and which way: 1 up, -1 down."""
    up = y >= 0.0
    i = np.flatnonzero(up[:-1] != up[1:])
    return t[i] + (y[i] / (y[i] - y[i + 1])) * (t[i + 1] - t[i]), np.where(up[i + 1], 1, -1)


def phase_error_ms(audio, start, sr, compensation, drawn, skip=1.0):
    """The phase error between the drawing and the sound, in ms, measured two ways.

    The drawing's times are ``master.time``'s, ``display_latency`` included: a frame
    drawn at ``t`` is seen that much later, when the sound made for ``t`` is heard. So the
    frame drawn at ``t`` is set against the sound at ``t`` of the sample clock, and a
    picture that leads the sound by the latency, as the knob asks, has no error.

    Returns the largest time between the drawing's and the sound's crossings of their
    middle, and the least phase error the frames' values imply between the crossings.
    """
    depth = 0.5
    n = len(audio)
    # The envelope: demodulated at the voice's 1 kHz, then averaged over one carrier
    # period twice, centred (no delay; it smooths over 2 ms, so a kink stays sharp).
    t = np.arange(n) / sr
    period = np.ones(int(round(sr / CARRIER_HZ)))
    twice = np.convolve(period, period)
    twice /= twice.sum()
    i = np.convolve(audio * np.cos(2 * np.pi * CARRIER_HZ * t), twice, "same")
    q = np.convolve(audio * np.sin(2 * np.pi * CARRIER_HZ * t), twice, "same")
    envelope = 2.0 * np.hypot(i, q)
    # output sample i left the limiter `compensation` samples after it was made, and was
    # made at the heard time of the sample clock (master.time less display_latency)
    heard = (start + np.arange(n) - compensation) / sr
    lo, hi = heard[0] + skip, heard[-1] - 0.5
    keep = (heard > lo) & (heard < hi)
    middle = 0.5 * (envelope[keep].max() + envelope[keep].min())
    ta, sa = zero_crossings(heard[keep], envelope[keep] - middle)
    tv, sv = zero_crossings(drawn[:, 0], drawn[:, 1])
    inside = (tv > lo + 0.1) & (tv < hi - 0.1)
    tv, sv = tv[inside], sv[inside]
    heard_inside = np.count_nonzero((ta > lo + 0.1) & (ta < hi - 0.1))
    assert len(tv) > 10 and abs(len(tv) - heard_inside) <= 1  # one crossing heard for each seen
    errors = [np.abs(ta[sa == sign] - t).min() for t, sign in zip(tv, sv, strict=True)]
    # Between the crossings, frame by frame: the sound's swing, (envelope / middle - 1),
    # against the drawn value. A phase error of e seconds moves the value by at most
    # 2 pi rate depth e, so the gap over that bound is the least phase error it implies.
    frames = (drawn[:, 0] > lo) & (drawn[:, 0] < hi)
    swing = np.interp(drawn[frames, 0], heard[keep], envelope[keep]) / middle - 1.0
    rate = np.maximum(drawn[frames, 2], 1e-3)  # the rate in force at each frame
    gap = np.abs(swing - drawn[frames, 1]) / (2.0 * np.pi * rate * depth)
    return 1e3 * max(errors), 1e3 * gap.max()


def part_phase() -> dict:
    """Every phase case, offline: the error by crossings and by frames, in ms."""
    out = {}
    for name, (fps, seconds, changes, options) in PHASE_CASES.items():
        run = breathing_run(fps, seconds, changes, **options)
        crossings, frames = phase_error_ms(*run)
        out[name] = {"crossings_ms": crossings, "frames_ms": frames}
    return out


# --- the report ----------------------------------------------------------------------------


def ms(seconds: float) -> str:
    return f"{seconds * 1e3:.3f}"


def report_text(r: dict) -> str:
    """The probe's report as markdown."""
    lines = [f"# Kiln multimodal agents: probe ({r['date']})", ""]
    lines += [
        "Written by `bench/agents_av.py --probe` (plan item 1, "
        "`2026-10-10-kiln-multimodal-agents`).",
        "",
        "## Machine and load",
        "",
        f"- `uptime` at start: `{r['uptime_start']}`",
        f"- `uptime` at end: `{r['uptime_end']}`",
        "- 1-minute load before each part: "
        + ", ".join(f"{k} {v['load']:.2f}" for k, v in r["gauges"].items())
        + f" (quiet: below {LOAD_QUIET})",
        f"- load gauge, `bench/agents.py` tree tick median ms (quiet: {GAUGE_QUIET_MS:.3f}): "
        + ", ".join(f"{k} {v['tick']:.3f}" for k, v in r["gauges"].items()),
        f"- verdict: {r['verdict']}",
        f"- {BUFFER}-frame buffers at {SAMPLE_RATE} Hz = {BUFFER_S * 1e3:.3f} ms; "
        f"{os.cpu_count()} cpus",
        "",
    ]
    bank = r["bank"]
    lines += [
        "## 1. One bank partial (scratch cfunc, called through the function table)",
        "",
        "CPU per buffer in ms (`thread_time`), median / fastest of 25 runs of 40 buffers.",
        "",
        "| partials | sine median | sine fastest | table median | table fastest |",
        "|---:|---:|---:|---:|---:|",
    ]
    for i, count in enumerate(BANK_SIZES):
        s, t = bank["kinds"]["sine"]["rows"][i], bank["kinds"]["table"]["rows"][i]
        lines.append(
            f"| {count} | {ms(s['median_s'])} | {ms(s['fastest_s'])} | "
            f"{ms(t['median_s'])} | {ms(t['fastest_s'])} |"
        )
    lines += ["", "Linear fit over the sizes (slope = the cost of one more partial):", ""]
    lines += [
        "| kind | basis | us per partial per buffer | ns per partial per sample "
        "| partials in 25% of a core |",
        "|---|---|---:|---:|---:|",
    ]
    for kind in ("sine", "table"):
        for basis, key in (("median", "median_fit"), ("fastest", "fastest_fit")):
            slope = bank["kinds"][kind][key]["slope_s"]
            fit = BANK_SHARE * BUFFER_S / slope
            lines.append(
                f"| {kind} | {basis} | {slope * 1e6:.3f} | {slope / BUFFER * 1e9:.2f} "
                f"| {fit:,.0f} |"
            )
    lines += [""]
    slots = r["slots"]
    base = slots["0"]["held_median_s"]
    lines += [
        "## 2. Slot instruments (real kernel, offline)",
        "",
        "Kernel CPU per buffer (`thread_time` around `mix`): median / fastest / p95 of 400 "
        "buffers held; median with every instrument's cutoff, volume and pan moved once "
        "every 3 buffers (a 60 Hz frame). Share is of the buffer's real-time budget.",
        "",
        "| config | voices | instruments | held median ms | share | fastest ms | p95 ms "
        "| moving median ms | share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for config in SLOT_CONFIGS:
        s = slots[config]
        lines.append(
            f"| {config} | {s['voices']} | {s['instruments']} | {ms(s['held_median_s'])} | "
            f"{s['held_median_s'] / BUFFER_S:.1%} | {ms(s['held_fastest_s'])} | "
            f"{ms(s['held_p95_s'])} | {ms(s['moving_median_s'])} | "
            f"{s['moving_median_s'] / BUFFER_S:.1%} |"
        )
    lines += ["", f"Idle kernel (no instrument): {ms(base)} ms per buffer.", ""]
    for few, many in (("1x8", "8x1"), ("1x16", "16x1")):
        a, b = slots[few], slots[many]
        extra = b["held_median_s"] - a["held_median_s"]
        extra_fast = b["held_fastest_s"] - a["held_fastest_s"]
        lines.append(
            f"- {many} against {few}: {ms(extra)} ms more per buffer at the median "
            f"({ms(extra_fast)} fastest), {extra / BUFFER_S:+.1%} of a core, "
            f"{extra / (b['instruments'] - 1) * 1e6:.1f} us per extra instrument."
        )
    lines += [
        f"- one control write (`synth.cutoff = x`, Python): "
        f"{slots['8x1']['control_write_us']:.1f} us",
        "",
    ]
    kinds = r.get("kinds")
    if kinds:
        lines += [
            "## 2b. The bank and the crowd (real kernel, offline)",
            "",
            "Kernel CPU per buffer above idle, median of 300 buffers; every partial breathing",
            "by a rhythm bound to its loudness and brightness, its table published every 3",
            "buffers (a 60 Hz frame).",
            "",
            "| bank rows | ms per buffer | share of a core |",
            "|---:|---:|---:|",
        ]
        for rows, cost in kinds["bank_s"].items():
            lines.append(f"| {rows} | {ms(cost)} | {cost / BUFFER_S:.1%} |")
        lines += [
            "",
            f"- one analog voice: {kinds['analog_s'] * 1e6:.1f} us per buffer",
            f"- one partial (the slope): {kinds['row_s'] * 1e6:.3f} us per buffer, "
            f"{kinds['row_cost']:.4f} of an analog voice (1/{1 / kinds['row_cost']:.0f})",
            f"- the crowd of {AGENTS:,}: {kinds['crowd_s'] * 1e6:.1f} us per buffer, "
            f"{kinds['crowd_cost']:.3f} of an analog voice",
            f"- `Voices.update` at {AGENTS:,} agents ({VOICES} slots, a bank of {BANK}, the "
            f"crowd): {kinds['update_s'] * 1e3:.2f} ms median",
            "",
        ]
    loop = r["loop"]
    lines += [
        f"## 3. The loop: {loop['agents']:,} agents, {loop['voices']} voices sounding",
        "",
        f"{loop['frames']} frames over {loop['seconds']:.1f} s at a {FRAME_HZ} fps target, "
        "audio device at gain 0, window with vsync off.",
        "",
        "| | median | p95 | max |",
        "|---|---:|---:|---:|",
        "| frame work ms (update to end of draw; no GPU or present time) | "
        f"{loop['work_ms']['median']:.2f} | "
        f"{loop['work_ms']['p95']:.2f} | {loop['work_ms']['max']:.2f} |",
        f"| frame period ms | {loop['period_ms']['median']:.2f} | "
        f"{loop['period_ms']['p95']:.2f} | {loop['period_ms']['max']:.2f} |",
        "",
        f"- achieved {loop['fps']:.1f} fps, {loop['late_frames']} frames later than "
        f"{1.5 * FRAME_GATE_MS:.0f} ms; process CPU "
        f"{loop['process_cpu_share']:.0%} of one core "
        "(main thread plus the audio thread)",
        "- median ms per part: " + ", ".join(f"{k} {v:.2f}" for k, v in loop["parts_ms"].items()),
        "- sounding (median, max): "
        + ", ".join(
            f"{k} {v['median']:.0f}, {v['max']:.0f}" for k, v in loop.get("sounding", {}).items()
        ),
        f"- buffers: {loop['buffers']:.0f} rendered, {loop['expected_buffers']:.1f} expected "
        f"from the stream clock ({loop['lost_buffers_raw']:.2f} short); "
        f"**lost {loop['lost_buffers']:.0f}** (end to end net of drift "
        f"{loop['end_to_end_residual']:+.2f})",
        "",
    ]
    return "\n".join(lines)


def probe(args) -> None:
    if args.wait_load:
        wait_for_quiet(args.wait_load)
    result = {"date": datetime.date.today().isoformat(), "uptime_start": uptime(), "gauges": {}}

    def measure(name, *part):
        load = os.getloadavg()[0]
        result["gauges"][name] = {"load": load, "tick": gauge_ms()}
        print(
            f"[{name}] load {load:.2f}, gauge {result['gauges'][name]['tick']:.3f} ms", flush=True
        )
        return run_part(*part)

    result["bank"] = measure("bank", "bank")
    result["kinds"] = measure("kinds", "kinds")
    result["slots"] = {c: measure(f"slots {c}", "slots", c) for c in SLOT_CONFIGS}
    result["loop"] = measure("loop", "loop", "--seconds", str(args.seconds))
    result["uptime_end"] = uptime()
    worst = max(g["load"] for g in result["gauges"].values())
    tick = max(g["tick"] for g in result["gauges"].values())
    state = "quiet" if worst < LOAD_QUIET else "loaded"
    result["verdict"] = (
        f"{state}: worst 1-minute load {worst:.2f} (threshold {LOAD_QUIET}), "
        f"worst gauge {tick:.3f} ms against {GAUGE_QUIET_MS:.3f} ms quiet "
        f"({tick / GAUGE_QUIET_MS:.1f}x)"
    )
    text = report_text(result)
    path = (
        pathlib.Path(args.report).expanduser()
        if args.report
        else (REPORT_DIR / f"probe-{result['date']}.md")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.with_suffix(".json").write_text(json.dumps(result, indent=2))
    print(text)
    print(f"report written to {path}")


def check(args) -> int:
    """A stub of the plan's acceptance: frame work p95 at most 16.7 ms, 0 lost buffers."""
    load = os.getloadavg()[0]
    print(
        f"load average {load:.2f}; {AGENTS} agents, {VOICES} slot voices, a bank of {BANK} and"
        f" the crowd, {args.seconds:.0f} s"
    )
    r = run_part("loop", "--seconds", str(args.seconds))
    frame_ok = r["work_ms"]["p95"] <= FRAME_GATE_MS
    lost_ok = r["lost_buffers"] == 0 and abs(r["end_to_end_residual"]) < 0.5
    print(
        f"{'PASS' if frame_ok else 'FAIL'}  frame work p95 {r['work_ms']['p95']:.2f} ms "
        f"<= {FRAME_GATE_MS:.1f} ms (median {r['work_ms']['median']:.2f}, "
        f"max {r['work_ms']['max']:.2f})"
    )
    print(f"{'PASS' if lost_ok else 'FAIL'}  0 lost buffers (lost {r['lost_buffers']:.0f})")
    print(
        "      sounding (median, max): "
        + ", ".join(f"{k} {v['median']:.0f}, {v['max']:.0f}" for k, v in r["sounding"].items())
        + f"; process CPU {100 * r['process_cpu_share']:.0f}% of one core"
    )
    phase = run_part("phase")  # offline, so the load does not move it
    worst = max(max(case.values()) for case in phase.values())
    phase_ok = worst <= PHASE_GATE_MS
    print(f"{'PASS' if phase_ok else 'FAIL'}  phase error {worst:.3f} ms <= {PHASE_GATE_MS} ms")
    for name, case in phase.items():
        print(
            f"      {name}: {case['crossings_ms']:.3f} ms by crossings, "
            f"{case['frames_ms']:.3f} ms by frames"
        )
    if not phase_ok:
        return 1
    if frame_ok and lost_ok:
        return 0
    return 2 if load > LOAD_INCONCLUSIVE else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--probe", action="store_true", help="measure the three costs, write a report"
    )
    parser.add_argument("--check", action="store_true", help="exit 1 if a gate fails")
    parser.add_argument("--seconds", type=float, help="length of the loop run (probe 30, check 60)")
    parser.add_argument(
        "--wait-load",
        type=float,
        default=0.0,
        metavar="S",
        help="wait up to S s for a quiet machine",
    )
    parser.add_argument("--report", metavar="FILE", help="where the probe writes its report")
    parser.add_argument("--part", nargs="+", help=argparse.SUPPRESS)  # one part, in a subprocess
    args = parser.parse_args()

    if args.part:
        name, *rest = args.part
        if name == "bank":
            out = part_bank()
        elif name == "slots":
            out = part_slots(rest[0])
        elif name == "kinds":
            out = part_kinds()
        elif name == "phase":
            os.environ["KILN_AUDIO"] = "offline"  # before kiln is imported: no device
            out = part_phase()
        else:
            out = part_loop(args.seconds)
        print(json.dumps(out))
    elif args.probe:
        args.seconds = args.seconds or 30.0
        probe(args)
    elif args.check:
        args.seconds = args.seconds or 60.0
        sys.exit(check(args))
    else:
        parser.error("give --probe or --check")


if __name__ == "__main__":
    main()
