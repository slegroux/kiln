"""``agents.Rhythm`` and ``agents.Wave``: a periodic quantity per agent, as a rule of time."""

import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import at

import kiln
from kiln import _state, agents
from kiln.testing import pinned_clock, render_frames


def make(n=50, **kwargs):
    rng = np.random.default_rng(7)
    pop = agents.Population(n, breath_rate=rng.uniform(0.2, 0.6, n))
    return pop, agents.Rhythm(pop, rate="breath_rate", depth=0.3, rng=rng, **kwargs)


def circular(a, b):
    """The shortest signed distance from ``b`` to ``a`` on the circle of phases."""
    return (a - b + 0.5) % 1.0 - 0.5


# --- the waves


@pytest.mark.parametrize(
    "wave, expected",
    [
        (agents.Wave.SINE, [0.0, 1.0, 0.0, -1.0]),
        (agents.Wave.TRIANGLE, [0.0, 1.0, 0.0, -1.0]),
        (agents.Wave.SAW, [0.0, 0.5, -1.0, -0.5]),
        (agents.Wave.SQUARE, [1.0, 1.0, -1.0, -1.0]),
    ],
)
def test_waves_start_at_zero_and_rise_except_the_square_which_starts_high(wave, expected):
    pop = agents.Population(1)
    r = agents.Rhythm(pop, rate=1.0, wave=wave)
    # one cycle per second from phase 0 at time 0, read at quarter cycles
    got = [float(r.value(time=t)[0]) for t in (0.0, 0.25, 0.5, 0.75)]
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_waves_stay_between_minus_one_and_one_and_a_mode_takes_its_name():
    pop = agents.Population(1)
    for wave in agents.Wave:
        r = agents.Rhythm(pop, rate=1.0, wave=str(wave), name=f"r_{wave.value}")
        v = np.array([r.value(time=t)[0] for t in np.linspace(0, 3, 301)])
        assert v.min() >= -1.0 - 1e-12 and v.max() <= 1.0 + 1e-12
    with pytest.raises(ValueError, match="not a Wave"):
        agents.Rhythm(pop, rate=1.0, wave="wobble", name="other")
    assert agents.Wave("SINE") is agents.Wave.SINE


def test_depth_scales_the_wave_and_zero_is_silence():
    pop = agents.Population(3, depth=np.array([0.0, 0.5, 2.0]))
    r = agents.Rhythm(pop, rate=1.0, depth="depth")
    np.testing.assert_allclose(r.value(time=0.0), 0.0, atol=1e-12)
    np.testing.assert_allclose(r.value(time=0.25), [0.0, 0.5, 2.0], atol=1e-12)


# --- the clock


def phases_on_a_pinned_clock():
    pop, r = make()
    out = []
    with pinned_clock(60):
        for frame in (30, 90):
            at(frame)
            r.anchor()
            out.append(r.phase())
    return pop, out


def test_it_reads_kilns_clock():
    pop, (first, second) = phases_on_a_pinned_clock()
    expected = circular(pop.breath_rate % 1.0, 0.0)  # a second of the rate, round the circle
    np.testing.assert_allclose(circular(circular(second, first), expected), 0.0, atol=1e-9)


def test_the_clock_goes_back_and_the_phases_carry_over():
    pop = agents.Population(2, speed=np.array([0.3, 0.7]))
    r = agents.Rhythm(pop, rate="speed")
    with pinned_clock(60):
        at(120)  # two seconds into a run
        r.anchor()
        before = r.phase()
        at(0)  # a new run starts the clock again
        assert r.anchor().tolist() == [0, 1]
        np.testing.assert_allclose(r.phase(), before, atol=1e-12)
        at(30)
        np.testing.assert_allclose(circular(r.phase(), before), [0.15, 0.35], atol=1e-9)
        assert r.anchor().size == 0


# --- rate changes


@pytest.mark.parametrize("fps", [10, 30, 60, 144])
def test_a_rate_change_lands_at_its_time_at_any_frame_rate(fps):
    change, end = 1.013, 3.0
    pop = agents.Population(1, speed=0.3)
    r = agents.Rhythm(pop, rate="speed")
    changed = False
    for frame in range(int(end * fps) + 1):
        t = frame / fps
        if not changed and t >= change:
            pop.speed[:] = 0.9
            r.anchor(time=change)
            changed = True
        r.phase(time=t)  # reading, as often as the frame rate says, changes nothing
    ideal = (0.3 * change + 0.9 * (end - change)) % 1.0
    assert abs(r.phase(time=end)[0] - ideal) < 1e-9


def run_fixed_steps(fps, *, outside=False):
    """A sketch's frames on a pinned clock: 60 fixed steps a second, then the frame hooks.

    The rates change inside the 61st step, whose time is 1 s, with no call to the
    rhythm; with ``outside``, in ``App.update`` after the steps of the frame at 1 s.
    """
    pop = agents.Population(4, speed=0.3)
    r = agents.Rhythm(pop, rate="speed")
    steps, seen, inside = 0, [], []
    with pinned_clock(fps):
        for frame in range(3 * fps + 1):
            at(frame)
            for _ in kiln.clock.fixed_steps(60):
                steps += 1
                if steps == 61 and not outside:
                    assert kiln.clock.step_time == 1.0
                    pop.speed[1:] = [0.9, 0.0, 1.7]
                elif steps % 7 == 0:  # a step reads the rhythm at its own time
                    inside.append(r.phase().tobytes() == r.phase(kiln.clock.step_time).tobytes())
            if outside and frame == fps:
                pop.speed[1:] = [0.9, 0.0, 1.7]
            assert kiln.clock.step_time is None
            _state.run_frame_hooks()  # what the frame loop does after App.update
            seen.append(r.value())  # and what draw does
        assert kiln.clock.time == 3.0 and all(inside) and inside
        return r.phase(time=3.0), np.array(seen)


@pytest.mark.parametrize("outside", [False, True])
def test_a_rate_written_in_a_fixed_step_or_a_frame_lands_at_its_time_at_any_frame_rate(
    hooks, outside
):
    ideal = (0.3 * 1.0 + np.array([0.3, 0.9, 0.0, 1.7]) * 2.0) % 1.0
    phases = {}
    for fps in (30, 60, 144):
        phases[fps], seen = run_fixed_steps(fps, outside=outside)
        np.testing.assert_allclose(circular(phases[fps], ideal), 0.0, atol=1e-9)
        assert seen[fps:].std() > 0.05  # and they do move
    np.testing.assert_allclose(circular(phases[30], phases[144]), 0.0, atol=1e-9)
    first, _ = run_fixed_steps(144, outside=outside)
    assert first.tobytes() == phases[144].tobytes()


def test_a_change_with_no_reading_in_between_is_kept():
    pop = agents.Population(1, speed=0.3)
    r = agents.Rhythm(pop, rate="speed")
    pop.speed[:] = 0.9
    r.anchor(time=1.0)
    np.testing.assert_allclose(r.phase(time=3.0), (0.3 * 1.0 + 0.9 * 2.0) % 1.0, atol=1e-12)


def test_reading_before_a_change_sees_the_old_segment():
    pop = agents.Population(1, speed=0.3)
    r = agents.Rhythm(pop, rate="speed")
    pop.speed[:] = 0.9
    r.anchor(time=1.0)  # placed ahead of the readings
    np.testing.assert_allclose(r.phase(time=0.8), 0.24, atol=1e-12)
    np.testing.assert_allclose(r.phase(time=1.5), 0.3 + 0.45, atol=1e-12)
    assert pop.rhythm_ring[0, 0].tolist() == [0.0, 0.0, 0.3] and pop.rhythm_rate[0] == 0.9


def test_outside_a_sketch_reading_after_an_unrecorded_change_says_to_anchor():
    pop = agents.Population(3, speed=1.0)
    r = agents.Rhythm(pop, rate="speed")
    pop.speed[1] = 2.0
    with pytest.raises(RuntimeError, match=r"1 rate\(s\) changed .* call rhythm.anchor\(\)"):
        r.phase(time=1.0)
    pop.speed[1] = np.nan
    with pytest.raises(ValueError, match="rate must be"):
        r.value(time=1.0)
    with pytest.raises(ValueError, match="rate must be"):
        r.anchor(time=1.0)
    assert pop.rhythm_rate.tolist() == [1.0, 1.0, 1.0]  # a refused anchoring changes nothing
    pop.speed[1] = 2.0
    assert r.anchor(time=0.5).tolist() == [1]
    assert r.anchor(time=0.6).size == 0


def test_the_phase_never_jumps_when_a_rate_changes():
    rng = np.random.default_rng(3)
    n, dt = 200, 1 / 60
    pop = agents.Population(n, speed=rng.uniform(0.0, 3.0, n))
    r = agents.Rhythm(pop, rate="speed", rng=rng)
    jumps = []
    with pinned_clock(60):
        at(0)
        before = r.phase()
        for frame in range(1, 600):
            at(frame)
            old = pop.speed.copy()
            if frame % 7 == 0:  # many agents change rate, by a lot
                change = rng.random(n) < 0.5
                pop.speed[change] = rng.uniform(0.0, 3.0, change.sum())
            r.anchor()
            after = r.phase()
            bound = np.maximum(old, pop.speed) * dt + 1e-9
            jumps.append((np.abs(circular(after, before)) - bound).max())
            before = after
    assert max(jumps) <= 0


def test_a_rate_of_zero_holds_the_phase():
    pop = agents.Population(1, speed=1.0)
    r = agents.Rhythm(pop, rate="speed")
    pop.speed[:] = 0.0
    r.anchor(time=0.3)
    held = r.phase(time=0.3)
    np.testing.assert_allclose(r.phase(time=5.0), held)
    np.testing.assert_allclose(held, 0.3)


def run_pinned(frames=240, fps=60):
    pop, r = make()
    out = []
    with pinned_clock(fps):
        for frame in range(frames):
            at(frame)
            if frame == 100:
                pop.breath_rate = pop.breath_rate * 1.7
            r.anchor()
            out.append(r.value())
    return np.array(out)


def test_two_runs_on_a_pinned_clock_are_identical():
    first, second = run_pinned(), run_pinned()
    assert first.tobytes() == second.tobytes()
    assert first.std() > 0.05  # and they do move


@pytest.mark.gpu
def test_two_runs_of_an_app_on_a_pinned_clock_are_identical():
    class Breather(kiln.App):
        def setup(self):
            self.pop, self.rhythm = make()
            self.seen = []

        def update(self):
            if kiln.clock.frame == 10:
                self.pop.breath_rate = self.pop.breath_rate * 1.7  # the frame loop anchors it

        def draw(self):
            kiln.background(0)
            self.seen.append(self.rhythm.value().copy())

    runs = []
    for _ in range(2):
        with pinned_clock(60):
            app = Breather()
            render_frames(app, frames=30, size=(32, 32))
        runs.append(np.array(app.seen))
    assert runs[0].tobytes() == runs[1].tobytes()
    assert len(runs[0]) == 30 and runs[0].std() > 0


class Writer(kiln.App):
    """Changes the rates at 1 s, where ``where`` says, and reads the rhythm every frame."""

    def __init__(self, fps, where):
        self.fps, self.where = fps, where

    def setup(self):
        self.pop = agents.Population(3, speed=0.3)
        self.rhythm = agents.Rhythm(self.pop, rate="speed")

    def change(self):
        if self.where == "spawn":
            self.pop.spawn(2, speed=0.9)
        else:
            self.pop.speed[1:] = [0.9, 1.6]

    def mouse_moved(self, x, y):
        if self.where == "callback":
            self.change()

    def update(self):
        frame = kiln.clock.frame
        if self.where == "call_soon" and frame == self.fps - 1:
            kiln.call_soon(self.change)  # runs at the top of the frame at 1 s
        if self.where in ("update", "spawn") and frame == self.fps:
            self.change()
        self.rhythm.value()  # write then read, in the same update

    def draw(self):
        kiln.background(0)
        if self.where == "draw" and kiln.clock.frame == self.fps:
            self.change()
        self.last = self.rhythm.phase()


@pytest.mark.gpu
@pytest.mark.parametrize("where", ["update", "callback", "call_soon", "draw", "spawn"])
def test_in_a_running_sketch_a_reading_anchors_a_waiting_change_at_the_frames_time(where):
    from kiln.testing import MouseMove

    phases = []
    for fps in (30, 144):
        app = Writer(fps, where)
        with pinned_clock(fps):
            render_frames(app, frames=2 * fps + 1, size=(32, 32), events=[(fps, MouseMove(5, 5))])
        phases.append(app.last)  # read at 2 s, a second after the change
    if where == "spawn":
        ideal = [0.6, 0.6, 0.6, 0.9, 0.9]  # the newborns start at phase 0 at 1 s
    else:
        ideal = [0.6, 0.3 + 0.9, 0.3 + 1.6]
    np.testing.assert_allclose(circular(phases[0], np.array(ideal) % 1.0), 0.0, atol=1e-9)
    np.testing.assert_allclose(circular(phases[0], phases[1]), 0.0, atol=1e-9)


# --- anchors and starting phases


def test_anchors_survive_spawn_and_kill():
    pop, r = make(n=20)
    with pinned_clock(60):
        at(70)
        pop.breath_rate = pop.breath_rate * 1.5  # a segment per agent
        r.anchor()
        at(100)
        before = r.phase()
        ids = pop.id.copy()
        dead = np.zeros(20, bool)
        dead[[0, 5, 6, 19]] = True
        pop.kill(dead)
        born = pop.spawn(3, breath_rate=0.5)
        with pytest.raises(RuntimeError, match="3 agent"):
            r.phase()
        assert r.anchor().tolist() == [16, 17, 18]
        after = r.phase()
    keep = ~dead
    np.testing.assert_array_equal(pop.id[:16], ids[keep])
    np.testing.assert_allclose(after[:16], before[keep], atol=1e-12)
    assert len(after) == 19 and born.tolist() == [16, 17, 18]
    assert pop.rhythm_anchored.all() and (pop.rhythm_time[16:] == 100 / 60).all()


def test_a_newborn_starts_at_phase_zero_without_an_rng_and_scattered_with_one():
    pop = agents.Population(0)
    plain = agents.Rhythm(pop, rate=1.0, name="plain")
    scattered = agents.Rhythm(pop, rate=1.0, name="scattered", rng=np.random.default_rng(1))
    pop.spawn(200)
    plain.anchor(time=2.0)
    scattered.anchor(time=2.0)
    assert (plain.phase(time=2.0) == 0.0).all()
    phases = scattered.phase(time=2.0)
    assert phases.min() < 0.05 and phases.max() > 0.95 and 0.4 < phases.mean() < 0.6


def test_the_starting_phases_follow_the_seed_not_the_readings_or_other_draws():
    a = make()[1].phase(time=0.0)
    b = make()[1].phase(time=0.0)
    assert a.tobytes() == b.tobytes() and a.std() > 0.1
    births = []
    for extra in (0, 1000):  # the sim draws more or less from the same generator
        rng = np.random.default_rng(5)
        pop = agents.Population(10)
        r = agents.Rhythm(pop, rate=0.0, rng=rng)
        rng.random(extra)
        pop.spawn(5)
        r.anchor(time=1.0)
        births.append(r.phase(time=1.0))
    assert births[0].tobytes() == births[1].tobytes() and births[0].std() > 0.1


def run_sim(steps_per_frame, total_steps=10):
    """A sim: the rhythm shares the sim's generator and is read every frame."""
    rng = np.random.default_rng(3)
    pop = agents.Population(50, pos=rng.uniform(0, 100, (50, 2)), vel=np.zeros((50, 2)))
    r = agents.Rhythm(pop, rate=0.5, rng=rng)
    done = 0
    while done < total_steps:
        for _ in range(steps_per_frame):
            pop.vel += agents.wander(pop, 50.0, rng) * (1 / 60)
            pop.step(1 / 60, 200.0)
            done += 1
        r.anchor(time=done / 60)
        r.phase(time=done / 60)
    return pop.pos.copy()


def test_the_same_sim_is_identical_at_one_or_two_steps_per_frame():
    assert np.array_equal(run_sim(1), run_sim(2))


# --- errors


def test_bad_arguments_name_the_problem():
    pop = agents.Population(3, label=np.array(["a", "b", "c"]), grid=np.zeros((3, 2)))
    with pytest.raises(ValueError, match="not a field"):
        agents.Rhythm(pop, rate="nope")
    with pytest.raises(ValueError, match="numeric"):
        agents.Rhythm(pop, rate="label")
    with pytest.raises(ValueError, match="numeric"):
        agents.Rhythm(pop, rate="grid")
    with pytest.raises(ValueError, match="finite"):
        agents.Rhythm(pop, rate=float("nan"))
    assert not pop.has_field("rhythm_time")  # the population is left as it was


def test_a_negative_rate_is_refused():
    pop = agents.Population(2, speed=np.array([1.0, -1.0]))
    with pytest.raises(ValueError, match="rate must be"):
        agents.Rhythm(pop, rate="speed")
    assert not pop.has_field("rhythm_time")


def test_two_rhythms_need_two_names():
    pop = agents.Population(2)
    agents.Rhythm(pop, rate=1.0)
    with pytest.raises(ValueError, match="own name"):
        agents.Rhythm(pop, rate=2.0)
    agents.Rhythm(pop, rate=2.0, name="other")


# One fresh Python, in stages, each asserting what is loaded once it is done. Modules only
# accumulate, so a stage that loaded numba fails on its own line whatever ran before it.
LAZY_IMPORTS = """
import sys

def unloaded(*names):
    assert not any(n in sys.modules for n in names), [n for n in names if n in sys.modules]

import kiln
from kiln import agents
agents.Voices
unloaded("numba", "kiln.sound.instrument")  # Voices load sound only when made

m, c = kiln.master, kiln.mic
assert callable(m.level) and callable(c.spectrum)
unloaded("numba")  # the sound objects

agents.Messages, agents.Inbox
unloaded("numba")

agents.Rhythm, agents.Wave
p = agents.Population(3)
r = agents.Rhythm(p, rate=1.0)
r.anchor()
r.value()
unloaded("numba")

pop = agents.Population(2, intent=("goal",))
agents.Minds(pop, describe={"goal": "x"}, think=lambda snapshot: None).possess(0)
unloaded("kiln.agents._claude", "claude_agent_sdk")  # a scripted think: no backend, no SDK

smoke = agents.Field((4, 4), (4.0, 4.0), diffusion=1.0, decay=0.1)
smoke.step(0.1)
unloaded("numba")  # a field without a flow
smoke.step(0.1, flow=agents.FlowField((2, 2), (4.0, 4.0)))
assert "numba" in sys.modules  # advect loads it at the first step with a flow
"""


def test_agents_and_the_sound_objects_load_numba_only_when_they_need_it():
    subprocess.run([sys.executable, "-c", LAZY_IMPORTS], check=True)


# --- the heard clock: sound in use

OFFSET, LAG = 0.5, 0.02  # the fake heard clock: Kiln's clock less 0.5 s, its horizon 20 ms on


@pytest.fixture
def heard(monkeypatch):
    """A fake heard clock, read once per frame after ``App.update`` as ``master.time`` is.

    ``state["live"]`` says whether sound is in use; ``state["speed"]`` is how fast the
    heard clock runs against Kiln's while it is (it stands still while it isn't, as a
    stopped device does). The test's own frame loop runs only the hooks it adds.
    """
    from kiln.agents import rhythm
    from kiln.sound import effects

    state = {"live": True, "heard": -OFFSET, "speed": 1.0, "kiln": 0.0}

    def frame_clock():  # like effects._frame_clock: once per frame, before the rhythms
        now = kiln.clock.time
        if state["live"]:
            state["heard"] += state["speed"] * (now - state["kiln"])
        state["kiln"] = now

    monkeypatch.setattr(effects, "_in_use", lambda: state["live"])
    monkeypatch.setattr(effects, "_heard_horizon", lambda: (state["heard"], state["heard"] + LAG))
    monkeypatch.setattr(rhythm, "_latch", dict(rhythm._latch, kiln=None, sound=False, pair=None))
    monkeypatch.setattr(_state, "frame_hooks", [frame_clock])
    monkeypatch.setattr(_state, "step_hooks", [])
    monkeypatch.setattr(_state, "fixed_clocks", {})
    return state


def written_in_step_61(fps, heard):
    """A rate changes in the step at 1 s, with sound in use."""
    from kiln.agents import rhythm

    heard.update(heard=-OFFSET, kiln=0.0)  # each run starts from scratch
    rhythm._latch.update(kiln=None, sound=False, pair=None)
    pop = agents.Population(1, s=0.3)
    r = agents.Rhythm(pop, rate="s")
    steps, placed = 0, None
    with pinned_clock(fps):
        for frame in range(3 * fps + 1):
            at(frame)
            for _ in kiln.clock.fixed_steps(60):  # App.update
                steps += 1
                if steps == 61:
                    pop.s[:] = 0.9
                    placed = r._default()  # where the step hook will anchor it
            _state.run_frame_hooks()
        assert r._clock == "sound"
        return float(r.phase(time=3.0 - OFFSET)[0]), placed


def test_a_frame_latched_heard_clock_puts_a_step_written_change_at_one_time_at_any_fps(heard):
    got = {fps: written_in_step_61(fps, heard) for fps in (30, 60, 144)}
    landed = 1.0 - OFFSET + LAG  # the step's heard time, at the render horizon
    # made with sound in use, outside a frame: on the heard clock from the start, its
    # phase 0 at the heard clock's 0
    ideal = (0.3 * landed + 0.9 * (3.0 - OFFSET - landed)) % 1.0
    for phase, placed in got.values():
        assert abs(placed - landed) < 1e-12
        assert abs(circular(phase, ideal)) < 1e-9
    assert got[30][0] == pytest.approx(got[144][0], abs=1e-12)


def test_an_idle_sample_clock_never_freezes_a_rhythm(hooks):
    from kiln.agents import rhythm as module
    from kiln.sound import offline

    pop = agents.Population(1, s=0.5)
    r = agents.Rhythm(pop, rate="s")
    steps = []
    with pinned_clock(60):
        last = None
        for frame in range(240):
            at(frame)
            if frame == 0:
                offline.render(0.1)  # a sound made once, then left idle: not "in use"
            if frame == 60:
                session = offline.rendering()
                session.__enter__()  # a recording starts: the heard clock from here
            if 60 <= frame < 120:
                offline.render(1 / 60)
            if frame == 120:
                session.__exit__(None, None, None)  # it ends; the sample clock stops
            _state.run_frame_hooks()
            assert r._clock == ("sound" if 60 <= frame < 120 else "kiln"), frame
            phase = float(r.phase()[0])
            if last is not None:
                steps.append(circular(phase, last))
            last = phase
    # every frame moves on by rate * dt: before, during and after the recording, and at
    # both switches, where the time base moves and the phase carries over
    np.testing.assert_allclose(steps, 0.5 / 60, atol=1e-9)
    assert module._latch["sound"] is False


@pytest.mark.parametrize("fps", [30, 60, 144])
def test_a_source_switch_inside_a_step_does_not_jump(heard, fps):
    """The device starts and stops inside a fixed step; the heard clock runs 2x meanwhile."""
    heard["live"] = False
    heard["speed"] = 2.0
    pop = agents.Population(1, s=1.0)
    r = agents.Rhythm(pop, rate="s")
    frames, steps_read = [], []
    n = 0
    with pinned_clock(fps):
        for frame in range(3 * fps):
            at(frame)
            for _ in kiln.clock.fixed_steps(60):
                n += 1
                before = r._clock
                if n == 61:
                    heard["live"] = True  # the device starts, in the middle of a step
                if n == 121:
                    heard["live"] = False  # and stops in another
                assert r._clock == before  # the source changes only at the frame
                steps_read.append((kiln.clock.step_time, float(r.phase()[0])))
            _state.run_frame_hooks()
            frames.append((r._clock, float(r.phase()[0])))
    clocks = [c for c, _ in frames]
    phases = np.array([p for _, p in frames])
    step = circular(phases[1:], phases[:-1])
    on = np.array([c == "sound" for c in clocks[1:]]) & np.array(
        [c == "sound" for c in clocks[:-1]]
    )
    np.testing.assert_allclose(step[~on], 1.0 / fps, atol=1e-9)  # Kiln's clock, and switches
    np.testing.assert_allclose(step[on], 2.0 / fps, atol=1e-9)  # the heard clock at 2x
    assert "sound" in clocks and clocks[-1] == "kiln"
    # inside the steps, a reading moves on with the step's time, mapped through the
    # frame's pair: never a jump where the device started or stopped
    t = np.array([s for s, _ in steps_read])
    p = np.array([p for _, p in steps_read])
    gap = circular(p[1:], p[:-1])
    assert (gap > 0).all() and gap.max() <= 2.0 * (1 / 60 + 1 / fps) + 1e-9
    assert (np.diff(t) > 0).all()


def test_the_ring_keeps_the_segments_a_lagging_reading_still_needs(heard):
    """Rates change on consecutive frames while readings lag the anchors (M-c)."""
    heard["live"] = True
    pop = agents.Population(1, s=0.5)
    r = agents.Rhythm(pop, rate="s")
    rates = [0.5, 1.5, 0.2, 2.5, 0.9, 1.1, 3.0]
    seen = []
    with pinned_clock(144):  # a frame of 6.9 ms against a lag of 20 ms: three in flight
        for frame in range(200):
            at(frame)
            if 100 <= frame < 100 + len(rates):
                pop.s[:] = rates[frame - 100]
            _state.run_frame_hooks()
            seen.append((r._now(), float(r.phase()[0])))
    # the ideal: each rate from its frame's horizon on, integrated exactly
    changes = [(-OFFSET + (100 + i) / 144 + LAG, rate) for i, rate in enumerate(rates)]

    def ideal(t):
        phase, start, rate = 0.0, 0.0, 0.5  # made on the heard clock: phase 0 at its 0
        for when, new in changes:
            if t < when:
                break
            phase += rate * (when - start)
            start, rate = when, new
        return (phase + rate * (t - start)) % 1.0

    for t, phase in seen:
        assert abs(circular(phase, ideal(t))) < 1e-9, t
    assert pop.rhythm_ring.shape[1] >= math.ceil(LAG * 144) + 1


def test_on_the_heard_clock_an_anchor_never_goes_before_the_last_one_sent(heard):
    heard["live"] = True
    pop = agents.Population(2, s=1.0)
    r = agents.Rhythm(pop, rate="s")
    with pinned_clock(60):
        at(60)
        _state.run_frame_hooks()
        horizon = r._now() + LAG
        assert r._take(horizon).tolist() == [0, 1]  # what a Voices does: sent up to here
        pop.s[0] = 2.0
        r.anchor(time=horizon - 0.1)  # too early: the audio played that already
        assert pop.rhythm_time[0] == horizon
        pop.s[1] = 3.0
        r.anchor()  # the default, on the heard clock: the render horizon
        assert pop.rhythm_time[1] == pytest.approx(horizon, abs=1e-12)


def test_outside_a_sketch_a_reading_after_the_clock_went_back_says_to_anchor(hooks):
    pop = agents.Population(1, s=1.0)
    r = agents.Rhythm(pop, rate="s")
    with pinned_clock(60):
        at(120)
        r.anchor()
        at(0)  # kiln.clock.reset(), a new run
        with pytest.raises(RuntimeError, match="clock went back"):
            r.phase()
        assert r.anchor().tolist() == [0]
        r.phase()


# --- seen and heard: the offline phase error (measured by bench/agents_av.py's phase part)


def _bench():
    path = Path(__file__).resolve().parent.parent / "bench" / "agents_av.py"
    spec = importlib.util.spec_from_file_location("agents_av", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AV = _bench()


@pytest.mark.parametrize("case", list(AV.PHASE_CASES))
def test_the_sound_breathes_in_phase_with_the_drawing(case):
    """Offline, the envelope's phase is the drawing's within 2 ms (measured: 0.02 to 0.55).

    Rate changes at chosen frames, on consecutive frames (at 144 fps, several anchors are
    in flight within the lag) and inside fixed steps at 30 and 144 fps; one case with a
    5 ms limiter lookahead, taken off the sound's times, and a display latency of 30 ms,
    by which the drawing leads the sound (above the lag: changes land at the drawn time);
    and two with the agent heard as a partial of the bank, whose row carries the segment
    in force and the next.
    """
    fps, seconds, changes, options = AV.PHASE_CASES[case]
    run = AV.breathing_run(fps, seconds, changes, **options)
    crossings, frames = AV.phase_error_ms(*run)
    assert crossings <= AV.PHASE_GATE_MS and frames <= AV.PHASE_GATE_MS, (crossings, frames)


class Breathing(kiln.App):
    """One agent breathing on screen and in the speakers, with rates changing in its steps."""

    def setup(self):
        self.pop = agents.Population(1, rate=1.0, pitch=1000.0)
        self.breath = agents.Rhythm(self.pop, rate="rate", depth=0.5)
        self.voices = agents.Voices(self.pop, voice=AV.plain_sine, foreground=1)
        self.voices.bind(amp=self.breath, pitch="pitch")
        self.drawn = []
        self.changes = {120: 2.0, 121: 0.7, 240: 1.6}  # fixed steps of 60 Hz

    def update(self):
        for _ in kiln.clock.fixed_steps(60):
            k = round(kiln.clock.step_time * 60)
            if k in self.changes:
                self.pop.rate[:] = self.changes[k]
        self.voices.update()

    def draw(self):
        kiln.background(0)
        now = self.breath._now()
        self.drawn.append((now, float(self.breath.value()[0]), self.breath._segment_at(0, now)[2]))
        kiln.circle(16, 16, 8 * (1 + self.breath.value()[0]))


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_in_a_running_sketch_recorded_as_the_docs_record_the_sound_breathes_in_phase():
    from kiln.sound import _shared, offline

    app = Breathing()
    clip = []
    start = float(_shared.block[_shared.H_FRAMES])
    with pinned_clock(60), offline.rendering():  # what docs/_render.py's record_visual does
        render_frames(
            app,
            frames=600,
            size=(32, 32),
            on_frame=lambda _: clip.append(offline.render(1 / 60)[:, 0]),
        )
    app.voices.instruments[0].note_off()
    audio = np.concatenate(clip).astype(np.float64)
    sr, compensation = float(_shared.block[_shared.H_SR]), _shared.limiter_latency()
    # setup made the voice before the first frame's sound: the clip starts at `start`
    crossings, frames = AV.phase_error_ms(audio, start, sr, compensation, np.array(app.drawn))
    assert crossings <= AV.PHASE_GATE_MS and frames <= AV.PHASE_GATE_MS, (crossings, frames)
    del app


def test_only_the_frame_hook_measures_the_frames_length(heard):
    """Two anchorings a few microseconds apart, in a loop of one's own, keep the ring's
    read-back margin."""
    from kiln.agents import rhythm

    pop = agents.Population(1, s=1.0)
    r = agents.Rhythm(pop, rate="s")
    with pinned_clock(60):
        for frame in range(3):
            at(frame)
            _state.run_frame_hooks()
    assert rhythm._latch["frame_dt"] == pytest.approx(1 / 60)
    r.anchor()  # on the real clock now, microseconds apart
    r.anchor()
    assert rhythm._latch["frame_dt"] == pytest.approx(1 / 60)


# --- a device stopped and started live


@pytest.fixture
def live(monkeypatch):
    """A running sketch on a real clock with a fake device, driven frame by frame.

    ``state["real"]`` is the real clock (``kiln.clock.time``); ``state["live"]`` whether
    the device runs. While it runs, the heard clock follows the real one less 0.5 s and
    ``state["late"]`` (the device latency the heard clock learns a frame after a start).
    """
    from kiln.agents import rhythm
    from kiln.sound import effects

    state = {"real": 0.0, "live": True, "late": 0.0}
    monkeypatch.setattr(type(kiln.clock), "time", property(lambda self: state["real"]))
    monkeypatch.setattr(_state, "app", object())  # a running sketch
    monkeypatch.setattr(_state, "start_time", 0.0)
    monkeypatch.setattr(effects, "_in_use", lambda: state["live"])
    heard = lambda: state["real"] - 0.5 - state["late"]  # noqa: E731
    monkeypatch.setattr(effects, "_heard_horizon", lambda: (heard(), heard() + LAG))
    monkeypatch.setattr(rhythm, "_latch", dict(rhythm._latch, kiln=None, sound=False, pair=None))
    monkeypatch.setattr(_state, "frame_hooks", [])
    monkeypatch.setattr(_state, "step_hooks", [])
    monkeypatch.setattr(_state, "fixed_clocks", {})
    return state


def test_a_device_stopped_and_started_live_keeps_the_drawn_phase_continuous(live):
    """``stop()`` blocks 120 ms in App.update; the restarted heard clock steps back 6 ms.

    A frame's drawing is shown when it is drawn, so between two drawings the phase moves
    on by rate times the real time between them, at the switches too. The restart's
    step back is a short pause, never a jump back, and no lasting offset: from then on
    the drawing follows the heard clock, as the audio does.
    """
    fps, rate = 60, 1.1
    pop = agents.Population(1, s=rate)
    r = agents.Rhythm(pop, rate="s")
    drawn = []
    for frame in range(3 * fps):
        _state.frame_num = frame
        _state.frame_start = live["real"]  # the frame loop starts the frame
        if frame == fps:  # App.update: the device stops, draining its buffers
            live["live"] = False
            live["real"] += 0.120
        if frame == 2 * fps:  # App.update: the device starts again
            live["live"] = True
            live["real"] += 0.002
        if frame == 2 * fps + 1:  # the first DAC time arrives: 6 ms of latency
            live["late"] = 0.006
        _state.run_frame_hooks()
        drawn.append((live["real"], float(r.phase()[0]), r._clock))  # App.draw
        live["real"] += 1.0 / fps  # the frame ends
    t = np.array([d[0] for d in drawn])
    p = np.array([d[1] for d in drawn])
    assert [d[2] for d in drawn[fps - 1 : fps + 1]] == ["sound", "kiln"]
    assert [d[2] for d in drawn[2 * fps - 1 : 2 * fps + 1]] == ["kiln", "sound"]
    step = circular(p[1:], p[:-1])
    expected = rate * np.diff(t)
    pause = 2 * fps  # the step to the first frame with the latency known
    others = np.ones(len(step), bool)
    others[pause] = False
    np.testing.assert_allclose(step[others], expected[others], atol=1e-3)
    assert 0.0 <= step[pause] and expected[pause] - step[pause] <= rate * 0.006 + 1e-9
    # no lasting offset: the last drawing is where the heard clock says, from the restart
    restart = p[2 * fps] + rate * ((t[-1] - 0.006) - t[2 * fps])
    assert abs(circular(p[-1], restart)) < 1e-9


def test_the_rest_of_update_never_moves_a_step_change_off_its_steps_time(monkeypatch):
    """On Kiln's clock, with App.update going on after its steps (a
    real clock, moving within the frame), every change lands at its step's time. The
    frames are on the step grid, so none lands before what was drawn (off the grid a step
    trails the last frame by up to a step)."""
    from types import SimpleNamespace

    from kiln import utils
    from kiln.agents import rhythm

    state = {"real": 0.0}
    monkeypatch.setattr(utils, "time", SimpleNamespace(perf_counter=lambda: state["real"]))
    monkeypatch.setattr(_state, "app", object())
    monkeypatch.setattr(_state, "start_time", 0.0)
    monkeypatch.setattr(_state, "frame_hooks", [])
    monkeypatch.setattr(_state, "step_hooks", [])
    monkeypatch.setattr(_state, "fixed_clocks", {})
    monkeypatch.setattr(rhythm, "_latch", dict(rhythm._latch, kiln=None, sound=False, pair=None))
    pop = agents.Population(1, s=1.0)
    r = agents.Rhythm(pop, rate="s")
    changes, drawn, k = [(0.0, 1.0)], [], 0
    for frame in range(240):
        _state.frame_num = frame
        _state.frame_start = state["real"]
        for _ in kiln.clock.fixed_steps(60):
            k += 1
            if k % 7 == 0:
                pop.s[:] = 2.5 if pop.s[0] == 1.0 else 1.0
                changes.append((kiln.clock.step_time, float(pop.s[0])))
        state["real"] += 0.008  # the rest of App.update
        _state.run_frame_hooks()
        drawn.append((r._now(), float(r.phase()[0])))  # App.draw
        state["real"] += 1.0 / 60 - 0.008

    def truth(t):  # every change at its step's time
        phase = 0.0
        for (t0, rate), (t1, _) in zip(changes, changes[1:] + [(math.inf, 0.0)], strict=True):
            if t <= t0:
                break
            phase += rate * (min(t, t1) - t0)
        return phase % 1.0

    errors = [abs(circular(p, truth(t))) for t, p in drawn[5:]]
    assert max(errors) < 1e-9


@pytest.mark.parametrize("switch, block", [("stop", 0.120), ("start", 0.045)])
def test_a_step_change_after_a_switch_never_rewrites_what_the_switch_frame_drew(
    monkeypatch, switch, block
):
    """``stop()`` (120 ms) or ``start()`` (45 ms) blocks App.update, after
    the fixed steps, and the next frame's first step changes the rate. That step's time
    falls before the switch frame's drawn time (the hook's reading, after the block), on
    Kiln's clock after a stop, on the heard clock after a start; the change must not land
    there, or the next frame shows the drawn phase rewritten."""
    from types import SimpleNamespace

    from kiln import utils
    from kiln.agents import rhythm
    from kiln.sound import effects

    state = {"real": 0.0, "live": switch == "stop"}
    heard = lambda: state["real"] - OFFSET  # noqa: E731
    monkeypatch.setattr(utils, "time", SimpleNamespace(perf_counter=lambda: state["real"]))
    monkeypatch.setattr(_state, "app", object())
    monkeypatch.setattr(_state, "start_time", 0.0)
    monkeypatch.setattr(_state, "frame_hooks", [])
    monkeypatch.setattr(_state, "step_hooks", [])
    monkeypatch.setattr(_state, "fixed_clocks", {})
    monkeypatch.setattr(effects, "_in_use", lambda: state["live"])
    monkeypatch.setattr(effects, "_heard_horizon", lambda: (heard(), heard() + LAG))
    monkeypatch.setattr(
        rhythm, "_latch", dict(rhythm._latch, kiln=None, sound=False, pair=None, switched=None)
    )
    pop = agents.Population(1, s=1.0)
    r = agents.Rhythm(pop, rate="s")
    fps, stop = 60, 60
    rewrites, last = [], None
    for frame in range(2 * fps):
        _state.frame_num = frame
        _state.frame_start = state["real"]
        for k, _ in enumerate(kiln.clock.fixed_steps(60)):
            if frame == stop + 1 and k == 0:
                pop.s[:] = 2.5
        state["real"] += 0.001  # the rest of App.update
        if frame == stop:  # the device stops, draining its buffers, or starts
            state["live"] = switch == "start"
            state["real"] += block
        _state.run_frame_hooks()
        if last is not None and last[2] == r._clock:  # what the last frame drew, read again
            rewrites.append(abs(circular(float(r.phase(time=last[0])[0]), last[1])))
        last = (r._now(), float(r.phase()[0]), r._clock)  # App.draw
        state["real"] += 1.0 / fps - 0.001
    assert r._clock == ("kiln" if switch == "stop" else "sound") and pop.rhythm_rate[0] == 2.5
    assert max(rewrites) < 1e-9, max(rewrites)


def test_a_new_rhythm_outside_a_frame_reads_the_clocks_afresh(hooks, monkeypatch):
    """A loop of one's own that ran with sound and left without a run's end (no reset
    hooks) leaves the clocks' latch stale; a Rhythm made after it reads them again, so its
    frame's time is the heard time now, not where the loop left it (2 s before)."""
    from kiln.agents import rhythm
    from kiln.sound import effects, offline

    monkeypatch.setattr(rhythm, "_latch", dict(rhythm._latch, kiln=None, sound=False, pair=None))
    pop = agents.Population(4, s=0.5)
    with pinned_clock(60), offline.rendering():
        agents.Rhythm(pop, rate="s")
        for frame in range(30):
            at(frame)
            _state.run_frame_hooks()
            offline.render(1 / 60)
        offline.render(2.0)
        later = agents.Rhythm(pop, rate="s", name="later")
        heard, _ = effects._heard_horizon()
        assert later._clock == "sound"
        assert later._frame_now() == pytest.approx(heard - effects.master.display_latency, abs=1e-9)
