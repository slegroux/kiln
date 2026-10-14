"""``agents.Rhythm`` and ``agents.Wave``: a periodic quantity per agent, as a rule of time."""

import subprocess
import sys

import numpy as np
import pytest

import kiln
from kiln import _state, agents
from kiln.testing import pinned_clock, render_frames


@pytest.fixture
def hooks(monkeypatch):
    """A frame loop of the test's own: no frame or step hooks but the ones the test adds."""
    monkeypatch.setattr(_state, "frame_hooks", [])
    monkeypatch.setattr(_state, "step_hooks", [])
    monkeypatch.setattr(_state, "fixed_clocks", {})


def make(n=50, **kwargs):
    rng = np.random.default_rng(7)
    pop = agents.Population(n, breath_rate=rng.uniform(0.2, 0.6, n))
    return pop, agents.Rhythm(pop, rate="breath_rate", depth=0.3, rng=rng, **kwargs)


def circular(a, b):
    """The shortest signed distance from ``b`` to ``a`` on the circle of phases."""
    return (a - b + 0.5) % 1.0 - 0.5


def at(frame):
    """Moves a pinned clock to ``frame`` (with the clock started at 0, as a run starts it)."""
    _state.start_time = 0.0
    _state.frame_num = frame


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
            r.update()
            out.append(r.phase())
    return pop, out


def test_without_sound_it_reads_kilns_clock():
    pop, (first, second) = phases_on_a_pinned_clock()
    expected = circular(pop.breath_rate % 1.0, 0.0)  # a second of the rate, round the circle
    np.testing.assert_allclose(circular(circular(second, first), expected), 0.0, atol=1e-9)


@pytest.mark.parametrize("engine", ["unloaded", "loaded"])
def test_a_stopped_sound_engine_leaves_it_on_kilns_clock_whatever_was_imported(engine, monkeypatch):
    if engine == "unloaded":
        monkeypatch.delitem(sys.modules, "kiln.sound._engine", raising=False)
    else:
        from kiln.sound import _engine

        assert not _engine.is_running()
    _, phases = phases_on_a_pinned_clock()
    _, reference = phases_on_a_pinned_clock()
    assert all(a.tobytes() == b.tobytes() for a, b in zip(phases, reference, strict=True))
    pop, r = make(name="still")
    with pinned_clock(60):
        at(600)
        r.update()
        before = r.phase()
        at(660)  # a second of Kiln's clock, and no sound at all
        assert r.update().size == 0
        after = r.phase()
    np.testing.assert_allclose(circular(after, before), circular(pop.breath_rate, 0.0), atol=1e-9)


@pytest.fixture
def sound_clock(monkeypatch):
    """A device that can be started and stopped by hand: ``[running, heard seconds]``."""
    from kiln.sound import effects

    state = [False, 0.0]
    monkeypatch.setattr(effects, "_live", lambda: state[0])
    monkeypatch.setattr(type(effects.master), "time", property(lambda self: state[1]))
    return state


def test_sound_starting_and_stopping_mid_run_keeps_the_phase_continuous(hooks, sound_clock):
    rate, dt = 0.5, 1 / 60
    pop = agents.Population(3, speed=rate)
    r = agents.Rhythm(pop, rate="speed")
    steps, changed = [], {}
    with pinned_clock(60):
        at(7200)  # two minutes in, when the first Synth starts
        previous = r.phase()
        for frame in range(7201, 7300):
            at(frame)
            if frame == 7220:
                sound_clock[0] = True  # the device starts: the heard clock reads 0
            elif 7220 < frame < 7260:
                sound_clock[1] += 2 * dt  # it runs fast, to show the rhythm follows it
            elif frame == 7260:
                sound_clock[0] = False  # the device stops: the heard clock stands still
            changed[frame] = r.update()
            now = r.phase()
            steps.append(circular(now, previous)[0])
            previous = now
    steps = np.array(steps)
    expected = np.full(len(steps), rate * dt)
    expected[20:59] = 2 * rate * dt  # frames 7221 to 7259, on the fast heard clock
    expected[59] = 0.0  # frame 7260: the heard clock stood still since the last reading
    np.testing.assert_allclose(steps, expected, atol=1e-9)  # never a jump, never frozen
    assert changed[7220].tolist() == [0, 1, 2] and changed[7260].tolist() == [0, 1, 2]
    assert changed[7221].size == 0 and changed[7261].size == 0


@pytest.fixture
def same_sample_clock():
    """Leaves the sample clock as the test found it (the kernel seeds notes' noise from it)."""
    from kiln.sound import _shared

    block = _shared.block
    saved = {i: block[i] for i in (_shared.H_FRAMES, _shared.H_RING_POS)}
    yield
    for i, value in saved.items():
        block[i] = value


def test_rendering_offline_selects_the_heard_clock(same_sample_clock):
    from kiln.sound.offline import render

    pop = agents.Population(2, speed=np.array([1.0, 0.5]))
    r = agents.Rhythm(pop, rate="speed", name="heard")
    assert r.update().size == 0  # nothing rendered yet: Kiln's clock
    render(0.05)
    assert r.update().tolist() == [0, 1]  # rendering: the anchors move to the heard clock
    start = r.phase()
    render(0.25)
    assert r.update().size == 0
    np.testing.assert_allclose(circular(r.phase(), start), [0.25, 0.125], atol=1e-9)
    np.testing.assert_allclose(r.phase(), r.phase(time=kiln.master.time), atol=0)
    kiln.master.display_latency = 0.2
    try:  # draw a fifth of a second ahead
        np.testing.assert_allclose(circular(r.phase(), start), [0.45, 0.225], atol=1e-9)
    finally:
        kiln.master.display_latency = 0.0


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
            r.update(time=change)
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
    r.update(time=1.0)
    np.testing.assert_allclose(r.phase(time=3.0), (0.3 * 1.0 + 0.9 * 2.0) % 1.0, atol=1e-12)


def test_reading_before_a_change_sees_the_old_segment():
    pop = agents.Population(1, speed=0.3)
    r = agents.Rhythm(pop, rate="speed")
    pop.speed[:] = 0.9
    r.update(time=1.0)  # placed ahead of the readings, as sound places it
    np.testing.assert_allclose(r.phase(time=0.8), 0.24, atol=1e-12)
    np.testing.assert_allclose(r.phase(time=1.5), 0.3 + 0.45, atol=1e-12)
    assert pop.rhythm_rate_before[0] == 0.3 and pop.rhythm_rate[0] == 0.9


def test_reading_after_an_unrecorded_change_says_to_update():
    pop = agents.Population(3, speed=1.0)
    r = agents.Rhythm(pop, rate="speed")
    pop.speed[1] = 2.0
    with pytest.raises(RuntimeError, match=r"1 rate\(s\) changed .* call rhythm.update\(\)"):
        r.phase(time=1.0)
    pop.speed[1] = np.nan
    with pytest.raises(ValueError, match="rate must be"):
        r.value(time=1.0)
    with pytest.raises(ValueError, match="rate must be"):
        r.update(time=1.0)
    assert pop.rhythm_rate.tolist() == [1.0, 1.0, 1.0]  # a refused update changes nothing
    pop.speed[1] = 2.0
    assert r.update(time=0.5).tolist() == [1]
    assert r.update(time=0.6).size == 0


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
            r.update()
            after = r.phase()
            bound = np.maximum(old, pop.speed) * dt + 1e-9
            jumps.append((np.abs(circular(after, before)) - bound).max())
            before = after
    assert max(jumps) <= 0


def test_a_rate_of_zero_holds_the_phase():
    pop = agents.Population(1, speed=1.0)
    r = agents.Rhythm(pop, rate="speed")
    pop.speed[:] = 0.0
    r.update(time=0.3)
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
            r.update()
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
                self.pop.breath_rate = self.pop.breath_rate * 1.7  # the frame loop updates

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


# --- anchors and starting phases


def test_anchors_survive_spawn_and_kill():
    pop, r = make(n=20)
    with pinned_clock(60):
        at(70)
        pop.breath_rate = pop.breath_rate * 1.5  # a segment per agent
        r.update()
        at(100)
        before = r.phase()
        ids = pop.id.copy()
        dead = np.zeros(20, bool)
        dead[[0, 5, 6, 19]] = True
        pop.kill(dead)
        born = pop.spawn(3, breath_rate=0.5)
        with pytest.raises(RuntimeError, match="3 agent"):
            r.phase()
        assert r.update().tolist() == [16, 17, 18]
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
    plain.update(time=2.0)
    scattered.update(time=2.0)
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
        r.update(time=1.0)
        births.append(r.phase(time=1.0))
    assert births[0].tobytes() == births[1].tobytes() and births[0].std() > 0.1


def run_sim(steps_per_frame, total_steps=10):
    """The reviewer's sim: the rhythm shares the sim's generator and is read every frame."""
    rng = np.random.default_rng(3)
    pop = agents.Population(50, pos=rng.uniform(0, 100, (50, 2)), vel=np.zeros((50, 2)))
    r = agents.Rhythm(pop, rate=0.5, rng=rng)
    done = 0
    while done < total_steps:
        for _ in range(steps_per_frame):
            pop.vel += agents.wander(pop, 50.0, rng) * (1 / 60)
            pop.step(1 / 60, 200.0)
            done += 1
        r.update(time=done / 60)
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


def test_importing_agents_does_not_import_numba():
    code = (
        "import kiln, sys; from kiln import agents; agents.Rhythm; agents.Wave;"
        "p = agents.Population(3); r = agents.Rhythm(p, rate=1.0); r.update(); r.value();"
        "assert 'numba' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
