"""``agents.Rhythm`` and ``agents.Wave``: a periodic quantity per agent, as a rule of time."""

import subprocess
import sys

import numpy as np
import pytest

import kiln
from kiln import _state, agents
from kiln.testing import pinned_clock, render_frames


@pytest.fixture
def no_sound(monkeypatch):
    """The sound engine counts as not loaded, so a rhythm reads Kiln's clock."""
    monkeypatch.delitem(sys.modules, "kiln.sound._engine", raising=False)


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
def test_a_wave_starts_at_zero_and_rises_through_its_quarters(wave, expected):
    pop = agents.Population(1)
    r = agents.Rhythm(pop, rate=1.0, wave=wave)
    # one cycle per second, read at quarter cycles; the first reading anchors phase 0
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


# --- time


def test_it_reads_kilns_clock_when_no_sound_engine_is_loaded(no_sound):
    pop, r = make()
    with pinned_clock(60):
        _state.frame_num = 30  # half a second in
        first = r.phase()
        _state.frame_num = 90  # a second later
        second = r.phase()
    expected = circular(pop.breath_rate % 1.0, 0.0)  # a second of the rate, round the circle
    np.testing.assert_allclose(circular(circular(second, first), expected), 0.0, atol=1e-9)


def run_pinned(frames=240, fps=60):
    pop, r = make()
    out = []
    with pinned_clock(fps):
        for frame in range(frames):
            _state.frame_num = frame
            if frame == 100:
                pop.breath_rate = pop.breath_rate * 1.7
            out.append(r.value())
    return np.array(out)


def test_two_runs_on_a_pinned_clock_are_identical(no_sound):
    first, second = run_pinned(), run_pinned()
    assert first.tobytes() == second.tobytes()
    assert first.std() > 0.05  # and they do move


@pytest.mark.gpu
def test_two_runs_of_an_app_on_a_pinned_clock_are_identical(no_sound):
    class Breather(kiln.App):
        def setup(self):
            self.pop, self.rhythm = make()
            self.seen = []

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


def test_it_reads_the_heard_clock_when_the_sound_engine_is_loaded(keeps_the_sample_clock):
    from kiln.sound import _engine  # noqa: F401  (loaded: sys.modules has it from here on)
    from kiln.sound.offline import render

    render(0.05)  # past the first buffer, where the heard clock reads below 0
    pop = agents.Population(1)
    r = agents.Rhythm(pop, rate=1.0, name="heard")
    r.phase()  # anchors at the heard clock's now
    render(0.25)
    np.testing.assert_allclose(r.phase(), 0.25, atol=1e-9)
    kiln.master.display_latency = 0.25
    try:
        np.testing.assert_allclose(r.phase(), 0.5, atol=1e-9)  # draw a quarter second ahead
    finally:
        kiln.master.display_latency = 0.0


# --- rate changes and anchors


def test_the_phase_never_jumps_when_a_rate_changes(no_sound):
    rng = np.random.default_rng(3)
    n, dt = 200, 1 / 60
    pop = agents.Population(n, speed=rng.uniform(0.0, 3.0, n))
    r = agents.Rhythm(pop, rate="speed", rng=rng)
    jumps = []
    with pinned_clock(60):
        _state.frame_num = 0
        before = r.phase()
        for frame in range(1, 600):
            _state.frame_num = frame
            old = pop.speed.copy()
            if frame % 7 == 0:  # many agents change rate, by a lot
                change = rng.random(n) < 0.5
                pop.speed[change] = rng.uniform(0.0, 3.0, change.sum())
            after = r.phase()
            bound = np.maximum(old, pop.speed) * dt + 1e-9
            jumps.append((np.abs(circular(after, before)) - bound).max())
            before = after
    assert max(jumps) <= 0


def test_a_rate_change_keeps_the_old_segment_up_to_the_change(no_sound):
    pop = agents.Population(1, speed=1.0)
    r = agents.Rhythm(pop, rate="speed")
    r.phase(time=0.0)  # anchored at phase 0, one cycle a second
    pop.speed[:] = 2.0  # noticed at the next reading, 0.5 s on: the phase was 0.5 then
    np.testing.assert_allclose(r.phase(time=0.5), 0.5)
    np.testing.assert_allclose(r.phase(time=0.7), 0.5 + 2.0 * 0.2, atol=1e-12)  # twice as fast


def test_a_rate_of_zero_holds_the_phase(no_sound):
    pop = agents.Population(1, speed=1.0)
    r = agents.Rhythm(pop, rate="speed")
    r.phase(time=0.0)
    pop.speed[:] = 0.0
    held = r.phase(time=0.3)
    np.testing.assert_allclose(r.phase(time=5.0), held)
    np.testing.assert_allclose(held, 0.3)


def test_anchors_survive_spawn_and_kill(no_sound):
    pop, r = make(n=20)
    with pinned_clock(60):
        _state.frame_num = 10
        r.phase()
        _state.frame_num = 70
        pop.breath_rate = pop.breath_rate * 1.5  # a segment per agent
        _state.frame_num = 100
        before = r.phase()
        ids = pop.id.copy()
        dead = np.zeros(20, bool)
        dead[[0, 5, 6, 19]] = True
        pop.kill(dead)
        born = pop.spawn(3, breath_rate=0.5)
        after = r.phase()
    keep = ~dead
    np.testing.assert_array_equal(pop.id[:16], ids[keep])
    np.testing.assert_allclose(after[:16], before[keep], atol=1e-12)
    assert len(after) == 19 and born.tolist() == [16, 17, 18]
    assert r.pop.has_field("rhythm_time") and pop.rhythm_set.all()  # the newborn anchored too


def test_a_newborn_starts_at_phase_zero_without_an_rng_and_scattered_with_one(no_sound):
    pop = agents.Population(0)
    plain = agents.Rhythm(pop, rate=1.0, name="plain")
    scattered = agents.Rhythm(pop, rate=1.0, name="scattered", rng=np.random.default_rng(1))
    pop.spawn(200)
    assert (plain.phase(time=0.0) == 0.0).all()
    phases = scattered.phase(time=0.0)
    assert phases.min() < 0.05 and phases.max() > 0.95 and 0.4 < phases.mean() < 0.6


def test_the_starting_phases_follow_the_generator(no_sound):
    a = make()[1].phase(time=0.0)
    b = make()[1].phase(time=0.0)
    assert a.tobytes() == b.tobytes() and a.std() > 0.1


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


def test_a_negative_rate_is_refused_when_read(no_sound):
    pop = agents.Population(2, speed=np.array([1.0, -1.0]))
    r = agents.Rhythm(pop, rate="speed")
    with pytest.raises(ValueError, match="rate must be"):
        r.value(time=0.0)


def test_two_rhythms_need_two_names():
    pop = agents.Population(2)
    agents.Rhythm(pop, rate=1.0)
    with pytest.raises(ValueError, match="own name"):
        agents.Rhythm(pop, rate=2.0)
    agents.Rhythm(pop, rate=2.0, name="other")


def test_importing_agents_does_not_import_numba():
    code = (
        "import kiln, sys; from kiln import agents; agents.Rhythm; agents.Wave;"
        "assert 'numba' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
