"""The examples render a few frames, with scripted input where they use it."""

import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from conftest import EXAMPLES, load_example

import kiln
from kiln.testing import (
    Drop,
    KeyPress,
    KeyRelease,
    MouseEnter,
    MouseExit,
    MouseMove,
    MousePress,
    MouseRelease,
    MouseScroll,
    render_frames,
)
from kiln.testing import pinned_clock as pin_clock

SIZE = (1024, 768)


# Tests that keep the real clock on purpose: the first measures the real pace; the second has
# the mind's answers arrive on their own thread, in wall time, between paced frames, and
# asserts how the two answers (one frame apart on the clock) land.
REAL_TIME = {
    "test_currents_holds_60_fps_at_1280_by_800",
    "test_protagonist_never_pairs_a_new_x_with_an_old_y",
}


@pytest.fixture(autouse=True)
def _frames_are_not_paced(request):
    """Every render here runs on the pinned frame clock, so no frame sleeps to hold 60 fps.

    The subprocess tests are fresh processes and so run live anyway.
    """
    if request.node.originalname in REAL_TIME:
        yield
        return
    with pin_clock(60):
        yield


def not_blank(pixels: np.ndarray) -> bool:
    return len(np.unique(pixels.reshape(-1, 4), axis=0)) > 3


@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.slow
def test_graphics():
    module = load_example("01_graphics.py")
    pixels = render_frames(
        module.GraphicsExample(), frames=3, size=SIZE, events=[(1, KeyPress(ord("s")))]
    )
    assert not_blank(pixels)
    # The orange circle's fill, at (100, 400).
    assert pixels[400, 100, :3].tolist() == [255, 130, 0]


@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.slow
def test_polygon_drag_handle():
    module = load_example("02_polygon.py")
    app = module.PolygonExample()
    events = [
        (0, MouseMove(326, 209)),
        (1, MousePress(x=326, y=209)),
        (1, MouseMove(500, 450)),
        (2, MouseRelease()),
    ]
    pixels = render_frames(app, frames=3, size=SIZE, events=events)
    assert not_blank(pixels)
    assert (app.handles[0].x, app.handles[0].y) == (500, 450)
    assert not app.handles[0].dragging


@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.slow
def test_blending_keys_switch_mode():
    module = load_example("03_blending.py")
    app = module.BlendingExample()
    events = [(0, MouseMove(300, 200)), (1, KeyPress(ord("2")))]
    pixels = render_frames(app, frames=3, size=SIZE, events=events)
    assert not_blank(pixels)
    assert app.event_string == "Add"


@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.slow
def test_noise_field_click_and_debug():
    module = load_example("04_noise_field.py")
    app = module.NoiseFieldExample()
    events = [(1, KeyPress(ord("d"))), (2, MousePress(x=10, y=10))]
    pixels = render_frames(app, frames=3, size=SIZE, events=events)
    assert not_blank(pixels)
    assert app.debug_mode
    assert app.points.shape == (module.N_POINTS, 2)


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_image_loader_loupe_and_halftone():
    module = load_example("05_image_loader.py")
    app = module.ImageLoaderExample()
    events = [(0, MouseMove(100, 200)), (1, KeyPress(ord("c")))]
    pixels = render_frames(app, frames=3, size=SIZE, events=events)
    assert not_blank(pixels)
    assert app.coloured
    # The loupe looks at the jar under the mouse, in image pixels.
    assert app.look == (100 - module.JAR_X, 200 - module.JAR_Y)
    # The original is drawn pixel for pixel; the halftone has ink where the jar is dark.
    jar = app.jar.pixels
    x, y = 50, 300
    shown = pixels[module.JAR_Y + y, module.JAR_X + x, :3].astype(int)
    assert np.abs(shown - jar[y, x, :3]).max() <= 3
    halftone = pixels[
        module.JAR_Y : module.JAR_Y + jar.shape[0],
        module.HALFTONE_X : module.HALFTONE_X + jar.shape[1],
    ]
    assert (halftone[..., :3].sum(axis=2) < 3 * 140).any()


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_fbo_trails_fade_keys_and_mouse():
    module = load_example("06_fbo_trails.py")
    app = module.FboTrailsExample()
    events = [(0, KeyPress(ord("2"))), (1, MouseMove(300, 300)), (2, KeyRelease(ord("2")))]
    pixels = render_frames(app, frames=4, size=(1030, 680), events=events)
    assert not_blank(pixels)
    assert app.fade == 40  # the key was let go
    # The circle at the mouse is in both Fbos, at (300, 300 - TOP) in each.
    left = pixels[300, module.GAP + 300, :3]
    right = pixels[300, 2 * module.GAP + module.SIDE + 300, :3]
    assert left.max() > 150 and right.max() > 150


@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.parametrize("key, fade", [("1", 1), ("2", 5), ("3", 15)])
def test_fbo_trails_number_keys_set_the_fade_amount(key, fade):
    module = load_example("06_fbo_trails.py")
    app = module.FboTrailsExample()
    render_frames(app, frames=3, size=(1030, 680), events=[(0, KeyPress(ord(key)))])
    assert app.fade == fade  # held to the end


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_fbo_trails_c_clears_the_fbos_every_frame():
    module = load_example("06_fbo_trails.py")
    # The mouse draws a circle at (100, 106) of each Fbo, then moves on to (400, 106).
    events = [(0, MouseMove(100, 150)), (1, MouseMove(400, 150))]

    def render(held):
        app = module.FboTrailsExample()
        keys = [(0, KeyPress(ord("c")))] if held else []
        return render_frames(app, frames=4, size=(1030, 680), events=events + keys)

    trails, cleared = render(False), render(True)
    old = (module.TOP + 106, module.GAP + 100)  # the first circle, in the 8-bit Fbo on screen
    assert trails[old][:3].max() > 40  # faded, but still there
    assert cleared[old][:3].max() == 0  # wiped by the clear
    now = (module.TOP + 106, module.GAP + 400)
    assert cleared[now][:3].max() > 150  # the circle at the mouse is drawn after the clear


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_shader_prints_lines_and_toggles():
    module = load_example("07_shader.py")
    app = module.ShaderExample()
    lined = render_frames(app, frames=3, size=SIZE, events=[(0, MouseMove(100, 100))])
    assert not_blank(lined)
    # The lines are fixed to the screen: a column down the jar alternates ink and paper.
    column = lined[300:340, 512, :3].astype(int).sum(axis=1)
    assert column.max() - column.min() > 60
    app = module.ShaderExample()
    flat = render_frames(
        app, frames=3, size=SIZE, events=[(0, MouseMove(100, 100)), (1, KeyPress(ord("s")))]
    )
    assert not app.use_shader
    assert np.abs(flat[300:340, 512, :3].astype(int).sum(axis=1) - column).max() > 60


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_shader_pushes_the_picture_away_from_the_mouse():
    module = load_example("07_shader.py")

    def render(mouse):
        app = module.ShaderExample()
        # Pin the clock, so the noise in the vertex shader is the same in both renders.
        with mock.patch.object(type(kiln.clock), "time", property(lambda self: 1.0)):
            return render_frames(app, frames=3, size=SIZE, events=[(0, MouseMove(*mouse))])

    near, away = render((400, 400)), render((2, 760))
    assert not_blank(near)
    # Around the cursor the lines are pushed aside; 330 points from it, nothing moves
    # (the push reaches 300 points out, and vertices move up to 90 further).
    around = np.s_[330:470, 330:470]
    assert np.abs(near[around].astype(int) - away[around]).max() > 60
    far = np.s_[300:500, 730:760]
    assert np.array_equal(near[far], away[far])


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_vbo_matches_mesh():
    module = load_example("08_vbo.py")

    def render(held):
        pinned = property(lambda self: kiln.clock.frame / 60)
        with mock.patch.object(type(kiln.clock), "time", pinned):
            events = [(0, KeyPress(ord("x")))] if held else []
            return render_frames(module.VboExample(), frames=3, size=SIZE, events=events)

    mesh, vbo = render(False), render(True)
    assert not_blank(mesh)
    # Below the text block, the Mesh and the Vbo pictures are the same.
    hud = module.HUD_Y + int(13.6 * module.HUD_LINES)  # 13.6: the bitmap font's line height
    assert np.abs(mesh[hud:].astype(int) - vbo[hud:]).max() <= 2
    assert (mesh[:hud] != vbo[:hud]).any()  # "Current mode" differs


# Two fresh-Python runs of the real entry point, a visible window at the real pace for
# 120 frames, exiting cleanly: the plain 2D + Gui path (09, via ``run_example``) and the
# widest one (the showcase: sound, agents, shaders, every panel in one process). The other
# examples run the same ``kiln.run``; what differs is their own code, which the in-process
# tests below and above render, with the clock pinned and nothing paced.
@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.slow
@pytest.mark.parametrize("filename", ["09_gui.py", "showcase.py"])
def test_example_runs_120_frames_and_exits(filename):
    result = subprocess.run(
        [sys.executable, str(EXAMPLES / filename), "--frames", "120"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


# The examples that the subprocess list used to run and no other test here renders. (The
# rest of that list, 05 06 07 08 13 14 16 17 21 23 24 30 31 and stress, each have an
# in-process render in this file or in test_sound_pluck_sfx.py.)
@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.slow
@pytest.mark.parametrize(
    "filename, class_name",
    [
        ("26_chorus.py", "Chorus"),
        ("27_paths.py", "Paths"),
        ("28_flow_field.py", "FlowFieldExample"),
        ("29_3d.py", "Stage"),
        ("40_post.py", "Post"),
        ("41_live_react.py", "LiveReact"),
        ("abyss.py", "Abyss"),
        ("pilgrim.py", "Pilgrim"),
    ],
)
def test_example_draws_120_frames(filename, class_name):
    module = load_example(filename)
    app = getattr(module, class_name)()
    pixels = render_frames(app, frames=120, size=(module.W, module.H))
    assert not_blank(pixels)


@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.slow
def test_protagonist_runs_120_frames_without_a_mind():
    """``--no-mind``: no model, no network (the row-3 gate's live run asks the model)."""
    result = subprocess.run(
        [sys.executable, str(EXAMPLES / "22_protagonist.py"), "--frames", "120", "--no-mind"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "[22] no mind" in result.stdout


class FakeClaude:
    """The Agent SDK's client, answering every call at once with the same structured answer."""

    def __init__(self, options):
        self.options = options

    async def connect(self):
        pass

    async def query(self, prompt, session_id="default"):
        pass

    async def receive_response(self):
        yield SimpleNamespace(
            is_error=False,
            structured_output={"goal_x": 900.0, "goal_y": 200.0, "say": "follow me"},
        )

    async def disconnect(self):
        pass


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_protagonist_follows_its_minds_goal_and_says_its_line(monkeypatch, capsys):
    from kiln.agents import _claude

    monkeypatch.setattr(_claude, "sdk", lambda: FakeClaude)
    module = load_example("22_protagonist.py")
    app = module.Protagonist()
    distance = []  # the ray's distance to the mind's goal, frame by frame

    def watch(pixels):
        if len(distance) < 3:
            time.sleep(0.2)  # the fake answers on the calls' thread, in no time
        ray = app.pop.index_of(app.ray)
        distance.append(float(np.linalg.norm(app.pop.pos[ray] - (900.0, 200.0))))

    render_frames(app, frames=120, size=(module.W, module.H), on_frame=watch)
    ray = app.pop.index_of(app.ray)
    assert [app.pop.goal_x[ray], app.pop.goal_y[ray]] == [900.0, 200.0]
    assert app.speech[0] == "follow me"
    out = capsys.readouterr().out
    assert "[22] goal applied: [900.0, 200.0]" in out and "[22] voiced say" in out
    assert distance[-1] < distance[10] - 100  # it swims there


class LoggedOut(FakeClaude):
    """The Agent SDK's client without a Claude login: every call is an error."""

    async def receive_response(self):
        yield SimpleNamespace(
            is_error=True, api_error_status=401, subtype="success", structured_output=None
        )


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_protagonist_without_a_login_swims_on_without_a_mind(monkeypatch, capsys):
    from kiln.agents import _claude

    monkeypatch.setattr(_claude, "sdk", lambda: LoggedOut)
    module = load_example("22_protagonist.py")
    module.EVERY = 0.1  # its calls come as often as min_interval lets them
    app = module.Protagonist()

    def wait(pixels):
        time.sleep(0.02)  # the calls' thread answers between frames

    with pytest.warns(RuntimeWarning, match="not logged in"):
        render_frames(app, frames=200, size=(module.W, module.H), on_frame=wait)
    assert app.minds is None
    out = capsys.readouterr().out
    assert out.count("[22] the ray has no mind: its first calls failed: see the warning") == 1


class Flaky(FakeClaude):
    """The Agent SDK's client failing its first call only (a dropped connection, say)."""

    calls = 0

    async def receive_response(self):
        Flaky.calls += 1
        if Flaky.calls == 1:
            raise ConnectionError("dropped")
        async for message in super().receive_response():
            yield message


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_protagonist_keeps_its_mind_through_a_failed_call(monkeypatch, capsys):
    from kiln.agents import _claude

    monkeypatch.setattr(_claude, "sdk", lambda: Flaky)
    module = load_example("22_protagonist.py")
    module.EVERY = 0.1
    app = module.Protagonist()

    def wait(pixels):
        time.sleep(0.02)

    with pytest.warns(RuntimeWarning, match="call failed"):
        render_frames(app, frames=120, size=(module.W, module.H), on_frame=wait)
    assert app.minds is not None and "[22] goal applied" in capsys.readouterr().out


class Far(FakeClaude):
    """The Agent SDK's client answering with a goal far outside the room."""

    async def receive_response(self):
        yield SimpleNamespace(is_error=False, structured_output={"goal_x": 1e6, "goal_y": 1e6})


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_protagonist_keeps_its_ray_in_the_room_whatever_goal_its_mind_sets(monkeypatch):
    from kiln.agents import _claude

    monkeypatch.setattr(_claude, "sdk", lambda: Far)
    module = load_example("22_protagonist.py")
    app = module.Protagonist()
    frames = []

    def wait(pixels):
        if len(frames) < 3:
            time.sleep(0.2)  # the fake answers on the calls' thread, in no time
        frames.append(1)

    render_frames(app, frames=600, size=(module.W, module.H), on_frame=wait)
    ray = app.pop.index_of(app.ray)
    assert [app.pop.goal_x[ray], app.pop.goal_y[ray]] == [1e6, 1e6]  # what the mind said
    corner = (module.W - 40, module.H - 40)  # where the ray goes instead: the room's
    assert np.linalg.norm(app.pop.pos[ray] - corner) < 60


class Answers(FakeClaude):
    """The Agent SDK's client giving ``answers`` in turn, the last one from then on."""

    answers: list = []
    calls = 0

    async def receive_response(self):
        answers = type(self).answers
        answer = answers[min(type(self).calls, len(answers) - 1)]
        type(self).calls += 1
        yield SimpleNamespace(is_error=False, structured_output=answer)


def run_protagonist(monkeypatch, answers, frames, every=None):
    """Example 22 for ``frames`` frames with a fake model giving ``answers`` in turn."""
    from kiln.agents import _claude

    fake = type("Fake", (Answers,), {"answers": answers, "calls": 0})
    monkeypatch.setattr(_claude, "sdk", lambda: fake)
    module = load_example("22_protagonist.py")
    if every is not None:
        module.EVERY = every
    app = module.Protagonist()

    def wait(pixels):
        time.sleep(0.02)  # the fake answers on the calls' thread, between frames

    render_frames(app, frames=frames, size=(module.W, module.H), on_frame=wait)
    return module, app


@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.parametrize("mood", [7, -1])
def test_protagonist_reads_a_mood_outside_its_three_as_calm(monkeypatch, capsys, mood):
    """A model's mood is only a wish: 7 doesn't crash the sketch, and -1 is not 'afraid'."""
    answer = {"goal_x": 900.0, "goal_y": 200.0, "mood": mood}
    module, app = run_protagonist(monkeypatch, [answer], frames=90)
    ray = app.pop.index_of(app.ray)
    assert app.pop.mood[ray] == mood  # what the mind said, kept as data
    assert module.mood_of(app.pop.mood[ray]) == module.CALM
    out = capsys.readouterr().out
    assert "[22] mood applied: calm" in out and "afraid" not in out
    assert "[22] goal applied: [900.0, 200.0]" in out


@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.parametrize("half", [{"goal_x": 900.0}, {"goal_y": 200.0}])
def test_protagonist_takes_no_goal_from_half_a_point(monkeypatch, capsys, half):
    """An answer with one of goal_x and goal_y is not a goal: nothing logged, nothing followed."""
    module, app = run_protagonist(monkeypatch, [half], frames=60)
    ray = app.pop.index_of(app.ray)
    name, value = next(iter(half.items()))
    assert getattr(app.pop, name)[ray] == value  # it landed, as data
    assert app.goal(ray) is None
    assert "goal applied" not in capsys.readouterr().out


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_protagonist_never_pairs_a_new_x_with_an_old_y(monkeypatch, capsys):
    """A whole goal, then an answer with goal_x alone: the step drops the goal, not mixes it."""
    answers = [{"goal_x": 900.0, "goal_y": 200.0}, {"goal_x": 300.0}]
    module, app = run_protagonist(monkeypatch, answers, frames=240, every=0.1)
    ray = app.pop.index_of(app.ray)
    assert [app.pop.goal_x[ray], app.pop.goal_y[ray]] == [300.0, 200.0]
    assert app.goal(ray) is None  # the two were written by different answers
    out = capsys.readouterr().out
    assert "[22] goal applied: [900.0, 200.0]" in out and "300.0" not in out


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_gui_slider_sets_the_radius_and_clicks_outside_move_the_circle():
    module = load_example("09_gui.py")
    app = module.GuiExample()
    # The panel's slider row spans x 26..266 at y 64..88 (Gui() at 16, 16, 260 wide).
    events = [
        (1, MousePress(x=26 + 120, y=76)),  # the middle: (10 + 300) / 2
        (2, MouseRelease()),
        (3, MousePress(x=700, y=500)),  # outside the panel: the sketch's
        (4, MouseRelease()),
    ]
    pixels = render_frames(app, frames=6, size=SIZE, events=events)
    assert not_blank(pixels)
    assert app.radius.value == pytest.approx(155.0)
    assert app.centre == (700, 500)
    assert pixels[500, 700, :3].tolist() == list(module.EMBER)


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_flocking_steps_at_a_fixed_rate_and_space_pauses(pinned_clock):
    module = load_example("16_flocking.py")
    app = module.Flocking()
    hide_tree = [(0, KeyPress(ord("t")))]  # the overlay's slate and green are not on the ramp
    pixels = render_frames(app, frames=31, size=(module.W, module.H), events=hide_tree)
    assert not_blank(pixels)
    assert app.steps == 30  # one 60 Hz step per pinned 60 fps frame, after the first
    assert app.pop.senses.count.mean() > 1  # the sparks see their neighbours
    # The sparks glow on the heat ramp over the clay ground.
    assert pixels[..., 0].max() > 200 and (pixels[..., 0] >= pixels[..., 2]).mean() > 0.99
    paused = module.Flocking()
    render_frames(paused, frames=10, size=(module.W, module.H), events=[(3, KeyPress(ord(" ")))])
    assert paused.paused and paused.steps == 2  # frames 1 and 2; the key lands before 3


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_flocking_tree_sends_the_sparks_near_the_mouse_fleeing(pinned_clock):
    module = load_example("16_flocking.py")
    app = module.Flocking()
    events = [(5, MouseMove(module.W / 2, module.H / 2))]
    render_frames(app, frames=40, size=(module.W, module.H), events=events)
    centre = np.array([module.W, module.H]) / 2
    near = np.linalg.norm(app.pop.pos - centre, axis=1) < module.FEAR * 0.7
    assert near.sum() > 10  # the sparks start in the middle, so some are close
    assert (app.pop.mode[near] == module.FLEE).mean() > 0.9
    far = np.linalg.norm(app.pop.pos - centre, axis=1) > module.FEAR * 1.5
    assert (app.pop.mode[far] == module.FLOCK).all()
    # The tree's counts are what the overlay shows: every spark took one of the two branches.
    counts = dict(zip((name for _, name in app.tree.nodes), app.tree.counts, strict=False))
    assert counts["flee_mouse"][kiln.agents.RUNNING] + counts["flock"][kiln.agents.RUNNING] == (
        module.N
    )
    # Without a mouse in the window nobody flees.
    quiet = module.Flocking()
    render_frames(quiet, frames=10, size=(module.W, module.H))
    assert (quiet.pop.mode == module.FLOCK).all()
    # A mouse that leaves the window is no threat: the sparks stop fleeing its last place.
    left = module.Flocking()
    events = [(5, MouseMove(module.W / 2, module.H / 2)), (30, MouseExit())]
    render_frames(left, frames=40, size=(module.W, module.H), events=events)
    assert (left.pop.mode == module.FLOCK).all()
    # T hides the tree overlay.
    hidden = module.Flocking()
    render_frames(hidden, frames=3, size=(module.W, module.H), events=[(1, KeyPress(ord("t")))])
    assert not hidden.show_tree


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_predators_eat_breed_and_obey_a_fresh_goal_until_it_goes_stale(pinned_clock):
    module = load_example("17_predators.py")
    app = module.Predators()
    pop_after = {}
    going = {}  # go_to_goal's counts: RUNNING on the way, SUCCESS once there

    frames = []

    def watch(_pixels):
        frames.append(None)
        frame = len(frames)
        pop = app.pop
        if frame == 2:  # the shoal's gone: nothing in sight, so a goal is all there is
            pop.kill(pop.kind == module.PREY)
        embers = pop.kind == module.PREDATOR
        goal = np.column_stack([pop.goal_x[embers], pop.goal_y[embers]])
        pop_after[frame] = (np.bincount(pop.mode[embers], minlength=5), goal)
        counts = dict(zip((name for _, name in app.tree.nodes), app.tree.counts, strict=False))
        going[frame] = counts["go_to_goal"].copy()

    seconds = module.GOAL_TTL
    stale = 10 + int(60 * seconds) + 30
    events = [(10, MousePress(x=300, y=200)), (11, MouseRelease())]
    render_frames(app, frames=stale, size=(module.W, module.H), events=events, on_frame=watch)
    assert pop_after[9][0][module.PROWL] == module.N_PREDATORS  # no goal yet: prowl
    # A click is written through the inbox: the goal lands a frame later, and they go.
    assert pop_after[20][0][module.GO] == module.N_PREDATORS
    assert (pop_after[20][1] == (300, 200)).all()
    assert going[20][kiln.agents.RUNNING] == module.N_PREDATORS
    arrived = [going[f][kiln.agents.SUCCESS] for f in range(20, stale - 30)]
    assert max(arrived) > 0  # an ember within 24 points of the goal succeeds
    # The goal stays in the field, but is stale: the tree falls back to prowling.
    assert (pop_after[stale][1] == (300, 200)).all()
    assert pop_after[stale][0][module.PROWL] == module.N_PREDATORS

    # With a shoal: the embers eat, the shoal breeds, and newborns join the tree.
    app = module.Predators()
    render_frames(app, frames=600, size=(module.W, module.H))
    pop = app.pop
    assert app.eaten > 0
    assert pop.id.max() >= module.N_PREY + module.N_PREDATORS  # newborns, with fresh ids
    assert (pop.kind == module.PREDATOR).sum() == module.N_PREDATORS
    pop.sense(module.SIGHT)  # the last step may have killed or spawned: run once more, then count
    module.Creature.run(pop, 1 / 60, rng=app.rng)
    assert app.tree.counts[0].sum() == len(pop)
    assert np.isin(pop.mode[pop.kind == module.PREDATOR], (module.HUNT, module.PROWL)).all()
    assert np.isin(pop.mode[pop.kind == module.PREY], (module.SCHOOL, module.FLEE)).all()


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_a_minnow_feeds_only_one_ember(pinned_clock):
    module = load_example("17_predators.py")
    app = module.Predators()
    render_frames(app, frames=1, size=(module.W, module.H))
    pop = app.pop
    pop.kill(np.flatnonzero(pop.kind == module.PREY)[1:])  # one minnow left
    prey = np.flatnonzero(pop.kind == module.PREY)
    embers = np.flatnonzero(pop.kind == module.PREDATOR)
    pop.pos[embers[:2]] = pop.pos[prey[0]] + (1.0, 0.0)  # two embers on top of it
    pop.pos[embers[2:]] = (50.0, 50.0)
    pop.full[:] = 0
    pop.sense(module.SIGHT)
    before = app.eaten
    app.eat()
    assert app.eaten == before + 1
    assert (pop.kind == module.PREY).sum() == 0
    assert (pop.full > 0).sum() == 1  # only one of the two embers ate


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_meadow_steps_lets_hunters_in_and_out_and_draws_moss_and_grazers(pinned_clock):
    module = load_example("23_ecosystem.py")
    app = module.Ecosystem()
    events = [(10, KeyPress(ord("p")))]
    pixels = render_frames(app, frames=41, size=(module.W, module.H), events=events)
    world = app.world
    assert world.steps == 40  # one 60 Hz step per pinned frame, after the first
    hunters = world.pop.kind == module.HUNTER
    assert world.hunting and hunters.sum() == module.N_HUNTERS
    assert len(world.pop) > module.N_GRAZERS  # the grazers started breeding
    # The meadow is green where the moss is thick, the panel is dark, and grazers are gold.
    meadow = pixels[: module.H - 80, : module.WORLD[0], :3].astype(int)
    assert (meadow[..., 1] > meadow[..., 0] + 20).mean() > 0.1
    assert (meadow[..., 0] > 150).any()
    panel = pixels[300, module.WORLD[0] + 6, :3]
    assert panel.tolist() == list(module.PANEL)
    # P again drives them out, and they stay out; H hides the caption.
    out = module.Ecosystem()
    events = [(2, KeyPress(ord("p"))), (5, KeyPress(ord("p"))), (6, KeyPress(ord("h")))]
    render_frames(out, frames=20, size=(module.W, module.H), events=events)
    assert not out.world.hunting and not (out.world.pop.kind == module.HUNTER).any()
    assert app.caption and not out.caption


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_currents_carry_the_motes_the_school_and_their_glaze(pinned_clock):
    module = load_example("31_currents.py")
    size = (module.W, module.H)
    start = module.Currents()  # the same seed: the same tank one step in
    render_frames(start, frames=2, size=size)
    app = module.Currents()
    render_frames(app, frames=181, size=size)  # three seconds of 60 steps a second
    moved = np.linalg.norm(app.motes.pos - start.motes.pos, axis=1)
    assert np.median(moved) > 5.0  # the motes drift, at up to 40 points a second
    assert (app.fish.pos > 0).all() and (app.fish.pos < size).all()  # off the glass
    assert (app.paint.values.sum(axis=(0, 1)) > 0).all()  # glaze in all three channels


@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.slow
def test_fluid_wakes_curl_into_eddies_that_carry_paint_and_sound(pinned_clock):
    module = load_example("34_fluid.py")
    app = module.FluidTank()
    render_frames(app, frames=181, size=(module.W, module.H))  # three seconds of steps
    assert (app.paint.values.sum(axis=(0, 1)) > 0).all()  # paint in all three channels
    assert np.abs(app.water._wakes).max() > 1.0 and np.abs(app.water._divergence()).max() < 1e-6
    assert (app.fish.pos >= 0).all() and (app.fish.pos <= (module.W, module.H)).all()
    # The fish beat their tails at a rate that follows their speed, and the voices play that.
    np.testing.assert_allclose(
        app.fish.beat_rate, module.BEAT * np.linalg.norm(app.fish.vel, axis=1), rtol=1e-9
    )
    assert (app.voices.ids >= 0).sum() == module.VOICED


@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.perf
def test_currents_holds_60_fps_at_1280_by_800():
    module = load_example("31_currents.py")
    app = module.Currents()
    stamps = []
    draw = app.draw
    app.draw = lambda: (stamps.append(time.perf_counter()), draw())
    render_frames(app, frames=360, size=(module.W, module.H), fps=60)
    frame = np.median(np.diff(stamps[60:])) * 1e3
    print(f"\ncurrents at 1280 x 800: {1000 / frame:.1f} fps (median frame {frame:.2f} ms)")
    assert frame <= 1.05 * 1000 / 60


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_example_42_physarum(pinned_clock):
    module = load_example("42_physarum.py")
    app = module.Physarum()
    size = (module.W, module.H)
    pixels = render_frames(app, frames=240, size=size)
    assert not_blank(pixels)
    assert len(app.pop) == module.N
    assert (app.pop.pos >= 0).all() and (app.pop.pos < size).all()
    # Seeded: the agents have drawn the trail into veins, not left it a haze.
    cells = np.sort(app.trail.values.ravel())[::-1]
    assert cells[: len(cells) // 10].sum() >= 0.45 * cells.sum()  # a haze holds ~0.13
    paused = module.Physarum()
    render_frames(paused, frames=10, size=size, events=[(3, KeyPress(ord(" ")))])
    assert paused.paused and paused.trail.values.sum() < app.trail.values.sum()


@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.perf
def test_physarum_update_and_draw_hold_25_ms_a_frame():
    module = load_example("42_physarum.py")
    app = module.Physarum()
    updates, draws = [], []

    def timed(call, spent):
        def run():
            start = time.perf_counter()
            call()
            spent.append(time.perf_counter() - start)

        return run

    app.update, app.draw = timed(app.update, updates), timed(app.draw, draws)
    render_frames(app, frames=160, size=(module.W, module.H), fps=60)
    frame = (np.median(updates[30:]) + np.median(draws[30:])) * 1e3
    print(f"\nphysarum at {module.N:,} agents: update + draw {frame:.1f} ms")
    assert frame <= 25.0


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_example_43_primordial(pinned_clock):
    module = load_example("43_primordial.py")
    app = module.Primordial()
    size = (module.W, module.H)
    pixels = render_frames(app, frames=2, size=size)
    assert not_blank(pixels)
    start = app.count.mean()
    render_frames(app, frames=300, size=size)  # setup runs again: 600 steps from the same seed
    assert len(app.pop) == module.N
    assert (app.pop.pos >= 0).all() and (app.pop.pos < size).all()
    # Seeded: the soup has gathered into cells, as a free soup would not.
    assert app.count.mean() >= 1.4 * start
    paused = module.Primordial()
    render_frames(paused, frames=10, size=size, events=[(3, KeyPress(ord(" ")))])
    assert paused.paused


@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.perf
def test_primordial_update_and_draw_hold_25_ms_a_frame():
    module = load_example("43_primordial.py")
    app = module.Primordial()
    updates, draws = [], []

    def timed(call, spent):
        def run():
            start = time.perf_counter()
            call()
            spent.append(time.perf_counter() - start)

        return run

    app.update, app.draw = timed(app.update, updates), timed(app.draw, draws)
    render_frames(app, frames=160, size=(module.W, module.H), fps=60)
    frame = (np.median(updates[30:]) + np.median(draws[30:])) * 1e3
    print(f"\nprimordial at {module.N:,} agents: update + draw {frame:.1f} ms")
    assert frame <= 25.0


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_example_44_termites(pinned_clock):
    module = load_example("44_termites.py")
    app = module.Termites()
    size = (module.W, module.H)
    pixels = render_frames(app, frames=300, size=size)
    assert not_blank(pixels)
    assert len(app.termites) == module.TERMITES and len(app.walkers) == module.WALKERS
    for pop in (app.termites, app.walkers):
        assert (pop.pos >= 0).all() and (pop.pos < size).all()
    # Seeded: the termites have closed ground, and neither crowd has come to a stop.
    assert (app.walls.values < 0.5).sum() > 100
    assert app.termite_speed > 0 and app.walker_speed > 0
    assert app.level.max() > 0.5  # some train has fired lately
    paused = module.Termites()
    render_frames(paused, frames=10, size=size, events=[(3, KeyPress(ord(" ")))])
    assert paused.paused and paused.time < 8 * module.DT


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_example_45_biome(pinned_clock):
    module = load_example("45_biome.py")
    app = module.Biome()
    size = (module.W, module.H)
    pixels = render_frames(app, frames=600, size=size)
    assert not_blank(pixels)
    world = app.world
    crowds = {
        "mould": [world.mould],
        "boids": world.flocks,
        "particles": [world.particles],
        "termites": [world.termites],
    }
    counts = {"mould": module.MOULD, "boids": module.FLOCKS * module.FLOCK}
    counts |= {"particles": module.PARTICLES, "termites": module.TERMITES}
    for name, pops in crowds.items():
        assert sum(len(pop) for pop in pops) == counts[name]
        for pop in pops:
            # exactly at the edge is the same cell as 0 on a wrapped field (`% W` of -1e-17)
            assert (pop.pos >= 0).all() and (pop.pos <= size).all()
    # Every species is moving, and the fields hold what the species made of them.
    before = {name: [pop.pos.copy() for pop in pops] for name, pops in crowds.items()}
    world.step()
    for name, pops in crowds.items():
        steps = [
            np.linalg.norm(pop.pos - old, axis=1).mean()
            for pop, old in zip(pops, before[name], strict=True)
        ]
        assert min(steps) > 0, name
    moved = np.linalg.norm(world.mould.pos - before["mould"][0], axis=1)
    assert (abs(moved - module.SPEED * module.DT) < 0.1 * module.SPEED * module.DT).mean() >= 0.9
    assert world.nutrient.values.sum() > 0
    assert (world.walls.values < 0.5).sum() > 100  # the termites have closed some ground
    assert (world.air < 1).any()  # the boids have breathed some air thin
    # With the walls as they are, nobody who is in the open steps into a wall (the termites
    # ignore them, and a wall that grows over an agent lets it walk out).
    walkers = [world.mould, *world.flocks, world.particles]
    nx, ny = world.walls.shape

    def inside(pop):
        cell = np.floor(pop.pos / world.walls.cell).astype(int)
        return world.walls.values[cell[:, 0] % nx, cell[:, 1] % ny] < 0.5

    open_ground = [~inside(pop) for pop in walkers]
    world.move()
    assert (
        sum(int((inside(pop) & free).sum()) for pop, free in zip(walkers, open_ground, strict=True))
        == 0
    )
    # Only the particles make nutrient: with their deposit zeroed none appears. A class reads
    # the module's numbers when it first runs, so this is a fresh copy of the module.
    barren_module = load_example("45_biome.py")
    barren_module.MAKE = barren_module.MAKE_CROWDED = 0.0
    barren = barren_module.World()
    for _ in range(5):
        barren.step()
    assert barren.nutrient.values.sum() == 0
    paused = module.Biome()
    events = [(3, KeyPress(ord(" "))), (4, KeyPress(ord("1")))]
    render_frames(paused, frames=10, size=size, events=events)
    assert paused.paused and paused.world.time < 8 * module.DT
    assert paused.show == [False, True, True, True]


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_example_46_chess():
    pytest.importorskip("mujoco", reason="uv run --with mujoco pytest ... to run it")
    module = load_example("46_chess.py")
    app = module.Chess(step=1 / 60)
    # Space drops them again while they fall: a drop must be drawable before MuJoCo steps.
    pixels = render_frames(app, frames=260, size=(640, 360), events=[(20, KeyPress(ord(" ")))])
    assert not_blank(pixels)
    assert app.clock == pytest.approx(240 / 60, abs=0.05)
    assert (app.data.xpos[1:, 1] > -0.1).all()  # none has fallen through the board
    assert np.median(app.data.xpos[1:, 1]) < 2  # and most have landed


@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.perf
def test_biome_update_and_draw_hold_25_ms_a_frame():
    module = load_example("45_biome.py")
    app = module.Biome()
    frames, update = [], []
    update_call, draw_call = app.update, app.draw

    def timed_update():
        start = time.perf_counter()
        update_call()
        update[:] = [time.perf_counter() - start]

    def timed_draw():
        start = time.perf_counter()
        draw_call()
        frames.append(update[0] + time.perf_counter() - start)

    app.update, app.draw = timed_update, timed_draw
    render_frames(app, frames=160, size=(module.W, module.H), fps=60)
    frame = np.median(frames[30:]) * 1e3
    print(f"\nbiome at {module.MOULD:,} mould agents: update + draw {frame:.1f} ms")
    assert frame <= 25.0


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_foragers_written_as_a_class_feed_on_the_coal_the_mouse_leads(pinned_clock):
    module = load_example("30_foragers.py")
    app = module.Foragers()
    size = (module.W, module.H)
    lead = [(0, MouseMove(300, 200))]
    render_frames(app, frames=1, size=size, events=lead)
    start = app.pop.energy.copy()
    pixels = render_frames(app, frames=121, size=size, events=lead)
    assert not_blank(pixels)
    assert app.coal == (300, 200)
    # 120 steps burn the same from every moth; the ones that reached the coal filled up.
    fed = app.pop.energy > start - 120 * module.BURN / 60 + 1e-9
    assert fed.any() and (app.pop.energy <= module.FULL).all()
    paused = module.Foragers()
    render_frames(paused, frames=10, size=size, events=[(3, KeyPress(ord(" ")))])
    assert paused.paused and paused.time == pytest.approx(2 / 60)


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_neuroevolution_steps_fast_forwards_pauses_and_draws(pinned_clock, monkeypatch):
    module = load_example("24_neuroevolution.py")
    steps = {}  # frame -> steps run in it
    step = module.World.step

    def counted(world, dt):
        steps[kiln.clock.frame] = steps.get(kiln.clock.frame, 0) + 1
        step(world, dt)

    monkeypatch.setattr(module.World, "step", counted)
    app = module.Neuroevolution()
    events = [(5, KeyPress(ord("f"))), (8, KeyPress(ord("f"))), (10, KeyPress(ord("h")))]
    pixels = render_frames(app, frames=21, size=(module.W, module.H), events=events)
    # One step a frame, and more in each frame fast-forward was on (from frame 5 to 8).
    fast = [frame for frame, count in steps.items() if count > 1]
    assert fast and set(fast) <= set(range(5, 9)), steps
    assert sum(steps.values()) > len(steps)
    assert not app.fast and not app.caption
    # Foragers are gold on the dark arena, and the panel is its own colour.
    arena = pixels[:, : module.ARENA[0], :3].astype(int)
    assert ((arena[..., 0] > 150) & (arena[..., 2] < 140)).any()
    assert pixels[600, module.ARENA[0] + 6, :3].tolist() == list(module.PANEL)
    paused = module.Neuroevolution()
    render_frames(paused, frames=12, size=(module.W, module.H), events=[(1, KeyPress(ord(" ")))])
    assert paused.paused and paused.world.time <= 2 / 60


@pytest.mark.gpu
@pytest.mark.slow
def test_sprites_draw_and_sound_the_same_rhythm(pinned_clock):
    """Example 37: one flock's tails beat by one Rhythm on the heard clock, the one its Voices
    plays, and the ten fastest swimmers are heard; fish and medusae flock together."""
    from kiln.sound import offline

    module = load_example("37_sprites.py")
    app = module.Sprites()
    clocks, heard = [], []

    def on_frame(_pixels):
        offline.render(1 / 60)
        clocks.append(app.beat._clock)
        heard.append(int((app.voices.ids >= 0).sum()))

    with offline.rendering():
        pixels = render_frames(app, frames=90, size=(module.W, module.H), on_frame=on_frame)
        for synth in app.voices.instruments:
            synth.note_off()
    assert not_blank(pixels)
    assert clocks[1:] == ["sound"] * 89
    assert heard[-1] == module.VOICED
    assert len(app.pop) == module.N == 300 and len(app.figures) == 10
    assert len(np.unique(app.pop.wears)) == 10  # every figure is worn, all in one flock


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_breathing_hears_the_nearest_eight_and_passes_their_voices_on(pinned_clock):
    """Example 21: of 64 embers the 8 most salient to the mouse are heard (within the hold
    and the margin), breathing on the heard clock while sound is in use; deaths and births
    pass voices on, and no faded ember is heard."""
    from kiln.sound import offline

    module = load_example("21_breathing.py")
    app = module.Breathing()
    audio, heard, clocks = [], [], []

    def on_frame(_pixels):
        audio.append(offline.render(1 / 60)[:, 0])
        heard.append(app.voices.ids)
        clocks.append(app.breath._clock)

    events = [(2, MouseMove(500, 380))]
    with offline.rendering():
        pixels = render_frames(
            app, frames=300, size=(module.W, module.H), events=events, on_frame=on_frame
        )
        for synth in app.voices.instruments:
            synth.note_off()
    assert not_blank(pixels)
    assert clocks[1:] == ["sound"] * 299  # the rule the sound plays is the one drawn
    ids = np.array(heard)
    assert ((ids >= 0).sum(axis=1) == module.VOICED).all()  # 8 heard, always
    assert len(np.unique(ids)) > module.VOICED  # voices passed on, as embers drift and die
    assert app.pop.id.max() >= module.N  # embers were born
    assert np.isin(ids[-1], app.pop.id).all()
    assert app.listener.tolist() == [500, 380]
    # The heard are the most salient, but for the margin and for holders still in their hold
    hold = round(app.voices.hold * 60)  # in frames, at the pinned 60 fps
    young = ids[-1][(ids[-hold - 1 :] != ids[-1]).any(axis=0)]
    settled = np.isin(app.pop.id, ids[-1]) & ~np.isin(app.pop.id, young)
    silent = ~np.isin(app.pop.id, ids[-1])
    assert app.salience[settled].min() >= app.salience[silent].max() - module.MARGIN
    # Heard as seen: no heard ember is fading out or only glowing up (glow 1 is full)
    assert (app.glow[np.isin(app.pop.id, ids[-1])] > 0.5).all()
    assert np.sqrt(np.mean(np.concatenate(audio[60:]) ** 2)) > 0.005
    offline.render(1.5)


@pytest.mark.gpu
def test_osc_example_draws_the_circles_where_the_messages_put_them():
    module = load_example("15_osc.py")
    app = module.OscExample()
    pixels = render_frames(app, frames=60, size=(module.W, module.H))
    assert not_blank(pixels)
    assert app.received > 0  # the sender's messages came back through the receiver
    assert all((x, y) != (module.W / 2, module.H / 2) for x, y, _, _ in app.circles)  # moved
    assert app.receiver.closed and app.sender.closed  # both closed when the sketch ended


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_logo_draws_the_ember():
    module = load_example("logo.py")
    pixels = render_frames(module.LogoExample(), frames=3, size=(module.SIZE, module.SIZE))
    assert not_blank(pixels)
    # The vault's roof, left of the mouth, and the ember at the mouth's centre.
    assert pixels[100, 200, :3].tolist() == list(module.EMBER)
    r, g, b = pixels[288, 200, :3].tolist()
    assert r > 240 and g > 150 and b < 140


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_synth_mouse_plays_pitch_and_cutoff():
    from kiln.sound.offline import render  # conftest sets KILN_AUDIO=offline: no device

    module = load_example("10_synth.py")
    app = module.SynthExample()
    # Halfway across is two octaves up from 55 Hz; the top edge is the brightest cutoff.
    events = [(0, MouseMove(512, 0)), (1, MousePress(x=512, y=0)), (8, MouseRelease())]
    audio = []
    states = []

    def on_frame(_pixels):
        audio.append(render(1 / 60)[:, 0])  # the sound of each frame, as the device would play it
        states.append((app.playing, round(app.pitch(), 6)))

    pixels = render_frames(app, frames=10, size=SIZE, events=events, on_frame=on_frame)
    assert not_blank(pixels)
    assert [playing for playing, _ in states] == [False] + [True] * 7 + [False] * 2
    assert states[3][1] == pytest.approx(220.0)
    assert app.synth.cutoff == pytest.approx(module.BRIGHT_HZ)
    held = np.concatenate(audio[3:8])
    assert np.sqrt(np.mean(held**2)) > 0.02  # a default note at volume 0.5 peaks near -20 dBFS
    render(0.3)
    assert np.abs(render(0.1)[:, 0]).max() < 1e-4


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_drums_example_plays_its_pattern_and_lights_the_picture():
    from kiln.sound.offline import render  # conftest sets KILN_AUDIO=offline: no device

    module = load_example("14_drums.py")
    app = module.DrumsExample()
    # A click on the snare row's ninth cell turns a hit on there, before it comes round.
    row = [name for name, *_ in module.TRACKS].index("snare")
    x = module.GRID_X + 8 * (module.CELL + module.GAP) + module.CELL / 2
    y = module.GRID_Y + row * (module.CELL + module.GAP) + module.CELL / 2
    events = [(0, MouseMove(x, y)), (1, MousePress(x=x, y=y)), (2, MouseRelease())]
    audio = []
    pumps = []

    def on_frame(_pixels):
        audio.append(render(1 / 60)[:, 0])  # the Sequencer schedules as offline renders
        pumps.append(app.pump)

    frames = 120  # 2 s at 60 fps: a bar of 16 steps at 122 BPM is 1.97 s
    pixels = render_frames(app, frames=frames, size=(1024, 768), events=events, on_frame=on_frame)
    app.seq.stop()
    assert not_blank(pixels)
    assert app.grid[row][8] == 1
    heard = app.heard + 1  # steps heard, from 0
    assert heard == int(app.seq.beat * 4) + 1 and heard >= 16
    for track in range(len(module.TRACKS)):  # every row: one hit per step of its pattern heard
        assert app.hits[track] == sum(1 for k in range(heard) if app.grid[track][k % 16])
    assert app.hits[row] >= 2  # the clicked step and the pattern's own
    sound = np.concatenate(audio)
    assert np.sqrt(np.mean(sound**2)) > 0.01
    assert max(pumps) > 0.8  # the sun pumped with the kick
    render(3.0)  # the cymbal rings for over 2 s


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_showcase_reacts_to_input():
    module = load_example("showcase.py")
    app = module.Showcase()
    sx, sy = module.origin(module.slot("p_style"))
    events = [
        (0, MouseEnter()),
        (1, MouseScroll(0, 6)),
        (2, KeyPress(ord("b"))),
        (3, MousePress(x=sx + 174, y=sy + 16)),  # on the style panel: next style
        (4, MouseMove(sx + 234, sy + 46)),
        (5, MouseRelease()),
        (6, Drop(["/tmp/photo.png"])),
        (7, KeyPress(ord("t"))),  # trails on: background auto off
        (8, KeyPress(kiln.Key.TAB)),  # the control panel
        (9, KeyRelease(kiln.Key.TAB)),
        (10, KeyPress(kiln.Key.LEFT_SHIFT)),  # Shift-Tab is not Tab, to kiln.Gui or the showcase
        (11, KeyPress(kiln.Key.TAB)),
        (12, KeyRelease(kiln.Key.TAB)),
        (13, KeyRelease(kiln.Key.LEFT_SHIFT)),
        (14, KeyPress(kiln.Key.TAB)),  # Tab again: the control panel goes, the rose's Gui stays
    ]
    size = (module.W, module.H)
    shown = []  # (control panel, rose's Gui) visible, after each frame

    def seen(_):
        shown.append((app.gui.visible, app.tuner.visible))

    pixels = render_frames(app, frames=16, size=size, events=events, on_frame=seen)
    assert shown[8] == (True, True)  # Tab flips the control panel; the GUI panel's own Gui stays
    assert shown[13] == (True, True)  # Shift-Tab changed nothing
    assert not app.gui.visible and app.tuner.visible
    assert not_blank(pixels)
    assert app.depth == 9  # the scroll reached the top: the tree grows to depth 9 at most
    assert app.bg_index == 1
    assert app.style_index == 1
    assert app.dropped == "photo.png"
    assert app.in_window
    # The frame stays opaque even after the DISABLED blend cell.
    assert (pixels[..., 3] == 255).all()


@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.slow
def test_the_showcase_panel_never_burns_into_its_trails(pinned_clock):
    from kiln.gui.layer import GuiLayer

    module = load_example("showcase.py")
    events = [
        (0, MouseMove(5, 5)),
        (1, KeyPress(ord("t"))),  # trails on: the canvas keeps every frame
        (3, KeyPress(kiln.Key.TAB)),  # the panel, over the trails
        (10, KeyPress(kiln.Key.TAB)),  # and gone
    ]

    def frames(draw_panel):
        shown = []
        with mock.patch.object(GuiLayer, "draw", GuiLayer.draw if draw_panel else lambda _: None):
            art = render_frames(
                module.Showcase(),
                frames=14,
                size=(module.W, module.H),
                events=events,
                on_frame=shown.append,
                with_gui=True,
            )
        return art, shown

    (art, shown), (bare_art, bare) = frames(True), frames(False)
    panel = (slice(40, 160), slice(module.W - 290, module.W))  # the panel and its shadow
    assert np.abs(shown[6][panel].astype(int) - bare[6][panel]).max() > 50
    for frame, frame_bare in zip(shown[10:], bare[10:], strict=True):
        assert np.array_equal(frame[panel], frame_bare[panel])
    assert np.array_equal(art[panel], bare_art[panel])


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_stress_layers_and_keys():
    module = load_example("stress.py")
    app = module.Supernova()
    events = [
        (1, KeyPress(ord("-"))),  # halve the galaxy
        (2, KeyPress(ord("2"))),  # plexus off
        (3, KeyPress(ord("]"))),  # more rose vertices
        (4, MousePress(x=700, y=400)),
    ]
    pixels = render_frames(app, frames=6, size=(module.W, module.H), events=events)
    assert not_blank(pixels)
    assert app.n == 50_000 == len(app.pos)
    assert not app.enabled["plexus"] and app.counts["plexus"] == 0
    assert app.rose_points == 450
    assert app.counts["galaxy"] == 50_000


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_stress_grows_from_the_floor():
    module = load_example("stress.py")
    app = module.Supernova()
    # Seven halvings reach the 1,000 floor; growing from there must add exactly.
    events = [(i, KeyPress(ord("-"))) for i in range(1, 8)] + [(8, KeyPress(ord("+")))]
    render_frames(app, frames=10, size=(module.W, module.H), events=events)
    assert app.n == 2_000 == len(app.pos) == len(app.vel)


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_showcase_hover_every_panel():
    module = load_example("showcase.py")
    app = module.Showcase()
    events = [(0, MouseEnter())]
    count = len(module.PANELS)
    for i in range(count):
        x, y = module.origin(i)
        w, h = module.panel_size(i)
        events.append((i + 1, MouseMove(x + w * 0.7, y + h * 0.4)))
    pixels = render_frames(app, frames=count + 2, size=(module.W, module.H), events=events)
    assert not_blank(pixels)
    assert app.hover == count - 1
    # The grid holds every panel but the last, which is the wide sound panel under it (that the
    # grid has no empty cell is test_showcase_coverage's).
    grid = count - 1
    x, y = module.origin(grid - 1)
    assert x + module.PW <= module.W and y + module.PH <= module.H - module.FOOTER
    x, y = module.origin(module.SOUND)
    w, h = module.panel_size(module.SOUND)
    assert x + w <= module.W and y + h <= module.H - module.FOOTER


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_showcase_text_and_gui_panels():
    from kiln.gui import theme

    module = load_example("showcase.py")
    app = module.Showcase()
    tx, ty = module.origin(module.slot("p_text"))
    gx, gy = module.origin(module.slot("p_gui"))
    # The rose's Gui sits at TUNER in its panel; its rows start under the header.
    left = gx + module.TUNER[0] + theme.PAD
    first = gy + module.TUNER[1] + theme.HEADER + theme.PAD
    petals = first + theme.ROW / 2
    burst = first + 3 * (theme.ROW + theme.GAP) + theme.BUTTON / 2
    events = [
        (0, MouseEnter()),
        (1, MouseMove(tx + 150, ty + 100)),  # hover the text panel: wrap at 138
        (2, MouseMove(left + 20, petals)),
        (3, MousePress(x=left + 20, y=petals)),
        (4, MouseMove(left + 150, petals)),  # drag the petals slider to its top
        (5, MouseRelease()),
        (6, MousePress(x=left + 60, y=burst)),
        (7, MouseRelease()),
    ]
    size = (module.W, module.H)
    pixels = render_frames(app, frames=9, size=size, events=events, with_gui=True)
    assert not_blank(pixels)
    assert app.wrap == 138
    assert app.petals.value == 12
    assert app.burst > 0.5
    assert app.last_button is None  # the Gui kept its clicks: no ripple from mouse_pressed
    assert app.hover == module.slot("p_gui")
    assert (app.tuner.x, app.tuner.y) == (gx + module.TUNER[0], gy + module.TUNER[1])


@pytest.mark.gpu
@pytest.mark.gpu_heavy
@pytest.mark.parametrize("size", [(1598, 1286), (1470, 900), (1200, 847)])
def test_the_rose_gui_stays_in_its_panel_at_any_window_size(size):
    """A Gui keeps its size in points as the canvas scales down: it never covers the rose."""
    module = load_example("showcase.py")
    app = module.Showcase()
    render_frames(app, frames=3, size=size, with_gui=True)
    s, ox, oy = app.canvas
    px, py = module.origin(module.slot("p_gui"))

    def window(x, y):  # a point in the GUI panel, in window points
        return ox + (px + x) * s, oy + (py + y) * s

    left, top = window(0, 0)
    right, bottom = window(module.PW, module.PH)
    caption = window(0, module.CAPTION_Y - module.TEXT_TOP)[1]
    gui = app.tuner
    assert left <= gui.x and gui.x + gui.width <= right
    assert top <= gui.y and gui.y + gui.height <= min(bottom, caption)
    cx, cy, r = app.rose
    (x0, y0), (x1, y1) = window(cx - r, cy - r), window(cx + r, cy + r)
    assert left <= x0 and x1 <= right and top <= y0 and y1 <= caption
    apart = x0 >= gui.x + gui.width or y0 >= gui.y + gui.height
    assert apart, "the rose's Gui covers the rose"
    assert r >= module.ROSE_MIN
    # Unfolded when there is room, as at the design size; folded to its header when not.
    assert gui.collapsed == (size != (module.W, module.H))


def test_showcase_names_every_public_api():
    """Every name in kiln.__all__ and kiln.agents appears in the showcase (run: run_example)."""
    import ast

    import kiln
    from kiln import agents

    # Real uses only: names in code, not in strings, comments or docstrings.
    tree = ast.parse((EXAMPLES / "showcase.py").read_text())
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    used |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    # The sound panel plays a Synth, a Pluck and a groove (Kick, Snare and HiHat in a
    # Sequencer, a Reverb on the master) and draws the spectrum and the level; the other
    # sound names are the sound tutorials' and examples' to show.
    sound = {*kiln._SOUND_NAMES, *kiln._EFFECT_NAMES}
    sound -= {"Synth", "Pluck", "Kick", "Snare", "HiHat", "Sequencer", "Reverb", "master"}
    names = [*kiln.__all__, *kiln._SOUND_NAMES, *kiln._EFFECT_NAMES]
    names += agents.__all__  # the agents panel: a flock grazing moss, a predator and their tree
    # The names the showcase has no place for, each with where it is shown instead.
    neuroevolution = "evolution and brains: examples/24_neuroevolution.py"
    elsewhere = {
        # Called in place of kiln.run, never from a running sketch.
        "film": "a sketch filmed: docs/tutorials/video.qmd",
        # The panel's leaves are always RUNNING, and its conditions return True or False.
        "SUCCESS": "a leaf that finishes: examples/17_predators.py (go_to_goal)",
        "FAILURE": "a leaf that fails: the agents.Agent reference",
        "Status": "the type of SUCCESS, FAILURE and RUNNING: the agents.Agent reference",
        # What tree_view returns: the panel gets one (Creature.tree_view) and draws it.
        "TreeView": "the type of Creature.tree_view(pop): the behaviour-trees reference",
        "Genome": "genes and traits: examples/23_ecosystem.py and 24_neuroevolution.py",
        "Crossover": neuroevolution,
        "Selection": neuroevolution,
        "next_generation": neuroevolution,
        "Brains": neuroevolution,
        "Activation": neuroevolution,
        "drive": neuroevolution,
        "rays": neuroevolution,
        "ray_directions": neuroevolution,
        "flee": "the panel's prey evade, flee's predictive form: examples/16, 17 and 23",
        "contain": "walls; the panel's world wraps: examples/23_ecosystem.py and 27_paths.py",
        "avoid": "obstacles; the panel has none: examples/27_paths.py",
        "follow": "flow fields; the panel has none: examples/28_flow_field.py",
        "drift": "currents; the panel has none: examples/31_currents.py",
        "sniff": "a trail to follow: examples/42_physarum.py",
        "primordial": "particles that turn with their crowd: examples/43_primordial.py",
        "blocked": "walls the agents cannot cross; the panel has none: examples/44_termites.py",
        "FlowField": "flow fields; the panel has none: examples/28_flow_field.py",
        "Fluid": "a solved flow; the panel has none: examples/34_fluid.py",
        "follow_path": "paths; the panel has none: examples/27_paths.py",
        # The panel is silent; these sound, so the multimodal-agents tutorial and two
        # examples show them (docs/tutorials/multimodal-agents.qmd).
        "Rhythm": "breathing: the multimodal-agents tutorial and examples/21_breathing.py",
        "Wave": "breathing: the multimodal-agents tutorial and examples/21_breathing.py",
        "heard": "event trains that quicken agents; the panel has none: kiln.react.Pulse's form",
        "Voices": "heard: the multimodal-agents tutorial, examples/21_breathing.py and 26",
        "Messages": "calls: the multimodal-agents tutorial and examples/26_chorus.py",
        "Inbox": "calls: the multimodal-agents tutorial and examples/26_chorus.py",
        # A mind calls a model: the agent-minds tutorial and example 22 show it.
        "Minds": "minds: the agent-minds tutorial and examples/22_protagonist.py",
        "MindError": "minds: the agent-minds tutorial and examples/22_protagonist.py",
        # Video needs the video extra, which the showcase doesn't: a movie and the camera are
        # drawn like the images panel's picture, so its tutorial is listed under that panel.
        "Video": "a movie: the video tutorial and examples/29_video.py",
        "Webcam": "the camera: the video tutorial and examples/32_webcam.py",
        # Motion reads a Video or a Webcam, so it needs the extra as they do; the pool shows it.
        "Motion": "the camera's movement: the ripple-pool tutorial and examples/33_ripple_pool.py",
        # 3D draws through a camera, in its own tutorial and example: the showcase's panels are 2D.
        "Camera": "the 3D view: the 3D tutorial and examples/29_3d.py",
        "box": "a lit box: the 3D tutorial and examples/29_3d.py",
        "sphere": "a lit sphere: the 3D tutorial and examples/29_3d.py",
        "plane": "a lit plane: the 3D tutorial and examples/29_3d.py",
        "cylinder": "a lit cylinder: the 3D tutorial and examples/29_3d.py",
        "boxes": "thousands of boxes in one call: the 3D tutorial and examples/29_3d.py",
        "spheres": "thousands of spheres in one call: the 3D tutorial and examples/29_3d.py",
        "light": "the one light: the 3D tutorial and examples/29_3d.py",
        "environment": "realistic light in 3D: tests/test_realistic.py and the 3D reference",
        "Model": "a 3D model from a file: tests/test_gltf.py and the 3D reference",
        "images": "one image drawn many times: examples/37_sprites.py",
        "cutout": "a scanned plate cut into figures: examples/37_sprites.py",
        # Effects on the whole frame would glow and trail every panel: an example of their own.
        "Bloom": "the frame's glow: examples/40_post.py",
        "Trails": "the frame's trails: examples/40_post.py",
        "NCA": "a grid of cells that a learned rule updates: the GPGPU tutorial",
        "NCAModel": "the rule an NCA runs: the GPGPU tutorial",
    }
    missing = [name for name in names if name != "run" and name not in used | sound | {*elsewhere}]
    assert missing == []


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_showcase_uses_sound():
    """The showcase calls kiln.sound, yet a run with no clicks imports Numba for its agents and,
    after enough custom shapes, for the tessellation kernels only.

    The agents panel is an ``agents.Agent`` class, which numba compiles at its first run, in
    setup. The custom-shape panels load the compiled tessellation loops once the showcase has
    drawn enough shapes (``tessellate._COLD_FILLS``; tests/test_shape.py covers that gate).
    Nothing else loads numba: importing the showcase and setting up the panels before the
    agents don't, and with the agents panel left out and that gate held shut, 120 frames of
    every other panel never import it.
    """
    import ast

    tree = ast.parse((EXAMPLES / "showcase.py").read_text())
    assert any(isinstance(n, ast.Attribute) and n.attr == "sound" for n in ast.walk(tree))
    start = (
        f"import sys; sys.path.insert(0, {str(EXAMPLES)!r})\n"
        "import showcase\n"
        "from kiln.testing import pinned_clock, render_frames\n"
        "assert 'numba' not in sys.modules, 'importing the showcase imported numba'\n"
    )
    first = (
        "class Watched(showcase.Showcase):\n"
        "    def setup_agents(self):\n"
        "        assert 'numba' not in sys.modules, 'numba was imported before the agents'\n"
        "        super().setup_agents()\n"
        "        assert 'numba' in sys.modules, 'the agents ran without numba'\n"
        "with pinned_clock(60):\n"
        "    render_frames(Watched(), frames=120, size=(showcase.W, showcase.H))\n"
    )
    without_agents = (
        "class NoAgents(showcase.Showcase):\n"
        "    def setup_agents(self): pass\n"
        "    def step_agents(self, dt): pass\n"
        "    def p_agents(self, mx, my, hover): pass\n"
        "from kiln.graphics import tessellate\n"
        "tessellate._COLD_FILLS = 10**9\n"
        "with pinned_clock(60):\n"
        "    render_frames(NoAgents(), frames=120, size=(showcase.W, showcase.H))\n"
        "assert 'numba' not in sys.modules, 'numba was imported'\n"
    )
    for code in (start + first, start + without_agents):
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_showcase_sound_panel_plays_on_click():
    from kiln.sound.offline import render

    module = load_example("showcase.py")
    app = module.Showcase()
    x, y = module.origin(module.SOUND)
    mid = x + (module.W - 2 * module.GAP) / 2
    events = [
        (0, MouseEnter()),
        (1, MouseMove(mid, y + 60)),
        (3, MousePress(x=mid, y=y + 60)),
        (4, MouseRelease()),
    ]
    heard = []

    def on_frame(_pixels):
        heard.append(float(np.abs(render(1 / 60)).max()))

    pixels = render_frames(
        app, frames=20, size=(module.W, module.H), events=events, on_frame=on_frame
    )
    assert not_blank(pixels)
    assert max(heard[:3]) < 1e-4 and max(heard[3:]) > 0.01  # silent until the click
    assert app.note == 48 + 12  # halfway across: C4
    assert app.sound_on
    # Released with the mouse: three seconds on, the sound has died away.
    render_frames(app, frames=180, size=(module.W, module.H), on_frame=on_frame)
    assert max(heard[-10:]) < 1e-3


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_showcase_sound_panel_click_plays_one_bar_of_groove_with_its_playhead():
    from kiln.sound.offline import render

    module = load_example("showcase.py")
    app = module.Showcase()
    x, y = module.origin(module.SOUND)
    events = [(0, MouseEnter()), (1, MouseMove(x + 400, y + 60))]
    events += [(3, MousePress(x=x + 400, y=y + 60)), (4, MouseRelease())]
    heard, steps, master = [], [], []

    def on_frame(_pixels):
        heard.append(float(np.abs(render(1 / 60)).max()))
        steps.append(app.groove_step())
        if len(heard) == 10:
            master.extend(type(fx).__name__ for fx in kiln.master.fx)

    render_frames(app, frames=200, size=(module.W, module.H), events=events, on_frame=on_frame)
    assert max(heard[:3]) < 1e-4 and steps[:3] == [None] * 3  # silent until the click
    played = [s for s in steps if s is not None]
    assert played == sorted(played) and {0, 4, 8, 12, 15} <= set(played)  # the playhead
    # A bar at 122 bpm is about 1.97 s (118 frames): the snare on step 12 is heard at
    # about 1.5 s, long after the click's synth note was released.
    assert max(heard[90:100]) > 0.05
    assert master == ["Reverb"]
    assert not app.groove.playing and steps[-1] is None  # one bar, then it stops


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_showcase_gpu_keys():
    module = load_example("showcase.py")
    app = module.Showcase()
    events = [(1, KeyPress(ord("n"))), (2, KeyPress(ord("e"))), (3, KeyPress(ord("s")))]
    pixels = render_frames(app, frames=6, size=(module.W, module.H), events=events)
    assert not_blank(pixels)
    assert (app.filter_index, app.wrap_index) == (1, 1)
    assert app.shot == f"saved {module.SHOT.name}"
    assert re.match(r"line 5\b", app.shader_error)  # Kiln's line number, not the compiler's words


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_gui_synth_example_keyboard_plays_and_the_panel_drives_the_synth():
    from kiln.sound import note_to_freq

    module = load_example("20_gui_synth.py")
    app = module.GuiSynthExample()
    events = [(1, MousePress(x=60, y=300)), (3, MouseRelease())]  # a white key on the panel's strip
    held = []
    pixels = render_frames(
        app,
        frames=5,
        size=(module.WIDTH, module.HEIGHT),
        with_gui=True,
        events=events,
        on_frame=lambda _: held.append(app.held.copy()),
    )
    assert not_blank(pixels)
    assert [bool(h) for h in held] == [False, True, True, False, False]  # while the key is down
    app.gui._params["Filter/cutoff"].value = 777.0
    app.gui._params["wave"].value = "pulse"
    assert app.synth.cutoff == 777.0 and app.synth.osc2_wave == "pulse"
    assert note_to_freq(60) == pytest.approx(261.6256, abs=1e-3)


def panel_pixels(module, pixels, name):
    """The pixels of one showcase panel, from a render at the design size and ratio 1."""
    x, y = module.origin(module.slot(name))
    w, h = module.panel_size(module.slot(name))
    return pixels[y : y + h, x : x + w].astype(int)


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_showcase_gpgpu_particles_move_and_the_mouse_stirs_them(pinned_clock):
    module = load_example("showcase.py")
    app = module.Showcase()
    x, y = module.origin(module.slot("p_gpgpu"))
    events = [(0, MouseEnter()), (6, MouseMove(x + 150, y + 130))]
    frames = []
    render_frames(app, frames=8, size=(module.W, module.H), events=events, on_frame=frames.append)
    before, after = (panel_pixels(module, frames[i], "p_gpgpu") for i in (2, 5))
    assert np.abs(after - before).max() > 50  # the particles moved
    assert [(f.width, f.height, f.format) for f in app.state] == [
        (*module.STATE, kiln.TextureFormat.RGBA32F)
    ] * 2
    assert app.hover == module.slot("p_gpgpu")
    assert app.flow["stir"] == pytest.approx((150 - 10, 130 - 32, 1.0))  # in the field


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_showcase_instancing_panel_takes_two_draw_calls(pinned_clock):
    """Every arrow in one instanced draw, and the panel's labels in one more."""
    from kiln import _state

    module = load_example("showcase.py")

    class OnePanel(module.Showcase):
        body = None  # the panel drawn, alone; None draws nothing

        def draw(self):
            if self.body:
                getattr(self, self.body)(150, 130, True)

    def draws(body):
        app, seen = OnePanel(), []
        app.body = body
        on_frame = lambda _: seen.append(_state.renderer.draw_calls)  # noqa: E731
        render_frames(app, frames=3, size=(module.W, module.H), on_frame=on_frame)
        return seen[-1]

    assert draws("p_instancing") - draws(None) == 2


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_showcase_frame_timers_run_on_the_frame_time():
    """The agents' fixed steps leave the frame's dt alone: the rose turns at spin a second."""
    from kiln.testing import pinned_clock

    module = load_example("showcase.py")
    app = module.Showcase()
    with pinned_clock(30):  # two fixed 1/60 s steps a frame, each frame 1/30 s
        render_frames(app, frames=20, size=(module.W, module.H))
    assert app.rose_angle == pytest.approx(19 * app.spin.value / 30)  # frame 0 has no dt


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_showcase_agents_flock_decide_and_hovering_shows_their_tree(pinned_clock):
    from kiln.agents.agent import TreeView

    module = load_example("showcase.py")
    app = module.Showcase()
    x, y = module.origin(module.slot("p_agents"))
    events = [(0, MouseEnter()), (8, MouseMove(x + 150, y + 130))]
    frames, modes, trees = [], set(), []
    tree_draw = TreeView.draw

    def draw_tree(tree, *at):
        trees.append(len(frames))  # the frame it was drawn in
        tree_draw(tree, *at)

    def seen(pixels):
        frames.append(panel_pixels(module, pixels, "p_agents"))
        modes.update(app.flock.mode.tolist())

    with mock.patch.object(TreeView, "draw", draw_tree):
        render_frames(app, frames=10, size=(module.W, module.H), events=events, on_frame=seen)
    assert {module.FLOCK, module.BOLT, module.CHASE} <= modes  # the tree sends them all ways
    failure, success, running = app.brain.counts[0]
    assert failure == success == 0 < running  # every agent reached the root, and is doing something
    assert np.abs(frames[4] - frames[2]).max() > 50  # the flock moves
    assert app.hover == module.slot("p_agents")
    assert trees == [8, 9]  # the tree is drawn while the panel is hovered, only
    # Life: ten seconds on, prey have died and been born, and about 200 live.
    for _ in range(600):
        app.step_agents(1 / 60)
    pop = app.flock
    assert 150 < len(pop) <= module.ROOM and (pop.kind != module.PREY).sum() == 1
    assert pop.id.max() >= module.ROOM  # prey were born (ids are never reused), so some died
    assert (app.moss.values < app.moss.cap - 0.1).any()  # the flock grazed the moss down


@pytest.mark.gpu
@pytest.mark.gpu_heavy
def test_showcase_window_fits_1080p_and_hidden_renders_keep_their_size():
    """The showcase opens within a 1920 x 1080 display; a test render is never clamped to one."""
    module = load_example("showcase.py")
    w, h = module.WINDOW
    assert w <= 1920 and h <= 1000
    assert abs(w / h - module.W / module.H) < 0.01  # the canvas scales evenly: no bars
    # Taller than any display: a hidden window keeps the size it was asked for.
    pixels = render_frames(module.Showcase(), frames=1, size=(module.W, 2200))
    assert pixels.shape[:2] == (2200, module.W)


def test_live_monitor_relays_byte_for_byte_and_still_reads_the_stream():
    """--forward: every datagram reaches the forward port as sent, and the monitor's Set sees it."""
    import socket

    from pythonosc.osc_message_builder import OscMessageBuilder

    from kiln import _state, live, osc

    module = load_example("12_live_monitor.py")

    def message(address, *args):
        builder = OscMessageBuilder(address)
        for arg in args:
            builder.add_arg(arg)
        return builder.build().dgram

    sent = [
        message("/kiln/track", 3, "Kick", 1.0, 0.25, 0.25),
        message("/kiln/meter", 3, 0.5, *[0.25] * live.NBANDS),
        message("/kiln/beat", 8.0, 124.0, 1),
        b"\x00 not osc at all",  # sent on as it came, though nothing can read it
    ]
    forward = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    forward.bind(("127.0.0.1", 0))
    forward.settimeout(5.0)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as spare:
        spare.bind(("127.0.0.1", 0))
        dead = spare.getsockname()[1]  # a port nobody listens on once this closes
    relay = module.Relay(0, [("127.0.0.1", dead), ("127.0.0.1", forward.getsockname()[1])])
    lset = live.Set(0)
    try:
        relay.start(lset.port)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            for datagram in sent:
                sender.sendto(datagram, ("127.0.0.1", relay.port))
        received = [forward.recvfrom(65535)[0] for _ in sent]
        assert received == sent  # byte for byte, in order, with a dead target beside it
        deadline = time.monotonic() + 5.0
        while not (lset.tracks and lset.tracks[0].present and lset.playing):
            if time.monotonic() > deadline:
                break
            kiln.testing.drain_calls()
            lset.update(1 / 60)
            time.sleep(0.01)
        kiln.testing.drain_calls()
        lset.update(1 / 60)
        track = lset.tracks[0]
        assert (track.index, track.name, track.present) == (3, "Kick", True)
        assert lset.tempo == 124.0 and lset.playing
        assert relay.received == len(sent)
        while relay.sent + relay.failed < 2 * len(sent) and time.monotonic() < deadline:
            time.sleep(0.01)  # the counters follow the sends
        assert relay.sent + relay.failed == 2 * len(sent)
        assert relay.out.getsockname()[0] == "0.0.0.0"  # not loopback: it can reach other computers
    finally:
        relay.close()
        assert not relay.alive
        lset.close()
        forward.close()
        osc._close_all()
        live._close_all()
        _state.inbox.clear()


def _free_udp_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.mark.parametrize(
    "argv",
    [
        ["--forward", "PORT"],  # its own port: the relay would feed itself
        ["--forward", "localhost:PORT"],
        ["--forward", "\u00fc" * 70 + ":7410"],  # a host that cannot be resolved
        ["--forward", "7410", "--replay", "x.jsonl"],
        ["--replay", "x.jsonl", "--still", "out.png", "--at", "0"],
    ],
)
def test_live_monitor_refuses_bad_arguments(monkeypatch, argv):
    module = load_example("12_live_monitor.py")
    port = _free_udp_port()
    argv = [a.replace("PORT", str(port)) for a in argv]
    monkeypatch.setattr(sys, "argv", ["12_live_monitor.py", "--port", str(port), *argv])
    with pytest.raises(SystemExit) as stop:
        module.main()
    assert stop.value.code == 2  # argparse's: one line, no traceback, nothing bound


def test_live_monitor_relay_goes_on_past_a_target_that_raises():
    import socket

    module = load_example("12_live_monitor.py")
    forward = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    forward.bind(("127.0.0.1", 0))
    forward.settimeout(5.0)
    bad = ("\u00fc" * 70, 9)  # sendto raises something that is not an OSError
    relay = module.Relay(0, [bad, ("127.0.0.1", forward.getsockname()[1])])
    try:
        relay.start(_free_udp_port())
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            for n in range(3):
                sender.sendto(bytes([n]), ("127.0.0.1", relay.port))
        assert [forward.recvfrom(16)[0] for _ in range(3)] == [b"\x00", b"\x01", b"\x02"]
        deadline = time.monotonic() + 5.0
        while relay.sent + relay.failed < 6 and time.monotonic() < deadline:
            time.sleep(0.01)  # the counters follow the sends
        assert relay.alive and relay.failed == 3 and relay.sent == 3
    finally:
        relay.close()
        forward.close()


@pytest.mark.gpu
def test_live_monitor_draws_a_row_for_each_track_of_a_take():
    module = load_example("12_live_monitor.py")
    take = Path(__file__).parent / "data" / "notes.jsonl"
    app = module.LiveMonitor(kiln.live.Set.replay(take), fixed_dt=1 / 60)
    pixels = render_frames(app, frames=240, size=(module.W, module.H))[..., :3].astype(int)
    colors = [module.vivid(track.color) for track in app.live.tracks]
    assert len(colors) == 3
    for row, color in enumerate(colors):
        y = module.HEAD_H + 8 + round((row + 0.5) * module.MAX_ROW_H)
        assert np.abs(pixels[y, module.MARGIN + 3] - color).max() <= 2  # the track's colour
        graph = pixels[y, module.W // 2 : module.W - module.SPECTRUM_W - 40]
        assert np.abs(graph - graph[0]).max() > 60  # its level and hits are in the graph
