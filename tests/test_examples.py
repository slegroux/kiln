"""The examples render a few frames, with scripted input where they use it."""

import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

import kiln
from kiln.testing import (
    Drop,
    KeyPress,
    KeyRelease,
    MouseEnter,
    MouseMove,
    MousePress,
    MouseRelease,
    Scroll,
    render_frames,
)

pytestmark = pytest.mark.gpu

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def load(filename: str):
    """Imports an example file; its ``_common`` helper sits next to it."""
    if str(EXAMPLES) not in sys.path:
        sys.path.insert(0, str(EXAMPLES))
    spec = importlib.util.spec_from_file_location("example_" + filename[:2], EXAMPLES / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SIZE = (1024, 768)


def not_blank(pixels: np.ndarray) -> bool:
    return len(np.unique(pixels.reshape(-1, 4), axis=0)) > 3


@pytest.mark.slow
def test_graphics():
    module = load("01_graphics.py")
    pixels = render_frames(
        module.GraphicsExample(), frames=3, size=SIZE, events=[(1, KeyPress(ord("s")))]
    )
    assert not_blank(pixels)
    # The orange circle's fill, at (100, 400).
    assert pixels[400, 100, :3].tolist() == [255, 130, 0]


@pytest.mark.slow
def test_polygon_drag_handle():
    module = load("02_polygon.py")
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


@pytest.mark.slow
def test_blending_keys_switch_mode():
    module = load("03_blending.py")
    app = module.BlendingExample()
    events = [(0, MouseMove(300, 200)), (1, KeyPress(ord("2")))]
    pixels = render_frames(app, frames=3, size=SIZE, events=events)
    assert not_blank(pixels)
    assert app.event_string == "Add"


@pytest.mark.slow
def test_noise_field_click_and_debug():
    module = load("04_noise_field.py")
    app = module.NoiseFieldExample()
    events = [(1, KeyPress(ord("d"))), (2, MousePress(x=10, y=10))]
    pixels = render_frames(app, frames=3, size=SIZE, events=events)
    assert not_blank(pixels)
    assert app.debug_mode
    assert app.points.shape == (module.N_POINTS, 2)


def test_image_loader_loupe_and_halftone():
    module = load("05_image_loader.py")
    app = module.ImageLoaderExample()
    events = [(0, MouseMove(100, 200)), (1, KeyPress(ord("c")))]
    pixels = render_frames(app, frames=3, size=SIZE, events=events)
    assert not_blank(pixels)
    assert app.coloured
    # The loupe looks at the plate under the mouse, in image pixels.
    assert app.look == (100 - module.PLATE_X, 200 - module.PLATE_Y)
    # The original is drawn pixel for pixel; the halftone has ink where the plate is dark.
    plate = app.plate.get_pixels()
    x, y = 50, 300
    shown = pixels[module.PLATE_Y + y, module.PLATE_X + x, :3].astype(int)
    assert np.abs(shown - plate[y, x, :3]).max() <= 3
    halftone = pixels[
        module.PLATE_Y : module.PLATE_Y + plate.shape[0],
        module.HALFTONE_X : module.HALFTONE_X + plate.shape[1],
    ]
    assert (halftone[..., :3].sum(axis=2) < 3 * 140).any()


def test_fbo_trails_fade_keys_and_mouse():
    module = load("06_fbo_trails.py")
    app = module.FboTrailsExample()
    events = [(0, KeyPress(ord("2"))), (1, MouseMove(300, 300)), (2, KeyRelease(ord("2")))]
    pixels = render_frames(app, frames=4, size=(1030, 680), events=events)
    assert not_blank(pixels)
    assert app.fade == 40  # the key was let go
    # The circle at the mouse is in both Fbos, at (300, 300 - TOP) in each.
    left = pixels[300, module.GAP + 300, :3]
    right = pixels[300, 2 * module.GAP + module.SIDE + 300, :3]
    assert left.max() > 150 and right.max() > 150


@pytest.mark.parametrize("key, fade", [("1", 1), ("2", 5), ("3", 15)])
def test_fbo_trails_number_keys_set_the_fade_amount(key, fade):
    module = load("06_fbo_trails.py")
    app = module.FboTrailsExample()
    render_frames(app, frames=3, size=(1030, 680), events=[(0, KeyPress(ord(key)))])
    assert app.fade == fade  # held to the end


def test_fbo_trails_c_clears_the_fbos_every_frame():
    module = load("06_fbo_trails.py")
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


def test_shader_prints_lines_and_toggles():
    module = load("07_shader.py")
    app = module.ShaderExample()
    lined = render_frames(app, frames=3, size=SIZE, events=[(0, MouseMove(100, 100))])
    assert not_blank(lined)
    # The lines are fixed to the screen: a column down the plate alternates ink and paper.
    column = lined[300:340, 512, :3].astype(int).sum(axis=1)
    assert column.max() - column.min() > 60
    app = module.ShaderExample()
    flat = render_frames(
        app, frames=3, size=SIZE, events=[(0, MouseMove(100, 100)), (1, KeyPress(ord("s")))]
    )
    assert not app.use_shader
    assert np.abs(flat[300:340, 512, :3].astype(int).sum(axis=1) - column).max() > 60


def test_shader_pushes_the_picture_away_from_the_mouse():
    module = load("07_shader.py")

    def render(mouse):
        app = module.ShaderExample()
        # Pin the clock, so the noise in the vertex shader is the same in both renders.
        with mock.patch.object(kiln, "get_elapsed_time", lambda: 1.0):
            return render_frames(app, frames=3, size=SIZE, events=[(0, MouseMove(*mouse))])

    near, away = render((400, 400)), render((2, 760))
    assert not_blank(near)
    # Around the cursor the lines are pushed aside; 330 points from it, nothing moves
    # (the push reaches 300 points out, and vertices move up to 90 further).
    around = np.s_[330:470, 330:470]
    assert np.abs(near[around].astype(int) - away[around]).max() > 60
    far = np.s_[300:500, 730:760]
    assert np.array_equal(near[far], away[far])


def test_vbo_matches_mesh():
    module = load("08_vbo.py")

    def render(held):
        with mock.patch.object(kiln, "get_elapsed_time", lambda: kiln.get_frame_num() / 60):
            events = [(0, KeyPress(ord("x")))] if held else []
            return render_frames(module.VboExample(), frames=3, size=SIZE, events=events)

    mesh, vbo = render(False), render(True)
    assert not_blank(mesh)
    # Below the text block, the Mesh and the Vbo pictures are the same.
    hud = module.HUD_Y + int(13.6 * module.HUD_LINES)  # 13.6: the bitmap font's line height
    assert np.abs(mesh[hud:].astype(int) - vbo[hud:]).max() <= 2
    assert (mesh[:hud] != vbo[:hud]).any()  # "Current mode" differs


@pytest.mark.slow
@pytest.mark.parametrize(
    "filename",
    [
        "05_image_loader.py",
        "06_fbo_trails.py",
        "07_shader.py",
        "08_vbo.py",
        "09_gui.py",
        "showcase.py",
        "stress.py",
        "abyss.py",
        "pilgrim.py",
        "14_drums.py",
        "13_sfx.py",
    ],
)
def test_example_runs_120_frames_and_exits(filename):
    result = subprocess.run(
        [sys.executable, str(EXAMPLES / filename), "--frames", "120"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_gui_slider_sets_the_radius_and_clicks_outside_move_the_circle():
    module = load("09_gui.py")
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


def test_logo_draws_the_ember():
    module = load("logo.py")
    pixels = render_frames(module.LogoExample(), frames=3, size=(module.SIZE, module.SIZE))
    assert not_blank(pixels)
    # The vault's roof, left of the mouth, and the ember at the mouth's centre.
    assert pixels[100, 200, :3].tolist() == list(module.EMBER)
    r, g, b = pixels[288, 200, :3].tolist()
    assert r > 240 and g > 150 and b < 140


def test_synth_mouse_plays_pitch_and_cutoff():
    from kiln.sound.offline import render  # conftest sets KILN_AUDIO=offline: no device

    module = load("10_synth.py")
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


def test_drums_example_plays_its_pattern_and_lights_the_picture():
    from kiln.sound.offline import render  # conftest sets KILN_AUDIO=offline: no device

    module = load("14_drums.py")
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


def test_showcase_reacts_to_input():
    module = load("showcase.py")
    app = module.Showcase()
    events = [
        (0, MouseEnter()),
        (1, Scroll(0, 6)),
        (2, KeyPress(ord("b"))),
        (3, MousePress(x=500, y=330)),  # the style panel: next style
        (4, MouseMove(560, 360)),
        (5, MouseRelease()),
        (6, Drop(["/tmp/photo.png"])),
        (7, KeyPress(ord("t"))),  # trails on: background auto off
        (8, KeyPress(kiln.Key.TAB)),  # the control panel
    ]
    size = (module.W, module.H)
    pixels = render_frames(app, frames=10, size=size, events=events)
    assert app.gui.visible
    assert not_blank(pixels)
    assert app.depth == 10
    assert app.bg_index == 1
    assert app.style_index == 1
    assert app.dropped == "photo.png"
    assert app.in_window
    # The frame stays opaque even after the DISABLED blend cell.
    assert (pixels[..., 3] == 255).all()


@pytest.mark.slow
def test_the_showcase_panel_never_burns_into_its_trails(pinned_clock):
    from kiln.gui.layer import GuiLayer

    module = load("showcase.py")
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


def test_stress_layers_and_keys():
    module = load("stress.py")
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


def test_stress_grows_from_the_floor():
    module = load("stress.py")
    app = module.Supernova()
    # Seven halvings reach the 1,000 floor; growing from there must add exactly.
    events = [(i, KeyPress(ord("-"))) for i in range(1, 8)] + [(8, KeyPress(ord("+")))]
    render_frames(app, frames=10, size=(module.W, module.H), events=events)
    assert app.n == 2_000 == len(app.pos) == len(app.vel)


def test_showcase_hover_every_panel():
    module = load("showcase.py")
    app = module.Showcase()
    events = [(0, MouseEnter())]
    for i in range(16):
        x, y = module.origin(i)
        events.append((i + 1, MouseMove(x + module.PW * 0.7, y + module.PH * 0.4)))
    pixels = render_frames(app, frames=18, size=(module.W, module.H), events=events)
    assert not_blank(pixels)
    assert app.hover == 15


def test_showcase_names_every_public_api():
    """Every name in kiln.__all__ appears in the showcase (run: through run_example)."""
    import ast

    import kiln

    # Real uses only: names in code, not in strings, comments or docstrings.
    tree = ast.parse((EXAMPLES / "showcase.py").read_text())
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    used |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    # The sound panel plays a Synth and a Pluck and draws the spectrum and the level; the
    # other sound names are the sound tutorials' and examples' to show.
    sound = {*kiln._SOUND_NAMES, *kiln._EFFECT_NAMES, *kiln._FUNCTION_MODULES}
    sound -= {"Synth", "Pluck", "get_spectrum", "get_level"}
    missing = [name for name in kiln.__all__ if name != "run" and name not in used | sound]
    assert missing == []


def test_showcase_uses_sound():
    """The showcase calls kiln.sound, yet a run with no clicks never imports Numba."""
    import ast

    tree = ast.parse((EXAMPLES / "showcase.py").read_text())
    assert any(isinstance(n, ast.Attribute) and n.attr == "sound" for n in ast.walk(tree))
    code = (
        f"import sys; sys.path.insert(0, {str(EXAMPLES)!r})\n"
        "import showcase\n"
        "from kiln.testing import render_frames\n"
        "render_frames(showcase.Showcase(), frames=120, size=(showcase.W, showcase.H))\n"
        "assert 'numba' not in sys.modules, 'numba was imported'\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]


def test_showcase_sound_panel_plays_on_click():
    from kiln.sound.offline import render

    module = load("showcase.py")
    app = module.Showcase()
    x, y = module.origin(module.SOUND)
    events = [
        (0, MouseEnter()),
        (1, MouseMove(x + 640, y + 60)),
        (3, MousePress(x=x + 640, y=y + 60)),
        (4, MouseRelease()),
    ]
    heard = []

    def on_frame(_pixels):
        heard.append(float(np.abs(render(1 / 60)).max()))

    pixels = render_frames(
        app, frames=20, size=(module.W, module.H), events=events, on_frame=on_frame
    )
    assert not_blank(pixels)
    assert max(heard[:3]) == 0.0 and max(heard[3:]) > 0.01  # silent until the click
    assert app.note == 48 + 12  # halfway across: C4
    assert app.sound_on
    # Released with the mouse: three seconds on, the sound has died away.
    render_frames(app, frames=180, size=(module.W, module.H), on_frame=on_frame)
    assert max(heard[-10:]) < 1e-3


def test_showcase_gpu_keys():
    module = load("showcase.py")
    app = module.Showcase()
    events = [(1, KeyPress(ord("n"))), (2, KeyPress(ord("e"))), (3, KeyPress(ord("s")))]
    pixels = render_frames(app, frames=6, size=(module.W, module.H), events=events)
    assert not_blank(pixels)
    assert (app.filter_index, app.wrap_index) == (1, 1)
    assert app.shot == f"saved {module.SHOT.name}"
    assert re.match(r"line 5\b", app.shader_error)  # Kiln's line number, not the compiler's words


def test_gui_synth_example_keys_play_and_the_panel_drives_the_synth():
    from kiln.sound import note_to_freq

    module = load("20_gui_synth.py")
    app = module.GuiSynthExample()
    events = [(1, KeyPress(ord("a"))), (3, KeyRelease(ord("a")))]
    held = []
    pixels = render_frames(
        app,
        frames=5,
        size=(1024, 640),
        events=events,
        on_frame=lambda _: held.append(app.held.copy()),
    )
    assert not_blank(pixels)
    assert [bool(h) for h in held] == [False, True, True, False, False]  # middle C, while down
    app.gui._params["Filter/cutoff"].value = 777.0
    app.gui._params["wave"].value = "pulse"
    assert app.synth.cutoff == 777.0 and app.synth.osc2_wave == "pulse"
    assert note_to_freq(60) == pytest.approx(261.6256, abs=1e-3)
