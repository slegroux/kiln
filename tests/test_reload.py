"""``kiln.run(reload=True)``: a running sketch takes up edits to its files."""

import importlib
import os
import subprocess
import sys

import pytest

import kiln
from kiln import _reload
from kiln._window import GlfwWindow

SKETCH = """
import enum
import kiln
from shapes import Dot, SIZE

GREY = 100

class Mood(enum.Enum):
    CALM = 1

class Sketch(kiln.App):
    def __init__(self):
        self.frames, self.said, self.mood = 0, [], Mood.CALM
        self.dots = [Dot(5)]
        self.press = self.pressed  # as a panel keeps a callback

    def setup(self):
        self.setups = getattr(self, "setups", 0) + 1

    def pressed(self):
        return "old"

    def update(self):
        self.frames += 1
        self.said.append((GREY, SIZE, self.dots[0].name(), self.press(), self.mood is Mood.CALM))

    def draw(self):
        kiln.background(GREY)
"""
SHAPES = """
SIZE = 1

class Dot:
    def __init__(self, x):
        self.x = x

    def name(self):
        return f"dot {self.x}"
"""


class Files:
    """A sketch on disk, and what the tests do to it."""

    def __init__(self, folder):
        self.folder, self.saves = folder, 0
        self.save("sketch.py", SKETCH)
        self.save("shapes.py", SHAPES)

    def save(self, name, text):
        path = self.folder / name
        path.write_text(text)
        self.saves += 1  # each save has a time of its own, however fast they come
        stamp = path.stat().st_mtime_ns + self.saves * 1_000_000
        os.utime(path, ns=(stamp, stamp))

    def change(self, name, old, new):
        text = (self.folder / name).read_text()
        assert old in text
        self.save(name, text.replace(old, new))


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(_reload, "LOOK_EVERY", 0.0)
    monkeypatch.setattr(_reload, "shader_files", set())
    yield Files(tmp_path)
    for name in ("sketch", "shapes", "extra"):
        sys.modules.pop(name, None)


@pytest.fixture
def app(files):
    importlib.invalidate_caches()
    return importlib.import_module("sketch").Sketch()


def frame(edits, app):
    """One frame, as the window's loop runs it."""
    edits.look()
    try:
        app.update()
    except Exception as error:
        if not edits.refuse(error):
            raise
        return
    edits.accept()


def frames(edits, app, n=3):  # the first look sees the save, the second that it has settled
    for _ in range(n):
        frame(edits, app)


def test_an_edit_goes_in_and_the_sketch_keeps_its_state(files, app, capsys):
    edits = _reload.Edits(app)
    frames(edits, app)
    assert app.said[-1] == (100, 1, "dot 5", "old", True)
    files.change("sketch.py", "GREY = 100", "GREY = 200")
    files.change("sketch.py", 'return "old"', 'return "new"')
    frames(edits, app)
    assert app.frames == 6
    assert app.said[-1] == (200, 1, "dot 5", "new", True)
    err = capsys.readouterr().err
    assert err.count("edit in at") == 1 and "sketch.py" in err


def test_an_edit_to_a_module_reaches_what_was_made_from_it(files, app):
    edits = _reload.Edits(app)
    files.change("shapes.py", "SIZE = 1", "SIZE = 2")
    files.change("shapes.py", "dot {", "spot {")
    frames(edits, app)
    assert app.said[-1][1:3] == (2, "spot 5")  # the name the sketch imported, and its old dot


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("GREY = 100", "GREY = = 100", "SyntaxError"),
        ("GREY = 100", "GREY = 1 / 0", "ZeroDivisionError"),
        ("self.frames += 1", "self.frames = -1; self.gone += 1", "AttributeError"),
        ("class Sketch(", "class Renamed(", "the sketch's class, Sketch, is gone"),
    ],
)
def test_a_bad_edit_is_undone_and_the_next_one_may_be_good(files, app, capsys, old, new, error):
    edits = _reload.Edits(app)
    frames(edits, app)
    kind = type(app)
    files.change("shapes.py", "dot {", "spot {")  # goes with it, so it is undone with it
    files.change("sketch.py", old, new)
    frames(edits, app)
    assert type(app) is kind and app.frames in (5, 6)
    assert app.said[-1] == (100, 1, "dot 5", "old", True)
    err = capsys.readouterr().err
    assert error in err and "edit refused" in err and "edit in" not in err
    files.change("sketch.py", new, old)
    frames(edits, app)
    assert app.said[-1] == (100, 1, "spot 5", "old", True)


def test_an_edit_that_needs_a_second_file_goes_in_once_that_is_right(files, app, capsys):
    edits = _reload.Edits(app)
    files.save("extra.py", "TINT = = 7\n")
    files.change("sketch.py", "GREY = 100", "from extra import TINT as GREY")
    frames(edits, app)
    assert app.said[-1][0] == 100 and "edit refused" in capsys.readouterr().err
    files.save("extra.py", "TINT = 7\n")
    frames(edits, app)
    assert app.said[-1][0] == 7


def test_a_name_taken_out_is_gone(files, app, capsys):
    edits = _reload.Edits(app)
    files.change("sketch.py", "GREY = 100\n", "")
    frames(edits, app)
    assert "NameError" in capsys.readouterr().err
    assert app.said[-1][0] == 100


def test_reloaded_runs_and_a_changed_setup_is_told(files, app, capsys):
    edits = _reload.Edits(app)
    app.setup()
    files.change(
        "sketch.py",
        "    def pressed",
        "    def reloaded(self):\n        self.setups = 10\n\n    def pressed",
    )
    frames(edits, app)
    assert app.setups == 10
    assert "setup changed" not in capsys.readouterr().err  # it only moved down the file
    files.change("sketch.py", '"setups", 0', '"setups", 1')
    frames(edits, app)
    assert "setup changed too, and runs at the next start" in capsys.readouterr().err


def test_a_module_that_nothing_edited_does_not_run_again(files, app):
    edits = _reload.Edits(app)
    shapes = sys.modules["shapes"]
    shapes.kept = object()
    files.change("sketch.py", "GREY = 100", "GREY = 50")
    frames(edits, app)
    assert app.said[-1][0] == 50 and hasattr(shapes, "kept")


def test_a_method_that_calls_super_still_can_when_something_kept_it(files, app):
    edits = _reload.Edits(app)
    files.change("sketch.py", 'return "old"', 'return super().__class__.__name__ and "old"')
    frames(edits, app)
    app.press = app.pressed
    files.change("sketch.py", 'and "old"', 'and "new"')
    frames(edits, app)
    assert app.said[-1][3] == "new"


SCRIPT = """
import kiln
from kiln import _reload

_reload.LOOK_EVERY = 0.0
print("top")

class Sketch(kiln.App):
    def update(self):
        if kiln.clock.frame == 3:
            text = open(__file__).read()
            open(__file__, "w").write(text.replace("GREY = " + "10", "GREY = " + "250"))

    def draw(self):
        kiln.background(GREY)
        if kiln.clock.frame == 20:
            print("grey", GREY, __name__)

GREY = 10
{run}
print("after")
"""


@pytest.mark.gpu
@pytest.mark.parametrize("guard", [True, False])
def test_a_script_run_on_its_own_takes_up_an_edit(tmp_path, guard):
    run = "kiln.run(Sketch(), 64, 64, frames=30, reload=True)"
    if guard:
        run = f'if __name__ == "__main__":\n    {run}'
    script = tmp_path / "script.py"
    script.write_text(SCRIPT.replace("{run}", run))
    env = {**os.environ, "KILN_BACKGROUND": "1"}
    done = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=60, env=env
    )
    assert done.returncode == 0, done.stderr
    lines = done.stdout.split("\n")
    assert "grey 250 __main__" in lines
    # Its top level ran twice, and what follows kiln.run once if the run is not guarded.
    assert lines.count("top") == 2 and lines.count("after") == (2 if guard else 1)


def play(app, n, edit):
    """Runs ``app`` with ``reload``; ``edit(frame)`` is called before each shown frame counts."""
    shown = []

    def on_frame(pixels):
        shown.append(int(pixels[32, 32, 0]))
        edit(len(shown))

    window = GlfwWindow(64, 64, visible=False, vsync=False, pixel_ratio=1.0)
    try:
        window.loop(app, frames=n, on_frame=on_frame, reload=True)
    finally:
        window.close()
    return shown


@pytest.mark.gpu
def test_a_draw_that_fails_is_never_shown_and_is_undone(files, app, capsys):
    def edit(shown):
        if shown == 2:
            files.change("sketch.py", "kiln.background(GREY)", "kiln.background(1); kiln.nope()")
        if shown == 8:
            files.change("sketch.py", "kiln.background(1); kiln.nope()", "kiln.background(9)")

    shown = play(app, 20, edit)
    assert len(shown) == 19 and set(shown) == {100, 9}
    assert app.setups == 1
    err = capsys.readouterr().err
    assert err.count("edit refused") == 1 and err.count("edit in at") == 1


@pytest.mark.gpu
def test_an_error_later_on_waits_for_the_edit_that_mends_it(files, app, capsys):
    def edit(shown):
        if shown == 1:
            files.change("sketch.py", "kiln.background(GREY)", "kiln.background(9); self.late()")
            files.change(
                "sketch.py",
                "    def pressed",
                "    def late(self):\n        1 / (self.frames - 8)\n\n    def pressed",
            )
        if shown == 9:
            files.change("sketch.py", "1 / (self.frames - 8)", "return")

    shown = play(app, 20, edit)
    assert len(shown) == 19 and shown[-1] == 9
    assert capsys.readouterr().err.count("ZeroDivisionError") == 1


@pytest.mark.gpu
def test_a_shader_file_is_followed(files, app, tmp_path):
    glsl = "vec4 shade(Material m) { return vec4(vec3(%s), 1.0); }"
    files.save("look.glsl", glsl % "0.0")

    class Shaded(kiln.App):
        def setup(self):
            self.shader = kiln.Shader()
            self.shader.load_material(tmp_path / "look.glsl")

        def reloaded(self):
            self.shader.load_material(tmp_path / "look.glsl")

        def draw(self):
            with self.shader:
                kiln.rect(0, 0, 64, 64)

    def edit(shown):
        if shown == 2:
            files.save("look.glsl", glsl % "1.0")

    shown = play(Shaded(), 10, edit)
    assert shown[0] == 0 and shown[-1] == 255


@pytest.mark.gpu
def test_an_agents_step_is_edited_too(files, tmp_path):
    files.save(
        "extra.py",
        "import kiln\nfrom kiln import agents\n\n"
        "RATE = 1.0\n\n"
        "class Mote(agents.Agent):\n"
        "    def step(self, dt):\n"
        "        self.pos[0] += RATE\n\n"
        "class Motes(kiln.App):\n"
        "    def setup(self):\n"
        "        self.pop, self.moves = Mote.population(4), []\n\n"
        "    def update(self):\n"
        "        x = self.pop.pos[0, 0]\n"
        "        Mote.run(self.pop, 0.1)\n"
        "        self.moves.append(float(self.pop.pos[0, 0] - x))\n",
    )
    importlib.invalidate_caches()
    app = importlib.import_module("extra").Motes()

    def edit(shown):
        if shown == 2:
            files.change("extra.py", "RATE = 1.0", "RATE = 3.0")
        if shown == 6:
            files.change("extra.py", "+= RATE", "-= RATE")

    play(app, 12, edit)
    assert app.moves[0] == 1.0 and 3.0 in app.moves and app.moves[-1] == -3.0
