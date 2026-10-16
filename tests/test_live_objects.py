"""The live objects kiln.mouse, kiln.keys, kiln.clock and kiln.window."""

import subprocess
import sys
import typing

import pytest

import kiln
from kiln import Key, MouseButton


def test_the_objects_are_exported_and_their_classes_are_not():
    for name in ("mouse", "keys", "clock", "window"):
        assert name in kiln.__all__
        assert type(getattr(kiln, name)).__name__ not in kiln.__all__


def test_the_objects_are_final():
    import kiln.events
    import kiln.utils

    hints = typing.get_type_hints(kiln.events) | typing.get_type_hints(kiln.utils)
    for name in ("mouse", "keys", "clock", "window"):
        assert typing.get_origin(hints[name]) is typing.Final


def test_defaults_before_run():
    assert kiln.mouse.pos == (0.0, 0.0)
    assert (kiln.mouse.previous_x, kiln.mouse.previous_y) == (0.0, 0.0)
    assert not kiln.mouse.pressed
    assert MouseButton.LEFT not in kiln.mouse.buttons and len(kiln.mouse.buttons) == 0
    assert Key.LEFT not in kiln.keys and not kiln.keys.pressed and set(kiln.keys) == set()
    # the clock reads Kiln's counters: 0 at import, the last run's after one
    assert kiln.clock.frame >= 0 and kiln.clock.time >= 0.0


@pytest.mark.parametrize(
    "name", ["width", "height", "size", "title", "fullscreen", "vsync", "background", "auto_clear"]
)
def test_window_properties_need_a_running_app(name):
    with pytest.raises(RuntimeError, match="needs a running App"):
        getattr(kiln.window, name)


def test_window_setters_need_a_running_app():
    with pytest.raises(RuntimeError, match="needs a running App"):
        kiln.window.title = "x"
    with pytest.raises(RuntimeError, match="needs a running App"):
        kiln.window.auto_clear = False


def test_exit_on_escape_and_target_fps_may_be_set_before_run():
    try:
        kiln.window.exit_on_escape = False
        assert kiln.window.exit_on_escape is False
        kiln.clock.target_fps = 30
        assert kiln.clock.target_fps == 30.0
        kiln.clock.target_fps = -5
        assert kiln.clock.target_fps == 0.0
    finally:
        kiln.window.exit_on_escape = True
        kiln.clock.target_fps = 0


def test_clock_reset_restarts_time():
    kiln.clock.reset()
    assert kiln.clock.time < 0.5


def test_the_sound_objects_load_no_numba():
    code = (
        "import sys, kiln; m = kiln.master; c = kiln.mic; "
        "assert callable(m.level) and callable(c.spectrum); "
        "assert 'numba' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.gpu
def test_the_objects_stay_live_after_a_from_import():
    from kiln import clock, keys, mouse, window
    from kiln.testing import KeyPress, MouseMove, render_frames

    seen = []

    class Spy(kiln.App):
        def update(self):
            seen.append((mouse.x, mouse.y, Key.LEFT in keys, clock.frame, window.size))

    render_frames(
        Spy(),
        frames=3,
        size=(64, 48),
        events=[(1, MouseMove(5, 6)), (2, KeyPress(Key.LEFT))],
    )
    assert seen == [
        (-1.0, -1.0, False, 0, (64, 48)),
        (5, 6, False, 1, (64, 48)),
        (5, 6, True, 2, (64, 48)),
    ]


@pytest.mark.gpu
def test_window_properties_read_and_write_while_running():
    from kiln.testing import render_frames

    seen = {}

    class Spy(kiln.App):
        def setup(self):
            kiln.window.title = "live"
            kiln.window.background = (10, 20, 30)
            kiln.window.auto_clear = False
            kiln.window.vsync = False
            seen["title"] = kiln.window.title
            seen["background"] = tuple(round(c) for c in kiln.window.background)
            seen["auto_clear"] = kiln.window.auto_clear
            seen["vsync"] = kiln.window.vsync
            seen["fullscreen"] = kiln.window.fullscreen

    render_frames(Spy(), frames=1, size=(32, 32))
    assert seen == {
        "title": "live",
        "background": (10, 20, 30, 255),
        "auto_clear": False,
        "vsync": False,
        "fullscreen": False,
    }


@pytest.mark.gpu
def test_window_background_takes_gray_alpha_and_colour_strings():
    from kiln.testing import render_frames

    seen = {}

    class Spy(kiln.App):
        def setup(self):
            values = (128, (128, 100), (10, 20, 30), (10, 20, 30, 40), kiln.Color(1, 2, 3))
            for value in (*values, "red", "#0a141e80"):
                kiln.window.background = value
                seen[repr(value)] = tuple(round(c) for c in kiln.window.background)
            for bad in ((1, 2, 3, 4, 5), ()):
                with pytest.raises(TypeError, match="takes a gray, \\(gray, alpha\\)"):
                    kiln.window.background = bad
            with pytest.raises(ValueError, match="unknown colour"):
                kiln.window.background = "reddish"
            seen["title"] = kiln.window.title  # the title it opened with, cached

    render_frames(Spy(), frames=1, size=(32, 32))
    assert seen == {
        "128": (128, 128, 128, 255),
        "(128, 100)": (128, 128, 128, 100),
        "(10, 20, 30)": (10, 20, 30, 255),
        "(10, 20, 30, 40)": (10, 20, 30, 40),
        repr(kiln.Color(1, 2, 3)): (1, 2, 3, 255),
        "'red'": (255, 0, 0, 255),
        "'#0a141e80'": (10, 20, 30, 128),
        "title": "kiln-test",
    }


@pytest.mark.gpu
def test_a_run_leaves_the_clock_counters_at_zero():
    from kiln.testing import render_frames

    render_frames(kiln.App(), frames=3, size=(16, 16))
    assert (kiln.clock.frame, kiln.clock.fps, kiln.clock.dt) == (0, 0.0, 0.0)


def test_nan_is_refused_by_target_fps():
    with pytest.raises(ValueError, match="NaN"):
        kiln.clock.target_fps = float("nan")
    assert kiln.clock.target_fps == 0.0


def test_the_set_views_compose_into_frozensets_and_are_not_hashable():
    assert kiln.keys & {1} == frozenset() and isinstance(kiln.keys | {1}, frozenset)
    assert kiln.mouse.buttons | {MouseButton.LEFT} == frozenset({MouseButton.LEFT})
    assert kiln.keys <= {1} and kiln.keys.isdisjoint({1})
    with pytest.raises(TypeError):
        hash(kiln.keys)


@pytest.mark.gpu
def test_iterating_the_views_gives_members():
    from kiln.testing import KeyPress, MousePress, render_frames

    seen = []

    class Spy(kiln.App):
        def update(self):
            if kiln.clock.frame == 1:
                seen.append((list(kiln.keys), list(kiln.mouse.buttons)))

    render_frames(
        Spy(),
        frames=2,
        size=(16, 16),
        events=[(1, KeyPress(Key.LEFT)), (1, MousePress(MouseButton.RIGHT, 2, 2))],
    )
    [(keys, buttons)] = seen
    assert keys == [Key.LEFT] and type(keys[0]) is Key
    assert buttons == [MouseButton.RIGHT] and type(buttons[0]) is MouseButton


def test_app_mouse_x_was_removed_with_a_pointer_to_kiln_mouse():
    class Sketch(kiln.App):
        pass

    sketch = Sketch()
    assert not hasattr(sketch, "mouse_x")
    with pytest.raises(AttributeError, match="App.mouse_x was removed in 0.2.0: read kiln.mouse.x"):
        sketch.mouse_x  # noqa: B018
    with pytest.raises(AttributeError, match="'Sketch' object has no attribute 'other'"):
        sketch.other  # noqa: B018
    sketch.mouse_y = 3  # a sketch's own attribute of that name still works
    assert sketch.mouse_y == 3


def test_master_and_mic_have_a_repr():
    assert repr(kiln.master) == "<kiln.master>" and repr(kiln.mic) == "<kiln.mic>"


def test_nan_is_refused_by_the_master_volume():
    with pytest.raises(ValueError, match="NaN"):
        kiln.master.volume = float("nan")


def test_the_remembered_windowed_rect_is_forgotten_when_a_run_ends(monkeypatch):
    import glfw

    from kiln import _state, utils

    calls = []
    monkeypatch.setattr(glfw, "get_window_monitor", lambda handle: None)
    monkeypatch.setattr(glfw, "get_window_pos", lambda handle: (5, 6))
    monkeypatch.setattr(glfw, "get_window_size", lambda handle: (700, 500))
    monkeypatch.setattr(glfw, "get_primary_monitor", lambda: "monitor")
    monkeypatch.setattr(
        glfw,
        "get_video_mode",
        lambda monitor: type("M", (), {"size": (1920, 1080), "refresh_rate": 60})(),
    )
    monkeypatch.setattr(glfw, "set_window_monitor", lambda *args: calls.append(args))
    monkeypatch.setattr(utils, "_window", lambda what="": type("W", (), {"_handle": "h"})())
    monkeypatch.setattr(utils, "_windowed_rect", None)

    kiln.window.fullscreen = True  # a first run leaves fullscreen remembered
    assert utils._windowed_rect == (5, 6, 700, 500)
    _state.reset()  # the run ended
    assert utils._windowed_rect is None
