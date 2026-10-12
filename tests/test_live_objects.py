"""The live objects kiln.mouse, kiln.keys, kiln.clock and kiln.window (naming slice 2b-2)."""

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
