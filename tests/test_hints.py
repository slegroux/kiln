"""The errors for a wrong name or a wrong sketch say what to write instead."""

import re

import pytest
from conftest import raises_bad_type

import kiln
from kiln import _hints
from kiln.testing import render_frames, run_frames


class Sketch(kiln.App):
    pass


@pytest.mark.parametrize(
    "name, said",
    [
        ("width", "use kiln.window.width"),
        ("mouseX", "use kiln.mouse.x"),
        ("noFill", "use kiln.fill(None)"),
        ("push", "`with kiln.transform():`"),
        ("bezierVertex", "did you mean kiln.bezier_vertex?"),
        ("elipse", "did you mean kiln.ellipse?"),
        ("synth", "did you mean kiln.Synth?"),
    ],
)
def test_a_missing_name_says_what_to_write(name, said):
    with pytest.raises(AttributeError, match=re.escape(said)):
        getattr(kiln, name)


def test_a_name_like_nothing_in_kiln_gets_no_guess():
    with pytest.raises(AttributeError, match="has no attribute 'xylophone'$"):
        kiln.xylophone  # noqa: B018
    assert not hasattr(kiln, "__wrapped__")


def test_every_name_a_hint_gives_exists_and_every_name_it_replaces_does_not():
    for name, instead in _hints._INSTEAD.items():
        assert name not in dir(kiln), name
        for path in re.findall(r"kiln\.([\w.]+)", instead):
            found = kiln
            for i, part in enumerate(path.split(".")):
                found = getattr(found, path.split(".")[i - 1]) if i else found
                assert part in dir(found), f"{name}: kiln.{path}"


@pytest.mark.parametrize("call", ["kiln.run", "kiln.film", "render_frames", "run_frames"])
def test_a_class_or_a_function_in_place_of_a_sketch_is_refused_before_a_window_opens(
    call, tmp_path
):
    start = {
        "kiln.run": kiln.run,
        "kiln.film": lambda app: kiln.film(app, tmp_path / "a.mp4", 1),
        "render_frames": render_frames,
        "run_frames": run_frames,
    }[call]

    def draw():
        pass

    with raises_bad_type(TypeError, match=re.escape(f"write {call}(Sketch(), ...)"), param="app"):
        start(Sketch)
    with raises_bad_type(TypeError, match="got the function draw", param="app"):
        start(draw)


def test_a_note_name_given_to_a_synth_says_how_to_play_it(monkeypatch):
    monkeypatch.setenv("KILN_AUDIO", "offline")
    synth = kiln.Synth()
    with raises_bad_type(ValueError, match=re.escape("note_on(kiln.note_to_freq('C4'))")):
        synth.note_on("C4")
    with raises_bad_type(
        TypeError, match="play takes a kiln.MidiInput.*got 'C4'; to play one note"
    ):
        synth.play("C4")
