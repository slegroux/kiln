"""kiln.Gui presets: save and load JSON, keyed by Parameter.path.

The polish features (double-click reset, Shift fine-drag, ``on_change``) are covered
where each lives: ``test_gui_input.py`` for the slider's Shift-drag and reset, and
``test_gui_widgets.py`` for the toggle and the int slider. Here: presets go through the same
setter, so they clamp, coerce and call listeners.
"""

import json
import warnings

import pytest

import kiln
from kiln.testing import render_frames

pytestmark = pytest.mark.gpu

SIZE = (400, 300)


class Preset(kiln.App):
    def setup(self):
        self.gui = kiln.Gui("Preset")
        self.radius = self.gui.slider("radius", 80.0, 10.0, 200.0)
        self.count = self.gui.slider("count", 5, 0, 10)
        self.on = self.gui.toggle("on", True)
        self.gui.button("go", lambda: None)
        self.fps = self.gui.label("fps", "60")
        self.gui.graph("load", lambda: 0.5, 0, 1)
        self.gui.meter("level", lambda: 0.5)
        with self.gui.folder("Flow"):
            self.speed = self.gui.slider("speed", 0.5, 0.0, 1.0)
            with self.gui.folder("Deep"):
                self.depth = self.gui.slider("depth", 2, 0, 4)

    def draw(self):
        kiln.background(20)


def make():
    """The app, set up (frame 0 has run), for a test to drive from Python."""
    app = Preset()
    render_frames(app, frames=1, size=SIZE)
    return app


def change_everything(app):
    app.radius.value = 150.0
    app.count.value = 9
    app.on.value = False
    app.speed.value = 0.9
    app.depth.value = 4


def test_save_then_change_every_value_then_load_restores_all(tmp_path):
    app = make()
    change_everything(app)
    app.radius.value, app.count.value, app.on.value = 33.0, 3, False
    path = tmp_path / "preset.json"
    app.gui.save(path)

    change_everything(app)
    app.gui.load(path)

    assert app.radius.value == 33.0 and type(app.radius.value) is float
    assert app.count.value == 3 and type(app.count.value) is int
    assert app.on.value is False
    assert app.speed.value == 0.9 and app.depth.value == 4
    assert app.fps.value == "60"


def test_the_file_is_json_keyed_by_path_and_holds_no_read_only_rows(tmp_path):
    app = make()
    path = tmp_path / "preset.json"
    app.gui.save(path)
    data = json.loads(path.read_text())
    assert data == {
        "radius": 80.0,
        "count": 5,
        "on": True,
        "Flow/speed": 0.5,
        "Flow/Deep/depth": 2,
    }


def test_unknown_keys_warn_and_are_skipped_and_missing_keys_keep_their_values(tmp_path):
    app = make()
    path = tmp_path / "preset.json"
    path.write_text(json.dumps({"radius": 120.0, "nope": 1, "Flow/gone": 2, "fps": "x"}))
    app.count.value = 7
    with pytest.warns(UserWarning) as caught:
        app.gui.load(path)
    messages = [str(w.message) for w in caught]
    assert len(messages) == 3
    assert any("'nope'" in m for m in messages) and any("'Flow/gone'" in m for m in messages)
    assert any("'fps'" in m for m in messages)  # a label is read-only: not a preset key
    assert app.radius.value == 120.0
    assert app.count.value == 7  # not in the file: kept
    assert app.fps.value == "60"


def test_load_clamps_coerces_and_calls_on_change(tmp_path):
    app = make()
    heard = []
    app.radius.on_change(lambda v: heard.append(("radius", v)))
    app.count.on_change(lambda v: heard.append(("count", v)))
    app.on.on_change(lambda v: heard.append(("on", v)))
    path = tmp_path / "preset.json"
    path.write_text(json.dumps({"radius": 9999, "count": 7.6, "on": 0}))
    app.gui.load(path)
    assert app.radius.value == 200.0 and type(app.radius.value) is float  # clamped, to float
    assert app.count.value == 8 and type(app.count.value) is int  # rounded
    assert app.on.value is False
    assert heard == [("radius", 200.0), ("count", 8), ("on", False)]
    heard.clear()
    app.gui.load(path)  # nothing changes: nobody is told
    assert heard == []


def test_a_value_a_control_cannot_take_warns_and_the_rest_still_load(tmp_path):
    app = make()
    path = tmp_path / "preset.json"
    path.write_text(json.dumps({"radius": "wide", "count": 2, "Flow/speed": None}))
    with pytest.warns(UserWarning) as caught:
        app.gui.load(path)
    assert len(caught) == 2
    assert app.radius.value == 80.0 and app.speed.value == 0.5
    assert app.count.value == 2


def test_a_clean_load_warns_nothing(tmp_path):
    app = make()
    path = tmp_path / "preset.json"
    app.gui.save(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        app.gui.load(path)


def test_a_file_that_is_not_an_object_raises(tmp_path):
    app = make()
    path = tmp_path / "preset.json"
    path.write_text("[1, 2]")
    with pytest.raises(ValueError, match="JSON object"):
        app.gui.load(path)
    with pytest.raises(FileNotFoundError):
        app.gui.load(tmp_path / "missing.json")


def test_presets_move_between_panels_by_path(tmp_path):
    """Two panels with the same controls: a preset made on one sets the other."""

    class Two(kiln.App):
        def setup(self):
            self.a, self.b = kiln.Gui("A"), kiln.Gui("B", x=200)
            self.pa = self.a.slider("size", 1.0, 0.0, 2.0)
            self.pb = self.b.slider("size", 1.0, 0.0, 2.0)

    app = Two()
    render_frames(app, frames=1, size=SIZE)
    app.pa.value = 1.7
    path = tmp_path / "preset.json"
    app.a.save(path)
    app.b.load(path)
    assert app.pb.value == 1.7


def test_every_kind_in_the_table_round_trips_through_a_preset(tmp_path):
    """A kind from the table (here a pair) is saved and loaded through its to_json and from_json."""
    from kiln.gui import parameter

    class Kinds(kiln.App):
        def setup(self):
            self.gui = kiln.Gui("Kinds")

    app = Kinds()
    render_frames(app, frames=1, size=SIZE)
    pair = parameter.Kind(
        "pair",
        parameter.TUPLE,
        lambda v, lo, hi: tuple(float(x) for x in v),
        None,
        list,
        tuple,
        None,
    )
    p = parameter.Parameter("xy", (0.0, 0.0), kind=pair)
    app.gui._add(type("Row", (kiln.gui.widgets.Widget,), {"param": p})())
    p.value = (0.25, -0.5)
    path = tmp_path / "preset.json"
    app.gui.save(path)
    assert json.loads(path.read_text()) == {"xy": [0.25, -0.5]}
    p.value = (1.0, 1.0)
    app.gui.load(path)
    assert p.value == (0.25, -0.5)


def test_a_toggle_loaded_in_setup_shows_that_state_on_its_first_frame(tmp_path):
    """A preset loaded in ``setup`` must not leave the toggle easing from its old state."""
    path = tmp_path / "preset.json"
    path.write_text(json.dumps({"on": False}))

    class Remembered(Preset):
        def setup(self):
            super().setup()
            self.gui.load(path)

    app = Remembered()
    render_frames(app, frames=1, size=SIZE)
    assert app.on.value is False
    assert app.gui._rows[2].knob == 0.0


def test_a_text_field_loads_only_strings(tmp_path):
    class Texts(kiln.App):
        def setup(self):
            self.gui = kiln.Gui("Texts")
            self.name = self.gui.text("name", "kiln")
            self.other = self.gui.text("other", "x")

    app = Texts()
    render_frames(app, frames=1, size=SIZE)
    path = tmp_path / "preset.json"
    path.write_text(json.dumps({"name": [1], "other": "hello"}))
    with pytest.warns(UserWarning, match="must be a string"):
        app.gui.load(path)
    assert app.name.value == "kiln" and app.other.value == "hello"


def test_save_writes_atomically_and_leaves_no_temp_file(tmp_path, monkeypatch):
    import os

    app = make()
    path = tmp_path / "preset.json"
    app.gui.save(path)
    before = path.read_text()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["preset.json"]

    app.radius.value = 150.0

    def crash(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", crash)
    with pytest.raises(OSError, match="disk full"):
        app.gui.save(path)
    assert path.read_text() == before  # the old preset is intact, never half-written


def test_save_leaves_a_file_named_like_the_temp_alone_and_cleans_up_on_failure(
    tmp_path, monkeypatch
):
    import os

    app = make()
    path = tmp_path / "preset.json"
    bystander = tmp_path / "preset.json.tmp"
    bystander.write_text("keep")
    app.gui.save(path)
    assert bystander.read_text() == "keep"

    monkeypatch.setattr(os, "replace", lambda src, dst: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(OSError):
        app.gui.save(path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["preset.json", "preset.json.tmp"]
