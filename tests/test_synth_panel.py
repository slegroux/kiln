"""kiln.SynthPanel: a Synth's controls on Gui panels, built from a layout (no window, no GL).

The panels register with a stand-in for the window's Gui layer, so they are built and
bound as in a sketch but never drawn.
"""

import warnings
from types import SimpleNamespace

import pytest

import kiln
import kiln.testing
from kiln import _state, midi
from kiln._midi_fake import FakeBackend
from kiln.gui import synth_layouts
from kiln.gui.parameter import Parameter
from kiln.gui.synth_panel import SynthPanel
from kiln.gui.widgets import Button
from kiln.midi import MidiInput
from kiln.sound import PRESETS, effects, instrument
from kiln.sound.presets import settings

# Every Synth control the classic-synths playground had on its panels.
PLAYGROUND = {
    *(f"osc{i}_{part}" for i in (1, 2, 3) for part in ("wave", "octave", "level")),
    *("detune", "osc3_detune", "osc3_track", "sub_level", "noise_level", "pulse_width"),
    *("drift", "sync", "osc2_to_osc1", "osc2_to_pwm", "osc2_to_cutoff"),
    *("filter_env_to_osc1", "filter_env_to_pwm", "osc3_to_pitch", "osc3_to_cutoff"),
    *("lfo_shape", "lfo_rate", "lfo_to_pitch", "lfo_to_cutoff", "lfo_to_pwm"),
    *("glide", "volume", "filter_type", "highpass", "cutoff", "resonance", "drive"),
    *("keytrack", "filter_env_amount", "pitch_env_amount", "filter_attack", "filter_decay"),
    *("filter_sustain", "filter_release", "amp_source", "attack", "decay", "sustain", "release"),
}


class _Layer:
    """The window's Gui layer, minus drawing: it only keeps the panels."""

    fonts = None  # no fonts: a choice is a dropdown

    def __init__(self):
        self.panels = []

    def add(self, gui):
        self.panels.append(gui)

    def remove(self, gui):
        self.panels = [p for p in self.panels if p is not gui]

    def release_panel(self, gui):
        pass


@pytest.fixture
def layer(monkeypatch):
    fake = _Layer()
    monkeypatch.setattr(_state, "window", SimpleNamespace(gui_layer=fake))
    return fake


def press(panel, label):
    """Clicks the presets button ``label`` (calls its on_click)."""
    (button,) = [r for r in panel.panels[0]._rows if isinstance(r, Button) and r.name == label]
    button.on_click()


def test_the_all_layout_has_every_synth_control_and_nothing_else():
    names = [c["name"] for c in synth_layouts.controls("all")]
    assert len(names) == len(set(names))
    assert set(names) <= set(kiln.Synth._controls())
    assert PLAYGROUND <= set(names)
    assert set(names) == set(kiln.Synth._controls())


def test_knob_ranges_stay_inside_the_synth_ranges():
    for control in synth_layouts.controls("all"):
        if control["kind"] == "knob":
            own = kiln.Synth._controls()[control["name"]]
            low, high = control["range"]
            assert own.low <= low < high <= own.high, control["name"]


def test_every_knob_writes_its_synth_control(layer):
    synth = kiln.Synth()
    panel = SynthPanel(synth)
    assert len(layer.panels) == 3 and kiln.SynthPanel is SynthPanel
    for control in synth_layouts.controls("all"):
        name, param = control["name"], panel[control["name"]]
        if control["kind"] == "knob":
            low, high = control["range"]
            value = high if param.value != high else low
            if name == "highpass":
                value = 640.0
            param.value = value
            assert getattr(synth, name) == pytest.approx(value), name
        elif control["kind"] == "toggle":
            param.value = not param.value
            assert getattr(synth, name) is param.value, name
        else:
            for option in param.options:
                param.value = option
                assert getattr(synth, name) == option, name


def test_wave_choices_offer_and_bind_the_mixes(layer):
    synth = kiln.Synth()
    panel = SynthPanel(synth)
    assert "saw+pulse" in panel["osc1_wave"].options
    panel["osc1_wave"].value = "saw+pulse"
    assert synth.osc1_wave == "saw+pulse"


def test_the_panel_starts_from_the_synths_settings(layer):
    synth = kiln.Synth(preset="chorus_pad")
    panel = SynthPanel(synth)
    assert panel["osc1_wave"].value == "saw+pulse"
    assert panel["cutoff"].value == pytest.approx(synth.cutoff)
    assert panel["highpass"].value == pytest.approx(synth.highpass or 0.0)


@pytest.mark.parametrize("name", list(PRESETS))
def test_a_preset_sets_the_knobs_and_the_synth_follows(layer, name):
    synth = kiln.Synth()
    panel = SynthPanel(synth)
    panel["volume"].value = 0.123  # every preset sets it, or puts it back to its default
    press(panel, name)
    found = settings(name)
    for setting, value in found.items():
        if setting in ("polyphony", "chorus"):
            continue
        assert panel[setting].value == pytest.approx(value), setting
        assert getattr(synth, setting) == pytest.approx(value), setting
    assert panel["volume"].value == pytest.approx(found.get("volume", 0.5))
    assert synth.polyphony == found["polyphony"]
    choruses = [e for e in synth.fx if isinstance(e, effects.Chorus)]
    assert len(choruses) == ("chorus" in found)


def test_a_preset_replaces_its_own_chorus_and_keeps_other_effects(layer):
    synth = kiln.Synth()
    reverb = kiln.Reverb()
    synth.fx = [reverb]
    panel = SynthPanel(synth)
    press(panel, "chorus_pad")
    press(panel, "pwm_strings")
    assert len(synth.fx) == 2 and synth.fx[1] is reverb
    press(panel, "mono_bass")
    assert synth.fx == [reverb]


def test_setting_the_model_rebuilds_without_leaking_panels(layer):
    synth = kiln.Synth()
    panel = SynthPanel(synth, x=40, y=30)
    old = panel["cutoff"]
    old.value = 900.0
    for _ in range(3):
        panel.model = "all"
    assert len(layer.panels) == 3 and panel.panels == tuple(layer.panels)
    assert panel.panels[0].x == 40 and panel.panels[1].x > panel.panels[0].x
    assert panel["cutoff"] is not old and panel["cutoff"].value == pytest.approx(900.0)
    old.value = 300.0  # the old knob is let go
    assert synth.cutoff == pytest.approx(900.0)
    panel["cutoff"].value = 500.0
    assert synth.cutoff == pytest.approx(500.0)


def test_remove_takes_the_panels_off_and_unbinds(layer):
    synth = kiln.Synth()
    panel = SynthPanel(synth)
    cutoff = panel["cutoff"]
    panel.remove()
    panel.remove()
    assert layer.panels == [] and panel.panels == ()
    cutoff.value = 300.0
    assert synth.cutoff != pytest.approx(300.0)
    with pytest.raises(KeyError):
        panel["cutoff"]


def test_unknown_model_raises(layer):
    synth = kiln.Synth()
    with pytest.raises(ValueError, match="'all'"):
        SynthPanel(synth, model="juno-60")
    assert layer.panels == []
    panel = SynthPanel(synth)
    with pytest.raises(ValueError):
        panel.model = "minimoog"
    assert panel.model == "all" and len(layer.panels) == 3


# --- models

MODELS = ("moog", "juno", "prophet", "obx")


def visible(panel):
    """The names of the controls on the panel's rows (not the presets, keys or scopes)."""
    return set(panel._params)


@pytest.mark.parametrize("model", MODELS)
def test_each_model_shows_exactly_its_layout(layer, model):
    panel = SynthPanel(kiln.Synth(), model=model)
    names = [c["name"] for c in synth_layouts.controls(model)]
    assert len(names) == len(set(names))
    assert visible(panel) == set(names)
    assert len(layer.panels) == len(synth_layouts.LAYOUTS[model]["columns"])


@pytest.mark.parametrize("model", MODELS)
def test_every_mapped_control_is_a_real_synth_control(model):
    own = kiln.Synth._controls()
    layout = synth_layouts.LAYOUTS[model]
    for control in synth_layouts.controls(model):
        if control["kind"] == "chorus":  # the chorus effect, not a Synth control
            assert set(control["options"]) == {"off", *synth_layouts.CHORUS}
            continue
        assert control["name"] in own, (model, control["name"])
        for other in control.get("also", ()):
            assert other in own, (model, other)
        if control["kind"] == "knob":
            low, high = control["range"]
            assert own[control["name"]].low <= low < high <= own[control["name"]].high
        for value in control.get("values", ()):
            kiln.Synth().control_change(control["name"], value)  # raises if not a value
    shown = {c["name"] for c in synth_layouts.controls(model)}
    assert not shown & set(layout["pins"]), "a model pins only what it doesn't show"
    synth = kiln.Synth()
    for name, value in layout["pins"].items():
        setattr(synth, name, value)


def test_switching_models_keeps_cutoff_and_the_midi_map(layer, fake):
    synth = kiln.Synth()
    panel = SynthPanel(synth)
    sfc = MidiInput("SFC-60")
    panel.map(sfc)
    panel["cutoff"].value = 777.0
    for model in (*MODELS, "all"):
        panel.model = model
        assert panel["cutoff"].value == pytest.approx(777.0), model
        assert synth.cutoff == pytest.approx(777.0), model
        assert panel._midi_maps[sfc] == synth_layouts.SFC_60, model
    panel.model = "juno"
    cc(fake, 21, 127)  # the SFC-60's cutoff slider still turns the knob
    assert panel["cutoff"].value == pytest.approx(12000.0) == synth.cutoff
    panel.model = "all"
    assert visible(panel) == {c["name"] for c in synth_layouts.controls("all")}


def test_choosing_a_model_applies_its_pins(layer):
    synth = kiln.Synth(preset="brass_stack")
    panel = SynthPanel(synth, model="juno")
    assert synth.osc2_level == 0.0 and synth.filter_type == "ir3109"
    assert synth.unison == 1 and synth.polyphony == 6
    panel.model = "moog"
    assert synth.filter_type == "ladder" and synth.polyphony == 1 and synth.highpass is None
    panel._load_preset("chorus_pad")  # a preset can't undo the model
    assert synth.filter_type == "ladder" and synth.polyphony == 1
    for model in MODELS:
        panel.model = model
        for name, value in synth_layouts.LAYOUTS[model]["pins"].items():
            assert getattr(synth, name) == value, (model, name)


def test_footage_and_hpf_positions_round_trip(layer):
    synth = kiln.Synth()
    panel = SynthPanel(synth, model="moog")
    for label, octave in synth_layouts.FEET:
        panel["osc1_octave"].value = label
        assert synth.osc1_octave == octave
        assert synth_layouts.to_label(panel._layout_controls["osc1_octave"], octave) == label
    assert panel["osc1_octave"].options == ("32'", "16'", "8'", "4'", "2'")
    panel["filter_decay"].value = 2.5  # a Minimoog contour's decay is its release too
    assert synth.filter_release == pytest.approx(2.5)
    panel.model = "juno"
    hpf = panel._layout_controls["highpass"]
    assert panel["highpass"].options == ("0", "1", "2", "3")
    for label, hz in zip(hpf["options"], hpf["values"], strict=True):
        panel["highpass"].value = label
        assert (synth.highpass or 0.0) == pytest.approx(hz)
        assert synth_layouts.to_label(hpf, synth.highpass) == label
    synth.highpass = 300.0  # between positions: the nearest
    assert synth_layouts.to_label(hpf, synth.highpass) == "2"


def test_juno_adsr_knobs_have_the_faceplates_time_taper(layer):
    # The juno layout's A, D and R knobs grow exponentially, as the sfc60 faders do:
    # A 1 ms / 54.8 ms / 3 s, D and R 2 ms / 155 ms / 12 s at 0, 0.5 and 1.
    synth = kiln.Synth()
    panel = SynthPanel(synth, model="juno")
    for name, times in (
        ("filter_attack", (0.001, 0.0548, 3.0)),
        ("filter_decay", (0.002, 0.155, 12.0)),
        ("filter_release", (0.002, 0.155, 12.0)),
    ):
        for position, seconds in zip((0.0, 0.5, 1.0), times, strict=True):
            panel[name].value = position
            assert getattr(synth, name) == pytest.approx(seconds, rel=0.01), (name, position)
            assert panel._start(panel._layout_controls[name]) == pytest.approx(position)
    synth.filter_attack = 0.0548  # the knob reads the Synth's time back on its taper
    assert panel._start(panel._layout_controls["filter_attack"]) == pytest.approx(0.5, abs=1e-3)


def test_juno_chorus_modes_set_the_chorus_effect(layer):
    synth = kiln.Synth()
    panel = SynthPanel(synth, model="juno")
    assert panel["chorus"].value == "off" and synth.fx == []
    panel["chorus"].value = "II"
    (chorus,) = synth.fx
    assert chorus.rate == pytest.approx(synth_layouts.CHORUS["II"]["rate"])
    panel._load_preset("pwm_strings")  # chorus I
    assert panel["chorus"].value == "I" and len(synth.fx) == 1
    panel["chorus"].value = "off"
    assert synth.fx == []


# --- labels


def test_every_layout_label_is_ascii_for_the_gui_font():
    # The Gui font has ASCII glyphs only: an arrow or a cent sign draws as "?".
    for model, layout in synth_layouts.LAYOUTS.items():
        texts = [title for title, _width in layout["columns"]]
        texts += [section["folder"] for section in layout["sections"]]
        texts += [c["label"] for c in synth_layouts.controls(model)]
        texts += [o for c in synth_layouts.controls(model) for o in c.get("options", ())]
        for text in texts:
            assert text.isascii() and text.isprintable(), (model, text)


# --- MIDI (the fake backend: no hardware)


@pytest.fixture
def fake(monkeypatch):
    backend = FakeBackend(["SFC-60", "IAC Driver Bus 1"], [])
    monkeypatch.setattr(midi, "_backend", backend)
    yield backend
    midi._close_all()
    _state.inbox.clear()


def cc(fake, control, value, port=0):
    fake.inject([0xB0, control, value], port)
    kiln.testing.drain_calls()  # the main thread delivers it


def test_a_cc_moves_the_knob_and_the_synth_to_the_same_value(layer, fake):
    synth = kiln.Synth()
    panel = SynthPanel(synth)
    with MidiInput("IAC Driver Bus 1") as keys:
        panel.map(keys, {74: "cutoff", 73: "attack", 75: "filter_type", 76: "sync"})
        for value in (0, 40, 127):
            cc(fake, 74, value)
            cc(fake, 73, value)
            assert panel["cutoff"].value == pytest.approx(synth.cutoff)
            assert panel["attack"].value == pytest.approx(synth.attack)
        low, high = next(c["range"] for c in synth_layouts.controls("all") if c["name"] == "cutoff")
        assert synth.cutoff == pytest.approx(high)
        cc(fake, 74, 0)
        assert synth.cutoff == pytest.approx(low)  # the knob's range, even in octaves
        cc(fake, 73, 64)  # the same cubic taper as Synth.map
        assert synth.attack == pytest.approx(
            instrument._controller_value(64 / 127, "attack", 0, 10)
        )
        cc(fake, 75, 127)
        assert panel["filter_type"].value == synth.filter_type == panel["filter_type"].options[-1]
        cc(fake, 76, 127)
        assert panel["sync"].value is True and synth.sync is True


def test_the_sfc60_gets_its_built_in_map(layer, fake):
    synth = kiln.Synth()
    with MidiInput("SFC-60") as sfc:
        panel = SynthPanel(synth, midi=sfc)
        assert panel._midi_maps[sfc] == synth_layouts.SFC_60
        cc(fake, 21, 127)  # VCF FREQ
        cc(fake, 22, 127)  # VCF RES
        assert panel["cutoff"].value == pytest.approx(synth.cutoff)
        assert panel["resonance"].value == pytest.approx(synth.resonance) == 1.0


def test_learn_pairs_the_next_knob_touched_and_the_next_cc_moved(layer, fake):
    synth = kiln.Synth()
    panel = SynthPanel(synth)
    with MidiInput("IAC Driver Bus 1") as keys:
        panel.map(keys)  # not a known controller: learn
        panel["resonance"].value = 0.3  # the knob touched on screen
        cc(fake, 17, 127)  # then the controller moved: paired, and it writes
        assert panel["resonance"].value == synth.resonance == 1.0
        panel["cutoff"].value = 500.0  # learning has ended: no pairing
        cc(fake, 18, 0)
        assert panel["cutoff"].value == 500.0
        panel.map(keys)  # another: the controller first, this time
        cc(fake, 19, 0)
        panel["drive"].value = 0.5
        cc(fake, 19, 127)
        assert panel["drive"].value == pytest.approx(synth.drive) == 1.0
        cc(fake, 17, 0)  # the first pair still holds
        assert synth.resonance == 0.0


def test_mapping_again_replaces_the_old_mapping(layer, fake):
    synth = kiln.Synth()
    panel = SynthPanel(synth)
    with MidiInput("IAC Driver Bus 1") as keys:
        panel.map(keys, {20: "resonance"})
        with pytest.raises(ValueError):
            panel.map(keys, {22: "no_such_control"})
        with pytest.raises(ValueError):
            panel.map(keys, {128: "drive"})
        panel.map(keys, {21: "drive"})
        cc(fake, 20, 127)
        cc(fake, 21, 127)
        assert synth.resonance == panel["resonance"].value != 1.0
        assert synth.drive == 1.0


def test_remove_and_closing_the_input_detach_it(layer, fake):
    synth = kiln.Synth()
    panel = SynthPanel(synth)
    with MidiInput("IAC Driver Bus 1") as keys:
        panel.map(keys, {20: "resonance"})
        panel.remove()
        cc(fake, 20, 127)
        assert synth.resonance != 1.0 and keys._on_main == {}
    panel = SynthPanel(synth)
    keys = MidiInput("IAC Driver Bus 1")
    panel.map(keys, {20: "resonance"})
    keys.close()
    assert panel._midi_maps == {}


def test_synth_map_warns_once_when_a_panel_is_attached(layer, fake):
    synth = kiln.Synth()
    with MidiInput("IAC Driver Bus 1") as keys:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            synth.map(keys, {20: "resonance"})  # no panel: no warning
        panel = SynthPanel(synth)
        with pytest.warns(UserWarning, match="use panel.map"):
            synth.map(keys, {20: "resonance"})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            synth.map(keys, {21: "drive"})  # once per synth
        panel.remove()


def test_a_panel_unbinds_only_its_own_binds(layer):
    synth = kiln.Synth()
    first = SynthPanel(synth)
    second = SynthPanel(synth)  # rebinds every control to its own knobs
    first.remove()
    second["cutoff"].value = 900.0
    assert synth.cutoff == pytest.approx(900.0)  # still bound to the second panel
    mine = Parameter("reso", 0.2, 0.0, 1.0)
    synth.bind("resonance", mine)  # the user's own bind
    second.remove()
    mine.value = 0.7
    assert synth.resonance == pytest.approx(0.7)
    synth.unbind("resonance")


def test_learn_with_an_empty_map_moves_a_mapped_cc_to_the_new_knob(layer, fake):
    synth = kiln.Synth()
    with MidiInput("SFC-60") as sfc:
        panel = SynthPanel(synth, midi=sfc)
        panel.map(sfc, {})  # the SFC-60 learns too
        panel["drive"].value = 0.5
        cc(fake, 21, 127)  # VCF FREQ, mapped to cutoff: now drive
        assert panel._midi_maps[sfc][21] == "drive" and synth.drive == 1.0
        assert panel._midi_maps[sfc][22] == "resonance"  # the rest of the map stays


def test_synth_map_learning_does_not_warn(layer, fake):
    synth = kiln.Synth()
    panel = SynthPanel(synth)
    with MidiInput("IAC Driver Bus 1") as keys, warnings.catch_warnings():
        warnings.simplefilter("error")
        synth.map(keys, None)
    panel.remove()


def test_state_path_keeps_ports_that_slug_alike_apart():
    from kiln.gui import synth_panel as sp

    assert sp._state_path("A/B") != sp._state_path("A_B")
    sp._write_state("A/B", {1: 10})
    sp._write_state("A_B", {1: 20})
    assert sp._read_state("A/B") == {1: 10} and sp._read_state("A_B") == {1: 20}
    assert sp._state_path("A/B").name.startswith("A_B-")  # a readable slug first


def test_state_path_still_reads_an_old_slug_only_file():
    import json

    from kiln.gui import synth_panel as sp

    old = sp._old_state_path("Port 1")
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_text(json.dumps({"cc": {"7": 99}}))
    assert sp._read_state("Port 1") == {7: 99}


def test_state_save_does_not_overwrite_a_file_named_like_the_temp():
    from kiln.gui import synth_panel as sp

    sp._write_state("P", {1: 1})
    folder = sp._state_path("P").parent
    bystander = sp._state_path("P").with_suffix(".part")
    bystander.write_text("keep")
    sp._write_state("P", {1: 2})
    assert bystander.read_text() == "keep"
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        [bystander.name, sp._state_path("P").name]
    )


def test_state_file_keeps_its_mode_and_a_new_one_follows_the_umask(tmp_path, monkeypatch):
    import os
    import stat

    from kiln.gui import panel
    from kiln.gui.panel import _write_atomic

    old = os.umask(0o022)
    try:
        # The umask is read once, at import, and never set to 0 again at a write.
        monkeypatch.setattr(panel, "_NEW_FILE_MODE", 0o666 & ~0o022)
        fresh = tmp_path / "fresh.json"
        _write_atomic(fresh, "{}")
        assert stat.S_IMODE(fresh.stat().st_mode) == 0o644
        kept = tmp_path / "kept.json"
        kept.write_text("{}")
        kept.chmod(0o664)
        _write_atomic(kept, "{}")
        assert stat.S_IMODE(kept.stat().st_mode) == 0o664
    finally:
        os.umask(old)
