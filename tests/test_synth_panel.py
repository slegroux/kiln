"""kiln.SynthPanel: a Synth's controls on Gui panels, built from a layout (no window, no GL).

The panels register with a stand-in for the window's Gui layer, so they are built and
bound as in a sketch but never drawn.
"""

from types import SimpleNamespace

import pytest

import kiln
from kiln import _state
from kiln.gui import synth_layouts
from kiln.gui.synth_panel import SynthPanel
from kiln.gui.widgets import Button
from kiln.sound import PRESETS, effects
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


def test_unknown_model_raises_and_map_is_not_there_yet(layer):
    synth = kiln.Synth()
    with pytest.raises(ValueError, match="'all'"):
        SynthPanel(synth, model="juno")
    assert layer.panels == []
    panel = SynthPanel(synth)
    with pytest.raises(ValueError):
        panel.model = "moog"
    assert panel.model == "all" and len(layer.panels) == 3
    with pytest.raises(NotImplementedError):
        panel.map(object())
