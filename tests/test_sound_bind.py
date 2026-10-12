"""Binding kiln-gui Parameters to sound controls, offline (no audio device, no window)."""

import gc

import numpy as np
import pytest

import kiln
from kiln.sound import _shared, note_to_freq
from kiln.sound.offline import render
from kiln.sound.sequencer import Sequencer
from kiln.testing import render_frames


def target(synth, name: str) -> float:
    """The number the audio thread glides toward for control ``name``."""
    index = type(synth).__dict__[name].index
    return float(_shared.block[_shared.param(synth._slot, index)])


def test_slider_move_reaches_the_control_target_at_once():
    synth = kiln.Synth()
    cutoff = kiln.gui.Parameter("cutoff", 2000.0, 20.0, 20000.0)
    synth.bind("cutoff", cutoff)
    cutoff.value = 640.0
    assert target(synth, "cutoff") == 640.0 and synth.cutoff == 640.0


def test_bind_reads_the_current_value_once():
    synth = kiln.Synth()
    resonance = kiln.gui.Parameter("resonance", 0.6, 0.0, 1.0)
    synth.bind("resonance", resonance)
    assert synth.resonance == pytest.approx(0.6)


def test_int_parameter_drives_a_numeric_control():
    synth = kiln.Synth()
    detune = kiln.gui.Parameter("detune", 12, -100, 100)
    synth.bind("detune", detune)
    detune.value = 30
    assert synth.detune == 30.0


class Panel(kiln.App):
    def setup(self):
        self.synth = kiln.Synth()
        self.gui = kiln.Gui("Synth")
        self.cutoff = self.gui.slider("cutoff", 2000.0, 20.0, 20000.0)
        self.resonance = self.gui.slider("resonance", 0.0, 0.0, 1.0)
        self.wave = self.gui.choice("wave", ["sine", "triangle", "saw", "pulse"], "saw")
        self.synth.bind("cutoff", self.cutoff)
        self.synth.bind("resonance", self.resonance)
        self.synth.bind("osc1_wave", self.wave)

    def draw(self):
        kiln.background(20)


@pytest.mark.gpu
def test_preset_load_updates_every_bound_control(tmp_path):
    app = Panel()
    render_frames(app, frames=1, size=(400, 300))
    app.cutoff.value, app.resonance.value, app.wave.value = 500.0, 0.8, "pulse"
    app.gui.save(tmp_path / "preset.json")
    app.cutoff.value, app.resonance.value, app.wave.value = 9000.0, 0.1, "sine"
    assert (app.synth.cutoff, app.synth.osc1_wave) == (9000.0, "sine")
    app.gui.load(tmp_path / "preset.json")
    assert app.synth.cutoff == 500.0
    assert app.synth.resonance == pytest.approx(0.8)
    assert app.synth.osc1_wave == "pulse"


@pytest.mark.gpu
def test_a_slider_move_between_frames_reaches_the_control_within_a_frame():
    app = Panel()
    render_frames(app, frames=1, size=(400, 300))
    app.cutoff.value = 1234.0
    assert target(app.synth, "cutoff") == 1234.0  # before the next frame has drawn


def test_choice_switches_the_waveform():
    synth = kiln.Synth()
    synth.osc2_level = 0.0
    synth.drift = 0.0
    synth.note_on(220)
    wave = kiln.gui.Parameter("wave", "saw", kind=kiln.gui.parameter.choice_kind(("sine", "saw")))
    synth.bind("osc1_wave", wave)
    saw = render(0.3)[4800:, 0]
    wave.value = "sine"
    sine = render(0.3)[4800:, 0]
    assert synth.osc1_wave == "sine"
    synth.note_off()
    # A sine has no harmonics: nothing above its 220 Hz; the saw has plenty.
    assert harmonics(sine) < 0.1 * harmonics(saw)


def harmonics(x: np.ndarray) -> float:
    """Energy between 400 Hz and 3 kHz (the 2nd harmonic of 220 Hz and up)."""
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / 48000)
    return float(spec[(freqs >= 400) & (freqs < 3000)].sum())


def test_binding_twice_replaces_the_first():
    synth = kiln.Synth()
    first = kiln.gui.Parameter("a", 1000.0, 20.0, 20000.0)
    second = kiln.gui.Parameter("b", 3000.0, 20.0, 20000.0)
    synth.bind("cutoff", first)
    synth.bind("cutoff", second)
    first.value = 100.0
    assert synth.cutoff == 3000.0
    second.value = 4000.0
    assert synth.cutoff == 4000.0


def test_rebinding_the_same_parameter_follows_it_once():
    synth = kiln.Synth()
    param = kiln.gui.Parameter("a", 1000.0, 20.0, 20000.0)
    synth.bind("cutoff", param)
    synth.bind("cutoff", param)
    param.value = 2500.0
    assert synth.cutoff == 2500.0
    synth.unbind("cutoff")
    param.value = 700.0
    assert synth.cutoff == 2500.0  # the last value stays


def test_deleting_the_instrument_drops_the_hook():
    param = kiln.gui.Parameter("cutoff", 1000.0, 20.0, 20000.0)
    synth = kiln.Synth()
    synth.bind("cutoff", param)
    assert len(param._listeners) == 1
    del synth
    gc.collect()
    param.value = 3000.0
    assert param._listeners == []


def test_listener_unsubscribes_itself_when_its_owner_is_gone():
    param = kiln.gui.Parameter("cutoff", 1000.0, 20.0, 20000.0)
    synth = kiln.Synth()
    synth.bind("cutoff", param)
    synth._bindings.clear()  # as if the owner's own cleanup never ran
    del synth
    gc.collect()
    assert len(param._listeners) == 1
    param.value = 2000.0  # the weakref is dead: the listener removes itself
    assert param._listeners == []


def test_unsubscribing_twice_is_safe():
    """``_unbind_all`` after the dead-owner path has already removed the listener."""
    param = kiln.gui.Parameter("cutoff", 1000.0, 20.0, 20000.0)
    synth = kiln.Synth()
    synth.bind("cutoff", param)
    off = synth._bindings["cutoff"][1]
    off()
    off()  # idempotent
    synth.unbind("cutoff")  # the stored unsubscribe runs a third time
    synth._unbind_all()
    assert param._listeners == []
    other = kiln.Synth()
    other.bind("cutoff", param)
    param.value = 2000.0
    off()  # the first binding's off must not remove the second's listener
    assert len(param._listeners) == 1 and other.cutoff == 2000.0


def test_rebinding_leaves_one_listener():
    param = kiln.gui.Parameter("cutoff", 1000.0, 20.0, 20000.0)
    synth = kiln.Synth()
    for _ in range(3):
        synth.bind("cutoff", param)
    assert len(param._listeners) == 1


def test_effects_bind_too():
    delay = kiln.Delay()
    feedback = kiln.gui.Parameter("feedback", 0.2, 0.0, 0.98)
    delay.bind("feedback", feedback)
    feedback.value = 0.7
    assert delay.feedback == pytest.approx(0.7)
    ping = kiln.gui.Parameter("ping", False)
    delay.bind("ping_pong", ping)
    ping.value = True
    assert delay.ping_pong is True
    delay.unbind("feedback")
    feedback.value = 0.1
    assert delay.feedback == pytest.approx(0.7)
    del delay
    gc.collect()
    ping.value = False
    assert ping._listeners == [] and feedback._listeners == []


def test_mismatched_kinds_raise_type_error():
    synth = kiln.Synth()
    pad = kiln.gui.Parameter("pad", (0.0, 0.0), -1.0, 1.0, kind="xy")
    slider = kiln.gui.Parameter("s", 0.5, 0.0, 1.0)
    with pytest.raises(TypeError, match="cutoff"):
        synth.bind("cutoff", pad)
    with pytest.raises(TypeError, match="osc1_wave"):
        synth.bind("osc1_wave", slider)
    with pytest.raises(ValueError, match="no control"):
        synth.bind("nope", slider)
    assert pad._listeners == [] and slider._listeners == []


def test_a_choice_option_the_control_lacks_raises_and_binds_nothing():
    synth = kiln.Synth()
    odd = kiln.gui.Parameter("odd", "wobble", kind=kiln.gui.parameter.choice_kind(("wobble",)))
    with pytest.raises(ValueError, match="osc1_wave"):
        synth.bind("osc1_wave", odd)
    assert odd._listeners == []


def test_a_bound_control_still_glides():
    def step(bound: bool) -> float:
        synth = kiln.Synth()
        synth.drift = 0.0
        synth.osc2_level = 0.0
        synth.cutoff = 300.0
        synth.note_on(110)
        param = kiln.gui.Parameter("cutoff", 300.0, 20.0, 20000.0)
        if bound:
            synth.bind("cutoff", param)
        render(0.2)
        if bound:
            param.value = 8000.0
        else:
            synth.cutoff = 8000.0
        audio = render(0.1)[:, 0]
        return float(np.abs(np.diff(audio)).max())

    assert step(True) == pytest.approx(step(False), rel=0.05)


def test_note_to_freq_takes_names_and_midi_numbers():
    assert note_to_freq("A4") == 440.0 and note_to_freq(69) == 440.0
    assert note_to_freq("C4") == pytest.approx(261.6256, abs=1e-3)
    with pytest.raises(ValueError):
        note_to_freq("H9")


def test_pattern_ignores_spaces_and_bars():
    synth = kiln.Synth()
    a, b = Sequencer(), Sequencer()
    a.pattern(synth, "x... x... | X..x x...")
    b.pattern(synth, "x...x...X..xx...")
    steps = lambda seq: [t.steps for t in seq._tracks.values()]  # noqa: E731
    assert steps(a) == steps(b) and len(steps(a)[0]) == 16


def test_a_choice_with_options_the_control_lacks_raises_naming_them():
    synth = kiln.Synth()
    wide = kiln.gui.Parameter(
        "wide", "saw", kind=kiln.gui.parameter.choice_kind(("saw", "wobble", "wibble"))
    )
    with pytest.raises(ValueError, match="'wobble', 'wibble'"):
        synth.bind("osc1_wave", wide)
    assert wide._listeners == []
