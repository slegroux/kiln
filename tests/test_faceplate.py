"""kiln.gui.faceplate: hardware-replica faders and buttons on a plate (no window, no GL).

A real ``GuiLayer`` runs on a stand-in window, so presses, drags and releases go through
the same capture rules as on screen; nothing is drawn.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from conftest import _forget_beartype_memo

import kiln
import kiln.testing
from kiln import _state, midi
from kiln._midi_fake import FakeBackend
from kiln.events import Key, MouseButton
from kiln.gui import faceplate, faceplate_layouts, synth_layouts, theme
from kiln.gui.faceplate import TRAVEL, Button, Faceplate, Fader, Section
from kiln.gui.layer import GuiLayer
from kiln.gui.parameter import Parameter, choice_kind
from kiln.gui.synth_panel import SynthPanel
from kiln.midi import MidiInput
from kiln.sound import offline
from kiln.sound.arpeggiator import Arpeggiator

LEFT = MouseButton.LEFT
SCALE = 2.0
FADER = (50, 100)  # panel units: the fader's centre on the plate
BUTTON = (150, 100)


class _Window:
    """The window as a GuiLayer reads it: the pointer, the buttons held, no cursor handle."""

    def __init__(self):
        self.mouse_x = self.mouse_y = 0.0
        self.buttons_down = set()
        self._handle = None
        self.renderer = SimpleNamespace(size=(800, 600), release_overlay=lambda: None)
        self.gui_layer = GuiLayer(self)
        self.gui_layer.fonts = object()  # never drawn: no fonts to load


@pytest.fixture
def window(monkeypatch):
    win = _Window()
    monkeypatch.setattr(_state, "window", win)
    monkeypatch.setattr(_state, "frame_start", 10.0)
    return win


def screen(x, y):
    """A plate at (0, 0), scale SCALE: panel units to window points."""
    return x * SCALE, y * SCALE


def press(win, x, y, shift=False):
    win.buttons_down.add(LEFT)
    win.mouse_x, win.mouse_y = x, y
    return win.gui_layer.press(x, y, LEFT, Key.SHIFT if shift else 0)


def move(win, x, y, shift=False):
    win.mouse_x, win.mouse_y = x, y
    return win.gui_layer.move(x, y, Key.SHIFT if shift else 0)


def release(win, x, y):
    win.buttons_down.discard(LEFT)
    return win.gui_layer.release(x, y, LEFT)


def drag(win, start, dy, shift=False):
    x, y = start
    press(win, x, y, shift)
    move(win, x, y + dy / 2, shift)
    move(win, x, y + dy, shift)
    release(win, x, y + dy)


@pytest.fixture
def plate(window):
    plate = Faceplate(0, 0, scale=SCALE, width=300, height=200)
    plate.add(Section("VCF", 280, frame=150), 10, 10)
    return plate


def test_a_drag_sets_the_fader_and_shift_drags_a_tenth(window, plate):
    level = Parameter("level", 0.5, 0.0, 1.0)
    plate.add(Fader(level, "LEVEL"), *FADER)
    start = screen(*FADER)
    span = TRAVEL * SCALE
    drag(window, start, -span / 4)  # up a quarter of the travel
    assert level.value == pytest.approx(0.75)
    _state.frame_start = 20.0  # not a double-click
    drag(window, start, span / 2, shift=True)  # down half the travel, fine
    assert level.value == pytest.approx(0.75 - 0.5 * theme.FINE)
    _state.frame_start = 30.0
    drag(window, start, 4 * span)  # far past the bottom: clamped
    assert level.value == 0.0
    assert not window.gui_layer.holds_pointer


def test_a_double_click_resets_and_the_wheel_nudges(window, plate):
    cut = Parameter("cut", 0.3, 0.0, 1.0)
    plate.add(Fader(cut), *FADER)
    cut.value = 0.9
    x, y = screen(*FADER)
    press(window, x, y)
    release(window, x, y)
    _state.frame_start += theme.DOUBLE_CLICK / 2
    press(window, x, y)
    release(window, x, y)
    assert cut.value == pytest.approx(0.3)
    assert window.gui_layer.scroll(x, y, 0, 1)
    assert cut.value == pytest.approx(0.32)


def test_setting_the_parameter_moves_the_handle(window, plate):
    level = Parameter("level", 0, 0, 127)
    fader = plate.add(Fader(level), *FADER)
    assert isinstance(fader, Fader)
    bottom = fader.handle_y()
    assert bottom == pytest.approx((FADER[1] + TRAVEL / 2) * SCALE)
    level.value = 127  # as a MIDI CC would
    assert fader.handle_y() == pytest.approx((FADER[1] - TRAVEL / 2) * SCALE)
    level.value = 64
    assert bottom > fader.handle_y() > (FADER[1] - TRAVEL / 2) * SCALE


def test_a_cycle_button_steps_and_wraps_its_leds(window, plate):
    mode = Parameter("mode", "KEY", kind=choice_kind(("KEY", "FREE", "SYNC")))
    button = plate.add(Button(mode, "cycle"), *BUTTON)
    assert isinstance(button, Button)
    assert button.labels == ("KEY", "FREE", "SYNC") and button.lit() == [True, False, False]
    x, y = screen(*BUTTON)
    seen = []
    for _ in range(3):
        press(window, x, y)
        release(window, x, y)
        seen.append((mode.value, button.lit()))
    assert seen == [
        ("FREE", [False, True, False]),
        ("SYNC", [False, False, True]),
        ("KEY", [True, False, False]),
    ]


def test_an_int_cycle_and_a_toggle_and_a_momentary(window, plate):
    octave = Parameter("oct", 0, -1, 1)
    cycle = plate.add(Button(octave, "cycle", labels=("-1", "0", "+1")), *BUTTON)
    inv = Parameter("inv", False)
    toggle = plate.add(Button(inv, "toggle"), 220, 100)
    held = Parameter("hold", False)
    plate.add(Button(held, "momentary", leds=0), 260, 100)
    x, y = screen(*BUTTON)
    press(window, x, y)
    release(window, x, y)
    assert octave.value == 1
    press(window, x, y)
    release(window, x, y)
    assert octave.value == -1 and cycle.lit() == [True, False, False]
    tx, ty = screen(220, 100)
    press(window, tx, ty)
    release(window, tx, ty)
    assert inv.value is True and toggle.lit() == [True]
    press(window, tx, ty)
    release(window, tx, ty)
    assert inv.value is False and toggle.lit() == [False]
    mx, my = screen(260, 100)
    press(window, mx, my)
    assert held.value is True
    release(window, mx, my)
    assert held.value is False


def test_a_parameter_change_lights_the_right_led(window, plate):
    shape = Parameter("shape", "SINE", kind=choice_kind(("SINE", "TRI", "SAW", "REC", "RND")))
    button = plate.add(Button(shape, "cycle"), *BUTTON)
    assert isinstance(button, Button)
    shape.value = "REC"  # from MIDI, not a click
    assert button.lit() == [False, False, False, True, False]
    flag = Parameter("flag", False)
    toggle = plate.add(Button(flag), 220, 100)
    assert isinstance(toggle, Button)
    flag.value = True
    assert toggle.lit() == [True]


def test_buttons_check_their_parameter():
    with pytest.raises(ValueError):
        Button(Parameter("x", 0.5, 0.0, 1.0), "toggle")
    with pytest.raises(ValueError):
        Button(Parameter("x", True), "cycle")
    with pytest.raises(ValueError):
        Button(Parameter("x", True), "latch")
    with pytest.raises(ValueError):
        Fader(Parameter("x", True))


def test_remove_takes_the_plate_off_the_layer(window, plate):
    level = Parameter("level", 0.5, 0.0, 1.0)
    plate.add(Fader(level), *FADER)
    layer = window.gui_layer
    assert plate in layer.panels
    x, y = screen(*FADER)
    press(window, x, y)
    move(window, x, y - 20)
    plate.remove()  # mid-drag: the drag ends, its buttons stay swallowed until up
    assert plate not in layer.panels
    value = level.value
    move(window, x, y - 60)
    assert level.value == value
    release(window, x, y - 60)
    assert not layer.holds_pointer
    assert not press(window, x, y)  # nothing there now: the App's
    release(window, x, y)
    plate.remove()  # again: nothing
    assert level.value == value


# --- the SFC-60 faceplate: SynthPanel(model="sfc60") ------------------------------------


SFC = faceplate_layouts.SFC60["controls"]
SUPPORTED = [c for c in SFC if not c["setting"].startswith("gap") and c["setting"] != "none"]
# Every control in the photo, by section: the three rows and the SHIFT/USER block.
PHOTO = {
    "DCO": 8, "HPF": 1, "VCF": 6, "MASTER": 3, "VCA": 1, "ADSR": 4, "LFO": 6, "CHORUS": 2,
    "PORTAMENTO": 3, "BENDER / CONTROL": 5, "ARPEGGIATOR": 10, "": 4,
}  # fmt: skip


@pytest.fixture
def fake(monkeypatch):
    backend = FakeBackend(["SFC-60", "IAC Driver Bus 1"], [])
    monkeypatch.setattr(midi, "_backend", backend)
    yield backend
    midi._close_all()
    _state.inbox.clear()


def test_every_photo_control_is_on_the_faceplate(window):
    counts = {}
    for c in SFC:
        counts[c["section"]] = counts.get(c["section"], 0) + 1
        x, y = c["at"]
        assert -0.01 <= x <= 1.01 and -0.01 <= y <= 1.01, c["id"]
    assert counts == PHOTO
    panel = SynthPanel(kiln.Synth(), model="sfc60")
    plate = panel.faceplate
    assert plate is not None and plate in window.gui_layer.panels and panel.panels == ()
    on_plate = [c for c in plate.controls if getattr(c, "param", None) is not None]
    assert [c.param.name for c in on_plate] == [c["id"] for c in SFC]
    titles = [c.title for c in plate.controls if isinstance(c, faceplate.Section)]
    assert titles[:3] == ["DCO", "HPF", "VCF"] and "BENDER / CONTROL" in titles
    printed = {c.text for c in plate.controls if isinstance(c, faceplate.Print)}
    assert {"soundforce", "SFC - 60"} <= printed
    panel.remove()
    assert plate not in window.gui_layer.panels and panel.faceplate is None


def test_supported_controls_write_their_synth_setting(window):
    synth = kiln.Synth()
    panel = SynthPanel(synth, model="sfc60")
    for c in SUPPORTED:
        if c["kind"] == "fader" and "write" not in c:
            low, high = c["range"]
            panel[c["id"]].value = high
            assert getattr(synth, c["setting"]) == pytest.approx(high), c["id"]
    panel["highpass"].value = 1.0
    assert synth.highpass == 720.0
    panel["amp_source"].value = "GATE"
    assert synth.amp_source == "gate"
    panel["lfo_shape"].value = "REC"
    assert synth.lfo_shape == "square"
    panel["dco_pulse"].value, panel["dco_saw"].value = True, True
    assert synth.osc1_wave == "saw+pulse" and synth.osc1_level == 1.0
    panel["sub_level"].value = 0.6
    panel["sub_on"].value = False
    assert synth.sub_level == 0.0
    panel["sub_on"].value = True
    assert synth.sub_level == pytest.approx(0.6)
    panel["chorus_1"].value = True
    panel["chorus_2"].value = False
    assert [type(e).__name__ for e in synth.fx][:1] == ["Chorus"]
    panel["glide"].value = 1.0
    panel["porta_mode"].value = "I"
    assert synth.glide == pytest.approx(1.0)
    panel["porta_mode"].value = "OFF"
    assert synth.glide == 0.0
    assert synth.osc2_level == 0.0 and synth.filter_type == "ir3109"  # the Juno pins


def test_gap_controls_are_greyed_out_with_a_tip(window):
    panel = SynthPanel(kiln.Synth(), model="sfc60")
    assert panel.faceplate is not None
    controls = {c.param.name: c for c in panel.faceplate.controls if hasattr(c, "param")}
    for c in SFC:
        widget = controls[c["id"]]
        gap = c["setting"].startswith("gap") or c["setting"] == "none"
        assert widget.disabled is gap, c["id"]
        assert (widget.tip or "").endswith("not in Kiln yet") is gap, c["id"]
    assert controls["lfo_manual"].disabled and controls["arp_sync"].disabled
    assert not controls["lfo_delay"].disabled and not controls["lfo_mode"].disabled
    assert not controls["arp_tempo"].disabled and not controls["octave"].disabled


def test_a_cc_moves_the_faceplate_control(window, fake):
    synth = kiln.Synth()
    panel = SynthPanel(synth, model="sfc60")
    with MidiInput("SFC-60") as sfc:
        panel.map(sfc)
        mapped = panel._midi_maps[sfc]
        assert set(mapped.values()) == {c["id"] for c in SFC if c["cc"] is not None}

        def cc(control, value):
            fake.inject([0xB0, control, value], 0)
            kiln.testing.drain_calls()

        cc(21, 127)  # FREQ slider to the top
        assert panel["cutoff"].value == pytest.approx(12000.0) == synth.cutoff
        # A switch sends its position over 0..127, top LED 127 and bottom 0 (measured on
        # the user's SFC-60, 2026-10-19), the LFO SHAPE counting the other way.
        cc(42, 127)  # VCA: ENV (top) / GATE
        assert panel["amp_source"].value == "ENV" and synth.amp_source == "filter"
        cc(42, 0)
        assert panel["amp_source"].value == "GATE" and synth.amp_source == "gate"
        cc(34, 127)  # PULSE: a toggle is on above the middle
        assert panel["dco_pulse"].value is True
        cc(34, 0)
        assert panel["dco_pulse"].value is False
        cc(55, 127)  # PWM MODE: 127 LFO, 63 MAN, 0 ENV (the user saw LFO lit after 127)
        assert panel["pwm_mode"].value == "LFO"
        cc(55, 63)
        assert panel["pwm_mode"].value == "MAN"
        cc(55, 0)
        assert panel["pwm_mode"].value == "ENV"
        cc(54, 127)  # OCT: +1 at 127
        assert panel["octave"].value == "+1"
        cc(15, 127)  # LFO SHAPE counts up: RND at 127, SINE at 0
        assert panel["lfo_shape"].value == "RND"
        cc(15, 0)
        assert panel["lfo_shape"].value == "SINE"
        cc(52, 0)  # PORTAMENTO: OFF at 0
        assert panel["porta_mode"].value == "OFF"
        cc(53, 63)  # LFO MODE: KEY 127, FREE 63, SYNC 0
        assert panel["lfo_mode"].value == "FREE" and synth.lfo_mode == "free"
        cc(53, 127)
        assert panel["lfo_mode"].value == "KEY" and synth.lfo_mode == "key"
        cc(53, 0)  # SYNC, which Kiln can't follow: left as it was
        assert panel["lfo_mode"].value == "KEY"
        cc(14, 127)  # DELAY
        assert panel["lfo_delay"].value == 1.0 and synth.lfo_delay == pytest.approx(5.0)
        # Each press sends a value one off first: it lands on the same position.
        cc(42, 126)
        assert panel["amp_source"].value == "ENV"
        cc(42, 1)
        assert panel["amp_source"].value == "GATE"
        for value in (62, 64):
            cc(55, 0)
            cc(55, value)
            assert panel["pwm_mode"].value == "MAN", value
        for value, shape in ((31, "TRI"), (32, "TRI"), (63, "SAW"), (94, "REC"), (93, "REC")):
            cc(15, value)  # the 5-way's middle positions, and one off
            assert panel["lfo_shape"].value == shape, value
        cc(15, 126)
        assert panel["lfo_shape"].value == "RND"
        cc(15, 1)
        assert panel["lfo_shape"].value == "SINE"


def test_a_momentary_button_acts_once_a_press(window, fake):
    from kiln.sound import presets

    synth = kiln.Synth()
    panel = SynthPanel(synth, model="sfc60")
    names = list(presets.PRESETS)
    with MidiInput("SFC-60") as sfc:
        panel.map(sfc)

        def cc(control, value):
            fake.inject([0xB0, control, value], 0)
            kiln.testing.drain_calls()

        cc(106, 126)  # NEXT: one off, then the final value, then the release
        cc(106, 127)
        assert panel._preset == names[0]
        cc(106, 0)
        assert panel._preset == names[0]
        cc(106, 127)
        assert panel._preset == names[1]
        cc(106, 0)
        cc(105, 126)  # PREV
        cc(105, 127)
        assert panel._preset == names[0]


# --- item 6: the gaps built outside the kernel


def _sine_panel():
    synth = kiln.Synth(polyphony=4)
    panel = SynthPanel(synth, model="sfc60")
    panel["dco_pulse"].value = False
    panel["dco_saw"].value = True
    synth.osc1_wave = "sine"
    synth.drift = 0.0
    synth.drive = 0.0
    panel["cutoff"].value = 12000.0
    return synth, panel


def _pitch(seconds=1.0):
    """The rendered note's pitch, Hz, from its upward zero crossings."""
    mono = offline.render(seconds)[:, 0].astype(np.float64)
    return np.count_nonzero((mono[:-1] < 0) & (mono[1:] >= 0)) / seconds


def test_the_pwm_mode_routes_the_pwm_fader(window):
    synth = kiln.Synth()
    panel = SynthPanel(synth, model="sfc60")
    panel["lfo_to_pwm"].value = 0.3
    assert panel["pwm_mode"].value == "LFO"
    assert synth.lfo_to_pwm == pytest.approx(0.3) and synth.pulse_width == 0.5
    panel["pwm_mode"].value = "MAN"
    assert synth.lfo_to_pwm == 0.0 and synth.pulse_width == pytest.approx(0.8)
    panel["pwm_mode"].value = "ENV"
    assert synth.filter_env_to_pwm == pytest.approx(0.3)
    assert synth.lfo_to_pwm == 0.0 and synth.pulse_width == 0.5


def test_the_env_polarity_flips_the_envelopes_sign(window):
    synth = kiln.Synth()
    panel = SynthPanel(synth, model="sfc60")
    panel["filter_env_amount"].value = 4.0
    assert synth.filter_env_amount == 4.0
    panel["env_polarity"].value = "-"
    assert synth.filter_env_amount == -4.0
    panel["filter_env_amount"].value = 2.0
    assert synth.filter_env_amount == -2.0 and panel["filter_env_amount"].value == 2.0


def test_lfo_inv_inverts_the_lfo_depths(window):
    synth = kiln.Synth()
    panel = SynthPanel(synth, model="sfc60")
    panel["lfo_to_pitch"].value = 3.0
    panel["lfo_to_cutoff"].value = 2.0
    panel["lfo_invert"].value = True
    assert synth.lfo_to_pitch == -3.0 and synth.lfo_to_cutoff == -2.0
    panel["lfo_invert"].value = False
    assert synth.lfo_to_pitch == 3.0 and synth.lfo_to_cutoff == 2.0


def test_oct_plus_one_doubles_the_frequency(window):
    synth, panel = _sine_panel()
    offline._reset()
    synth.note_on(220.0)
    offline.render(0.1)
    assert _pitch() == pytest.approx(220.0, abs=2.0)
    synth.note_off()
    offline.render(0.5)
    panel["octave"].value = "+1"
    assert synth.transpose == 12.0
    synth.note_on(220.0)
    offline.render(0.1)
    assert _pitch() == pytest.approx(440.0, abs=2.0)
    synth.note_off(220.0)  # releases the transposed note
    offline.render(0.5)
    assert np.abs(offline.render(0.1)).max() < 1e-3
    offline._reset()


def test_master_tune_shifts_the_pitch_by_its_cents(window):
    synth, panel = _sine_panel()
    offline._reset()
    synth.note_on(440.0)
    offline.render(0.1)
    panel["master_tune"].value = 0.5  # 50 cents up, held note too
    offline.render(0.05)
    assert _pitch() == pytest.approx(440.0 * 2.0 ** (50 / 1200), abs=2.0)
    panel["master_tune"].value = -1.0
    offline.render(0.05)
    assert _pitch() == pytest.approx(440.0 * 2.0 ** (-100 / 1200), abs=2.0)
    synth.note_off()
    offline._reset()


def test_the_bender_vcf_depth_moves_the_cutoff_on_a_bend(window, fake):
    synth = kiln.Synth()
    panel = SynthPanel(synth, model="sfc60")
    panel["cutoff"].value = 1000.0
    panel["bend_vcf"].value = 0.25  # a full bend: 1 octave
    panel["bend_dco"].value = 0.5
    assert synth.bend_range == 6.0
    with MidiInput("IAC Driver Bus 1") as keys:
        synth.play(keys)  # keeps the DCO fader's range
        assert synth.bend_range == 6.0
        synth.play(keys, bend_range=2.0)  # play's own range, until the fader moves
        assert synth.bend_range == 2.0
        panel["bend_dco"].value = 0.75
        assert synth.bend_range == 9.0
        fake.inject([0xE0, 127, 127], 0)  # bent all the way up
        kiln.testing.drain_calls()
        assert synth.cutoff == pytest.approx(2000.0)
        assert panel["cutoff"].value == 1000.0  # the fader shows the unbent cutoff
        fake.inject([0xE0, 0, 64], 0)  # back to the middle
        kiln.testing.drain_calls()
        assert synth.cutoff == pytest.approx(1000.0)


def _arp_calls(monkeypatch, synth):
    calls = []
    note_on = synth._note_on_at

    def spy(at, freq, velocity):
        calls.append((at, freq))
        return note_on(at, freq, velocity)

    monkeypatch.setattr(synth, "_note_on_at", spy)
    return calls


def test_the_arpeggiator_plays_up_at_its_tempo(window, monkeypatch):
    synth, panel = _sine_panel()
    arp = panel.arp
    assert arp is not None and synth._arp is arp
    panel["arp_range"].value = "1"
    panel["arp_mode"].value = "UP"
    panel["arp_tempo"].value = 2 / 3  # 30 * 2 ** 2: 120 bpm, a sixteenth every 0.125 s
    assert arp.bpm == pytest.approx(120.0) and arp.octaves == 1 and arp.mode == "up"
    calls = _arp_calls(monkeypatch, synth)
    offline._reset()
    panel["arp_on"].value = True
    for note in (67, 60, 64):  # the keys go to the arpeggiator while it is on
        panel._note_on(note, 1.0)
    audio = offline.render(1.0)
    panel["arp_on"].value = False
    offline._reset()
    sr = audio.shape[0]  # one second
    step = sr * 60.0 / (120.0 * 4)
    starts = [at for at, _ in calls]
    assert np.diff(starts) == pytest.approx(step, abs=1.0)
    notes = [round(69 + 12 * np.log2(f / 440.0)) for _, f in calls]
    assert notes[:6] == [60, 64, 67, 60, 64, 67]
    for at, freq in calls[:6]:  # each step sounds its note, measured in the audio
        segment = audio[int(at) : int(at + step / 2), 0].astype(np.float64)
        spectrum = np.abs(np.fft.rfft(segment * np.hanning(len(segment)), 1 << 16))
        peak = np.argmax(spectrum) * sr / (1 << 16)
        assert peak == pytest.approx(freq, rel=0.03)


@pytest.mark.parametrize("bad", [0, -0.5, 1.5, float("nan")])
def test_arpeggiator_gate_outside_zero_to_one_is_refused_at_both_doors(bad):
    synth = kiln.Synth()
    with pytest.raises(ValueError, match="gate"):
        Arpeggiator(synth, gate=bad)
    arp = Arpeggiator(synth, gate=0.5)
    with pytest.raises(ValueError, match="gate"):
        arp.gate = bad
    assert arp.gate == 0.5
    arp.gate = 1
    assert arp.gate == 1.0


def test_arpeggiator_hold_keeps_playing_after_release(window, monkeypatch):
    synth = kiln.Synth()
    arp = Arpeggiator(synth, bpm=240.0, mode="up", octaves=2, hold=True)
    calls = _arp_calls(monkeypatch, synth)
    offline._reset()
    arp.on = True
    arp.note_on(60)
    arp.note_off(60)  # released: held on
    offline.render(1.0)
    arp.on = False
    offline._reset()
    notes = [round(69 + 12 * np.log2(f / 440.0)) for _, f in calls]
    assert len(notes) >= 15 and notes[:4] == [60, 72, 60, 72]
    arp.hold = False  # nothing is pressed: it drops the held key
    assert arp.order() == []


# --- item 11: chorus I+II, no velocity


def test_both_chorus_buttons_give_the_i_plus_ii_mode(window):
    synth = kiln.Synth()
    panel = SynthPanel(synth, model="sfc60")
    panel["chorus_1"].value = True
    assert synth.fx[0].rate == pytest.approx(synth_layouts.CHORUS["I"]["rate"])
    panel["chorus_2"].value = True  # both: I+II, not II alone
    assert panel["chorus_1"].value and panel["chorus_2"].value
    chorus = synth.fx[0]
    assert [type(e).__name__ for e in synth.fx].count("Chorus") == 1
    for name, value in synth_layouts.CHORUS["I+II"].items():
        assert getattr(chorus, name) == pytest.approx(value), name
    panel["chorus_1"].value = False
    assert synth.fx[0].rate == pytest.approx(synth_layouts.CHORUS["II"]["rate"])


def test_the_sfc60_plays_every_velocity_at_the_same_level(window):
    synth = kiln.Synth()
    assert synth.velocity_sensitivity == 1.0  # other models: velocity as played
    panel = SynthPanel(synth, model="sfc60")
    assert synth.velocity_sensitivity == 0.0
    levels = []
    for velocity in (0.2, 1.0):
        offline._reset()
        synth.note_on(220.0, velocity)
        levels.append(offline.render(0.3))
        synth.note_off()
    offline._reset()
    assert np.abs(levels[1]).max() > 0.01
    np.testing.assert_array_equal(levels[0], levels[1])
    panel.remove()  # off the faceplate: velocity as played again
    assert synth.velocity_sensitivity == 1.0
    levels = []
    for velocity in (0.2, 1.0):
        offline._reset()
        synth.note_on(220.0, velocity)
        levels.append(offline.render(0.3))
        synth.note_off()
    offline._reset()
    assert np.abs(levels[0]).max() < 0.5 * np.abs(levels[1]).max()


def test_leaving_the_faceplate_puts_back_the_settings_it_changed(window):
    synth = kiln.Synth()
    before = {"velocity_sensitivity": 0.5, "transpose": -12.0, "tune": 0.25, "bend_range": 7.0}
    for name, value in before.items():
        setattr(synth, name, value)
    panel = SynthPanel(synth, model="sfc60")
    panel["octave"].value = "+1"
    panel["master_tune"].value = -0.5
    panel["bend_dco"].value = 1.0
    assert synth.velocity_sensitivity == 0.0 and synth.transpose == 12.0
    panel.model = "sfc60"  # a model switch (here, a rebuild) puts them back first
    assert synth.velocity_sensitivity == 0.0
    assert all(getattr(synth, name) == before[name] for name in list(before)[1:])
    panel["octave"].value = "+1"
    panel["bend_dco"].value = 0.0
    panel.remove()  # and so does remove
    assert {name: getattr(synth, name) for name in before} == before


def _gated(synth) -> int:
    from kiln.sound import _shared

    rows = _shared.block[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(-1, _shared.VOICE_W)
    mine = (rows[:, _shared.V_ACTIVE] != 0.0) & (rows[:, _shared.V_GEN] == synth._gen)
    return int((rows[mine, _shared.V_GATE] > 0.0).sum())


def test_a_key_held_before_the_arp_ends_on_its_release(window, fake):
    synth, panel = _sine_panel()
    offline._reset()
    with MidiInput("SFC-60") as keys:
        synth.play(keys)
        fake.inject([0x90, 60, 100], 0)  # held, played directly
        offline.render(0.05)
        assert _gated(synth) == 1
        panel["arp_on"].value = True
        fake.inject([0x80, 60, 0], 0)  # released while the arp is on
        panel["arp_on"].value = False
        offline.render(0.05)
        assert _gated(synth) == 0
    offline._reset()


def test_turning_the_arp_off_forgets_its_keys(window):
    synth = kiln.Synth()
    arp = Arpeggiator(synth, hold=True)
    offline._reset()
    arp.on = True
    arp.note_on(60)
    arp.note_off(60)  # held on by hold
    assert arp.order() == [(60, 1.0)]
    arp.on = False
    assert arp.order() == [] and arp._down == {}
    arp.on = True
    assert arp.order() == []  # nothing nobody holds
    arp.on = False
    offline._reset()


def test_a_bend_at_depth_0_leaves_the_synths_values(window, fake):
    synth = kiln.Synth()
    panel = SynthPanel(synth, model="sfc60")
    for name in ("bend_vcf", "bend_env", "bend_vol"):
        panel[name].value = 0.0
    synth.cutoff = 3000.0  # from code, not the fader
    with MidiInput("IAC Driver Bus 1") as keys:
        synth.play(keys)
        fake.inject([0xE0, 127, 127], 0)  # bent all the way up, at depth 0
        kiln.testing.drain_calls()
        assert synth.cutoff == 3000.0
        panel["bend_vcf"].value = 0.25  # an octave up from where the bend began
        assert synth.cutoff == pytest.approx(6000.0)
        fake.inject([0xE0, 0, 64], 0)  # back to the middle: the value it bent
        kiln.testing.drain_calls()
        assert synth.cutoff == pytest.approx(3000.0)


# --- item 7: the Juno LFO's MODE and DELAY ----------------------------------------------


def test_lfo_mode_and_delay_write_the_synth(window):
    synth = kiln.Synth()
    panel = SynthPanel(synth, model="sfc60")
    assert synth.lfo_mode == "free" and panel["lfo_mode"].value == "FREE"  # a Juno's LFO
    assert panel.faceplate is not None
    mode = next(
        c for c in panel.faceplate.controls if getattr(c, "param", None) is panel["lfo_mode"]
    )
    assert mode.values == ("KEY", "FREE") and mode.labels == ("KEY", "FREE", "SYNC")
    mode.press(0.0, 0.0, False)  # a click steps to KEY, the next back to FREE: SYNC stays dark
    assert synth.lfo_mode == "key" and mode.lit() == [True, False, False]
    mode.press(0.0, 0.0, False)
    assert synth.lfo_mode == "free" and mode.lit() == [False, True, False]
    panel["lfo_delay"].value = 0.5  # a square taper: half way is a quarter of 5 s
    assert synth.lfo_delay == pytest.approx(1.25)
    panel["lfo_delay"].value = 0.0
    assert synth.lfo_delay == 0.0
    synth.lfo_delay = 5.0
    panel.model = "sfc60"  # rebuilt: the fader reads the Synth back
    assert panel["lfo_delay"].value == pytest.approx(1.0)


# --- item 13: the controller's last values, remembered


@pytest.fixture
def state_dir(monkeypatch, tmp_path):
    from kiln.gui import synth_panel

    monkeypatch.setattr(synth_panel, "_controller_dir", lambda: tmp_path)
    return tmp_path


def sfc60_state():
    """The SFC-60's state file (its name carries a digest of the port's full name)."""
    from kiln.gui import synth_panel

    return synth_panel._state_path("SFC-60")


_SHARED: list = []  # one Synth for the memory tests (see below)


@pytest.fixture
def shared_synth():
    """One Synth the memory tests share, back at its cutoff and amp source each time.

    Within a test, beartype's memo (cleared after each, in conftest) keeps the panels'
    listeners and so their Synths; sharing one keeps these tests to a single slot.
    """
    if not _SHARED:
        _SHARED.append(kiln.Synth())
    synth = _SHARED[0]
    synth.cutoff, synth.amp_source = 1000.0, "filter"
    return synth


def _cc(fake, control, value):
    fake.inject([0xB0, control, value], 0)
    kiln.testing.drain_calls()


def test_a_new_panel_starts_where_the_controller_was(window, fake, state_dir, shared_synth):
    synth = shared_synth
    panel = SynthPanel(synth, model="sfc60")
    with MidiInput("SFC-60") as sfc:
        panel.map(sfc)
        _cc(fake, 21, 127)  # FREQ to the top
        _cc(fake, 42, 0)  # VCA: GATE
        _cc(fake, 106, 127)  # NEXT preset: acts, not kept
        panel.remove()  # writes the file
        assert sfc60_state().exists()
        synth.cutoff, synth.amp_source = 1000.0, "filter"  # moved since
        other = synth
        again = SynthPanel(other, model="sfc60")
        assert other.cutoff != pytest.approx(12000.0)
        again.map(sfc)  # restored before live MIDI
        assert again["cutoff"].value == pytest.approx(12000.0) == other.cutoff
        assert again["amp_source"].value == "GATE" and other.amp_source == "gate"
        assert not hasattr(again, "_preset")
        again.remove()


def test_the_state_file_is_written_at_most_once_a_second(
    window, fake, state_dir, monkeypatch, shared_synth
):
    from kiln.gui import synth_panel

    writes = []
    monkeypatch.setattr(synth_panel, "_write_state", lambda port, values: writes.append(values))
    clock = [100.0]
    monkeypatch.setattr(synth_panel.time, "monotonic", lambda: clock[0])
    panel = SynthPanel(shared_synth, model="sfc60")
    with MidiInput("SFC-60") as sfc:
        panel.map(sfc)
        for value in range(0, 128, 8):  # a fast sweep
            _cc(fake, 21, value)
        assert len(writes) == 1  # the first, at once; the rest wait
        clock[0] += 0.5
        panel._save_states()
        assert len(writes) == 1
        clock[0] += 0.6
        panel._save_states()  # a frame, a second on
        assert len(writes) == 2 and writes[-1][21] == 120
        panel._save_states()
        assert len(writes) == 2  # nothing new
        _cc(fake, 21, 127)
        panel.remove()  # and once more on remove
        assert len(writes) == 3 and writes[-1][21] == 127


def test_a_corrupt_state_file_is_ignored(window, fake, state_dir, shared_synth):
    synth = shared_synth
    panel = SynthPanel(synth, model="sfc60")
    cutoff = synth.cutoff
    for text in ("{not json", '{"cc": {"21": 999}}', '{"cc": [1, 2]}', '"cc"'):
        sfc60_state().write_text(text)
        with MidiInput("SFC-60") as sfc:
            panel.map(sfc)
            assert synth.cutoff == cutoff, text
    panel.remove()


def test_remember_false_neither_reads_nor_writes(window, fake, state_dir, shared_synth):
    sfc60_state().write_text('{"cc": {"21": 127}}')
    synth = shared_synth
    panel = SynthPanel(synth, model="sfc60")
    cutoff = synth.cutoff
    with MidiInput("SFC-60") as sfc:
        panel.map(sfc, remember=False)
        assert synth.cutoff == cutoff
        _cc(fake, 21, 0)
        panel.remove()
    assert sfc60_state().read_text() == '{"cc": {"21": 127}}'
    assert [p.name for p in state_dir.iterdir()] == [sfc60_state().name]


def test_a_removed_panels_synth_can_be_collected(window, fake, state_dir):
    import gc
    import weakref

    synth = kiln.Synth()
    panel = SynthPanel(synth, model="sfc60")
    sfc = MidiInput("SFC-60")
    panel.map(sfc)  # remembered: the frame hook too
    _cc(fake, 21, 127)
    panel.model = "sfc60"  # a rebuild
    panel["cutoff"].value = 2000.0
    panel.remove()  # the input stays open
    gone = weakref.ref(synth)
    del synth, panel
    _forget_beartype_memo()  # the type checker's memo, not Kiln's (see conftest)
    gc.collect()
    assert gone() is None  # nothing the panel made keeps it (or its slot)


# --- kiln-juno-match item 4: the Juno envelope's fader times ----------------------------


def test_the_adsr_faders_span_the_juno_times(window):
    # The pack (juno-60-numbers.md section 4): A 1 ms to 3 s, D and R 2 ms to 12 s,
    # exponential between (55 ms and 155 ms at mid-travel), within 10%.
    synth = kiln.Synth()
    panel = SynthPanel(synth, model="sfc60")
    assert synth.env_model == "juno"
    expected = {
        "filter_attack": (0.001, 0.055, 3.0),
        "filter_decay": (0.002, 0.155, 12.0),
        "filter_release": (0.002, 0.155, 12.0),
    }
    for name, times in expected.items():
        for position, seconds in zip((0.0, 0.5, 1.0), times, strict=True):
            panel[name].value = position
            assert getattr(synth, name) == pytest.approx(seconds, rel=0.1), (name, position)
    synth.filter_decay = 1.0
    panel.model = "sfc60"  # rebuilt: the fader reads the Synth back
    assert panel["filter_decay"].value == pytest.approx(np.log(500.0) / np.log(6000.0))
