"""kiln.midi: the parser, the input, its live state and delivery, with a fake backend.

No device is needed: ``FakeBackend`` stands in for python-rtmidi and injects bytes from
any thread, as RtMidi's callback thread would. The ``midi``-marked test at the end opens
real virtual ports (macOS, the midi extra) and is skipped unless asked for.
"""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import kiln
import kiln.testing
from kiln import _state, midi
from kiln._midi_fake import FakeBackend
from kiln.midi import MidiInput, MidiMessage, _Parser
from kiln.sound import _shared, offline

CAPTURE = Path(__file__).parent / "data" / "sfc60_capture.jsonl"


@pytest.fixture
def fake(monkeypatch):
    backend = FakeBackend(["SFC-60", "SFC-Mini V4", "IAC Driver Bus 1"], ["IAC Driver Bus 1"])
    monkeypatch.setattr(midi, "_backend", backend)
    yield backend
    midi._close_all()
    _state.inbox.clear()


class Recorder(kiln.App):
    def __init__(self):
        self.events = []

    def midi_received(self, message):
        self.events.append(("midi", message))

    def update(self):
        self.events.append(("update", None))


def feed(data, parser=None):
    return (parser or _Parser()).feed(data, 1.0)


# --- the parser


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ([0x90, 60, 127], dict(type="note_on", channel=1, note=60, value=1.0)),
        ([0x95, 61, 64], dict(type="note_on", channel=6, note=61, value=64 / 127)),
        ([0x80, 60, 10], dict(type="note_off", channel=1, note=60, value=10 / 127)),
        ([0x9F, 0, 0], dict(type="note_off", channel=16, note=0, value=0.0)),
        ([0xB0, 74, 127], dict(type="control_change", channel=1, control=74, value=1.0)),
        ([0xB3, 1, 0], dict(type="control_change", channel=4, control=1, value=0.0)),
        ([0xA0, 60, 127], dict(type="poly_aftertouch", channel=1, note=60, value=1.0)),
        ([0xD2, 127], dict(type="aftertouch", channel=3, value=1.0)),
        ([0xC0, 5], dict(type="program_change", channel=1, program=5, value=5 / 127)),
        ([0xE0, 0, 64], dict(type="pitch_bend", channel=1, value=0.0)),
        ([0xE0, 0, 0], dict(type="pitch_bend", channel=1, value=-1.0)),
        ([0xE0, 127, 127], dict(type="pitch_bend", channel=1, value=1.0)),
        ([0xF2, 1, 1], dict(type="song_position", position=129, value=129 / 16383)),
        ([0xF8], dict(type="clock")),
        ([0xFA], dict(type="start")),
        ([0xFB], dict(type="continue")),
        ([0xFC], dict(type="stop")),
        ([0xF0, 0x7E, 0x7F, 6, 1, 0xF7], dict(type="sysex")),
    ],
)
def test_parses_every_message_type(data, expected):
    (message,) = feed(data)
    assert isinstance(message, MidiMessage)
    for field, value in expected.items():
        assert getattr(message, field) == value, field
    assert message.raw == bytes(data)
    assert message.time == 1.0
    if message.type in ("clock", "start", "stop", "continue", "song_position", "sysex"):
        assert message.channel is None
    if message.type in ("clock", "start", "stop", "continue", "sysex"):
        assert message.value is None


def test_unused_fields_are_none():
    (message,) = feed([0x90, 60, 100])
    assert (message.control, message.program, message.position) == (None, None, None)
    (message,) = feed([0xB0, 7, 100])
    assert (message.note, message.program, message.position) == (None, None, None)


def test_running_status_and_bytes_in_pieces():
    parser = _Parser()
    messages = feed([0x90, 60, 100, 62, 100, 64], parser)
    assert [(m.type, m.note) for m in messages] == [("note_on", 60), ("note_on", 62)]
    messages = feed([90, 0x80, 60], parser)  # completes 64's velocity, then a new status
    assert [(m.type, m.note, m.raw) for m in messages] == [("note_on", 64, b"\x90\x40\x5a")]
    messages = feed([0], parser)
    assert [(m.type, m.note, m.raw) for m in messages] == [("note_off", 60, b"\x80\x3c\x00")]
    # Running status survives a different message in between only if it is the same status.
    messages = feed([0xB0, 1, 2, 3, 4], parser)
    assert [m.control for m in messages] == [1, 3]


def test_note_on_velocity_zero_is_note_off_in_running_status():
    messages = feed([0x90, 60, 100, 60, 0])
    assert [m.type for m in messages] == ["note_on", "note_off"]
    assert messages[1].raw == b"\x90\x3c\x00"


def test_realtime_bytes_interleave_without_breaking_a_message():
    messages = feed([0xB0, 74, 0xF8, 64, 0xF8])
    assert [m.type for m in messages] == ["clock", "control_change", "clock"]
    assert messages[1].control == 74 and messages[1].value == 64 / 127


def test_sysex_across_calls_and_interrupted():
    parser = _Parser()
    assert feed([0xF0, 1, 2], parser) == []
    (message,) = feed([3, 0xF7], parser)
    assert message.type == "sysex" and message.raw == bytes([0xF0, 1, 2, 3, 0xF7])
    # A status byte inside an unfinished sysex drops it and starts the new message.
    messages = feed([0xF0, 1, 2, 0x90, 60, 100], parser)
    assert [m.type for m in messages] == ["note_on"]
    # A closed sysex cancels running status: stray data bytes are dropped.
    feed([0xF0, 1, 0xF7], parser)
    assert feed([5, 6], parser) == []


def test_ignores_what_it_cannot_place():
    assert feed([0x40, 0x41]) == []  # data with no status
    assert feed([0xFE, 0xFF, 0xF6]) == []  # active sensing, reset, tune request
    assert feed([0xF1, 5, 0xF3, 4]) == []  # quarter frame, song select
    assert [m.type for m in feed([0xFE, 0x90, 60, 1])] == ["note_on"]


# --- the SFC-60 capture


def test_replays_the_sfc60_capture_as_cc_sweeps(fake):
    records = [json.loads(line) for line in CAPTURE.read_text().splitlines()]
    assert len(records) > 100
    with MidiInput("SFC-60") as controller:
        for record in records:
            fake.inject(bytes(record["bytes"]))
        kiln.testing.drain_calls()
    sweeps = {16: [], 17: []}
    expected = {16: [], 17: []}
    for record in records:
        status, *data = record["bytes"]
        if status == 0xB0 and data[0] in sweeps:
            expected[data[0]].append(data[1] / 127)
    assert expected[16] and expected[17]
    assert max(expected[16]) - min(expected[16]) > 0.5  # a real sweep
    assert controller.cc[16] == expected[16][-1]
    assert controller.cc[17] == expected[17][-1]
    del sweeps


def test_capture_messages_arrive_as_the_recorded_sweep(fake):
    records = [json.loads(line) for line in CAPTURE.read_text().splitlines()]
    app = Recorder()
    seen = []
    app.midi_received = lambda m: seen.append(m)
    kiln._state.app = app
    try:
        with MidiInput("SFC-60"):
            for record in records:
                fake.inject(bytes(record["bytes"]))
            kiln.testing.drain_calls()
    finally:
        kiln._state.app = None
    assert [bytes(m.raw) for m in seen] == [bytes(r["bytes"]) for r in records]
    cc16 = [m.value for m in seen if m.type == "control_change" and m.control == 16]
    cc17 = [m.value for m in seen if m.type == "control_change" and m.control == 17]
    assert cc16 and cc17 and max(cc16) - min(cc16) > 0.5
    assert all(m.channel == 1 for m in seen if m.type == "control_change")


# --- delivery and order


def test_messages_from_another_thread_arrive_in_order_on_the_main_thread(fake, monkeypatch):
    app = Recorder()
    monkeypatch.setattr(_state, "app", app)
    threads = set()
    app.midi_received = lambda m: (threads.add(threading.get_ident()), app.events.append(m))
    with MidiInput("SFC-60"):
        sender = threading.Thread(
            target=lambda: [fake.inject([0xB0, 1, i % 128]) for i in range(1000)]
        )
        sender.start()
        sender.join()
        assert app.events == []  # nothing runs off the main thread
        kiln.testing.drain_calls()
    assert [m.value for m in app.events] == [(i % 128) / 127 for i in range(1000)]
    assert threads == {threading.get_ident()}
    times = [m.time for m in app.events]
    assert times == sorted(times)


def test_live_state_is_updated_before_the_callback(fake, monkeypatch):
    app = Recorder()
    monkeypatch.setattr(_state, "app", app)
    with MidiInput("SFC-60") as keys:
        snapshots = []
        app.midi_received = lambda m: snapshots.append((m.type, keys.cc[74], dict(keys.notes)))
        fake.inject([0xB0, 74, 127])
        fake.inject([0x90, 60, 127])
        fake.inject([0x80, 60, 0])
        kiln.testing.drain_calls()
    assert snapshots == [
        ("control_change", 1.0, {}),
        ("note_on", 1.0, {60: 1.0}),
        ("note_off", 1.0, {}),
    ]


@pytest.mark.gpu
def test_arrives_before_update_in_the_frame_loop(fake):
    app = Recorder()
    app.setup = lambda: fake.inject([0xB0, 1, 10])  # queued before the first frame

    def update():
        app.events.append(("update", None))
        fake.inject([0xB0, 1, len(app.events)])  # arrives in the next frame, before its update

    app.update = update
    with MidiInput("SFC-60") as keys:  # opened before the run: closed at its end
        kiln.testing.render_frames(app, frames=3)
    assert [kind for kind, _ in app.events] == ["midi", "update"] * 3
    assert keys.closed


# --- live state


def test_live_state(fake):
    with MidiInput("SFC-60") as keys:
        assert keys.cc[74] == 0.0 and keys.notes == {} and keys.bend == 0.0
        for data in ([0xB0, 74, 127], [0xB5, 74, 0], [0x90, 60, 100], [0x91, 64, 50], [0xE0, 0, 0]):
            fake.inject(data)
        assert keys.cc[74] == 0.0 and keys.notes == {}  # nothing before the main thread's turn
        kiln.testing.drain_calls()
        assert keys.cc[74] == 0.0  # the last write, channel 6
        assert keys.notes == {60: 100 / 127, 64: 50 / 127}
        assert keys.bend == -1.0
        fake.inject([0x80, 60, 0])
        fake.inject([0x91, 64, 0])  # note-on velocity 0 releases
        fake.inject([0xE0, 0, 64])
        kiln.testing.drain_calls()
        assert keys.notes == {} and keys.bend == 0.0
        fake.inject([0x90, 70, 90])
        fake.inject([0xB0, 123, 0])  # all notes off
        kiln.testing.drain_calls()
        assert keys.notes == {}


def test_live_notes_are_per_channel_and_the_pitch_view_is_the_loudest(fake):
    with MidiInput("SFC-60") as keys:
        for data in ([0x90, 60, 40], [0x91, 60, 100], [0x91, 64, 20]):
            fake.inject(data)
        kiln.testing.drain_calls()
        assert keys.notes == {60: 100 / 127, 64: 20 / 127}  # the loudest holder's velocity
        fake.inject([0x81, 60, 0])  # channel 2 lets go; channel 1 still holds 60
        kiln.testing.drain_calls()
        assert keys.notes == {60: 40 / 127, 64: 20 / 127}
        fake.inject([0xB1, 123, 0])  # channel 2 all notes off: channel 1's 60 stays
        kiln.testing.drain_calls()
        assert keys.notes == {60: 40 / 127}
        fake.inject([0x91, 61, 50])
        fake.inject([0xB0, 120, 0])  # channel 1 all sound off: channel 2's 61 stays
        kiln.testing.drain_calls()
        assert keys.notes == {61: 50 / 127}


def test_an_oversized_sysex_is_dropped_counted_and_parsing_resumes():
    parser = _Parser()
    before = midi.sysex_dropped
    assert feed([0xF0], parser) == []
    big = bytes([1]) * midi.SYSEX_MAX
    assert feed(big, parser) == []
    assert feed([2, 3, 0xF7], parser) == []  # the end of the dropped message
    assert midi.sysex_dropped == before + 1
    messages = feed([0x90, 60, 100, 0xF0, 1, 0xF7], parser)  # parsing carries on
    assert [m.type for m in messages] == ["note_on", "sysex"]
    (kept,) = feed([0xF0, *([1] * (midi.SYSEX_MAX - 2)), 0xF7], parser)  # exactly the limit
    assert len(kept.raw) == midi.SYSEX_MAX


# --- opening, errors


def test_lists_ports(fake):
    assert kiln.midi.inputs() == ["SFC-60", "SFC-Mini V4", "IAC Driver Bus 1"]
    assert kiln.midi.outputs() == ["IAC Driver Bus 1"]


def test_open_by_part_of_the_name(fake):
    with MidiInput("sfc-mini") as keys:
        assert keys.name == "SFC-Mini V4"
        assert fake.ports[0].index == 1
        assert "SFC-Mini V4" in repr(keys)
    with MidiInput("IAC") as keys:
        assert keys.name == "IAC Driver Bus 1"


def test_unknown_name_lists_the_ports(fake):
    with pytest.raises(ValueError) as error:
        MidiInput("Nope")
    message = str(error.value)
    assert "'Nope'" in message and "'SFC-60'" in message and "'IAC Driver Bus 1'" in message
    assert fake.ports == []


def test_ambiguous_name_says_which(fake):
    with pytest.raises(ValueError, match="more than one") as error:
        MidiInput("SFC")
    assert "'SFC-60'" in str(error.value) and "'SFC-Mini V4'" in str(error.value)


def test_exact_name_wins_over_a_longer_one(monkeypatch):
    backend = FakeBackend(["SFC", "SFC-60"])
    monkeypatch.setattr(midi, "_backend", backend)
    with MidiInput("SFC") as keys:
        assert keys.name == "SFC"


def test_no_ports_says_so(monkeypatch):
    monkeypatch.setattr(midi, "_backend", FakeBackend([]))
    with pytest.raises(ValueError, match="none found"):
        MidiInput("anything")


def test_missing_extra_names_the_install(monkeypatch):
    # A test that imported docs/_render.py earlier in the run leaves the fake backend asked for.
    monkeypatch.delenv("KILN_MIDI_BACKEND", raising=False)
    monkeypatch.setattr(midi, "_backend", None)
    monkeypatch.setitem(sys.modules, "rtmidi", None)  # makes `import rtmidi` fail
    for call in (midi.inputs, midi.outputs, lambda: MidiInput("SFC")):
        with pytest.raises(ImportError, match=r'pip install "kiln-gl\[midi\]"'):
            call()


def test_import_kiln_does_not_load_rtmidi():
    code = (
        "import sys, kiln\n"
        "kiln.MidiInput, kiln.MidiMessage, kiln.midi\n"
        "assert 'rtmidi' not in sys.modules\n"
        "assert 'MidiInput' not in kiln.__all__ and 'MidiInput' in dir(kiln)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


# --- cleanup


def test_close_stops_the_port_and_drops_queued_messages(fake, monkeypatch):
    app = Recorder()
    monkeypatch.setattr(_state, "app", app)
    keys = MidiInput("SFC-60")
    fake.inject([0xB0, 1, 1])
    keys.close()
    assert keys.closed and fake.ports[0].closed
    fake.inject([0xB0, 1, 2])  # after the close: the callback is gone
    kiln.testing.drain_calls()
    assert app.events == [] and keys.cc[1] == 0.0
    keys.close()  # twice is fine


def test_app_end_closes_every_open_input(fake):
    a, b = MidiInput("SFC-60"), MidiInput("IAC")
    _state.run_reset_hooks()  # what the end of a run does
    assert a.closed and b.closed
    assert all(port.closed for port in fake.ports)
    assert midi._open == set()


def test_close_all_closes_every_port_when_one_close_raises(fake, monkeypatch):
    a, b = MidiInput("SFC-60"), MidiInput("IAC")

    def refuse():
        raise OSError("the device went away")

    monkeypatch.setattr(fake.ports[0], "close", refuse)
    midi._mailbox.append((a, None))  # a message not yet delivered
    monkeypatch.setattr(midi, "_pending", True)
    with pytest.warns(RuntimeWarning, match="SFC-60"):
        midi._close_all()
    assert a.closed and b.closed and fake.ports[1].closed
    assert midi._open == set() and not midi._mailbox and not midi._pending


@pytest.mark.gpu
def test_a_run_closes_the_inputs_it_ends_with(fake):
    app = Recorder()
    opened = []
    app.setup = lambda: opened.append(MidiInput("SFC-60"))
    kiln.testing.render_frames(app, frames=2)
    assert opened[0].closed and fake.ports[0].closed


# --- real ports


@pytest.mark.midi
def test_virtual_port_loopback_round_trips_in_order(monkeypatch):
    rtmidi = pytest.importorskip("rtmidi")
    monkeypatch.setattr(midi, "_backend", None)  # the real backend
    out = rtmidi.MidiOut()
    out.open_virtual_port("KilnMidiTest")
    try:
        with MidiInput("KilnMidiTest") as keys:
            assert keys.name.endswith("KilnMidiTest")
            for i in range(200):
                out.send_message([0xB0, 1, i % 128] if i % 2 == 0 else [0x90, i % 128, 100])
            received = []
            app = Recorder()
            monkeypatch.setattr(_state, "app", app)
            app.midi_received = received.append
            deadline = threading.Event()
            for _ in range(200):
                kiln.testing.drain_calls()
                if len(received) >= 200:
                    break
                deadline.wait(0.01)
            assert len(received) == 200
            for i, message in enumerate(received):
                if i % 2 == 0:
                    assert (message.type, message.control, message.value) == (
                        "control_change",
                        1,
                        (i % 128) / 127,
                    )
                else:
                    assert (message.type, message.note) == ("note_on", i % 128)
        assert keys.closed
    finally:
        out.close_port()
        del out


# --- the mailbox's bound


def test_messages_with_nothing_draining_them_stay_bounded(fake):
    dropped = midi.dropped
    with MidiInput("SFC-60") as keys:
        for i in range(3000):
            fake.inject([0xB0, 1, i % 128])
        assert len(midi._mailbox) == midi.MAILBOX
        assert midi.dropped - dropped == 3000 - midi.MAILBOX
        assert len(_state.inbox) == 1  # one drain waits, however many messages do
        seen = []
        keys._listen("test", seen.append, thread=False)
        kiln.testing.drain_calls()
    assert [m.value for m in seen] == [(i % 128) / 127 for i in range(3000 - midi.MAILBOX, 3000)]
    assert len(midi._mailbox) == 0


def test_a_thread_listener_error_is_raised_on_the_main_thread(fake):
    def fails(message):
        raise RuntimeError("boom")

    with MidiInput("SFC-60") as keys:
        keys._listen("test", fails, thread=True)
        fake.inject([0xB0, 1, 2])  # no error here, on the backend's thread
        with pytest.raises(RuntimeError, match="boom"):
            kiln.testing.drain_calls()


# --- Synth.play and Synth.map


def _sine_synth(**settings):
    synth = kiln.Synth(polyphony=4)
    synth.osc1_wave = "sine"
    synth.osc2_level = 0.0
    synth.drift = 0.0
    synth.cutoff = 20000.0
    synth.drive = 0.0
    for name, value in settings.items():
        setattr(synth, name, value)
    return synth


def _frequency(audio, seconds):
    mono = audio[:, 0].astype(np.float64)
    crossings = np.count_nonzero((mono[:-1] < 0) & (mono[1:] >= 0))
    return crossings / seconds


def test_play_sounds_as_note_on_calls_at_those_times(fake):
    synth = kiln.Synth(polyphony=4)
    steps = [  # (MIDI bytes, then seconds rendered)
        ([0x90, 60, 100], 0.1),
        ([0x90, 64, 80], 0.05),
        ([0x91, 67, 127], 0.05),  # channel 2: not played
        ([0x80, 60, 0], 0.1),
        ([0x90, 72, 127], 0.1),
        ([0x90, 64, 0], 0.05),  # note-on velocity 0 releases
        ([0xB0, 123, 0], 0.3),  # all notes off
    ]
    with MidiInput("SFC-60") as keys:
        synth.play(keys, channel=1)
        offline._reset()
        played = []
        for data, seconds in steps:
            sender = threading.Thread(target=fake.inject, args=(data,))  # the MIDI thread
            sender.start()
            sender.join()
            played.append(offline.render(seconds))  # no drain: the notes went straight in
    offline._reset()
    called = []

    def freq(note):
        return 440.0 * 2.0 ** ((note - 69) / 12)

    for call, (_, seconds) in zip(
        [
            lambda: synth.note_on(freq(60), 100 / 127),
            lambda: synth.note_on(freq(64), 80 / 127),
            lambda: None,
            lambda: synth.note_off(freq(60)),
            lambda: synth.note_on(freq(72), 1.0),
            lambda: synth.note_off(freq(64)),
            lambda: synth.note_off(),
        ],
        steps,
        strict=True,
    ):
        call()
        called.append(offline.render(seconds))
    played, called = np.concatenate(played), np.concatenate(called)
    assert np.abs(played).max() > 0.01
    np.testing.assert_array_equal(played, called)


def test_play_channel_none_plays_every_channel_and_checks_arguments(fake):
    synth = _sine_synth()
    with MidiInput("SFC-60") as keys:
        synth.play(keys, channel=None)
        offline._reset()
        fake.inject([0x9F, 69, 127])  # channel 16
        assert np.abs(offline.render(0.1)).max() > 0.01
        fake.inject([0x8F, 69, 0])
        with pytest.raises(ValueError, match="channel"):
            synth.play(keys, channel=0)
        with pytest.raises(ValueError, match="bend_range"):
            synth.play(keys, bend_range=49)


def test_all_notes_off_releases_only_the_notes_of_its_channel(fake):
    synth = _sine_synth()
    with MidiInput("SFC-60") as keys:
        synth.play(keys, channel=None)
        offline._reset()
        fake.inject([0x90, 69, 127])  # channel 1, 440 Hz
        fake.inject([0x91, 60, 127])  # channel 2, 261.6 Hz
        offline.render(0.1)
        fake.inject([0xB0, 123, 0])  # all notes off, channel 1
        offline.render(3.0)  # past the release
        assert _frequency(offline.render(1.0), 1.0) == pytest.approx(261.6, abs=3.0)


def test_all_notes_off_leaves_the_notes_the_sketch_started(fake):
    synth = _sine_synth()
    with MidiInput("SFC-60") as keys:
        synth.play(keys, channel=None)
        offline._reset()
        synth.note_on(440.0, 1.0)  # not the input's
        offline.render(0.1)
        fake.inject([0xB0, 123, 0])
        offline.render(3.0)
        assert np.abs(offline.render(0.2)).max() > 0.01
        synth.note_off(440.0)


@pytest.mark.parametrize("bend_range", [2.0, 12.0])
def test_pitch_bend_moves_the_pitch_by_the_range(fake, bend_range):
    synth = _sine_synth()
    with MidiInput("SFC-60") as keys:
        synth.play(keys, bend_range=bend_range)
        offline._reset()
        fake.inject([0x90, 69, 127])  # A4, 440 Hz
        offline.render(0.1)
        assert _frequency(offline.render(1.0), 1.0) == pytest.approx(440.0, abs=2.0)
        fake.inject([0xE0, 127, 127])  # bent all the way up
        offline.render(0.05)  # the 5 ms glide
        up = 440.0 * 2.0 ** (bend_range / 12)
        assert _frequency(offline.render(1.0), 1.0) == pytest.approx(up, abs=2.0)
        fake.inject([0xE0, 0, 0])  # all the way down
        offline.render(0.05)
        down = 440.0 * 2.0 ** (-bend_range / 12)
        assert _frequency(offline.render(1.0), 1.0) == pytest.approx(down, abs=2.0)
        fake.inject([0x80, 69, 0])
        fake.inject([0x90, 57, 127])  # a note struck while bent starts bent: A3 down
        offline.render(0.003)
        bent = 220.0 * 2.0 ** (-bend_range / 12)
        assert _frequency(offline.render(1.0), 1.0) == pytest.approx(bent, abs=2.0)
        fake.inject([0x80, 57, 0])


def test_a_controller_sweep_moves_cutoff_across_its_range(fake):
    synth = kiln.Synth()
    with MidiInput("SFC-60") as keys:
        synth.map(keys, {74: "cutoff", 71: "resonance", 70: "filter_type"})
        values = []
        for v in range(128):
            fake.inject([0xB0, 74, v])
            kiln.testing.drain_calls()
            values.append(synth.cutoff)
        assert values[0] == pytest.approx(20.0) and values[-1] == pytest.approx(20000.0)
        assert values == sorted(values) and len(set(values)) == 128
        assert values[64] == pytest.approx(20.0 * 1000.0 ** (64 / 127))  # even in octaves
        # A choice steps evenly through its options: byte b picks int(b / 127 * n), the
        # last option at 127 (as map does), so the expectations follow the choice list.
        options = synth._bound_options("filter_type")
        n = len(options)

        def option(byte):
            return options[min(int(byte / 127 * n), n - 1)]

        fake.inject([0xB3, 71, 127])  # any channel
        fake.inject([0xB0, 70, 0])
        kiln.testing.drain_calls()
        assert synth.resonance == 1.0 and synth.filter_type == options[0]
        fake.inject([0xB0, 71, 32])
        fake.inject([0xB0, 70, 127])
        kiln.testing.drain_calls()
        assert synth.resonance == pytest.approx(32 / 127) and synth.filter_type == options[-1]
        fake.inject([0xB0, 70, 40])
        kiln.testing.drain_calls()
        assert synth.filter_type == option(40) and option(40) not in (options[0], options[-1])
        with pytest.raises(ValueError, match="no control"):
            synth.map(keys, {1: "nope"})
        with pytest.raises(ValueError, match="0 to 127"):
            synth.map(keys, {128: "cutoff"})


def test_map_learns_the_next_controller_for_a_setting(fake):
    synth = kiln.Synth()
    with MidiInput("SFC-60") as keys:
        synth.map(keys, "cutoff")
        fake.inject([0xB0, 16, 127])
        kiln.testing.drain_calls()
        assert synth.cutoff == pytest.approx(20000.0)
        fake.inject([0xB0, 17, 0])  # another knob: not learned
        fake.inject([0xB0, 16, 0])
        kiln.testing.drain_calls()
        assert synth.cutoff == pytest.approx(20.0)


def test_map_with_no_setting_pairs_the_next_setting_and_controller(fake):
    synth = kiln.Synth()
    with MidiInput("SFC-60") as keys:
        synth.map(keys)
        synth.resonance = 0.3  # the setting touched (code, or a bound Gui control)
        fake.inject([0xB0, 17, 127])  # then the knob turned
        kiln.testing.drain_calls()
        assert synth.resonance == 1.0
        synth.map(keys)
        fake.inject([0xB0, 18, 0])  # the knob first, this time
        kiln.testing.drain_calls()
        synth.attack = 1.0
        fake.inject([0xB0, 18, 127])
        kiln.testing.drain_calls()
        assert synth.attack == 20.0
        synth.cutoff = 500.0  # learning has ended: no pairing
        fake.inject([0xB0, 19, 127])
        kiln.testing.drain_calls()
        assert synth.cutoff == 500.0 and synth.resonance == 1.0 and synth.attack == 20.0


# --- output


def test_output_sends_exact_bytes(fake):
    with kiln.MidiOutput("IAC") as out:
        assert out.name == "IAC Driver Bus 1" and "IAC" in repr(out)
        out.note_on(60, 0.8)
        out.note_on(61, velocity=1.0, channel=16)
        out.note_off(60)
        out.note_off(61, velocity=0.5, channel=2)
        out.control_change(74, 0.5)
        out.control_change(1, 2.0, channel=3)  # clamped
        out.pitch_bend(0.0)
        out.pitch_bend(-1.0)
        out.pitch_bend(1.0, channel=10)
        out.pitch_bend(0.25)
        out.program_change(5)
        out.program_change(127, channel=16)
        out.all_notes_off(channel=4)
    sent = fake.out_ports[0].sent
    assert sent == [
        bytes([0x90, 60, 102]),
        bytes([0x9F, 61, 127]),
        bytes([0x80, 60, 0]),
        bytes([0x81, 61, 64]),
        bytes([0xB0, 74, 64]),
        bytes([0xB2, 1, 127]),
        bytes([0xE0, 0, 64]),
        bytes([0xE0, 0, 0]),
        bytes([0xE9, 127, 127]),
        bytes([0xE0, (8192 + 2048) & 0x7F, (8192 + 2048) >> 7]),
        bytes([0xC0, 5]),
        bytes([0xCF, 127]),
        bytes([0xB3, 123, 0]),
    ]
    assert fake.out_ports[0].closed
    # What the output sends, an input parses back to the same values.
    parser = _Parser()
    values = [m.value for data in sent for m in parser.feed(data, 0.0)]
    assert values[:2] == [102 / 127, 1.0] and values[6:10] == [0.0, -1.0, 1.0, 2048 / 8191]


def test_all_notes_off_on_every_channel_and_argument_errors(fake):
    with kiln.MidiOutput("IAC") as out:
        out.all_notes_off()
        assert fake.out_ports[0].sent == [bytes([0xB0 | c, 123, 0]) for c in range(16)]
        for call in (
            lambda: out.note_on(128),
            lambda: out.note_on(60, channel=0),
            lambda: out.note_on(60, channel=17),
            lambda: out.control_change(-1, 0.5),
            lambda: out.program_change(128),
        ):
            with pytest.raises(ValueError):
                call()
    with pytest.raises(RuntimeError, match="closed"):
        out.note_on(60)
    out.close()  # twice is fine


def test_virtual_output_and_app_end_closes_it(fake):
    out = kiln.MidiOutput.virtual("Kiln")
    assert out.name == "Kiln" and fake.out_ports[0].name == "Kiln"
    out.control_change(1, 1.0)
    _state.run_reset_hooks()
    assert out.closed and fake.out_ports[0].closed
    with pytest.raises(ValueError, match="no MIDI output"):
        kiln.MidiOutput("SFC-60")  # an input, not an output


def test_output_sends_whole_messages_from_many_threads(fake):
    with kiln.MidiOutput("IAC") as out:

        def send(channel):
            for i in range(500):
                out.control_change(i % 128, 0.5, channel=channel)

        threads = [threading.Thread(target=send, args=(c,)) for c in range(1, 9)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    sent = fake.out_ports[0].sent
    assert len(sent) == 8 * 500 and all(len(data) == 3 for data in sent)
    for channel in range(8):
        mine = [data[1] for data in sent if data[0] == 0xB0 | channel]
        assert mine == [i % 128 for i in range(500)]  # each thread's in its order


@pytest.mark.midi
def test_output_virtual_port_loopback_round_trips_1000_in_order(monkeypatch):
    pytest.importorskip("rtmidi")
    monkeypatch.setattr(midi, "_backend", None)  # the real backend
    arrived = []
    with kiln.MidiOutput.virtual("KilnOutTest") as out, MidiInput("KilnOutTest") as keys:
        keys._listen("test", lambda m: arrived.append((time.perf_counter(), m)), thread=True)
        sent_at = []
        for i in range(1000):
            sent_at.append(time.perf_counter())
            if i % 3 == 0:
                out.note_on(i % 128, ((i * 7) % 127 + 1) / 127, channel=i % 16 + 1)
            elif i % 3 == 1:
                out.control_change(i % 128, ((i * 5) % 128) / 127, channel=i % 16 + 1)
            else:
                out.pitch_bend((i % 200) / 100 - 1)
            time.sleep(0.0005)
        deadline = time.perf_counter() + 2.0
        while len(arrived) < 1000 and time.perf_counter() < deadline:
            time.sleep(0.01)
    assert len(arrived) == 1000
    for i, (_, message) in enumerate(arrived):
        if i % 3 == 0:
            assert (message.type, message.note, message.channel) == ("note_on", i % 128, i % 16 + 1)
            assert message.value == ((i * 7) % 127 + 1) / 127
        elif i % 3 == 1:
            assert (message.type, message.control) == ("control_change", i % 128)
            assert message.value == ((i * 5) % 128) / 127
        else:
            assert message.type == "pitch_bend"
            assert message.value == pytest.approx((i % 200) / 100 - 1, abs=1 / 8191)
    latency = np.array([t - s for (t, _), s in zip(arrived, sent_at, strict=True)]) * 1000
    print(
        f"\nloopback latency over 1000 messages: median {np.median(latency):.3f} ms, "
        f"p99 {np.percentile(latency, 99):.3f} ms, max {latency.max():.3f} ms"
    )
    assert np.percentile(latency, 99) < 5.0


# --- clock


def _pulses(clock, times):
    for t in times:
        clock._follow(MidiMessage("clock", b"\xf8", t))


def test_following_a_jittered_122_bpm_clock_reads_122(fake):
    rng = np.random.default_rng(7)
    period = 60.0 / (122 * 24)
    times = np.arange(24 * 20) * period + rng.normal(0.0, 0.001, 24 * 20)  # 1 ms jitter
    with MidiInput("SFC-60") as keys:
        clock = kiln.MidiClock(keys)
        assert not clock.leading and clock.bpm == 0.0
        readings = []
        for t in times:
            _pulses(clock, [t])
            readings.append(clock.bpm)
    assert all(abs(b - 122) < 0.5 for b in readings[48:]), max(abs(np.array(readings[48:]) - 122))
    with pytest.raises(AttributeError):
        clock.bpm = 100


def test_following_clock_counts_beats_with_the_transport(fake):
    period = 60.0 / (120 * 24)
    with MidiInput("SFC-60") as keys:
        clock = kiln.MidiClock(keys)
        fake.inject([0xF8] * 10)  # pulses before a start: no beats
        assert clock.beat == 0.0 and not clock.playing
        clock._follow(MidiMessage("start", b"\xfa", 0.0))
        assert clock.playing and clock.beat == 0.0
        _pulses(clock, [i * period for i in range(49)])  # beat 0's pulse, then 2 beats more
        assert clock.bpm == pytest.approx(120.0)
        assert 2.0 <= clock.beat <= 2.0 + 1 / 24
        clock._follow(MidiMessage("stop", b"\xfc", 1.0))
        held = clock.beat
        assert held == 2.0 and not clock.playing and clock.phase == 0.0
        _pulses(clock, [1.0 + i * period for i in range(1, 30)])  # stopped: still pulsing
        assert clock.beat == held
        clock._follow(MidiMessage("song_position", b"\xf2\x10\x00", 2.0, position=16))
        clock._follow(MidiMessage("continue", b"\xfb", 2.0))
        _pulses(clock, [2.0 + period])  # the first pulse after it lands on sixteenth 16
        assert 4.0 <= clock.beat <= 4.0 + 1 / 24  # (the pulse's time is made up: up to a pulse on)
        for data in ([0xFC], [0xFA], [0xF8]):  # the same, through the input's thread
            fake.inject(data)
        assert clock.playing and 0.0 <= clock.beat <= 1 / 24
        with pytest.raises(RuntimeError, match="following"):
            clock.start()
        clock.close()
        fake.inject([0xF8])
        assert clock.closed and clock.beat <= 1 / 24


def test_leading_clock_sends_pulses_and_transport(fake):
    with kiln.MidiOutput("IAC") as out:
        clock = kiln.MidiClock(out, bpm=600)  # a pulse every 4.2 ms
        assert clock.leading and "leading" in repr(clock)
        time.sleep(0.1)
        began = time.perf_counter()
        clock.start()
        time.sleep(0.25)
        clock.stop()
        played = time.perf_counter() - began  # a busy machine sleeps longer than asked
        time.sleep(0.05)
        beat = clock.beat
        clock.seek(8)
        clock.resume()
        time.sleep(0.05)
        clock.bpm = 300
        time.sleep(0.1)
        clock.close()
        sent = list(fake.out_ports[0].sent)
        time.sleep(0.02)
        assert fake.out_ports[0].sent == sent  # closed: no more pulses
    kinds = [data[0] for data in sent]
    assert kinds.count(0xFA) == 1 and kinds.count(0xFC) == 1 and kinds.count(0xFB) == 1
    assert sent[kinds.index(0xFB) - 1] == bytes([0xF2, 32, 0])  # 8 beats: sixteenth 32
    assert set(kinds) == {0xF8, 0xFA, 0xFC, 0xF2, 0xFB}
    pulses_playing = kinds[kinds.index(0xFA) : kinds.index(0xFC)].count(0xF8)
    assert played / (60 / 600 / 24) * 0.8 < pulses_playing < played / (60 / 600 / 24) * 1.2
    assert beat == pytest.approx((pulses_playing - 1) / 24, abs=2 / 24)
    with pytest.raises(ValueError):
        kiln.MidiClock(kiln.MidiOutput.virtual("x"), bpm=10)


def test_app_end_stops_a_leading_clock(fake):
    clock = kiln.MidiClock(kiln.MidiOutput("IAC"), bpm=300)
    time.sleep(0.02)
    _state.run_reset_hooks()
    assert clock.closed and not clock._thread.is_alive()


@pytest.mark.midi
def test_leading_clock_on_the_loopback_is_steady(monkeypatch):
    pytest.importorskip("rtmidi")
    monkeypatch.setattr(midi, "_backend", None)  # the real backend
    arrived = []
    with kiln.MidiOutput.virtual("KilnClockTest") as out, MidiInput("KilnClockTest") as keys:
        keys._listen("test", lambda m: arrived.append((time.perf_counter(), m.type)), thread=True)
        follower = kiln.MidiClock(keys)
        sent = []
        send = out._send

        def timed_send(data):  # when the clock's thread sent each pulse
            send(data)
            if data == b"\xf8":
                sent.append(time.perf_counter())

        monkeypatch.setattr(out, "_send", timed_send)
        clock = kiln.MidiClock(out, bpm=122)
        time.sleep(0.5)
        clock.start()
        time.sleep(10.0)
        clock.stop()
        time.sleep(0.1)
        followed = follower.bpm
        clock.close()
    pulses = [t for t, kind in arrived if kind == "clock"]
    start = next(t for t, kind in arrived if kind == "start")
    during = np.array([t for t in pulses if start < t <= start + 10.0])
    period = 60.0 / (122 * 24)
    intervals = np.diff(np.array(pulses)) * 1000
    error = np.abs(intervals - period * 1000)  # as received: the clock and the delivery
    sent_error = np.abs(np.diff(np.array(sent)) * 1000 - period * 1000)  # the clock alone
    load = os.getloadavg()[0]
    print(
        f"\nleading 122 BPM for 10 s: {len(during)} pulses (24 ppqn: {10 / period:.1f}), "
        f"interval {np.mean(intervals):.4f} ms (ideal {period * 1000:.4f}); jitter sent: "
        f"p99 {np.percentile(sent_error, 99):.3f} ms, max {sent_error.max():.3f} ms; "
        f"received: median {np.median(error):.3f} ms, p99 {np.percentile(error, 99):.3f} ms, "
        f"max {error.max():.3f} ms; followed {followed:.3f} BPM; load {load:.1f}"
    )
    assert abs(len(during) - 10 / period) <= 1
    assert np.percentile(sent_error, 99) <= 1.0 and sent_error.max() <= 3.0
    # Received, CoreMIDI's delivery to Python adds its own rare spikes (about 1 ms, the
    # spike's loopback max 1.3 ms): the bound holds for 99% of the pulses.
    assert np.percentile(error, 99) <= 1.0
    assert followed == pytest.approx(122, abs=0.1)


def test_map_tapers_times_and_learn_keeps_a_fixed_name(fake):
    synth = kiln.Synth()
    with MidiInput("SFC-60") as keys:
        synth.map(keys, {16: "attack", 17: "detune"})
        fake.inject([0xB0, 16, 16])
        fake.inject([0xB0, 17, 64])
        kiln.testing.drain_calls()
        assert synth.attack < 0.05 and abs(synth.detune) < 1.0
        synth.map(keys, "resonance")
        synth.cutoff = 500.0  # a write while learning a named setting doesn't change it
        fake.inject([0xB0, 18, 127])
        kiln.testing.drain_calls()
        assert synth.resonance == 1.0 and synth.cutoff == 500.0


def test_reset_controllers_and_app_end_zero_the_bend(fake):
    synth = kiln.Synth()
    bend = _shared.param(synth._slot, _shared.P_CTRL + _shared.A_BEND)
    with MidiInput("SFC-60") as keys:
        synth.play(keys)
        fake.inject([0xE0, 127, 127])
        assert _shared.block[bend] == 2.0
        fake.inject([0xB0, 121, 0])
        assert _shared.block[bend] == 0.0
        fake.inject([0xE0, 127, 127])
    _state.run_reset_hooks()
    assert _shared.block[bend] == 0.0


def test_closing_the_input_releases_its_notes_and_zeroes_the_bend(fake):
    synth = _sine_synth()
    bend = _shared.param(synth._slot, _shared.P_CTRL + _shared.A_BEND)
    keys = MidiInput("SFC-60")
    synth.play(keys)
    offline._reset()
    fake.inject([0x90, 60, 127])
    fake.inject([0x90, 64, 127])
    fake.inject([0xE0, 127, 127])
    assert np.abs(offline.render(0.1)).max() > 0.01
    assert _shared.block[bend] == 2.0
    keys.close()
    assert _shared.block[bend] == 0.0 and synth._midi_played == {}
    offline.render(0.5)  # the release
    assert np.abs(offline.render(0.1)).max() < 1e-4


def test_a_second_play_carries_held_notes_and_rescales_the_bend(fake):
    synth = _sine_synth()
    bend = _shared.param(synth._slot, _shared.P_CTRL + _shared.A_BEND)
    with MidiInput("SFC-60") as keys:
        synth.play(keys)
        offline._reset()
        fake.inject([0x90, 60, 127])
        fake.inject([0xE0, 0, 0])  # all the way down
        offline.render(0.1)
        assert _shared.block[bend] == -2.0
        synth.play(keys, bend_range=12)
        assert _shared.block[bend] == -12.0
        assert np.abs(offline.render(0.1)).max() > 0.01  # still sounding
        fake.inject([0x80, 60, 0])  # its key still releases it
        offline.render(0.5)
        assert np.abs(offline.render(0.1)).max() < 1e-4


# --- Ports that go away and come back --------------------------------------------------------


@pytest.fixture
def look(monkeypatch):
    """Looks at the ports now, however long ago the last look was."""
    monkeypatch.setattr(midi, "LOOK_EVERY", 0.0)
    return midi._watch


def test_an_input_that_comes_back_is_heard_again(fake, look, monkeypatch, capsys):
    app = Recorder()
    monkeypatch.setattr(_state, "app", app)
    with kiln.MidiInput("SFC-60") as keys:
        fake.inject([0x90, 60, 100])
        fake.inject([0x91, 64, 100])
        fake.inject([0xB1, 64, 127])
        kiln.testing.drain_calls()
        assert keys.notes and keys.cc[64] == 1

        fake._inputs.remove("SFC-60")
        look()
        look()
        kiln.testing.drain_calls()
        assert keys.notes == {} and keys.cc[64] == 0  # nothing is left sounding
        assert not keys.closed

        fake._inputs.insert(0, "Another")  # it comes back at another place in the list
        fake._inputs.append("SFC-60")
        look()
        look()
        assert [port.closed for port in fake.ports] == [True, False]
        assert fake.ports[1].index == fake._inputs.index("SFC-60")
        fake.inject([0x90, 62, 100], index=1)
        kiln.testing.drain_calls()
        assert list(keys.notes) == [62]
    err = capsys.readouterr().err
    assert err.count("went away") == 1 and err.count("is back") == 1


def test_a_port_listed_before_it_opens_is_tried_again(fake, look, monkeypatch):
    with kiln.MidiInput("SFC-60") as keys:
        fake._inputs.remove("SFC-60")
        look()
        fake._inputs.append("SFC-60")
        opener, keys._opener = keys._opener, lambda *args: 1 / 0
        look()
        assert keys._away
        keys._opener = opener
        look()
        assert not keys._away and len(fake.ports) == 2


def test_an_output_that_comes_back_sends_again(fake, look):
    with kiln.MidiOutput("IAC Driver Bus 1") as out, kiln.MidiOutput.virtual("Mine") as mine:
        fake._outputs.remove("IAC Driver Bus 1")
        look()
        out.note_on(60)  # lost, and no error
        fake._outputs.append("IAC Driver Bus 1")
        look()
        out.note_on(62)
        assert fake.out_ports[-1].sent == [bytes((0x90, 62, 127))]
        mine.note_on(64)
        assert not mine._port.closed and len(fake.out_ports) == 3


def test_the_ports_are_watched_only_while_one_is_open(fake):
    keys = kiln.MidiInput("SFC-60")
    assert midi._watch in _state.frame_hooks
    _state.run_reset_hooks()
    assert keys.closed and midi._watch not in _state.frame_hooks
