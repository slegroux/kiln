"""The Kiln Tap device builder (``devices/kiln_tap/build.py``): what it writes is what Live loads.

The device itself runs in Live (Max for Live), so these tests check the file: the container, the
patcher inside it, and that the committed ``Kiln Tap.amxd`` is what the builder makes today.
"""

import importlib.util
import re
from pathlib import Path

import pytest

DEVICE = Path(__file__).resolve().parent.parent / "devices" / "kiln_tap"
spec = importlib.util.spec_from_file_location("kiln_tap_build", DEVICE / "build.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


@pytest.fixture(scope="module")
def patcher():
    return build.read_amxd(build.build())["patcher"]


def texts(patcher):
    return {box["box"]["id"]: box["box"]["text"] for box in patcher["boxes"]}


def test_the_committed_device_is_what_the_builder_writes():
    assert (DEVICE / "Kiln Tap.amxd").read_bytes() == build.build()


def test_the_container_is_an_audio_effect_with_a_patcher(patcher):
    blob = build.build()
    assert blob[:4] == b"ampf" and blob[8:12] == b"aaaa"
    assert blob[-1] == 0  # the patcher JSON ends in a NUL
    assert patcher["classnamespace"] == "box"


def test_the_audio_passes_through_and_feeds_24_log_spaced_bands(patcher):
    named = texts(patcher)
    assert named["plugin"] == "plugin~" and named["plugout"] == "plugout~"
    assert re.fullmatch(r"fffb~ 24 40\.0 1\.2976 4\.0", named["bank"])
    assert build.BANDS == 24 and build.RATIO == pytest.approx((16000 / 40) ** (1 / 23))
    peaks = [t for t in named.values() if t == f"peakamp~ {build.INTERVAL_MS}"]
    assert len(peaks) == build.BANDS + 1  # a peak follower per band, and one for the whole signal
    # the old patcher's 25 `prepend band i` / `prepend level` boxes (25 messages a packet) are gone
    assert not [t for t in named.values() if t.startswith("prepend band") or t == "prepend level"]


def test_every_line_joins_boxes_that_exist_through_outlets_they_have(patcher):
    boxes = {box["box"]["id"]: box["box"] for box in patcher["boxes"]}
    assert len(boxes) == len(patcher["boxes"])  # ids are unique
    for entry in patcher["lines"]:
        (source, outlet), (destination, inlet) = (
            entry["patchline"]["source"],
            entry["patchline"]["destination"],
        )
        assert outlet < boxes[source]["numoutlets"], (source, outlet)
        assert inlet < boxes[destination]["numinlets"], (destination, inlet)


def pairs_of(patcher):
    return [(e["patchline"]["source"], e["patchline"]["destination"]) for e in patcher["lines"]]


def test_the_meter_goes_from_pack_to_the_network_without_the_script(patcher):
    named = texts(patcher)
    boxes = {box["box"]["id"]: box["box"] for box in patcher["boxes"]}
    pairs = pairs_of(patcher)
    # one `pack` of 25 floats: the whole signal's peak in the hot (left) inlet, band i in inlet i + 1
    assert named["pack"] == "pack " + " ".join(["0."] * (build.BANDS + 1))
    assert boxes["pack"]["numinlets"] == build.BANDS + 1 and boxes["pack"]["numoutlets"] == 1
    assert (["wholeclip", 0], ["pack", 0]) in pairs
    for i in range(build.BANDS):
        assert (["bank", i], [f"peak{i}", 0]) in pairs
        assert ([f"clip{i}", 0], ["pack", i + 1]) in pairs
    assert sum(1 for _, d in pairs if d[0] == "pack") == build.BANDS + 1  # each inlet fed once
    # pack -> prepend /kiln/meter <track> -> gate -> udpsend: the script is nowhere on this path
    assert named["meter"] == "prepend /kiln/meter -1"  # -1: an index Kiln ignores, until the script sets it
    assert named["open"] == "gate" and named["send"] == f"udpsend 127.0.0.1 {build.PORT}"
    assert (["pack", 0], ["meter", 0]) in pairs
    assert (["meter", 0], ["open", 1]) in pairs  # data inlet of the gate
    assert (["open", 0], ["send", 0]) in pairs
    assert sum(1 for s_, _ in pairs if s_[0] == "pack") == 1
    assert sum(1 for s_, _ in pairs if s_[0] == "meter") == 1
    assert sum(1 for s_, _ in pairs if s_[0] == "open") == 1
    assert named["brain"] == "js kiln_tap.js"
    # nothing the meter path is made of is fed by the script, except through the control inlets below
    path = {"whole", "wholeclip", "pack", "meter", "open", "send"} | {f"peak{i}" for i in range(build.BANDS)}
    path |= {f"clip{i}" for i in range(build.BANDS)} | {f"gain{i}" for i in range(build.BANDS) if build.BAND_GAIN[i] != 1.0}
    assert not [1 for s_, d in pairs if s_[0] == "brain" and d[0] in path - {"meter", "open", "send"}]


def test_the_script_sets_the_index_opens_the_gate_and_drives_the_mute_gain(patcher):
    boxes = {box["box"]["id"]: box["box"] for box in patcher["boxes"]}
    pairs = pairs_of(patcher)
    assert boxes["brain"]["numoutlets"] == 4
    assert (["brain", 0], ["send", 0]) in pairs  # notes, scene, queued, beat, track, debug
    assert (["brain", 1], ["meter", 0]) in pairs  # `set /kiln/meter <index>` into the prepend
    assert (["brain", 2], ["mutegain", 1]) in pairs  # 0 or 1 into the *~
    assert (["brain", 3], ["open", 0]) in pairs  # 1 into the gate's control inlet
    assert sorted(s_[0] for s_, d in pairs if d[0] == "brain") == ["init"]  # only `init` goes in
    assert boxes["open"]["numinlets"] == 2 and boxes["open"]["numoutlets"] == 1


def test_the_mute_gain_sits_before_the_analysis(patcher):
    named = texts(patcher)
    pairs = pairs_of(patcher)
    assert named["mutegain"] == "*~ 1."  # open until the script says otherwise
    assert (["half", 0], ["mutegain", 0]) in pairs
    assert (["mutegain", 0], ["bank", 0]) in pairs and (["mutegain", 0], ["whole", 0]) in pairs
    # the analysis is fed only through the mute gain, and the pass-through does not go through it
    assert sorted(s_[0] for s_, d in pairs if d[0] in ("bank", "whole")) == ["mutegain", "mutegain"]
    assert not [1 for s_, d in pairs if d[0] == "plugout" and s_[0] == "mutegain"]


def test_the_band_calibration_and_the_clamp_are_in_the_patcher(patcher):
    named = texts(patcher)
    pairs = pairs_of(patcher)
    gains = build.BAND_GAIN
    assert len(gains) == build.BANDS and all(g >= 1.0 for g in gains)  # a correction, never a cut
    assert gains[0] == 1.0 and gains[-1] == 11.69
    for i in range(build.BANDS):
        assert named[f"clip{i}"] == "clip 0. 1."
        if gains[i] == 1.0:
            assert f"gain{i}" not in named
            assert ([f"peak{i}", 0], [f"clip{i}", 0]) in pairs
        else:
            assert named[f"gain{i}"] == f"* {gains[i]}"  # a float argument: `* 2` would truncate a float input
            assert ([f"peak{i}", 0], [f"gain{i}", 0]) in pairs and ([f"gain{i}", 0], [f"clip{i}", 0]) in pairs
    assert named["wholeclip"] == "clip 0. 1." and (["whole", 0], ["wholeclip", 0]) in pairs


def test_the_script_names_the_messages_the_patcher_sends_it():
    script = (DEVICE / "kiln_tap.js").read_text()
    assert "function init" in script
    for dead in ("function meter", "function band", "function level", "function sendPacket", "BAND_GAIN"):
        assert dead not in script
    assert "/kiln/track" in script and "outlets = 4;" in script
    assert 'outlet(1, "set", "/kiln/meter", idx)' in script and "outlet(3, 1)" in script


def test_the_script_closes_the_mute_gain_while_the_track_is_muted_or_muted_by_solo():
    script = (DEVICE / "kiln_tap.js").read_text()
    # Live may hand the property over as a String object, which never === the primitive: a plain
    # `args[0] !== property` returned before the gate changed (found on the real Set, 2026-11-16)
    assert "String(args[0]) !== property" in script
    assert "args[0] !== property" not in script.replace("String(args[0]) !== property", "")
    assert 'watch("mute")' in script and 'watch("muted_via_solo")' in script
    assert "outlet(2, gate);" in script  # the patcher's *~ before the analysis
