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


def test_the_whole_packet_reaches_the_script_as_one_message_and_the_script_reaches_the_network(patcher):
    named = texts(patcher)
    boxes = {box["box"]["id"]: box["box"] for box in patcher["boxes"]}
    pairs = [(e["patchline"]["source"], e["patchline"]["destination"]) for e in patcher["lines"]]
    # one `pack` of 25 floats: the whole signal's peak in the hot (left) inlet, band i in inlet i + 1
    assert named["pack"] == "pack " + " ".join(["0."] * (build.BANDS + 1))
    assert boxes["pack"]["numinlets"] == build.BANDS + 1 and boxes["pack"]["numoutlets"] == 1
    assert (["whole", 0], ["pack", 0]) in pairs
    for i in range(build.BANDS):
        assert (["bank", i], [f"peak{i}", 0]) in pairs
        assert (["peak" + str(i), 0], ["pack", i + 1]) in pairs
    assert sum(1 for _, d in pairs if d[0] == "pack") == build.BANDS + 1  # each inlet fed once
    # and ONE line from there into the script, as `meter <level> <b0..b23>`
    assert named["meter"] == "prepend meter"
    assert (["pack", 0], ["meter", 0]) in pairs and (["meter", 0], ["brain", 0]) in pairs
    into_brain = [(s_, d) for s_, d in pairs if d[0] == "brain"]
    assert sorted(s_[0] for s_, _ in into_brain) == ["init", "meter"]  # the meter path and `init`
    assert (["brain", 0], ["send", 0]) in pairs
    assert named["send"] == f"udpsend 127.0.0.1 {build.PORT}"
    assert named["brain"] == "js kiln_tap.js"


def test_the_script_names_the_messages_the_patcher_sends_it():
    script = (DEVICE / "kiln_tap.js").read_text()
    for handler in ("function init", "function meter", "function band", "function level"):
        assert handler in script
    assert "/kiln/meter" in script and "/kiln/track" in script
    assert f"var NBANDS = {build.BANDS};" in script


def test_the_script_calibrates_every_band_and_starts_itself():
    script = (DEVICE / "kiln_tap.js").read_text()
    table = re.search(r"var BAND_GAIN = \[([^\]]*)\];", script)
    gains = [float(x) for x in table.group(1).split(",")]
    assert len(gains) == build.BANDS and all(g >= 1.0 for g in gains)  # a correction, never a cut
    assert "clamp01(v * BAND_GAIN[i])" in script
    # a reloaded script has forgotten its track: the first level message finds it again
    assert re.search(r"function level\(v\) \{\s*if \(track < 0\) \{[^}]*init\(\);", script)


def test_the_script_goes_silent_while_the_track_is_muted_or_muted_by_solo():
    script = (DEVICE / "kiln_tap.js").read_text()
    # Live may hand the property over as a String object, which never === the primitive: a plain
    # `args[0] !== property` returned before the gate changed (found on the real Set, 2026-11-16)
    assert "String(args[0]) !== property" in script
    assert "args[0] !== property" not in script.replace("String(args[0]) !== property", "")
    assert 'watch("mute")' in script and 'watch("muted_via_solo")' in script
    assert "clamp01(v) * gate" in script and "bands[i] * gate" in script
