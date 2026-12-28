#!/usr/bin/env python3
"""Writes the Kiln Tap device, ``Kiln Tap.amxd``, from text.

One Max for Live audio effect per track. It passes the audio through untouched and tells
Kiln (``kiln.live.Set``, UDP port 7400) how loud the track is and where its energy sits:
24 log-spaced bands from 40 Hz to 16 kHz, each the peak over 16 ms, plus the track's
name and colour. The analysis that needs thought (smoothing, onsets) is in Kiln.

Signal path (the whole signal and each of the 24 bands has its own ``peakamp~`` and ``clip``)::

    plugin~ -> plugout~     (the track's sound is not changed)
    plugin~ -> +~ -> *~ 0.5 -> *~ 1. (mute) -> A and B
    A: peakamp~ 16 -> clip 0. 1. -> pack (inlet 0, hot)
    B: fffb~ 24 40 1.2976 4 -> peakamp~ 16 -> [* gain] -> clip 0. 1. -> pack (inlets 1..24)
    pack -> prepend /kiln/meter <track> -> gate -> udpsend 127.0.0.1 7400

The meters never pass through the script: ``kiln_tap.js`` does LiveAPI work (note timing,
following a clip's notes and observers) on Max's low-priority thread, and in a Set of 29 devices
the meters that waited behind it stalled together for 0.25 to 0.67 s every second or two, and for
1.8 s after a scene launch (measured 2026-11-18). Here ``pack`` -> ``prepend`` -> ``udpsend`` stay
in the scheduler's path: with 29 devices and four scene launches no meter paused for more than
39 ms (measured 2026-12-27). The script reaches the meter path with control messages only, which
are rare: its outlet 1 sets the track index in the ``prepend`` (``set /kiln/meter <index>``, an
int, so the OSC argument is an ``i``); outlet 3 opens the ``gate`` once the index is set, so a
wrong index never goes out; outlet 2 sets the ``*~`` mute gain before the analysis to 0 or 1
(track muted, or muted via solo), so the packets keep flowing as zeros. The band calibration
(``BAND_GAIN``) and the clamp to 0..1 that the script did are a ``* gain`` and a ``clip 0. 1.``
per peak follower: a peak scales with the signal, so ``* gain`` after ``peakamp~`` is what the
script's ``v * gain`` was.

The packet is ONE ``pack`` of 25 floats per 16 ms. ``pack`` only outputs when its leftmost inlet
gets a value, so the whole-signal peak (the packet clock) is that inlet, and the bands wait in the
others. The peak followers all run on 16 ms clocks of their own; a band whose clock fires after the
whole-signal one in a tick reaches the packet one packet (16 ms) late.

An ``.amxd`` is a patcher (the JSON of a ``.maxpat``) in a small container:
``'ampf' u32(4) 'aaaa' 'meta' u32(4) u32(1) 'ptch' u32(len) <json> NUL`` (``aaaa``: audio
effect). The container follows dreamfauna's ``m4l/build_devices.py``, which works in Live 12 with
Max 9. The device names its script, ``js kiln_tap.js``, and the script sits next to it in the
User Library (a path inside the patcher would break on the space in ``User Library``).

Run ``python3 devices/kiln_tap/build.py``: it writes ``Kiln Tap.amxd`` next to this file and
copies it, with ``kiln_tap.js``, into Live's User Library, where it shows under Max Audio
Effect. Load a new instance after a rebuild: Live keeps the old patcher in a device it has loaded.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
JS = HERE / "kiln_tap.js"
OUT = HERE / "Kiln Tap.amxd"
USER_LIBRARY = Path.home() / "Music/Ableton/User Library/Presets/Audio Effects/Max Audio Effect"

PORT = 7400
BANDS = 24
LOWEST_HZ = 40.0
HIGHEST_HZ = 16000.0
RATIO = (HIGHEST_HZ / LOWEST_HZ) ** (1 / (BANDS - 1))  # 1.2976
Q = 4.0  # about a third of an octave wide: neighbouring bands overlap at -3 dB
INTERVAL_MS = 16  # peakamp~ reports every 16 ms: 62.5 packets a second
# Measured in Live 12 (2026-11-16) with a sine at each band's centre, 0.5 amplitude: the filter
# bank returns the sine's own amplitude in bands 0-14, about 0.7 in bands 15-21, 0.56 in band 22
# and 0.09 in band 23 (16 kHz, near Nyquist). This puts them all at unity, so a tone at a band's
# centre reads its amplitude in every band. A correction, never a cut: 1.0 needs no box.
BAND_GAIN = [1.0] * 15 + [1.38, 1.39, 1.39, 1.4, 1.42, 1.46, 1.53, 1.78, 11.69]

BOX_H = 22.0


def box(
    ident: str,
    text: str,
    inlets: int,
    outlets: int,
    x: float,
    y: float,
    *,
    w: float = 100.0,
    outlettype: list[str] | None = None,
    maxclass: str = "newobj",
) -> dict:
    return {
        "box": {
            "id": ident,
            "maxclass": maxclass,
            "text": text,
            "numinlets": inlets,
            "numoutlets": outlets,
            "outlettype": outlettype if outlettype is not None else [""] * outlets,
            "patching_rect": [x, y, w, BOX_H],
        }
    }


def line(source: str, outlet: int, destination: str, inlet: int = 0) -> dict:
    return {"patchline": {"source": [source, outlet], "destination": [destination, inlet]}}


def patcher() -> dict:
    boxes = [
        box("plugin", "plugin~", 1, 3, 30, 20, w=60, outlettype=["signal", "signal", ""]),
        box("plugout", "plugout~", 2, 0, 420, 20, w=62),
        box("sum", "+~", 2, 1, 30, 60, w=30, outlettype=["signal"]),
        box("half", "*~ 0.5", 2, 1, 30, 95, w=50, outlettype=["signal"]),
        # the mute gain: the script sets its right inlet to 0 or 1 (outlet 2); before the analysis,
        # so the packets go on as zeros
        box("mutegain", "*~ 1.", 2, 1, 30, 120, w=50, outlettype=["signal"]),
        box(
            "bank",
            f"fffb~ {BANDS} {LOWEST_HZ} {RATIO:.4f} {Q}",
            1,
            BANDS,
            30,
            150,
            w=330,
            outlettype=["signal"] * BANDS,
        ),
        box("whole", f"peakamp~ {INTERVAL_MS}", 2, 1, 420, 150, w=90),
        box("wholeclip", "clip 0. 1.", 3, 1, 420, 175, w=70, outlettype=[""]),
        box("pack", "pack " + " ".join(["0."] * (BANDS + 1)), BANDS + 1, 1, 30, 570, w=330),
        # `prepend /kiln/meter <track>`: set by the script (outlet 1)
        box("meter", "prepend /kiln/meter -1", 1, 1, 30, 600, w=150),
        # closed until the script has set the index (outlet 3 sends 1)
        box("open", "gate", 2, 1, 30, 630, w=40),
        box("brain", f"js {JS.name}", 1, 4, 420, 600, w=200),
        box(
            "thisdevice",
            "live.thisdevice",
            1,
            3,
            420,
            540,
            w=100,
            maxclass="newobj",
            outlettype=["bang", "int", "int"],
        ),
        box("init", "prepend init", 1, 1, 420, 570, w=95),
        box("send", f"udpsend 127.0.0.1 {PORT}", 1, 0, 30, 660, w=190),
    ]
    lines = [
        line("plugin", 0, "plugout", 0),
        line("plugin", 1, "plugout", 1),
        line("plugin", 0, "sum", 0),
        line("plugin", 1, "sum", 1),
        line("sum", 0, "half", 0),
        line("half", 0, "mutegain", 0),
        line("mutegain", 0, "bank", 0),
        line("mutegain", 0, "whole", 0),
        line("whole", 0, "wholeclip", 0),
        line("wholeclip", 0, "pack", 0),
        line("pack", 0, "meter", 0),
        line("meter", 0, "open", 1),
        line("open", 0, "send", 0),
        line("thisdevice", 0, "init", 0),
        line("init", 0, "brain", 0),
        line("brain", 0, "send", 0),  # notes, scene, queued, beat, track, debug
        line("brain", 1, "meter", 0),  # set /kiln/meter <index>
        line("brain", 2, "mutegain", 1),  # 0 or 1
        line("brain", 3, "open", 0),  # 1, once the index is set
    ]
    for i in range(BANDS):
        peak = f"peak{i}"
        x, y = 30 + (i % 6) * 110, 195 + (i // 6) * 90
        boxes.append(box(peak, f"peakamp~ {INTERVAL_MS}", 2, 1, x, y, w=90))
        lines.append(line("bank", i, peak, 0))
        source = peak
        if BAND_GAIN[i] != 1.0:
            boxes.append(box(f"gain{i}", f"* {BAND_GAIN[i]}", 2, 1, x, y + 28, w=60))
            lines.append(line(peak, 0, f"gain{i}", 0))
            source = f"gain{i}"
        boxes.append(box(f"clip{i}", "clip 0. 1.", 3, 1, x, y + 56, w=70))
        lines.append(line(source, 0, f"clip{i}", 0))
        lines.append(line(f"clip{i}", 0, "pack", i + 1))
    return {
        "patcher": {
            "fileversion": 1,
            "appversion": {
                "major": 9,
                "minor": 1,
                "revision": 5,
                "architecture": "x64",
                "modernui": 1,
            },
            "classnamespace": "box",
            "rect": [40.0, 80.0, 720.0, 720.0],
            "gridsize": [15.0, 15.0],
            "dependency_cache": [{"name": JS.name, "type": "TEXT", "implicit": 1}],
            "autosave": 0,
            "boxes": boxes,
            "lines": lines,
        }
    }


def wrap_amxd(document: dict) -> bytes:
    payload = json.dumps(document, indent=2).encode() + b"\x00"
    out = bytearray()
    out += b"ampf" + struct.pack("<I", 4) + b"aaaa"
    out += b"meta" + struct.pack("<I", 4) + struct.pack("<I", 1)
    out += b"ptch" + struct.pack("<I", len(payload)) + payload
    return bytes(out)


def read_amxd(blob: bytes) -> dict:
    """The patcher in an ``.amxd``: what ``wrap_amxd`` wrote, and what Live loads."""
    assert blob[:4] == b"ampf" and blob[8:12] == b"aaaa", "not an audio-effect .amxd"
    off = 12
    assert blob[off : off + 4] == b"meta"
    off += 8 + struct.unpack_from("<I", blob, off + 4)[0]
    assert blob[off : off + 4] == b"ptch"
    size = struct.unpack_from("<I", blob, off + 4)[0]
    body = blob[off + 8 : off + 8 + size]
    assert off + 8 + size == len(blob) and body[-1] == 0, "ptch size mismatch"
    return json.loads(body[:-1])


def build() -> bytes:
    return wrap_amxd(patcher())


def main() -> int:
    blob = build()
    read_amxd(blob)  # what we wrote parses back
    OUT.write_bytes(blob)
    print(f"wrote {OUT} ({len(blob)} bytes)")
    if USER_LIBRARY.is_dir():
        (USER_LIBRARY / OUT.name).write_bytes(blob)
        (USER_LIBRARY / JS.name).write_bytes(JS.read_bytes())  # the device finds it by name
        print(f"copied the device and {JS.name} to {USER_LIBRARY}")
    else:
        print(f"Live's User Library folder not found: {USER_LIBRARY}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
