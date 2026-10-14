"""A docs sound cell renders to the same bytes whichever cells ran before it.

``sound_page`` makes Quarto's kernel reset the offline engine before each cell
(``_render.reset_sound``). Two cells, one ``record()`` audio cell and one
``record_visual()`` video cell, run here in both orders, each order in its own
process (as a page has one kernel), with the reset between cells as the hook does it.
Each cell's media files (the player's audio and waveform, the video and its poster)
must hash the same in both orders. Cell A also leaves an effect tail and a held note.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parent.parent / "docs"

CELLS = '''
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, {docs!r})
import kiln
import _render
from _render import record, record_visual, reset_sound, sound_page, wait

sound_page("order")
keep = []  # a notebook's globals: the instruments outlive their cell


def audio_cell():
    """A: a note through a delay, left held when the cell ends."""
    with record():
        synth = kiln.Synth()
        synth.fx = [kiln.Delay(time=0.25, feedback=0.6, mix=0.4)]
        synth.note_on(330)
        wait(0.5)
    keep.append(synth)


class Pulse(kiln.App):
    def setup(self):
        self.kick, self.pad = kiln.Kick(), kiln.Synth()
        self.pad.fx = [kiln.Reverb(size=0.5, decay=1.5, mix=0.3)]
        self.seq = kiln.Sequencer(bpm=120)
        self.seq.pattern(self.kick, "x...x...")
        self.seq.pattern(self.pad, "..x...x.", note="A3")
        self.seq.start()

    def draw(self):
        kiln.background(10)


def video_cell():
    """B: a sequencer app, its picture and its sound as one video."""
    record_visual(Pulse(), frames=60, size=(160, 90), loudness=-18)


def run(name):
    reset_sound()  # what the pre_run_cell hook does
    before = _render._sound["count"]
    {{"audio": audio_cell, "video": video_cell}}[name]()
    stem = "order-%d" % _render._sound["count"]
    assert _render._sound["count"] == before + 1
    files = sorted(Path("media").glob(stem + ".*"))
    return {{f.suffix: hashlib.md5(f.read_bytes()).hexdigest() for f in files}}


print(json.dumps({{name: run(name) for name in sys.argv[1:]}}))
'''


def render_in_order(order: list[str], cwd: Path) -> dict:
    cwd.mkdir()
    out = subprocess.run(
        [sys.executable, "-c", CELLS.format(docs=str(DOCS)), *order],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(out.strip().splitlines()[-1])


@pytest.mark.gpu  # record_visual renders the sketch on an offscreen window
def test_cells_render_the_same_in_either_order(tmp_path):
    forward = render_in_order(["audio", "video"], tmp_path / "ab")
    backward = render_in_order(["video", "audio"], tmp_path / "ba")
    print(f"\nforward  {forward}\nbackward {backward}")
    assert forward["audio"] == backward["audio"]
    assert forward["video"] == backward["video"]
    assert {".mp3", ".png"} <= set(forward["audio"])
    assert {".mp4", ".jpg"} <= set(forward["video"])
