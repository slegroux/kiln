"""The demo track (examples/19_melodic_techno.py): its gates, measured on offline renders.

The track is rendered once for the module, and every part once alone (a stem), so each
part can be checked where it should be heard and where it should not.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import kiln

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "19_melodic_techno.py"
DOCS_TRACK = ROOT / "docs" / "tutorials" / "media" / "melodic-techno-track.mp3"
SR = 48000

# The band each part is heard in (Hz).
BANDS = {
    "kick": (40, 120),
    "hat": (7000, 16000),
    "open_hat": (7000, 16000),
    "clap": (900, 4000),
    "ride": (3000, 12000),
    "bass": (90, 600),
    "arp": (200, 4000),
    "pad": (150, 1200),
    "riser": (1000, 9000),
}
AUDIBLE_DB = -12.0  # a part's share of its band in the mix, on the steps it plays
SILENT_DBFS = -60.0  # a part alone, in a section it sits out (its tails aside)


def report(label, value):
    print(f"\n  {label}: {value}")


@pytest.fixture(scope="module")
def demo():
    sys.path.insert(0, str(EXAMPLE.parent))
    try:
        spec = importlib.util.spec_from_file_location("demo_track", EXAMPLE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(EXAMPLE.parent))
    return module


@pytest.fixture(scope="module")
def latency():
    return round(kiln.master.limiter.lookahead * SR)


@pytest.fixture(scope="module")
def track(demo):
    """The arrangement's lines and sections (no sound: it is only read)."""
    song = demo.Track(loop=False)
    song.close()
    score = SimpleNamespace(lines=song.lines, sections=song.sections, bars=song.bars)
    del song  # its instruments go: only the score is kept
    return score


@pytest.fixture(scope="module")
def mix(demo):
    return demo.render_track().astype(np.float64)


@pytest.fixture(scope="module")
def stems(demo):
    return {part: demo.render_track(parts=(part,)).astype(np.float64) for part in demo.PARTS}


def step_sample(demo, k: int) -> int:
    return int(round(k * demo.STEP_S * SR))


def kick_onsets(signal: np.ndarray) -> np.ndarray:
    """Samples where the kick starts, found in the sound alone.

    A hit opens with a click: within a couple of samples the sample-to-sample change
    leaps past 3 % of the kick's peak, from under 0.1 % in the previous kick's tail.
    The onset is the first sample of that climb, the first to change more than twice
    as much as any sample in the 20 ms before it (how far the very first sample moves
    varies from hit to hit).
    """
    change = np.abs(np.diff(signal, prepend=0.0)) / np.abs(signal).max()  # level-free
    quiet = int(0.02 * SR)
    onsets: list[int] = []
    for m in np.flatnonzero(change > 0.032):
        if onsets and m - onsets[-1] < quiet:
            continue  # inside a hit already found
        before = change[max(m - 6 - quiet, 0) : m - 6].max(initial=0.0)
        if before >= 0.0065:
            continue  # not after a quiet stretch: not the start of a hit
        climb = change[m - 6 : m + 1] > 2.0 * before + 1e-9
        onsets.append(m - 6 + int(np.argmax(climb)))
    return np.array(onsets)


def band(signal: np.ndarray, low: float, high: float) -> np.ndarray:
    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(len(signal), 1 / SR)
    spectrum[(freqs < low) | (freqs > high)] = 0.0
    return np.fft.irfft(spectrum, len(signal))


def db(power: float) -> float:
    return 10.0 * np.log10(power + 1e-20)


def plays(demo, track, part: str) -> np.ndarray:
    """Per step of the track, whether ``part`` sounds on it (a hit, a note or a held note)."""
    if part == "pad":
        on = []
        for name, _, bars in track.sections:
            for bar in range(bars):
                on += [demo.pad_plays(name, bar)] * demo.STEPS_PER_BAR
        return np.array(on)
    line = track.lines[part]
    if isinstance(line, str):
        return np.array([c != "." for c in line])
    return np.array([note is not None for note in line])


def decode(path: Path) -> np.ndarray:
    """An MP3 decoded to (frames, channels) float32 at 48 kHz, with the dev group's ffmpeg."""
    import imageio_ffmpeg

    raw = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path)]
        + ["-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2)


def test_the_track_lasts_about_a_minute(demo, track, mix):
    seconds = len(mix) / SR
    music = demo.STEPS_PER_BAR * track.bars * demo.STEP_S
    report("length (s), of which music", (round(seconds, 2), round(music, 2)))
    assert abs(seconds - 63.0) <= 3.0
    assert abs(music - 63.0) <= 3.0


def test_the_kick_is_on_the_grid_to_the_sample_at_122_bpm(demo, track, stems, latency):
    found = kick_onsets(stems["kick"][:, 0])
    hits = [k for k, c in enumerate(track.lines["kick"]) if c != "."]
    expected = np.array([step_sample(demo, k) + latency for k in hits])
    report("kicks found / expected", (len(found), len(expected)))
    assert len(found) == len(expected)
    error = found - expected
    report("onset error vs the grid (samples): max |e|", int(np.abs(error).max()))
    # The click's first sample moves with its noise seed (the sample clock the render starts
    # on): over 300 starts, 1 to 5 of the 110 hits were 1 sample off, 2 starts had one 2 off.
    # A grid error would move every hit, so most must be exact.
    assert np.abs(error).max() <= 3 and np.mean(error != 0) <= 0.2
    # The tempo, from the onsets alone: rough period, beat numbers, then a straight fit.
    rough = np.median(np.diff(found))
    beats = np.round((found - found[0]) / rough)
    period = np.polyfit(beats, found, 1)[0]
    bpm = 60.0 * SR / period
    report("tempo (BPM)", round(bpm, 4))
    assert abs(bpm - 122.0) <= 0.5


def test_nothing_clips_live_or_in_the_docs_file(mix):
    # The master gain drives the mix into the limiter (the pump): its ceiling holds.
    peak = 20 * np.log10(np.abs(mix).max())
    docs = decode(DOCS_TRACK)
    peak_docs = 20 * np.log10(np.abs(docs).max())
    report(
        "sample peak (dBFS): live render, docs MP3 decoded", (round(peak, 2), round(peak_docs, 2))
    )
    report("length (s): render, docs MP3", (round(len(mix) / SR, 2), round(len(docs) / SR, 2)))
    assert np.isfinite(mix).all()
    assert peak <= -0.3
    assert peak_docs <= -0.3
    assert abs(len(docs) / SR - len(mix) / SR) <= 0.1  # the docs file is this track


def test_the_sections_follow_the_arrangement(demo, track, mix, latency):
    rms = {}
    for name, first, bars in track.sections:
        a = step_sample(demo, first * demo.STEPS_PER_BAR) + latency
        b = step_sample(demo, (first + bars) * demo.STEPS_PER_BAR) + latency
        rms[name] = db((mix[a:b] ** 2).mean())
    report("section RMS (dBFS)", {k: round(v, 1) for k, v in rms.items()})
    assert rms["drop"] - rms["breakdown"] >= 6.0
    # The kick sets the level of the sections it plays in: none is far below the drop.
    for name in ("intro", "build", "outro"):
        assert abs(rms[name] - rms["drop"]) <= 3.0, name


@pytest.mark.parametrize("part", list(BANDS))
def test_each_part_is_heard_where_it_plays_and_nowhere_else(demo, track, mix, stems, part):
    low, high = BANDS[part]
    stem = stems[part].mean(axis=1)
    alone = band(stem, low, high)
    together = band(mix.mean(axis=1)[: len(stem)], low, high)
    on = plays(demo, track, part)
    step = demo.STEP_S * SR
    latency = round(kiln.master.limiter.lookahead * SR)
    shares, silences = {}, {}
    previous_played = False
    for name, first, bars in track.sections:
        steps = range(first * demo.STEPS_PER_BAR, (first + bars) * demo.STEPS_PER_BAR)
        mine = [k for k in steps if on[k]]
        if mine:
            where = np.zeros(len(stem), bool)
            for k in mine:
                a = int(round(k * step)) + latency
                where[a : a + int(step)] = True
            shares[name] = db((alone[where] ** 2).mean()) - db((together[where] ** 2).mean())
        else:
            # A section it sits out; after one where it played, its tails get two bars.
            skip = 2 * demo.STEPS_PER_BAR if previous_played else 0
            a = int(round((steps[0] + skip) * step)) + latency
            b = int(round(steps[-1] * step)) + latency
            silences[name] = db((stem[a:b] ** 2).mean())
        previous_played = bool(mine)
    report(
        f"{part}: share of its band where it plays (dB)",
        {k: round(v, 1) for k, v in shares.items()},
    )
    report(
        f"{part}: level alone where it sits out (dBFS)",
        {k: round(v, 1) for k, v in silences.items()},
    )
    assert shares, "the part never plays"
    for name, share in shares.items():
        assert share >= AUDIBLE_DB, (name, share)
    for name, level in silences.items():
        assert level <= SILENT_DBFS, (name, level)


def test_the_docs_track_fits_its_budget():
    size = DOCS_TRACK.stat().st_size
    report("docs track (MB)", round(size / (1 << 20), 2))
    assert size <= 1.5 * (1 << 20)


def test_the_track_starts_live_and_its_moves_land_on_their_bars(demo, monkeypatch):
    # Live, start() puts the first step 0.1 s ahead, a path offline renders never take
    # (a ramp placed before start() crashed it). Take it here, without a device.
    from kiln.sound import _shared, sequencer
    from kiln.sound._events import sample_time
    from kiln.sound.offline import render

    monkeypatch.setattr(sequencer, "_live", lambda: True)
    monkeypatch.setattr(sequencer, "_warned_no_loop", True)  # no sketch here: no warning
    song = demo.Track(loop=False)
    arp = song.instruments["arp"]
    try:
        origin = sample_time(_shared.block) + sequencer.LOOKAHEAD_S * SR
        song.start()
        bar = 4 * 60 / demo.BPM * SR
        render((origin + 4 * bar - 0.05 * SR - sample_time(_shared.block)) / SR)
        before = arp.cutoff  # the build's filter opening starts on bar 4
        render(0.1)
        after = arp.cutoff
    finally:
        song.close()
    report("arp cutoff just before and after bar 4 (Hz)", (round(before), round(after)))
    assert before == pytest.approx(250.0)  # bar 0's value: nothing yet
    assert 250.0 <= after < 300.0  # the ramp has started, on its bar


@pytest.mark.gpu
def test_the_sketch_runs_120_frames_silently_and_exits():
    # Under the tests KILN_AUDIO=offline (conftest), so this runs with no device.
    done = subprocess.run(
        [sys.executable, str(EXAMPLE), "--frames", "120"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.gpu
@pytest.mark.audio
def test_the_sketch_runs_120_frames_on_the_audio_device():
    # The way a user runs it: the device opens and the sequencer starts live.
    env = {k: v for k, v in os.environ.items() if k != "KILN_AUDIO"}
    done = subprocess.run(
        [sys.executable, str(EXAMPLE), "--frames", "120"],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    assert done.returncode == 0, done.stderr
