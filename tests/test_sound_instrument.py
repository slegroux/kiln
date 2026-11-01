"""Synth and Instrument, rendered offline through the real-time kernel (no audio device)."""

import subprocess
import sys

import numpy as np
import pytest

import kiln
from kiln.sound import _shared
from kiln.sound.offline import render

SR = 48000


def pitch(x: np.ndarray) -> float:
    """Harmonic product spectrum: robust to the beating of the four detuned saws."""
    n = 1 << 17
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), n))
    hps = spec.copy()
    for h in (2, 3, 4):
        d = spec[::h]
        hps[: len(d)] *= d
    lo, hi = int(50 * n / SR), int(1000 * n / SR)
    return (lo + np.argmax(hps[lo:hi])) * SR / n


def band_energy(x: np.ndarray, lo: float = 2000, hi: float = 4000) -> float:
    """Absolute energy in a fixed band (not a ratio to the total, which the filter also moves)."""
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    return float(spec[(freqs >= lo) & (freqs < hi)].sum() / len(x))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def test_import_kiln_loads_neither_numba_nor_sounddevice():
    code = (
        "import kiln, sys; "
        "assert 'numba' not in sys.modules and 'sounddevice' not in sys.modules "
        "and '_sounddevice_data' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_star_import_stays_graphics_only():
    blocked = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('numba', 'sounddevice', 'llvmlite'):\n"
        "            raise ImportError(name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "from kiln import *\n"
    )
    subprocess.run([sys.executable, "-c", blocked], check=True)
    loaded = "import sys\nfrom kiln import *\nassert 'numba' not in sys.modules\n"
    subprocess.run([sys.executable, "-c", loaded], check=True)


def test_render_returns_frames_by_channels():
    audio = render(0.25)
    assert audio.shape == (12000, 2) and audio.dtype == np.float32


def test_note_on_220_renders_220_hz():
    synth = kiln.Synth()
    synth.osc2_level = 0.0  # osc2 sits 7 cents sharp by default
    synth.drift = 0.0  # and both wander by up to 3 cents
    synth.note_on(220)
    audio = render(1.0)
    assert np.array_equal(audio[:, 0], audio[:, 1])
    got = pitch(audio[4800:, 0])  # after the attack
    # The FFT grid is 0.37 Hz, so +-0.1% holds it and a tuning error of 0.4% fails.
    assert abs(got / 220 - 1) < 0.001, got


def test_raising_cutoff_raises_2_to_4_khz_band_energy():
    synth = kiln.Synth()
    synth.note_on(220)
    render(0.1)
    energies = []
    for cutoff in (250, 500, 1000, 2000, 4000, 8000):
        synth.cutoff = cutoff
        audio = render(0.3)[:, 0]
        energies.append(band_energy(audio[4800:]))  # after the 5 ms glide has settled
    db = 10 * np.log10(energies)
    assert np.all(np.diff(db) > 1.0), db


def test_note_off_falls_below_minus_60_db_within_0_3_s():
    synth = kiln.Synth()
    synth.note_on(220)
    held = rms(render(0.5)[-4800:, 0])
    synth.note_off()
    release = render(0.3)[:, 0]
    tail = max(rms(release[-480:]), 1e-12)  # the last 10 ms of the 0.3 s; 0 is fine
    assert held > 0.02  # a default note at volume 0.5 sits near -18 dBFS peak
    assert 20 * np.log10(tail / held) < -60


def test_note_off_for_another_note_keeps_this_one():
    synth = kiln.Synth()
    synth.note_on(220)
    render(0.2)
    synth.note_off(330)
    assert rms(render(0.2)[-4800:, 0]) > 0.02
    synth.note_off(220)
    render(0.3)
    assert rms(render(0.1)[:, 0]) < 1e-5


def test_controls_are_attributes_and_control_change():
    synth = kiln.Synth()
    assert synth.cutoff == 2000.0 and synth.volume == 0.5
    synth.cutoff = 800
    assert synth.cutoff == 800.0
    synth.control_change("cutoff", 1200)
    assert synth.cutoff == 1200.0
    synth.cutoff = 1e9
    assert synth.cutoff == 20000.0  # clamped to the range
    with pytest.raises(ValueError, match="no control 'wobble'"):
        synth.control_change("wobble", 1.0)
    with pytest.raises(ValueError):
        synth.note_on(-5)


def test_volume_scales_the_output():
    synth = kiln.Synth()
    synth.osc2_level = 0.0  # one oscillator, steady: no beating against a detuned second
    synth.note_on(220)
    render(0.1)
    window = 0.5  # seconds
    loud = rms(render(window)[:, 0])
    synth.volume = 0.25
    render(0.1)
    quiet = rms(render(window)[:, 0])
    assert quiet / loud == pytest.approx(0.5, rel=0.02)


def test_dropping_an_instrument_silences_it_and_frees_its_slot():
    synth = kiln.Synth()
    synth.note_on(220)
    render(0.1)
    voices = _shared.block[_shared.VOICE_OFF : _shared.PARAM_OFF].reshape(-1, _shared.VOICE_W)
    (row,) = np.flatnonzero(
        (voices[:, _shared.V_ACTIVE] == 1.0) & (voices[:, _shared.V_GEN] == synth._gen)
    )
    del synth
    render(0.5)  # the dropped instrument's note is released and fades out
    assert voices[row, _shared.V_ACTIVE] == 0.0
    # More instruments than slots, one after another: each frees its slot when dropped.
    for _ in range(100):
        kiln.Synth()


def test_instrument_is_a_base_class():
    with pytest.raises(TypeError):
        kiln.Instrument()


def test_without_the_sound_extra_first_use_names_the_install_line():
    # A fresh interpreter, so `import kiln.sound` itself runs without numba or sounddevice.
    code = """
import sys
for name in ("numba", "sounddevice", "_sounddevice_data"):
    sys.modules[name] = None  # importing it now raises ImportError
import kiln
import kiln.sound
from kiln.sound.offline import render

for use in (kiln.Synth, lambda: render(0.1), lambda: kiln.SoundStream().open()):
    try:
        use()
    except ImportError as error:
        assert 'pip install "kiln-gl[sound]"' in str(error), error
        assert 'uv add "kiln-gl[sound]"' in str(error), error
    else:
        raise AssertionError(f"{use} did not raise ImportError")
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_rendered_defaults_match_the_constants():
    """The reference shows the numbers, so the signatures repeat the constants: keep them equal."""
    import inspect

    from kiln.sound import sequencer

    for cls in (kiln.Instrument, kiln.Sfx):
        assert inspect.signature(cls).parameters["polyphony"].default == _shared.DEFAULT_POLYPHONY
    for method in (kiln.Sequencer.pattern, kiln.Sequencer.notes, kiln.Sequencer.chords):
        assert inspect.signature(method).parameters["gate"].default == sequencer.DEFAULT_GATE
