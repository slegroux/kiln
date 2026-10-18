"""The classic-synth features of kiln.Synth, rendered offline (no audio device).

Oscillators: osc3, the octave (footage) switches, mixed waves, and the tri-saw and
reverse-saw shapes, measured against their Fourier series; and goldens proving that a
patch which uses none of them sounds exactly as before.

Goldens: ``tests/data/classic_goldens/<patch>.npy`` hold six representative patches as
rendered by the sound code of main before the classic-synth work (``e1fc2c9``), by
``write_goldens()`` below: the left channel of a 0.4 s render, every ``GOLDEN_STRIDE``-th
sample, float32 (about 10 kB each). Any change to the voice's arithmetic moves nearly every
sample, so the subsample catches it. Regenerate them only for a deliberate change of the
existing sound: ``uv run python -c "import tests.test_sound_classic as t; t.write_goldens()"``.
"""

from pathlib import Path

import numpy as np
import pytest

import kiln
from kiln.sound.offline import _reset, render

SR = 48000
GOLDENS = Path(__file__).parent / "data" / "classic_goldens"
GOLDEN_STRIDE = 8
# float32 output; the same code on the same machine is bit-identical. The tolerance,
# -120 dBFS, only allows for a different CPU or LLVM rounding a last bit differently.
GOLDEN_TOLERANCE = 1e-6


# --- Goldens: existing patches, unchanged -----------------------------------------------


def _plain_saws_ladder():
    synth = kiln.Synth()
    synth.cutoff, synth.resonance = 1500.0, 0.3
    synth.note_on(110.0)
    synth.note_on(164.8, 0.7)
    head = render(0.3)
    synth.note_off()
    return synth, np.concatenate([head, render(0.1)])


def _pulse_pwm():
    synth = kiln.Synth()
    synth.osc1_wave, synth.osc2_wave = "pulse", "pulse"
    synth.pulse_width, synth.lfo_to_pwm, synth.lfo_rate = 0.3, 0.25, 4.0
    synth.detune, synth.drive = -5.0, 0.6
    synth.note_on(196.0)
    head = render(0.3)
    synth.note_off()
    return synth, np.concatenate([head, render(0.1)])


def _sub_noise():
    synth = kiln.Synth()
    synth.osc2_wave, synth.sub_level = "triangle", 0.8
    synth.noise_level, synth.noise_color = 0.3, "pink"
    synth.filter_type, synth.cutoff, synth.resonance = "lp", 900.0, 0.5
    synth.note_on(73.4)
    head = render(0.3)
    synth.note_off()
    return synth, np.concatenate([head, render(0.1)])


def _glide_mono():
    synth = kiln.Synth(polyphony=1)
    synth.glide, synth.drift = 0.08, 12.0
    synth.note_on(220.0)
    first = render(0.15)
    synth.note_on(330.0)  # legato: slides
    second = render(0.15)
    synth.note_off()
    return synth, np.concatenate([first, second, render(0.1)])


def _filter_env():
    synth = kiln.Synth()
    synth.osc1_wave = "sine"
    synth.filter_type, synth.cutoff, synth.resonance = "bp", 300.0, 0.6
    synth.filter_env_amount, synth.pitch_env_amount, synth.keytrack = 4.0, 2.0, 0.5
    synth.filter_decay, synth.filter_sustain, synth.sustain = 0.12, 0.1, 0.6
    synth.note_on(261.6)
    head = render(0.3)
    synth.note_off()
    return synth, np.concatenate([head, render(0.1)])


def _lfo():
    synth = kiln.Synth()
    synth.osc2_wave, synth.filter_type = "sine", "hp"
    synth.lfo_shape, synth.lfo_rate = "sample_hold", 9.0
    synth.lfo_to_pitch, synth.lfo_to_cutoff, synth.cutoff = 0.4, 1.5, 400.0
    synth.attack, synth.release = 0.05, 0.05
    synth.note_on(440.0)
    head = render(0.3)
    synth.note_off()
    return synth, np.concatenate([head, render(0.1)])


GOLDEN_PATCHES = {
    "plain_saws_ladder": _plain_saws_ladder,
    "pulse_pwm": _pulse_pwm,
    "sub_noise": _sub_noise,
    "glide_mono": _glide_mono,
    "filter_env": _filter_env,
    "lfo": _lfo,
}


def _golden(name: str) -> np.ndarray:
    """Renders patch ``name`` from silence at sample 0, as its golden holds it."""
    _reset(collect=True)
    synth, audio = GOLDEN_PATCHES[name]()
    del synth
    _reset(collect=True)
    return np.ascontiguousarray(audio[::GOLDEN_STRIDE, 0], dtype=np.float32)


def write_goldens() -> None:
    """Renders every golden patch and saves it (see the module docstring for when)."""
    import os

    os.environ.setdefault("KILN_AUDIO", "offline")
    GOLDENS.mkdir(parents=True, exist_ok=True)
    for name in GOLDEN_PATCHES:
        np.save(GOLDENS / f"{name}.npy", _golden(name))


@pytest.mark.parametrize("name", sorted(GOLDEN_PATCHES))
def test_existing_patch_matches_its_golden(name):
    expected = np.load(GOLDENS / f"{name}.npy")
    actual = _golden(name)
    assert actual.shape == expected.shape
    assert np.abs(expected).max() > 1e-3  # the golden is sound, not silence
    worst = float(np.abs(actual.astype(np.float64) - expected).max())
    print(f"\n  {name}: max |difference| {worst:.3g}, bit-identical {worst == 0.0}")
    assert worst <= GOLDEN_TOLERANCE
