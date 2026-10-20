"""kiln.sound.match: offline renders of a settings dict, and the phase-insensitive loss."""

import numpy as np
import pytest

from kiln.sound.match import Renderer, loss, render

SR = 48000
NOTE = 48  # C3, 131 Hz
SECONDS, GATE = 0.6, 0.4
PATCH = {"cutoff": 800.0, "resonance": 0.3, "noise_level": 0.05}
# The largest loss between renders of PATCH (sfc60 pins) that differ only in seed, with a
# margin: measured 0.009 to 0.055 over seeds 1 to 8 at C3 (2026-10-19).
SEED_FLOOR = 0.1


@pytest.fixture
def juno():
    return Renderer("sfc60")


def test_render_is_deterministic_and_batches_like_a_fresh_synth(juno):
    first = juno.render(PATCH, NOTE, SECONDS, gate=GATE, seed=3)
    assert first.shape == (int(SECONDS * SR), 2) and first.dtype == np.float32
    assert np.abs(first).max() > 1e-2
    juno.render({"cutoff": 4000.0, "chorus": "I", "attack": 0.3}, 60, 0.2, gate=0.1)
    many = juno.render_many([PATCH, PATCH], NOTE, SECONDS, gate=GATE, seed=3)
    assert many.shape == (2, *first.shape)
    assert np.array_equal(many[0], first) and np.array_equal(many[1], first)
    del juno
    assert np.array_equal(render(PATCH, NOTE, SECONDS, gate=GATE, seed=3, model="sfc60"), first)


def test_render_rejects_unknown_settings(juno):
    with pytest.raises(ValueError, match="unknown setting"):
        juno.render({"cutof": 800.0}, NOTE, SECONDS, gate=GATE)
    with pytest.raises(ValueError, match="chorus"):
        juno.render({"chorus": "III"}, NOTE, SECONDS, gate=GATE)


def test_loss_pads_and_is_zero_for_the_same_sound(juno):
    audio = juno.render(PATCH, NOTE, SECONDS, gate=GATE)
    assert loss(audio, audio, SR) == 0.0
    assert loss(audio, audio[: SR // 4], SR) > 0.5  # the missing end is silence
    assert loss(audio[:, 0], audio, SR) == 0.0  # mono against each channel


def test_loss_of_one_patch_with_different_seeds_is_below_the_floor(juno):
    base = juno.render(PATCH, NOTE, SECONDS, gate=GATE, seed=0)
    others = [juno.render(PATCH, NOTE, SECONDS, gate=GATE, seed=s) for s in (1, 2, 3, 4)]
    assert not any(np.array_equal(base, o) for o in others)  # the noise differs
    losses = [loss(base, o, SR) for o in others]
    print(f"\n  seed-to-seed losses {np.round(losses, 4)}")
    assert max(losses) < SEED_FLOOR


@pytest.mark.parametrize("direction", [1, -1])
def test_loss_rises_as_the_cutoff_moves_away(juno, direction):
    patch = dict(PATCH, noise_level=0.0)
    base = juno.render(patch, NOTE, SECONDS, gate=GATE)
    losses = [
        loss(base, juno.render(dict(patch, cutoff=800.0 * 2.0 ** (direction * k / 12)),
                               NOTE, SECONDS, gate=GATE), SR)
        for k in (1, 2, 4)
    ]  # fmt: skip
    print(f"\n  cutoff {direction:+d} x 1, 2, 4 semitones: {np.round(losses, 4)}")
    assert 0.0 < losses[0] < losses[1] < losses[2]


def test_loss_detects_a_slow_attack(juno):
    fast = juno.render(dict(PATCH, attack=0.005), NOTE, SECONDS, gate=GATE)
    slow = juno.render(dict(PATCH, attack=0.2), NOTE, SECONDS, gate=GATE, seed=1)
    distance = loss(fast, slow, SR)
    print(f"\n  attack 5 ms vs 200 ms: {distance:.4f}")
    assert distance > 2 * SEED_FLOOR
