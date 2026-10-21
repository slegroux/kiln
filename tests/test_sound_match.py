# ruff: noqa: E501  (the patch table: one patch per line)
"""kiln.sound.match: offline renders of a settings dict, and the phase-insensitive loss."""

import numpy as np
import pytest

from kiln.sound.match import Renderer, distance, features, loss, render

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


# Settings that leave state behind in the engine (a pan glide, a free LFO, unison voices,
# polyphony, a chorus's delay lines): each render must still sound like a fresh Synth's.
_STATEFUL = [
    {"pan": -1.0, "cutoff": 4000.0, "chorus": "I", "attack": 0.3},
    {"pan": 0.5, "lfo_mode": "free", "lfo_to_cutoff": 0.5, "chorus": "II"},
    {"unison": 4, "unison_spread": 1.0, "chorus": "I+II"},
    {"polyphony": 1, "chorus": "I"},
]


def test_render_is_deterministic_and_batches_like_a_fresh_synth(juno):
    first = juno.render(PATCH, NOTE, SECONDS, gate=GATE, seed=3)
    assert first.shape == (int(SECONDS * SR), 2) and first.dtype == np.float32
    assert np.abs(first).max() > 1e-2
    juno.render({"cutoff": 4000.0, "chorus": "I", "attack": 0.3}, 60, 0.2, gate=0.1)
    many = juno.render_many([PATCH, PATCH], NOTE, SECONDS, gate=GATE, seed=3)
    assert many.shape == (2, *first.shape)
    assert np.array_equal(many[0], first) and np.array_equal(many[1], first)
    # ``render`` builds its own Synth; ``juno`` stays alive (pytest holds it) but silent.
    assert np.array_equal(render(PATCH, NOTE, SECONDS, gate=GATE, seed=3, model="sfc60"), first)


@pytest.mark.parametrize("index", range(len(_STATEFUL)))
def test_render_after_other_renders_is_a_fresh_synths(index):
    settings = dict(PATCH, **_STATEFUL[index])
    fresh = render(settings, NOTE, SECONDS, gate=GATE, seed=2, model="sfc60")
    synth = Renderer("sfc60")
    for other in _STATEFUL[::-1]:  # every other leftover first, a different chorus last
        if other is not _STATEFUL[index]:
            synth.render(dict(PATCH, **other), 60, 0.3, gate=0.2, seed=5)
    assert np.array_equal(synth.render(settings, NOTE, SECONDS, gate=GATE, seed=2), fresh)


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


def _sweep(juno, name, reference, values, **fixed):
    base = juno.render(dict(PATCH, **fixed, **{name: reference}), NOTE, SECONDS, gate=GATE)
    losses = [
        loss(base, juno.render(dict(PATCH, **fixed, **{name: v}), NOTE, SECONDS, gate=GATE), SR)
        for v in values
    ]
    print(f"\n  {name} {values} vs {reference}: {np.round(losses, 4)}")
    return losses


def test_loss_rises_as_the_attack_moves_away(juno):
    # Measured 2026-10-19: 1 ms 0.0004, 10 ms 0.0007, 20 ms 0.017, 40 ms 0.087, 80 ms 0.27.
    losses = _sweep(juno, "attack", 0.005, [0.001, 0.01, 0.02, 0.04, 0.08])
    assert losses[0] > 0.0 and 0.0 < losses[1] < losses[2] < losses[3] < losses[4]
    assert losses[3] > 0.05 and losses[4] > SEED_FLOOR  # over the seed-to-seed floor


def test_loss_rises_as_the_decay_moves_away(juno):
    shorter = _sweep(juno, "decay", 0.2, [0.15, 0.1], sustain=0.3)
    longer = _sweep(juno, "decay", 0.2, [0.25, 0.3, 0.4], sustain=0.3)
    assert 0.0 < shorter[0] < shorter[1] and 0.0 < longer[0] < longer[1] < longer[2]


def test_loss_rises_as_the_release_moves_away(juno):
    shorter = _sweep(juno, "release", 0.2, [0.15, 0.1, 0.05])
    longer = _sweep(juno, "release", 0.2, [0.25, 0.3])
    assert 0.0 < shorter[0] < shorter[1] < shorter[2] and 0.0 < longer[0] < longer[1]
    # Not oversensitive: a 25 % longer release is about as far as a 25 % longer decay
    # (both 0.16-0.22 measured), not the 10x it was with tails followed to -80 dB.
    assert shorter[0] < 0.4


def test_loss_ignores_the_overall_gain(juno):
    audio = juno.render(PATCH, NOTE, SECONDS, gate=GATE)
    other = juno.render(PATCH, NOTE, SECONDS, gate=GATE, seed=1)
    for db in (-6.0, -20.0):
        gain = 10.0 ** (db / 20.0)
        assert loss(audio, audio * gain, SR) < 1e-3
        assert loss(audio, other * gain, SR) < SEED_FLOOR


def test_features_and_distance_compose_to_the_loss(juno):
    a = juno.render(PATCH, NOTE, SECONDS, gate=GATE)
    b = juno.render(dict(PATCH, cutoff=1200.0), NOTE, SECONDS, gate=GATE)
    target = features(a, SR)
    assert distance(target, features(b, SR)) == loss(a, b, SR)


# --- analyse: a first guess from one held note --------------------------------------------

from kiln.sound.match import analyse, analyse_many  # noqa: E402

_BASE = {"amp_source": "filter", "volume": 0.5, "resonance": 0.0, "filter_env_amount": 0.0}
# (note, settings): saw / pulse / mixes, sub on and off, cutoffs 300 Hz to 5 kHz, attacks
# 2 ms to 500 ms, every chorus mode, C2 to C5 (the pulse width is 0.5 to 0.95: the DCO).
_PATCHES = [
    (36, dict(osc1_wave="saw", cutoff=800, filter_attack=0.3, filter_decay=0.4, filter_sustain=0.6, filter_release=0.5, chorus="off")),
    (48, dict(osc1_wave="pulse", pulse_width=0.5, cutoff=2000, filter_attack=0.05, filter_decay=0.3, filter_sustain=0.7, filter_release=0.3, chorus="I")),
    (60, dict(osc1_wave="pulse", pulse_width=0.8, cutoff=5000, filter_attack=0.01, filter_decay=0.2, filter_sustain=0.5, filter_release=0.8, chorus="II")),
    (72, dict(osc1_wave="saw", cutoff=5000, filter_attack=0.002, filter_decay=0.3, filter_sustain=0.8, filter_release=0.2, chorus="I+II")),
    (48, dict(osc1_wave="pulse+saw", pulse_width=0.5, sub_level=0.6, cutoff=1500, filter_attack=0.5, filter_decay=0.5, filter_sustain=0.4, filter_release=0.4, chorus="off")),
    (36, dict(osc1_wave="saw", sub_level=0.7, cutoff=300, filter_attack=0.1, filter_decay=0.3, filter_sustain=0.9, filter_release=0.6, chorus="II")),
    (57, dict(osc1_wave="pulse", pulse_width=0.7, cutoff=3000, filter_attack=0.03, filter_decay=0.6, filter_sustain=0.3, filter_release=0.15, chorus="I")),
    (65, dict(osc1_wave="pulse+saw", pulse_width=0.6, cutoff=1000, filter_attack=0.2, filter_decay=0.25, filter_sustain=0.6, filter_release=0.4, chorus="I+II")),
    (45, dict(osc1_wave="pulse", pulse_width=0.5, cutoff=1200, resonance=0.5, filter_env_amount=2.0, noise_level=0.2, filter_attack=0.01, filter_decay=0.4, filter_sustain=0.5, filter_release=0.3, chorus="off")),
    (52, dict(osc1_wave="pulse+saw", pulse_width=0.5, cutoff=800, resonance=0.3, filter_env_amount=1.0, noise_level=0.1, filter_attack=0.05, filter_decay=0.3, filter_sustain=0.6, filter_release=0.4, chorus="off")),
]  # fmt: skip


# Every target renders at seed 7; ``analyse``'s candidates render at seed 0, so a true
# setting never reproduces its target bit for bit (a real phase and noise mismatch).
TARGET_SEED = 7


def random_patches(n: int, seed: int) -> list:
    """``n`` random ``(note, settings, gate)`` patches from generator ``seed``: note C2 to C6,
    cutoff 150 Hz to 10 kHz, attack 2 ms to 1.5 s, decay 30 ms to 2 s, release 50 ms to 2 s
    (all log-uniform), sustain 0 to 1, pulse width 0.5 to 0.95, sub 0 or 0.1 to 1, wave and
    chorus uniform, gate 1.5 to 4 s; resonance 0 to 0.5 and noise 0 to 0.2 on about a
    quarter of the patches, env amount 0 to 2 on about a third (0 otherwise)."""
    rng = np.random.default_rng(seed)

    def log_uniform(lo: float, hi: float) -> float:
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

    out = []
    for _ in range(n):
        note = int(rng.integers(36, 85))
        settings = {
            "osc1_wave": str(rng.choice(["saw", "pulse", "pulse+saw"])),
            "pulse_width": float(rng.uniform(0.5, 0.95)),
            "sub_level": 0.0 if rng.random() < 0.5 else float(rng.uniform(0.1, 1.0)),
            "cutoff": log_uniform(150.0, 10000.0),
            "filter_attack": log_uniform(0.002, 1.5),
            "filter_decay": log_uniform(0.03, 2.0),
            "filter_sustain": float(rng.uniform(0.0, 1.0)),
            "filter_release": log_uniform(0.05, 2.0),
            "chorus": str(rng.choice(["off", "I", "II", "I+II"])),
        }
        if rng.random() < 0.25:
            settings["resonance"] = float(rng.uniform(0.0, 0.5))
            settings["noise_level"] = float(rng.uniform(0.0, 0.2))
        if rng.random() < 1.0 / 3.0:
            settings["filter_env_amount"] = float(rng.uniform(0.0, 2.0))
        out.append((note, settings, float(rng.uniform(1.5, 4.0))))
    return out


def _recordings(patches) -> list:
    """The targets: ``(note, settings)`` (5 s, gate 3.5 s) or ``(note, settings, gate)``
    (gate + 2.5 s), each over ``_BASE``, at ``TARGET_SEED``."""
    synth = Renderer("sfc60")
    out = []
    for note, patch, *rest in patches:
        gate = rest[0] if rest else 3.5
        seconds = gate + 2.5 if rest else 5.0
        out.append(synth.render(dict(_BASE, **patch), note, seconds, gate=gate, seed=TARGET_SEED))
    return out


def _analysed(patches, polish: int) -> list:
    """``[(note, settings, analyse(render(settings)))]`` for ``patches``, serially."""
    synth = Renderer("sfc60")
    out = []
    for (note, patch), audio in zip(patches, _recordings(patches), strict=True):
        out.append((note, patch, analyse(audio, SR, renderer=synth, polish=polish)))
    return out


def _pooled(patches) -> list:
    """``[(note, settings, guess)]``, the full polish and the true note, through
    ``analyse_many``; a patch
    whose ``analyse`` raises has its exception as the guess, and fails every estimate."""
    found = analyse_many(
        _recordings(patches),
        SR,
        workers=10,
        polish=150,
        return_exceptions=True,
        notes=[p[0] for p in patches],
    )
    return [(p[0], p[1], guess) for p, guess in zip(patches, found, strict=True)]


# The dev set: may be used for tuning. The held-out set (seed 2002) never is.
_DEV = random_patches(20, 1001)


@pytest.fixture(scope="module")
def pooled():
    """The fixed patches and the dev set in one pool (the full polish, 150 evaluations
    per family)."""
    return _pooled(_PATCHES + _DEV)


@pytest.fixture(scope="module")
def guesses(pooled):
    return pooled[: len(_PATCHES)]


@pytest.fixture(scope="module")
def quick():
    """Two patches (saw at C2, a chorus II pulse at C4) with a two-generation polish."""
    return _analysed([_PATCHES[0], _PATCHES[2]], 24)


def test_analyse_many_is_bit_identical_to_serial_analyse(quick):
    patches = [_PATCHES[0], _PATCHES[2]]
    pooled = analyse_many(_recordings(patches), SR, workers=2, polish=24)
    assert pooled == [guess for _, _, guess in quick]


def _passes(guesses, ok) -> int:
    return sum(
        not isinstance(guess, Exception) and bool(ok(note, patch, guess))
        for note, patch, guess in guesses
    )


def _ratio(key, tol):
    return lambda note, patch, guess: abs(guess[key] / patch[key] - 1.0) < tol


def _cents(note, patch, guess) -> float:
    return abs(1200.0 * np.log2(guess["f0"] / (440.0 * 2.0 ** ((note - 69) / 12.0))))


def test_analyse_result_goes_straight_to_render(quick, juno):
    note, _, guess = quick[1]
    assert {"osc1_wave", "cutoff", "filter_attack", "filter_sustain", "chorus"} <= guess.keys()
    audio = juno.render(guess, round(guess["note"]), 1.0, gate=0.6)
    assert np.abs(audio).max() > 1e-3


def _env_ok(note, patch, guess) -> bool:
    true, read = patch.get("filter_env_amount", 0.0), guess["filter_env_amount"]
    return abs(read) < 0.1 if true == 0.0 else abs(read / true - 1.0) < 0.25


# A read under _NOISE_ZERO counts as no noise.
_NOISE_ZERO = 0.01


def _noise_ok(note, patch, guess) -> bool:
    true, read = patch.get("noise_level", 0.0), guess["noise_level"]
    if true == 0.0:
        return read < _NOISE_ZERO
    return read > 0.0 and abs(20.0 * np.log10(read / true)) < 3.0


# Each target is the spec's (f0 5 cents, cutoff 20 %, A/D/R 25 %, sustain 0.1, chorus and
# waveform family right) over 8 patches. Measured 2026-10-20 with refine (analysis by
# synthesis) and the CMA-ES polish; the count asserted is the measured one, out of 10,
# with every target at seed 7 (remeasured 2026-10-20: the seed-0 counts were f0 9, cutoff,
# decay, chorus, wave 10, resonance and env 8, noise 9; no analysis constant changed).
# Since 2026-10-20 the note is given (``analyse(note=)``), so f0 is only in the smoke check.
_F0 = ("f0", lambda n, p, g: _cents(n, p, g) < 5.0)
_ESTIMATES = [
    ("cutoff", _ratio("cutoff", 0.2), 7),  # seed 7, note detected: 9
    ("attack", _ratio("filter_attack", 0.25), 10),  # seed 7, note detected: 9
    ("decay", _ratio("filter_decay", 0.25), 10),  # seed 7, note detected: 9
    ("release", _ratio("filter_release", 0.25), 10),  # seed 7, note detected: 10
    (
        "sustain",
        lambda n, p, g: abs(g["filter_sustain"] - p["filter_sustain"]) < 0.1,
        10,
    ),  # seed 7, note detected: 10
    ("chorus", lambda n, p, g: g["chorus"] == p["chorus"], 9),  # seed 7, note detected: 9
    ("wave", lambda n, p, g: g["osc1_wave"] == p["osc1_wave"], 8),  # seed 7, note detected: 9
    (
        "resonance",
        lambda n, p, g: abs(g["resonance"] - p.get("resonance", 0.0)) < 0.1,
        7,
    ),  # seed 7, note detected: 7
    ("env", _env_ok, 6),  # seed 7, note detected: 7
    ("noise", _noise_ok, 8),  # seed 7, note detected: 5
]


# The true and read value of each estimate, per patch, for the table.
_SHOWN = {
    "f0": lambda n, p, g: (440.0 * 2.0 ** ((n - 69) / 12.0), g["f0"]),
    "cutoff": lambda n, p, g: (p["cutoff"], g["cutoff"]),
    "attack": lambda n, p, g: (p["filter_attack"], g["filter_attack"]),
    "decay": lambda n, p, g: (p["filter_decay"], g["filter_decay"]),
    "release": lambda n, p, g: (p["filter_release"], g["filter_release"]),
    "sustain": lambda n, p, g: (p["filter_sustain"], g["filter_sustain"]),
    "chorus": lambda n, p, g: (p["chorus"], g["chorus"]),
    "wave": lambda n, p, g: (p["osc1_wave"], g["osc1_wave"]),
    "resonance": lambda n, p, g: (p.get("resonance", 0.0), g["resonance"]),
    "env": lambda n, p, g: (p.get("filter_env_amount", 0.0), g["filter_env_amount"]),
    "noise": lambda n, p, g: (p.get("noise_level", 0.0), g["noise_level"]),
}


def _cell(value) -> str:
    return value if isinstance(value, str) else f"{value:.4g}"


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95 % Wilson score interval of ``k`` passes out of ``n``."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def _table(guesses, floors: dict) -> tuple[str, list]:
    """Each estimate's line (rate, 95 % interval, per-patch true/read with x a miss) and
    the estimates under their floor (a count)."""
    lines, short = [], []
    for name, ok, _ in _ESTIMATES:
        cells = []
        for i, (note, patch, guess) in enumerate(guesses):
            if isinstance(guess, Exception):
                cells.append(f"{i + 1}:{type(guess).__name__} x")
                continue
            true, read = _SHOWN[name](note, patch, guess)
            cells.append(
                f"{i + 1}:{_cell(true)}/{_cell(read)}{'' if ok(note, patch, guess) else ' x'}"
            )
        got, n = _passes(guesses, ok), len(guesses)
        lo, hi = _wilson(got, n)
        lines.append(
            f"  {name} {got}/{n} [{lo:.2f}, {hi:.2f}] (floor {floors[name]}): " + "  ".join(cells)
        )
        if got < floors[name]:
            short.append(f"{name} {got} < {floors[name]}")
    for i, (_, _, guess) in enumerate(guesses):
        if isinstance(guess, Exception):
            lines.append(f"  patch {i + 1} raised {type(guess).__name__}: {guess}")
    return "\n".join(lines), short


# The seed of the floor's render of the true settings: neither the targets' nor the
# candidates' (0), so its phases and noise differ from both.
FLOOR_SEED = 11


def _sound(patches, guesses) -> tuple[str, list]:
    """How near each fit sounds, and which patches pass on sound: ``fit`` the loss from
    the target to a render of the guess (seed 0), ``floor`` the loss to a render of the
    true settings at ``FLOOR_SEED`` (the best any fit can do given the phases and noise),
    ``d1`` the loss to the true settings with the cutoff 1 semitone up at ``TARGET_SEED``
    (the target's own phases: a near miss, which keeps a tiny floor from failing a
    near-perfect fit). A patch passes when ``fit <= max(2 floor, d1)``. Kept in the tests:
    it judges ``analyse`` against known settings, which no caller of ``match`` has.
    Returns the line (per patch fit/floor/d1 and pass, the rate with its 95 % interval)
    and the pass flags."""
    synth = Renderer("sfc60")
    cells, passed = [], []
    for (note, patch, *rest), target, (_, _, guess) in zip(
        patches, _recordings(patches), guesses, strict=True
    ):
        gate = rest[0] if rest else 3.5
        seconds = gate + 2.5 if rest else 5.0
        true = synth.render(dict(_BASE, **patch), note, seconds, gate=gate, seed=FLOOR_SEED)
        floor = loss(target, true, SR)
        up = dict(_BASE, **dict(patch, cutoff=patch["cutoff"] * 2.0 ** (1.0 / 12.0)))
        d1 = loss(target, synth.render(up, note, seconds, gate=gate, seed=TARGET_SEED), SR)
        if isinstance(guess, Exception):
            fit = float("inf")
        else:
            x = synth.render(dict(_BASE, **guess), round(guess["note"]), seconds, gate=gate)
            fit = loss(target, x, SR)
        passed.append(bool(fit <= max(2.0 * floor, d1)))
        cells.append(f"{len(cells) + 1}:{fit:.3g}/{floor:.3g}/{d1:.3g}{'' if passed[-1] else ' x'}")
    got, n = sum(passed), len(passed)
    lo, hi = _wilson(got, n)
    line = f"  sound {got}/{n} [{lo:.2f}, {hi:.2f}] fit/floor/d1: " + "  ".join(cells)
    return line, passed


@pytest.mark.slow  # 30 analyses with the full polish (a pool of 10): past the fast budget
@pytest.mark.timeout(1200)
def test_analyse_estimates(guesses):
    """Every estimate's floor on the fixed patches, asserted after the whole table prints."""
    table, short = _table(guesses, {name: measured for name, _, measured in _ESTIMATES})
    line, passed = _sound(_PATCHES, guesses)
    print("\n" + table + "\n" + line)
    assert not short, ", ".join(short) + "\n" + table
    assert sum(passed) >= _SOUND_FIXED, line


# The dev set's floors: the counts out of 20 measured 2026-10-20 (targets at seed 7).
# None raise since the empty-decay fix; patches 13 and 15 (sustain 0.02) used to.
# The sound pass counts (``_sound``), the true note given: measured 2026-10-20.
_SOUND_FIXED = 4
_SOUND_DEV = 3

_DEV_FLOORS = {
    "cutoff": 14, "attack": 14, "decay": 10, "release": 15, "sustain": 16,
    "chorus": 16, "wave": 11, "resonance": 16, "env": 15, "noise": 10,
}  # fmt: skip


@pytest.mark.slow
@pytest.mark.timeout(1200)
def test_analyse_estimates_dev_set(pooled):
    """The 20 random dev patches (generator seed 1001): each rate with its 95 % interval,
    and the measured floors. Tuning may look at these; never at the held-out set."""
    table, short = _table(pooled[len(_PATCHES) :], _DEV_FLOORS)
    line, passed = _sound(_DEV, pooled[len(_PATCHES) :])
    print("\n" + table + "\n" + line)
    assert not short, ", ".join(short) + "\n" + table
    assert sum(passed) >= _SOUND_DEV, line


@pytest.mark.slow
@pytest.mark.heldout  # deselected unless -m names it; run once, at the end of item 2
@pytest.mark.timeout(1800)
def test_analyse_estimates_held_out():
    """40 random patches (generator seed 2002), never used for tuning, the true note
    given: at least 80 % pass on sound; the knobs are printed, not asserted."""
    patches = random_patches(40, 2002)
    held = _pooled(patches)
    table, _ = _table(held, {name: 0 for name, _, _ in _ESTIMATES})
    line, passed = _sound(patches, held)
    print("\n" + table + "\n" + line)
    assert sum(passed) >= int(np.ceil(0.8 * len(held))), line


_SMOKE_FLOORS = {"f0": 1}  # the rest pass on both


@pytest.mark.parametrize(("name", "ok"), [_F0] + [e[:2] for e in _ESTIMATES])
def test_analyse_estimates_smoke(quick, name, ok):
    # Measured 2026-10-20, targets at seed 7: f0 passes on 1 of the 2 (polish 24). The
    # note is detected here (``note=None``): the only check of the f0 estimate.
    assert _passes(quick, ok) >= _SMOKE_FLOORS.get(name, len(quick))


# --- cmaes: the joint search ---------------------------------------------------------------

from kiln.sound.match import cmaes  # noqa: E402


def test_cmaes_converges_on_a_sphere():
    target = np.array([1.0, -2.0, 0.5, 3.0, -1.0])
    x, fx, evals = cmaes(lambda v: float(np.sum((v - target) ** 2)), np.zeros(5), 0.3,
                         [(-5.0, 5.0)] * 5, 1500, seed=1)  # fmt: skip
    assert evals <= 1500 and fx < 1e-8 and np.allclose(x, target, atol=1e-4)


def test_cmaes_converges_on_a_rotated_ellipsoid_with_log_bounds():
    n = 4
    q = np.linalg.qr(np.random.default_rng(0).standard_normal((n, n)))[0]
    scale = 1e3 ** (np.arange(n) / (n - 1))  # condition 1e6
    centre = np.array([0.01, 0.3, 2.0, 50.0])

    def ellipsoid(v):
        r = q @ (np.log(v) - np.log(centre))
        return float(np.sum((scale * r) ** 2))

    x, fx, _ = cmaes(ellipsoid, np.ones(n), 0.3, [(1e-3, 1e3)] * n, 3000, seed=2,
                     log=[True] * n)  # fmt: skip
    assert fx < 1e-6 and np.allclose(np.log(x), np.log(centre), atol=1e-3)


def test_cmaes_is_deterministic_for_a_seed_and_stays_in_bounds():
    seen = []

    def f(v):
        seen.append(v.copy())
        return float(np.sum(v**2))

    first = cmaes(f, [0.9, 0.9], 0.5, [(0.2, 1.0), (0.1, 1.0)], 120, seed=7)
    again = cmaes(
        lambda v: float(np.sum(v**2)), [0.9, 0.9], 0.5, [(0.2, 1.0), (0.1, 1.0)], 120, seed=7
    )
    assert np.array_equal(first[0], again[0]) and first[1] == again[1]
    lo, hi = np.array([0.2, 0.1]), np.array([1.0, 1.0])
    assert all(((v >= lo) & (v <= hi)).all() for v in seen)
    assert np.allclose(first[0], lo, atol=0.01)  # the optimum on the corner, 120 evaluations


def test_analyse_a_near_percussive_patch(juno):
    """Dev patch 13 (sustain 0.02, decay 0.16 s, release 0.9 s): the release read long
    put the gate-off before the peak (at 0) and left the decay segment empty, and
    analyse raised IndexError. It now returns settings that render."""
    note, patch, _ = _DEV[12]
    assert patch["filter_sustain"] < 0.05 and patch["filter_decay"] < 0.2
    guess = analyse(_recordings([_DEV[12]])[0], SR, renderer=juno, polish=0)
    assert all(np.isfinite(v) for v in guess.values() if isinstance(v, float))
    x = juno.render(guess, round(guess["note"]), 1.0, gate=0.5)
    assert np.abs(x).max() > 1e-3


@pytest.mark.parametrize("refine", [False, True])
def test_analyse_honours_a_given_note(juno, refine):
    """A given note is the pitch: f0 is its frequency, whatever the detection would read
    (on ``_PATCHES[0]``, a saw at C2, and an octave up as a wrong note on purpose)."""
    note, patch = _PATCHES[0]
    audio = _recordings([(note, patch)])[0]
    for given in (note, note + 12):
        guess = analyse(audio, SR, refine=refine, renderer=juno, polish=0, note=given)
        assert guess["note"] == given
        assert guess["f0"] == pytest.approx(440.0 * 2.0 ** ((given - 69) / 12.0))
