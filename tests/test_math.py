"""kiln.math: random, simplex noise (scalar and numpy) and number helpers."""

import numpy as np
import pytest

import kiln


def test_noise_is_deterministic():
    for args in [(1.3,), (1.3, 2.7), (1.3, 2.7, -4.1), (1.3, 2.7, -4.1, 9.9)]:
        assert kiln.noise(*args) == kiln.noise(*args)
    assert kiln.noise(0.5, 0.5) != kiln.noise(0.5, 0.6)


@pytest.mark.parametrize("dims", [1, 2, 3, 4])
def test_noise_range_dense_sample(dims):
    rng = np.random.default_rng(dims)
    coords = [rng.uniform(-300, 300, 200_000) for _ in range(dims)]
    n = kiln.noise(*coords)
    s = kiln.signed_noise(*coords)
    assert n.min() >= 0.0 and n.max() <= 1.0
    assert s.min() >= -1.0 and s.max() <= 1.0
    np.testing.assert_allclose(n, s * 0.5 + 0.5, atol=1e-12)
    # It really varies: not a constant and not stuck at one end.
    assert n.std() > 0.1


@pytest.mark.parametrize("dims", [1, 2, 3, 4])
def test_noise_is_continuous(dims):
    rng = np.random.default_rng(10 + dims)
    coords = [rng.uniform(-50, 50, 5000) for _ in range(dims)]
    dx = 1e-4
    shifted = [coords[0] + dx, *coords[1:]]
    diff = np.abs(kiln.signed_noise(*coords) - kiln.signed_noise(*shifted))
    assert diff.max() < 0.01


@pytest.mark.parametrize("dims", [1, 2, 3, 4])
def test_scalar_matches_vectorised(dims):
    rng = np.random.default_rng(20 + dims)
    coords = [rng.uniform(-100, 100, 1500) for _ in range(dims)]
    vec = kiln.noise(*coords)
    assert isinstance(vec, np.ndarray) and vec.shape == (1500,)
    scalar = np.array([kiln.noise(*(float(c[i]) for c in coords)) for i in range(1500)])
    assert np.abs(vec - scalar).max() < 1e-6


def test_vectorised_keeps_shape_and_broadcasts():
    xs = np.linspace(0, 5, 7)[None, :]
    ys = np.linspace(0, 5, 4)[:, None]
    out = kiln.noise(xs, ys)
    assert out.shape == (4, 7)
    assert out[2, 3] == pytest.approx(kiln.noise(float(xs[0, 3]), float(ys[2, 0])), abs=1e-9)


def test_noise_returns_python_float_for_scalars():
    assert type(kiln.noise(0.3, 0.4)) is float


def test_seed_random_repeats_and_ranges():
    kiln.seed_random(7)
    a = [kiln.random(10) for _ in range(5)] + [kiln.random(-2, 2) for _ in range(5)]
    kiln.seed_random(7)
    b = [kiln.random(10) for _ in range(5)] + [kiln.random(-2, 2) for _ in range(5)]
    assert a == b
    assert all(0 <= v < 10 for v in a[:5])
    assert all(-2 <= v <= 2 for v in a[5:])


def test_random_uniform_and_gaussian():
    kiln.seed_random(1)
    u = [kiln.random_uniform() for _ in range(500)]
    assert all(0 <= v <= 1 for v in u)
    g = np.array([kiln.random_gaussian(5, 2) for _ in range(5000)])
    assert g.mean() == pytest.approx(5, abs=0.2)
    assert g.std() == pytest.approx(2, abs=0.2)


def test_map():
    assert kiln.map(5, 0, 10, 0, 100) == 50
    assert kiln.map(15, 0, 10, 0, 100) == 150  # unclamped extrapolates
    assert kiln.map(15, 0, 10, 0, 100, clamp=True) == 100
    assert kiln.map(-5, 0, 10, 0, 100, clamp=True) == 0
    assert kiln.map(15, 0, 10, 100, 0, clamp=True) == 0  # reversed output range
    assert kiln.map(3, 4, 4, 7, 9) == 7  # empty input range gives out_min
    np.testing.assert_allclose(kiln.map(np.array([0.0, 5.0]), 0, 10, 0, 1), [0, 0.5])


def test_clamp_lerp_dist():
    assert kiln.clamp(5, 0, 3) == 3
    assert kiln.clamp(-1, 0, 3) == 0
    assert kiln.clamp(2, 0, 3) == 2
    assert kiln.lerp(10, 20, 0) == 10
    assert kiln.lerp(10, 20, 1) == 20
    assert kiln.lerp(10, 20, 1.5) == 25
    assert kiln.dist(0, 0, 3, 4) == 5
    assert kiln.dist_squared(0, 0, 3, 4) == 25


def test_angles():
    assert kiln.deg_to_rad(180) == pytest.approx(np.pi)
    assert kiln.rad_to_deg(np.pi / 2) == pytest.approx(90)


def test_wrap_normalize_in_range_sign():
    assert kiln.wrap(370, 0, 360) == 10
    assert kiln.wrap(-10, 0, 360) == 350
    assert kiln.wrap(5, 5, 5) == 5
    assert kiln.normalize(5, 0, 10) == 0.5
    assert kiln.normalize(5, 3, 3) == 0
    assert kiln.in_range(3, 0, 3) and not kiln.in_range(3.1, 0, 3)
    assert (kiln.sign(-4), kiln.sign(0), kiln.sign(2.5)) == (-1, 0, 1)


def test_powers_of_two():
    assert [kiln.is_power_of_two(n) for n in (0, 1, 2, 3, 64, 100)] == [
        False, True, True, False, True, False,
    ]  # fmt: skip
    assert [kiln.next_pow2(n) for n in (0, 1, 2, 3, 17, 64, 65)] == [1, 1, 2, 4, 32, 64, 128]
