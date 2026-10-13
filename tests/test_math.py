"""kiln.math: random, simplex noise (scalar and numpy) and number helpers."""

import math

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
    kiln.random_seed(7)
    a = [kiln.random(10) for _ in range(5)] + [kiln.random(-2, 2) for _ in range(5)]
    kiln.random_seed(7)
    b = [kiln.random(10) for _ in range(5)] + [kiln.random(-2, 2) for _ in range(5)]
    assert a == b
    assert all(0 <= v < 10 for v in a[:5])
    assert all(-2 <= v <= 2 for v in a[5:])


def test_random_uniform_and_gaussian():
    kiln.random_seed(1)
    u = [kiln.random() for _ in range(500)]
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
    assert math.radians(180) == pytest.approx(np.pi)
    assert math.degrees(np.pi / 2) == pytest.approx(90)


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
    assert [kiln.next_power_of_two(n) for n in (0, 1, 2, 3, 17, 64, 65)] == [
        1,
        1,
        2,
        4,
        32,
        64,
        128,
    ]


# Reference values from the C simplex noise (_slang_library_noise1..4), compiled with clang++ at
# float32 on 2026-10-09: coordinates (1 to 4 of them) and the signed noise at that point.
_OF_NOISE_GOLDEN = [
    ((0.300000012,), 0.39961064),
    ((20.0263367,), 0.03940795),
    ((9.04870605,), -0.09651044),
    ((-1.58422887,), -0.38072065),
    ((5.99313307,), -0.00686571),
    ((2.44958448,), 0.03883570),
    ((7.34902906,), -0.27548864),
    ((12.7474365,), 0.11828239),
    ((4.28338575,), -0.07179467),
    ((19.7741089,), -0.30973610),
    ((5.30740309,), -0.46409211),
    ((8.83676147,), 0.28966391),
    ((-8.7253418,), -0.31018811),
    ((5.08630323,), -0.16820100),
    ((20.3838501,), 0.46403423),
    ((-1.48123205,), -0.39476520),
    ((3.17697096,), -0.14913344),
    ((18.9721069,), 0.04867893),
    ((17.5397644,), -0.18507960),
    ((1.12985194,), 0.03184132),
    ((0.300000012, 1.70000005), 0.36976653),
    ((9.51791382, 8.80151367), -0.42980438),
    ((-0.763916373, 11.7495117), 0.25027275),
    ((13.5059509, -3.69360399), 0.63327312),
    ((14.0603027, 11.5613708), 0.49813557),
    ((-7.69125414, -2.58673143), 0.31565773),
    ((5.43420362, 13.7906799), -0.10133908),
    ((9.98345947, -2.62976122), -0.42505074),
    ((2.96273756, 5.79583693), 0.13734406),
    ((20.4309998, 19.3959961), -0.14321679),
    ((-6.40585375, 20.4039917), 0.09319684),
    ((2.39739943, 19.6761475), -0.15924942),
    ((-3.37957811, 0.911040902), 0.13932171),
    ((4.47106886, -7.63311815), -0.83460581),
    ((18.6773071, -3.91836596), -0.39827272),
    ((10.0841675, 14.5913086), -0.58533406),
    ((8.74475098, -4.85083055), -0.13280298),
    ((12.5139771, -8.55688477), 0.38562036),
    ((-6.85491991, 2.81579542), -0.01187693),
    ((-0.119842887, 0.982909799), -0.63569248),
    ((0.300000012, 1.70000005, 2.20000005), 0.40999350),
    ((0.146117806, 9.24188232, 12.1244202), -0.54655236),
    ((16.957489, 20.0986633, 12.678772), 0.21088132),
    ((6.12039137, 5.21813917, -3.36218309), 0.43174377),
    ((0.734801888, 11.4629517, -1.47711217), 0.56306577),
    ((20.4538879, 15.8803711, 0.266051888), -0.18024182),
    ((17.5759277, 4.92242384, 1.05706751), -0.28024095),
    ((10.6412659, 1.16418421, 4.68392897), -0.28469422),
    ((15.5233154, 7.52297926, 14.3784485), 0.53874344),
    ((14.0223083, 18.975769, 5.16000319), 0.50259584),
    ((19.961792, 11.7792664, -6.322083), -0.25581244),
    ((2.77917433, 0.188232064, -4.44342089), 0.68932194),
    ((-1.37869298, 10.6746826, 20.238739), 0.02191305),
    ((18.9377747, 3.6452632, 13.3297119), -0.48419431),
    ((-3.42489672, 12.661377, 16.4397583), -0.44021183),
    ((9.36914062, -8.84207153, 4.52920485), -0.07442703),
    ((1.24017298, -3.33975267, 0.751739144), 0.22975898),
    ((20.7866821, -7.493958, 18.7986145), -0.37659422),
    ((17.3772583, 17.0609436, 12.7405701), -0.10296186),
    ((4.74755812, 0.43954432, 14.3747864), 0.21236154),
    ((0.300000012, 1.70000005, 2.20000005, 0.899999976), 0.00836425),
    ((12.6540527, 15.675293, -6.91030931, 16.0392151), 0.06117244),
    ((9.82965088, 11.9701538, -6.52029467, -5.78970385), -0.21645902),
    ((0.750823617, 1.90072596, 15.3676758, 16.9538269), 0.10888701),
    ((7.38473463, 7.60171461, 11.8296204, 13.3146057), -0.56260359),
    ((-4.87371874, 20.7702026, 5.22729445, 18.0703125), -0.44000894),
    ((-1.10769689, -8.11880493, 7.05514479, -0.301575065), 0.50515276),
    ((16.7139587, 6.90866041, 5.28085279, -4.15182543), -0.03101095),
    ((0.831847787, -8.45800781, 19.190918, 16.3065491), 0.28292993),
    ((6.28976393, -7.09204149, 11.7344055, 13.467041), 0.20932131),
    ((17.0266113, 18.7862549, 19.3653259, 10.3011475), -0.15847248),
    ((19.4733582, 4.33053541, 19.3877563, -4.1760869), -0.12335878),
    ((-6.35641527, -3.71511889, 14.7991333, 8.06451416), 0.01396585),
    ((1.72952235, 14.7057495, 6.63445997, 14.5350037), -0.72540134),
    ((14.1939697, 12.1775208, 3.80868483, 10.1972351), -0.19008525),
    ((13.3654175, 20.5335388, 10.4618225, 2.93481398), -0.38396791),
    ((14.5313416, 5.07302809, 20.8022461, 6.51910353), -0.02301884),
    ((4.53195143, -3.71923876, -8.54910278, 11.0779724), -0.16409361),
    ((7.85440016, 19.0476379, 1.28320277, -8.93270874), 0.41786990),
    ((10.2251587, -0.61514318, -1.2235111, 10.7364807), -0.07807887),
]


@pytest.mark.parametrize(("coords", "expected"), _OF_NOISE_GOLDEN)
def test_signed_noise_matches_of_reference(coords, expected):
    assert kiln.signed_noise(*coords) == pytest.approx(expected, abs=1e-5)
    arrays = [np.array([c, c]) for c in coords]
    np.testing.assert_allclose(kiln.signed_noise(*arrays), [expected] * 2, atol=1e-5)
    assert kiln.noise(*coords) == pytest.approx(expected * 0.5 + 0.5, abs=1e-5)
