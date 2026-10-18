"""Brains, rays and generations: kiln.agents.brains, sensors and evolve, offline.

The toy task's gate runs on seed 0 in the default run; the same gate on seeds 0, 1 and 2
is marked ``sim``: ``uv run pytest -m sim tests/test_agents_brains.py``.
"""

import numpy as np
import pytest
from conftest import load_example, raises_bad_type

from kiln import agents

# --- Brains


def loop_forward(brains, genes, inputs):
    """One agent at a time, in plain Python and numpy, with the weights as ``2 g - 1``."""
    out = []
    for g, x in zip(genes, inputs, strict=True):
        start = 0
        for layer, (a, b) in enumerate(zip(brains.layers, brains.layers[1:], strict=False)):
            w = 2 * g[start : start + a * b].reshape(a, b) - 1
            bias = 2 * g[start + a * b : start + a * b + b] - 1
            start += a * b + b
            last = layer == len(brains.layers) - 2
            how = brains.output if last else brains.activation
            s = x @ w + bias
            x = {
                "tanh": np.tanh,
                "relu": lambda v: np.maximum(v, 0),
                "sigmoid": lambda v: 1 / (1 + np.exp(-v)),
                "linear": lambda v: v,
            }[how](s)
        out.append(x)
    return np.array(out)


@pytest.mark.parametrize("activation", list(agents.Activation))
def test_the_batched_forward_equals_a_loop_over_agents(activation):
    rng = np.random.default_rng(1)
    brains = agents.Brains((16, 16, 4), activation, output=activation)
    genes = rng.random((50, brains.weight_count))
    inputs = rng.uniform(-1, 1, (50, 16))
    got = brains.forward(genes, inputs)
    assert got.shape == (50, 4)
    np.testing.assert_allclose(got, loop_forward(brains, genes, inputs), rtol=0, atol=1e-6)


def test_forward_reads_genome_weights_as_a_view_and_deep_nets_work():
    rng = np.random.default_rng(2)
    brains = agents.Brains((5, 7, 3, 2))
    assert brains.weight_count == 5 * 7 + 7 + 7 * 3 + 3 + 3 * 2 + 2
    pop = agents.Population(20)
    genome = agents.Genome(pop, {"size": (1, 5)}, weight_count=brains.weight_count)
    genome.randomize(rng)
    inputs = rng.random((20, 5))
    got = brains.forward(genome.weights, inputs)
    want = loop_forward(brains, genome.weights, inputs)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)
    assert np.all(np.abs(got) < 1)  # a tanh output


def test_genes_of_one_half_are_zero_weights():
    brains = agents.Brains((3, 4, 2), output="linear")
    out = brains.forward(np.full((2, brains.weight_count), 0.5), np.ones((2, 3)))
    np.testing.assert_allclose(out, 0.0, atol=1e-12)


@pytest.mark.parametrize("activation", list(agents.Activation))
def test_a_float32_forward_is_within_1e_5_of_the_loop(activation):
    rng = np.random.default_rng(6)
    brains = agents.Brains((16, 16, 4), activation, output=activation)
    genes = rng.random((200, brains.weight_count))
    inputs = rng.uniform(-1, 1, (200, 16))
    got = brains.forward(genes.astype(np.float32), inputs, dtype=np.float32)
    assert got.dtype == np.float32
    want = loop_forward(brains, genes, inputs)
    np.testing.assert_allclose(
        got, want, rtol=1e-5 if activation in ("relu", "linear") else 0, atol=1e-5
    )


def test_a_sigmoid_does_not_overflow_on_large_sums():
    brains = agents.Brains((2, 1), output="sigmoid")
    with np.errstate(over="raise"):
        out = brains.forward(np.ones((2, brains.weight_count)), [[1e6, 1e6], [-1e6, -1e6]])
    np.testing.assert_allclose(out[:, 0], [1.0, 0.0])


def test_brains_check_their_shapes_and_modes():
    with pytest.raises(ValueError, match="two or more"):
        agents.Brains((4,))
    with pytest.raises(ValueError, match="'swish' is not an Activation"):
        agents.Brains((2, 2), "swish")
    brains = agents.Brains((2, 3))
    with pytest.raises(ValueError, match="inputs needs shape"):
        brains.forward(np.zeros((4, brains.weight_count)), np.zeros((4, 3)))
    with pytest.raises(ValueError, match="weights needs shape"):
        brains.forward(np.zeros((4, 5)), np.zeros((4, 2)))
    assert "2 -> 3" in repr(brains) and "output tanh" in repr(brains)
    with pytest.raises(ValueError, match="dtype"):
        brains.forward(np.zeros((4, brains.weight_count)), np.zeros((4, 2)), dtype=np.int32)
    with pytest.raises(ValueError, match="inputs needs shape"):
        brains.forward(np.zeros((1, brains.weight_count)), np.float64(1.0))


def test_drive_turns_and_sets_the_speed():
    pop = agents.Population(3, vel=[[10.0, 0.0], [0.0, 5.0], [0.0, 0.0]])
    out = np.array([[1.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    vel = agents.drive(pop, out, 0.1, max_speed=20.0, max_turn=np.pi)
    np.testing.assert_allclose(np.linalg.norm(vel, axis=1), [20.0, 10.0, 20e-6])
    angle = np.arctan2(vel[:, 1], vel[:, 0])
    np.testing.assert_allclose(angle, [0.1 * np.pi, np.pi / 2 - 0.1 * np.pi, 0.0], atol=1e-12)
    with pytest.raises(ValueError, match="outputs needs shape"):
        agents.drive(pop, np.zeros((3, 1)), 0.1, max_speed=1, max_turn=1)
    with pytest.raises(ValueError, match="dt"):
        agents.drive(pop, out, -0.1, max_speed=1, max_turn=1)
    with pytest.raises(ValueError, match="max_turn"):
        agents.drive(pop, out, 0.1, max_speed=1, max_turn=np.inf)
    with pytest.raises(ValueError, match="max_speed must be one number"):
        agents.drive(pop, out, 0.1, max_speed=[1, 2], max_turn=1)
    with pytest.raises(ValueError, match="max_speed must be finite"):
        agents.drive(pop, out, 0.1, max_speed=-1, max_turn=1)


def test_a_bad_per_agent_value_is_named_by_its_agent_in_a_short_message():
    pop = agents.Population(300)
    out = np.zeros((300, 2))
    top = np.ones(300)
    top[217] = -1.0
    with pytest.raises(ValueError) as caught:
        agents.drive(pop, out, 0.1, max_speed=top, max_turn=1)
    message = str(caught.value)
    assert message == "max_speed must be finite and 0 or more, got -1.0 for agent 217"
    assert len(message) < 120
    with pytest.raises(ValueError, match=r"^max_speed must be finite and 0 or more, got nan$"):
        agents.drive(pop, out, 0.1, max_speed=np.nan, max_turn=1)


# --- Rays


def one_seer(target, radius, heading=(1.0, 0.0)):
    """An agent at the origin heading along ``heading``, and one food disc at ``target``."""
    return agents.Population(
        2, kinds=("forager", "food"), pos=[(0.0, 0.0), target], vel=[heading, (0, 0)], kind=[0, 1]
    ), np.array([0.0, radius])


@pytest.mark.parametrize("distance", [10.0, 37.5, 79.0])
def test_a_ray_reads_the_exact_closeness_of_a_disc_on_it(distance):
    reach, r = 100.0, 4.0
    pop, radii = one_seer((distance, 0.0), r)
    reading = agents.rays(pop, 1, 1.0, reach, kinds=("food",), radii=radii)
    assert reading.shape == (2, 1)
    assert reading[0, 0] == pytest.approx(1 - (distance - r) / reach, abs=1e-12)
    # A disc off the ray's line by d, closer than r: the ray meets it at x - sqrt(r² - d²).
    pop, radii = one_seer((distance, 3.0), r)
    reading = agents.rays(pop, 1, 1.0, reach, kinds=("food",), radii=radii)
    want = 1 - (distance - np.sqrt(r * r - 9.0)) / reach
    assert reading[0, 0] == pytest.approx(want, abs=1e-12)


def test_rays_fan_across_the_view_and_miss_what_is_off_them():
    # Five rays across 90 degrees: the middle one looks straight along the heading (+y).
    pop, radii = one_seer((0.0, 50.0), 2.0, heading=(0.0, 3.0))
    reading = agents.rays(pop, 5, np.pi / 2, 100.0, kinds=("food",), radii=radii)[0]
    np.testing.assert_allclose(reading, [0, 0, 0.52, 0, 0])
    # Ray 0 is turned furthest toward -y from the heading: 45 - 9 = 36 degrees below +x.
    a = np.radians(-36.0)
    pop, radii = one_seer((60 * np.cos(a), 60 * np.sin(a)), 1.0)
    reading = agents.rays(pop, 5, np.pi / 2, 100.0, kinds=("food",), radii=radii)[0]
    np.testing.assert_allclose(reading, [0.41, 0, 0, 0, 0])
    # The directions the rays were cast along, for drawing them: ray 0 at -36 degrees.
    ways = agents.ray_directions(pop, 5, np.pi / 2)
    assert ways.shape == (2, 5, 2)
    np.testing.assert_allclose(ways[0, 0], [np.cos(a), np.sin(a)], atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(ways, axis=-1), 1.0)
    # Behind the agent, out of reach, or of a kind not asked for: nothing.
    for target in [(-30.0, 0.0), (150.0, 0.0)]:
        pop, radii = one_seer(target, 2.0)
        assert agents.rays(pop, 3, np.pi / 2, 100.0, kinds=("food",), radii=radii)[0].max() == 0
    pop, radii = one_seer((30.0, 0.0), 2.0)
    assert agents.rays(pop, 1, 1.0, 100.0, kinds=("forager",), radii=radii)[0, 0] == 0


def test_rays_read_one_block_per_kind_then_per_field_and_never_see_their_own_body():
    pop = agents.Population(
        3,
        kinds=("forager", "food", "hunter"),
        pos=[(50.0, 50.0), (80.0, 50.0), (50.0, 10.0)],
        vel=[(1.0, 0.0), (0.0, 0.0), (0.0, 0.0)],
        kind=[0, 1, 2],
    )
    field = agents.Field((10, 10), (100, 100))
    field.values[:] = np.arange(10)[:, None]  # rises with x
    reading = agents.rays(
        pop, 4, 2 * np.pi, 45.0, kinds=("food", "hunter"), fields=(field,), radii=5.0
    )
    assert reading.shape == (3, 12)
    # The forager's rays point at -135, -45, 45 and 135 degrees: none hits food dead
    # ahead, and the hunter 40 below is 45 degrees off rays 0 and 1, 28 from either.
    assert reading[0, :8].max() == 0.0
    tips = reading[0, 8:]
    assert tips[1] > tips[0] and tips[2] > tips[3]  # the field is higher to the right
    # With a straight-ahead ray, food 30 ahead with a body of 5 is 25 / 45 away.
    near = agents.rays(pop, 1, 1.0, 45.0, kinds=("food", "forager"), radii=5.0)
    assert near[0, 0] == pytest.approx(1 - 25 / 45)
    assert near[0, 1] == 0.0  # the forager does not see itself
    # who= casts rays from the marked agents only, one row each, and they still see the rest.
    only = agents.rays(
        pop,
        4,
        2 * np.pi,
        45.0,
        kinds=("food", "hunter"),
        fields=(field,),
        radii=5.0,
        who=pop.kind == 0,
    )
    np.testing.assert_array_equal(only, reading[:1])
    hunter = agents.rays(pop, 1, 1.0, 45.0, kinds=("forager",), radii=5.0, who=pop.kind == 2)
    assert hunter.shape == (1, 1)


@pytest.mark.kiln_messages
def test_a_field_tip_past_the_world_follows_the_fields_edge():
    pop = agents.Population(1, pos=[(95.0, 50.0)], vel=[(1.0, 0.0)])
    field = agents.Field((10, 10), (100, 100))
    field.values[:] = np.arange(10)[:, None]  # rises with x
    wrapped = agents.rays(pop, 1, 0.1, 30.0, fields=(field,))[0, 0]
    assert wrapped == pytest.approx(field.sample([(25.0, 50.0)])[0])  # 125 wraps to 25
    field.edge = "closed"
    assert agents.rays(pop, 1, 0.1, 30.0, fields=(field,))[0, 0] == pytest.approx(9.0)
    flow = agents.FlowField((10, 10), (100, 100))
    with raises_bad_type(ValueError, match="FlowField", param="fields"):
        agents.rays(pop, 1, 0.1, 30.0, fields=(flow,))


@pytest.mark.kiln_messages
def test_an_agent_inside_a_body_reads_one_and_rays_check_their_arguments():
    pop, radii = one_seer((1.0, 0.0), 5.0, heading=(-1.0, 0.0))
    assert agents.rays(pop, 3, np.pi, 50.0, kinds=("food",), radii=radii)[0].tolist() == [1, 1, 1]
    with pytest.raises(ValueError, match="not kinds"):
        agents.rays(pop, 3, np.pi, 50.0, kinds=("rock",))
    with pytest.raises(ValueError, match="k is the number"):
        agents.rays(pop, 0, np.pi, 50.0)
    with raises_bad_type(ValueError, match="a whole number", param="k"):
        agents.rays(pop, 2.7, np.pi, 50.0)
    with pytest.raises(ValueError, match="each be given once"):
        agents.rays(pop, 3, np.pi, 50.0, kinds=("food", "food"))
    with pytest.raises(ValueError, match="who must be a boolean mask"):
        agents.rays(pop, 3, np.pi, 50.0, who=[0, 1])
    with pytest.raises(ValueError, match="fov"):
        agents.rays(pop, 3, 7.0, 50.0)
    with pytest.raises(ValueError, match="reach"):
        agents.rays(pop, 3, 1.0, 0.0)
    with pytest.raises(ValueError, match="radii"):
        agents.rays(pop, 3, 1.0, 5.0, kinds=("food",), radii=-1.0)
    assert agents.rays(pop, 3, 1.0, 5.0).shape == (2, 0)


# --- Generations


def test_next_generation_keeps_the_elite_and_breeds_the_rest():
    rng = np.random.default_rng(3)
    genes = rng.random((20, 6))
    fitness = np.arange(20.0)
    new = agents.next_generation(genes, fitness, rng, elite=0.1, mutation=0.0)
    assert new.shape == genes.shape
    np.testing.assert_array_equal(new[:2], genes[[19, 18]])  # ceil(0.1 * 20), best first
    # Without mutation, every child's gene comes from some parent's same gene.
    for column in range(6):
        assert np.isin(new[2:, column], genes[:, column]).all()
    mutated = agents.next_generation(genes, fitness, rng, mutation=1.0, sigma=0.3)
    assert ((mutated >= 0) & (mutated <= 1)).all()
    # 0.07 of 100 is 7, though 0.07 * 100 is a hair above 7 in floating point.
    genes = rng.random((100, 2))
    new = agents.next_generation(genes, np.arange(100.0), rng, elite=0.07, mutation=0.0)
    np.testing.assert_array_equal(new[:7], genes[99:92:-1])
    moved = agents.next_generation(genes, np.arange(100.0), rng, elite=0.07, mutation=1.0)
    assert (moved[:, None] == genes[None]).all(axis=2).any(axis=1).sum() == 7  # all else moved
    for selection in agents.Selection:
        assert agents.next_generation(genes[:0], [], rng, selection=selection).shape == (0, 2)


@pytest.mark.parametrize("selection", list(agents.Selection))
def test_selection_favours_the_fit(selection):
    rng = np.random.default_rng(4)
    genes = np.arange(100.0)[:, None] / 100  # a gene that is the agent's rank
    fitness = np.arange(100.0) - 30  # negative fitness is fine for both
    new = agents.next_generation(
        genes, fitness, rng, elite=0, selection=selection, crossover=None, mutation=0
    )
    assert new.mean() > genes.mean() + 0.1
    flat = agents.next_generation(genes, np.ones(100), rng, selection=selection, mutation=0)
    assert abs(flat.mean() - genes.mean()) < 0.1  # all equal: no one is favoured
    huge = (np.arange(100.0) - 30) * 1e306  # the odds sum past 1e308: still no overflow
    with np.errstate(over="raise", invalid="raise"):
        big = agents.next_generation(
            genes, huge, rng, elite=0, selection=selection, crossover=None, mutation=0
        )
    assert big.mean() > genes.mean() + 0.1


def test_next_generation_checks_its_arguments():
    rng = np.random.default_rng(5)
    genes = rng.random((10, 3))
    with pytest.raises(ValueError, match="one score per agent"):
        agents.next_generation(genes, np.ones(9), rng)
    with pytest.raises(ValueError, match="finite"):
        agents.next_generation(genes, np.full(10, np.nan), rng)
    with pytest.raises(ValueError, match="elite"):
        agents.next_generation(genes, np.ones(10), rng, elite=1.5)
    with pytest.raises(ValueError, match="'best' is not a Selection"):
        agents.next_generation(genes, np.ones(10), rng, selection="best")
    with pytest.raises(ValueError, match="mutation"):
        agents.next_generation(genes, np.ones(10), rng, mutation=2)
    with pytest.raises(ValueError, match="tournament_size"):
        agents.next_generation(genes, np.ones(10), rng, tournament_size=0)


# --- The toy task: rays, brains and generations together

LANE = 2500.0  # each forager runs alone in its own lane, too far apart to see another's food
K, REACH, FOOD = 9, 150.0, 12.0


def forage(genes, brains, course, steps=500, dt=1 / 20):
    """Food eaten by each forager in ``steps``: each meets the same course of food.

    A forager's m-th piece of food appears at offset ``course[m]`` from where it is when
    it ate the one before, so the score depends on its brain alone, and the best of a
    generation can't be a lucky draw of the food.
    """
    n = len(genes)
    pop = agents.Population(2 * n, kinds=("forager", "food"), kind=[0] * n + [1] * n)
    pop.pos[:n, 0] = np.arange(n) * LANE
    pop.vel[:n, 0] = 1.0
    eaten = np.zeros(n, np.int64)
    pop.pos[n:] = pop.pos[:n] + course[0]
    idle = np.zeros((n, 2))
    forager = pop.kind == 0
    for _ in range(steps):
        near = agents.rays(pop, K, 2 * np.pi, REACH, kinds=("food",), radii=FOOD, who=forager)
        out = np.vstack([brains.forward(genes, near), idle])
        pop.vel[:n] = agents.drive(pop, out, dt, max_speed=80.0, max_turn=6.0)[:n]
        pop.pos[:n] += pop.vel[:n] * dt
        got = np.flatnonzero(np.linalg.norm(pop.pos[:n] - pop.pos[n:], axis=1) < FOOD + 3)
        eaten[got] += 1
        pop.pos[n + got] = pop.pos[got] + course[eaten[got]]
    return eaten


def learn_to_find_food(seed):
    """16 generations of 40 foragers on the toy task; asserts they learned."""
    rng = np.random.default_rng(seed)
    ahead = np.random.default_rng(99)
    angle, dist = ahead.uniform(-np.pi, np.pi, 200), ahead.uniform(80, 150, 200)
    course = np.column_stack([np.cos(angle), np.sin(angle)]) * dist[:, None]
    brains = agents.Brains((K, 4, 2))
    genes = rng.random((40, brains.weight_count))
    best, mean = [], []
    for _ in range(16):
        fitness = forage(genes, brains, course)
        best.append(int(fitness.max()))
        mean.append(float(fitness.mean()))
        genes = agents.next_generation(genes, fitness, rng, elite=0.1, mutation=0.1, sigma=0.15)
    print(f"\nseed {seed}: best {best}\nmean {np.round(mean, 2).tolist()}")
    # The course is fixed and the elite kept, so the best can't fall; the mean must climb.
    assert all(b >= a for a, b in zip(best, best[1:], strict=False)), f"seed {seed}: {best}"
    assert mean[15] >= 3 * mean[0], f"seed {seed}: mean {mean[0]:.2f} -> {mean[15]:.2f}"
    assert mean[15] >= 2.5, f"seed {seed}: mean at generation 15 is {mean[15]:.2f}"


def test_generations_of_brains_learn_to_find_food():
    learn_to_find_food(0)


@pytest.mark.sim
def test_generations_of_brains_learn_to_find_food_from_three_seeds():
    for seed in (0, 1, 2):
        learn_to_find_food(seed)


def test_the_neuroevolution_world_breeds_a_new_generation_when_its_time_is_up(monkeypatch):
    module = load_example("24_neuroevolution.py")
    monkeypatch.setattr(module, "GENERATION", 2.0)
    world = module.World(seed=1)
    before = world.genome.weights[world.forager].copy()
    for _ in range(121):
        world.step(1 / 60)
    assert world.generation == 1 and len(world.history) == 1
    assert world.history[0][0] >= world.history[0][1]  # the best is at least the mean
    assert not np.array_equal(world.genome.weights[world.forager], before)
    assert world.time < 2.0  # the new generation's clock started again
