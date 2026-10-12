"""kiln.agents life cycle: genomes, metabolism, reproduction, death and selection.

All of it is numpy: nothing here opens a window. The river run (20k steps) is marked
``sim`` and left out of the default run and of CI's; run it, with the Meadow's runs in
``test_meadow.py``, with ``uv run pytest -m sim``.
"""

import numpy as np
import pytest

from kiln import agents

GENES = {"size": (2.0, 9.0), "speed": (20.0, 90.0), "sight": (80.0, 10.0)}


def population(n=6, **fields):
    fields.setdefault("energy", np.ones(n))
    return agents.Population(n, kinds=("grazer", "hunter"), **fields)


# Genomes.


def test_a_genome_adds_genes_to_the_population_and_maps_them_to_traits():
    pop = population(4)
    genome = agents.Genome(pop, GENES, weight_count=3)
    assert pop.has_field("genome")
    assert pop.genome.shape == (4, 6) and pop.genome.dtype == np.float64
    assert not pop.genome.any()  # zeros until randomized
    assert genome.names == ("size", "speed", "sight")
    assert genome.gene_count == 6 and genome.weight_count == 3
    assert genome.ranges == GENES and genome.ranges is not genome._ranges
    pop.genome[:, :3] = [[0.0, 0.5, 1.0]] * 4
    assert genome.trait("size").tolist() == [2.0] * 4
    assert genome.trait("speed").tolist() == [55.0] * 4
    assert genome.trait("sight").tolist() == [10.0] * 4  # a range can run downward
    assert genome["speed"].tolist() == [0.5] * 4
    genome["speed"][0] = 0.25  # a view of the column
    assert pop.genome[0, 1] == 0.25
    genome["size"] = 0.75  # one value for every agent
    assert pop.genome[:, 0].tolist() == [0.75] * 4
    assert "speed" in genome and "colour" not in genome
    assert genome.weights.shape == (4, 3) and np.shares_memory(genome.weights, pop.genome)
    assert "3 weights of 4 agents" in repr(genome)


def test_randomize_draws_every_gene_uniformly_from_the_generator():
    pop = population(2000)
    genome = agents.Genome(pop, GENES, weight_count=2)
    genome.randomize(np.random.default_rng(1))
    assert 0.0 <= pop.genome.min() and pop.genome.max() < 1.0
    assert np.allclose(pop.genome.mean(axis=0), 0.5, atol=0.02)
    again = population(2000)
    agents.Genome(again, GENES, weight_count=2).randomize(np.random.default_rng(1))
    assert np.array_equal(again.genome, pop.genome)


def test_genes_follow_their_agents_through_kill_and_spawn():
    pop = population(10)
    genome = agents.Genome(pop, GENES)
    genome.randomize(np.random.default_rng(2))
    by_id = dict(zip(pop.id.tolist(), genome.trait("speed").tolist(), strict=True))
    pop.kill(np.arange(10) % 3 == 0)
    assert genome.trait("speed").tolist() == [by_id[i] for i in pop.id.tolist()]
    pop.spawn(2, genome=[[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert genome.trait("speed")[-2:].tolist() == [90.0, 20.0]
    pop.spawn(1)
    assert not pop.genome[-1].any()  # unvalued fields start at zero


def test_a_genome_adopts_a_genome_field_the_population_was_made_with():
    pop = population(3, genome=np.full((3, 2), 0.5))
    genome = agents.Genome(pop, {"size": (0, 10), "speed": (0, 2)})
    assert genome.trait("size").tolist() == [5.0] * 3
    with pytest.raises(ValueError, match="shape"):
        agents.Genome(population(3, genome=np.zeros((3, 4))), {"size": (0, 1)})
    with pytest.raises(ValueError, match="float"):
        agents.Genome(population(3, genome=np.zeros((3, 1), np.int64)), {"size": (0, 1)})


def test_a_genome_wont_take_over_a_plain_attribute_and_changes_nothing():
    pop = population(3)
    pop.genome = np.zeros((3, 1))  # a plain attribute, which kill would not keep in step
    with pytest.raises(ValueError, match="not a field"):
        agents.Genome(pop, {"size": (0, 1)})
    assert not pop.has_field("genome") and pop.genome.shape == (3, 1)


@pytest.mark.parametrize(
    "genes, weight_count, match",
    [
        ({}, 0, "at least one"),
        ({"size": (0, np.inf)}, 0, "finite"),
        ({"size": (0, 1)}, -1, "weight_count"),
    ],
)
def test_bad_genomes_raise_and_add_no_field(genes, weight_count, match):
    pop = population(2)
    with pytest.raises(ValueError, match=match):
        agents.Genome(pop, genes, weight_count=weight_count)
    assert not pop.has_field("genome")


def test_an_unknown_gene_raises():
    genome = agents.Genome(population(2), GENES)
    with pytest.raises(ValueError, match="not a gene"):
        genome.trait("colour")
    with pytest.raises(KeyError, match="not a gene"):
        genome["colour"]
    with pytest.raises(KeyError, match="not a gene"):
        genome["colour"] = 0.5


def test_a_genome_only_weights_has_no_named_genes():
    pop = population(2)
    genome = agents.Genome(pop, {}, weight_count=5)
    assert genome.names == () and genome.weights.shape == (2, 5) and genome.gene_count == 5


# Metabolism.


def test_metabolize_takes_the_cost_of_living_out_of_energy():
    pop = population(3, energy=np.array([1.0, 2.0, 3.0]))
    agents.metabolize(pop, 0.5, 0.2)
    assert np.allclose(pop.energy, [0.9, 1.9, 2.9])
    agents.metabolize(pop, 0.5, [0.0, 2.0, 4.0])
    assert np.allclose(pop.energy, [0.9, 0.9, 0.9])
    agents.metabolize(pop, 0.0, 9.0)
    assert np.allclose(pop.energy, 0.9)


@pytest.mark.parametrize(
    "dt, cost, match",
    [(-0.1, 1.0, "dt"), (0.1, -1.0, "0 or more"), (0.1, np.nan, "finite"), (0.1, [1, 2], "one")],
)
def test_bad_metabolism_raises(dt, cost, match):
    pop = population(3)
    with pytest.raises(ValueError, match=match):
        agents.metabolize(pop, dt, cost)
    assert (pop.energy == 1.0).all()


def test_the_life_cycle_needs_an_energy_field():
    pop = agents.Population(3)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="energy field"):
        agents.metabolize(pop, 0.1, 1.0)
    with pytest.raises(ValueError, match="energy field"):
        agents.reproduce(pop, np.ones(3, bool), rng=rng)


def test_a_plain_attribute_or_an_int_field_is_refused_and_nothing_changes():
    rng = np.random.default_rng(0)
    pop = agents.Population(3)
    pop.energy = np.full(3, 4.0)  # a plain attribute, not a field
    with pytest.raises(ValueError, match="energy field"):
        agents.metabolize(pop, 0.1, 1.0)
    with pytest.raises(ValueError, match="energy field"):
        agents.reproduce(pop, [0], rng=rng)
    assert pop.energy.tolist() == [4.0] * 3 and len(pop) == 3
    whole = agents.Population(3, energy=np.full(3, 4))
    with pytest.raises(ValueError, match="float energy"):
        agents.metabolize(whole, 0.1, 1.0)
    with pytest.raises(ValueError, match="float energy"):
        agents.reproduce(whole, [0], rng=rng)
    assert whole.energy.tolist() == [4] * 3 and len(whole) == 3
    # An int genome would silently stop mutation: reproduce refuses it before anything.
    pop = population(3, genome=np.zeros((3, 2), np.int64))
    with pytest.raises(ValueError, match="must be float"):
        agents.reproduce(pop, [0, 1], rng=rng, mutation=1.0)
    assert len(pop) == 3 and (pop.energy == 1.0).all()


# Reproduction.


def test_reproduce_conserves_energy_parent_plus_child_is_what_the_parent_had():
    rng = np.random.default_rng(3)
    n = 1000
    pop = population(n, energy=rng.uniform(0.0, 5.0, n), pos=rng.uniform(0, 100, (n, 2)))
    pop.kind[::4] = 1
    before = pop.energy.copy()
    total = pop.energy.sum()
    parents = np.flatnonzero(pop.energy > 2.0)
    children = agents.reproduce(pop, pop.energy > 2.0, rng=rng, share=0.3)
    assert children.tolist() == list(range(n, n + len(parents)))
    # Each pair adds up to the parent's energy before, to rounding.
    pair = pop.energy[parents] + pop.energy[children]
    assert np.allclose(pair, before[parents], rtol=1e-15, atol=0)
    assert np.allclose(pop.energy[children], 0.3 * before[parents], rtol=1e-15, atol=0)
    assert pop.energy.sum() == pytest.approx(total, rel=1e-13)
    # Children are of their parent's kind, where it is, moving as it moves, with new ids.
    assert (pop.kind[children] == pop.kind[parents]).all()
    assert (pop.pos[children] == pop.pos[parents]).all()  # spread 0
    assert (pop.vel[children] == pop.vel[parents]).all()
    assert pop.id[children].min() == n


def test_children_spawn_near_their_parent_with_mutated_genes():
    rng = np.random.default_rng(4)
    n = 4000
    pop = population(n, pos=np.full((n, 2), 50.0))
    genome = agents.Genome(pop, GENES)
    genome.randomize(rng)
    children = agents.reproduce(pop, np.arange(n), rng=rng, mutation=0.25, sigma=0.05, spread=2.0)
    offset = pop.pos[children] - 50.0
    assert offset.std() == pytest.approx(2.0, rel=0.05)
    changed = pop.genome[children] != pop.genome[:n]
    assert changed.mean() == pytest.approx(0.25, abs=0.02)  # the odds per gene
    step = (pop.genome[children] - pop.genome[:n])[changed]
    assert np.abs(step).mean() == pytest.approx(0.05 * np.sqrt(2 / np.pi), rel=0.1)
    assert 0.0 <= pop.genome.min() and pop.genome.max() <= 1.0


def test_mutation_reflects_genes_back_into_the_unit_range_without_piling_at_the_ends():
    rng = np.random.default_rng(5)
    pop = population(20000, genome=np.tile([0.0, 1.0, 0.5], (20000, 1)))
    agents.reproduce(pop, np.ones(20000, bool), rng=rng, mutation=1.0, sigma=0.3)
    child = pop.genome[20000:]
    assert 0.0 <= child.min() and child.max() <= 1.0
    assert not (child == 0.0).any() and not (child == 1.0).any()  # nothing stuck on an end
    assert child[:, 2].mean() == pytest.approx(0.5, abs=0.01)  # unbiased in the middle
    big = population(1000, genome=np.full((1000, 1), 0.5))
    agents.reproduce(big, np.ones(1000, bool), rng=rng, mutation=1.0, sigma=50.0)
    assert 0.0 <= big.genome.min() and big.genome.max() <= 1.0


def test_no_mutation_copies_the_genes_exactly():
    rng = np.random.default_rng(6)
    pop = population(50)
    agents.Genome(pop, GENES).randomize(rng)
    agents.reproduce(pop, np.ones(50, bool), rng=rng, mutation=0.0)
    assert np.array_equal(pop.genome[50:], pop.genome[:50])


def test_uniform_crossover_mixes_genes_with_the_nearest_neighbour_of_the_same_kind():
    rng = np.random.default_rng(7)
    # Pairs of agents 1 apart, 100 apart from the next pair: each one's mate is its pair.
    pos = np.zeros((400, 2))
    pos[:, 0] = np.repeat(np.arange(200) * 100.0, 2) + np.tile([0.0, 1.0], 200)
    pop = population(400, pos=pos, genome=np.zeros((400, 32)))
    pop.genome[1::2] = 1.0  # the left of each pair has all zeros, the right all ones
    pop.sense(10.0)
    agents.reproduce(pop, np.arange(0, 400, 2), rng=rng, mutation=0.0, crossover="uniform")
    child = pop.genome[400:]
    assert set(np.unique(child).tolist()) == {0.0, 1.0}  # every gene from one parent
    assert child.mean() == pytest.approx(0.5, abs=0.02)  # even odds
    # A mate must be of the parent's kind; with none in sight, a parent breeds alone.
    pop = population(2, pos=[[0.0, 0.0], [1.0, 0.0]], kind=[0, 1], genome=[[0.0], [1.0]])
    pop.sense(10.0)
    agents.reproduce(pop, [0, 1], rng=rng, mutation=0.0, crossover=agents.Crossover.UNIFORM)
    assert pop.genome[2:, 0].tolist() == [0.0, 1.0]


def test_crossover_needs_senses_and_a_crossover():
    rng = np.random.default_rng(8)
    pop = population(4, genome=np.zeros((4, 2)))
    with pytest.raises(ValueError, match="pop.sense"):
        agents.reproduce(pop, np.ones(4, bool), rng=rng, crossover="uniform")
    pop.sense(1.0)
    with pytest.raises(ValueError, match="'one_point' is not a Crossover: use one of 'uniform'"):
        agents.reproduce(pop, np.ones(4, bool), rng=rng, crossover="one_point")
    assert len(pop) == 4 and (pop.energy == 1.0).all()


def test_crossover_without_genes_needs_no_senses():
    pop = population(4)
    children = agents.reproduce(pop, [0, 1], rng=np.random.default_rng(8), crossover="uniform")
    assert children.tolist() == [4, 5]


def die_then_breed(n=6):
    """Pairs of agents 1 apart, 100 apart from the next pair; the left one has all zeros."""
    pos = np.zeros((n, 2))
    pos[:, 0] = np.repeat(np.arange(n // 2) * 100.0, 2) + np.tile([0.0, 1.0], n // 2)
    pop = population(n, pos=pos, genome=np.zeros((n, 16)))
    pop.genome[1::2] = 1.0
    pop.sense(10.0)
    return pop


def test_die_then_reproduce_with_crossover_raises_and_says_the_order():
    pop = die_then_breed()
    agents.die(pop, [5])  # clears pop.senses
    with pytest.raises(ValueError, match="spawn, kill and die clear.*mates="):
        agents.reproduce(pop, [0, 2], rng=np.random.default_rng(9), crossover="uniform")
    assert len(pop) == 5 and (pop.energy == 1.0).all()


def test_mates_chosen_before_die_cross_after_it():
    rng = np.random.default_rng(9)
    pop = die_then_breed()
    dead = np.zeros(6, bool)
    dead[[3, 4]] = True  # the second pair's mate dies, and the third pair's parent
    near = pop.senses.nearest_of("grazer")[0]
    mate = np.where(near >= 0, pop.id[near], -1)[~dead]
    agents.die(pop, dead)
    assert pop.senses is None
    mates = pop.index_of(mate)
    assert mates.tolist() == [1, 0, -1, -1]  # a dead mate is -1
    children = agents.reproduce(
        pop, [0, 2, 3], rng=rng, mutation=0.0, crossover="uniform", mates=mates
    )
    mixed, alone, orphan = pop.genome[children]
    assert 0 < mixed.mean() < 1 and set(mixed.tolist()) == {0.0, 1.0}  # crossed with 1
    assert not alone.any()  # agent 2's mate died: it breeds alone, all zeros
    assert orphan.all()  # agent 3 (the third pair's right one) had no mate: all ones


@pytest.mark.parametrize(
    "mates, crossover, error, match",
    [
        ([1, 0, 3, 2, 5, 4], None, ValueError, "give crossover="),
        ([1, 0, 3], "uniform", ValueError, "one index per agent"),
        (np.ones(6), "uniform", ValueError, "one index per agent"),
        ([1, 0, 3, 2, 5, 6], "uniform", IndexError, "-1 to 5"),
        ([1, 0, 3, 2, 5, -2], "uniform", IndexError, "-1 to 5"),
    ],
)
def test_bad_mates_raise_and_change_nothing(mates, crossover, error, match):
    pop = die_then_breed()
    with pytest.raises(error, match=match):
        agents.reproduce(
            pop, [0, 2], rng=np.random.default_rng(0), crossover=crossover, mates=mates
        )
    assert len(pop) == 6 and (pop.energy == 1.0).all()


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"share": 0.0}, "share"),
        ({"share": 1.0}, "share"),
        ({"mutation": 1.5}, "mutation"),
        ({"sigma": -0.1}, "sigma"),
        ({"spread": np.inf}, "spread"),
    ],
)
def test_bad_reproduction_raises_and_changes_nothing(kwargs, match):
    pop = population(4, genome=np.zeros((4, 2)))
    with pytest.raises(ValueError, match=match):
        agents.reproduce(pop, np.ones(4, bool), rng=np.random.default_rng(0), **kwargs)
    assert len(pop) == 4 and (pop.energy == 1.0).all()


def test_reproduce_with_no_parents_spawns_nothing():
    pop = population(3)
    children = agents.reproduce(pop, np.zeros(3, bool), rng=np.random.default_rng(0))
    assert children.tolist() == [] and len(pop) == 3


# Death.


def test_die_kills_and_leaves_each_body_in_a_field():
    food = agents.Field((10, 10), extent=(10.0, 10.0))
    pop = population(4, pos=[[0.5, 0.5], [2.5, 2.5], [4.5, 4.5], [6.5, 6.5]])
    where = agents.die(pop, [False, True, False, True], leave=food, amount=[9, 1, 9, 3])
    assert where.tolist() == [[2.5, 2.5], [6.5, 6.5]]
    assert pop.id.tolist() == [0, 2]
    assert food.values[2, 2] == 1.0 and food.values[6, 6] == 3.0
    assert food.values.sum() == 4.0  # only the dead ones' amounts
    where = agents.die(pop, np.array([1]), leave=food)  # indices, one amount for all
    assert where.tolist() == [[4.5, 4.5]] and food.values[4, 4] == 1.0
    where = agents.die(pop, np.zeros(1, bool))  # nobody, and no field
    assert where.shape == (0, 2) and len(pop) == 1


def test_bad_deaths_raise_and_kill_nobody():
    food = agents.Field((4, 4), extent=(4.0, 4.0))
    pop = population(3)
    with pytest.raises(ValueError, match="0 or more"):
        agents.die(pop, [True, False, False], leave=food, amount=-1.0)
    with pytest.raises(ValueError, match="one per agent"):
        agents.die(pop, [True, False, False], leave=food, amount=[1.0, 2.0])
    with pytest.raises(ValueError, match="mask"):
        agents.die(pop, [True, False])
    with pytest.raises(IndexError):
        agents.die(pop, [3])
    with pytest.raises(ValueError, match="0 or more"):
        agents.die(pop, [0], amount=-1.0)  # checked even with no field to leave it in
    assert len(pop) == 3 and not food.values.any()


# Whole runs, seeded and headless.


def drift(current, steps=20_000, seed=11):
    """A river: food grows only near its source, and a current pushes everyone away.

    Each agent swims against the current to keep its place, up to its top speed, which
    its speed gene sets (0 to 100). Agents slower than the current are carried off the
    food and starve; the others hold their place, eat and breed. Without a current, every
    agent keeps its place whatever its speed. Returns the mean speed gene at the start and
    at the end, and the population's smallest and largest size.
    """
    rng = np.random.default_rng(seed)
    extent = np.array([400.0, 200.0])
    food = agents.Field((50, 24), extent, regrowth=0.5, cap=1.0, edge=agents.FieldEdge.CLOSED)
    source = np.zeros(food.shape)
    source[:12] = 1.0  # the first 96 units of the river
    food.values[:] = source
    n = 300
    pop = agents.Population(
        n, pos=rng.uniform((0, 0), (96, 200), (n, 2)), energy=rng.uniform(0.5, 1.0, n)
    )
    genome = agents.Genome(pop, {"speed": (0.0, 100.0)})
    genome.randomize(rng)
    start = genome["speed"].mean()
    sizes = []
    dt = 1 / 60
    for _ in range(steps):
        held = np.minimum(genome.trait("speed"), current)
        pop.vel[:] = rng.normal(0.0, 20.0, (len(pop), 2))  # milling about
        pop.vel[:, 0] += current - held
        pop.step(dt, np.inf)
        np.clip(pop.pos, 0.0, extent, out=pop.pos)
        food.step(dt)
        food.values[:] *= source
        pop.energy += food.take(pop.pos, 0.5 * dt)
        agents.metabolize(pop, dt, 0.2)
        agents.die(pop, pop.energy <= 0)
        agents.reproduce(pop, pop.energy > 2.0, rng=rng, mutation=0.05, sigma=0.05, spread=1.0)
        sizes.append(len(pop))
    return start, genome["speed"].mean(), min(sizes), max(sizes)


@pytest.mark.sim
def test_selection_raises_the_speed_gene_when_only_fast_agents_hold_their_place():
    start, end, smallest, largest = drift(current=60.0)
    print(
        f"\nspeed gene {start:.3f} -> {end:.3f} (+{end - start:.3f}); "
        f"population {smallest}..{largest}"
    )
    assert smallest > 0
    assert end - start >= 0.15
    # Without the current, every agent reaches the food: the gene only drifts.
    start, still, _, _ = drift(current=0.0)
    print(f"no current: {start:.3f} -> {still:.3f}")
    assert abs(still - start) < 0.1
    assert end - still >= 0.15
