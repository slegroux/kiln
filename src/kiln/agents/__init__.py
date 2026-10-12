"""Agents: many cheap agents kept as arrays, deciding with one behaviour tree.

Import it as ``from kiln import agents``. A ``Population`` keeps every agent's position,
velocity, stable id, kind and the sketch's own fields as arrays. Once per simulation
step, ``pop.sense(radius)`` finds each agent's neighbours (``pop.senses``); the steering
functions (``seek``, ``arrive``, ``flee``, ``pursue``, ``evade``, ``wander``,
``separate``, ``align``, ``cohere``, ``follow``, ``follow_path``, ``contain``, ``avoid``)
turn them into forces; ``pop.step`` moves the agents. A ``Field``
holds amounts on a grid over the world (food, pheromone) that agents deposit, sample
and take; a ``FlowField`` holds directions for ``follow``. Both wrap round the world's
edges, or are walled in with ``edge=FieldEdge.CLOSED``. A ``Genome`` gives every agent
genes in [0, 1] that map to traits; ``metabolize``, ``reproduce`` and ``die`` run the life
cycle on an ``energy`` field, handing genes down with mutation and ``Crossover``, so
traits evolve. A ``Tree`` ticks every
agent of a population in one pass; its nodes are ``Sequence`` and ``Selector``
composites and leaves made with ``@agents.leaf`` and ``@agents.condition``.
"""

from kiln.agents.fields import Field, FieldEdge, FlowField
from kiln.agents.genome import Crossover, Genome
from kiln.agents.life import die, metabolize, reproduce
from kiln.agents.population import Population
from kiln.agents.senses import Senses
from kiln.agents.steer import (
    align,
    arrive,
    avoid,
    cohere,
    contain,
    evade,
    flee,
    follow,
    follow_path,
    pursue,
    seek,
    separate,
    wander,
)
from kiln.agents.tree import Selector, Sequence, Status, Tree, condition, is_kind, leaf

__all__ = [
    "Crossover",
    "Field",
    "FieldEdge",
    "FlowField",
    "Genome",
    "Population",
    "Selector",
    "Senses",
    "Sequence",
    "Status",
    "Tree",
    "align",
    "arrive",
    "avoid",
    "cohere",
    "condition",
    "contain",
    "die",
    "evade",
    "flee",
    "follow",
    "follow_path",
    "is_kind",
    "leaf",
    "metabolize",
    "pursue",
    "reproduce",
    "seek",
    "separate",
    "wander",
]
