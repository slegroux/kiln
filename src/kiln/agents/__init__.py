"""Agents: many cheap agents kept as arrays, deciding with one behaviour tree.

Import it as ``from kiln import agents``. A ``Population`` keeps every agent's position,
velocity, stable id, kind and the sketch's own fields as arrays. Once per simulation
step, ``pop.sense(radius)`` finds each agent's neighbours (``pop.senses``); the steering
functions (``seek``, ``arrive``, ``flee``, ``wander``, ``separate``, ``align``,
``cohere``, ``follow``) turn them into forces; ``pop.step`` moves the agents. A ``Field``
holds amounts on a grid over the world (food, pheromone) that agents deposit, sample
and take; a ``FlowField`` holds directions for ``follow``. A ``Tree`` ticks every
agent of a population in one pass; its nodes are ``Sequence`` and ``Selector``
composites and leaves made with ``@agents.leaf`` and ``@agents.condition``.
"""

from kiln.agents.fields import Field, FlowField
from kiln.agents.population import Population
from kiln.agents.senses import Senses
from kiln.agents.steer import align, arrive, cohere, flee, follow, seek, separate, wander
from kiln.agents.tree import Selector, Sequence, Status, Tree, condition, is_kind, leaf

__all__ = [
    "Field",
    "FlowField",
    "Population",
    "Selector",
    "Senses",
    "Sequence",
    "Status",
    "Tree",
    "align",
    "arrive",
    "cohere",
    "condition",
    "flee",
    "follow",
    "is_kind",
    "leaf",
    "seek",
    "separate",
    "wander",
]
