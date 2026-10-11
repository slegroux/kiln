"""Agents: many cheap agents kept as arrays, deciding with one behaviour tree.

Import it as ``from kiln import agents``. A ``Population`` keeps every agent's position,
velocity, stable id, kind and the sketch's own fields as arrays. Once per simulation
step, ``pop.sense(radius)`` finds each agent's neighbours (``pop.senses``); the steering
functions (``seek``, ``arrive``, ``flee``, ``wander``, ``separate``, ``align``,
``cohere``) turn them into forces; ``pop.step`` moves the agents. A ``Tree`` ticks every
agent of a population in one pass; its nodes are ``Sequence`` and ``Selector``
composites and leaves made with ``@agents.leaf`` and ``@agents.condition``.
"""

from kiln.agents.population import Population
from kiln.agents.senses import Senses
from kiln.agents.steer import align, arrive, cohere, flee, seek, separate, wander
from kiln.agents.tree import Selector, Sequence, Status, Tree, condition, is_kind, leaf

__all__ = [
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
    "is_kind",
    "leaf",
    "seek",
    "separate",
    "wander",
]
