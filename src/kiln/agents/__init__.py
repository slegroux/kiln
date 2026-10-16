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
traits evolve. ``Brains`` runs a small neural network per agent, its weights read
from the genes, in one batched pass; ``rays`` gives it inputs (``ray_directions``
gives the rays' directions), ``drive`` turns its outputs into velocities, and
``next_generation`` breeds a scored population's genes into the next one's
(``Selection``). A ``Tree`` ticks every
agent of a population in one pass; its nodes are ``Sequence`` and ``Selector``
composites and leaves made with ``@agents.leaf`` and ``@agents.condition``. An
``Agent`` class declares its fields with types and a ``step`` written for one agent;
``Agent.run`` runs that step for every agent of its population, compiled. Inside a step,
the steering functions take the agent first and give its force: ``fx, fy =
agents.seek(self, target, max_speed)``; ``self.random()`` and ``self.normal(mu, sigma)``
draw the agent's own random numbers from the ``rng`` passed to ``run``, so the same seed
gives the same run on one core or all cores. A class may decide with a ``tree`` instead of
a step, built of the same nodes with its own methods as leaves, written for one agent and
returning ``SUCCESS``, ``FAILURE`` or ``RUNNING``; ``run`` ticks it compiled, then runs
the class's step, if it has one too. A ``Rhythm``
gives every agent a periodic quantity (breathing, a wingbeat) as a rule of time, read
through a ``Wave`` and drawn by ``rhythm.value()``; ``Voices`` gives the most salient
agents a voice each that plays the same rule, so what is seen breathing is heard
breathing, in phase. ``Messages`` carries discrete events
between agents, in topics with payload columns: ``send`` queues them, ``deliver`` turns a
step's sends into inboxes for the next, and ``count`` and ``inbox`` read them. ``Minds``
lets a model possess a few agents: off the frame loop, it sets their intent fields from a
snapshot of what they sense and hear, and speaks for them through ``Messages``.
"""

from kiln.agents.agent import Agent
from kiln.agents.brains import Activation, Brains, drive
from kiln.agents.evolve import Selection, next_generation
from kiln.agents.fields import Field, FieldEdge, FlowField
from kiln.agents.genome import Crossover, Genome
from kiln.agents.life import die, metabolize, reproduce
from kiln.agents.messages import Inbox, Messages
from kiln.agents.minds import MindError, Minds
from kiln.agents.population import Population
from kiln.agents.rhythm import Rhythm, Wave
from kiln.agents.senses import Senses
from kiln.agents.sensors import ray_directions, rays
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
from kiln.agents.tree import (
    FAILURE,
    RUNNING,
    SUCCESS,
    Selector,
    Sequence,
    Status,
    Tree,
    condition,
    is_kind,
    leaf,
)
from kiln.agents.voices import Voices

__all__ = [
    "FAILURE",
    "RUNNING",
    "SUCCESS",
    "Activation",
    "Agent",
    "Brains",
    "Crossover",
    "Field",
    "FieldEdge",
    "FlowField",
    "Genome",
    "Inbox",
    "Messages",
    "MindError",
    "Minds",
    "Population",
    "Rhythm",
    "Selection",
    "Selector",
    "Senses",
    "Sequence",
    "Status",
    "Tree",
    "Voices",
    "Wave",
    "align",
    "arrive",
    "avoid",
    "cohere",
    "condition",
    "contain",
    "die",
    "drive",
    "evade",
    "flee",
    "follow",
    "follow_path",
    "is_kind",
    "leaf",
    "metabolize",
    "next_generation",
    "pursue",
    "ray_directions",
    "rays",
    "reproduce",
    "seek",
    "separate",
    "wander",
]
