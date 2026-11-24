"""Agents: many cheap agents kept as arrays, deciding with one behaviour tree.

Import it as ``from kiln import agents``. A ``Population`` keeps every agent's position,
velocity, stable id, kind and the sketch's own fields as arrays. Once per simulation
step, ``pop.sense(radius)`` finds each agent's neighbours (``pop.senses``); the steering
functions (``seek``, ``arrive``, ``flee``, ``pursue``, ``evade``, ``wander``,
``separate``, ``align``, ``cohere``, ``follow``, ``follow_path``, ``contain``, ``avoid``)
turn them into forces, ``drift`` gives the velocity a flow carries them at and ``sniff`` the
velocity that turns them toward a field's strongest sample ahead, and ``primordial`` the
velocity that turns each by its neighbours' count and side, and ``blocked`` the one that
keeps them out of a field's walls;
``pop.step`` moves the agents. A ``Field``
holds amounts on a grid over the world (food, pheromone, paint) that agents deposit, sample
and take, and that a flow can carry; a ``FlowField`` holds directions for ``follow`` and
``drift``, a current that turns over time, and the wakes agents stir; a ``Fluid`` is one that
is solved, so wakes curl into eddies. They wrap round the world's
edges, or are walled in with ``edge=FieldEdge.CLOSED``. A ``Genome`` gives every agent
genes in [0, 1] that map to traits; ``metabolize``, ``reproduce`` and ``die`` run the life
cycle on an ``energy`` field, handing genes down with mutation and ``Crossover``, so
traits evolve. ``Brains`` runs a small neural network per agent, its weights read
from the genes, in one batched pass; ``rays`` gives it inputs (``ray_directions``
gives the rays' directions), ``drive`` turns its outputs into velocities, and
``next_generation`` breeds a scored population's genes into the next one's
(``Selection``). An
``Agent`` class declares its fields with types and a ``step`` written for one agent;
``Agent.run`` runs that step for every agent of its population, compiled. Inside a step,
the steering functions take the agent first and give its force: ``fx, fy =
agents.seek(self, target, max_speed)``; ``self.random()`` and ``self.normal(mu, sigma)``
draw the agent's own random numbers from the ``rng`` passed to ``run``, so the same seed
gives the same run on one core or all cores. A class may decide with a behaviour ``tree``
of ``Sequence`` and ``Selector`` composites over its own methods marked ``@agents.leaf`` and
``@agents.condition``, written for one agent and returning ``SUCCESS``, ``FAILURE`` or
``RUNNING``; ``run`` ticks it compiled, then runs the class's step, if it has one too, and
``tree_view`` gives a ``TreeView`` that draws it at work. A ``Rhythm``
gives every agent a periodic quantity (breathing, a wingbeat) as a rule of time, read
through a ``Wave`` and drawn by ``rhythm.value()``; ``Voices`` gives the most salient
agents a voice each that plays the same rule, so what is seen breathing is heard
breathing, in phase; ``heard`` gives every agent a level that an event train lights and
time dims, ``kiln.react.Pulse`` for many agents. ``Messages`` carries discrete events
between agents, in topics with payload columns: ``send`` queues them, ``deliver`` turns a
step's sends into inboxes for the next, and ``count`` and ``inbox`` read them. ``Minds``
lets a model possess a few agents: off the frame loop, it sets their intent fields from a
snapshot of what they sense and hear, and speaks for them through ``Messages``.
"""

from typing import TYPE_CHECKING

from kiln.agents.agent import Agent, TreeView
from kiln.agents.brains import Activation, Brains, drive
from kiln.agents.evolve import Selection, next_generation
from kiln.agents.fields import Field, FieldEdge, FlowField
from kiln.agents.fluid import Fluid
from kiln.agents.genome import Crossover, Genome
from kiln.agents.life import die, metabolize, reproduce
from kiln.agents.messages import Inbox, Messages
from kiln.agents.minds import MindError, Minds
from kiln.agents.population import Population
from kiln.agents.rhythm import Rhythm, Wave, heard
from kiln.agents.senses import Senses
from kiln.agents.sensors import ray_directions, rays
from kiln.agents.steer import (
    align,
    arrive,
    avoid,
    blocked,
    cohere,
    contain,
    drift,
    evade,
    flee,
    follow,
    follow_path,
    primordial,
    pursue,
    seek,
    separate,
    sniff,
    wander,
)
from kiln.agents.tree import (
    FAILURE,
    RUNNING,
    SUCCESS,
    Selector,
    Sequence,
    Status,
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
    "Fluid",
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
    "TreeView",
    "Voices",
    "Wave",
    "align",
    "arrive",
    "avoid",
    "blocked",
    "cohere",
    "condition",
    "contain",
    "die",
    "drift",
    "drive",
    "evade",
    "flee",
    "follow",
    "follow_path",
    "heard",
    "is_kind",
    "leaf",
    "metabolize",
    "next_generation",
    "primordial",
    "pursue",
    "ray_directions",
    "rays",
    "reproduce",
    "seek",
    "separate",
    "sniff",
    "wander",
]


# Hidden from type checkers: a module __getattr__ would make them accept any name here,
# misspelt ones included, which they report as unknown otherwise.
if not TYPE_CHECKING:

    def __getattr__(name: str) -> object:
        """Says what to write instead of a name Kiln no longer has."""
        if name == "Tree":
            raise AttributeError(
                "kiln.agents has no Tree any more: a behaviour tree is an agents.Agent "
                "class's. Write its leaves as methods of the class, for one agent "
                "(@agents.leaf def flee(self): ...), set tree = agents.Selector(...) in the "
                "class, call Cls.run(pop, ...) to tick it and Cls.tree_view(pop) to draw it"
            )
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
