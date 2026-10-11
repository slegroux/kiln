"""Agents: many cheap agents kept as arrays, deciding with one behaviour tree.

Import it as ``from kiln import agents``. A ``Tree`` ticks every agent of a population in
one pass; its nodes are ``Sequence`` and ``Selector`` composites and leaves made with
``@agents.leaf`` and ``@agents.condition``.
"""

from kiln.agents.tree import Selector, Sequence, Status, Tree, condition, is_kind, leaf

__all__ = ["Selector", "Sequence", "Status", "Tree", "condition", "is_kind", "leaf"]
