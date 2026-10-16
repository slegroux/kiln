"""An on-screen view of a behaviour tree: its nodes, with how many agents each returned.

An agent class's ``Drone.tree_view(pop).draw(x, y)``, and ``Tree.draw(x, y)``, draw it
in the look of ``kiln.Gui``: a dark translucent panel, Inter type and the ember accent.
One row per node, indented by depth and joined by thin elbows. At the right of each row
sit a bar and three counts of the agents the node returned SUCCESS, RUNNING and FAILURE
for: at the last tick for a ``Tree``, and at each current agent's last run for a class.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from kiln.graphics import Blend, blend, fill, lines, rect, stroke, style, transform, translate
from kiln.gui import theme
from kiln.gui.widgets import Fonts, shadow

# Sizes in points.
PAD = 12  # panel edge to content
HEADER = 30  # the title row, including its divider
ROW = 21  # one node
INDENT = 16  # each level of depth
ELBOW = 5  # the elbow's vertical line, from the level's left edge
NAME_MAX = 260  # the panel's edge to the end of the longest name; longer names end in "…"
GAP = 18  # the least room between the longest name and the bar
BAR = (40, 4)  # a node's bar: width, height
BAR_GAP = 12  # the bar to the counts
COLUMN = 52  # one count column

# What a status looks like: SUCCESS, RUNNING, FAILURE (the order of Status 1, 2, 0).
INK = ((90, 210, 140), theme.ACCENT, (112, 124, 150))
HEADS = ("SUCCESS", "RUNNING", "FAILURE")
COLUMNS = (1, 2, 0)  # the Status each column counts


class _Type(Fonts):
    """The panel's fonts plus the column heads' smaller one, made once.

    The title is in the caption font, a composite's name in the label font, and a
    leaf's name and the counts in the value font.
    """

    def __init__(self) -> None:
        super().__init__()
        self.head = self._add("Inter SemiBold", 9)


_type: _Type | None = None


def _fonts() -> _Type:
    global _type
    if _type is None:
        _type = _Type()
    return _type


def _fit(font, name: str, room: float) -> str:
    """``name``, cut short with an ellipsis if it is wider than ``room`` points."""
    if font.text_width(name) <= room:
        return name
    while name and font.text_width(name + "\u2026") > room:
        name = name[:-1]
    return name + "\u2026"


def _count(n: int) -> str:
    return f"{n:,}" if n else "·"


def draw(
    nodes: Sequence[tuple[int, str]],
    leaf: Sequence[bool],
    counts: np.ndarray,
    x: float,
    y: float,
) -> None:
    """Draws a tree's panel with its top left corner at (x, y). See ``Tree.draw``.

    Args:
        nodes: The nodes in pre-order, as ``(depth, name)`` pairs.
        leaf: Whether each node is a leaf (its name is set in the value font).
        counts: ``(len(nodes), 3)``, how many agents each node returned each ``Status`` for.
        x: Left edge of the panel.
        y: Top edge of the panel.
    """
    type_ = _fonts()
    cx = [PAD + INDENT * depth + (1 if depth else 0) for depth, _ in nodes]
    names = [type_.value if leaf[i] else type_.label for i in range(len(nodes))]
    shown = [_fit(names[i], name, NAME_MAX - cx[i]) for i, (_, name) in enumerate(nodes)]
    longest = max(cx[i] + names[i].text_width(label) for i, label in enumerate(shown))
    bar_x = longest + GAP
    first = bar_x + BAR[0] + BAR_GAP  # left edge of the first count column
    width = first + COLUMN * 3 + PAD - 8
    height = HEADER + ROW * len(nodes) + PAD - 4

    with style(stroke=None, tint=255), transform():
        translate(x, y)
        blend(Blend.ALPHA)

        # Pass 1: every shape (one segment).
        shadow(0, 0, width, height, 10, theme.SHADOW)
        fill(theme.PANEL_FILL)
        rect(0, 0, width, height, radius=10)
        fill(None)
        stroke(theme.HAIRLINE, width=1)
        rect(0.5, 0.5, width - 1, height - 1, radius=9.5)
        stroke(None)
        fill(theme.DIVIDER)
        rect(PAD, HEADER - 5, width - 2 * PAD, 1)

        # The elbows. `reach[d]` is where the vertical line of the children of depth d begins.
        starts, ends = [], []
        reach: dict[int, float] = {}
        for i, (depth, _) in enumerate(nodes):
            cy = HEADER + ROW * i + ROW / 2
            if depth:
                ex = PAD + INDENT * (depth - 1) + ELBOW
                starts += [(ex, reach[depth - 1]), (ex, cy)]
                ends += [(ex, cy), (ex + 8, cy)]
            reach[depth] = cy + 7
            if depth:
                reach[depth - 1] = cy
        if starts:
            stroke(width=1)
            fill(255, 255, 255, 46)
            lines(starts, ends)

        # The bars: a well, then the SUCCESS, RUNNING and FAILURE shares of the agents reached.
        for i in range(len(nodes)):
            cy = HEADER + ROW * i + ROW / 2
            top = cy - BAR[1] / 2
            fill(255, 255, 255, 22)
            rect(bar_x, top, BAR[0], BAR[1])
            row = counts[i]
            total = int(row.sum())
            if total:
                at = bar_x
                for status, ink in zip(COLUMNS, INK, strict=True):
                    w = BAR[0] * int(row[status]) / total
                    if w > 0:
                        fill(*ink, 235)
                        rect(at, top, w, BAR[1])
                        at += w

        # Pass 2: every piece of text (one segment).
        type_.draw(type_.caption, "BEHAVIOUR TREE", PAD, HEADER / 2 - 3, (255, 255, 255, 120))
        for c, (head, ink) in enumerate(zip(HEADS, INK, strict=True)):
            right = first + COLUMN * (c + 1) - 8
            left = right - type_.head.text_width(head)
            type_.draw(type_.head, head, left, HEADER / 2 - 3, (*ink, 200))
        for i, label in enumerate(shown):
            cy = HEADER + ROW * i + ROW / 2
            type_.draw(names[i], label, cx[i], cy, (255, 255, 255, 235 if leaf[i] else 245))
            for c, (status, ink) in enumerate(zip(COLUMNS, INK, strict=True)):
                n = int(counts[i, status])
                count = _count(n)
                right = first + COLUMN * (c + 1) - 8
                left = right - type_.value.text_width(count)
                type_.draw(type_.value, count, left, cy, (*ink, 235 if n else 90))
