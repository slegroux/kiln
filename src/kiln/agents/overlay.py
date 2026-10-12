"""An on-screen view of a behaviour tree: its nodes, with how many agents each returned.

``Tree.draw(x, y)`` draws it in the look of ``kiln.Gui``: a dark translucent panel, Inter
type and the ember accent. One row per node, indented by depth and joined by thin
elbows. At the right of each row sit a bar and three counts of the agents the node
returned SUCCESS, RUNNING and FAILURE for at the last tick.
"""

from __future__ import annotations

from kiln.graphics import (
    draw_rect_rounded,
    enable_alpha_blending,
    fill,
    lines,
    no_fill,
    rect,
    set_color,
    set_line_width,
    style,
    transform,
    translate,
)
from kiln.gui import theme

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


class _Type:
    """The overlay's fonts, made once for every tree, with their cap heights."""

    def __init__(self) -> None:
        from kiln.graphics.truetype import Font

        self.title = Font(*theme.CAPTION_FONT)
        self.head = Font("Inter SemiBold", 9)
        self.composite = Font(*theme.LABEL_FONT)
        self.leaf = Font(*theme.VALUE_FONT)
        self.count = Font(*theme.VALUE_FONT)
        self.half_cap = {
            f: -f.text_bounds("H", 0, 0).y / 2
            for f in (self.title, self.head, self.composite, self.leaf, self.count)
        }

    def draw(self, font, text: str, x: float, cy: float) -> None:
        font.draw_string(text, round(x), round(cy + self.half_cap[font]))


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


def draw(tree, x: float, y: float) -> None:
    """Draws ``tree`` with its top left corner at (x, y). See ``Tree.draw``."""
    type_ = _fonts()
    nodes = tree.nodes
    counts = tree.counts
    is_leaf = tree._kind
    cx = [PAD + INDENT * depth + (1 if depth else 0) for depth, _ in nodes]
    names = [type_.leaf if is_leaf[i] == 0 else type_.composite for i in range(len(nodes))]
    shown = [_fit(names[i], name, NAME_MAX - cx[i]) for i, (_, name) in enumerate(nodes)]
    longest = max(cx[i] + names[i].text_width(text) for i, text in enumerate(shown))
    bar_x = longest + GAP
    first = bar_x + BAR[0] + BAR_GAP  # left edge of the first count column
    width = first + COLUMN * 3 + PAD - 8
    height = HEADER + ROW * len(nodes) + PAD - 4

    with style(), transform():
        translate(x, y)
        enable_alpha_blending()

        # Pass 1: every shape (one segment).
        fill()
        for grow, drop, alpha in theme.SHADOW:
            set_color(0, 0, 0, alpha)
            draw_rect_rounded(-grow, -grow + drop, width + 2 * grow, height + 2 * grow, 10 + grow)
        set_color(theme.PANEL_FILL)
        draw_rect_rounded(0, 0, width, height, 10)
        no_fill()
        set_line_width(1)
        set_color(theme.HAIRLINE)
        draw_rect_rounded(0.5, 0.5, width - 1, height - 1, 9.5)
        fill()
        set_color(theme.DIVIDER)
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
            set_line_width(1)
            set_color(255, 255, 255, 46)
            lines(starts, ends)

        # The bars: a well, then the SUCCESS, RUNNING and FAILURE shares of the agents reached.
        for i in range(len(nodes)):
            cy = HEADER + ROW * i + ROW / 2
            top = cy - BAR[1] / 2
            set_color(255, 255, 255, 22)
            rect(bar_x, top, BAR[0], BAR[1])
            row = counts[i]
            total = int(row.sum())
            if total:
                at = bar_x
                for status, ink in zip(COLUMNS, INK, strict=True):
                    w = BAR[0] * int(row[status]) / total
                    if w > 0:
                        set_color(*ink, 235)
                        rect(at, top, w, BAR[1])
                        at += w

        # Pass 2: every piece of text (one segment).
        set_color(255, 255, 255, 120)
        type_.draw(type_.title, "BEHAVIOUR TREE", PAD, HEADER / 2 - 3)
        for c, (head, ink) in enumerate(zip(HEADS, INK, strict=True)):
            set_color(*ink, 200)
            right = first + COLUMN * (c + 1) - 8
            type_.draw(type_.head, head, right - type_.head.text_width(head), HEADER / 2 - 3)
        for i, text in enumerate(shown):
            cy = HEADER + ROW * i + ROW / 2
            set_color(255, 255, 255, 235 if is_leaf[i] == 0 else 245)
            type_.draw(names[i], text, cx[i], cy)
            for c, (status, ink) in enumerate(zip(COLUMNS, INK, strict=True)):
                n = int(counts[i, status])
                text = _count(n)
                set_color(*ink, 235 if n else 90)
                right = first + COLUMN * (c + 1) - 8
                type_.draw(type_.count, text, right - type_.count.text_width(text), cy)
