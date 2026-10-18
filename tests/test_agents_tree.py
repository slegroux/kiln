"""A behaviour tree's nodes, py_trees as the reference for ticking them, and the tree's panel.

The ticking itself, a class's tree against py_trees on random trees and by hand, is in
``test_agents_class_tree.py``, which takes its random trees and its py_trees reference from
here.
"""

import functools
import math

import numpy as np
import py_trees
import pytest
from conftest import raises_bad_type

import kiln
from kiln import _state, agents
from kiln.agents import Selector, Sequence, Status, overlay
from kiln.testing import render_frames

F, S, R = Status.FAILURE, Status.SUCCESS, Status.RUNNING


def test_status_members_and_values():
    assert [int(s) for s in (F, S, R)] == [0, 1, 2]
    assert issubclass(Status, int)
    assert (agents.FAILURE, agents.SUCCESS, agents.RUNNING) == (F, S, R)


# --- what Kiln no longer has: the array Tree and leaves for the whole population ---------


def test_the_array_tree_is_gone_and_says_what_to_write():
    with pytest.raises(
        AttributeError,
        match=r"kiln.agents has no Tree any more: .*agents.Agent class's.*"
        r"@agents.leaf def flee\(self\): \.\.\..*tree = agents.Selector\(\.\.\.\).*"
        r"Cls.run\(pop, \.\.\.\) to tick it and Cls.tree_view\(pop\) to draw it",
    ):
        agents.Tree  # noqa: B018
    assert not hasattr(agents, "Tree")
    assert "Tree" not in agents.__all__
    with pytest.raises(ImportError, match="Tree"):
        from kiln.agents import Tree  # noqa: F401
    with pytest.raises(AttributeError, match="has no attribute 'Forest'"):
        agents.Forest  # noqa: B018


def test_a_leaf_for_the_whole_population_is_refused_with_what_to_write():
    with pytest.raises(
        TypeError,
        match=r"flee\(pop, idx\) is a leaf for the whole population, as the array agents.Tree "
        r"took, which Kiln no longer has: a leaf is a method of an agents.Agent class, written "
        r"for one agent, as def flee\(self\): \.\.\.; the class sets tree = ",
    ):

        @agents.leaf
        def flee(pop, idx):
            return S

    with pytest.raises(TypeError, match=r"charge\(pop, idx\) is a leaf for the whole"):

        @agents.leaf(halt=None, name="charging")
        def charge(pop, idx):
            return S

    # In a class body too: the parameters say it is written for the whole population.
    with pytest.raises(TypeError, match=r"near\(pop, idx\) is a condition for the whole .*"):

        class Herd(agents.Agent):
            @agents.condition
            def near(pop, idx):  # noqa: N805 (the mistake under test)
                return True


def module_level(self):
    return S


def test_a_leaf_outside_a_class_is_refused():
    def go(self):
        return S

    for fn in (go, module_level):
        with pytest.raises(
            TypeError,
            match=rf"{fn.__name__} is written outside a class: a leaf is a method of an "
            rf"agents.Agent class, written in its body, as def {fn.__name__}\(self\): \.\.\.",
        ):
            agents.leaf(fn)
    with pytest.raises(TypeError, match=r"<lambda> is written outside a class: a condition .*"):
        agents.condition(lambda self: True)


class Holder(agents.Agent):
    def go(self):
        return agents.SUCCESS

    tree = agents.leaf(go)


class Callable:
    def __call__(self, own):
        return S


def unwrapped(fn):
    """A decorator that forgets functools.wraps."""

    def w(*args):
        return fn(*args)

    return w


def test_a_refusal_names_the_function_it_holds():
    with pytest.raises(
        TypeError,
        match=r"a leaf is a function written in an agents.Agent class's body, as "
        r"def go\(self\): \.\.\., not a functools.partial of go",
    ):
        agents.leaf(functools.partial(Holder.go))
    with pytest.raises(
        TypeError,
        match=r"a condition is a function written in .*, as def go\(self\): \.\.\., "
        r"not a Callable object",
    ):
        agents.condition(Callable())
    with pytest.raises(
        TypeError,
        match="w wraps act without functools.wraps, so the leaf isn't written in a class body: "
        "give the decorator functools.wraps, or write act without it",
    ):

        class Wrapped(agents.Agent):
            @agents.leaf
            @unwrapped
            def act(self):
                return agents.SUCCESS


@pytest.mark.kiln_messages
def test_nodes_must_be_tree_nodes():
    with raises_bad_type(TypeError, match="agents.leaf"):
        Sequence(lambda self: S)


# --- names ------------------------------------------------------------------------------


class Named(agents.Agent, debug=True):
    kinds = ("prey", "predator")

    @agents.condition(name="low battery?")
    def battery_low(self):
        return True

    @agents.leaf(name="go home")
    def fly_home(self):
        return agents.SUCCESS

    def unplug(self):
        pass

    @agents.leaf(name="with a hook", halt=unplug)
    def charge(self):
        return agents.SUCCESS

    tree = Selector(
        Sequence(agents.is_kind("predator", name="hunter?"), battery_low, name="guard"),
        Sequence(fly_home, charge, memory=True, name="return"),
        name="brain",
    )


def test_names_reach_tree_nodes():
    pop = Named.population(2, kind=["prey", "predator"])
    assert Named.tree_view(pop).nodes == (
        (0, "brain"),
        (1, "guard"),
        (2, "hunter?"),
        (2, "low battery?"),
        (1, "return"),
        (2, "go home"),
        (2, "with a hook"),
    )
    assert repr(Named.tree) == "<brain memory=False of 2>"
    assert repr(Named.charge) == "<leaf with a hook>"
    assert Named.run(pop).tolist() == [S, S]  # a name changes nothing else


class Plain(agents.Agent, debug=True):
    kinds = ("prey",)

    @agents.leaf
    def fly_home(self):
        return agents.SUCCESS

    @agents.condition
    def near(self):
        return True

    tree = Selector(Sequence(agents.is_kind("prey"), fly_home, near), Selector())


def test_names_default_to_what_they_were():
    assert Plain.tree_view(Plain.population(1)).nodes == (
        (0, "Selector"),
        (1, "Sequence"),
        (2, "is_kind('prey')"),
        (2, "fly_home"),
        (2, "near"),
        (1, "Selector"),
    )
    assert repr(Plain.near) == "<condition near>"


def test_a_name_set_on_a_node_after_the_class_is_made_is_not_seen():
    class Once(agents.Agent, debug=True):
        @agents.leaf
        def a(self):
            return agents.SUCCESS

        tree = Sequence(a)

    Once.a.name = "renamed"
    pop = Once.population(1)
    assert Once.tree_view(pop).nodes == ((0, "Sequence"), (1, "a"))

    class Again(Once):  # a class made after the change takes the new name
        tree = Sequence(Once.a)

    assert Again.tree_view(pop).nodes == ((0, "Sequence"), (1, "renamed"))


@pytest.mark.kiln_messages
@pytest.mark.parametrize("bad", [3, b"x", ["a"], 1.5])
def test_a_name_must_be_a_str(bad):
    node = agents.is_kind("prey")
    with raises_bad_type(TypeError, match="name", param="name"):
        Sequence(node, name=bad)
    with raises_bad_type(TypeError, match="name", param="name"):
        Selector(node, name=bad)
    with raises_bad_type(TypeError, match="name", param="name"):
        agents.leaf(lambda self: S, name=bad)
    with raises_bad_type(TypeError, match="name", param="name"):
        agents.leaf(name=bad)(lambda self: S)
    with raises_bad_type(TypeError, match="name", param="name"):
        agents.condition(lambda self: True, name=bad)
    with raises_bad_type(TypeError, match="name", param="name"):
        agents.condition(name=bad)(lambda self: True)
    with raises_bad_type(TypeError, match="name", param="name"):
        agents.is_kind("prey", name=bad)


def test_a_name_must_not_be_empty():
    with pytest.raises(ValueError, match="name"):
        Sequence(name="")
    with pytest.raises(ValueError, match="name"):
        agents.leaf(lambda self: S, name="")


def test_a_name_is_keyword_only():
    with pytest.raises(TypeError):
        agents.leaf(lambda self: S, None, "x")
    with pytest.raises(TypeError):
        agents.condition(lambda self: True, "x")
    with pytest.raises(TypeError):
        agents.is_kind("prey", "x")


# --- random trees, scripted leaves, and py_trees as the reference ------------------------

TICKS = 24


def random_spec(rng, leaves, depth=0, max_depth=4):
    """A random tree: ("seq"|"sel", memory, children) or ("leaf", number, is_condition)."""
    if depth > 0 and (depth == max_depth or rng.random() < 0.25 + 0.15 * depth):
        leaves.append(bool(rng.random() < 0.3))
        return ("leaf", len(leaves) - 1, leaves[-1])
    kids = [random_spec(rng, leaves, depth + 1, max_depth) for _ in range(rng.integers(1, 5))]
    return ("seq" if rng.random() < 0.5 else "sel", bool(rng.random() < 0.5), kids)


def random_scripts(rng, conditions, n):
    """Per leaf, per tick, per agent statuses: sticky, so RUNNING comes in runs."""
    shape = (len(conditions), n)
    cond = np.array(conditions, bool)[:, None]
    script = np.empty((len(conditions), TICKS, n), np.int8)
    status = np.where(cond, rng.integers(0, 2, shape), rng.integers(0, 3, shape))
    for t in range(TICKS):
        fresh = np.where(cond, rng.integers(0, 2, shape), rng.choice(3, shape, p=[0.3, 0.3, 0.4]))
        status = np.where(rng.random(shape) < 0.55, status, fresh)
        script[:, t] = status
    return script


PY_STATUS = {
    py_trees.common.Status.FAILURE: F,
    py_trees.common.Status.SUCCESS: S,
    py_trees.common.Status.RUNNING: R,
}
TO_PY = {v: k for k, v in PY_STATUS.items()}
R_PY = py_trees.common.Status.RUNNING


class Scripted(py_trees.behaviour.Behaviour):
    """A py_trees leaf replaying one agent's script; logs updates and halts of a RUNNING leaf."""

    def __init__(self, no, agent, clock, script, log):
        super().__init__(f"leaf{no}")
        self.no, self.agent, self.clock, self.script, self.log = no, agent, clock, script, log

    def update(self):
        self.log.append((self.clock[0], self.agent, "call", self.no))
        return TO_PY[Status(self.script[self.no, self.clock[0], self.agent])]

    def terminate(self, new_status):
        if new_status == py_trees.common.Status.INVALID and self.status == R_PY:
            self.log.append((self.clock[0], self.agent, "halt", self.no))


def py_tree(spec, agent, clock, script, log):
    if spec[0] == "leaf":
        return Scripted(spec[1], agent, clock, script, log)
    composite = py_trees.composites.Sequence if spec[0] == "seq" else py_trees.composites.Selector
    kids = [py_tree(c, agent, clock, script, log) for c in spec[2]]
    return composite(spec[0], memory=spec[1], children=kids)


def _preorder(behaviour):
    yield behaviour
    for child in behaviour.children:
        yield from _preorder(child)


def reference(spec, script, uids, t0=0, ticks=TICKS, nodes=False):
    """Runs one py_trees tree per agent; returns root statuses (ticks, agents) and the log.

    With ``nodes``, also what every node returned for each agent at each tick, in pre-order:
    (ticks, agents, nodes), -1 for a node the tick didn't reach. A node's status is taken as
    the tick yields it, before py_trees invalidates finished nodes.
    """
    clock, log = [t0], []
    roots = [py_tree(spec, int(a), clock, script, log) for a in uids]
    order = [list(_preorder(root)) for root in roots]
    statuses = np.empty((ticks - t0, len(uids)), np.int8)
    per_node = np.full((ticks - t0, len(uids), len(order[0]) if order else 0), -1, np.int8)
    for t in range(t0, ticks):
        clock[0] = t
        for j, root in enumerate(roots):
            seen = {}
            for node in root.tick():
                seen[id(node)] = PY_STATUS[node.status]
            statuses[t - t0, j] = PY_STATUS[root.status]
            for k, node in enumerate(order[j]):
                per_node[t - t0, j, k] = seen.get(id(node), -1)
    return (statuses, log, per_node) if nodes else (statuses, log)


def node_counts(per_node):
    """How many agents each node returned FAILURE, SUCCESS and RUNNING for, as a tree view's
    ``counts``: (..., agents, nodes) statuses give (..., nodes, 3)."""
    return np.stack([(per_node == s).sum(axis=-2) for s in (F, S, R)], axis=-1)


def test_the_reference_counts_what_each_node_returned():
    # Two leaves under a Selector, by hand: the second is reached only when the first fails.
    spec = ("sel", False, [("leaf", 0, False), ("leaf", 1, False)])
    script = np.array([[[F, S, R]], [[R, R, R]]], np.int8).transpose(0, 2, 1)  # (2, 3, 1)
    statuses, _, per_node = reference(spec, script, [0], ticks=3, nodes=True)
    assert statuses[:, 0].tolist() == [R, S, R]
    assert per_node[:, 0].tolist() == [[R, F, R], [S, S, -1], [R, R, -1]]
    assert node_counts(per_node)[0].tolist() == [[0, 0, 1], [1, 0, 0], [0, 0, 1]]


# --- the panel: TreeView.draw -----------------------------------------------------------

GROUND = (30, 30, 30)  # a mid grey, so the panel's shadow shows as a change too
WINDOW = (700, 360)


class Fixed(agents.Agent, debug=True):
    """One leaf, which returns each agent's ``wants``: 0 FAILURE, 1 SUCCESS, 2 RUNNING."""

    wants: int = 0

    @agents.leaf
    def act(self):
        if self.wants == 1:
            return agents.SUCCESS
        if self.wants == 2:
            return agents.RUNNING
        return agents.FAILURE

    tree = act


class Branches(agents.Agent, debug=True):
    @agents.leaf
    def fails(self):
        return agents.FAILURE

    @agents.leaf
    def succeeds(self):
        return agents.SUCCESS

    @agents.leaf
    def runs(self):
        return agents.RUNNING

    tree = Selector(Sequence(fails, succeeds), runs)


def fixed(statuses, n=40):
    """A population of ``Fixed`` agents wanting ``statuses`` (one, or one per agent)."""
    return Fixed.population(n, wants=np.broadcast_to(np.asarray(statuses, int), (n,)).copy())


class Scene(kiln.App):
    """Runs a class's tree, then draws its view at (40, 30) after a probe the caller sets up."""

    def __init__(self, kind=None, pop=None, probe=False):
        self.kind, self.pop, self.probe = kind, pop, probe
        self.view = None if kind is None else kind.tree_view(pop)
        self.after = None

    def draw(self):
        kiln.background(*GROUND)
        if self.view is not None:
            self.kind.run(self.pop)
            kiln.fill(10, 200, 30, 128)
            kiln.blend(kiln.Blend.ADD)
            kiln.translate(0, 0)
            before = (kiln.current_style(), _state.renderer.matrix)
            self.view.draw(40, 30)
            self.after = (kiln.current_style(), _state.renderer.matrix)
            self.before = before
        if self.probe:
            # Drawn after the panel with whatever colour and blend it left behind.
            kiln.fill(10, 200, 30, 128)
            kiln.blend(kiln.Blend.ADD)
            kiln.rect(560, 250, 60, 60)


def render(app):
    return render_frames(app, frames=2, size=WINDOW)


def changed(pixels):
    """The pixels that are not the ground, as an (n, 2) array of (row, column)."""
    return np.argwhere((pixels[..., :3] != GROUND).any(axis=2))


def near(pixels, rgb, tolerance=40):
    """How many pixels are within ``tolerance`` of ``rgb`` in every channel."""
    return int((np.abs(pixels[..., :3].astype(int) - rgb) <= tolerance).all(axis=2).sum())


@pytest.mark.gpu
def test_overlay_draws_inside_its_box():
    pop = Branches.population(40)
    pixels = render(Scene(Branches, pop))
    rows, cols = changed(pixels).T
    n = len(Branches.tree_view(pop).nodes)
    height = overlay.HEADER + overlay.ROW * n + overlay.PAD - 4
    # The panel and its shadow (up to 10 points out, 8 down) and nothing else.
    assert rows.min() >= 30 - 10 and cols.min() >= 40 - 10
    assert rows.max() <= 30 + height + 10 + 8
    assert cols.max() < 40 + 460  # a compact panel, not the window's width
    # Its body is really there: the dark panel fill covers the middle of the box.
    assert pixels[30 + height // 2, 40 + 8, :3].tolist() != list(GROUND)
    assert 30 + height + 18 < WINDOW[1]  # the box fits the window, so the test means something


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("status", "ink", "others"),
    [
        (Status.RUNNING, overlay.INK[1], (overlay.INK[0], overlay.INK[2])),
        (Status.SUCCESS, overlay.INK[0], (overlay.INK[1], overlay.INK[2])),
        (Status.FAILURE, overlay.INK[2], (overlay.INK[0], overlay.INK[1])),
    ],
)
def test_overlay_shows_the_colour_of_what_the_agents_returned(status, ink, others):
    # Below the header, whose column names are in all three inks.
    pixels = render(Scene(Fixed, fixed(status)))[30 + overlay.HEADER :]
    # A bar of the status's colour, 40 points wide and 4 tall, and a count in the same ink.
    assert near(pixels, ink) > 100
    for other in others:
        assert near(pixels, other) < 20  # at most the antialiased edge of some text


@pytest.mark.gpu
def test_overlay_bar_follows_the_shares_of_the_agents():
    pop = fixed([S] * 10 + [R] * 30)  # 10 succeed, 30 run
    pixels = render(Scene(Fixed, pop))
    # The one node's bar is a 40-point strip; find its row by the RUNNING colour.
    running = np.argwhere((np.abs(pixels[..., :3].astype(int) - overlay.INK[1]) <= 24).all(axis=2))
    row = np.bincount(running[:, 0]).argmax()
    strip = pixels[row, :, :3].astype(int)
    green = np.flatnonzero((np.abs(strip - overlay.INK[0]) <= 24).all(axis=1))
    orange = np.flatnonzero((np.abs(strip - overlay.INK[1]) <= 24).all(axis=1))
    bar_green = green[green < orange.min() + 4]  # the bar's green, not a count's digits
    assert 8 <= len(bar_green) <= 12  # a quarter of 40 points
    assert orange[(orange >= bar_green.max()) & (orange <= bar_green.max() + 31)].size >= 28


@pytest.mark.gpu
def test_overlay_counts_are_live():
    pop = fixed(R)
    app = Scene(Fixed, pop)
    before = render(app)
    pop.kill(np.arange(30))  # ten agents left: the count, "40" to "10", changes
    after = render(app)
    assert (before != after).any()
    assert app.view.counts[0].tolist() == [0, 0, 10]


@pytest.mark.gpu
def test_overlay_leaves_the_callers_style_matrix_and_blending_alone():
    app = Scene(Fixed, fixed(R), probe=True)
    with_overlay = render(app)
    assert app.after == app.before  # colour, blend mode, line width, matrix, stack depth
    plain = render(Scene(probe=True))
    # The probe rectangle, drawn after the panel, looks as it does without the panel.
    np.testing.assert_array_equal(with_overlay[250:310, 560:620], plain[250:310, 560:620])


class InkedScene(Scene):
    """Scene with a wide red stroke and a blue tint set before the panel."""

    def draw(self):
        kiln.stroke(255, 0, 0, width=6)
        kiln.tint(0, 0, 255)
        super().draw()
        kiln.stroke(None)
        kiln.tint(255)


@pytest.mark.gpu
def test_overlay_ignores_the_callers_stroke_and_tint():
    plain = render(Scene(Fixed, fixed(S)))
    inked = render(InkedScene(Fixed, fixed(S)))
    assert np.array_equal(plain, inked)


@pytest.mark.gpu
def test_overlay_of_an_empty_population_and_a_lone_leaf_draws():
    pixels = render(Scene(Fixed, fixed(S, n=0)))
    assert len(changed(pixels)) > 1000
    assert near(pixels, overlay.INK[0]) == 0  # nothing to count, no colour


class Go(agents.Agent, debug=True):
    @agents.leaf
    def go(self):
        return agents.RUNNING

    tree = go


class Far(agents.Agent, debug=True):
    @agents.leaf
    def wander_toward_the_far_goal(self):
        return agents.RUNNING

    tree = wander_toward_the_far_goal


def named(name=None):
    """A class of one leaf, ``act``, shown as ``name``."""

    class Named(agents.Agent, debug=True):
        @agents.leaf(name=name)
        def act(self):
            return agents.RUNNING

        tree = act

    return Named


@pytest.mark.gpu
def test_overlay_is_wider_for_longer_names():
    short = changed(render(Scene(Go, Go.population(5))))[:, 1].max()
    long = changed(render(Scene(Far, Far.population(5))))[:, 1].max()
    assert long > short + 60


@pytest.mark.gpu
def test_overlay_shows_a_node_name():
    plain, wide = named(), named("wander_toward_the_far_goal")
    narrow = changed(render(Scene(plain, plain.population(5))))[:, 1].max()  # "act"
    shown = changed(render(Scene(wide, wide.population(5))))[:, 1].max()
    assert shown > narrow + 60


@pytest.mark.gpu
def test_overlay_cuts_long_names_short():
    long = named("wander_toward_the_far_away_goal_and_then_some_" * 3)
    pop = long.population(5)
    assert max(len(name) for _, name in long.tree_view(pop).nodes) > 100  # the whole name
    pixels = render_frames(Scene(long, pop), frames=2, size=(1000, 200))
    cols = changed(pixels)[:, 1]
    # The name column ends at NAME_MAX, then the bar and three counts, and the shadow.
    assert cols.max() < 40 + overlay.NAME_MAX + 260
    # A name that fits is left alone: a short one gives a narrower panel than a cut one.
    short = changed(render_frames(Scene(Go, Go.population(5)), frames=2, size=(1000, 200)))
    assert short[:, 1].max() < cols.max() - 100


@pytest.mark.gpu
def test_overlay_counts_draw_their_digits():
    def render_count(n):
        return render(Scene(Fixed, fixed(R, n)))

    ten, eleven = render_count(10), render_count(11)
    rows, cols = np.argwhere((ten != eleven).any(axis=2)).T
    assert len(rows) > 20  # "10" and "11" are different pictures
    # The only difference is the RUNNING count of the one node, in the panel's right half.
    top = 30 + overlay.HEADER
    assert top <= rows.min() and rows.max() < top + overlay.ROW
    box = changed(ten)[:, 1]
    assert cols.min() > (box.min() + box.max()) / 2
    # What changed is ink in the RUNNING colour: the digits.
    digits = eleven[top : top + overlay.ROW, cols.min() : cols.max() + 1]
    assert near(digits, overlay.INK[1], 60) > 20


class Distorted(kiln.App):
    """Draws the panel under a rotated, scaled caller matrix, or inside an Fbo."""

    def __init__(self, pop, fbo):
        self.pop = pop
        self.view = Fixed.tree_view(pop)
        self.fbo = fbo

    def setup(self):
        self.canvas = kiln.Fbo(*WINDOW) if self.fbo else None

    @staticmethod
    def state():
        return (kiln.current_style(), _state.renderer.matrix)

    def draw(self):
        kiln.background(*GROUND)
        Fixed.run(self.pop)
        with kiln.transform():
            kiln.translate(300, 100)
            kiln.rotate(math.radians(12))
            kiln.scale(1.25, 1.25)
            kiln.fill(10, 200, 30, 128)
            kiln.blend(kiln.Blend.MULTIPLY)
            before = self.state()
            if self.canvas is None:
                self.view.draw(0, 0)
                self.same = before == self.state()
            else:
                with self.canvas:
                    kiln.background(*GROUND)
                    inside = self.state()
                    self.view.draw(40, 30)
                    self.same = inside == self.state()
                kiln.blend(kiln.Blend.ALPHA)
                kiln.tint(255)
                self.canvas.draw(0, 0)


@pytest.mark.gpu
@pytest.mark.parametrize("fbo", [False, True])
def test_overlay_under_a_rotated_scaled_matrix_and_inside_an_fbo(fbo):
    app = Distorted(fixed(R), fbo)
    pixels = render(app)
    assert app.same  # the caller's style and matrix come back as they were
    assert near(pixels, overlay.INK[1], 30) > 100  # the panel and its bar drew
    if not fbo:
        # Rotated by 12 degrees, a panel 500 wide stands over 100 points taller than upright.
        rows, _ = changed(pixels).T
        assert rows.max() - rows.min() > 150
