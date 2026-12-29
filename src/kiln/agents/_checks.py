"""What a newcomer gets wrong in an agent class's ``step``, said on the line they wrote.

A step is plain Python, but it runs compiled, over the rows of arrays, so a few things that
work in Python can't work in it: ``self`` as an object, a method or a property, a function
that runs only in plain Python (``kiln.circles``), a list in a global. numba's own error
for each is long and points at Kiln's code. These checks say what is wrong in a sentence,
on the user's line, before numba runs, and re-say in one line any error numba still gives.

The checks run where they can see what they need:

- ``self`` on its own, ``f(self, ...)`` and ``self`` in a function inside step: when the
  class is made (``_rewrite``).
- fields: at the first run of each class, since a base class's step may use the fields
  its subclasses declare.
- calls and globals: at the first build, when the module's globals are all defined.
- numba's errors: when the kernel raises one.

Nothing here imports numba at module level: only ``compile_error`` does, once a kernel
exists and numba is loaded anyway.
"""

from __future__ import annotations

import ast
import builtins
import difflib
import enum
import inspect
import linecache
import os
import re
import textwrap
import traceback
import types
from typing import TYPE_CHECKING, cast

import numpy as np

from kiln.agents import steer

if TYPE_CHECKING:  # _rewrite imports this module; only the annotations need it back
    import kiln.agents._rewrite

KNOWN = ("pos", "vel", "kind", "id")  # what every population has
DRAWS = ("random", "normal")  # self.random(), self.normal(mu, sigma): the agent's draws
AGE = "intent_age"  # self.intent_age("goal"): seconds since a mind last wrote goal
METHODS = (*DRAWS, AGE)  # what self.<name>(...) means inside a step: no class may define them
# self.neighbours, other.distance, the draws and the age: not field names
RESERVED = ("neighbours", "distance", *METHODS)
# Plain Python functions that numba compiles in their place (np.ones, math.hypot, ...).
_ALLOWED = ("math", "cmath", "numpy", "numba", "random")
_KEEP_ID = "keep its id in an int field (target: int = -1, then {me}.target = other.id)"

# The steering functions a step calls with self first, for that agent's force (_one.py).
STEERING = (
    "seek",
    "arrive",
    "flee",
    "pursue",
    "evade",
    "wander",
    "separate",
    "align",
    "cohere",
    "follow",
    "follow_path",
    "contain",
    "avoid",
    "drift",
    "sniff",
    "blocked",
    "primordial",
)
# What each argument of a steering function is, inside a step.
_KINDS = {
    "target": "a point, (x, y) or an array of 2 numbers",
    "threat": "a point, (x, y) or an array of 2 numbers",
    "target_vel": "a velocity, (vx, vy) or an array of 2 numbers",
    "threat_vel": "a velocity, (vx, vy) or an array of 2 numbers",
    "flow": "a FlowField passed to run()",
    "field": "a Field passed to run()",
    "walls": "a Field passed to run()",
    "channel": "a whole number, one of the field's channels",
    "path": "an (m, 2) numpy array of points",
    "bounds": "two corners, ((x0, y0), (x1, y1))",
    "centers": "a (k, 2) numpy array",
    "radii": "one number, or a numpy array of one per obstacle",
    "mask": "a bool array of one per agent, passed to run(), or None",
    "max_lead": "a number, or None for no limit",
    "closed": "True or False",
}


def _signature(name: str) -> inspect.Signature:
    """A steering function's signature for one agent: the array function's, after ``pop``.

    ``wander`` takes no ``rng`` inside a step: it draws from the step's own generator.
    """
    params = list(inspect.signature(getattr(steer, name)).parameters.values())[1:]
    return inspect.Signature([p.replace(annotation=p.empty) for p in params if p.name != "rng"])


def steering_signature(name: str) -> str:
    """``agents.seek(self, target, max_speed)``'s arguments after ``self``, as text."""
    return str(_signature(name))[1:-1]


def steering(func: ast.expr, glob: dict) -> str | None:
    """The steering function's name if ``func`` resolves to one of ``kiln.agents.steer``'s."""
    target = resolve(func, glob)
    return next((name for name in STEERING if target is getattr(steer, name)), None)


def _self_first(node: ast.Call, me: str) -> bool:
    return bool(node.args) and isinstance(node.args[0], ast.Name) and node.args[0].id == me


def _whole(call: str, me: str, name: str) -> str:
    """What to say of a steering function called on something other than the agent."""
    return (
        f"{call} works on the whole population at once; inside a step it takes the agent "
        f"first and gives its force, as {call}({me}, {steering_signature(name)})"
    )


def steering_call(where: str, me: str, name: str, node: ast.Call) -> None:
    """Refuses a call of a steering function inside a step that doesn't fit one agent.

    Raises:
        TypeError: If ``self`` doesn't come first, an argument is starred, ``wander`` is
            passed an ``rng``, or the arguments don't fit the function's.
    """
    call = ast.unparse(node.func)
    at = f"{where}, line {node.lineno}"
    takes = f"{call}({me}, {steering_signature(name)})"
    if not _self_first(node, me):
        raise TypeError(f"{at}: {ast.unparse(node)}: {_whole(call, me, name)}")
    if any(isinstance(a, ast.Starred) for a in node.args) or any(
        k.arg is None for k in node.keywords
    ):
        raise TypeError(f"{at}: write out {call}'s arguments, as {takes}, without * or **")
    if name == "wander" and (len(node.args) > 2 or any(k.arg == "rng" for k in node.keywords)):
        raise TypeError(
            f"{at}: inside a step, {call}({me}, strength) draws the agent's own random numbers, "
            f"from the rng passed to run(), so it takes none; write {call}({me}, strength), "
            f"or {call}({me}, strength, dt=dt)"
        )
    if name == "sniff" and (len(node.args) > 5 or any(k.arg == "rng" for k in node.keywords)):
        raise TypeError(
            f"{at}: inside a step, {call}({me}, field, angle, reach, turn) draws the agent's own "
            "coin, from the rng passed to run(), so it takes none; give a channel by name, as "
            "channel=1"
        )
    try:
        _signature(name).bind(*node.args[1:], **{k.arg: k.value for k in node.keywords if k.arg})
    except TypeError as error:
        raise TypeError(f"{at}: {ast.unparse(node)}: {error}; it takes {takes}") from None


_DRAW_SIGNATURES = {
    "random": inspect.Signature([]),
    "normal": inspect.Signature(
        [
            inspect.Parameter("mu", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=0.0),
            inspect.Parameter("sigma", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=1.0),
        ]
    ),
}


def draw_call(where: str, me: str, name: str, node: ast.Call) -> list[ast.expr]:
    """The arguments of ``self.random()`` or ``self.normal(mu, sigma)``, defaults filled in.

    Raises:
        TypeError: If an argument is starred or the arguments don't fit.
    """
    takes = f"{me}.{name}({str(_DRAW_SIGNATURES[name])[1:-1]})"
    at = f"{where}, line {node.lineno}"
    if any(isinstance(a, ast.Starred) for a in node.args) or any(
        k.arg is None for k in node.keywords
    ):
        raise TypeError(f"{at}: write out {me}.{name}'s arguments, as {takes}, without * or **")
    try:
        bound = _DRAW_SIGNATURES[name].bind(
            *node.args, **{k.arg: k.value for k in node.keywords if k.arg}
        )
    except TypeError as error:
        raise TypeError(f"{at}: {ast.unparse(node)}: {error}; it takes {takes}") from None
    bound.apply_defaults()
    return [v if isinstance(v, ast.expr) else ast.Constant(v) for v in bound.arguments.values()]


def age_call(where: str, me: str, node: ast.Call) -> str:
    """The intent field ``self.intent_age("goal")`` names.

    Raises:
        TypeError: If it isn't called with one field's name, written out.
    """
    if (
        len(node.args) != 1
        or node.keywords
        or not isinstance(node.args[0], ast.Constant)
        or not isinstance(node.args[0].value, str)
        or not node.args[0].value.isidentifier()
    ):
        raise TypeError(
            f"{where}, line {node.lineno}: {ast.unparse(node)}: {me}.intent_age takes one "
            f'intent field\'s name, written out, as {me}.intent_age("goal")'
        )
    return node.args[0].value


def _status_named(value: ast.expr, glob: dict) -> bool:
    """Whether ``value`` names one of ``agents.Status``'s members: ``agents.RUNNING``."""
    from kiln.agents.tree import Status

    return isinstance(value, (ast.Name, ast.Attribute)) and isinstance(resolve(value, glob), Status)


def returned(where: str, me: str, role: str, node: ast.Return, glob: dict) -> None:
    """Refuses what a leaf or a condition plainly can't return, when the class is made.

    A leaf returns its status, ``agents.SUCCESS``, ``agents.FAILURE`` or ``agents.RUNNING``,
    and a condition True or False; what the code doesn't show is checked as it returns.

    Raises:
        TypeError: On a ``return`` with no value, a leaf returning a test, or a condition
            returning a status.
    """
    at = f"{where}, line {node.lineno}"
    value = node.value
    if role == "leaf":
        if value is None:
            raise TypeError(f"{at}: {LEAF_RETURNS}")
        test = (ast.Compare, ast.BoolOp)
        if (
            isinstance(value, test)
            or (isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.Not))
            or (isinstance(value, ast.Constant) and isinstance(value.value, bool))
        ):
            raise TypeError(f"{at}: `{ast.unparse(node)}`: {LEAF_RETURNS}; {A_TEST}")
        return
    if value is None:
        raise TypeError(f"{at}: {CONDITION_RETURNS.format(me=me)}")
    if _status_named(value, glob):
        raise TypeError(f"{at}: `{ast.unparse(node)}`: {CONDITION_RETURNS.format(me=me)}; {A_LEAF}")


MARK = "kiln tree: "  # starts what a compiled leaf's wrong return says (_compile, _tree)
LEAF_RETURNS = "a leaf returns its status: agents.SUCCESS, agents.FAILURE or agents.RUNNING"
CONDITION_RETURNS = "a condition returns True or False, such as return {me}.battery < 0.2"
A_TEST = "a test that returns True or False is an @agents.condition"
A_LEAF = "a condition is never RUNNING: one that returns a status is an @agents.leaf"


def steering_kinds(name: str) -> str:
    """What a steering function's arguments are, for a message."""
    kinds = [f"{p}: {_KINDS.get(p, 'a number')}" for p in _signature(name).parameters]
    return "; ".join(kinds)


def forces(fn: ast.FunctionDef, where: str, me: str, glob: dict) -> None:
    """Refuses arithmetic on a force: a steering function gives it as a tuple, ``(fx, fy)``.

    A tuple can't be added to or scaled as a whole (in Python, ``+`` would join two of
    them), so a force is taken apart first: ``fx, fy = agents.seek(self, ...)``. The step
    is read in order, so a name holds a force from where it is given one (a steering call,
    another force's name, ``a if c else b`` of forces) until it is given something else.

    Raises:
        TypeError: On the first line that adds, subtracts, scales or negates a force.
    """
    made = {
        id(n): name
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and _self_first(n, me) and (name := steering(n.func, glob))
    }
    named: dict[str, str] = {}

    def force(e: ast.expr | None) -> str | None:
        if isinstance(e, ast.Call):
            return made.get(id(e))
        if isinstance(e, ast.Name):
            return named.get(e.id)
        if isinstance(e, ast.IfExp):
            return force(e.body) or force(e.orelse)
        if isinstance(e, ast.NamedExpr):
            return force(e.value)
        return None

    def bind(target: ast.expr, value: ast.expr | None) -> None:
        if isinstance(target, ast.Name):
            name = force(value)
            if name:
                named[target.id] = name
            else:
                named.pop(target.id, None)
        elif isinstance(target, (ast.Tuple, ast.List)):
            values = value.elts if isinstance(value, (ast.Tuple, ast.List)) else []
            if len(values) != len(target.elts):  # fx, fy = agents.seek(...): numbers
                values = [None] * len(target.elts)
            for part, each in zip(target.elts, values, strict=True):
                bind(part, each)
        elif isinstance(target, ast.Starred):
            bind(target.value, None)

    # What happens in the step, in order: a check where an operator is, a name given a value
    # after the value it is given.
    events: list[tuple[tuple[int, int, int], ast.stmt | ast.expr]] = []
    for n in ast.walk(fn):
        if isinstance(n, (ast.BinOp, ast.AugAssign, ast.UnaryOp)):
            events.append(((n.lineno, n.col_offset, 0), n))
        elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and n.value is not None:
            events.append(((n.value.end_lineno or 0, n.value.end_col_offset or 0, 1), n))
        elif isinstance(n, (ast.For, ast.AsyncFor)):
            events.append(((n.lineno, n.col_offset, 1), n))
    for _, n in sorted(events, key=lambda e: e[0]):
        if isinstance(n, ast.Assign):
            for target in n.targets:
                bind(target, n.value)
            continue
        if isinstance(n, (ast.AnnAssign, ast.NamedExpr)):
            bind(n.target, n.value)
            continue
        if isinstance(n, (ast.For, ast.AsyncFor)):
            bind(n.target, None)
            continue
        if isinstance(n, ast.BinOp):
            parts = [n.left, n.right]
        elif isinstance(n, ast.AugAssign):
            parts = [n.target, n.value]
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            parts = [n.operand]
        else:
            continue
        name = next((f for f in map(force, parts) if f), None)
        if name is not None:
            raise TypeError(
                f"{where}, line {n.lineno}: `{ast.unparse(n)}`: {name} gives this agent's "
                "force as a tuple, (fx, fy), which can't be added to or scaled as a whole; "
                f"take it apart first, as fx, fy = agents.{name}({me}, ...), and work with "
                "fx and fy"
            )


# -- when the class is made: self ---------------------------------------------------------


def bare_self(where: str, line: int, me: str) -> str:
    """``self`` on its own, once its fields are rewritten: it isn't an object."""
    return (
        f"{where}, line {line}: {me} on its own isn't an object here. Kiln keeps the agents "
        f"as rows of arrays, so a step reads and writes {me}'s fields ({me}.energy); to "
        f"remember another agent, {_KEEP_ID.format(me=me)}"
    )


def passes_self(where: str, me: str, node: ast.Call, glob: dict) -> str:
    """``f(self, ...)``: the agent passed to a call, with a hint chosen by what ``f`` is."""
    func = node.func
    call = ast.unparse(func)
    if _module_of(resolve(func, glob)).startswith("kiln.agents"):
        hint = (
            f"{call} works on the whole population at once: call it before or after run(), "
            "or write what it does for one agent here"
        )
    elif call.endswith((".append", ".add", ".insert", ".extend")):
        hint = f"to remember another agent, {_KEEP_ID.format(me=me)}"
    else:
        hint = f"pass it {me}'s fields ({me}.pos, {me}.energy) instead"
    return (
        f"{where}, line {node.lineno}: {ast.unparse(node)} passes the agent itself, which "
        f"isn't an object here; {hint}"
    )


def draws_in(node: ast.AST, me: str) -> tuple[int, str] | None:
    """The line and name of the first ``self.random()`` or ``self.normal()`` in ``node``."""
    for inner in ast.walk(node):
        if not isinstance(inner, ast.Call):
            continue
        func = inner.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == me
            and func.attr in DRAWS
        ):
            return inner.lineno, func.attr
    return None


def self_in_function(where: str, node: ast.AST, me: str) -> str | None:
    """A function or lambda inside step that uses ``self``, which it can't; None if not."""
    draw = draws_in(node, me)
    if draw is not None:
        return (
            f"{where}, line {draw[0]}: a function inside step can't draw {me}.{draw[1]}(); "
            f"draw in step and pass the number, as x = {me}.random(), then f(x)"
        )
    for inner in ast.walk(node):
        if isinstance(inner, ast.Name) and inner.id == me:
            return (
                f"{where}, line {inner.lineno}: a function inside step can't use {me}; "
                f"pass it {me}'s fields ({me}.energy) instead"
            )
    return None


# -- at the first run of a class: fields --------------------------------------------------


def fields(step: kiln.agents._rewrite.Step, cls: type) -> None:
    """Refuses a ``self.<name>`` the class doesn't declare, saying what was probably meant.

    Args:
        step: The rewritten step, which records each field it uses and its first line.
        cls: The class being run, whose fields the step must find: a base's step may use
            fields its subclass declares.

    Raises:
        TypeError: For the first ``self.<name>`` that isn't one of ``cls``'s fields.
    """
    known = {*cls._fields, *KNOWN}
    me = step.me
    seen = [(me, f, n) for f, n in step.lines.items()]
    seen += [(step.other, f, n) for f, n in step.old_lines.items()]
    for who, field, line in sorted(seen, key=lambda s: s[2]):
        if field in known:
            continue
        at = f"{step.where}, line {line}: {who}.{field}"
        if field == "distance":  # self.distance; _rewrite refuses self.neighbours
            raise TypeError(
                f"{at} isn't a field: distance is how far a neighbour is, other.distance "
                f"inside for other in {me}.neighbours:"
            )
        if field.startswith("_"):
            raise TypeError(
                f"{at}: a field's name can't start with _; name it {field.lstrip('_') or 'x'}"
            )
        value = inspect.getattr_static(cls, field, None)
        if type(value).__module__ == "kiln.agents.tree":  # a leaf or a composite of the tree
            raise TypeError(
                f"{at} is a node of the tree, which a leaf can't call; put what two leaves "
                "share in an @numba.njit function and call it from both"
            )
        if isinstance(value, staticmethod) and hasattr(value.__func__, "py_func"):
            raise TypeError(
                f"{at} is an @numba.njit function kept in the class, which a compiled step "
                f"can't reach through {who}; move it out of the class, keeping @numba.njit, "
                f"and call it as {field}(...)"
            )
        if isinstance(value, property):
            raise TypeError(f"{at} is a property, which a compiled step can't run; make it a field")
        if isinstance(value, (staticmethod, classmethod)) or callable(value):
            raise TypeError(
                f"{at} is a method, and a compiled step can't call the class's methods; make "
                "it a function with @numba.njit and pass it the fields it needs"
            )
        if isinstance(value, (bool, int, float)):
            raise TypeError(
                f"{at} has a value but no type, so it isn't a field. For a value per agent, "
                f"write {field}: {type(value).__name__} = {value!r} in the class; for one value "
                f"shared by all, make it a module constant and read it as {field}"
            )
        if value is not None:
            raise TypeError(
                f"{at} is a {type(value).__name__} of the class, not a field; make it a module "
                f"constant and read it as {field}"
            )
        close = difflib.get_close_matches(field, sorted(known), n=1)
        if close:
            hint = f"; did you mean {who}.{close[0]}?"
        else:
            hint = f"; declare it in the class with a type, such as {field}: float = 0.0"
        raise TypeError(f"{at} isn't a field of {cls.__qualname__}{hint}")


# -- at the first build: calls and globals ------------------------------------------------


def resolve(func: ast.expr, glob: dict) -> object:
    """What ``a.b.c`` names, starting from a module global; None if it doesn't resolve."""
    chain = []
    while isinstance(func, ast.Attribute):
        chain.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name) or func.id not in glob:
        return None
    target = glob[func.id]
    for attribute in reversed(chain):
        target = getattr(target, attribute, None)
    return target


def _module_of(target: object) -> str:
    return getattr(target, "__module__", None) or ""


def _root(node: ast.expr) -> ast.expr:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node


def _source(step: kiln.agents._rewrite.Step) -> ast.FunctionDef:
    """The step as the user wrote it when the class was made, with the file's line numbers."""
    if step.tree is None:
        raise TypeError(f"{step.where}: the step's source wasn't kept when the class was made")
    return step.tree


def _locals(fn: ast.FunctionDef) -> set[str]:
    """The step's parameters and every name it sets, in it or in a function inside it."""
    names = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not fn:
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            names.add(node.name)
    return names


def _call_hint(call: str, module: str, name: str, owner: str) -> str:
    if module.startswith("kiln.agents") and name in STEERING:
        return _whole(call, "self", name)
    if module.startswith("kiln.agents"):
        return (
            f"{call} works on the whole population at once: call it before or after run(), "
            "or write what it does for one agent here"
        )
    if module.startswith("kiln.graphics"):
        return "Draw in draw(), from the population's arrays, such as kiln.circles(pop.pos, ...)"
    if module.split(".")[0] == "kiln" and name in ("random", "random_gaussian"):
        return (
            "Use self.random() here, or self.normal(mu, sigma): the agent's own numbers, "
            f"from the rng passed to run ({owner}.run(pop, ..., rng=rng))"
        )
    if module.split(".")[0] == "kiln" and name == "noise":
        return (
            f"Compute it into a field before run(), since {call} takes arrays: with "
            f"n: float = 0.0 in the class, pop.n[:] = {call}(pop.pos[:, 0], pop.pos[:, 1]), "
            "then read self.n"
        )
    if module.split(".")[0] == "kiln":
        return f"Call {call} before run() and pass the result in, or use math or numpy here"
    return f"Mark {call} @numba.njit if it only does arithmetic"


# numba compiles these only with scipy, for BLAS and LAPACK; Kiln doesn't depend on it.
_LINEAR = ("dot", "vdot", "matmul")
_NO_SCIPY = (
    "numba compiles it only with scipy, which Kiln doesn't use. For 2D vectors use "
    "math.hypot(x, y) for a length, or write the sum, a[0] * b[0] + a[1] * b[1]"
)


def _scipy_in(target: object, depth: int = 0) -> tuple[str, int] | None:
    """Where an ``@numba.njit`` function calls what needs scipy, however deep: (file, line)."""
    function = getattr(target, "py_func", None)
    if not isinstance(function, types.FunctionType) or depth > 8:
        return None
    try:
        lines, first = inspect.getsourcelines(function)
        tree = ast.parse(textwrap.dedent("".join(lines)))
        path = inspect.getsourcefile(function) or "<helper>"
    except (OSError, TypeError, SyntaxError):
        return None
    for node in sorted(ast.walk(tree), key=_place):
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.MatMult):
            return path, first + node.lineno - 1
        if isinstance(node, ast.Call):
            called = resolve(node.func, function.__globals__)
            if _needs_scipy(called):
                return path, first + node.lineno - 1
            deeper = _scipy_in(called, depth + 1)
            if deeper is not None:
                return deeper
    return None


def no_scipy(step: kiln.agents._rewrite.Step) -> str:
    """numba's ImportError for scipy, from a helper the step calls, on the step's line."""
    for part in step.parts or (step,):  # a tree: the first of its leaves that calls one
        glob = part.one.__globals__
        for node in sorted(ast.walk(_source(part)), key=_place):
            if isinstance(node, ast.Call):
                found = _scipy_in(resolve(node.func, glob))
                if found is not None:
                    return (
                        f"{part.where}, line {node.lineno}: {_what(part)} calls "
                        f"{ast.unparse(node.func)}, which uses np.linalg, np.dot or @ "
                        f"({found[0]}, line {found[1]}); {_NO_SCIPY}"
                    )
    return f"{step.where}: a function the step calls uses np.linalg, np.dot or @; {_NO_SCIPY}"


def _what(step: kiln.agents._rewrite.Step) -> str:
    """What a message calls the function: step, or a tree's leaf by its name."""
    return "step" if step.role in ("step", "tree") else step.where.split(" (")[0].rsplit(".")[-1]


def holder(
    step: kiln.agents._rewrite.Step, path: str, line: int
) -> kiln.agents._rewrite.Step | None:
    """The step, or the tree's leaf, written at ``path``, ``line``; None if none is."""
    for part in step.parts or (step,):
        if path == part.path and part.first <= line < part.first + len(part.source):
            return part
    return None


def unfit(step: kiln.agents._rewrite.Step, error: BaseException) -> str:
    """What a leaf or a condition returned that it can't, on its line (plain Python)."""
    for frame in reversed(traceback.extract_tb(error.__traceback__)):
        part = holder(step, frame.filename, frame.lineno or 0)
        if part is not None and frame.lineno:
            code = part.source[frame.lineno - part.first].strip()
            return f"{part.where}, line {frame.lineno}: `{code}`: {error}"
    return f"{step.where}: {error}"


def _needs_scipy(target: object) -> bool:
    """Whether numba needs scipy for ``target``: ``np.linalg.*``, ``np.dot``, ``np.matmul``."""
    if _module_of(target).startswith("numpy.linalg"):
        return True
    return any(target is getattr(np, name) for name in _LINEAR)


# Kiln's objects that change as the sketch runs, and what to pass to run() instead.
_LIVE = {
    "Mouse": "{0}.x, {0}.y",
    "Clock": "{0}.time",
    "Window": "{0}.width, {0}.height",
    "Keys": "kiln.Key.LEFT in {0}",
}
_MISSING = object()


def _namespace(value: object) -> bool:
    """Whether a compiled step can read attributes of ``value``: a module, an enum, an array."""
    if isinstance(value, (types.ModuleType, np.ndarray, np.generic, bool, int, float, complex)):
        return True
    return isinstance(value, type) and issubclass(value, enum.Enum)


def _code(value: object) -> bool:
    """Whether ``value`` is code numba can call: a function, a builtin, a ufunc, a class."""
    code = (types.FunctionType, types.BuiltinFunctionType, types.MethodType, np.ufunc, type)
    if isinstance(value, code):
        return True
    return callable(value) and type(value).__module__.split(".")[0] == "numba"  # @njit, ...


def _bad_value(value: object) -> object:
    """What a compiled step can't read in ``value``, or None: a list, an object."""
    if isinstance(value, tuple):
        return next((bad for v in value if (bad := _bad_value(v)) is not None), None)
    plain = (str, bytes, bool, int, float, complex, np.ndarray, np.generic, np.dtype)
    if value is None or isinstance(value, (*plain, types.ModuleType, enum.Enum)) or _code(value):
        return None
    return value


def _read(step: kiln.agents._rewrite.Step, node: ast.expr, glob: dict, called: bool) -> None:
    """Refuses a global the step reads, ``a.b.c``, that a compiled step can't."""
    where = f"{step.where}, line {node.lineno}"
    root = _root(node)
    if not isinstance(root, ast.Name):  # the caller checked
        return
    name = root.id
    if name not in glob:
        if hasattr(builtins, name):
            return
        close = difflib.get_close_matches(name, [*glob, *vars(builtins)], n=1)
        hint = f"; did you mean {close[0]}?" if close else "; import it or define it first"
        raise TypeError(f"{where}: {name} isn't defined{hint}")
    chain = []
    part = node
    while isinstance(part, ast.Attribute):
        chain.append(part.attr)
        part = part.value
    value, path, full = glob[name], name, ast.unparse(node)
    for attribute in reversed(chain):
        if isinstance(value, (list, dict, set)):
            raise TypeError(_container(where, path, value, value))
        if not _namespace(value):
            raise TypeError(f"{where}: step reads {full} through {_through(step, path, value)}")
        try:
            inner = getattr(value, attribute, _MISSING)
        except Exception:  # a module's __getattr__ that fails: numba will say
            return
        if inner is _MISSING:
            if not isinstance(value, types.ModuleType):
                return  # numba names the attribute that isn't there
            close = difflib.get_close_matches(attribute, dir(value), n=1)
            hint = f"; did you mean {path}.{close[0]}?" if close else ""
            raise TypeError(f"{where}: {path} has no {attribute}{hint}")
        value, path = inner, f"{path}.{attribute}"
    if called:
        return  # judged as a call
    bad = _bad_value(value)
    if bad is None:
        return
    if isinstance(bad, (list, dict, set)):
        raise TypeError(_container(where, full, value, bad))
    raise TypeError(f"{where}: step reads {_through(step, full, value)}")


def _container(where: str, path: str, value: object, bad: object) -> str:
    held = "" if bad is value else f" holding a {type(bad).__name__}"
    return (
        f"{where}: step reads {path}, a {type(value).__name__}{held}; a compiled step reads "
        "numbers, tuples and numpy arrays from globals, and can't change them. Make it a "
        "tuple or a numpy array, or collect what you need after run(), from the "
        "population's arrays"
    )


def _through(step: kiln.agents._rewrite.Step, path: str, value: object) -> str:
    """What is wrong with reading ``value`` (named ``path``) in a compiled step, and what to do."""
    kind = type(value).__name__
    if isinstance(value, type):
        return (
            f"{path}, a class; a compiled step reads numbers, tuples and numpy arrays from the "
            "module, not a class's attributes. Make each value a module constant, or pass it "
            "to run()"
        )
    if kind in _LIVE or type(value).__module__.split(".")[0] == "kiln":
        example = _LIVE.get(kind, "{0}").format(path)
        return (
            f"{path}, which changes as the sketch runs, and a compiled step fixes what it "
            f"reads from the module when the class first runs. Pass the value to run(), "
            f"e.g. {step.owner}.run(pop, dt, {example})"
        )
    return (
        f"{path}, a {kind} object; a compiled step reads numbers, strings, tuples and numpy "
        f"arrays from the module, fixed when the class first runs. Make what it needs a "
        "module constant, or pass it to run()"
    )


def _place(node: ast.AST) -> tuple[int, int]:
    return getattr(node, "lineno", 0), getattr(node, "col_offset", 0)


def calls(step: kiln.agents._rewrite.Step) -> None:
    """Refuses what a compiled step can't do with a global, before numba tries.

    Every global the step reads must be defined, and be something compiled code can
    read: a number, a string, a tuple, a numpy array or scalar, a module, an enum, or code
    to call. A list, a dict, a set, an object (``kiln.mouse``) or a class used for its
    attributes is refused, as is a name that isn't defined, which numba would otherwise
    report without a line (the step is inlined into the loop). A call is judged by what
    it resolves to: a plain Python function is refused unless it is one numba compiles in
    its place (math, cmath, numpy, numba, random), and so are ``np.linalg``, ``np.dot``,
    ``np.matmul`` and ``@``, which numba compiles only with scipy. Builtins, methods,
    ufuncs and ``@numba.njit`` functions pass, and numba judges them.

    Args:
        step: The rewritten step.

    Raises:
        TypeError: On the first line that reads or calls what a compiled step can't.
    """
    glob = step.one.__globals__
    fn = _source(step)
    mine = _locals(fn)
    parents = {child: node for node in ast.walk(fn) for child in ast.iter_child_nodes(node)}
    for node in sorted(ast.walk(fn), key=_place):
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.MatMult):
            raise TypeError(
                f"{step.where}, line {node.lineno}: step multiplies with @; {_NO_SCIPY}"
            )
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
            parent = parents.get(node)
            root = _root(node)
            longer = isinstance(parent, ast.Attribute) and parent.value is node
            if longer or not isinstance(root, ast.Name) or root.id in mine:
                continue  # part of a longer a.b.c, self.<field>, a parameter or a local
            _read(step, node, glob, isinstance(parent, ast.Call) and parent.func is node)
        if not isinstance(node, ast.Call):
            continue
        root = _root(node.func)
        if isinstance(root, ast.Name) and root.id in mine:
            continue
        if _self_first(node, step.me) and steering(node.func, glob):
            continue  # this agent's force, from _one.py: checked when the class was made
        target = resolve(node.func, glob)
        call = ast.unparse(node.func)
        if _needs_scipy(target):
            raise TypeError(f"{step.where}, line {node.lineno}: step calls {call}; {_NO_SCIPY}")
        if not isinstance(target, types.FunctionType):
            continue  # a builtin, a method, a ufunc, an @njit helper: numba decides
        module = _module_of(target)
        if module.split(".")[0] in _ALLOWED:
            continue
        raise TypeError(
            f"{step.where}, line {node.lineno}: step calls {call}, which runs only in plain "
            "Python; a compiled step can call math, numpy, random and @numba.njit functions. "
            f"{_call_hint(call, module, target.__name__, step.owner)}"
        )


def unset(step: kiln.agents._rewrite.Step) -> None:
    """Refuses a local that an ``if`` sets on some of its paths only, or a loop an agent may
    skip sets only inside, read after it.

    Plain Python stops at the read for an agent whose path left it unset, and compiled
    code reads the value the agent before it left; so it is refused, compiled or not.

    Raises:
        TypeError: On the first line that reads such a local (``_compile.maybe_unset``).
    """
    from kiln.agents import _compile  # loaded already: this runs at the first build

    found = _compile.maybe_unset(step)
    if found is None:
        return
    name, line, at = found
    code = step.source[line - step.first].strip()
    loop = step.source[at - step.first].lstrip().startswith(("for ", "while "))
    why = (
        f"the loop on line {at} may run no time for some agents, and sets it only inside"
        if loop
        else f"the if on line {at} sets it on some paths only"
    )
    where = "" if loop else ", or on every path through the if"
    raise TypeError(
        f"{step.where}, line {line}: `{code}`: {name} may not be set here, since {why}. "
        f"Plain Python would stop with UnboundLocalError, and a compiled step would read the "
        f"{name} the agent before left; give {name} a value before line {at}{where}"
    )


# -- when the kernel raises: numba's error in a line --------------------------------------


def raised(step: kiln.agents._rewrite.Step) -> tuple:
    """The errors the step's own ``raise`` and ``assert`` lines raise, as far as their names show.

    A tree's are its leaves' and its step's. A plain ``tuple``: beartype (KILN_TYPECHECK=1)
    checks one item of a ``tuple[type, ...]`` picked with Python's ``random``, which ``run``
    must leave as the sketch set it.
    """
    kinds = []
    for part in step.parts or (step,):
        names = {**vars(builtins), **part.one.__globals__}
        for node in ast.walk(part.tree) if part.tree is not None else ():
            if isinstance(node, ast.Assert):
                kinds.append(AssertionError)
            elif isinstance(node, ast.Raise) and node.exc is not None:
                exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
                kind = resolve(exc, names)
                if isinstance(kind, type) and issubclass(kind, BaseException):
                    kinds.append(kind)
    return tuple(kinds)


def own_sites(step: kiln.agents._rewrite.Step, error: BaseException) -> list:
    """The step's own ``raise`` and ``assert`` lines that may have raised ``error``.

    One that raises the error's very type and, if its message is written out, the same
    message: ``(part, node, written)`` triples, a tree's leaves' included, ``written``
    False for a message worked out as the step runs, which may be any. ``replay`` runs the
    agents again from where the compiled step left them, so where two lines may have
    raised it, the one it meets first may not be the one that did.
    """
    sites = []
    for part in step.parts or (step,):
        names = {**vars(builtins), **part.one.__globals__}
        for node in ast.walk(part.tree) if part.tree is not None else ():
            if isinstance(node, ast.Assert):
                kind, said = AssertionError, node.msg
            elif isinstance(node, ast.Raise) and node.exc is not None:
                call = node.exc if isinstance(node.exc, ast.Call) else None
                kind = resolve(call.func if call else node.exc, names)
                said = (call.args[0] if call.args else None) if call else None
            else:
                continue
            if type(error) is not kind:
                continue
            written = said is None or isinstance(said, ast.Constant)
            message = "" if said is None else getattr(said, "value", None)
            if not written or str(message) == str(error):
                sites.append((part, node, written))
    return sites


def at_site(part: kiln.agents._rewrite.Step, node: ast.stmt, error: BaseException) -> str:
    """The step's own ``raise`` or ``assert`` that raised ``error``, on its line."""
    code = part.source[node.lineno - part.first].strip()
    what = str(error) or ("the assert failed" if isinstance(error, AssertionError) else "")
    return f"{part.where}, line {node.lineno}: `{code}`: {what or type(error).__name__}"


def python_only(error: BaseException) -> bool:
    """Whether only Python raises ``error``: compiled, numpy's rule gives inf, nan or 0.

    ``1 / 0`` and ``math.exp(1000)`` (an ``ArithmeticError``), ``math.sqrt(-1)`` (a math
    domain error) and ``int(nan)`` raise in Python; compiled code goes on with inf, nan, or
    an integer of no meaning.
    """
    if isinstance(error, ArithmeticError):
        return True
    return isinstance(error, ValueError) and _PYTHON_ONLY.match(str(error)) is not None


# What the math module says outside a function's domain: three words up to Python 3.13, and what
# it expected instead since 3.14 ("expected a nonnegative input, got -1.0").
_PYTHON_ONLY = re.compile(
    r"(math domain error|cannot convert float NaN to integer)$"
    r"|expected (a (finite|nonnegative|positive) input|a number (between|in range from) -1 "
    r"|a noninteger or positive integer|argument value (>|not less than) )"
)


def stopped(
    step: kiln.agents._rewrite.Step, found: BaseException | None, error: BaseException | None
) -> str:
    """An agent's step that failed as it ran, said on its line.

    Args:
        step: The rewritten step.
        found: What the step raised as plain Python, with its traceback; None if it ran.
            An error only Python raises (``python_only``) is no more than a hint: the line
            where the failing agent's Python stopped, which compiled code went past.
        error: What the compiled kernel raised; None if it stopped silently, on all cores.

    Returns:
        The message.
    """
    if isinstance(error, IndexError):
        compiled = f"an index is out of range ({text_of(error)})"
    elif error is None:
        compiled = "an agent's step stopped"
    else:  # an assert without a message says nothing itself
        compiled = text_of(error) or (
            "the assert failed" if isinstance(error, AssertionError) else type(error).__name__
        )
    if found is None:  # the replay didn't meet it: say the compiled error, without a line
        return f"{step.where}: {compiled}; run the class with debug=True to see the line"
    if python_only(found):
        what = (
            f"{type(found).__name__}: {found} as plain Python, where compiled code goes on "
            f"with inf, nan or 0 (numpy's rule); then {compiled}"
        )
    elif isinstance(found, IndexError):
        what = f"an index is out of range: {found}"
    else:  # an assert without a message says nothing itself
        what = str(found) or ("the assert failed" if isinstance(found, AssertionError) else "")
    frames = traceback.extract_tb(found.__traceback__)
    if step.parts:  # a tree: the innermost of its leaves the error passed through
        inner = next((f for f in reversed(frames) if holder(step, f.filename, f.lineno or 0)), None)
        if inner is None or not inner.lineno:
            return f"{step.where}: {what}"
        step = cast("kiln.agents._rewrite.Step", holder(step, inner.filename, inner.lineno))
    frames = [f for f in frames if f.filename == step.path]
    if not frames or frames[-1].lineno is None:
        return f"{step.where}: {what}"
    line = frames[-1].lineno
    if step.first <= line < step.first + len(step.source):
        code = step.source[line - step.first].strip()
    else:
        code = linecache.getline(step.path, line).strip()
    return f"{step.where}, line {line}: `{code}`: {what}"


# The words of numba's messages that Kiln matches to say an error on the user's line, each
# with numba's own wording that holds it. numba rewords messages between releases (0.59,
# 0.62), so the numba range in pyproject.toml is closed, and tests/test_agents_class_errors.py
# checks that every wording is still in the installed numba's source, that each one holds
# its key, and that _REASONS and _NOT_REASONS keep to these keys; a second test raises real
# numba errors and checks the shapes below are still what Kiln parses. A bump that loses one
# fails there, not in thirty behaviour tests. Last checked against numba 0.68.
NUMBA_WORDS = {
    # _REASONS: the line that says what went wrong
    "NameError": ("NameError: name '%s' is not defined",),
    "Untyped global": ("Untyped global name '%s':",),
    "No implementation": ("No implementation of function",),  # _reason adds the `>>> ` call
    "Cannot": (
        "Cannot infer the type of variable",
        "Cannot determine Numba type of",
        "Cannot modify readonly array of type",
    ),
    "Unknown attribute": ("Unknown attribute '{attr}' of type {type}",),
    "Invalid use": ("Invalid use of {0} with parameters ({1})",),
    "Unsupported": ("Unsupported use of cell variable encountered",),
    "Use of unsupported": ("Use of unsupported opcode (%s) found",),
    "The use of": ("The use of VAR_KEYWORD (e.g. **kwargs) is",),
    # _NOT_REASONS: lines that say where
    "Failed in": ("Failed in %s mode pipeline (step: %s)",),
    "During:": ("During: {1}",),
    "File ": ('File "%s", line %d:',),  # also what _lines reads
    "Resolution failure": ("- Resolution failure for {} arguments:",),
    "- Resolution": ("- Resolution failure for {} arguments:",),
    # _lines
    "Raised from": ("Raised from {loc}",),
    # _reason and _WRITE: the signature line of a failed call, with a read-only array in it
    ">>> ": (">>> {fname}({signature})",),
    "readonly ": ("readonly %s",),
    # _STAR_CALL, _refused_call
    "Calling a closure with *args": ("Calling a closure with *args is unsupported",),
    "CALL_FUNCTION_EX": ("CALL_FUNCTION_EX with **kwargs not supported",),
    # _compile._locatable
    "no locator available": ("no locator available",),
}

# The lines of numba's message that say what went wrong, as opposed to where.
_REASONS = (
    "NameError",
    "Untyped global",
    "No implementation",
    "Cannot",
    "Unknown attribute",
    "Invalid use",
    "Unsupported",
    "Use of unsupported",
    "The use of",
)
_NOT_REASONS = ("Failed in", "During:", "File ", "Resolution failure", "- Resolution")


def _lines(text: str, path: str) -> list[int]:
    """The lines of ``path`` numba's message names, in order.

    numba writes a file as its full path, its path from the working directory or its base
    name, as ``File "<path>", line N`` or ``at <path> (N)``; a path may hold spaces.
    """
    named = re.findall(r'File "([^"]+)", line (\d+)', text)
    named += re.findall(r"(?:^\s*at|Raised from) (.+?) \((\d+)\)\s*$", text, re.M)
    real = os.path.realpath(path)
    base = os.path.basename(path)
    return [
        int(n)
        for f, n in named
        if f == base or os.path.realpath(os.path.join(os.getcwd(), f)) == real
    ]


def _reason(text: str, step: kiln.agents._rewrite.Step) -> str:
    """What numba couldn't do, in the user's names, in a sentence."""
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    found = [s for s in lines if s.startswith(_REASONS)]
    others = [s for s in lines if not s.startswith(_NOT_REASONS) and not s.startswith(">")]
    reason = (found or others or ["numba gave no reason"])[0]
    if reason.startswith("No implementation"):  # and the call it has none for, next
        signature = next((s for s in lines if s.startswith(">>> ")), "")
        reason = reason.replace(" found for signature:", f" for {signature[4:]}")
    me, other = step.me, step.other or "other"
    reason = re.sub(r"_kiln_col_(\w+)", rf"{me}.\1", reason)  # the user's names, not Kiln's
    reason = re.sub(r"'?_kiln_old_(\w+?)(\.\d+)?'?(?=\W|$)", rf"{other}.\1", reason)
    reason = re.sub(r"'?_kiln_dist(\.\d+)?'?", f"{other}.distance", reason)
    reason = re.sub(r"'?_kiln_(k|nbr|start)(\.\d+)?'?(?=\W|$)", "the neighbour loop", reason)
    reason = re.sub(r"'_kiln_one_v\d+_(\w+?)(\.\d+)?'", r"\1", reason)  # a local of the step
    from kiln.agents import _compile  # loaded already: numba's error is being said

    if step.tree is not None and _compile.spliceable(step):  # its lines are the loop's own
        mine = "|".join(sorted(map(re.escape, _locals(step.tree)), key=len, reverse=True))
        if mine:  # a local of the step, as numba names it there: 'x.2'
            reason = re.sub(rf"'({mine})\.\d+'", r"\1", reason)
    reason = re.sub(r"'?_kiln_\w+(\.\d+)?'?", "the step", reason)
    reason = re.sub(
        r"Function\(<(?:built-in )?(?:function|class) '?([\w.]+?)'?(?: at[^>]*)?>\)", r"\1", reason
    )
    reason = re.sub(r"Module\(<module '([\w.]+)'[^>]*>\)", r"module \1", reason)
    reason = re.sub(r"<[\w.]+ object(?: at 0x[0-9a-f]+)?>,? ?", "", reason)  # numba's own
    reason = re.sub(r",? (defined at|Raised from) .*$", "", reason)  # where: said already
    reason = re.sub(r" at 0x[0-9a-f]+", "", reason).rstrip(" .:")
    if len(reason) > _LONGEST:  # cut at a word, not inside one
        reason = reason[:_LONGEST].rsplit(" ", 1)[0].rstrip(" ,.:(") + " ..."
    return reason


_LONGEST = 200  # characters of numba's reason a message keeps


# A terminal control sequence (CSI): numba colours its error text with them when
# colorama is installed, as it is beside Jupyter.
_CSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def text_of(error: BaseException | None) -> str:
    """``str(error)`` without the colour codes numba may put in it; "" for None."""
    return "" if error is None else _CSI.sub("", str(error))


# numba's refusal of a write into a read-only array, from its signature line: the array
# written is read-only (a[i] = v, a[:] = v, a.fill(v)), or is a ufunc's out argument. A
# read-only array elsewhere in a signature (self.x = other.vel) is some other mistake.
_WRITE = re.compile(
    r">>> (?:setitem|arr_fill)\(readonly array"
    r"|>>> (?!setitem|getitem)\w+\(.*, readonly array\([^()]*\)\)\s*$",
    re.M,
)


def writes_shared(error: Exception) -> bool:
    """Whether numba refused the step for writing into a read-only array."""
    from numba.core.errors import NumbaError  # loaded already

    return isinstance(error, NumbaError) and _WRITE.search(text_of(error)) is not None


def dropped(error: Exception) -> bool:
    """Whether an agent's error on all cores came back as Python's ``SystemError``.

    Under numba's ``omp`` (and ``tbb``) threading layer, the calling thread runs agents
    too; an error raised there is still set when the kernel returns, so Python raises
    ``SystemError: ... returned a result with an exception set`` from it. Raised on another
    thread, it is dropped instead. Either way the agents' done marks are right.
    """
    return (
        isinstance(error, SystemError)
        and error.__cause__ is not None
        and "returned a result with an exception set" in str(error)
    )


def _shared_write(step: kiln.agents._rewrite.Step, text: str, code: str) -> str | None:
    """What to say when numba refuses a write into a read-only array; None if it isn't one.

    By the time this is said, the arrays passed to ``run`` were writable, so the array is
    a neighbour's copy or one of the module's, which compiled code reads as fixed values.
    The user's line, ``code``, says which: what it assigns to first, then all of it.
    """
    if not _WRITE.search(text):
        return None
    target = code.split("=")[0] if re.search(r"[^=!<>]=[^=]", code) else code
    names = sorted(set(re.findall(r"[A-Za-z_]\w*", target)))
    glob = step.one.__globals__
    mine = {*step.params, *(_locals(step.tree) if step.tree is not None else ())}
    module = [n for n in names if isinstance(glob.get(n), np.ndarray) and n not in mine]
    neighbour = (
        "an agent changes only itself; a neighbour's fields "
        f"({step.other or 'other'}.<field>) are a copy taken when run() began, and can be "
        "read, not written"
    )
    if module:
        return (
            f"a compiled step can't change {module[0]}, a module array: compiled code reads "
            f"the module's values as fixed. Pass {module[0]} to run() and write into it "
            "there; a step that writes into an array passed to run() runs on one core, "
            "agent by agent"
        )
    if step.other is not None and f"{step.other}." in target:
        return neighbour
    passed = [n for n in names if n in step.params]
    if passed:
        return (
            f"the array passed to run() as {passed[0]} is read-only (its flags.writeable is "
            "False); pass one that can be written"
        )
    if step.olds:
        return neighbour
    return (
        "a step can read, not write, a neighbour's fields and the module's arrays; pass an "
        "array to run() to write into it"
    )


_OPERATORS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "**",
    ast.BitAnd: "&",
    ast.BitOr: "|",
    ast.BitXor: "^",
    ast.LShift: "<<",
    ast.RShift: ">>",
}


def in_place(step: kiln.agents._rewrite.Step, error: BaseException) -> str | None:
    """``arr += 1.0`` on an array passed to run(), said on its line; None if it isn't that.

    The arrays passed to ``run`` reach a compiled step read-only, and numba, typing an
    operator that changes a read-only array in place, fails inside itself with an
    ``AttributeError``. The line is the one numba was typing when it failed.
    """
    frames = []
    tb = error.__traceback__
    while tb is not None:
        frames.append(tb.tb_frame)
        tb = tb.tb_next
    typing = os.path.join("numba", "core", "typing", "npydecl.py")
    if not isinstance(error, AttributeError) or not any(
        f.f_code.co_filename.endswith(typing) for f in frames
    ):
        return None
    # The innermost of numba's constraints that has a place: the op itself. In a helper the
    # step calls, that is the helper's line, which isn't the step's: numba's own error then.
    loc = next(
        (
            loc
            for f in reversed(frames)
            if getattr(loc := getattr(f.f_locals.get("self"), "loc", None), "line", None)
        ),
        None,
    )
    line = cast(int, getattr(loc, "line", 0))
    part = holder(step, getattr(loc, "filename", ""), line)
    if part is None or part.tree is None:
        return None
    mine = _locals(part.tree) - {part.me, part.other}  # run's arguments and the step's locals
    nodes = [
        n
        for n in ast.walk(part.tree)
        if isinstance(n, ast.AugAssign)
        and n.lineno <= line <= (n.end_lineno or line)
        and type(n.op) in _OPERATORS
        and isinstance(base := _base(n.target), ast.Name)
        and base.id in mine
    ]
    if len(nodes) != 1:  # none, or two on one line (a += 1.0; b += 1.0): numba's own error
        return None
    node = nodes[0]
    target, op, value = ast.unparse(node.target), _OPERATORS[type(node.op)], node.value
    simple = (ast.Name, ast.Constant, ast.Attribute, ast.Subscript, ast.Call)
    said = ast.unparse(value) if isinstance(value, simple) else f"({ast.unparse(value)})"
    if isinstance(node.target, ast.Name):  # arr, which may be 2D: one element is arr[i, j]
        whole, what = f"{target}[:]", f"all of {target}"
        one = f"{target}[i] {op}= {said} for one element ({target}[i, j] in a 2D array)"
    elif isinstance(node.target, ast.Subscript) and isinstance(node.target.slice, ast.Slice):
        name = ast.unparse(node.target.value)  # arr[:], arr[1:3]
        whole, what, one = target, target, f"{name}[i] {op}= {said} for one element"
    else:  # grid[0], a row: one element is grid[0, j]
        row = cast(ast.Subscript, node.target)
        index = ast.unparse(row.slice)
        whole, what = target, target
        one = f"{ast.unparse(row.value)}[{index}, j] {op}= {said} for one element"
    statements = [n for n in ast.walk(part.tree) if isinstance(n, ast.stmt) and n.lineno == line]
    code = part.source[line - part.first].strip() if len(statements) == 1 else ast.unparse(node)
    return (
        f"{part.where}, line {line}: `{code}` changes {what} in place, which a compiled step "
        f"can't do to an array passed to run(), or to a part of one; write {whole} = {target} "
        f"{op} {said} to change all of it, or {one}. A step that writes into an array passed to "
        "run() runs on one core, agent by agent"
    )


def _base(node: ast.expr) -> ast.expr:
    """The array an element or a slice is of: ``grid`` for ``grid[0][1:]``."""
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        node = node.value
    return node


_ONE = re.compile(r"agents[/\\]_one\.py")  # numba's message names a steering function's line
# numba's refusals of a call it can't inline: f(*args), or f(*args, **kwargs) it can't unpack
_STAR_CALL = re.compile(r"Calling a closure with \*args|CALL_FUNCTION_EX")


def _refused_call(step: kiln.agents._rewrite.Step, text: str) -> tuple[str, int] | None:
    """The generated call numba refused (``_rewrite.call``): what it passes to, and how many.

    Only a call past ``MOST`` arguments, which ``_rewrite.call`` gives a keyword, can be
    refused: the loop's call of the step, or a tick's call of a leaf, whose lines the loop
    of a tree runs itself. numba names it on the step's (or the tree's) ``def`` line, where
    the generated loop and tick are written. A ``*args`` call the user wrote, such as
    ``add(*t)``, is named on its own line, and is said there as any other.
    """
    from kiln.agents._rewrite import MOST  # _rewrite imports this module

    named = _lines(text, step.path)
    if not _STAR_CALL.search(text) or not named or named[0] != step.first:
        return None

    def wide(part: kiln.agents._rewrite.Step) -> bool:
        return len(part.passed) + 1 > MOST  # the row, then what it passes

    if step.parts:  # a leaf's call, in the tick's lines
        part = next((p for p in step.parts if wide(p)), None)  # the first called, the first met
        return None if part is None else (part.where.split(" (")[0], len(part.passed))
    if not wide(step):
        return None
    return "the step", len(step.passed)


_TWIN = re.compile(r"agents[/\\]_(one|rng)\.py")  # a steering function's or a draw's line


def in_twin(step: kiln.agents._rewrite.Step, error: Exception) -> bool:
    """Whether numba stopped inside a steering function or a draw, naming none of the step's lines.

    A compiled step splices them in before numba types it (``_one.compiled``), so numba's
    error names only their own line; ``run`` then types the step again call by call
    (``_compile.retyped``) to find the step's.
    """
    text = str(error)
    paths = {p.path for p in step.parts} | {step.path}
    return bool(_TWIN.search(text)) and not any(_lines(text, path) for path in paths)


def _steering_on(step: kiln.agents._rewrite.Step, line: int) -> tuple[str, str] | None:
    """The steering function called with ``self`` on ``line``, and the call as written."""
    glob = step.one.__globals__
    for node in sorted(ast.walk(_source(step)), key=_place):
        if isinstance(node, ast.Call) and node.lineno <= line <= (node.end_lineno or line):
            name = steering(node.func, glob)
            if name is not None and _self_first(node, step.me):
                return name, ast.unparse(node.func)
    return None


def compile_error(cls: type, step: kiln.agents._rewrite.Step, error: Exception) -> str | None:
    """numba's error from the kernel, said in a line on the user's line; None if not numba's.

    ``run`` raises the message as a ``TypeError``, from numba's error. A write into a
    read-only array, a neighbour's or the module's, has its own wording, and goes first;
    so does numba's crash on ``arr += 1.0`` for an array passed to run (``in_place``).

    Args:
        cls: The class being run.
        step: Its rewritten step.
        error: What the kernel raised.

    Returns:
        The message, or None for an error that isn't numba's (a debug step's Python
        error, say), which ``run`` raises as it is.
    """
    from numba.core.errors import NumbaError, UnsupportedBytecodeError  # loaded already

    if not isinstance(error, (NumbaError, UnsupportedBytecodeError)):
        return in_place(step, error)  # numba's own crash on arr += 1.0; else not numba's
    text = text_of(error)
    refused = _refused_call(step, text)
    if refused is not None:  # numba refused a call Kiln generated, not one the user wrote
        what, count = refused
        into = "the leaves" if step.parts else "the step"
        return (
            f"{step.where}, line {step.first}: numba can't compile the call that passes {what} "
            f"its {count} arrays and values ({_reason(text, step)}), a limit of numba's rather "
            "than a mistake in the class; split the fields between two classes, or pass run's "
            f"arrays as one tuple, as {cls.__qualname__}.run(pop, (a, b, c)), and unpack it in "
            f"{into}, as a, b, c = arrays (a tuple holding tuples, such as points, runs on one "
            "core)"
        )
    if step.parts:  # a tree: said for the leaf numba stopped in, innermost first
        for path in dict.fromkeys(p.path for p in step.parts):
            for line in _lines(text, path):
                part = holder(step, path, line)
                if part is not None and line != part.first:
                    return compile_error(cls, part, error)
        return f"{step.where}: numba can't compile the tree: {_reason(text, step)}"
    path = step.path
    # numba names the user's lines in its message; failing that, a debug step's frames do
    frames = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename == path]
    named = _lines(text, path) or [n for n in reversed(frames) if n]
    one_line = step.tree is not None and step.tree.body[0].lineno == step.first
    if not one_line:  # the def line is the generated loop's, unless the step is all on it
        named = [n for n in named if n != step.first]
    line = named[0] if named else 0  # numba names the innermost place first
    last = step.first + len(step.source) - 1
    inside = (step.first < line or one_line) and line <= last
    code = step.source[line - step.first].strip() if inside else linecache.getline(path, line)
    if MARK in text and inside:  # a leaf's or a condition's return: _tree.status or test
        return (
            f"{step.where}, line {line}: `{code.strip()}`: {text.split(MARK, 1)[1].splitlines()[0]}"
        )
    shared = _shared_write(step, text, code)
    if shared is not None:
        return f"{step.where}{f', line {line}' if line else ''}: {shared}"
    hint = "" if step.debug else ". Run the class with debug=True to try the step as plain Python"
    reason = _reason(text, step)
    steered = _steering_on(step, line) if inside and _ONE.search(text) else None
    if steered is not None:  # numba stopped inside a steering function: an argument's type
        name, call = steered
        return (
            f"{step.where}, line {line}: `{code}`: {call}({step.me}, "
            f"{steering_signature(name)}) takes {steering_kinds(name)}; numba can't compile "
            f"the call: {reason}"
        )
    if not named:
        return f"{step.where}: numba can't compile step: {reason}{hint}"
    if inside:
        if "setitem" in reason and "unicode" in text:
            what = "a field" if f"{step.me}." in code.split("=")[0] else "an array"
            reason = f"{what} holds numbers, and this puts text in one"
        if re.search(r"setitem\(array\(\w+, 1d, C\), int64, (readonly )?array", text):
            reason = (
                "a field holds one number per agent, and this puts an array in one; index the "
                f"array for one value, as in {step.me}.vel[0]"
            )
        return f"{step.where}, line {line}: numba can't compile `{code}`: {reason}{hint}"
    code = code.strip()
    return (  # in a function the step calls, in the same file: debug mode can't help there
        f"{step.where} calls a function numba can't compile, {path}, line {line}: "
        f"`{code}`: {reason}"
    )
