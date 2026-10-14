"""Probe (not shipped): agents written as a class, kept as arrays, their step compiled.

A subclass of ``Agent`` declares its fields with annotations and writes ``step`` for one
agent, with plain ``if``/``else``::

    class Grazer(Agent):
        energy: float = 1.5

        def step(self, dt, fx, fy):
            if self.energy < 1.0:
                ...
            self.energy -= 0.05 * dt

    pop = Grazer.population(1000, pos=start)  # a kiln.agents.Population
    Grazer.run(pop, dt, fx, fy)                # every agent's step, compiled

``self`` is not an object: when the class is made, ``step`` is rewritten so ``self.energy``
reads row ``i`` of the population's ``energy`` and ``self.pos[0]`` reads ``pos[i, 0]``. The
rewritten step is one agent's function, so ``return`` ends that agent's step wherever it
is; a loop calls it for every agent, and numba compiles both. Every name the rewrite adds
starts with ``_kiln_``, so it can't clash with the user's names. The step reads the
module's globals when it first runs, and keeps the source's file and line numbers, so
errors point at the line the user wrote. ``class Grazer(Agent, debug=True)`` runs the same
rewritten code as plain Python, slowly, with Python's own tracebacks.
"""

import ast
import difflib
import hashlib
import inspect
import linecache
import os
import re
import textwrap
import types

import numba
import numpy as np

from kiln import agents
from kiln.agents import senses as _senses

_BUILT_IN = ("pos", "vel")
_RESERVED = ("neighbours", "distance")  # self.neighbours, other.distance
CACHE = os.environ.get("KILN_EACH_CACHE", "1") == "1"  # numba's on-disk cache
_DTYPES = {"float": np.float64, "int": np.int64, "bool": np.bool_}
_ROW = "_kiln_i"
_COUNT = "_kiln_n"
_ONE = "_kiln_one"
_K = "_kiln_k"  # the position in the current agent's list of neighbours
_START = "_kiln_start"  # agent i's neighbours are _NBR[_START[i]:_START[i + 1]]
_NBR = "_kiln_nbr"
_DIST = "_kiln_dist"


def _column(field: str) -> str:
    return f"_kiln_col_{field}"


def _old(field: str) -> str:
    return f"_kiln_old_{field}"


class _Rows(ast.NodeTransformer):
    """Rewrites one agent's step so that ``self.<field>`` reads that agent's row.

    In ``for o in self.neighbours:``, ``o.<field>`` reads the neighbour's row as it was
    when the step began (every agent sees the others as they were, wherever the loop has
    got to), and ``o.distance`` reads how far away it was sensed.
    """

    def __init__(self, me: str, where: str, glob=None):
        self.me, self.where, self.glob = me, where, glob or {}
        self.fields: list[str] = []
        self.olds: list[str] = []
        self.lines: dict[str, int] = {}  # each field read through self or other: its first line
        self.neighbours = False
        self.other: str | None = None

    def _named(self, node, name) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == name
        )

    def _is_field(self, node) -> bool:
        return self._named(node, self.me)

    def _is_other(self, node) -> bool:
        return self.other is not None and self._named(node, self.other)

    def _row(self, field: str, node) -> ast.Name:
        self.lines.setdefault(field, node.lineno)
        if field not in self.fields:
            self.fields.append(field)
        return ast.Name(_column(field), ast.Load())

    def _old_row(self, node: ast.Attribute, ctx: ast.expr_context) -> ast.Name:
        if isinstance(ctx, ast.Store):
            raise TypeError(
                f"{self.where}, line {node.lineno}: an agent changes only itself; "
                f"{self.other}.{node.attr} can be read, not written"
            )
        self.lines.setdefault(node.attr, node.lineno)
        if node.attr not in self.olds:
            self.olds.append(node.attr)
        return ast.Name(_old(node.attr), ast.Load())

    def visit_Subscript(self, node):  # self.pos[0] -> col_pos[i, 0]; o.pos[0] -> old_pos[o, 0]
        if self._is_field(node.value):
            table, row = self._row(node.value.attr, node), _ROW
        elif self._is_other(node.value):
            table, row = self._old_row(node.value, node.ctx), self.other
        else:
            return self.generic_visit(node)
        index = self.visit(node.slice)
        rest = index.elts if isinstance(index, ast.Tuple) else [index]  # self.m[a, b] -> m[i, a, b]
        at = ast.Tuple([ast.Name(row, ast.Load()), *rest], ast.Load())
        return ast.copy_location(ast.Subscript(table, at, node.ctx), node)

    def visit_Attribute(self, node):  # self.energy -> col_energy[i]; o.vel -> old_vel[o]
        if self._is_field(node):
            new = ast.Subscript(self._row(node.attr, node), ast.Name(_ROW, ast.Load()), node.ctx)
            return ast.copy_location(new, node)
        if self._is_other(node):
            if node.attr == "distance":
                if isinstance(node.ctx, ast.Store):
                    raise TypeError(
                        f"{self.where}, line {node.lineno}: {self.other}.distance can be read, "
                        "not written"
                    )
                table, at = ast.Name(_DIST, ast.Load()), ast.Name(_K, ast.Load())
            else:
                table, at = self._old_row(node, node.ctx), ast.Name(self.other, ast.Load())
            return ast.copy_location(ast.Subscript(table, at, ast.Load()), node)
        return self.generic_visit(node)

    def visit_For(self, node):  # for o in self.neighbours: -> a loop over agent i's list
        if not (self._is_field(node.iter) and node.iter.attr == "neighbours"):
            return self.generic_visit(node)
        if self.other is not None or not isinstance(node.target, ast.Name):
            raise TypeError(
                f"{self.where}, line {node.lineno}: loop over the neighbours one at a time, "
                f"as for other in {self.me}.neighbours:"
            )
        self.neighbours = True
        self.other = node.target.id
        body = [self.visit(s) for s in node.body]
        orelse = [self.visit(s) for s in node.orelse]
        self.other = None
        row = ast.Name(_ROW, ast.Load())
        after = ast.BinOp(row, ast.Add(), ast.Constant(1))
        span = ast.Call(
            ast.Name("range", ast.Load()),
            [
                ast.Subscript(ast.Name(_START, ast.Load()), row, ast.Load()),
                ast.Subscript(ast.Name(_START, ast.Load()), after, ast.Load()),
            ],
            [],
        )
        which = ast.Assign(
            [ast.Name(node.target.id, ast.Store())],
            ast.Subscript(ast.Name(_NBR, ast.Load()), ast.Name(_K, ast.Load()), ast.Load()),
        )
        new = ast.For(ast.Name(_K, ast.Store()), span, [which, *body], orelse)
        return ast.fix_missing_locations(ast.copy_location(new, node))

    def visit_Call(self, node):  # f(self): name the call, which is where the mistake is
        passed = [*node.args, *(k.value for k in node.keywords)]
        if any(isinstance(a, ast.Name) and a.id == self.me for a in passed):
            call = ast.unparse(node.func)
            if _module_of(_resolve(node.func, self.glob)).startswith("kiln.agents"):
                hint = (
                    f"{call} works on the whole population at once: call it before or after "
                    "run(), or write the force for one agent here"
                )
            elif call.endswith((".append", ".add", ".insert", ".extend")):
                hint = (
                    "to remember another agent, keep its id in an int field (target: int = -1, "
                    f"then {self.me}.target = other.id)"
                )
            else:
                hint = f"pass it {self.me}'s fields ({self.me}.pos, {self.me}.energy) instead"
            raise TypeError(
                f"{self.where}, line {node.lineno}: {call}({self.me}, ...) passes the agent "
                f"itself, which isn't an object here; {hint}"
            )
        return self.generic_visit(node)

    def visit_Name(self, node):  # what is left of self once its fields are rewritten
        if node.id == self.me:
            raise TypeError(
                f"{self.where}, line {node.lineno}: {self.me} on its own isn't an object here. "
                f"Kiln keeps the agents as rows of arrays, so a step reads and writes "
                f"{self.me}'s fields ({self.me}.energy); to remember another agent, keep its "
                f"id in an int field (target: int = -1, then {self.me}.target = other.id)"
            )
        return node

    def visit_Return(self, node):
        if node.value is not None:
            raise TypeError(
                f"{self.where}, line {node.lineno}: step returns nothing; "
                f"write the result to a field instead, such as {self.me}.result = ..."
            )
        return node

    def visit_FunctionDef(self, node):  # a helper inside step keeps its own returns
        if node is self.top:
            return self.generic_visit(node)
        for inner in ast.walk(node):
            if isinstance(inner, ast.Name) and inner.id == self.me:
                raise TypeError(
                    f"{self.where}, line {inner.lineno}: a function inside step can't use "
                    f"{self.me}; pass it {self.me}'s fields ({self.me}.energy) instead"
                )
        return node


def _plain_parameters(fn: ast.FunctionDef, where: str) -> list[str]:
    a = fn.args
    if a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg or a.defaults or fn.decorator_list:
        raise TypeError(
            f"{where}: step takes plain parameters, such as step(self, dt, fx, fy), "
            "with no defaults, *args, keyword-only parameters or decorators"
        )
    return [p.arg for p in a.args]


_LOOP = """
def {name}({header}):
    for {row} in {loop}({count}):
        _kiln_one({call})
"""


PROBE_VERSION = "kiln-each probe 7"  # part of every cache key: bump when the rewrite changes


class _Spec:
    """A rewritten step, what it reads, and its compiled kernel once the first run builds it."""

    def __init__(
        self, one, rewritten, fields, olds, neighbours, passed, owner, first, parallel, debug
    ):
        self.one, self.rewritten = one, rewritten
        self.tree = self.where = None  # set by _rewrite
        self.fields, self.olds, self.neighbours = fields, olds, neighbours
        self.passed, self.owner, self.first = passed, owner, first
        self.parallel, self.debug = parallel, debug
        self.kernel = None
        self.cached = False


def _rewrite(step, owner: str, debug: bool, parallel: bool) -> _Spec:
    """The step rewritten as one agent's function; compiling waits for the first run."""
    where = f"{step.__qualname__} ({inspect.getsourcefile(step)})"
    if step.__code__.co_freevars:
        raise TypeError(
            f"{where}: step uses {', '.join(step.__code__.co_freevars)} from the function "
            "around the class; make them module globals or pass them to run()"
        )
    lines, first = inspect.getsourcelines(step)
    tree = ast.parse(textwrap.dedent("".join(lines)))
    ast.increment_lineno(tree, first - 1)
    fn = tree.body[0]
    me, *extra = _plain_parameters(fn, where)
    rows = _Rows(me, where, step.__globals__)
    rows.top = fn
    rows.visit(fn)
    passed = [
        *(_column(f) for f in rows.fields),
        *(_old(f) for f in rows.olds),
        *((_START, _NBR, _DIST) if rows.neighbours else ()),
        *extra,
    ]
    fn.args = ast.arguments([], [ast.arg(p) for p in [_ROW, *passed]], None, [], [], None, [])
    fn.name = _ONE
    module = ast.fix_missing_locations(ast.Module([fn], []))
    scratch: dict = {}
    exec(compile(module, inspect.getsourcefile(step) or "<step>", "exec"), scratch)
    one = types.FunctionType(scratch[_ONE].__code__, step.__globals__, step.__qualname__)
    spec = _Spec(
        one,
        ast.unparse(fn),
        rows.fields,
        rows.olds,
        rows.neighbours,
        passed,
        owner,
        first,
        parallel,
        debug,
    )
    spec.tree, spec.where, spec.me, spec.lines = fn, where, me, rows.lines
    spec.locals = {a.arg for a in fn.args.args} | {
        n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    spec.checked = set()  # the classes whose fields were checked against this step
    return spec


_KNOWN = ("pos", "vel", "kind", "id")  # what every population has


def _check_fields(spec: _Spec, cls):
    """Refuses a field the class doesn't declare, saying what the user probably meant."""
    known = set(cls._fields) | set(_KNOWN)
    me = spec.me
    for field, line in spec.lines.items():
        if field in known:
            continue
        at = f"{spec.where}, line {line}: {me}.{field}"
        if field == "neighbours":
            raise TypeError(
                f"{at} can only be looped over, as for other in {me}.neighbours: (count them "
                "inside the loop)"
            )
        if field.startswith("_"):
            raise TypeError(f"{at}: a field's name can't start with _; name it {field.lstrip('_')}")
        value = inspect.getattr_static(cls, field, None)
        if isinstance(value, property):
            raise TypeError(f"{at} is a property, which a compiled step can't run; make it a field")
        if callable(value):
            raise TypeError(
                f"{at} calls a method; a compiled step can't call the class's methods. Make it "
                "a function with @numba.njit and pass it the fields it needs"
            )
        if value is not None:
            raise TypeError(
                f"{at} has a value but no type, so it isn't a field. For a value per agent, "
                f"write {field}: {type(value).__name__} = {value!r} in the class; for one value "
                "shared by all, make it a module constant"
            )
        close = difflib.get_close_matches(field, sorted(known), n=1)
        if close:
            hint = f"; did you mean {me}.{close[0]}?"
        else:
            hint = f"; declare it in the class with a type, such as {field}: float = 0.0"
        raise TypeError(f"{at} isn't a field of {cls.__qualname__}{hint}")


def _resolve(func, glob):
    """What a call's function names, as a module global and attributes; None for a local."""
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


def _module_of(target) -> str:
    return getattr(target, "__module__", None) or ""


_ALLOWED = ("math", "cmath", "numpy", "numba", "random")  # plain functions numba compiles


def _check_calls(spec: _Spec):
    """Refuses what a compiled step can't do with a global: call a function that runs only in
    plain Python (kiln.circles, agents.seek), or read a list, dict or set."""
    glob = spec.one.__globals__
    for node in ast.walk(spec.tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            value = glob.get(node.id) if node.id not in spec.locals else None
            if isinstance(value, (list, dict, set)):
                raise TypeError(
                    f"{spec.where}, line {node.lineno}: step reads {node.id}, a "
                    f"{type(value).__name__}; a compiled step reads numbers, tuples and numpy "
                    "arrays from globals, and can't change them. Collect what you need after "
                    "run(), from the population's arrays"
                )
        if not isinstance(node, ast.Call):
            continue
        root = node.func
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(root, ast.Name) and root.id in spec.locals:
            continue  # a parameter or a local, not the global of the same name
        target = _resolve(node.func, glob)
        if not isinstance(target, types.FunctionType):
            continue  # a builtin, a method, a ufunc, an @njit helper: numba decides
        module = _module_of(target)
        if module.split(".")[0] in _ALLOWED:
            continue
        call = ast.unparse(node.func)
        if module.startswith("kiln.agents"):
            hint = (
                f" {call} works on the whole population at once: call it before or after run(), "
                "or write the force for one agent here"
            )
        elif module.startswith("kiln.graphics"):
            hint = (
                " Draw in draw(), from the population's arrays, such as kiln.circles(pop.pos, ...)"
            )
        elif module.startswith("kiln"):
            hint = f" Call {call} before run() and pass the result in, or write it with math here"
        else:
            hint = f" Mark {call} @numba.njit if it only does arithmetic"
        raise TypeError(
            f"{spec.where}, line {node.lineno}: step calls {call}, which runs only in plain "
            f"Python; a compiled step can call math, numpy, random and @numba.njit functions.{hint}"
        )


def _compile_error(cls, spec: _Spec, error) -> TypeError:
    """numba's error, said in a line: what it couldn't compile, where in the user's file."""
    text = str(error)
    path = inspect.getsourcefile(spec.one)
    named = re.findall(r'File "([^"]+)", line (\d+)', text) + re.findall(
        r"at (.+?) \((\d+)\)", text
    )
    # numba writes the file's full path, its path from the working directory, or its name
    mine = {path, os.path.basename(path), os.path.relpath(path)}
    lines = [int(n) for f, n in named if f in mine]
    inside = [n for n in lines if n != spec.first]  # the def line is the generated loop's
    line = (inside or lines or [spec.first])[0]
    code = linecache.getline(path, line).strip()
    keys = (
        "NameError",
        "Untyped global",
        "No implementation",
        "Cannot",
        "Unknown attribute",
        "Invalid use",
        "Unsupported",
        "Use of unsupported",
    )
    reasons = [s.strip() for s in text.splitlines() if s.strip().startswith(keys)]
    reason = reasons[0] if reasons else text.strip().splitlines()[-1].strip()
    reason = re.sub(r"_kiln_col_(\w+)", r"self.\1", reason)  # the user's names, not the rewrite's
    reason = re.sub(r"_kiln_\w+(\.\d+)?", "the step", reason)
    reason = re.sub(r" at 0x[0-9a-f]+", "", reason).removesuffix(" found for signature:")
    if "setitem" in reason and "unicode" in text:
        reason = "a field holds numbers, and this puts text in one"
    return TypeError(
        f"{cls.__qualname__}.step ({path}), line {line}: numba can't compile `{code}`: "
        f"{reason[:160]}. Run the class with debug=True to try the step as plain Python"
    )


def _names(code) -> set[str]:
    """Every name a code object and the functions nested in it look up."""
    names = set(code.co_names)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names |= _names(const)
    return names


def _simple(value):
    """``value`` as stable text if it is a plain constant, else None."""
    if value is None or isinstance(value, (bool, int, float, complex, str)):
        return repr(value)
    if isinstance(value, tuple):
        parts = [_simple(v) for v in value]
        return None if None in parts else f"({', '.join(parts)})"
    if isinstance(value, np.ndarray):
        return f"array{value.shape}{value.dtype}:{hashlib.sha1(value.tobytes()).hexdigest()}"
    return None


def _helper(value):
    """A compiled helper's source and its file's size and time, or None if not one."""
    if not isinstance(value, numba.core.registry.CPUDispatcher):
        return None
    path = inspect.getsourcefile(value.py_func)
    stat = os.stat(path)
    return f"{inspect.getsource(value.py_func)}{path}:{stat.st_size}:{stat.st_mtime_ns}"


def _fingerprint(spec: _Spec) -> str | None:
    """What the step reads from outside, as text: None if something can't be pinned down.

    numba compiles a global's value into the kernel, and its cache only notices when the
    step's own file changes; a constant set at start-up, imported from another module, or
    a helper edited in another file would otherwise load a stale kernel.
    """
    glob = spec.one.__globals__
    names = _names(spec.one.__code__)
    parts = []
    for name in sorted(names):
        if name not in glob:
            continue  # a builtin, or an attribute name
        value = glob[name]
        if isinstance(value, types.ModuleType):
            for attribute in sorted(names):  # module.CONSTANT and module.helper
                inner = getattr(value, attribute, None)
                text = _simple(inner) or _helper(inner)
                if text is not None:
                    parts.append(f"{name}.{attribute}={text}")
            continue
        text = _simple(value) or _helper(value)
        if text is None:
            return None
        parts.append(f"{name}={text}")
    return "\n".join(parts)


def _build(spec: _Spec):
    """Compiles the loop over the agents, cached on disk when everything it reads is pinned."""
    _check_calls(spec)
    one = spec.one
    if spec.debug:
        loop_name, fingerprint = "_kiln_rows", ""
    else:
        fingerprint = _fingerprint(spec)
        # The name is the cache key numba can't see: the probe, the loop, the rewritten
        # step, and what the step reads from outside.
        key = [PROBE_VERSION, _LOOP, spec.rewritten, str(spec.parallel), fingerprint or ""]
        digest = hashlib.sha1("\n".join(key).encode()).hexdigest()[:12]
        loop_name = f"_kiln_rows_{spec.owner}_{'cores' if spec.parallel else 'core'}_{digest}"
    source = _LOOP.format(
        name=loop_name,
        header=", ".join([_COUNT, *spec.passed]),
        row=_ROW,
        loop="prange" if spec.parallel and not spec.debug else "range",
        count=_COUNT,
        call=", ".join([_ROW, *spec.passed]),
    )
    # Numba's cache ties a function to a source file and line, and reads the code there
    # when it saves: give the loop the user's file, every line at the step's ``def``.
    path = inspect.getsourcefile(one)
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if hasattr(node, "lineno"):
            node.lineno = node.end_lineno = spec.first
    # The step reaches the loop as a global, not a closure: numba's cache key hashes a
    # closure's contents, which for a compiled function differ in every process.
    inner = one if spec.debug else numba.njit(one, inline="always")
    loop = {"__name__": one.__module__, "prange": numba.prange, _ONE: inner}
    exec(compile(tree, path, "exec"), loop)
    rows_loop = loop[loop_name]
    if spec.debug:
        return rows_loop
    spec.cached = CACHE and fingerprint is not None
    return numba.njit(parallel=spec.parallel, cache=spec.cached)(rows_loop)


def _dtype(kind, cls, field: str):
    name = kind if isinstance(kind, str) else getattr(kind, "__name__", repr(kind))
    if name in _DTYPES:
        return _DTYPES[name]
    where = cls.__qualname__
    try:
        lines, first = inspect.getsourcelines(cls)
        body = ast.parse(textwrap.dedent("".join(lines))).body[0].body
        at = next(
            n.lineno
            for n in body
            if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == field
        )
        where = f"{where} ({inspect.getsourcefile(cls)}), line {first + at - 1}"
    except (OSError, TypeError, StopIteration, SyntaxError):
        pass
    hint = ""
    if name in ("list", "dict", "set", "tuple"):
        hint = (
            f"; a {name} per agent doesn't fit in a row: keep it outside the class, in a "
            "dict keyed by the agent's id"
        )
    raise TypeError(f"{where}: field {field} is a float, an int or a bool, got {name}{hint}")


def _neighbour_lists(pop: agents.Population):
    """Every agent's sensed neighbours as (start, neighbour, distance) arrays."""
    if pop.senses is None:
        raise RuntimeError("a step that reads self.neighbours needs pop.sense(radius) first")
    src, dst, dist, count = _senses.neighbours(pop, pop.senses.radius)
    start = np.zeros(len(pop) + 1, np.int64)
    np.cumsum(count, out=start[1:])
    if start[-1] != len(src):
        raise RuntimeError(f"neighbour counts cover {start[-1]} pairs of {len(src)}")
    return (start, *_by_agent(src, dst, dist, start))


@numba.njit(cache=CACHE)
def _by_agent(src, dst, dist, start):
    """The pairs grouped by their first agent, in their order: one pass, no sort."""
    fill = start[:-1].copy()
    neighbour = np.empty(len(src), np.int64)
    distance = np.empty(len(src))
    for k in range(len(src)):
        at = fill[src[k]]
        neighbour[at] = dst[k]
        distance[at] = dist[k]
        fill[src[k]] = at + 1
    return neighbour, distance


class Agent:
    """The base of an agent class: annotated fields, and a ``step`` for one agent."""

    _fields: dict = {}

    def __init_subclass__(cls, debug: bool = False, parallel: bool = False, **kwargs):
        super().__init_subclass__(**kwargs)
        fields = {}
        for base in reversed(cls.__mro__):
            if base in (object, Agent):
                continue
            for name, kind in inspect.get_annotations(base).items():
                if name in _RESERVED:
                    raise TypeError(f"{cls.__qualname__}: {name} is taken; use another name")
                if not name.startswith("_"):
                    fields[name] = (_dtype(kind, cls, name), getattr(cls, name, 0))
        cls._fields = fields
        if "step" in vars(cls) or debug or parallel:
            cls._spec = _rewrite(cls.step, cls.__name__, debug, parallel)

    @classmethod
    def population(cls, n: int, **values) -> agents.Population:
        """A population of ``n`` agents, every field at its default unless given."""
        built_in = {k: values.pop(k) for k in _BUILT_IN if k in values}
        columns = {
            name: np.asarray(values.pop(name), dtype)
            if name in values
            else np.full(n, default, dtype)
            for name, (dtype, default) in cls._fields.items()
        }
        if values:
            raise ValueError(f"{cls.__name__} has no fields {sorted(values)}")
        pop = agents.Population(n, **columns)
        for name, value in built_in.items():
            getattr(pop, name)[:] = value
        return pop

    @classmethod
    def run(cls, pop: agents.Population, *args) -> None:
        """Runs every agent's ``step``, passing ``args`` after ``self``."""
        spec = cls._spec
        if cls not in spec.checked:  # a base's step may use fields its subclasses declare
            _check_fields(spec, cls)
            spec.checked.add(cls)
        columns = [getattr(pop, f) for f in spec.fields]
        olds = [getattr(pop, f).copy() for f in spec.olds]
        for old in olds:  # an alias such as v = other.vel can't write to it either
            old.flags.writeable = False
        neighbours = _neighbour_lists(pop) if spec.neighbours else ()
        if spec.parallel and not spec.debug:  # agents on other cores share these arrays
            args = [_read_only(a) for a in args]
        if spec.kernel is None:
            spec.kernel = _build(spec)
        try:
            spec.kernel(len(pop), *columns, *olds, *neighbours, *args)
        except numba.core.errors.NumbaError as error:
            if spec.parallel and "readonly" in str(error).lower():
                raise TypeError(
                    f"{cls.__qualname__}.step: on all cores an agent writes only its own fields "
                    "(self.<field>); an array passed to run() is shared, and writing into it "
                    "would lose writes when two agents reach it at once"
                ) from error
            raise _compile_error(cls, spec, error) from error


def _read_only(value):
    if isinstance(value, np.ndarray):
        value = value.view()
        value.flags.writeable = False
    return value
