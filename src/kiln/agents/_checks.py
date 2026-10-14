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
import difflib
import inspect
import linecache
import os
import re
import traceback
import types
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # _rewrite imports this module; only the annotations need it back
    import kiln.agents._rewrite

KNOWN = ("pos", "vel", "kind", "id")  # what every population has
RESERVED = ("neighbours", "distance")  # self.neighbours, other.distance: not field names
# Plain Python functions that numba compiles in their place (np.ones, math.hypot, ...).
_ALLOWED = ("math", "cmath", "numpy", "numba", "random")
_KEEP_ID = "keep its id in an int field (target: int = -1, then {me}.target = other.id)"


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
            "or write the force for one agent here"
        )
    elif call.endswith((".append", ".add", ".insert", ".extend")):
        hint = f"to remember another agent, {_KEEP_ID.format(me=me)}"
    else:
        hint = f"pass it {me}'s fields ({me}.pos, {me}.energy) instead"
    return (
        f"{where}, line {node.lineno}: {ast.unparse(node)} passes the agent itself, which "
        f"isn't an object here; {hint}"
    )


def self_in_function(where: str, node: ast.AST, me: str) -> str | None:
    """A function or lambda inside step that uses ``self``, which it can't; None if not."""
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
    return names


def _call_hint(call: str, module: str) -> str:
    if module.startswith("kiln.agents"):
        return (
            f"{call} works on the whole population at once: call it before or after run(), "
            "or write the force for one agent here"
        )
    if module.startswith("kiln.graphics"):
        return "Draw in draw(), from the population's arrays, such as kiln.circles(pop.pos, ...)"
    if module.split(".")[0] == "kiln":
        return f"Call {call} before run() and pass the result in, or use math or numpy here"
    return f"Mark {call} @numba.njit if it only does arithmetic"


def calls(step: kiln.agents._rewrite.Step) -> None:
    """Refuses what a compiled step can't do with a global, before numba tries.

    A call is judged by what it resolves to in the step's module: a plain Python function
    is refused unless it is one numba compiles in its place (math, cmath, numpy, numba,
    random); builtins, methods, ufuncs and ``@numba.njit`` functions pass, and numba
    judges them. A list, a dict or a set read from a global is refused too: a compiled
    step reads numbers, tuples and numpy arrays from globals, and can't change them.

    Args:
        step: The rewritten step.

    Raises:
        TypeError: On the first line that calls a plain Python function or reads a list,
            dict or set global.
    """
    glob = step.one.__globals__
    fn = _source(step)
    mine = _locals(fn)
    for node in ast.walk(fn):
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
            root = _root(node)
            if not isinstance(root, ast.Name) or root.id in mine:
                continue  # self.<field>, a parameter, or a local named like a global
            value = resolve(node, glob)
            if isinstance(value, (list, dict, set)):
                name = ast.unparse(node)
                raise TypeError(
                    f"{step.where}, line {node.lineno}: step reads {name}, a "
                    f"{type(value).__name__}; a compiled step reads numbers, tuples and numpy "
                    "arrays from globals, and can't change them. Make it a tuple or a numpy "
                    "array, or collect what you need after run(), from the population's arrays"
                )
        if not isinstance(node, ast.Call):
            continue
        root = _root(node.func)
        if isinstance(root, ast.Name) and root.id in mine:
            continue
        target = resolve(node.func, glob)
        if not isinstance(target, types.FunctionType):
            continue  # a builtin, a method, a ufunc, an @njit helper: numba decides
        module = _module_of(target)
        if module.split(".")[0] in _ALLOWED:
            continue
        call = ast.unparse(node.func)
        raise TypeError(
            f"{step.where}, line {node.lineno}: step calls {call}, which runs only in plain "
            "Python; a compiled step can call math, numpy, random and @numba.njit functions. "
            f"{_call_hint(call, module)}"
        )


# -- when the kernel raises: numba's error in a line --------------------------------------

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


def _shared_write(step: kiln.agents._rewrite.Step, text: str, cores: bool) -> str | None:
    """What to say when numba refuses a write into a read-only array; None if it isn't one.

    On all cores every array the agents share is read-only: those passed to ``run``,
    those read from the module, and the neighbours' copies, so numba refuses a write into
    one however the step spells it. On one core only the neighbours' copies and the
    module's arrays are.
    """
    if "readonly" not in text.lower():
        return None
    me = step.me
    if cores:
        return (
            f"on all cores an agent writes only its own fields ({me}.<field>); an array "
            "passed to run() is shared, and writing into it would lose writes when two "
            "agents reach it at once. Write to shared arrays before or after run(), or keep "
            f"the value in a field of {me}"
        )
    if step.olds:
        return (
            f"an agent changes only itself; a neighbour's fields ({step.other}.<field>) are a "
            "copy taken when run() began, and can be read, not written"
        )
    return None


def compile_error(
    cls: type, step: kiln.agents._rewrite.Step, error: Exception, cores: bool = False
) -> str | None:
    """numba's error from the kernel, said in a line on the user's line; None if not numba's.

    ``run`` raises the message as a ``TypeError``, from numba's error. A write into a
    read-only array, which the agents share, has its own wording, and goes first.

    Args:
        cls: The class being run.
        step: Its rewritten step.
        error: What the kernel raised.
        cores: Whether it ran on all cores.

    Returns:
        The message, or None for an error that isn't numba's (a debug step's Python
        error, say), which ``run`` raises as it is.
    """
    from numba.core.errors import NumbaError, UnsupportedBytecodeError  # loaded already

    if not isinstance(error, (NumbaError, UnsupportedBytecodeError)):
        return None
    text = str(error)
    path = step.path
    # numba names the user's lines in its message; failing that, a debug step's frames do
    frames = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename == path]
    named = _lines(text, path) or [n for n in reversed(frames) if n]
    one_line = step.tree is not None and step.tree.body[0].lineno == step.first
    if not one_line:  # the def line is the generated loop's, unless the step is all on it
        named = [n for n in named if n != step.first]
    shared = _shared_write(step, text, cores)
    if shared is not None:
        return f"{step.where}{f', line {named[0]}' if named else ''}: {shared}"
    hint = "" if step.debug else ". Run the class with debug=True to try the step as plain Python"
    reason = _reason(text, step)
    if not named:
        return f"{step.where}: numba can't compile step: {reason}{hint}"
    line = named[0]  # numba names the innermost place first
    last = step.first + len(step.source) - 1
    if (step.first < line or one_line) and line <= last:
        code = step.source[line - step.first].strip()
        if "setitem" in reason and "unicode" in text:
            what = "a field" if f"{step.me}." in code.split("=")[0] else "an array"
            reason = f"{what} holds numbers, and this puts text in one"
        return f"{step.where}, line {line}: numba can't compile `{code}`: {reason}{hint}"
    code = linecache.getline(path, line).strip()
    return (  # in a function the step calls, in the same file: debug mode can't help there
        f"{step.where} calls a function numba can't compile, {path}, line {line}: "
        f"`{code}`: {reason}"
    )
